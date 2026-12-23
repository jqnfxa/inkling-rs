//! The arithmetic of the attention's projections, [`dense`], and of the routed experts, which every path of the engine
//! follows bit for bit: the GPU's products of a
//! token and of a batch, the NUMA nodes', of any count of tokens, so that a token's logits are the same whichever way
//! the engine gets to them, where its experts are and whatever else it works out at the time.
//!
//! An expert's input is quantized as the checkpoint's training quantized it (`hf_quant_config.json`): to NVFP4, of a
//! global scale `g` of the token's largest magnitude over `6 · 448` and an E4M3 scale for each 16 values, of the two
//! candidates that map the block's largest magnitude to 6 and to 4 the one of the least sum of errors ("four over
//! six", MAE); or to MXFP8, of a UE8M0 scale for each 32, the least that keeps the block within E4M3's 448. So are its
//! activations, of all its pairs at once.
//!
//! A product of a row and a token is what the tensor cores of `sm_120`'s family give in the format, of 64 values an
//! `mma` of NVFP4 and 32 of MXFP8, each `mma` of an accumulator of 0 and its sum added after, in f32, in the values'
//! order from +0; measured of an RTX 5070 Ti, on millions of sums of every scale. An `mma` of NVFP4 gives the exact sum
//! of its products times their scales, rounded toward 0 to an f32: a block's term is a whole number of 2^-20s below
//! 2^47, as the doubled values of E2M1 codes are whole and E4M3s whole numbers of 2^-9. (It drops the last 2^-20 where
//! two scales of 256 or more meet in one block; [`weighs`] says that no other block beside it has that bit.) One of
//! MXFP8 first cuts each product toward 0 to a whole number of 2^(E - 37), `E` the greatest sum of the exponents of a
//! product's two codes; then the sum is rounded toward 0 as well. So the GPU's experts of a token and of a batch are
//! `mma`s, and the CPU does the same in whole numbers and doubles. Every other operation rounds to the nearest f32.

/// E2M1's magnitudes, of the low 3 bits of a code.
pub const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The largest E4M3: `1.75 · 2^8`.
pub const E4M3_MAX: f32 = 448.0;

/// NVFP4's global scale per largest magnitude: the largest E2M1 times the largest E4M3.
pub const NVFP4_SPAN: f32 = 6.0 * E4M3_MAX;

/// The value of E2M1 code `c`, its sign the 4th bit.
pub fn e2m1(c: u8) -> f32 {
    let m = E2M1[usize::from(c & 7)];
    if c & 8 == 0 { m } else { -m }
}

/// The E2M1 code nearest `v`, ties to the code of the even last bit, as far as 6: the sign of a code of 0 is +.
pub fn e2m1_code(v: f32) -> u8 {
    let a = v.abs();
    let m = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    if m > 0 && v < 0.0 { m | 8 } else { m }
}

/// The value of E4M3 `s`: `(1 + m / 8) 2^(e - 7)`, or `m 2^-9` where `e` is 0, with the sign of bit 7. 0x7F and 0xFF,
/// NaNs to a tensor core, are no code of a checkpoint's or of [`mxfp8`]'s.
pub fn e4m3(s: u8) -> f32 {
    let (e, m) = (i32::from(s >> 3 & 15), f32::from(s & 7));
    let v = if e == 0 { m * 2f32.powi(-9) } else { (8.0 + m) * 2f32.powi(e - 10) };
    if s & 0x80 == 0 { v } else { -v }
}

/// The E4M3 nearest `v`, 0 or more, ties to the even last bit, as far as 448.
pub fn e4m3_code(v: f32) -> u8 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    if v >= E4M3_MAX {
        return 0x7e;
    }
    // Of the grid of `v`'s octave, 8 steps of it, or of the subnormals', 2^-9.
    let e = ((v.to_bits() >> 23) as i32 - 127).max(-6);
    let q = (v * 2f32.powi(3 - e)).round_ties_even() as i32;
    if e == -6 && q < 8 {
        return q as u8;
    }
    let (e, q) = if q == 16 { (e + 1, 8) } else { (e, q) };
    ((e + 7) << 3 | (q - 8)) as u8
}

/// The value of UE8M0 `s`: `2^(s - 127)`.
pub fn ue8m0(s: u8) -> f64 {
    2f64.powi(i32::from(s) - 127)
}

/// A token's row quantized to NVFP4: a code a value, a scale of each 16, and the global scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Nvfp4 {
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub g: f32,
}

/// The sum of a block's 16 terms in the order of halves: each of the first 8 plus the one 8 on, of those each of the
/// first 4 plus the one 4 on, then 2 on, then 1 on, as vectors halve and as a warp's lanes add by `shfl.xor`.
pub fn tree(t: [f32; 16]) -> f32 {
    let mut t = t;
    for half in [8, 4, 2, 1] {
        for i in 0..half {
            t[i] += t[i + half];
        }
    }
    t[0]
}

/// `x`, of a multiple of 16 values, quantized to NVFP4: `g = amax / (6 · 448)`; of each block, of the two scales
/// `e4m3(amax_b / (g · d))`, `d` 6 and 4, the codes `e2m1(x / (s g))`, and the scale of the least sum, by [`tree`], of
/// `|x - e2m1 · (s g)|`, 6's of a tie. Each operation rounds to the nearest f32.
pub fn nvfp4(x: &[f32]) -> Nvfp4 {
    assert!(x.len().is_multiple_of(16), "{} values", x.len());
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let g = amax / NVFP4_SPAN;
    let mut q = Nvfp4 { codes: vec![0; x.len()], scales: vec![0; x.len() / 16], g };
    if g == 0.0 {
        return q;
    }
    for ((block, codes), scale) in x.as_chunks::<16>().0.iter().zip(q.codes.as_chunks_mut::<16>().0).zip(&mut q.scales)
    {
        let a = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let mut best: Option<(f32, u8, [u8; 16])> = None;
        for d in [6.0f32, 4.0] {
            let s = e4m3_code(a / (g * d));
            let unit = e4m3(s) * g;
            let mut c = [0u8; 16];
            let mut terms = [0f32; 16];
            for ((c, t), &v) in c.iter_mut().zip(&mut terms).zip(block) {
                *c = if unit == 0.0 { 0 } else { e2m1_code(v / unit) };
                *t = (v - e2m1(*c) * unit).abs();
            }
            let err = tree(terms);
            if best.is_none_or(|(e, _, _)| err < e) {
                best = Some((err, s, c));
            }
        }
        if let Some((_, s, c)) = best {
            *scale = s;
            codes.copy_from_slice(&c);
        }
    }
    q
}

/// A token's row quantized to MXFP8: an E4M3 a value and a UE8M0 scale of each 32.
#[derive(Clone, Debug, PartialEq)]
pub struct Mxfp8 {
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
}

/// `x`, of a multiple of 32 values, quantized to MXFP8: each block's scale the least power of 2 over which its
/// largest magnitude is 448 at most, 2^-127 at least, and the codes the E4M3s nearest the values over it.
pub fn mxfp8(x: &[f32]) -> Mxfp8 {
    assert!(x.len().is_multiple_of(32), "{} values", x.len());
    let mut q = Mxfp8 { codes: vec![0; x.len()], scales: vec![0; x.len() / 32] };
    for ((block, codes), scale) in x.as_chunks::<32>().0.iter().zip(q.codes.as_chunks_mut::<32>().0).zip(&mut q.scales)
    {
        let a = f64::from(block.iter().fold(0f32, |m, v| m.max(v.abs())));
        let mut s = 0u8;
        while s < 254 && a > f64::from(E4M3_MAX) * ue8m0(s) {
            s += 1;
        }
        *scale = s;
        for (c, &v) in codes.iter_mut().zip(block) {
            let u = (f64::from(v) / ue8m0(s)) as f32;
            *c = e4m3_code(u.abs()) | if v < 0.0 { 0x80 } else { 0 };
        }
    }
    q
}

/// `v`, of an f32's exponents, rounded toward 0 to an f32.
fn toward_0(v: f64) -> f32 {
    f64::from_bits(v.to_bits() & !((1 << 29) - 1)) as f32
}

/// The doubled value of E2M1 code `c`, whole.
fn doubled(c: u8) -> i32 {
    (2.0 * e2m1(c)) as i32
}

/// Whether [`dot_nvfp4`] is what the tensor cores give of a matrix of NVFP4 of these `scales`: each 2^-5 or more, or 0
/// of a block of zeros, so that no block's term has the last 2^-20.
pub fn weighs(scales: &[u8]) -> bool {
    scales.iter().all(|s| s & 0x7f == 0 || s >> 3 & 15 >= 2)
}

/// The product of a row of NVFP4, `codes` a code a value and `scales` an E4M3 of each 16, and a token's row: of each
/// 64 values, and of those past the last 64, the exact sum of their products, rounded toward 0 to an f32; the sum of
/// these from +0, in order, times `factor · g`. Of a block, the codes' doubled products are 4 times its sum and
/// its two scales whole numbers of 2^-9, so that the block's term is a whole number of 2^-20, below 2^47, and 4 of them
/// are exact in an f64.
pub fn dot_nvfp4(codes: &[u8], scales: &[u8], x: &Nvfp4, factor: f32) -> f32 {
    assert!(codes.len() == x.codes.len() && scales.len() == x.scales.len(), "a row and a token of other lengths");
    let term = |b: usize| {
        let s: i32 = (16 * b..16 * b + 16).map(|i| doubled(codes[i]) * doubled(x.codes[i])).sum();
        f64::from(s) * f64::from(e4m3(scales[b] & 0x7f)) * f64::from(e4m3(x.scales[b])) / 4.0
    };
    let blocks = scales.len();
    let of = |first: usize| toward_0((first..blocks.min(first + 4)).map(term).sum());
    (0..blocks).step_by(4).map(of).fold(0f32, |sum, t| sum + t) * (factor * x.g)
}

/// The product of a row of MXFP8, `codes` an E4M3 a value and `scales` a UE8M0 of each 32, and a token's row: of each
/// block, its products, each cut toward 0 to a whole number of 2^(E - 37), `E` the greatest of the block's products'
/// two exponents' sum, each exponent from 0 of the codes below 2^-5 on, and their sum rounded toward 0 to an f32, times
/// the block's two scales; the sum of these from +0, in order, times `factor`.
pub fn dot_mxfp8(codes: &[u8], scales: &[u8], x: &Mxfp8, factor: f32) -> f32 {
    assert!(codes.len() == x.codes.len() && scales.len() == x.scales.len(), "a row and a token of other lengths");
    // Of a code, its whole mantissa and its exponent: `m 2^(e - 9)`.
    let parts = |c: u8| {
        let (e, m) = (i64::from(c >> 3 & 15), i64::from(c & 7));
        if e == 0 { (m, 0) } else { (m + 8, e - 1) }
    };
    let term = |b: usize| {
        let pairs = (32 * b..32 * b + 32).map(|i| (codes[i], x.codes[i]));
        let most = pairs.clone().map(|(w, x)| parts(w).1 + parts(x).1).max().unwrap_or(0);
        let cut = (most - 19).max(0);
        let whole = |(w, x): (u8, u8)| {
            let ((mw, ew), (mx, ex)) = (parts(w), parts(x));
            let p = (mw * mx) << (ew + ex) >> cut << cut;
            if (w ^ x) & 0x80 == 0 { p } else { -p }
        };
        let sum: i64 = pairs.map(whole).sum();
        toward_0(sum as f64 * 2f64.powi(-18) * ue8m0(scales[b]) * ue8m0(x.scales[b]))
    };
    (0..scales.len()).map(term).fold(0f32, |sum, t| sum + t) * factor
}

/// `e^x - 1` of `x` in -88 to 88, as the CPU's kernel works it out, Cephes' expf: `x = n ln 2 + r`, `e^r - 1 = r +
/// r^2 p(r)`, and `(e^r - 1) 2^n + 2^n - 1`.
pub fn em1(x: f32) -> f32 {
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = (-n).mul_add(0.693_359_4, x);
    let r = (-n).mul_add(-2.121_944_4e-4, r);
    let mut y = 1.987_569_1e-4f32;
    for c in [1.398_2e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
        y = y.mul_add(r, c);
    }
    let y = y.mul_add(r * r, r);
    let p = f32::from_bits(((n as i32 + 127) << 23) as u32);
    y.mul_add(p, p - 1.0)
}

/// The activation of a pair's gate `g` and up `u`, `beta tanh(g / beta) sigmoid(g) lb tanh(u / lb)`: of `e1 =
/// em1(2 g / beta)`, `e2 = em1(-g)` and `e3 = em1(2 u / lb)`, `(e1 e3 beta lb) / ((e1 + 2) (e2 + 2) (e3 + 2))`, the
/// exponents of `e1` and `e3` held to -20 to 20 and of `e2` to -20 to 80, by a max and then a min, each of which
/// gives the number of a NaN and a number, as the GPU's and x86's do: a NaN's exponent is -20.
#[expect(clippy::manual_clamp, reason = "`clamp` keeps a NaN, which the GPU's and x86's max and min do not")]
pub fn situ(g: f32, u: f32, beta: f32, lb: f32) -> f32 {
    let (sg, su, product) = (2.0 / beta, 2.0 / lb, beta * lb);
    let e1 = em1((sg * g).max(-20.0).min(20.0));
    let e2 = em1((-g).max(-20.0).min(80.0));
    let e3 = em1((su * u).max(-20.0).min(20.0));
    let d = (e1 + 2.0) * (e2 + 2.0) * (e3 + 2.0);
    e1 * e3 * product / d
}

/// `v` rounded to the nearest BF16, of ties the even one, as the experts' activations and their outputs are: the
/// checkpoint's own type.
pub fn bf16(v: f32) -> f32 {
    half::bf16::from_f32(v).to_f32()
}

/// The values of an FP16 `mma`'s products, and how many of them a row's sum of FP16 takes before it goes to its f32.
const STEP: usize = 16;
const ROUND: usize = 12;

/// The products of rows `w` of a BF16 matrix and the token's `x`, as the GPU's FP16 `mma`s give them, for the rows are
/// `first` on of the `rows` of a part, which one launch multiplies. Each row, and `x`, is rounded to FP16 once it is
/// times the power of two that takes its greatest magnitude to 8 or more and below 16. An `mma` adds 16 products to a
/// sum of FP16, in the values' order: the exact sum, rounded once to the nearest FP16. Before each 12th, by the row's
/// place in its part, the sum goes to one of f32 and starts from 0 again. Measured of an RTX 5070 Ti, 8 sums in 10,000
/// at most were not so, each next to a tie.
pub fn dense(w: &[f32], x: &[f32], first: usize, rows: usize) -> Vec<f32> {
    let (x, down) = scaled(x);
    let panels = rows.div_ceil(128);
    let row = |(r, w): (usize, &[f32])| {
        let (w, inverse) = scaled(w);
        let phase = 2 * ((first + r) / 32 / panels) + ((first + r) >> 1 & 1);
        let (mut acc, mut sum) = (0f32, 0f64);
        for (s, (w, x)) in w.chunks(STEP).zip(x.chunks(STEP)).enumerate() {
            if (s + phase).is_multiple_of(ROUND) {
                acc += sum as f32;
                sum = 0.0;
            }
            sum += w.iter().zip(x).map(|(w, x)| w * x).sum::<f64>();
            sum = half::f16::from_f64(sum).to_f64();
        }
        (acc + sum as f32) * inverse * down
    };
    w.chunks_exact(x.len()).enumerate().map(row).collect()
}

/// `v` times the power of two that takes its greatest magnitude to 8 or more and below 16, rounded to FP16; and the
/// inverse of that power.
fn scaled(v: &[f32]) -> (Vec<f64>, f32) {
    let most = v.iter().fold(0f32, |most, v| most.max(v.abs()));
    let e = (most.to_bits() >> 23).max(20);
    let scale = f32::from_bits((257 - e) << 23);
    (v.iter().map(|v| half::f16::from_f32(v * scale).to_f64()).collect(), f32::from_bits((e - 3) << 23))
}

/// An expert's matrices in a format: gate and up rows, a gate and then its up of each pair, and down rows, each the
/// codes, a code a value, and the scales; and of NVFP4, the factor of each.
pub enum Matrices<'a> {
    Nvfp4 { gate_up: (&'a [u8], &'a [u8], f32), down: (&'a [u8], &'a [u8], f32) },
    Mxfp8 { gate_up: (&'a [u8], &'a [u8]), down: (&'a [u8], &'a [u8]) },
}

/// The output of an expert of `n` rows of down and `pairs` pairs for the token's row `x`: its activations of the
/// pairs' gate and up rows, each the nearest BF16, quantized, times down, each sum the nearest BF16.
pub fn expert(m: &Matrices, x: &[f32], pairs: usize, beta: f32, lb: f32) -> Vec<f32> {
    let n = x.len();
    match m {
        Matrices::Nvfp4 { gate_up: (gc, gs, gf), down: (dc, ds, df) } => {
            let q = nvfp4(x);
            let row = |r: usize| dot_nvfp4(&gc[r * n..][..n], &gs[r * n / 16..][..n / 16], &q, *gf);
            let act: Vec<f32> = (0..pairs).map(|p| bf16(situ(row(2 * p), row(2 * p + 1), beta, lb))).collect();
            let a = nvfp4(&act);
            (0..n)
                .map(|r| bf16(dot_nvfp4(&dc[r * pairs..][..pairs], &ds[r * pairs / 16..][..pairs / 16], &a, *df)))
                .collect()
        }
        Matrices::Mxfp8 { gate_up: (gc, gs), down: (dc, ds) } => {
            let q = mxfp8(x);
            let row = |r: usize| dot_mxfp8(&gc[r * n..][..n], &gs[r * n / 32..][..n / 32], &q, 1.0);
            let act: Vec<f32> = (0..pairs).map(|p| bf16(situ(row(2 * p), row(2 * p + 1), beta, lb))).collect();
            let a = mxfp8(&act);
            (0..n)
                .map(|r| bf16(dot_mxfp8(&dc[r * pairs..][..pairs], &ds[r * pairs / 32..][..pairs / 32], &a, 1.0)))
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::Numbers;

    #[test]
    fn e4m3_codes_are_the_nearest_and_give_their_values_back() {
        for s in 0..=0x7eu8 {
            assert_eq!(e4m3_code(e4m3(s)), s, "{s:#x}");
        }
        let mut r = Numbers::new(3);
        for _ in 0..100_000 {
            let v = r.float(1.0).abs() * 2f32.powi((r.word() % 30) as i32 - 15);
            let got = e4m3(e4m3_code(v));
            let best =
                (0..=0x7eu8).map(e4m3).fold(f32::INFINITY, |b, c| if (c - v).abs() < (b - v).abs() { c } else { b });
            assert_eq!((got - v).abs(), (best - v).abs(), "{v}");
        }
    }

    #[test]
    fn e2m1_codes_are_the_nearest_ties_to_even() {
        for (v, want) in [(0.25, 0.0), (0.75, 1.0), (1.25, 1.0), (1.75, 2.0), (2.5, 2.0), (3.5, 4.0), (5.0, 4.0)] {
            assert_eq!(e2m1(e2m1_code(v)), want, "{v}");
            assert_eq!(e2m1(e2m1_code(-v)), -want, "-{v}");
        }
        assert_eq!(e2m1_code(9.0), 7);
        assert_eq!(e2m1_code(-0.1), 0);
    }

    /// Each block takes the scale of the least error of the two, which is at most its largest magnitude over 12.
    #[test]
    fn nvfp4_keeps_each_value_within_its_blocks_step() {
        let mut r = Numbers::new(5);
        let x: Vec<f32> = (0..2304).map(|i| r.float(1.0) * if i % 160 < 16 { 1e-3 } else { 1.0 }).collect();
        let q = nvfp4(&x);
        let (mut fours, mut sixes) = (0, 0);
        for b in 0..x.len() / 16 {
            let unit = e4m3(q.scales[b]) * q.g;
            let block = &x[16 * b..][..16];
            let a = block.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (i, &v) in block.iter().enumerate() {
                let back = e2m1(q.codes[16 * b + i]) * unit;
                assert!((back - v).abs() <= a / 5.0, "block {b} value {i}: {v} {back}");
            }
            if (a / unit - 4.0).abs() < (a / unit - 6.0).abs() { fours += 1 } else { sixes += 1 }
        }
        assert!(fours > 0 && sixes > 0, "{fours} blocks of 4 and {sixes} of 6");
    }

    #[test]
    fn mxfp8_keeps_each_block_within_448() {
        let mut r = Numbers::new(7);
        let x: Vec<f32> = (0..1152).map(|i| r.float(1.0) * 2f32.powi(i / 32 - 18)).collect();
        let q = mxfp8(&x);
        for (b, block) in x.as_chunks::<32>().0.iter().enumerate() {
            for (i, &v) in block.iter().enumerate() {
                let back = f64::from(e4m3(q.codes[32 * b + i])) * ue8m0(q.scales[b]);
                let bound = f64::from(v.abs()) / 15.0 + ue8m0(q.scales[b]) * 2f64.powi(-10);
                assert!((back - f64::from(v)).abs() <= bound, "block {b} {i}: {v} {back}");
            }
            assert!(q.scales[b] == 0 || block.iter().any(|v| f64::from(v.abs()) > 224.0 * ue8m0(q.scales[b])));
        }
    }

    /// The products are the sums of the values' products to a few parts in a million of the sum of magnitudes, of scales
    /// in all of E4M3's range, the largest blocks among the least; and an NVFP4 product of 64 values is their exact sum
    /// rounded toward 0.
    #[test]
    fn products_are_the_sums_of_the_values() {
        let mut r = Numbers::new(9);
        let k = 2304;
        let x: Vec<f32> = (0..k).map(|i| r.float(1.0) * if i % 320 < 16 { 1e-4 } else { 1.0 }).collect();
        let (q, m) = (nvfp4(&x), mxfp8(&x));
        for scales in
            [|w: u64| 0x20 + (w % 40) as u8, |w: u64| if w.is_multiple_of(3) { 0x7e } else { (w % 0x7e) as u8 }]
        {
            let codes: Vec<u8> = (0..k).map(|_| (r.word() & 15) as u8).collect();
            let scales: Vec<u8> = (0..k / 16).map(|_| scales(r.word())).collect();
            let term = |i: usize| {
                f64::from(e2m1(codes[i]))
                    * f64::from(e4m3(scales[i / 16]))
                    * f64::from(e2m1(q.codes[i]))
                    * f64::from(e4m3(q.scales[i / 16]))
            };
            let (want, size) = (0..k).map(term).fold((0.0, 0.0), |(s, a), t| (s + t, a + t.abs()));
            let got = f64::from(dot_nvfp4(&codes, &scales, &q, 1.0 / q.g));
            assert!((got - want).abs() <= 1e-6 * size, "{got} {want}");
            for at in (0..k).step_by(64) {
                let part = |x: &[u8], of: usize| x[at / of..(at + 64) / of].to_vec();
                let x = Nvfp4 { codes: part(&q.codes, 1), scales: part(&q.scales, 16), g: 1.0 };
                let (got, want) = (dot_nvfp4(&part(&codes, 1), &part(&scales, 16), &x, 1.0), (at..at + 64).map(term));
                let (got, want) = (f64::from(got), want.sum::<f64>());
                assert!(got.abs() <= want.abs() && (got - want).abs() < want.abs() * 2f64.powi(-23), "{got} {want}");
            }
        }
        let e4: Vec<u8> = (0..k).map(|_| (r.word() % 0xff) as u8 & 0xfe).collect();
        let ue: Vec<u8> = (0..k / 32).map(|_| 120 + (r.word() % 8) as u8).collect();
        let got = dot_mxfp8(&e4, &ue, &m, 1.0);
        let terms = (0..k).map(|i| {
            f64::from(e4m3(e4[i])) * ue8m0(ue[i / 32]) * f64::from(e4m3(m.codes[i])) * ue8m0(m.scales[i / 32])
        });
        let (want, size) = terms.fold((0.0, 0.0), |(s, a), t| (s + t, a + t.abs()));
        assert!((f64::from(got) - want).abs() <= 1e-5 * size, "{got} {want}");
    }

    #[test]
    fn situ_is_the_activation_to_a_few_parts_in_a_million() {
        let (beta, lb) = (4.0f32, 25.0f32);
        let mut r = Numbers::new(11);
        for _ in 0..100_000 {
            let (g, u) = (40.0 * r.float(1.0), 40.0 * r.float(1.0));
            let (gd, ud, bd, ld) = (f64::from(g), f64::from(u), f64::from(beta), f64::from(lb));
            let want = bd * (gd / bd).tanh() / (1.0 + (-gd).exp()) * ld * (ud / ld).tanh();
            let got = f64::from(situ(g, u, beta, lb));
            assert!((got - want).abs() <= 4e-6 * want.abs() + 1e-30, "{g} {u}: {got} {want}");
        }
    }
}
