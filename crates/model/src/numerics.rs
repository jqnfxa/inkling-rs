//! The arithmetic of the routed experts, which every path of the engine follows bit for bit: the GPU's products of a
//! token and of a batch, the NUMA nodes', of any count of tokens, so that a token's logits are the same whichever way
//! the engine gets to them, where its experts are and whatever else it works out at the time.
//!
//! An expert's input is quantized as the checkpoint's training quantized it (`hf_quant_config.json`): to NVFP4, of a
//! global scale `g` of the token's largest magnitude over `6 · 448` and an E4M3 scale for each 16 values, of the two
//! candidates that map the block's largest magnitude to 6 and to 4 the one of the least sum of errors ("four over
//! six", MAE); or to MXFP8, of a UE8M0 scale for each 32, the least that keeps the block within E4M3's 448. So are its
//! activations, of all its pairs at once.
//!
//! A product of a row and a token is then a sum of terms of a block each, the products of its codes times its two
//! scales. Of NVFP4, a term is a whole number of 2^-20s below 2^47, as the doubled values of E2M1 codes are whole and
//! E4M3s whole numbers of 2^-9: the product is the terms' sum, exactly, in an i64, rounded to f32 once, times the
//! factor and `g`, so that the terms add in any order and of any split, the tensor cores' columns' or the CPU's and
//! the GPU's integers. Of MXFP8, a term is its 32 products, exact in f64, times its scales, rounded to f32 once, and
//! the terms add in an order of their own: block `b` to chain `b / 2 mod 2`, each chain in the blocks' order from +0,
//! and the product is the first chain's plus the second's, times its factor. Every other operation rounds to the
//! nearest f32.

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

/// The value of E4M3 `s`: `(1 + m / 8) 2^(e - 7)`, or `m 2^-9` where `e` is 0, with the sign of bit 7.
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

/// The sum of the terms `term(b)` of `blocks` blocks, as the chains add them.
fn chained(blocks: usize, term: impl Fn(usize) -> f32) -> f32 {
    let mut chains = [0f32; 2];
    for b in 0..blocks {
        chains[b / 2 % 2] += term(b);
    }
    chains[0] + chains[1]
}

/// The doubled value of E2M1 code `c`, whole.
fn doubled(c: u8) -> i32 {
    (2.0 * e2m1(c)) as i32
}

/// The product of a row of NVFP4, `codes` a code a value and `scales` an E4M3 of each 16, and a token's row: the sum
/// of the products of their values, exactly, rounded to f32 once, times `factor · g`. Of a block, the codes' doubled
/// products are 4 times its sum and its two scales whole numbers of 2^-9, so that the block's term is a whole number
/// of 2^-20, below 2^47, and a row's sum of 2^24 blocks at most fits an i64.
pub fn dot_nvfp4(codes: &[u8], scales: &[u8], x: &Nvfp4, factor: f32) -> f32 {
    assert!(codes.len() == x.codes.len() && scales.len() == x.scales.len(), "a row and a token of other lengths");
    let term = |b: usize| {
        let s: i32 = (16 * b..16 * b + 16).map(|i| doubled(codes[i]) * doubled(x.codes[i])).sum();
        let t = f64::from(s) * f64::from(e4m3(scales[b] & 0x7f)) * f64::from(e4m3(x.scales[b])) * 2f64.powi(18);
        debug_assert_eq!(t.trunc(), t, "a term is a whole number of 2^-20");
        t as i64
    };
    let sum: i64 = (0..scales.len()).map(term).sum();
    sum as f32 * 2f32.powi(-20) * (factor * x.g)
}

/// The product of a row of MXFP8, `codes` an E4M3 a value and `scales` a UE8M0 of each 32, and a token's row: the
/// chains' sum of the terms, times `factor`.
pub fn dot_mxfp8(codes: &[u8], scales: &[u8], x: &Mxfp8, factor: f32) -> f32 {
    assert!(codes.len() == x.codes.len() && scales.len() == x.scales.len(), "a row and a token of other lengths");
    let value = |c: u8| f64::from(e4m3(c));
    let term = |b: usize| {
        let s: f64 = (32 * b..32 * b + 32).map(|i| value(codes[i]) * value(x.codes[i])).sum();
        (s * ue8m0(scales[b]) * ue8m0(x.scales[b])) as f32
    };
    chained(scales.len(), term) * factor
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

/// An expert's matrices in a format: gate and up rows, a gate and then its up of each pair, and down rows, each the
/// codes, a code a value, and the scales; and of NVFP4, the factor of each.
pub enum Matrices<'a> {
    Nvfp4 { gate_up: (&'a [u8], &'a [u8], f32), down: (&'a [u8], &'a [u8], f32) },
    Mxfp8 { gate_up: (&'a [u8], &'a [u8]), down: (&'a [u8], &'a [u8]) },
}

/// The output of an expert of `n` rows of down and `pairs` pairs for the token's row `x`: its activations of the
/// pairs' gate and up rows, quantized, times down.
pub fn expert(m: &Matrices, x: &[f32], pairs: usize, beta: f32, lb: f32) -> Vec<f32> {
    let n = x.len();
    match m {
        Matrices::Nvfp4 { gate_up: (gc, gs, gf), down: (dc, ds, df) } => {
            let q = nvfp4(x);
            let row = |r: usize| dot_nvfp4(&gc[r * n..][..n], &gs[r * n / 16..][..n / 16], &q, *gf);
            let act: Vec<f32> = (0..pairs).map(|p| situ(row(2 * p), row(2 * p + 1), beta, lb)).collect();
            let a = nvfp4(&act);
            (0..n).map(|r| dot_nvfp4(&dc[r * pairs..][..pairs], &ds[r * pairs / 16..][..pairs / 16], &a, *df)).collect()
        }
        Matrices::Mxfp8 { gate_up: (gc, gs), down: (dc, ds) } => {
            let q = mxfp8(x);
            let row = |r: usize| dot_mxfp8(&gc[r * n..][..n], &gs[r * n / 32..][..n / 32], &q, 1.0);
            let act: Vec<f32> = (0..pairs).map(|p| situ(row(2 * p), row(2 * p + 1), beta, lb)).collect();
            let a = mxfp8(&act);
            (0..n).map(|r| dot_mxfp8(&dc[r * pairs..][..pairs], &ds[r * pairs / 32..][..pairs / 32], &a, 1.0)).collect()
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

    /// The NVFP4 product is the sum of the products of the values, worked out exactly here value by value, rounded to
    /// f32 once, times the factor and `g`, of scales in all of E4M3's range, the largest blocks among the least; the
    /// MXFP8 product is the sum to a few parts in a million of the sum of magnitudes.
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
            let got = dot_nvfp4(&codes, &scales, &q, 0.5);
            let exact: i128 = (0..k)
                .map(|i| {
                    let t = f64::from(e2m1(codes[i]))
                        * f64::from(e4m3(scales[i / 16]))
                        * f64::from(e2m1(q.codes[i]))
                        * f64::from(e4m3(q.scales[i / 16]));
                    (t * 2f64.powi(20)) as i128
                })
                .sum();
            let want = exact as f32 * 2f32.powi(-20) * (0.5 * q.g);
            assert_eq!(got.to_bits(), want.to_bits(), "{got} {want}");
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
