//! The attention of a token to the keys of a slot of full attention that the GPU's window has moved past, which the
//! host holds: blocks of 1024 positions' rows of the slot's 8 kv heads' 128 f16 values, of K and of V, each kv head's
//! values of each row of a block a head's after another's, so that a head's keys are a run, the block's last position's
//! row first. [`partials`] keeps the softmax of each block's keys, of each kv head's 3 query heads: the most score `m`,
//! the sum `l` of `e^(s - m)`, and the sum of the values weighed so, which the GPU merges, a block after another.
//!
//! A block's softmax is the same bits on each route, of a token here and of a batch's by the GPU's `far`, whichever
//! thread takes it and however many there are. Of its rows, 128 at a time, a key's score is the sum of 8 lanes of
//! `fma`s from +0, lane `a` of dimensions `8 i + a`, i up, added as `((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7))`, of the
//! query times the scale, less the sink. What the softmax had is times `e^(m - m')`, `m'` the most score with the 128's;
//! each key's weight, `e^(s - m')`, is 0 of a key that the token does not take; `l` takes the sum of the weights, of 8
//! lanes so, and each value's sum the weighed values in the rows' order, by `fma`. The exps are [`kernels::exps`]'s.

use kernite_cpu::{Error, Grid, Items, Rows, launch};

/// The f16 values of a row of K or V: 8 kv heads of 128.
const ROW: usize = 1024;
/// The rows of a block, whose values are those of each kv head in turn: its 128 of each row, a row after another.
pub const BLOCK: usize = 1024;
/// The floats of the softmax of a kv head's 3 query heads: their most scores, their sums, and their values' sums.
pub const STATE: usize = 6 + 3 * 128;
/// The rows that a softmax takes at a time.
const CHUNK: usize = 128;

/// The most score of no key, as the GPU has it.
const NONE: f32 = -1.0e30;

/// The softmax of a token's query heads, `q` `[24][128]`, over the keys and values `k` and `v`, `[blocks][8][BLOCK]
/// [128]` and a row of 1024 after them, of each of `blocks`, a block and the first of its rows that the token takes, on
/// the threads of `grid`: into `out`, `[blocks][8][STATE]`, of each kv head its 3 query heads' most scores, -1e30
/// where the token takes no key, their sums, 0 there, and their sums of 128 values. Head `h`'s score of a key is
/// `scale q[h] . k - sinks[h]`, as the module has it.
pub fn partials(
    grid: Grid<'_>,
    q: &[f32],
    sinks: &[f32],
    scale: f32,
    [k, v]: [&[u16]; 2],
    blocks: &[(usize, usize)],
    out: &mut [f32],
) -> Result<(), Error> {
    assert!(q.len() == 24 * 128 && sinks.len() == 24, "{} queries' floats and {} sinks", q.len(), sinks.len());
    let held = k.len().min(v.len()).saturating_sub(ROW) / ROW / BLOCK;
    assert!(blocks.iter().all(|&(b, _)| b < held), "a block past the {held} there are");
    assert!(out.len() == 8 * blocks.len() * STATE, "{} floats for {} blocks", out.len(), blocks.len());
    let q: Vec<f32> = q.iter().map(|x| x * scale).collect();
    let items = Items::new(8 * blocks.len(), Rows::new(out, STATE).by_rows(1));
    launch(grid, |_| {
        for (i, mut state) in &items {
            let (g, (b, from)) = (i % 8, blocks[i / 8]);
            let Some(Ok(state)) = state.row_mut(i).map(<&mut [f32; STATE]>::try_from) else { continue };
            // The kv head's 128 values of each row of the block, and of V the 96 after, which its last 32 dimensions'
            // are as many from.
            let at = (b * 8 + g) * BLOCK * 128..(b * 8 + g + 1) * BLOCK * 128;
            block(&q[g * 384..][..384], &sinks[3 * g..][..3], &k[at.clone()], &v[at.start..at.end + 96], from, state);
        }
    })
}

/// The softmax of a kv head's 3 query heads `q`, `[3][128]`, less their `sinks`, over the rows from `from` on of a
/// block, whose keys `k` are `[BLOCK][128]`, and whose values `v` are so and 96 after, into `state`.
fn block(q: &[f32], sinks: &[f32], k: &[u16], v: &[u16], from: usize, state: &mut [f32; STATE]) {
    let (ml, acc) = state.split_at_mut(6);
    ml[..3].fill(NONE);
    ml[3..].fill(0.0);
    acc.fill(0.0);
    let (m, l) = ml.split_at_mut(3);
    let mut s = [0.0; 3 * CHUNK];
    for first in (from / CHUNK * CHUNK..BLOCK).step_by(CHUNK) {
        let none = from.saturating_sub(first);
        kernels::scores(q, &k[first * 128..][..CHUNK * 128], &mut s);
        let rows = s.as_chunks_mut::<CHUNK>().0.iter_mut().zip(acc.as_chunks_mut::<128>().0);
        for (((s, acc), &sink), (m, l)) in rows.zip(sinks).zip(m.iter_mut().zip(l.iter_mut())) {
            s.iter_mut().for_each(|x| *x -= sink);
            let most = s[none..].iter().copied().fold(*m, f32::max);
            // What the softmax had, at the new most score.
            let mut alpha = [*m; 8];
            kernels::exps(&mut alpha, most);
            *m = most;
            acc.iter_mut().for_each(|x| *x *= alpha[0]);
            kernels::exps(s, most);
            s[..none].fill(0.0);
            let mut lanes = [0.0f32; 8];
            for p in s.as_chunks::<8>().0 {
                lanes.iter_mut().zip(p).for_each(|(a, p)| *a += p);
            }
            let [a, b, c, d, e, f, g, h] = lanes;
            *l = *l * alpha[0] + (((a + b) + (c + d)) + ((e + f) + (g + h)));
        }
        for d in (0..128).step_by(32) {
            kernels::weigh(&s, &v[first * 128 + d..][..CHUNK * 128], &mut acc[d..]);
        }
    }
}

#[kernite_macros::kernels]
mod kernels {
    /// `e^x` in each lane of `x`, into `x`, for x in -87 to 88, by Cephes' expf as `situ`'s `em1` has it: `x = n ln 2 +
    /// r`, `e^r = 1 + r + r^2 p(r)`, and `e^x = e^r 2^n`; `n`, `r` and `y` are scratch.
    fn exp(x: ymm, n: ymm, r: ymm, y: ymm) {
        vmulps(n, x, [[std::f32::consts::LOG2_E; 8]]);
        vroundps(n, n, 8);
        vmovaps(r, x);
        vfnmadd231ps(r, n, [[0.693_359_4f32; 8]]);
        vfnmadd231ps(r, n, [[-2.121_944_4e-4f32; 8]]);
        vmovaps(y, [[1.987_569_1e-4f32; 8]]);
        for c in [1.398_2e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
            vfmadd213ps(y, r, [[c; 8]]);
        }
        vmulps(x, r, r);
        vfmadd213ps(y, x, r);
        vcvtps2dq(n, n);
        vpaddd(n, n, [[127i32; 8]]);
        vpslld(n, n, 23);
        vfmadd231ps(n, y, n);
        vmovaps(x, n);
    }

    /// The scores of keys: `s[128 j + i]`, query `j` of `q`, `[3][128]`, times key `i`, f16 values `128 i` to `128 i +
    /// 127` of `k`: 128 keys at most, as many whole fours as `k` has rows of 128.
    ///
    /// Four keys at a time, whose 12 sums stay in registers with the queries' 3 vectors of each 8 dimensions, so that
    /// the loads of 4 rows are in flight at once and no sum waits for its last.
    pub extern "sysv64" fn scores(q: &[f32], k: &[u16], s: &mut [f32]) {
        let (i, e, end): (gpr, gpr, gpr);
        let t: ymm;
        let b: [ymm; 3];
        let a: [ymm; 12];
        cmp(q.len, 384);
        jb(done);
        zero(i);
        zero(e);
        label(four);
        lea(end, [i + 260]);
        cmp(end, s.len);
        ja(done);
        lea(end, [e + 512]);
        cmp(end, k.len);
        ja(done);
        for x in a {
            zero(x);
        }
        for d in 0..16 {
            for j in 0..3 {
                vmovups(b[j], [q + 512 * j + 32 * d]);
            }
            for n in 0..4 {
                vcvtph2ps(t, [k + e * 2 + 256 * n + 16 * d]);
                for j in 0..3 {
                    vfmadd231ps(a[4 * j + n], b[j], t);
                }
            }
        }
        // Of each query, the 4 keys' sums: pairs, then quads, of each half, and then the halves.
        for j in 0..3 {
            vhaddps(a[4 * j], a[4 * j], a[4 * j + 1]);
            vhaddps(a[4 * j + 2], a[4 * j + 2], a[4 * j + 3]);
            vhaddps(a[4 * j], a[4 * j], a[4 * j + 2]);
            vextractf128(t.xmm, a[4 * j], 1);
            vaddps(a[4 * j].xmm, a[4 * j].xmm, t.xmm);
            vmovups([s + i * 4 + 512 * j], a[4 * j].xmm);
        }
        add(i, 4);
        add(e, 512);
        jmp(four);
        label(done);
    }

    /// `e^(x - m)` of each float `x` of `s`, in place, 8 at a time, as many as `s` has; an exponent under -87 as -87.
    pub extern "sysv64" fn exps(s: &mut [f32], m: f32) {
        let (i, end): (gpr, gpr);
        let (mm, x, n, r, y): (ymm, ymm, ymm, ymm, ymm);
        vbroadcastss(mm, m);
        zero(i);
        label(each);
        lea(end, [i + 8]);
        cmp(end, s.len);
        ja(done);
        vmovups(x, [s + i * 4]);
        vsubps(x, x, mm);
        vmaxps(x, x, [[-87.0f32; 8]]);
        exp(x, n, r, y);
        vmovups([s + i * 4], x);
        add(i, 8);
        jmp(each);
        label(done);
    }

    /// `acc[128 j + d] += sum p[128 j + i] v_i[d]` of query `j` of 3 and dimension `d` of 32, of each value `i` of
    /// `v`, the first 32 f16 values of its elements `128 i` to `128 i + 127`: 128 at most, as many as `v` has rows of
    /// 128. `acc` has 288 floats at least.
    ///
    /// The 12 vectors of the sums stay in registers, and each value's 3 weights are broadcast once.
    pub extern "sysv64" fn weigh(p: &[f32], v: &[u16], acc: &mut [f32]) {
        let (i, e, end): (gpr, gpr, gpr);
        let t: ymm;
        let b: [ymm; 3];
        let a: [ymm; 12];
        cmp(acc.len, 288);
        jb(done);
        for j in 0..3 {
            for c in 0..4 {
                vmovups(a[4 * j + c], [acc + 512 * j + 32 * c]);
            }
        }
        zero(i);
        zero(e);
        label(key);
        lea(end, [i + 257]);
        cmp(end, p.len);
        ja(stored);
        lea(end, [e + 128]);
        cmp(end, v.len);
        ja(stored);
        for j in 0..3 {
            vbroadcastss(b[j], [p + i * 4 + 512 * j]);
        }
        for c in 0..4 {
            vcvtph2ps(t, [v + e * 2 + 16 * c]);
            for j in 0..3 {
                vfmadd231ps(a[4 * j + c], b[j], t);
            }
        }
        add(i, 1);
        add(e, 128);
        jmp(key);
        label(stored);
        for j in 0..3 {
            for c in 0..4 {
                vmovups([acc + 512 * j + 32 * c], a[4 * j + c]);
            }
        }
        label(done);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// The f16 of `x`, rounded to nearest, for the values the test makes.
    fn half(x: f32) -> u16 {
        let bits = x.to_bits();
        let (sign, exp, man) = ((bits >> 16) & 0x8000, ((bits >> 23) & 0xff) as i32 - 127 + 15, bits & 0x7f_ffff);
        if exp <= 0 {
            return sign as u16;
        }
        let rounded = (man + 0x1000) >> 13;
        (sign | (((exp as u32) << 10) + rounded)) as u16
    }

    /// The value of f16 `h`, of normal numbers and 0.
    fn value(h: u16) -> f32 {
        let (sign, exp, man) = (u32::from(h & 0x8000) << 16, u32::from((h >> 10) & 0x1f), u32::from(h & 0x3ff));
        if exp == 0 {
            return 0.0;
        }
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (man << 13))
    }

    /// The partials of two blocks of 3, of the first all rows but some and of the second all, are each head's softmax
    /// over the rows, in f64, and the same bits of 1 thread as of 3; and of a block that no row is taken of, none.
    #[test]
    fn the_partials_are_the_softmax_of_each_blocks_keys() {
        let mut seed = 11u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as u32 % 2000) as f32 / 1000.0 - 1.0
        };
        let (k, v): (Vec<u16>, Vec<u16>) = (0..(3 * BLOCK + 1) * ROW).map(|_| (half(next()), half(next()))).unzip();
        // Value `d` of kv head `g` of row `r` of block `b`.
        let at = |b: usize, r: usize, g: usize, d: usize| ((b * 8 + g) * BLOCK + r) * 128 + d;
        let q: Vec<f32> = (0..24 * 128).map(|_| next()).collect();
        let sinks: Vec<f32> = (0..24).map(|_| next()).collect();
        let blocks = [(2, 300), (0, 0), (1, BLOCK)];
        let scale = 0.25;
        let outs = [1, 3].map(|threads| {
            let mut out = vec![f32::NAN; blocks.len() * 8 * STATE];
            let grid = Grid::new(1, threads).spin(Duration::from_millis(1));
            partials(grid, &q, &sinks, scale, [&k, &v], &blocks, &mut out).unwrap();
            out
        });
        let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&outs[0]), bits(&outs[1]));
        for (state, (i, h)) in
            (0..3 * 24).map(|i| (i / 24, i % 24)).map(|(i, h)| (&outs[0][(8 * i + h / 3) * STATE..], (i, h)))
        {
            let ((b, from), (g, j)) = (blocks[i], (h / 3, h % 3));
            let score = |r: usize| -> f64 {
                let dot: f64 = (0..128).map(|d| f64::from(q[h * 128 + d]) * f64::from(value(k[at(b, r, g, d)]))).sum();
                f64::from(scale) * dot - f64::from(sinks[h])
            };
            let (m, l, acc) = (f64::from(state[j]), f64::from(state[3 + j]), &state[6 + 128 * j..][..128]);
            if from == BLOCK {
                assert!(state[j] == NONE && l == 0.0 && acc.iter().all(|&x| x == 0.0), "head {h} of no row");
                continue;
            }
            let most = (from..BLOCK).map(score).fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = (from..BLOCK).map(|r| (score(r) - most).exp()).sum();
            // The partials' sum at the reference's most score.
            let l_at = l * (m - most).exp();
            assert!((l_at - sum).abs() <= 1e-4 * sum, "block {b} head {h}: sum {l_at} for {sum}");
            for d in 0..128 {
                let want: f64 =
                    (from..BLOCK).map(|r| (score(r) - most).exp() * f64::from(value(v[at(b, r, g, d)]))).sum::<f64>()
                        / sum;
                let got = f64::from(acc[d]) * (m - most).exp() / l_at;
                assert!((got - want).abs() <= 1e-4, "block {b} head {h} dimension {d}: {got} for {want}");
            }
        }
    }
}
