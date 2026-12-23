//! NVFP4 matrices. The checkpoint keeps a row in blocks of 16 values: a block's E2M1 codes in 8 bytes, value `2 b` in
//! the low nibble of byte `b`, and its E4M3 scale in a byte of its own; the expert's factor multiplies them all.
//!
//! The layout keeps 8 rows together, a block of 16 values of each in 72 bytes, as [`lay`] says, and a token's
//! activations, quantized, a block in 40 bytes, as [`input`] says: of each, the scale as a whole mantissa and an
//! exponent, so that the products of a block's values are whole numbers, and their sum, shifted by the exponents, the
//! block's term exactly, a whole number of 2^-20s. [`rows`] adds the terms of each 4 blocks exactly, in an `i64`, and
//! those, each rounded toward 0 to an f32, in one chain.

/// The bytes of a block of 16 values of 8 rows in the layout: 64 of codes and the rows' 8 scales.
pub const LAID: usize = 72;

/// The bytes of a block of 16 values of a token's activations in the layout: the magnitudes of the codes'
/// values times 2 times the block's scale's whole mantissa, and the values times 2, bytes each, and the exponent `x` of
/// [`whole`], a `u64`.
pub const INPUT: usize = 40;

/// E4M3 `s`, of no sign, as its whole mantissa `M`, at most 15, in the low nibble, and its exponent `e` in the high
/// one: `M 2^(e - 10)`, or `M 2^-9` where `e` is 0 and `M` below 8, `M 2^(x - 9)` of `x = e - M / 8`. The GPU makes the
/// code of it again by bits alone.
pub fn whole(s: u8) -> u8 {
    let (e, m) = (s >> 3 & 15, s & 7);
    if e == 0 { m } else { (8 + m) | e << 4 }
}

/// Rows of `k` values, a multiple of 64, 8 rows at a time, in the layout, into `out` `[rows / 8][k / 16][72]`,
/// from the checkpoint's `codes` and `scales` of them: of each block of 8 rows, its 64 bytes of codes as two halves
/// of 32, in which byte `4 j + v` has row `j`'s value `8 h + v` in its low nibble and `8 h + 4 + v` in its high one,
/// so that a half's low nibbles are one quad of each row's values and its high ones the next; then the rows' scales,
/// of no sign, as [`whole`] has them.
pub(crate) fn lay(codes: &[u8], scales: &[u8], k: usize, out: &mut [u8]) {
    let (blocks, rows) = (k / 16, scales.len() / (k / 16));
    assert!(k.is_multiple_of(64) && rows.is_multiple_of(8) && codes.len() == rows * k / 2);
    assert!(out.len() == rows / 8 * blocks * LAID, "{} bytes for {rows} rows of {k}", out.len());
    for (i, o) in out.as_chunks_mut::<LAID>().0.iter_mut().enumerate() {
        let (group, b) = (i / blocks, i % blocks);
        for j in 0..8 {
            let r = 8 * group + j;
            let code = |v: usize| codes[(r * k + 16 * b + v) / 2] >> (4 * (v % 2)) & 15;
            for h in 0..2 {
                for v in 0..4 {
                    o[32 * h + 4 * j + v] = code(8 * h + v) | code(8 * h + 4 + v) << 4;
                }
            }
            o[64 + j] = whole(scales[r * blocks + b] & 0x7f);
        }
    }
}

/// A block of 16 activations of a token in the layout, of their E2M1 `codes` and their E4M3 `scale`.
fn block(codes: &[u8], scale: u8, out: &mut [u8; INPUT]) {
    let doubled = |c: u8| [0i8, 1, 2, 3, 4, 6, 8, 12][usize::from(c & 7)] * if c & 8 == 0 { 1 } else { -1 };
    let s = whole(scale & 0x7f);
    for (v, &c) in codes.iter().enumerate() {
        let d = doubled(c);
        (out[v], out[16 + v]) = (d.unsigned_abs() * (s & 15), d as u8);
    }
    out[32..].copy_from_slice(&u64::from((s >> 4) - (s >> 3 & 1)).to_le_bytes());
}

/// A token's activations of NVFP4, a code a value and an E4M3 scale of each 16, in the layout, into `out`
/// `[codes.len() / 16][40]`.
pub fn input(codes: &[u8], scales: &[u8], out: &mut [u8]) {
    assert!(codes.len() == 16 * scales.len() && out.len() == INPUT * scales.len(), "{} codes", codes.len());
    for ((c, &s), o) in codes.as_chunks::<16>().0.iter().zip(scales).zip(out.as_chunks_mut::<INPUT>().0) {
        block(c, s, o);
    }
}

/// The sums of the products of rows in the layout, `w` from [`lay`], and `np` tokens, 1, 2 or 4, of
/// [`input`] or [`quantize::nvfp4`](crate::quantize::nvfp4) each, as [`interleave`](crate::interleave) puts them in
/// `x`, into `y` `[rows / 8][np][8]`, in 2^-20s, as `ik_model::numerics` adds them: as many rows as `y` has room for,
/// of as many blocks as `x` holds, while `w` has them. `numerics`' product of a row and a token is a sum's [`value`].
pub(crate) fn rows(w: &[u8], x: &[u8], y: &mut [f32], np: usize) {
    match np {
        1 => kernels::rows::<1>(w, x, y),
        2 => kernels::rows::<2>(w, x, y),
        4 => kernels::rows::<4>(w, x, y),
        _ => panic!("the product takes 1, 2 or 4 tokens, not {np}"),
    }
}

/// The product of a sum of 2^-20s, `sum`, and `scale`, the expert's factor times the token's `g`.
pub fn value(sum: f32, scale: f32) -> f32 {
    sum * 2f32.powi(-20) * scale
}

#[kernite_macros::kernels]
mod kernels {
    /// The rows of a matrix in the layout, `w` `[rows / 8][blocks][72]`, times the activations of `NP` tokens in
    /// theirs, `x` `[blocks][NP][40]`, into `y` `[rows / 8][NP][8]`, in 2^-20s, as `ik_model::numerics` adds them: as
    /// many rows as `y` has room for, each of as many blocks as `x` holds, while `w` has them, in steps of 4 blocks.
    ///
    /// A block's two halves of codes give its 4 quads of values of the 8 rows, a vector a quad, by a table of the
    /// doubled values, bytes. Of each token, its quad's doubled magnitudes times its scale's mantissa, the bytes of a
    /// lane, times the quad of each row signed by the token's values, `vpmaddubsw`, add up as words, at most 17280, to
    /// the rows' block's, which `vpmaddwd` times each row's mantissa makes a dword each: its products' sum times 4
    /// times the two mantissas, below 2^19. Shifted by the two exponents, as qwords, it is the term in 2^-20s, below
    /// 2^47, which adds to the step's sum. That, below 2^51, is a double once `1.5 2^52` as a double is added to its
    /// bits and taken from it; its bits past an f32's cut, which rounds it toward 0, it adds to the row's sum. The
    /// rows' mantissas, exponents and sums wait on the stack, so that 16 registers hold the rest of 4 tokens.
    #[instances(1, 2, 4)]
    pub extern "sysv64" fn rows<const NP: usize>(w: &[u8], x: &[u8], y: &mut [f32]) {
        let (i, k, r, end): (gpr, gpr, gpr, gpr);
        let (xa, t, s, lo): (ymm, ymm, ymm, ymm);
        let q: [ymm; 4];
        let low: [ymm; NP];
        let high: [ymm; NP];
        let rows: local<[u64; 12], 32>;
        let sums: local<[f32; 32], 32>;
        zero(i);
        zero(r);
        label(group);
        lea(end, [r + 8 * NP]);
        cmp(end, y.len);
        ja(done);
        vxorps(t, t, t);
        for p in 0..NP {
            vmovaps([sums + 32 * p], t);
        }
        zero(k);
        label(step);
        lea(end, [k + 160 * NP]);
        cmp(end, x.len);
        ja(stored);
        lea(end, [i + 288]);
        cmp(end, w.len);
        ja(done);
        for j in 0..5 {
            prefetcht0([w + i + 1024 + 64 * j]);
        }
        for p in 0..NP {
            vpxor(low[p], low[p], low[p]);
            vpxor(high[p], high[p], high[p]);
        }
        for u in 0..4 {
            note("the block's 4 quads of values of the 8 rows, doubled, and the rows' mantissas and exponents");
            for h in 0..2 {
                vmovdqu(q[2 * h], [w + i + 72 * u + 32 * h]);
                vpsrlw(q[2 * h + 1], q[2 * h], 4);
                vpand(q[2 * h], q[2 * h], [[0x0fu8; 32]]);
                vpand(q[2 * h + 1], q[2 * h + 1], [[0x0fu8; 32]]);
            }
            vmovdqu(
                t,
                [[
                    0u8, 1, 2, 3, 4, 6, 8, 12, 0, 0xff, 0xfe, 0xfd, 0xfc, 0xfa, 0xf8, 0xf4, 0, 1, 2, 3, 4, 6, 8, 12, 0,
                    0xff, 0xfe, 0xfd, 0xfc, 0xfa, 0xf8, 0xf4,
                ]],
            );
            for j in 0..4 {
                vpshufb(q[j], t, q[j]);
            }
            vpmovzxbd(t, [w + i + 72 * u + 64]);
            vpand(t, t, [[0x0000_000fu32; 8]]);
            vpslld(s, t, 16);
            vpor(t, t, s);
            vmovdqa([rows], t);
            for h in 0..2 {
                vpmovzxbq(t, [w + i + 72 * u + 64 + 4 * h]);
                vpsrlq(s, t, 3);
                vpand(s, s, [[1u64; 4]]);
                vpsrlq(t, t, 4);
                vpsubq(t, t, s);
                vmovdqa([rows + 32 + 32 * h], t);
            }
            for p in 0..NP {
                let at = 40 * (NP * u + p);
                for j in 0..4 {
                    vpbroadcastd(xa, [x + k + at + 4 * j]);
                    vpbroadcastd(t, [x + k + at + 16 + 4 * j]);
                    vpsignb(t, q[j], t);
                    if j == 0 {
                        vpmaddubsw(s, xa, t);
                    } else {
                        vpmaddubsw(t, xa, t);
                        vpaddw(s, s, t);
                    }
                }
                vpmaddwd(s, s, [rows]);
                vpbroadcastq(t, [x + k + at + 32]);
                vpaddq(xa, t, [rows + 32]);
                vpmovsxdq(lo, s.xmm);
                vpsllvq(lo, lo, xa);
                vpaddq(low[p], low[p], lo);
                vpaddq(xa, t, [rows + 64]);
                vextracti128(s.xmm, s, 1);
                vpmovsxdq(s, s.xmm);
                vpsllvq(s, s, xa);
                vpaddq(high[p], high[p], s);
            }
        }
        note("each token's step, cut to an f32, onto its rows' sums");
        vmovdqu(t, [[0x4338_0000_0000_0000u64; 4]]);
        vmovdqu(xa, [[!0x1fff_ffffu64; 4]]);
        for p in 0..NP {
            vpaddq(low[p], low[p], t);
            vpaddq(high[p], high[p], t);
            vsubpd(low[p], low[p], t);
            vsubpd(high[p], high[p], t);
            vandpd(low[p], low[p], xa);
            vandpd(high[p], high[p], xa);
            vcvtpd2ps(lo.xmm, low[p]);
            vcvtpd2ps(s.xmm, high[p]);
            vinsertf128(lo, lo, s.xmm, 1);
            vaddps(lo, lo, [sums + 32 * p]);
            vmovaps([sums + 32 * p], lo);
        }
        add(i, 288);
        add(k, 160 * NP);
        jmp(step);
        label(stored);
        for p in 0..NP {
            vmovaps(t, [sums + 32 * p]);
            vmovups([y + r * 4 + 32 * p], t);
        }
        add(r, 8 * NP);
        jmp(group);
        label(done);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::bytes;

    /// Each row's sums in the layout, times 1, 2 and 4 tokens quantized as `ik_model::numerics` quantizes them,
    /// as values times the factor and `g`, are `numerics`' products bit for bit; of rows of scales over all of E4M3's,
    /// a scale with its sign and blocks of the largest among the least.
    #[test]
    fn rows_are_the_numerics_products() {
        use ik_model::numerics;
        let (count, k) = (24, 2304);
        let codes = bytes(5, count * k / 2);
        let mut scales: Vec<u8> =
            bytes(6, count * k / 16).iter().map(|s| if s % 5 == 0 { 0x7e } else { s % 0x7e }).collect();
        scales[7] = 0x80 | 0x38;
        let mut w = vec![0; count / 8 * k / 16 * LAID];
        lay(&codes, &scales, k, &mut w);
        let row_codes: Vec<u8> = codes.iter().flat_map(|b| [b & 15, b >> 4]).collect();
        let fs: Vec<Vec<f32>> = (0..4).map(|t| crate::quantize::tests::spread(7 + t, k, false)).collect();
        let xs: Vec<numerics::Nvfp4> = fs.iter().map(|f| numerics::nvfp4(f)).collect();
        let ins: Vec<Vec<u8>> = fs
            .iter()
            .map(|f| {
                let mut x = vec![0; k / 16 * INPUT];
                crate::quantize::nvfp4(f, crate::quantize::global(f), &mut x);
                x
            })
            .collect();
        for np in [1, 2, 4] {
            let tokens: Vec<&[u8]> = ins[..np].iter().map(Vec::as_slice).collect();
            let mut x = vec![0; k / 16 * np * INPUT];
            crate::interleave(&tokens, INPUT, &mut x);
            let mut y = vec![f32::NAN; count * np];
            rows(&w, &x, &mut y, np);
            for r in 0..count {
                for (t, q) in xs[..np].iter().enumerate() {
                    let (rc, rs) = (&row_codes[r * k..][..k], &scales[r * k / 16..][..k / 16]);
                    let want = numerics::dot_nvfp4(rc, rs, q, 0.75);
                    let got = value(y[(r / 8 * np + t) * 8 + r % 8], 0.75 * q.g);
                    assert_eq!(got.to_bits(), want.to_bits(), "np {np} row {r} token {t}: {got} {want}");
                }
            }
        }
    }
}
