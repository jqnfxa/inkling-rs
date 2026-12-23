//! MXFP8 matrices. The checkpoint keeps a row's E4M3 codes in order, a byte each, and a UE8M0 scale, `2^(s - 127)`, for
//! each block of 32.
//!
//! The layout keeps 8 rows together, a block of 32 values of each in 264 bytes, as [`lay`] says, and a token's
//! activations, quantized, as floats with their exponents beside them, as [`input`] says. [`rows`] adds the products of
//! a block as whole numbers, each cut as the tensor cores cut it, and the blocks' sums, each rounded toward 0 to an f32,
//! in one chain.

/// The value of E4M3 code `c`: the sign `c & 0x80`, and the magnitude `2^(e - 7) (1 + m / 8)`, or `m 2^-9` where `e` is
/// 0.
pub fn e4m3(c: u8) -> f32 {
    let (e, m) = (i32::from(c >> 3 & 15), f32::from(c & 7));
    let v = if e == 0 { m * 2f32.powi(-9) } else { 2f32.powi(e - 7) * (1.0 + m / 8.0) };
    if c & 0x80 == 0 { v } else { -v }
}

/// The bytes of a block of 32 values of 8 rows in the layout: 256 of codes and the rows' 8 scales.
pub const LAID: usize = 264;

/// The bytes of a block of 32 values of a token's activations in the layout: the values, floats; a byte of each, the
/// exponent `e` of its code's value `m 2^(e - 9)`, `m` whole, 0 of the codes below 2^-5, times 8; and the block's scale
/// `s`, a dword.
pub const INPUT: usize = 164;

/// Rows of `k` values, a multiple of 128, 8 rows at a time, in the layout, into `out` `[rows / 8][k / 32][264]`,
/// from the checkpoint's `codes` and `scales` of them: of each block of 8 rows, its 256 bytes of codes in chunks of 4
/// values, in which byte `8 u + j` of chunk `c` is row `j`'s value `4 c + u`, then the rows' scales.
pub(crate) fn lay(codes: &[u8], scales: &[u8], k: usize, out: &mut [u8]) {
    let (blocks, rows) = (k / 32, scales.len() / (k / 32));
    assert!(k.is_multiple_of(128) && rows.is_multiple_of(8) && codes.len() == rows * k);
    assert!(out.len() == rows / 8 * blocks * LAID, "{} bytes for {rows} rows of {k}", out.len());
    for (i, o) in out.as_chunks_mut::<LAID>().0.iter_mut().enumerate() {
        let (group, b) = (i / blocks, i % blocks);
        for j in 0..8 {
            let r = 8 * group + j;
            for v in 0..32 {
                o[32 * (v / 4) + 8 * (v % 4) + j] = codes[r * k + 32 * b + v];
            }
            o[256 + j] = scales[r * blocks + b];
        }
    }
}

/// A token's activations of MXFP8, an E4M3 a value and a UE8M0 scale of each 32, in the layout, into `out`
/// `[codes.len() / 32][164]`.
pub fn input(codes: &[u8], scales: &[u8], out: &mut [u8]) {
    assert!(codes.len() == 32 * scales.len() && out.len() == INPUT * scales.len(), "{} codes", codes.len());
    for ((c, &s), o) in codes.as_chunks::<32>().0.iter().zip(scales).zip(out.as_chunks_mut::<INPUT>().0) {
        for (v, &c) in c.iter().enumerate() {
            o[4 * v..][..4].copy_from_slice(&e4m3(c).to_le_bytes());
            o[128 + v] = 8 * (c >> 3 & 15).saturating_sub(1);
        }
        o[160..].copy_from_slice(&u32::from(s).to_le_bytes());
    }
}

/// The sums of the products of rows in the layout, `w` from [`lay`], and `np` tokens, 1, 2 or 4, of
/// [`input`] or [`quantize::mxfp8`](crate::quantize::mxfp8) each, as [`interleave`](crate::interleave) puts them in
/// `x`, into `y` `[rows / 8][np][8]`, as `ik_model::numerics` adds them: as many rows as `y` has room for, of as many
/// blocks as `x` holds, while `w` has them.
pub(crate) fn rows(w: &[u8], x: &[u8], y: &mut [f32], np: usize) {
    match np {
        1 => kernels::rows::<1>(w, x, y),
        2 => kernels::rows::<2>(w, x, y),
        4 => kernels::rows::<4>(w, x, y),
        _ => panic!("the product takes 1, 2 or 4 tokens, not {np}"),
    }
}

#[kernite_macros::kernels]
mod kernels {
    /// The rows of a matrix in the layout, `w` `[rows / 8][blocks][264]`, times the activations of `NP` tokens in
    /// theirs, `x` `[blocks][NP][164]`, into `y` `[rows / 8][NP][8]`, as `ik_model::numerics` adds them: as many rows
    /// as `y` has room for, each of as many blocks as `x` holds, while `w` has them, in steps of 4 blocks.
    ///
    /// A chunk of 32 bytes of codes is 4 values of the 8 rows, value `v`'s in bytes `8 v` on. Of each token, the
    /// greatest sum `E` of the exponents of a row's code and the token's, over the block, says where its products are
    /// cut, at `2^c` of 2^-18, `c = E - 19`, or 0 where that is less. A code with no sign is 8 times its exponent and 1,
    /// and its mantissa, so the greatest sum of those and 8 times the token's exponents is `E`'s, past 3 bits; one below
    /// 2^-6 has no 1 more, and is of no cut. Then each value of the 8 rows, as the high byte of an f16 shifted right by
    /// one with its sign and its second bit cleared, its value times 2^-8, which `vcvtph2ps` makes floats, its exponent
    /// `26 - c` more, times the token's, 8 significant bits, is the product in the cut's units, which `vcvttps2dq` cuts
    /// toward 0; of a 0, that exponent makes a number of some 2^-101, whose products are cut to 0 as well. They are below
    /// 2^27, and add as dwords, 16 at a time. The block's sum, exact as a double, its bits past an f32's cut, times
    /// `2^(c - 18)` and the two scales, adds to the row's sum.
    ///
    /// The f16s go through memory: `vcvtph2ps` of a register takes the one port that shuffles, of memory it does not.
    #[instances(1, 2, 4)]
    pub extern "sysv64" fn rows<const NP: usize>(w: &[u8], x: &[u8], y: &mut [f32]) {
        let (i, k, r, end): (gpr, gpr, gpr, gpr);
        let (m, t, f): (ymm, ymm, ymm);
        let (acc, unit, ends): ([ymm; NP], [ymm; NP], [ymm; 2]);
        let cuts: local<[u32; 32], 32>;
        let half: local<[u32; 32], 32>;
        let sums: local<[f32; 32], 32>;
        let halves: local<[u16; 32], 32>;
        zero(i);
        zero(r);
        label(group);
        lea(end, [r + 8 * NP]);
        cmp(end, y.len);
        ja(done);
        vxorps(m, m, m);
        for p in 0..NP {
            vmovaps([sums + 32 * p], m);
        }
        zero(k);
        label(step);
        lea(end, [k + 656 * NP]);
        cmp(end, x.len);
        ja(stored);
        lea(end, [i + 1056]);
        cmp(end, w.len);
        ja(done);
        for u in 0..4 {
            note("the greatest exponent of a product of each row, and the cut");
            for p in 0..NP {
                vpxor(acc[p], acc[p], acc[p]);
            }
            for c in 0..8 {
                vmovdqu(m, [[0x7fu8; 32]]);
                vpand(m, m, [w + i + 264 * u + 32 * c]);
                if c % 2 == 0 {
                    prefetcht0([w + i + 264 * u + 32 * c + 1024]);
                }
                for p in 0..NP {
                    vpbroadcastd(t, [x + k + 164 * (NP * u + p) + 128 + 4 * c]);
                    vpshufb(
                        t,
                        t,
                        [[
                            0u8, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
                            3, 3,
                        ]],
                    );
                    vpaddb(t, t, m);
                    vpmaxub(acc[p], acc[p], t);
                }
            }
            for p in 0..NP {
                vextracti128(t.xmm, acc[p], 1);
                vpmaxub(t.xmm, t.xmm, acc[p].xmm);
                vpsrldq(m.xmm, t.xmm, 8);
                vpmaxub(t.xmm, t.xmm, m.xmm);
                vpmovzxbd(t, t.xmm);
                vpsrld(t, t, 3);
                vpsubd(t, t, [[20u32; 8]]);
                vpxor(m, m, m);
                vpmaxsd(t, t, m);
                vmovdqa([cuts + 32 * p], t);
                vmovdqu(m, [[26u32; 8]]);
                vpsubd(m, m, t);
                vpslld(unit[p], m, 23);
            }
            for h in 0..2 {
                for p in 0..NP {
                    vpxor(acc[p], acc[p], acc[p]);
                }
                for c in 4 * h..4 * h + 4 {
                    note("a chunk of 4 values of the 8 rows, as f16s: the low bytes of each lane, then the high ones");
                    vmovdqu(m, [w + i + 264 * u + 32 * c]);
                    vpunpcklbw(ends[0], m, m);
                    vpunpckhbw(ends[1], m, m);
                    vpsraw(ends[0], ends[0], 1);
                    vpand(ends[0], ends[0], [[0xbf80u16; 16]]);
                    vpsraw(ends[1], ends[1], 1);
                    vpand(ends[1], ends[1], [[0xbf80u16; 16]]);
                    vmovdqa([halves], ends[0]);
                    vmovdqa([halves + 32], ends[1]);
                    for v in 0..4 {
                        // Value `v` of the 4: the low lane of the first, of the second, then their high lanes.
                        vcvtph2ps(f, [halves + 32 * (v % 2) + 16 * (v / 2)]);
                        for p in 0..NP {
                            vpaddd(t, f, unit[p]);
                            vbroadcastss(m, [x + k + 164 * (NP * u + p) + 4 * (4 * c + v)]);
                            vmulps(t, t, m);
                            vcvttps2dq(t, t);
                            vpaddd(acc[p], acc[p], t);
                        }
                    }
                }
                if h == 0 {
                    for p in 0..NP {
                        vmovdqa([half + 32 * p], acc[p]);
                    }
                }
            }
            note("each token's sum of the block, a double, cut to an f32, times 2^(c - 18) and the scales");
            for p in 0..NP {
                vpmovzxbd(f, [w + i + 264 * u + 256]);
                vpaddd(f, f, [cuts + 32 * p]);
                vpbroadcastd(t, [x + k + 164 * (NP * u + p) + 160]);
                vpaddd(f, f, t);
                vpaddd(f, f, [[1023u32 - 254 - 18; 8]]);
                for q in 0..2 {
                    if q == 0 {
                        vcvtdq2pd(ends[q], acc[p].xmm);
                        vpmovzxdq(m, f.xmm);
                    } else {
                        vextracti128(t.xmm, acc[p], 1);
                        vcvtdq2pd(ends[q], t.xmm);
                        vextracti128(m.xmm, f, 1);
                        vpmovzxdq(m, m.xmm);
                    }
                    vcvtdq2pd(t, [half + 32 * p + 16 * q]);
                    vaddpd(ends[q], ends[q], t);
                    vpsllq(m, m, 52);
                    vmulpd(ends[q], ends[q], m);
                    vandpd(ends[q], ends[q], [[!0x1fff_ffffu64; 4]]);
                    vcvtpd2ps(ends[q].xmm, ends[q]);
                }
                vinsertf128(ends[0], ends[0], ends[1].xmm, 1);
                vaddps(ends[0], ends[0], [sums + 32 * p]);
                vmovaps([sums + 32 * p], ends[0]);
            }
        }
        add(i, 1056);
        add(k, 656 * NP);
        jmp(step);
        label(stored);
        for p in 0..NP {
            vmovaps(f, [sums + 32 * p]);
            vmovups([y + r * 4 + 32 * p], f);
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

    /// The quantizer gives what `ik_model::numerics` quantizes a token to, and the products of rows in the
    /// layout and 1, 2 and 4 tokens, each by [`input`] of `numerics`' codes, are `numerics`' bit for bit; of rows of
    /// scales from 2^-27 to 2^27, the subnormal codes among them, and tokens of blocks of 2^-20 to 2^20, of 0 and of
    /// values in the octaves next to the scales' edges.
    #[test]
    fn rows_are_the_numerics_products() {
        use ik_model::numerics;
        let (count, k) = (24, 2304);
        let codes: Vec<u8> = bytes(11, count * k).iter().map(|&c| if c & 0x7f == 0x7f { 0x7e } else { c }).collect();
        let scales: Vec<u8> = bytes(12, count * k / 32).iter().map(|s| 100 + s % 55).collect();
        let mut w = vec![0; count / 8 * k / 32 * LAID];
        lay(&codes, &scales, k, &mut w);
        let tokens: Vec<Vec<f32>> = (0..4)
            .map(|t| {
                let f = crate::tests::floats(13 + t, k);
                f.iter()
                    .enumerate()
                    .map(|(i, v)| if i / 32 % 7 == 3 { 0.0 } else { v * 2f32.powi((i / 32) as i32 % 41 - 20) })
                    .collect()
            })
            .collect();
        let mut ins = vec![];
        for (t, f) in tokens.iter().enumerate() {
            let q = numerics::mxfp8(f);
            let (mut got, mut want) = (vec![0; k / 32 * INPUT], vec![0; k / 32 * INPUT]);
            crate::quantize::mxfp8(f, &mut got);
            input(&q.codes, &q.scales, &mut want);
            assert!(got == want, "token {t}");
            ins.push((q, got));
        }
        for np in [1, 2, 4] {
            let given: Vec<&[u8]> = ins[..np].iter().map(|(_, x)| x.as_slice()).collect();
            let mut x = vec![0; k / 32 * np * INPUT];
            crate::interleave(&given, INPUT, &mut x);
            let mut y = vec![f32::NAN; count * np];
            rows(&w, &x, &mut y, np);
            for r in 0..count {
                for (t, (q, _)) in ins[..np].iter().enumerate() {
                    let want = numerics::dot_mxfp8(&codes[r * k..][..k], &scales[r * k / 32..][..k / 32], q, 1.0);
                    let got = y[(r / 8 * np + t) * 8 + r % 8];
                    assert_eq!(got.to_bits(), want.to_bits(), "np {np} row {r} token {t}: {got} {want}");
                }
            }
        }
    }
}
