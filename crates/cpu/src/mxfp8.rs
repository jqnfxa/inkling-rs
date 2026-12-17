//! MXFP8 matrices. The checkpoint keeps a row's E4M3 codes in order, a byte each, and a UE8M0 scale, `2^(s - 127)`, for
//! each block of 32.
//!
//! The layout keeps 8 rows together, a block of 32 values of each in 264 bytes, as [`lay`] says, and a token's
//! activations, quantized, as doubles, each value times its block's scale, as [`input`] says. [`rows`] adds the
//! products of a block exactly, in doubles, and the blocks' terms, each rounded to f32 once, in two chains.

/// The value of E4M3 code `c`: the sign `c & 0x80`, and the magnitude `2^(e - 7) (1 + m / 8)`, or `m 2^-9` where `e` is
/// 0.
pub fn e4m3(c: u8) -> f32 {
    let (e, m) = (i32::from(c >> 3 & 15), f32::from(c & 7));
    let v = if e == 0 { m * 2f32.powi(-9) } else { 2f32.powi(e - 7) * (1.0 + m / 8.0) };
    if c & 0x80 == 0 { v } else { -v }
}

/// The bytes of a block of 32 values of 8 rows in the layout: 256 of codes and the rows' 8 scales.
pub const LAID: usize = 264;

/// The bytes of a block of 32 values of a token's activations in the layout: each value times its block's
/// scale, an f64, exactly.
pub const INPUT: usize = 256;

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
/// `[codes.len() / 32][256]`.
pub fn input(codes: &[u8], scales: &[u8], out: &mut [u8]) {
    assert!(codes.len() == 32 * scales.len() && out.len() == INPUT * scales.len(), "{} codes", codes.len());
    for ((c, &s), o) in codes.as_chunks::<32>().0.iter().zip(scales).zip(out.as_chunks_mut::<INPUT>().0) {
        for (&c, o) in c.iter().zip(o.as_chunks_mut::<8>().0) {
            *o = (f64::from(e4m3(c)) * 2f64.powi(i32::from(s) - 127)).to_le_bytes();
        }
    }
}

/// The sums of the products of rows in the layout, `w` from [`lay`], and `np` tokens, 1, 2 or 4, of
/// [`input`] or [`quantize::mxfp8`](crate::quantize::mxfp8) each, as [`interleave`](crate::interleave) puts them in
/// `x`, into `y` `[rows / 8][np][8]`, as `ik_model::numerics` adds them: each block's term exactly, rounded to f32
/// once, to the first of two chains of blocks 0 and 1 of each 4, to the second of 2 and 3, and the second added to the
/// first; as many rows as `y` has room for, of as many blocks as `x` holds, while `w` has them.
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
    /// theirs, `x` `[blocks][NP][256]`, into `y` `[rows / 8][NP][8]`, as `ik_model::numerics` adds them: as many rows
    /// as `y` has room for, each of as many blocks as `x` holds, while `w` has them, in steps of 4 blocks.
    ///
    /// A chunk of 32 bytes of codes is 4 values of the 8 rows: each, as the high byte of an f16 shifted right by one
    /// with its sign and its second bit cleared, its value times 2^-8, which `vcvtph2ps` and `vcvtps2pd` make doubles,
    /// exactly. Of each token, the products of a block's 32 values add in doubles, of 8 significant bits each over 41
    /// bits in all, exactly, in any order: of 1 token in two sets, the even values' and the odd's, so that 4 chains of
    /// FMAs run at once. The block's sum times the rows' scales and 2^8 is its term, exactly, which `vcvtpd2ps` rounds
    /// to f32 once and the stack's chains add.
    #[instances(1, 2, 4)]
    pub extern "sysv64" fn rows<const NP: usize>(w: &[u8], x: &[u8], y: &mut [f32]) {
        const SETS: usize = 2 - (NP + 2) / 4;
        let (i, k, r, end): (gpr, gpr, gpr, gpr);
        let (m, lo, hi, f, dlo, dhi, xb): (ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        let acc: [ymm; 2 * SETS * NP];
        let chains: local<[f32; 64], 32>;
        zero(i);
        zero(r);
        label(group);
        lea(end, [r + 8 * NP]);
        cmp(end, y.len);
        ja(done);
        vxorps(m, m, m);
        for c in 0..2 * NP {
            vmovaps([chains + 32 * c], m);
        }
        zero(k);
        label(step);
        lea(end, [k + 1024 * NP]);
        cmp(end, x.len);
        ja(stored);
        lea(end, [i + 1056]);
        cmp(end, w.len);
        ja(done);
        for u in 0..4 {
            for a in 0..2 * SETS * NP {
                vxorpd(acc[a], acc[a], acc[a]);
            }
            for c in 0..8 {
                note("a chunk of 4 values of the 8 rows, as f16s: the low bytes of each lane, then the high ones");
                vmovdqu(m, [w + i + 264 * u + 32 * c]);
                prefetcht0([w + i + 264 * u + 32 * c + 1024]);
                vpunpcklbw(lo, m, m);
                vpunpckhbw(hi, m, m);
                vpsraw(lo, lo, 1);
                vpand(lo, lo, [[0xbf80u16; 16]]);
                vpsraw(hi, hi, 1);
                vpand(hi, hi, [[0xbf80u16; 16]]);
                for v in 0..4 {
                    // Value `v` of the 4: the low lane of `lo`, of `hi`, then their high lanes.
                    if v == 0 {
                        vcvtph2ps(f, lo.xmm);
                    } else if v == 1 {
                        vcvtph2ps(f, hi.xmm);
                    } else if v == 2 {
                        vextracti128(dlo.xmm, lo, 1);
                        vcvtph2ps(f, dlo.xmm);
                    } else {
                        vextracti128(dlo.xmm, hi, 1);
                        vcvtph2ps(f, dlo.xmm);
                    }
                    vcvtps2pd(dlo, f.xmm);
                    vextractf128(dhi.xmm, f, 1);
                    vcvtps2pd(dhi, dhi.xmm);
                    let value = 4 * c + v;
                    for p in 0..NP {
                        let a = 2 * (p * SETS + value % SETS);
                        vbroadcastsd(xb, [x + k + 256 * (NP * u + p) + 8 * value]);
                        vfmadd231pd(acc[a], dlo, xb);
                        vfmadd231pd(acc[a + 1], dhi, xb);
                    }
                }
            }
            note("the rows' scales times 2^8, doubles, and each token's term, rounded once, onto its chain");
            vpmovzxbq(lo, [w + i + 264 * u + 256]);
            vpmovzxbq(hi, [w + i + 264 * u + 260]);
            vpaddq(lo, lo, [[1023u64 - 127 + 8; 4]]);
            vpaddq(hi, hi, [[1023u64 - 127 + 8; 4]]);
            vpsllq(lo, lo, 52);
            vpsllq(hi, hi, 52);
            for p in 0..NP {
                let a = 2 * p * SETS;
                if SETS == 2 {
                    vaddpd(acc[a], acc[a], acc[a + 2]);
                    vaddpd(acc[a + 1], acc[a + 1], acc[a + 3]);
                }
                vmulpd(acc[a], acc[a], lo);
                vmulpd(acc[a + 1], acc[a + 1], hi);
                vcvtpd2ps(f.xmm, acc[a]);
                vcvtpd2ps(dlo.xmm, acc[a + 1]);
                vinsertf128(f, f, dlo.xmm, 1);
                let chain = 32 * (2 * p + u / 2);
                vaddps(f, f, [chains + chain]);
                vmovaps([chains + chain], f);
            }
        }
        add(i, 1056);
        add(k, 1024 * NP);
        jmp(step);
        label(stored);
        for p in 0..NP {
            vmovaps(f, [chains + 64 * p]);
            vaddps(f, f, [chains + 64 * p + 32]);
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
    fn exact_rows_are_the_numerics_products() {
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
