//! The quantization of the experts' activations as the checkpoint's training quantized them, bit for bit as
//! `ik_model::numerics` does it, into the exact layouts of [`crate::nvfp4`] and [`crate::mxfp8`].

/// The global scale of a token's row `x` of NVFP4's, as `ik_model::numerics::nvfp4` gives it: its largest magnitude
/// over `6 · 448`.
pub fn global(x: &[f32]) -> f32 {
    let mut amax = [0f32];
    kernels::amax(x, &mut amax);
    amax[0] / (6.0 * 448.0)
}

/// `x`, a multiple of 16 values of a token's row whose global scale is `g`, of [`global`], quantized to NVFP4 as
/// `ik_model::numerics::nvfp4` quantizes them, in the exact layout, into `out` `[x.len() / 16][40]`: of each block,
/// of the two scales `e4m3(amax / (g d))`, `d` 6 and 4, the codes nearest `x / (s g)` and the scale of the least sum
/// of `|x - e2m1 (s g)|` in the order of halves, 6's of a tie, each operation rounded to the nearest f32. Of `g` 0,
/// a token of all 0, the codes and scales are 0.
pub fn nvfp4(x: &[f32], g: f32, out: &mut [u8]) {
    assert!(x.len().is_multiple_of(16) && out.len() == x.len() / 16 * crate::nvfp4::INPUT, "{} values", x.len());
    match g > 0.0 {
        true => kernels::nvfp4(x, out, g),
        false => out.fill(0),
    }
}

/// `x`, a token's row of a multiple of 32 values, quantized to MXFP8 as `ik_model::numerics::mxfp8` quantizes it, in
/// the exact layout, into `out` `[x.len() / 32][168]`: of each block, its scale the least power of 2 over which its
/// largest magnitude is 448 at most, `2^-127` at least, and the E4M3s nearest the values over it.
pub fn mxfp8(x: &[f32], out: &mut [u8]) {
    assert!(x.len().is_multiple_of(32) && out.len() == x.len() / 32 * crate::mxfp8::INPUT, "{} values", x.len());
    kernels::mxfp8(x, out);
}

#[kernite_macros::kernels]
mod kernels {
    /// The largest magnitude of `x`, 8 values at a time, into `amax`.
    pub extern "sysv64" fn amax(x: &[f32], amax: &mut [f32; 1]) {
        let (i, end): (gpr, gpr);
        let (m, t): (ymm, ymm);
        vxorps(m, m, m);
        zero(i);
        label(scan);
        lea(end, [i + 8]);
        cmp(end, x.len);
        ja(scanned);
        vmovups(t, [x + i * 4]);
        vandps(t, t, [[0x7fff_ffffu32; 8]]);
        vmaxps(m, m, t);
        add(i, 8);
        jmp(scan);
        label(scanned);
        most(m, t);
        vmovss([amax], m.xmm);
    }

    /// The E4M3 nearest each lane of `q`, 0 or more, ties to the even last bit, as far as 448, into `value`, and its
    /// whole mantissa `M` and the exponent `x` of [`whole`](crate::nvfp4::whole), `M | x << 8`, into `parts`; `q`, `t`
    /// and `u` are scratch. Of `q` of 2^-6 or more, its bits plus `2^19 - 1` and the last bit kept are those of the
    /// nearest of 3 bits of mantissa, cut, the least of it and 448; of less, the nearest multiple of 2^-9.
    pub fn e4m3(q: ymm, value: ymm, parts: ymm, t: ymm, u: ymm) {
        vcmpps(u, q, [[0.015_625f32; 8]], 1);
        vmulps(t, q, [[512.0f32; 8]]);
        vcvtps2dq(t, t);
        vpsrld(value, q, 20);
        vpand(value, value, [[1u32; 8]]);
        vpaddd(value, value, q);
        vpaddd(value, value, [[0x7_ffffu32; 8]]);
        vpand(value, value, [[0xfff0_0000u32; 8]]);
        vminps(value, value, [[448.0f32; 8]]);
        vpsrld(parts, value, 20);
        vpand(parts, parts, [[7u32; 8]]);
        vpor(parts, parts, [[8u32; 8]]);
        vpsrld(q, value, 23);
        vpsubd(q, q, [[121u32; 8]]);
        vpslld(q, q, 8);
        vpor(parts, parts, q);
        vblendvps(parts, parts, t, u);
        vcvtdq2ps(t, t);
        vmulps(t, t, [[0.001_953_125f32; 8]]);
        vblendvps(value, value, t, u);
    }

    /// The largest of the 8 lanes of `m` into each, by halves; `t` is scratch.
    pub fn most(m: ymm, t: ymm) {
        vpermpd(t, m, 0x4e);
        vmaxps(m, m, t);
        vpermilps(t, m, 0x4e);
        vmaxps(m, m, t);
        vpermilps(t, m, 0xb1);
        vmaxps(m, m, t);
    }

    /// The blocks of 16 values of `x` quantized to NVFP4 of global scale `g`, as [`super::nvfp4`] says, into `out`
    /// `[blocks][40]`: as many blocks as both have room for.
    ///
    /// Of each of the two scales, the codes' magnitudes are counts of the thresholds that the values' magnitudes over
    /// the scale's unit pass, 0 where the unit is 0, and the sum of errors adds the block's halves, then those of each
    /// half's halves, as `ik_model::numerics::tree` does. The second scale's codes and scale replace the first's where
    /// its sum is less.
    pub extern "sysv64" fn nvfp4(x: &[f32], out: &mut [u8], g: f32) {
        let (i, o, end): (gpr, gpr, gpr);
        let (gb, ab, a0, a1, m0, m1, err, parts): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        let (q, t, u, unit, c0, c1, e, p): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        vbroadcastss(gb, g);
        zero(i);
        zero(o);
        label(block);
        lea(end, [i + 16]);
        cmp(end, x.len);
        ja(done);
        lea(end, [o + 40]);
        cmp(end, out.len);
        ja(done);
        vmovups(a0, [x + i * 4]);
        vandps(a0, a0, [[0x7fff_ffffu32; 8]]);
        vmovups(a1, [x + i * 4 + 32]);
        vandps(a1, a1, [[0x7fff_ffffu32; 8]]);
        vmaxps(ab, a0, a1);
        most(ab, t);
        for d in [6.0f32, 4.0] {
            note("the scale of the block's largest magnitude to d, and its unit");
            vmulps(t, gb, [[d; 8]]);
            vdivps(q, ab, t);
            e4m3(q, unit, p, t, u);
            vmulps(unit, unit, gb);
            note("the codes' magnitudes, of the halves' magnitudes over the unit");
            vdivps(q, a0, unit);
            vdivps(u, a1, unit);
            vxorps(c0, c0, c0);
            vxorps(c1, c1, c1);
            // Past 0.25, at 0.75 or past, past 1.25, and so on: the code of a tie is the one of the even last bit.
            for j in 0..7 {
                let bound = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0][j];
                if j % 2 == 0 {
                    vcmpps(t, q, [[bound; 8]], 0x1e);
                    vpsubd(c0, c0, t);
                    vcmpps(t, u, [[bound; 8]], 0x1e);
                    vpsubd(c1, c1, t);
                } else {
                    vcmpps(t, q, [[bound; 8]], 0x1d);
                    vpsubd(c0, c0, t);
                    vcmpps(t, u, [[bound; 8]], 0x1d);
                    vpsubd(c1, c1, t);
                }
            }
            vcmpps(t, unit, [[0.0f32; 8]], 4);
            vpand(c0, c0, t);
            vpand(c1, c1, t);
            note("the errors, |x| - e2m1 unit, and their sum by halves");
            vpermps(t, c0, [[0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]]);
            vmulps(t, t, unit);
            vsubps(q, a0, t);
            vandps(q, q, [[0x7fff_ffffu32; 8]]);
            vpermps(t, c1, [[0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]]);
            vmulps(t, t, unit);
            vsubps(u, a1, t);
            vandps(u, u, [[0x7fff_ffffu32; 8]]);
            vaddps(e, q, u);
            vpermpd(t, e, 0x4e);
            vaddps(e, e, t);
            vpermilps(t, e, 0x4e);
            vaddps(e, e, t);
            vpermilps(t, e, 0xb1);
            vaddps(e, e, t);
            if d == 6.0 {
                vmovaps(m0, c0);
                vmovaps(m1, c1);
                vmovaps(err, e);
                vmovaps(parts, p);
            } else {
                vcmpps(t, e, err, 1);
                vblendvps(m0, m0, c0, t);
                vblendvps(m1, m1, c1, t);
                vblendvps(parts, parts, p, t);
            }
        }
        note("the doubled magnitudes times the mantissa, the doubled values, bytes, and the exponent, a u64");
        vpermd(c0, m0, [[0u32, 1, 2, 3, 4, 6, 8, 12]]);
        vpermd(c1, m1, [[0u32, 1, 2, 3, 4, 6, 8, 12]]);
        vpand(t, parts, [[0xffu32; 8]]);
        vpmulld(q, c0, t);
        vpmulld(u, c1, t);
        vpackusdw(q, q, u);
        vpermq(q, q, 0xd8);
        vextracti128(u.xmm, q, 1);
        vpackuswb(q.xmm, q.xmm, u.xmm);
        vmovdqu([out + o], q.xmm);
        vpsignd(c0, c0, [x + i * 4]);
        vpsignd(c1, c1, [x + i * 4 + 32]);
        vpackssdw(c0, c0, c1);
        vpermq(c0, c0, 0xd8);
        vextracti128(c1.xmm, c0, 1);
        vpacksswb(c0.xmm, c0.xmm, c1.xmm);
        vmovdqu([out + o + 16], c0.xmm);
        vpsrld(t, parts, 8);
        vpand(t, t, [[0xffu32, 0, 0, 0, 0, 0, 0, 0]]);
        vmovq([out + o + 32], t.xmm);
        add(i, 16);
        add(o, 40);
        jmp(block);
        label(done);
    }

    /// The blocks of 32 values of `x` quantized to MXFP8, as [`super::mxfp8`] says, into `out` `[blocks][168]`: as many
    /// blocks as both have room for. A block's scale is of the octave of its largest magnitude `a`: `e - 8`, one more
    /// where `a`'s mantissa is past 1.75, as 448 is `1.75 2^8`, at least 0. A value times `2^(127 - s)`, a float, is
    /// rounded once, as it is over the scale in doubles.
    pub extern "sysv64" fn mxfp8(x: &[f32], out: &mut [u8]) {
        let (i, o, end): (gpr, gpr, gpr);
        let (ab, s, mult, scale, v, q, value, parts, t, u): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        let exponents: [ymm; 2];
        zero(i);
        zero(o);
        label(block);
        lea(end, [i + 32]);
        cmp(end, x.len);
        ja(done);
        lea(end, [o + 168]);
        cmp(end, out.len);
        ja(done);
        vmovups(ab, [x + i * 4]);
        vandps(ab, ab, [[0x7fff_ffffu32; 8]]);
        for c in 1..4 {
            vmovups(t, [x + i * 4 + 32 * c]);
            vandps(t, t, [[0x7fff_ffffu32; 8]]);
            vmaxps(ab, ab, t);
        }
        most(ab, t);
        note("the scale's exponent s, 2^(127 - s) as a float and 2^(s - 127) as a double");
        vpsrld(s, ab, 23);
        vpand(t, ab, [[0x7f_ffffu32; 8]]);
        vpcmpgtd(t, t, [[0x60_0000u32; 8]]);
        vpsubd(s, s, t);
        vpsubd(s, s, [[8u32; 8]]);
        vpmaxsd(s, s, [[0u32; 8]]);
        vpminsd(s, s, [[254u32; 8]]);
        vmovdqu(mult, [[254u32; 8]]);
        vpsubd(mult, mult, s);
        vpslld(mult, mult, 23);
        vpaddd(scale, s, [[1023u32 - 127; 8]]);
        vpsllq(scale, scale, 52);
        for c in 0..4 {
            vmovups(v, [x + i * 4 + 32 * c]);
            vmulps(q, v, mult);
            vandps(q, q, [[0x7fff_ffffu32; 8]]);
            e4m3(q, value, parts, t, u);
            vcmpps(t, v, [[0.0f32; 8]], 1);
            vandps(t, t, [[0x8000_0000u32; 8]]);
            vorps(value, value, t);
            vmovups([out + o + 32 * c], value);
            vpsrld(parts, parts, 8);
            if c % 2 == 0 {
                vmovdqa(exponents[c / 2], parts);
            } else {
                vpackusdw(exponents[c / 2], exponents[c / 2], parts);
            }
        }
        note("the exponents, bytes in the values' order, and the scale");
        vpackuswb(t, exponents[0], exponents[1]);
        vmovdqu(u, [[0u32, 4, 1, 5, 2, 6, 3, 7]]);
        vpermd(t, u, t);
        vmovdqu([out + o + 128], t);
        vmovq([out + o + 160], scale.xmm);
        add(i, 32);
        add(o, 168);
        jmp(block);
        label(done);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tests::floats;
    use crate::{mxfp8 as mx, nvfp4 as nv};
    use ik_model::numerics;

    /// Floats of a token from a seed: in -2 to 2, multiples of 1/64, so that many fall on the E2M1 grid's ties, a block
    /// of each 6 of them a ten-thousandth of the rest, one of each 9 all 0, and the blocks of 32 of octaves from -20
    /// to 20 with `wide`.
    pub(crate) fn spread(seed: u64, k: usize, wide: bool) -> Vec<f32> {
        let scale = |i: usize| match i / 16 {
            b if b % 9 == 4 => 0.0,
            b if b % 6 == 1 => 1e-4,
            _ if wide => 2f32.powi((i / 32) as i32 % 41 - 20),
            _ => 1.0,
        };
        floats(seed, k).iter().enumerate().map(|(i, v)| v * scale(i)).collect()
    }

    /// The quantizers give what `ik_model::numerics` quantizes a token to, in the exact layouts, bit for bit: of
    /// tokens of many ties, of small blocks and of blocks of 0, of one value far past the rest, of all 0, of values
    /// past the floats' normal ones, and of blocks over 40 octaves.
    #[test]
    fn the_quantizers_are_the_numerics_ones() {
        let k = 2304;
        let mut tokens: Vec<Vec<f32>> = (0..48).map(|t| spread(100 + t, k, t >= 24)).collect();
        tokens[1][77] = 5e3;
        tokens[2].fill(0.0);
        tokens[3].iter_mut().for_each(|v| *v *= 1e-30);
        tokens[4].iter_mut().for_each(|v| *v *= 1e30);
        tokens[5][3] = -0.0;
        for (t, x) in tokens.iter().enumerate() {
            let q = numerics::nvfp4(x);
            let (mut got, mut want) = (vec![0; k / 16 * nv::INPUT], vec![0; k / 16 * nv::INPUT]);
            let g = global(x);
            nvfp4(x, g, &mut got);
            nv::input(&q.codes, &q.scales, &mut want);
            assert_eq!(g.to_bits(), q.g.to_bits(), "token {t}");
            if let Some(b) = (0..k / 16).find(|&b| got[b * 40..][..40] != want[b * 40..][..40]) {
                panic!("NVFP4 token {t} block {b}: {:?} {:?}", &got[b * 40..][..40], &want[b * 40..][..40]);
            }
            let q = numerics::mxfp8(x);
            let (mut got, mut want) = (vec![0; k / 32 * mx::INPUT], vec![0; k / 32 * mx::INPUT]);
            mxfp8(x, &mut got);
            mx::input(&q.codes, &q.scales, &mut want);
            if let Some(b) = (0..k / 32).find(|&b| got[b * 168..][..168] != want[b * 168..][..168]) {
                panic!("MXFP8 token {t} block {b}");
            }
        }
    }
}
