//! The engine's largest BF16 matrices, packed in 12 bits a value with no loss, and their products, which are those of
//! [`dense`](crate::dense), bit for bit.
//!
//! A value's low byte, its exponent's last bit and its mantissa, is as it is, and its high byte, the sign and the
//! exponent's upper 7 bits, is 4 bits: the sign, and how far those are past `base`, 0 to 7, one number of a matrix. Of
//! Inkling-2's matrices, one value in 3000 to 10000 is too small for that, and none too large: the high bytes of such a
//! value and of the 31 packed with it are in `sides`, as what they differ by from those of their codes.
//!
//! A tile is 8 rows, and a step of it 128 values of each, a warp's: the 32 of lane `c + 4 g` are values `16 m + 8 j + 2
//! c + z` of row `g`, m to 8, j and z to 2, those that an `mma` of `m16n8k16` takes of the lane as `m` counts them,
//! where the rows are the columns of its second operand. So a lane loads its codes into registers, and none goes through
//! shared memory. `codes` is `[tiles][steps][3][32][4]`: of each lane 8 words of low bytes, those of `m` in word `m`,
//! `2 j + z` up, and 4 of high ones, `m`'s in word `m / 2`, value `t`'s sign in bit `8 t + 7` and its 3 bits from bit `8
//! t` up, of an odd `m` 4 bits lower and higher. `marks` is `[tiles][32][2]`: of each lane, a bit for each step that
//! has a side, and the first of its sides in `sides`, `[sides][8]`, a word for each `m`.

/// The values of a row that a step takes.
pub const STEP: usize = 128;

/// The rows of a tile.
pub const TILE: usize = 8;

/// The steps of a row at most: `marks` has a bit for each.
pub const STEPS: usize = 24;

/// A matrix packed, as the module says.
pub struct Packed {
    pub codes: Vec<u32>,
    pub marks: Vec<u32>,
    pub sides: Vec<u32>,
    /// The upper 7 bits of the exponent of the smallest values that need no side.
    pub base: u32,
}

/// Packs the BF16 matrix `w` of rows of `k` values, two a word, the first in the low half: of a multiple of 8 rows, of
/// a multiple of 128 values, 3072 at most.
pub fn pack(w: &[u32], k: usize) -> Packed {
    let (steps, rows) = (k / STEP, w.len() / (k / 2).max(1));
    assert!(k.is_multiple_of(STEP) && (1..=STEPS).contains(&steps), "rows of {k} values");
    assert!(rows.is_multiple_of(TILE) && w.len() == rows * k / 2, "{} words of rows of {k}", w.len());
    let mut count = [0usize; 256];
    for pair in w {
        let [_, a, _, b] = pair.to_le_bytes();
        count[usize::from(a & 0x7f)] += 1;
        count[usize::from(b & 0x7f)] += 1;
    }
    // The base that leaves the fewest values out, the largest of as many.
    let inside = |&base: &usize| count[base..base + 8].iter().sum::<usize>();
    let base = (0..=120).max_by_key(inside).unwrap_or(0) as u8;
    let tiles = rows / TILE;
    let mut p =
        Packed { codes: vec![0; tiles * steps * 384], marks: vec![0; tiles * 64], sides: vec![], base: base.into() };
    let codes = p.codes.chunks_exact_mut(steps * 384);
    for ((tile, marks), codes) in w.chunks_exact(TILE * k / 2).zip(p.marks.as_chunks_mut::<64>().0).zip(codes) {
        for (lane, marks) in marks.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            marks[1] = (p.sides.len() / 8) as u32;
            let row = &tile[lane / 4 * k / 2..][..k / 2];
            for (s, (row, codes)) in row.as_chunks::<64>().0.iter().zip(codes.as_chunks_mut::<384>().0).enumerate() {
                let mut side = [0u32; 8];
                for m in 0..8 {
                    // The 4 values of `m`: a pair, and that 8 values on.
                    let ([a, ah, b, bh], [c, ch, d, dh]) =
                        (row[8 * m + lane % 4].to_le_bytes(), row[8 * m + 4 + lane % 4].to_le_bytes());
                    let highs = [ah, bh, ch, dh];
                    codes[128 * (m / 4) + 4 * lane + m % 4] = u32::from_le_bytes([a, b, c, d]);
                    let codes_of = |h: u8| match (h & 0x7f).wrapping_sub(base) {
                        far @ 0..8 => h & 0x80 | far,
                        _ => h & 0x80,
                    };
                    let four = highs.map(codes_of);
                    side[m] = u32::from_le_bytes(std::array::from_fn(|t| highs[t] ^ (four[t] + base)));
                    // Of an odd `m`, the signs 4 bits lower and the others higher.
                    let four = u32::from_le_bytes(four);
                    codes[256 + 4 * lane + m / 2] |=
                        if m % 2 == 0 { four } else { four << 4 & 0x7070_7070 | four >> 4 & 0x0808_0808 };
                }
                if side != [0; 8] {
                    marks[0] |= 1 << s;
                    p.sides.extend(side);
                }
            }
        }
    }
    p
}

#[kernite_macros::kernels]
pub mod kernels {
    /// The sum of `v` over the 32 lanes of the warp, into each lane's `v`, as [`dense`](crate::dense) has it.
    fn warp_sum(v: f32) {
        let w: f32;
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(w, v, half, 31, 0xffffffff);
            add.rn.f32(v, v, w);
        }
    }

    /// Of the lanes' sums of squares `inv` of a row of `n` floats, `1 / sqrt(sum / n + eps)` into `inv` of each lane, as
    /// [`dense`](crate::dense) has it.
    fn inverse(inv: f32, n: u32, eps: f32) {
        let f: f32;
        warp_sum(inv);
        cvt.rn.f32.u32(f, n);
        div.rn.f32(inv, inv, f);
        add.rn.f32(inv, inv, eps);
        sqrt.rn.f32(inv, inv);
        rcp.rn.f32(inv, inv);
    }

    /// The input that `tile` takes, `j`, of three of one matrix's rows: 2 from `third` on, 1 from `second` on, 0 before.
    fn input_of(j: u32, tile: u32, second: u32, third: u32) {
        let more: u32;
        let past: pred;
        div.u32(j, tile, second);
        min.u32(j, j, 1);
        setp.gt.u32(past, j, 1);
        if past {
            ret();
        }
        div.u32(more, tile, third);
        min.u32(more, more, 1);
        setp.gt.u32(past, more, 1);
        if past {
            ret();
        }
        add.u32(j, j, more);
    }

    /// Loads a lane's 12 words of codes of step `s` into `q`, from `e` runs of 4 words on in `w`, of the `most` that `e`
    /// is below; and what its high bytes differ by into `d`, of the lane's sides, `first` on of `count`, where `mask`
    /// marks the step, or 0. Past the last step, `more` not, it loads nothing. Into set `AT` of the `S` of each.
    fn fetch<const S: usize, const AT: usize>(
        q: [u32; 12 * S],
        d: [u32; 8 * S],
        w: u64,
        sides: u64,
        e: u32,
        most: u32,
        more: pred,
        mask: u32,
        s: u32,
        first: u32,
        count: u32,
        stream: b64,
    ) {
        let (run, bit, side): (u32, u32, u32);
        let has: pred;
        let at: u64;
        selp.u32(run, e, most, more);
        setp.lt.u32(has, run, most);
        mad.wide.u32(at, run, 16, w);
        for r in 0..3 {
            let f = 12 * AT + 4 * r;
            if has {
                ld.global.nc.L2__cache_hint.v4.b32(
                    (q[f], q[f + 1], q[f + 2], q[f + 3]),
                    [at + (512 * r) as i32],
                    stream,
                );
            }
        }
        // The sides of the steps before are the marks below.
        bfe.u32(side, mask, 0, s);
        popc.b32(side, side);
        and.b32(side, side, 31);
        add.u32(side, first, side);
        shr.u32(bit, mask, s);
        and.b32(bit, bit, 1);
        setp.ne.u32(has, bit, 0);
        selp.u32(side, side, count, has);
        setp.lt.u32(has, side, count);
        mad.wide.u32(at, side, 32, sides);
        for r in 0..8 {
            mov.u32(d[8 * AT + r], 0);
        }
        for r in 0..2 {
            let f = 8 * AT + 4 * r;
            if has {
                ld.global.nc.v4.b32((d[f], d[f + 1], d[f + 2], d[f + 3]), [at + (16 * r) as i32]);
            }
        }
    }

    /// A lane's 32 values of a step, two a register as an `mma` takes them, of its codes `q`, what its high bytes differ
    /// by, `d`, set `AT` of the `S` of each, and `high`, the base in each byte.
    fn decode<const S: usize, const AT: usize>(a: [bf16x2; 16], q: [u32; 12 * S], d: [u32; 8 * S], high: u32) {
        for m in 0..8 {
            let (h, t): (u32, u32);
            let (low, word) = (12 * AT + m, 12 * AT + 8 + m / 2);
            if m % 2 == 0 {
                and.b32(h, q[word], 0x8787_8787);
            } else {
                shr.u32(h, q[word], 4);
                shl.b32(t, q[word], 4);
                lop3.b32(h, h, t, 0x8080_8080, 0xd8);
                and.b32(h, h, 0x8787_8787);
            }
            add.u32(h, h, high);
            xor.b32(h, h, d[8 * AT + m]);
            prmt.b32(a[2 * m], q[low], h, 0x5140);
            prmt.b32(a[2 * m + 1], q[low], h, 0x7362);
        }
    }

    /// `y[t][r]`, row `r` of a matrix packed, of `tiles` tiles of `steps` steps, `base` and `count` sides, times token
    /// `t`'s input, as [`dense`](crate::dense) says, of a token a block, by blocks of one warp, `[4][2][4]`, each a tile
    /// of rows. A token's input is `x`, of `P = 0`, and of `P = 1` `x` normed by `g`, as `norm` norms it, each rounded to
    /// the nearest BF16. Of three inputs of one matrix's rows, a block's tiles from `second` on, and again from `third`,
    /// take the second input and weights and the third, `zx` runs of 4 floats on in `x` and `zg` in `g`, of the `xs` and
    /// `gs` runs they have; token `i`'s inputs are `i tx` runs on, and its products `i ty` runs on in `y`, of `ys` runs.
    ///
    /// The token is `ctaid.x`, of `tokens`, and the tile `ctaid.y`. The token is the rows of the `mma`s' first operand,
    /// of which rows `g + 8` are 0, and the matrix's rows the columns of their second. A lane loads its codes of the
    /// first `S` steps, and the token's pairs `32 u + lane` and their weights, all at once; the warp puts the pairs,
    /// normed and rounded, in shared memory, pair `32 u + 8 i + 4 h + c` at word `32 u + 8 c + 2 i + h`; and at each step
    /// a lane decodes its codes, loads those of the step `S` on into their registers, and multiplies, 8 `mma`s in a
    /// chain. The first row of lanes writes the sums.
    #[instances((0, 2), (1, 2))]
    pub extern "ptx-kernel" fn token<const P: usize, const S: usize>(
        codes: *const u32,
        marks: *const u32,
        sides: *const u32,
        x: *const f32,
        g: *const f32,
        y: *mut f32,
        tiles: u32,
        steps: u32,
        base: u32,
        count: u32,
        eps: f32,
        second: u32,
        third: u32,
        zx: u32,
        xs: u32,
        zg: u32,
        gs: u32,
        tx: u32,
        ty: u32,
        ys: u32,
        tokens: u32,
    ) {
        let xb: shared<[u32; 1536 - 384 * P], 16>;
        // The weights, which a launch reads once, leave L2 first, so that what the kernels after read again stays.
        let stream: b64;
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        let (c, h, i, lane, tok, tile, e, k, most, s, far, high): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        );
        let (past, more, has): (pred, pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(h, tid.y);
        mov.u32(i, tid.z);
        mad.lo.u32(lane, h, 4, c);
        mad.lo.u32(lane, i, 8, lane);
        mov.u32(tok, ctaid.x);
        mov.u32(tile, ctaid.y);
        setp.ge.u32(past, tok, tokens);
        if past {
            ret();
        }
        setp.ge.u32(past, tile, tiles);
        if past {
            ret();
        }
        // The lane's run of 4 words of step 0, of a step 3, 32 apart: the last there may be is 64 before the end.
        mul.lo.u32(most, tiles, steps);
        mul.lo.u32(most, most, 96);
        setp.lt.u32(past, most, 65);
        if past {
            ret();
        }
        sub.u32(most, most, 64);
        mul.lo.u32(e, tile, steps);
        mad.lo.u32(e, e, 96, lane);
        // The block's input. A block of one past `x` or `g` has nothing to do.
        let (j, input, gt, two): (u32, u32, u32, u32);
        input_of(j, tile, second, third);
        mul.lo.u32(input, j, zx);
        mul.lo.u32(gt, j, zg);
        setp.ge.u32(past, input, xs);
        if past {
            ret();
        }
        if P == 1 {
            setp.ge.u32(past, gt, gs);
            if past {
                ret();
            }
        }
        let (mask, own): (u32, u32);
        mad.lo.u32(k, tile, 32, lane);
        mad.wide.u32(at, k, 8, marks);
        ld.global.nc.v2.u32((mask, own), [at]);
        // A matrix has fewer than 2^24 sides.
        and.b32(own, own, 0xff_ffff);
        // The first steps' codes, on their way while the lane waits for its marks and the token's input.
        let (q, d): ([u32; 12 * S], [u32; 8 * S]);
        for r in 0..12 * S {
            mov.u32(q[r], 0);
        }
        let (words, table): (u64, u64);
        mov.u64(words, codes);
        mov.u64(table, sides);
        mul.lo.u32(high, base, 0x0101_0101);
        for st in 0..S {
            mov.u32(s, st as u32);
            setp.lt.u32(more, s, steps);
            mad.lo.u32(k, s, 96, e);
            fetch::<S, { st }>(q, d, words, table, k, most, more, mask, s, own, count, stream);
        }
        // The token's pairs `32 u + lane` of each lane and their weights, all loaded before the first use. A row's pairs
        // are a multiple of 32, so that a lane's pair `32 u + lane` is the row's where `32 u` is.
        let (np, bx, bg, xs2, gs2): (u32, u32, u32, u32, u32);
        let (xv, gv): ([f32; 96 - 24 * P], [f32; 72]);
        shl.b32(np, steps, 6);
        shl.b32(xs2, xs, 1);
        shl.b32(gs2, gs, 1);
        mad.lo.u32(bx, tok, tx, input);
        shl.b32(bx, bx, 1);
        add.u32(bx, bx, lane);
        shl.b32(bg, gt, 1);
        add.u32(bg, bg, lane);
        for u in 0..96 - 24 * P {
            mov.f32(xv[u], 0.0);
        }
        for u in 0..72 * P {
            mov.f32(gv[u], 0.0);
        }
        for u in 0..48 - 12 * P {
            setp.le.u32(past, np, (32 * u) as u32);
            if past {
                bra(loaded);
            }
            add.u32(k, bx, (32 * u) as u32);
            setp.lt.u32(has, k, xs2);
            mad.wide.u32(at, k, 8, x);
            if has {
                ld.global.nc.v2.f32((xv[2 * u], xv[2 * u + 1]), [at]);
            }
            if P == 1 {
                add.u32(k, bg, (32 * u) as u32);
                setp.lt.u32(has, k, gs2);
                mad.wide.u32(at, k, 8, g);
                if has {
                    ld.global.nc.v2.f32((gv[2 * u], gv[2 * u + 1]), [at]);
                }
            }
        }
        label(loaded);
        if P == 1 {
            let inv: f32;
            mov.f32(inv, 0.0);
            for u in 0..72 {
                fma.rn.f32(inv, xv[u], xv[u], inv);
            }
            shl.b32(k, steps, 7);
            inverse(inv, k, eps);
            for u in 0..72 {
                mul.rn.f32(xv[u], xv[u], inv);
                mul.rn.f32(xv[u], xv[u], gv[u]);
            }
        }
        let (xw, xr): (u32, u32);
        let pair: bf16x2;
        mad.lo.u32(k, i, 2, h);
        mad.lo.u32(k, c, 8, k);
        mov.u32(xw, xb);
        mad.lo.u32(xw, k, 4, xw);
        for u in 0..48 - 12 * P {
            setp.le.u32(past, np, (32 * u) as u32);
            if past {
                bra(kept);
            }
            cvt.rn.bf16x2.f32(pair, xv[2 * u + 1], xv[2 * u]);
            st.shared.b32([xw + (128 * u) as u32], pair);
        }
        label(kept);
        bar.sync(0);
        let acc: [f32; 4];
        let (a, b): ([bf16x2; 16], [bf16x2; 16]);
        let none: bf16x2;
        for r in 0..4 {
            mov.f32(acc[r], 0.0);
        }
        mov.b32(none, 0);
        mov.u32(xr, xb);
        mad.lo.u32(xr, c, 32, xr);
        mov.u32(s, 0);
        label(round);
        for st in 0..S {
            setp.ge.u32(past, s, steps);
            if past {
                bra(summed);
            }
            decode::<S, { st }>(a, q, d, high);
            mad.lo.u32(far, s, 256, xr);
            for f in 0..4 {
                let (to, j) = ((128 * (f / 2) + 16 * (f % 2)) as u32, 4 * f);
                ld.shared.v4.b32((b[j], b[j + 1], b[j + 2], b[j + 3]), [far + to]);
            }
            add.u32(far, s, S as u32);
            setp.lt.u32(more, far, steps);
            mad.lo.u32(k, far, 96, e);
            fetch::<S, { st }>(q, d, words, table, k, most, more, mask, far, own, count, stream);
            for m in 0..8 {
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (acc[0], acc[1], acc[2], acc[3]),
                    (b[2 * m], none, b[2 * m + 1], none),
                    (a[2 * m], a[2 * m + 1]),
                    (acc[0], acc[1], acc[2], acc[3]),
                );
            }
            add.u32(s, s, 1);
        }
        bra(round);
        label(summed);
        // Each row of lanes has the token's sums, lane c rows `2 c` and `2 c + 1`: the first row writes them.
        setp.ge.u32(past, h, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, i, 1);
        if past {
            ret();
        }
        let pairs: u32;
        shl.b32(two, ty, 1);
        mad.lo.u32(pairs, tile, 4, c);
        setp.ge.u32(past, pairs, two);
        if past {
            ret();
        }
        mad.lo.u32(k, tok, two, pairs);
        shl.b32(two, ys, 1);
        setp.ge.u32(past, k, two);
        if past {
            ret();
        }
        mad.wide.u32(at, k, 8, y);
        st.global.v2.f32([at], (acc[0], acc[1]));
    }

    /// `y[t][r]` of a matrix packed, as [`token`] has it of `P = 0`, of 8 tokens a block, by blocks of one warp, `[4][2]
    /// [4]`, each a tile of rows: the tile `ctaid.x`, the tokens `8 ctaid.y` on, which are the rows `g` of the `mma`s'
    /// first operand, so that lane `c + 4 g` has token g's sums of rows `2 c` and `2 c + 1`; of three inputs as `token`'s. A lane loads its codes as
    /// `token`'s does, and its token's floats of a step, its pairs `4 u + c` of the 64, while it multiplies the step
    /// before. A lane past the tokens loads another's floats, or none past `x`, and writes none.
    #[instances(4)]
    pub extern "ptx-kernel" fn tokens<const S: usize>(
        codes: *const u32,
        marks: *const u32,
        sides: *const u32,
        x: *const f32,
        y: *mut f32,
        tiles: u32,
        steps: u32,
        base: u32,
        count: u32,
        second: u32,
        third: u32,
        zx: u32,
        xs: u32,
        tx: u32,
        ty: u32,
        ys: u32,
        tokens: u32,
    ) {
        let stream: b64;
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        let (c, h, i, lane, tok, tile, e, k, most, s, far, high, two): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        );
        let (past, more, has): (pred, pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(h, tid.y);
        mov.u32(i, tid.z);
        mad.lo.u32(lane, h, 4, c);
        mad.lo.u32(lane, i, 8, lane);
        mov.u32(tile, ctaid.x);
        mad.lo.u32(tok, i, 2, h);
        mov.u32(k, ctaid.y);
        mad.lo.u32(tok, k, 8, tok);
        setp.ge.u32(past, tile, tiles);
        if past {
            ret();
        }
        let (j, input): (u32, u32);
        input_of(j, tile, second, third);
        mul.lo.u32(input, j, zx);
        setp.ge.u32(past, input, xs);
        if past {
            ret();
        }
        mul.lo.u32(most, tiles, steps);
        mul.lo.u32(most, most, 96);
        setp.lt.u32(past, most, 65);
        if past {
            ret();
        }
        sub.u32(most, most, 64);
        mul.lo.u32(e, tile, steps);
        mad.lo.u32(e, e, 96, lane);
        let (mask, own): (u32, u32);
        mad.lo.u32(k, tile, 32, lane);
        mad.wide.u32(at, k, 8, marks);
        ld.global.nc.v2.u32((mask, own), [at]);
        // A matrix has fewer than 2^24 sides.
        and.b32(own, own, 0xff_ffff);
        let (q, d): ([u32; 12 * S], [u32; 8 * S]);
        for r in 0..12 * S {
            mov.u32(q[r], 0);
        }
        let (words, table): (u64, u64);
        mov.u64(words, codes);
        mov.u64(table, sides);
        mul.lo.u32(high, base, 0x0101_0101);
        for st in 0..S {
            mov.u32(s, st as u32);
            setp.lt.u32(more, s, steps);
            mad.lo.u32(k, s, 96, e);
            fetch::<S, { st }>(q, d, words, table, k, most, more, mask, s, own, count, stream);
        }
        // The lane's pairs of its token's, `bx` on, of the `2 xs` of `x`: of step s, `64 s + 4 u + c`, u to 16, two
        // sets of registers, a round's and the next's.
        let (bx, xs2, xe): (u32, u32, u32);
        let xf: [f32; 64];
        shl.b32(xs2, xs, 1);
        for u in 0..64 {
            mov.f32(xf[u], 0.0);
        }
        mad.lo.u32(bx, tok, tx, input);
        shl.b32(bx, bx, 1);
        add.u32(bx, bx, c);
        add.u32(xe, bx, 60);
        setp.lt.u32(has, xe, xs2);
        mad.wide.u32(at, bx, 8, x);
        for u in 0..16 {
            if has {
                ld.global.nc.v2.f32((xf[2 * u], xf[2 * u + 1]), [at + (32 * u) as i32]);
            }
        }
        let acc: [f32; 4];
        let (a, b): ([bf16x2; 16], [bf16x2; 16]);
        let none: bf16x2;
        for r in 0..4 {
            mov.f32(acc[r], 0.0);
        }
        mov.b32(none, 0);
        mov.u32(s, 0);
        label(round);
        for st in 0..S {
            let (cur, next) = (32 * (st % 2), 32 - 32 * (st % 2));
            setp.ge.u32(past, s, steps);
            if past {
                bra(summed);
            }
            decode::<S, { st }>(a, q, d, high);
            for u in 0..16 {
                cvt.rn.bf16x2.f32(b[u], xf[cur + 2 * u + 1], xf[cur + 2 * u]);
            }
            add.u32(far, s, 1);
            setp.lt.u32(more, far, steps);
            mad.lo.u32(k, far, 64, bx);
            selp.u32(k, k, xs2, more);
            and.b32(k, k, 0x7fff_ffff);
            add.u32(xe, k, 60);
            setp.lt.u32(has, xe, xs2);
            mad.wide.u32(at, k, 8, x);
            for u in 0..16 {
                if has {
                    ld.global.nc.v2.f32((xf[next + 2 * u], xf[next + 2 * u + 1]), [at + (32 * u) as i32]);
                }
            }
            add.u32(far, s, S as u32);
            setp.lt.u32(more, far, steps);
            mad.lo.u32(k, far, 96, e);
            fetch::<S, { st }>(q, d, words, table, k, most, more, mask, far, own, count, stream);
            for m in 0..8 {
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (acc[0], acc[1], acc[2], acc[3]),
                    (b[2 * m], none, b[2 * m + 1], none),
                    (a[2 * m], a[2 * m + 1]),
                    (acc[0], acc[1], acc[2], acc[3]),
                );
            }
            add.u32(s, s, 1);
        }
        bra(round);
        label(summed);
        setp.ge.u32(past, c, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, h, 2);
        if past {
            ret();
        }
        setp.ge.u32(past, i, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, tok, tokens);
        if past {
            ret();
        }
        let pairs: u32;
        shl.b32(two, ty, 1);
        mad.lo.u32(pairs, tile, 4, c);
        setp.ge.u32(past, pairs, two);
        if past {
            ret();
        }
        mad.lo.u32(k, tok, two, pairs);
        shl.b32(two, ys, 1);
        setp.ge.u32(past, k, two);
        if past {
            ret();
        }
        mad.wide.u32(at, k, 8, y);
        st.global.v2.f32([at], (acc[0], acc[1]));
    }

    /// A matrix packed, of `tiles` tiles of `steps` steps, `base` and `count` sides, as it was: into `w`, `[8 tiles][64
    /// steps]`, two values a word, the first in the low half. A block of one warp a tile and a step, `[4][2][4]`: the
    /// step `ctaid.x`, the tile `ctaid.y`. The 4 lanes of a row trade their words `4 u + c`, u to 16, so that each writes
    /// 4 runs of 4.
    pub extern "ptx-kernel" fn unpack(
        codes: *const u32,
        marks: *const u32,
        sides: *const u32,
        w: *mut u32,
        tiles: u32,
        steps: u32,
        base: u32,
        count: u32,
    ) {
        let stream: b64;
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        let (c, h, i, lane, tile, e, k, most, s, high, row): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, more, swap): (pred, pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(h, tid.y);
        mov.u32(i, tid.z);
        mad.lo.u32(lane, h, 4, c);
        mad.lo.u32(lane, i, 8, lane);
        mov.u32(s, ctaid.x);
        mov.u32(tile, ctaid.y);
        setp.ge.u32(past, tile, tiles);
        if past {
            ret();
        }
        setp.ge.u32(past, s, steps);
        if past {
            ret();
        }
        mul.lo.u32(most, tiles, steps);
        mul.lo.u32(most, most, 96);
        setp.lt.u32(past, most, 65);
        if past {
            ret();
        }
        sub.u32(most, most, 64);
        mul.lo.u32(e, tile, steps);
        add.u32(e, e, s);
        mad.lo.u32(e, e, 96, lane);
        let (mask, own): (u32, u32);
        mad.lo.u32(k, tile, 32, lane);
        mad.wide.u32(at, k, 8, marks);
        ld.global.nc.v2.u32((mask, own), [at]);
        // A matrix has fewer than 2^24 sides.
        and.b32(own, own, 0xff_ffff);
        let (q, d): ([u32; 12], [u32; 8]);
        for r in 0..12 {
            mov.u32(q[r], 0);
        }
        let (words, table): (u64, u64);
        mov.u64(words, codes);
        mov.u64(table, sides);
        mul.lo.u32(high, base, 0x0101_0101);
        setp.lt.u32(more, s, steps);
        fetch::<1, 0>(q, d, words, table, e, most, more, mask, s, own, count, stream);
        let a: [bf16x2; 16];
        decode::<1, 0>(a, q, d, high);
        // Lane c has words `4 u + c`, and is to have words `4 c + t` of each 16: a transpose of each 4 words of the 4
        // lanes, by a trade with the lane 1 apart, then with that 2 apart.
        for half in [1usize, 2] {
            and.b32(k, c, half as u32);
            setp.ne.u32(swap, k, 0);
            for u in 0..16 {
                if u % (2 * half) < half {
                    // The lane's word that it gives up: the later of the two of the lower lane, the first of the other's.
                    let (gives, got): (bf16x2, bf16x2);
                    selp.b32(gives, a[u], a[u + half], swap);
                    shfl.sync.bfly.b32(got, gives, half as u32, 31, 0xffffffff);
                    selp.b32(a[u], got, a[u], swap);
                    selp.b32(a[u + half], a[u + half], got, swap);
                }
            }
        }
        setp.ge.u32(past, c, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, h, 2);
        if past {
            ret();
        }
        setp.ge.u32(past, i, 4);
        if past {
            ret();
        }
        let run: u32;
        mad.lo.u32(row, i, 2, h);
        mad.lo.u32(row, tile, 8, row);
        mad.lo.u32(row, row, steps, s);
        // Runs `4 r + c` of the step's 16 of the row, r up, each time the words of the next moved down.
        mov.u32(run, c);
        mov.u32(high, ntid.x);
        label(each);
        setp.ge.u32(past, run, 16);
        if past {
            bra(written);
        }
        mad.lo.u32(k, row, 16, run);
        mad.wide.u32(at, k, 16, w);
        st.global.v4.b32([at], (a[0], a[1], a[2], a[3]));
        for u in 0..12 {
            mov.b32(a[u], a[u + 4]);
        }
        add.u32(run, run, high);
        bra(each);
        label(written);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::kernels as dense;
    use kernite_cuda::{Buffer, Cuda, Grid};

    /// A hash of `i`.
    fn hash(i: usize) -> u64 {
        let mut h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5851_f42d_4c95_7f2d;
        h ^= h >> 31;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^ h >> 29
    }

    /// Values from -1 to 1, a tenth of them of any octave of 20 below.
    fn value(i: usize) -> f32 {
        let h = hash(i);
        let unit = (h >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
        if h.is_multiple_of(10) { unit * 2f32.powi(-((h >> 8 & 31) as i32) % 20) } else { unit }
    }

    /// `rows` rows of `k` BF16 values, two a word, the first in the low half, a few of them 0 and one the largest.
    fn weights(rows: usize, k: usize, seed: usize) -> Vec<u32> {
        let bf16 = |i: usize| if hash(i).is_multiple_of(5000) { 0 } else { value(i).to_bits() >> 16 };
        (0..rows * k / 2).map(|i| bf16(2 * i + seed) | bf16(2 * i + 1 + seed) << 16).collect()
    }

    /// A matrix packed on the GPU.
    struct Laid {
        codes: Buffer<u32>,
        marks: Buffer<u32>,
        sides: Buffer<u32>,
        base: u32,
        count: u32,
    }

    fn laid(cuda: &Cuda, w: &[u32], k: usize) -> Laid {
        let mut p = pack(w, k);
        let count = (p.sides.len() / 8) as u32;
        p.sides.resize(p.sides.len().max(8), 0);
        let up = |x: &[u32]| cuda.upload(x).unwrap();
        Laid { codes: up(&p.codes), marks: up(&p.marks), sides: up(&p.sides), base: p.base, count }
    }

    /// The products of a matrix packed are those of the matrix as it is, bit for bit: of tokens each alone, normed and
    /// not, of three inputs. It runs where a GPU is.
    #[test]
    fn the_products_are_those_of_the_matrix_as_it_is() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let (k, d) = (kernels::Kernels::load(&cuda).unwrap(), dense::Kernels::load(&cuda).unwrap());
        for (rows, values) in [(24usize, 128usize), (48, 640), (384, 2304), (120, 3072)] {
            let w = weights(rows, values, 7);
            let p = laid(&cuda, &w, values);
            assert!(p.count > 0, "no value of {rows} rows of {values} needs a side");
            let tokens = 3;
            let up = |len: usize, seed: usize| {
                cuda.upload(&(0..len).map(|i| 3.0 * value(i + seed)).collect::<Vec<_>>()).unwrap()
            };
            let (wb, xb, gb) = (cuda.upload(&w).unwrap(), up(tokens * 3 * values, 5), up(3 * values, 91));
            let grid = Grid::of([tokens, rows / 8, 1], [4, 2, 4]);
            let runs = |f: usize| (f / 4) as u32;
            let (steps, tiles) = ((values / 128) as u32, (rows / 8) as u32);
            let (s2, s3) = (tiles / 3, 2 * tiles / 3);
            let (zx, xs, ty, ys) = (runs(values), runs(tokens * 3 * values), runs(rows), runs(tokens * rows));
            let (gs, tx, n) = (runs(3 * values), runs(3 * values), tokens as u32);
            for normed in [false, true].into_iter().filter(|&normed| !normed || values <= 2304) {
                let mut want = cuda.upload(&vec![f32::NAN; tokens * rows]).unwrap();
                let mut got = cuda.upload(&vec![f32::NAN; tokens * rows]).unwrap();
                let (c, m, s, r) = (&p.codes, &p.marks, &p.sides, rows as u32);
                let (r2, r3) = (8 * s2, 8 * s3);
                if normed {
                    d.token::<1, 4, 0>(
                        grid, &wb, &xb, &gb, &mut want, r, steps, 1e-6, r2, r3, zx, xs, zx, gs, tx, ty, ys, n, &wb, 0,
                    )
                    .unwrap();
                    k.token::<1, 2>(
                        grid, c, m, s, &xb, &gb, &mut got, tiles, steps, p.base, p.count, 1e-6, s2, s3, zx, xs, zx, gs,
                        tx, ty, ys, n,
                    )
                    .unwrap();
                } else {
                    d.token::<0, 4, 0>(
                        grid, &wb, &xb, &gb, &mut want, r, steps, 1e-6, r2, r3, zx, xs, zx, gs, tx, ty, ys, n, &wb, 0,
                    )
                    .unwrap();
                    k.token::<0, 2>(
                        grid, c, m, s, &xb, &gb, &mut got, tiles, steps, p.base, p.count, 1e-6, s2, s3, zx, xs, zx, gs,
                        tx, ty, ys, n,
                    )
                    .unwrap();
                }
                let (got, want) = (got.read().unwrap(), want.read().unwrap());
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    let at = format!("{rows} rows of {values}, normed {normed}: token {}, row {}", i / rows, i % rows);
                    assert_eq!(a.to_bits(), b.to_bits(), "{at}: {a} {b}");
                }
            }
        }
    }

    /// The products of 8 tokens a block are those of the matrix as it is, bit for bit, of a count of tokens past whole
    /// blocks; and a matrix unpacked is as it was. It runs where a GPU is.
    #[test]
    fn tokens_products_and_the_matrix_unpacked_are_as_they_were() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let (k, d) = (kernels::Kernels::load(&cuda).unwrap(), dense::Kernels::load(&cuda).unwrap());
        for (rows, values) in [(8usize, 128usize), (48, 640), (384, 2304), (120, 3072)] {
            let w = weights(rows, values, 7);
            let p = laid(&cuda, &w, values);
            let (c, m, s, tiles, steps) = (&p.codes, &p.marks, &p.sides, (rows / 8) as u32, (values / 128) as u32);
            let mut back = cuda.upload(&vec![0xdead_beef_u32; w.len()]).unwrap();
            let grid = Grid::of([values / 128, rows / 8, 1], [4, 2, 4]);
            k.unpack(grid, c, m, s, &mut back, tiles, steps, p.base, p.count).unwrap();
            assert!(back.read().unwrap() == w, "{rows} rows of {values} unpacked");
            let tokens = 11;
            let x: Vec<f32> = (0..tokens * 3 * values).map(|i| 3.0 * value(i + 5)).collect();
            let (wb, xb) = (cuda.upload(&w).unwrap(), cuda.upload(&x).unwrap());
            let mut want = cuda.upload(&vec![f32::NAN; tokens * rows]).unwrap();
            let mut got = cuda.upload(&vec![f32::NAN; tokens * rows]).unwrap();
            let grid = Grid::of([rows / 8, tokens.div_ceil(8), 1], [4, 2, 4]);
            let (r, zx) = (rows as u32, (values / 4) as u32);
            let (xs, tx) = (tokens as u32 * 3 * zx, 3 * zx);
            // The second input from a tile on, of a matrix of more than one, and the third from another on.
            let (s2, s3) = if tiles > 2 { (tiles / 3, 2 * tiles / 3) } else { (u32::MAX / 8, u32::MAX / 8) };
            let (ty, ys, n) = (r / 4, (tokens * rows / 4) as u32, tokens as u32);
            let (r2, r3) = (8 * s2, 8 * s3);
            d.tokens::<4, 0>(grid, &wb, &xb, &mut want, r, steps, r2, r3, zx, xs, tx, ty, ys, n, &wb, 0).unwrap();
            k.tokens::<4>(grid, c, m, s, &xb, &mut got, tiles, steps, p.base, p.count, s2, s3, zx, xs, tx, ty, ys, n)
                .unwrap();
            let (got, want) = (got.read().unwrap(), want.read().unwrap());
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                let at = format!("{rows} rows of {values}: token {}, row {}", i / rows, i % rows);
                assert_eq!(a.to_bits(), b.to_bits(), "{at}: {a} {b}");
            }
        }
    }

    /// How long a token's products of a layer take, of the matrix as it is and packed: run alone, by `--ignored`.
    #[test]
    #[ignore = "a bench"]
    fn bench() {
        let cuda = Cuda::new().unwrap();
        let (k, d) = (kernels::Kernels::load(&cuda).unwrap(), dense::Kernels::load(&cuda).unwrap());
        for (rows, values, normed) in [(8608usize, 2304usize, true), (2304, 3072, false)] {
            let copies = (200 << 20) / (rows * values * 2);
            // One value in some 7000 needs a side, as Inkling-2's do.
            let one = |i: usize| match hash(i) {
                h if h.is_multiple_of(7000) => 0x3000,
                h => (h & 0x80ff) as u32 | (0x3a - (h >> 20 & 0xff).leading_zeros().saturating_sub(56).min(5)) << 8,
            };
            let w: Vec<u32> = (0..rows * values / 2).map(|i| one(2 * i) | one(2 * i + 1) << 16).collect();
            let ws: Vec<_> = (0..copies).map(|_| cuda.upload(&w).unwrap()).collect();
            let ps: Vec<_> = (0..copies).map(|_| laid(&cuda, &w, values)).collect();
            println!("{rows} x {values}: {} sides of {} lanes' steps", ps[0].count, rows / 8 * values / 128 * 32);
            let xb = cuda.upload(&(0..values).map(value).collect::<Vec<_>>()).unwrap();
            let mut y = cuda.upload(&vec![0.0f32; rows]).unwrap();
            let grid = Grid::of([1, rows / 8, 1], [4, 2, 4]);
            let (steps, tiles, r) = ((values / 128) as u32, (rows / 8) as u32, rows as u32);
            let (xs, ys, one) = ((values / 4) as u32, r / 4, u32::MAX);
            for round in 0..3 {
                for packed in [false, true] {
                    cuda.sync().unwrap();
                    let t = std::time::Instant::now();
                    let n = 2000;
                    for i in 0..n {
                        let (w, p) = (&ws[i % copies], &ps[i % copies]);
                        let (c, m, s) = (&p.codes, &p.marks, &p.sides);
                        match (packed, normed) {
                            (false, true) => d.token::<1, 4, 0>(
                                grid, w, &xb, &xb, &mut y, r, steps, 1e-6, one, one, 0, xs, 0, xs, 0, ys, ys, 1, w, 0,
                            ),
                            (false, false) => d.token::<0, 4, 0>(
                                grid, w, &xb, &xb, &mut y, r, steps, 1e-6, one, one, 0, xs, 0, xs, 0, ys, ys, 1, w, 0,
                            ),
                            (true, true) => k.token::<1, 2>(
                                grid, c, m, s, &xb, &xb, &mut y, tiles, steps, p.base, p.count, 1e-6, one, one, 0, xs,
                                0, xs, 0, ys, ys, 1,
                            ),
                            (true, false) => k.token::<0, 2>(
                                grid, c, m, s, &xb, &xb, &mut y, tiles, steps, p.base, p.count, 1e-6, one, one, 0, xs,
                                0, xs, 0, ys, ys, 1,
                            ),
                        }
                        .unwrap();
                    }
                    cuda.sync().unwrap();
                    if round > 0 {
                        println!("  packed {packed}: {:.1} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);
                    }
                }
            }
        }
    }
}
