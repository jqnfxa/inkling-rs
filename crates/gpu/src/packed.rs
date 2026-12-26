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

/// The words of a part of a matrix that a thread packs at least.
const PART: usize = 1 << 22;

/// Packs the BF16 matrix `w` of rows of `k` values, two a word, the first in the low half: of a multiple of 8 rows, of
/// a multiple of 128 values, 3072 at most. Of a large one, threads pack a part each.
pub fn pack(w: &[u32], k: usize) -> Packed {
    let (steps, rows) = (k / STEP, w.len() / (k / 2).max(1));
    assert!(k.is_multiple_of(STEP) && (1..=STEPS).contains(&steps), "rows of {k} values");
    assert!(rows.is_multiple_of(TILE) && w.len() == rows * k / 2, "{} words of rows of {k}", w.len());
    let tiles = rows / TILE;
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(w.len() / PART).max(1);
    let each = tiles.div_ceil(threads).max(1);
    let parts = || w.chunks(each * TILE * k / 2);
    let mut count = [0usize; 256];
    std::thread::scope(|s| {
        let counts: Vec<_> = parts().map(|w| s.spawn(|| exponents(w))).collect();
        for of in counts {
            let of = of.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            count.iter_mut().zip(of).for_each(|(all, of)| *all += of);
        }
    });
    // The base that leaves the fewest values out, the largest of as many.
    let inside = |&base: &usize| count[base..base + 8].iter().sum::<usize>();
    let base = (0..=120).max_by_key(inside).unwrap_or(0) as u8;
    let (mut codes, mut marks, mut sides) = (vec![0; tiles * steps * 384], vec![0; tiles * 64], vec![]);
    std::thread::scope(|s| {
        let to = codes.chunks_mut(each * steps * 384).zip(marks.chunks_mut(each * 64));
        let packed: Vec<_> =
            parts().zip(to).map(|(w, (c, m))| (s.spawn(move || pack_part(w, k, base, c)), m)).collect();
        for (of, marks) in packed {
            let (of, own) = of.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            // A part's first side is after those of the parts before.
            let before = (sides.len() / 8) as u32;
            for (to, [mask, side]) in marks.as_chunks_mut::<2>().0.iter_mut().zip(of) {
                *to = [mask, before + side];
            }
            sides.extend(own);
        }
    });
    Packed { codes, marks, sides, base: base.into() }
}

/// How many values of `w` have each upper 7 bits of the exponent.
fn exponents(w: &[u32]) -> [usize; 256] {
    let mut count = [0usize; 256];
    for pair in w {
        let [_, a, _, b] = pair.to_le_bytes();
        count[usize::from(a & 0x7f)] += 1;
        count[usize::from(b & 0x7f)] += 1;
    }
    count
}

/// Packs `w`, tiles of a matrix of rows of `k` values, into `codes`, of `base`: gives the tiles' marks, whose sides are
/// counted from the first of `w`, and the sides.
fn pack_part(w: &[u32], k: usize, base: u8, codes: &mut [u32]) -> (Vec<[u32; 2]>, Vec<u32>) {
    let (mut marks, mut sides) = (vec![], vec![]);
    for (tile, codes) in w.chunks_exact(TILE * k / 2).zip(codes.chunks_exact_mut(k / STEP * 384)) {
        for lane in 0..32 {
            let mut mark = [0, (sides.len() / 8) as u32];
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
                    mark[0] |= 1 << s;
                    sides.extend(side);
                }
            }
            marks.push(mark);
        }
    }
    (marks, sides)
}

/// Of each row of the BF16 matrix `w` of rows of `k` values, two words that [`token`](kernels) multiplies it by, as
/// `kernite_dense::packed` packs and multiplies it with the others of its part, of `parts` rows each, one part after
/// another: the inverse of the power of two that takes its greatest magnitude to 8 or more and below 16, as an f32's
/// bits; and how many steps of 16 values its sum of FP16 takes before it first goes to the one of f32, as it does each
/// 12 steps after.
pub fn rows(w: &[u32], k: usize, parts: &[usize]) -> Vec<u32> {
    let mut of = w.chunks_exact(k / 2);
    let mut out = vec![];
    for &rows in parts {
        let panels = rows.div_ceil(128).max(1);
        for (r, row) in of.by_ref().take(rows).enumerate() {
            let most = row.iter().flat_map(|p| [p & 0x7fff, p >> 16 & 0x7fff]).max().unwrap_or(0) >> 7;
            let phase = 2 * (r / 32 / panels) + (r >> 1 & 1);
            out.extend([(most.max(20) - 3) << 23, ((12 - phase) % 12) as u32]);
        }
    }
    out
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

    /// The bits of the power of two that takes a magnitude of the bits `most` to 8 or more and below 16, and of its
    /// inverse, as `kernite_dense::packed` has them: of one below 2^-107, as 0 is, 2^110.
    fn power(scale: f32, inverse: f32, most: u32) {
        let (e, bits): (u32, u32);
        shr.u32(e, most, 23);
        max.u32(e, e, 20);
        sub.u32(bits, 257, e);
        shl.b32(bits, bits, 23);
        mov.b32(scale, bits);
        sub.u32(bits, e, 3);
        shl.b32(bits, bits, 23);
        mov.b32(inverse, bits);
    }

    /// The pairs `a` of a lane's row, times the row's `scale`, as FP16.
    fn halves(h: [f16x2; 16], a: [bf16x2; 16], scale: f32) {
        for i in 0..16 {
            let (low, high): (bf16, bf16);
            let (l, u): (f32, f32);
            mov.b32((low, high), a[i]);
            cvt.f32.bf16(l, low);
            cvt.f32.bf16(u, high);
            mul.rn.f32(l, l, scale);
            mul.rn.f32(u, u, scale);
            cvt.rn.f16x2.f32(h[i], u, l);
        }
    }

    /// Adds the lane's two sums of FP16 in `t` to `acc`.
    fn add_halves(acc: [f32; 2], t: f16x2) {
        let (low, high): (f16, f16);
        let (l, h): (f32, f32);
        mov.b32((low, high), t);
        cvt.f32.f16(l, low);
        cvt.f32.f16(h, high);
        add.rn.f32(acc[0], acc[0], l);
        add.rn.f32(acc[1], acc[1], h);
    }

    /// A step's 8 `mma`s of the tokens' pairs `b` and the rows' `a`, FP16 products added to sums of FP16, `t` of the 8
    /// tokens there are and `none` of the 8 there are not; before the one that `left` of a lane says, and each 12th
    /// after, its sums go to `acc`, as those of `kernite_dense::packed`'s `gemm` do: 192 products at most, which FP16
    /// holds.
    fn multiply(acc: [f32; 2], t: f16x2, left: u32, b: [f16x2; 16], a: [f16x2; 16]) {
        let (zero, none): (f16x2, f16x2);
        let full: pred;
        mov.b32(zero, 0);
        mov.b32(none, 0);
        for m in 0..8 {
            setp.eq.u32(full, left, 0);
            let (low, high): (f16, f16);
            let (l, h): (f32, f32);
            mov.b32((low, high), t);
            cvt.f32.f16(l, low);
            cvt.f32.f16(h, high);
            if full {
                add.rn.f32(acc[0], acc[0], l);
                add.rn.f32(acc[1], acc[1], h);
                mov.b32(t, 0);
                mov.u32(left, 12);
            }
            sub.u32(left, left, 1);
            mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16(
                (t, none),
                (b[2 * m], zero, b[2 * m + 1], zero),
                (a[2 * m], a[2 * m + 1]),
                (t, none),
            );
        }
    }

    /// What the lane multiplies by of its tile's rows, of `rows`, [`rows`](super::rows)' words: the scale of row `g`,
    /// whose values it has, `scale`; the inverses of those of rows `2 c` and `2 c + 1`, whose sums it has, `inverse`;
    /// and how many steps of 16 values their first sum takes, `left`.
    fn row_words(scale: f32, inverse: [f32; 2], left: u32, rows: u64, tile: u32, g: u32, c: u32) {
        let e: u32;
        let at: u64;
        mad.lo.u32(e, tile, 8, g);
        mad.wide.u32(at, e, 8, rows);
        ld.global.nc.f32(scale, [at]);
        rcp.rn.f32(scale, scale);
        mad.lo.u32(e, tile, 4, c);
        mad.wide.u32(at, e, 16, rows);
        ld.global.nc.f32(inverse[0], [at]);
        ld.global.nc.u32(left, [at + 4]);
        ld.global.nc.f32(inverse[1], [at + 8]);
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
        rows: *const u32,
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
        // The token's scale, by its greatest magnitude, the warp's of its lanes'.
        let (peak, other): (u32, u32);
        let (up, down): (f32, f32);
        mov.u32(peak, 0);
        for u in 0..96 - 24 * P {
            mov.b32(other, xv[u]);
            and.b32(other, other, 0x7fff_ffff);
            max.u32(peak, peak, other);
        }
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, peak, half, 31, 0xffffffff);
            max.u32(peak, peak, other);
        }
        power(up, down, peak);
        let (xw, xr): (u32, u32);
        let pair: f16x2;
        mad.lo.u32(k, i, 2, h);
        mad.lo.u32(k, c, 8, k);
        mov.u32(xw, xb);
        mad.lo.u32(xw, k, 4, xw);
        for u in 0..48 - 12 * P {
            setp.le.u32(past, np, (32 * u) as u32);
            if past {
                bra(kept);
            }
            mul.rn.f32(xv[2 * u], xv[2 * u], up);
            mul.rn.f32(xv[2 * u + 1], xv[2 * u + 1], up);
            cvt.rn.f16x2.f32(pair, xv[2 * u + 1], xv[2 * u]);
            st.shared.b32([xw + (128 * u) as u32], pair);
        }
        label(kept);
        bar.sync(0);
        let (acc, t): ([f32; 2], f16x2);
        let (a, b, w): ([bf16x2; 16], [f16x2; 16], [f16x2; 16]);
        let (scale, inverse, left, g8): (f32, [f32; 2], u32, u32);
        for r in 0..2 {
            mov.f32(acc[r], 0.0);
        }
        mov.b32(t, 0);
        mad.lo.u32(g8, i, 2, h);
        let info: u64;
        mov.u64(info, rows);
        row_words(scale, inverse, left, info, tile, g8, c);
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
            halves(w, a, scale);
            mad.lo.u32(far, s, 256, xr);
            for f in 0..4 {
                let (to, j) = ((128 * (f / 2) + 16 * (f % 2)) as u32, 4 * f);
                ld.shared.v4.b32((b[j], b[j + 1], b[j + 2], b[j + 3]), [far + to]);
            }
            add.u32(far, s, S as u32);
            setp.lt.u32(more, far, steps);
            mad.lo.u32(k, far, 96, e);
            fetch::<S, { st }>(q, d, words, table, k, most, more, mask, far, own, count, stream);
            multiply(acc, t, left, b, w);
            add.u32(s, s, 1);
        }
        bra(round);
        label(summed);
        add_halves(acc, t);
        for r in 0..2 {
            mul.rn.f32(acc[r], acc[r], inverse[r]);
            mul.rn.f32(acc[r], acc[r], down);
        }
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
    /// first operand, so that lane `c + 4 g` has token g's sums of rows `2 c` and `2 c + 1`. The inputs are as
    /// `kernite_dense::packed`'s `pack_tokens` packs them, 32 at most: the first `words` words of `x`, and the inverses
    /// of their scales, `inv`; of three inputs, as `token`'s, the tokens' second are `apart` inputs on from their
    /// first. A lane loads its codes as `token`'s does, and its token's pairs of a step while it multiplies the step
    /// before. A lane past the tokens loads another's, or none past `x`, and writes none.
    #[instances(4)]
    pub extern "ptx-kernel" fn tokens<const S: usize>(
        codes: *const u32,
        marks: *const u32,
        sides: *const u32,
        rows: *const u32,
        x: *const u32,
        inv: *const f32,
        y: *mut f32,
        tiles: u32,
        steps: u32,
        base: u32,
        count: u32,
        second: u32,
        third: u32,
        apart: u32,
        words: u32,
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
        mad.lo.u32(input, j, apart, tok);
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
        let (coded, table): (u64, u64);
        mov.u64(coded, codes);
        mov.u64(table, sides);
        mul.lo.u32(high, base, 0x0101_0101);
        for st in 0..S {
            mov.u32(s, st as u32);
            setp.lt.u32(more, s, steps);
            mad.lo.u32(k, s, 96, e);
            fetch::<S, { st }>(q, d, coded, table, k, most, more, mask, s, own, count, stream);
        }
        // The lane's pairs of its input: of step s, `8192 s` words on from `bx`, of its `mma` m `1024 m` more, and its
        // second there 64 more; two sets of registers, a round's and the next's. Its last is 7232 on from its first.
        let (bx, g, place, xe): (u32, u32, u32, u32);
        let xf: [f16x2; 32];
        let undo: f32;
        let info: u64;
        for u in 0..32 {
            mov.b32(xf[u], 0);
        }
        mad.lo.u32(g, i, 2, h);
        mov.f32(undo, 0.0);
        and.b32(place, input, 7);
        and.b32(bx, input, 24);
        mad.lo.u32(place, bx, 2, place);
        setp.lt.u32(has, input, 32);
        mad.wide.u32(at, place, 4, inv);
        if has {
            ld.global.nc.f32(undo, [at]);
        }
        and.b32(place, input, 7);
        mad.lo.u32(bx, bx, 4, place);
        mad.lo.u32(bx, bx, 4, c);
        selp.u32(bx, bx, words, has);
        and.b32(bx, bx, 0x7fff_ffff);
        add.u32(xe, bx, 7232);
        setp.lt.u32(has, xe, words);
        mad.wide.u32(at, bx, 4, x);
        for u in 0..16 {
            if has {
                ld.global.nc.b32(xf[u], [at + (4096 * (u / 2) + 256 * (u % 2)) as i32]);
            }
        }
        let (acc, t): ([f32; 2], f16x2);
        let (a, b, w): ([bf16x2; 16], [f16x2; 16], [f16x2; 16]);
        let (scale, inverse, left): (f32, [f32; 2], u32);
        for r in 0..2 {
            mov.f32(acc[r], 0.0);
        }
        mov.b32(t, 0);
        mov.u64(info, rows);
        row_words(scale, inverse, left, info, tile, g, c);
        mov.u32(s, 0);
        label(round);
        for st in 0..S {
            let (cur, next) = (16 * (st % 2), 16 - 16 * (st % 2));
            setp.ge.u32(past, s, steps);
            if past {
                bra(summed);
            }
            decode::<S, { st }>(a, q, d, high);
            halves(w, a, scale);
            for u in 0..16 {
                mov.b32(b[u], xf[cur + u]);
            }
            add.u32(far, s, 1);
            setp.lt.u32(more, far, steps);
            mad.lo.u32(k, far, 8192, bx);
            selp.u32(k, k, words, more);
            and.b32(k, k, 0x7fff_ffff);
            add.u32(xe, k, 7232);
            setp.lt.u32(has, xe, words);
            mad.wide.u32(at, k, 4, x);
            for u in 0..16 {
                if has {
                    ld.global.nc.b32(xf[next + u], [at + (4096 * (u / 2) + 256 * (u % 2)) as i32]);
                }
            }
            add.u32(far, s, S as u32);
            setp.lt.u32(more, far, steps);
            mad.lo.u32(k, far, 96, e);
            fetch::<S, { st }>(q, d, coded, table, k, most, more, mask, far, own, count, stream);
            multiply(acc, t, left, b, w);
            add.u32(s, s, 1);
        }
        bra(round);
        label(summed);
        add_halves(acc, t);
        for r in 0..2 {
            mul.rn.f32(acc[r], acc[r], inverse[r]);
            mul.rn.f32(acc[r], acc[r], undo);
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

    /// `y[t][r]`, row `r` of a matrix packed, as [`token`] has its `codes`, `marks`, `sides`, `tiles`, `steps`, `base`
    /// and `count`, times token `t`'s input `x`, rounded to the nearest BF16: of the matrix's BF16 values as they are,
    /// in sums of f32, a chain of a row's `mma`s from +0, the bits of [`dense`](crate::dense)'s `tokens`. Token `t`'s
    /// input is `t tx` runs of 4 floats on in `x`, of `xs` runs, and its products `t ty` on in `y`, of `ys`. Of `K =
    /// 1`, only the tiles of 16 rows that `keep` `[marks_of][kept]` marks, not 0, for one of `marks_of` tokens, 32 at
    /// most.
    ///
    /// A block is a warp, `[4][2][4]`, a tile of rows, `ctaid.x`, and 8 tokens, `8 ctaid.y` on, which are the rows `g`
    /// of the `mma`s' first operand, as [`tokens`]' are: so 1 token takes as long as 8. A lane loads its codes 2 steps
    /// ahead and its token's pairs one. Of the vocabulary head of Inkling-2, 926 MB of BF16, on this PC, 1 token and 8
    /// take 0.84 ms, where `dense`'s of the matrix as it is took 1.09 and 1.21; and of a token's tiles kept, 28 us,
    /// where 34.
    #[instances(0, 1)]
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn head<const K: usize>(
        codes: *const u32,
        marks: *const u32,
        sides: *const u32,
        x: *const f32,
        y: *mut f32,
        tiles: u32,
        steps: u32,
        base: u32,
        count: u32,
        xs: u32,
        tx: u32,
        ty: u32,
        ys: u32,
        tokens: u32,
        keep: *const u32,
        kept: u32,
        marks_of: u32,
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
        // Of `K = 1`, a tile of 16 rows that no token's marks have has nothing to do: of a token each, the lanes load
        // the marks, and end alike by their vote.
        if K == 1 {
            let (mark, half): (u32, u32);
            shr.u32(half, tile, 1);
            setp.ge.u32(past, half, kept);
            if past {
                ret();
            }
            mov.u32(mark, 0);
            setp.lt.u32(has, lane, marks_of);
            mad.lo.u32(k, lane, kept, half);
            mad.wide.u32(at, k, 4, keep);
            if has {
                ld.global.nc.u32(mark, [at]);
            }
            setp.ne.u32(has, mark, 0);
            vote.sync.ballot.b32(mark, has, 0xffffffff);
            setp.eq.u32(past, mark, 0);
            if past {
                ret();
            }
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
        let (q, d): ([u32; 24], [u32; 16]);
        for r in 0..24 {
            mov.u32(q[r], 0);
        }
        let (coded, table): (u64, u64);
        mov.u64(coded, codes);
        mov.u64(table, sides);
        mul.lo.u32(high, base, 0x0101_0101);
        for st in 0..2 {
            mov.u32(s, st as u32);
            setp.lt.u32(more, s, steps);
            mad.lo.u32(k, s, 96, e);
            fetch::<2, { st }>(q, d, coded, table, k, most, more, mask, s, own, count, stream);
        }
        // The lane's pairs of its token, `bx` on, of the `2 xs` of `x`: of step s, `64 s + 4 u + c`, u to 16, two sets
        // of registers, a round's and the next's.
        let (bx, xs2, xe): (u32, u32, u32);
        let xf: [f32; 64];
        shl.b32(xs2, xs, 1);
        for u in 0..64 {
            mov.f32(xf[u], 0.0);
        }
        mul.lo.u32(bx, tok, tx);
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
        let zero: bf16x2;
        mov.b32(zero, 0);
        for r in 0..4 {
            mov.f32(acc[r], 0.0);
        }
        mov.u32(s, 0);
        label(round);
        for st in 0..2 {
            let (cur, next) = (32 * (st % 2), 32 - 32 * (st % 2));
            setp.ge.u32(past, s, steps);
            if past {
                bra(summed);
            }
            decode::<2, { st }>(a, q, d, high);
            for u in 0..16 {
                cvt.rn.bf16x2.f32(b[u], xf[cur + 2 * u + 1], xf[cur + 2 * u]);
            }
            add.u32(far, s, 1);
            mad.lo.u32(k, far, 64, bx);
            add.u32(xe, k, 60);
            setp.lt.u32(has, xe, xs2);
            mad.wide.u32(at, k, 8, x);
            for u in 0..16 {
                if has {
                    ld.global.nc.v2.f32((xf[next + 2 * u], xf[next + 2 * u + 1]), [at + (32 * u) as i32]);
                }
            }
            add.u32(far, s, 2);
            setp.lt.u32(more, far, steps);
            mad.lo.u32(k, far, 96, e);
            fetch::<2, { st }>(q, d, coded, table, k, most, more, mask, far, own, count, stream);
            for m in 0..8 {
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (acc[0], acc[1], acc[2], acc[3]),
                    (b[2 * m], zero, b[2 * m + 1], zero),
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

    /// The BF16 values of the tiles from `first` on of a matrix packed, of `tiles` of `steps` steps, `base` and `count`
    /// sides, into `w` `[8 many][64 steps]`, two a word: the matrix that [`pack`](super::pack) packed. A block is a
    /// warp, `[4][8]`, a step, `ctaid.x`, of the 8 rows of tile `first + ctaid.y`, of `many`.
    pub extern "ptx-kernel" fn unpack(
        codes: *const u32,
        marks: *const u32,
        sides: *const u32,
        w: *mut u32,
        tiles: u32,
        steps: u32,
        base: u32,
        count: u32,
        first: u32,
        many: u32,
    ) {
        let stream: b64;
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        let (c, g, s, own, tile, e, k, most, high, mask, side): (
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
        let (past, more): (pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(s, ctaid.x);
        mov.u32(own, ctaid.y);
        setp.ge.u32(past, s, steps);
        if past {
            ret();
        }
        setp.ge.u32(past, own, many);
        if past {
            ret();
        }
        add.u32(tile, first, own);
        setp.ge.u32(past, tile, tiles);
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
        let k_lane: u32;
        mad.lo.u32(k_lane, g, 4, c);
        mov.u32(k, k_lane);
        mad.lo.u32(e, tile, steps, s);
        mad.lo.u32(e, e, 96, k);
        mad.lo.u32(k, tile, 32, k);
        mad.wide.u32(at, k, 8, marks);
        ld.global.nc.v2.u32((mask, side), [at]);
        // A matrix has fewer than 2^24 sides.
        and.b32(side, side, 0xff_ffff);
        let (q, d): ([u32; 12], [u32; 8]);
        for r in 0..12 {
            mov.u32(q[r], 0);
        }
        let (words, table): (u64, u64);
        let a: [bf16x2; 16];
        mov.u64(words, codes);
        mov.u64(table, sides);
        mul.lo.u32(high, base, 0x0101_0101);
        setp.lt.u32(more, s, steps);
        fetch::<1, 0>(q, d, words, table, e, most, more, mask, s, side, count, stream);
        decode::<1, 0>(a, q, d, high);
        // Lane c has pairs `4 u + c` of its row's 64, of `u` below 16, and writes pairs `16 c..16 c + 16`, which the
        // row's 4 lanes give it.
        let (first_lane, src): (u32, u32);
        let run: [bf16x2; 16];
        sub.u32(first_lane, k_lane, c);
        for i in 0..16 {
            mov.b32(run[i], a[i]);
        }
        for part in 0..4 {
            let mine: pred;
            setp.eq.u32(mine, c, part as u32);
            for from in 0..4 {
                add.u32(src, first_lane, from as u32);
                for i in 0..4 {
                    let got: b32;
                    shfl.sync.idx.b32(got, a[4 * part + i], src, 31, 0xffffffff);
                    if mine {
                        mov.b32(run[4 * i + from], got);
                    }
                }
            }
        }
        setp.ge.u32(past, c, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        mad.lo.u32(k, own, 8, g);
        mad.lo.u32(k, k, steps, s);
        mad.lo.u32(k, k, 4, c);
        mad.wide.u32(at, k, 64, w);
        for i in 0..4 {
            st.global.v4.b32([at + (16 * i) as i32], (run[4 * i], run[4 * i + 1], run[4 * i + 2], run[4 * i + 3]));
        }
    }

    /// The products of `x`, a row of floats as it is, and of rows `picked[r]` of a matrix packed, as [`token`] has it,
    /// for `r < many`, into `y[r]`, in f32; of a row past the matrix's, minus infinity: a drafter's logits of its
    /// tokens. Where `sure[0]`, how sure the drafter is of its guesses so far, is below `least`, it writes none.
    ///
    /// A warp a product, `ctaid.x ntid.y + tid.y`, of blocks of `[32, .]`: lane l has the units `l + 32 j` of the
    /// row's, `4 steps`, 96 at most, unit `4 s + c` the 32 values of step s that lane c of the row's 4 has. A lane
    /// loads its units' codes at once, and sums each unit's products by an FMA each; the lanes add theirs up by
    /// shuffles.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn guesses(
        codes: *const u32,
        marks: *const u32,
        sides: *const u32,
        picked: *const u32,
        x: *const f32,
        y: *mut f32,
        sure: *const f32,
        least: f32,
        many: u32,
        tiles: u32,
        steps: u32,
        base: u32,
        count: u32,
    ) {
        let stream: b64;
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        let (lane, r, row, tile, g, e, k, s, c, u, most, high, mask, side): (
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
            u32,
        );
        let (past, none, more, stop): (pred, pred, pred, pred);
        let (sum, got, so_far): (f32, f32, f32);
        let at: u64;
        mov.u32(lane, tid.x);
        mov.u32(r, ctaid.x);
        mov.u32(e, ntid.y);
        mov.u32(k, tid.y);
        mad.lo.u32(r, r, e, k);
        mov.u32(e, 0);
        mad.wide.u32(at, e, 4, sure);
        ld.global.nc.f32(so_far, [at]);
        setp.lt.f32(stop, so_far, least);
        // The lanes of a warp end alike.
        vote.sync.ballot.b32(e, stop, 0xffffffff);
        setp.ne.u32(stop, e, 0);
        if stop {
            ret();
        }
        mov.f32(sum, f32::NEG_INFINITY);
        setp.ge.u32(past, r, many);
        if past {
            bra(summed);
        }
        mad.wide.u32(at, r, 4, picked);
        ld.global.nc.u32(row, [at]);
        shr.u32(tile, row, 3);
        and.b32(g, row, 7);
        setp.ge.u32(none, tile, tiles);
        if none {
            bra(summed);
        }
        mov.f32(sum, 0.0);
        mul.lo.u32(most, tiles, steps);
        mul.lo.u32(most, most, 96);
        setp.lt.u32(past, most, 65);
        if past {
            bra(summed);
        }
        sub.u32(most, most, 64);
        let (q, d): ([u32; 36], [u32; 24]);
        for i in 0..36 {
            mov.u32(q[i], 0);
        }
        let (words, table): (u64, u64);
        mov.u64(words, codes);
        mov.u64(table, sides);
        mul.lo.u32(high, base, 0x0101_0101);
        for j in 0..3 {
            add.u32(u, lane, (32 * j) as u32);
            shr.u32(s, u, 2);
            and.b32(c, u, 3);
            mad.lo.u32(k, g, 4, c);
            mad.lo.u32(e, tile, steps, s);
            mad.lo.u32(e, e, 96, k);
            mad.lo.u32(k, tile, 32, k);
            mad.wide.u32(at, k, 8, marks);
            ld.global.nc.v2.u32((mask, side), [at]);
            and.b32(side, side, 0xff_ffff);
            setp.lt.u32(more, s, steps);
            fetch::<3, { j }>(q, d, words, table, e, most, more, mask, s, side, count, stream);
        }
        for j in 0..3 {
            let a: [bf16x2; 16];
            let xv: [f32; 32];
            add.u32(u, lane, (32 * j) as u32);
            shr.u32(s, u, 2);
            and.b32(c, u, 3);
            setp.ge.u32(past, s, steps);
            if past {
                bra(summed);
            }
            decode::<3, { j }>(a, q, d, high);
            mad.lo.u32(k, s, 64, c);
            for i in 0..16 {
                mad.wide.u32(at, k, 8, x);
                ld.global.nc.v2.f32((xv[2 * i], xv[2 * i + 1]), [at + (32 * i) as i32]);
            }
            for i in 0..16 {
                let (low, up): (bf16, bf16);
                let (l, h): (f32, f32);
                mov.b32((low, up), a[i]);
                cvt.f32.bf16(l, low);
                cvt.f32.bf16(h, up);
                fma.rn.f32(sum, l, xv[2 * i], sum);
                fma.rn.f32(sum, h, xv[2 * i + 1], sum);
            }
        }
        label(summed);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, sum, half, 31, 0xffffffff);
            add.rn.f32(sum, sum, got);
        }
        setp.ge.u32(past, lane, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, r, many);
        if past {
            ret();
        }
        mad.wide.u32(at, r, 4, y);
        st.global.f32([at], sum);
    }

    /// A matrix packed, of `tiles` tiles of `steps` steps, `base` and `count` sides, and its `rows`' words, as
    /// `pack_rows` of `kernite_dense::packed` packs the matrix that it was, the same bits, into `packed` and `scales`:
    /// panels of `rounds` rounds of 192 values of 128 rows, by a grid of `[(1.5 rounds).ceil(), 16, panels]` blocks of
    /// `[4, 8]` threads, a warp each. A block is a step, `ctaid.x`, of the 8 rows of group `ctaid.y` of panel
    /// `ctaid.z`: thread y has the row's codes, 4 lanes, which trade words so that each writes 4 runs of 8 values side
    /// by side.
    pub extern "ptx-kernel" fn panels(
        codes: *const u32,
        marks: *const u32,
        sides: *const u32,
        rows: *const u32,
        packed: *mut u32,
        scales: *mut f32,
        tiles: u32,
        steps: u32,
        base: u32,
        count: u32,
        rounds: u32,
    ) {
        let stream: b64;
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        let (c, i, s, j, panel, row, tile, lane): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (e, k, n, most, high): (u32, u32, u32, u32, u32);
        let (past, more, swap): (pred, pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(i, tid.y);
        mov.u32(s, ctaid.x);
        mov.u32(j, ctaid.y);
        mov.u32(panel, ctaid.z);
        // Row `i = 2 a + k` of group `j = 2 (4 z + p) + h` is row `4 a + 2 h + k + 16 z + 32 (ctaid.z + p nctaid.z)`.
        mov.u32(n, nctaid.z);
        shl.b32(n, n, 4);
        shl.b32(row, panel, 5);
        and.b32(e, j, 6);
        mad.lo.u32(row, e, n, row);
        and.b32(e, j, 9);
        mad.lo.u32(row, e, 2, row);
        and.b32(e, i, 6);
        mad.lo.u32(row, e, 2, row);
        and.b32(e, i, 1);
        add.u32(row, row, e);
        shr.u32(tile, row, 3);
        and.b32(lane, row, 7);
        mad.lo.u32(lane, lane, 4, c);
        // The row's scale, and its values of the step: 0 past the last row, whose scale is that of a row of zeros, and
        // past the last step.
        let (scale, inverse): (f32, f32);
        let a: [bf16x2; 16];
        mov.b32(inverse, 0x0880_0000);
        for u in 0..16 {
            mov.b32(a[u], 0);
        }
        shl.b32(k, tiles, 3);
        setp.ge.u32(past, row, k);
        if past {
            bra(decoded);
        }
        mad.wide.u32(at, row, 8, rows);
        ld.global.nc.f32(inverse, [at]);
        setp.ge.u32(past, tile, tiles);
        if past {
            bra(decoded);
        }
        setp.ge.u32(past, s, steps);
        if past {
            bra(decoded);
        }
        mul.lo.u32(most, tiles, steps);
        mul.lo.u32(most, most, 96);
        setp.lt.u32(past, most, 65);
        if past {
            bra(decoded);
        }
        sub.u32(most, most, 64);
        mad.lo.u32(e, tile, steps, s);
        mad.lo.u32(e, e, 96, lane);
        let (mask, own): (u32, u32);
        mad.lo.u32(k, tile, 32, lane);
        shl.b32(high, tiles, 5);
        setp.ge.u32(past, k, high);
        if past {
            bra(decoded);
        }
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
        decode::<1, 0>(a, q, d, high);
        label(decoded);
        // Lane c has words `4 u + c` of the step, and is to have words `16 c + 4 r + t`, those of runs `4 c + r`: a
        // transpose of words `4 q + r`, q to 4, of the 4 lanes, by a trade with the lane 1 apart, then with that 2
        // apart.
        for half in [1usize, 2] {
            and.b32(k, c, half as u32);
            setp.ne.u32(swap, k, 0);
            for u in 0..16 {
                if u / 4 % (2 * half) < half {
                    // The lane's word that it gives up: the later of the two of the lower lane, the first of the other's.
                    let (gives, got): (bf16x2, bf16x2);
                    selp.b32(gives, a[u], a[u + 4 * half], swap);
                    shfl.sync.bfly.b32(got, gives, half as u32, 31, 0xffffffff);
                    selp.b32(a[u], got, a[u], swap);
                    selp.b32(a[u + 4 * half], a[u + 4 * half], got, swap);
                }
            }
        }
        setp.ge.u32(past, c, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, i, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, j, 16);
        if past {
            ret();
        }
        let h: [f16x2; 16];
        rcp.rn.f32(scale, inverse);
        halves(h, a, scale);
        mad.lo.u32(e, panel, 16, j);
        mad.lo.u32(e, e, 8, i);
        mad.wide.u32(at, e, 4, scales);
        setp.ge.u32(past, c, 1);
        if past {
            bra(kept);
        }
        setp.ge.u32(past, s, 1);
        if past {
            bra(kept);
        }
        st.global.f32([at], inverse);
        label(kept);
        // The lane's 32 values are the row's from `32 (4 s + c)` on: of a panel's `6 rounds` such, those there are.
        mul.lo.u32(n, rounds, 6);
        mad.lo.u32(k, s, 4, c);
        setp.ge.u32(past, k, n);
        if past {
            bra(written);
        }
        mad.lo.u32(k, panel, n, k);
        // Of runs r, 0 and 2 are a grid of blocks along y apart, and 1 and 3 a block's threads along y past them.
        let (half, group, wide, deep): (u32, u32, u32, u32);
        mov.u32(wide, ntid.y);
        mov.u32(deep, nctaid.y);
        mov.u32(half, i);
        label(halfs);
        setp.ge.u32(past, half, 16);
        if past {
            bra(written);
        }
        mov.u32(group, j);
        label(groups);
        setp.ge.u32(past, group, 32);
        if past {
            bra(grouped);
        }
        mad.lo.u32(e, k, 32, group);
        mad.lo.u32(e, e, 16, half);
        mad.wide.u32(at, e, 16, packed);
        st.global.v4.b32([at], (h[0], h[4], h[8], h[12]));
        for t in 0..4 {
            let kept: f16x2;
            mov.b32(kept, h[4 * t]);
            mov.b32(h[4 * t], h[4 * t + 2]);
            mov.b32(h[4 * t + 2], kept);
        }
        add.u32(group, group, deep);
        bra(groups);
        label(grouped);
        for t in 0..4 {
            mov.b32(h[4 * t], h[4 * t + 1]);
            mov.b32(h[4 * t + 2], h[4 * t + 3]);
        }
        add.u32(half, half, wide);
        bra(halfs);
        label(written);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::kernels as dense;
    use ik_model::numerics::dense as plainly;
    use kernite_cuda::{Buffer, Cuda, Grid};
    use kernite_dense::packed::kernels as many;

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

    /// A matrix packed on the GPU, and its rows' words.
    struct Laid {
        rows: Buffer<u32>,
        codes: Buffer<u32>,
        marks: Buffer<u32>,
        sides: Buffer<u32>,
        base: u32,
        count: u32,
    }

    fn laid(cuda: &Cuda, w: &[u32], k: usize, parts: &[usize]) -> Laid {
        let mut p = pack(w, k);
        let count = (p.sides.len() / 8) as u32;
        p.sides.resize(p.sides.len().max(8), 0);
        let up = |x: &[u32]| cuda.upload(x).unwrap();
        Laid {
            rows: up(&rows(w, k, parts)),
            codes: up(&p.codes),
            marks: up(&p.marks),
            sides: up(&p.sides),
            base: p.base,
            count,
        }
    }

    /// The products of the rows `w` of `k` values and the `tokens` tokens of `x`, `[tokens][rows]`, as a prompt's are,
    /// by `kernite_dense::packed`.
    fn prompt(cuda: &Cuda, d: &many::Kernels, w: &[u32], x: &[f32], k: usize) -> Vec<f32> {
        let (rows, tokens, rounds) = (w.len() / (k / 2), x.len() / k, k.div_ceil(192));
        let (wide, long) = (rows.div_ceil(128), tokens.div_ceil(128));
        let words = |panels: usize| cuda.alloc::<u32>(panels * rounds * 12288).unwrap();
        let scales = |panels: usize| cuda.alloc::<f32>(panels * 128).unwrap();
        let ((mut wp, mut ws), (mut xp, mut xs)) = ((words(wide), scales(wide)), (words(long), scales(long)));
        let (wb, xb) = (cuda.upload(w).unwrap(), cuda.upload(x).unwrap());
        let mut y = cuda.upload(&vec![f32::NAN; tokens * rows]).unwrap();
        let (runs, n) = ((k / 8) as u32, rounds as u32);
        d.pack_rows(Grid::of([8, 16, wide], [128, 2, 1]), &wb, &mut wp, &mut ws, runs, n, rows as u32).unwrap();
        d.pack_tokens(Grid::of([16, 8, long], [128, 2, 1]), &xb, &mut xp, &mut xs, runs, n, tokens as u32).unwrap();
        let grid = Grid::of([wide, long, 1], [4, 32, 2]).with_shared(24576);
        d.gemm(grid, &wp, &ws, &xp, &xs, &mut y, n, (rows / 4) as u32, tokens as u32).unwrap();
        y.read().unwrap()
    }

    /// The products of a token of a matrix packed are those of it in a prompt, bit for bit: of tokens each alone,
    /// normed and not, of three inputs. It runs where a GPU is.
    #[test]
    fn a_tokens_products_are_those_of_it_in_a_prompt() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = kernels::Kernels::load(&cuda).unwrap();
        let (d, norms) = (many::Kernels::load(&cuda).unwrap(), dense::Kernels::load(&cuda).unwrap());
        for (parts, values) in
            [([8usize, 8, 8], 128usize), ([32, 8, 16], 640), ([392, 136, 24], 2304), ([120, 256, 40], 3072)]
        {
            let rows: usize = parts.iter().sum();
            let w = weights(rows, values, 7);
            let p = laid(&cuda, &w, values, &parts);
            assert!(p.count > 0 || rows < 50, "no value of {rows} rows of {values} needs a side");
            let tokens = 3;
            // Inputs of all sizes: a token's scale is its own.
            let of = |len: usize, seed: usize| -> Vec<f32> {
                (0..len).map(|i| 3.0 * value(i + seed) * 2f32.powi((i / values % 7) as i32 * 5 - 15)).collect()
            };
            let (x, g) = (of(tokens * 3 * values, 5), (0..3 * values).map(|i| value(i + 91)).collect::<Vec<_>>());
            let (xb, gb) = (cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
            let grid = Grid::of([tokens, rows / 8, 1], [4, 2, 4]);
            let runs = |f: usize| (f / 4) as u32;
            let (steps, tiles) = ((values / 128) as u32, (rows / 8) as u32);
            let (s2, s3) = ((parts[0] / 8) as u32, ((parts[0] + parts[1]) / 8) as u32);
            let (zx, xs, ty, ys) = (runs(values), runs(tokens * 3 * values), runs(rows), runs(tokens * rows));
            let (gs, tx, n) = (runs(3 * values), runs(3 * values), tokens as u32);
            for normed in [false, true].into_iter().filter(|&normed| !normed || values <= 2304) {
                let mut got = cuda.upload(&vec![f32::NAN; tokens * rows]).unwrap();
                let (c, m, s, r) = (&p.codes, &p.marks, &p.sides, &p.rows);
                match normed {
                    true => k.token::<1, 2>(
                        grid, c, m, s, r, &xb, &gb, &mut got, tiles, steps, p.base, p.count, 1e-6, s2, s3, zx, xs, zx,
                        gs, tx, ty, ys, n,
                    ),
                    false => k.token::<0, 2>(
                        grid, c, m, s, r, &xb, &gb, &mut got, tiles, steps, p.base, p.count, 1e-6, s2, s3, zx, xs, zx,
                        gs, tx, ty, ys, n,
                    ),
                }
                .unwrap();
                let got = got.read().unwrap();
                let mut first = 0;
                for (j, part) in parts.into_iter().enumerate() {
                    // The part's input of each token, in a batch of 130 with others before and after.
                    let mut batch = of(130 * values, 1234 + j);
                    let at = |t: usize| [0, 77, 129][t] * values;
                    for t in 0..tokens {
                        let mut row = x[(3 * t + j) * values..][..values].to_vec();
                        if normed {
                            let (xb, gb) =
                                (cuda.upload(&row).unwrap(), cuda.upload(&g[j * values..][..values]).unwrap());
                            let mut y = cuda.alloc::<f32>(values).unwrap();
                            norms
                                .norm(Grid::of([1, 1, 1], [32, 1, 1]), &xb, &gb, &mut y, runs(values), 1, 1e-6)
                                .unwrap();
                            row = y.read().unwrap();
                        }
                        batch[at(t)..at(t) + values].copy_from_slice(&row);
                    }
                    let of = &w[first * values / 2..][..part * values / 2];
                    let want = prompt(&cuda, &d, of, &batch, values);
                    // Those of the plain arithmetic, but for a few sums next to a tie.
                    let of: Vec<f32> = of.iter().flat_map(|p| [p << 16, p & 0xffff_0000]).map(f32::from_bits).collect();
                    let plain: Vec<f32> = batch.chunks_exact(values).flat_map(|x| plainly(&of, x, 0, part)).collect();
                    let apart = plain.iter().zip(&want).filter(|(a, b)| a != b).count();
                    assert!(apart * 50 <= want.len(), "{part} rows of {values}: {apart} of {} sums apart", want.len());
                    for t in 0..tokens {
                        for r in 0..part {
                            let (a, b) = (got[t * rows + first + r], want[at(t) / values * part + r]);
                            let at = format!("{part} rows of {values}, normed {normed}: input {j}, token {t}, row {r}");
                            assert_eq!(a.to_bits(), b.to_bits(), "{at}: {a} {b}");
                        }
                    }
                    first += part;
                }
            }
        }
    }

    /// The products of 8 tokens a block are those of a prompt, bit for bit, of a count of tokens past whole blocks and
    /// of three inputs; and each part's panels are those that `pack_rows` packs of the matrix as it was, bit for bit,
    /// the zeros past its last row and value too. It runs where a GPU is.
    #[test]
    fn tokens_products_are_a_prompts_and_the_panels_are_those_of_the_matrix_as_it_was() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let (k, d) = (kernels::Kernels::load(&cuda).unwrap(), many::Kernels::load(&cuda).unwrap());
        for (parts, values) in
            [([8usize, 0, 0], 128usize), ([32, 8, 8], 640), ([256, 104, 24], 2304), ([120, 0, 0], 3072)]
        {
            let rows: usize = parts.iter().sum();
            let w = weights(rows, values, 7);
            let p = laid(&cuda, &w, values, &parts);
            let (c, m, s, tiles, steps) = (&p.codes, &p.marks, &p.sides, (rows / 8) as u32, (values / 128) as u32);
            let mut first = 0;
            for part in parts.into_iter().filter(|&part| part > 0) {
                let (rounds, wide) = (values.div_ceil(192), part.div_ceil(128));
                let room = || {
                    let (words, scales) = (vec![7u32; wide * rounds * 12288], vec![7f32; wide * 128]);
                    (cuda.upload(&words).unwrap(), cuda.upload(&scales).unwrap())
                };
                let ((mut want, mut scales), (mut got, mut mine)) = (room(), room());
                let (n, plain) = (rounds as u32, &w[first * values / 2..][..part * values / 2]);
                let (plain, runs) = (cuda.upload(plain).unwrap(), (values / 8) as u32);
                let grid = Grid::of([8, 16, wide], [128, 2, 1]);
                d.pack_rows(grid, &plain, &mut want, &mut scales, runs, n, part as u32).unwrap();
                let of = |each: usize| first / 8 * each..(first + part) / 8 * each;
                let (c, m) = (c.part(of(384 * values / 128)).unwrap(), m.part(of(64)).unwrap());
                let (r, t) = (p.rows.part(of(16)).unwrap(), (part / 8) as u32);
                let grid = Grid::of([(rounds * 192).div_ceil(128), 16, wide], [4, 8, 1]);
                k.panels(grid, &c, &m, s, &r, &mut got, &mut mine, t, steps, p.base, p.count, n).unwrap();
                assert!(got.read().unwrap() == want.read().unwrap(), "{part} rows of {values}, packed");
                assert_eq!(mine.read().unwrap(), scales.read().unwrap(), "the scales of {part} rows of {values}");
                first += part;
            }
            // Of one input 27 tokens, and of three 10 of each, one input's after another's.
            let inputs = if parts[1] > 0 { 3 } else { 1 };
            let tokens = if inputs == 3 { 10 } else { 27 };
            let of = |len: usize, seed: usize| -> Vec<f32> {
                (0..len).map(|i| 3.0 * value(i + seed) * 2f32.powi((i / values % 7) as i32 * 5 - 15)).collect()
            };
            let x = of(inputs * tokens * values, 5);
            let (rounds, runs) = (values.div_ceil(192), (values / 8) as u32);
            let mut xp = cuda.alloc::<u32>(rounds * 12288).unwrap();
            let mut xs = cuda.alloc::<f32>(128).unwrap();
            let (xb, many) = (cuda.upload(&x).unwrap(), (inputs * tokens) as u32);
            let grid = Grid::of([16, 8, 1], [128, 2, 1]);
            d.pack_tokens(grid, &xb, &mut xp, &mut xs, runs, rounds as u32, many).unwrap();
            let mut got = cuda.upload(&vec![f32::NAN; tokens * rows]).unwrap();
            let grid = Grid::of([rows / 8, tokens.div_ceil(8), 1], [4, 2, 4]);
            let (s2, s3) = match inputs {
                3 => ((parts[0] / 8) as u32, ((parts[0] + parts[1]) / 8) as u32),
                _ => (u32::MAX, u32::MAX),
            };
            let (n, words, ty) = (tokens as u32, (rounds * 12288) as u32, (rows / 4) as u32);
            k.tokens::<4>(
                grid,
                c,
                m,
                s,
                &p.rows,
                &xp,
                &xs,
                &mut got,
                tiles,
                steps,
                p.base,
                p.count,
                s2,
                s3,
                n,
                words,
                ty,
                n * ty,
                n,
            )
            .unwrap();
            let (got, mut first) = (got.read().unwrap(), 0);
            for (j, part) in parts.into_iter().enumerate().filter(|&(_, part)| part > 0) {
                let x = &x[j * tokens * values..][..tokens * values];
                let want = prompt(&cuda, &d, &w[first * values / 2..][..part * values / 2], x, values);
                for (i, b) in want.iter().enumerate() {
                    let (t, r) = (i / part, i % part);
                    let a = got[t * rows + first + r];
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{part} rows of {values}: input {j}, token {t}, row {r}: {a} {b}"
                    );
                }
                first += part;
            }
        }
    }

    /// The vocabulary head's kernels, of a matrix packed: `head`'s products of 1 to 11 tokens are those of
    /// [`dense`](crate::dense)'s `tokens` of the matrix as it was, bit for bit, of all its rows and of the tiles of 16
    /// that any of two tokens' marks have, where it writes no others; `unpack` gives the matrix as it was, of some of
    /// its tiles; and `guesses` gives the products of the rows picked, each within the rounding of a sum in any order,
    /// minus infinity of a row past the matrix's, and none where the drafter is not sure enough. It runs where a GPU
    /// is.
    #[test]
    fn a_heads_products_are_those_of_the_matrix_as_it_was() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let (k, d) = (kernels::Kernels::load(&cuda).unwrap(), dense::Kernels::load(&cuda).unwrap());
        for (rows, values) in [(16usize, 128usize), (208, 640), (1040, 2304), (256, 3072)] {
            let w = weights(rows, values, 7);
            let p = laid(&cuda, &w, values, &[rows]);
            let (c, m, s, tiles, steps) = (&p.codes, &p.marks, &p.sides, (rows / 8) as u32, (values / 128) as u32);
            let (wb, kept) = (cuda.upload(&w).unwrap(), rows / 16);
            // Two tokens' marks, each of some tiles of 16 rows, and some of neither.
            let marks: Vec<u32> = (0..2 * kept).map(|i| u32::from(hash(i + 3).is_multiple_of(3))).collect();
            let either: Vec<u32> = (0..kept).map(|i| marks[i] | marks[kept + i]).collect();
            let marks = cuda.upload(&marks).unwrap();
            for tokens in [1usize, 2, 8, 11] {
                let x: Vec<f32> = (0..tokens * values).map(|i| 3.0 * value(i + 5)).collect();
                let x = cuda.upload(&x).unwrap();
                let grid = Grid::of([rows / 8, tokens.div_ceil(8), 1], [4, 2, 4]);
                let runs = |f: usize| (f / 4) as u32;
                let (xs, tx, ty, ys) = (runs(tokens * values), runs(values), runs(rows), runs(tokens * rows));
                let (n, r, one) = (tokens as u32, rows as u32, u32::MAX);
                let room = || cuda.upload(&vec![-7.0f32; tokens * rows]).unwrap();
                let mut want = room();
                d.tokens::<4>(grid, &wb, &x, &mut want, r, steps, one, one, 0, xs, tx, ty, ys, n).unwrap();
                let want = want.read().unwrap();
                for some in [false, true] {
                    let mut got = room();
                    match some {
                        false => k.head::<0>(
                            grid, c, m, s, &x, &mut got, tiles, steps, p.base, p.count, xs, tx, ty, ys, n, &marks, 0, 0,
                        ),
                        true => k.head::<1>(
                            grid,
                            c,
                            m,
                            s,
                            &x,
                            &mut got,
                            tiles,
                            steps,
                            p.base,
                            p.count,
                            xs,
                            tx,
                            ty,
                            ys,
                            n,
                            &marks,
                            kept as u32,
                            2,
                        ),
                    }
                    .unwrap();
                    let got = got.read().unwrap();
                    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                        let (t, r) = (i / rows, i % rows);
                        let b = if some && either[r / 16] == 0 { &-7.0 } else { b };
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{rows} rows of {values}, {tokens} tokens, kept {some}: token {t}, row {r}: {a} {b}"
                        );
                    }
                }
            }
            // The matrix as it was, of the tiles from the second on.
            let (first, many) = (1u32, tiles - 1);
            let mut plain = cuda.upload(&vec![7u32; many as usize * 4 * values]).unwrap();
            let grid = Grid::of([values / 128, many as usize, 1], [4, 8, 1]);
            k.unpack(grid, c, m, s, &mut plain, tiles, steps, p.base, p.count, first, many).unwrap();
            assert!(plain.read().unwrap() == w[4 * values..], "{rows} rows of {values}, unpacked");
            // A drafter's logits of its tokens, one of them past the rows.
            let mut picked: Vec<u32> = (0..rows as u32).filter(|r| r % 3 != 1).collect();
            picked[4] = rows as u32 + 3;
            let x: Vec<f32> = (0..values).map(|i| 3.0 * value(i + 77)).collect();
            let (px, xb) = (cuda.upload(&picked).unwrap(), cuda.upload(&x).unwrap());
            let grid = Grid::of([picked.len().div_ceil(8), 1, 1], [32, 8, 1]);
            for (so_far, least) in [(0.7f32, 0.5f32), (0.3, 0.5)] {
                let mut y = cuda.upload(&vec![-7.0f32; picked.len()]).unwrap();
                let (sure, many) = (cuda.upload(&[so_far]).unwrap(), picked.len() as u32);
                k.guesses(grid, c, m, s, &px, &xb, &mut y, &sure, least, many, tiles, steps, p.base, p.count).unwrap();
                for (i, (&r, &y)) in picked.iter().zip(&y.read().unwrap()).enumerate() {
                    if so_far < least {
                        assert_eq!(y, -7.0, "logit {i} of a drafter not sure enough");
                        continue;
                    }
                    if r as usize >= rows {
                        assert_eq!(y, f32::NEG_INFINITY, "logit {i}, of a row past the matrix's");
                        continue;
                    }
                    let row = &w[r as usize * values / 2..][..values / 2];
                    let row = row.iter().flat_map(|p| [p << 16, p & 0xffff_0000]).map(f32::from_bits);
                    let (sum, all) = row.zip(&x).fold((0.0f64, 0.0f64), |(sum, all), (w, x)| {
                        let p = f64::from(w) * f64::from(*x);
                        (sum + p, all + p.abs())
                    });
                    let apart = (f64::from(y) - sum).abs();
                    assert!(apart <= 1e-6 * all, "{rows} rows of {values}, logit {i} of row {r}: {y}, of {sum}");
                }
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
            let ps: Vec<_> = (0..copies).map(|_| laid(&cuda, &w, values, &[rows])).collect();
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
                            (false, true) => d.token::<1, 4>(
                                grid, w, &xb, &xb, &mut y, r, steps, 1e-6, one, one, 0, xs, 0, xs, 0, ys, ys, 1,
                            ),
                            (false, false) => d.token::<0, 4>(
                                grid, w, &xb, &xb, &mut y, r, steps, 1e-6, one, one, 0, xs, 0, xs, 0, ys, ys, 1,
                            ),
                            (true, true) => k.token::<1, 2>(
                                grid, c, m, s, &p.rows, &xb, &xb, &mut y, tiles, steps, p.base, p.count, 1e-6, one,
                                one, 0, xs, 0, xs, 0, ys, ys, 1,
                            ),
                            (true, false) => k.token::<0, 2>(
                                grid, c, m, s, &p.rows, &xb, &xb, &mut y, tiles, steps, p.base, p.count, 1e-6, one,
                                one, 0, xs, 0, xs, 0, ys, ys, 1,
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
