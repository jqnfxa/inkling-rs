//! A drafter's matrices in 6 bits a value, and their products: near those of the matrix as it was, which is enough of
//! what guesses, as the model checks each guess. The GPU reads 3 bytes of 8 of the BF16 matrix's, and keeps as few.
//!
//! A row's values are near its scale `s` times a multiple of 4, `4 v`, `v` a whole number from -31 to 31, `s` the
//! greatest magnitude over 124, as kernite-dense's `sketch` has the vocabulary head's, laid out as it lays them: of
//! tiles of 16 rows and steps of 128 values, `codes` `[tiles][steps][3][32][4]`, of which lane `c + 4 g` of a warp has
//! rows `g` and `g + 8` and, of each 32 values `32 j` on, values `8 c` to `8 c + 7`: word `2 (j % 2)` of run `j / 2`
//! the low 4 bits of row `g`'s first 4 in the low halves of its bytes and of row `g + 8`'s in the high halves, the word
//! after those of the last 4, and word `j` of run 2 the high 2 bits of each, of row `g`'s first 4, row `g + 8`'s, row
//! `g`'s last 4 and row `g + 8`'s, from the low bits of each byte up.

/// The values of a row that a step has, and the rows of a tile.
pub const STEP: usize = 128;
pub const TILE: usize = 16;

/// A matrix in 6 bits a value, as the module says, and the scale of each of its rows.
pub struct Coarse {
    pub codes: Vec<u32>,
    pub scales: Vec<f32>,
}

/// The matrix `w` of rows of `k` values, of a multiple of 16 rows of a multiple of 128 values, in 6 bits a value. Of a
/// large one, threads make a part each.
pub fn coarse(w: &[f32], k: usize) -> Coarse {
    let rows = w.len() / k.max(1);
    assert!(k > 0 && k.is_multiple_of(STEP), "rows of {k} values");
    assert!(rows.is_multiple_of(TILE) && w.len() == rows * k, "{} values of rows of {k}", w.len());
    let (tiles, words) = (rows / TILE, k / STEP * 384);
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(w.len() >> 22).max(1);
    let each = tiles.div_ceil(threads).max(1);
    let (mut codes, mut scales) = (vec![0; tiles * words], vec![0.0; rows]);
    std::thread::scope(|s| {
        let parts = codes.chunks_mut(each * words).zip(scales.chunks_mut(each * TILE));
        for (w, (codes, scales)) in w.chunks(each * TILE * k).zip(parts) {
            s.spawn(move || {
                let tiles = codes.chunks_exact_mut(words).zip(scales.as_chunks_mut::<TILE>().0);
                w.chunks_exact(TILE * k).zip(tiles).for_each(|(w, (codes, scales))| tile(w, k, codes, scales));
            });
        }
    });
    Coarse { codes, scales }
}

/// The scale of `row`, and what takes a value of it to its whole number.
fn scale(row: &[f32]) -> (f32, impl Fn(f32) -> i32) {
    let s = row.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 124.0;
    (s, move |x: f32| if s > 0.0 { (x / (4.0 * s)).round_ties_even() as i32 } else { 0 })
}

/// Of a tile's rows `w` of `k` values, the codes and the scales.
fn tile(w: &[f32], k: usize, codes: &mut [u32], scales: &mut [f32]) {
    for (r, (row, to)) in w.chunks_exact(k).zip(scales).enumerate() {
        let (s, whole) = scale(row);
        *to = s;
        let (g, high) = (r % 8, r / 8);
        for (row, codes) in row.as_chunks::<STEP>().0.iter().zip(codes.as_chunks_mut::<384>().0) {
            for (i, &x) in row.iter().enumerate() {
                let (j, c, v) = (i / 32, i % 32 / 8, whole(x) as u32 & 63);
                let (half, byte) = (i % 8 / 4, i % 4);
                let lane = c + 4 * g;
                codes[128 * (j / 2) + 4 * lane + 2 * (j % 2) + half] |= (v & 15) << (8 * byte + 4 * high);
                codes[256 + 4 * lane + j] |= (v >> 4) << (8 * byte + 4 * half + 2 * high);
            }
        }
    }
}

/// The matrix that [`coarse`] has of `w`, of rows of `k` values, as floats.
pub fn near(w: &[f32], k: usize) -> Vec<f32> {
    w.chunks_exact(k)
        .flat_map(|row| {
            let (s, whole) = scale(row);
            row.iter().map(|&x| 4.0 * s * whole(x) as f32).collect::<Vec<_>>()
        })
        .collect()
}

#[kernite_macros::kernels]
pub mod kernels {
    /// The products of the rows of a matrix in 6 bits a value, `codes` and `scales` as [`coarse`](super::coarse) has
    /// them, `[16 tiles][128 pieces each]`, and the inputs of `tokens` tokens, 8 at most, into `y[t]`, `4 ty` floats
    /// apart, in f32. An input is `pieces` pieces of `each` steps, each as kernite-dense's `sketch_input` lays it of as
    /// many rows, a token's pieces one after another: `xq`, in two parts of whole numbers of 8 bits, and `xs`, their
    /// scales, by which the sums of whole numbers of each piece, exact, are floats: `s (h a.4v + l b.4v)`.
    ///
    /// A block is `[4][8][9]`, a tile, `ctaid.x`, and warp `tid.z` has step `9 r + tid.z` of each round r of a piece,
    /// of `rounds`: of each 32 values an `mma` sums the products of the 16 rows and the 8 tokens' first parts, and
    /// another those of their second. The first warp adds up the warps' sums through shared memory, in their order,
    /// where its lanes trade theirs, so that lane `c + 4 g` writes rows `4 c` to `4 c + 3` of token g.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn product(
        codes: *const u32,
        scales: *const f32,
        xq: *const u32,
        xs: *const f32,
        y: *mut f32,
        tiles: u32,
        each: u32,
        rounds: u32,
        pieces: u32,
        tokens: u32,
        ty: u32,
    ) {
        // Each warp's sums, `[9][32][4]`; and the block's, `[32][4]`.
        let parts: shared<[f32; 1152], 16>;
        let all: shared<[f32; 128], 16>;
        let (lc, lg, warp, lane, tile, i, r, s, piece, steps, base, sums, e): (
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
        let (past, has): (pred, pred);
        let (at, stream): (u64, b64);
        let total: [f32; 4];
        let (sa, sb): ([s32; 4], [s32; 4]);
        mov.u32(lc, tid.x);
        mov.u32(lg, tid.y);
        mov.u32(warp, tid.z);
        mov.u32(tile, ctaid.x);
        mov.u32(base, parts);
        mov.u32(sums, all);
        setp.ge.u32(past, tile, tiles);
        if past {
            ret();
        }
        setp.lt.u32(past, pieces, 1);
        if past {
            ret();
        }
        mad.lo.u32(lane, lg, 4, lc);
        mul.lo.u32(steps, pieces, each);
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        for k in 0..4 {
            mov.f32(total[k], 0.0);
        }
        mov.u32(piece, 0);
        label(each_piece);
        setp.ge.u32(past, piece, pieces);
        if past {
            bra(summed);
        }
        for k in 0..4 {
            mov.s32(sa[k], 0);
            mov.s32(sb[k], 0);
        }
        mov.u32(r, 0);
        label(round);
        setp.ge.u32(past, r, rounds);
        if past {
            bra(piece_summed);
        }
        mad.lo.u32(s, r, 9, warp);
        let q: [u32; 12];
        for k in 0..12 {
            mov.u32(q[k], 0);
        }
        // The token's words of the step, `a` and `b` of each 8 values: 0 of a token or a step there is not.
        let x: [u32; 16];
        for k in 0..16 {
            mov.u32(x[k], 0);
        }
        setp.ge.u32(past, s, each);
        if past {
            bra(loaded);
        }
        mad.lo.u32(e, piece, each, s);
        setp.lt.u32(has, e, steps);
        mad.lo.u32(i, tile, steps, e);
        mad.lo.u32(i, i, 96, lane);
        mad.wide.u32(at, i, 16, codes);
        if has {
            ld.global.nc.L2__cache_hint.v4.u32((q[0], q[1], q[2], q[3]), [at], stream);
            ld.global.nc.L2__cache_hint.v4.u32((q[4], q[5], q[6], q[7]), [at + 512], stream);
            ld.global.nc.L2__cache_hint.v4.u32((q[8], q[9], q[10], q[11]), [at + 1024], stream);
        }
        setp.ge.u32(past, lg, tokens);
        if past {
            bra(loaded);
        }
        mad.lo.u32(i, lg, pieces, piece);
        mad.lo.u32(i, i, each, s);
        mad.lo.u32(i, i, 16, lc);
        mad.wide.u32(at, i, 16, xq);
        for j in 0..4 {
            ld.global.nc.v4.u32((x[4 * j], x[4 * j + 1], x[4 * j + 2], x[4 * j + 3]), [at + (64 * j) as i32]);
        }
        label(loaded);
        for j in 0..4u32 {
            // Of the 32 values, `4 v` of rows `g` and `g + 8`: of their low 4 bits up 2 and their high 2 up 6.
            let (w, part): ([u32; 4], u32);
            let (n0, n1, h) = (q[(2 * j) as usize], q[(2 * j + 1) as usize], q[(8 + j) as usize]);
            and.b32(w[0], n0, 0x0f0f_0f0f);
            shl.b32(w[0], w[0], 2);
            and.b32(part, h, 0x0303_0303);
            shl.b32(part, part, 6);
            or.b32(w[0], w[0], part);
            shr.b32(w[1], n0, 2);
            and.b32(w[1], w[1], 0x3c3c_3c3c);
            and.b32(part, h, 0x0c0c_0c0c);
            shl.b32(part, part, 4);
            or.b32(w[1], w[1], part);
            and.b32(w[2], n1, 0x0f0f_0f0f);
            shl.b32(w[2], w[2], 2);
            and.b32(part, h, 0x3030_3030);
            shl.b32(part, part, 2);
            or.b32(w[2], w[2], part);
            shr.b32(w[3], n1, 2);
            and.b32(w[3], w[3], 0x3c3c_3c3c);
            and.b32(part, h, 0xc0c0_c0c0);
            or.b32(w[3], w[3], part);
            let j = 4 * j as usize;
            mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32(
                (sa[0], sa[1], sa[2], sa[3]),
                (w[0], w[1], w[2], w[3]),
                (x[j], x[j + 1]),
                (sa[0], sa[1], sa[2], sa[3]),
            );
            mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32(
                (sb[0], sb[1], sb[2], sb[3]),
                (w[0], w[1], w[2], w[3]),
                (x[j + 2], x[j + 3]),
                (sb[0], sb[1], sb[2], sb[3]),
            );
        }
        add.u32(r, r, 1);
        bra(round);
        label(piece_summed);
        // The piece's sums of tokens `2 c` and `2 c + 1`, of rows `g` and `g + 8` each, as floats.
        for tt in 0..2u32 {
            let (token, there): (u32, pred);
            let (h, l, fa, fb): (f32, f32, f32, f32);
            mov.f32(h, 0.0);
            mov.f32(l, 0.0);
            mad.lo.u32(token, lc, 2, tt);
            setp.lt.u32(there, token, tokens);
            mad.lo.u32(i, token, pieces, piece);
            mad.wide.u32(at, i, 16, xs);
            if there {
                ld.global.nc.v2.f32((h, l), [at]);
            }
            for rr in 0..2u32 {
                let k = (2 * rr + tt) as usize;
                cvt.rn.f32.s32(fa, sa[k]);
                cvt.rn.f32.s32(fb, sb[k]);
                fma.rn.f32(total[k], h, fa, total[k]);
                fma.rn.f32(total[k], l, fb, total[k]);
            }
        }
        add.u32(piece, piece, 1);
        bra(each_piece);
        label(summed);
        setp.ge.u32(past, lc, 4);
        if past {
            bra(kept);
        }
        setp.ge.u32(past, lg, 8);
        if past {
            bra(kept);
        }
        setp.ge.u32(past, warp, 9);
        if past {
            bra(kept);
        }
        mad.lo.u32(i, warp, 32, lane);
        mad.lo.u32(i, i, 16, base);
        st.shared.v4.f32([i], (total[0], total[1], total[2], total[3]));
        label(kept);
        bar.sync(0);
        for k in 0..4 {
            mov.f32(total[k], 0.0);
        }
        for w in 0..9u32 {
            let p: [f32; 4];
            mad.lo.u32(i, lane, 16, base);
            ld.shared.v4.f32((p[0], p[1], p[2], p[3]), [i + 512 * w]);
            for k in 0..4 {
                add.rn.f32(total[k], total[k], p[k]);
            }
        }
        for rr in 0..2u32 {
            let scale: f32;
            mad.lo.u32(i, tile, 16, lg);
            add.u32(i, i, 8 * rr);
            mad.wide.u32(at, i, 4, scales);
            ld.global.nc.f32(scale, [at]);
            let k = 2 * rr as usize;
            mul.rn.f32(total[k], total[k], scale);
            mul.rn.f32(total[k + 1], total[k + 1], scale);
        }
        setp.ge.u32(past, lc, 4);
        if past {
            bra(traded);
        }
        setp.ge.u32(past, lg, 8);
        if past {
            bra(traded);
        }
        setp.ge.u32(past, warp, 1);
        if past {
            bra(traded);
        }
        mad.lo.u32(i, lane, 16, sums);
        st.shared.v4.f32([i], (total[0], total[1], total[2], total[3]));
        label(traded);
        bar.sync(0);
        // Row `4 c + k` of token g is of lane `g / 2 + 4 (4 (c % 2) + k)`, at `2 (c / 2) + g % 2` of its 4.
        let part: u32;
        and.b32(e, lc, 1);
        shl.b32(e, e, 6);
        shr.b32(part, lg, 1);
        shl.b32(part, part, 2);
        or.b32(e, e, part);
        shr.b32(part, lc, 1);
        shl.b32(part, part, 1);
        or.b32(e, e, part);
        and.b32(part, lg, 1);
        or.b32(e, e, part);
        setp.ge.u32(past, e, 80);
        if past {
            ret();
        }
        mad.lo.u32(i, e, 4, sums);
        for k in 0..4 {
            ld.shared.f32(total[k], [i + (64 * k) as u32]);
        }
        setp.ge.u32(past, warp, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, lc, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, lg, tokens);
        if past {
            ret();
        }
        mad.lo.u32(e, tile, 4, lc);
        setp.ge.u32(past, e, ty);
        if past {
            ret();
        }
        mad.lo.u32(i, lg, ty, e);
        mad.wide.u32(at, i, 16, y);
        st.global.v4.f32([at], (total[0], total[1], total[2], total[3]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernite_cuda::{Cuda, Grid};
    use kernite_dense::kernels as dense;

    /// Numbers that are the same on every run, by xorshift, near those of a normal distribution.
    fn numbers(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        move || (0..6).map(|_| u()).sum::<f32>()
    }

    /// The codes hold each value's whole number at its place, and [`near`] the values they stand for, each half a step
    /// at most off the matrix's.
    #[test]
    fn the_codes_are_near_the_values() {
        let (rows, k) = (32, 256);
        let mut n = numbers(9);
        let w: Vec<f32> = (0..rows * k).map(|i| if i / k == 5 { 0.0 } else { n() }).collect();
        let (of, values) = (coarse(&w, k), near(&w, k));
        for (i, (&x, &v)) in w.iter().zip(&values).enumerate() {
            let (row, col) = (i / k, i % k);
            let s = of.scales[row];
            assert!((x - v).abs() <= 2.0 * s * 1.001, "value {i}: {v} for {x}, of a scale {s}");
            let (g, high, step, j, c) = (row % 8, row % 16 / 8, col / 128, col % 128 / 32, col % 32 / 8);
            let codes = &of.codes[(row / 16 * (k / 128) + step) * 384..];
            let (lane, half, byte) = (c + 4 * g, col % 8 / 4, col % 4);
            let low = codes[128 * (j / 2) + 4 * lane + 2 * (j % 2) + half] >> (8 * byte + 4 * high) & 15;
            let top = codes[256 + 4 * lane + j] >> (8 * byte + 4 * half + 2 * high) & 3;
            let whole = ((low | top << 4) << 26) as i32 >> 26;
            assert_eq!(4.0 * s * whole as f32, v, "value {i}");
        }
    }

    /// `product` gives the products of the values the codes stand for, within what the inputs' two parts of 8 bits
    /// leave: of 1, 5 and 8 tokens, of rows of fewer steps than a block's warps and of more, of one piece and of two,
    /// and writes no other. It runs where a GPU is.
    #[test]
    fn the_products_are_those_of_the_values_the_codes_stand_for() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let (k, d) = (kernels::Kernels::load(&cuda).unwrap(), dense::Kernels::load(&cuda).unwrap());
        for (rows, cols, pieces) in [(16usize, 128usize, 1usize), (48, 2304, 1), (32, 3072, 1), (64, 9216, 2)] {
            let mut n = numbers(3 + cols as u64);
            let w: Vec<f32> = (0..rows * cols).map(|_| n()).collect();
            let (of, values) = (coarse(&w, cols), near(&w, cols));
            let (codes, scales) = (cuda.upload(&of.codes).unwrap(), cuda.upload(&of.scales).unwrap());
            for tokens in [1usize, 5, 8] {
                let x: Vec<f32> = (0..tokens * cols).map(|_| 2.0 * n()).collect();
                let xb = cuda.upload(&x).unwrap();
                let (quads, inputs) = (cols / pieces / 8, tokens * pieces);
                let mut xq = cuda.alloc::<u32>(inputs * quads * 4).unwrap();
                let mut xs = cuda.alloc::<f32>(inputs * 4).unwrap();
                let grid = Grid::of([inputs, 1, 1], [quads.next_multiple_of(32), 1, 1]);
                d.sketch_input(grid, &xb, &xb, &mut xq, &mut xs, quads, 0.0, 0).unwrap();
                let (tiles, steps, ty) = (rows / TILE, cols / STEP, rows + 16);
                let mut y = cuda.upload(&vec![-7.0f32; tokens * ty]).unwrap();
                let (block, rounds) = (Grid::of([tiles, 1, 1], [4, 8, 9]), (steps / pieces).div_ceil(9));
                k.product(
                    block,
                    &codes,
                    &scales,
                    &xq,
                    &xs,
                    &mut y,
                    tiles,
                    steps / pieces,
                    rounds,
                    pieces,
                    tokens,
                    (ty / 4) as u32,
                )
                .unwrap();
                for (i, &got) in y.read().unwrap().iter().enumerate() {
                    let (t, r) = (i / ty, i % ty);
                    if r >= rows {
                        assert_eq!(got, -7.0, "past row {rows} of token {t}");
                        continue;
                    }
                    let (row, x) = (&values[r * cols..][..cols], &x[t * cols..][..cols]);
                    let want: f64 = row.iter().zip(x).map(|(a, b)| f64::from(a * b)).sum();
                    let norm = |v: &[f32]| v.iter().map(|x| f64::from(x * x)).sum::<f64>().sqrt();
                    let off = (f64::from(got) - want).abs();
                    let most = 1e-3 * norm(row) * norm(x);
                    assert!(off <= most, "{rows} rows of {cols}, token {t}, row {r}: {got} for {want}");
                }
            }
        }
    }
}
