//! The tokens drawn from the logits of a step's tokens, as a sampler of a temperature and a least share draws them, on
//! the GPU, which gives the host the tokens alone; and a drafter's guesses of them.
//!
//! The token after another is the row of the vocabulary of the greatest key, its logit capped over the temperature plus
//! its Gumbel noise, which two numbers of the draw give each row: so it is each token with its chance. A drafter
//! guesses the row of the greatest key of its own logits plus the noise of the same draw, which the model's draw takes
//! too: the nearer its chances are the model's, the more often the two are the same token, and a guess that is not the
//! token drawn changes no token. Of a head that has a sketch, the bounds of its logits say which tiles of 16 rows may
//! hold the token drawn, and the others are not read.

#[kernite_macros::kernels]
pub mod kernels {
    /// `tanh(v)`, into `v`: `(1 - e) / (1 + e)` of `e = exp(-2 |v|)`, with the sign of `v`, as kernite-dense's
    /// `softcap` works it out, but that a power below the least float is 0, of which the quotient is the same.
    fn tanh(v: f32) {
        let (a, e, d): (f32, f32, f32);
        abs.f32(a, v);
        mul.rn.f32(a, a, -2.885_39);
        ex2.approx.ftz.f32(e, a);
        mov.f32(d, 1.0);
        sub.rn.f32(d, d, e);
        add.rn.f32(e, e, 1.0);
        div.rn.f32(d, d, e);
        copysign.f32(v, v, d);
    }

    /// `cap tanh(v / cap)`, into `v`, as kernite-dense's `softcap` works it out.
    fn capped(v: f32, cap: f32) {
        div.rn.f32(v, v, cap);
        tanh(v);
        mul.rn.f32(v, v, cap);
    }

    /// The bits of `i` of a draw, into `h`: `i` times the golden ratio's, mixed with `a`, then with `b`, each by
    /// murmur3's finalizer. Each product is of 64 bits, cut to its low 32: a number of 32 bits, which the compare
    /// before says, times one of 32 bits fits in 64.
    fn hashed(h: u32, a: u32, b: u32, i: u32) {
        let x: u32;
        let wide: u64;
        let big: pred;
        mov.u32(h, i);
        setp.gt.u32(big, h, 0xffff_ffff);
        if big {
            bra(times_0);
        }
        mul.wide.u32(wide, h, 0x9e37_79b9);
        cvt.u32.u64(h, wide);
        label(times_0);
        xor.b32(h, h, a);
        shr.b32(x, h, 16);
        xor.b32(h, h, x);
        setp.gt.u32(big, h, 0xffff_ffff);
        if big {
            bra(times_1);
        }
        mul.wide.u32(wide, h, 0x85eb_ca6b);
        cvt.u32.u64(h, wide);
        label(times_1);
        shr.b32(x, h, 13);
        xor.b32(h, h, x);
        setp.gt.u32(big, h, 0xffff_ffff);
        if big {
            bra(times_2);
        }
        mul.wide.u32(wide, h, 0xc2b2_ae35);
        cvt.u32.u64(h, wide);
        label(times_2);
        shr.b32(x, h, 16);
        xor.b32(h, h, x);
        xor.b32(h, h, b);
        shr.b32(x, h, 16);
        xor.b32(h, h, x);
        setp.gt.u32(big, h, 0xffff_ffff);
        if big {
            bra(times_3);
        }
        mul.wide.u32(wide, h, 0x85eb_ca6b);
        cvt.u32.u64(h, wide);
        label(times_3);
        shr.b32(x, h, 13);
        xor.b32(h, h, x);
        setp.gt.u32(big, h, 0xffff_ffff);
        if big {
            bra(times_4);
        }
        mul.wide.u32(wide, h, 0xc2b2_ae35);
        cvt.u32.u64(h, wide);
        label(times_4);
        shr.b32(x, h, 16);
        xor.b32(h, h, x);
    }

    /// `-ln u`, more than 0, of `u = (h / 2^9 + 1/2) / 2^23`, even in `(0, 1)`, into `e`: an exponential of mean 1.
    /// Of `u` past `1 - 2^-6`, `d + d^2 / 2 + d^3 / 3` of `d = 1 - u`, exact, of which `lg2.approx` loses the digits.
    fn exponential(e: f32, h: u32) {
        let k: u32;
        let (u, d, s): (f32, f32, f32);
        let near: pred;
        shr.b32(k, h, 9);
        cvt.rn.f32.u32(u, k);
        add.rn.f32(u, u, 0.5);
        mul.rn.f32(u, u, 1.192_092_9e-7);
        mov.f32(d, 1.0);
        sub.rn.f32(d, d, u);
        mul.rn.f32(s, d, 0.333_333_34);
        add.rn.f32(s, s, 0.5);
        fma.rn.f32(s, s, d, 1.0);
        mul.rn.f32(s, s, d);
        lg2.approx.ftz.f32(e, u);
        mul.rn.f32(e, e, -0.693_147_2);
        setp.lt.f32(near, d, 0.015_625);
        selp.f32(e, s, e, near);
    }

    /// Of tile `i` of a draw of `a` and `b`, the greatest of its 16 rows' Gumbel noise, `top`, the row of it, `w`, and
    /// `exp(-top)`, `low`, of one hash: the greatest of 16 is of Gumbel(ln 16), `ln 16 - ln E` of an exponential `E`,
    /// and its row any of the 16 alike. The tiles' hashes are of `i` with its top bit set, apart from the rows'.
    fn tile_top(top: f32, w: u32, low: f32, i: u32, a: u32, b: u32) {
        let (h, j): (u32, u32);
        let e: f32;
        or.b32(j, i, 0x8000_0000);
        hashed(h, a, b, j);
        and.b32(w, h, 15);
        exponential(e, h);
        lg2.approx.ftz.f32(top, e);
        mul.rn.f32(top, top, -0.693_147_2);
        add.rn.f32(top, top, 2.772_588_7);
        mul.rn.f32(low, top, -1.442_695);
        ex2.approx.ftz.f32(low, low);
    }

    /// Row `r`'s Gumbel noise, `j = r % 16` of its tile, of the tile's `top`, `w` and `low` as [`tile_top`] gives them,
    /// into `g`: `top` of row `w`, and of the others `-ln(low + E)` of an exponential `E` of the row's hash, Gumbel(0)
    /// below `top`. So the rows' noise is of Gumbel(0), each apart from the others.
    #[allow(clippy::too_many_arguments)]
    fn row_noise(g: f32, r: u32, j: u32, top: f32, w: u32, low: f32, a: u32, b: u32) {
        let h: u32;
        let e: f32;
        let winner: pred;
        hashed(h, a, b, r);
        exponential(e, h);
        add.rn.f32(e, e, low);
        lg2.approx.ftz.f32(g, e);
        mul.rn.f32(g, g, -0.693_147_2);
        setp.eq.u32(winner, j, w);
        selp.f32(g, top, g, winner);
    }

    /// Of the rows of a matrix whose 6-bit sketch kernite-dense's `sketch` gives, `codes`, `s` and `e`, the bounds of
    /// each token's products with them, `lo` and `hi`, as kernite-dense's `screen` gives them of the inputs that its
    /// `sketch_input` lays; and each row's product of the sketch, `p` `[tiles][8][4][4]`, that of row `g + 8 rr` of a
    /// tile and token `2 c + tt` at `[g][c][2 rr + tt]`, which `screen` gives of one token alone: of a token past the
    /// `tokens`, 0. A lane writes the four it has.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn bounds(
        codes: *const u32,
        s: *const f32,
        e: *const f32,
        xq: *const u32,
        xs: *const f32,
        lo: *mut f32,
        hi: *mut f32,
        rows: u32,
        n: u32,
        supers: u32,
        rounds: u32,
        tiles: u32,
        tokens: u32,
        p: *mut f32,
    ) {
        let (lc, lg, warp, lane, tile, sp, i, jv, base, r): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, has_x): (pred, pred);
        let at: u64;
        // Each warp's sums of each lane, `[9][32][8]`.
        let sums: shared<[s32; 2304], 16>;
        mov.u32(base, sums);
        mov.u32(lc, tid.x);
        mov.u32(lg, tid.y);
        mov.u32(warp, tid.z);
        mov.u32(tile, ctaid.x);
        let has_tile: pred;
        setp.lt.u32(has_tile, tile, tiles);
        mad.lo.u32(lane, lg, 4, lc);
        // The sketch, which a launch reads once, leaves L2 first.
        let stream: b64;
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        let (sa, sb): ([s32; 4], [s32; 4]);
        for k in 0..4 {
            mov.s32(sa[k], 0);
            mov.s32(sb[k], 0);
        }
        setp.lt.u32(has_x, lg, tokens);
        mov.u32(r, 0);
        label(top);
        setp.ge.u32(past, r, rounds);
        if past {
            bra(summed);
        }
        mad.lo.u32(sp, r, 9, warp);
        // The lane's 3 runs of the 128 values, `((T S' + S) 3 + run) 32 + lane` of `codes` as runs of 4 words.
        let packed: [u32; 12];
        for k in 0..12 {
            mov.u32(packed[k], 0);
        }
        mad.lo.u32(i, tile, supers, sp);
        mad.lo.u32(i, i, 96, lane);
        mad.wide.u32(at, i, 16, codes);
        if has_tile {
            ld.global.nc.L2__cache_hint.v4.u32((packed[0], packed[1], packed[2], packed[3]), [at], stream);
            ld.global.nc.L2__cache_hint.v4.u32((packed[4], packed[5], packed[6], packed[7]), [at + 512], stream);
            ld.global.nc.L2__cache_hint.v4.u32((packed[8], packed[9], packed[10], packed[11]), [at + 1024], stream);
        }
        for jj in 0..4u32 {
            // Of the 32 values, `4 v` of rows `g` and `g + 8` as `a` of `mma`: words of 4 bytes, of their low 4 bits
            // shifted up 2 and their high 2 bits up 6.
            let (wq, part, n0, n1, h): ([u32; 4], u32, u32, u32, u32);
            mov.u32(n0, packed[(2 * jj) as usize]);
            mov.u32(n1, packed[(2 * jj + 1) as usize]);
            mov.u32(h, packed[(8 + jj) as usize]);
            and.b32(wq[0], n0, 0x0f0f_0f0f);
            shl.b32(wq[0], wq[0], 2);
            and.b32(part, h, 0x0303_0303);
            shl.b32(part, part, 6);
            or.b32(wq[0], wq[0], part);
            shr.b32(wq[1], n0, 2);
            and.b32(wq[1], wq[1], 0x3c3c_3c3c);
            and.b32(part, h, 0x0c0c_0c0c);
            shl.b32(part, part, 4);
            or.b32(wq[1], wq[1], part);
            and.b32(wq[2], n1, 0x0f0f_0f0f);
            shl.b32(wq[2], wq[2], 2);
            and.b32(part, h, 0x3030_3030);
            shl.b32(part, part, 2);
            or.b32(wq[2], wq[2], part);
            shr.b32(wq[3], n1, 2);
            and.b32(wq[3], wq[3], 0x3c3c_3c3c);
            and.b32(part, h, 0xc0c0_c0c0);
            or.b32(wq[3], wq[3], part);
            // Token g's `a` and `b` of the values, run `g quads + 4 (4 S + j) + c` of `xq`, of a token past those
            // there are 0s.
            let (xa0, xa1, xb0, xb1): (u32, u32, u32, u32);
            mov.u32(xa0, 0);
            mov.u32(xa1, 0);
            mov.u32(xb0, 0);
            mov.u32(xb1, 0);
            mad.lo.u32(jv, sp, 4, jj);
            mul.lo.u32(i, lg, supers);
            mul.lo.u32(i, i, 4);
            add.u32(i, i, jv);
            mad.lo.u32(i, i, 4, lc);
            mad.wide.u32(at, i, 16, xq);
            if has_x {
                ld.global.nc.v4.u32((xa0, xa1, xb0, xb1), [at]);
            }
            mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32(
                (sa[0], sa[1], sa[2], sa[3]),
                (wq[0], wq[1], wq[2], wq[3]),
                (xa0, xa1),
                (sa[0], sa[1], sa[2], sa[3]),
            );
            mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32(
                (sb[0], sb[1], sb[2], sb[3]),
                (wq[0], wq[1], wq[2], wq[3]),
                (xb0, xb1),
                (sb[0], sb[1], sb[2], sb[3]),
            );
        }
        add.u32(r, r, 1);
        bra(top);
        label(summed);
        // Each warp's sums, and then each lane's of the 9 warps', whole numbers, whose sum is the same in any order.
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
        mad.lo.u32(i, i, 32, base);
        st.shared.v4.s32([i], (sa[0], sa[1], sa[2], sa[3]));
        st.shared.v4.s32([i + 16], (sb[0], sb[1], sb[2], sb[3]));
        label(kept);
        bar.sync(0);
        for k in 0..4 {
            mov.s32(sa[k], 0);
            mov.s32(sb[k], 0);
        }
        for w in 0..9u32 {
            let (pa, pb): ([s32; 4], [s32; 4]);
            add.u32(i, lane, 32 * w);
            mad.lo.u32(i, i, 32, base);
            ld.shared.v4.s32((pa[0], pa[1], pa[2], pa[3]), [i]);
            ld.shared.v4.s32((pb[0], pb[1], pb[2], pb[3]), [i + 16]);
            for k in 0..4 {
                add.s32(sa[k], sa[k], pa[k]);
                add.s32(sb[k], sb[k], pb[k]);
            }
        }
        // The scales and bounds of rows `g` and `g + 8`, 0 past the matrix's; whether each is past the `n`.
        let (scale, bound, none): ([f32; 2], [f32; 2], [pred; 2]);
        for rr in 0..2u32 {
            let (row, has): (u32, pred);
            mov.f32(scale[rr as usize], 0.0);
            mov.f32(bound[rr as usize], 0.0);
            mad.lo.u32(row, tile, 16, lg);
            add.u32(row, row, 8 * rr);
            setp.ge.u32(none[rr as usize], row, n);
            setp.lt.u32(has, row, rows);
            let at_e: u64;
            mad.wide.u32(at, row, 4, s);
            mad.wide.u32(at_e, row, 4, e);
            if has {
                ld.global.nc.f32(scale[rr as usize], [at]);
                ld.global.nc.f32(bound[rr as usize], [at_e]);
            }
        }
        // Of tokens `2 c` and `2 c + 1`, each row's bounds, of sum `2 rr + tt` of the lane's, and their greatest of
        // the two rows, from -inf, so that a bound that is not a number is not taken.
        let (low, high): ([f32; 2], [f32; 2]);
        let mid: [f32; 4];
        for tt in 0..2u32 {
            let (token, has): (u32, pred);
            let (xh, xl, xn, xw): (f32, f32, f32, f32);
            mov.f32(xh, 0.0);
            mov.f32(xl, 0.0);
            mov.f32(xn, 0.0);
            mov.f32(xw, 0.0);
            mad.lo.u32(token, lc, 2, tt);
            setp.lt.u32(has, token, tokens);
            mad.wide.u32(at, token, 16, xs);
            if has {
                ld.global.nc.v4.f32((xh, xl, xn, xw), [at]);
            }
            mov.f32(low[tt as usize], f32::NEG_INFINITY);
            mov.f32(high[tt as usize], f32::NEG_INFINITY);
            for rr in 0..2u32 {
                let k = (2 * rr + tt) as usize;
                let (fa, fb, product, bnd, l, h): (f32, f32, f32, f32, f32, f32);
                cvt.rn.f32.s32(fa, sa[k]);
                cvt.rn.f32.s32(fb, sb[k]);
                mul.rn.f32(product, xh, fa);
                fma.rn.f32(product, xl, fb, product);
                mul.rn.f32(product, scale[rr as usize], product);
                mov.f32(mid[k], product);
                mul.rn.f32(bnd, bound[rr as usize], xn);
                mul.rn.f32(bnd, bnd, 1.000_976_6);
                sub.rn.f32(l, product, bnd);
                add.rn.f32(h, product, bnd);
                // A row of a bound that is not a number, of weights that are not, may hold any logit: `min` takes
                // the other.
                min.f32(h, h, f32::INFINITY);
                if none[rr as usize] {
                    mov.f32(l, f32::NEG_INFINITY);
                    mov.f32(h, f32::NEG_INFINITY);
                }
                max.f32(low[tt as usize], low[tt as usize], l);
                max.f32(high[tt as usize], high[tt as usize], h);
            }
            for apart in [4u32, 8, 16] {
                let got: f32;
                shfl.sync.bfly.b32(got, low[tt as usize], apart, 31, 0xffffffff);
                max.f32(low[tt as usize], low[tt as usize], got);
                shfl.sync.bfly.b32(got, high[tt as usize], apart, 31, 0xffffffff);
                max.f32(high[tt as usize], high[tt as usize], got);
            }
        }
        // The lane's four products, of the first warp's.
        setp.ge.u32(past, lc, 4);
        if past {
            bra(products_written);
        }
        setp.ge.u32(past, lg, 8);
        if past {
            bra(products_written);
        }
        setp.ge.u32(past, warp, 1);
        if past {
            bra(products_written);
        }
        setp.ge.u32(past, tile, tiles);
        if past {
            bra(products_written);
        }
        mad.lo.u32(i, tile, 8, lg);
        mad.lo.u32(i, i, 4, lc);
        mad.wide.u32(at, i, 16, p);
        st.global.v4.f32([at], (mid[0], mid[1], mid[2], mid[3]));
        label(products_written);
        // Lane `c + 4 g` of `g` below 2 writes the tile's of token `2 c + g`.
        let (one, lw, hw, token): (pred, f32, f32, u32);
        setp.ge.u32(one, lg, 1);
        selp.f32(lw, low[1], low[0], one);
        selp.f32(hw, high[1], high[0], one);
        setp.ge.u32(past, lg, 2);
        if past {
            ret();
        }
        setp.ge.u32(past, lc, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, warp, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, tile, tiles);
        if past {
            ret();
        }
        mad.lo.u32(token, lc, 2, lg);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        mad.lo.u32(i, token, tiles, tile);
        mad.wide.u32(at, i, 4, lo);
        st.global.f32([at], lw);
        mad.wide.u32(at, i, 4, hi);
        st.global.f32([at], hw);
    }

    /// Which tiles of 16 rows of the vocabulary head may hold the token that [`drawn`] draws after token
    /// `ctaid.x` of `tokens`, 8 at most, of the bounds of their logits before the soft cap that [`bounds`] gives, `lo`
    /// and `hi` `[tokens][tiles]`, and of `p`, its sketch's product of each of the `n` rows of the vocabulary: 1 into
    /// `keep[ctaid.x][i]` where tile `i` may, 0 where it may not; and `K`, less `δ`, into `bound[ctaid.x]`.
    ///
    /// [`drawn`] draws the row of the greatest key, `c / T + G` of its logit capped, `c`, at a temperature `T`,
    /// `1 / T = scale ln 2`, and of its Gumbel noise `G`, of the rows whose weight is at least `least`. A tile
    /// keeps the row of the greatest logit where kernite-dense's `limit` keeps it, `hi`
    /// capped, plus `2^-10`, not less than `L`, the greatest `lo` capped, less `2^-10`; so [`drawn`] has the greatest
    /// logit, and the rows of a weight. Of the tile of the greatest `lo`, each row's logit is not less than `2 p - hi`,
    /// as `hi` is not less than its `p` plus its bound, and the logit of the row whose `lo` it is not less than `lo`:
    /// of each of a weight surely, where its logit's least capped, less `2^-10`, less the greatest `hi` capped, less
    /// `2^-10`, weighs at least `least`, its key is not less than that least over `T` plus its noise, or the least
    /// noise of the tile's rows of the row of `lo`, and `K` is the greatest of those, else -inf. Each other tile keeps
    /// its rows where `(hi capped + 2^-10) / T` plus its greatest noise, as [`tile_top`] draws it, plus
    /// `δ = (cap / T + 32) 2^-16`, more than the keys' rounding, is not less than `K - δ`: of a key less than that, a
    /// row is not drawn. Of a tile whose bound plus 20, more than any noise, is less than that, the noise is not drawn.
    /// A token whose input's norm in `xs`, the third, is not finite has `L` and `K` -inf: each tile may hold the row
    /// drawn. The draw's two numbers are the bits of `draws[2 ctaid.x]` and the one after.
    ///
    /// A block a token, of whole warps, 1024 threads at most: thread `tid.x` has tiles `tid.x` and every `ntid.x`th
    /// after; the warps' greatest meet in shared memory.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn limit_drawn(
        lo: *const f32,
        hi: *const f32,
        p: *const f32,
        xs: *const f32,
        draws: *const u32,
        keep: *mut u32,
        bound: *mut f32,
        tiles: u32,
        n: u32,
        scale: f32,
        least: f32,
        cap: f32,
        tokens: u32,
    ) {
        let greatest: shared<[f32; 1024]>;
        let whose: shared<[u32; 1024]>;
        let highest: shared<[f32; 1024]>;
        let (t, size, i, e, bg, bw, bh, mine, a, b, bt, other_i, w, mark): (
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
        let (past, out, take, tie, fin, sure): (pred, pred, pred, pred, pred, pred);
        let (v, mlo, mhi, other, lim, k, top, low, sl, delta, d): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
        );
        let at: u64;
        let (token, lane): (u32, u32);
        mov.u32(token, ctaid.x);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        // Of the 16 products of a lane of [`bounds`]' tile, those of the token.
        shr.b32(lane, token, 1);
        shl.b32(lane, lane, 2);
        and.b32(e, token, 1);
        or.b32(lane, lane, e);
        setp.ge.u32(past, lane, 14);
        if past {
            ret();
        }
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        setp.ge.u32(out, t, 1024);
        mov.u32(bg, greatest);
        mov.u32(bw, whose);
        mov.u32(bh, highest);
        mad.wide.u32(at, token, 8, draws);
        ld.global.nc.u32(a, [at]);
        ld.global.nc.u32(b, [at + 4]);
        // The greatest `lo`, of the least tile of those equal, and the greatest `hi`: each thread's, then the block's.
        mov.f32(mlo, f32::NEG_INFINITY);
        mov.f32(mhi, f32::NEG_INFINITY);
        mov.u32(bt, 0);
        mov.u32(i, t);
        label(scan);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(scanned);
        }
        mad.lo.u32(e, token, tiles, i);
        mad.wide.u32(at, e, 4, lo);
        ld.global.nc.f32(v, [at]);
        setp.gt.f32(take, v, mlo);
        if take {
            mov.f32(mlo, v);
            mov.u32(bt, i);
        }
        mad.wide.u32(at, e, 4, hi);
        ld.global.nc.f32(v, [at]);
        max.f32(mhi, mhi, v);
        add.u32(i, i, size);
        bra(scan);
        label(scanned);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, mlo, half, 31, 0xffffffff);
            shfl.sync.bfly.b32(other_i, bt, half, 31, 0xffffffff);
            setp.gt.f32(take, other, mlo);
            setp.eq.f32(tie, other, mlo);
            setp.lt.and.u32(tie, other_i, bt, tie);
            or.pred(take, take, tie);
            if take {
                mov.f32(mlo, other);
                mov.u32(bt, other_i);
            }
            shfl.sync.bfly.b32(other, mhi, half, 31, 0xffffffff);
            max.f32(mhi, mhi, other);
        }
        if out {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, bg);
        st.shared.f32([mine], mlo);
        mad.lo.u32(mine, t, 4, bw);
        st.shared.u32([mine], bt);
        mad.lo.u32(mine, t, 4, bh);
        st.shared.f32([mine], mhi);
        label(stored);
        bar.sync(0);
        for warp in 0..32u32 {
            let there: pred;
            setp.lt.u32(there, 32 * warp, size);
            if there {
                ld.shared.f32(other, [bg + 128 * warp]);
                ld.shared.u32(other_i, [bw + 128 * warp]);
                setp.gt.f32(take, other, mlo);
                setp.eq.f32(tie, other, mlo);
                setp.lt.and.u32(tie, other_i, bt, tie);
                or.pred(take, take, tie);
                selp.f32(mlo, other, mlo, take);
                selp.b32(bt, other_i, bt, take);
                ld.shared.f32(other, [bh + 128 * warp]);
                max.f32(mhi, mhi, other);
            }
        }
        // `L`, and the norm's check.
        mov.f32(lim, mlo);
        capped(lim, cap);
        sub.rn.f32(lim, lim, 0.000_976_562_5);
        mad.wide.u32(at, token, 16, xs);
        ld.global.nc.f32(v, [at + 8]);
        testp.finite.f32(fin, v);
        // `K`, of the tile of the greatest `lo`, and `δ`; a logit capped `c` weighs at least `least` surely, where
        // `c` less `chi`, the greatest `hi` capped plus `2^-10`, does.
        mul.rn.f32(sl, scale, 0.693_147_2);
        mul.rn.f32(delta, cap, sl);
        add.rn.f32(delta, delta, 32.0);
        mul.rn.f32(delta, delta, 1.525_878_9e-5);
        let (chi, g, gmin, hb, pr, c, cand): (f32, f32, f32, f32, f32, f32, f32);
        mov.f32(chi, mhi);
        capped(chi, cap);
        add.rn.f32(chi, chi, 0.000_976_562_5);
        // Of the thread whose tiles hold the tile of the greatest `lo`, as it walks them; of the others, -inf.
        mov.f32(k, f32::NEG_INFINITY);
        mov.u32(i, t);
        label(find);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(found);
        }
        setp.ne.u32(past, i, bt);
        if past {
            bra(find_next);
        }
        mad.lo.u32(e, token, tiles, i);
        mad.wide.u32(at, e, 4, hi);
        ld.global.nc.f32(hb, [at]);
        neg.f32(hb, hb);
        tile_top(top, w, low, i, a, b);
        mov.f32(gmin, top);
        for j in 0..16u32 {
            let (r, jr): (u32, u32);
            let (inside, weighs): (pred, pred);
            mad.lo.u32(r, i, 16, j);
            mov.u32(jr, j);
            setp.lt.u32(inside, r, n);
            row_noise(g, r, jr, top, w, low, a, b);
            mov.f32(pr, f32::NEG_INFINITY);
            mad.lo.u32(e, i, 128, lane);
            add.u32(e, e, 16 * (j % 8) + 2 * (j / 8));
            mad.wide.u32(at, e, 4, p);
            if inside {
                min.f32(gmin, gmin, g);
                ld.global.nc.f32(pr, [at]);
            }
            fma.rn.f32(c, pr, 2.0, hb);
            capped(c, cap);
            sub.rn.f32(c, c, 0.000_976_562_5);
            sub.rn.f32(d, c, chi);
            mul.rn.f32(d, d, scale);
            ex2.approx.ftz.f32(d, d);
            mul.rn.f32(d, d, 0.999);
            setp.ge.and.f32(weighs, d, least, inside);
            fma.rn.f32(cand, c, sl, g);
            sub.rn.f32(cand, cand, delta);
            if weighs {
                max.f32(k, k, cand);
            }
        }
        mov.f32(c, mlo);
        capped(c, cap);
        sub.rn.f32(c, c, 0.000_976_562_5);
        sub.rn.f32(d, c, chi);
        mul.rn.f32(d, d, scale);
        ex2.approx.ftz.f32(d, d);
        mul.rn.f32(d, d, 0.999);
        setp.ge.f32(sure, d, least);
        fma.rn.f32(cand, c, sl, gmin);
        sub.rn.f32(cand, cand, delta);
        if sure {
            max.f32(k, k, cand);
        }
        label(find_next);
        add.u32(i, i, size);
        bra(find);
        label(found);
        // The block's, past the reads of the bounds' above.
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, k, half, 31, 0xffffffff);
            max.f32(k, k, other);
        }
        bar.sync(0);
        if out {
            bra(bound_stored);
        }
        mad.lo.u32(mine, t, 4, bg);
        st.shared.f32([mine], k);
        label(bound_stored);
        bar.sync(0);
        for warp in 0..32u32 {
            let there: pred;
            setp.lt.u32(there, 32 * warp, size);
            if there {
                ld.shared.f32(other, [bg + 128 * warp]);
                max.f32(k, k, other);
            }
        }
        if !fin {
            mov.f32(lim, f32::NEG_INFINITY);
            mov.f32(k, f32::NEG_INFINITY);
        }
        // Each of the thread's tiles: 1 where `limit` keeps it, or its bound is not a number, or its keys may reach
        // `K`; its noise drawn only where its bound plus 20 does.
        mov.u32(i, t);
        label(each_tile);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(kept);
        }
        mad.lo.u32(e, token, tiles, i);
        mad.wide.u32(at, e, 4, hi);
        ld.global.nc.f32(v, [at]);
        capped(v, cap);
        add.rn.f32(v, v, 0.000_976_562_5);
        mov.u32(mark, 1);
        setp.ge.f32(take, v, lim);
        if take {
            bra(marked);
        }
        testp.notanumber.f32(take, v);
        if take {
            bra(marked);
        }
        fma.rn.f32(v, v, sl, delta);
        add.rn.f32(d, v, 20.0);
        mov.u32(mark, 0);
        setp.lt.f32(take, d, k);
        if take {
            bra(marked);
        }
        tile_top(top, w, low, i, a, b);
        add.rn.f32(v, v, top);
        setp.ge.f32(take, v, k);
        selp.u32(mark, 1, 0, take);
        label(marked);
        mad.lo.u32(e, token, tiles, i);
        mad.wide.u32(at, e, 4, keep);
        st.global.u32([at], mark);
        add.u32(i, i, size);
        bra(each_tile);
        label(kept);
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        mad.wide.u32(at, token, 4, bound);
        st.global.f32([at], k);
    }

    /// Of tile `e` of `tiles` of token `token`'s in `y`, where `mark` is not 0, the greatest of `m` and its rows'
    /// logits of the first `n`.
    fn tile_most(m: f32, y: u64, token: u32, e: u32, mark: u32, tiles: u32, n: u32) {
        let (q, f, r): (u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        let vs: [f32; 16];
        setp.ge.u32(past, e, tiles);
        if past {
            bra(done);
        }
        setp.eq.u32(past, mark, 0);
        if past {
            bra(done);
        }
        mad.lo.u32(q, token, tiles, e);
        mul.lo.u32(q, q, 4);
        for k in 0..4u32 {
            add.u32(f, q, k);
            mad.wide.u32(at, f, 16, y);
            let k = k as usize;
            ld.global.nc.v4.f32((vs[4 * k], vs[4 * k + 1], vs[4 * k + 2], vs[4 * k + 3]), [at]);
        }
        for j in 0..16u32 {
            mad.lo.u32(r, e, 16, j);
            setp.lt.u32(inside, r, n);
            if inside {
                max.f32(m, m, vs[j as usize]);
            }
        }
        label(done);
    }

    /// Of tile `e` of `tiles` of token `token`'s in `y`, where `mark` is not 0, of its rows of the first `n` of a
    /// weight, as [`drawn`] weighs them, the greatest key and its row into `bk` and `br`, where it is greater than
    /// `bk`, of the lesser row of two equal, as the rows come in order. Of a row whose key can be no more than its
    /// logit capped over `T` plus the tile's greatest noise, plus `δ`, the key is not worked out where that is less
    /// than `K` or `bk`.
    #[allow(clippy::too_many_arguments)]
    fn tile_keys(
        bk: f32,
        br: u32,
        y: u64,
        token: u32,
        e: u32,
        mark: u32,
        tiles: u32,
        n: u32,
        cap: f32,
        m: f32,
        scale: f32,
        least: f32,
        sl: f32,
        delta: f32,
        k: f32,
        a: u32,
        b: u32,
    ) {
        let (j, r, w, q): (u32, u32, u32, u32);
        let (past, take): (pred, pred);
        let (c, d, ub, top, low, g, key): (f32, f32, f32, f32, f32, f32, f32);
        let at: u64;
        setp.ge.u32(past, e, tiles);
        if past {
            bra(done);
        }
        setp.eq.u32(past, mark, 0);
        if past {
            bra(done);
        }
        tile_top(top, w, low, e, a, b);
        mov.u32(j, 0);
        label(each_row);
        setp.ge.u32(past, j, 16);
        if past {
            bra(done);
        }
        mad.lo.u32(r, e, 16, j);
        setp.ge.u32(past, r, n);
        if past {
            bra(done);
        }
        mad.lo.u32(q, token, tiles, e);
        mad.lo.u32(q, q, 16, j);
        mad.wide.u32(at, q, 4, y);
        ld.global.nc.f32(c, [at]);
        capped(c, cap);
        sub.rn.f32(d, c, m);
        mul.rn.f32(d, d, scale);
        ex2.approx.ftz.f32(d, d);
        setp.ge.f32(take, d, least);
        if !take {
            bra(next_row);
        }
        fma.rn.f32(ub, c, sl, top);
        add.rn.f32(ub, ub, delta);
        max.f32(d, k, bk);
        setp.lt.f32(past, ub, d);
        if past {
            bra(next_row);
        }
        row_noise(g, r, j, top, w, low, a, b);
        fma.rn.f32(key, c, sl, g);
        setp.gt.f32(take, key, bk);
        if take {
            mov.f32(bk, key);
            mov.u32(br, r);
        }
        label(next_row);
        add.u32(j, j, 1);
        bra(each_row);
        label(done);
    }

    /// The token drawn after token `ctaid.x` of `tokens`, into `best[ctaid.x]`, of its logits before the soft cap,
    /// `y[ctaid.x]` of `[tokens][16 tiles]`, the first `n` of the vocabulary: the row of the greatest key `c / T + G`,
    /// `c` its logit capped, `cap tanh(y / cap)` as kernite-dense's `softcap` works it out, `1 / T = scale ln 2`, and
    /// `G` its Gumbel noise, as [`row_noise`] draws it of the bits of `draws[2 ctaid.x]` and the one after, of the rows
    /// whose weight, `2^((c - m) scale)` of `m` the greatest logit capped, is at least `least`: of the keys of the rows
    /// of a weight, the greatest is of a row of a chance its weight over all weights'. Of two keys equal, the lesser
    /// row. Of rows none of which has a weight, not finite, `u32::MAX`.
    ///
    /// Of `K = 1`, of the rows of the tiles of 16 that `keep[ctaid.x]` marks 1, as [`limit_drawn`] marks them, and the
    /// others are not read; nor is the noise worked out of a row whose key can be no more than `bound[ctaid.x]`, as
    /// [`limit_drawn`] writes it, nor than one of the thread's before. Of `K = 0`, of all rows, and it reads neither.
    ///
    /// A block a token, of whole warps, 1024 threads at most: thread `tid.x` has tiles `tid.x` and every `ntid.x`th
    /// after, the marks of 8 loaded at a time; the greatest logit and the greatest key meet in shared memory.
    #[instances(0, 1)]
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn drawn<const K: usize>(
        y: *const f32,
        keep: *const u32,
        draws: *const u32,
        bound: *const f32,
        best: *mut u32,
        tiles: u32,
        n: u32,
        scale: f32,
        least: f32,
        cap: f32,
        tokens: u32,
    ) {
        let greatest: shared<[f32; 1024]>;
        let whose: shared<[u32; 1024]>;
        let (t, size, i, e, bg, bw, mine, a, b, br, other_i): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, out, take, tie): (pred, pred, pred, pred);
        let (m, other, bk, sl, delta, k): (f32, f32, f32, f32, f32, f32);
        let marks: [u32; 8];
        let (at, yp): (u64, u64);
        let token: u32;
        mov.u32(token, ctaid.x);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        setp.ge.u32(out, t, 1024);
        mov.u32(bg, greatest);
        mov.u32(bw, whose);
        mov.u64(yp, y);
        mad.wide.u32(at, token, 8, draws);
        ld.global.nc.u32(a, [at]);
        ld.global.nc.u32(b, [at + 4]);
        mov.f32(k, f32::NEG_INFINITY);
        if K == 1 {
            mad.wide.u32(at, token, 4, bound);
            ld.global.nc.f32(k, [at]);
        }
        // The greatest logit of the rows kept: each thread's, then the block's; and capped.
        mov.f32(m, -3.4e38);
        mov.u32(i, t);
        label(scan);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(scanned);
        }
        for r in 0..8u32 {
            let has: pred;
            mad.lo.u32(e, size, r, i);
            setp.lt.u32(has, e, tiles);
            selp.u32(marks[r as usize], 1, 0, has);
            if K == 1 {
                mad.lo.u32(e, token, tiles, e);
                mad.wide.u32(at, e, 4, keep);
                if has {
                    ld.global.nc.u32(marks[r as usize], [at]);
                }
            }
        }
        for r in 0..8u32 {
            mad.lo.u32(e, size, r, i);
            tile_most(m, yp, token, e, marks[r as usize], tiles, n);
        }
        mad.lo.u32(i, size, 8, i);
        bra(scan);
        label(scanned);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, m, half, 31, 0xffffffff);
            max.f32(m, m, other);
        }
        if out {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, bg);
        st.shared.f32([mine], m);
        label(stored);
        bar.sync(0);
        for warp in 0..32u32 {
            let there: pred;
            setp.lt.u32(there, 32 * warp, size);
            if there {
                ld.shared.f32(other, [bg + 128 * warp]);
                max.f32(m, m, other);
            }
        }
        bar.sync(0);
        capped(m, cap);
        // The greatest key of the rows of a weight, of the lesser row of two equal: each thread's, then the block's.
        mul.rn.f32(sl, scale, 0.693_147_2);
        mul.rn.f32(delta, cap, sl);
        add.rn.f32(delta, delta, 32.0);
        mul.rn.f32(delta, delta, 1.525_878_9e-5);
        mov.f32(bk, f32::NEG_INFINITY);
        mov.u32(br, 0xffff_ffff);
        mov.u32(i, t);
        label(draw);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(drawn_all);
        }
        for r in 0..8u32 {
            let has: pred;
            mad.lo.u32(e, size, r, i);
            setp.lt.u32(has, e, tiles);
            selp.u32(marks[r as usize], 1, 0, has);
            if K == 1 {
                mad.lo.u32(e, token, tiles, e);
                mad.wide.u32(at, e, 4, keep);
                if has {
                    ld.global.nc.u32(marks[r as usize], [at]);
                }
            }
        }
        for r in 0..8u32 {
            mad.lo.u32(e, size, r, i);
            tile_keys(bk, br, yp, token, e, marks[r as usize], tiles, n, cap, m, scale, least, sl, delta, k, a, b);
        }
        mad.lo.u32(i, size, 8, i);
        bra(draw);
        label(drawn_all);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, bk, half, 31, 0xffffffff);
            shfl.sync.bfly.b32(other_i, br, half, 31, 0xffffffff);
            setp.gt.f32(take, other, bk);
            setp.eq.f32(tie, other, bk);
            setp.lt.and.u32(tie, other_i, br, tie);
            or.pred(take, take, tie);
            if take {
                mov.f32(bk, other);
                mov.u32(br, other_i);
            }
        }
        if out {
            bra(put);
        }
        mad.lo.u32(mine, t, 4, bg);
        st.shared.f32([mine], bk);
        mad.lo.u32(mine, t, 4, bw);
        st.shared.u32([mine], br);
        label(put);
        bar.sync(0);
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        for warp in 1..32u32 {
            let there: pred;
            setp.lt.u32(there, 32 * warp, size);
            if there {
                ld.shared.f32(other, [bg + 128 * warp]);
                ld.shared.u32(other_i, [bw + 128 * warp]);
                setp.gt.f32(take, other, bk);
                setp.eq.f32(tie, other, bk);
                setp.lt.and.u32(tie, other_i, br, tie);
                or.pred(take, take, tie);
                selp.f32(bk, other, bk, take);
                selp.b32(br, other_i, br, take);
            }
        }
        mad.wide.u32(at, token, 4, best);
        st.global.u32([at], br);
    }

    /// Of a drafter's logits before the soft cap of its `n` tokens, `x`, token `tokens[i]` of the vocabulary's of logit
    /// `i`: the greatest key of those of block `ctaid.x`, as [`drawn`] has the model's of the token, of the noise of
    /// the bits of `draws[2 at]` and the one after; the second greatest; the logit capped of the greatest, and its
    /// token; and the greatest logit capped: into `tops[ctaid.x]` of `[blocks][8]`, for [`chosen`].
    ///
    /// Blocks of whole warps, 1024 threads at most: thread `tid.x` of block b has logits `tid.x + ntid.x b` and every
    /// `ntid.x nctaid.x`th after, 4 loaded at a time.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn noisy(
        x: *const f32,
        tokens: *const u32,
        draws: *const u32,
        tops: *mut f32,
        n: u32,
        scale: f32,
        cap: f32,
        at: u32,
    ) {
        let keys: shared<[f32; 1024]>;
        let seconds: shared<[f32; 1024]>;
        let logits: shared<[f32; 1024]>;
        let whose: shared<[u32; 1024]>;
        let most: shared<[f32; 1024]>;
        let (t, size, block, step, i, e, tile, j, w, a, b, row, other_row, mine): (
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
        let (ks, ss, ls, ws, ms): (u32, u32, u32, u32, u32);
        let (past, out, take, more): (pred, pred, pred, pred);
        let (key, second, c, m, sl, top, low, g, k, other): (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32);
        let vs: [f32; 4];
        let of: [u32; 4];
        let p: u64;
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        mov.u32(block, ctaid.x);
        mov.u32(step, nctaid.x);
        mul.lo.u32(step, step, size);
        setp.ge.u32(out, t, 1024);
        mov.u32(ks, keys);
        mov.u32(ss, seconds);
        mov.u32(ls, logits);
        mov.u32(ws, whose);
        mov.u32(ms, most);
        mad.wide.u32(p, at, 8, draws);
        ld.global.nc.u32(a, [p]);
        ld.global.nc.u32(b, [p + 4]);
        mul.rn.f32(sl, scale, 0.693_147_2);
        mov.f32(key, f32::NEG_INFINITY);
        mov.f32(second, f32::NEG_INFINITY);
        mov.f32(c, f32::NEG_INFINITY);
        mov.f32(m, f32::NEG_INFINITY);
        mov.u32(row, 0);
        mad.lo.u32(i, block, size, t);
        label(walk);
        setp.ge.u32(past, i, n);
        if past {
            bra(walked);
        }
        for r in 0..4u32 {
            let has: pred;
            mad.lo.u32(e, step, r, i);
            setp.lt.u32(has, e, n);
            mov.f32(vs[r as usize], f32::NEG_INFINITY);
            mov.u32(of[r as usize], 0);
            mad.wide.u32(p, e, 4, x);
            if has {
                ld.global.nc.f32(vs[r as usize], [p]);
            }
            mad.wide.u32(p, e, 4, tokens);
            if has {
                ld.global.nc.u32(of[r as usize], [p]);
            }
        }
        for r in 0..4 {
            capped(vs[r], cap);
            max.f32(m, m, vs[r]);
            shr.b32(tile, of[r], 4);
            and.b32(j, of[r], 15);
            tile_top(top, w, low, tile, a, b);
            row_noise(g, of[r], j, top, w, low, a, b);
            // Of no logit, and of one that is not a number, no key.
            fma.rn.f32(k, vs[r], sl, g);
            testp.notanumber.f32(take, k);
            selp.f32(k, f32::NEG_INFINITY, k, take);
            setp.gt.f32(take, k, key);
            max.f32(second, second, k);
            selp.f32(second, key, second, take);
            selp.f32(key, k, key, take);
            selp.f32(c, vs[r], c, take);
            selp.b32(row, of[r], row, take);
        }
        mad.lo.u32(i, step, 4, i);
        bra(walk);
        label(walked);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, m, half, 31, 0xffffffff);
            max.f32(m, m, other);
            shfl.sync.bfly.b32(other, second, half, 31, 0xffffffff);
            max.f32(second, second, other);
            shfl.sync.bfly.b32(k, key, half, 31, 0xffffffff);
            shfl.sync.bfly.b32(other, c, half, 31, 0xffffffff);
            shfl.sync.bfly.b32(other_row, row, half, 31, 0xffffffff);
            // Of two keys the less is of the seconds; of two equal, the lanes of a pair take the lesser row alike.
            min.f32(low, k, key);
            max.f32(second, second, low);
            setp.gt.f32(take, k, key);
            setp.eq.f32(more, k, key);
            setp.lt.and.u32(more, other_row, row, more);
            or.pred(take, take, more);
            selp.f32(key, k, key, take);
            selp.f32(c, other, c, take);
            selp.b32(row, other_row, row, take);
        }
        if out {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, ks);
        st.shared.f32([mine], key);
        mad.lo.u32(mine, t, 4, ss);
        st.shared.f32([mine], second);
        mad.lo.u32(mine, t, 4, ls);
        st.shared.f32([mine], c);
        mad.lo.u32(mine, t, 4, ws);
        st.shared.u32([mine], row);
        mad.lo.u32(mine, t, 4, ms);
        st.shared.f32([mine], m);
        label(stored);
        bar.sync(0);
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        for warp in 1..32u32 {
            let there: pred;
            setp.lt.u32(there, 32 * warp, size);
            if there {
                ld.shared.f32(k, [ks + 128 * warp]);
                ld.shared.f32(other, [ss + 128 * warp]);
                max.f32(second, second, other);
                min.f32(low, k, key);
                max.f32(second, second, low);
                ld.shared.f32(other, [ms + 128 * warp]);
                max.f32(m, m, other);
                ld.shared.f32(other, [ls + 128 * warp]);
                ld.shared.u32(other_row, [ws + 128 * warp]);
                setp.gt.f32(take, k, key);
                selp.f32(key, k, key, take);
                selp.f32(c, other, c, take);
                selp.b32(row, other_row, row, take);
            }
        }
        let bits: f32;
        mov.b32(bits, row);
        mad.wide.u32(p, block, 32, tops);
        st.global.v4.f32([p], (key, second, c, bits));
        st.global.v4.f32([p + 16], (m, m, m, m));
    }

    /// Of `tops`, as the `blocks` blocks of [`noisy`] write them, 32 at most, the token of the greatest key whose
    /// weight, as [`drawn`] weighs it, is at least `least`: into `picks[at]`, the drafter's guess `at` of a cycle, from
    /// 1 on. Into `sure[at]` how sure it is of the guess, the share of such guesses that the model draws too, of how
    /// far the key is past the second greatest, `d`: `1 - 0.8 e^(-0.42 d)`, as of Inkling-2-Mini's 7840 guesses of code
    /// and prose at a temperature of 1, of which it drew 0.26 at 0, 0.53 at 1, 0.64 at 2, 0.89 at 3.7 and 0.96 at 6.
    /// And into `so_far[0]` the product of those of the guesses up to this one: of guess 1, this one's; of another,
    /// what `so_far[0]` holds times this one's. A warp, of whose lanes l has block l's.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn chosen(
        tops: *const f32,
        picks: *mut u32,
        sure: *mut f32,
        so_far: *mut f32,
        blocks: u32,
        scale: f32,
        least: f32,
        at: u32,
    ) {
        let (t, e, row, other_row): (u32, u32, u32, u32);
        let (past, has, take): (pred, pred, pred);
        let (key, second, c, bits, m, k, other, low, d): (f32, f32, f32, f32, f32, f32, f32, f32, f32);
        let p: u64;
        mov.u32(t, tid.x);
        mov.u32(e, ctaid.x);
        setp.ge.u32(past, e, 1);
        if past {
            ret();
        }
        mov.f32(key, f32::NEG_INFINITY);
        mov.f32(second, f32::NEG_INFINITY);
        mov.f32(c, f32::NEG_INFINITY);
        mov.f32(m, f32::NEG_INFINITY);
        mov.f32(bits, 0.0);
        setp.lt.u32(has, t, blocks);
        mad.wide.u32(p, t, 32, tops);
        if has {
            ld.global.nc.v4.f32((key, second, c, bits), [p]);
            ld.global.nc.f32(m, [p + 16]);
        }
        mov.b32(row, bits);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, m, half, 31, 0xffffffff);
            max.f32(m, m, other);
        }
        // A key of a weight under the least is none of the draw's.
        sub.rn.f32(d, c, m);
        mul.rn.f32(d, d, scale);
        ex2.approx.ftz.f32(d, d);
        setp.lt.f32(take, d, least);
        selp.f32(key, f32::NEG_INFINITY, key, take);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, second, half, 31, 0xffffffff);
            max.f32(second, second, other);
            shfl.sync.bfly.b32(k, key, half, 31, 0xffffffff);
            shfl.sync.bfly.b32(other_row, row, half, 31, 0xffffffff);
            min.f32(low, k, key);
            max.f32(second, second, low);
            setp.gt.f32(take, k, key);
            selp.f32(key, k, key, take);
            selp.b32(row, other_row, row, take);
        }
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        // `e^(-0.42 d)`, by `2^(-0.6059 d)`.
        sub.rn.f32(d, key, second);
        mul.rn.f32(d, d, -0.605_932_9);
        ex2.approx.ftz.f32(d, d);
        mul.rn.f32(d, d, -0.8);
        add.rn.f32(d, d, 1.0);
        mad.wide.u32(p, at, 4, picks);
        st.global.u32([p], row);
        mad.wide.u32(p, at, 4, sure);
        st.global.f32([p], d);
        mov.f32(other, 1.0);
        mov.u32(e, 0);
        mad.wide.u32(p, e, 4, so_far);
        setp.ge.u32(past, at, 2);
        if past {
            ld.global.f32(other, [p]);
        }
        mul.rn.f32(other, other, d);
        st.global.f32([p], other);
    }
}

#[cfg(test)]
mod tests {
    use super::kernels::Kernels;
    use kernite_cuda::{Buffer, Cuda, Grid};
    use kernite_dense::kernels as dense;

    /// Numbers that are the same on every run, by xorshift, in [0, 1).
    fn numbers(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// The chances of `logits` at a temperature, of the weights at least `least` of the most likely's, in f64.
    fn chances(logits: &[f32], temperature: f64, least: f64) -> Vec<f64> {
        let m = logits.iter().fold(f32::MIN, |m, &l| m.max(l));
        let w: Vec<f64> = logits.iter().map(|&l| (f64::from(l - m) / temperature).exp()).collect();
        let w: Vec<f64> = w.into_iter().map(|w| if w < least { 0.0 } else { w }).collect();
        let sum: f64 = w.iter().sum();
        w.into_iter().map(|w| w / sum).collect()
    }

    /// Row `r`'s Gumbel noise of the draw of the numbers `a` and `b`, as the kernels' `tile_top` and `row_noise` have
    /// it.
    fn noise([a, b]: [f32; 2], r: u32) -> f64 {
        let mix = |mut h: u32| {
            h = (h ^ h >> 16).wrapping_mul(0x85eb_ca6b);
            h = (h ^ h >> 13).wrapping_mul(0xc2b2_ae35);
            h ^ h >> 16
        };
        let hashed = |i: u32| mix(mix(i.wrapping_mul(0x9e37_79b9) ^ a.to_bits()) ^ b.to_bits());
        let exponential = |h: u32| -((f64::from(h >> 9) + 0.5) / f64::from(1u32 << 23)).ln();
        let tile = hashed((r / 16) | (1 << 31));
        let top = 16f64.ln() - exponential(tile).ln();
        if tile % 16 == r % 16 { top } else { -((-top).exp() + exponential(hashed(r))).ln() }
    }

    /// Of `y`, 8 tokens' logits of `n` rows of 16-row tiles, the bounds that [`bounds`](super::kernels) gives of a
    /// sketch within `slack` of them: each tile's, of each token's, of the greatest of its rows' `p - slack` and `p +
    /// slack`, `lo` and `hi`, -inf of a tile of none; and each row's product `p`, `slack / 2` off its logit at most, as
    /// `bounds` lays them.
    fn bounds(y: &[f32], n: usize, slack: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (rows, tiles) = (y.len() / 8, y.len() / 128);
        let p = |t: usize, r: usize| y[t * rows + r] + 0.5 * slack * (1.7 * (r + 31 * t) as f32).sin();
        let most = |i: usize, by: f32| {
            let (t, tile) = (i / tiles, i % tiles);
            (16 * tile..(16 * tile + 16).min(n)).fold(f32::NEG_INFINITY, |m, r| m.max(p(t, r) + by))
        };
        let mut laid = vec![0.0; 8 * rows];
        for (t, r) in (0..8).flat_map(|t| (0..rows).map(move |r| (t, r))) {
            laid[r / 16 * 128 + r % 8 * 16 + t / 2 * 4 + 2 * (r / 8 % 2) + t % 2] = p(t, r);
        }
        ((0..8 * tiles).map(|i| most(i, -slack)).collect(), (0..8 * tiles).map(|i| most(i, slack)).collect(), laid)
    }

    /// The bits of the numbers of 8 draws, and the draws.
    fn draws(cuda: &Cuda, of: &[[f32; 2]; 8]) -> Buffer<u32> {
        cuda.upload(&of.as_flattened().iter().map(|u| u.to_bits()).collect::<Vec<_>>()).unwrap()
    }

    /// `limit_drawn` and `drawn` of 3990 rows of 250 tiles, a soft cap of 30, bounds 0.05 off, of 8 tokens a launch: of
    /// 6000 draws at a temperature of 0.8, and 6000 at 1.0 of a least share of 0.05, the token of the tiles kept is the
    /// one of all tiles, and the one of the greatest key of the plain arithmetic's noise; as often as its chance says,
    /// by a chi-square within 6 standard deviations of its bins; and fewer tiles are kept than all. It runs where a GPU
    /// is.
    #[test]
    fn drawn_of_the_tiles_kept_is_of_all_rows_and_of_each_tokens_chance() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (n, tiles, cap, launches) = (3990usize, 250usize, 30.0f32, 750);
        let logit = |i: usize| if i == 5 { 9.0 } else { 8.0 * (0.37 * i as f32).sin() - 2.0 * (i % 7) as f32 };
        let y: Vec<f32> = (0..16 * tiles).map(|i| if i < n { logit(i) } else { 50.0 }).collect();
        let capped: Vec<f32> = y[..n].iter().map(|&v| cap * (v / cap).tanh()).collect();
        let y = y.repeat(8);
        let (lo, hi, p) = bounds(&y, n, 0.05);
        let up = |x: &[f32]| cuda.upload(x).unwrap();
        let (y, lo, hi, sketched, mut most) = (up(&y), up(&lo), up(&hi), up(&p), up(&[0.0; 8]));
        let xs = up(&[0.0f32, 0.0, 1.0, 0.0].repeat(8));
        let (mut keep, mut best) = (cuda.upload(&vec![0u32; 8 * tiles]).unwrap(), cuda.upload(&[0u32; 8]).unwrap());
        let grid = Grid::of([8, 1, 1], [1024, 1, 1]);
        let mut uniform = numbers(11);
        for (temperature, least) in [(0.8f32, 0.0f32), (1.0, 0.05)] {
            let scale = std::f32::consts::LOG2_E / temperature;
            let p = chances(&capped, f64::from(temperature), f64::from(least));
            let (mut counts, mut kept) = (vec![0usize; n], 0usize);
            for launch in 0..launches {
                let of: [[f32; 2]; 8] = std::array::from_fn(|_| [uniform(), uniform()]);
                let draws = draws(&cuda, &of);
                k.limit_drawn(
                    grid, &lo, &hi, &sketched, &xs, &draws, &mut keep, &mut most, tiles, n, scale, least, cap, 8,
                )
                .unwrap();
                k.drawn::<1>(grid, &y, &keep, &draws, &most, &mut best, tiles, n, scale, least, cap, 8).unwrap();
                let tokens = best.read().unwrap();
                kept += keep.read().unwrap().iter().filter(|&&k| k == 1).count();
                k.drawn::<0>(grid, &y, &keep, &draws, &most, &mut best, tiles, n, scale, least, cap, 8).unwrap();
                assert_eq!(best.read().unwrap(), tokens, "of the tiles kept and of all, at {temperature}");
                for (t, &token) in tokens.iter().enumerate() {
                    assert!((token as usize) < n, "token {token}, past the {n}");
                    counts[token as usize] += 1;
                    if launch < 25 {
                        let key = |r: usize| match p[r] > 0.0 {
                            true => f64::from(capped[r]) / f64::from(temperature) + noise(of[t], r as u32),
                            false => f64::NEG_INFINITY,
                        };
                        let greatest = (0..n).map(key).fold(f64::NEG_INFINITY, f64::max);
                        assert!(key(token as usize) >= greatest - 1e-3, "token {token} of a key less than {greatest}");
                    }
                }
            }
            let draws = 8.0 * launches as f64;
            let (mut chi, mut bins, mut rest) = (0.0, 0usize, (0.0, 0.0));
            for (&c, &p) in counts.iter().zip(&p) {
                let due = draws * p;
                if due < 5.0 {
                    rest = (rest.0 + c as f64, rest.1 + due);
                    continue;
                }
                chi += (c as f64 - due).powi(2) / due;
                bins += 1;
            }
            chi += (rest.0 - rest.1).powi(2) / rest.1.max(1.0);
            let df = bins as f64;
            assert!(chi <= df + 6.0 * (2.0 * df).sqrt(), "at {temperature}: chi-square {chi:.0} of {bins} bins");
            let kept = kept as f64 / draws;
            eprintln!("at {temperature}, least {least}: {kept:.1} tiles of {tiles} kept a draw");
            assert!(kept < tiles as f64, "at {temperature}: every tile kept");
        }
    }

    /// `limit_drawn` and `drawn` at the ends: of an input whose norm is not finite, every tile kept; of logits that are
    /// not numbers, `u32::MAX`; of one logit far past the others, at a temperature of 0.01 or a least share of 0.5,
    /// that one, and of a least share of 0 at a temperature of 1 not always it. It runs where a GPU is.
    #[test]
    fn drawn_at_the_ends() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (n, tiles, cap, top) = (12_000usize, 750usize, 30.0f32, 7_777usize);
        let mut row: Vec<f32> = (0..16 * tiles).map(|i| if i < n { (i % 13) as f32 * 0.3 } else { 100.0 }).collect();
        row[top] = 6.0;
        let grid = Grid::of([8, 1, 1], [1024, 1, 1]);
        let (mut keep, mut best) = (cuda.upload(&vec![0u32; 8 * tiles]).unwrap(), cuda.upload(&[7u32; 8]).unwrap());
        let mut most = cuda.upload(&[0.0f32; 8]).unwrap();
        let of: [[f32; 2]; 8] = std::array::from_fn(|i| [0.1 + 0.11 * i as f32, 0.9 - 0.07 * i as f32]);
        let draws = draws(&cuda, &of);
        let mut draw = |y: &[f32], norm: f32, temperature: f32, least: f32| -> (Vec<u32>, usize) {
            let y = y.repeat(8);
            let (lo, hi, p) = bounds(&y, n, 0.01);
            let up = |x: &[f32]| cuda.upload(x).unwrap();
            let (lo, hi, y, p, xs) = (up(&lo), up(&hi), up(&y), up(&p), up(&[0.0f32, 0.0, norm, 0.0].repeat(8)));
            let scale = std::f32::consts::LOG2_E / temperature;
            k.limit_drawn(grid, &lo, &hi, &p, &xs, &draws, &mut keep, &mut most, tiles, n, scale, least, cap, 8)
                .unwrap();
            k.drawn::<1>(grid, &y, &keep, &draws, &most, &mut best, tiles, n, scale, least, cap, 8).unwrap();
            (best.read().unwrap(), keep.read().unwrap().iter().filter(|&&k| k == 1).count())
        };
        assert_eq!(draw(&row, f32::INFINITY, 1.0, 0.0).1, 8 * tiles, "of a norm not finite");
        let nan = vec![f32::NAN; 16 * tiles];
        assert_eq!(draw(&nan, 1.0, 1.0, 0.0).0, [u32::MAX; 8], "of logits that are not numbers");
        assert_eq!(draw(&row, 1.0, 0.01, 0.0).0, [top as u32; 8], "at a temperature of 0.01");
        assert_eq!(draw(&row, 1.0, 1.0, 0.5).0, [top as u32; 8], "of a least share of 0.5");
        let others = draw(&row, 1.0, 1.0, 0.0).0.iter().filter(|&&t| t != top as u32).count();
        assert!(others > 0, "of a least share of 0 at a temperature of 1, the top alone");
    }

    /// `bounds` gives the bounds that kernite-dense's `screen` gives, bit for bit, of 1, 3 and 8 tokens, and each
    /// token's products of the rows that `screen` gives of the token alone. It runs where a GPU is.
    #[test]
    fn the_bounds_are_the_screens_and_the_products_those_of_each_token_alone() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let (k, d) = (Kernels::load(&cuda).unwrap(), dense::Kernels::load(&cuda).unwrap());
        let (rows, vocab, n) = (1024usize, 1000usize, 2304usize);
        let (tiles, quads, supers) = (rows / 16, n / 8, (n / 128) as u32);
        let mut u = numbers(5);
        let words: Vec<u32> = (0..rows * n / 2)
            .map(|_| (0.1 * u() - 0.05).to_bits() >> 16 | (0.1 * u() - 0.05).to_bits() & 0xffff_0000)
            .collect();
        let w = cuda.upload(&words).unwrap();
        let mut codes = cuda.alloc::<u32>(rows * n * 3 / 16).unwrap();
        let (mut s, mut e) = (cuda.alloc::<f32>(rows).unwrap(), cuda.alloc::<f32>(rows).unwrap());
        let grid = Grid::of([tiles, 3, 1], [4, 8, 18]);
        d.sketch(grid, &w, &mut codes, &mut s, &mut e, rows, n / 16, supers, 2e-3).unwrap();
        let x: Vec<f32> = (0..8 * n).map(|_| 2.0 * u() - 1.0).collect();
        let block = Grid::of([tiles, 1, 1], [4, 8, 9]);
        for tokens in [1usize, 3, 8] {
            let input = |x: &[f32], count: usize| {
                let x = cuda.upload(x).unwrap();
                let (mut xq, mut xs) = (cuda.alloc::<u32>(8 * n / 2).unwrap(), cuda.upload(&[0.0f32; 32]).unwrap());
                let grid = Grid::of([count, 1, 1], [quads, 1, 1]);
                d.sketch_input(grid, &x, &x, &mut xq, &mut xs, quads, 0.0, 0).unwrap();
                (xq, xs)
            };
            let room = |len: usize| cuda.upload(&vec![-7.0f32; len]).unwrap();
            let (xq, xs) = input(&x[..tokens * n], tokens);
            let (mut lo, mut hi, mut p) = (room(8 * tiles), room(8 * tiles), room(8 * rows));
            k.bounds(
                block,
                &codes,
                &s,
                &e,
                &xq,
                &xs,
                &mut lo,
                &mut hi,
                rows,
                vocab,
                supers,
                supers / 9,
                tiles,
                tokens,
                &mut p,
            )
            .unwrap();
            let (lo, hi, p) = (lo.read().unwrap(), hi.read().unwrap(), p.read().unwrap());
            for t in 0..tokens {
                let (xq, xs) = input(&x[t * n..(t + 1) * n], 1);
                let (mut lo1, mut hi1, mut p1) = (room(8 * tiles), room(8 * tiles), room(rows));
                d.screen::<1>(
                    block,
                    &codes,
                    &s,
                    &e,
                    &xq,
                    &xs,
                    &mut lo1,
                    &mut hi1,
                    rows,
                    vocab,
                    supers,
                    supers / 9,
                    tiles,
                    1,
                    &mut p1,
                    &xs,
                    f32::NEG_INFINITY,
                )
                .unwrap();
                let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&lo[t * tiles..][..tiles]), bits(&lo1.read().unwrap()[..tiles]), "token {t}");
                assert_eq!(bits(&hi[t * tiles..][..tiles]), bits(&hi1.read().unwrap()[..tiles]), "token {t}");
                let p1 = p1.read().unwrap();
                let of = |r: usize| p[r / 16 * 128 + r % 8 * 16 + t / 2 * 4 + 2 * (r / 8 % 2) + t % 2];
                assert!((0..vocab).all(|r| of(r).to_bits() == p1[r].to_bits()), "products of token {t} of {tokens}");
            }
        }
    }

    /// `noisy` and `chosen` guess the token of the greatest key, of the noise by which `drawn` draws: of a drafter of
    /// every token whose logits are the model's, the token drawn; of one of some of them, the greatest key of theirs by
    /// the plain arithmetic, of 1 to 8 blocks; as sure as how far it is past the second says; and none of a weight
    /// under the least share. It runs where a GPU is.
    #[test]
    fn a_guess_is_the_token_that_the_same_noise_draws() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (n, cap) = (30_000usize, 30.0f32);
        let mut uniform = numbers(3);
        let logits: Vec<f32> = (0..n).map(|_| 14.0 * uniform().powi(6) - 2.0).collect();
        let y = cuda.upload(&logits.repeat(8)).unwrap();
        let mut best = cuda.upload(&[0u32; 8]).unwrap();
        let mut tops = cuda.upload(&[0.0f32; 256]).unwrap();
        let (mut picks, mut sure) = (cuda.upload(&[0u32; 9]).unwrap(), cuda.upload(&[0.0f32; 9]).unwrap());
        let some: Vec<u32> = (0..n as u32).filter(|t| t % 7 < 3).collect();
        let few: Vec<u32> = (0..n as u32).filter(|t| t % 700 == 5).collect();
        let none = cuda.upload(&[0u32]).unwrap();
        let bound = cuda.upload(&[0.0f32]).unwrap();
        for (case, (temperature, least)) in [(1.0f32, 0.0f32), (0.6, 0.0), (1.0, 0.3)].into_iter().enumerate() {
            let scale = std::f32::consts::LOG2_E / temperature;
            let of: [[f32; 2]; 8] = std::array::from_fn(|_| [uniform(), uniform()]);
            let draws = draws(&cuda, &of);
            let grid = Grid::of([8, 1, 1], [1024, 1, 1]);
            k.drawn::<0>(grid, &y, &none, &draws, &bound, &mut best, n / 16, n, scale, least, cap, 8).unwrap();
            let drawn = best.read().unwrap();
            let all: Vec<u32> = (0..n as u32).collect();
            for tokens in [&all, &some, &few] {
                let x: Vec<f32> = tokens.iter().map(|&t| logits[t as usize]).collect();
                let (x, gpu) = (cuda.upload(&x).unwrap(), cuda.upload(tokens).unwrap());
                let capped = |t: u32| f64::from(cap) * (f64::from(logits[t as usize]) / f64::from(cap)).tanh();
                let m = tokens.iter().map(|&t| capped(t)).fold(f64::NEG_INFINITY, f64::max);
                let (mut so_far, mut product) = (cuda.upload(&[9.0f32]).unwrap(), 1.0);
                let blocks = tokens.len().div_ceil(4096);
                for at in 0..8 {
                    let grid = Grid::of([blocks, 1, 1], [1024, 1, 1]);
                    k.noisy(grid, &x, &gpu, &draws, &mut tops, tokens.len(), scale, cap, at).unwrap();
                    let warp = Grid::of([1, 1, 1], [32, 1, 1]);
                    let guess = at + 1;
                    k.chosen(warp, &tops, &mut picks, &mut sure, &mut so_far, blocks, scale, least, guess).unwrap();
                    let (pick, sure) = (picks.read().unwrap()[guess], sure.read().unwrap()[guess]);
                    if tokens.len() == n {
                        assert_eq!(pick, drawn[at], "case {case}, draw {at}");
                    }
                    let weighs = |t: u32| ((capped(t) - m) / f64::from(temperature)).exp() >= f64::from(least);
                    assert!(weighs(pick), "case {case}, draw {at}: {pick} of a weight under {least}");
                    let mut keys: Vec<(f64, u32)> =
                        tokens.iter().map(|&t| (capped(t) / f64::from(temperature) + noise(of[at], t), t)).collect();
                    keys.sort_by(|a, b| b.0.total_cmp(&a.0));
                    // Where every token has a weight, the greatest key is the guess's, and how sure it is says by how
                    // far.
                    if least == 0.0 {
                        let far = keys[0].0 - keys[1].0;
                        assert!(pick == keys[0].1 || far < 1e-3, "case {case}, draw {at}: {pick} of {keys:?}");
                        let want = 1.0 - 0.8 * (-0.42 * far).exp();
                        assert!((f64::from(sure) - want).abs() < 1e-3, "sure {sure} of a key {far} past the second");
                    }
                    product *= sure;
                    let so_far = so_far.read().unwrap()[0];
                    assert!((so_far - product).abs() <= 1e-5 * product, "so far {so_far}, of {product}");
                }
            }
        }
    }
}
