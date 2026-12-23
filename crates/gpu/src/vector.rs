//! The vector math of a step: norms, the residual mixes, and the like. A block of 256 threads has a token's vector, and
//! each thread the channels `tid.x + 256 j` of it, so that it writes only its own; what a block needs of all channels,
//! a sum, it trades through shared memory, each thread's in its own word, between barriers. The tokens of a batch are
//! along `ctaid.z`.

#[kernite_macros::kernels]
pub mod kernels {
    /// The sum of `v` over the 32 lanes of the warp, into each lane's `v`.
    fn warp_sum(v: f32) {
        for step in 0..5 {
            warp_half::<{ 16 >> step }>(v);
        }
    }

    /// The sum of `v` and the `v` of the lane whose number differs in the bit `HALF`, into each lane's `v`.
    fn warp_half<const HALF: usize>(v: f32) {
        let w: f32;
        shfl.sync.bfly.b32(w, v, HALF as u32, 31, 0xffffffff);
        add.rn.f32(v, v, w);
    }

    /// The f32 nearest `1 / x`, into `y`, of `x` of 2^-100 to 2^100. This and [`root`] and [`quotient`] are the ways
    /// that `ptxas` takes of `rcp.rn`, `sqrt.rn` and `div.rn` for such numbers, of each GPU, but for the jump that
    /// tells others apart, over which it moves nothing: with none, several run side by side.
    fn inverse(y: f32, x: f32) {
        let (r, less): (f32, f32);
        neg.f32(less, x);
        rcp.approx.f32(y, x);
        fma.rn.f32(r, less, y, 1.0);
        fma.rn.f32(y, y, r, y);
    }

    /// The f32 nearest the root of `x`, into `y`, of `x` of 2^-100 to 2^100.
    fn root(y: f32, x: f32) {
        let (r, less, half): (f32, f32, f32);
        rsqrt.approx.f32(half, x);
        mul.rn.f32(y, x, half);
        mul.rn.f32(half, half, 0.5);
        neg.f32(less, y);
        fma.rn.f32(r, less, y, x);
        fma.rn.f32(y, r, half, y);
    }

    /// The f32 nearest `v / d`, into `q`, of `one` [`inverse`]'s of `d`, of 2^-100 to 2^100, and of `v` 0 or as far
    /// from the ends of an f32's range as `d` is from 1.
    fn quotient(q: f32, v: f32, d: f32, one: f32) {
        let (r, less): (f32, f32);
        neg.f32(less, d);
        mul.rn.f32(q, v, one);
        fma.rn.f32(r, less, q, v);
        fma.rn.f32(q, one, r, q);
    }

    /// `out`, the mix of the `S` states of `stack` by query `ctaid.y` of `q`, for token `ctaid.z` of `tokens`: state
    /// `j` of the token is row `j * tokens + ctaid.z` of `stack`, the query's output row `ctaid.y * tokens + ctaid.z`
    /// of `out`, of `quads` runs of 4 floats each, 576 at most; and with `INV`, the inverse of that row's rms, `1 /
    /// sqrt(mean(out²) + eps)`, at the same row of `inv`, for [`gates`], which a token's mixes, of no use to it, took
    /// 0.4% of its decoding to write.
    ///
    /// A sum of a row, of the squares of a state or of its products with the query, is of 18 parts, one after another,
    /// of 32 runs each, whose sums it adds by halves, run `r` and `r + 16` to run 0 and 1. A block is `[16][18]`:
    /// thread `(x, y)` takes runs `x` and `x + 16` of part `y`, so that a warp has two parts, and adds up its two at
    /// once. After it a lane keeps the half of the sums that a bit of `x` says and gives the lane across the bit the
    /// others, till it has one: of the squares of state `j` lane `x` of the bits of `j`, and of its products 8 after.
    /// The first warp adds up the parts and works out the states' weights, which the block takes from shared memory.
    /// Where 576 threads each took a run and traded each sum with each lane, and each of 18 warps worked out the
    /// weights, a mix of 3 states took 2.8 us, and takes 1.9, and of 5 states 3.8, for 2.2.
    #[instances((1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1))]
    pub extern "ptx-kernel" fn mix<const S: usize, const INV: usize>(
        stack: *const f32,
        q: *const f32,
        out: *mut f32,
        inv: *mut f32,
        quads: u32,
        tokens: u32,
        queries: u32,
        eps: f32,
    ) {
        let sums: shared<[f32; 288]>;
        let weights: shared<[f32; 16]>;
        let (x, y, e, token, query, base, mine, n): (u32, u32, u32, u32, u32, u32, u32, u32);
        let at: u64;
        let past: pred;
        mov.u32(x, tid.x);
        mov.u32(y, tid.y);
        mov.u32(token, ctaid.z);
        mov.u32(query, ctaid.y);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        setp.ge.u32(past, query, queries);
        if past {
            ret();
        }
        setp.gt.u32(past, quads, 576);
        if past {
            ret();
        }
        // What the launch alone says: the row's floats, their root, and the inverse of each.
        let (nf, by_n, rooted, by_root): (f32, f32, f32, f32);
        shl.b32(n, quads, 2);
        cvt.rn.f32.u32(nf, n);
        inverse(by_n, nf);
        root(rooted, nf);
        inverse(by_root, rooted);
        // The thread's two runs, `run[h]`, of the states and of the query, 0 past the row's last.
        let (run, has): ([u32; 2], [pred; 2]);
        let (v, w): ([f32; 8 * S], [f32; 8]);
        mad.lo.u32(run[0], y, 32, x);
        add.u32(run[1], run[0], 16);
        for h in 0..2 {
            setp.lt.u32(has[h], run[h], quads);
            for u in 0..4 {
                mov.f32(w[4 * h + u], 0.0);
            }
            mad.lo.u32(e, query, quads, run[h]);
            mad.wide.u32(at, e, 16, q);
            if has[h] {
                ld.global.nc.v4.f32((w[4 * h], w[4 * h + 1], w[4 * h + 2], w[4 * h + 3]), [at]);
            }
            for j in 0..S {
                let k = 8 * j + 4 * h;
                for u in 0..4 {
                    mov.f32(v[k + u], 0.0);
                }
                mad.lo.u32(e, tokens, j as u32, token);
                mad.lo.u32(e, e, quads, run[h]);
                mad.wide.u32(at, e, 16, stack);
                if has[h] {
                    ld.global.nc.v4.f32((v[k], v[k + 1], v[k + 2], v[k + 3]), [at]);
                }
            }
        }
        // `part[j]` of the squares of state j and `part[S + j]` of its products, over the thread's runs, then the
        // lanes'.
        let part: [f32; 2 * S];
        for j in 0..S {
            let (ss, dq): ([f32; 2], [f32; 2]);
            for h in 0..2 {
                mov.f32(ss[h], 0.0);
                mov.f32(dq[h], 0.0);
                for u in 0..4 {
                    fma.rn.f32(ss[h], v[8 * j + 4 * h + u], v[8 * j + 4 * h + u], ss[h]);
                    fma.rn.f32(dq[h], v[8 * j + 4 * h + u], w[4 * h + u], dq[h]);
                }
            }
            add.rn.f32(part[j], ss[0], ss[1]);
            add.rn.f32(part[S + j], dq[0], dq[1]);
        }
        for step in 0..4 {
            let (left, half) = ((2 * S + (1 << step) - 1) >> step, 8 >> step);
            let to = (left + 1) / 2;
            let (bit, high): (u32, pred);
            and.b32(bit, x, half as u32);
            setp.ne.u32(high, bit, 0);
            for j in 0..to {
                let up = j + to * (1 - (j + to) / left);
                let (keep, give, got): (f32, f32, f32);
                selp.f32(keep, part[up], part[j], high);
                selp.f32(give, part[j], part[up], high);
                shfl.sync.bfly.b32(got, give, half as u32, 31, 0xffffffff);
                add.rn.f32(part[j], keep, got);
            }
        }
        mov.u32(base, sums);
        setp.ge.u32(past, x, 16);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, y, 18);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, y, 64, base);
        mad.lo.u32(mine, x, 4, mine);
        st.shared.f32([mine], part[0]);
        label(stored);
        bar.sync(0);
        // The first warp: lane `x`'s sum of the parts', in order; and of the lane of state `j`, its weight: the score
        // `(x . q) rs / sqrt(n)`, `rs` the inverse of the state's rms, then the softmax of the scores, times `rs`.
        let (tot, prod, rs, cj, best, sum, ej): (f32, f32, f32, f32, f32, f32, f32);
        let got: [f32; S];
        let to1 = (S + 1) / 2;
        let to2 = (to1 + 1) / 2;
        setp.ge.u32(past, y, 2);
        vote.sync.ballot.b32(e, past, 0xffffffff);
        setp.ne.u32(past, e, 0);
        if past {
            bra(weighed);
        }
        mov.f32(tot, 0.0);
        and.b32(e, x, 15);
        mad.lo.u32(e, e, 4, base);
        for k in 0..18 {
            ld.shared.f32(cj, [e + 64 * k]);
            add.rn.f32(tot, tot, cj);
        }
        shfl.sync.bfly.b32(prod, tot, 8, 31, 0xffffffff);
        quotient(ej, tot, nf, by_n);
        add.rn.f32(ej, ej, 1e-6);
        root(tot, ej);
        inverse(rs, tot);
        mul.rn.f32(ej, prod, rs);
        quotient(cj, ej, rooted, by_root);
        for j in 0..S {
            let (j1, j2) = (j % to1, j % to1 % to2);
            shfl.sync.idx.b32(got[j], cj, (j / to1 * 4 + j1 / to2 * 2 + j2) as u32, 31, 0xffffffff);
        }
        mov.f32(best, got[0]);
        for j in 1..S {
            max.f32(best, best, got[j]);
        }
        sub.rn.f32(ej, cj, best);
        mul.rn.f32(ej, ej, 1.442_695);
        ex2.approx.f32(ej, ej);
        for j in 0..S {
            let (j1, j2) = (j % to1, j % to1 % to2);
            shfl.sync.idx.b32(got[j], ej, (j / to1 * 4 + j1 / to2 * 2 + j2) as u32, 31, 0xffffffff);
        }
        mov.f32(sum, 0.0);
        for j in 0..S {
            add.rn.f32(sum, sum, got[j]);
        }
        // A weight so small that `quotient` may not have its last bits, by `div.rn`.
        let least: pred;
        inverse(best, sum);
        quotient(cj, ej, sum, best);
        setp.lt.f32(least, ej, 7.888_609e-31);
        if least {
            div.rn.f32(cj, ej, sum);
        }
        mul.rn.f32(cj, cj, rs);
        setp.ge.u32(past, y, 1);
        if past {
            bra(weighed);
        }
        setp.ge.u32(past, x, 16);
        if past {
            bra(weighed);
        }
        mov.u32(mine, weights);
        mad.lo.u32(mine, x, 4, mine);
        st.shared.f32([mine], cj);
        label(weighed);
        bar.sync(0);
        let c: [f32; S];
        mov.u32(mine, weights);
        for j in 0..S {
            let (j1, j2) = (j % to1, j % to1 % to2);
            ld.shared.f32(c[j], [mine + (4 * (j / to1 * 4 + j1 / to2 * 2 + j2)) as u32]);
        }
        let mixed: [f32; 8];
        for u in 0..8 {
            mov.f32(mixed[u], 0.0);
            for j in 0..S {
                fma.rn.f32(mixed[u], c[j], v[8 * j + u], mixed[u]);
            }
        }
        // The squares of the thread's runs, for the row's inverse.
        let yy: [f32; 2];
        if INV == 1 {
            for h in 0..2 {
                mov.f32(yy[h], 0.0);
                for u in 0..4 {
                    fma.rn.f32(yy[h], mixed[4 * h + u], mixed[4 * h + u], yy[h]);
                }
            }
            add.rn.f32(yy[0], yy[0], yy[1]);
        }
        // The two runs, a row's threads apart in the part's 32.
        let (col, wide): (u32, u32);
        mov.u32(col, x);
        mov.u32(wide, ntid.x);
        label(each_run);
        setp.gt.u32(past, col, 31);
        if past {
            bra(written);
        }
        mad.lo.u32(base, y, 32, col);
        setp.ge.u32(past, base, quads);
        if past {
            bra(written);
        }
        mad.lo.u32(e, query, tokens, token);
        mad.lo.u32(e, e, quads, base);
        mad.wide.u32(at, e, 16, out);
        st.global.v4.f32([at], (mixed[0], mixed[1], mixed[2], mixed[3]));
        for u in 0..4 {
            mov.f32(mixed[u], mixed[u + 4]);
        }
        add.u32(col, col, wide);
        bra(each_run);
        label(written);
        // The row's squares summed as the states' are: a part's in the first of its threads, then the 18 by halves,
        // those past them 0, as of 32.
        if INV == 1 {
            for step in 0..4 {
                warp_half::<{ 8 >> step }>(yy[0]);
            }
            mov.u32(base, sums);
            setp.ge.u32(past, x, 1);
            if past {
                bra(squares_stored);
            }
            setp.ge.u32(past, y, 18);
            if past {
                bra(squares_stored);
            }
            mad.lo.u32(mine, y, 4, base);
            st.shared.f32([mine], yy[0]);
            label(squares_stored);
            bar.sync(0);
            setp.ge.u32(past, y, 2);
            vote.sync.ballot.b32(e, past, 0xffffffff);
            setp.ne.u32(past, e, 0);
            if past {
                bra(done);
            }
            let of_part: pred;
            mov.f32(yy[0], 0.0);
            mad.lo.u32(e, y, 16, x);
            setp.lt.u32(of_part, e, 18);
            mad.lo.u32(mine, e, 4, base);
            if of_part {
                ld.shared.f32(yy[0], [mine]);
            }
            warp_sum(yy[0]);
            setp.ge.u32(past, y, 1);
            if past {
                ret();
            }
            setp.ge.u32(past, x, 1);
            if past {
                ret();
            }
            quotient(yy[1], yy[0], nf, by_n);
            add.rn.f32(yy[1], yy[1], eps);
            root(yy[0], yy[1]);
            inverse(yy[1], yy[0]);
            mad.lo.u32(e, query, tokens, token);
            mad.wide.u32(at, e, 4, inv);
            st.global.f32([at], yy[1]);
            label(done);
        }
    }

    /// Of [`gates`], the products of `runs` runs of each row of `w`, those `col` on, and of each token's of `x`, each
    /// value times its token's `scale`, onto `acc`: lane `c` of warp `z` takes run `q + cz` of each round `q`, every
    /// `4 nz`th, as [`gates`] lays them out.
    #[allow(clippy::too_many_arguments)]
    fn half(
        w: u64,
        x: u64,
        starts: [u32; 8],
        xstarts: [u32; 4],
        scale: [f32; 4],
        col: u32,
        runs: u32,
        total: u32,
        total_x: u32,
        cz: u32,
        nz: u32,
        acc: [f32; 64],
        a: [bf16x2; 32],
        b: [bf16x2; 16],
        v: [f32; 32],
    ) {
        let (q, u, e, run): (u32, u32, u32, u32);
        let (past, inside, kin): (pred, pred, pred);
        let at: u64;
        mov.u32(q, 0);
        label(top);
        setp.ge.u32(past, q, runs);
        if past {
            bra(done);
        }
        for i in 0..8 {
            add.u32(u, starts[i], col);
            add.u32(u, u, q);
            setp.lt.u32(inside, u, total);
            mad.wide.u32(at, u, 16, w);
            if inside {
                ld.global.nc.v4.b32((a[4 * i], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3]), [at]);
            }
        }
        // Each value times its token's inverse.
        for n in 0..4 {
            mad.lo.u32(u, q, 2, xstarts[n]);
            for p in 0..2 {
                let o = 8 * n + 4 * p;
                add.u32(e, u, p as u32);
                setp.lt.u32(inside, e, total_x);
                mad.wide.u32(at, e, 16, x);
                if inside {
                    ld.global.nc.v4.f32((v[o], v[o + 1], v[o + 2], v[o + 3]), [at]);
                }
            }
            for i in 0..8 {
                mul.rn.f32(v[8 * n + i], v[8 * n + i], scale[n]);
            }
            for i in 0..4 {
                cvt.rn.bf16x2.f32(b[4 * n + i], v[8 * n + 2 * i + 1], v[8 * n + 2 * i]);
            }
        }
        // Past the row's last run, where its runs are no multiple of 4, the lane's run is of the next row or token, or
        // none: its terms are 0.
        add.u32(run, q, cz);
        setp.lt.u32(kin, run, runs);
        if !kin {
            for i in 0..32 {
                cvt.rn.bf16x2.f32(a[i], 0.0, 0.0);
            }
            for i in 0..16 {
                cvt.rn.bf16x2.f32(b[i], 0.0, 0.0);
            }
        }
        // Rows g and g + 8 of tile m are `a[8 m]` and `a[8 m + 4]`; of each, the first two words for the first `mma`.
        for k2 in 0..2 {
            for n in 0..4 {
                for m in 0..4 {
                    let k = 16 * n + 4 * m;
                    let (r0, r1) = (8 * m + 2 * k2, 8 * m + 4 + 2 * k2);
                    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                        (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                        (a[r0], a[r1], a[r0 + 1], a[r1 + 1]),
                        (b[4 * n + 2 * k2], b[4 * n + 2 * k2 + 1]),
                        (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                    );
                }
            }
        }
        mad.lo.u32(q, nz, 4, q);
        bra(top);
        label(done);
    }

    /// The gates of controllers `k = ctaid.z`, as many as the grid is deep: `y[k][t][r]`, row `r` of the controller's
    /// `w[k]` times token `t`'s two inputs, each normed, `x[t] rs[t]` and `x2[k][t] rs2[k][t]`, for `r < rows = 4 quads`
    /// and `t < tokens`; a controller's rows of `x` and `rs` are `apart` rows on from
    /// the one before's, 0 where all have the same. `w` is BF16 `[rows][2 runs]` runs of 8 of each,
    /// as words of two values, those of `x` and then those of `x2`; `x` and `x2` are f32 `[tokens][runs]` runs of 8, and
    /// `rs` and `rs2` `[tokens]` the inverses of their rms, which [`mix`] writes. `mma` takes each value times its
    /// token's inverse, rounded to the nearest BF16, as of the input normed, and sums in f32: warp z of the 8 along z of
    /// a block sums runs `4 z` to `4 z + 3` of each 32, of `x` and then of `x2`, and the warps' sums are added in order.
    /// [`gates_alone`] takes them so too. Of 2048 tokens, where two `rms_norm`s wrote the inputs normed, side by side,
    /// in 28 and 47 us, for `gemm` to read in 52, it takes 56 of 8 warps, 72 of 4; and `control` after it, of the
    /// inputs in L2 then, took 54 us where it took 77.
    pub extern "ptx-kernel" fn gates(
        w: *const u32,
        x: *const f32,
        x2: *const f32,
        rs: *const f32,
        rs2: *const f32,
        y: *mut f32,
        quads: u32,
        runs: u32,
        tokens: u32,
        apart: u32,
    ) {
        let (c, g, e, row, t, total, rows, nbx, nby): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (tile, past, inside, z, nz): (u32, pred, pred, u32, u32);
        let at: u64;
        shl.b32(rows, quads, 2);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(z, tid.z);
        mov.u32(nz, ntid.z);
        mov.u32(nbx, nctaid.x);
        mov.u32(nby, nctaid.y);
        let acc: [f32; 64];
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        // Each round takes 4 runs of 8 values of each row and token, of which lane `c` loads run c at once: of a row of
        // w 16 bytes, of a token of x or x2 two of 4 floats. The `mma`s of the round take its words as words c and c +
        // 4 of a run of 8, the first two and then the last two: as both terms take each word of a lane alike, each
        // product is of one value of the row and the same of the token. Where the rows' and tokens' runs start, and
        // the tokens' inverses, are worked out once. A row is `all` runs, those of x, then those of x2.
        let (xruns, total_x, total_x2, cr, all): (u32, u32, u32, u32, u32);
        let starts: [u32; 8];
        let (xstarts, x2starts): ([u32; 4], [u32; 4]);
        let (scale, scale2): ([f32; 4], [f32; 4]);
        shl.b32(xruns, runs, 1);
        shl.b32(all, runs, 1);
        // The controller, and the first of its tokens in `x`, and in all else.
        let (k, count, kx, kt): (u32, u32, u32, u32);
        mov.u32(k, ctaid.z);
        mov.u32(count, nctaid.z);
        mul.lo.u32(kt, k, tokens);
        mul.lo.u32(kx, k, apart);
        mul.lo.u32(total, rows, all);
        mul.lo.u32(total, total, count);
        add.u32(total_x, kx, tokens);
        mul.lo.u32(total_x, total_x, xruns);
        add.u32(total_x2, kt, tokens);
        mul.lo.u32(total_x2, total_x2, xruns);
        // Warp z's first run is 4 z of every 4 nz.
        let cz: u32;
        mad.lo.u32(cz, z, 4, c);
        shl.b32(cr, cz, 1);
        for m in 0..4 {
            mov.u32(tile, ctaid.x);
            mad.lo.u32(tile, nbx, m as u32, tile);
            for h in 0..2 {
                mad.lo.u32(row, tile, 16, g);
                add.u32(row, row, 8 * h as u32);
                mad.lo.u32(row, k, rows, row);
                mad.lo.u32(starts[2 * m + h], row, all, cz);
            }
        }
        for n in 0..4 {
            mov.u32(tile, ctaid.y);
            mad.lo.u32(tile, nby, n as u32, tile);
            mad.lo.u32(t, tile, 8, g);
            // A token past the batch takes no terms of the next controller's: its inverse is 0.
            setp.lt.u32(inside, t, tokens);
            add.u32(e, kx, t);
            mad.lo.u32(xstarts[n], e, xruns, cr);
            mov.f32(scale[n], 0.0);
            mov.f32(scale2[n], 0.0);
            mad.wide.u32(at, e, 4, rs);
            if inside {
                ld.global.nc.f32(scale[n], [at]);
            }
            add.u32(e, kt, t);
            mad.lo.u32(x2starts[n], e, xruns, cr);
            mad.wide.u32(at, e, 4, rs2);
            if inside {
                ld.global.nc.f32(scale2[n], [at]);
            }
        }
        let a: [bf16x2; 32];
        let b: [bf16x2; 16];
        let v: [f32; 32];
        for i in 0..32 {
            cvt.rn.bf16x2.f32(a[i], 0.0, 0.0);
            mov.f32(v[i], 0.0);
        }
        for i in 0..16 {
            cvt.rn.bf16x2.f32(b[i], 0.0, 0.0);
        }
        let none: u32;
        mov.u32(none, 0);
        half(w, x, starts, xstarts, scale, none, runs, total, total_x, cz, nz, acc, a, b, v);
        half(w, x2, starts, x2starts, scale2, runs, runs, total, total_x2, cz, nz, acc, a, b, v);
        // Each lane's sums 4 at a time to shared memory, `[8 warps][32 lanes][4]`, and the first warp's lane adds the
        // others' to its own, in order.
        let sums: shared<[f32; 1024], 16>;
        let (base, lane, slot, more, lim): (u32, u32, u32, u32, u32);
        let (first, has): (pred, pred);
        let got: [f32; 4];
        mov.u32(base, sums);
        mad.lo.u32(lane, g, 64, base);
        mad.lo.u32(lane, c, 16, lane);
        mad.lo.u32(slot, z, 512, lane);
        // The warps whose sums the lane adds: none but of the first.
        setp.eq.u32(first, z, 0);
        selp.u32(lim, nz, 0, first);
        for h in 0..16 {
            let k = 4 * h;
            st.shared.v4.f32([slot], (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]));
            bar.sync(0);
            for w in 1..8 {
                mov.u32(more, w as u32);
                setp.lt.u32(has, more, lim);
                if has {
                    ld.shared.v4.f32((got[0], got[1], got[2], got[3]), [lane + 512 * w as u32]);
                }
                for i in 0..4 {
                    if has {
                        add.rn.f32(acc[k + i], acc[k + i], got[i]);
                    }
                }
            }
            bar.sync(0);
        }
        // Lane `c + 4 g` has rows g and g + 8 of a tile, `acc[2 h + p]`, of tokens 2c + p. It takes rows 4c + i of
        // token g, of lane `g / 2 + 4 ((4c + i) % 8)`, its `acc[2 h + g % 2]` with h = 1 where c >= 2.
        let out: [f32; 64];
        let (src, odd): (u32, u32);
        let (upper, odd_p): (pred, pred);
        let parts: [f32; 4];
        let (lo, hi): (f32, f32);
        setp.ge.u32(upper, c, 2);
        and.b32(odd, g, 1);
        setp.ne.u32(odd_p, odd, 0);
        for i in 0..4 {
            shl.b32(src, c, 2);
            add.u32(src, src, i as u32);
            and.b32(src, src, 7);
            shl.b32(src, src, 2);
            shr.u32(e, g, 1);
            add.u32(src, src, e);
            for k in 0..16 {
                for r in 0..4 {
                    shfl.sync.idx.b32(parts[r], acc[4 * k + r], src, 31, 0xffffffff);
                }
                selp.f32(lo, parts[1], parts[0], odd_p);
                selp.f32(hi, parts[3], parts[2], odd_p);
                selp.f32(out[4 * k + i], hi, lo, upper);
            }
        }
        // The tiles of each token, a grid's width apart: each round writes the first, and moves the others down.
        let (col, first, wx, wy, nr, mr): (u32, u32, u32, u32, u32, u32);
        mov.u32(first, ctaid.x);
        mov.u32(e, ntid.x);
        mad.lo.u32(first, first, e, c);
        mul.lo.u32(wx, e, nbx);
        mov.u32(t, ctaid.y);
        mov.u32(e, ntid.y);
        mad.lo.u32(t, t, e, g);
        mul.lo.u32(wy, e, nby);
        mov.u32(nr, 0);
        setp.ge.u32(past, z, 1);
        if past {
            bra(stored);
        }
        label(each_token);
        setp.ge.u32(past, nr, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, t, tokens);
        if past {
            bra(stored);
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_quad);
        setp.ge.u32(past, mr, 4);
        if past {
            bra(quads_stored);
        }
        setp.ge.u32(past, col, quads);
        if past {
            bra(quads_stored);
        }
        add.u32(e, kt, t);
        mad.lo.u32(e, e, quads, col);
        mad.wide.u32(at, e, 16, y);
        st.global.v4.f32([at], (out[0], out[1], out[2], out[3]));
        for i in 0..12 {
            mov.f32(out[i], out[i + 4]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_quad);
        label(quads_stored);
        for i in 0..48 {
            mov.f32(out[i], out[i + 16]);
        }
        add.u32(t, t, wy);
        add.u32(nr, nr, 1);
        bra(each_token);
        label(stored);
    }

    /// [`gates`] of tokens each alone, 8 at most, before the warps' sums are added: `y[k][z][t][r]`, the sum of warp z of
    /// 8, bit for bit, which [`control`] adds in order. Inputs of 2304 floats at most: of more, none. A block is of a
    /// tile of 16 rows, `ctaid.x`, a sum, `ctaid.y`, and a controller, `ctaid.z`, and two warps, one for `x` and one for
    /// `x2`, which goes on from the first's sums. Each loads all its terms at once, 9 runs of 8 of each of its lanes' two
    /// rows, and so waits for memory once, where a warp of [`gates`], of a few tokens, waits for each round.
    pub extern "ptx-kernel" fn gates_alone(
        w: *const u32,
        x: *const f32,
        x2: *const f32,
        rs: *const f32,
        rs2: *const f32,
        y: *mut f32,
        quads: u32,
        runs: u32,
        tokens: u32,
        apart: u32,
    ) {
        let hand: shared<[f32; 256], 16>;
        let (c, g, u, tile, z, k, count, e, run, kx, kt, total, total_x, total_x2, all, slot): (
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
            u32,
            u32,
        );
        let (past, inside, second, kin, first, own): (pred, pred, pred, pred, pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(u, tid.z);
        mov.u32(tile, ctaid.x);
        mov.u32(z, ctaid.y);
        mov.u32(k, ctaid.z);
        mov.u32(count, nctaid.z);
        setp.ge.u32(past, z, 8);
        if past {
            ret();
        }
        setp.gt.u32(past, tokens, 8);
        if past {
            ret();
        }
        setp.gt.u32(past, runs, 288);
        if past {
            ret();
        }
        setp.ne.u32(second, u, 0);
        mul.lo.u32(kt, k, tokens);
        mul.lo.u32(kx, k, apart);
        shl.b32(all, runs, 1);
        mul.lo.u32(total, quads, 4);
        mul.lo.u32(total, total, all);
        mul.lo.u32(total, total, count);
        add.u32(total_x, kx, tokens);
        mul.lo.u32(total_x, total_x, all);
        add.u32(total_x2, kt, tokens);
        mul.lo.u32(total_x2, total_x2, all);
        // The warp's terms, of round r: words 0 and 1, of rows g and g + 8, of its lanes' runs of `w`, then words 2 and
        // 3, and so of the token's, times its inverse.
        let (a, v): ([bf16x2; 72], [f32; 72]);
        let scale: f32;
        mov.f32(scale, 0.0);
        for i in 0..72 {
            cvt.rn.bf16x2.f32(a[i], 0.0, 0.0);
            mov.f32(v[i], 0.0);
        }
        let scale2: f32;
        mov.f32(scale2, 0.0);
        add.u32(run, kx, tokens);
        add.u32(e, kx, g);
        setp.lt.u32(kin, e, run);
        mad.wide.u32(at, e, 4, rs);
        if kin {
            ld.global.nc.f32(scale, [at]);
        }
        add.u32(run, kt, tokens);
        add.u32(e, kt, g);
        setp.lt.u32(kin, e, run);
        mad.wide.u32(at, e, 4, rs2);
        if kin {
            ld.global.nc.f32(scale2, [at]);
        }
        selp.f32(scale, scale2, scale, second);
        let col: u32;
        mul.lo.u32(col, u, runs);
        for r in 0..9 {
            // The lane's run of the round, of each of the two halves of a row.
            mad.lo.u32(run, z, 4, c);
            add.u32(run, run, (32 * r) as u32);
            // A lane whose run is past the row's last, or of a token past the batch, or whose warp is for the other
            // input, takes the index past the memory's last instead, so that one compare keeps out all.
            setp.lt.u32(kin, run, runs);
            setp.lt.and.u32(own, g, tokens, kin);
            setp.eq.and.u32(first, u, 0, own);
            setp.eq.and.u32(own, u, 1, own);
            for h in 0..2 {
                mul.lo.u32(e, quads, 4);
                mul.lo.u32(e, e, k);
                mad.lo.u32(e, tile, 16, e);
                add.u32(e, e, g);
                add.u32(e, e, (8 * h) as u32);
                mad.lo.u32(e, e, all, col);
                add.u32(e, e, run);
                selp.u32(e, e, total, kin);
                setp.lt.u32(inside, e, total);
                mad.wide.u32(at, e, 16, w);
                if inside {
                    ld.global.nc.v4.b32((a[8 * r + h], a[8 * r + 2 + h], a[8 * r + 4 + h], a[8 * r + 6 + h]), [at]);
                }
            }
            for p in 0..2 {
                let o = 8 * r + 4 * p;
                add.u32(e, kx, g);
                mad.lo.u32(e, e, runs, run);
                mad.lo.u32(e, e, 2, p as u32);
                selp.u32(e, e, total_x, first);
                setp.lt.u32(inside, e, total_x);
                mad.wide.u32(at, e, 16, x);
                if inside {
                    ld.global.nc.v4.f32((v[o], v[o + 1], v[o + 2], v[o + 3]), [at]);
                }
                add.u32(e, kt, g);
                mad.lo.u32(e, e, runs, run);
                mad.lo.u32(e, e, 2, p as u32);
                selp.u32(e, e, total_x2, own);
                setp.lt.u32(inside, e, total_x2);
                mad.wide.u32(at, e, 16, x2);
                if inside {
                    ld.global.nc.v4.f32((v[o], v[o + 1], v[o + 2], v[o + 3]), [at]);
                }
            }
        }
        let b: [bf16x2; 36];
        for i in 0..36 {
            mul.rn.f32(v[2 * i], v[2 * i], scale);
            mul.rn.f32(v[2 * i + 1], v[2 * i + 1], scale);
            cvt.rn.bf16x2.f32(b[i], v[2 * i + 1], v[2 * i]);
        }
        let acc: [f32; 4];
        for i in 0..4 {
            mov.f32(acc[i], 0.0);
        }
        // Both warps sum their own terms, and then onto the first's sums, of which the second's are the block's: a way
        // of each warp's own would part them.
        mov.u32(slot, hand);
        mad.lo.u32(slot, g, 64, slot);
        mad.lo.u32(slot, c, 16, slot);
        chain(acc, a, b);
        mad.lo.u32(e, u, 512, slot);
        st.shared.v4.f32([e], (acc[0], acc[1], acc[2], acc[3]));
        bar.sync(0);
        ld.shared.v4.f32((acc[0], acc[1], acc[2], acc[3]), [slot]);
        chain(acc, a, b);
        // Lane `c + 4 g` has rows g and g + 8 of the tile, `acc[2 h + p]`, of tokens 2c + p. It takes rows 4c + i of
        // token g, of lane `g / 2 + 4 ((4c + i) % 8)`, its `acc[2 h + g % 2]` with h = 1 where c >= 2.
        let out: [f32; 4];
        let (upper, odd): (pred, pred);
        setp.ge.u32(upper, c, 2);
        and.b32(e, g, 1);
        setp.ne.u32(odd, e, 0);
        for i in 0..4 {
            let (src, half): (u32, u32);
            let parts: [f32; 4];
            let (lo, hi): (f32, f32);
            shl.b32(src, c, 2);
            add.u32(src, src, i as u32);
            and.b32(src, src, 7);
            shl.b32(src, src, 2);
            shr.u32(half, g, 1);
            add.u32(src, src, half);
            for r in 0..4 {
                shfl.sync.idx.b32(parts[r], acc[r], src, 31, 0xffffffff);
            }
            selp.f32(lo, parts[1], parts[0], odd);
            selp.f32(hi, parts[3], parts[2], odd);
            selp.f32(out[i], hi, lo, upper);
        }
        setp.lt.u32(past, u, 1);
        if past {
            bra(done);
        }
        setp.gt.u32(past, u, 1);
        if past {
            bra(done);
        }
        mad.lo.u32(run, tile, 4, c);
        setp.ge.u32(past, run, quads);
        if past {
            bra(done);
        }
        setp.ge.u32(past, g, tokens);
        if past {
            bra(done);
        }
        mad.lo.u32(e, k, 8, z);
        mad.lo.u32(e, e, tokens, g);
        mad.lo.u32(e, e, quads, run);
        mad.wide.u32(at, e, 16, y);
        st.global.v4.f32([at], (out[0], out[1], out[2], out[3]));
        label(done);
    }

    /// The products of [`gates_alone`]'s 9 rounds, in turn, onto `acc`.
    fn chain(acc: [f32; 4], a: [bf16x2; 72], b: [bf16x2; 36]) {
        for i in 0..18 {
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (a[4 * i], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3]),
                (b[2 * i], b[2 * i + 1]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
        }
    }

    /// The words `at_j` of `x` `[n]` that are below `n` set to `to_j`, of the 8 pairs, the last where two name one
    /// word, in the order of the queue's work: so the host writes a few words with no copy, which waits behind the
    /// copies over the bus that run beside the kernels. A thread a word, `ctaid.x ntid.x + tid.x`, which it writes
    /// where a pair names it.
    pub extern "ptx-kernel" fn set_words(
        x: *mut u32,
        n: u32,
        at_0: u32,
        to_0: u32,
        at_1: u32,
        to_1: u32,
        at_2: u32,
        to_2: u32,
        at_3: u32,
        to_3: u32,
        at_4: u32,
        to_4: u32,
        at_5: u32,
        to_5: u32,
        at_6: u32,
        to_6: u32,
        at_7: u32,
        to_7: u32,
    ) {
        let (b, size, t, i, v): (u32, u32, u32, u32, u32);
        let (past, named): (pred, pred);
        let at: u64;
        mov.u32(b, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, b, size, t);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        mov.u32(v, 0);
        setp.ne.u32(named, 0, 0);
        take(i, at_0, to_0, v, named);
        take(i, at_1, to_1, v, named);
        take(i, at_2, to_2, v, named);
        take(i, at_3, to_3, v, named);
        take(i, at_4, to_4, v, named);
        take(i, at_5, to_5, v, named);
        take(i, at_6, to_6, v, named);
        take(i, at_7, to_7, v, named);
        mad.wide.u32(at, i, 4, x);
        if named {
            st.global.u32([at], v);
        }
    }

    /// Of word `i`, `t` into `v` and `named` set, where `a` names it.
    fn take(i: u32, a: u32, t: u32, v: u32, named: pred) {
        let hit: pred;
        setp.eq.u32(hit, a, i);
        selp.u32(v, t, v, hit);
        or.pred(named, named, hit);
    }

    /// `tanh(v)`, into `v`: `(1 - e) / (1 + e)` of `e = exp(-2 |v|)`, with the sign of `v`. The quotient is `div.rn`'s,
    /// which jumps, so that no two run side by side: of the inverse nearly and two corrections of it, each exact but
    /// for its last rounding, it has the same bits of each of the 1 065 353 217 floats `e` of 0 to 1.
    fn tanh(v: f32) {
        let (a, e, d, y, r, less): (f32, f32, f32, f32, f32, f32);
        abs.f32(a, v);
        mul.rn.f32(a, a, -2.885_39);
        ex2.approx.f32(e, a);
        mov.f32(d, 1.0);
        sub.rn.f32(d, d, e);
        add.rn.f32(e, e, 1.0);
        rcp.approx.f32(y, e);
        neg.f32(less, e);
        mul.rn.f32(a, d, y);
        for _ in 0..2 {
            fma.rn.f32(r, less, a, d);
            fma.rn.f32(a, r, y, a);
        }
        copysign.f32(v, v, a);
    }

    /// Controllers `k = ctaid.z`, as many as the grid is deep, of each of `tokens`: `out = cur - tanh(f) cur + tanh(m)
    /// msg` of each of the `n = 4 quads` channels, where `f` and `m` are the channel's rows of the controller's `fg`,
    /// BF16 `[2][n][64]`, forget's then gain's, times the token's 64 gates, as BF16, on the tensor cores. A gate is the
    /// sum of the `C` of `gates` in order, `[k][C][tokens][64]`: one of [`gates`], 8 of [`gates_alone`]. `msg` and
    /// `out` are `[k][tokens][n]`, and a controller's rows of `cur` are `apart` rows on from the one before's, 0 where
    /// all have the same.
    ///
    /// A block is `[4][8][W]`, `W` warps, of 16 tokens of `C = 1`, from `16 ctaid.y` on, and 8 of `C = 8`, from `8
    /// ctaid.y`, the rows of `mma`'s tiles. Warp `w`, of lanes `q + 4 g`, has `N` tiles of 8 channels each, the
    /// columns, tile `W ctaid.x + w` and each a grid's warps along x after: of each, `mma`'s products of forget's and
    /// of gain's rows, then the controller of each of its lane's pairs of a token and 2 channels. The products take the
    /// 64 gates in an order of their own, alike of the gates and of the rows: of lane `q + 4 g`, gates `16 q` to `16 q
    /// + 15` in turn, 4 of each of the 4 runs of 16, so that it reads 16 of a token's gates and 8 words of a row at
    /// once.
    ///
    /// Of `C = 1` a block is one warp. A tile's loads wait for those of the tile before. Of 2048 tokens, where `gemm`
    /// made the sums of a controller's rows, `[tokens][2][n]`, in 39 us, and this kernel read them, in 83 us, it takes
    /// 72 us: the tiles' controllers in turn keep 88 registers, where all after the products kept 98, and 20 warps of
    /// an SM, where 16 took 95 us.
    ///
    /// Of `C = 8`, tokens each alone, whose tiles fill no GPU, a warp has a tile, and a block is 4 warps, no fewer:
    /// each sums a quarter of the gates of its 8 tokens, and all read the sums from shared memory. Where each warp
    /// summed all of them for itself, 1 controller of a token took 3.5 us, for 1.5, and 3 took 4.2, for 2.1.
    #[instances((1, 8), (8, 1))]
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn control<const C: usize, const N: usize>(
        cur: *const f32,
        msg: *const f32,
        gates: *const f32,
        fg: *const u32,
        out: *mut f32,
        quads: u32,
        tokens: u32,
        apart: u32,
    ) {
        let (g, q, ch, e, end, tile, size, n, pairs, bx, nbx): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let at: u64;
        let past: pred;
        shl.b32(pairs, quads, 1);
        shl.b32(n, quads, 2);
        mov.u32(q, tid.x);
        mov.u32(g, tid.y);
        // The warp's first tile, and the warps along x, which take a tile each in turn.
        let (z, warps): (u32, u32);
        mov.u32(z, tid.z);
        mov.u32(warps, ntid.z);
        mov.u32(bx, ctaid.x);
        mad.lo.u32(bx, bx, warps, z);
        mov.u32(nbx, nctaid.x);
        mul.lo.u32(nbx, nbx, warps);
        // The controller; the first of its tokens in `cur`, and in all else; and the rows of `fg` before its own.
        let (k, kx, kt, kf): (u32, u32, u32, u32);
        mov.u32(k, ctaid.z);
        mul.lo.u32(kt, k, tokens);
        mul.lo.u32(kx, k, apart);
        mul.lo.u32(kf, k, n);
        shl.b32(kf, kf, 1);
        // Tokens `16 ctaid.y + g` and 8 after, of a block of [4][8]: rows g and g + 8, and whether each is of the
        // batch.
        let (rows, inside): ([u32; 2], [pred; 2]);
        mov.u32(rows[0], ctaid.y);
        mov.u32(size, ntid.y);
        mul.lo.u32(rows[0], rows[0], size);
        if C == 1 {
            shl.b32(rows[0], rows[0], 1);
        }
        add.u32(rows[0], rows[0], g);
        add.u32(rows[1], rows[0], size);
        for w in 0..2 {
            setp.lt.u32(inside[w], rows[w], tokens);
        }
        // The gates, the first operands: of run `ks`, `a[4 ks + w]` of row g + 8w, gates `16 q + 4 ks` and one after,
        // and `a[4 ks + 2 + w]` the two after them; none of a token past the batch.
        let a: [bf16x2; 16];
        for i in 0..16 {
            mov.b32(a[i], 0);
        }
        if C == 1 {
            for w in 0..2 {
                let v: [f32; 16];
                for s in 0..4 {
                    for i in 0..4 {
                        mov.f32(v[4 * s + i], 0.0);
                    }
                    mad.lo.u32(e, k, tokens, rows[w]);
                    mad.lo.u32(e, e, 16, s as u32);
                    mad.lo.u32(e, q, 4, e);
                    mad.wide.u32(at, e, 16, gates);
                    if inside[w] {
                        ld.global.nc.v4.f32((v[4 * s], v[4 * s + 1], v[4 * s + 2], v[4 * s + 3]), [at]);
                    }
                }
                for ks in 0..4 {
                    cvt.rn.bf16x2.f32(a[4 * ks + w], v[4 * ks + 1], v[4 * ks]);
                    cvt.rn.bf16x2.f32(a[4 * ks + 2 + w], v[4 * ks + 3], v[4 * ks + 2]);
                }
            }
        } else {
            // Lane `q + 4 g` of warp z of the block's 4 has gates `16 z + 4 q` to 3 past, of token g: their sums, which
            // it rounds and gives the block.
            let whole: shared<[u32; 256], 16>;
            let (v, base): ([f32; 4 * C], u32);
            let two: [bf16x2; 2];
            for p in 0..C {
                let i = 4 * p;
                for r in 0..4 {
                    mov.f32(v[i + r], 0.0);
                }
                mad.lo.u32(e, k, C as u32, p as u32);
                mad.lo.u32(e, e, tokens, rows[0]);
                mad.lo.u32(e, e, 4, z);
                mad.lo.u32(e, e, 4, q);
                mad.wide.u32(at, e, 16, gates);
                if inside[0] {
                    ld.global.nc.v4.f32((v[i], v[i + 1], v[i + 2], v[i + 3]), [at]);
                }
            }
            for i in 4..4 * C {
                add.rn.f32(v[i % 4], v[i % 4], v[i]);
            }
            cvt.rn.bf16x2.f32(two[0], v[1], v[0]);
            cvt.rn.bf16x2.f32(two[1], v[3], v[2]);
            setp.ge.u32(past, q, 4);
            if past {
                bra(given);
            }
            setp.ge.u32(past, g, 8);
            if past {
                bra(given);
            }
            setp.ge.u32(past, z, 4);
            if past {
                bra(given);
            }
            mov.u32(base, whole);
            mad.lo.u32(base, g, 128, base);
            mad.lo.u32(base, z, 32, base);
            mad.lo.u32(base, q, 8, base);
            st.shared.v2.b32([base], (two[0], two[1]));
            label(given);
            bar.sync(0);
            mov.u32(base, whole);
            mad.lo.u32(base, g, 128, base);
            mad.lo.u32(base, q, 32, base);
            for ks in 0..2 {
                let i = 8 * ks;
                ld.shared.v4.b32((a[i], a[i + 2], a[i + 4], a[i + 6]), [base + 16 * ks as u32]);
            }
        }
        // Of each tile in turn, its products, then the controller of each of the lane's pairs of a token and 2
        // channels, `ys[16 w + 2 nt + j]` of row g + 8w, tile nt and its channel `2q + j`, of each row in turn, then
        // each tile, as the stores take them. A tile's loads are under guards, not past a jump, so that those of the
        // tiles after it start before its products: of the rows of `fg`, none past the channels, and of `cur` and
        // `msg`, none past the controller's `tokens * pairs` pairs.
        let (ys, total, col, first, wx): ([f32; 4 * N], u32, u32, u32, u32);
        for i in 0..4 * N {
            mov.f32(ys[i], 0.0);
        }
        let total_x: u32;
        add.u32(total, kt, tokens);
        mul.lo.u32(total, total, pairs);
        add.u32(total_x, kx, tokens);
        mul.lo.u32(total_x, total_x, pairs);
        mad.lo.u32(first, bx, 4, q);
        shl.b32(wx, nbx, 2);
        for nt in 0..N {
            // The second operands, column g of forget's and gain's rows of the tile's channels, the lane's 8 words of
            // each, of run `ks` words `2 ks` and `2 ks + 1`.
            let whole: pred;
            mad.lo.u32(tile, nbx, nt as u32, bx);
            mad.lo.u32(end, tile, 8, 8);
            setp.le.u32(whole, end, n);
            mad.lo.u32(ch, tile, 8, g);
            let (fw, gw): ([u32; 8], [u32; 8]);
            for i in 0..8 {
                mov.u32(fw[i], 0);
                mov.u32(gw[i], 0);
            }
            for s in 0..2 {
                let (af, ag): (u64, u64);
                add.u32(e, ch, kf);
                mad.lo.u32(e, e, 8, s as u32);
                mad.lo.u32(e, q, 2, e);
                mad.wide.u32(af, e, 16, fg);
                add.u32(e, ch, kf);
                add.u32(e, e, n);
                mad.lo.u32(e, e, 8, s as u32);
                mad.lo.u32(e, q, 2, e);
                mad.wide.u32(ag, e, 16, fg);
                if whole {
                    ld.global.nc.v4.u32((fw[4 * s], fw[4 * s + 1], fw[4 * s + 2], fw[4 * s + 3]), [af]);
                    ld.global.nc.v4.u32((gw[4 * s], gw[4 * s + 1], gw[4 * s + 2], gw[4 * s + 3]), [ag]);
                }
            }
            // The inputs and messages of the lane's pairs, `x[2 w + j]` and `v[..]`.
            let (x, v): ([f32; 4], [f32; 4]);
            for i in 0..4 {
                mov.f32(x[i], 0.0);
                mov.f32(v[i], 0.0);
            }
            mad.lo.u32(col, wx, nt as u32, first);
            for w in 0..2 - C / 8 {
                let (ac, am): (u64, u64);
                let has: pred;
                add.u32(e, kx, rows[w]);
                mad.lo.u32(e, e, pairs, col);
                setp.lt.u32(has, e, total_x);
                mad.wide.u32(ac, e, 8, cur);
                if has {
                    ld.global.nc.v2.f32((x[2 * w], x[2 * w + 1]), [ac]);
                }
                add.u32(e, kt, rows[w]);
                mad.lo.u32(e, e, pairs, col);
                setp.lt.u32(has, e, total);
                mad.wide.u32(am, e, 8, msg);
                if has {
                    ld.global.nc.v2.f32((v[2 * w], v[2 * w + 1]), [am]);
                }
            }
            // `f[2 w + j]` and `gn[..]` of row g + 8w and channel `2q + j`.
            let (f, gn): ([f32; 4], [f32; 4]);
            for i in 0..4 {
                mov.f32(f[i], 0.0);
                mov.f32(gn[i], 0.0);
            }
            for ks in 0..4 {
                let (bf, bg): ([bf16x2; 2], [bf16x2; 2]);
                for h in 0..2 {
                    mov.b32(bf[h], fw[2 * ks + h]);
                    mov.b32(bg[h], gw[2 * ks + h]);
                }
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (f[0], f[1], f[2], f[3]),
                    (a[4 * ks], a[4 * ks + 1], a[4 * ks + 2], a[4 * ks + 3]),
                    (bf[0], bf[1]),
                    (f[0], f[1], f[2], f[3]),
                );
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (gn[0], gn[1], gn[2], gn[3]),
                    (a[4 * ks], a[4 * ks + 1], a[4 * ks + 2], a[4 * ks + 3]),
                    (bg[0], bg[1]),
                    (gn[0], gn[1], gn[2], gn[3]),
                );
            }
            for i in 0..4 - C / 8 * 2 {
                let y: f32;
                tanh(f[i]);
                tanh(gn[i]);
                neg.f32(f[i], f[i]);
                fma.rn.f32(y, f[i], x[i], x[i]);
                fma.rn.f32(ys[2 * N * (i / 2) + 2 * nt + i % 2], gn[i], v[i], y);
            }
        }
        // The two rows, a block's height of tokens apart, and the 8 tiles of each row, a grid's width of pairs of
        // channels apart: pair `4 ctaid.x + q` of a token's and each `4 nctaid.x` after it.
        let (nr, mr, tok): (u32, u32, u32);
        setp.ge.u32(past, q, 4);
        if past {
            bra(stored);
        }
        mov.u32(tok, rows[0]);
        mov.u32(nr, 0);
        label(each_row);
        setp.ge.u32(past, nr, 2 - C as u32 / 8);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, tok, tokens);
        if past {
            bra(stored);
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_tile);
        setp.ge.u32(past, mr, N as u32);
        if past {
            bra(tiles_stored);
        }
        setp.ge.u32(past, col, pairs);
        if past {
            bra(tiles_stored);
        }
        add.u32(e, kt, tok);
        mad.lo.u32(e, e, pairs, col);
        mad.wide.u32(at, e, 8, out);
        st.global.v2.f32([at], (ys[0], ys[1]));
        for i in 0..2 * N - 2 {
            mov.f32(ys[i], ys[i + 2]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_tile);
        label(tiles_stored);
        for i in 0..2 * N {
            mov.f32(ys[i], ys[i + 2 * N]);
        }
        add.u32(tok, tok, size);
        add.u32(nr, nr, 1);
        bra(each_row);
        label(stored);
    }

    /// The short convolution of an input `x`, with `h` the 3 inputs before it, oldest first, and the weights `w`:
    /// `(w0 h0 + w1 h1 + w2 h2 + w3 x + x t0 + h2 t1 + h1 t2 + h0 t3 + x) scale`, of the taps `t` (0 where there are
    /// none), into `y`.
    fn conv(y: f32, x: f32, h: [f32; 3], w: [f32; 4], t: [f32; 4], scale: f32) {
        mul.rn.f32(y, w[0], h[0]);
        fma.rn.f32(y, w[1], h[1], y);
        fma.rn.f32(y, w[2], h[2], y);
        fma.rn.f32(y, w[3], x, y);
        fma.rn.f32(y, x, t[0], y);
        fma.rn.f32(y, h[2], t[1], y);
        fma.rn.f32(y, h[1], t[2], y);
        fma.rn.f32(y, h[0], t[3], y);
        add.rn.f32(y, y, x);
        mul.rn.f32(y, y, scale);
    }

    /// The short convolution of `a`, `[n]`, with its ring of the 3 inputs before, oldest first, and its 4 weights, each
    /// `[n][4]`, `(w0 h0 + w1 h1 + w2 h2 + w3 a + a) scale`, added to `x` where `add` is 1 and written over it where it
    /// is 0. `a` joins the ring. A thread a channel.
    pub extern "ptx-kernel" fn conv_res(
        a: *const f32,
        w: *const f32,
        ring: *mut f32,
        x: *mut f32,
        n: u32,
        scale: f32,
        add: u32,
    ) {
        let (block, size, t, i): (u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (y, v, old, z): (f32, f32, f32, f32);
        let (h, wt, taps): ([f32; 3], [f32; 4], [f32; 4]);
        let (at, at_x): (u64, u64);
        mad.wide.u32(at, i, 4, a);
        ld.global.nc.f32(v, [at]);
        for j in 0..4 {
            mov.f32(taps[j], 0.0);
        }
        mad.wide.u32(at, i, 16, w);
        ld.global.nc.v4.f32((wt[0], wt[1], wt[2], wt[3]), [at]);
        mad.wide.u32(at, i, 16, ring);
        ld.global.v4.f32((h[0], h[1], h[2], z), [at]);
        mad.wide.u32(at_x, i, 4, x);
        ld.global.f32(old, [at_x]);
        conv(y, v, h, wt, taps, scale);
        st.global.v4.f32([at], (h[1], h[2], v, z));
        let keep: pred;
        setp.ne.u32(keep, add, 0);
        if keep {
            add.rn.f32(y, y, old);
        }
        st.global.f32([at_x], y);
    }

    /// The attention's inputs of `tokens` tokens each alone, a launch of a grid `[4][24][tokens]` of blocks of 128,
    /// each `ctaid.x` a part of the work for head `ctaid.y`, of token `ctaid.z` where the work is a token's. A token's
    /// rows of `kproj`, `vproj`, `qx` and `rx` are `stride` floats past the one's before, and of `ktaps` and `vtaps`
    /// `kstride` and `vstride`, 0 where the tokens share their taps. Block 0 the head's relative state, its 16 floats
    /// of `rx` times `rs`, clipped to the norm `rclip`, times the token's `post`, into the token's of `r`,
    /// `[tokens][24][16]`, as `clip_r` has it. Block 1 the head's 128 floats of `qx` times `qs`, clipped to the norm
    /// `clip`, times `post`, into the token's of `q`, `[tokens][24][128]`, as `clip_q` has them. Block 2 of token 0 the
    /// K of kv head `ctaid.y < 8` of each token in turn, a thread a channel of its 128: the short convolution of
    /// `kproj` `[1024]` with its ring `kring` and weights `kw`, `[1024][4]`, and the head's 4 taps `ktaps` `[8][4]`,
    /// times `cscale`, clipped to the norm `clip`, into the row of `kcache` `[rows][1024]` of the token's position as
    /// f16: token 0's `row`, and down, round from `rows - 1` past row 0. The token's input joins the ring, which
    /// `khist` is given as well, `[tokens][slots][1024][4]` of rings, or the last token's alone where `slots` is 0.
    /// Block 3 its V so, over its rms with `eps`.
    pub extern "ptx-kernel" fn prep(
        kproj: *const f32,
        ktaps: *const f32,
        kw: *const f32,
        kring: *mut f32,
        khist: *mut f32,
        kcache: *mut u16,
        vproj: *const f32,
        vtaps: *const f32,
        vw: *const f32,
        vring: *mut f32,
        vhist: *mut f32,
        vcache: *mut u16,
        qx: *const f32,
        qs: *const f32,
        rx: *const f32,
        rs: *const f32,
        post: *const f32,
        q: *mut f32,
        r: *mut f32,
        tokens: u32,
        stride: u32,
        kstride: u32,
        vstride: u32,
        slots: u32,
        row: u32,
        rows: u32,
        cscale: f32,
        clip: f32,
        rclip: f32,
        eps: f32,
    ) {
        let sums: shared<[f32; 128]>;
        let (bx, by, bz, t, base, i, e, k, mine): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (role, inside): (pred, pred);
        let at: u64;
        mov.u32(bx, ctaid.x);
        mov.u32(by, ctaid.y);
        mov.u32(bz, ctaid.z);
        mov.u32(t, tid.x);
        mov.u32(base, sums);
        setp.lt.u32(inside, t, 128);
        setp.ge.u32(role, by, 24);
        if role {
            ret();
        }
        setp.ge.u32(role, bz, tokens);
        if role {
            ret();
        }
        // The relative state of head `by`, clipped: each of 16 threads works out the norm for itself, summed in the
        // order of `clip_r`'s lanes, and its own float.
        setp.ge.u32(role, bx, 1);
        if role {
            bra(queries);
        }
        {
            let past: pred;
            setp.ge.u32(past, t, 16);
            if past {
                ret();
            }
            let (rv, sq, sv, f, p, own): ([f32; 16], [f32; 16], f32, f32, f32, f32);
            for j in 0..16 {
                mad.lo.u32(e, by, 16, j as u32);
                mad.lo.u32(k, bz, stride, e);
                mad.wide.u32(at, k, 4, rx);
                ld.global.nc.f32(rv[j], [at]);
                mad.wide.u32(at, e, 4, rs);
                ld.global.nc.f32(sv, [at]);
                mul.rn.f32(rv[j], rv[j], sv);
                mul.rn.f32(sq[j], rv[j], rv[j]);
            }
            for half in [8usize, 4, 2, 1] {
                for j in 0..half {
                    add.rn.f32(sq[j], sq[j], sq[j + half]);
                }
            }
            sqrt.rn.f32(f, sq[0]);
            add.rn.f32(f, f, 1e-6);
            div.rn.f32(f, rclip, f);
            min.f32(f, f, 1.0);
            max.f32(f, f, 0.0);
            mad.wide.u32(at, bz, 4, post);
            ld.global.nc.f32(p, [at]);
            mul.rn.f32(f, f, p);
            mad.lo.u32(e, by, 16, t);
            mad.lo.u32(k, bz, stride, e);
            mad.wide.u32(at, k, 4, rx);
            ld.global.nc.f32(own, [at]);
            mad.wide.u32(at, e, 4, rs);
            ld.global.nc.f32(sv, [at]);
            mul.rn.f32(own, own, sv);
            mul.rn.f32(own, own, f);
            mad.lo.u32(e, bz, 384, e);
            mad.wide.u32(at, e, 4, r);
            st.global.f32([at], own);
            ret();
        }
        // The queries of head `by`, clipped.
        label(queries);
        setp.gt.u32(role, bx, 1);
        if role {
            bra(keys);
        }
        {
            let (v, sc, sq, f, w, p): (f32, f32, f32, f32, f32, f32);
            mad.lo.u32(i, by, 128, t);
            mov.f32(v, 0.0);
            mov.f32(sc, 0.0);
            mad.lo.u32(e, bz, stride, i);
            mad.wide.u32(at, e, 4, qx);
            if inside {
                ld.global.nc.f32(v, [at]);
            }
            mad.wide.u32(at, i, 4, qs);
            if inside {
                ld.global.nc.f32(sc, [at]);
            }
            mul.rn.f32(v, v, sc);
            mul.rn.f32(sq, v, v);
            warp_sum(sq);
            mad.lo.u32(mine, t, 4, base);
            if inside {
                st.shared.f32([mine], sq);
            }
            bar.sync(0);
            mov.f32(sq, 0.0);
            for j in 0..4 {
                ld.shared.f32(w, [base + 128 * j]);
                add.rn.f32(sq, sq, w);
            }
            sqrt.rn.f32(f, sq);
            add.rn.f32(f, f, 1e-6);
            div.rn.f32(f, clip, f);
            min.f32(f, f, 1.0);
            max.f32(f, f, 0.0);
            mad.wide.u32(at, bz, 4, post);
            ld.global.nc.f32(p, [at]);
            mul.rn.f32(f, f, p);
            mul.rn.f32(v, v, f);
            mad.lo.u32(e, bz, 3072, i);
            mad.wide.u32(at, e, 4, q);
            if inside {
                st.global.f32([at], v);
            }
            ret();
        }
        // K and V, of each token in turn, by the blocks of token 0.
        label(keys);
        setp.gt.u32(role, bx, 3);
        if role {
            ret();
        }
        setp.ge.u32(role, by, 8);
        if role {
            ret();
        }
        setp.ge.u32(role, bz, 1);
        if role {
            ret();
        }
        setp.gt.u32(role, bx, 2);
        if role {
            bra(values);
        }
        // The K of kv head `by`.
        {
            let (y, x, sq, v, f, z): (f32, f32, f32, f32, f32, f32);
            let (tp, h, wt): ([f32; 4], [f32; 3], [f32; 4]);
            let (j, r): (u32, u32);
            let past: pred;
            mad.lo.u32(i, by, 128, t);
            for n in 0..4 {
                mov.f32(wt[n], 0.0);
            }
            for n in 0..3 {
                mov.f32(h[n], 0.0);
            }
            mov.f32(z, 0.0);
            mad.wide.u32(at, i, 16, kw);
            if inside {
                ld.global.nc.v4.f32((wt[0], wt[1], wt[2], wt[3]), [at]);
            }
            mad.wide.u32(at, i, 16, kring);
            if inside {
                ld.global.v4.f32((h[0], h[1], h[2], z), [at]);
            }
            mov.u32(j, 0);
            label(key_tokens);
            setp.ge.u32(past, j, tokens);
            if past {
                bra(keys_done);
            }
            for n in 0..4 {
                mad.lo.u32(e, by, 4, n as u32);
                mad.lo.u32(e, j, kstride, e);
                mad.wide.u32(at, e, 4, ktaps);
                ld.global.nc.f32(tp[n], [at]);
            }
            mov.f32(x, 0.0);
            mad.lo.u32(e, j, stride, i);
            mad.wide.u32(at, e, 4, kproj);
            if inside {
                ld.global.nc.f32(x, [at]);
            }
            conv(y, x, h, wt, tp, cscale);
            mul.rn.f32(sq, y, y);
            warp_sum(sq);
            mad.lo.u32(mine, t, 4, base);
            if inside {
                st.shared.f32([mine], sq);
            }
            bar.sync(0);
            mov.f32(sq, 0.0);
            for n in 0..4 {
                ld.shared.f32(v, [base + 128 * n]);
                add.rn.f32(sq, sq, v);
            }
            // clip / (|k| + 1e-6), at most 1.
            sqrt.rn.f32(f, sq);
            add.rn.f32(f, f, 1e-6);
            div.rn.f32(f, clip, f);
            min.f32(f, f, 1.0);
            max.f32(f, f, 0.0);
            mul.rn.f32(y, y, f);
            let half: f16;
            cvt.rn.f16.f32(half, y);
            // The row of the token's position: the rows go down from token 0's, and past row 0 on from the last.
            setp.gt.u32(past, j, row);
            if past {
                bra(key_wrapped);
            }
            sub.u32(r, row, j);
            mad.lo.u32(e, r, 1024, i);
            mad.wide.u32(at, e, 2, kcache);
            if inside {
                st.global.b16([at], half);
            }
            bra(key_stored);
            label(key_wrapped);
            add.u32(r, row, rows);
            sub.u32(r, r, j);
            mad.lo.u32(e, r, 1024, i);
            mad.wide.u32(at, e, 2, kcache);
            if inside {
                st.global.b16([at], half);
            }
            label(key_stored);
            mov.f32(h[0], h[1]);
            mov.f32(h[1], h[2]);
            mov.f32(h[2], x);
            mul.lo.u32(e, j, slots);
            mul.lo.u32(e, e, 4096);
            mad.lo.u32(e, i, 4, e);
            mad.wide.u32(at, e, 4, khist);
            if inside {
                st.global.v4.f32([at], (h[0], h[1], h[2], z));
            }
            // Each thread's sum of the round is read before the next round's.
            bar.sync(0);
            add.u32(j, j, 1);
            bra(key_tokens);
            label(keys_done);
            mad.wide.u32(at, i, 16, kring);
            if inside {
                st.global.v4.f32([at], (h[0], h[1], h[2], z));
            }
            ret();
        }
        // The V of kv head `by`.
        label(values);
        {
            let (y, x, sq, v, f, z): (f32, f32, f32, f32, f32, f32);
            let (tp, h, wt): ([f32; 4], [f32; 3], [f32; 4]);
            let (j, r): (u32, u32);
            let past: pred;
            mad.lo.u32(i, by, 128, t);
            for n in 0..4 {
                mov.f32(wt[n], 0.0);
            }
            for n in 0..3 {
                mov.f32(h[n], 0.0);
            }
            mov.f32(z, 0.0);
            mad.wide.u32(at, i, 16, vw);
            if inside {
                ld.global.nc.v4.f32((wt[0], wt[1], wt[2], wt[3]), [at]);
            }
            mad.wide.u32(at, i, 16, vring);
            if inside {
                ld.global.v4.f32((h[0], h[1], h[2], z), [at]);
            }
            mov.u32(j, 0);
            label(value_tokens);
            setp.ge.u32(past, j, tokens);
            if past {
                bra(values_done);
            }
            for n in 0..4 {
                mad.lo.u32(e, by, 4, n as u32);
                mad.lo.u32(e, j, vstride, e);
                mad.wide.u32(at, e, 4, vtaps);
                ld.global.nc.f32(tp[n], [at]);
            }
            mov.f32(x, 0.0);
            mad.lo.u32(e, j, stride, i);
            mad.wide.u32(at, e, 4, vproj);
            if inside {
                ld.global.nc.f32(x, [at]);
            }
            conv(y, x, h, wt, tp, cscale);
            mul.rn.f32(sq, y, y);
            warp_sum(sq);
            mad.lo.u32(mine, t, 4, base);
            if inside {
                st.shared.f32([mine], sq);
            }
            bar.sync(0);
            mov.f32(sq, 0.0);
            for n in 0..4 {
                ld.shared.f32(v, [base + 128 * n]);
                add.rn.f32(sq, sq, v);
            }
            // 1 / sqrt(mean(v²) + eps).
            mul.rn.f32(f, sq, 0.007_812_5);
            add.rn.f32(f, f, eps);
            sqrt.rn.f32(f, f);
            rcp.rn.f32(f, f);
            mul.rn.f32(y, y, f);
            let half: f16;
            cvt.rn.f16.f32(half, y);
            // The row of the token's position: the rows go down from token 0's, and past row 0 on from the last.
            setp.gt.u32(past, j, row);
            if past {
                bra(value_wrapped);
            }
            sub.u32(r, row, j);
            mad.lo.u32(e, r, 1024, i);
            mad.wide.u32(at, e, 2, vcache);
            if inside {
                st.global.b16([at], half);
            }
            bra(value_stored);
            label(value_wrapped);
            add.u32(r, row, rows);
            sub.u32(r, r, j);
            mad.lo.u32(e, r, 1024, i);
            mad.wide.u32(at, e, 2, vcache);
            if inside {
                st.global.b16([at], half);
            }
            label(value_stored);
            mov.f32(h[0], h[1]);
            mov.f32(h[1], h[2]);
            mov.f32(h[2], x);
            mul.lo.u32(e, j, slots);
            mul.lo.u32(e, e, 4096);
            mad.lo.u32(e, i, 4, e);
            mad.wide.u32(at, e, 4, vhist);
            if inside {
                st.global.v4.f32([at], (h[0], h[1], h[2], z));
            }
            bar.sync(0);
            add.u32(j, j, 1);
            bra(value_tokens);
            label(values_done);
            mad.wide.u32(at, i, 16, vring);
            if inside {
                st.global.v4.f32([at], (h[0], h[1], h[2], z));
            }
        }
    }

    /// The 3 inputs of a ring, `[n][4]`, oldest first, into rows 0 to 2 of `a`, of `stride` floats each, which
    /// [`kv_batch`] reads before its tokens' rows. A thread a channel, the row along y.
    pub extern "ptx-kernel" fn unring(ring: *const f32, a: *mut f32, n: u32, stride: u32) {
        let (block, size, t, i, j, e): (u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        mov.u32(block, ctaid.y);
        mov.u32(size, ntid.y);
        mov.u32(t, tid.y);
        mad.lo.u32(j, block, size, t);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        setp.ge.u32(past, i, stride);
        if past {
            ret();
        }
        setp.ge.u32(past, j, 3);
        if past {
            ret();
        }
        let v: f32;
        mad.lo.u32(e, i, 4, j);
        mad.wide.u32(at, e, 4, ring);
        ld.global.nc.f32(v, [at]);
        mad.lo.u32(e, j, stride, i);
        mad.wide.u32(at, e, 4, a);
        st.global.f32([at], v);
    }

    /// The ring of a batch's short convolution after its `tokens`, `[n][4]`: its last 3 inputs, of `a`
    /// `[tokens][stride]`, those before the batch's of `ring` itself, oldest first. A thread a channel.
    pub extern "ptx-kernel" fn ring(a: *const f32, ring: *mut f32, n: u32, stride: u32, tokens: u32) {
        let (block, size, t, i, e): (u32, u32, u32, u32, u32);
        let (past, first, second): (pred, pred, pred);
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        setp.ge.u32(past, i, stride);
        if past {
            ret();
        }
        // The ring before the batch, and the address of row `tokens` of `a`, from which its last inputs are rows back.
        let (h, r): ([f32; 3], [f32; 4]);
        let (row, back, from): (u64, u64, u64);
        mad.wide.u32(at, i, 16, ring);
        ld.global.v4.f32((r[0], r[1], r[2], r[3]), [at]);
        mad.lo.u32(e, tokens, stride, i);
        mad.wide.u32(row, e, 4, a);
        // Input `tokens - 3 + j` of the batch, or entry `tokens + j` of the ring before it.
        for j in 0..3 {
            add.u32(e, tokens, j as u32);
            setp.ge.u32(past, e, 3);
            if past {
                bra(input);
            }
            setp.eq.u32(first, e, 0);
            setp.eq.u32(second, e, 1);
            selp.f32(h[j], r[1], r[2], second);
            selp.f32(h[j], r[0], h[j], first);
            bra(read);
            label(input);
            mul.wide.u32(back, stride, (12 - 4 * j) as u32);
            sub.u64(from, row, back);
            ld.global.nc.f32(h[j], [from]);
            label(read);
        }
        mad.wide.u32(at, i, 16, ring);
        st.global.v4.f32([at], (h[0], h[1], h[2], 0.0));
    }

    /// The short convolutions of a batch of `tokens`: of each channel `i < n` of token `t`, `(w0 h0 + w1 h1 + w2 h2 +
    /// w3 a + a) scale`, its input `a` row `t` of `a` `[tokens][stride]` and `h` the 3 inputs before it, those before
    /// the batch's of its `ring` `[n][4]`, oldest first; added to `x` `[tokens][n]` where `add` is 1 and written over
    /// it where it is 0. Of `KEEP = 1`, the ring after each token too, into the token's row of `hist`
    /// `[tokens][quads][4]`, as `ring` gives the last's; of `KEEP = 0`, `hist` is not reached. A thread a channel of a
    /// token, the token along y.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn conv_batch<const KEEP: usize>(
        a: *const f32,
        ring: *const f32,
        w: *const f32,
        x: *mut f32,
        hist: *mut f32,
        n: u32,
        stride: u32,
        tokens: u32,
        quads: u32,
        scale: f32,
        add: u32,
    ) {
        let (block, size, t, i, tok, e): (u32, u32, u32, u32, u32, u32);
        let (past, first, second): (pred, pred, pred);
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        mov.u32(block, ctaid.y);
        mov.u32(size, ntid.y);
        mov.u32(t, tid.y);
        mad.lo.u32(tok, block, size, t);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        setp.ge.u32(past, i, stride);
        if past {
            ret();
        }
        setp.ge.u32(past, tok, tokens);
        if past {
            ret();
        }
        let (y, v, old): (f32, f32, f32);
        let (h, r, wt, taps): ([f32; 3], [f32; 4], [f32; 4], [f32; 4]);
        let (row, back, from): (u64, u64, u64);
        // The ring before the batch, and the token's input, from which those before it are rows back.
        mad.wide.u32(at, i, 16, ring);
        ld.global.nc.v4.f32((r[0], r[1], r[2], r[3]), [at]);
        mad.lo.u32(e, tok, stride, i);
        mad.wide.u32(row, e, 4, a);
        ld.global.nc.f32(v, [row]);
        // Input `tok - 3 + j` of the batch, or entry `tok + j` of the ring before it.
        for j in 0..3 {
            add.u32(e, tok, j as u32);
            setp.ge.u32(past, e, 3);
            if past {
                bra(input);
            }
            setp.eq.u32(first, e, 0);
            setp.eq.u32(second, e, 1);
            selp.f32(h[j], r[1], r[2], second);
            selp.f32(h[j], r[0], h[j], first);
            bra(read);
            label(input);
            mul.wide.u32(back, stride, (12 - 4 * j) as u32);
            sub.u64(from, row, back);
            ld.global.nc.f32(h[j], [from]);
            label(read);
        }
        for j in 0..4 {
            mov.f32(taps[j], 0.0);
        }
        mad.wide.u32(at, i, 16, w);
        ld.global.nc.v4.f32((wt[0], wt[1], wt[2], wt[3]), [at]);
        conv(y, v, h, wt, taps, scale);
        mad.lo.u32(e, tok, n, i);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(old, [at]);
        let keep: pred;
        setp.ne.u32(keep, add, 0);
        if keep {
            add.rn.f32(y, y, old);
        }
        st.global.f32([at], y);
        if KEEP == 1 {
            setp.ge.u32(past, i, quads);
            if past {
                ret();
            }
            mad.lo.u32(e, tok, quads, i);
            mad.wide.u32(at, e, 16, hist);
            st.global.v4.f32([at], (h[1], h[2], v, 0.0));
        }
    }

    /// The K or V of `count` tokens of a batch, of kv head `ctaid.x` of 8, as [`prep`] has a token's: the token
    /// whose row of `cache` is `low + ctaid.y` is the batch's `first + count - 1 - ctaid.y`, the rows going down as the
    /// tokens go on. Token `t`'s input is row `t + 3` of `proj`, rows of `stride` floats, and the 3 before it rows `t`
    /// to `t + 2`; its taps are at `t * tstride` of `taps`. A block of 128, a thread a channel of the head.
    pub extern "ptx-kernel" fn kv_batch(
        proj: *const f32,
        taps: *const f32,
        w: *const f32,
        cache: *mut u16,
        stride: u32,
        tstride: u32,
        low: u32,
        first: u32,
        count: u32,
        scale: f32,
        clip: f32,
        eps: f32,
        values: u32,
    ) {
        let sums: shared<[f32; 128]>;
        let (t, g, i, e, r, tok, base, mine, end): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, held): (pred, pred);
        let at: u64;
        mov.u32(t, tid.x);
        mov.u32(g, ctaid.x);
        mov.u32(r, ctaid.y);
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, r, count);
        if past {
            ret();
        }
        add.u32(tok, first, count);
        sub.u32(tok, tok, 1);
        sub.u32(tok, tok, r);
        mad.lo.u32(i, g, 128, t);
        let (y, x, sq, v, kf, vf): (f32, f32, f32, f32, f32, f32);
        // The tokens' taps end before `(first + count) tstride + 32`, and their rows before `first + count + 3`.
        let tp: [f32; 4];
        add.u32(end, first, count);
        mad.lo.u32(end, end, tstride, 32);
        for j in 0..4 {
            mov.f32(tp[j], 0.0);
            mad.lo.u32(e, g, 4, j as u32);
            mad.lo.u32(e, tok, tstride, e);
            setp.lt.u32(held, e, end);
            mad.wide.u32(at, e, 4, taps);
            if held {
                ld.global.nc.f32(tp[j], [at]);
            }
        }
        add.u32(end, first, count);
        add.u32(end, end, 3);
        mul.lo.u32(end, end, stride);
        // The threads past the head's 128 channels have none: 0.
        let inside: pred;
        let (h, wt): ([f32; 3], [f32; 4]);
        setp.lt.u32(inside, t, 128);
        mov.f32(x, 0.0);
        for j in 0..4 {
            mov.f32(wt[j], 0.0);
        }
        for j in 0..3 {
            mov.f32(h[j], 0.0);
        }
        add.u32(e, tok, 3);
        mad.lo.u32(e, e, stride, i);
        setp.lt.u32(held, e, end);
        mad.wide.u32(at, e, 4, proj);
        if held {
            ld.global.nc.f32(x, [at]);
        }
        for j in 0..3 {
            add.u32(e, tok, j as u32);
            mad.lo.u32(e, e, stride, i);
            setp.lt.u32(held, e, end);
            mad.wide.u32(at, e, 4, proj);
            if held {
                ld.global.nc.f32(h[j], [at]);
            }
        }
        setp.ge.u32(past, t, 128);
        if past {
            mov.f32(x, 0.0);
            for j in 0..3 {
                mov.f32(h[j], 0.0);
            }
        }
        mad.wide.u32(at, i, 16, w);
        if inside {
            ld.global.nc.v4.f32((wt[0], wt[1], wt[2], wt[3]), [at]);
        }
        conv(y, x, h, wt, tp, scale);
        mul.rn.f32(sq, y, y);
        warp_sum(sq);
        mov.u32(base, sums);
        mad.lo.u32(mine, t, 4, base);
        setp.ge.u32(past, t, 128);
        if past {
            bra(stored);
        }
        st.shared.f32([mine], sq);
        label(stored);
        bar.sync(0);
        mov.f32(sq, 0.0);
        for k in 0..4 {
            ld.shared.f32(v, [base + 128 * k]);
            add.rn.f32(sq, sq, v);
        }
        // K: clip / (|k| + 1e-6), at most 1; V: 1 / sqrt(mean(v²) + eps).
        sqrt.rn.f32(kf, sq);
        add.rn.f32(kf, kf, 1e-6);
        div.rn.f32(kf, clip, kf);
        min.f32(kf, kf, 1.0);
        max.f32(kf, kf, 0.0);
        mul.rn.f32(vf, sq, 0.007_812_5);
        add.rn.f32(vf, vf, eps);
        sqrt.rn.f32(vf, vf);
        rcp.rn.f32(vf, vf);
        let norm: pred;
        setp.ne.u32(norm, values, 0);
        selp.f32(kf, vf, kf, norm);
        mul.rn.f32(y, y, kf);
        setp.ge.u32(past, t, 128);
        if past {
            ret();
        }
        let half: f16;
        cvt.rn.f16.f32(half, y);
        add.u32(e, low, r);
        mad.lo.u32(e, e, 1024, i);
        mad.wide.u32(at, e, 2, cache);
        st.global.b16([at], half);
    }

    /// Rows of 128 floats of `x` times the same of `s`, each clipped to the norm `thr`, times its token's `post`, into
    /// `y`: the queries of the heads. Token `ctaid.y` of `tokens` has `rows` rows, at `stride` floats from the token
    /// before's in `x`, and after it in `y`. A block of 128 has a row, `ctaid.x`.
    pub extern "ptx-kernel" fn clip_q(
        x: *const f32,
        s: *const f32,
        post: *const f32,
        y: *mut f32,
        rows: u32,
        tokens: u32,
        stride: u32,
        thr: f32,
    ) {
        let sums: shared<[f32; 128]>;
        let (t, r, i, e, tok, base, mine): (u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(t, tid.x);
        mov.u32(r, ctaid.x);
        mov.u32(tok, ctaid.y);
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        setp.ge.u32(past, tok, tokens);
        if past {
            ret();
        }
        mad.lo.u32(i, r, 128, t);
        let (v, sc, sq, f, w, p): (f32, f32, f32, f32, f32, f32);
        let inside: pred;
        setp.lt.u32(inside, t, 128);
        mov.f32(v, 0.0);
        mov.f32(sc, 0.0);
        mad.lo.u32(e, tok, stride, i);
        mad.wide.u32(at, e, 4, x);
        if inside {
            ld.global.nc.f32(v, [at]);
        }
        mad.wide.u32(at, i, 4, s);
        if inside {
            ld.global.nc.f32(sc, [at]);
        }
        mul.rn.f32(v, v, sc);
        mul.rn.f32(sq, v, v);
        warp_sum(sq);
        mov.u32(base, sums);
        mad.lo.u32(mine, t, 4, base);
        setp.ge.u32(past, t, 128);
        if past {
            bra(stored);
        }
        st.shared.f32([mine], sq);
        label(stored);
        bar.sync(0);
        mov.f32(sq, 0.0);
        for k in 0..4 {
            ld.shared.f32(w, [base + 128 * k]);
            add.rn.f32(sq, sq, w);
        }
        sqrt.rn.f32(f, sq);
        add.rn.f32(f, f, 1e-6);
        div.rn.f32(f, thr, f);
        min.f32(f, f, 1.0);
        max.f32(f, f, 0.0);
        mad.wide.u32(at, tok, 4, post);
        ld.global.nc.f32(p, [at]);
        mul.rn.f32(f, f, p);
        mul.rn.f32(v, v, f);
        setp.ge.u32(past, t, 128);
        if past {
            ret();
        }
        mad.lo.u32(e, tok, rows, r);
        mad.lo.u32(e, e, 128, t);
        mad.wide.u32(at, e, 4, y);
        st.global.f32([at], v);
    }

    /// Rows of 16 floats of `x` times the same of `s`, each clipped to the norm `thr`, times its token's `post`, into
    /// `y`: the relative states of the heads, `n` floats a token. Token `ctaid.y` of `tokens` has its floats at
    /// `stride` from the token before's in `x`, and after it in `y`. A thread has a float, and 16 lanes of a warp a
    /// row.
    pub extern "ptx-kernel" fn clip_r(
        x: *const f32,
        s: *const f32,
        post: *const f32,
        y: *mut f32,
        n: u32,
        tokens: u32,
        stride: u32,
        thr: f32,
    ) {
        let (block, size, t, i, e, tok): (u32, u32, u32, u32, u32, u32);
        let at: u64;
        let past: pred;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        mov.u32(tok, ctaid.y);
        setp.ge.u32(past, tok, tokens);
        if past {
            ret();
        }
        let (v, sc, sq, f, w, p): (f32, f32, f32, f32, f32, f32);
        let inside: pred;
        setp.lt.u32(inside, i, n);
        mov.f32(v, 0.0);
        mov.f32(sc, 0.0);
        mad.lo.u32(e, tok, stride, i);
        mad.wide.u32(at, e, 4, x);
        if inside {
            ld.global.nc.f32(v, [at]);
        }
        mad.wide.u32(at, i, 4, s);
        if inside {
            ld.global.nc.f32(sc, [at]);
        }
        mul.rn.f32(v, v, sc);
        mul.rn.f32(sq, v, v);
        for half in [8u32, 4, 2, 1] {
            shfl.sync.bfly.b32(w, sq, half, 31, 0xffffffff);
            add.rn.f32(sq, sq, w);
        }
        sqrt.rn.f32(f, sq);
        add.rn.f32(f, f, 1e-6);
        div.rn.f32(f, thr, f);
        min.f32(f, f, 1.0);
        max.f32(f, f, 0.0);
        mad.wide.u32(at, tok, 4, post);
        ld.global.nc.f32(p, [at]);
        mul.rn.f32(f, f, p);
        mul.rn.f32(v, v, f);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        mad.lo.u32(e, tok, n, i);
        mad.wide.u32(at, e, 4, y);
        st.global.f32([at], v);
    }
}

#[cfg(test)]
mod tests {
    use kernite_cuda::{Cuda, Grid};

    use super::kernels::Kernels;

    /// `set_words` of 8 words, two of them past the memory, by blocks of 32 threads: the 6 inside are what it was
    /// given, and the others are as they were. It runs where a GPU is.
    #[test]
    fn set_words_sets_the_words_inside_the_memory() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let before: Vec<u32> = (0..128).map(|i| 1000 + i).collect();
        let mut x = cuda.upload(&before).unwrap();
        let pairs = [(5u32, 7u32), (127, u32::MAX), (128, 1), (0, 3), (u32::MAX, 2), (64, 0), (6, 9), (100, 11)];
        let p: Vec<u32> = pairs.iter().flat_map(|&(a, t)| [a, t]).collect();
        let grid = Grid::of([4, 1, 1], [32, 1, 1]);
        k.set_words(
            grid, &mut x, 128, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13],
            p[14], p[15],
        )
        .unwrap();
        let mut want = before;
        for &(a, t) in pairs.iter().filter(|&&(a, _)| a < 128) {
            want[a as usize] = t;
        }
        assert_eq!(x.read().unwrap(), want);
    }

    /// The nearest BF16 to `v`, of ties the even.
    fn bf16(v: f32) -> f32 {
        f32::from_bits(v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1)) & 0xffff_0000)
    }

    /// Value `i` of a pattern of values under `a` in magnitude.
    fn value(i: usize, a: f32) -> f32 {
        ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * a
    }

    /// `rows`, BF16 values, as words of two.
    fn words(rows: &[f32]) -> Vec<u32> {
        rows.as_chunks::<2>().0.iter().map(|[l, h]| (l.to_bits() >> 16) | (h.to_bits() & 0xffff_0000)).collect()
    }

    /// `control` of 2 controllers, each of its own input, of 70 tokens of 136 channels, a block's 64 tokens and 6 of
    /// the next, and 2 blocks' 64 channels and 8 of a third, of gates and rows of `fg` whose sums are from -6 to 6:
    /// `cur - tanh(f) cur + tanh(g) msg` of each within 2e-5 of the greater of its terms, of f64's of the BF16 gates
    /// and rows. It runs where a GPU is.
    #[test]
    fn control_makes_each_channel_of_its_gates() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (count, tokens, n) = (2usize, 70usize, 136usize);
        let cur: Vec<f32> = (0..count * tokens * n).map(|i| value(i, 3.0)).collect();
        let msg: Vec<f32> = (0..count * tokens * n).map(|i| value(i + 13, 2.0)).collect();
        let gates: Vec<f32> = (0..count * tokens * 64).map(|i| value(i + 29, 0.75)).collect();
        let rows: Vec<f32> = (0..count * 2 * n * 64).map(|i| bf16(value(i + 31, 0.25))).collect();
        let (cb, mb) = (cuda.upload(&cur).unwrap(), cuda.upload(&msg).unwrap());
        let (gb, fb) = (cuda.upload(&gates).unwrap(), cuda.upload(&words(&rows)).unwrap());
        let mut out = cuda.upload(&vec![f32::NAN; count * tokens * n]).unwrap();
        let grid = Grid::of([n.div_ceil(64), tokens.div_ceil(16), count], [4, 8, 1]);
        let of = [n / 4, tokens, tokens].map(|x| x as u32);
        k.control::<1, 8>(grid, &cb, &mb, &gb, &fb, &mut out, of[0], of[1], of[2]).unwrap();
        let out = out.read().unwrap();
        for (c, t) in (0..count * tokens).map(|t| (t / tokens, t)) {
            let sum = |r: usize| -> f64 {
                let row = &rows[(c * 2 * n + r) * 64..][..64];
                row.iter().zip(&gates[t * 64..]).map(|(&w, &g)| f64::from(w) * f64::from(bf16(g))).sum()
            };
            for i in 0..n {
                let (x, v) = (f64::from(cur[t * n + i]), f64::from(msg[t * n + i]));
                let (f, g) = (sum(i).tanh(), sum(n + i).tanh());
                let want = x - f * x + g * v;
                let got = f64::from(out[t * n + i]);
                let most = x.abs().max(v.abs()).max(1.0);
                assert!((got - want).abs() <= 2e-5 * most, "controller {c}, row {t}, channel {i}: {got} {want}");
            }
        }
    }

    /// `gates` of 2 controllers of one input, of 70 tokens, past a block's, of 64 rows of the 2 halves of 17 runs, no
    /// multiple of 4: each gate within 1e-5 of the greater of the f64 sum of its terms' magnitudes and 1, each term a
    /// BF16 value of the row times its token's value times the inverse, rounded to the nearest BF16. It runs where a
    /// GPU is.
    #[test]
    fn gates_multiply_each_input_normed() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (count, tokens, n) = (2usize, 70usize, 136usize);
        let x: Vec<f32> = (0..tokens * n).map(|i| value(i, 3.0)).collect();
        let x2: Vec<f32> = (0..count * tokens * n).map(|i| value(i + 13, 2.0)).collect();
        let rows: Vec<f32> = (0..count * 64 * 2 * n).map(|i| bf16(value(i + 31, 0.25))).collect();
        let rs: Vec<f32> = (0..tokens).map(|i| 0.5 + value(i + 3, 0.125)).collect();
        let rs2: Vec<f32> = (0..count * tokens).map(|i| 0.75 + value(i + 7, 0.25)).collect();
        let [xb, x2b, rb, r2b] = [&x, &x2, &rs, &rs2].map(|v| cuda.upload(v).unwrap());
        let wb = cuda.upload(&words(&rows)).unwrap();
        let mut y = cuda.upload(&vec![f32::NAN; count * tokens * 64]).unwrap();
        let grid = Grid::of([1, tokens.div_ceil(32), count], [4, 8, 8]);
        k.gates(grid, &wb, &xb, &x2b, &rb, &r2b, &mut y, 16, (n / 8) as u32, tokens as u32, 0).unwrap();
        let y = y.read().unwrap();
        for (c, row) in (0..count * tokens).map(|t| (t / tokens, t)) {
            let t = row % tokens;
            for r in 0..64 {
                let terms = (0..2 * n).map(|j| {
                    let v = match j < n {
                        true => bf16(x[t * n + j] * rs[t]),
                        false => bf16(x2[row * n + j - n] * rs2[row]),
                    };
                    f64::from(rows[(c * 64 + r) * 2 * n + j]) * f64::from(v)
                });
                let (want, most) = terms.fold((0.0, 0.0), |(s, m), v: f64| (s + v, m + v.abs()));
                let got = f64::from(y[row * 64 + r]);
                let near = 1e-5 * f64::max(most, 1.0);
                assert!((got - want).abs() <= near, "controller {c}, token {t}, row {r}: {got} {want}");
            }
        }
    }

    /// `mix` of 1 to 6 states, of 1 and 3 tokens and 1 and 4 queries, of rows of 2304 floats, the most, and of 200 and
    /// 64, whose runs fill no part of 32: each state's row weighed by the softmax of its product with the query over
    /// its rms and the root of the floats, over its rms, and the inverse of the mix's rms, near those of f64; and each
    /// token's the same bits as of it alone. It runs where a GPU is.
    #[test]
    fn mix_weighs_the_states_by_the_query() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let eps = 1e-6f32;
        for (n, tokens, queries, states) in [2304usize, 200, 64]
            .into_iter()
            .flat_map(|n| (1..=6).map(move |s| (n, 1 + s % 2 * 2, 1 + s / 2 % 2 * 3, s)))
        {
            let stack: Vec<f32> = (0..states * tokens * n).map(|i| value(i * 5 + i / 83, 3.0) + 0.25).collect();
            let q: Vec<f32> = (0..queries * n).map(|i| value(i * 11 + i / 71 + 5, 0.75)).collect();
            let qb = cuda.upload(&q).unwrap();
            let run = |stack: &[f32], tokens: usize, inverses: bool| {
                let stack = cuda.upload(stack).unwrap();
                let mut out = cuda.upload(&vec![f32::NAN; queries * tokens * n]).unwrap();
                let mut inv = cuda.upload(&vec![f32::NAN; queries * tokens]).unwrap();
                let grid = Grid::of([1, queries, tokens], [16, 18, 1]);
                let a = [n / 4, tokens, queries].map(|x| x as u32);
                macro_rules! mixed {
                    ($($s:literal)*) => { match (states, inverses) {
                        $(($s, true) => k.mix::<$s, 1>(grid, &stack, &qb, &mut out, &mut inv, a[0], a[1], a[2], eps),
                        ($s, false) => k.mix::<$s, 0>(grid, &stack, &qb, &mut out, &mut inv, a[0], a[1], a[2], eps),)*
                        _ => unreachable!(),
                    } };
                }
                mixed!(1 2 3 4 5 6).unwrap();
                (out.read().unwrap(), inv.read().unwrap())
            };
            let (out, inv) = run(&stack, tokens, true);
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert!(bits(&run(&stack, tokens, false).0) == bits(&out), "{states} states of {n}, without the inverses");
            for (i, (row, &inv)) in out.chunks(n).zip(&inv).enumerate() {
                let (query, token) = (i / tokens, i % tokens);
                let state = |j: usize| &stack[(j * tokens + token) * n..][..n];
                let dot =
                    |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>();
                let rs: Vec<f64> =
                    (0..states).map(|j| (dot(state(j), state(j)) / n as f64 + 1e-6).sqrt().recip()).collect();
                let of_query = &q[query * n..][..n];
                let scores = rs.iter().enumerate().map(|(j, r)| dot(state(j), of_query) * r / (n as f64).sqrt());
                let exps: Vec<f64> = scores.map(f64::exp).collect();
                let sum: f64 = exps.iter().sum();
                for (c, &got) in row.iter().enumerate() {
                    let want: f64 = (0..states).map(|j| exps[j] / sum * rs[j] * f64::from(state(j)[c])).sum();
                    let what = format!("{states} states of {n}, query {query}, token {token}, channel {c}");
                    assert!((f64::from(got) - want).abs() < 2e-5, "{what}: {got} {want}");
                }
                let want = (dot(row, row) / n as f64 + f64::from(eps)).sqrt().recip();
                assert!((f64::from(inv) - want).abs() < 1e-5 * want, "{states} states of {n}, row {i}: {inv} {want}");
            }
            for token in (0..tokens).filter(|_| tokens > 1) {
                let own: Vec<f32> = stack.chunks(n).skip(token).step_by(tokens).flatten().copied().collect();
                let (alone, own_inv) = run(&own, 1, true);
                for query in 0..queries {
                    let row = query * tokens + token;
                    assert!(bits(&alone[query * n..][..n]) == bits(&out[row * n..][..n]), "{states} states, row {row}");
                    assert_eq!(own_inv[query].to_bits(), inv[row].to_bits(), "{states} states, row {row}");
                }
            }
        }
    }

    /// `gates_alone` and `control::<8, 1>` of tokens each alone give what `gates` and `control::<1, 8>` give of their
    /// batch, bit for bit: of 3 controllers, of one input and of one each, of 1, 3 and 8 tokens of a batch of 12, of
    /// rows of 2304 floats, the most, and of 136, whose runs are no multiple of 4. It runs where a GPU is.
    #[test]
    fn tokens_each_alone_have_the_controllers_of_their_batch() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (count, tokens) = (3usize, 12usize);
        let up = |v: &[f32]| cuda.upload(v).unwrap();
        for (n, each) in [(2304usize, true), (2304, false), (136, true)] {
            let curs = if each { count } else { 1 };
            let x: Vec<f32> = (0..curs * tokens * n).map(|i| value(i * 3 + i / 97, 3.0)).collect();
            let msg: Vec<f32> = (0..count * tokens * n).map(|i| value(i * 7 + i / 89 + 13, 2.0)).collect();
            let rs: Vec<f32> = (0..curs * tokens).map(|i| 0.5 + value(i + 3, 0.125)).collect();
            let rs2: Vec<f32> = (0..count * tokens).map(|i| 0.75 + value(i + 7, 0.25)).collect();
            let down: Vec<f32> = (0..count * 64 * 2 * n).map(|i| bf16(value(i + i / 101, 0.03))).collect();
            let fg: Vec<f32> = (0..count * 2 * n * 64).map(|i| bf16(value(i + i / 103, 0.25))).collect();
            let (db, fb) = (cuda.upload(&words(&down)).unwrap(), cuda.upload(&words(&fg)).unwrap());
            // Of tokens `of` of the batch, the controllers' outputs, `[count][tokens][n]`.
            let run = |of: std::ops::Range<usize>, alone: bool| -> Vec<f32> {
                let t = of.len();
                let rows = |v: &[f32], size: usize| -> Vec<f32> {
                    v.chunks(tokens * size).flat_map(|c| &c[of.start * size..of.end * size]).copied().collect()
                };
                let (x, msg, rs, rs2) = (up(&rows(&x, n)), up(&rows(&msg, n)), up(&rows(&rs, 1)), up(&rows(&rs2, 1)));
                let mut y = cuda.upload(&vec![f32::NAN; count * t * 8 * 64]).unwrap();
                let mut out = cuda.upload(&vec![f32::NAN; count * t * n]).unwrap();
                let a = [n / 8, t, if each { t } else { 0 }, n / 4].map(|x| x as u32);
                if alone {
                    let grid = Grid::of([4, 8, count], [4, 8, 2]);
                    k.gates_alone(grid, &db, &x, &msg, &rs, &rs2, &mut y, 16, a[0], a[1], a[2]).unwrap();
                    let grid = Grid::of([(n / 8).div_ceil(4), 1, count], [4, 8, 4]);
                    k.control::<8, 1>(grid, &x, &msg, &y, &fb, &mut out, a[3], a[1], a[2]).unwrap();
                } else {
                    let grid = Grid::of([1, 1, count], [4, 8, 8]);
                    k.gates(grid, &db, &x, &msg, &rs, &rs2, &mut y, 16, a[0], a[1], a[2]).unwrap();
                    let grid = Grid::of([n.div_ceil(64), 1, count], [4, 8, 1]);
                    k.control::<1, 8>(grid, &x, &msg, &y, &fb, &mut out, a[3], a[1], a[2]).unwrap();
                }
                out.read().unwrap()
            };
            let batch = run(0..tokens, false);
            assert!(batch.iter().all(|v| v.is_finite()));
            for of in [0..1, 1..4, 4..12] {
                let (alone, t) = (run(of.clone(), true), of.len());
                for (i, got) in alone.iter().enumerate() {
                    let (c, tt, j) = (i / (t * n), of.start + i / n % t, i % n);
                    let want = batch[(c * tokens + tt) * n + j];
                    assert_eq!(got.to_bits(), want.to_bits(), "of {n}, {c}, token {tt}, channel {j}: {got} {want}");
                }
            }
        }
    }

    /// `prep` of 11 tokens, whose rows of the caches go down past row 0, gives what it gives of each token alone in
    /// turn, each after the one before has its ring: the caches, the rings after each token and after the last, the
    /// queries and the relative states, bit for bit; and its queries and states are `clip_q`'s and `clip_r`'s of the
    /// batch, bit for bit. It runs where a GPU is.
    #[test]
    fn prep_of_tokens_gives_each_tokens_alone() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (tokens, stride, rows, row) = (11usize, 3072usize, 32usize, 5usize);
        let mut seed = 7u64;
        let mut floats = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
                })
                .collect()
        };
        let (kproj, vproj) = (floats(tokens * stride, 4.0), floats(tokens * stride, 4.0));
        let (ktaps, vtaps) = (floats(tokens * 32, 1.0), floats(tokens * 32, 1.0));
        let (kw, vw, kring, vring) = (floats(4096, 1.0), floats(4096, 1.0), floats(4096, 2.0), floats(4096, 2.0));
        let (qx, rx) = (floats(tokens * stride, 4.0), floats(tokens * stride, 4.0));
        let (qs, rs, post) = (floats(3072, 2.0), floats(384, 2.0), floats(tokens, 2.0));
        let up = |x: &Vec<f32>| cuda.upload(x).unwrap();
        let (kp, vp, kt, vt, kwb, vwb) = (up(&kproj), up(&vproj), up(&ktaps), up(&vtaps), up(&kw), up(&vw));
        let (qxb, rxb, qsb, rsb, pb) = (up(&qx), up(&rx), up(&qs), up(&rs), up(&post));
        let (cscale, clip, rclip, eps) = (0.5f32, 3.0f32, 2.0f32, 1e-6f32);
        // Each run: its rings, its rings after each token, caches, queries and states.
        let mut runs = vec![];
        for alone in [false, true] {
            let (mut kr, mut vr) = (up(&kring), up(&vring));
            let (mut kh, mut vh) = (up(&vec![0.0; tokens * 4096]), up(&vec![0.0; tokens * 4096]));
            let (mut kc, mut vc) =
                (cuda.upload(&vec![0u16; rows * 1024]).unwrap(), cuda.upload(&vec![0u16; rows * 1024]).unwrap());
            let mut q = up(&vec![0.0; tokens * 24 * 128]);
            let mut r = up(&vec![0.0; tokens * 24 * 16]);
            let launches: Vec<(usize, usize)> = match alone {
                false => vec![(0, tokens)],
                true => (0..tokens).map(|j| (j, 1)).collect(),
            };
            for (first, count) in launches {
                let g = Grid::of([4, 24, count], [128, 1, 1]);
                fn f(b: &kernite_cuda::Buffer<f32>, at: usize) -> kernite_cuda::Part<&kernite_cuda::Buffer<f32>> {
                    b.part(at..).unwrap()
                }
                let at = ((row + rows - first) % rows) as u32;
                k.prep(
                    g,
                    &f(&kp, first * stride),
                    &f(&kt, first * 32),
                    &kwb,
                    &mut kr,
                    &mut kh.part_mut(first * 4096..).unwrap(),
                    &mut kc,
                    &f(&vp, first * stride),
                    &f(&vt, first * 32),
                    &vwb,
                    &mut vr,
                    &mut vh.part_mut(first * 4096..).unwrap(),
                    &mut vc,
                    &f(&qxb, first * stride),
                    &qsb,
                    &f(&rxb, first * stride),
                    &rsb,
                    &f(&pb, first),
                    &mut q.part_mut(first * 24 * 128..).unwrap(),
                    &mut r.part_mut(first * 24 * 16..).unwrap(),
                    count as u32,
                    stride as u32,
                    32,
                    32,
                    1,
                    at,
                    rows as u32,
                    cscale,
                    clip,
                    rclip,
                    eps,
                )
                .unwrap();
            }
            let bits =
                |b: &kernite_cuda::Buffer<f32>| b.read().unwrap().iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            let halves = |b: &kernite_cuda::Buffer<u16>| b.read().unwrap();
            runs.push(([bits(&kr), bits(&vr), bits(&kh), bits(&vh), bits(&q), bits(&r)], [halves(&kc), halves(&vc)]));
        }
        assert_eq!(runs[0].0, runs[1].0);
        assert_eq!(runs[0].1, runs[1].1);
        let (mut q, mut r) = (up(&vec![0.0; tokens * 24 * 128]), up(&vec![0.0; tokens * 24 * 16]));
        let (n, t) = (tokens as u32, stride as u32);
        k.clip_q(Grid::of([24, tokens, 1], [128, 1, 1]), &qxb, &qsb, &pb, &mut q, 24, n, t, clip).unwrap();
        k.clip_r(Grid::of([3, tokens, 1], [128, 1, 1]), &rxb, &rsb, &pb, &mut r, 384, n, t, rclip).unwrap();
        let bits = |b: &kernite_cuda::Buffer<f32>| b.read().unwrap().iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(runs[0].0[4], bits(&q));
        assert_eq!(runs[0].0[5], bits(&r));
        // Each token has a row of its own: none of the rows is all 0.
        for cache in &runs[0].1 {
            let written = cache.chunks(1024).filter(|r| r.iter().any(|&h| h != 0)).count();
            assert_eq!(written, tokens);
        }
    }
}
