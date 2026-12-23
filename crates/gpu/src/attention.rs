//! The attention of tokens each alone, over K and V rows in f16, with the same sums as
//! [`flash`](crate::prefill::kernels::flash) has of a batch, bit for bit: a query's keys are taken by tiles of 16
//! positions, `16 b` to `16 b + 15`, the newest tile first, each tile's scores of `mma`s of the f16s nearest the
//! query's and its relative state's, and the softmax takes the tiles in turn, as `flash` does. [`scores`] scores all
//! the tiles at once, and [`chain`] takes them in turn, a warp for a kv head's 16 dimensions.
//!
//! The caches hold a position's row before the rows of the positions before it, position `p` at row `cap - 1 - p %
//! cap`, so that a tile's keys are 16 rows in a run, the newest first. One launch takes tokens each alone, which share
//! the keys of the rows they read.

#[kernite_macros::kernels]
pub mod kernels {
    /// The scores of the keys of tile `z = ctaid.x` of `tiles`, positions `16 (b - z)` to `16 (b - z) + 15`, `b =
    /// newest` the tile of the last token's, for the query heads of kv head `ctaid.y`, of `tokens` tokens each alone,
    /// 8 at most, at positions `pos` on, as `flash` has them: the queries are the rows of the `mma`s' first operands,
    /// row `8 j + t` of token t's head `3 ctaid.y + j`, and the keys their columns. A score is the sum of each 16
    /// dimensions in turn from +0 of the f16s nearest the query's and the key's, times `scale`, less the head's sink,
    /// plus the relative bias of its distance below `extent`, the product of the f16s nearest the query's relative
    /// state and the profiles `proj`, `[pad + extent][16]` as `flash` reads them; it is -inf where the key is after
    /// the query, out of its `window`, or written over, a ring of `cap` rows before the last token's. `k` is the cache
    /// `[cap][8][128]`, `q` `[tokens][24][128]`, `r` `[tokens][24][16]`, and a token's sinks are `sinks` floats on of
    /// its `4 qstride` of `qp`. The scores go to `s` `[tiles][8][R][16]`, of tile, kv head, row `3 t + j` of token t's
    /// head `3 ctaid.y + j`, `3 tokens` of the `R` at most, and key, key `i` of position `16 b + 15 - i`.
    ///
    /// A block is a warp, `[4][8]`, lane `c + 4 g`, which copies the tile's K to shared memory, `cp.async`, as `flash`
    /// lays it out, loads its queries, their relative states and sinks, and the profiles of the 24 distances from the
    /// tile's least, then works out the scores and the biases as `flash` does, of token g at distance g past token 0.
    /// It puts the scores in shared memory, which the warp then writes.
    #[instances(3, 24)]
    pub extern "ptx-kernel" fn scores<const R: usize>(
        k: *const u16,
        q: *const f32,
        r: *const f32,
        qp: *const f32,
        proj: *const u32,
        s: *mut f32,
        tokens: u32,
        pos: u32,
        cap: u32,
        window: u32,
        extent: u32,
        pad: u32,
        qstride: u32,
        sinks: u32,
        newest: u32,
        tiles: u32,
        scale: f32,
    ) {
        let kt: shared<[u32; 1024], 16>;
        let park: shared<[f32; 512], 16>;
        let (c, g, z, kvh, e, n, last, b, top, put, mine, total): (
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
        let (past, inside): (pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(z, ctaid.x);
        mov.u32(kvh, ctaid.y);
        setp.ge.u32(past, z, tiles);
        if past {
            ret();
        }
        setp.ge.u32(past, kvh, 8);
        if past {
            ret();
        }
        setp.gt.u32(past, tokens, 8);
        if past {
            ret();
        }
        and.b32(e, cap, 15);
        setp.ne.u32(past, e, 0);
        if past {
            ret();
        }
        setp.lt.u32(past, cap, 16);
        if past {
            ret();
        }
        // The tile `b = newest - z`, `newest` the last token's, and its first row, of position `16 b + 15`.
        add.u32(last, pos, tokens);
        setp.lt.u32(past, last, 1);
        if past {
            ret();
        }
        sub.u32(last, last, 1);
        setp.gt.u32(past, z, newest);
        if past {
            ret();
        }
        sub.u32(b, newest, z);
        shl.b32(e, b, 4);
        add.u32(e, e, 15);
        rem.u32(e, e, cap);
        setp.ge.u32(past, e, cap);
        if past {
            ret();
        }
        sub.u32(top, cap, 1);
        sub.u32(top, top, e);
        // The tile's K: lane `c + 4 g` copies key `g + 8 h`'s dimensions `8 (c + 4 u)` on to row `32 (4 h + u) + 8 c +
        // g` of `kt`, where `ldmatrix` reads them as `flash` does.
        mul.lo.u32(n, cap, 128);
        setp.ge.u32(past, c, 4);
        if past {
            bra(copied);
        }
        setp.ge.u32(past, g, 8);
        if past {
            bra(copied);
        }
        mov.u32(put, kt);
        mad.lo.u32(put, g, 16, put);
        mad.lo.u32(put, c, 128, put);
        for h in 0..2 {
            for u in 0..4 {
                add.u32(e, top, g);
                add.u32(e, e, (8 * h) as u32);
                mad.lo.u32(e, e, 128, c);
                mad.lo.u32(e, kvh, 16, e);
                add.u32(e, e, (4 * u) as u32);
                setp.lt.u32(inside, e, n);
                mad.wide.u32(at, e, 16, k);
                if inside {
                    cp.r#async.ca.shared.global([put + (2048 * h + 512 * u) as u32], [at], 16);
                }
            }
        }
        label(copied);
        cp.r#async.commit_group();
        // The queries, as the first operands of the scores' products, as `flash` has them: of 8 runs of 16 dimensions,
        // rows `8 j + g` of head `j = 2 m + w`, dimensions 2c and 2c + 1, and 8 after; rows of no token, and of head 3,
        // are 0.
        let a: [f16x2; 64];
        mul.lo.u32(total, tokens, 1536);
        for m in 0..2 {
            for st in 0..8 {
                for w in 0..2 {
                    for half in 0..2 {
                        let (lo, hi): (f32, f32);
                        mov.f32(lo, 0.0);
                        mov.f32(hi, 0.0);
                        if 2 * m + w < 3 {
                            mad.lo.u32(e, g, 24, (2 * m + w) as u32);
                            mad.lo.u32(e, kvh, 3, e);
                            mul.lo.u32(e, e, 64);
                            add.u32(e, e, c);
                            add.u32(e, e, (8 * st + 4 * half) as u32);
                            setp.lt.u32(inside, e, total);
                            mad.wide.u32(at, e, 8, q);
                            if inside {
                                ld.global.nc.v2.f32((lo, hi), [at]);
                            }
                        }
                        cvt.rn.f16x2.f32(a[32 * m + 4 * st + 2 * half + w], hi, lo);
                    }
                }
            }
        }
        // The relative states, as the first operands of the biases' products, and the sinks.
        let ra: [f16x2; 8];
        mul.lo.u32(total, tokens, 192);
        for m in 0..2 {
            for w in 0..2 {
                for half in 0..2 {
                    let (lo, hi): (f32, f32);
                    mov.f32(lo, 0.0);
                    mov.f32(hi, 0.0);
                    if 2 * m + w < 3 {
                        mad.lo.u32(e, g, 24, (2 * m + w) as u32);
                        mad.lo.u32(e, kvh, 3, e);
                        mad.lo.u32(e, e, 8, c);
                        add.u32(e, e, (4 * half) as u32);
                        setp.lt.u32(inside, e, total);
                        mad.wide.u32(at, e, 8, r);
                        if inside {
                            ld.global.nc.v2.f32((lo, hi), [at]);
                        }
                    }
                    cvt.rn.f16x2.f32(ra[4 * m + 2 * half + w], hi, lo);
                }
            }
        }
        let sink: [f32; 3];
        mul.lo.u32(total, tokens, qstride);
        shl.b32(total, total, 2);
        for j in 0..3 {
            mov.f32(sink[j], 0.0);
            shl.b32(e, qstride, 2);
            mul.lo.u32(e, e, g);
            add.u32(e, e, sinks);
            mad.lo.u32(e, kvh, 3, e);
            add.u32(e, e, j as u32);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 4, qp);
            if inside {
                ld.global.nc.f32(sink[j], [at]);
            }
        }
        // The profiles of the 24 distances from the tile's least, `pos - 16 b - 15`, rows `pad + pos - 16 b - 15` on:
        // lane `c + 4 g` loads of row `8 n + g` on dimensions 2c and 2c + 1 and 8 after. None where the tile's
        // nearest key is as far from the first token as the profiles go, as `flash` has none there.
        let (far, near): (pred, pred);
        let pw: [u32; 6];
        for i in 0..6 {
            mov.u32(pw[i], 0);
        }
        shl.b32(e, b, 4);
        add.u32(e, e, 15);
        add.u32(e, e, extent);
        setp.ge.u32(far, pos, e);
        if far {
            bra(profiled);
        }
        let row: u32;
        mul.lo.u32(total, pad, 4);
        mad.lo.u32(total, extent, 4, total);
        add.u32(row, pad, pos);
        add.u32(row, row, g);
        shl.b32(e, b, 4);
        add.u32(e, e, 15);
        setp.lt.u32(past, row, e);
        if past {
            bra(profiled);
        }
        sub.u32(row, row, e);
        for nt in 0..3 {
            add.u32(e, row, (8 * nt) as u32);
            mad.lo.u32(e, e, 4, c);
            setp.lt.u32(near, e, total);
            mad.wide.u32(at, e, 8, proj);
            if near {
                ld.global.nc.v2.u32((pw[2 * nt], pw[2 * nt + 1]), [at]);
            }
        }
        label(profiled);
        cp.r#async.wait_all();
        bar.sync(0);
        // The scores of the 16 keys: `sc[8 m + 4 nt + 2 w + p]` of row `8 (2 m + w) + g` and key `8 nt + 2c + p`.
        let sc: [f32; 16];
        for i in 0..16 {
            mov.f32(sc[i], 0.0);
        }
        mov.u32(mine, kt);
        mad.lo.u32(mine, g, 64, mine);
        mad.lo.u32(mine, c, 16, mine);
        for nt in 0..2 {
            for cg in 0..4 {
                let kf: [f16x2; 4];
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .shared
                    .b16((kf[0], kf[1], kf[2], kf[3]), [mine + (512 * (4 * nt + cg)) as u32]);
                for h in 0..2 {
                    let ks = 2 * cg + h;
                    for m in 0..2 {
                        let x = 8 * m + 4 * nt;
                        mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                            (sc[x], sc[x + 1], sc[x + 2], sc[x + 3]),
                            (
                                a[32 * m + 4 * ks],
                                a[32 * m + 4 * ks + 1],
                                a[32 * m + 4 * ks + 2],
                                a[32 * m + 4 * ks + 3],
                            ),
                            (kf[2 * h], kf[2 * h + 1]),
                            (sc[x], sc[x + 1], sc[x + 2], sc[x + 3]),
                        );
                    }
                }
            }
        }
        // The biases: of the rows' distances from the least, `cb[4 n + 2 w + p]` of row `8 (2 m + w) + g` and distance
        // `8 n + 2c + p`. Key `8 nt + 2c + p` of token g is at distance `g + 8 nt + 2c + p` from the least: of lane
        // `((2c + p + g) % 8) / 2 + 4 g`, of n-tile `nt` and one after where `2c + p + g >= 8`, which the lane that has
        // it works out of its own c as `c < (p + g) / 2`, and the second of its pair where `p + g` is odd.
        let bias: [f32; 16];
        for i in 0..16 {
            mov.f32(bias[i], 0.0);
        }
        if far {
            bra(biased);
        }
        let (src, odd, carry): ([u32; 2], [pred; 2], [pred; 2]);
        for p in 0..2 {
            let (u, v): (u32, u32);
            add.u32(u, g, p as u32);
            and.b32(v, u, 1);
            setp.ne.u32(odd[p], v, 0);
            shr.u32(v, u, 1);
            setp.lt.u32(carry[p], c, v);
            mad.lo.u32(v, c, 2, u);
            and.b32(v, v, 7);
            shr.u32(v, v, 1);
            mad.lo.u32(src[p], g, 4, v);
        }
        for m in 0..2 {
            let cb: [f32; 12];
            for i in 0..12 {
                mov.f32(cb[i], 0.0);
            }
            for nt in 0..3 {
                let pf: [f16x2; 2];
                mov.b32(pf[0], pw[2 * nt]);
                mov.b32(pf[1], pw[2 * nt + 1]);
                mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                    (cb[4 * nt], cb[4 * nt + 1], cb[4 * nt + 2], cb[4 * nt + 3]),
                    (ra[4 * m], ra[4 * m + 1], ra[4 * m + 2], ra[4 * m + 3]),
                    (pf[0], pf[1]),
                    (cb[4 * nt], cb[4 * nt + 1], cb[4 * nt + 2], cb[4 * nt + 3]),
                );
            }
            for w in 0..2 {
                for p in 0..2 {
                    let cp: [f32; 3];
                    for nn in 0..3 {
                        selp.f32(cp[nn], cb[4 * nn + 2 * w + 1], cb[4 * nn + 2 * w], odd[p]);
                    }
                    for nt in 0..2 {
                        let offer: f32;
                        selp.f32(offer, cp[nt + 1], cp[nt], carry[p]);
                        shfl.sync.idx.b32(bias[8 * m + 4 * nt + 2 * w + p], offer, src[p], 31, 0xffffffff);
                    }
                }
            }
        }
        label(biased);
        // Each score scaled, less the sink, plus the bias, or -inf where the key, at `16 b + 15 - 8 nt - 2c - p`, is
        // not token g's.
        // Of `kp + 2c`, the key's position and the query's, the last token's and the ring's, each `+ 2c`.
        let (kp, qpos, end, twice, held): (u32, u32, u32, u32, u32);
        let keep: pred;
        shl.b32(twice, c, 1);
        add.u32(qpos, pos, g);
        add.u32(qpos, qpos, twice);
        add.u32(held, last, twice);
        for m in 0..2 {
            for w in 0..2 {
                for nt in 0..2 {
                    for p in 0..2 {
                        let x = 8 * m + 4 * nt + 2 * w + p;
                        shl.b32(kp, b, 4);
                        add.u32(kp, kp, (15 - 8 * nt - p) as u32);
                        mul.rn.f32(sc[x], sc[x], scale);
                        sub.rn.f32(sc[x], sc[x], sink[(2 * m + w).min(2)]);
                        add.rn.f32(sc[x], sc[x], bias[x]);
                        setp.le.u32(keep, kp, qpos);
                        add.u32(end, kp, window);
                        setp.gt.and.u32(keep, end, qpos, keep);
                        add.u32(end, kp, cap);
                        setp.gt.and.u32(keep, end, held, keep);
                        setp.lt.and.u32(keep, g, tokens, keep);
                        selp.f32(sc[x], sc[x], f32::NEG_INFINITY, keep);
                    }
                }
            }
        }
        // The rows' scores to shared memory, `[24][16]`, row `3 t + j` of token t's head j, and quad c of rows `g + 8
        // i` below `3 tokens` of them to `s`.
        setp.ge.u32(past, c, 4);
        if past {
            bra(parked);
        }
        setp.ge.u32(past, g, 8);
        if past {
            bra(parked);
        }
        mov.u32(put, park);
        for m in 0..2 {
            for w in 0..2 {
                if 2 * m + w < 3 {
                    for nt in 0..2 {
                        mad.lo.u32(e, g, 3, (2 * m + w) as u32);
                        mad.lo.u32(e, e, 16, (8 * nt) as u32);
                        add.u32(e, e, twice);
                        mad.lo.u32(e, e, 4, put);
                        st.shared.v2.f32([e], (sc[8 * m + 4 * nt + 2 * w], sc[8 * m + 4 * nt + 2 * w + 1]));
                    }
                }
            }
        }
        label(parked);
        bar.sync(0);
        setp.ge.u32(past, c, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        let (q4, step, rows, o): (u32, u32, u32, [f32; 4]);
        mul.lo.u32(total, tiles, (32 * R) as u32);
        mul.lo.u32(rows, tokens, 3);
        mov.u32(step, ntid.y);
        mov.u32(q4, g);
        label(each_row);
        setp.ge.u32(past, q4, rows);
        if past {
            ret();
        }
        setp.ge.u32(past, q4, R as u32);
        if past {
            ret();
        }
        mad.lo.u32(e, z, 8, kvh);
        mad.lo.u32(e, e, R as u32, q4);
        mad.lo.u32(e, e, 4, c);
        setp.ge.u32(past, e, total);
        if past {
            ret();
        }
        mov.u32(put, park);
        mad.lo.u32(n, q4, 64, put);
        mad.lo.u32(n, c, 16, n);
        ld.shared.v4.f32((o[0], o[1], o[2], o[3]), [n]);
        mad.wide.u32(at, e, 16, s);
        st.global.v4.f32([at], (o[0], o[1], o[2], o[3]));
        add.u32(q4, q4, step);
        bra(each_row);
    }

    /// Copies the warp's `T` tiles of a half, tiles `z0 + w T + j` of `tiles`, `cp.async`, to `put` on, as [`chain`]
    /// lays them out: of lane `c + 4 g`, V of key `g + 8 (c % 2)` of each tile, the first row of each `(r0 + 16 z) %
    /// cap` of a cache of `cap` rows, `n` runs of 16 bytes, run `dims + c / 2` of each row; and run c of the 16 scores
    /// of rows `8 nn + g` of each tile, of those below `rows` of the `R` of a tile's of kv head `kvh` in `s`.
    #[allow(clippy::too_many_arguments)]
    fn fill<const RS: usize, const R: usize, const T: usize, const W: usize>(
        v: u64,
        s: u64,
        put: u32,
        z0: u32,
        tiles: u32,
        r0: u32,
        cap: u32,
        n: u32,
        kvh: u32,
        dims: u32,
        rows: u32,
        c: u32,
        g: u32,
        w: u32,
    ) {
        let (z, b, e, top, key, dst, total, own): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        mul.lo.u32(total, tiles, (128 * R) as u32);
        setp.ge.u32(past, c, 4);
        if past {
            bra(filled);
        }
        setp.ge.u32(past, g, 8);
        if past {
            bra(filled);
        }
        setp.ge.u32(past, w, W as u32);
        if past {
            bra(filled);
        }
        mul.lo.u32(own, w, T as u32);
        // Of the lane, its key's row of a tile's and its run.
        and.b32(key, c, 1);
        mad.lo.u32(key, key, 8, g);
        shr.u32(b, c, 1);
        setp.ge.u32(past, b, 2);
        if past {
            bra(filled);
        }
        add.u32(b, b, dims);
        mad.lo.u32(key, key, 128, b);
        mad.lo.u32(dst, w, (512 * T) as u32, put);
        mad.lo.u32(dst, g, 16, dst);
        mad.lo.u32(dst, c, 128, dst);
        for j in 0..T {
            add.u32(z, own, j as u32);
            add.u32(z, z0, z);
            setp.ge.u32(past, z, tiles);
            if past {
                bra(v_done);
            }
            // Once round the ring at most.
            mad.lo.u32(e, z, 16, r0);
            sub.u32(top, e, cap);
            setp.lt.u32(inside, e, cap);
            selp.u32(top, e, top, inside);
            setp.ge.u32(past, top, cap);
            if past {
                bra(v_done);
            }
            mad.lo.u32(b, top, 128, key);
            setp.lt.u32(inside, b, n);
            mad.wide.u32(at, b, 16, v);
            if inside {
                cp.r#async.ca.shared.global([dst + (512 * j) as u32], [at], 16);
            }
        }
        label(v_done);
        setp.ge.u32(past, g, RS.min(8) as u32);
        if past {
            bra(filled);
        }
        mad.lo.u32(dst, w, (64 * RS * T) as u32, put);
        mad.lo.u32(dst, g, 64, dst);
        mad.lo.u32(dst, c, 16, dst);
        for nn in 0..((RS + 7) / 8) {
            add.u32(e, g, (8 * nn) as u32);
            setp.ge.u32(past, e, rows);
            if past {
                bra(row_done);
            }
            for j in 0..T {
                add.u32(z, own, j as u32);
                add.u32(z, z0, z);
                setp.ge.u32(past, z, tiles);
                if past {
                    bra(row_done);
                }
                mad.lo.u32(e, z, 8, kvh);
                mul.lo.u32(e, e, R as u32);
                add.u32(e, e, g);
                add.u32(e, e, (8 * nn) as u32);
                shl.b32(e, e, 4);
                mad.lo.u32(e, c, 4, e);
                add.u32(b, e, 3);
                setp.lt.u32(inside, b, total);
                mad.wide.u32(at, e, 4, s);
                if inside {
                    cp.r#async.ca.shared.global([dst + (512 * W * T + 64 * RS * j + 512 * nn) as u32], [at], 16);
                }
            }
            label(row_done);
        }
        label(filled);
        cp.r#async.commit_group();
    }

    /// The gates of the outputs of the lane, `c + 4 g` of the first warp, as [`chain`] has them, into `x`: of query `8
    /// nn + g` below `rows`, `3 t + j`, those of token t's head `3 kvh + j` and dimensions `16 dm + 8 r + 2 c + d`, at
    /// `4 gates` of a token's `row` floats of the `total` of `qp`; 0 of another.
    #[allow(clippy::too_many_arguments)]
    fn gates_of<const RS: usize>(
        x: [f32; 12],
        qp: u64,
        total: u32,
        row: u32,
        rows: u32,
        gates: u32,
        kvh: u32,
        dm: u32,
        c: u32,
        g: u32,
        w: u32,
    ) {
        let (q, tq, hq, e): (u32, u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        for i in 0..12 {
            mov.f32(x[i], 0.0);
        }
        setp.ge.u32(past, w, 1);
        if past {
            bra(none);
        }
        for nn in 0..((RS + 7) / 8) {
            add.u32(q, g, (8 * nn) as u32);
            setp.ge.u32(past, q, rows);
            if past {
                bra(none);
            }
            div.u32(tq, q, 3);
            rem.u32(hq, q, 3);
            setp.gt.u32(past, tq, 7);
            if past {
                bra(none);
            }
            setp.gt.u32(past, hq, 2);
            if past {
                bra(none);
            }
            for r in 0..2 {
                mad.lo.u32(e, kvh, 3, hq);
                shl.b32(e, e, 7);
                mad.lo.u32(e, gates, 4, e);
                mad.lo.u32(e, tq, row, e);
                mad.lo.u32(e, dm, 16, e);
                mad.lo.u32(e, c, 2, e);
                add.u32(e, e, (8 * r + 1) as u32);
                setp.lt.u32(inside, e, total);
                sub.u32(e, e, 1);
                mad.wide.u32(at, e, 4, qp);
                if inside {
                    ld.global.nc.v2.f32((x[4 * nn + 2 * r], x[4 * nn + 2 * r + 1]), [at]);
                }
            }
        }
        label(none);
    }

    /// What a tile of keys adds to the outputs, `sums`, of two queries' dimensions `2c` and `2c + 1`, as `flash` has
    /// it: the `mma`'s sums, of f16 from +0, of the exps `p` and of V, `v0` and `v1`.
    fn weigh(sums: [f32; 4], p: [f16x2; 4], v0: f16x2, v1: f16x2) {
        let ph: [f16x2; 2];
        mov.b32(ph[0], 0);
        mov.b32(ph[1], 0);
        mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16(
            (ph[0], ph[1]),
            (p[0], p[1], p[2], p[3]),
            (v0, v1),
            (ph[0], ph[1]),
        );
        for w in 0..2 {
            let half: [f16; 2];
            mov.b32((half[0], half[1]), ph[w]);
            for d in 0..2 {
                cvt.f32.f16(sums[2 * w + d], half[d]);
            }
        }
    }

    /// The attention of `tokens` tokens each alone, 8 at most, at positions `pos` on, of the query heads of kv head
    /// `ctaid.x` and their dimensions `16 ctaid.y` to 15 past, of the scores `s` of `tiles` tiles, from `newest` down,
    /// that [`scores`] of `R` writes, and V of the cache `v` `[cap][8][128]`, as `flash` has it, bit for bit: of each
    /// tile in turn, the newest first, each query's most score so far, the lanes' parts of the sum of the exps of the
    /// scores less it, and the output, of `mma`s of the f16s nearest the exps and of V, which give the bits of
    /// `flash`'s of V^T and the exps; then, as `flash` merges the softmax of the positions before its window that the
    /// nodes hold, that of token 0's in `held`, `[nodes][rows_each][8][390]`, a node's blocks, `blocks` of them and one
    /// more of the first `more` nodes, as `ik_cpu::far::partials` gives them, merged a node after another, as `far`
    /// merges a batch's; and the term of score 0; times the sigmoid of the gate, at `4 gates` of a token's `4 qstride`
    /// floats of `qp`, into `out` as `flash` lays it out.
    ///
    /// A block is `[4][8][W]`, `W` warps, which take `W T` tiles at a time, a half of a shared memory of two, of which
    /// one is on its way, `cp.async`, as [`fill`] lays them out: V's 16 keys of a tile's 16 dimensions, and the scores
    /// of its `RS` rows, `3 tokens` at most, row `3 t + j` token t's head `3 ctaid.x + j`. What a tile gives apart from
    /// those before it the warps do side by side, `T` tiles each: its most score; then, of the most of the warps
    /// before, its exps, the factor of what a query had before it, and its `mma`s, lane `c + 4 g` of queries `8 nn +
    /// g`, keys `2c`, `2c + 1` and 8 after, and dimensions `8 r + 2 c + d`. The first warp then adds them up, a tile
    /// after another. Of a warp a block of 8 dimensions, which did all of it, a token's 65 tiles took 12.3 us, for 5.8,
    /// and its 2048 of 32768 positions 370, for 151.
    #[instances((3, 3, 3, 11), (8, 24, 2, 11), (16, 24, 1, 11), (24, 24, 1, 8))]
    pub extern "ptx-kernel" fn chain<const RS: usize, const R: usize, const T: usize, const W: usize>(
        v: *const u16,
        s: *const f32,
        held: *const f32,
        qp: *const f32,
        out: *mut f32,
        tokens: u32,
        pos: u32,
        cap: u32,
        newest: u32,
        tiles: u32,
        nodes: u32,
        rows_each: u32,
        blocks: u32,
        more: u32,
        qstride: u32,
        gates: u32,
    ) {
        // The halves; the most score of each row in each warp's tiles; and what the warps give the first, of each tile
        // and row its factor, and its sums, 16 floats, in the place of V where they are no more.
        let buf0: shared<[u32; (128 + 16 * RS) * W * T], 16>;
        let buf1: shared<[u32; (128 + 16 * RS) * W * T], 16>;
        let tops: shared<[f32; RS * ((W + 3) / 4 * 4)], 16>;
        let factors: shared<[f32; RS * W * T], 16>;
        let summed: shared<[f32; 4 + RS / 16 * 16 * RS * W * T], 16>;
        let (c, g, w, kvh, dm, e, n, rows, r0, z0, ahead, get, lane): (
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
        let (past, inside): (pred, pred);
        let at: u64;
        let (vp, sp): (u64, u64);
        mov.u64(vp, v);
        mov.u64(sp, s);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(w, tid.z);
        mov.u32(kvh, ctaid.x);
        mov.u32(dm, ctaid.y);
        setp.ge.u32(past, kvh, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, dm, 8);
        if past {
            ret();
        }
        setp.gt.u32(past, tokens, 8);
        if past {
            ret();
        }
        and.b32(e, cap, 15);
        setp.ne.u32(past, e, 0);
        if past {
            ret();
        }
        setp.lt.u32(past, cap, 16);
        if past {
            ret();
        }
        mul.lo.u32(rows, tokens, 3);
        // The first row of the newest tile, of position `16 newest + 15`.
        mad.lo.u32(e, newest, 16, 15);
        rem.u32(e, e, cap);
        setp.ge.u32(past, e, cap);
        if past {
            ret();
        }
        sub.u32(r0, cap, 1);
        sub.u32(r0, r0, e);
        // The first run of 16 bytes of the block's dimensions of each row of V, `dims`; and in shared memory, past the
        // start of a half, V of lane `c + 4 g`'s key, `at_v`, and its own scores, `at_s`; and what it gives of its
        // first tile and row: its sums, `at_g`, past the start of the half or, of more than 8 rows, in `summed`, its
        // factor, `at_f`, and its most score, `at_t`.
        let (dims, at_v, at_s, at_g, at_f, at_t): (u32, u32, u32, u32, u32, u32);
        mad.lo.u32(lane, g, 4, c);
        mul.lo.u32(dims, kvh, 16);
        mad.lo.u32(dims, dm, 2, dims);
        mul.lo.u32(n, cap, 128);
        mul.lo.u32(at_v, w, (512 * T) as u32);
        mad.lo.u32(at_v, lane, 16, at_v);
        mul.lo.u32(at_s, w, (64 * RS * T) as u32);
        mad.lo.u32(at_s, g, 64, at_s);
        mad.lo.u32(at_s, c, 8, at_s);
        add.u32(at_s, at_s, (512 * W * T) as u32);
        mov.u32(at_g, 0);
        if RS > 8 {
            mov.u32(at_g, summed);
        }
        mad.lo.u32(at_g, w, (64 * T * RS.max(8)) as u32, at_g);
        mad.lo.u32(at_g, g, 64, at_g);
        mad.lo.u32(at_g, c, 8, at_g);
        mov.u32(at_f, factors);
        mad.lo.u32(at_f, w, (4 * RS * T) as u32, at_f);
        mad.lo.u32(at_f, g, 4, at_f);
        mov.u32(at_t, tops);
        mad.lo.u32(at_t, g, (4 * ((W + 3) / 4 * 4)) as u32, at_t);
        // Whether the lane has rows `8 nn + g` of the `RS`, 3 or a multiple of 8.
        let has: pred;
        setp.lt.u32(has, g, RS.min(8) as u32);
        // Each query's most score, `-1e30` before any, and the lane's part of its sum; and the output, `o[4 nn + 2 r +
        // d]` of query `8 nn + g` and dimension `8 r + 2 c + d` of the block's 16.
        let (m, l): ([f32; 3], [f32; 3]);
        let o: [f32; 12];
        for nn in 0..3 {
            mov.f32(m[nn], -1.0e30);
            mov.f32(l[nn], 0.0);
        }
        for x in 0..12 {
            mov.f32(o[x], 0.0);
        }
        // The gates of the lane's outputs, which come while it works.
        let (gated, total, row): ([f32; 12], u32, u32);
        shl.b32(row, qstride, 2);
        mul.lo.u32(total, tokens, row);
        gates_of::<RS>(gated, qp, total, row, rows, gates, kvh, dm, c, g, w);
        let put: u32;
        mov.u32(z0, 0);
        mov.u32(put, buf0);
        fill::<RS, R, T, W>(vp, sp, put, z0, tiles, r0, cap, n, kvh, dims, rows, c, g, w);
        mov.u32(z0, (W * T) as u32);
        mov.u32(put, buf1);
        fill::<RS, R, T, W>(vp, sp, put, z0, tiles, r0, cap, n, kvh, dims, rows, c, g, w);
        mov.u32(z0, 0);
        label(each_half);
        for half in 0..2 {
            setp.ge.u32(past, z0, tiles);
            if past {
                bra(chained);
            }
            cp.r#async.wait_group(1);
            bar.sync(0);
            if half == 0 {
                mov.u32(get, buf0);
            } else {
                mov.u32(get, buf1);
            }
            // The warp's tiles: their scores and V, and the most score of each row in each of them, and in all. Of a
            // tile past the last, none.
            let (sv, most, before): ([f32; 12 * T], [f32; 3 * T], [f32; 3 * T]);
            let vb: [f16x2; 4 * T];
            let (t, from, all): (f32, [f32; 3], [f32; 3]);
            let (pv, ps, pg, z): (u32, u32, u32, u32);
            let there: [pred; T];
            add.u32(pv, get, at_v);
            add.u32(ps, get, at_s);
            mov.u32(pg, at_g);
            if RS <= 8 {
                add.u32(pg, get, at_g);
            }
            for x in 0..12 * T {
                mov.f32(sv[x], f32::NEG_INFINITY);
            }
            mul.lo.u32(z, w, T as u32);
            for j in 0..T {
                add.u32(e, z, j as u32);
                add.u32(e, z0, e);
                setp.lt.u32(there[j], e, tiles);
                for nn in 0..((RS + 7) / 8) {
                    let (x, off) = (12 * j + 4 * nn, 64 * RS * j + 512 * nn);
                    if has {
                        ld.shared.v2.f32((sv[x], sv[x + 1]), [ps + off as u32]);
                        ld.shared.v2.f32((sv[x + 2], sv[x + 3]), [ps + (off + 32) as u32]);
                    }
                    for k in 0..4 {
                        selp.f32(sv[x + k], sv[x + k], f32::NEG_INFINITY, there[j]);
                    }
                }
                for r in 0..2 {
                    let (x, off) = (4 * j + 2 * r, 512 * j + 256 * r);
                    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16((vb[x], vb[x + 1]), [pv + off as u32]);
                }
            }
            for j in 0..T {
                for nn in 0..((RS + 7) / 8) {
                    let (x, y) = (12 * j + 4 * nn, 3 * j + nn);
                    max.f32(most[y], sv[x], sv[x + 1]);
                    max.f32(most[y], most[y], sv[x + 2]);
                    max.f32(most[y], most[y], sv[x + 3]);
                }
            }
            for hf in [1u32, 2] {
                for j in 0..T {
                    for nn in 0..((RS + 7) / 8) {
                        shfl.sync.bfly.b32(t, most[3 * j + nn], hf, 31, 0xffffffff);
                        max.f32(most[3 * j + nn], most[3 * j + nn], t);
                    }
                }
            }
            for nn in 0..((RS + 7) / 8) {
                mov.f32(all[nn], most[nn]);
                for j in 1..T {
                    max.f32(all[nn], all[nn], most[3 * j + nn]);
                }
            }
            mad.lo.u32(e, w, 4, at_t);
            setp.ge.u32(past, c, 1);
            if past {
                bra(topped);
            }
            setp.ge.u32(past, g, RS.min(8) as u32);
            if past {
                bra(topped);
            }
            setp.ge.u32(past, w, W as u32);
            if past {
                bra(topped);
            }
            for nn in 0..((RS + 7) / 8) {
                st.shared.f32([e + (32 * nn * ((W + 3) / 4 * 4)) as u32], all[nn]);
            }
            label(topped);
            bar.sync(0);
            // The most of each row before the warp's tiles, and past the half's.
            for nn in 0..((RS + 7) / 8) {
                mov.f32(from[nn], m[nn]);
                for q in 0..(W + 3) / 4 {
                    let of: [f32; 4];
                    for u in 0..4 {
                        mov.f32(of[u], f32::NEG_INFINITY);
                    }
                    if has {
                        ld.shared
                            .v4
                            .f32((of[0], of[1], of[2], of[3]), [at_t + (32 * nn * ((W + 3) / 4 * 4) + 16 * q) as u32]);
                    }
                    for u in 0..4 {
                        if 4 * q + u < W {
                            let earlier: pred;
                            setp.gt.u32(earlier, w, (4 * q + u) as u32);
                            max.f32(m[nn], m[nn], of[u]);
                            if earlier {
                                max.f32(from[nn], from[nn], of[u]);
                            }
                        }
                    }
                }
                for j in 0..T {
                    let y = 3 * j + nn;
                    mov.f32(before[y], from[nn]);
                    max.f32(from[nn], from[nn], most[y]);
                    mov.f32(most[y], from[nn]);
                }
            }
            // The factor of what a query had before the tile, and the tile's exps, in the place of its scores.
            let factor: [f32; 3 * T];
            for j in 0..T {
                for nn in 0..((RS + 7) / 8) {
                    let y = 3 * j + nn;
                    sub.rn.f32(t, before[y], most[y]);
                    mul.rn.f32(t, t, 1.442_695);
                    ex2.approx.f32(factor[y], t);
                }
            }
            for j in 0..T {
                for nn in 0..((RS + 7) / 8) {
                    for k in 0..4 {
                        let x = 12 * j + 4 * nn + k;
                        sub.rn.f32(t, sv[x], most[3 * j + nn]);
                        mul.rn.f32(t, t, 1.442_695);
                        ex2.approx.f32(sv[x], t);
                    }
                }
            }
            // Its sums, of the exps of its queries `g` and `g + 8`, keys 2c, 2c + 1 and 8 after, and of V of those keys
            // and of dimensions `8 r + g`.
            let given: [f32; 12 * T];
            for j in 0..T {
                for rb in 0..((RS + 15) / 16) {
                    let pa: [f16x2; 4];
                    for half in 0..2 {
                        if 2 * rb + half < (RS + 7) / 8 {
                            let x = 12 * j + 4 * (2 * rb + half);
                            cvt.rn.f16x2.f32(pa[half], sv[x + 1], sv[x]);
                            cvt.rn.f16x2.f32(pa[2 + half], sv[x + 3], sv[x + 2]);
                        } else {
                            mov.b32(pa[half], 0);
                            mov.b32(pa[2 + half], 0);
                        }
                    }
                    for r in 0..2 {
                        let two: [f32; 4];
                        weigh(two, pa, vb[4 * j + 2 * r], vb[4 * j + 2 * r + 1]);
                        // Of a tile past the last -0, which adds nothing to any sum, as its factor is 1 and its exps 0.
                        for half in 0..2 {
                            let nn = 2 * rb + half;
                            if nn < (RS + 7) / 8 {
                                for d in 0..2 {
                                    selp.f32(given[12 * j + 4 * nn + 2 * r + d], two[2 * half + d], -0.0, there[j]);
                                }
                            }
                        }
                    }
                }
            }
            // To the first warp, of the rows the lane has: the exps, in the place of the scores, the sums and the
            // factor.
            setp.ge.u32(past, c, 4);
            if past {
                bra(stored);
            }
            setp.ge.u32(past, g, RS.min(8) as u32);
            if past {
                bra(stored);
            }
            setp.ge.u32(past, w, W as u32);
            if past {
                bra(stored);
            }
            for j in 0..T {
                for nn in 0..((RS + 7) / 8) {
                    let (x, off) = (12 * j + 4 * nn, 64 * RS * j + 512 * nn);
                    st.shared.v2.f32([ps + off as u32], (sv[x], sv[x + 1]));
                    st.shared.v2.f32([ps + (off + 32) as u32], (sv[x + 2], sv[x + 3]));
                    for r in 0..2 {
                        let (y, to) = (12 * j + 4 * nn + 2 * r, 64 * RS.max(8) * j + 512 * nn + 32 * r);
                        st.shared.v2.f32([pg + to as u32], (given[y], given[y + 1]));
                    }
                }
            }
            setp.ge.u32(past, c, 1);
            if past {
                bra(stored);
            }
            for j in 0..T {
                for nn in 0..((RS + 7) / 8) {
                    st.shared.f32([at_f + (4 * RS * j + 32 * nn) as u32], factor[3 * j + nn]);
                }
            }
            label(stored);
            bar.sync(0);
            // The first warp adds the half's tiles up, one after another, as `flash` does.
            setp.ge.u32(past, w, 1);
            if past {
                bra(added);
            }
            for i in 0..W * T {
                let (ev, sums, factor): ([f32; 12], [f32; 12], [f32; 3]);
                for nn in 0..((RS + 7) / 8) {
                    let off = 64 * RS * i + 512 * nn;
                    mov.f32(factor[nn], 1.0);
                    for k in 0..4 {
                        mov.f32(ev[4 * nn + k], 0.0);
                    }
                    for d in 0..4 {
                        mov.f32(sums[4 * nn + d], 0.0);
                    }
                    if has {
                        ld.shared.v2.f32((ev[4 * nn], ev[4 * nn + 1]), [ps + off as u32]);
                        ld.shared.v2.f32((ev[4 * nn + 2], ev[4 * nn + 3]), [ps + (off + 32) as u32]);
                        for r in 0..2 {
                            let (y, to) = (4 * nn + 2 * r, 64 * RS.max(8) * i + 512 * nn + 32 * r);
                            ld.shared.v2.f32((sums[y], sums[y + 1]), [pg + to as u32]);
                        }
                        ld.shared.f32(factor[nn], [at_f + (4 * RS * i + 32 * nn) as u32]);
                    }
                }
                for nn in 0..((RS + 7) / 8) {
                    mul.rn.f32(l[nn], l[nn], factor[nn]);
                    for k in 0..4 {
                        add.rn.f32(l[nn], l[nn], ev[4 * nn + k]);
                    }
                    for d in 0..4 {
                        fma.rn.f32(o[4 * nn + d], o[4 * nn + d], factor[nn], sums[4 * nn + d]);
                    }
                }
            }
            label(added);
            // The tiles after the other half's, to the half that the block is done with.
            bar.sync(0);
            add.u32(ahead, z0, (2 * W * T) as u32);
            fill::<RS, R, T, W>(vp, sp, get, ahead, tiles, r0, cap, n, kvh, dims, rows, c, g, w);
            add.u32(z0, z0, (W * T) as u32);
        }
        bra(each_half);
        label(chained);
        cp.r#async.wait_all();
        bar.sync(0);
        // Each query's sum, of its 4 lanes'.
        for nn in 0..((RS + 7) / 8) {
            let t: f32;
            for hf in [1u32, 2] {
                shfl.sync.bfly.b32(t, l[nn], hf, 31, 0xffffffff);
                add.rn.f32(l[nn], l[nn], t);
            }
        }
        // Of each of the lane's queries, `8 nn + g`: the nodes', of token 0, merged in turn; then, as `flash` has it,
        // `(o exp(m - mm) + oh exp(mh - mm)) / (exp(-mm) + l exp(m - mm) + lh exp(mh - mm))`, `mm` the most of `m`,
        // `mh` and 0, times the sigmoid of the gate, `1 / (1 + exp(-x))`, to shared memory, `[3 tokens][16]`.
        let park: u32;
        setp.ge.u32(past, c, 4);
        if past {
            bra(parked);
        }
        setp.ge.u32(past, g, 8);
        if past {
            bra(parked);
        }
        setp.ge.u32(past, w, 1);
        if past {
            bra(parked);
        }
        mov.u32(park, buf0);
        for nn in 0..((RS + 7) / 8) {
            let q: u32;
            let (mh, lh, mm, x, zz, zh, sum, fo, fh): (f32, f32, f32, f32, f32, f32, f32, f32, f32);
            let oh: [f32; 4];
            add.u32(q, g, (8 * nn) as u32);
            mov.f32(mh, -1.0e30);
            mov.f32(lh, 0.0);
            for d in 0..4 {
                mov.f32(oh[d], 0.0);
            }
            if nn == 0 {
                // The nodes' blocks of token 0's head `q`, each node's in turn, merged as `far` merges a batch's: one of
                // l 0 has no keys.
                let (node, f, b, fe, ftotal): (u32, u32, u32, u32, u32);
                let (cm, cl, best, y): (f32, f32, f32, f32);
                let ch: [f32; 4];
                let some: pred;
                mul.lo.u32(ftotal, nodes, rows_each);
                mul.lo.u32(ftotal, ftotal, 3120);
                setp.ge.u32(past, q, 3);
                if past {
                    bra(no_nodes);
                }
                mov.u32(node, 0);
                label(each_node);
                setp.ge.u32(past, node, nodes);
                if past {
                    bra(no_nodes);
                }
                mov.u32(b, 0);
                label(each_block);
                setp.ge.u32(past, b, rows_each);
                if past {
                    bra(node_done);
                }
                // A node has `blocks` of them, and each of the first `more` nodes one more.
                setp.lt.u32(inside, node, more);
                add.u32(f, blocks, 1);
                selp.u32(f, f, blocks, inside);
                setp.ge.u32(past, b, f);
                if past {
                    bra(node_done);
                }
                mad.lo.u32(f, node, rows_each, b);
                mad.lo.u32(fe, f, 8, kvh);
                mul.lo.u32(fe, fe, 390);
                mov.f32(cm, -1.0e30);
                mov.f32(cl, 0.0);
                for d in 0..4 {
                    mov.f32(ch[d], 0.0);
                }
                add.u32(e, fe, q);
                setp.lt.u32(inside, e, ftotal);
                mad.wide.u32(at, e, 4, held);
                if inside {
                    ld.global.nc.f32(cm, [at]);
                }
                add.u32(e, e, 3);
                setp.lt.u32(inside, e, ftotal);
                mad.wide.u32(at, e, 4, held);
                if inside {
                    ld.global.nc.f32(cl, [at]);
                }
                for d in 0..4 {
                    mad.lo.u32(e, q, 128, fe);
                    mad.lo.u32(e, dm, 16, e);
                    mad.lo.u32(e, c, 2, e);
                    add.u32(e, e, (6 + 8 * (d / 2) + d % 2) as u32);
                    setp.lt.u32(inside, e, ftotal);
                    mad.wide.u32(at, e, 4, held);
                    if inside {
                        ld.global.nc.f32(ch[d], [at]);
                    }
                }
                setp.ne.f32(some, cl, 0.0);
                if some {
                    max.f32(best, mh, cm);
                    sub.rn.f32(x, mh, best);
                    mul.rn.f32(x, x, 1.442_695);
                    ex2.approx.f32(x, x);
                    sub.rn.f32(y, cm, best);
                    mul.rn.f32(y, y, 1.442_695);
                    ex2.approx.f32(y, y);
                    mul.rn.f32(lh, lh, x);
                    fma.rn.f32(lh, cl, y, lh);
                    for d in 0..4 {
                        mul.rn.f32(oh[d], oh[d], x);
                        fma.rn.f32(oh[d], ch[d], y, oh[d]);
                    }
                    mov.f32(mh, best);
                }
                add.u32(b, b, 1);
                bra(each_block);
                label(node_done);
                add.u32(node, node, 1);
                bra(each_node);
                label(no_nodes);
            }
            max.f32(mm, m[nn], mh);
            max.f32(mm, mm, 0.0);
            neg.f32(x, mm);
            mul.rn.f32(x, x, 1.442_695);
            ex2.approx.f32(x, x);
            sub.rn.f32(zz, m[nn], mm);
            mul.rn.f32(zz, zz, 1.442_695);
            ex2.approx.f32(zz, zz);
            sub.rn.f32(zh, mh, mm);
            mul.rn.f32(zh, zh, 1.442_695);
            ex2.approx.f32(zh, zh);
            fma.rn.f32(sum, l[nn], zz, x);
            fma.rn.f32(sum, lh, zh, sum);
            div.rn.f32(fo, zz, sum);
            div.rn.f32(fh, zh, sum);
            for d in 0..4 {
                let k = 4 * nn + d;
                mul.rn.f32(o[k], o[k], fo);
                fma.rn.f32(o[k], oh[d], fh, o[k]);
                mul.rn.f32(gated[k], gated[k], -1.442_695);
                ex2.approx.f32(gated[k], gated[k]);
                add.rn.f32(gated[k], gated[k], 1.0);
                div.rn.f32(o[k], o[k], gated[k]);
            }
            mad.lo.u32(e, g, 64, park);
            mad.lo.u32(e, c, 8, e);
            for r in 0..2 {
                st.shared.v2.f32([e + (512 * nn + 32 * r) as u32], (o[4 * nn + 2 * r], o[4 * nn + 2 * r + 1]));
            }
        }
        label(parked);
        bar.sync(0);
        setp.ge.u32(past, c, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, w, 1);
        if past {
            ret();
        }
        // Run c of the 16 dimensions of queries `g + 8 j` below `3 tokens`: of query `3 t + j`, dimensions `16 dm + 4
        // c` on of head `3 kvh + j` of token t, at `1024 (3 t + j) + 128 dm + 16 kvh + 4 c` of `out`.
        let (q4, step, oq): (u32, u32, [f32; 4]);
        mul.lo.u32(total, tokens, 768);
        mov.u32(step, ntid.y);
        mov.u32(q4, g);
        label(each_query);
        setp.ge.u32(past, q4, rows);
        if past {
            ret();
        }
        mad.lo.u32(e, q4, 256, c);
        mad.lo.u32(e, dm, 32, e);
        mad.lo.u32(e, kvh, 4, e);
        setp.ge.u32(past, e, total);
        if past {
            ret();
        }
        mov.u32(park, buf0);
        mad.lo.u32(n, q4, 64, park);
        mad.lo.u32(n, c, 16, n);
        ld.shared.v4.f32((oq[0], oq[1], oq[2], oq[3]), [n]);
        mad.wide.u32(at, e, 16, out);
        st.global.v4.f32([at], (oq[0], oq[1], oq[2], oq[3]));
        add.u32(q4, q4, step);
        bra(each_query);
    }
}

#[cfg(test)]
mod tests {
    use ik_cpu::far::{STATE, partials};
    use kernite_cuda::{Buffer, Cuda, Grid, f16};

    use super::kernels::Kernels;
    use crate::prefill::kernels::Kernels as Prefill;

    /// Rows of `pad` before the profiles, floats of a token's row of `qp`, and where its sinks and gates are.
    const PAD: usize = 96;
    const QSTRIDE: usize = 800;
    const SINKS: usize = 0;
    const GATES: usize = 32;

    /// A batch of `t` tokens at positions `pos` on, over a ring of `cap` rows, a window of `window` positions and
    /// profiles of `extent` distances; and of as many of `nodes` as there are, the positions before the window of each.
    struct Case {
        cap: usize,
        window: usize,
        extent: usize,
        pos: usize,
        t: usize,
        nodes: usize,
    }

    /// `flash`'s output of the batch of `case`, and that of `scores` and `chain` of each of `groups` of its tokens in
    /// turn, 8 at most, each alone: they are the same, bit for bit, and as an f64 softmax's of the f16s the scores and
    /// the weights are taken in.
    fn same(cuda: &Cuda, k: &Kernels, p: &Prefill, case: &Case, groups: &[&[usize]], seed: u64) {
        let Case { cap, window, extent, pos, t, nodes } = *case;
        let mut s = seed;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let half = |x: f32| f16::from_f32(x).to_f32();
        let (keys, values): (Vec<f32>, Vec<f32>) = (0..cap * 1024).map(|_| (half(u()), half(u()))).unzip();
        let bits = |x: &[f32]| x.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
        let q: Vec<f32> = (0..t * 3072).map(|_| u()).collect();
        let r: Vec<f32> = (0..t * 384).map(|_| 2.0 * u()).collect();
        let qp: Vec<f32> = (0..t * 4 * QSTRIDE).map(|_| u()).collect();
        // The profiles of each distance, f16, and as `flash` reads them.
        let pv: Vec<f32> = (0..extent * 16).map(|_| half(u())).collect();
        let mut words = vec![0u32; (PAD + extent) * 8];
        for d in 0..extent {
            for i in 0..8 {
                let pair = |x: f32| u32::from(f16::from_f32(x).to_bits());
                words[(PAD + d) * 8 + 2 * (i % 4) + i / 4] =
                    pair(pv[d * 16 + 2 * i]) | pair(pv[d * 16 + 2 * i + 1]) << 16;
            }
        }
        let up = |x: &[f32]| cuda.upload(x).unwrap();
        let (qg, rg, qpg) = (up(&q), up(&r), up(&qp));
        let (kc, vc) = (cuda.upload(&bits(&keys)).unwrap(), cuda.upload(&bits(&values)).unwrap());
        let proj = cuda.upload(&words).unwrap();
        let scale = 0.3f32;
        // The positions before the windows, at the nodes: the blocks of node p, of 1024 rows, its first one last, and a
        // row after them.
        let blocks = |at: usize| (at + 1).saturating_sub(window).div_ceil(1024);
        let each = if nodes > 0 { blocks(pos + t - 1).div_ceil(nodes) } else { 0 };
        let far: Vec<[Vec<u16>; 2]> = (0..nodes)
            .map(|_| [0, 1].map(|_| (0..(each * 1024 + 1) * 1024).map(|_| f16::from_f32(u()).to_bits()).collect()))
            .collect();
        let of_node = |p: usize, at: usize| (p..blocks(at)).step_by(nodes.max(1)).enumerate();
        let (mut acc, mut ml) = (cuda.alloc::<f32>(t * 3072).unwrap(), cuda.alloc::<f32>(t * 192).unwrap());
        for (node, [fk, fv]) in far.iter().enumerate() {
            let [fk, fv] = [fk, fv].map(|x| cuda.upload(&x[..each * 1024 * 1024]).unwrap());
            for (i, b) in of_node(node, pos + t - 1) {
                let fresh = usize::from(node == 0 && i == 0);
                let a = [t, pos, each - 1 - i, each, b, window, QSTRIDE, SINKS, fresh].map(|x| x as u32);
                p.far(
                    Grid::of([8, t.div_ceil(16), 3], [4, 8, 4]),
                    &qg,
                    &qpg,
                    &fk,
                    &fv,
                    &mut acc,
                    &mut ml,
                    a[0],
                    a[1],
                    a[2],
                    a[3],
                    a[4],
                    a[5],
                    a[6],
                    a[7],
                    a[8],
                    scale,
                )
                .unwrap();
            }
        }
        // The nodes' softmax of a token at `at`, its queries and sinks `q` and `sinks`, as `chain` reads them, and how
        // many blocks there are of it.
        let held = |at: usize, q: &[f32], sinks: &[f32]| {
            let mut held = vec![0.0; (nodes * each * 8 * STATE).max(1)];
            for (p, [fk, fv]) in far.iter().enumerate() {
                let before = (at + 1).saturating_sub(window);
                let of: Vec<_> =
                    of_node(p, at).map(|(i, b)| (each - 1 - i, ((b + 1) * 1024).saturating_sub(before))).collect();
                let out = &mut held[p * each * 8 * STATE..][..of.len() * 8 * STATE];
                partials(kernite_cpu::Grid::new(1, 1), q, sinks, scale, [fk, fv], &of, out).unwrap();
            }
            let n = nodes.max(1);
            (up(&held), [nodes, each, blocks(at) / n, blocks(at) % n].map(|x| x as u32))
        };
        let merged = usize::from(nodes > 0 && blocks(pos + t - 1) > 0);
        let at = [t, pos, cap, window, extent, PAD, QSTRIDE, SINKS, GATES, merged].map(|x| x as u32);
        let mut flashed = cuda.alloc::<f32>(t * 3072).unwrap();
        let g = Grid::of([8, t.div_ceil(32), 1], [4, 16, 3]);
        p.flash(
            g,
            &qg,
            &rg,
            &qpg,
            &kc,
            &vc,
            &proj,
            &acc,
            &ml,
            &mut flashed,
            at[0],
            at[1],
            at[2],
            at[3],
            at[4],
            at[5],
            at[6],
            at[7],
            at[8],
            at[9],
            scale,
        )
        .unwrap();
        let flashed = flashed.read().unwrap();
        for counts in groups {
            assert_eq!(counts.iter().sum::<usize>(), t);
            let mut out = cuda.alloc::<f32>(t * 3072).unwrap();
            let mut first = 0;
            for &count in *counts {
                let at = pos + first;
                let last = at + count - 1;
                let (newest, oldest) =
                    (last / 16, (at + 1).saturating_sub(window).max((last + 1).saturating_sub(cap)) / 16);
                let tiles = newest - oldest + 1;
                let mut sc: Buffer<f32> = cuda.alloc(tiles * 3072).unwrap();
                let one = count == 1;
                let parts = (qg.part(first * 3072..).unwrap(), rg.part(first * 384..).unwrap());
                let qpp = qpg.part(first * 4 * QSTRIDE..).unwrap();
                let a = [count, at, cap, window, extent, PAD, QSTRIDE, SINKS, newest, tiles].map(|x| x as u32);
                let gs = Grid::of([tiles, 8, 1], [4, 8, 1]);
                let (qs, rs) = (&parts.0, &parts.1);
                match one {
                    true => k.scores::<3>(
                        gs, &kc, qs, rs, &qpp, &proj, &mut sc, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                        a[9], scale,
                    ),
                    false => k.scores::<24>(
                        gs, &kc, qs, rs, &qpp, &proj, &mut sc, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                        a[9], scale,
                    ),
                }
                .unwrap();
                let mut o = out.part_mut(first * 3072..).unwrap();
                let of = |warps: usize| Grid::of([8, 8, 1], [4, 8, warps]);
                let a = [count, at, cap, newest, tiles, QSTRIDE, GATES].map(|x| x as u32);
                let sinks = &qp[first * 4 * QSTRIDE + SINKS..][..24];
                let (n, b) = held(at, &q[first * 3072..][..3072], sinks);
                let (n, h) = (&n, &qpp);
                let v = &vc;
                match (one, (3 * count).div_ceil(8)) {
                    (true, _) => k.chain::<3, 3, 3, 11>(
                        of(11),
                        v,
                        &sc,
                        n,
                        h,
                        &mut o,
                        a[0],
                        a[1],
                        a[2],
                        a[3],
                        a[4],
                        b[0],
                        b[1],
                        b[2],
                        b[3],
                        a[5],
                        a[6],
                    ),
                    (_, 1) => k.chain::<8, 24, 2, 11>(
                        of(11),
                        v,
                        &sc,
                        n,
                        h,
                        &mut o,
                        a[0],
                        a[1],
                        a[2],
                        a[3],
                        a[4],
                        b[0],
                        b[1],
                        b[2],
                        b[3],
                        a[5],
                        a[6],
                    ),
                    (_, 2) => k.chain::<16, 24, 1, 11>(
                        of(11),
                        v,
                        &sc,
                        n,
                        h,
                        &mut o,
                        a[0],
                        a[1],
                        a[2],
                        a[3],
                        a[4],
                        b[0],
                        b[1],
                        b[2],
                        b[3],
                        a[5],
                        a[6],
                    ),
                    _ => k.chain::<24, 24, 1, 8>(
                        of(8),
                        v,
                        &sc,
                        n,
                        h,
                        &mut o,
                        a[0],
                        a[1],
                        a[2],
                        a[3],
                        a[4],
                        b[0],
                        b[1],
                        b[2],
                        b[3],
                        a[5],
                        a[6],
                    ),
                }
                .unwrap();
                first += count;
            }
            let out = out.read().unwrap();
            let apart: Vec<usize> = (0..t * 3072).filter(|&i| out[i].to_bits() != flashed[i].to_bits()).collect();
            assert!(
                apart.is_empty(),
                "groups {counts:?}: {} of {} apart, the first at {}: {} for {}",
                apart.len(),
                t * 3072,
                apart[0],
                out[apart[0]],
                flashed[apart[0]]
            );
        }
        // As an f64 softmax's, of the term of score 0 too, times the sigmoid of the gate.
        let row = |x: usize| cap - 1 - x % cap;
        for tt in 0..t {
            let at = pos + tt;
            for h in 0..24 {
                let kvh = h / 3;
                let before = (at + 1).saturating_sub(window);
                let keys_of: Vec<usize> = (if nodes > 0 { 0 } else { before }..=at).collect();
                // The 128 values of position x, of K, 0, or V, 1: the ring's, or a node's.
                let values_of = |x: usize, of: usize| -> Vec<f32> {
                    if x >= before {
                        return [&keys, &values][of][row(x) * 1024 + kvh * 128..][..128].to_vec();
                    }
                    let (b, r) = (x / 1024, 1023 - x % 1024);
                    let slot = each - 1 - b / nodes;
                    let at = ((slot * 8 + kvh) * 1024 + r) * 128;
                    far[b % nodes][of][at..][..128].iter().map(|&h| f16::from_bits(h).to_f32()).collect()
                };
                let score = |x: usize| {
                    let key = values_of(x, 0);
                    let dot: f64 =
                        (0..128).map(|d| f64::from(half(q[(tt * 24 + h) * 128 + d])) * f64::from(key[d])).sum();
                    let d = at - x;
                    let bias: f64 = match d < extent {
                        true => (0..16)
                            .map(|i| f64::from(half(r[(tt * 24 + h) * 16 + i])) * f64::from(pv[d * 16 + i]))
                            .sum(),
                        false => 0.0,
                    };
                    f64::from(scale) * dot - f64::from(qp[tt * 4 * QSTRIDE + SINKS + h]) + bias
                };
                let scores: Vec<f64> = keys_of.iter().map(|&x| score(x)).collect();
                let most = scores.iter().copied().fold(0.0, f64::max);
                let weigh: Vec<Vec<f32>> = keys_of.iter().map(|&x| values_of(x, 1)).collect();
                let sum: f64 = (-most).exp() + scores.iter().map(|s| (s - most).exp()).sum::<f64>();
                for d in 0..128 {
                    let weighed: f64 = weigh.iter().zip(&scores).map(|(v, s)| (s - most).exp() * f64::from(v[d])).sum();
                    let gate = f64::from(qp[tt * 4 * QSTRIDE + 4 * GATES + 128 * h + d]);
                    let want = weighed / sum / (1.0 + (-gate).exp());
                    let got = f64::from(flashed[tt * 3072 + 1024 * (h % 3) + 128 * (d / 16) + 16 * kvh + d % 16]);
                    assert!((got - want).abs() <= 2e-3 * (1.0 + want.abs()), "token {tt} head {h} {d}: {got} {want}");
                }
            }
        }
    }

    /// `scores` and `chain` of tokens each alone give `flash`'s output of their batch, bit for bit: of a ring that
    /// wraps, of a batch from a position not a multiple of 16, of distances past the profiles, of a window of all
    /// positions, of tokens past a block of 32, and of positions before the window that nodes hold. It runs where a GPU
    /// is.
    #[test]
    fn tokens_each_alone_give_flash_of_their_batch() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let (k, p) = (Kernels::load(&cuda).unwrap(), Prefill::load(&cuda).unwrap());
        let ones = [1usize; 45];
        let cases = [
            (
                Case { cap: 256, window: 100, extent: 64, pos: 301, t: 45, nodes: 0 },
                [&ones[..45], &[8, 8, 8, 8, 8, 5], &[3, 5, 8, 2, 6, 7, 1, 8, 5]],
            ),
            (
                Case { cap: 128, window: 64, extent: 1024, pos: 7, t: 20, nodes: 0 },
                [&ones[..20], &[8, 8, 4], &[2, 7, 5, 6]],
            ),
            (
                Case { cap: 1024, window: 1024, extent: 300, pos: 980, t: 24, nodes: 0 },
                [&ones[..24], &[8, 8, 8], &[5, 3, 8, 7, 1]],
            ),
            (
                Case { cap: 256, window: 200, extent: 300, pos: 31, t: 17, nodes: 0 },
                [&ones[..17], &[8, 8, 1], &[4, 4, 4, 5]],
            ),
        ];
        for (i, (case, groups)) in cases.iter().enumerate() {
            same(&cuda, &k, &p, case, groups, 11 + i as u64);
        }
        // Of the first tokens the nodes have 2 blocks, and of the others the first rows of a third.
        let case = Case { cap: 512, window: 256, extent: 256, pos: 2300, t: 20, nodes: 2 };
        same(&cuda, &k, &p, &case, &[&ones[..20]], 23);
    }

    /// The times of `scores` and `chain` of a token and of 8, after 1024 positions of a window and after 32768 of all.
    #[test]
    #[ignore = "a bench, for nsys"]
    fn chain_bench() {
        let cuda = Cuda::new().unwrap();
        let k = Kernels::load(&cuda).unwrap();
        for (cap, window, pos) in [(1280usize, 1024usize, 5000usize), (32800, 32800, 32760)] {
            let up = |n: usize| cuda.upload(&(0..n).map(|i| (i % 97) as f32 / 97.0 - 0.5).collect::<Vec<_>>()).unwrap();
            let halves =
                |n: usize| cuda.upload(&(0..n).map(|i| (0x3000 + i % 2048) as u16).collect::<Vec<_>>()).unwrap();
            let (kc, vc) = (halves(cap * 1024), halves(cap * 1024));
            let (q, r, qp) = (up(8 * 3072), up(8 * 384), up(8 * 4 * QSTRIDE));
            let proj = cuda.upload(&vec![0u32; (PAD + 1024) * 8]).unwrap();
            let none = up(1024);
            let mut out = cuda.alloc::<f32>(8 * 3072).unwrap();
            for count in [1usize, 8] {
                let last = pos + count - 1;
                let (newest, oldest) =
                    (last / 16, (pos + 1).saturating_sub(window).max((last + 1).saturating_sub(cap)) / 16);
                let tiles = newest - oldest + 1;
                let mut sc: Buffer<f32> = cuda.alloc(tiles * 3072).unwrap();
                for _ in 0..50 {
                    let a = [count, pos, cap, window, 1024, PAD, QSTRIDE, SINKS, newest, tiles].map(|x| x as u32);
                    let gs = Grid::of([tiles, 8, 1], [4, 8, 1]);
                    match count {
                        1 => k.scores::<3>(
                            gs, &kc, &q, &r, &qp, &proj, &mut sc, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                            a[9], 0.1,
                        ),
                        _ => k.scores::<24>(
                            gs, &kc, &q, &r, &qp, &proj, &mut sc, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                            a[9], 0.1,
                        ),
                    }
                    .unwrap();
                    let of = |warps: usize| Grid::of([8, 8, 1], [4, 8, warps]);
                    let a = [count, pos, cap, newest, tiles, QSTRIDE, GATES].map(|x| x as u32);
                    let n = &none;
                    match count {
                        1 => k.chain::<3, 3, 3, 11>(
                            of(11),
                            &vc,
                            &sc,
                            n,
                            &qp,
                            &mut out,
                            a[0],
                            a[1],
                            a[2],
                            a[3],
                            a[4],
                            0,
                            0,
                            0,
                            0,
                            a[5],
                            a[6],
                        ),
                        _ => k.chain::<24, 24, 1, 8>(
                            of(8),
                            &vc,
                            &sc,
                            n,
                            &qp,
                            &mut out,
                            a[0],
                            a[1],
                            a[2],
                            a[3],
                            a[4],
                            0,
                            0,
                            0,
                            0,
                            a[5],
                            a[6],
                        ),
                    }
                    .unwrap();
                }
            }
            cuda.sync().unwrap();
        }
    }
}
