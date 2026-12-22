//! A prompt's tokens at once: the attention, on the tensor cores, of f16, which Ampere and `sm_120` both have. The
//! dense products are kernite-dense's `gemm`.

#[kernite_macros::kernels]
pub mod kernels {
    /// Copies the 16 keys of the caches from row `row`, `[cap][8][128]` f16 of `cv16` runs of 16 bytes, of kv head
    /// `kvh`, to a stage of shared memory, `cp.async`: lane `c + 4 g` of warp `j` copies key `g + 8 h`'s dimensions `8
    /// (c + 4 q)` on, of V at `v` for warp 0 to V's row `32 (2 q + h) + 8 c + g` from `vput`, and of K at `k` for warp
    /// 1 to K's row `32 (4 h + q) + 8 c + g` from `kput`. Other warps copy none, and none copies past the cache, nor a
    /// lane of a block of more than [4][8][3].
    fn copy(k: u64, v: u64, row: u32, c: u32, g: u32, j: u32, kvh: u32, cv16: u32, vput: u32, kput: u32) {
        let (e, u, key): (u32, u32, u32);
        let (at, past, inside): (u64, pred, pred);
        setp.ge.u32(past, c, 4);
        if past {
            bra(copied);
        }
        setp.ge.u32(past, g, 8);
        if past {
            bra(copied);
        }
        setp.ge.u32(past, j, 2);
        if past {
            bra(copied);
        }
        setp.ge.u32(past, j, 1);
        if past {
            bra(copy_k);
        }
        for h in 0..2 {
            add.u32(key, row, g);
            add.u32(key, key, (8 * h) as u32);
            mad.lo.u32(e, key, 128, c);
            mad.lo.u32(e, kvh, 16, e);
            for q in 0..4 {
                add.u32(u, e, (4 * q) as u32);
                setp.lt.u32(inside, u, cv16);
                mad.wide.u32(at, u, 16, v);
                if inside {
                    cp.r#async.ca.shared.global([vput + (512 * h + 1024 * q) as u32], [at], 16);
                }
            }
        }
        bra(copied);
        label(copy_k);
        for h in 0..2 {
            add.u32(key, row, g);
            add.u32(key, key, (8 * h) as u32);
            mad.lo.u32(e, key, 128, c);
            mad.lo.u32(e, kvh, 16, e);
            for q in 0..4 {
                add.u32(u, e, (4 * q) as u32);
                setp.lt.u32(inside, u, cv16);
                mad.wide.u32(at, u, 16, k);
                if inside {
                    cp.r#async.ca.shared.global([kput + (2048 * h + 512 * q) as u32], [at], 16);
                }
            }
        }
        label(copied);
    }

    /// The attention of a batch of `tokens` at positions `pos` on, of the query heads `3 ctaid.x + j` of kv head
    /// `ctaid.x`, by the softmax of each key's score as it comes, of tiles of 16 queries by 16 keys. A block is 3
    /// warps, `[4][8][3]`, warp `j = tid.z` of head `3 ctaid.x + j` and lane `c + 4 g` of `c = tid.x` and `g = tid.y`,
    /// whose 16 queries are tokens `16 ctaid.y + i`, `i < 16`, the rows of `mma`'s tiles: the scores are `Q K^T` of
    /// each 16 keys, and the output `V^T P^T`, of 8 tiles of 16 dimensions, so that P is the second's operand as the
    /// first leaves it. Warp 0 copies each 16 keys' V to shared memory and warp 1 their K, 16 bytes at a time,
    /// `cp.async`, to one of three stages while the warps work on the 32 before, of the others, which they take by
    /// `ldmatrix`, V transposed: the three heads read each key from global memory once. A tile's keys are in once
    /// each thread has waited for its copies and the block has met at a barrier, past which each warp is done with the
    /// stage that the keys two tiles on then go to: a barrier a tile.
    ///
    /// `q` `[tokens][24][128]` are the queries, `r` `[tokens][24][16]` their relative states, and `qp` `[tokens][4
    /// qstride]` has the sinks at `sinks` and the gates at `4 gates` of each token's floats. The caches `k` and `v`
    /// `[cap][8][128]` are f16, the row of position `p` `cap - 1 - p % cap`, which hold the batch's keys and those
    /// before. A block reads the keys back from the last of the tile of 16 positions of its last token's, `P` of `16
    /// ctaid.y + 15` past `pos` and as many as take it to a multiple of 16 less 1, to its first token's window or to
    /// position 0, `cap` at most, from P's row to the cache's end and then from its start, 16 a tile: the cache holds
    /// them, `window + 30` or `P + 1`, P below `cap`. Its tiles are of the same positions as `chain`'s of a token
    /// alone, which gives the same output, bit for bit. `window` is a sliding window's, or `cap` for one of all
    /// positions. A key at distance `d` from a query, 0 to `window - 1`, scores `scale q . k - sink`, plus `r .
    /// proj[pad + d]`, `proj` the f16 profiles `[pad + extent][16]` as words, those of dimensions `2i` and `2i + 1` at
    /// `2 (i % 4) + i / 4`, the first `pad` rows 0, `16 nctaid.y + 15` at least, and 0 past them; the others none, as
    /// the keys of the positions after the batch's that a block reads. The products of `r` and the profiles are `mma`s
    /// of the f16s nearest each state's, of the 32 distances of a tile's 16 keys and 16 queries, as near as the
    /// queries' and the keys' f16s leave the scores. A term of score 0 joins each softmax, and where `merged` is 1, the
    /// softmax of the keys before each query's window that `far` keeps in `held` and `stats`, which a launch of 0 does
    /// not read. The output, times the sigmoid of its gate, goes to `out` `[tokens][3072]`, dimension `16 m + i` of
    /// head `3 ctaid.x + j` at `1024 j + 128 m + 16 ctaid.x + i`, as `chain` writes it. Rows past the keys written may
    /// be read, so the caches are zeros before. Of 168 registers at most, 4 blocks an SM, as many as its shared memory
    /// holds: a prefill of 8192 tokens takes 125 ms of flash, where of the BF16 pairs nearest the states and what was
    /// left of them it took 134; of 200 registers, before the stages' addresses were constants, 160, and of 224, 3
    /// blocks an SM, 162.
    #[maxnreg(168)]
    pub extern "ptx-kernel" fn flash(
        q: *const f32,
        r: *const f32,
        qp: *const f32,
        k: *const u16,
        v: *const u16,
        proj: *const u32,
        held: *const f32,
        stats: *const f32,
        out: *mut f32,
        tokens: u32,
        pos: u32,
        cap: u32,
        window: u32,
        extent: u32,
        pad: u32,
        qstride: u32,
        sinks: u32,
        gates: u32,
        merged: u32,
        scale: f32,
    ) {
        let (c, g, h, kvh, y, e, total, tmax): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        // V's 16 keys of a tile, of each of three stages, as 256 rows of 8 dimensions of a key: lane L has rows `L + 32
        // u`, of key `L % 8 + 8 (u % 2)` and dimensions `8 (L / 8 + 4 (u / 2))` on.
        let (vs0, vs1, vs2): (shared<[u32; 1024], 16>, shared<[u32; 1024], 16>, shared<[u32; 1024], 16>);
        // K's 16 keys of a tile, of each of three stages, as 256 rows of 8 dimensions of a key, as `ldmatrix` takes
        // them for the scores' products: lane L has rows `L + 32 (4 nt + cg)`, of key `8 nt + L % 8` and dimensions `8
        // (4 cg + L / 8)` on.
        let (kt0, kt1, kt2): (shared<[u32; 1024], 16>, shared<[u32; 1024], 16>, shared<[u32; 1024], 16>);
        // Of each stage, lane `c + 4 g` reads a row of each from `mine` on past the stage's start, and copies key `g +
        // 8 h`'s dimensions `8 (c + 4 q)` on to a row of each from `put` on past it. The stages are variables of their
        // own, which kernite tells apart where a copy to one is in flight while the warps read another: each address
        // is worked out where it is used, of the stage's own, a constant that the load or the copy takes. Of 12
        // registers that held them, ptxas spilled some, and the warps waited for them at each `ldmatrix`.
        let (mine, put): (u32, u32);
        let j: u32;
        let (kp, vp): (u64, u64);
        mov.u64(kp, k);
        mov.u64(vp, v);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(j, tid.z);
        mul.lo.u32(mine, g, 64);
        mad.lo.u32(mine, c, 16, mine);
        mul.lo.u32(put, g, 16);
        mad.lo.u32(put, c, 128, put);
        // Each stage zero: a copy past the cache leaves a row as it was, zero or a key before, which a key of weight 0
        // then reads.
        let zero: u32;
        mov.u32(zero, 0);
        setp.ge.u32(past, c, 4);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, g, 8);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, j, 2);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, j, 1);
        if past {
            bra(zero_k);
        }
        let (vat, kat): (u32, u32);
        for st in 0..3 {
            if st == 0 {
                mov.u32(vat, vs0);
            }
            if st == 1 {
                mov.u32(vat, vs1);
            }
            if st == 2 {
                mov.u32(vat, vs2);
            }
            add.u32(vat, vat, put);
            for h in 0..2 {
                for q in 0..4 {
                    st.shared.v4.b32([vat + (512 * h + 1024 * q) as u32], (zero, zero, zero, zero));
                }
            }
        }
        bra(zeroed);
        label(zero_k);
        for st in 0..3 {
            if st == 0 {
                mov.u32(kat, kt0);
            }
            if st == 1 {
                mov.u32(kat, kt1);
            }
            if st == 2 {
                mov.u32(kat, kt2);
            }
            add.u32(kat, kat, put);
            for h in 0..2 {
                for q in 0..4 {
                    st.shared.v4.b32([kat + (2048 * h + 512 * q) as u32], (zero, zero, zero, zero));
                }
            }
        }
        label(zeroed);
        bar.sync(0);
        mov.u32(kvh, ctaid.x);
        mov.u32(y, ctaid.y);
        setp.ge.u32(past, kvh, 8);
        if past {
            ret();
        }
        mad.lo.u32(h, kvh, 3, j);
        // The queries of rows g and g + 8, `qt[0]` and `qt[1]`, and how far each is before the block's last token.
        let qt: [u32; 2];
        let off: [f32; 2];
        shl.b32(qt[0], y, 4);
        add.u32(qt[0], qt[0], g);
        add.u32(qt[1], qt[0], 8);
        shl.b32(tmax, y, 4);
        add.u32(tmax, tmax, 15);
        // The keys are of the block's last token's tile of 16 positions on back, `P = pos + lead` the tile's last:
        // `lead` is the block's last token's, `tmax`, and the `delta` to the tile's end, as the decode's are.
        let (lead, delta, newest): (u32, u32, u32);
        add.u32(newest, pos, tmax);
        and.b32(e, newest, 15);
        setp.gt.u32(past, e, 15);
        if past {
            ret();
        }
        sub.u32(delta, 15, e);
        add.u32(lead, tmax, delta);
        setp.gt.u32(past, lead, pad);
        if past {
            ret();
        }
        add.u32(newest, newest, delta);
        // A key's row of `proj` is its distance from P, plus the query's token, plus `pk`.
        let pk: u32;
        sub.u32(pk, pad, lead);
        for w in 0..2 {
            let d: s32;
            sub.s32(d, lead, qt[w]);
            cvt.rn.f32.s32(off[w], d);
        }
        // The queries, as the first operands of the scores' products: of 8 runs of 16 dimensions, rows g and g + 8,
        // dimensions 2c and 2c + 1, and 8 after.
        let a: [f16x2; 32];
        mul.lo.u32(total, tokens, 1536);
        for s in 0..8 {
            for w in 0..2 {
                for half in 0..2 {
                    let (lo, hi): (f32, f32);
                    mov.f32(lo, 0.0);
                    mov.f32(hi, 0.0);
                    mad.lo.u32(e, qt[w], 24, h);
                    mul.lo.u32(e, e, 64);
                    add.u32(e, e, c);
                    add.u32(e, e, (8 * s + 4 * half) as u32);
                    setp.lt.u32(inside, e, total);
                    mad.wide.u32(at, e, 8, q);
                    if inside {
                        ld.global.nc.v2.f32((lo, hi), [at]);
                    }
                    cvt.rn.f16x2.f32(a[4 * s + 2 * half + w], hi, lo);
                }
            }
        }
        // The relative states of the two queries, as the first operands of the biases' products: of rows g and g + 8,
        // dimensions 2c and 2c + 1, and 8 after, each pair as the nearest f16 pair.
        let ra: [f16x2; 4];
        mul.lo.u32(total, tokens, 192);
        for w in 0..2 {
            for half in 0..2 {
                let (lo, hi): (f32, f32);
                mov.f32(lo, 0.0);
                mov.f32(hi, 0.0);
                mad.lo.u32(e, qt[w], 24, h);
                mad.lo.u32(e, e, 8, c);
                add.u32(e, e, (4 * half) as u32);
                setp.lt.u32(inside, e, total);
                mad.wide.u32(at, e, 8, r);
                if inside {
                    ld.global.nc.v2.f32((lo, hi), [at]);
                }
                cvt.rn.f16x2.f32(ra[2 * half + w], hi, lo);
            }
        }
        // Their products with the profiles of a tile's distances leave the bias of row g + 8w and distance `8 nt + 2c
        // + p` at lane `c + 4 g`; key `8 nt + 2c + p` of row g + 8w is at distance `g + 8w + 2c + p + 8 nt`, of lane
        // `src[p] = (u % 8) / 2 + 4 g` of `u = g + 2c + p`. Of that lane's, it is that of n-tile `nt + w`, one after
        // where `carry[p]`, and the second of its pair where `odd[p]`, as the lane works out of its own `c` and `g`.
        let (src, odd, carry): ([u32; 2], [pred; 2], [pred; 2]);
        for p in 0..2 {
            let (u, v): (u32, u32);
            mad.lo.u32(u, c, 2, g);
            add.u32(u, u, p as u32);
            and.b32(v, u, 7);
            shr.u32(v, v, 1);
            mad.lo.u32(src[p], g, 4, v);
            add.u32(u, g, p as u32);
            and.b32(v, u, 1);
            setp.ne.u32(odd[p], v, 0);
            // `2c + (g + p) % 2 < g + p`, as c is less than half g + p.
            shr.u32(v, u, 1);
            setp.lt.u32(carry[p], c, v);
        }
        let sink: [f32; 2];
        mul.lo.u32(total, tokens, qstride);
        shl.b32(total, total, 2);
        for w in 0..2 {
            mov.f32(sink[w], 0.0);
            shl.b32(e, qstride, 2);
            mul.lo.u32(e, e, qt[w]);
            add.u32(e, e, sinks);
            add.u32(e, e, h);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 4, qp);
            if inside {
                ld.global.nc.f32(sink[w], [at]);
            }
        }
        // The softmax of each row: its most score and the lane's part of its sum; and the output's tiles, `o[8 m + 4
        // n + i]` of dimensions `16 m + g` and `+ 8` and queries `2c` and `2c + 1` of rows `8 n` on.
        let (m, l): ([f32; 2], [f32; 2]);
        let o: [f32; 64];
        for w in 0..2 {
            mov.f32(m[w], -1.0e30);
            mov.f32(l[w], 0.0);
        }
        for i in 0..64 {
            mov.f32(o[i], 0.0);
        }
        // P's row, `t - 1 - P` for the least multiple `t` of `cap` past P: key `i` back from P is at row `row0 + i`,
        // less `cap` past the cache's end. The keys go back to the first query's window, `pos + 16 ctaid.y + 1 -
        // window`, or to position 0, `cap` at most: `ft` of them, as a float.
        let (row0, kb, cv16, lap, wide, known): (u32, u32, u32, u32, u32, u32);
        let (ft, fo, fw): (f32, f32, f32);
        mov.u32(lap, cap);
        label(lapping);
        setp.gt.u32(past, lap, newest);
        if past {
            bra(lapped);
        }
        add.u32(lap, lap, cap);
        bra(lapping);
        label(lapped);
        setp.le.u32(past, lap, newest);
        if past {
            ret();
        }
        add.u32(e, newest, cap);
        setp.gt.u32(past, lap, e);
        if past {
            ret();
        }
        sub.u32(row0, lap, newest);
        sub.u32(row0, row0, 1);
        shl.b32(e, y, 4);
        add.u32(e, e, pos);
        cvt.rn.f32.u32(fo, e);
        add.rn.f32(fo, fo, 1.0);
        cvt.rn.f32.u32(fw, window);
        sub.rn.f32(fo, fo, fw);
        max.f32(fo, fo, 0.0);
        cvt.rn.f32.u32(ft, newest);
        sub.rn.f32(ft, ft, fo);
        add.rn.f32(ft, ft, 1.0);
        cvt.rn.f32.u32(fw, cap);
        min.f32(ft, ft, fw);
        mul.lo.u32(cv16, cap, 128);
        // The keys of the first query's window and more, `window + 30` past its `15 + delta` from P, of tiles of none
        // where past those; and of the positions to P's.
        add.u32(wide, window, 30);
        add.u32(known, newest, 1);
        // Two runs of rows: from P's to the cache's end, `ca` of them, keys 0 on; then from its start to P's, keys `ca`
        // on. A run's keys past it are -inf.
        let (ca, fca): (u32, f32);
        sub.u32(ca, cap, row0);
        cvt.rn.f32.u32(fca, ca);
        for run in 0..2 {
            let (rows, first, fend): (u32, u32, f32);
            if run == 0 {
                mov.u32(rows, ca);
                min.f32(fend, ft, fca);
            } else {
                mov.u32(rows, row0);
                mov.f32(fend, ft);
            }
            // Each tile's keys are copied to a stage two tiles ahead of the one the warps work on: stage `st` of the
            // loop's three steps.
            let (fk, frow): (u32, u32);
            mov.u32(kb, 0);
            for ahead in 0..2 {
                if run == 0 {
                    add.u32(frow, row0, (16 * ahead) as u32);
                } else {
                    mov.u32(frow, (16 * ahead) as u32);
                }
                if ahead == 0 {
                    mov.u32(vat, vs0);
                    mov.u32(kat, kt0);
                }
                if ahead == 1 {
                    mov.u32(vat, vs1);
                    mov.u32(kat, kt1);
                }
                add.u32(vat, vat, put);
                add.u32(kat, kat, put);
                copy(kp, vp, frow, c, g, j, kvh, cv16, vat, kat);
                cp.r#async.commit_group();
            }
            label(each_triple);
            for st in 0..3 {
                setp.ge.u32(past, kb, rows);
                if past {
                    bra(leave);
                }
                if run == 0 {
                    mov.u32(first, kb);
                } else {
                    add.u32(first, kb, ca);
                }
                setp.ge.u32(past, first, wide);
                if past {
                    bra(leave);
                }
                setp.ge.u32(past, first, known);
                if past {
                    bra(leave);
                }
                bra(stay);
                // A thread leaves the run with none of its copies in flight: a wait of its own on each way out.
                label(leave);
                cp.r#async.wait_all();
                bra(run_done);
                label(stay);
                // The keys of `kb`, of stage `st`, in, and each warp done with the stage of the tile before, which
                // the keys two tiles on go to.
                cp.r#async.wait_group(1);
                bar.sync(0);
                add.u32(fk, kb, 32);
                if run == 0 {
                    add.u32(frow, fk, row0);
                } else {
                    mov.u32(frow, fk);
                }
                if (st + 2) % 3 == 0 {
                    mov.u32(vat, vs0);
                    mov.u32(kat, kt0);
                }
                if (st + 2) % 3 == 1 {
                    mov.u32(vat, vs1);
                    mov.u32(kat, kt1);
                }
                if (st + 2) % 3 == 2 {
                    mov.u32(vat, vs2);
                    mov.u32(kat, kt2);
                }
                add.u32(vat, vat, put);
                add.u32(kat, kat, put);
                copy(kp, vp, frow, c, g, j, kvh, cv16, vat, kat);
                cp.r#async.commit_group();
                // The biases of distance d, row `ki + qt + pk` of `proj`: none where the tile's nearest key and query,
                // its first key and the warp's first query, are further apart than the profiles go, `first + 16 y -
                // lead >= extent`, as most are of a long prompt's later batches. Their profiles load before the scores'
                // products, which they wait for no longer: of the 32 distances from the tile's least, rows `first + 16
                // y + pk` on, lane `c + 4 g` loads of row `8 nt + g` on dimensions 2c and 2c + 1 and 8 after, `pw[2
                // nt]` and `pw[2 nt + 1]`.
                let (nearest, far): (u32, pred);
                mad.lo.u32(nearest, y, 16, first);
                add.u32(e, extent, lead);
                setp.ge.u32(far, nearest, e);
                let pw: [u32; 8];
                for i in 0..8 {
                    mov.u32(pw[i], 0);
                }
                if far {
                    bra(profiled);
                }
                let (row, near): (u32, pred);
                mul.lo.u32(total, pad, 4);
                mad.lo.u32(total, extent, 4, total);
                add.u32(row, first, g);
                mad.lo.u32(row, y, 16, row);
                add.u32(row, row, pk);
                for nt in 0..4 {
                    add.u32(e, row, (8 * nt) as u32);
                    mad.lo.u32(e, e, 4, c);
                    setp.lt.u32(near, e, total);
                    mad.wide.u32(at, e, 8, proj);
                    if near {
                        ld.global.nc.v2.u32((pw[2 * nt], pw[2 * nt + 1]), [at]);
                    }
                }
                label(profiled);
                // The scores of the 16 keys from `kb`: `s[4 nt + 2 w + p]` of row g + 8w and key `kb + 8 nt + 2c + p`.
                let s: [f32; 8];
                for i in 0..8 {
                    mov.f32(s[i], 0.0);
                }
                // Of keys `8 nt` on, dimensions `32 cg` on: the second operands of the products of dimensions `16 (2 cg
                // + h)` on.
                if st == 0 {
                    mov.u32(vat, vs0);
                    mov.u32(kat, kt0);
                }
                if st == 1 {
                    mov.u32(vat, vs1);
                    mov.u32(kat, kt1);
                }
                if st == 2 {
                    mov.u32(vat, vs2);
                    mov.u32(kat, kt2);
                }
                add.u32(vat, vat, mine);
                add.u32(kat, kat, mine);
                for nt in 0..2 {
                    for cg in 0..4 {
                        let kf: [f16x2; 4];
                        ldmatrix
                            .sync
                            .aligned
                            .m8n8
                            .x4
                            .shared
                            .b16((kf[0], kf[1], kf[2], kf[3]), [kat + (512 * (4 * nt + cg)) as u32]);
                        for h in 0..2 {
                            let ks = 2 * cg + h;
                            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                                (s[4 * nt], s[4 * nt + 1], s[4 * nt + 2], s[4 * nt + 3]),
                                (a[4 * ks], a[4 * ks + 1], a[4 * ks + 2], a[4 * ks + 3]),
                                (kf[2 * h], kf[2 * h + 1]),
                                (s[4 * nt], s[4 * nt + 1], s[4 * nt + 2], s[4 * nt + 3]),
                            );
                        }
                    }
                }
                // The products of the states and the profiles: `cb[4 nt + 2 w + p]` of row g + 8w and distance `8 nt +
                // 2c + p`.
                let biases: [f32; 8];
                for i in 0..8 {
                    mov.f32(biases[i], 0.0);
                }
                if far {
                    bra(biased);
                }
                let cb: [f32; 16];
                for i in 0..16 {
                    mov.f32(cb[i], 0.0);
                }
                for nt in 0..4 {
                    let pf: [f16x2; 2];
                    mov.b32(pf[0], pw[2 * nt]);
                    mov.b32(pf[1], pw[2 * nt + 1]);
                    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                        (cb[4 * nt], cb[4 * nt + 1], cb[4 * nt + 2], cb[4 * nt + 3]),
                        (ra[0], ra[1], ra[2], ra[3]),
                        (pf[0], pf[1]),
                        (cb[4 * nt], cb[4 * nt + 1], cb[4 * nt + 2], cb[4 * nt + 3]),
                    );
                }
                // Each bias from the lane that has it: of each n-tile, the half of its pair that the lane's `odd`
                // says, then the n-tile that its `carry` says.
                for w in 0..2 {
                    for p in 0..2 {
                        let cp: [f32; 4];
                        for n in 0..4 {
                            selp.f32(cp[n], cb[4 * n + 2 * w + 1], cb[4 * n + 2 * w], odd[p]);
                        }
                        for nt in 0..2 {
                            let offer: f32;
                            selp.f32(offer, cp[nt + w + 1], cp[nt + w], carry[p]);
                            shfl.sync.idx.b32(biases[4 * nt + 2 * w + p], offer, src[p], 31, 0xffffffff);
                        }
                    }
                }
                label(biased);
                // Each score scaled, less the sink, plus the bias, or -inf where the key is past the run, after the
                // query, or out of its window.
                for nt in 0..2 {
                    for p in 0..2 {
                        let (ki, kd, d): (u32, f32, f32);
                        add.u32(ki, first, (8 * nt + p) as u32);
                        mad.lo.u32(ki, c, 2, ki);
                        cvt.rn.f32.u32(kd, ki);
                        for w in 0..2 {
                            let x = 4 * nt + 2 * w + p;
                            let keep: pred;
                            let di: s32;
                            mul.rn.f32(s[x], s[x], scale);
                            sub.rn.f32(s[x], s[x], sink[w]);
                            sub.rn.f32(d, kd, off[w]);
                            cvt.rzi.s32.f32(di, d);
                            add.rn.f32(s[x], s[x], biases[x]);
                            setp.lt.f32(keep, kd, fend);
                            setp.ge.and.s32(keep, di, 0, keep);
                            setp.lt.and.s32(keep, di, window, keep);
                            selp.f32(s[x], s[x], f32::NEG_INFINITY, keep);
                        }
                    }
                }
                // The rows' most scores, and the factors of what they had.
                let (alpha, most): ([f32; 2], f32);
                for w in 0..2 {
                    let t: f32;
                    max.f32(most, s[2 * w], s[2 * w + 1]);
                    max.f32(most, most, s[4 + 2 * w]);
                    max.f32(most, most, s[4 + 2 * w + 1]);
                    for half in [1u32, 2] {
                        shfl.sync.bfly.b32(t, most, half, 31, 0xffffffff);
                        max.f32(most, most, t);
                    }
                    max.f32(most, most, m[w]);
                    sub.rn.f32(t, m[w], most);
                    mul.rn.f32(t, t, 1.442_695);
                    ex2.approx.f32(alpha[w], t);
                    mov.f32(m[w], most);
                    mul.rn.f32(l[w], l[w], alpha[w]);
                    for nt in 0..2 {
                        for p in 0..2 {
                            let x = 4 * nt + 2 * w + p;
                            sub.rn.f32(t, s[x], most);
                            mul.rn.f32(t, t, 1.442_695);
                            ex2.approx.f32(s[x], t);
                            add.rn.f32(l[w], l[w], s[x]);
                        }
                    }
                }
                // Each output tile's columns are queries 2c and 2c + 1 of its rows: their factors are lanes 8c and
                // 8c + 4's.
                let fac: [f32; 4];
                for n in 0..2 {
                    for p in 0..2 {
                        let src: u32;
                        mad.lo.u32(src, c, 8, (4 * p) as u32);
                        shfl.sync.idx.b32(fac[2 * n + p], alpha[n], src, 31, 0xffffffff);
                    }
                }
                for mt in 0..8 {
                    for n in 0..2 {
                        for i in 0..4 {
                            mul.rn.f32(o[8 * mt + 4 * n + i], o[8 * mt + 4 * n + i], fac[2 * n + i % 2]);
                        }
                    }
                }
                // P, as the second operands of the output's products: keys 2c, 2c + 1, and 8 after, of query g of each
                // row.
                let pb: [f16x2; 4];
                for n in 0..2 {
                    for nt in 0..2 {
                        cvt.rn.f16x2.f32(pb[2 * n + nt], s[4 * nt + 2 * n + 1], s[4 * nt + 2 * n]);
                    }
                }
                // V^T, as the first operand: of tile mt, dimensions g and g + 8 of its 16, of keys 2c, 2c + 1 and 8
                // after. `ldmatrix` of rows `64 mu` on gives, transposed, matrix m of keys 0 to 7 and dimensions `8 (m
                // + 4 mu)` on, the rows of lanes `8 m` on; of rows `64 mu + 32` on, of keys 8 to 15: those of tile `2
                // mu + m / 2`.
                for mu in 0..4 {
                    let (lo, hi): ([f16x2; 4], [f16x2; 4]);
                    ldmatrix
                        .sync
                        .aligned
                        .m8n8
                        .x4
                        .trans
                        .shared
                        .b16((lo[0], lo[1], lo[2], lo[3]), [vat + (1024 * mu) as u32]);
                    ldmatrix
                        .sync
                        .aligned
                        .m8n8
                        .x4
                        .trans
                        .shared
                        .b16((hi[0], hi[1], hi[2], hi[3]), [vat + (1024 * mu + 512) as u32]);
                    for z in 0..2 {
                        let mt = 2 * mu + z;
                        for n in 0..2 {
                            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                                (
                                    o[8 * mt + 4 * n],
                                    o[8 * mt + 4 * n + 1],
                                    o[8 * mt + 4 * n + 2],
                                    o[8 * mt + 4 * n + 3],
                                ),
                                (lo[2 * z], lo[2 * z + 1], hi[2 * z], hi[2 * z + 1]),
                                (pb[2 * n], pb[2 * n + 1]),
                                (
                                    o[8 * mt + 4 * n],
                                    o[8 * mt + 4 * n + 1],
                                    o[8 * mt + 4 * n + 2],
                                    o[8 * mt + 4 * n + 3],
                                ),
                            );
                        }
                    }
                }
                add.u32(kb, kb, 16);
            }
            bra(each_triple);
            label(run_done);
            bar.sync(0);
        }
        // Each row's sum.
        for w in 0..2 {
            let t: f32;
            for half in [1u32, 2] {
                shfl.sync.bfly.b32(t, l[w], half, 31, 0xffffffff);
                add.rn.f32(l[w], l[w], t);
            }
        }
        // Lane `c + 4 g` has dimensions g and g + 8 of each tile, `o[.. + 2 hh + p]`, of queries 2c + p. It takes
        // dimensions 4c + i of query g, of lane `g / 2 + 4 ((4c + i) % 8)`, its `o[.. + 2 hh + g % 2]` with hh = 1
        // where c >= 2: `outv[32 n + 4 mt + i]`.
        let outv: [f32; 64];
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
            for mt in 0..8 {
                for n in 0..2 {
                    for rr in 0..4 {
                        shfl.sync.idx.b32(parts[rr], o[8 * mt + 4 * n + rr], src, 31, 0xffffffff);
                    }
                    selp.f32(lo, parts[1], parts[0], odd_p);
                    selp.f32(hi, parts[3], parts[2], odd_p);
                    selp.f32(outv[32 * n + 4 * mt + i], hi, lo, upper);
                }
            }
        }
        // Each row's output, with that of the keys the nodes hold where `merged` is 1, and the term of score 0: of the
        // row's most score `m` and sum `l`, and the nodes' `mh` and `lh` and their output `oh`, `(o exp(m - mm) + oh
        // exp(mh - mm)) / (exp(-mm) + l exp(m - mm) + lh exp(mh - mm))`, `mm` the most of `m`, `mh` and 0. A lane has
        // query g of each row, which it has the softmax of.
        // The nodes' are as many as `merged` says, 0 or 1 of each, so that a launch of none needs no memory of them.
        let (along, quads): (u32, u32);
        mul.lo.u32(total, tokens, 96);
        mul.lo.u32(total, total, merged);
        mul.lo.u32(quads, tokens, 768);
        mul.lo.u32(quads, quads, merged);
        mad.lo.u32(along, kvh, 4, c);
        for n in 0..2 {
            let (mh, lh, mm, x, z, zh, sum, fo, fh): (f32, f32, f32, f32, f32, f32, f32, f32, f32);
            mov.f32(mh, -1.0e30);
            mov.f32(lh, 0.0);
            mad.lo.u32(e, j, tokens, qt[n]);
            shl.b32(e, e, 5);
            add.u32(e, e, along);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 8, stats);
            if inside {
                ld.global.nc.v2.f32((mh, lh), [at]);
            }
            max.f32(mm, m[n], mh);
            max.f32(mm, mm, 0.0);
            neg.f32(x, mm);
            mul.rn.f32(x, x, 1.442_695);
            ex2.approx.f32(x, x);
            sub.rn.f32(z, m[n], mm);
            mul.rn.f32(z, z, 1.442_695);
            ex2.approx.f32(z, z);
            sub.rn.f32(zh, mh, mm);
            mul.rn.f32(zh, zh, 1.442_695);
            ex2.approx.f32(zh, zh);
            fma.rn.f32(sum, l[n], z, x);
            fma.rn.f32(sum, lh, zh, sum);
            div.rn.f32(fo, z, sum);
            div.rn.f32(fh, zh, sum);
            for mt in 0..8 {
                let hv: [f32; 4];
                for i in 0..4 {
                    mov.f32(hv[i], 0.0);
                }
                mad.lo.u32(e, qt[n], 768, along);
                mad.lo.u32(e, j, 256, e);
                add.u32(e, e, (32 * mt) as u32);
                setp.lt.u32(inside, e, quads);
                mad.wide.u32(at, e, 16, held);
                if inside {
                    ld.global.nc.v4.f32((hv[0], hv[1], hv[2], hv[3]), [at]);
                }
                for i in 0..4 {
                    let x = 32 * n + 4 * mt + i;
                    mul.rn.f32(outv[x], outv[x], fo);
                    fma.rn.f32(outv[x], hv[i], fh, outv[x]);
                }
            }
        }
        // Each times the sigmoid of its gate, 1 / (1 + exp(-x)).
        mul.lo.u32(total, tokens, qstride);
        for n in 0..2 {
            // Token `16 y + g + 8 n`, as the stores below have it.
            let t: u32;
            mov.u32(t, qt[n]);
            for mt in 0..8 {
                let gv: [f32; 4];
                for i in 0..4 {
                    mov.f32(gv[i], 0.0);
                }
                mad.lo.u32(e, t, qstride, gates);
                mad.lo.u32(e, h, 32, e);
                add.u32(e, e, (4 * mt) as u32);
                add.u32(e, e, c);
                setp.lt.u32(inside, e, total);
                mad.wide.u32(at, e, 16, qp);
                if inside {
                    ld.global.nc.v4.f32((gv[0], gv[1], gv[2], gv[3]), [at]);
                }
                for i in 0..4 {
                    let x = 32 * n + 4 * mt + i;
                    mul.rn.f32(gv[i], gv[i], -1.442_695);
                    ex2.approx.f32(gv[i], gv[i]);
                    add.rn.f32(gv[i], gv[i], 1.0);
                    div.rn.f32(outv[x], outv[x], gv[i]);
                }
            }
        }
        // The two rows' tiles, a grid's height of tokens apart, and the 8 of each row, a grid's width of quads apart:
        // quad `4 ctaid.x + c` of head j's 256 of a token, of 4 lanes along x and 3 warps.
        let (col, first, wx, wy, nr, mr, tok, size): (u32, u32, u32, u32, u32, u32, u32, u32);
        setp.ge.u32(past, c, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, j, 3);
        if past {
            bra(stored);
        }
        mov.u32(first, ctaid.x);
        mad.lo.u32(first, first, 4, c);
        mov.u32(e, nctaid.x);
        shl.b32(wx, e, 2);
        // Tokens `16 ctaid.y + g` and 8 after, of a block of [4][8][3]: rows g and g + 8.
        mov.u32(tok, ctaid.y);
        mov.u32(size, ntid.y);
        mul.lo.u32(tok, tok, size);
        shl.b32(tok, tok, 1);
        add.u32(tok, tok, g);
        mov.u32(wy, size);
        mov.u32(nr, 0);
        let off: u32;
        mul.lo.u32(off, j, 256);
        label(each_token);
        setp.ge.u32(past, nr, 2);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, tok, tokens);
        if past {
            bra(stored);
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_quad);
        setp.ge.u32(past, mr, 8);
        if past {
            bra(quads_stored);
        }
        setp.ge.u32(past, col, 256);
        if past {
            bra(quads_stored);
        }
        mad.lo.u32(e, tok, 768, off);
        add.u32(e, e, col);
        mad.wide.u32(at, e, 16, out);
        st.global.v4.f32([at], (outv[0], outv[1], outv[2], outv[3]));
        for i in 0..28 {
            mov.f32(outv[i], outv[i + 4]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_quad);
        label(quads_stored);
        for i in 0..32 {
            mov.f32(outv[i], outv[i + 32]);
        }
        add.u32(tok, tok, wy);
        add.u32(nr, nr, 1);
        bra(each_token);
        label(stored);
    }

    /// `e^(x - m)` into `p`, of `x - m` under -87 as of -87, as `ik_cpu::far`'s `exps` has it, bit for bit: `n ln 2 + r`,
    /// `e^r = 1 + r + r^2 q(r)`, and `e^r 2^n`.
    fn exp(p: f32, x: f32, m: f32) {
        let (t, n, r, y): (f32, f32, f32, f32);
        let e: s32;
        sub.rn.f32(t, x, m);
        max.f32(t, t, -87.0);
        mul.rn.f32(n, t, 1.442_695);
        cvt.rni.f32.f32(n, n);
        fma.rn.f32(r, n, -0.693_359_4, t);
        fma.rn.f32(r, n, 2.121_944_4e-4, r);
        mov.f32(y, 1.987_569_1e-4);
        for c in [1.398_2e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
            fma.rn.f32(y, y, r, c);
        }
        mul.rn.f32(t, r, r);
        fma.rn.f32(y, y, t, r);
        cvt.rni.s32.f32(e, n);
        add.s32(e, e, 127);
        shl.b32(e, e, 23);
        mov.b32(n, e);
        fma.rn.f32(p, y, n, n);
    }

    /// The softmax of a batch of `tokens` at positions `pos` on, of query head `3 ctaid.x + j`, `j = ctaid.z`, over the
    /// keys of block `block` of 1024 positions, block `slot` of `k` and `v`, `[slots][8][1024][128]` f16, whose row `r`
    /// is position `1024 block + 1023 - r`, merged into what `acc` and `ml` have of the blocks before, or into none
    /// where `fresh` is 1. A query at position `p` takes the keys before its window, to `p - window`, and the others
    /// none. The block's softmax is `ik_cpu::far`'s, bit for bit, which says the order of each sum, of `q`
    /// `[tokens][24][128]` and the sinks at `sinks` of each token's `4 qstride` floats of `qp`; and the merge is
    /// `chain`'s of a node's blocks. `acc` is `[tokens][3072]`, as `flash` writes its output, and `ml` the most score
    /// and the sum of the exps, `[3][tokens][32][2]`, of head `3 kvh + j` at `4 kvh` to `4 kvh + 3` of a token's 32, the
    /// same at each.
    ///
    /// A warp, of a block's 4, `[4][8][4]`, takes 4 queries, of tokens `16 ctaid.y + tid.z` and 4 on, and 128 rows at a
    /// time. First lane `c + 4 g`, of `c = tid.x` and `g = tid.y`, takes the products of rows `lane + 32 i`, whose
    /// weights, once the warp has its most scores, it puts in shared memory. Then it adds up dimensions `16 g + 4 c` to
    /// 3 past of the values weighed, a row after another, and lane g of the 8 of the sum of the weights of query c.
    pub extern "ptx-kernel" fn far(
        q: *const f32,
        qp: *const f32,
        k: *const u16,
        v: *const u16,
        acc: *mut f32,
        ml: *mut f32,
        tokens: u32,
        pos: u32,
        slot: u32,
        slots: u32,
        block: u32,
        window: u32,
        qstride: u32,
        sinks: u32,
        fresh: u32,
        scale: f32,
    ) {
        // Of each warp, of 128 rows, the weights of its 4 queries, `[4 warps][128][4]`.
        let weights: shared<[f32; 2048], 16>;
        let (c, g, u, kvh, j, h, e, total, first, lane, base): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(u, tid.z);
        mov.u32(kvh, ctaid.x);
        mov.u32(j, ctaid.z);
        setp.ge.u32(past, kvh, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, j, 3);
        if past {
            ret();
        }
        mad.lo.u32(h, kvh, 3, j);
        // The warp's first token; the others are a block's depth on, each.
        let deep: u32;
        mov.u32(deep, ntid.z);
        mov.u32(first, ctaid.y);
        mul.lo.u32(first, first, deep);
        shl.b32(first, first, 2);
        add.u32(first, first, u);
        mad.lo.u32(lane, g, 4, c);
        // Each query's sink, and its position, as floats, which hold them to 2^24, as the keys' positions, which are
        // worked out so, as no compare keeps their difference from wrapping: of the last key it takes, `p - window`.
        let (sink, last): ([f32; 4], [f32; 4]);
        let (fpos, fwin): (f32, f32);
        cvt.rn.f32.u32(fpos, pos);
        cvt.rn.f32.u32(fwin, window);
        sub.rn.f32(fpos, fpos, fwin);
        mul.lo.u32(total, tokens, qstride);
        shl.b32(total, total, 2);
        for t in 0..4 {
            let f: f32;
            mov.f32(sink[t], 0.0);
            mad.lo.u32(e, deep, t as u32, first);
            cvt.rn.f32.u32(f, e);
            add.rn.f32(last[t], fpos, f);
            shl.b32(base, qstride, 2);
            mul.lo.u32(e, e, base);
            add.u32(e, e, sinks);
            add.u32(e, e, h);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 4, qp);
            if inside {
                ld.global.nc.f32(sink[t], [at]);
            }
        }
        // The position of the block's row 0.
        let top: f32;
        cvt.rn.f32.u32(top, block);
        fma.rn.f32(top, top, 1024.0, 1023.0);
        // The softmax of the block: of each query, the most score, and of query c the lane's sum, whole; and the lane's
        // dimensions of the values weighed.
        let (m, alpha, o): ([f32; 4], [f32; 4], [f32; 16]);
        let l: f32;
        for t in 0..4 {
            mov.f32(m[t], -1.0e30);
        }
        for i in 0..16 {
            mov.f32(o[i], 0.0);
        }
        mov.f32(l, 0.0);
        let (chunk, rows, keys, vals, qs): (u32, u32, u32, u32, u32);
        // Of 8 values each, of K and of the queries, and of 4 of V.
        mul.lo.u32(keys, slots, 131072);
        mul.lo.u32(vals, slots, 262144);
        mul.lo.u32(qs, tokens, 384);
        // The kv head's rows in `k` and `v`.
        mad.lo.u32(rows, slot, 8, kvh);
        shl.b32(rows, rows, 10);
        mov.u32(chunk, 0);
        label(each_chunk);
        setp.ge.u32(past, chunk, 1024);
        if past {
            bra(merged);
        }
        // The products: `s[4 i + t]` of row `lane + 32 i` and query t, of 2 rows at a time.
        let s: [f32; 16];
        for pass in 0..2 {
            let a: [f32; 64];
            for i in 0..64 {
                mov.f32(a[i], 0.0);
            }
            let d: u32;
            mov.u32(d, 0);
            label(each_run);
            setp.ge.u32(past, d, 16);
            if past {
                bra(summed);
            }
            {
                let x: [f32; 32];
                for t in 0..4 {
                    for i in 0..8 {
                        mov.f32(x[8 * t + i], 0.0);
                    }
                    mad.lo.u32(e, deep, t as u32, first);
                    mad.lo.u32(e, e, 24, h);
                    mad.lo.u32(e, e, 16, d);
                    setp.lt.u32(inside, e, qs);
                    mad.wide.u32(at, e, 32, q);
                    if inside {
                        ld.global.nc.v4.f32((x[8 * t], x[8 * t + 1], x[8 * t + 2], x[8 * t + 3]), [at]);
                        ld.global.nc.v4.f32((x[8 * t + 4], x[8 * t + 5], x[8 * t + 6], x[8 * t + 7]), [at + 16]);
                    }
                    for i in 0..8 {
                        mul.rn.f32(x[8 * t + i], x[8 * t + i], scale);
                    }
                }
                for n in 0..2 {
                    let (kh, kf): ([f16; 8], [f32; 8]);
                    for i in 0..8 {
                        mov.b16(kh[i], 0);
                    }
                    add.u32(e, rows, chunk);
                    add.u32(e, e, lane);
                    add.u32(e, e, (32 * (2 * pass + n)) as u32);
                    mad.lo.u32(e, e, 16, d);
                    setp.lt.u32(inside, e, keys);
                    mad.wide.u32(at, e, 16, k);
                    if inside {
                        ld.global.nc.v4.b16((kh[0], kh[1], kh[2], kh[3]), [at]);
                        ld.global.nc.v4.b16((kh[4], kh[5], kh[6], kh[7]), [at + 8]);
                    }
                    for i in 0..8 {
                        cvt.f32.f16(kf[i], kh[i]);
                    }
                    for t in 0..4 {
                        for i in 0..8 {
                            let y = 32 * n + 8 * t + i;
                            fma.rn.f32(a[y], x[8 * t + i], kf[i], a[y]);
                        }
                    }
                }
            }
            add.u32(d, d, 1);
            bra(each_run);
            label(summed);
            for n in 0..2 {
                for t in 0..4 {
                    let (y, z) = (32 * n + 8 * t, 4 * (2 * pass + n) + t);
                    for i in 0..4 {
                        add.rn.f32(a[y + 2 * i], a[y + 2 * i], a[y + 2 * i + 1]);
                    }
                    add.rn.f32(a[y], a[y], a[y + 2]);
                    add.rn.f32(a[y + 4], a[y + 4], a[y + 6]);
                    add.rn.f32(s[z], a[y], a[y + 4]);
                }
            }
        }
        // Each less its sink, or -inf where the query does not take the key.
        {
            let (r, f): (u32, f32);
            add.u32(r, chunk, lane);
            cvt.rn.f32.u32(f, r);
            sub.rn.f32(f, top, f);
            for i in 0..4 {
                let kp: f32;
                sub.rn.f32(kp, f, (32 * i) as f32);
                for t in 0..4 {
                    let keep: pred;
                    setp.le.f32(keep, kp, last[t]);
                    sub.rn.f32(s[4 * i + t], s[4 * i + t], sink[t]);
                    selp.f32(s[4 * i + t], s[4 * i + t], f32::NEG_INFINITY, keep);
                }
            }
        }
        for t in 0..4 {
            let (most, got): (f32, f32);
            mov.f32(most, s[t]);
            for i in 1..4 {
                max.f32(most, most, s[4 * i + t]);
            }
            for hop in [1u32, 2, 4, 8, 16] {
                shfl.sync.bfly.b32(got, most, hop, 31, 0xffffffff);
                max.f32(most, most, got);
            }
            max.f32(most, most, m[t]);
            exp(alpha[t], m[t], most);
            mov.f32(m[t], most);
        }
        // The weights of the lane's rows.
        {
            setp.ge.u32(past, c, 4);
            if past {
                bra(weighted);
            }
            setp.ge.u32(past, g, 8);
            if past {
                bra(weighted);
            }
            setp.ge.u32(past, u, 4);
            if past {
                bra(weighted);
            }
            let mine: u32;
            mov.u32(mine, weights);
            mad.lo.u32(mine, u, 2048, mine);
            mad.lo.u32(mine, g, 64, mine);
            mad.lo.u32(mine, c, 16, mine);
            for i in 0..4 {
                let p: [f32; 4];
                for t in 0..4 {
                    let taken: pred;
                    setp.gt.f32(taken, s[4 * i + t], f32::NEG_INFINITY);
                    exp(p[t], s[4 * i + t], m[t]);
                    selp.f32(p[t], p[t], 0.0, taken);
                }
                st.shared.v4.f32([mine + (512 * i) as u32], (p[0], p[1], p[2], p[3]));
            }
            label(weighted);
        }
        bar.sync(0);
        // The sums, of the rows in turn, 8 at a time.
        {
            let (mine, z, got, old): (u32, f32, f32, f32);
            mov.u32(mine, weights);
            mad.lo.u32(mine, u, 2048, mine);
            for t in 0..4 {
                for d in 0..4 {
                    mul.rn.f32(o[4 * t + d], o[4 * t + d], alpha[t]);
                }
            }
            let (row, held): (u32, u32);
            mov.u32(row, 0);
            label(each_row);
            setp.ge.u32(past, row, 16);
            if past {
                bra(weighed);
            }
            mad.lo.u32(held, row, 128, mine);
            for r in 0..8 {
                let (p, vh, vf): ([f32; 4], [f16; 4], [f32; 4]);
                ld.shared.v4.f32((p[0], p[1], p[2], p[3]), [held + 16 * r as u32]);
                for d in 0..4 {
                    mov.b16(vh[d], 0);
                }
                mad.lo.u32(e, row, 8, rows);
                add.u32(e, e, chunk);
                add.u32(e, e, r as u32);
                mad.lo.u32(e, e, 8, g);
                mad.lo.u32(e, e, 4, c);
                setp.lt.u32(inside, e, vals);
                mad.wide.u32(at, e, 8, v);
                if inside {
                    ld.global.nc.v4.b16((vh[0], vh[1], vh[2], vh[3]), [at]);
                }
                for d in 0..4 {
                    cvt.f32.f16(vf[d], vh[d]);
                    for t in 0..4 {
                        fma.rn.f32(o[4 * t + d], p[t], vf[d], o[4 * t + d]);
                    }
                }
            }
            add.u32(row, row, 1);
            bra(each_row);
            label(weighed);
            mov.f32(z, 0.0);
            mad.lo.u32(e, g, 16, mine);
            mad.lo.u32(e, c, 4, e);
            for i in 0..16 {
                ld.shared.f32(got, [e + 128 * i as u32]);
                add.rn.f32(z, z, got);
            }
            for hop in [4u32, 8, 16] {
                shfl.sync.bfly.b32(got, z, hop, 31, 0xffffffff);
                add.rn.f32(z, z, got);
            }
            // Of query c, its factor.
            mov.f32(old, alpha[0]);
            for t in 1..4 {
                let own: pred;
                setp.eq.u32(own, c, t as u32);
                selp.f32(old, alpha[t], old, own);
            }
            mul.rn.f32(l, l, old);
            add.rn.f32(l, l, z);
        }
        bar.sync(0);
        add.u32(chunk, chunk, 128);
        bra(each_chunk);
        label(merged);
        // What `ml` has of each query, of lane c of row t; and the merge, of a block that the query takes keys of.
        let (mo, lo): (f32, f32);
        let started: pred;
        let mine: u32;
        setp.eq.u32(started, fresh, 0);
        mov.f32(mo, -1.0e30);
        mov.f32(lo, 0.0);
        // Of row `g < 4`, its token g.
        mad.lo.u32(e, g, deep, first);
        mad.lo.u32(base, j, tokens, e);
        mad.lo.u32(base, base, 8, kvh);
        mad.lo.u32(base, base, 4, c);
        mad.wide.u32(at, base, 8, ml);
        mov.u32(mine, e);
        setp.ge.u32(past, g, 4);
        if past {
            bra(had);
        }
        setp.ge.u32(past, c, 4);
        if past {
            bra(had);
        }
        setp.ge.u32(past, u, 4);
        if past {
            bra(had);
        }
        setp.ge.u32(past, mine, tokens);
        if past {
            bra(had);
        }
        if started {
            ld.global.v2.f32((mo, lo), [at]);
        }
        label(had);
        let (mn, ln, x, y): ([f32; 4], [f32; 4], [f32; 4], [f32; 4]);
        let some: [pred; 4];
        for t in 0..4 {
            let (mh, lh, best, lt): (f32, f32, f32, f32);
            shfl.sync.idx.b32(mh, mo, 4 * t as u32, 31, 0xffffffff);
            shfl.sync.idx.b32(lh, lo, 4 * t as u32, 31, 0xffffffff);
            shfl.sync.idx.b32(lt, l, t as u32, 31, 0xffffffff);
            setp.ne.f32(some[t], lt, 0.0);
            max.f32(best, mh, m[t]);
            sub.rn.f32(x[t], mh, best);
            mul.rn.f32(x[t], x[t], 1.442_695);
            ex2.approx.f32(x[t], x[t]);
            sub.rn.f32(y[t], m[t], best);
            mul.rn.f32(y[t], y[t], 1.442_695);
            ex2.approx.f32(y[t], y[t]);
            mul.rn.f32(ln[t], lh, x[t]);
            fma.rn.f32(ln[t], lt, y[t], ln[t]);
            selp.f32(ln[t], ln[t], lh, some[t]);
            selp.f32(mn[t], best, mh, some[t]);
        }
        // The lane's token's most score and sum, `mn[g]` and `ln[g]`.
        for t in 0..4 {
            let own: pred;
            setp.eq.u32(own, g, t as u32);
            selp.f32(mo, mn[t], mo, own);
            selp.f32(lo, ln[t], lo, own);
        }
        setp.ge.u32(past, g, 4);
        if past {
            bra(kept);
        }
        setp.ge.u32(past, c, 4);
        if past {
            bra(kept);
        }
        setp.ge.u32(past, u, 4);
        if past {
            bra(kept);
        }
        setp.ge.u32(past, mine, tokens);
        if past {
            bra(kept);
        }
        st.global.v2.f32([at], (mo, lo));
        label(kept);
        // The lane's quad of each token: dimensions `16 g + 4 c` on of head j.
        setp.ge.u32(past, c, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, u, 4);
        if past {
            ret();
        }
        let row: u32;
        mov.u32(row, 0);
        mov.u32(mine, first);
        label(each_token);
        setp.ge.u32(past, row, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, mine, tokens);
        if past {
            ret();
        }
        let ho: [f32; 4];
        for d in 0..4 {
            mov.f32(ho[d], 0.0);
        }
        mad.lo.u32(e, mine, 3, j);
        mad.lo.u32(e, e, 8, g);
        mad.lo.u32(e, e, 8, kvh);
        mad.lo.u32(e, e, 4, c);
        mad.wide.u32(at, e, 16, acc);
        if started {
            ld.global.v4.f32((ho[0], ho[1], ho[2], ho[3]), [at]);
        }
        for d in 0..4 {
            let z: f32;
            mul.rn.f32(z, ho[d], x[0]);
            fma.rn.f32(z, o[d], y[0], z);
            selp.f32(ho[d], z, ho[d], some[0]);
        }
        st.global.v4.f32([at], (ho[0], ho[1], ho[2], ho[3]));
        for t in 0..3 {
            mov.f32(x[t], x[t + 1]);
            mov.f32(y[t], y[t + 1]);
            mov.pred(some[t], some[t + 1]);
            for d in 0..4 {
                mov.f32(o[4 * t + d], o[4 * t + 4 + d]);
            }
        }
        add.u32(mine, mine, deep);
        add.u32(row, row, 1);
        bra(each_token);
    }

    /// Copies rows `from` on of `ring` `[rows][1024]`, f16, the K or V of a run of positions in one block, a row each
    /// `ctaid.x`, to the rows from `base` on of a block of `kept` `[blocks][8][1024][128]`, whose kv heads' 128 values
    /// of each of its rows are a head's after another's: `base` is `32 (8192 b + w)` of row `w` of block `b`, as runs
    /// of 4 values are counted, and `runs` is 32 of each row, 32768 at most. A block of 32 threads takes a head's row,
    /// the head `ctaid.y`, and a thread a run.
    pub extern "ptx-kernel" fn keep(ring: *const u16, kept: *mut u16, from: u32, base: u32, runs: u32) {
        let (r, size, x, y, i, e): (u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        let p: [b16; 4];
        mov.u32(r, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(x, tid.x);
        mov.u32(y, ctaid.y);
        mad.lo.u32(i, r, size, x);
        setp.ge.u32(past, i, 32768);
        if past {
            ret();
        }
        setp.ge.u32(past, i, runs);
        if past {
            ret();
        }
        add.u32(e, from, r);
        mad.lo.u32(e, e, 256, x);
        mad.lo.u32(e, y, 32, e);
        mad.wide.u32(at, e, 8, ring);
        ld.global.nc.v4.b16((p[0], p[1], p[2], p[3]), [at]);
        mad.lo.u32(e, y, 32768, i);
        add.u32(e, e, base);
        mad.wide.u32(at, e, 8, kept);
        st.global.v4.b16([at], (p[0], p[1], p[2], p[3]));
    }

    /// Copies back what `keep` copied: the rows from `base` on of a block of `kept`, a row each `ctaid.y`, to rows `to`
    /// on of `ring`, as `keep` has them. A block of 32 threads takes a head's row, the head `ctaid.x`.
    pub extern "ptx-kernel" fn back(kept: *const u16, ring: *mut u16, to: u32, base: u32) {
        let (y, size, x, r, i, e): (u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        let p: [b16; 4];
        mov.u32(y, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(x, tid.x);
        mov.u32(r, ctaid.y);
        mad.lo.u32(i, y, size, x);
        setp.ge.u32(past, i, 256);
        if past {
            ret();
        }
        mad.lo.u32(e, y, 32768, base);
        mad.lo.u32(e, r, 32, e);
        add.u32(e, e, x);
        mad.wide.u32(at, e, 8, kept);
        ld.global.v4.b16((p[0], p[1], p[2], p[3]), [at]);
        add.u32(e, to, r);
        mad.lo.u32(e, e, 256, i);
        mad.wide.u32(at, e, 8, ring);
        st.global.v4.b16([at], (p[0], p[1], p[2], p[3]));
    }
}

#[cfg(test)]
mod tests {
    use ik_cpu::far::{STATE, partials};
    use kernite_cuda::{Cuda, Grid, f16};

    use super::kernels::Kernels;

    /// `far`'s softmax of each block of the positions before each query's window is the nodes' of the token, bit for
    /// bit: of a block that all queries take whole, of one that ends in the window of some and starts in none's, and of
    /// one that some take no key of. The queries are 24 tokens, two blocks of the grid's, the second short. It runs
    /// where a GPU is.
    #[test]
    fn far_gives_the_nodes_softmax_of_each_block() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut s = 9u64;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let (t, pos, window, scale) = (24usize, 3060usize, 1024usize, 9.0f32);
        // Blocks 0 to 2, in slots 2 to 0, and the row after them that the nodes' loads may take.
        let mut halves = || (0..(3 * 1024 + 1) * 1024).map(|_| f16::from_f32(u()).to_bits()).collect::<Vec<u16>>();
        let (kh, vh) = (halves(), halves());
        let q: Vec<f32> = (0..t * 3072).map(|_| u()).collect();
        let qp: Vec<f32> = (0..t * 32).map(|_| u()).collect();
        let (qg, qpg) = (cuda.upload(&q).unwrap(), cuda.upload(&qp).unwrap());
        let held = 3 * 1024 * 1024;
        let (kb, vb) = (cuda.upload(&kh[..held]).unwrap(), cuda.upload(&vh[..held]).unwrap());
        for block in 0..3 {
            let (mut acc, mut ml) = (cuda.alloc::<f32>(t * 3072).unwrap(), cuda.alloc::<f32>(t * 192).unwrap());
            let g = Grid::of([8, t.div_ceil(16), 3], [4, 8, 4]);
            let at = [t, pos, 2 - block, 3, block, window, 8, 0, 1].map(|x| x as u32);
            k.far(
                g, &qg, &qpg, &kb, &vb, &mut acc, &mut ml, at[0], at[1], at[2], at[3], at[4], at[5], at[6], at[7],
                at[8], scale,
            )
            .unwrap();
            let (acc, ml) = (acc.read().unwrap(), ml.read().unwrap());
            for tt in 0..t {
                let from = ((block + 1) * 1024).saturating_sub(pos + tt + 1 - window);
                let mut state = vec![0.0; 8 * STATE];
                let grid = kernite_cpu::Grid::new(1, 1);
                let (q, sinks) = (&q[tt * 3072..][..3072], &qp[tt * 32..][..24]);
                partials(grid, q, sinks, scale, [&kh, &vh], &[(2 - block, from.min(1024))], &mut state).unwrap();
                for (h, state) in (0..24).map(|h| (h, &state[h / 3 * STATE..][..STATE])) {
                    let (kvh, j) = (h / 3, h % 3);
                    for c in 0..4 {
                        let pair = ((j * t + tt) * 32 + 4 * kvh + c) * 2;
                        let (got, want) = ([ml[pair], ml[pair + 1]], [state[j], state[3 + j]]);
                        assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{block} {tt} {h}: {got:?} {want:?}");
                    }
                    for d in 0..128 {
                        let got = acc[tt * 3072 + 1024 * j + 128 * (d / 16) + 16 * kvh + d % 16];
                        let want = state[6 + 128 * j + d];
                        assert_eq!(got.to_bits(), want.to_bits(), "block {block} {tt} {h} {d}: {got} for {want}");
                    }
                }
            }
        }
    }
}
