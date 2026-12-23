//! Products of the engine's BF16 matrices, and the norms of their inputs, whose sums are the same, bit for bit,
//! whatever the count of tokens and whichever kernel takes them, so that a token's logits are the same of a step of it
//! alone as of a batch's.
//!
//! A norm of a row of `n` floats is one warp's: lane `l` adds up the squares of values `64 j + 2 l` and `64 j + 2 l +
//! 1`, j up, by fma from +0, and the lanes' sums go up a butterfly; the inverse is `1 / sqrt(sum / n + eps)`, each step
//! rounded to the nearest, and a value normed is `x inv`, then times its weight, each rounded to the nearest.
//!
//! A product `y = w x` of a row of `w`, BF16, and an input rounded to the nearest BF16 is one chain of `mma`s of
//! `m16n8k16` from +0, of each 16 values in turn, each value in the lane and the place of the tile that PTX gives it:
//! what kernite-dense's `gemm_shared` sums, of a batch, and [`token`](kernels::token) and [`tokens`](kernels::tokens)
//! of a few tokens. The tensor cores' sum of an element of a tile is the same whatever the tile's other rows and
//! columns are, whichever row and column it is, and whether the matrix's rows are the rows of the first operand or the
//! columns of the second.

#[kernite_macros::kernels]
pub mod kernels {
    /// The sum of `v` over the 32 lanes of the warp, into each lane's `v`: a butterfly, the same bits in each lane.
    fn warp_sum(v: f32) {
        let w: f32;
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(w, v, half, 31, 0xffffffff);
            add.rn.f32(v, v, w);
        }
    }

    /// Of the lanes' sums of squares `inv` of a row of `n` floats, `1 / sqrt(sum / n + eps)` into `inv` of each lane.
    fn inverse(inv: f32, n: u32, eps: f32) {
        let f: f32;
        warp_sum(inv);
        cvt.rn.f32.u32(f, n);
        div.rn.f32(inv, inv, f);
        add.rn.f32(inv, inv, eps);
        sqrt.rn.f32(inv, inv);
        rcp.rn.f32(inv, inv);
    }

    /// `y = x / sqrt(mean(x²) + eps) w` of each of `tokens` rows of `n` floats of `x`, 3072 at most, into `y`
    /// `[tokens][n]`, as the module says: a block of a warp a row, row `ctaid.x`. A lane loads its pairs of the row and
    /// of `w` all at once, before the first use, and puts them normed in shared memory, which the warp then writes.
    pub extern "ptx-kernel" fn norm(x: *const f32, w: *const f32, y: *mut f32, quads: u32, tokens: u32, eps: f32) {
        let out: shared<[f32; 3072], 16>;
        let (l, token, base, k, e, n, pairs, total, sh, sx): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let inv: f32;
        let (xv, gv): ([f32; 96], [f32; 96]);
        let (past, has): (pred, pred);
        let at: u64;
        mov.u32(l, tid.x);
        setp.gt.u32(past, quads, 768);
        if past {
            ret();
        }
        mov.u32(token, ctaid.x);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        shl.b32(n, quads, 2);
        shl.b32(pairs, quads, 1);
        mul.lo.u32(base, token, pairs);
        mul.lo.u32(total, tokens, pairs);
        // The lane's pairs `32 u + l`, of the row and of `w`: a value past the row is 0, whose square adds nothing.
        for u in 0..96 {
            mov.f32(xv[u], 0.0);
            mov.f32(gv[u], 0.0);
        }
        for u in 0..48 {
            add.u32(e, l, (32 * u) as u32);
            setp.ge.u32(past, e, pairs);
            if past {
                bra(loaded);
            }
            add.u32(k, base, e);
            setp.lt.u32(has, k, total);
            mad.wide.u32(at, k, 8, x);
            if has {
                ld.global.nc.v2.f32((xv[2 * u], xv[2 * u + 1]), [at]);
            }
            mad.wide.u32(at, e, 8, w);
            ld.global.nc.v2.f32((gv[2 * u], gv[2 * u + 1]), [at]);
        }
        label(loaded);
        mov.f32(inv, 0.0);
        for u in 0..96 {
            fma.rn.f32(inv, xv[u], xv[u], inv);
        }
        inverse(inv, n, eps);
        mov.u32(sh, out);
        for u in 0..48 {
            add.u32(e, l, (32 * u) as u32);
            setp.ge.u32(past, e, pairs);
            if past {
                bra(parked);
            }
            for h in 0..2 {
                mul.rn.f32(xv[2 * u + h], xv[2 * u + h], inv);
                mul.rn.f32(xv[2 * u + h], xv[2 * u + h], gv[2 * u + h]);
            }
            mad.lo.u32(k, e, 8, sh);
            st.shared.v2.f32([k], (xv[2 * u], xv[2 * u + 1]));
        }
        label(parked);
        bar.sync(0);
        let (o0, o1): (f32, f32);
        mov.u32(sx, ntid.x);
        mov.u32(e, l);
        label(each);
        setp.ge.u32(past, e, pairs);
        if past {
            bra(done);
        }
        mad.lo.u32(k, e, 8, sh);
        ld.shared.v2.f32((o0, o1), [k]);
        mad.lo.u32(k, token, pairs, e);
        mad.wide.u32(at, k, 8, y);
        st.global.v2.f32([at], (o0, o1));
        add.u32(e, e, sx);
        bra(each);
        label(done);
    }

    /// The rows of `x` normed as [`norm`] norms them, by `g`, and packed as `pack_tokens` of `kernite_dense::packed`
    /// packs what `norm` writes, the same bits: `tokens` of `runs` runs of 8 floats, 384 at most, by a grid of `[16, 8,
    /// tokens.div_ceil(128)]` blocks of `[32, (12 rounds).div_ceil(32), 2]` threads. A thread has a run of its block's
    /// token, which it puts in shared memory; the first warp sums the squares, in the order of `norm`'s lanes; and each
    /// thread norms its run, scales it by the power of two of the greatest, and writes it. On this PC, 4096 rows of
    /// 2304 took 59 us, where the two took 146: the rows normed went to the GPU's memory and back.
    pub extern "ptx-kernel" fn pack_normed(
        x: *const f32,
        g: *const f32,
        packed: *mut u32,
        scales: *mut f32,
        runs: u32,
        rounds: u32,
        tokens: u32,
        eps: f32,
    ) {
        let row: shared<[f32; 3072], 16>;
        let (norm, greatest): (shared<[f32; 1]>, shared<[u32; 1]>);
        let (i, j, panel, l, t, half, token): (u32, u32, u32, u32, u32, u32, u32);
        let (pairs, q, e, n, most, bits, sh): (u32, u32, u32, u32, u32, u32, u32);
        let (past, first): (pred, pred);
        let at: u64;
        let (v, w): ([f32; 8], [f32; 8]);
        mov.u32(i, ctaid.x);
        mov.u32(j, ctaid.y);
        mov.u32(panel, ctaid.z);
        // The thread has half `tid.z` of the 16 values of step `t`.
        mov.u32(l, tid.x);
        mov.u32(t, tid.y);
        mad.lo.u32(t, t, 32, l);
        mov.u32(half, tid.z);
        setp.gt.u32(past, runs, 384);
        if past {
            ret();
        }
        setp.ge.u32(past, i, 16);
        if past {
            ret();
        }
        setp.ge.u32(past, j, 8);
        if past {
            ret();
        }
        // Row `i = 8 h + k` of group `j = 4 a + z` is token `k + 8 z + 32 (ctaid.z + (2 a + h) nctaid.z)`.
        mov.u32(n, nctaid.z);
        shl.b32(n, n, 2);
        shl.b32(token, panel, 5);
        and.b32(e, i, 8);
        mad.lo.u32(token, e, n, token);
        shl.b32(n, n, 2);
        and.b32(e, j, 4);
        mad.lo.u32(token, e, n, token);
        and.b32(e, j, 3);
        mad.lo.u32(token, e, 8, token);
        and.b32(e, i, 7);
        add.u32(token, token, e);
        // The thread's run of the token and of the weights: 0 past the row, and past the last token.
        for k in 0..8 {
            mov.f32(v[k], 0.0);
            mov.f32(w[k], 0.0);
        }
        mov.u32(sh, row);
        setp.ge.u32(past, t, 192);
        if past {
            bra(shared);
        }
        setp.ge.u32(past, half, 2);
        if past {
            bra(shared);
        }
        mad.lo.u32(q, t, 2, half);
        setp.ge.u32(past, q, runs);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, token, tokens);
        if past {
            bra(loaded);
        }
        mad.lo.u32(e, token, runs, q);
        mad.wide.u32(at, e, 32, x);
        ld.global.nc.v4.f32((v[0], v[1], v[2], v[3]), [at]);
        ld.global.nc.v4.f32((v[4], v[5], v[6], v[7]), [at + 16]);
        mad.wide.u32(at, q, 32, g);
        ld.global.nc.v4.f32((w[0], w[1], w[2], w[3]), [at]);
        ld.global.nc.v4.f32((w[4], w[5], w[6], w[7]), [at + 16]);
        label(loaded);
        mad.lo.u32(e, q, 32, sh);
        st.shared.v4.f32([e], (v[0], v[1], v[2], v[3]));
        st.shared.v4.f32([e + 16], (v[4], v[5], v[6], v[7]));
        label(shared);
        setp.lt.u32(first, t, 1);
        setp.ge.u32(past, half, 1);
        if past {
            bra(cleared);
        }
        if first {
            st.shared.u32([greatest], 0);
        }
        label(cleared);
        bar.sync(0);
        // The sum of the squares, as `norm` has it: of lane `l`, those of pairs `32 u + l` in turn, and then the
        // lanes'.
        let (inv, a, b): (f32, f32, f32);
        setp.ge.u32(past, half, 1);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, t, 32);
        if past {
            bra(summed);
        }
        mov.f32(inv, 0.0);
        shl.b32(pairs, runs, 2);
        for u in 0..48 {
            add.u32(e, t, (32 * u) as u32);
            setp.ge.u32(past, e, pairs);
            if past {
                bra(added);
            }
            mad.lo.u32(e, e, 8, sh);
            ld.shared.v2.f32((a, b), [e]);
            fma.rn.f32(inv, a, a, inv);
            fma.rn.f32(inv, b, b, inv);
        }
        label(added);
        shl.b32(n, runs, 3);
        inverse(inv, n, eps);
        if first {
            st.shared.f32([norm], inv);
        }
        label(summed);
        bar.sync(0);
        ld.shared.f32(inv, [norm]);
        mov.u32(most, 0);
        for k in 0..8 {
            mul.rn.f32(v[k], v[k], inv);
            mul.rn.f32(v[k], v[k], w[k]);
            mov.b32(bits, v[k]);
            and.b32(bits, bits, 0x7fff_ffff);
            max.u32(most, most, bits);
        }
        red.shared.max.u32([greatest], most);
        bar.sync(0);
        ld.shared.u32(most, [greatest]);
        // The power of two that takes the greatest to 8 or more and below 16, and its inverse, as `pack_tokens` has
        // them.
        let (scale, inverse): (f32, f32);
        shr.u32(most, most, 23);
        max.u32(most, most, 20);
        sub.u32(bits, 257, most);
        shl.b32(bits, bits, 23);
        mov.b32(scale, bits);
        sub.u32(bits, most, 3);
        shl.b32(bits, bits, 23);
        mov.b32(inverse, bits);
        mad.lo.u32(e, panel, 8, j);
        mad.lo.u32(e, e, 16, i);
        mad.wide.u32(at, e, 4, scales);
        setp.ge.u32(past, half, 1);
        if past {
            bra(kept);
        }
        if first {
            st.global.f32([at], inverse);
        }
        label(kept);
        setp.ge.u32(past, half, 2);
        if past {
            bra(written);
        }
        mul.lo.u32(pairs, rounds, 12);
        setp.ge.u32(past, t, pairs);
        if past {
            bra(written);
        }
        let h: [f16x2; 4];
        for k in 0..4 {
            mul.rn.f32(v[2 * k], v[2 * k], scale);
            mul.rn.f32(v[2 * k + 1], v[2 * k + 1], scale);
            cvt.rn.f16x2.f32(h[k], v[2 * k + 1], v[2 * k]);
        }
        mad.lo.u32(e, panel, pairs, t);
        mad.lo.u32(e, e, 8, j);
        mad.lo.u32(e, e, 2, half);
        mad.lo.u32(e, e, 16, i);
        mad.wide.u32(at, e, 16, packed);
        st.global.v4.b32([at], (h[0], h[1], h[2], h[3]));
        label(written);
    }

    /// `y[t][r]`, row `r` of `w` times token `t`'s input, as the module says, of a token a block, by blocks of one
    /// warp, `[4][2][4]`, each a tile of 8 rows, of `S` stages of its rows' steps of 128 values in shared memory. `w`
    /// is `rows` rows of `128 steps` BF16 values, two a word, the first in the low half, `rows` a multiple of 8, of
    /// 3072 values at most, of `P = 1` 2304. A token's input is `x`, of `P = 0`, and of `P = 1` `x` normed by `g`, as
    /// [`norm`] norms it, each rounded to the nearest BF16. Of three inputs of one matrix's rows, a block's rows from
    /// `second` on, and again from `third`, take the second input and weights and the third, `zx` runs of 4 floats on
    /// in `x` and `zg` in `g`, of the `xs` and `gs` runs they have; token `i`'s inputs are `i tx` runs on, and its
    /// products `i ty` runs on in `y`, of `ys` runs. Of `K = 1`, a tile of 16 rows that `keep`, of `tiles`, marks 0 is
    /// neither summed nor written.
    ///
    /// The token is `ctaid.x`, of `tokens`, and the rows `8 ctaid.y` on, so that the blocks of one tile's tokens run
    /// together, of its rows in L2. The token is the rows of the `mma`s' first operand, of which rows `g + 8` are 0, so
    /// that an `mma` takes its four registers as they are, and the matrix's rows the columns of their second: lane `c +
    /// 4 g`, `g = h + 2 i`, has the sums of rows `2 c` and `2 c + 1`. Of `P = 1`, each lane loads the token's pairs `32
    /// u + lane` and their weights all at once, before the copies, as the norm waits for them; the warp copies steps 0
    /// to `S - 2` of its rows, `cp.async`, each a group, lane `c + 4 h + 8 i` pieces `i` and `i + 4` of 16 bytes of row
    /// `c + 4 h` of each half of the step, piece p of row r of half q at `1024 q + 256 (p % 4) + 32 r + 16 (p / 4)`, 32
    /// bytes of a lane in a row, where `ldmatrix` reads them, and of `P = 0` the step's pairs of the token after them,
    /// lane `lane` pairs `lane` and `32 + lane`; of `P = 1` it works out the norm, as [`norm`] does, and puts the
    /// pairs, normed and rounded, in shared memory, pair `32 u + 8 i + 4 h + c` at word `32 u + 8 c + 2 i + h`. At step
    /// s it multiplies step s, 8 `mma`s in a chain, and between them copies step `s + S - 1` into the stage of the step
    /// before, and loads the fragments of step s + 1, which no branch keeps apart from the chain. The first row of
    /// lanes writes the sums.
    #[instances((0, 4, 0), (1, 4, 0), (0, 8, 0), (1, 8, 0), (1, 4, 1), (1, 8, 1))]
    pub extern "ptx-kernel" fn token<const P: usize, const S: usize, const K: usize>(
        w: *const u32,
        x: *const f32,
        g: *const f32,
        y: *mut f32,
        rows: u32,
        steps: u32,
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
        keep: *const u32,
        tiles: u32,
    ) {
        let xb: shared<[u32; 1152 * P + 4], 16>;
        let sl0: shared<[u32; (512 + 128 * (1 - P)) * ((S + 15) / 16) + 4], 16>;
        let sl1: shared<[u32; (512 + 128 * (1 - P)) * ((S + 14) / 16) + 4], 16>;
        let sl2: shared<[u32; (512 + 128 * (1 - P)) * ((S + 13) / 16) + 4], 16>;
        let sl3: shared<[u32; (512 + 128 * (1 - P)) * ((S + 12) / 16) + 4], 16>;
        let sl4: shared<[u32; (512 + 128 * (1 - P)) * ((S + 11) / 16) + 4], 16>;
        let sl5: shared<[u32; (512 + 128 * (1 - P)) * ((S + 10) / 16) + 4], 16>;
        let sl6: shared<[u32; (512 + 128 * (1 - P)) * ((S + 9) / 16) + 4], 16>;
        let sl7: shared<[u32; (512 + 128 * (1 - P)) * ((S + 8) / 16) + 4], 16>;
        let sl8: shared<[u32; (512 + 128 * (1 - P)) * ((S + 7) / 16) + 4], 16>;
        let sl9: shared<[u32; (512 + 128 * (1 - P)) * ((S + 6) / 16) + 4], 16>;
        let sl10: shared<[u32; (512 + 128 * (1 - P)) * ((S + 5) / 16) + 4], 16>;
        let sl11: shared<[u32; (512 + 128 * (1 - P)) * ((S + 4) / 16) + 4], 16>;
        let sl12: shared<[u32; (512 + 128 * (1 - P)) * ((S + 3) / 16) + 4], 16>;
        let sl13: shared<[u32; (512 + 128 * (1 - P)) * ((S + 2) / 16) + 4], 16>;
        let sl14: shared<[u32; (512 + 128 * (1 - P)) * ((S + 1) / 16) + 4], 16>;
        let sl15: shared<[u32; (512 + 128 * (1 - P)) * ((S + 0) / 16) + 4], 16>;
        let marked: shared<[u32; 4], 16>;
        // The weights, which a launch reads once, leave L2 first, so that what the kernels after read again stays.
        let stream: b64;
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        let (c, h, i, lane, tok, first, input, gt, e, k, j, words, total, step, sb, dw, src): (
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
            u32,
        );
        let (past, inside, more): (pred, pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(h, tid.y);
        mov.u32(i, tid.z);
        mad.lo.u32(lane, h, 4, c);
        mad.lo.u32(lane, i, 8, lane);
        mov.u32(tok, ctaid.x);
        mov.u32(first, ctaid.y);
        shl.b32(first, first, 3);
        shl.b32(words, steps, 6);
        mul.lo.u32(total, rows, words);
        // A lane's copies of 4 words at e, e + 16, e + 32 and e + 48 of the matrix's reach e + 51: the last e may be is
        // 51 words before its end.
        setp.lt.u32(past, total, 52);
        if past {
            ret();
        }
        sub.u32(total, total, 51);
        // The block's input: the third from `third` on, the second from `second`, the first before. A block of no
        // token, or of an input past `x` or `g`, has nothing to do.
        let j2: u32;
        setp.ge.u32(past, tok, tokens);
        if past {
            ret();
        }
        div.u32(j, first, second);
        min.u32(j, j, 1);
        div.u32(j2, first, third);
        min.u32(j2, j2, 1);
        setp.gt.u32(past, j, 1);
        if past {
            ret();
        }
        setp.gt.u32(past, j2, 1);
        if past {
            ret();
        }
        // Of `K = 1`, a tile of 16 rows that `keep` marks 0 has nothing to do: the first lane loads the mark, which the
        // others read of shared memory.
        if K == 1 {
            let (mark, t16, at_mark): (u32, u32, u32);
            let skip: pred;
            let at_k: u64;
            div.u32(t16, first, 16);
            setp.ge.u32(skip, t16, tiles);
            if skip {
                ret();
            }
            mov.u32(at_mark, marked);
            setp.ge.u32(skip, c, 1);
            if skip {
                bra(marked_it);
            }
            setp.ge.u32(skip, h, 1);
            if skip {
                bra(marked_it);
            }
            setp.ge.u32(skip, i, 1);
            if skip {
                bra(marked_it);
            }
            mad.wide.u32(at_k, t16, 4, keep);
            ld.global.nc.u32(mark, [at_k]);
            st.shared.u32([at_mark], mark);
            label(marked_it);
            bar.sync(0);
            ld.shared.u32(mark, [at_mark]);
            setp.eq.u32(skip, mark, 0);
            if skip {
                ret();
            }
        }
        add.u32(j, j, j2);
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
        // The lane's pieces `i` and `i + 4` of 8 of a step's row `c + 4 h`, a row's 128 bytes of a step 4 lanes', and
        // their place in the stage, 32 bytes in a row, of piece p of row r `256 (p % 4) + 32 r + 16 (p / 4)` bytes on:
        // where `ldmatrix` reads the same pieces of the same row, of lane `c + 4 h + 8 i`.
        let (wofs, rofs, piece): (u32, u32, u32);
        mad.lo.u32(piece, h, 4, c);
        add.u32(src, first, piece);
        mad.lo.u32(wofs, i, 8, piece);
        shl.b32(wofs, wofs, 5);
        mov.u32(rofs, wofs);
        // Its first word of a step's, of the matrix's.
        let e0: u32;
        mul.lo.u32(e0, src, words);
        mad.lo.u32(e0, i, 4, e0);
        // Of `P = 1`, the token's pairs `32 u + lane` of each lane and their weights, all loaded before the first use;
        // the norm, as [`norm`]'s; then the pairs, normed and rounded, into `xb`. A row's pairs are a multiple of 32,
        // so that a lane's pair `32 u + lane` is the row's where `32 u` is. Of `P = 0`, each stage has its step's
        // pairs too, lane `lane` pair `32 s + lane`, which the lanes round as they load their fragments.
        let (nk, np, bx, bg, xs2, gs2, xd): (u32, u32, u32, u32, u32, u32, u32);
        let inv: f32;
        let (xv, gv): ([f32; 72], [f32; 72]);
        let has: pred;
        let word: bf16x2;
        shl.b32(nk, steps, 7);
        shl.b32(np, steps, 6);
        mad.lo.u32(bx, tok, tx, input);
        shl.b32(bx, bx, 1);
        add.u32(bx, bx, lane);
        shl.b32(xs2, xs, 1);
        shl.b32(bg, gt, 1);
        add.u32(bg, bg, lane);
        shl.b32(gs2, gs, 1);
        if P == 1 {
            for u in 0..72 {
                mov.f32(xv[u], 0.0);
                mov.f32(gv[u], 0.0);
            }
            for u in 0..36 {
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
                add.u32(k, bg, (32 * u) as u32);
                setp.lt.u32(has, k, gs2);
                mad.wide.u32(at, k, 8, g);
                if has {
                    ld.global.nc.v2.f32((gv[2 * u], gv[2 * u + 1]), [at]);
                }
            }
            label(loaded);
        }
        // The first stages' copies, while the loads are in flight.
        for slot in 0..S - 1 {
            mov.u32(step, slot as u32);
            if slot == 0 {
                mov.u32(sb, sl0);
            }
            if slot == 1 {
                mov.u32(sb, sl1);
            }
            if slot == 2 {
                mov.u32(sb, sl2);
            }
            if slot == 3 {
                mov.u32(sb, sl3);
            }
            if slot == 4 {
                mov.u32(sb, sl4);
            }
            if slot == 5 {
                mov.u32(sb, sl5);
            }
            if slot == 6 {
                mov.u32(sb, sl6);
            }
            if slot == 7 {
                mov.u32(sb, sl7);
            }
            if slot == 8 {
                mov.u32(sb, sl8);
            }
            if slot == 9 {
                mov.u32(sb, sl9);
            }
            if slot == 10 {
                mov.u32(sb, sl10);
            }
            if slot == 11 {
                mov.u32(sb, sl11);
            }
            if slot == 12 {
                mov.u32(sb, sl12);
            }
            if slot == 13 {
                mov.u32(sb, sl13);
            }
            if slot == 14 {
                mov.u32(sb, sl14);
            }
            if slot == 15 {
                mov.u32(sb, sl15);
            }
            add.u32(dw, sb, wofs);
            setp.ge.u32(past, step, steps);
            if past {
                bra(copied);
            }
            mad.lo.u32(e, step, 64, e0);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 4, w);
            if inside {
                for q in 0..2 {
                    let (to, from) = ((1024 * q) as u32, (128 * q) as i32);
                    cp.r#async.ca.shared.global.L2__cache_hint([dw + to], [at + from], 16, stream);
                    cp.r#async.ca.shared.global.L2__cache_hint([dw + (to + 16)], [at + (from + 64)], 16, stream);
                }
            }
            if P == 0 {
                mad.lo.u32(e, step, 64, bx);
                add.u32(k, e, 32);
                setp.lt.u32(inside, k, xs2);
                mad.wide.u32(at, e, 8, x);
                mad.lo.u32(xd, lane, 8, sb);
                if inside {
                    cp.r#async.ca.shared.global([xd + 2048], [at], 8);
                    cp.r#async.ca.shared.global([xd + 2304], [at + 256], 8);
                }
            }
            label(copied);
            cp.r#async.commit_group();
        }
        if P == 1 {
            mov.f32(inv, 0.0);
            for u in 0..72 {
                fma.rn.f32(inv, xv[u], xv[u], inv);
            }
            inverse(inv, nk, eps);
            for u in 0..72 {
                mul.rn.f32(xv[u], xv[u], inv);
                mul.rn.f32(xv[u], xv[u], gv[u]);
            }
        }
        if P == 1 {
            let (xw, xo): (u32, u32);
            mad.lo.u32(xo, i, 2, h);
            mad.lo.u32(xo, c, 8, xo);
            mov.u32(xw, xb);
            mad.lo.u32(xw, xo, 4, xw);
            for u in 0..36 {
                setp.le.u32(past, np, (32 * u) as u32);
                if past {
                    bra(converted);
                }
                cvt.rn.bf16x2.f32(word, xv[2 * u + 1], xv[2 * u]);
                st.shared.b32([xw + (128 * u) as u32], word);
            }
            label(converted);
        }
        // The chain, of the fragments of step s, which the lanes loaded the round before, while they load those of
        // step s + 1: two sets of registers, a round's and the next's.
        let acc: [f32; 4];
        for r in 0..4 {
            mov.f32(acc[r], 0.0);
        }
        let (s, xr, xbase, xa): (u32, u32, u32, u32);
        let (a, b): ([bf16x2; 32], [bf16x2; 64]);
        let xf: [f32; 16];
        // A round past the last step loads no fragments, and its registers keep what they had. Rows `g + 8` of the
        // first operand are 0, so that each `mma` takes its four registers as they are.
        for u in 16..32 {
            mov.b32(a[u], 0);
        }
        for u in 0..64 {
            mov.b32(b[u], 0);
        }
        mov.u32(s, 0);
        mov.u32(xbase, xb);
        mad.lo.u32(xbase, c, 32, xbase);
        mov.u32(xr, xbase);
        cp.r#async.wait_group((S - 2) as u32);
        bar.sync(0);
        mov.u32(sb, sl0);
        add.u32(dw, sb, rofs);
        if P == 1 {
            for q in 0..2 {
                for j in 0..4 {
                    let f = 16 * q + 4 * j;
                    ld.shared.b32(b[f], [xr + (128 * q + 8 * j) as u32]);
                    ld.shared.b32(b[f + 2], [xr + (128 * q + 8 * j + 4) as u32]);
                }
            }
        }
        if P == 0 {
            mad.lo.u32(xa, c, 8, sb);
            for q in 0..2 {
                for f in 0..8 {
                    let to = (2048 + 256 * q + 64 * (f / 2) + 32 * (f % 2)) as u32;
                    ld.shared.v2.f32((xf[2 * f], xf[2 * f + 1]), [xa + to]);
                }
                for f in 0..8 {
                    cvt.rn.bf16x2.f32(b[16 * q + 2 * f], xf[2 * f + 1], xf[2 * f]);
                }
            }
        }
        for q in 0..2 {
            for m in 0..2 {
                let f = 8 * q + 4 * m;
                let to = (1024 * q + 16 * m) as u32;
                ldmatrix.sync.aligned.m8n8.x4.shared.b16((a[f], a[f + 1], a[f + 2], a[f + 3]), [dw + to]);
            }
        }
        label(each_round);
        for st in 0..S {
            let (slot, next, cur) = ((st + S - 1) % S, (st + 1) % S, st % 2);
            let (ca, cb, na, nb) = (16 * cur, 32 * cur, 16 - 16 * cur, 32 - 32 * cur);
            setp.ge.u32(past, s, steps);
            if past {
                bra(leave);
            }
            bra(stay);
            // A thread leaves with none of its copies in flight: a wait of its own on each way out.
            label(leave);
            cp.r#async.wait_all();
            bra(chained);
            label(stay);
            // The stage of step s + 1 is in; every lane is past its loads of step s - 1, whose stage takes step
            // s + S - 1.
            cp.r#async.wait_group((S - 3) as u32);
            bar.sync(0);
            // The step's 8 products in a chain, and between each and the next a part of the lanes' other work, which
            // its predicates keep from branching: the copies of step s + S - 1, of a step there is, and the fragments
            // of step s + 1, of a step there is; `ldmatrix` loads those of the stage of step s + 1 even past the last,
            // which no round uses.
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[cb + 0], b[cb + 1], b[cb + 2], b[cb + 3]),
                (a[ca + 0], a[ca + 1]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            add.u32(step, s, (S - 1) as u32);
            if slot == 0 {
                mov.u32(sb, sl0);
            }
            if slot == 1 {
                mov.u32(sb, sl1);
            }
            if slot == 2 {
                mov.u32(sb, sl2);
            }
            if slot == 3 {
                mov.u32(sb, sl3);
            }
            if slot == 4 {
                mov.u32(sb, sl4);
            }
            if slot == 5 {
                mov.u32(sb, sl5);
            }
            if slot == 6 {
                mov.u32(sb, sl6);
            }
            if slot == 7 {
                mov.u32(sb, sl7);
            }
            if slot == 8 {
                mov.u32(sb, sl8);
            }
            if slot == 9 {
                mov.u32(sb, sl9);
            }
            if slot == 10 {
                mov.u32(sb, sl10);
            }
            if slot == 11 {
                mov.u32(sb, sl11);
            }
            if slot == 12 {
                mov.u32(sb, sl12);
            }
            if slot == 13 {
                mov.u32(sb, sl13);
            }
            if slot == 14 {
                mov.u32(sb, sl14);
            }
            if slot == 15 {
                mov.u32(sb, sl15);
            }
            add.u32(dw, sb, wofs);
            setp.ge.u32(past, step, steps);
            if past {
                bra(copied);
            }
            mad.lo.u32(e, step, 64, e0);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 4, w);
            if inside {
                cp.r#async.ca.shared.global.L2__cache_hint([dw], [at], 16, stream);
                cp.r#async.ca.shared.global.L2__cache_hint([dw + 16], [at + 64], 16, stream);
                cp.r#async.ca.shared.global.L2__cache_hint([dw + 1024], [at + 128], 16, stream);
                cp.r#async.ca.shared.global.L2__cache_hint([dw + 1040], [at + 192], 16, stream);
            }
            if P == 0 {
                mad.lo.u32(e, step, 64, bx);
                add.u32(k, e, 32);
                setp.lt.u32(inside, k, xs2);
                mad.wide.u32(at, e, 8, x);
                mad.lo.u32(xd, lane, 8, sb);
                if inside {
                    cp.r#async.ca.shared.global([xd + 2048], [at], 8);
                    cp.r#async.ca.shared.global([xd + 2304], [at + 256], 8);
                }
            }
            label(copied);
            cp.r#async.commit_group();
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[cb + 4], b[cb + 5], b[cb + 6], b[cb + 7]),
                (a[ca + 2], a[ca + 3]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[cb + 8], b[cb + 9], b[cb + 10], b[cb + 11]),
                (a[ca + 4], a[ca + 5]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            add.u32(k, s, 1);
            setp.lt.u32(more, k, steps);
            mad.lo.u32(xr, k, 256, xbase);
            if next == 0 {
                mov.u32(sb, sl0);
            }
            if next == 1 {
                mov.u32(sb, sl1);
            }
            if next == 2 {
                mov.u32(sb, sl2);
            }
            if next == 3 {
                mov.u32(sb, sl3);
            }
            if next == 4 {
                mov.u32(sb, sl4);
            }
            if next == 5 {
                mov.u32(sb, sl5);
            }
            if next == 6 {
                mov.u32(sb, sl6);
            }
            if next == 7 {
                mov.u32(sb, sl7);
            }
            if next == 8 {
                mov.u32(sb, sl8);
            }
            if next == 9 {
                mov.u32(sb, sl9);
            }
            if next == 10 {
                mov.u32(sb, sl10);
            }
            if next == 11 {
                mov.u32(sb, sl11);
            }
            if next == 12 {
                mov.u32(sb, sl12);
            }
            if next == 13 {
                mov.u32(sb, sl13);
            }
            if next == 14 {
                mov.u32(sb, sl14);
            }
            if next == 15 {
                mov.u32(sb, sl15);
            }
            add.u32(dw, sb, rofs);
            mad.lo.u32(xa, c, 8, sb);
            if P == 1 {
                for j in 0..4 {
                    let f = nb + 0 + 4 * j;
                    if more {
                        ld.shared.b32(b[f], [xr + (0 + 8 * j) as u32]);
                        ld.shared.b32(b[f + 2], [xr + (0 + 8 * j + 4) as u32]);
                    }
                }
            }
            if P == 0 {
                for f in 0..8 {
                    let to = (2048 + 64 * (f / 2) + 32 * (f % 2)) as u32;
                    if more {
                        ld.shared.v2.f32((xf[2 * f], xf[2 * f + 1]), [xa + to]);
                    }
                }
                for f in 0..8 {
                    if more {
                        cvt.rn.bf16x2.f32(b[nb + 0 + 2 * f], xf[2 * f + 1], xf[2 * f]);
                    }
                }
            }
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[cb + 12], b[cb + 13], b[cb + 14], b[cb + 15]),
                (a[ca + 6], a[ca + 7]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            if P == 1 {
                for j in 0..4 {
                    let f = nb + 16 + 4 * j;
                    if more {
                        ld.shared.b32(b[f], [xr + (128 + 8 * j) as u32]);
                        ld.shared.b32(b[f + 2], [xr + (128 + 8 * j + 4) as u32]);
                    }
                }
            }
            if P == 0 {
                for f in 0..8 {
                    let to = (2304 + 64 * (f / 2) + 32 * (f % 2)) as u32;
                    if more {
                        ld.shared.v2.f32((xf[2 * f], xf[2 * f + 1]), [xa + to]);
                    }
                }
                for f in 0..8 {
                    if more {
                        cvt.rn.bf16x2.f32(b[nb + 16 + 2 * f], xf[2 * f + 1], xf[2 * f]);
                    }
                }
            }
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[cb + 16], b[cb + 17], b[cb + 18], b[cb + 19]),
                (a[ca + 8], a[ca + 9]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            for m in 0..2 {
                let f = na + 0 + 4 * m;
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .shared
                    .b16((a[f], a[f + 1], a[f + 2], a[f + 3]), [dw + (0 + 16 * m) as u32]);
            }
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[cb + 20], b[cb + 21], b[cb + 22], b[cb + 23]),
                (a[ca + 10], a[ca + 11]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            for m in 0..2 {
                let f = na + 8 + 4 * m;
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .shared
                    .b16((a[f], a[f + 1], a[f + 2], a[f + 3]), [dw + (1024 + 16 * m) as u32]);
            }
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[cb + 24], b[cb + 25], b[cb + 26], b[cb + 27]),
                (a[ca + 12], a[ca + 13]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[cb + 28], b[cb + 29], b[cb + 30], b[cb + 31]),
                (a[ca + 14], a[ca + 15]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            add.u32(s, s, 1);
        }
        bra(each_round);
        label(chained);
        // Each row of lanes has the token's sums, lane c rows `2 c` and `2 c + 1`: the first row writes them.
        setp.ge.u32(past, h, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, i, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, tok, tokens);
        if past {
            ret();
        }
        mad.lo.u32(e, c, 2, first);
        setp.ge.u32(past, e, rows);
        if past {
            ret();
        }
        let (pairs, two): (u32, u32);
        shl.b32(two, ty, 1);
        mov.u32(pairs, ctaid.y);
        mad.lo.u32(pairs, pairs, 4, c);
        setp.ge.u32(past, pairs, two);
        if past {
            ret();
        }
        mad.lo.u32(e, tok, two, pairs);
        shl.b32(two, ys, 1);
        setp.ge.u32(past, e, two);
        if past {
            ret();
        }
        mad.wide.u32(at, e, 8, y);
        st.global.v2.f32([at], (acc[0], acc[1]));
    }

    /// `y[t][r]`, row `r` of `w` times token `t`'s input `x`, as it is, as [`token`] has it of `P = 0`, of 8 tokens a
    /// block, by blocks of one warp, `[4][2][4]`, each a tile of 8 rows and 8 tokens, of `S` stages of its rows' steps
    /// of 128 values in shared memory: the rows `8 ctaid.x` on, the tokens `8 ctaid.y` on. The tokens are the rows of
    /// the `mma`s' first operand, of which rows `g + 8` are 0, the matrix's rows the columns of their second: lane `c +
    /// 4 g`, `g = h + 2 i`, has token g's sums of rows `2 c` and `2 c + 1`, the same bits as of the matrix's rows the
    /// first operand.
    ///
    /// The warp copies steps 0 to `S - 2` of its rows first, `cp.async`, each a group, each lane its pieces as
    /// [`token`]'s lane does, and loads its token's floats of step 0: its pairs `4 u + c` of the step's 64. At step s
    /// it multiplies step s, 8 `mma`s in a chain of its floats rounded to BF16, and between them copies step `s + S -
    /// 1` into the stage of the step before, and loads the floats and the fragments of step s + 1. A lane past the
    /// tokens loads another's floats, or none past `x`, and writes none.
    #[instances((4, 0), (8, 0), (4, 1))]
    pub extern "ptx-kernel" fn tokens<const S: usize, const K: usize>(
        w: *const u32,
        x: *const f32,
        y: *mut f32,
        rows: u32,
        steps: u32,
        second: u32,
        third: u32,
        zx: u32,
        xs: u32,
        tx: u32,
        ty: u32,
        ys: u32,
        tokens: u32,
        keep: *const u32,
        tiles: u32,
    ) {
        let sl0: shared<[u32; 512 * ((S + 15) / 16) + 4], 16>;
        let sl1: shared<[u32; 512 * ((S + 14) / 16) + 4], 16>;
        let sl2: shared<[u32; 512 * ((S + 13) / 16) + 4], 16>;
        let sl3: shared<[u32; 512 * ((S + 12) / 16) + 4], 16>;
        let sl4: shared<[u32; 512 * ((S + 11) / 16) + 4], 16>;
        let sl5: shared<[u32; 512 * ((S + 10) / 16) + 4], 16>;
        let sl6: shared<[u32; 512 * ((S + 9) / 16) + 4], 16>;
        let sl7: shared<[u32; 512 * ((S + 8) / 16) + 4], 16>;
        let sl8: shared<[u32; 512 * ((S + 7) / 16) + 4], 16>;
        let sl9: shared<[u32; 512 * ((S + 6) / 16) + 4], 16>;
        let sl10: shared<[u32; 512 * ((S + 5) / 16) + 4], 16>;
        let sl11: shared<[u32; 512 * ((S + 4) / 16) + 4], 16>;
        let sl12: shared<[u32; 512 * ((S + 3) / 16) + 4], 16>;
        let sl13: shared<[u32; 512 * ((S + 2) / 16) + 4], 16>;
        let sl14: shared<[u32; 512 * ((S + 1) / 16) + 4], 16>;
        let sl15: shared<[u32; 512 * ((S + 0) / 16) + 4], 16>;
        let marked: shared<[u32; 4], 16>;
        // The weights, which a launch reads once, leave L2 first, so that what the kernels after read again stays.
        let stream: b64;
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        let (c, h, i, lane, gi, tok, first, input, e, k, j, j2, words, total, step, sb, dw, src): (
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
            u32,
            u32,
        );
        let (past, inside, has): (pred, pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(h, tid.y);
        mov.u32(i, tid.z);
        mad.lo.u32(lane, h, 4, c);
        mad.lo.u32(lane, i, 8, lane);
        mad.lo.u32(gi, i, 2, h);
        mov.u32(first, ctaid.x);
        shl.b32(first, first, 3);
        mov.u32(tok, ctaid.y);
        mad.lo.u32(tok, tok, 8, gi);
        shl.b32(words, steps, 6);
        mul.lo.u32(total, rows, words);
        // A lane's copies of 4 words at e, e + 16, e + 32 and e + 48 of the matrix's reach e + 51: the last e may be is
        // 51 words before its end.
        setp.lt.u32(past, total, 52);
        if past {
            ret();
        }
        sub.u32(total, total, 51);
        // The block's input: the third from `third` on, the second from `second`, the first before. A block of no
        // token, or of an input past `x`, has nothing to do.
        setp.lt.u32(past, tokens, 1);
        if past {
            ret();
        }
        div.u32(j, first, second);
        min.u32(j, j, 1);
        div.u32(j2, first, third);
        min.u32(j2, j2, 1);
        setp.gt.u32(past, j, 1);
        if past {
            ret();
        }
        setp.gt.u32(past, j2, 1);
        if past {
            ret();
        }
        // Of `K = 1`, a tile of 16 rows that `keep` marks 0 has nothing to do: the first lane loads the mark, which the
        // others read of shared memory.
        if K == 1 {
            let (mark, t16, at_mark): (u32, u32, u32);
            let skip: pred;
            let at_k: u64;
            div.u32(t16, first, 16);
            setp.ge.u32(skip, t16, tiles);
            if skip {
                ret();
            }
            mov.u32(at_mark, marked);
            setp.ge.u32(skip, c, 1);
            if skip {
                bra(marked_it);
            }
            setp.ge.u32(skip, h, 1);
            if skip {
                bra(marked_it);
            }
            setp.ge.u32(skip, i, 1);
            if skip {
                bra(marked_it);
            }
            mad.wide.u32(at_k, t16, 4, keep);
            ld.global.nc.u32(mark, [at_k]);
            st.shared.u32([at_mark], mark);
            label(marked_it);
            bar.sync(0);
            ld.shared.u32(mark, [at_mark]);
            setp.eq.u32(skip, mark, 0);
            if skip {
                ret();
            }
        }
        add.u32(j, j, j2);
        mul.lo.u32(input, j, zx);
        setp.ge.u32(past, input, xs);
        if past {
            ret();
        }
        // The lane's pieces `i` and `i + 4` of 8 of each half of a step's row `c + 4 h`, a half's 128 bytes of a row 4
        // lanes', and their place in the stage, 32 bytes in a row, of piece p of row r of half q `1024 q + 256 (p % 4)
        // + 32 r + 16 (p / 4)` bytes on: where `ldmatrix` reads the same pieces of the same row, of lane `c + 4 h +
        // 8 i`.
        let (wofs, rofs, piece): (u32, u32, u32);
        mad.lo.u32(piece, h, 4, c);
        add.u32(src, first, piece);
        mad.lo.u32(wofs, i, 8, piece);
        shl.b32(wofs, wofs, 5);
        mov.u32(rofs, wofs);
        let e0: u32;
        mul.lo.u32(e0, src, words);
        mad.lo.u32(e0, i, 4, e0);
        // The lane's pairs of its token's, `bx` on, of the `2 xs` of `x`: of step s, `64 s + 4 u + c`, u to 16, two
        // sets of registers, a round's and the next's. A lane past the tokens loads another's, or none past `x`, and
        // writes none.
        let (bx, xs2, xe): (u32, u32, u32);
        let xf: [f32; 64];
        let b: [bf16x2; 32];
        shl.b32(xs2, xs, 1);
        for u in 0..64 {
            mov.f32(xf[u], 0.0);
        }
        // Rows `g + 8` of the first operand are 0, so that each `mma` takes its four registers as they are.
        for u in 0..32 {
            mov.b32(b[u], 0);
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
        // The first stages' copies.
        for slot in 0..S - 1 {
            mov.u32(step, slot as u32);
            if slot == 0 {
                mov.u32(sb, sl0);
            }
            if slot == 1 {
                mov.u32(sb, sl1);
            }
            if slot == 2 {
                mov.u32(sb, sl2);
            }
            if slot == 3 {
                mov.u32(sb, sl3);
            }
            if slot == 4 {
                mov.u32(sb, sl4);
            }
            if slot == 5 {
                mov.u32(sb, sl5);
            }
            if slot == 6 {
                mov.u32(sb, sl6);
            }
            if slot == 7 {
                mov.u32(sb, sl7);
            }
            if slot == 8 {
                mov.u32(sb, sl8);
            }
            if slot == 9 {
                mov.u32(sb, sl9);
            }
            if slot == 10 {
                mov.u32(sb, sl10);
            }
            if slot == 11 {
                mov.u32(sb, sl11);
            }
            if slot == 12 {
                mov.u32(sb, sl12);
            }
            if slot == 13 {
                mov.u32(sb, sl13);
            }
            if slot == 14 {
                mov.u32(sb, sl14);
            }
            if slot == 15 {
                mov.u32(sb, sl15);
            }
            add.u32(dw, sb, wofs);
            setp.ge.u32(past, step, steps);
            if past {
                bra(copied);
            }
            mad.lo.u32(e, step, 64, e0);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 4, w);
            if inside {
                cp.r#async.ca.shared.global.L2__cache_hint([dw], [at], 16, stream);
                cp.r#async.ca.shared.global.L2__cache_hint([dw + 16], [at + 64], 16, stream);
                cp.r#async.ca.shared.global.L2__cache_hint([dw + 1024], [at + 128], 16, stream);
                cp.r#async.ca.shared.global.L2__cache_hint([dw + 1040], [at + 192], 16, stream);
            }
            label(copied);
            cp.r#async.commit_group();
        }
        let acc: [f32; 4];
        for r in 0..4 {
            mov.f32(acc[r], 0.0);
        }
        let s: u32;
        let a: [bf16x2; 32];
        // A round past the last step loads no fragments, and its registers keep what they had.
        for u in 16..32 {
            mov.b32(a[u], 0);
        }
        mov.u32(s, 0);
        cp.r#async.wait_group((S - 2) as u32);
        bar.sync(0);
        mov.u32(sb, sl0);
        add.u32(dw, sb, rofs);
        for q in 0..2 {
            for m in 0..2 {
                let f = 8 * q + 4 * m;
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .shared
                    .b16((a[f], a[f + 1], a[f + 2], a[f + 3]), [dw + (1024 * q + 16 * m) as u32]);
            }
        }
        label(each_round);
        for st in 0..S {
            let (slot, next, cur) = ((st + S - 1) % S, (st + 1) % S, st % 2);
            let (ca, na, cf, nf) = (16 * cur, 16 - 16 * cur, 32 * cur, 32 - 32 * cur);
            setp.ge.u32(past, s, steps);
            if past {
                bra(leave);
            }
            bra(stay);
            // A thread leaves with none of its copies in flight: a wait of its own on each way out.
            label(leave);
            cp.r#async.wait_all();
            bra(chained);
            label(stay);
            // The stage of step s + 1 is in; every lane is past its loads of step s - 1, whose stage takes step
            // s + S - 1.
            cp.r#async.wait_group((S - 3) as u32);
            bar.sync(0);
            // The step's 8 products in a chain, of its floats rounded to BF16, and between each and the next a part of
            // the lanes' other work: the copies of step s + S - 1, of a step there is, and the floats and fragments of
            // step s + 1; `ldmatrix` loads those of the stage of step s + 1 even past the last, which no round uses.
            cvt.rn.bf16x2.f32(b[0], xf[cf + 1], xf[cf + 0]);
            cvt.rn.bf16x2.f32(b[2], xf[cf + 3], xf[cf + 2]);
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[0], b[1], b[2], b[3]),
                (a[ca + 0], a[ca + 1]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            add.u32(step, s, (S - 1) as u32);
            if slot == 0 {
                mov.u32(sb, sl0);
            }
            if slot == 1 {
                mov.u32(sb, sl1);
            }
            if slot == 2 {
                mov.u32(sb, sl2);
            }
            if slot == 3 {
                mov.u32(sb, sl3);
            }
            if slot == 4 {
                mov.u32(sb, sl4);
            }
            if slot == 5 {
                mov.u32(sb, sl5);
            }
            if slot == 6 {
                mov.u32(sb, sl6);
            }
            if slot == 7 {
                mov.u32(sb, sl7);
            }
            if slot == 8 {
                mov.u32(sb, sl8);
            }
            if slot == 9 {
                mov.u32(sb, sl9);
            }
            if slot == 10 {
                mov.u32(sb, sl10);
            }
            if slot == 11 {
                mov.u32(sb, sl11);
            }
            if slot == 12 {
                mov.u32(sb, sl12);
            }
            if slot == 13 {
                mov.u32(sb, sl13);
            }
            if slot == 14 {
                mov.u32(sb, sl14);
            }
            if slot == 15 {
                mov.u32(sb, sl15);
            }
            add.u32(dw, sb, wofs);
            setp.ge.u32(past, step, steps);
            if past {
                bra(copied);
            }
            mad.lo.u32(e, step, 64, e0);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 4, w);
            if inside {
                cp.r#async.ca.shared.global.L2__cache_hint([dw], [at], 16, stream);
                cp.r#async.ca.shared.global.L2__cache_hint([dw + 16], [at + 64], 16, stream);
                cp.r#async.ca.shared.global.L2__cache_hint([dw + 1024], [at + 128], 16, stream);
                cp.r#async.ca.shared.global.L2__cache_hint([dw + 1040], [at + 192], 16, stream);
            }
            label(copied);
            cp.r#async.commit_group();
            cvt.rn.bf16x2.f32(b[4], xf[cf + 5], xf[cf + 4]);
            cvt.rn.bf16x2.f32(b[6], xf[cf + 7], xf[cf + 6]);
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[4], b[5], b[6], b[7]),
                (a[ca + 2], a[ca + 3]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            add.u32(k, s, 1);
            mad.lo.u32(e, k, 64, bx);
            add.u32(xe, e, 60);
            setp.lt.u32(has, xe, xs2);
            mad.wide.u32(at, e, 8, x);
            if next == 0 {
                mov.u32(sb, sl0);
            }
            if next == 1 {
                mov.u32(sb, sl1);
            }
            if next == 2 {
                mov.u32(sb, sl2);
            }
            if next == 3 {
                mov.u32(sb, sl3);
            }
            if next == 4 {
                mov.u32(sb, sl4);
            }
            if next == 5 {
                mov.u32(sb, sl5);
            }
            if next == 6 {
                mov.u32(sb, sl6);
            }
            if next == 7 {
                mov.u32(sb, sl7);
            }
            if next == 8 {
                mov.u32(sb, sl8);
            }
            if next == 9 {
                mov.u32(sb, sl9);
            }
            if next == 10 {
                mov.u32(sb, sl10);
            }
            if next == 11 {
                mov.u32(sb, sl11);
            }
            if next == 12 {
                mov.u32(sb, sl12);
            }
            if next == 13 {
                mov.u32(sb, sl13);
            }
            if next == 14 {
                mov.u32(sb, sl14);
            }
            if next == 15 {
                mov.u32(sb, sl15);
            }
            add.u32(dw, sb, rofs);
            cvt.rn.bf16x2.f32(b[8], xf[cf + 9], xf[cf + 8]);
            cvt.rn.bf16x2.f32(b[10], xf[cf + 11], xf[cf + 10]);
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[8], b[9], b[10], b[11]),
                (a[ca + 4], a[ca + 5]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            for u in 0..8 {
                if has {
                    ld.global.nc.v2.f32((xf[nf + 2 * u], xf[nf + 2 * u + 1]), [at + (32 * u) as i32]);
                }
            }
            cvt.rn.bf16x2.f32(b[12], xf[cf + 13], xf[cf + 12]);
            cvt.rn.bf16x2.f32(b[14], xf[cf + 15], xf[cf + 14]);
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[12], b[13], b[14], b[15]),
                (a[ca + 6], a[ca + 7]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            for u in 8..16 {
                if has {
                    ld.global.nc.v2.f32((xf[nf + 2 * u], xf[nf + 2 * u + 1]), [at + (32 * u) as i32]);
                }
            }
            cvt.rn.bf16x2.f32(b[16], xf[cf + 17], xf[cf + 16]);
            cvt.rn.bf16x2.f32(b[18], xf[cf + 19], xf[cf + 18]);
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[16], b[17], b[18], b[19]),
                (a[ca + 8], a[ca + 9]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            for m in 0..2 {
                let f = na + 0 + 4 * m;
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .shared
                    .b16((a[f], a[f + 1], a[f + 2], a[f + 3]), [dw + (0 + 16 * m) as u32]);
            }
            cvt.rn.bf16x2.f32(b[20], xf[cf + 21], xf[cf + 20]);
            cvt.rn.bf16x2.f32(b[22], xf[cf + 23], xf[cf + 22]);
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[20], b[21], b[22], b[23]),
                (a[ca + 10], a[ca + 11]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            for m in 0..2 {
                let f = na + 8 + 4 * m;
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .shared
                    .b16((a[f], a[f + 1], a[f + 2], a[f + 3]), [dw + (1024 + 16 * m) as u32]);
            }
            cvt.rn.bf16x2.f32(b[24], xf[cf + 25], xf[cf + 24]);
            cvt.rn.bf16x2.f32(b[26], xf[cf + 27], xf[cf + 26]);
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[24], b[25], b[26], b[27]),
                (a[ca + 12], a[ca + 13]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            cvt.rn.bf16x2.f32(b[28], xf[cf + 29], xf[cf + 28]);
            cvt.rn.bf16x2.f32(b[30], xf[cf + 31], xf[cf + 30]);
            mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                (acc[0], acc[1], acc[2], acc[3]),
                (b[28], b[29], b[30], b[31]),
                (a[ca + 14], a[ca + 15]),
                (acc[0], acc[1], acc[2], acc[3]),
            );
            add.u32(s, s, 1);
        }
        bra(each_round);
        label(chained);
        // Lane `c + 4 g` has token g's sums of rows `2 c` and `2 c + 1`.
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
        mad.lo.u32(e, c, 2, first);
        setp.ge.u32(past, e, rows);
        if past {
            ret();
        }
        let (pairs, two): (u32, u32);
        shl.b32(two, ty, 1);
        mov.u32(pairs, ctaid.x);
        mad.lo.u32(pairs, pairs, 4, c);
        setp.ge.u32(past, pairs, two);
        if past {
            ret();
        }
        mad.lo.u32(e, tok, two, pairs);
        shl.b32(two, ys, 1);
        setp.ge.u32(past, e, two);
        if past {
            ret();
        }
        mad.wide.u32(at, e, 8, y);
        st.global.v2.f32([at], (acc[0], acc[1]));
    }
}

#[cfg(test)]
mod tests {
    use kernite_cuda::{Cuda, Grid};

    use super::kernels::Kernels;

    /// Values from `-a` to `a`, of many exponents, by a hash of `i`.
    fn value(i: usize, a: f32) -> f32 {
        let mut h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5851_f42d_4c95_7f2d;
        h ^= h >> 31;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 29;
        let unit = (h >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
        unit * a * [1.0, 0.03, 7.0, 0.5][(h & 3) as usize]
    }

    /// `rows` rows of `k` BF16 values, two a word, the first in the low half.
    fn weights(rows: usize, k: usize, seed: usize) -> Vec<u32> {
        (0..rows * k / 2)
            .map(|i| {
                (value(2 * i + seed, 0.1).to_bits() >> 16) | (value(2 * i + 1 + seed, 0.1).to_bits() & 0xffff_0000)
            })
            .collect()
    }

    /// The instances of one input of `k` values a token, with their grids: of P = 0, or of P = 1 normed by `g`; T 0 of
    /// `token`, 2 of `tokens`, and 3 and 4 of them of a `keep`.
    fn product(
        k: &Kernels,
        (p, t, s): (usize, usize, usize),
        (w, x, g): (&kernite_cuda::Buffer<u32>, &kernite_cuda::Buffer<f32>, &kernite_cuda::Buffer<f32>),
        keep: Option<&kernite_cuda::Buffer<u32>>,
        y: &mut kernite_cuda::Buffer<f32>,
        (rows, values, tokens): (usize, usize, usize),
        (second, third, inputs): (u32, u32, usize),
    ) {
        let grid = match (t, s) {
            (0 | 3, _) => Grid::of([tokens, rows / 8, 1], [4, 2, 4]),
            (2 | 4, _) => Grid::of([rows / 8, tokens.div_ceil(8), 1], [4, 2, 4]),
            _ => unreachable!(),
        };
        let (keep, kt) = match keep {
            Some(keep) => (keep, (rows / 16) as u32),
            None => (w, 0),
        };
        let (steps, eps) = ((values / 64) as u32, 1e-6_f32);
        let (zx, xs, zg, gs) = (
            (values / 4) as u32,
            (tokens * inputs * values / 4) as u32,
            (values / 4) as u32,
            (inputs * values / 4) as u32,
        );
        let (tx, ty, ys, n) =
            ((inputs * values / 4) as u32, (rows / 4) as u32, (tokens * rows / 4) as u32, tokens as u32);
        let r = rows as u32;
        match (p, t, s) {
            (0, 0, 8) => k.token::<0, 8, 0>(
                grid,
                w,
                x,
                g,
                y,
                r,
                steps / 2,
                eps,
                second,
                third,
                zx,
                xs,
                zg,
                gs,
                tx,
                ty,
                ys,
                n,
                keep,
                kt,
            ),
            (1, 0, 8) => k.token::<1, 8, 0>(
                grid,
                w,
                x,
                g,
                y,
                r,
                steps / 2,
                eps,
                second,
                third,
                zx,
                xs,
                zg,
                gs,
                tx,
                ty,
                ys,
                n,
                keep,
                kt,
            ),
            (0, 0, 4) => k.token::<0, 4, 0>(
                grid,
                w,
                x,
                g,
                y,
                r,
                steps / 2,
                eps,
                second,
                third,
                zx,
                xs,
                zg,
                gs,
                tx,
                ty,
                ys,
                n,
                keep,
                kt,
            ),
            (1, 0, 4) => k.token::<1, 4, 0>(
                grid,
                w,
                x,
                g,
                y,
                r,
                steps / 2,
                eps,
                second,
                third,
                zx,
                xs,
                zg,
                gs,
                tx,
                ty,
                ys,
                n,
                keep,
                kt,
            ),
            (1, 3, 4) => k.token::<1, 4, 1>(
                grid,
                w,
                x,
                g,
                y,
                r,
                steps / 2,
                eps,
                second,
                third,
                zx,
                xs,
                zg,
                gs,
                tx,
                ty,
                ys,
                n,
                keep,
                kt,
            ),
            (0, 2, 4) => k.tokens::<4, 0>(grid, w, x, y, r, steps / 2, second, third, zx, xs, tx, ty, ys, n, keep, kt),
            (0, 2, 8) => k.tokens::<8, 0>(grid, w, x, y, r, steps / 2, second, third, zx, xs, tx, ty, ys, n, keep, kt),
            (0, 4, 4) => k.tokens::<4, 1>(grid, w, x, y, r, steps / 2, second, third, zx, xs, tx, ty, ys, n, keep, kt),
            _ => unreachable!(),
        }
        .unwrap();
    }

    /// The instances that [`product`] takes, `(T, S)`: of `token`, T = 0, and of `tokens`, T = 2, of S stages.
    const INSTANCES: [(usize, usize); 4] = [(0, 4), (0, 8), (2, 4), (2, 8)];

    /// The products of 11 tokens of 128 to 3072 values, of P = 1 2304 at most, of 3 inputs of 128 rows, each instance:
    /// each sum the same, bit for bit, as kernite-dense's `gemm_shared` of the input's rows, of the input; and of P =
    /// 1, of it as `norm` norms it by its weights. Of a `keep`, the tiles it marks 0 are not written. And `norm` of
    /// each token alone is the same as of the 11. It runs where a GPU is.
    #[test]
    fn products_sum_as_gemm_shared_does() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let dense = kernite_dense::kernels::Kernels::load(&cuda).unwrap();
        for values in [128usize, 256, 384, 640, 2304, 3072] {
            sums_as_gemm_shared_do(&cuda, &k, &dense, values);
        }
    }

    /// Of inputs of `values` each, as [`products_sum_as_gemm_shared_does`] says.
    fn sums_as_gemm_shared_do(cuda: &Cuda, k: &Kernels, dense: &kernite_dense::kernels::Kernels, values: usize) {
        let (tokens, part) = (11usize, 128usize);
        let rows = 3 * part;
        let w = weights(rows, values, 17);
        let x: Vec<f32> = (0..tokens * 3 * values).map(|i| value(i + 5, 3.0)).collect();
        let g: Vec<f32> = (0..3 * values).map(|i| 1.0 + value(i + 91, 0.5)).collect();
        let (wb, xb, gb) = (cuda.upload(&w).unwrap(), cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
        // Of each input j, its rows and its tokens' values, as they are and normed.
        let mut want = [vec![0.0f32; tokens * rows], vec![0.0f32; tokens * rows]];
        for j in 0..3 {
            let wj = cuda.upload(&w[j * part * values / 2..(j + 1) * part * values / 2]).unwrap();
            let xj: Vec<f32> =
                (0..tokens).flat_map(|t| x[(3 * t + j) * values..(3 * t + j + 1) * values].to_vec()).collect();
            let xj = cuda.upload(&xj).unwrap();
            let gj = cuda.upload(&g[j * values..(j + 1) * values]).unwrap();
            let mut normed = cuda.upload(&vec![f32::NAN; tokens * values]).unwrap();
            k.norm(
                Grid::of([tokens, 1, 1], [32, 1, 1]),
                &xj,
                &gj,
                &mut normed,
                (values / 4) as u32,
                tokens as u32,
                1e-6,
            )
            .unwrap();
            let normed_all = normed.read().unwrap();
            for t in 0..tokens {
                let one = cuda.upload(&x[(3 * t + j) * values..(3 * t + j + 1) * values]).unwrap();
                let mut alone = cuda.upload(&vec![f32::NAN; values]).unwrap();
                k.norm(Grid::of([1, 1, 1], [32, 1, 1]), &one, &gj, &mut alone, (values / 4) as u32, 1, 1e-6).unwrap();
                let alone = alone.read().unwrap();
                assert!(
                    alone.iter().zip(&normed_all[t * values..]).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "norm of token {t} of input {j} alone"
                );
            }
            for (p, input) in [&xj, &normed].into_iter().enumerate() {
                let mut y = cuda.upload(&vec![f32::NAN; tokens * part]).unwrap();
                let grid = Grid::of([part.div_ceil(128), tokens.div_ceil(128), 1], [4, 8, 8]).with_shared(49728);
                dense
                    .gemm_shared(grid, &wj, input, &mut y, (part / 4) as u32, (values / 8) as u32, tokens as u32)
                    .unwrap();
                let y = y.read().unwrap();
                for t in 0..tokens {
                    want[p][t * rows + j * part..t * rows + (j + 1) * part]
                        .copy_from_slice(&y[t * part..(t + 1) * part]);
                }
            }
        }
        for (p, want) in want.iter().enumerate() {
            for (t, s) in INSTANCES.into_iter().filter(|&(t, _)| p == 0 || (t != 2 && values <= 2304)) {
                let mut y = cuda.upload(&vec![f32::NAN; tokens * rows]).unwrap();
                product(
                    k,
                    (p, t, s),
                    (&wb, &xb, &gb),
                    None,
                    &mut y,
                    (rows, values, tokens),
                    (part as u32, 2 * part as u32, 3),
                );
                let y = y.read().unwrap();
                for (i, (a, b)) in y.iter().zip(want).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{values} values, P {p}, T {t}, S {s}: token {}, row {}: {a} {b}",
                        i / rows,
                        i % rows
                    );
                }
            }
        }
        // Of a mark of each tile of 16 rows, those marked 0 are not written, and the others as they are of all.
        let marks: Vec<u32> = (0..rows / 16).map(|i| u32::from(i % 3 != 1)).collect();
        let kb = cuda.upload(&marks).unwrap();
        for (p, t) in [(1, 3), (0, 4)].into_iter().filter(|&(p, _)| p == 0 || values <= 2304) {
            let mut y = cuda.upload(&vec![f32::NAN; tokens * rows]).unwrap();
            let (wb, xb, gb, kb) = (&wb, &xb, &gb, Some(&kb));
            product(k, (p, t, 4), (wb, xb, gb), kb, &mut y, (rows, values, tokens), (part as u32, 2 * part as u32, 3));
            let y = y.read().unwrap();
            for (i, (a, b)) in y.iter().zip(&want[p]).enumerate() {
                let kept = marks[i % rows / 16] == 1;
                assert!(if kept { a.to_bits() == b.to_bits() } else { a.is_nan() }, "P {p}, T {t}: {i}: {a} {b}");
            }
        }
    }

    /// The engine's decode products, of 1 and 8 tokens, 300 times each of the instances and of kernite-dense's kernels
    /// that they take the place of, for a profiler to time: q, k and v's of a layer of full attention, normed and not,
    /// o's, the router's.
    #[test]
    #[ignore = "a bench, for nsys"]
    fn products_bench() {
        let cuda = Cuda::new().unwrap();
        let k = Kernels::load(&cuda).unwrap();
        let dense = kernite_dense::kernels::Kernels::load(&cuda).unwrap();
        let shapes = [(8608usize, 2304usize, 1usize), (8608, 2304, 0), (2304, 3072, 0), (128, 2304, 1), (128, 2304, 0)];
        for ((rows, values, p), tokens) in shapes.into_iter().flat_map(|shape| [1, 8].map(|n| (shape, n))) {
            // Copies of the weights, 240 MB of them, a launch each in turn: L2 holds none that a launch reads.
            let copies = (240 << 20) / (rows * values * 2);
            let mut launch = 0;
            let ws: Vec<_> = (0..copies).map(|c| cuda.upload(&weights(rows, values, 3 + c)).unwrap()).collect();
            let xb = cuda.upload(&(0..tokens * values).map(|i| value(i, 2.0)).collect::<Vec<_>>()).unwrap();
            let gb = cuda.upload(&(0..tokens * values).map(|i| 1.0 + value(i, 0.5)).collect::<Vec<_>>()).unwrap();
            let mut y = cuda.upload(&vec![0.0f32; tokens * rows]).unwrap();
            for _ in 0..300 {
                let kinds: &[(usize, usize)] = match (p, tokens) {
                    (1, 1) => &[(0, 4), (0, 8)],
                    (1, _) => &[],
                    (_, 1) => &[(0, 4), (0, 8), (2, 4), (2, 8)],
                    _ => &[(2, 4), (2, 8)],
                };
                for &(t, s) in kinds {
                    launch += 1;
                    product(
                        &k,
                        (p, t, s),
                        (&ws[launch % copies], &xb, &gb),
                        None,
                        &mut y,
                        (rows, values, tokens),
                        (u32::MAX, u32::MAX, 1),
                    );
                }
                launch += 1;
                let wb = &ws[launch % copies];
                let (r, q, xs, gs) = (rows as u32, (values / 8) as u32, (values / 8) as u32, (values / 8) as u32);
                let (one, ty, n) = (u32::MAX, rows as u32, tokens as u32);
                if rows >= 256 {
                    let b = Grid::of([rows.div_ceil(16), 1, 1], [4, 8, 8]);
                    match p {
                        0 => dense.gemv_mma::<8, 0, 0>(
                            b, wb, &xb, &xb, &gb, &mut y, r, q, 1e-6, 0, 0, xs, 0, 1, one, one, 0, gs, q, q, ty, n, wb,
                        ),
                        _ => dense.gemv_mma::<8, 1, 0>(
                            b, wb, &xb, &xb, &gb, &mut y, r, q, 1e-6, 0, 0, xs, 0, 1, one, one, 0, gs, q, q, ty, n, wb,
                        ),
                    }
                    .unwrap();
                } else {
                    let b = Grid::of([tokens, rows.div_ceil(4), 1], [32 * values.div_ceil(256).clamp(1, 16), 1, 1]);
                    dense
                        .gemv::<4, 1>(
                            b, wb, &xb, &xb, &gb, &mut y, r, q, 1e-6, 0, 0, xs, 0, 1, one, one, 0, gs, q, q, ty, n,
                        )
                        .unwrap();
                }
            }
            cuda.sync().unwrap();
        }
    }

    /// `norm` of rows of 64 to 3072 floats is `ik_model::reference::norm`'s, bit for bit, the norm that the module
    /// says, and within 1e-5 of an f64's. It runs where a GPU is.
    #[test]
    fn norm_of_rows_of_any_width_is_the_references_bit_for_bit() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        for n in [64usize, 128, 192, 2304, 3072] {
            let tokens = 5;
            let x: Vec<f32> = (0..tokens * n).map(|i| value(i + 3, 2.0)).collect();
            let g: Vec<f32> = (0..n).map(|i| 1.0 + value(i + 77, 0.5)).collect();
            let (xb, gb) = (cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
            let mut y = cuda.upload(&vec![f32::NAN; tokens * n]).unwrap();
            k.norm(Grid::of([tokens, 1, 1], [32, 1, 1]), &xb, &gb, &mut y, (n / 4) as u32, tokens as u32, 1e-6)
                .unwrap();
            let y = y.read().unwrap();
            for t in 0..tokens {
                let row = &x[t * n..(t + 1) * n];
                let exact = ik_model::reference::norm(row, &g, 1e-6);
                let ms = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n as f64;
                let inv = 1.0 / (ms + 1e-6).sqrt();
                for j in 0..n {
                    let got = y[t * n + j];
                    assert_eq!(got.to_bits(), exact[j].to_bits(), "n {n}, token {t}, {j}: {got} {}", exact[j]);
                    let want = f64::from(row[j]) * inv * f64::from(g[j]);
                    let off = (f64::from(got) - want).abs();
                    assert!(off <= 1e-5 * want.abs().max(1.0), "n {n}, token {t}, {j}: {got} {want}");
                }
            }
        }
    }

    /// `pack_normed` writes what `pack_tokens` packs of what `norm` writes, bit for bit, the zeros past a row and past
    /// the last token too: of rows shorter than a round and of many, of tokens of one panel and of three, among them a
    /// row of zeros, a row as small as `eps` and smaller, and a row with a NaN. It runs where a GPU is.
    #[test]
    fn pack_normed_packs_what_norm_writes_bit_for_bit() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let (k, many) = (Kernels::load(&cuda).unwrap(), kernite_dense::packed::kernels::Kernels::load(&cuda).unwrap());
        for (n, tokens) in [(128, 1), (2304, 7), (2304, 300), (3072, 129)] {
            let mut x: Vec<f32> = (0..tokens * n).map(|i| value(i, 3.0)).collect();
            for (t, by) in [(1, 0.0), (2, 1e-12), (3, 1e-30), (4, 1e18)] {
                x.iter_mut().skip(t * n).take(n).for_each(|x| *x *= by);
            }
            if let Some(x) = x.get_mut(5 * n + 77) {
                *x = f32::NAN;
            }
            let g: Vec<f32> = (0..n).map(|i| 1.0 + value(i, 0.2)).collect();
            let (x, g) = (cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
            let (rounds, panels, eps) = (n.div_ceil(192), tokens.div_ceil(128), 1e-6);
            let blocks = [16, 8, panels];
            let grid = Grid::of(blocks, [12 * rounds, 2, 1]);
            let own = Grid::of(blocks, [32, (12 * rounds).div_ceil(32), 2]);
            let room = || {
                let (words, scales) = (vec![7u32; panels * rounds * 12288], vec![7f32; panels * 128]);
                (cuda.upload(&words).unwrap(), cuda.upload(&scales).unwrap())
            };
            let ((mut want, mut scales), (mut got, mut mine)) = (room(), room());
            let mut y = cuda.alloc::<f32>(tokens * n).unwrap();
            let [runs, rounds, tokens] = [n / 8, rounds, tokens].map(|n| n as u32);
            k.norm(Grid::of([tokens as usize, 1, 1], [32, 1, 1]), &x, &g, &mut y, runs * 2, tokens, eps).unwrap();
            many.pack_tokens(grid, &y, &mut want, &mut scales, runs, rounds, tokens).unwrap();
            k.pack_normed(own, &x, &g, &mut got, &mut mine, runs, rounds, tokens, eps).unwrap();
            assert_eq!(got.read().unwrap(), want.read().unwrap(), "{tokens} rows of {n}");
            let bits = |x: Vec<f32>| x.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(mine.read().unwrap()), bits(scales.read().unwrap()), "the scales of {tokens} rows of {n}");
        }
    }

    /// How long `norm` and `pack_tokens` take of 4096 rows of 2304, and `pack_normed`.
    #[test]
    #[ignore = "a measurement, for a GPU with no other work"]
    fn bench_of_pack_normed() {
        let cuda = Cuda::new().unwrap();
        let (k, many) = (Kernels::load(&cuda).unwrap(), kernite_dense::packed::kernels::Kernels::load(&cuda).unwrap());
        let (n, tokens) = (2304usize, 4096usize);
        let x = cuda.upload(&(0..tokens * n).map(|i| value(i, 3.0)).collect::<Vec<_>>()).unwrap();
        let g = cuda.upload(&vec![1.5f32; n]).unwrap();
        let (mut y, mut packed) = (cuda.alloc::<f32>(tokens * n).unwrap(), cuda.alloc::<u32>(32 * 12 * 12288).unwrap());
        let mut scales = cuda.alloc::<f32>(tokens).unwrap();
        let grid = Grid::of([16, 8, 32], [144, 2, 1]);
        for name in ["norm, pack_tokens", "pack_normed"] {
            let mut best = f64::MAX;
            for _ in 0..20 {
                cuda.sync().unwrap();
                let start = std::time::Instant::now();
                if name == "pack_normed" {
                    k.pack_normed(
                        Grid::of([16, 8, 32], [32, 5, 2]),
                        &x,
                        &g,
                        &mut packed,
                        &mut scales,
                        288,
                        12,
                        4096,
                        1e-6,
                    )
                    .unwrap();
                } else {
                    k.norm(Grid::of([tokens, 1, 1], [32, 1, 1]), &x, &g, &mut y, 576, 4096, 1e-6).unwrap();
                    many.pack_tokens(grid, &y, &mut packed, &mut scales, 288, 12, 4096).unwrap();
                }
                cuda.sync().unwrap();
                best = best.min(start.elapsed().as_secs_f64());
            }
            eprintln!("{name}: {:.0} us", best * 1e6);
        }
    }
}
