//! The routed experts of a step. The router picks each token's 8 experts; the GPU works out those that its cache holds,
//! where a layer's `table` `[128]` gives each expert's slot, or a number not below the slots' where it has none, and
//! the CPU the others, which the last kernel adds in.
//!
//! A slot holds an expert's matrix, its codes in one bank and its scales in another. NVFP4: a run of 16 bytes has 32
//! codes of E2M1, element `2j` in the low nibble of byte `j`, and its two E4M3 scales, of 16 codes each, are a `u16` of
//! the scales' bank; the expert's factor is `amax / denominator`. The slot holds the step of 64 values of 8 rows
//! together, [`nvfp4_run`], and gate and up rows as [`nvfp4_row`] says, so that a tensor core's tile of 16 rows has 8
//! pairs' gates and ups, and its step is 4 whole lines of memory, as [`tile_nvfp4`] lays out the checkpoint's. MXFP8:
//! as the checkpoint has it, `[slots][rows][.]`, a run of 16 bytes 16 codes of E4M3, and two runs share a UE8M0 scale,
//! `2^(s - 127)`, a byte of the scales' bank.
//!
//! A token's products of NVFP4 are `ik_model::numerics`' bit for bit: its input, or an expert's activations,
//! quantized as the checkpoint's training quantized them, [`quantize_block`], and each row's product the exact sum of
//! its blocks' terms, whole numbers of 2^-20 in an i64, rounded to an f32 once, which is the same in any order, so that
//! lanes and warps share a row's blocks as they will. A quantized row is the doubled values of its codes, a signed
//! byte each, `[k / 4]` words; a byte of each block of 16, its scale's whole mantissa `m` and exponent `x`, `m | x <<
//! 4` of value `m 2^(x - 9)`; and the row's global scale.
//!
//! A step's warp works out 8 rows of one of the token's experts, whose bytes are all it reads of memory once the input
//! a run needs, 32 floats or 32 bytes quantized, is in L1: each kernel says how its lanes share the rows and runs, and
//! trade the sums of a row until one lane has it, which it writes.

#[kernite_macros::kernels]
pub mod kernels {
    /// The sum of `v` over the 32 lanes of the warp, into each lane's `v`.
    fn warp_sum(v: f32) {
        let w: f32;
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(w, v, half, 31, 0xffffffff);
            add.rn.f32(v, v, w);
        }
    }

    /// `tanh(v)`, into `v`: `(1 - e) / (1 + e)` of `e = exp(-2 |v|)`, with the sign of `v`.
    fn tanh(v: f32) {
        let (a, e, d): (f32, f32, f32);
        abs.f32(a, v);
        mul.rn.f32(a, a, -2.885_39);
        ex2.approx.f32(e, a);
        mov.f32(d, 1.0);
        sub.rn.f32(d, d, e);
        add.rn.f32(e, e, 1.0);
        div.rn.f32(d, d, e);
        copysign.f32(v, v, d);
    }

    /// `1 / (1 + exp(-x))`, into `y`.
    fn sigmoid(y: f32, x: f32) {
        mul.rn.f32(y, x, -1.442_695);
        ex2.approx.f32(y, y);
        add.rn.f32(y, y, 1.0);
        rcp.rn.f32(y, y);
    }

    /// Of round `q`, runs `8 q` to `8 q + 7` of `quads`, a multiple of 8, of token `token`'s input `x` and its weights
    /// `g`, into `xn` and `gn`; of a round past the runs, or where `none`, none.
    fn fetch(x: u64, g: u64, token: u32, quads: u32, q: u32, none: pred, xn: [f32; 32], gn: [f32; 32]) {
        let (first, run, e): (u32, u32, u32);
        let past: pred;
        let (at, at_g): (u64, u64);
        for r in 0..8 {
            for u in 0..4 {
                mov.f32(xn[4 * r + u], 0.0);
                mov.f32(gn[4 * r + u], 1.0);
            }
        }
        if none {
            bra(fetched);
        }
        setp.ge.u32(past, q, quads);
        if past {
            bra(fetched);
        }
        mad.lo.u32(first, q, 8, 8);
        setp.gt.u32(past, first, quads);
        if past {
            bra(fetched);
        }
        for r in 0..8 {
            mad.lo.u32(run, q, 8, r as u32);
            mad.lo.u32(e, token, quads, run);
            mad.wide.u32(at, e, 16, x);
            mad.wide.u32(at_g, run, 16, g);
            ld.global.nc.v4.f32((xn[4 * r], xn[4 * r + 1], xn[4 * r + 2], xn[4 * r + 3]), [at]);
            ld.global.nc.v4.f32((gn[4 * r], gn[4 * r + 1], gn[4 * r + 2], gn[4 * r + 3]), [at_g]);
        }
        label(fetched);
    }

    /// Block `j` of 16 values of token `token`'s input `x`, of `blocks` a token, normed as [`route`] norms it, `x f g`
    /// of its weights `g`, into `v`.
    fn normed(v: [f32; 16], x: u64, g: u64, token: u32, blocks: u32, j: u32, f: f32) {
        let e: u32;
        let (at, at_g): (u64, u64);
        let gv: [f32; 16];
        mad.lo.u32(e, token, blocks, j);
        mad.wide.u32(at, e, 64, x);
        mad.wide.u32(at_g, j, 64, g);
        for u in 0..4 {
            ld.global.nc.v4.f32((v[4 * u], v[4 * u + 1], v[4 * u + 2], v[4 * u + 3]), [at + 16 * u as i32]);
            ld.global.nc.v4.f32((gv[4 * u], gv[4 * u + 1], gv[4 * u + 2], gv[4 * u + 3]), [at_g + 16 * u as i32]);
        }
        for i in 0..16 {
            mul.rn.f32(v[i], v[i], f);
            mul.rn.f32(v[i], v[i], gv[i]);
        }
    }

    /// The 8 experts of token `ctaid.y` of `tokens`, by a block of 128, a thread an expert: those of the largest
    /// sigmoid of their logit plus their bias, a tie going to the lower index, in that order, into `ids` `[tokens][8]`;
    /// their sigmoids over the 8's sum, times `scale`, into `wts`; and their slots of `held` `[128]`, `u32::MAX` of one
    /// that has none, into `places`. The first two into `ids_h` and `wts_h` too; and where `lays` is not 0, the
    /// token's input to the experts, `x / sqrt(mean(x²) + eps) g` of its `quads` runs of 4 floats of `x`, a multiple
    /// of 8, into `x_n`; into `x_h` too, memory that the host reads, where one of the 8 has no slot, for the experts
    /// that the CPUs have; and quantized, [`quantize_block`], into `codes`, `scales` and `gs`, as [`quantize_nvfp4`]
    /// writes a row of `blocks`, `quads / 4`, for [`nvfp4`]. Of a batch, whose input the caller norms and [`to_host`]
    /// sends to the host, it reads none of `x` and writes none of those: of 2048 tokens, it took 88 us where it copied
    /// the input normed already into `x_n` and again.
    ///
    /// A thread loads its expert's logit, bias and slot and its first round of runs before anything else, so that it
    /// waits for them all at once. It counts the keys before its own, and then finds the expert of its rank, 4 words of
    /// shared memory a load, in code with no loop, so that its loads do not wait for each other; the first 8 lanes
    /// trade the 8's sigmoids.
    pub extern "ptx-kernel" fn route(
        logits: *const f32,
        bias: *const f32,
        held: *const u32,
        x: *const f32,
        g: *const f32,
        ids: *mut u32,
        wts: *mut f32,
        places: *mut u32,
        x_n: *mut f32,
        x_h: *mut f32,
        codes: *mut u32,
        scales: *mut u8,
        gs: *mut f32,
        ids_h: *mut u32,
        wts_h: *mut f32,
        tokens: u32,
        quads: u32,
        blocks: u32,
        scale: f32,
        eps: f32,
        lays: u32,
    ) {
        // Keys at 0, sigmoids at 512, ranks at 1024, slots at 1536; and each thread's sum of squares.
        let words: shared<[u32; 512], 16>;
        let squares: shared<[f32; 128]>;
        let (t, token, e, rank, id, base, mine): (u32, u32, u32, u32, u32, u32, u32);
        let (l, b, sig, key, s, sum, got): (f32, f32, f32, f32, f32, f32, f32);
        let (past, inside, more, tie): (pred, pred, pred, pred);
        let at: u64;
        mov.u32(t, tid.x);
        mov.u32(token, ctaid.y);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        // What the thread loads, first, so that it waits for all at once: its expert's logit, bias and slot, and its
        // first round of runs of the input, below.
        let slot: u32;
        setp.lt.u32(inside, t, 128);
        mov.f32(l, 0.0);
        mov.f32(b, f32::NEG_INFINITY);
        mov.u32(slot, 0);
        mad.lo.u32(e, token, 128, t);
        mad.wide.u32(at, e, 4, logits);
        if inside {
            ld.global.nc.f32(l, [at]);
        }
        mad.wide.u32(at, t, 4, bias);
        if inside {
            ld.global.nc.f32(b, [at]);
        }
        mad.wide.u32(at, t, 4, held);
        if inside {
            ld.global.nc.u32(slot, [at]);
        }
        let (xn, gn): ([f32; 32], [f32; 32]);
        let q: u32;
        // Of a batch, none of the input: not its first round, its squares or its copies.
        let none: pred;
        setp.eq.u32(none, lays, 0);
        mov.u32(q, t);
        fetch(x, g, token, quads, q, none, xn, gn);
        // The token's input normed, its squares summed 4 values at a time, `ntid.x` apart, as kernite-dense's
        // `rms_norm` sums them, 16 a round, whose loads the thread makes before it takes any; then runs of 4 floats, 8
        // a round, `8 q` to `8 q + 7` of each thread's `q`, `tid.x` and every `ntid.x` after, of `quads` a multiple of
        // 8.
        let (size, n, i): (u32, u32, u32);
        let run: [f32; 16];
        let (ss, f, v): (f32, f32, f32);
        mov.u32(size, ntid.x);
        shl.b32(n, quads, 2);
        mov.f32(ss, 0.0);
        mov.u32(i, t);
        if none {
            bra(squared);
        }
        label(squaring);
        setp.ge.u32(past, i, n);
        if past {
            bra(squared);
        }
        for u in 0..16 {
            let (j, has): (u32, pred);
            mad.lo.u32(j, size, u as u32, i);
            setp.lt.u32(has, j, n);
            mad.lo.u32(e, token, n, j);
            mad.wide.u32(at, e, 4, x);
            mov.f32(run[u], 0.0);
            if has {
                ld.global.nc.f32(run[u], [at]);
            }
        }
        for u in 0..16 {
            fma.rn.f32(ss, run[u], run[u], ss);
        }
        mad.lo.u32(i, size, 16, i);
        bra(squaring);
        label(squared);
        warp_sum(ss);
        mov.u32(base, squares);
        setp.ge.u32(past, t, 128);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], ss);
        label(stored);
        bar.sync(0);
        mov.f32(ss, 0.0);
        for w in 0..4 {
            ld.shared.f32(v, [base + 128 * w]);
            add.rn.f32(ss, ss, v);
        }
        cvt.rn.f32.u32(f, n);
        div.rn.f32(ss, ss, f);
        add.rn.f32(ss, ss, eps);
        sqrt.rn.f32(ss, ss);
        rcp.rn.f32(f, ss);
        sigmoid(sig, l);
        add.rn.f32(key, sig, b);
        mov.u32(base, words);
        mad.lo.u32(mine, t, 4, base);
        setp.ge.u32(past, t, 128);
        if past {
            bra(keyed);
        }
        st.shared.f32([mine], key);
        st.shared.f32([mine + 512], sig);
        label(keyed);
        bar.sync(0);
        // The rank of the thread's expert: how many come before it, greater, or equal and of a lower index.
        let ranks: [u32; 4];
        for u in 0..4 {
            mov.u32(ranks[u], 0);
        }
        for j in 0..32 {
            let other: [f32; 4];
            ld.shared.v4.f32((other[0], other[1], other[2], other[3]), [base + 16 * j as u32]);
            for u in 0..4 {
                setp.gt.f32(more, other[u], key);
                setp.gt.u32(tie, t, (4 * j + u) as u32);
                setp.eq.and.f32(tie, other[u], key, tie);
                or.pred(more, more, tie);
                if more {
                    add.u32(ranks[u], ranks[u], 1);
                }
            }
        }
        add.u32(rank, ranks[0], ranks[1]);
        add.u32(rank, rank, ranks[2]);
        add.u32(rank, rank, ranks[3]);
        // And whether the thread's expert is one of the 8 and has no slot of `held`.
        let (flag, mask, fb): (u32, u32, u32);
        let away: pred;
        let flags: shared<[u32; 128], 16>;
        mov.u32(fb, flags);
        setp.ge.u32(past, t, 128);
        if past {
            bra(ranked);
        }
        st.shared.u32([mine + 1024], rank);
        st.shared.u32([mine + 1536], slot);
        setp.eq.u32(away, slot, 0xFFFF_FFFF);
        setp.lt.and.u32(away, rank, 8, away);
        selp.u32(flag, 1, 0, away);
        mad.lo.u32(e, t, 4, fb);
        st.shared.u32([e], flag);
        label(ranked);
        bar.sync(0);
        // The expert of the thread's rank, its sigmoid and its slot.
        let place: u32;
        mov.u32(id, 0);
        mov.f32(s, 0.0);
        mov.u32(place, 0xFFFF_FFFF);
        for j in 0..32 {
            let (ranked, sigs, slots): ([u32; 4], [f32; 4], [u32; 4]);
            ld.shared.v4.u32((ranked[0], ranked[1], ranked[2], ranked[3]), [base + 1024 + 16 * j as u32]);
            ld.shared.v4.f32((sigs[0], sigs[1], sigs[2], sigs[3]), [base + 512 + 16 * j as u32]);
            ld.shared.v4.u32((slots[0], slots[1], slots[2], slots[3]), [base + 1536 + 16 * j as u32]);
            for u in 0..4 {
                setp.eq.u32(more, ranked[u], t);
                selp.u32(id, (4 * j + u) as u32, id, more);
                selp.f32(s, sigs[u], s, more);
                selp.u32(place, slots[u], place, more);
            }
        }
        // The 8's sum, which lanes 0 to 7 have, each its rank's.
        mov.f32(sum, s);
        for apart in [1u32, 2, 4] {
            shfl.sync.bfly.b32(got, sum, apart, 31, 0xffffffff);
            add.rn.f32(sum, sum, got);
        }
        add.rn.f32(sum, sum, 1e-20);
        div.rn.f32(s, s, sum);
        mul.rn.f32(s, s, scale);
        // Lanes 0 to 7 write the experts; the host has the input where one of them has no slot.
        setp.ge.u32(past, t, 8);
        if past {
            bra(told);
        }
        mad.lo.u32(e, token, 8, t);
        mad.wide.u32(at, e, 4, ids);
        st.global.u32([at], id);
        mad.wide.u32(at, e, 4, wts);
        st.global.f32([at], s);
        mad.wide.u32(at, e, 4, places);
        st.global.u32([at], place);
        mad.wide.u32(at, e, 4, ids_h);
        st.global.u32([at], id);
        mad.wide.u32(at, e, 4, wts_h);
        st.global.f32([at], s);
        label(told);
        mov.u32(mask, 0);
        for j in 0..32 {
            let fl: [u32; 4];
            ld.shared.v4.u32((fl[0], fl[1], fl[2], fl[3]), [fb + 16 * j as u32]);
            for u in 0..4 {
                or.b32(mask, mask, fl[u]);
            }
        }
        setp.ne.u32(away, mask, 0);
        // And of the runs, the largest magnitude, for the global scale.
        let amax: f32;
        mov.f32(amax, 0.0);
        if none {
            bra(copied);
        }
        // Each round's runs as the thread fetched them: normed, into `x_n` and `x_h`; and the next round's.
        label(copying);
        let first: u32;
        setp.ge.u32(past, q, quads);
        if past {
            bra(copied);
        }
        mad.lo.u32(first, q, 8, 8);
        setp.gt.u32(past, first, quads);
        if past {
            bra(copied);
        }
        for r in 0..8 {
            let (at_n, at_h): (u64, u64);
            let run: u32;
            for u in 0..4 {
                mul.rn.f32(xn[4 * r + u], xn[4 * r + u], f);
                mul.rn.f32(xn[4 * r + u], xn[4 * r + u], gn[4 * r + u]);
                abs.f32(got, xn[4 * r + u]);
                max.f32(amax, amax, got);
            }
            mad.lo.u32(run, q, 8, r as u32);
            mad.lo.u32(e, token, quads, run);
            mad.wide.u32(at_n, e, 16, x_n);
            mad.wide.u32(at_h, e, 16, x_h);
            st.global.v4.f32([at_n], (xn[4 * r], xn[4 * r + 1], xn[4 * r + 2], xn[4 * r + 3]));
            if away {
                st.global.v4.f32([at_h], (xn[4 * r], xn[4 * r + 1], xn[4 * r + 2], xn[4 * r + 3]));
            }
        }
        add.u32(q, q, size);
        fetch(x, g, token, quads, q, none, xn, gn);
        bra(copying);
        label(copied);
        // And quantized: the input's largest magnitude, of the threads'; then each of its blocks of 16, `tid.x` and
        // every `ntid.x` after.
        let (j, sb): (u32, u32);
        let gq: f32;
        let v: [f32; 16];
        let w: [b32; 4];
        let s8: u8;
        for apart in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, amax, apart, 31, 0xffffffff);
            max.f32(amax, amax, got);
        }
        mov.u32(base, squares);
        setp.ge.u32(past, t, 128);
        if past {
            bra(kept);
        }
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], amax);
        label(kept);
        bar.sync(0);
        for w in 0..4 {
            ld.shared.f32(got, [base + 128 * w]);
            max.f32(amax, amax, got);
        }
        div.rn.f32(gq, amax, 2688.0);
        mov.u32(j, t);
        if none {
            bra(quantized);
        }
        label(quantizing);
        setp.ge.u32(past, j, blocks);
        if past {
            bra(quantized);
        }
        normed(v, x, g, token, blocks, j, f);
        quantize_block(w, sb, v, gq);
        mad.lo.u32(e, token, blocks, j);
        mad.wide.u32(at, e, 16, codes);
        st.global.v4.b32([at], (w[0], w[1], w[2], w[3]));
        cvt.u8.u32(s8, sb);
        mad.wide.u32(at, e, 1, scales);
        st.global.u8([at], s8);
        add.u32(j, j, size);
        bra(quantizing);
        label(quantized);
        // The global scale, of the first thread.
        if none {
            ret();
        }
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        mad.wide.u32(at, token, 4, gs);
        st.global.f32([at], gq);
    }

    /// Of token `ctaid.x` of `tokens`, one of whose 8 pairs `places` `[tokens][8]` gives no place, `u32::MAX`: its
    /// input `x_n` `[tokens][octs]`, runs of 8 floats, into `x_h` alike, memory that the host reads, for the experts
    /// that the CPUs have, which quantize the floats as the checkpoint's training did. Each warp stores 32 runs one
    /// after another, 1 KiB, which the bus moves at its speed: where [`route`] stores them, each thread 8 runs in turn,
    /// a warp's store is of 16 bytes 128 apart, at under half.
    pub extern "ptx-kernel" fn to_host(places: *const u32, x_n: *const f32, x_h: *mut f32, tokens: u32, octs: u32) {
        let (t, st, token, base, i, e, most): (u32, u32, u32, u32, u32, u32, u32);
        let p: [u32; 8];
        let v: [f32; 8];
        let (at, at_h): (u64, u64);
        let (past, held): (pred, pred);
        mov.u32(t, tid.x);
        mov.u32(st, ntid.x);
        mov.u32(token, ctaid.x);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        mad.wide.u32(at, token, 32, places);
        ld.global.nc.v4.u32((p[0], p[1], p[2], p[3]), [at]);
        mad.lo.u32(e, token, 8, 4);
        mad.wide.u32(at, e, 4, places);
        ld.global.nc.v4.u32((p[4], p[5], p[6], p[7]), [at]);
        mov.u32(most, p[0]);
        for j in 1..8 {
            max.u32(most, most, p[j]);
        }
        setp.ne.u32(held, most, 0xFFFF_FFFF);
        if held {
            ret();
        }
        mul.lo.u32(base, token, octs);
        mov.u32(i, t);
        label(runs);
        setp.ge.u32(past, i, octs);
        if past {
            ret();
        }
        add.u32(e, base, i);
        mad.wide.u32(at, e, 32, x_n);
        mad.wide.u32(at_h, e, 32, x_h);
        ld.global.nc.v4.f32((v[0], v[1], v[2], v[3]), [at]);
        ld.global.nc.v4.f32((v[4], v[5], v[6], v[7]), [at + 16]);
        st.global.v4.f32([at_h], (v[0], v[1], v[2], v[3]));
        st.global.v4.f32([at_h + 16], (v[4], v[5], v[6], v[7]));
        add.u32(i, i, st);
        bra(runs);
    }

    /// The two E4M3 scales of a `u16`, the low byte's into `s0`: its bits 6..0 moved to 26..20 of an f32 are its value
    /// times 2^-120, as the scales are not below 0.
    fn e4m3x2(s0: f32, s1: f32, sc: u16) {
        let (w, e0, e1): (u32, u32, u32);
        cvt.u32.u16(w, sc);
        shl.b32(e0, w, 20);
        and.b32(e0, e0, 0x07F0_0000);
        shl.b32(e1, w, 12);
        and.b32(e1, e1, 0x07F0_0000);
        mov.b32(s0, e0);
        mov.b32(s1, e1);
        mul.rn.f32(s0, s0, 1.329_228e36);
        mul.rn.f32(s1, s1, 1.329_228e36);
    }

    /// The E4M3 code nearest `v`, ties to the even last bit, as far as 448, as `ik_model::numerics::e4m3_code` gives
    /// it, 0 of a NaN or of `v` 0 or less: its whole mantissa into `m` and its exponent into `x`, of value `m 2^(x -
    /// 9)`, whose code is `8 x + m`; and its value into `value`. Of the octave of `v`, 2^-6 at least, the nearest of
    /// its 8 steps, or of 16 the first of the next octave's.
    fn e4m3(m: u32, x: u32, value: f32, v: f32) {
        let (bits, e, t): (u32, u32, u32);
        let (c, sf, y): (f32, f32, f32);
        let (top, p): (pred, f32);
        max.f32(c, v, 0.0);
        min.f32(c, c, 448.0);
        mov.b32(bits, c);
        shr.u32(e, bits, 23);
        max.u32(e, e, 121);
        // 2^(3 - e + 127) as an f32: `c` times it is in 8 to 16, or below 8 in the subnormals' octave.
        sub.u32(t, 257, e);
        shl.b32(t, t, 23);
        mov.b32(sf, t);
        mul.rn.f32(y, c, sf);
        cvt.rni.u32.f32(m, y);
        sub.u32(x, e, 121);
        setp.eq.u32(top, m, 16);
        if top {
            mov.u32(m, 8);
            add.u32(x, x, 1);
        }
        add.u32(t, x, 118);
        shl.b32(t, t, 23);
        mov.b32(p, t);
        cvt.rn.f32.u32(value, m);
        mul.rn.f32(value, value, p);
    }

    /// The value of the E2M1 code nearest `r`, as `ik_model::numerics::e2m1_code` gives it, into `e`: `r` rounded to
    /// the nearest step of its octave, ties to even, as far as 6, of a NaN 6. A step is 0.5 below 2, 1 below 4 and 2
    /// from 4: the nearest whole number to `r s`, `s` 2, 1 or 0.5, which 1.5 2^23 added and taken away again gives,
    /// times `1 / s`; and of an even whole number the last bit of its code is even, as of 1, 2, 4 and 6.
    fn e2m1(e: f32, r: f32) {
        let (a, s, h): (f32, f32, f32);
        let (low, mid): (pred, pred);
        abs.f32(a, r);
        setp.lt.f32(low, a, 2.0);
        setp.lt.f32(mid, a, 4.0);
        selp.f32(s, 1.0, 0.5, mid);
        selp.f32(h, 1.0, 2.0, mid);
        if low {
            mov.f32(s, 2.0);
            mov.f32(h, 0.5);
        }
        mul.rn.f32(e, r, s);
        add.rn.f32(e, e, 12_582_912.0);
        sub.rn.f32(e, e, 12_582_912.0);
        mul.rn.f32(e, e, h);
        min.f32(e, e, 6.0);
        max.f32(e, e, -6.0);
    }

    /// `e^x - 1` into `y`, as `ik_model::numerics::em1` works it out, bit for bit: `x = n ln 2 + r`, `e^r - 1 = r +
    /// r^2 p(r)`, and `(e^r - 1) 2^n + 2^n - 1`.
    fn em1(y: f32, x: f32) {
        let (t, n, nn, r, rr, p, two, pm): (f32, f32, f32, f32, f32, f32, f32, f32);
        let ni: s32;
        mul.rn.f32(t, x, 1.442_695_04);
        cvt.rni.f32.f32(n, t);
        neg.f32(nn, n);
        fma.rn.f32(r, nn, 0.693_359_4, x);
        fma.rn.f32(r, nn, -2.121_944_4e-4, r);
        mov.f32(p, 1.987_569_1e-4);
        for c in [1.398_2e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
            fma.rn.f32(p, p, r, c);
        }
        mul.rn.f32(rr, r, r);
        fma.rn.f32(p, p, rr, r);
        cvt.rzi.s32.f32(ni, n);
        add.s32(ni, ni, 127);
        shl.b32(ni, ni, 23);
        mov.b32(two, ni);
        sub.rn.f32(pm, two, 1.0);
        fma.rn.f32(y, p, two, pm);
    }

    /// The activation of a pair's gate `g` and up `u` into `a`, as `ik_model::numerics::situ` works it out, bit for
    /// bit: of `e1 = em1(2 g / beta)`, `e2 = em1(-g)` and `e3 = em1(2 u / lb)`, `(e1 e3 beta lb) / ((e1 + 2) (e2 + 2)
    /// (e3 + 2))`, the exponents of `e1` and `e3` held to -20 to 20 and of `e2` to -20 to 80.
    fn situ(a: f32, g: f32, u: f32, beta: f32, lb: f32) {
        let (sg, su, product, t, e1, e2, e3, d, f): (f32, f32, f32, f32, f32, f32, f32, f32, f32);
        div.rn.f32(sg, 2.0, beta);
        div.rn.f32(su, 2.0, lb);
        mul.rn.f32(product, beta, lb);
        mul.rn.f32(t, sg, g);
        max.f32(t, t, -20.0);
        min.f32(t, t, 20.0);
        em1(e1, t);
        neg.f32(t, g);
        max.f32(t, t, -20.0);
        min.f32(t, t, 80.0);
        em1(e2, t);
        mul.rn.f32(t, su, u);
        max.f32(t, t, -20.0);
        min.f32(t, t, 20.0);
        em1(e3, t);
        add.rn.f32(d, e1, 2.0);
        add.rn.f32(f, e2, 2.0);
        mul.rn.f32(d, d, f);
        add.rn.f32(f, e3, 2.0);
        mul.rn.f32(d, d, f);
        mul.rn.f32(t, e1, e3);
        mul.rn.f32(t, t, product);
        div.rn.f32(a, t, d);
    }

    /// `acc` plus the terms of a run of 32 values of a row of NVFP4 and of a quantized input, in units of 2^-20: the
    /// row's codes `w`, value `8 j + i` at nibble `i` of word `j`, and its two E4M3 scales `sc`, the first block's in
    /// the low byte; the input's words `x`, value `4 j + i` at byte `i` of word `j`, and its two scales `xs`, the
    /// first in the low byte. Of each block of 16, `dp4a` sums the products of the input's values and the doubled
    /// magnitudes of the positive codes, which the table `l0 l1` gives in the bytes of one word and the negative ones
    /// not, and of the negative ones, of another: the first sum less the second, times the two whole mantissas,
    /// shifted by the two exponents.
    fn run_nvfp4(acc: s64, w: [b32; 4], sc: u16, x: [b32; 8], xs: u32, l0: b32, l1: b32) {
        let s: u32;
        cvt.u32.u16(s, sc);
        for blk in 0..2 {
            let (dp, dq, d): (s32, s32, s32);
            mov.s32(dp, 0);
            mov.s32(dq, 0);
            for j in 2 * blk..2 * blk + 2 {
                let (wh, nl, nh, p0, p1, q0, q1): (b32, b32, b32, b32, b32, b32, b32);
                shr.b32(wh, w[j], 16);
                xor.b32(nl, w[j], 0x8888_8888);
                shr.b32(nh, nl, 16);
                prmt.b32(p0, l0, l1, w[j]);
                prmt.b32(p1, l0, l1, wh);
                prmt.b32(q0, l0, l1, nl);
                prmt.b32(q1, l0, l1, nh);
                dp4a.s32.s32(dp, p0, x[2 * j], dp);
                dp4a.s32.s32(dp, p1, x[2 * j + 1], dp);
                dp4a.s32.s32(dq, q0, x[2 * j], dq);
                dp4a.s32.s32(dq, q1, x[2 * j + 1], dq);
            }
            sub.s32(d, dp, dq);
            // The row's scale: its exponent field `e`, whole mantissa `m | 8` of a normal one, exponent `e - 1`; the
            // input's, `m | x << 4`.
            let (e, nz, m, xe, mx, sh): (u32, u32, u32, u32, u32, u32);
            let (v, wide): (s32, s64);
            bfe.u32(e, s, 8 * blk as u32 + 3, 4);
            min.u32(nz, e, 1);
            bfe.u32(m, s, 8 * blk as u32, 3);
            bfi.b32(m, nz, m, 3, 1);
            sub.u32(xe, e, nz);
            bfe.u32(mx, xs, 8 * blk as u32, 4);
            bfe.u32(sh, xs, 8 * blk as u32 + 4, 4);
            add.u32(sh, sh, xe);
            mul.lo.u32(m, m, mx);
            mul.lo.s32(v, d, m);
            cvt.s64.s32(wide, v);
            shl.b64(wide, wide, sh);
            add.s64(acc, acc, wide);
        }
    }

    /// The low bytes of `a`, `b`, `c` and `d`, in that order, into `w`.
    fn bytes(w: b32, a: s32, b: s32, c: s32, d: s32) {
        let (lo, hi): (b32, b32);
        prmt.b32(lo, a, b, 0x0040);
        prmt.b32(hi, c, d, 0x0040);
        prmt.b32(w, lo, hi, 0x5410);
    }

    /// A block of 16 values `v` of a row of global scale `g` quantized to NVFP4 as `ik_model::numerics::nvfp4` has
    /// it, bit for bit: of the two scales `e4m3(amax / (g d))`, `d` 6 and 4, the codes nearest `v / (s g)` and the
    /// scale of the least sum of `|v - e2m1 (s g)|` in the order of halves, 6's of a tie, each operation rounded to
    /// the nearest f32; of `g` 0, codes and scale 0. The codes' doubled values, a signed byte each, into `w`, and the
    /// scale's whole mantissa `m` and exponent `x`, `m | x << 4`, into `sb`.
    fn quantize_block(w: [b32; 4], sb: u32, v: [f32; 16], g: f32) {
        let (a, t): (f32, f32);
        mov.f32(a, 0.0);
        for i in 0..16 {
            abs.f32(t, v[i]);
            max.f32(a, a, t);
        }
        let (ev, err, ms, xs): ([f32; 32], [f32; 2], [u32; 2], [u32; 2]);
        for s in 0..2 {
            let (gd, q, value, unit, r): (f32, f32, f32, f32, f32);
            let zero: pred;
            let terms: [f32; 16];
            mul.rn.f32(gd, g, [6.0f32, 4.0][s]);
            div.rn.f32(q, a, gd);
            e4m3(ms[s], xs[s], value, q);
            mul.rn.f32(unit, value, g);
            setp.eq.f32(zero, unit, 0.0);
            for i in 0..16 {
                div.rn.f32(r, v[i], unit);
                e2m1(ev[16 * s + i], r);
                if zero {
                    mov.f32(ev[16 * s + i], 0.0);
                }
                mul.rn.f32(t, ev[16 * s + i], unit);
                sub.rn.f32(t, v[i], t);
                abs.f32(terms[i], t);
            }
            for half in [8usize, 4, 2, 1] {
                for i in 0..half {
                    add.rn.f32(terms[i], terms[i], terms[i + half]);
                }
            }
            mov.f32(err[s], terms[0]);
        }
        // 4's where its sum is the less, else 6's.
        let (four, none): (pred, pred);
        let (m, xe): (u32, u32);
        let p: [s32; 16];
        setp.lt.f32(four, err[1], err[0]);
        selp.u32(m, ms[1], ms[0], four);
        selp.u32(xe, xs[1], xs[0], four);
        for i in 0..16 {
            selp.f32(t, ev[16 + i], ev[i], four);
            add.rn.f32(t, t, t);
            cvt.rzi.s32.f32(p[i], t);
        }
        setp.eq.f32(none, g, 0.0);
        if none {
            mov.u32(m, 0);
            mov.u32(xe, 0);
        }
        for j in 0..4 {
            bytes(w[j], p[4 * j], p[4 * j + 1], p[4 * j + 2], p[4 * j + 3]);
        }
        shl.b32(sb, xe, 4);
        or.b32(sb, sb, m);
    }

    /// Each row of `x` `[rows][16 blocks]` quantized to NVFP4 as `ik_model::numerics::nvfp4` quantizes it, bit for
    /// bit, [`quantize_block`]: its global scale `g`, its largest magnitude over 6 times 448, into `gs` `[rows]`, and
    /// of each block its codes into `codes` `[rows][4 blocks]` and its scale into `scales` `[rows][blocks]`, as the
    /// module says. A block of threads `[blocks]`, of whole warps, 1024 at most, a row, `ctaid.x`: thread `b` has block
    /// `b`, the first thread the row's global scale.
    pub extern "ptx-kernel" fn quantize_nvfp4(
        x: *const f32,
        codes: *mut u32,
        scales: *mut u8,
        gs: *mut f32,
        rows: u32,
        blocks: u32,
    ) {
        let amaxes: shared<[f32; 1024]>;
        let (row, b, e, threads, mine, base, sb): (u32, u32, u32, u32, u32, u32, u32);
        let (past, has): (pred, pred);
        let at: u64;
        let v: [f32; 16];
        let w: [b32; 4];
        let (amax, a, got, g): (f32, f32, f32, f32);
        mov.u32(row, ctaid.x);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mov.u32(b, tid.x);
        for i in 0..16 {
            mov.f32(v[i], 0.0);
        }
        setp.ge.u32(past, b, blocks);
        if past {
            bra(loaded);
        }
        mad.lo.u32(e, row, blocks, b);
        mad.wide.u32(at, e, 64, x);
        for u in 0..4 {
            ld.global.nc.v4.f32((v[4 * u], v[4 * u + 1], v[4 * u + 2], v[4 * u + 3]), [at + 16 * u as i32]);
        }
        label(loaded);
        // The row's largest magnitude: of each warp's, which each thread keeps, of the warps' first threads'.
        mov.f32(amax, 0.0);
        for i in 0..16 {
            abs.f32(a, v[i]);
            max.f32(amax, amax, a);
        }
        for apart in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, amax, apart, 31, 0xffffffff);
            max.f32(amax, amax, got);
        }
        mov.u32(base, amaxes);
        setp.ge.u32(past, b, 1024);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, b, 4, base);
        st.shared.f32([mine], amax);
        label(stored);
        bar.sync(0);
        mov.u32(threads, ntid.x);
        for w in 0..32 {
            mov.f32(got, 0.0);
            setp.lt.u32(has, 32 * w as u32, threads);
            if has {
                ld.shared.f32(got, [base + 128 * w as u32]);
            }
            max.f32(amax, amax, got);
        }
        div.rn.f32(g, amax, 2688.0);
        quantize_block(w, sb, v, g);
        setp.ge.u32(past, b, blocks);
        if past {
            ret();
        }
        let s8: u8;
        mad.lo.u32(e, row, blocks, b);
        mad.wide.u32(at, e, 16, codes);
        st.global.v4.b32([at], (w[0], w[1], w[2], w[3]));
        cvt.u8.u32(s8, sb);
        mad.wide.u32(at, e, 1, scales);
        st.global.u8([at], s8);
        // The global scale, of the row's first thread.
        setp.ge.u32(past, b, 1);
        if past {
            ret();
        }
        mad.wide.u32(at, row, 4, gs);
        st.global.f32([at], g);
    }

    /// `acc` plus its value in the lane `apart` lanes off, by two words' shuffles.
    fn add_lanes(acc: s64, apart: u32) {
        let (lo, hi, olo, ohi): (b32, b32, b32, b32);
        let other: s64;
        mov.b64((lo, hi), acc);
        shfl.sync.bfly.b32(olo, lo, apart, 31, 0xffffffff);
        shfl.sync.bfly.b32(ohi, hi, apart, 31, 0xffffffff);
        mov.b64(other, (olo, ohi));
        add.s64(acc, acc, other);
    }

    /// The f32 of an exact sum `acc` of units of 2^-20, rounded once, times `fg`, into `v`, as
    /// `ik_model::numerics::dot_nvfp4` gives it: `sum as f32 * 2^-20 * (factor * g)`.
    fn value(v: f32, acc: s64, fg: f32) {
        cvt.rn.f32.s64(v, acc);
        mul.rn.f32(v, v, 9.536_743_164_062_5e-7);
        mul.rn.f32(v, v, fg);
    }

    /// The products of the token's experts that the cache holds, in NVFP4, as `ik_model::numerics` works them out, bit
    /// for bit: expert `ids[k]`, of the 8, where its slot, `places[k]` as `route` writes it, is below `slots`, times
    /// its input quantized, row `token tx + k xstride` of `xq`, `xs` and `xg` as [`route`] and [`quantize_nvfp4`]
    /// write them, of `2 steps` runs of 32 values; with `UP` its gate and up rows, as `nvfp4_row` has them, into the
    /// SITU of each pair, else its rows: into row `k` of `y` `[8][.]`, row `token` of it `8 outs` floats on. `factors`
    /// `[128]` are the layer's experts' factors. A block is `[8][4][warps]` and the grid `[tokens][8][blocks]`: block
    /// `(t, k, b)` is block `b` of token `t`'s expert `k`, so that the tokens' blocks of a block of rows run
    /// together. A warp has 8 rows: with `UP` thread `(x, y)` has the gate and up rows of the warp's pair `y`, and runs
    /// `x` and every 8th after; else row `x`, and runs `y` and every 4th after. A thread loads the codes and scales of
    /// 3 runs before it uses any, and only the bytes of its own rows, past L1, which keeps the input; the sums of a
    /// row's lanes are exact, and so is their sum.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn nvfp4<const UP: usize>(
        codes: *const u32,
        scales: *const u16,
        factors: *const f32,
        ids: *const u32,
        places: *const u32,
        xq: *const u32,
        xs: *const u8,
        xg: *const f32,
        y: *mut f32,
        rows: u32,
        steps: u32,
        slots: u32,
        xstride: u32,
        blocks: u32,
        outs: u32,
        beta: f32,
        lb: f32,
        tx: u32,
    ) {
        let (sub, grp, warp, size, base, k, b, id, slot, ok, quads, e, xrow, row_at): (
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
        let (half, st, run, lo, token): (u32, u32, u32, u32, u32);
        let (f, gx, fg): (f32, f32, f32);
        let (l0, l1): (b32, b32);
        let past: pred;
        let at: u64;
        mov.u32(sub, tid.x);
        mov.u32(grp, tid.y);
        shl.b32(quads, steps, 1);
        mov.u32(token, ctaid.x);
        mov.u32(k, ctaid.y);
        mov.u32(b, ctaid.z);
        setp.ge.u32(past, k, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, b, blocks);
        if past {
            ret();
        }
        mov.u32(size, ntid.z);
        mov.u32(e, tid.z);
        mad.lo.u32(warp, k, blocks, b);
        mad.lo.u32(warp, warp, size, e);
        mad.lo.u32(base, b, size, e);
        shl.b32(base, base, 3);
        mov.b32(l0, 0x0302_0100);
        mov.b32(l1, 0x0C08_0604);
        let acc: [s64; 2];
        mov.s64(acc[0], 0);
        mov.s64(acc[1], 0);
        mov.u32(ok, 0);
        mov.f32(f, 0.0);
        mov.f32(gx, 0.0);
        mad.lo.u32(xrow, token, tx, 0);
        mad.lo.u32(xrow, k, xstride, xrow);
        // The warp's rows, the expert's slot: where any is not there, the thread sums nothing, and writes nothing.
        add.u32(e, base, 7);
        setp.ge.u32(past, e, rows);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, sub, 8);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, grp, 4);
        if past {
            bra(summed);
        }
        mad.lo.u32(e, token, 8, k);
        mad.wide.u32(at, e, 4, places);
        ld.global.nc.u32(slot, [at]);
        mad.wide.u32(at, e, 4, ids);
        ld.global.nc.u32(id, [at]);
        setp.ge.u32(past, slot, slots);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, id, 128);
        if past {
            bra(summed);
        }
        mad.wide.u32(at, id, 4, factors);
        ld.global.nc.f32(f, [at]);
        mad.wide.u32(at, xrow, 4, xg);
        ld.global.nc.f32(gx, [at]);
        mov.u32(ok, 1);
        mul.lo.u32(row_at, slot, rows);
        // The bank holds a step of 8 rows together, `nvfp4_run`: row r's run `2 s + h` of 8 rows is unit `16 s + 2 r
        // + h` past the first row's times `quads`. A step past the row's end loads nothing and adds nothing.
        if UP == 1 {
            // Warp G's pairs `4 G + y` have the gate rows `16 (G / 2) + 4 (G % 2) + y` and the up rows 8 past them,
            // `nvfp4_row`; lane x's runs `x + 8 u` are of its steps `x / 2 + 4 u`, of half `x % 2`.
            let (g2, gh): (u32, u32);
            shr.u32(g2, base, 4);
            shr.u32(gh, base, 3);
            and.b32(gh, gh, 1);
            and.b32(half, sub, 1);
            shr.u32(st, sub, 1);
            setp.gt.u32(past, gh, 1);
            if past {
                bra(summed);
            }
            setp.gt.u32(past, half, 1);
            if past {
                bra(summed);
            }
            setp.gt.u32(past, st, 3);
            if past {
                bra(summed);
            }
            setp.ge.u32(past, g2, rows);
            if past {
                bra(summed);
            }
            mad.lo.u32(e, g2, 16, 15);
            setp.ge.u32(past, e, rows);
            if past {
                bra(summed);
            }
            mad.lo.u32(row_at, g2, 16, row_at);
            mad.lo.u32(lo, gh, 4, grp);
            mad.lo.u32(lo, lo, 2, half);
            label(pair_runs);
            setp.ge.u32(past, st, steps);
            if past {
                bra(summed);
            }
            let w: [b32; 24];
            let sc: [u16; 6];
            let x: [b32; 24];
            let xsc: [u32; 3];
            let has: [pred; 3];
            mad.lo.u32(run, st, 2, half);
            mad.lo.u32(run, xrow, quads, run);
            for u in 0..3 {
                add.u32(e, st, 4 * u as u32);
                setp.lt.u32(has[u], e, steps);
                for r in 0..2 {
                    let i: u32;
                    let at_s: u64;
                    add.u32(i, row_at, 8 * r as u32);
                    mul.lo.u32(i, i, quads);
                    mad.lo.u32(i, e, 16, i);
                    add.u32(i, i, lo);
                    mad.wide.u32(at, i, 16, codes);
                    mad.wide.u32(at_s, i, 2, scales);
                    let v = 8 * u + 4 * r;
                    for n in 0..4 {
                        mov.b32(w[v + n], 0);
                    }
                    mov.u16(sc[2 * u + r], 0);
                    if has[u] {
                        ld.global.nc.L1__no_allocate.v4.b32((w[v], w[v + 1], w[v + 2], w[v + 3]), [at]);
                        ld.global.nc.u16(sc[2 * u + r], [at_s]);
                    }
                }
                // The input's run `2 e + half`, 8 runs on of each u.
                let (xi, at_x): (u32, u64);
                add.u32(xi, run, 8 * u as u32);
                for n in 0..8 {
                    mov.b32(x[8 * u + n], 0);
                }
                mov.u32(xsc[u], 0);
                mad.wide.u32(at, xi, 32, xq);
                if has[u] {
                    ld.global.nc.v4.b32((x[8 * u], x[8 * u + 1], x[8 * u + 2], x[8 * u + 3]), [at]);
                    ld.global.nc.v4.b32((x[8 * u + 4], x[8 * u + 5], x[8 * u + 6], x[8 * u + 7]), [at + 16]);
                }
                mad.wide.u32(at_x, xi, 2, xs);
                if has[u] {
                    let (b0, b1): (u8, u8);
                    let (s0, s1): (u32, u32);
                    ld.global.nc.u8(b0, [at_x]);
                    ld.global.nc.u8(b1, [at_x + 1]);
                    cvt.u32.u8(s0, b0);
                    cvt.u32.u8(s1, b1);
                    bfi.b32(xsc[u], s1, s0, 8, 8);
                }
            }
            for u in 0..3 {
                for r in 0..2 {
                    let ws: [b32; 4];
                    let xv: [b32; 8];
                    for n in 0..4 {
                        mov.b32(ws[n], w[8 * u + 4 * r + n]);
                    }
                    for n in 0..8 {
                        mov.b32(xv[n], x[8 * u + n]);
                    }
                    run_nvfp4(acc[r], ws, sc[2 * u + r], xv, xsc[u], l0, l1);
                }
            }
            add.u32(st, st, 12);
            bra(pair_runs);
        } else {
            // Lane `(x, y)`'s row x of the warp's 8, its runs `y + 4 u` of its steps `y / 2 + 2 u`, of half `y % 2`.
            add.u32(row_at, row_at, base);
            and.b32(half, grp, 1);
            shr.u32(st, grp, 1);
            setp.gt.u32(past, half, 1);
            if past {
                bra(summed);
            }
            setp.gt.u32(past, st, 1);
            if past {
                bra(summed);
            }
            mad.lo.u32(lo, sub, 2, half);
            label(row_runs);
            setp.ge.u32(past, st, steps);
            if past {
                bra(summed);
            }
            let w: [b32; 12];
            let sc: [u16; 3];
            let x: [b32; 24];
            let xsc: [u32; 3];
            let has: [pred; 3];
            mad.lo.u32(run, st, 2, half);
            mad.lo.u32(run, xrow, quads, run);
            for u in 0..3 {
                let (i, at_s, at_x): (u32, u64, u64);
                add.u32(e, st, 2 * u as u32);
                setp.lt.u32(has[u], e, steps);
                mul.lo.u32(i, row_at, quads);
                mad.lo.u32(i, e, 16, i);
                add.u32(i, i, lo);
                mad.wide.u32(at, i, 16, codes);
                mad.wide.u32(at_s, i, 2, scales);
                for n in 0..4 {
                    mov.b32(w[4 * u + n], 0);
                }
                mov.u16(sc[u], 0);
                if has[u] {
                    ld.global.nc.L1__no_allocate.v4.b32((w[4 * u], w[4 * u + 1], w[4 * u + 2], w[4 * u + 3]), [at]);
                    ld.global.nc.u16(sc[u], [at_s]);
                }
                let xi: u32;
                add.u32(xi, run, 4 * u as u32);
                for n in 0..8 {
                    mov.b32(x[8 * u + n], 0);
                }
                mov.u32(xsc[u], 0);
                mad.wide.u32(at, xi, 32, xq);
                if has[u] {
                    ld.global.nc.v4.b32((x[8 * u], x[8 * u + 1], x[8 * u + 2], x[8 * u + 3]), [at]);
                    ld.global.nc.v4.b32((x[8 * u + 4], x[8 * u + 5], x[8 * u + 6], x[8 * u + 7]), [at + 16]);
                }
                mad.wide.u32(at_x, xi, 2, xs);
                if has[u] {
                    let (b0, b1): (u8, u8);
                    let (s0, s1): (u32, u32);
                    ld.global.nc.u8(b0, [at_x]);
                    ld.global.nc.u8(b1, [at_x + 1]);
                    cvt.u32.u8(s0, b0);
                    cvt.u32.u8(s1, b1);
                    bfi.b32(xsc[u], s1, s0, 8, 8);
                }
            }
            for u in 0..3 {
                let ws: [b32; 4];
                let xv: [b32; 8];
                for n in 0..4 {
                    mov.b32(ws[n], w[4 * u + n]);
                }
                for n in 0..8 {
                    mov.b32(xv[n], x[8 * u + n]);
                }
                run_nvfp4(acc[0], ws, sc[u], xv, xsc[u], l0, l1);
            }
            add.u32(st, st, 6);
            bra(row_runs);
        }
        label(summed);
        mul.rn.f32(fg, f, gx);
        let out: u32;
        if UP == 1 {
            // The 8 lanes of a pair add up its sums; the first of them writes its SITU.
            for r in 0..2 {
                for apart in [1u32, 2, 4] {
                    let a: u32;
                    mov.u32(a, apart);
                    add_lanes(acc[r], a);
                }
            }
            let (g, u, act): (f32, f32, f32);
            value(g, acc[0], fg);
            value(u, acc[1], fg);
            situ(act, g, u, beta, lb);
            setp.ge.u32(past, sub, 1);
            if past {
                ret();
            }
            setp.eq.u32(past, ok, 0);
            if past {
                ret();
            }
            setp.ge.u32(past, grp, 4);
            if past {
                ret();
            }
            // Pair `y` of the warp's 4; `x` is 0.
            mad.lo.u32(out, sub, 4, grp);
            mad.lo.u32(out, warp, 4, out);
            mul.lo.u32(e, outs, 8);
            setp.ge.u32(past, out, e);
            if past {
                ret();
            }
            mad.lo.u32(out, token, e, out);
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], act);
        } else {
            // The 4 lanes of a row, 8 apart, add up its sums; the first of them writes it.
            for apart in [8u32, 16] {
                let a: u32;
                mov.u32(a, apart);
                add_lanes(acc[0], a);
            }
            let v: f32;
            value(v, acc[0], fg);
            setp.ge.u32(past, sub, 8);
            if past {
                ret();
            }
            setp.eq.u32(past, ok, 0);
            if past {
                ret();
            }
            setp.ge.u32(past, grp, 1);
            if past {
                ret();
            }
            // Row `x` of the warp's 8; `y` is 0.
            mad.lo.u32(out, grp, 8, sub);
            mad.lo.u32(out, warp, 8, out);
            mul.lo.u32(e, outs, 8);
            setp.ge.u32(past, out, e);
            if past {
                ret();
            }
            mad.lo.u32(out, token, e, out);
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], v);
        }
    }

    /// Each row of `x` `[rows][32 blocks]` quantized to MXFP8 as `ik_model::numerics::mxfp8` quantizes it, bit for
    /// bit: of each block of 32 its scale `s`, the least of 0 to 254 for which `448 2^(s - 127)` is not below the
    /// block's largest magnitude, into `scales` `[rows][blocks]`, and each value times `2^(127 - s)` as the E4M3
    /// nearest it, as a signed whole number of 2^-9, into `q` `[rows][32 blocks]`. A warp a block: the grid is
    /// `[rows][.]` and a block `[32][8]`, whose warp `w` has block `8 ctaid.y + w` of row `ctaid.x`, a lane a value.
    pub extern "ptx-kernel" fn quantize_mxfp8(x: *const f32, q: *mut u32, scales: *mut u8, rows: u32, blocks: u32) {
        let (row, blk, lane, e, bits, ex, fr, s, f, m, xe): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (v, a, got, u, fv, value): (f32, f32, f32, f32, f32, f32);
        let (past, p): (pred, pred);
        let w: s32;
        let s8: u8;
        let at: u64;
        mov.u32(lane, ntid.x);
        setp.ne.u32(past, lane, 32);
        if past {
            ret();
        }
        setp.gt.u32(past, lane, 32);
        if past {
            ret();
        }
        mov.u32(lane, ntid.y);
        setp.gt.u32(past, lane, 8);
        if past {
            ret();
        }
        mov.u32(row, ctaid.x);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mov.u32(lane, tid.x);
        mov.u32(blk, ctaid.y);
        mov.u32(e, tid.y);
        mad.lo.u32(blk, blk, 8, e);
        setp.ge.u32(past, blk, blocks);
        if past {
            ret();
        }
        mad.lo.u32(e, row, blocks, blk);
        mad.lo.u32(e, e, 32, lane);
        mad.wide.u32(at, e, 4, x);
        ld.global.nc.f32(v, [at]);
        abs.f32(a, v);
        for apart in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, a, apart, 31, 0xffffffff);
            max.f32(a, a, got);
        }
        // Of `a`, `2^ex (1 + fr)`: `s - 127` is `ex - 8` where `1 + fr` is 1.75 or less, else `ex - 7`, 0 at least; of
        // an infinity 254, the most, and of a NaN 0, which no compare passes.
        mov.b32(bits, a);
        shr.u32(ex, bits, 23);
        and.b32(fr, bits, 0x7F_FFFF);
        setp.gt.u32(p, fr, 0x60_0000);
        selp.u32(s, 1, 0, p);
        add.u32(s, s, ex);
        max.u32(s, s, 8);
        sub.u32(s, s, 8);
        setp.eq.u32(p, bits, 0x7F80_0000);
        if p {
            mov.u32(s, 254);
        }
        setp.gt.u32(p, bits, 0x7F80_0000);
        if p {
            mov.u32(s, 0);
        }
        // `2^(127 - s)` as an f32, a subnormal one of `s` 254, by which `v` is rounded once.
        sub.u32(f, 254, s);
        shl.b32(f, f, 23);
        setp.eq.u32(p, s, 254);
        if p {
            mov.u32(f, 0x40_0000);
        }
        mov.b32(fv, f);
        mul.rn.f32(u, v, fv);
        abs.f32(u, u);
        e4m3(m, xe, value, u);
        shl.b32(w, m, xe);
        setp.lt.f32(p, v, 0.0);
        if p {
            neg.s32(w, w);
        }
        mad.wide.u32(at, e, 4, q);
        st.global.s32([at], w);
        setp.ge.u32(past, lane, 1);
        if past {
            ret();
        }
        mad.lo.u32(e, row, blocks, blk);
        mad.wide.u32(at, e, 1, scales);
        cvt.u8.u32(s8, s);
        st.global.u8([at], s8);
    }

    /// The products of the token's experts that the cache holds, in MXFP8, as `ik_model::numerics` works them out, bit
    /// for bit: expert `ids[k]`, of the 8, where its slot, `places[k]` as [`route`] writes it, is below `slots`,
    /// times its input quantized, row `token tx + k xstride` of `xq` and `xs` as [`quantize_mxfp8`] writes them, of
    /// `runs` runs of 32 values, each a scale's; with `UP` its gate and up rows, interleaved, into the SITU of each
    /// pair, else its rows: into row `k` of `y` `[8][.]`, row `token` of it `8 outs` floats on. A block is
    /// `[16][2][warps]`, 4 warps at most, and the grid `[tokens][8][blocks]`: block `(t, k, b)` is block `b` of token
    /// `t`'s expert `k`, and a warp has 8 rows, 4 of each 16 threads along x, which take runs `tid.x` and every 16th
    /// after. Of a row and a run, the sum of the 32 products is a whole number of 2^-18 below 2^41, which an i64 holds
    /// exactly; times the two scales in an f64, exactly, and rounded to an f32 once, it is the run's term, which shared
    /// memory keeps, 128 runs at most; then a thread a row and chain adds the terms of its chain in the order of the
    /// runs, runs 0 and 1 of each 4 the first, 2 and 3 the second, and the two chains' sums are the row's.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn mxfp8<const UP: usize>(
        codes: *const u32,
        scales: *const u8,
        places: *const u32,
        xq: *const u32,
        xs: *const u8,
        y: *mut f32,
        rows: u32,
        runs: u32,
        slots: u32,
        xstride: u32,
        blocks: u32,
        outs: u32,
        beta: f32,
        lb: f32,
        tx: u32,
    ) {
        let terms: shared<[f32; 512], 16>;
        let (sub, grp, wz, size, base, k, b, slot, q, e, row, xe, token, tb, here): (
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
        let past: pred;
        let at: u64;
        mov.u32(sub, ntid.x);
        setp.lt.u32(past, sub, 16);
        if past {
            ret();
        }
        setp.gt.u32(past, sub, 16);
        if past {
            ret();
        }
        mov.u32(grp, ntid.y);
        setp.lt.u32(past, grp, 2);
        if past {
            ret();
        }
        setp.gt.u32(past, grp, 2);
        if past {
            ret();
        }
        mov.u32(wz, ntid.z);
        setp.gt.u32(past, wz, 4);
        if past {
            ret();
        }
        setp.gt.u32(past, runs, 128);
        if past {
            ret();
        }
        mov.u32(sub, tid.x);
        mov.u32(grp, tid.y);
        mov.u32(wz, tid.z);
        mov.u32(token, ctaid.x);
        mov.u32(k, ctaid.y);
        mov.u32(b, ctaid.z);
        setp.ge.u32(past, k, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, b, blocks);
        if past {
            ret();
        }
        mov.u32(size, ntid.z);
        mad.lo.u32(base, b, size, wz);
        shl.b32(base, base, 3);
        mov.u32(tb, terms);
        let nx: u32;
        mov.u32(nx, ntid.x);
        // The warp's rows and the expert's slot: where any is not there, the thread sums nothing, and writes nothing.
        mov.u32(here, 0);
        mov.u32(slot, 0);
        add.u32(e, base, 7);
        setp.ge.u32(past, e, rows);
        if past {
            bra(placed);
        }
        mad.lo.u32(e, token, 8, k);
        mad.wide.u32(at, e, 4, places);
        ld.global.nc.u32(slot, [at]);
        setp.ge.u32(past, slot, slots);
        if past {
            bra(placed);
        }
        mov.u32(here, 1);
        label(placed);
        // The first 16 lanes of a warp, `tid.y` 0, each a chain of a row: lane `2 j + c` chain `c` of the warp's row
        // `j`, which adds its runs `2 c`, `2 c + 1` and so on 4 on, from +0, of each round's terms as they come.
        let (j, c, mine, q0): (u32, u32, u32, u32);
        let (chain, got, v): (f32, f32, f32);
        let (many_lanes, many): (pred, pred);
        bfe.u32(j, sub, 1, 3);
        and.b32(c, sub, 1);
        setp.ge.u32(many_lanes, grp, 1);
        mov.f32(chain, 0.0);
        // The thread's 4 terms of a round, one after another in shared memory, its own.
        mad.lo.u32(mine, wz, 2, grp);
        mad.lo.u32(mine, mine, 16, sub);
        mad.lo.u32(mine, mine, 16, tb);
        // A round: each thread's run `q0 + tid.x`, its term of each of its 4 rows; then the chains' runs of them.
        mov.u32(q0, 0);
        label(round);
        setp.ge.u32(past, q0, runs);
        if past {
            bra(summed);
        }
        let t: [f32; 4];
        for r in 0..4 {
            mov.f32(t[r], 0.0);
        }
        add.u32(q, q0, sub);
        setp.ge.u32(many, q, runs);
        if many {
            bra(termed);
        }
        add.u32(e, base, 7);
        setp.ge.u32(many, e, rows);
        if many {
            bra(termed);
        }
        setp.ge.u32(many, slot, slots);
        if many {
            bra(termed);
        }
        let xv: [s32; 32];
        let xb: u8;
        let xsc: u32;
        mad.lo.u32(xe, k, xstride, q);
        mad.lo.u32(xe, token, tx, xe);
        for jj in 0..8 {
            mad.lo.u32(e, xe, 8, jj as u32);
            mad.wide.u32(at, e, 16, xq);
            ld.global.nc.v4.s32((xv[4 * jj], xv[4 * jj + 1], xv[4 * jj + 2], xv[4 * jj + 3]), [at]);
        }
        mad.wide.u32(at, xe, 1, xs);
        ld.global.nc.u8(xb, [at]);
        cvt.u32.u8(xsc, xb);
        for r in 0..4 {
            let w: [b32; 8];
            let sc: u8;
            let (sw, hi, zero): (u32, u32, u32);
            let sum: s64;
            let (d, p2): (f64, f64);
            mad.lo.u32(row, grp, 4, base);
            add.u32(row, row, r as u32);
            mad.lo.u32(e, slot, rows, row);
            mad.lo.u32(e, e, runs, q);
            mad.wide.u32(at, e, 1, scales);
            ld.global.nc.u8(sc, [at]);
            shl.b32(e, e, 1);
            mad.wide.u32(at, e, 16, codes);
            ld.global.nc.v4.b32((w[0], w[1], w[2], w[3]), [at]);
            ld.global.nc.v4.b32((w[4], w[5], w[6], w[7]), [at + 16]);
            mov.s64(sum, 0);
            // Word jj has values 4 jj to 4 jj + 3, a byte each: its value times 2^9, `(8 + m) 2^(e - 1)`, or `m` where
            // its exponent `e` is 0, a whole number, signed.
            for jj in 0..8 {
                for i in 0..4 {
                    let (ef, mf, nz): (u32, u32, u32);
                    let (wv, sg): (s32, s32);
                    bfe.u32(ef, w[jj], 8 * i as u32 + 3, 4);
                    bfe.u32(mf, w[jj], 8 * i as u32, 3);
                    min.u32(nz, ef, 1);
                    bfi.b32(mf, nz, mf, 3, 1);
                    sub.u32(ef, ef, nz);
                    shl.b32(wv, mf, ef);
                    bfe.s32(sg, w[jj], 8 * i as u32 + 7, 1);
                    xor.b32(wv, wv, sg);
                    sub.s32(wv, wv, sg);
                    mad.wide.s32(sum, wv, xv[4 * jj + i], sum);
                }
            }
            // `2^(sw + xsc - 254 - 18)`, an f64 of that exponent.
            cvt.u32.u8(sw, sc);
            add.u32(hi, sw, xsc);
            add.u32(hi, hi, 751);
            shl.b32(hi, hi, 20);
            mov.u32(zero, 0);
            mov.b64(p2, (zero, hi));
            cvt.rn.f64.s64(d, sum);
            mul.rn.f64(d, d, p2);
            cvt.rn.f32.f64(t[r], d);
        }
        label(termed);
        st.shared.v4.f32([mine], (t[0], t[1], t[2], t[3]));
        bar.sync(0);
        // Run `q0 + s` of the warp's row `j` is term `j % 4` of lane `s` of its half `j / 4`; the chain's of the round
        // are `s = 4 m + 2 c + h`, in that order.
        if many_lanes {
            bra(chained);
        }
        // Of the chain's row, its 4 terms' place, of its half `j / 4` of the warp's, and its term `j % 4` of them.
        let (half, row_t, at_t, s_t, part): (u32, u32, u32, u32, u32);
        bfe.u32(half, sub, 3, 1);
        setp.gt.u32(many, half, 1);
        if many {
            bra(chained);
        }
        bfe.u32(part, sub, 1, 2);
        setp.gt.u32(many, part, 3);
        if many {
            bra(chained);
        }
        setp.gt.u32(many, c, 1);
        if many {
            bra(chained);
        }
        mad.lo.u32(row_t, wz, 2, half);
        for m in 0..4u32 {
            for h in 0..2u32 {
                let ok: pred;
                mad.lo.u32(s_t, c, 2, 4 * m + h);
                add.u32(e, q0, s_t);
                setp.lt.u32(ok, e, runs);
                mad.lo.u32(at_t, row_t, 16, s_t);
                mad.lo.u32(at_t, at_t, 4, part);
                mad.lo.u32(at_t, at_t, 4, tb);
                ld.shared.f32(v, [at_t]);
                if ok {
                    add.rn.f32(chain, chain, v);
                }
            }
        }
        label(chained);
        bar.sync(0);
        add.u32(q0, q0, 16);
        bra(round);
        label(summed);
        // The row's sum, of its two lanes.
        shfl.sync.bfly.b32(got, chain, 1, 31, 0xffffffff);
        add.rn.f32(v, chain, got);
        let (out, src): (u32, u32);
        if UP == 1 {
            // Lane `4 p` has the gate row of the warp's pair `p` and lane `4 p + 2` its up row; lane `p` their SITU.
            let (gate, a): (f32, f32);
            mov.f32(gate, v);
            shfl.sync.down.b32(got, v, 2, 31, 0xffffffff);
            situ(a, gate, got, beta, lb);
            shl.b32(src, sub, 2);
            shfl.sync.idx.b32(got, a, src, 31, 0xffffffff);
            setp.eq.u32(past, here, 0);
            if past {
                ret();
            }
            setp.ge.u32(past, grp, 1);
            if past {
                ret();
            }
            setp.ge.u32(past, sub, 4);
            if past {
                ret();
            }
            mad.lo.u32(out, b, size, wz);
            mad.lo.u32(out, out, 4, sub);
            setp.ge.u32(past, out, outs);
            if past {
                ret();
            }
            mad.lo.u32(e, token, 8, k);
            mad.lo.u32(out, e, outs, out);
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], got);
        } else {
            // Lane `j` the warp's row `j`, of lane `2 j`.
            shl.b32(src, sub, 1);
            shfl.sync.idx.b32(got, v, src, 31, 0xffffffff);
            setp.eq.u32(past, here, 0);
            if past {
                ret();
            }
            setp.ge.u32(past, grp, 1);
            if past {
                ret();
            }
            setp.ge.u32(past, sub, 8);
            if past {
                ret();
            }
            add.u32(out, base, sub);
            setp.ge.u32(past, out, outs);
            if past {
                ret();
            }
            mad.lo.u32(e, token, 8, k);
            mad.lo.u32(out, e, outs, out);
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], got);
        }
    }

    /// The end of the experts of a token: of each of its 8 picks in their order, from +0, its weight `wts[k]` times
    /// its output by an FMA: row `k` of `y` `[8][n]` where its expert's slot, `places[k]` as [`route`] writes it, is
    /// below `slots`, else the nodes' slot `picks[k]` of `cpu`, `[PARTS][most][len]`, node `p`'s output of its rows
    /// `p len` to `(p + 1) len`, `len = n / PARTS`; then the sum's short convolution with its ring and weights, each
    /// `[n][4]`, `(w0 h0 + w1 h1 + w2 h2 + w3 a + a) scale`, added to `x`. The output joins the ring. A thread a
    /// channel. Where the GPU has each of the 8 experts, the kernel reads none of the host's memory.
    #[instances(1, 2, 4, 8)]
    pub extern "ptx-kernel" fn moe_res<const PARTS: usize>(
        y: *const f32,
        wts: *const f32,
        places: *const u32,
        cpu: *const f32,
        picks: *const u32,
        w: *const f32,
        ring: *mut f32,
        x: *mut f32,
        n: u32,
        slots: u32,
        most: u32,
        len: u32,
        scale: f32,
    ) {
        let (block, size, t, i, e, slot, k, c, q, r): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        div.u32(q, i, len);
        rem.u32(r, i, len);
        setp.ge.u32(past, q, PARTS as u32);
        if past {
            ret();
        }
        setp.ge.u32(past, r, len);
        if past {
            ret();
        }
        let (a, v, wt, old, z): (f32, f32, f32, f32, f32);
        let (held, absent): (pred, pred);
        let at: u64;
        mov.f32(a, 0.0);
        for j in 0..8 {
            mov.u32(k, j as u32);
            mad.wide.u32(at, k, 4, places);
            ld.global.nc.u32(slot, [at]);
            mad.wide.u32(at, k, 4, picks);
            ld.global.nc.u32(c, [at]);
            mad.wide.u32(at, k, 4, wts);
            ld.global.nc.f32(wt, [at]);
            setp.lt.u32(held, slot, slots);
            mov.f32(v, 0.0);
            mad.lo.u32(e, k, n, i);
            mad.wide.u32(at, e, 4, y);
            if held {
                ld.global.nc.f32(v, [at]);
            }
            if held {
                bra(added);
            }
            setp.ge.u32(absent, c, most);
            if absent {
                bra(added);
            }
            mad.lo.u32(e, q, most, c);
            mad.lo.u32(e, e, len, r);
            mad.wide.u32(at, e, 4, cpu);
            ld.global.nc.f32(v, [at]);
            label(added);
            fma.rn.f32(a, wt, v, a);
        }
        let (h, wq): ([f32; 3], [f32; 4]);
        mad.wide.u32(at, i, 16, w);
        ld.global.nc.v4.f32((wq[0], wq[1], wq[2], wq[3]), [at]);
        mad.wide.u32(at, i, 16, ring);
        ld.global.v4.f32((h[0], h[1], h[2], z), [at]);
        // (w0 h0 + w1 h1 + w2 h2 + w3 a + a) scale, as `conv_batch` sums it, with its taps of 0: a token's is the same
        // bit for bit, of a step of it alone or of tokens each alone.
        let taps: [f32; 4];
        for j in 0..4 {
            mov.f32(taps[j], 0.0);
        }
        mul.rn.f32(v, wq[0], h[0]);
        fma.rn.f32(v, wq[1], h[1], v);
        fma.rn.f32(v, wq[2], h[2], v);
        fma.rn.f32(v, wq[3], a, v);
        fma.rn.f32(v, a, taps[0], v);
        fma.rn.f32(v, h[2], taps[1], v);
        fma.rn.f32(v, h[1], taps[2], v);
        fma.rn.f32(v, h[0], taps[3], v);
        add.rn.f32(v, v, a);
        mul.rn.f32(v, v, scale);
        st.global.v4.f32([at], (h[1], h[2], a, z));
        mad.wide.u32(at, i, 4, x);
        ld.global.f32(old, [at]);
        add.rn.f32(old, old, v);
        st.global.f32([at], old);
    }

    /// The experts' outputs of `tokens` tokens each alone, before their short convolution, as [`moe_res`] sums a
    /// token's: of token `ctaid.y` and channel `i`, of each of its 8 picks in their order, from +0, its weight times
    /// row `k` of its `y` `[tokens][8][n]` where its expert `ids[k]` has a slot of `table` below `slots`, else its
    /// slot `picks[k]` of the nodes' `cpu`, `[PARTS][most][len]`; into row `t` of `a`. `ids`, `wts` and `picks` are
    /// `[tokens][8]`. A thread a channel, the token along y.
    #[instances(1, 2, 4, 8)]
    pub extern "ptx-kernel" fn moe_rows<const PARTS: usize>(
        y: *const f32,
        wts: *const f32,
        ids: *const u32,
        table: *const u32,
        cpu: *const f32,
        picks: *const u32,
        a: *mut f32,
        n: u32,
        slots: u32,
        tokens: u32,
        most: u32,
        len: u32,
    ) {
        let (block, size, t, i, e, id, slot, k, token): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (c, q, r): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        mov.u32(token, ctaid.y);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        div.u32(q, i, len);
        rem.u32(r, i, len);
        setp.ge.u32(past, q, PARTS as u32);
        if past {
            ret();
        }
        setp.ge.u32(past, r, len);
        if past {
            ret();
        }
        let (a_, v, wt): (f32, f32, f32);
        let (named, held, absent): (pred, pred, pred);
        let at: u64;
        mov.f32(a_, 0.0);
        for j in 0..8 {
            mad.lo.u32(k, token, 8, j as u32);
            mad.wide.u32(at, k, 4, ids);
            ld.global.nc.u32(id, [at]);
            mad.wide.u32(at, k, 4, picks);
            ld.global.nc.u32(c, [at]);
            mad.wide.u32(at, k, 4, wts);
            ld.global.nc.f32(wt, [at]);
            setp.lt.u32(named, id, 128);
            mov.u32(slot, 0xffff_ffff);
            mad.wide.u32(at, id, 4, table);
            if named {
                ld.global.nc.u32(slot, [at]);
            }
            setp.lt.u32(held, slot, slots);
            mov.f32(v, 0.0);
            mad.lo.u32(e, k, n, i);
            mad.wide.u32(at, e, 4, y);
            if held {
                ld.global.nc.f32(v, [at]);
            }
            if held {
                bra(added);
            }
            setp.ge.u32(absent, c, most);
            if absent {
                bra(added);
            }
            mad.lo.u32(e, q, most, c);
            mad.lo.u32(e, e, len, r);
            mad.wide.u32(at, e, 4, cpu);
            ld.global.nc.f32(v, [at]);
            label(added);
            fma.rn.f32(a_, wt, v, a_);
        }
        mad.lo.u32(e, token, n, i);
        mad.wide.u32(at, e, 4, a);
        st.global.f32([at], a_);
    }

    /// The experts' outputs of a batch, before their short convolution: of token `ctaid.y` and channels `2 i` and `2 i
    /// + 1`, of each of its 8 picks in their order, from +0, its weight `wts[t][k]` times row `pos[t][k]` of `y`
    /// `[rows][half]`, of BF16 two a word, as the products write them, where the GPU worked it out, its row below
    /// `rows`, else its slot `picks[t][k]` of the nodes' `cpu`, `[PARTS][most][len]` of pairs of channels, `len = half
    /// / PARTS`; into row `t` of `a`. `wts`, `pos` and `picks` are `[tokens][8]`, `a` `[tokens][2 half]`. A thread a
    /// word of a row, `i`, the token along y.
    #[instances(1, 2, 4, 8)]
    pub extern "ptx-kernel" fn moe_sum<const PARTS: usize>(
        y: *const f32,
        wts: *const f32,
        pos: *const u32,
        cpu: *const f32,
        picks: *const u32,
        a: *mut f32,
        half: u32,
        tokens: u32,
        rows: u32,
        most: u32,
        len: u32,
    ) {
        let (block, size, t, i, e, row, k, total, n, c2): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (c, q, r): (u32, u32, u32);
        let (past, inside, absent): (pred, pred, pred);
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        shl.b32(n, half, 1);
        setp.ge.u32(past, i, half);
        if past {
            ret();
        }
        mov.u32(t, ctaid.y);
        setp.ge.u32(past, t, tokens);
        if past {
            ret();
        }
        div.u32(q, i, len);
        rem.u32(r, i, len);
        setp.ge.u32(past, q, PARTS as u32);
        if past {
            ret();
        }
        setp.ge.u32(past, r, len);
        if past {
            ret();
        }
        let (s0, s1, v0, v1, wt): (f32, f32, f32, f32, f32);
        mov.f32(s0, 0.0);
        mov.f32(s1, 0.0);
        mul.lo.u32(total, rows, half);
        for j in 0..8 {
            let (w, lo, hi): (u32, u32, u32);
            mad.lo.u32(k, t, 8, j as u32);
            mad.wide.u32(at, k, 4, wts);
            ld.global.nc.f32(wt, [at]);
            mad.wide.u32(at, k, 4, picks);
            ld.global.nc.u32(c, [at]);
            mad.wide.u32(at, k, 4, pos);
            ld.global.nc.u32(row, [at]);
            mov.f32(v0, 0.0);
            mov.f32(v1, 0.0);
            mov.u32(w, 0);
            setp.ge.u32(past, row, rows);
            if past {
                bra(nodes);
            }
            mad.lo.u32(e, row, half, i);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 4, y);
            if inside {
                ld.global.nc.u32(w, [at]);
            }
            shl.b32(lo, w, 16);
            and.b32(hi, w, 0xFFFF_0000);
            mov.b32(v0, lo);
            mov.b32(v1, hi);
            bra(added);
            label(nodes);
            setp.ge.u32(absent, c, most);
            if absent {
                bra(added);
            }
            mad.lo.u32(e, q, most, c);
            mad.lo.u32(e, e, len, r);
            mad.wide.u32(at, e, 8, cpu);
            ld.global.nc.v2.f32((v0, v1), [at]);
            label(added);
            fma.rn.f32(s0, wt, v0, s0);
            fma.rn.f32(s1, wt, v1, s1);
        }
        shl.b32(c2, i, 1);
        mad.lo.u32(e, t, n, c2);
        mad.wide.u32(at, e, 4, a);
        st.global.v2.f32([at], (s0, s1));
    }

    /// The f16 pair of the E2M1 codes of byte `B` of `w`, the low nibble's in the low half, times `sc`'s: a code `s e1
    /// e0 m` at bits 12..9 of a half is the half of its value times 2^-14, but for the sign, which `+ 7 s` moves to bit
    /// 15.
    fn e2m1_f16x2<const B: u32>(h: f16x2, w: u32, sc: f16x2) {
        let (lo, hi, u, s): (u32, u32, u32, u32);
        if B == 0 {
            shl.b32(lo, w, 9);
            shl.b32(hi, w, 21);
        } else if B == 1 {
            shl.b32(lo, w, 1);
            shl.b32(hi, w, 13);
        } else if B == 2 {
            shr.u32(lo, w, 7);
            shl.b32(hi, w, 5);
        } else {
            shr.u32(lo, w, 15);
            shr.u32(hi, w, 3);
        }
        and.b32(hi, hi, 0x1E00_0000);
        // (lo & 0x1E00) | hi.
        lop3.b32(u, lo, hi, 0x0000_1E00, 0xEC);
        and.b32(s, u, 0x1000_1000);
        mad.lo.u32(u, s, 7, u);
        mov.b32(h, u);
        mul.rn.f16x2(h, h, sc);
    }

    /// The SITU of a gate and an up, `beta tanh(g / beta) sigmoid(g) lb tanh(u / lb)`, into `g`, of `rb = 1 / beta`
    /// and `rl = 1 / lb`: each quotient a product, and those of `tanh` and `sigmoid` by `rcp.approx`, of an error of
    /// an ulp. With `div.rn` and `rcp.rn`, a block of `group_fp4::<1>`'s spent 29% of its time after its products, and
    /// 2048 tokens' pairs 1438 µs in place of 1258.
    fn situ_approx(g: f32, u: f32, beta: f32, rb: f32, lb: f32, rl: f32) {
        let (t, s, e): (f32, f32, f32);
        mul.rn.f32(t, g, rb);
        fast_tanh(t);
        mul.rn.f32(t, t, beta);
        mul.rn.f32(s, g, -1.442_695);
        ex2.approx.f32(s, s);
        add.rn.f32(s, s, 1.0);
        rcp.approx.f32(e, s);
        mul.rn.f32(t, t, e);
        mul.rn.f32(s, u, rl);
        fast_tanh(s);
        mul.rn.f32(s, s, lb);
        mul.rn.f32(g, t, s);
    }

    /// `tanh(v)`, into `v`, as [`tanh`] works it out but for its quotient, by `rcp.approx`.
    fn fast_tanh(v: f32) {
        let (a, e, d): (f32, f32, f32);
        abs.f32(a, v);
        mul.rn.f32(a, a, -2.885_39);
        ex2.approx.f32(e, a);
        mov.f32(d, 1.0);
        sub.rn.f32(d, d, e);
        add.rn.f32(e, e, 1.0);
        rcp.approx.f32(e, e);
        mul.rn.f32(d, d, e);
        copysign.f32(v, v, d);
    }

    /// The f16 pair of the E4M3 codes of bytes `B` and `B + 1` of `w`, the first's in the low half: a code's bits 6..0
    /// at bits 13..7 of a half are its value times 2^-8, its subnormals too, and its sign goes to bit 15.
    fn e4m3_f16x2<const B: u32>(h: f16x2, w: u32) {
        let (v, m, s): (u32, u32, u32);
        if B == 0 {
            prmt.b32(v, w, 0, 0x4140);
        } else {
            prmt.b32(v, w, 0, 0x4342);
        }
        shl.b32(m, v, 7);
        and.b32(m, m, 0x3F80_3F80);
        shl.b32(s, v, 8);
        // m | (s & 0x80008000).
        lop3.b32(m, m, s, 0x8000_8000, 0xF8);
        mov.b32(h, m);
    }

    /// Four values of a pair's row of the products, `v0` to `v3`, as two words of halves, the first value in the low
    /// half of `w[0]`: with `UP`, the SITU, which is under `beta lb` in magnitude, as f16; else the down's sums, which
    /// no such bound keeps from what f16 holds, as BF16.
    fn pack<const UP: usize>(w: [b32; 2], v0: f32, v1: f32, v2: f32, v3: f32) {
        if UP == 1 {
            let (lo, hi): (f16x2, f16x2);
            cvt.rn.f16x2.f32(lo, v1, v0);
            cvt.rn.f16x2.f32(hi, v3, v2);
            mov.b32(w[0], lo);
            mov.b32(w[1], hi);
        } else {
            let (lo, hi): (bf16x2, bf16x2);
            cvt.rn.bf16x2.f32(lo, v1, v0);
            cvt.rn.bf16x2.f32(hi, v3, v2);
            mov.b32(w[0], lo);
            mov.b32(w[1], hi);
        }
    }

    /// The sums of a block of `group_nvfp4`'s or `group_mxfp8`'s, `acc`, traded into `out` as kernite-dense's `gemm`
    /// trades its: with `UP`, first the SITU of each gate and up, rows g and g + 8 of tile `2 j + h`, into `acc[8 n + 4
    /// j + 2 h + p]`, of pair 2c + p of tile n; then each lane takes 4 values of pair g of each tile, `out[4 v + i]`,
    /// of lane `g / 2 + 4 ((4c + i) % 8)`.
    fn trade<const UP: usize>(acc: [f32; 64], out: [f32; 64], beta: f32, lb: f32) {
        let (c, g, src, odd, e): (u32, u32, u32, u32, u32);
        let (upper, odd_p): (pred, pred);
        let parts: [f32; 4];
        let (lo, hi): (f32, f32);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        let tiles = 16 - 8 * UP;
        if UP == 1 {
            let (rb, rl): (f32, f32);
            rcp.rn.f32(rb, beta);
            rcp.rn.f32(rl, lb);
            for n in 0..4 {
                for j in 0..2 {
                    for h in 0..2 {
                        for p in 0..2 {
                            let k = 16 * n + 8 * j + 4 * h + p;
                            situ_approx(acc[k], acc[k + 2], beta, rb, lb, rl);
                            mov.f32(acc[8 * n + 4 * j + 2 * h + p], acc[k]);
                        }
                    }
                }
            }
        }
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
            for t in 0..tiles {
                for r in 0..4 {
                    shfl.sync.idx.b32(parts[r], acc[4 * t + r], src, 31, 0xffffffff);
                }
                selp.f32(lo, parts[1], parts[0], odd_p);
                selp.f32(hi, parts[3], parts[2], odd_p);
                selp.f32(out[4 * t + i], hi, lo, upper);
            }
        }
    }

    /// The products of a batch's pairs of a token and an expert that the cache holds, in NVFP4, on the tensor cores in
    /// f16: with `UP` each pair's gate and up rows, as [`super::nvfp4_row`] has them, times its token's row of `x`
    /// `[tokens][64 steps]`, into the SITU of each, else its expert's rows times its row of `x` `[tokens][64 steps]`,
    /// the SITU that `UP` wrote, f16 two a word; into the pair's row of `y`, `quads` runs of 4 values, two words a run,
    /// as [`pack`] packs them. The matrix has `8 quads` rows with `UP`, `4 quads` else, of `64 steps` values, which
    /// the bank holds a step of 8 rows of together, [`super::nvfp4_run`]. f16 and BF16 of the pairs' rows, against
    /// f32, gave a prompt of 8192 tokens 141 MB more of the cache of experts at 2048 a step, and its steps 3.9% of
    /// their time.
    ///
    /// A block is a warp, `[4][8]`, as kernite-dense's `gemm`'s, of an item of 32 pairs of one expert: item `ctaid.y`
    /// has slot `items[2 ctaid.y]` and expert `items[2 ctaid.y + 1]`, and the pairs of rows `8 (ctaid.y + n nctaid.y) +
    /// i` of `y`, `n < 4` and `i < 8`, the rows of `x` without `UP`, whose tokens `toks` has with it; a slot not below
    /// `slots` and a token not below `tokens` sum 0. Of the matrix, a block has 4 tiles of 16 rows, `ctaid.x + m
    /// nctaid.x`; with `UP`, tile `2 j + h` is rows `16 (2 (ctaid.x + j nctaid.x) + h)` on, the gate rows of 8 pairs
    /// then their up rows, so that a lane has the gate and the up of its pairs. The products take each run of 32
    /// values of a row in an order of their own, lane `tid.x`'s being values `8 tid.x` to `8 tid.x + 7`, a word of
    /// codes under one scale. A scale, two to a `u16`, is the f16 of its value times 2^6, which times a code's value
    /// times 2^-14 is exact; the sums are times the expert's factor of `factors` `[128]` and 2^8 after. The lanes then
    /// trade the sums, as kernite-dense's `gemm`'s, until each has 4 of a pair's, which it writes.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn group_nvfp4<const UP: usize>(
        codes: *const u32,
        scales: *const u16,
        factors: *const f32,
        items: *const u32,
        toks: *const u32,
        x: *const f32,
        y: *mut f32,
        quads: u32,
        steps: u32,
        slots: u32,
        tokens: u32,
        beta: f32,
        lb: f32,
    ) {
        let (c, g, e, total, rows, nbx, nby, slot, expert, gq, tile, row): (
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
        let (tw, ts, tx, pairs, groups, st, two14): (u32, u32, u32, u32, u32, u32, f16x2);
        let (past, inside, upper): (pred, pred, pred);
        let at: u64;
        let f: f32;
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        shl.b32(groups, steps, 1);
        mov.u32(nbx, nctaid.x);
        mov.u32(nby, nctaid.y);
        if UP == 1 {
            shl.b32(rows, quads, 3);
        } else {
            shl.b32(rows, quads, 2);
        }
        setp.ge.u32(upper, c, 2);
        mov.b32(two14, 0x7400_7400);
        // The item's slot and expert, and the expert's factor, times 2^8.
        shl.b32(total, nby, 1);
        mov.u32(e, ctaid.y);
        shl.b32(e, e, 1);
        add.u32(row, e, 1);
        setp.ge.u32(past, row, total);
        if past {
            ret();
        }
        mad.wide.u32(at, e, 4, items);
        ld.global.nc.u32(slot, [at]);
        ld.global.nc.u32(expert, [at + 4]);
        mov.f32(f, 0.0);
        setp.ge.u32(past, expert, 128);
        if past {
            bra(factored);
        }
        mad.wide.u32(at, expert, 4, factors);
        ld.global.nc.f32(f, [at]);
        mul.rn.f32(f, f, 256.0);
        label(factored);
        // The words, the scales and the pairs' runs of `x`, of all the slots and tokens.
        mul.lo.u32(ts, slots, rows);
        mul.lo.u32(ts, ts, groups);
        shl.b32(tw, ts, 2);
        mul.lo.u32(tx, tokens, groups);
        shl.b32(tx, tx, 3);
        shl.b32(pairs, nby, 5);
        let acc: [f32; 64];
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        mov.u32(st, 0);
        label(top);
        setp.ge.u32(past, st, steps);
        if past {
            bra(done);
        }
        for q in 0..2 {
            // Of tile m's rows g and g + 8, the lane's word of run `2 st + q` and its scale: of the run `gq` of the
            // bank's, which holds a step of 8 rows together, [`super::nvfp4_run`].
            let word: [u32; 8];
            let sbits: [u16; 8];
            for i in 0..8 {
                mov.u32(word[i], 0);
                mov.u16(sbits[i], 0);
            }
            setp.ge.u32(past, slot, slots);
            if past {
                bra(weights_read);
            }
            for m in 0..4 {
                for h in 0..2 {
                    mov.u32(tile, ctaid.x);
                    if UP == 1 {
                        mad.lo.u32(tile, nbx, (m / 2) as u32, tile);
                        shl.b32(row, tile, 5);
                        add.u32(row, row, (16 * (m % 2) + 8 * h) as u32);
                    } else {
                        mad.lo.u32(tile, nbx, m as u32, tile);
                        shl.b32(row, tile, 4);
                        add.u32(row, row, (8 * h) as u32);
                    }
                    mad.lo.u32(row, slot, rows, row);
                    mul.lo.u32(gq, row, groups);
                    mad.lo.u32(gq, st, 16, gq);
                    mad.lo.u32(gq, g, 2, gq);
                    add.u32(gq, gq, q as u32);
                    shl.b32(e, gq, 2);
                    add.u32(e, e, c);
                    setp.lt.u32(inside, e, tw);
                    mad.wide.u32(at, e, 4, codes);
                    if inside {
                        ld.global.nc.u32(word[2 * m + h], [at]);
                    }
                    setp.lt.u32(inside, gq, ts);
                    mad.wide.u32(at, gq, 2, scales);
                    if inside {
                        ld.global.nc.u16(sbits[2 * m + h], [at]);
                    }
                }
            }
            label(weights_read);
            // The lane's scale of each row, the high byte's where it has values 16 on: the f16 of its value times 2^6.
            let sc: [f16x2; 8];
            for i in 0..8 {
                let (w, lo, hi): (u32, u32, u32);
                cvt.u32.u16(w, sbits[i]);
                and.b32(lo, w, 0x7F);
                shr.u32(hi, w, 8);
                and.b32(hi, hi, 0x7F);
                selp.u32(w, hi, lo, upper);
                shl.b32(w, w, 7);
                shl.b32(lo, w, 16);
                or.b32(w, w, lo);
                mov.b32(sc[i], w);
                mul.rn.f16x2(sc[i], sc[i], two14);
            }
            // Of tile n's pair g, the lane's values of the run, `b[4 n + 2 s + j]` of step s.
            let b: [f16x2; 16];
            for n in 0..4 {
                let pr: u32;
                mov.u32(tile, ctaid.y);
                mad.lo.u32(tile, nby, n as u32, tile);
                mad.lo.u32(pr, tile, 8, g);
                let v: [f32; 8];
                for i in 0..8 {
                    mov.f32(v[i], 0.0);
                }
                if UP == 1 {
                    let tok: u32;
                    setp.ge.u32(past, pr, pairs);
                    if past {
                        bra(read);
                    }
                    mad.wide.u32(at, pr, 4, toks);
                    ld.global.nc.u32(tok, [at]);
                    setp.ge.u32(past, tok, tokens);
                    if past {
                        bra(read);
                    }
                    mov.u32(row, tok);
                } else {
                    mov.u32(row, pr);
                }
                for s in 0..2 {
                    mul.lo.u32(e, row, groups);
                    mad.lo.u32(e, st, 2, e);
                    add.u32(e, e, q as u32);
                    shl.b32(e, e, 3);
                    mad.lo.u32(e, c, 2, e);
                    add.u32(e, e, s as u32);
                    setp.lt.u32(inside, e, tx);
                    if UP == 1 {
                        mad.wide.u32(at, e, 16, x);
                        if inside {
                            ld.global.nc.v4.f32((v[4 * s], v[4 * s + 1], v[4 * s + 2], v[4 * s + 3]), [at]);
                        }
                    } else {
                        mov.b32(b[4 * n + 2 * s], 0);
                        mov.b32(b[4 * n + 2 * s + 1], 0);
                        mad.wide.u32(at, e, 8, x);
                        if inside {
                            ld.global.nc.v2.b32((b[4 * n + 2 * s], b[4 * n + 2 * s + 1]), [at]);
                        }
                    }
                }
                label(read);
                if UP == 1 {
                    for s in 0..2 {
                        cvt.rn.f16x2.f32(b[4 * n + 2 * s], v[4 * s + 1], v[4 * s]);
                        cvt.rn.f16x2.f32(b[4 * n + 2 * s + 1], v[4 * s + 3], v[4 * s + 2]);
                    }
                }
            }
            for s in 0..2 {
                for m in 0..4 {
                    let a: [f16x2; 4];
                    if s == 0 {
                        e2m1_f16x2::<0>(a[0], word[2 * m], sc[2 * m]);
                        e2m1_f16x2::<0>(a[1], word[2 * m + 1], sc[2 * m + 1]);
                        e2m1_f16x2::<1>(a[2], word[2 * m], sc[2 * m]);
                        e2m1_f16x2::<1>(a[3], word[2 * m + 1], sc[2 * m + 1]);
                    } else {
                        e2m1_f16x2::<2>(a[0], word[2 * m], sc[2 * m]);
                        e2m1_f16x2::<2>(a[1], word[2 * m + 1], sc[2 * m + 1]);
                        e2m1_f16x2::<3>(a[2], word[2 * m], sc[2 * m]);
                        e2m1_f16x2::<3>(a[3], word[2 * m + 1], sc[2 * m + 1]);
                    }
                    for n in 0..4 {
                        let k = 16 * n + 4 * m;
                        mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                            (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                            (a[0], a[1], a[2], a[3]),
                            (b[4 * n + 2 * s], b[4 * n + 2 * s + 1]),
                            (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                        );
                    }
                }
            }
        }
        add.u32(st, st, 1);
        bra(top);
        label(done);
        for i in 0..64 {
            mul.rn.f32(acc[i], acc[i], f);
        }
        let out: [f32; 64];
        trade::<UP>(acc, out, beta, lb);
        // The pairs' runs, a grid's height of pairs apart, and of each a grid's width of quads apart: each round writes
        // the first, and moves the others down.
        let (col, first, wx, wy, nr, mr, t): (u32, u32, u32, u32, u32, u32, u32);
        let runs = 4 - 2 * UP;
        mov.u32(first, ctaid.x);
        mov.u32(e, ntid.x);
        mad.lo.u32(first, first, e, c);
        mul.lo.u32(wx, e, nbx);
        mov.u32(t, ctaid.y);
        mov.u32(e, ntid.y);
        mad.lo.u32(t, t, e, g);
        mul.lo.u32(wy, e, nby);
        mov.u32(nr, 0);
        label(each_pair);
        setp.ge.u32(past, nr, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, t, pairs);
        if past {
            bra(stored);
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_quad);
        setp.ge.u32(past, mr, runs as u32);
        if past {
            bra(quads_stored);
        }
        setp.ge.u32(past, col, quads);
        if past {
            bra(quads_stored);
        }
        let halves: [b32; 2];
        pack::<UP>(halves, out[0], out[1], out[2], out[3]);
        mad.lo.u32(e, t, quads, col);
        mad.wide.u32(at, e, 8, y);
        st.global.v2.b32([at], (halves[0], halves[1]));
        for i in 0..4 * runs - 4 {
            mov.f32(out[i], out[i + 4]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_quad);
        label(quads_stored);
        for i in 0..12 * runs {
            mov.f32(out[i], out[i + 4 * runs]);
        }
        add.u32(t, t, wy);
        add.u32(nr, nr, 1);
        bra(each_pair);
        label(stored);
    }

    /// The products of a batch's pairs of a token and an expert that the cache holds, in MXFP8, on the tensor cores in
    /// f16: with `UP` each pair's gate and up rows, interleaved, times its token's row of `x` `[tokens][32 groups]`,
    /// into the SITU of each, else its expert's rows times its row of `x` `[tokens][32 groups]`, the SITU that `UP`
    /// wrote, f16 two a word; into the pair's row of `y`, `quads` runs of 4 values, two words a run, as [`pack`] packs
    /// them. The matrix has `8 quads` rows with `UP`, `4 quads` else, of `32 groups` values.
    ///
    /// A block is a warp, `[4][8]`, as kernite-dense's `gemm`'s, of an item of 32 pairs of one expert: item `ctaid.y`
    /// has slot `items[2 ctaid.y]` and expert `items[2 ctaid.y + 1]`, and the pairs of rows `8 (ctaid.y + n nctaid.y) +
    /// i` of `y`, `n < 4` and `i < 8`, the rows of `x` without `UP`, whose tokens `toks` has with it; a slot not below
    /// `slots` and a token not below `tokens` sum 0. Of the matrix, a block has 4 tiles of 16 rows, `ctaid.x + m
    /// nctaid.x`; with `UP`, tile `2 j + h` has the gate rows of the 8 intermediates from `16 (ctaid.x + j nctaid.x) +
    /// 8 h`, then their up rows, so that a lane has the gate and the up of its pairs. The products take each run of 32
    /// values of a row in an order of their own, lane `tid.x`'s being values `8 tid.x` to `8 tid.x + 7`, two words of
    /// codes. The codes are f16 of their values times 2^-8, exactly, and the scale of each run of a row, UE8M0, times
    /// 2^8, is each tile's sums' factor after its two steps; the sums are times the expert's factor of `factors`
    /// `[128]` after. The lanes then trade the sums, as kernite-dense's `gemm`'s, until each has 4 of a pair's, which
    /// it writes.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn group_mxfp8<const UP: usize>(
        codes: *const u32,
        scales: *const u8,
        factors: *const f32,
        items: *const u32,
        toks: *const u32,
        x: *const f32,
        y: *mut f32,
        quads: u32,
        groups: u32,
        slots: u32,
        tokens: u32,
        beta: f32,
        lb: f32,
    ) {
        let (c, g, e, total, rows, nbx, nby, slot, expert, gq, tile, row): (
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
        let (tw, ts, tx, pairs): (u32, u32, u32, u32);
        let (past, inside, upper): (pred, pred, pred);
        let at: u64;
        let f: f32;
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(nbx, nctaid.x);
        mov.u32(nby, nctaid.y);
        if UP == 1 {
            shl.b32(rows, quads, 3);
        } else {
            shl.b32(rows, quads, 2);
        }
        // The item's slot and expert, and the expert's factor.
        shl.b32(total, nby, 1);
        mov.u32(e, ctaid.y);
        shl.b32(e, e, 1);
        add.u32(row, e, 1);
        setp.ge.u32(past, row, total);
        if past {
            ret();
        }
        mad.wide.u32(at, e, 4, items);
        ld.global.nc.u32(slot, [at]);
        ld.global.nc.u32(expert, [at + 4]);
        mov.f32(f, 0.0);
        setp.ge.u32(past, expert, 128);
        if past {
            bra(factored);
        }
        mad.wide.u32(at, expert, 4, factors);
        ld.global.nc.f32(f, [at]);
        label(factored);
        // The words, the scales and the pairs' runs of `x`, of all the slots and tokens.
        mul.lo.u32(ts, slots, rows);
        mul.lo.u32(ts, ts, groups);
        shl.b32(tw, ts, 2);
        // Of the words, pairs of them.
        mul.lo.u32(tx, tokens, groups);
        shl.b32(tx, tx, 3);
        shl.b32(pairs, nby, 5);
        let acc: [f32; 64];
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        mov.u32(gq, 0);
        label(top);
        setp.ge.u32(past, gq, groups);
        if past {
            bra(done);
        }
        // Of tile m's rows g and g + 8, the lane's two words of run gq and its scale.
        let word: [u32; 16];
        let sbits: [u16; 8];
        for i in 0..16 {
            mov.u32(word[i], 0);
        }
        for i in 0..8 {
            mov.u16(sbits[i], 0);
        }
        setp.ge.u32(past, slot, slots);
        if past {
            bra(weights_read);
        }
        for m in 0..4 {
            for h in 0..2 {
                mov.u32(tile, ctaid.x);
                if UP == 1 {
                    mad.lo.u32(tile, nbx, (m / 2) as u32, tile);
                    shl.b32(row, tile, 5);
                    mad.lo.u32(row, g, 2, row);
                    add.u32(row, row, (16 * (m % 2) + h) as u32);
                } else {
                    mad.lo.u32(tile, nbx, m as u32, tile);
                    mad.lo.u32(row, tile, 16, g);
                    add.u32(row, row, (8 * h) as u32);
                }
                mad.lo.u32(row, slot, rows, row);
                mad.lo.u32(e, row, groups, gq);
                shl.b32(e, e, 2);
                add.u32(e, e, c);
                setp.lt.u32(inside, e, tw);
                mad.wide.u32(at, e, 8, codes);
                if inside {
                    ld.global.nc.v2.u32((word[4 * m + 2 * h], word[4 * m + 2 * h + 1]), [at]);
                }
                mad.lo.u32(e, row, groups, gq);
                setp.lt.u32(inside, e, ts);
                mad.wide.u32(at, e, 1, scales);
                if inside {
                    ld.global.nc.u8(sbits[2 * m + h], [at]);
                }
            }
        }
        label(weights_read);
        // Each row's factor of its sums, its scale times 2^8: `2^(s + 8 - 127)`.
        let sf: [f32; 8];
        for i in 0..8 {
            let w: u32;
            cvt.u32.u16(w, sbits[i]);
            add.u32(w, w, 8);
            shl.b32(w, w, 23);
            mov.b32(sf[i], w);
        }
        // Of tile n's pair g, the lane's values of the run, `b[4 n + 2 s + j]` of step s.
        let b: [f16x2; 16];
        for n in 0..4 {
            let pr: u32;
            mov.u32(tile, ctaid.y);
            mad.lo.u32(tile, nby, n as u32, tile);
            mad.lo.u32(pr, tile, 8, g);
            let v: [f32; 8];
            for i in 0..8 {
                mov.f32(v[i], 0.0);
            }
            if UP == 1 {
                let tok: u32;
                setp.ge.u32(past, pr, pairs);
                if past {
                    bra(read);
                }
                mad.wide.u32(at, pr, 4, toks);
                ld.global.nc.u32(tok, [at]);
                setp.ge.u32(past, tok, tokens);
                if past {
                    bra(read);
                }
                mov.u32(row, tok);
            } else {
                mov.u32(row, pr);
            }
            for s in 0..2 {
                mad.lo.u32(e, row, groups, gq);
                shl.b32(e, e, 3);
                mad.lo.u32(e, c, 2, e);
                add.u32(e, e, s as u32);
                setp.lt.u32(inside, e, tx);
                if UP == 1 {
                    mad.wide.u32(at, e, 16, x);
                    if inside {
                        ld.global.nc.v4.f32((v[4 * s], v[4 * s + 1], v[4 * s + 2], v[4 * s + 3]), [at]);
                    }
                } else {
                    mov.b32(b[4 * n + 2 * s], 0);
                    mov.b32(b[4 * n + 2 * s + 1], 0);
                    mad.wide.u32(at, e, 8, x);
                    if inside {
                        ld.global.nc.v2.b32((b[4 * n + 2 * s], b[4 * n + 2 * s + 1]), [at]);
                    }
                }
            }
            label(read);
            if UP == 1 {
                for s in 0..2 {
                    cvt.rn.f16x2.f32(b[4 * n + 2 * s], v[4 * s + 1], v[4 * s]);
                    cvt.rn.f16x2.f32(b[4 * n + 2 * s + 1], v[4 * s + 3], v[4 * s + 2]);
                }
            }
        }
        for m in 0..4 {
            let part: [f32; 16];
            for i in 0..16 {
                mov.f32(part[i], 0.0);
            }
            for s in 0..2 {
                let a: [f16x2; 4];
                e4m3_f16x2::<0>(a[0], word[4 * m + s]);
                e4m3_f16x2::<0>(a[1], word[4 * m + 2 + s]);
                e4m3_f16x2::<2>(a[2], word[4 * m + s]);
                e4m3_f16x2::<2>(a[3], word[4 * m + 2 + s]);
                for n in 0..4 {
                    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                        (part[4 * n], part[4 * n + 1], part[4 * n + 2], part[4 * n + 3]),
                        (a[0], a[1], a[2], a[3]),
                        (b[4 * n + 2 * s], b[4 * n + 2 * s + 1]),
                        (part[4 * n], part[4 * n + 1], part[4 * n + 2], part[4 * n + 3]),
                    );
                }
            }
            for n in 0..4 {
                for r in 0..4 {
                    let k = 16 * n + 4 * m + r;
                    fma.rn.f32(acc[k], part[4 * n + r], sf[2 * m + r / 2], acc[k]);
                }
            }
        }
        add.u32(gq, gq, 1);
        bra(top);
        label(done);
        for i in 0..64 {
            mul.rn.f32(acc[i], acc[i], f);
        }
        let out: [f32; 64];
        trade::<UP>(acc, out, beta, lb);
        // The pairs' runs, a grid's height of pairs apart, and of each a grid's width of quads apart: each round writes
        // the first, and moves the others down.
        let (col, first, wx, wy, nr, mr, t): (u32, u32, u32, u32, u32, u32, u32);
        let runs = 4 - 2 * UP;
        mov.u32(first, ctaid.x);
        mov.u32(e, ntid.x);
        mad.lo.u32(first, first, e, c);
        mul.lo.u32(wx, e, nbx);
        mov.u32(t, ctaid.y);
        mov.u32(e, ntid.y);
        mad.lo.u32(t, t, e, g);
        mul.lo.u32(wy, e, nby);
        mov.u32(nr, 0);
        label(each_pair);
        setp.ge.u32(past, nr, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, t, pairs);
        if past {
            bra(stored);
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_quad);
        setp.ge.u32(past, mr, runs as u32);
        if past {
            bra(quads_stored);
        }
        setp.ge.u32(past, col, quads);
        if past {
            bra(quads_stored);
        }
        let halves: [b32; 2];
        pack::<UP>(halves, out[0], out[1], out[2], out[3]);
        mad.lo.u32(e, t, quads, col);
        mad.wide.u32(at, e, 8, y);
        st.global.v2.b32([at], (halves[0], halves[1]));
        for i in 0..4 * runs - 4 {
            mov.f32(out[i], out[i + 4]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_quad);
        label(quads_stored);
        for i in 0..12 * runs {
            mov.f32(out[i], out[i + 4 * runs]);
        }
        add.u32(t, t, wy);
        add.u32(nr, nr, 1);
        bra(each_pair);
        label(stored);
    }

    /// The two f16 of word `w`, the low half's first, into `lo` and `hi`.
    fn halves(w: b32, lo: f32, hi: f32) {
        let hs: f16x2;
        let (h0, h1): (f16, f16);
        mov.b32(hs, w);
        mov.b32((h0, h1), hs);
        cvt.f32.f16(lo, h0);
        cvt.f32.f16(hi, h1);
    }

    /// Of each row of `x` `[rows][64 steps]`, of f32, or with `HALF` of f16 two a word, as the gate and up's products
    /// write the SITU, [`pack`], its two terms of NVFP4, which [`group_fp4`] multiplies: the row's scale `g`, its
    /// largest magnitude over 6 times 448, into `gs`; of each 16 values, an E4M3 scale, their largest magnitude over 6
    /// g, and their E2M1 codes, each value over the scale times g, each rounded to the nearest and held to the largest;
    /// then the same of what those leave of the values, under the same g. Of each run of 64 values, `codes` has 16
    /// words, `[4][2][2]`: of lane `l` of a product, of each term, values `8 l` to `8 l + 7`, then those 32 on, value
    /// `i` of a word in its nibble `i`; and `scales` 2, the 4 scales of each term, the first in the low byte.
    ///
    /// A warp a row, `tid.y + ntid.y ctaid.y`, of a grid of one block along x, and a lane a run, `tid.x` and every
    /// `ntid.x` after: the lanes find the row's largest magnitude first, then read the row again. A warp past the rows
    /// reads and writes nothing.
    #[cfg(feature = "blackwell")]
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn quantize<const HALF: usize>(
        x: *const f32,
        codes: *mut u32,
        scales: *mut u32,
        gs: *mut f32,
        steps: u32,
        rows: u32,
    ) {
        let (row, j, e, stride, units, words, pairs, row_lane): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, inside, some): (pred, pred, pred);
        let at: u64;
        let (amax, got, g, ig, a): (f32, f32, f32, f32, f32);
        mov.u32(row, ctaid.y);
        mov.u32(e, ntid.y);
        mov.u32(j, tid.y);
        mad.lo.u32(row, row, e, j);
        mov.u32(stride, ntid.x);
        mov.u32(e, nctaid.x);
        mul.lo.u32(stride, stride, e);
        mov.u32(j, ctaid.x);
        mov.u32(e, ntid.x);
        mov.u32(words, tid.x);
        mad.lo.u32(j, j, e, words);
        mul.lo.u32(pairs, rows, steps);
        shl.b32(units, pairs, 4);
        shl.b32(words, pairs, 2);
        // The row's largest magnitude.
        mov.f32(amax, 0.0);
        label(scan);
        setp.ge.u32(past, j, steps);
        if past {
            bra(scanned);
        }
        for u in 0..16 {
            let v: [f32; 4];
            mad.lo.u32(e, row, steps, j);
            shl.b32(e, e, 4);
            add.u32(e, e, u as u32);
            setp.lt.u32(inside, e, units);
            for i in 0..4 {
                mov.f32(v[i], 0.0);
            }
            if HALF == 0 {
                mad.wide.u32(at, e, 16, x);
                if inside {
                    ld.global.nc.v4.f32((v[0], v[1], v[2], v[3]), [at]);
                }
            } else {
                let (w0, w1): (b32, b32);
                mov.b32(w0, 0);
                mov.b32(w1, 0);
                mad.wide.u32(at, e, 8, x);
                if inside {
                    ld.global.nc.v2.b32((w0, w1), [at]);
                }
                halves(w0, v[0], v[1]);
                halves(w1, v[2], v[3]);
            }
            for i in 0..4 {
                abs.f32(a, v[i]);
                max.f32(amax, amax, a);
            }
        }
        add.u32(j, j, stride);
        bra(scan);
        label(scanned);
        for apart in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, amax, apart, 31, 0xffffffff);
            max.f32(amax, amax, got);
        }
        mul.rn.f32(g, amax, 1.0 / 2688.0);
        rcp.rn.f32(ig, g);
        setp.gt.f32(some, g, 0.0);
        if !some {
            mov.f32(ig, 0.0);
        }
        mov.u32(e, tid.x);
        setp.gt.u32(past, e, 0);
        if past {
            bra(kept);
        }
        mov.u32(e, ctaid.x);
        setp.gt.u32(past, e, 0);
        if past {
            bra(kept);
        }
        setp.lt.u32(inside, row, rows);
        mad.wide.u32(at, row, 4, gs);
        if inside {
            st.global.f32([at], g);
        }
        label(kept);
        // Each run: the scales and codes of each 16 values, and again of what they leave.
        mov.u32(j, ctaid.x);
        mov.u32(e, ntid.x);
        mov.u32(row_lane, tid.x);
        mad.lo.u32(j, j, e, row_lane);
        label(each);
        setp.ge.u32(past, j, steps);
        if past {
            bra(done);
        }
        let v: [f32; 64];
        for u in 0..16 {
            mad.lo.u32(e, row, steps, j);
            shl.b32(e, e, 4);
            add.u32(e, e, u as u32);
            setp.lt.u32(inside, e, units);
            for i in 0..4 {
                mov.f32(v[4 * u + i], 0.0);
            }
            if HALF == 0 {
                mad.wide.u32(at, e, 16, x);
                if inside {
                    ld.global.nc.v4.f32((v[4 * u], v[4 * u + 1], v[4 * u + 2], v[4 * u + 3]), [at]);
                }
            } else {
                let (w0, w1): (b32, b32);
                mov.b32(w0, 0);
                mov.b32(w1, 0);
                mad.wide.u32(at, e, 8, x);
                if inside {
                    ld.global.nc.v2.b32((w0, w1), [at]);
                }
                halves(w0, v[4 * u], v[4 * u + 1]);
                halves(w1, v[4 * u + 2], v[4 * u + 3]);
            }
        }
        // `w[2 (4 t + q) + i]`: of term t, values 8 i on of the 16 of `q`; `sw[t]` the term's 4 scales.
        let w: [u32; 16];
        let sw: [u32; 2];
        for t in 0..2 {
            let (bm, sd, sdg, inv): ([f32; 4], [f32; 4], [f32; 4], [f32; 4]);
            let sc: [b16; 2];
            for q in 0..4 {
                mov.f32(bm[q], 0.0);
                for i in 0..16 {
                    abs.f32(a, v[16 * q + i]);
                    max.f32(bm[q], bm[q], a);
                }
                mul.rn.f32(bm[q], bm[q], ig);
                mul.rn.f32(bm[q], bm[q], 1.0 / 6.0);
            }
            for p in 0..2 {
                let hs: f16x2;
                let (h0, h1): (f16, f16);
                cvt.rn.satfinite.e4m3x2.f32(sc[p], bm[2 * p + 1], bm[2 * p]);
                cvt.rn.f16x2.e4m3x2(hs, sc[p]);
                mov.b32((h0, h1), hs);
                cvt.f32.f16(sd[2 * p], h0);
                cvt.f32.f16(sd[2 * p + 1], h1);
            }
            mov.b32(sw[t], (sc[0], sc[1]));
            for q in 0..4 {
                mul.rn.f32(sdg[q], sd[q], g);
                rcp.rn.f32(inv[q], sdg[q]);
                setp.gt.f32(some, sdg[q], 0.0);
                if !some {
                    mov.f32(inv[q], 0.0);
                }
                // The codes, and of the first term what they leave of the values.
                for i in 0..2 {
                    let cs: [b8; 4];
                    for b in 0..4 {
                        let (lo, hi): (f32, f32);
                        let k = 16 * q + 8 * i + 2 * b;
                        mul.rn.f32(lo, v[k], inv[q]);
                        mul.rn.f32(hi, v[k + 1], inv[q]);
                        cvt.rn.satfinite.e2m1x2.f32(cs[b], hi, lo);
                        if t == 0 {
                            let (f0, f1): (f32, f32);
                            let hc: f16x2;
                            let (h0, h1): (f16, f16);
                            cvt.rn.f16x2.e2m1x2(hc, cs[b]);
                            mov.b32((h0, h1), hc);
                            cvt.f32.f16(f0, h0);
                            cvt.f32.f16(f1, h1);
                            mul.rn.f32(f0, f0, sdg[q]);
                            mul.rn.f32(f1, f1, sdg[q]);
                            sub.rn.f32(v[k], v[k], f0);
                            sub.rn.f32(v[k + 1], v[k + 1], f1);
                        }
                    }
                    mov.b32(w[2 * (4 * t + q) + i], (cs[0], cs[1], cs[2], cs[3]));
                }
            }
        }
        // Lane l's words of the run: values 8 l on, then 32 on, of each term; the 16 of q = 2 r + l / 2, half l % 2.
        for l in 0..4 {
            mad.lo.u32(e, row, steps, j);
            shl.b32(e, e, 2);
            add.u32(e, e, l as u32);
            setp.lt.u32(inside, e, words);
            mad.wide.u32(at, e, 16, codes);
            let (q0, q1) = (l / 2, 2 + l / 2);
            if inside {
                st.global.v4.u32(
                    [at],
                    (w[2 * q0 + l % 2], w[2 * q1 + l % 2], w[2 * (4 + q0) + l % 2], w[2 * (4 + q1) + l % 2]),
                );
            }
        }
        mad.lo.u32(e, row, steps, j);
        setp.lt.u32(inside, e, pairs);
        mad.wide.u32(at, e, 8, scales);
        if inside {
            st.global.v2.u32([at], (sw[0], sw[1]));
        }
        add.u32(j, j, stride);
        bra(each);
        label(done);
    }

    /// The products of a batch's pairs of a token and an expert that the cache holds, in NVFP4, on the tensor cores in
    /// FP4, of `sm_120`'s family: as [`group_nvfp4`]'s, of its items, tiles, lanes and order of a run, but of the two
    /// terms of NVFP4 of `x` that [`quantize`] writes, `xc`, `xs` and `xg`, of `64 steps` values a row: the rows of the
    /// tokens with `UP`, of the pairs else. A block is 4 of `group_nvfp4`'s, `[4][8][4]`, warp `tid.z` of `ctaid.x
    /// ntid.z + tid.z` of `nctaid.x ntid.z` along the rows, of one item, whose `x` they share. A product, `mma`'s
    /// `m16n8k64` with a UE4M3 scale of each 16 values, takes runs `2 s` and `2 s + 1` of a row at once, the scales of
    /// the matrix's from the lanes of even `tid.x` for row `g` of a tile and of odd for row `g + 8`, and the x's from
    /// each lane for its pair `g`; each product is of both terms, on the matrix's codes. The sums are times the
    /// expert's factor of `factors` `[128]` and that of the pair's row of `xg` after, then traded and written as
    /// `group_nvfp4`'s. The block copies each step's codes, scales and x to shared memory, `cp.async`, a step before
    /// it multiplies them: as the bank lays out a step of 8 rows, [`super::nvfp4_run`], a warp's copy of a step's
    /// codes or scales is whole lines of memory, which it starts once a step, past the compares that bound its lanes'
    /// bits. Two stages, 24 KB, leave room for four blocks an SM, as its 128 registers do: of a prompt of 8192 tokens,
    /// where it copied and compared in each half of a step, it took 303 ms, 291 once a step, and 280 of four blocks an
    /// SM, where three were of 132 registers; with four stages, 47 KB, two blocks of a full visit's 4446 took 1037 us,
    /// three 948.
    #[cfg(feature = "blackwell")]
    #[instances(0, 1)]
    #[maxnreg(128)]
    pub extern "ptx-kernel" fn group_fp4<const UP: usize>(
        codes: *const u32,
        scales: *const u16,
        factors: *const f32,
        items: *const u32,
        toks: *const u32,
        xc: *const u32,
        xs: *const u32,
        xg: *const f32,
        y: *mut f32,
        quads: u32,
        steps: u32,
        slots: u32,
        tokens: u32,
        beta: f32,
        lb: f32,
    ) {
        let (c, g, e, total, rows, nbx, nby, slot, expert, s, tile, row, groups): (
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
        let (tw, ts, tx, txs, pairs, xrows): (u32, u32, u32, u32, u32, u32);
        let (past, inside, odd): (pred, pred, pred);
        let at: u64;
        let f: f32;
        let z: u16;
        mov.u16(z, 0);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(nbx, nctaid.x);
        mov.u32(nby, nctaid.y);
        and.b32(e, c, 1);
        setp.ne.u32(odd, e, 0);
        if UP == 1 {
            shl.b32(rows, quads, 3);
        } else {
            shl.b32(rows, quads, 2);
        }
        shl.b32(groups, steps, 1);
        // The item's slot and expert, and the expert's factor; a slot past the bank's sums 0.
        shl.b32(total, nby, 1);
        mov.u32(e, ctaid.y);
        shl.b32(e, e, 1);
        add.u32(row, e, 1);
        setp.ge.u32(past, row, total);
        if past {
            ret();
        }
        mad.wide.u32(at, e, 4, items);
        ld.global.nc.u32(slot, [at]);
        ld.global.nc.u32(expert, [at + 4]);
        mov.f32(f, 0.0);
        setp.ge.u32(past, expert, 128);
        if past {
            bra(factored);
        }
        mad.wide.u32(at, expert, 4, factors);
        ld.global.nc.f32(f, [at]);
        label(factored);
        // The runs of 16 bytes and the words of scales of all the slots, and the 16 bytes of codes and 8 of scales of
        // `x`.
        mul.lo.u32(ts, slots, rows);
        mul.lo.u32(tw, ts, groups);
        mul.lo.u32(ts, ts, steps);
        shl.b32(pairs, nby, 5);
        if UP == 1 {
            mov.u32(xrows, tokens);
        } else {
            mov.u32(xrows, pairs);
        }
        mul.lo.u32(txs, xrows, steps);
        shl.b32(tx, txs, 2);
        // The block's warps, warp `w = tid.z`, and lane `L = c + 4 g` of each: warp tile `X = ctaid.x ntid.z + w` of
        // `NX = nctaid.x ntid.z` along the rows. A slot past the bank's, and a pair of no token, read past the memory
        // they would read, as zeros.
        let (w, lane, xn, nx, base, sc): (u32, u32, u32, u32, u32, u32);
        let zr: b32;
        mov.b32(zr, 0);
        mov.u32(w, tid.z);
        mad.lo.u32(lane, g, 4, c);
        mov.u32(e, ntid.z);
        mov.u32(xn, ctaid.x);
        mad.lo.u32(xn, xn, e, w);
        mul.lo.u32(nx, nbx, e);
        let sq: u32;
        min.u32(sq, slot, slots);
        // Lane `(c, g)` copies a step's run `2 s + q` of row `g + 8 h` of each of the warp's tiles, `h = c % 2` and `q
        // = c / 2`, the row g of matrix c that `ldmatrix` takes: as the bank lays out a step of 8 rows in 256 bytes,
        // [`nvfp4_run`], a warp's copy of a tile is 4 whole lines of memory; and its words `32 j + L` of the warp's 64
        // of scales, of tile `2 j + q`, `q = L / 16`, of row `sg + 8 sh`, `sg = L % 16 / 2` and `sh = L % 2`, the
        // warp's 8 sectors. Row `gg + 8 h` of tile m is `rm[m] + gg + 8 h`, `rm[m] = 32 (X + NX m / 2) + 16 (m % 2)`
        // with `UP` and else `16 (X + NX m)`; the rows of scales are `rs[j] + sg + 8 sh` past `16 q`, `rs[j] = 32 (X +
        // NX j)`, with `UP`, and else past `16 NX q`, `rs[j] = 16 (X + 2 NX j)`. kernite knows no bound of a lane's
        // bits, which compares give where they are used.
        let (kh, kq, cq, sg, sh, nx16): (u32, u32, u32, u32, u32, u32);
        and.b32(kh, c, 1);
        shr.u32(kq, c, 1);
        shr.u32(cq, lane, 4);
        and.b32(sg, lane, 15);
        shr.u32(sg, sg, 1);
        and.b32(sh, lane, 1);
        shl.b32(nx16, nx, 4);
        let (rm, rs): ([u32; 4], [u32; 2]);
        for m in 0..4 {
            if UP == 1 {
                mad.lo.u32(tile, nx, (m / 2) as u32, xn);
                shl.b32(rm[m], tile, 5);
                add.u32(rm[m], rm[m], (16 * (m % 2)) as u32);
            } else {
                mad.lo.u32(tile, nx, m as u32, xn);
                shl.b32(rm[m], tile, 4);
            }
        }
        for j in 0..2 {
            if UP == 1 {
                mad.lo.u32(tile, nx, j as u32, xn);
                shl.b32(rs[j], tile, 5);
            } else {
                mad.lo.u32(tile, nx, (2 * j) as u32, xn);
                shl.b32(rs[j], tile, 4);
            }
        }
        // Thread (c, g, w) copies a step's 16 bytes `c` of pair g of tile w, `8 (ctaid.y + w nctaid.y) + g`, of its
        // row of `x`, `xq`, `xrows` where it has none, which reads past `x`, as zeros; and with `c < 2`, term c's
        // scales. With `UP`, the thread loads the pair's row of `toks` once, and each step's compare keeps it inside.
        let (pr, xr, xq, tx2, sr, dc, ds): (u32, u32, u32, u32, u32, u32, u32);
        mov.u32(tile, ctaid.y);
        mad.lo.u32(tile, nby, w, tile);
        mad.lo.u32(pr, tile, 8, g);
        shl.b32(tx2, txs, 1);
        // Two stages of a step's operands in shared memory: the warps' codes, `[4][4][32]` runs of 16 bytes, of tile
        // m and warp w at `2048 m + 512 w`, lane L's at 16 L, as `ldmatrix` takes them; their scales, `[2][4][32]`
        // words, words `32 j + L` of warp w at `512 j + 128 w + 4 L`, rows `g` and `g + 8` of a tile together; of `x`,
        // `[4][8][4]` runs of 16 bytes, of tile n, pair g, lane c, and its scales, `[4][8][2]` words 16 bytes a pair
        // apart, as a block of `[4][8]` keeps its threads apart. Each tile's place is past the others', for kernite to
        // keep the threads apart. A step is copied a step ahead, `cp.async`, as the step before is multiplied.
        let wc0: shared<[u32; 2048], 16>;
        let wc1: shared<[u32; 2048], 16>;
        let ws0: shared<[u32; 256], 16>;
        let ws1: shared<[u32; 256], 16>;
        let xc0: shared<[u32; 512], 16>;
        let xc1: shared<[u32; 512], 16>;
        let xs0: shared<[u32; 128], 16>;
        let xs1: shared<[u32; 128], 16>;
        let (woff, wcopy, soff, sread, xoff, xread, xsoff, xsread): (u32, u32, u32, u32, u32, u32, u32, u32);
        mul.lo.u32(woff, lane, 16);
        mad.lo.u32(woff, w, 512, woff);
        mul.lo.u32(wcopy, g, 16);
        mad.lo.u32(wcopy, c, 128, wcopy);
        mad.lo.u32(wcopy, w, 512, wcopy);
        mul.lo.u32(soff, lane, 4);
        mad.lo.u32(soff, w, 128, soff);
        mul.lo.u32(sread, g, 8);
        mad.lo.u32(sread, w, 128, sread);
        mul.lo.u32(xoff, lane, 16);
        mad.lo.u32(xoff, w, 512, xoff);
        mul.lo.u32(xread, lane, 16);
        mul.lo.u32(xsoff, c, 4);
        mad.lo.u32(xsoff, g, 16, xsoff);
        mad.lo.u32(xsoff, w, 128, xsoff);
        mul.lo.u32(xsread, g, 16);
        // Each thread's places of each stage are zeros first, which no copy changes of a row past its memory, as such a
        // row is past it at each step.
        setp.ge.u32(past, c, 4);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, g, 8);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, w, 4);
        if past {
            bra(zeroed);
        }
        for j4 in 0..2 {
            if j4 == 0 {
                mov.u32(base, wc0);
            }
            if j4 == 1 {
                mov.u32(base, wc1);
            }
            add.u32(base, base, wcopy);
            for m in 0..4 {
                st.shared.v4.b32([base + (2048 * m) as u32], (zr, zr, zr, zr));
            }
            if j4 == 0 {
                mov.u32(base, ws0);
            }
            if j4 == 1 {
                mov.u32(base, ws1);
            }
            add.u32(base, base, soff);
            for j in 0..2 {
                st.shared.b32([base + (512 * j) as u32], zr);
            }
            if j4 == 0 {
                mov.u32(base, xc0);
            }
            if j4 == 1 {
                mov.u32(base, xc1);
            }
            add.u32(base, base, xoff);
            st.shared.v4.b32([base], (zr, zr, zr, zr));
        }
        setp.ge.u32(past, c, 2);
        if past {
            bra(zeroed);
        }
        for j4 in 0..2 {
            if j4 == 0 {
                mov.u32(base, xs0);
            }
            if j4 == 1 {
                mov.u32(base, xs1);
            }
            add.u32(base, base, xsoff);
            st.shared.b32([base], zr);
        }
        label(zeroed);
        // With `UP`, the row of `x` of the thread's pair, loaded once, `xrows` past the pairs, which copies nothing.
        if UP == 1 {
            mov.u32(xr, xrows);
            setp.ge.u32(past, pr, pairs);
            if past {
                bra(tokened);
            }
            mad.wide.u32(at, pr, 4, toks);
            ld.global.nc.u32(xr, [at]);
            label(tokened);
            min.u32(xq, xr, xrows);
        }
        let acc: [f32; 64];
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        // A step's operands: of tile m, `wa[4 m..4 m + 4]` the lane's words of runs `2 s` and `2 s + 1` of rows g and
        // g + 8, and `sa[m]` the 4 scales of the two runs of the row that the lane gives them of; of tile n, `xb[4 n +
        // 2 t + q]` the lane's word of term t of the 32 values `32 q` on of the row of `x` of pair g, and `sb[2 n + t]`
        // the term's 4 scales. Zeros first, as a way past the products of a step reads them unloaded.
        let (wa, xb): ([b32; 16], [b32; 16]);
        let (sa, s0, s1): ([u32; 4], u32, u32);
        let sb: [u32; 8];
        for i in 0..16 {
            mov.b32(wa[i], 0);
            mov.b32(xb[i], 0);
        }
        for i in 0..8 {
            mov.u32(sb[i], 0);
        }
        for i in 0..4 {
            mov.u32(sa[i], 0);
        }
        // Round `s` of 2 steps: in its step k, each thread waits for its copies of step `s + k - 1` and the block
        // for all of them, at the barrier, past which each is done with stage k, of step `s + k - 2`, which it copies
        // step `s + k` into, as it multiplies step `s + k - 1`, of stage `(k + 1) % 2`, where it is one. Round 0
        // copies step 0 alone. The rounds end at the top alone, where the copies in flight are those of the stage
        // the round after reads first.
        let steps1: u32;
        add.u32(steps1, steps, 1);
        mov.u32(s, 0);
        label(top);
        setp.ge.u32(past, s, steps1);
        if past {
            bra(done);
        }
        for k in 0..2 {
            let kk = (k + 1) % 2;
            cp.r#async.wait_group(0);
            bar.sync(0);
            add.u32(sc, s, k as u32);
            // The copies of step `s + k` of the four tiles' codes, the scales and x's, past the compares that bound each
            // lane's bits once a step; then in halves h, of tiles 2 h and 2 h + 1, the fragments of step `s + k - 1`
            // and their products, where it is one.
            setp.ge.u32(past, c, 4);
            if past {
                bra(copied);
            }
            setp.ge.u32(past, g, 8);
            if past {
                bra(copied);
            }
            setp.ge.u32(past, w, 4);
            if past {
                bra(copied);
            }
            setp.gt.u32(past, sq, slots);
            if past {
                bra(copied);
            }
            setp.gt.u32(past, kh, 1);
            if past {
                bra(copied);
            }
            setp.gt.u32(past, kq, 1);
            if past {
                bra(copied);
            }
            setp.gt.u32(past, cq, 1);
            if past {
                bra(copied);
            }
            setp.gt.u32(past, sg, 7);
            if past {
                bra(copied);
            }
            setp.gt.u32(past, sh, 1);
            if past {
                bra(copied);
            }
            mul.lo.u32(sr, sq, rows);
            mad.lo.u32(dc, kh, 8, sr);
            mad.lo.u32(ds, sh, 8, sr);
            if UP == 1 {
                mad.lo.u32(ds, cq, 16, ds);
            } else {
                mad.lo.u32(ds, cq, nx16, ds);
            }
            if k == 0 {
                mov.u32(base, wc0);
            }
            if k == 1 {
                mov.u32(base, wc1);
            }
            add.u32(base, base, wcopy);
            for m in 0..4 {
                add.u32(e, dc, rm[m]);
                mul.lo.u32(e, e, groups);
                mad.lo.u32(e, sc, 16, e);
                mad.lo.u32(e, g, 2, e);
                add.u32(e, e, kq);
                setp.lt.u32(inside, e, tw);
                mad.wide.u32(at, e, 16, codes);
                if inside {
                    cp.r#async.ca.shared.global([base + (2048 * m) as u32], [at], 16);
                }
            }
            if k == 0 {
                mov.u32(base, ws0);
            }
            if k == 1 {
                mov.u32(base, ws1);
            }
            add.u32(base, base, soff);
            for j in 0..2 {
                add.u32(e, ds, rs[j]);
                mul.lo.u32(e, e, steps);
                mad.lo.u32(e, sc, 8, e);
                add.u32(e, e, sg);
                setp.lt.u32(inside, e, ts);
                mad.wide.u32(at, e, 4, scales);
                if inside {
                    cp.r#async.ca.shared.global([base + (512 * j) as u32], [at], 4);
                }
            }
            if UP == 1 {
                setp.gt.u32(past, xq, xrows);
                if past {
                    bra(copied);
                }
            } else {
                mov.u32(xq, pr);
            }
            if k == 0 {
                mov.u32(base, xc0);
            }
            if k == 1 {
                mov.u32(base, xc1);
            }
            add.u32(base, base, xoff);
            mad.lo.u32(e, xq, steps, sc);
            mad.lo.u32(e, e, 4, c);
            setp.lt.u32(inside, e, tx);
            mad.wide.u32(at, e, 16, xc);
            if inside {
                cp.r#async.ca.shared.global([base], [at], 16);
            }
            setp.ge.u32(past, c, 2);
            if past {
                bra(copied);
            }
            if k == 0 {
                mov.u32(base, xs0);
            }
            if k == 1 {
                mov.u32(base, xs1);
            }
            add.u32(base, base, xsoff);
            mad.lo.u32(e, xq, steps, sc);
            mad.lo.u32(e, e, 2, c);
            setp.lt.u32(inside, e, tx2);
            mad.wide.u32(at, e, 4, xs);
            if inside {
                cp.r#async.ca.shared.global([base], [at], 4);
            }
            label(copied);
            setp.ge.u32(past, sc, steps1);
            if past {
                bra(computed);
            }
            setp.lt.u32(past, sc, 1);
            if past {
                bra(computed);
            }
            for h in 0..2 {
                if h == 0 {
                    if kk == 0 {
                        mov.u32(base, xc0);
                    }
                    if kk == 1 {
                        mov.u32(base, xc1);
                    }
                    add.u32(base, base, xread);
                    for n in 0..4 {
                        ld.shared
                            .v4
                            .b32((xb[4 * n], xb[4 * n + 1], xb[4 * n + 2], xb[4 * n + 3]), [base + (512 * n) as u32]);
                    }
                    if kk == 0 {
                        mov.u32(base, xs0);
                    }
                    if kk == 1 {
                        mov.u32(base, xs1);
                    }
                    add.u32(base, base, xsread);
                    for n in 0..4 {
                        ld.shared.v2.u32((sb[2 * n], sb[2 * n + 1]), [base + (128 * n) as u32]);
                    }
                }
                for m in 2 * h..2 * h + 2 {
                    if kk == 0 {
                        mov.u32(base, wc0);
                    }
                    if kk == 1 {
                        mov.u32(base, wc1);
                    }
                    add.u32(base, base, woff);
                    ldmatrix
                        .sync
                        .aligned
                        .m8n8
                        .x4
                        .shared
                        .b16((wa[4 * m], wa[4 * m + 1], wa[4 * m + 2], wa[4 * m + 3]), [base + (2048 * m) as u32]);
                    if kk == 0 {
                        mov.u32(base, ws0);
                    }
                    if kk == 1 {
                        mov.u32(base, ws1);
                    }
                    add.u32(base, base, sread);
                    ld.shared.v2.u32((s0, s1), [base + (512 * (m / 2) + 64 * (m % 2)) as u32]);
                    selp.b32(sa[m], s1, s0, odd);
                    and.b32(sa[m], sa[m], 0x7F7F_7F7F);
                }
                for m in 2 * h..2 * h + 2 {
                    for n in 0..4 {
                        for t in 0..2 {
                            let (j, b) = (16 * n + 4 * m, 4 * n + 2 * t);
                            mma.sync
                                .aligned
                                .m16n8k64
                                .row
                                .col
                                .kind__mxf4nvf4
                                .block_scale
                                .scale_vec__4X
                                .f32
                                .e2m1
                                .e2m1
                                .f32
                                .ue4m3(
                                    (acc[j], acc[j + 1], acc[j + 2], acc[j + 3]),
                                    (wa[4 * m], wa[4 * m + 1], wa[4 * m + 2], wa[4 * m + 3]),
                                    (xb[b], xb[b + 1]),
                                    (acc[j], acc[j + 1], acc[j + 2], acc[j + 3]),
                                    sa[m],
                                    (z, z),
                                    sb[2 * n + t],
                                    (z, z),
                                );
                        }
                    }
                }
            }
            label(computed);
            cp.r#async.commit_group();
        }
        add.u32(s, s, 2);
        bra(top);
        label(done);
        cp.r#async.wait_all();
        // Each sum times the factor and its pair's g: of tile n, pairs 2c and 2c + 1.
        let gp: [f32; 8];
        for n in 0..4 {
            for q in 0..2 {
                let (pr, r): (u32, u32);
                mov.f32(gp[2 * n + q], 0.0);
                mov.u32(tile, ctaid.y);
                mad.lo.u32(tile, nby, n as u32, tile);
                shl.b32(pr, tile, 3);
                mad.lo.u32(pr, c, 2, pr);
                add.u32(pr, pr, q as u32);
                setp.ge.u32(past, pr, pairs);
                if past {
                    bra(scaled);
                }
                if UP == 1 {
                    mad.wide.u32(at, pr, 4, toks);
                    ld.global.nc.u32(r, [at]);
                } else {
                    mov.u32(r, pr);
                }
                setp.lt.u32(inside, r, xrows);
                mad.wide.u32(at, r, 4, xg);
                if inside {
                    ld.global.nc.f32(gp[2 * n + q], [at]);
                }
                label(scaled);
                mul.rn.f32(gp[2 * n + q], gp[2 * n + q], f);
            }
            for m in 0..4 {
                let k = 16 * n + 4 * m;
                for i in 0..4 {
                    mul.rn.f32(acc[k + i], acc[k + i], gp[2 * n + i % 2]);
                }
            }
        }
        let out: [f32; 64];
        trade::<UP>(acc, out, beta, lb);
        // The pairs' runs, a grid's height of pairs apart, and of each a grid's width of quads apart: each round writes
        // the first, and moves the others down.
        let (col, first, wx, wy, nr, mr, t): (u32, u32, u32, u32, u32, u32, u32);
        let runs = 4 - 2 * UP;
        mov.u32(first, ctaid.x);
        mov.u32(e, ntid.z);
        mad.lo.u32(first, first, e, w);
        mul.lo.u32(wx, nbx, e);
        mov.u32(e, ntid.x);
        mad.lo.u32(first, first, e, c);
        mul.lo.u32(wx, wx, e);
        mov.u32(t, ctaid.y);
        mov.u32(e, ntid.y);
        mad.lo.u32(t, t, e, g);
        mul.lo.u32(wy, e, nby);
        mov.u32(nr, 0);
        label(each_pair);
        setp.ge.u32(past, nr, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, t, pairs);
        if past {
            bra(stored);
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_quad);
        setp.ge.u32(past, mr, runs as u32);
        if past {
            bra(quads_stored);
        }
        setp.ge.u32(past, col, quads);
        if past {
            bra(quads_stored);
        }
        let halves: [b32; 2];
        pack::<UP>(halves, out[0], out[1], out[2], out[3]);
        mad.lo.u32(e, t, quads, col);
        mad.wide.u32(at, e, 8, y);
        st.global.v2.b32([at], (halves[0], halves[1]));
        for i in 0..4 * runs - 4 {
            mov.f32(out[i], out[i + 4]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_quad);
        label(quads_stored);
        for i in 0..12 * runs {
            mov.f32(out[i], out[i + 4 * runs]);
        }
        add.u32(t, t, wy);
        add.u32(nr, nr, 1);
        bra(each_pair);
        label(stored);
    }

    /// The word of NVFP4 codes `x` of ik-cpu's layout, byte `v` of which has value `v` in its low nibble and `v + 4` in
    /// its high one, as the checkpoint has the 8 values, value `2 b` in the low nibble of byte `b`, into `w`.
    fn checkpoint_nibbles(w: u32, x: u32) {
        let (l, h, t): (u32, u32, u32);
        and.b32(l, x, 0x0F0F_0F0F);
        shr.u32(h, x, 4);
        and.b32(h, h, 0x0F0F_0F0F);
        shr.u32(t, l, 4);
        or.b32(l, l, t);
        shr.u32(t, h, 4);
        or.b32(h, h, t);
        prmt.b32(w, l, h, 0x6420);
    }

    /// An expert's rows of a node, in ik-cpu's NVFP4 layout, as the bank has them: of `laid` `[experts][rows / 8]
    /// [groups][4][72]`, `each` bytes an expert, of `experts`, a block of 16 values of 8 rows in 72 bytes, the group of
    /// 64 values `ctaid.x ntid.x + tid.x` of the node's row `8 ctaid.y + tid.y`, of expert `ctaid.z`, to slot
    /// `ctaid.z` of `slot` groups: group `g` of the node's row `8 t + r` at `base + 8 (t groups + g) + r`, as
    /// [`super::nvfp4_run`] has the bank's rows, `base` the node's first row's first group, a multiple of 8 rows'. The
    /// node's rows are the bank's in their order, as of gate and up the layout's blocks are 8 pairs' gate rows and then
    /// their up rows, as [`super::nvfp4_row`] has the bank's. A group is 8 words of `codes`, value `2 b` of a word's
    /// byte `b` in its low nibble, and 2 of `scales`, each two E4M3, the first in the low byte; the layout's scale is
    /// its whole mantissa and its exponent, whose code is the exponent put at bits 6..3 of the mantissa's 2..0.
    pub extern "ptx-kernel" fn unlay_nvfp4(
        laid: *const u8,
        codes: *mut u32,
        scales: *mut u16,
        groups: u32,
        rows: u32,
        slot: u32,
        base: u32,
        each: u32,
        experts: u32,
    ) {
        let (g, t, r, y, z, size, e, f): (u32, u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let (at, word, byte): (u64, u64, u64);
        mov.u32(g, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(g, g, size, e);
        mov.u32(t, ctaid.y);
        mov.u32(r, tid.y);
        mov.u32(z, ctaid.z);
        setp.ge.u32(past, r, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, z, experts);
        if past {
            ret();
        }
        setp.ge.u32(past, g, groups);
        if past {
            ret();
        }
        mad.lo.u32(y, t, 8, r);
        setp.ge.u32(past, y, rows);
        if past {
            ret();
        }
        mad.lo.u32(f, t, groups, g);
        mad.lo.u32(f, f, 8, base);
        add.u32(f, f, r);
        setp.ge.u32(past, f, slot);
        if past {
            ret();
        }
        // The group's 4 blocks of the node's 8 rows: of row `r`, the words at `4 r` and `32 + 4 r` of each, of its
        // values 0 to 7 and 8 to 15, byte `v` of the first value `v` in its low nibble and `v + 4` in its high one, and
        // the scale at `64 + r`.
        mad.lo.u32(e, t, groups, g);
        mul.lo.u32(e, e, 288);
        mad.lo.u32(e, z, each, e);
        mad.wide.u32(at, e, 1, laid);
        mad.wide.u32(word, r, 4, at);
        mad.wide.u32(byte, r, 1, at);
        let (lo, hi, c): ([u32; 4], [u32; 4], [u32; 4]);
        let (b, s): ([u8; 32], [u8; 4]);
        for i in 0..4 {
            for v in 0..8 {
                ld.global.nc.u8(b[8 * i + v], [word + (72 * i + 32 * (v / 4) + v % 4) as i32]);
            }
            ld.global.nc.u8(s[i], [byte + 72 * i as i32 + 64]);
            for h in 0..2 {
                let (q, x): ([u32; 4], u32);
                for v in 0..4 {
                    cvt.u32.u8(q[v], b[8 * i + 4 * h + v]);
                }
                prmt.b32(x, q[0], q[1], 0x1140);
                prmt.b32(q[0], q[2], q[3], 0x1140);
                if h == 0 {
                    prmt.b32(lo[i], x, q[0], 0x5410);
                } else {
                    prmt.b32(hi[i], x, q[0], 0x5410);
                }
            }
        }
        let w: [u32; 8];
        for i in 0..4 {
            checkpoint_nibbles(w[2 * i], lo[i]);
            checkpoint_nibbles(w[2 * i + 1], hi[i]);
        }
        for i in 0..4 {
            let x: u32;
            cvt.u32.u8(c[i], s[i]);
            shr.u32(x, c[i], 4);
            bfi.b32(c[i], x, c[i], 3, 4);
            and.b32(c[i], c[i], 0x7f);
        }
        let sc: [u16; 2];
        for k in 0..2 {
            let p: u32;
            prmt.b32(p, c[2 * k], c[2 * k + 1], 0x1140);
            cvt.u16.u32(sc[k], p);
        }
        mad.lo.u32(e, z, slot, f);
        mad.wide.u32(at, e, 32, codes);
        st.global.v4.u32([at], (w[0], w[1], w[2], w[3]));
        st.global.v4.u32([at + 16], (w[4], w[5], w[6], w[7]));
        mad.wide.u32(at, e, 4, scales);
        st.global.v2.u16([at], (sc[0], sc[1]));
    }

    /// An expert's rows of a node, in ik-cpu's MXFP8 layout, as the bank has them: of `laid` `[experts][rows / 8]
    /// [groups][2][264]`, `each` bytes an expert, of `experts`, a block of 32 values of 8 rows in 264 bytes, the group
    /// of 64 values `ctaid.x ntid.x + tid.x` of the node's row `ctaid.y` of `rows`, `blocks` 8s, of expert `ctaid.z`,
    /// to slot `ctaid.z` of `slot` groups, the node's rows in the bank's order from group `base` on: 16 words of
    /// `codes`, code `4 b + i` of word `b` its byte `i`, and 2 bytes of `scales`. The bank has gate and up as the
    /// checkpoint has them, gate `i` row `2 i` and up `i` row `2 i + 1`: with `UP`, the node's row `y` is of its pair
    /// `y / 2`, in the layout's block `2 (y / 16) + y % 2`, its row `y / 2 % 8`; else in block `y / 8`, its row
    /// `y % 8`. A block's row `j` has value `4 c + u` at byte `32 c + 8 u + j`, and its scale at `256 + j`.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn unlay_mxfp8<const UP: usize>(
        laid: *const u8,
        codes: *mut u32,
        scales: *mut u8,
        groups: u32,
        rows: u32,
        blocks: u32,
        slot: u32,
        base: u32,
        each: u32,
        experts: u32,
    ) {
        let (g, y, z, size, e, f, block, j): (u32, u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(g, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(g, g, size, e);
        mov.u32(y, ctaid.y);
        mov.u32(z, ctaid.z);
        setp.ge.u32(past, z, experts);
        if past {
            ret();
        }
        setp.ge.u32(past, g, groups);
        if past {
            ret();
        }
        setp.ge.u32(past, y, rows);
        if past {
            ret();
        }
        mad.lo.u32(f, y, groups, g);
        setp.ge.u32(past, f, slot);
        if past {
            ret();
        }
        if UP == 1 {
            let (p, u): (u32, u32);
            shr.u32(p, y, 1);
            and.b32(u, y, 1);
            and.b32(j, p, 7);
            shr.u32(p, p, 3);
            bfi.b32(block, p, u, 1, 30);
        } else {
            shr.u32(block, y, 3);
            and.b32(j, y, 7);
        }
        setp.ge.u32(past, block, blocks);
        if past {
            ret();
        }
        setp.ge.u32(past, j, 8);
        if past {
            ret();
        }
        mad.lo.u32(e, block, groups, g);
        mul.lo.u32(e, e, 528);
        mad.lo.u32(e, z, each, e);
        add.u32(e, e, j);
        mad.wide.u32(at, e, 1, laid);
        let b: [u8; 66];
        for h in 0..2 {
            for c in 0..8 {
                for u in 0..4 {
                    ld.global.nc.u8(b[32 * h + 4 * c + u], [at + (264 * h + 32 * c + 8 * u) as i32]);
                }
            }
            ld.global.nc.u8(b[64 + h], [at + (264 * h + 256) as i32]);
        }
        let w: [u32; 16];
        for word in 0..16 {
            let q: [u32; 4];
            for i in 0..4 {
                cvt.u32.u8(q[i], b[4 * word + i]);
            }
            let lo: u32;
            prmt.b32(w[word], q[0], q[1], 0x1140);
            prmt.b32(lo, q[2], q[3], 0x1140);
            prmt.b32(w[word], w[word], lo, 0x5410);
        }
        mad.lo.u32(e, z, slot, f);
        add.u32(e, e, base);
        mad.wide.u32(at, e, 64, codes);
        for u in 0..4 {
            st.global.v4.u32([at + 16 * u as i32], (w[4 * u], w[4 * u + 1], w[4 * u + 2], w[4 * u + 3]));
        }
        mad.wide.u32(at, e, 2, scales);
        st.global.v2.u8([at], (b[64], b[65]));
    }
}

/// The run of 16 bytes, or the `u16` of scales, of an NVFP4 bank's matrix of runs of `steps` steps of 2 runs, at which
/// the bank holds run `u` of its row `b`: the rows' runs of a step are together, in tiles of 8 rows, `[rows / 8][steps]
/// [8][2]`, so that a step of 8 rows is 256 bytes in a row, whole lines of the GPU's memory.
pub fn nvfp4_run(steps: usize, b: usize, u: usize) -> usize {
    ((b / 8 * steps + u / 2) * 8 + b % 8) * 2 + u % 2
}

/// The bank's row of an NVFP4 matrix's row `c` as the checkpoint has it: with `up`, of each 16 rows, 8 pairs' gate and
/// up rows in turn, the gate rows first, then the up rows, so that a tile of 16 rows of the tensor cores' is the gate
/// and up rows of 8 pairs, its rows `i` and `i + 8` a pair's; else the row itself.
pub fn nvfp4_row(up: bool, c: usize) -> usize {
    match up {
        true => c / 16 * 16 + c % 2 * 8 + c % 16 / 2,
        false => c,
    }
}

/// Lays out an NVFP4 matrix of rows of `k` values, its `codes` `[rows][k / 2]` and `scales` `[rows][k / 16]` as the
/// checkpoint has them, as the bank holds it: row `c` as [`nvfp4_row`] says, of `up`, and its runs as [`nvfp4_run`]
/// says. Fails where `k` is not a multiple of 64, the rows of 16 with `up` and 8 without, or the lengths disagree.
pub fn tile_nvfp4(up: bool, k: usize, codes: &mut [u8], scales: &mut [u8]) -> Result<(), &'static str> {
    let (runs, steps) = (k / 32, k / 64);
    let rows = codes.len().checked_div(k / 2).unwrap_or(0);
    let unit = if up { 16 } else { 8 };
    if !k.is_multiple_of(64)
        || !rows.is_multiple_of(unit)
        || codes.len() != rows * k / 2
        || scales.len() != rows * k / 16
    {
        return Err("an NVFP4 matrix of rows of no whole steps, or of no whole tiles of rows");
    }
    for (data, size) in [(codes, 16), (scales, 2)] {
        let from = data.to_vec();
        for (i, run) in from.chunks_exact(size).enumerate() {
            let (c, u) = (i / runs, i % runs);
            let at = nvfp4_run(steps, nvfp4_row(up, c), u) * size;
            data.get_mut(at..at + size).ok_or("a run past the matrix")?.copy_from_slice(run);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use ik_cpu::{Experts, Format, Source};
    use ik_model::numerics::{self, Matrices};
    use kernite_cuda::{Cuda, Grid};
    #[cfg(feature = "blackwell")]
    use kernite_cuda::{bf16, f16};

    use super::kernels::Kernels;

    /// E2M1's value of the code of the low 4 bits of `c`.
    #[cfg(feature = "blackwell")]
    fn e2m1(c: u32) -> f64 {
        let m = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
        if c & 8 == 0 { m } else { -m }
    }

    /// A bank's codes and scales of `slots` slots of NVFP4 matrices of rows of `k` values, `codes` and `scales` as the
    /// checkpoint has them, as the bank holds them, [`super::tile_nvfp4`] of `up`.
    #[cfg(feature = "blackwell")]
    fn tiled(up: bool, k: usize, slots: usize, codes: &[u32], scales: &[u16]) -> (Vec<u32>, Vec<u16>) {
        let mut c: Vec<u8> = codes.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut s: Vec<u8> = scales.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (cs, ss) = (c.len() / slots, s.len() / slots);
        for (c, s) in c.chunks_exact_mut(cs).zip(s.chunks_exact_mut(ss)) {
            super::tile_nvfp4(up, k, c, s).unwrap();
        }
        let words = c.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect();
        (words, s.as_chunks::<2>().0.iter().map(|&h| u16::from_le_bytes(h)).collect())
    }

    /// UE4M3's value of the low 7 bits of `b`.
    #[cfg(feature = "blackwell")]
    fn ue4m3(b: u32) -> f64 {
        let (e, m) = ((b >> 3) & 15, f64::from(b & 7));
        match e {
            0 => m / 8.0 * 2f64.powi(-6),
            _ => (1.0 + m / 8.0) * 2f64.powi(e as i32 - 7),
        }
    }

    /// `quantize`'s two terms of NVFP4 of rows of floats of many magnitudes, one of zeros, f32 of the tokens and f16
    /// of the pairs, and `group_fp4`'s products of them and of matrices in slots of a bank, in items of 32 pairs, some
    /// pairs of no token and an item of a slot past the bank's: the terms give each value back to within 1/16 of the
    /// largest of its 16, and the products are an f64's of the matrices and the values the terms give back, to the
    /// f32 that the tensor cores sum in and the f16, with `UP`, of the SITU of each gate and up, or else the BF16 that
    /// they are written in. It runs where a GPU is.
    #[cfg(feature = "blackwell")]
    #[test]
    fn group_fp4_multiplies_the_values_the_two_terms_of_each_row_give_back() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut s = 11u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (beta, lb) = (1.5f32, 2.0f32);
        for up in [false, true] {
            // Values a row of the matrix and of `x`, and of a pair's output.
            let (len, out) = if up { (256usize, 128usize) } else { (128, 256) };
            let rows = if up { 2 * out } else { out };
            let (steps, groups, quads) = (len / 64, len / 32, out / 4);
            let (slots, count, tokens) = (2usize, 3usize, 40usize);
            let pairs = 32 * count;
            let codes: Vec<u32> = (0..slots * rows * groups * 4).map(|_| next() as u32).collect();
            let scale = |r: u64| 0x28 + (r % 24) as u16;
            let scales: Vec<u16> =
                (0..slots * rows * groups).map(|_| next()).map(|r| scale(r) | scale(r >> 8) << 8).collect();
            let factors: Vec<f32> = (0..128).map(|i| 0.5 + (i % 7) as f32 / 8.0).collect();
            let items = [1u32, 3, 0, 7, 5, 9];
            let toks: Vec<u32> =
                (0..pairs).map(|p| if p % 11 == 10 { u32::MAX } else { (next() % 40) as u32 }).collect();
            let xrows = if up { tokens } else { pairs };
            let x: Vec<f32> = (0..xrows * len)
                .map(|i| {
                    let (r, u) = (i / len, (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0);
                    let block = 2f32.powi((i / 16 % 5) as i32 - 2);
                    let v = if r == 3 { 0.0 } else { u * block * 2f32.powi((r % 9) as i32 - 4) };
                    if up { v } else { f16::from_f32(v).to_f32() }
                })
                .collect();
            // The pairs' rows as the gate and up's products write them, f16 two a word.
            let half = |v: f32| u32::from(f16::from_f32(v).to_bits());
            let words: Vec<f32> =
                x.as_chunks::<2>().0.iter().map(|&[a, b]| f32::from_bits(half(a) | half(b) << 16)).collect();
            let xg = cuda.upload(if up { &x } else { &words }).unwrap();
            let (mut xc, mut xs) =
                (cuda.alloc::<u32>(xrows * steps * 16).unwrap(), cuda.alloc::<u32>(xrows * steps * 2).unwrap());
            let mut gs = cuda.alloc::<f32>(xrows).unwrap();
            let g = Grid::of([1, xrows.div_ceil(4), 1], [32, 4, 1]);
            match up {
                true => k.quantize::<0>(g, &xg, &mut xc, &mut xs, &mut gs, steps as u32, xrows as u32),
                false => k.quantize::<1>(g, &xg, &mut xc, &mut xs, &mut gs, steps as u32, xrows as u32),
            }
            .unwrap();
            let (tc, ts) = tiled(up, len, slots, &codes, &scales);
            let (cb, sb, fb) = (cuda.upload(&tc).unwrap(), cuda.upload(&ts).unwrap(), cuda.upload(&factors).unwrap());
            let (ib, tb) = (cuda.upload(&items).unwrap(), cuda.upload(&toks).unwrap());
            let mut y = cuda.alloc::<f32>(pairs * out / 2).unwrap();
            let g = Grid::of([rows / 256, count, 1], [4, 8, 4]);
            let p = [quads, steps, slots, if up { tokens } else { pairs }].map(|x| x as u32);
            match up {
                true => k.group_fp4::<1>(
                    g, &cb, &sb, &fb, &ib, &tb, &xc, &xs, &gs, &mut y, p[0], p[1], p[2], p[3], beta, lb,
                ),
                false => k.group_fp4::<0>(
                    g, &cb, &sb, &fb, &ib, &tb, &xc, &xs, &gs, &mut y, p[0], p[1], p[2], p[3], beta, lb,
                ),
            }
            .unwrap();
            let (xc, xs, gs, y) = (xc.read().unwrap(), xs.read().unwrap(), gs.read().unwrap(), y.read().unwrap());
            // Value i of row r as the terms give it back: of run j, value w, lane l's word of the 32 values 32 q on.
            let back = |r: usize, i: usize| -> f64 {
                let (j, w) = (i / 64, i % 64);
                let (q, l) = (w / 32, w % 32 / 8);
                let terms = (0..2).map(|t| {
                    let code = xc[(r * steps + j) * 16 + 4 * l + 2 * t + q] >> (4 * (w % 8));
                    e2m1(code) * ue4m3(xs[(r * steps + j) * 2 + t] >> (8 * (w / 16)))
                });
                terms.sum::<f64>() * f64::from(gs[r])
            };
            for r in 0..xrows {
                for b in 0..len / 16 {
                    let most = (0..16).map(|i| f64::from(x[r * len + 16 * b + i]).abs()).fold(0.0, f64::max);
                    for i in 16 * b..16 * b + 16 {
                        let off = (back(r, i) - f64::from(x[r * len + i])).abs();
                        assert!(
                            off <= most / 16.0,
                            "up {up}, row {r}, value {i}: {} for {}",
                            back(r, i),
                            x[r * len + i]
                        );
                    }
                }
            }
            let weight = |slot: usize, row: usize, i: usize| -> f64 {
                let at = (slot * rows + row) * groups + i / 32;
                let code = codes[at * 4 + i % 32 / 8] >> (4 * (i % 8));
                e2m1(code) * ue4m3(u32::from(scales[at]) >> (8 * (i % 32 / 16)))
            };
            let situ = |g: f64, u: f64| {
                let (beta, lb) = (f64::from(beta), f64::from(lb));
                beta * (g / beta).tanh() / (1.0 + (-g).exp()) * lb * (u / lb).tanh()
            };
            for item in 0..count {
                let (slot, expert) = (items[2 * item] as usize, items[2 * item + 1] as usize);
                for pr in (0..4).flat_map(|n| (0..8).map(move |i| 8 * (item + n * count) + i)) {
                    let xr = if up { toks[pr] as usize } else { pr };
                    // Of row `row`, the sum, and the sum of magnitudes.
                    let dot = |row: usize| -> (f64, f64) {
                        if slot >= slots || xr >= xrows {
                            return (0.0, 0.0);
                        }
                        let f = f64::from(factors[expert]);
                        let terms = (0..len).map(|i| weight(slot, row, i) * back(xr, i) * f);
                        terms.fold((0.0, 0.0), |(s, m), t| (s + t, m + t.abs()))
                    };
                    for o in 0..out {
                        let (want, most) = match up {
                            true => {
                                let ((g, mg), (u, mu)) = (dot(2 * o), dot(2 * o + 1));
                                (situ(g, u), 1e-4 * (1.0 + mg + mu))
                            }
                            false => {
                                let (d, m) = dot(o);
                                (d, 1e-5 * m)
                            }
                        };
                        let (word, at) = (y[(pr * out + o) / 2].to_bits(), (pr * out + o) % 2);
                        let bits = (word >> (16 * at)) as u16;
                        let (got, ulp) = match up {
                            true => (f16::from_bits(bits).to_f32(), 2f64.powi(-11)),
                            false => (bf16::from_bits(bits).to_f32(), 2f64.powi(-8)),
                        };
                        let (got, most) = (f64::from(got), most + ulp * want.abs() + 2f64.powi(-24));
                        assert!((got - want).abs() <= most, "up {up}, pair {pr}, output {o}: {got} for {want}");
                    }
                }
            }
        }
    }
    /// Each node's experts, as ik-cpu lays them out, of two nodes of 128 pairs and 64 rows of down each and rows of
    /// 128 values, `unlay` back to the slots of a bank: they are the checkpoint's codes and scales, of each expert in
    /// its slot, the node's rows where they are, in tiles of 8 rows of NVFP4's, [`super::tile_nvfp4`]. An NVFP4 scale
    /// keeps its magnitude, its sign left out. It runs where a GPU is.
    #[test]
    fn unlay_gives_back_the_checkpoint_s_experts_from_each_node_s_layout() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut s = 5u64;
        let mut byte = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u8
        };
        let (experts, n, pairs) = (3usize, 128usize, 256usize);
        for format in [Format::Nvfp4, Format::Mxfp8] {
            let ([qw, sw], [qd, sd]) = (format.row(n), format.row(pairs));
            let mut fill = |len: usize| -> Vec<u8> { (0..len).map(|_| byte()).collect() };
            let (gc, mut gs) = (fill(experts * 2 * pairs * qw), fill(experts * 2 * pairs * sw));
            let (dc, mut ds) = (fill(experts * n * qd), fill(experts * n * sd));
            if format == Format::Mxfp8 {
                // UE8M0 scales of no NaN.
                gs.iter_mut().chain(&mut ds).for_each(|s| *s = 100 + *s % 50);
            }
            let factors = vec![1.0; experts];
            let source = Source {
                format,
                n,
                pairs,
                gate_up: [&gc, &gs],
                down: [&dc, &ds],
                factors: [&factors, &factors],
                beta: 1.0,
                lb: 1.0,
            };
            let groups = [n / 64, pairs / 64];
            let rows = [2 * pairs, n];
            // The bank's codes and scales of each matrix, as words and as the kernel's scales.
            let mut codes = [qw, qd].map(|q| cuda.alloc::<u32>(experts * 2 * pairs.max(n) * q / 4).unwrap());
            let mut sc16 = [sw, sd].map(|s| cuda.alloc::<u16>(experts * 2 * pairs.max(n) * s / 2).unwrap());
            let mut sc8 = [sw, sd].map(|s| cuda.alloc::<u8>(experts * 2 * pairs.max(n) * s).unwrap());
            for node in 0..2 {
                let (own, part) = (node * 128..(node + 1) * 128, node * 64..(node + 1) * 64);
                let laid = Experts::new(&source, own.clone(), part.clone(), |len| Ok::<_, ()>(vec![0u8; len])).unwrap();
                for m in 0..2 {
                    let bytes = cuda.upload(laid.laid(m)).unwrap();
                    let (first, node_rows) =
                        if m == 0 { (2 * own.start, 2 * own.len()) } else { (part.start, part.len()) };
                    let each = laid.laid(m).len() / experts;
                    let (slot, base) = (rows[m] * groups[m], first * groups[m]);
                    let [gr, rw, bl, sl, ba, ea, ex] =
                        [groups[m], node_rows, node_rows / 8, slot, base, each, experts].map(|x| x as u32);
                    let (x, e) = (groups[m].div_ceil(32), &k);
                    let (codes, sc16, sc8) = (&mut codes[m], &mut sc16[m], &mut sc8[m]);
                    let by_rows = Grid::of([x, node_rows, experts], [32, 1, 1]);
                    match (format, m) {
                        (Format::Nvfp4, _) => {
                            let g = Grid::of([x, node_rows / 8, experts], [32, 8, 1]);
                            e.unlay_nvfp4(g, &bytes, codes, sc16, gr, rw, sl, ba, ea, ex)
                        }
                        (Format::Mxfp8, 0) => {
                            e.unlay_mxfp8::<1>(by_rows, &bytes, codes, sc8, gr, rw, bl, sl, ba, ea, ex)
                        }
                        (Format::Mxfp8, _) => {
                            e.unlay_mxfp8::<0>(by_rows, &bytes, codes, sc8, gr, rw, bl, sl, ba, ea, ex)
                        }
                    }
                    .unwrap();
                }
            }
            for (m, (c, s)) in [(&gc, &gs), (&dc, &ds)].into_iter().enumerate() {
                let mut want_codes = c.clone();
                let mut want_scales: Vec<u8> = match format {
                    Format::Nvfp4 => s.iter().map(|&s| s & 0x7f).collect(),
                    Format::Mxfp8 => s.clone(),
                };
                if format == Format::Nvfp4 {
                    let (k, cs, ss) = ([n, pairs][m], want_codes.len() / experts, want_scales.len() / experts);
                    for (c, s) in want_codes.chunks_exact_mut(cs).zip(want_scales.chunks_exact_mut(ss)) {
                        super::tile_nvfp4(m == 0, k, c, s).unwrap();
                    }
                }
                let words: Vec<u32> = want_codes.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect();
                assert_eq!(codes[m].read().unwrap()[..words.len()], words, "{format:?} codes of matrix {m}");
                let got: Vec<u8> = match format {
                    Format::Nvfp4 => sc16[m].read().unwrap().iter().flat_map(|h| h.to_le_bytes()).collect(),
                    Format::Mxfp8 => sc8[m].read().unwrap(),
                };
                assert_eq!(got[..want_scales.len()], want_scales, "{format:?} scales of matrix {m}");
            }
        }
    }

    /// `route` of 3 tokens, each with 2 of its 8 experts in no slot but the second's, of inputs of 256, 2304 and 4608
    /// values, the last of two rounds of a block's runs: the 8 of the greatest keys in order, their weights and slots,
    /// and the host's copies the same; where it lays the input out, the input normed to within 2e-6 of an f64's, its
    /// codes, scales and global scale `ik_model::numerics::nvfp4`'s of it, and `x_h` it, where one of the 8 has no
    /// slot, bit for bit, and `to_host` after it those values into `x_b`; where it does not, none of them. It runs
    /// where a GPU is.
    #[test]
    fn route_picks_the_8_and_lays_the_input_out_for_the_experts() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut s = 7u64;
        let mut unit = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let (tokens, scale, eps) = (3usize, 2.5f32, 1e-6f32);
        for n in [256usize, 2304, 4608] {
            for lays in [1u32, 0] {
                let (quads, blocks) = (n / 4, n / 16);
                let logits: Vec<f32> = (0..tokens * 128).map(|_| 4.0 * unit()).collect();
                let bias: Vec<f32> = (0..128).map(|_| 0.1 * unit()).collect();
                let x: Vec<f32> = (0..tokens * n).map(|_| 3.0 * unit()).collect();
                let g: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * unit()).collect();
                let sigmoid = |v: f32| 1.0 / (1.0 + (-f64::from(v)).exp());
                let keys = |t: usize| -> Vec<usize> {
                    let mut e: Vec<usize> = (0..128).collect();
                    let key = |i: usize| sigmoid(logits[t * 128 + i]) + f64::from(bias[i]);
                    e.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
                    e.truncate(8);
                    e
                };
                let chosen: Vec<Vec<usize>> = (0..tokens).map(keys).collect();
                // The second token's 8 all have slots; the others have two of theirs in none.
                let mut held: Vec<u32> = (0..128).collect();
                for t in [0, 2] {
                    for &e in &chosen[t][3..5] {
                        held[e] = u32::MAX;
                    }
                }
                for &e in &chosen[1] {
                    held[e] = e as u32;
                }
                let (lb, bb, hb) =
                    (cuda.upload(&logits).unwrap(), cuda.upload(&bias).unwrap(), cuda.upload(&held).unwrap());
                let (xb, gb) = (cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
                let mut ids = cuda.alloc::<u32>(tokens * 8).unwrap();
                let mut wts = cuda.alloc::<f32>(tokens * 8).unwrap();
                let mut places = cuda.alloc::<u32>(tokens * 8).unwrap();
                let (mut ids_h, mut wts_h) =
                    (cuda.alloc::<u32>(tokens * 8).unwrap(), cuda.alloc::<f32>(tokens * 8).unwrap());
                let none = vec![f32::NAN; tokens * n];
                let mut x_n = cuda.upload(&none).unwrap();
                let mut x_h = cuda.upload(&none).unwrap();
                let (mut codes, mut scales) = (
                    cuda.upload(&vec![0u32; tokens * n / 4]).unwrap(),
                    cuda.upload(&vec![0u8; tokens * blocks]).unwrap(),
                );
                let mut gs = cuda.upload(&vec![f32::NAN; tokens]).unwrap();
                let grid = Grid::of([1, tokens, 1], [128, 1, 1]);
                let (t32, q32) = (tokens as u32, quads as u32);
                k.route(
                    grid,
                    &lb,
                    &bb,
                    &hb,
                    &xb,
                    &gb,
                    &mut ids,
                    &mut wts,
                    &mut places,
                    &mut x_n,
                    &mut x_h,
                    &mut codes,
                    &mut scales,
                    &mut gs,
                    &mut ids_h,
                    &mut wts_h,
                    t32,
                    q32,
                    blocks as u32,
                    scale,
                    eps,
                    lays,
                )
                .unwrap();
                let mut x_b = cuda.upload(&none).unwrap();
                if lays == 1 {
                    let grid = Grid::of([tokens, 1, 1], [128, 1, 1]);
                    k.to_host(grid, &places, &x_n, &mut x_b, t32, q32 / 2).unwrap();
                }
                let (ids, wts) = (ids.read().unwrap(), wts.read().unwrap());
                let slots: Vec<u32> = ids.iter().map(|&e| held[e as usize]).collect();
                assert_eq!(places.read().unwrap(), slots, "{n} values, lays {lays}");
                let (x_n, x_h, x_b) = (x_n.read().unwrap(), x_h.read().unwrap(), x_b.read().unwrap());
                let (codes, scales, gs) = (codes.read().unwrap(), scales.read().unwrap(), gs.read().unwrap());
                let bytes: Vec<u8> = codes.iter().flat_map(|w| w.to_le_bytes()).collect();
                assert_eq!(ids_h.read().unwrap(), ids, "{n} values, lays {lays}");
                assert_eq!(wts_h.read().unwrap(), wts, "{n} values, lays {lays}");
                for t in 0..tokens {
                    let of = &ids[t * 8..t * 8 + 8];
                    assert_eq!(of.iter().map(|&e| e as usize).collect::<Vec<_>>(), chosen[t], "token {t} of {n}");
                    let total: f64 = chosen[t].iter().map(|&e| sigmoid(logits[t * 128 + e])).sum();
                    for (j, &e) in chosen[t].iter().enumerate() {
                        let want = sigmoid(logits[t * 128 + e]) / total * f64::from(scale);
                        assert!((f64::from(wts[t * 8 + j]) - want).abs() < 1e-5 * want, "token {t}, expert {j}");
                    }
                    if lays == 0 {
                        let written = [&x_n, &x_h, &gs].map(|v| v.iter().any(|v| !v.is_nan()));
                        assert_eq!(written, [false; 3], "token {t} of {n}: x_n, x_h, gs");
                        assert!(x_b.iter().all(|b| b.is_nan()), "token {t} of {n}: x_b");
                        assert!(bytes.iter().chain(&scales).all(|&b| b == 0), "token {t} of {n}: codes, scales");
                        continue;
                    }
                    let row = &x[t * n..(t + 1) * n];
                    let rms = (row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n as f64
                        + f64::from(eps))
                    .sqrt();
                    let most = row.iter().fold(0f64, |m, &v| m.max(f64::from(v).abs())) * 1.5 / rms;
                    for i in 0..n {
                        let want = f64::from(row[i]) / rms * f64::from(g[i]);
                        let got = f64::from(x_n[t * n + i]);
                        assert!((got - want).abs() <= 2e-6 * most.max(1.0), "token {t}, value {i}: {got} {want}");
                    }
                    let q = numerics::nvfp4(&x_n[t * n..][..n]);
                    assert_eq!(gs[t].to_bits(), q.g.to_bits(), "token {t} of {n}: the global scale");
                    assert_eq!(bytes[t * n..][..n], doubled(&q.codes)[..], "token {t} of {n}: the codes");
                    let w: Vec<u8> = q.scales.iter().map(|&s| whole(s)).collect();
                    assert_eq!(scales[t * blocks..][..blocks], w[..], "token {t} of {n}: the scales");
                    let away = t != 1;
                    for i in 0..n {
                        let (h, v) = (x_h[t * n + i], x_n[t * n + i]);
                        match away {
                            true => assert_eq!(h.to_bits(), v.to_bits(), "token {t}, value {i}"),
                            false => assert!(h.is_nan(), "token {t}, value {i}: {h}"),
                        }
                        // The value of a token away; none of the others.
                        let b = x_b[t * n + i];
                        match away {
                            true => assert_eq!(b.to_bits(), v.to_bits(), "token {t}, value {i}: x_b"),
                            false => assert!(b.is_nan(), "token {t}, value {i}: x_b {b}"),
                        }
                    }
                }
            }
        }
    }

    /// A source of the tests' numbers.
    fn numbers(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// `count` rows of `len` values of many magnitudes, a block of 16 of its own: row 1 of zeros, and row 2 of a value
    /// far past the others.
    fn rows(next: &mut impl FnMut() -> u64, count: usize, len: usize) -> Vec<f32> {
        let mut x = vec![0f32; count * len];
        for (i, v) in x.iter_mut().enumerate() {
            let (r, u) = (i / len, (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0);
            let block = 2f32.powi((i / 16 % 23) as i32 - 11);
            *v = match r {
                1 => 0.0,
                2 if i % len == 5 => 3.0e4,
                _ => u * block * 2f32.powi((r % 7) as i32 - 3),
            };
        }
        x
    }

    /// The quantized row's byte of E4M3 scale `s`: its whole mantissa `m` and exponent `x`, `m | x << 4`.
    fn whole(s: u8) -> u8 {
        let (e, m) = (s >> 3 & 15, s & 7);
        if e == 0 { m } else { (8 + m) | (e - 1) << 4 }
    }

    /// The doubled values of E2M1 codes, a signed byte each.
    fn doubled(codes: &[u8]) -> Vec<u8> {
        codes.iter().map(|&c| (2.0 * numerics::e2m1(c)) as i8 as u8).collect()
    }

    /// The codes of an NVFP4 matrix as the checkpoint has them, two a byte, a code a byte.
    fn unpacked(codes: &[u8]) -> Vec<u8> {
        codes.iter().flat_map(|&b| [b & 15, b >> 4]).collect()
    }

    /// Rows of 64, 1152 and 2304 values, of zeros, of many magnitudes and of one far past the others, quantized; and
    /// rows of values each a few steps of f32 from a tie of E2M1's or the edge of its octaves, in units of a block's
    /// scale of 6, and a NaN: their codes, scales and global scales are `ik_model::numerics::nvfp4`'s, bit for bit. It
    /// runs where a GPU is.
    #[test]
    fn the_quantizer_is_the_numerics_one() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut next = numbers(7);
        // Of a row of global scale 1, its largest magnitude 2688 alone in its first block, each other block's 6, of
        // scale 1, and the others near the edges, either sign.
        let edges = [0.25f32, 0.75, 1.25, 1.75, 2.0, 2.5, 3.5, 4.0, 5.0, 6.0, 7.0, 1e-30];
        let near: Vec<f32> = edges
            .iter()
            .flat_map(|e| (-3i32..=3).map(move |d| f32::from_bits(e.to_bits().wrapping_add_signed(d))))
            .flat_map(|v| [v, -v])
            .chain([f32::NAN, 0.0, -0.0])
            .collect();
        let ties: Vec<f32> = (0..2304)
            .map(|i| match (i / 16, i % 16) {
                (0, 0) => 2688.0,
                (0, _) => 0.0,
                (_, 0) => 6.0,
                (b, j) => near[(15 * b + j) % near.len()],
            })
            .collect();
        for len in [64usize, 1152, 2304] {
            let (count, blocks) = (9usize, len / 16);
            let mut x = rows(&mut next, count, len);
            x.extend(ties.chunks(len).take(2304 / len).flatten());
            let count = x.len() / len;
            let xb = cuda.upload(&x).unwrap();
            let (mut codes, mut scales) =
                (cuda.alloc::<u32>(count * len / 4).unwrap(), cuda.alloc::<u8>(count * blocks).unwrap());
            let mut gs = cuda.alloc::<f32>(count).unwrap();
            let g = Grid::of([count, 1, 1], [blocks.next_multiple_of(32), 1, 1]);
            k.quantize_nvfp4(g, &xb, &mut codes, &mut scales, &mut gs, count as u32, blocks as u32).unwrap();
            let (codes, scales, gs) = (codes.read().unwrap(), scales.read().unwrap(), gs.read().unwrap());
            let bytes: Vec<u8> = codes.iter().flat_map(|w| w.to_le_bytes()).collect();
            for (r, row) in x.chunks_exact(len).enumerate() {
                let q = numerics::nvfp4(row);
                assert_eq!(gs[r].to_bits(), q.g.to_bits(), "row {r} of {len}: the global scale");
                assert_eq!(bytes[r * len..][..len], doubled(&q.codes)[..], "row {r} of {len}: the codes");
                let w: Vec<u8> = q.scales.iter().map(|&s| whole(s)).collect();
                assert_eq!(scales[r * blocks..][..blocks], w[..], "row {r} of {len}: the scales");
            }
        }
    }

    /// Rows of 64, 1152 and 2304 values quantized to MXFP8, of many magnitudes; and of blocks whose largest
    /// magnitude is `448 2^k` or a step of f32 from it, of values far below the normal floats, of infinities and NaNs:
    /// their scales are `ik_model::numerics::mxfp8`'s, and each value is its code's value times 2^9, signed, bit for
    /// bit. It runs where a GPU is.
    #[test]
    fn the_mxfp8_quantizer_is_the_numerics_one() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut next = numbers(29);
        let edges: Vec<f32> = [-127i32, -100, -20, -1, 0, 1, 7, 50, 119, 120]
            .iter()
            .flat_map(|&p| {
                let top = 448.0 * 2f32.powi(p);
                [-1i32, 0, 1].map(|d| f32::from_bits(top.to_bits().wrapping_add_signed(d)))
            })
            .chain([1e-42, 3e-39, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0, -0.0, f32::MAX])
            .collect();
        for len in [64usize, 1152, 2304] {
            let blocks = len / 32;
            let mut x = rows(&mut next, 9, len);
            // Of each block of a row more, its first value an edge and the others it times numbers in -1 to 1.
            for b in 0..blocks {
                let top = edges[b % edges.len()];
                x.push(top);
                x.extend((1..32).map(|_| top * ((next() % 2049) as f32 / 1024.0 - 1.0)));
            }
            let count = x.len() / len;
            let xb = cuda.upload(&x).unwrap();
            let (mut q, mut sc) = (cuda.alloc::<u32>(count * len).unwrap(), cuda.alloc::<u8>(count * blocks).unwrap());
            let grid = Grid::of([count, blocks.div_ceil(8), 1], [32, 8, 1]);
            k.quantize_mxfp8(grid, &xb, &mut q, &mut sc, count as u32, blocks as u32).unwrap();
            let (q, sc) = (q.read().unwrap(), sc.read().unwrap());
            for (r, row) in x.chunks_exact(len).enumerate() {
                let want = numerics::mxfp8(row);
                assert_eq!(sc[r * blocks..][..blocks], want.scales[..], "row {r} of {len}: the scales");
                let whole: Vec<u32> = want.codes.iter().map(|&c| (numerics::e4m3(c) * 512.0) as i32 as u32).collect();
                assert_eq!(q[r * len..][..len], whole[..], "row {r} of {len}: the values");
            }
        }
    }

    /// Two tokens' inputs quantized, the gate and up rows of the experts of 3 slots of a bank times them, their
    /// activations quantized, and down times those: of each of the tokens' 8 experts that a slot holds, its output
    /// is `ik_model::numerics::expert`'s, bit for bit. It runs where a GPU is.
    #[test]
    fn each_held_expert_s_output_is_the_numerics_one() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut next = numbers(19);
        let (n, pairs, slots, tokens, size) = (1024usize, 448usize, 3usize, 2usize, 4usize);
        let (beta, lb) = (4.0f32, 25.0f32);
        // Of each slot, its gate and up rows, a gate and then its up of each pair, and its down rows, as the
        // checkpoint has them; scales of many octaves, some below the normal ones.
        let mut matrix = |rows: usize, len: usize| -> (Vec<u8>, Vec<u8>) {
            let codes: Vec<u8> = (0..rows * len / 2).map(|_| next() as u8).collect();
            let scales = (0..rows * len / 16)
                .map(|_| next())
                .map(|r| if r % 9 == 0 { (r >> 8) as u8 % 8 } else { 0x20 + (r >> 8) as u8 % 48 })
                .collect();
            (codes, scales)
        };
        let gate_up: Vec<_> = (0..slots).map(|_| matrix(2 * pairs, n)).collect();
        let down: Vec<_> = (0..slots).map(|_| matrix(n, pairs)).collect();
        let bank = |up: bool, len: usize, m: &[(Vec<u8>, Vec<u8>)]| {
            let (mut c, mut s): (Vec<u8>, Vec<u8>) = (m.iter().flat_map(|m| m.0.clone()).collect(), vec![]);
            s.extend(m.iter().flat_map(|m| m.1.clone()));
            let (cs, ss) = (c.len() / slots, s.len() / slots);
            for (c, s) in c.chunks_exact_mut(cs).zip(s.chunks_exact_mut(ss)) {
                super::tile_nvfp4(up, len, c, s).unwrap();
            }
            let words: Vec<u32> = c.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect();
            let halves: Vec<u16> = s.as_chunks::<2>().0.iter().map(|&h| u16::from_le_bytes(h)).collect();
            (cuda.upload(&words).unwrap(), cuda.upload(&halves).unwrap())
        };
        let ((guc, gus), (dc, ds)) = (bank(true, n, &gate_up), bank(false, pairs, &down));
        let factors: Vec<Vec<f32>> =
            (0..2).map(|_| (0..128).map(|_| 0.5 + (next() % 1024) as f32 / 1024.0).collect()).collect();
        let ids: [u32; 16] = [5, 17, 127, 3, 60, 61, 62, 99, 1, 2, 4, 6, 8, 10, 12, 14];
        let places: [u32; 16] = [0, 1, 2, 7, 0, 2, 1, 9, 2, 0, 1, 1, 7, 0, 2, 2];
        let x = rows(&mut next, tokens, n);
        let (gf, df) = (cuda.upload(&factors[0]).unwrap(), cuda.upload(&factors[1]).unwrap());
        let (ib, pb, xb) = (cuda.upload(&ids).unwrap(), cuda.upload(&places).unwrap(), cuda.upload(&x).unwrap());
        // The tokens' inputs quantized, the gate and up rows' SITU, quantized, and down.
        let quantize = |x: &kernite_cuda::Buffer<f32>, count: usize, len: usize| {
            let blocks = len / 16;
            let (mut c, mut s) =
                (cuda.alloc::<u32>(count * len / 4).unwrap(), cuda.alloc::<u8>(count * blocks).unwrap());
            let mut g = cuda.alloc::<f32>(count).unwrap();
            let grid = Grid::of([count, 1, 1], [blocks.next_multiple_of(32), 1, 1]);
            k.quantize_nvfp4(grid, x, &mut c, &mut s, &mut g, count as u32, blocks as u32).unwrap();
            (c, s, g)
        };
        let (xq, xs, xg) = quantize(&xb, tokens, n);
        let mut act = cuda.alloc::<f32>(tokens * 8 * pairs).unwrap();
        let blocks = 2 * pairs / 8 / size;
        let p = [2 * pairs, n / 64, slots, 0, blocks, pairs].map(|v| v as u32);
        let g = Grid::of([tokens, 8, blocks], [8, 4, size]);
        k.nvfp4::<1>(
            g, &guc, &gus, &gf, &ib, &pb, &xq, &xs, &xg, &mut act, p[0], p[1], p[2], p[3], p[4], p[5], beta, lb, 1,
        )
        .unwrap();
        let (aq, a_s, ag) = quantize(&act, tokens * 8, pairs);
        let mut y = cuda.alloc::<f32>(tokens * 8 * n).unwrap();
        let blocks = n / 8 / size;
        let p = [n, pairs / 64, slots, 1, blocks, n].map(|v| v as u32);
        let g = Grid::of([tokens, 8, blocks], [8, 4, size]);
        k.nvfp4::<0>(
            g, &dc, &ds, &df, &ib, &pb, &aq, &a_s, &ag, &mut y, p[0], p[1], p[2], p[3], p[4], p[5], beta, lb, 8,
        )
        .unwrap();
        let (act, y) = (act.read().unwrap(), y.read().unwrap());
        let mut held = 0;
        for (i, (&id, &slot)) in ids.iter().zip(&places).enumerate() {
            let (t, slot, id) = (i / 8, slot as usize, id as usize);
            if slot >= slots {
                continue;
            }
            held += 1;
            let ((gc, gs), (dcodes, dscales)) = (&gate_up[slot], &down[slot]);
            let (gc, dcodes) = (unpacked(gc), unpacked(dcodes));
            let row = &x[t * n..][..n];
            let q = numerics::nvfp4(row);
            let dot =
                |r: usize| numerics::dot_nvfp4(&gc[r * n..][..n], &gs[r * n / 16..][..n / 16], &q, factors[0][id]);
            let a: Vec<f32> = (0..pairs).map(|p| numerics::situ(dot(2 * p), dot(2 * p + 1), beta, lb)).collect();
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
            assert_eq!(bits(&act[i * pairs..][..pairs]), bits(&a), "token {t}'s expert {}: the activations", i % 8);
            let m = Matrices::Nvfp4 { gate_up: (&gc, gs, factors[0][id]), down: (&dcodes, dscales, factors[1][id]) };
            let want = numerics::expert(&m, row, pairs, beta, lb);
            assert_eq!(bits(&y[i * n..][..n]), bits(&want), "token {t}'s expert {}: the output", i % 8);
        }
        assert_eq!(held, 13);
    }

    /// As [`each_held_expert_s_output_is_the_numerics_one`], of MXFP8: the gate and up rows, a gate and then its up of
    /// each pair, and the down rows of 3 slots, codes of all 256 bytes and scales of many octaves, some far from 1,
    /// times two tokens' inputs quantized, and their activations quantized: each output of a held expert is
    /// `ik_model::numerics::expert`'s, bit for bit. It runs where a GPU is.
    #[test]
    fn each_held_mxfp8_expert_s_output_is_the_numerics_one() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut next = numbers(23);
        let (n, pairs, slots, tokens, size) = (1024usize, 448usize, 3usize, 2usize, 4usize);
        let (beta, lb) = (4.0f32, 25.0f32);
        let mut matrix = |rows: usize, len: usize| -> (Vec<u8>, Vec<u8>) {
            let codes: Vec<u8> = (0..rows * len).map(|_| next() as u8).collect();
            let scales = (0..rows * len / 32)
                .map(|_| next())
                .map(|r| if r % 13 == 0 { [20u8, 230, 250][(r >> 8) as usize % 3] } else { 112 + (r >> 8) as u8 % 16 })
                .collect();
            (codes, scales)
        };
        let gate_up: Vec<_> = (0..slots).map(|_| matrix(2 * pairs, n)).collect();
        let down: Vec<_> = (0..slots).map(|_| matrix(n, pairs)).collect();
        let bank = |m: &[(Vec<u8>, Vec<u8>)]| {
            let c: Vec<u8> = m.iter().flat_map(|m| m.0.clone()).collect();
            let s: Vec<u8> = m.iter().flat_map(|m| m.1.clone()).collect();
            let words: Vec<u32> = c.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect();
            (cuda.upload(&words).unwrap(), cuda.upload(&s).unwrap())
        };
        let ((guc, gus), (dc, ds)) = (bank(&gate_up), bank(&down));
        let places: [u32; 16] = [0, 1, 2, 7, 0, 2, 1, 9, 2, 0, 1, 1, 7, 0, 2, 2];
        let x = rows(&mut next, tokens, n);
        let (pb, xb) = (cuda.upload(&places).unwrap(), cuda.upload(&x).unwrap());
        let quantize = |x: &kernite_cuda::Buffer<f32>, count: usize, len: usize| {
            let blocks = len / 32;
            let (mut q, mut s) = (cuda.alloc::<u32>(count * len).unwrap(), cuda.alloc::<u8>(count * blocks).unwrap());
            let grid = Grid::of([count, blocks.div_ceil(8), 1], [32, 8, 1]);
            k.quantize_mxfp8(grid, x, &mut q, &mut s, count as u32, blocks as u32).unwrap();
            (q, s)
        };
        let (xq, xs) = quantize(&xb, tokens, n);
        let mut act = cuda.alloc::<f32>(tokens * 8 * pairs).unwrap();
        let (runs, blocks) = (n / 32, 2 * pairs / 8 / size);
        let p = [2 * pairs, runs, slots, 0, blocks, pairs].map(|v| v as u32);
        let g = Grid::of([tokens, 8, blocks], [16, 2, size]);
        k.mxfp8::<1>(g, &guc, &gus, &pb, &xq, &xs, &mut act, p[0], p[1], p[2], p[3], p[4], p[5], beta, lb, runs as u32)
            .unwrap();
        let (aq, a_s) = quantize(&act, tokens * 8, pairs);
        let mut y = cuda.alloc::<f32>(tokens * 8 * n).unwrap();
        let (runs, blocks) = (pairs / 32, n / 8 / size);
        let p = [n, runs, slots, runs, blocks, n].map(|v| v as u32);
        let g = Grid::of([tokens, 8, blocks], [16, 2, size]);
        let tx = 8 * runs as u32;
        k.mxfp8::<0>(g, &dc, &ds, &pb, &aq, &a_s, &mut y, p[0], p[1], p[2], p[3], p[4], p[5], beta, lb, tx).unwrap();
        let (act, y) = (act.read().unwrap(), y.read().unwrap());
        let (mut held, mut nans) = (0, 0);
        for (i, &slot) in places.iter().enumerate() {
            let (t, slot) = (i / 8, slot as usize);
            if slot >= slots {
                continue;
            }
            held += 1;
            let ((gc, gs), (dcodes, dscales)) = (&gate_up[slot], &down[slot]);
            let row = &x[t * n..][..n];
            let q = numerics::mxfp8(row);
            let dot = |r: usize| numerics::dot_mxfp8(&gc[r * n..][..n], &gs[r * n / 32..][..n / 32], &q, 1.0);
            let a: Vec<f32> = (0..pairs).map(|p| numerics::situ(dot(2 * p), dot(2 * p + 1), beta, lb)).collect();
            // A NaN is any NaN: inf - inf is 0x7FFFFFFF on the GPU and 0xFFC00000 on x86.
            let bits = |v: &[f32]| v.iter().map(|v| if v.is_nan() { 0x7FC0_0000 } else { v.to_bits() }).collect();
            let first = |got: &[f32], want: &[f32]| {
                let (g, w): (Vec<u32>, Vec<u32>) = (bits(got), bits(want));
                (0..g.len()).find(|&r| g[r] != w[r]).map(|r| (r, got[r], want[r]))
            };
            let what = |of: &str| format!("token {t}'s expert {}: the {of}", i % 8);
            assert_eq!(first(&act[i * pairs..][..pairs], &a), None, "{}", what("activations"));
            let m = Matrices::Mxfp8 { gate_up: (gc, gs), down: (dcodes, dscales) };
            let want = numerics::expert(&m, row, pairs, beta, lb);
            assert_eq!(first(&y[i * n..][..n], &want), None, "{}", what("output"));
            nans += want.iter().filter(|v| v.is_nan()).count();
        }
        assert_eq!(held, 13);
        assert!(nans < 13 * n / 4, "{nans} outputs of {} are NaNs", 13 * n);
    }
}
