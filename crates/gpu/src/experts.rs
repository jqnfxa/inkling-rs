//! The routed experts of a step. The router picks each token's 8 experts; the GPU works out those that its cache holds,
//! where a layer's `table` `[128]` gives each expert's slot, or a number not below the slots' where it has none, and
//! the CPU the others, which the last kernel adds in.
//!
//! A slot holds an expert's matrix, its codes in one bank and its scales in another, both words, as a tensor core's
//! `mma` takes them, [`tile`]: a tile of 16 rows, of gate and up 8 pairs' gates and then their ups; of a tile, a step
//! of 32 bytes a row, 64 values of NVFP4 or 32 of MXFP8; of a step, the 16 bytes of each lane of a warp. So a warp loads
//! a step of a tile by an instruction, 4 whole lines of memory. NVFP4 has a scale, E4M3, of each 16 values, and a factor
//! of the expert, `amax / denominator`; MXFP8 a scale, UE8M0, of each 32.
//!
//! The products of a token and of a batch are `ik_model::numerics`' bit for bit, so that a token's are the same however
//! it comes: the input, and an expert's activations, quantized as the checkpoint's training quantized them, and each
//! step's `mma`, [`step`](kernels), of an accumulator of 0, added in f32 in the steps' order.

#[kernite_macros::kernels(consts = crate::cores)]
pub mod kernels {
    /// The sum of `v` over the 32 lanes of the warp, into each lane's `v`.
    fn warp_sum(v: f32) {
        let w: f32;
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(w, v, half, 31, 0xffffffff);
            add.rn.f32(v, v, w);
        }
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

    /// `1 / (1 + exp(-x))`, into `y`.
    fn sigmoid(y: f32, x: f32) {
        mul.rn.f32(y, x, -1.442_695);
        ex2.approx.f32(y, y);
        add.rn.f32(y, y, 1.0);
        rcp.rn.f32(y, y);
    }

    /// The 8 experts of token `ctaid.y` of `tokens`, by the first row of a block of `[threads][1]` or `[threads][2]`,
    /// of 128 threads at least, a thread an expert: those of the largest sigmoid of their logit plus their bias, a tie
    /// going to the lower index, in that order, into `ids` `[tokens][8]`; their sigmoids over the 8's sum, times
    /// `scale`, into `wts`; and their slots of `held` `[128]`, `u32::MAX` of one that has none, into `places`. The
    /// first two into `ids_h` and `wts_h` too. The block's second row, where it has one, takes the token's input to the
    /// experts, `x / sqrt(mean(x²) + eps) g` of its `64 steps` floats of `x`, 128 steps at most, a row's threads 4 a
    /// step or more, a thread 16 of them: into `x_n`; into `x_h` too, memory that the host reads, where one of the 8
    /// has no slot, for the experts that the CPUs have; and quantized, [`quantize_block`], into `codes`, `scales` and
    /// `gs`, as [`quantize_nvfp4`] writes a row of `steps`, for [`alone`]. Of a batch, whose input the caller norms and
    /// [`to_host`] sends to the host, a block has one row: of 2048 tokens, it took 88 us where it copied the input
    /// normed already into `x_n` and again.
    ///
    /// The rows work side by side, between the same barriers, and each waits for memory once. A thread of the first
    /// counts the keys before its own, and puts its expert, where it is one of the 8, in the place of its rank, by
    /// atomics, which race with none: of one row of 128 threads, which did all of it in turn and looked for the expert
    /// of each rank, a token took 8.3 us.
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
        scales: *mut u32,
        gs: *mut f32,
        ids_h: *mut u32,
        wts_h: *mut f32,
        tokens: u32,
        steps: u32,
        scale: f32,
        eps: f32,
    ) {
        // The keys; of each of the 8, its expert, its sigmoid and its slot; the input's squares' sum, its largest
        // magnitude, and whether one of the 8 has no slot; and the word of scales of each thread's block.
        let keys: shared<[u32; 128], 16>;
        let best: shared<[u32; 24], 16>;
        let (squares, largest, away): (shared<[f32; 1]>, shared<[u32; 1]>, shared<[u32; 1]>);
        let words: shared<[u32; 512], 16>;
        let (t, y, token, e, rank, id, base, slot, blocks): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (l, b, sig, key, s, sum, got): (f32, f32, f32, f32, f32, f32, f32);
        let past: pred;
        let at: u64;
        mov.u32(t, tid.x);
        mov.u32(y, tid.y);
        mov.u32(token, ctaid.y);
        shl.b32(blocks, steps, 2);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        // The first row: the key of the thread's expert, as an integer of the same order; and 0 where the atomics go.
        let order: u32;
        mov.u32(slot, 0);
        mov.f32(sig, 0.0);
        mov.u32(order, 0);
        setp.ge.u32(past, y, 1);
        if past {
            bra(keyed);
        }
        setp.ge.u32(past, t, 128);
        if past {
            bra(keyed);
        }
        mad.lo.u32(e, token, 128, t);
        mad.wide.u32(at, e, 4, logits);
        ld.global.nc.f32(l, [at]);
        mad.wide.u32(at, t, 4, bias);
        ld.global.nc.f32(b, [at]);
        mad.wide.u32(at, t, 4, held);
        ld.global.nc.u32(slot, [at]);
        sigmoid(sig, l);
        add.rn.f32(key, sig, b);
        mov.b32(order, key);
        shr.s32(e, order, 31);
        shr.u32(e, e, 1);
        xor.b32(order, order, e);
        mov.u32(base, keys);
        mad.lo.u32(base, t, 4, base);
        st.shared.u32([base], order);
        setp.ge.u32(past, t, 24);
        if past {
            bra(keyed);
        }
        mov.u32(base, best);
        mad.lo.u32(base, t, 4, base);
        st.shared.u32([base], 0);
        setp.ge.u32(past, t, 1);
        if past {
            bra(keyed);
        }
        mov.u32(base, largest);
        st.shared.u32([base], 0);
        mov.u32(base, away);
        st.shared.u32([base], 0);
        label(keyed);
        // The second: the thread's 16 values and their weights; and the sum of the input's squares, as [`dense::norm`](
        // crate::dense) has it: lane `l` of the first warp sums the squares of the pairs `32 u + l`, u up, by fma from
        // +0, 48 pairs a round, a row of 3072 values, whose loads it makes before it takes any; then the lanes' sums by
        // halves, 16 to 1, which the first lane gives the others.
        let (v, gv): ([f32; 16], [f32; 16]);
        let (i, pairs): (u32, u32);
        let sq: [f32; 96];
        let (ss, f): (f32, f32);
        for i in 0..16 {
            mov.f32(v[i], 0.0);
            mov.f32(gv[i], 0.0);
        }
        mov.f32(ss, 0.0);
        shl.b32(pairs, blocks, 3);
        setp.lt.u32(past, y, 1);
        if past {
            bra(squared);
        }
        setp.ge.u32(past, t, blocks);
        if past {
            bra(fetched);
        }
        mad.lo.u32(e, token, blocks, t);
        mad.wide.u32(at, e, 64, x);
        for u in 0..4 {
            ld.global.nc.v4.f32((v[4 * u], v[4 * u + 1], v[4 * u + 2], v[4 * u + 3]), [at + 16 * u as i32]);
        }
        mad.wide.u32(at, t, 64, g);
        for u in 0..4 {
            ld.global.nc.v4.f32((gv[4 * u], gv[4 * u + 1], gv[4 * u + 2], gv[4 * u + 3]), [at + 16 * u as i32]);
        }
        label(fetched);
        setp.ge.u32(past, t, 32);
        if past {
            bra(squared);
        }
        mov.u32(i, t);
        label(squaring);
        setp.ge.u32(past, i, pairs);
        if past {
            bra(squared);
        }
        for u in 0..48 {
            let (j, has): (u32, pred);
            add.u32(j, i, (32 * u) as u32);
            setp.lt.u32(has, j, pairs);
            mad.lo.u32(e, token, pairs, j);
            mad.wide.u32(at, e, 8, x);
            mov.f32(sq[2 * u], 0.0);
            mov.f32(sq[2 * u + 1], 0.0);
            if has {
                ld.global.nc.v2.f32((sq[2 * u], sq[2 * u + 1]), [at]);
            }
        }
        for u in 0..96 {
            fma.rn.f32(ss, sq[u], sq[u], ss);
        }
        add.u32(i, i, 1536);
        bra(squaring);
        label(squared);
        warp_sum(ss);
        setp.lt.u32(past, y, 1);
        if past {
            bra(summed);
        }
        setp.gt.u32(past, y, 1);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, t, 1);
        if past {
            bra(summed);
        }
        mov.u32(base, squares);
        st.shared.f32([base], ss);
        label(summed);
        bar.sync(0);
        // The first row: how many keys come before the thread's, greater, or equal and of a lower index, `before` those
        // of its run of 4 the same way; and its expert to its place.
        setp.ge.u32(past, y, 1);
        if past {
            bra(ranked);
        }
        setp.ge.u32(past, t, 128);
        if past {
            bra(ranked);
        }
        let (less, run, own): (u32, u32, u32);
        let more: pred;
        let ranks: [u32; 4];
        mov.u32(base, keys);
        sub.u32(less, order, 1);
        and.b32(own, t, 3);
        shr.u32(run, t, 2);
        setp.ge.u32(past, run, 32);
        if past {
            bra(ranked);
        }
        for u in 0..4 {
            mov.u32(ranks[u], 0);
        }
        for j in 0..32 {
            let other: [u32; 4];
            let than: u32;
            ld.shared.v4.u32((other[0], other[1], other[2], other[3]), [base + 16 * j as u32]);
            setp.gt.u32(more, run, j as u32);
            selp.u32(than, less, order, more);
            for u in 0..4 {
                set.gt.u32.s32(e, other[u], than);
                sub.u32(ranks[u], ranks[u], e);
            }
        }
        let near: [u32; 4];
        mad.lo.u32(base, run, 16, base);
        ld.shared.v4.u32((near[0], near[1], near[2], near[3]), [base]);
        for u in 0..3 {
            setp.gt.u32(more, own, u as u32);
            set.eq.and.u32.u32(e, near[u], order, more);
            sub.u32(ranks[u], ranks[u], e);
        }
        add.u32(rank, ranks[0], ranks[1]);
        add.u32(rank, rank, ranks[2]);
        add.u32(rank, rank, ranks[3]);
        and.b32(rank, rank, 127);
        setp.ge.u32(past, rank, 8);
        if past {
            bra(ranked);
        }
        mov.u32(base, best);
        mad.lo.u32(base, rank, 4, base);
        mov.b32(e, sig);
        atom.shared.max.u32(own, [base], t);
        atom.shared.max.u32(own, [base + 32], e);
        atom.shared.max.u32(own, [base + 64], slot);
        setp.ne.u32(past, slot, 0xFFFF_FFFF);
        if past {
            bra(ranked);
        }
        mov.u32(base, away);
        atom.shared.max.u32(own, [base], 1);
        label(ranked);
        // The second: its values normed; and the largest magnitude, of the warp's, which its first lane gives the
        // block.
        let amax: f32;
        mov.u32(base, squares);
        ld.shared.f32(ss, [base]);
        shl.b32(e, blocks, 4);
        cvt.rn.f32.u32(f, e);
        inverse(got, f);
        quotient(s, ss, f, got);
        add.rn.f32(s, s, eps);
        root(ss, s);
        inverse(f, ss);
        mov.f32(amax, 0.0);
        for i in 0..16 {
            mul.rn.f32(v[i], v[i], f);
            mul.rn.f32(v[i], v[i], gv[i]);
            abs.f32(got, v[i]);
            max.f32(amax, amax, got);
        }
        for apart in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, amax, apart, 31, 0xffffffff);
            max.f32(amax, amax, got);
        }
        and.b32(e, t, 31);
        setp.ne.u32(past, e, 0);
        if past {
            bra(offered);
        }
        setp.lt.u32(past, y, 1);
        if past {
            bra(offered);
        }
        mov.u32(base, largest);
        mov.b32(e, amax);
        atom.shared.max.u32(id, [base], e);
        label(offered);
        bar.sync(0);
        // Of the 8, the first row's first lanes: each its rank's expert, its sigmoid over the 8's sum, and its slot.
        mov.u32(id, 0);
        mov.f32(s, 0.0);
        setp.ge.u32(past, t, 8);
        if past {
            bra(told);
        }
        mov.u32(base, best);
        mad.lo.u32(base, t, 4, base);
        ld.shared.u32(id, [base]);
        ld.shared.f32(s, [base + 32]);
        ld.shared.u32(slot, [base + 64]);
        label(told);
        mov.f32(sum, s);
        for apart in [1u32, 2, 4] {
            shfl.sync.bfly.b32(got, sum, apart, 31, 0xffffffff);
            add.rn.f32(sum, sum, got);
        }
        setp.ge.u32(past, y, 1);
        if past {
            bra(picked);
        }
        setp.ge.u32(past, t, 8);
        if past {
            bra(picked);
        }
        add.rn.f32(sum, sum, 1e-20);
        inverse(got, sum);
        shared_out(s, sum, got);
        mul.rn.f32(s, s, scale);
        mad.lo.u32(e, token, 8, t);
        mad.wide.u32(at, e, 4, ids);
        st.global.u32([at], id);
        mad.wide.u32(at, e, 4, wts);
        st.global.f32([at], s);
        mad.wide.u32(at, e, 4, places);
        st.global.u32([at], slot);
        mad.wide.u32(at, e, 4, ids_h);
        st.global.u32([at], id);
        mad.wide.u32(at, e, 4, wts_h);
        st.global.f32([at], s);
        label(picked);
        // The second: its values, and quantized, as a step's lanes trade the codes; then the first thread of each
        // step's four has its scales, which it gives the thread of the step.
        let (sb, missing): (u32, u32);
        let gq: f32;
        let (w, d): ([b32; 2], [b32; 2]);
        let out: pred;
        mov.u32(sb, 0);
        for h in 0..2 {
            mov.b32(w[h], 0);
        }
        mov.u32(base, largest);
        ld.shared.f32(amax, [base]);
        global_scale(gq, amax);
        setp.lt.u32(past, y, 1);
        if past {
            bra(quantized);
        }
        quantize_block(w, sb, v, gq);
        label(quantized);
        step_codes(d, sb, w, t);
        setp.lt.u32(past, y, 1);
        if past {
            bra(laid);
        }
        setp.gt.u32(past, y, 1);
        if past {
            bra(laid);
        }
        setp.ge.u32(past, t, blocks);
        if past {
            bra(laid);
        }
        mov.u32(base, away);
        ld.shared.u32(missing, [base]);
        setp.ne.u32(out, missing, 0);
        mad.lo.u32(e, token, blocks, t);
        mad.wide.u32(at, e, 8, codes);
        st.global.v2.b32([at], (d[0], d[1]));
        mad.wide.u32(at, e, 64, x_n);
        for u in 0..4 {
            st.global.v4.f32([at + 16 * u as i32], (v[4 * u], v[4 * u + 1], v[4 * u + 2], v[4 * u + 3]));
        }
        mad.wide.u32(at, e, 64, x_h);
        if out {
            for u in 0..4 {
                st.global.v4.f32([at + 16 * u as i32], (v[4 * u], v[4 * u + 1], v[4 * u + 2], v[4 * u + 3]));
            }
        }
        setp.ge.u32(past, t, 512);
        if past {
            bra(laid);
        }
        mov.u32(base, words);
        mad.lo.u32(base, t, 4, base);
        st.shared.u32([base], sb);
        label(laid);
        bar.sync(0);
        setp.lt.u32(past, y, 1);
        if past {
            ret();
        }
        setp.gt.u32(past, y, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, t, 128);
        if past {
            ret();
        }
        setp.ge.u32(past, t, steps);
        if past {
            ret();
        }
        mov.u32(base, words);
        mad.lo.u32(base, t, 16, base);
        ld.shared.u32(sb, [base]);
        mad.lo.u32(e, token, steps, t);
        mad.wide.u32(at, e, 4, scales);
        st.global.u32([at], sb);
        // The global scale, of the first thread.
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        mad.wide.u32(at, token, 4, gs);
        st.global.f32([at], gq);
    }

    /// Before [`seat`]: the `n` words of `items_h` into `items`, and the `words` of `seats_h` into `seats`, as the host
    /// wrote them, which the SMs copy, behind no copy over the bus that runs beside the kernels: of a prompt's MXFP8
    /// layers, a copy of a batch's items waited for the copies of the experts begun before the routing, 1.5 ms; 0 into
    /// the `experts` of `taken`; and `u32::MAX`, no token, into the `rows` of `toks`. A thread a word, `ctaid.x ntid.x
    /// + tid.x` of the four one after another.
    pub extern "ptx-kernel" fn lay(
        items_h: *const u32,
        items: *mut u32,
        n: u32,
        seats_h: *const u32,
        seats: *mut u32,
        words: u32,
        taken: *mut u32,
        experts: u32,
        toks: *mut u32,
        rows: u32,
    ) {
        let (b, size, t, i, v): (u32, u32, u32, u32, u32);
        let past: pred;
        let (at, to): (u64, u64);
        mov.u32(b, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, b, size, t);
        setp.ge.u32(past, i, n);
        if past {
            bra(seated);
        }
        mad.wide.u32(at, i, 4, items_h);
        mad.wide.u32(to, i, 4, items);
        ld.global.u32(v, [at]);
        st.global.u32([to], v);
        ret();
        label(seated);
        sub.u32(i, i, n);
        setp.ge.u32(past, i, words);
        if past {
            bra(counted);
        }
        mad.wide.u32(at, i, 4, seats_h);
        mad.wide.u32(to, i, 4, seats);
        ld.global.u32(v, [at]);
        st.global.u32([to], v);
        ret();
        label(counted);
        sub.u32(i, i, words);
        setp.ge.u32(past, i, experts);
        if past {
            bra(emptied);
        }
        mad.wide.u32(to, i, 4, taken);
        st.global.u32([to], 0);
        ret();
        label(emptied);
        sub.u32(i, i, experts);
        setp.ge.u32(past, i, rows);
        if past {
            ret();
        }
        mad.wide.u32(to, i, 4, toks);
        st.global.u32([to], 0xffff_ffff);
    }

    /// Gives each pair of a batch, a token and an expert of `ids` `[pairs / 8][8]`, a row of its expert's items: where
    /// `seats` `[128][2]` has the first row of the expert, and how far a run of 8 of an item's rows is past the run
    /// before, pair r of the expert, as the pairs come, takes row `first + 8 (r / 32) + (r / 8 % 4) apart + r % 8`, its
    /// token into that row of `toks`, `[room]`, and the row into the pair's place of `rows`, `u32::MAX` of an expert
    /// whose `seats` has that. `taken` `[128]` counts each expert's pairs, by atomics: which row of an expert's a pair
    /// takes is another from run to run, and its product the same. A thread a pair, `ctaid.x ntid.x + tid.x`. Of 32768
    /// pairs the host took 116 us, and the bus 25 for what it wrote.
    pub extern "ptx-kernel" fn seat(
        ids: *const u32,
        seats: *const u32,
        taken: *mut u32,
        toks: *mut u32,
        rows: *mut u32,
        pairs: u32,
        room: u32,
    ) {
        let (b, size, t, i, e, first, apart, r, row, token): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let (at, to): (u64, u64);
        mov.u32(b, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, b, size, t);
        setp.ge.u32(past, i, pairs);
        if past {
            ret();
        }
        mad.wide.u32(at, i, 4, ids);
        ld.global.nc.u32(e, [at]);
        mov.u32(row, 0xffff_ffff);
        setp.ge.u32(past, e, 128);
        if past {
            bra(seated);
        }
        mad.wide.u32(at, e, 8, seats);
        ld.global.nc.u32(first, [at]);
        ld.global.nc.u32(apart, [at + 4]);
        setp.ge.u32(past, first, room);
        if past {
            bra(seated);
        }
        setp.ge.u32(past, apart, room);
        if past {
            bra(seated);
        }
        mad.wide.u32(at, e, 4, taken);
        atom.global.add.u32(r, [at], 1);
        setp.ge.u32(past, r, pairs);
        if past {
            bra(seated);
        }
        and.b32(e, r, 7);
        add.u32(first, first, e);
        // The item, which is below the pairs' count as `r` is.
        shr.u32(e, r, 5);
        setp.ge.u32(past, e, pairs);
        if past {
            bra(seated);
        }
        mad.lo.u32(first, e, 8, first);
        // `apart` once for bit 3 of r and twice for bit 4: a product of two numbers loaded no compare bounds.
        for bit in [8u32, 16, 16] {
            and.b32(e, r, bit);
            setp.ne.u32(past, e, 0);
            selp.u32(e, apart, 0, past);
            setp.ge.u32(past, e, room);
            if past {
                bra(seated);
            }
            add.u32(first, first, e);
        }
        setp.ge.u32(past, first, room);
        if past {
            bra(seated);
        }
        shr.u32(token, i, 3);
        mad.wide.u32(at, first, 4, toks);
        st.relaxed.gpu.global.u32([at], token);
        mov.u32(row, first);
        label(seated);
        mad.wide.u32(to, i, 4, rows);
        st.global.u32([to], row);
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
    /// from 4, as of the f32s from 1.5 2^22, 2^23 and 2^24 on, one of which it adds and takes away again; and of an
    /// even count of steps the last bit of its code is even, as of 1, 2, 4 and 6.
    fn e2m1(e: f32, r: f32) {
        let (a, c): (f32, f32);
        let (low, mid): (pred, pred);
        abs.f32(a, r);
        setp.lt.f32(low, a, 2.0);
        setp.lt.f32(mid, a, 4.0);
        selp.f32(c, 12_582_912.0, 25_165_824.0, mid);
        selp.f32(c, 6_291_456.0, c, low);
        add.rn.f32(e, r, c);
        sub.rn.f32(e, e, c);
        min.f32(e, e, 6.0);
        max.f32(e, e, -6.0);
    }

    /// `e^x - 1` into `y`, as `ik_model::numerics::em1` works it out, bit for bit: `x = n ln 2 + r`, `e^r - 1 = r +
    /// r^2 p(r)`, and `(e^r - 1) 2^n + 2^n - 1`.
    fn em1(y: f32, x: f32) {
        let (t, n, nn, r, rr, p, two, pm): (f32, f32, f32, f32, f32, f32, f32, f32);
        let ni: s32;
        mul.rn.f32(t, x, 1.442_695_04);
        // The whole number nearest `t`, ties to even, as the last bits of `t + 1.5 2^23`: the GPU adds four times as
        // fast as it rounds and converts.
        add.rn.f32(t, t, 12_582_912.0);
        sub.rn.f32(n, t, 12_582_912.0);
        neg.f32(nn, n);
        fma.rn.f32(r, nn, 0.693_359_4, x);
        fma.rn.f32(r, nn, -2.121_944_4e-4, r);
        mov.f32(p, 1.987_569_1e-4);
        for c in [1.398_2e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
            fma.rn.f32(p, p, r, c);
        }
        mul.rn.f32(rr, r, r);
        fma.rn.f32(p, p, rr, r);
        mov.b32(ni, t);
        add.s32(ni, ni, 127);
        shl.b32(ni, ni, 23);
        mov.b32(two, ni);
        sub.rn.f32(pm, two, 1.0);
        fma.rn.f32(y, p, two, pm);
    }

    /// What [`situ`] multiplies by: `2 / beta`, `2 / lb` and `beta lb`.
    fn situ_by(by: [f32; 3], beta: f32, lb: f32) {
        div.rn.f32(by[0], 2.0, beta);
        div.rn.f32(by[1], 2.0, lb);
        mul.rn.f32(by[2], beta, lb);
    }

    /// The activation of a pair's gate `g` and up `u` into `a`, as `ik_model::numerics::situ` works it out, bit for
    /// bit: of `e1 = em1(2 g / beta)`, `e2 = em1(-g)` and `e3 = em1(2 u / lb)`, `(e1 e3 beta lb) / ((e1 + 2) (e2 + 2)
    /// (e3 + 2))`, the exponents of `e1` and `e3` held to -20 to 20 and of `e2` to -20 to 80. `by` has `2 / beta`, `2 /
    /// lb` and `beta lb`, [`situ_by`], once for all of a thread's.
    fn situ(a: f32, g: f32, u: f32, by: [f32; 3]) {
        let (t, e1, e2, e3, d, f): (f32, f32, f32, f32, f32, f32);
        mul.rn.f32(t, by[0], g);
        max.f32(t, t, -20.0);
        min.f32(t, t, 20.0);
        em1(e1, t);
        neg.f32(t, g);
        max.f32(t, t, -20.0);
        min.f32(t, t, 80.0);
        em1(e2, t);
        mul.rn.f32(t, by[1], u);
        max.f32(t, t, -20.0);
        min.f32(t, t, 20.0);
        em1(e3, t);
        add.rn.f32(d, e1, 2.0);
        add.rn.f32(f, e2, 2.0);
        mul.rn.f32(d, d, f);
        add.rn.f32(f, e3, 2.0);
        mul.rn.f32(d, d, f);
        mul.rn.f32(t, e1, e3);
        mul.rn.f32(t, t, by[2]);
        div.rn.f32(a, t, d);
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

    /// The global scale of a row of largest magnitude `amax`, `amax / 2688`, into `g`.
    fn global_scale(g: f32, amax: f32) {
        let least: pred;
        let (d, one): (f32, f32);
        mov.f32(d, 2688.0);
        mov.f32(one, 3.720_238_2e-4);
        quotient(g, amax, d, one);
        setp.lt.f32(least, amax, 7.888_609e-31);
        if least {
            div.rn.f32(g, amax, 2688.0);
        }
    }

    /// `s / sum`, into `s`, of `one` the f32 nearest `1 / sum`.
    fn shared_out(s: f32, sum: f32, one: f32) {
        let q: f32;
        let least: pred;
        quotient(q, s, sum, one);
        setp.lt.f32(least, s, 7.888_609e-31);
        if least {
            div.rn.f32(q, s, sum);
        }
        mov.f32(s, q);
    }

    /// Of a block of 16 values `v` of largest magnitude `a` and of the row's global scale `g`: for each of the two
    /// scales `e4m3(a / (g d))`, `d` 6 and 4, its mantissa `ms` and exponent `xs`, its `unit`, the scale times `g`, and
    /// the quotients `r` of the values by it, of a unit of 0 by 2^100, which leaves none that rounds to a code but 0.
    /// Of `FAR = 1` by `div.rn`, for a `g` near the ends of an f32's range.
    fn rated<const FAR: usize>(ms: [u32; 2], xs: [u32; 2], unit: [f32; 2], r: [f32; 32], v: [f32; 16], a: f32, g: f32) {
        for s in 0..2 {
            let (gd, one, q, value, by): (f32, f32, f32, f32, f32);
            let zero: pred;
            mul.rn.f32(gd, g, [6.0f32, 4.0][s]);
            if FAR == 1 {
                div.rn.f32(q, a, gd);
            } else {
                inverse(one, gd);
                quotient(q, a, gd, one);
            }
            e4m3(ms[s], xs[s], value, q);
            mul.rn.f32(unit[s], value, g);
            setp.eq.f32(zero, unit[s], 0.0);
            selp.f32(by, 1.267_650_6e30, unit[s], zero);
            if FAR == 0 {
                inverse(one, by);
            }
            for i in 0..16 {
                if FAR == 1 {
                    div.rn.f32(r[16 * s + i], v[i], by);
                } else {
                    quotient(r[16 * s + i], v[i], by, one);
                }
            }
        }
    }

    /// A block of 16 values `v` of a row of global scale `g` quantized to NVFP4 as `ik_model::numerics::nvfp4` has it,
    /// bit for bit: of the two scales `e4m3(amax / (g d))`, `d` 6 and 4, the codes nearest `v / (s g)` and the scale of
    /// the least sum of `|v - e2m1 (s g)|` in the order of halves, 6's of a tie, each operation rounded to the nearest
    /// f32; of `g` 0, codes and scale 0. The codes, 8 a word, the first value's in the low bits, into `w`, and the
    /// scale's into `sb`.
    fn quantize_block(w: [b32; 2], sb: u32, v: [f32; 16], g: f32) {
        let (a, t): (f32, f32);
        mov.f32(a, 0.0);
        for i in 0..16 {
            abs.f32(t, v[i]);
            max.f32(a, a, t);
        }
        let (ev, err, ms, xs): ([f32; 32], [f32; 2], [u32; 2], [u32; 2]);
        let (r, unit): ([f32; 32], [f32; 2]);
        let far: pred;
        setp.lt.f32(far, g, 8.271_806e-25);
        setp.gt.or.f32(far, g, 1.208_925_8e24, far);
        if far {
            bra(far_off);
        }
        rated::<0>(ms, xs, unit, r, v, a, g);
        bra(divided);
        label(far_off);
        rated::<1>(ms, xs, unit, r, v, a, g);
        label(divided);
        for s in 0..2 {
            let terms: [f32; 16];
            for i in 0..16 {
                e2m1(ev[16 * s + i], r[16 * s + i]);
                mul.rn.f32(t, ev[16 * s + i], unit[s]);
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
        setp.lt.f32(four, err[1], err[0]);
        selp.u32(m, ms[1], ms[0], four);
        selp.u32(xe, xs[1], xs[0], four);
        mad.lo.u32(sb, xe, 8, m);
        mov.b32(w[0], 0);
        mov.b32(w[1], 0);
        for i in 0..16 {
            let bits: u32;
            selp.f32(t, ev[16 + i], ev[i], four);
            // A code's 3 bits are an f32's at 24..22, of its value times 2^-126, whose bits 30 to 25 are 0, and its
            // sign is bit 31's, of no 0.
            fma.rn.f32(t, t, 1.175_494_35e-38, 0.0);
            mov.b32(bits, t);
            shr.u32(m, bits, 22);
            shr.u32(bits, bits, 28);
            or.b32(m, m, bits);
            bfi.b32(w[i / 8], m, w[i / 8], 4 * (i as u32 % 8), 4);
        }
        setp.eq.f32(none, g, 0.0);
        if none {
            mov.b32(w[0], 0);
            mov.b32(w[1], 0);
            mov.u32(sb, 0);
        }
    }

    /// The words `q` and `q + 4` of the 8 of codes of a step, into `d`, of thread `4 s + q`, `t`, of four that have two
    /// each, `w`, a block of 16 values of the step: which are thread `4 s + q / 2`'s and the one 2 on's, the first of
    /// their two or the second. And the scales of the four's blocks, `sb`, into the first's, a byte each.
    fn step_codes(d: [b32; 2], sb: u32, w: [b32; 2], t: u32) {
        let (e, src, got): (u32, u32, u32);
        let odd: pred;
        and.b32(e, t, 1);
        setp.ne.u32(odd, e, 0);
        bfe.u32(e, t, 1, 1);
        for h in 0..2u32 {
            let (lo, hi): (b32, b32);
            bfi.b32(src, e, t, 0, 1);
            bfi.b32(src, h, src, 1, 1);
            shfl.sync.idx.b32(lo, w[0], src, 31, 0xffffffff);
            shfl.sync.idx.b32(hi, w[1], src, 31, 0xffffffff);
            selp.b32(d[h], hi, lo, odd);
        }
        for i in 1..4u32 {
            shfl.sync.down.b32(got, sb, i, 31, 0xffffffff);
            bfi.b32(sb, got, sb, 8 * i, 8);
        }
    }

    /// Each row of `x` `[rows][64 steps]`, of f32 or with `HALF` of BF16, two a word, quantized to NVFP4 as
    /// `ik_model::numerics::nvfp4` quantizes it, bit for bit, [`quantize_block`]: its global scale `g`, its largest
    /// magnitude over 6 times 448, into `gs` `[rows]`, and of each step, its codes into `codes` `[rows][steps][4][2]`,
    /// words `q` and `q + 4` of its 8 together, as a lane of [`step`] takes them, and its 4 scales into a word of
    /// `scales` `[rows][steps]`. A block of threads a row, `ctaid.x`, `[4][.]`, of whole warps, 1024 at most: thread
    /// `(j, s)` has block `j` of step `s`.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn quantize_nvfp4<const HALF: usize>(
        x: *const f32,
        codes: *mut u32,
        scales: *mut u32,
        gs: *mut f32,
        rows: u32,
        steps: u32,
    ) {
        let amaxes: shared<[f32; 1024]>;
        let (row, j, s, b, e, threads, mine, base, sb, src, got32): (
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
        let at: u64;
        let v: [f32; 16];
        let (w, d): ([b32; 2], [b32; 2]);
        let (amax, a, got, g): (f32, f32, f32, f32);
        mov.u32(row, ctaid.x);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mov.u32(j, tid.x);
        mov.u32(s, tid.y);
        mad.lo.u32(b, s, 4, j);
        for i in 0..16 {
            mov.f32(v[i], 0.0);
        }
        setp.ge.u32(past, s, steps);
        if past {
            bra(loaded);
        }
        mad.lo.u32(e, row, steps, s);
        mad.lo.u32(e, e, 4, j);
        if HALF == 0 {
            mad.wide.u32(at, e, 64, x);
            for u in 0..4 {
                ld.global.nc.v4.f32((v[4 * u], v[4 * u + 1], v[4 * u + 2], v[4 * u + 3]), [at + 16 * u as i32]);
            }
        } else {
            mad.wide.u32(at, e, 32, x);
            for u in 0..2 {
                let q: [bf16x2; 4];
                ld.global.nc.v4.b32((q[0], q[1], q[2], q[3]), [at + 16 * u as i32]);
                for r in 0..4 {
                    let two: [f32; 2];
                    values(two, q[r]);
                    mov.f32(v[8 * u + 2 * r], two[0]);
                    mov.f32(v[8 * u + 2 * r + 1], two[1]);
                }
            }
        }
        label(loaded);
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
        setp.ge.u32(past, s, 256);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, b, 4, base);
        st.shared.f32([mine], amax);
        label(stored);
        bar.sync(0);
        mov.u32(threads, ntid.y);
        for k in 0..32 {
            mov.f32(got, 0.0);
            setp.lt.u32(has, 8 * k as u32, threads);
            if has {
                ld.shared.f32(got, [base + 128 * k as u32]);
            }
            max.f32(amax, amax, got);
        }
        global_scale(g, amax);
        quantize_block(w, sb, v, g);
        step_codes(d, sb, w, b);
        setp.ge.u32(past, s, steps);
        if past {
            ret();
        }
        setp.ge.u32(past, j, 4);
        if past {
            ret();
        }
        mad.lo.u32(e, row, steps, s);
        mad.lo.u32(src, e, 4, j);
        mad.wide.u32(at, src, 8, codes);
        st.global.v2.b32([at], (d[0], d[1]));
        setp.ge.u32(past, j, 1);
        if past {
            ret();
        }
        mad.wide.u32(at, e, 4, scales);
        st.global.u32([at], sb);
        setp.ge.u32(past, s, 1);
        if past {
            ret();
        }
        mad.wide.u32(at, row, 4, gs);
        st.global.f32([at], g);
    }

    /// Each row of `x` `[rows][32 steps]`, of f32 or with `HALF` of BF16, two a word, quantized to MXFP8 as
    /// `ik_model::numerics::mxfp8` quantizes it, bit for bit: of each step its scale `s`, the least of 0 to 254 for
    /// which `448 2^(s - 127)` is not below the step's largest magnitude, into a word of `scales` `[rows][steps]`, and
    /// each value times `2^(127 - s)` as the E4M3 nearest it, 4 a word, into `codes` `[rows][steps][4][2]`, words `q`
    /// and `q + 4` of the step's 8 together, as [`quantize_nvfp4`] writes them. A warp a step: the grid is `[rows][.]`
    /// and a block `[4][8][.]`, whose warp `w` has step `ctaid.y ntid.z + w` of row `ctaid.x`, lane `(i, p)` value `4 p
    /// + i`.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn quantize_mxfp8<const HALF: usize>(
        x: *const f32,
        codes: *mut u32,
        scales: *mut u32,
        rows: u32,
        steps: u32,
    ) {
        let (row, blk, i, p, lane, e, bits, ex, fr, s, f, m, xe, src): (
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
        let (v, a, got, u, fv, value): (f32, f32, f32, f32, f32, f32);
        let (past, n): (pred, pred);
        let (w, t): (u32, u32);
        let at: u64;
        mov.u32(row, ctaid.x);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mov.u32(i, tid.x);
        mov.u32(p, tid.y);
        mad.lo.u32(lane, p, 4, i);
        mov.u32(blk, ctaid.y);
        mov.u32(e, ntid.z);
        mov.u32(t, tid.z);
        mad.lo.u32(blk, blk, e, t);
        mov.f32(v, 0.0);
        setp.ge.u32(past, blk, steps);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, p, 8);
        if past {
            bra(loaded);
        }
        setp.ge.u32(past, i, 4);
        if past {
            bra(loaded);
        }
        mad.lo.u32(e, row, steps, blk);
        mad.lo.u32(e, e, 32, lane);
        if HALF == 0 {
            mad.wide.u32(at, e, 4, x);
            ld.global.nc.f32(v, [at]);
        } else {
            let (half, of): (u32, u32);
            let (word, two): (b32, [f32; 2]);
            and.b32(half, e, 1);
            shr.u32(e, e, 1);
            mul.lo.u32(of, rows, steps);
            shl.b32(of, of, 4);
            setp.ge.u32(past, e, of);
            if past {
                bra(loaded);
            }
            mad.wide.u32(at, e, 4, x);
            ld.global.nc.b32(word, [at]);
            values(two, word);
            setp.eq.u32(n, half, 1);
            selp.f32(v, two[1], two[0], n);
        }
        label(loaded);
        abs.f32(a, v);
        for apart in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, a, apart, 31, 0xffffffff);
            max.f32(a, a, got);
        }
        mov.b32(bits, a);
        shr.u32(ex, bits, 23);
        and.b32(fr, bits, 0x7F_FFFF);
        setp.gt.u32(n, fr, 0x60_0000);
        selp.u32(s, 1, 0, n);
        add.u32(s, s, ex);
        max.u32(s, s, 8);
        sub.u32(s, s, 8);
        setp.eq.u32(n, bits, 0x7F80_0000);
        if n {
            mov.u32(s, 254);
        }
        setp.gt.u32(n, bits, 0x7F80_0000);
        if n {
            mov.u32(s, 0);
        }
        sub.u32(f, 254, s);
        shl.b32(f, f, 23);
        setp.eq.u32(n, s, 254);
        if n {
            mov.u32(f, 0x40_0000);
        }
        mov.b32(fv, f);
        mul.rn.f32(u, v, fv);
        abs.f32(u, u);
        e4m3(m, xe, value, u);
        mad.lo.u32(w, xe, 8, m);
        setp.lt.f32(n, v, 0.0);
        if n {
            or.b32(w, w, 0x80);
        }
        // A word's 4 codes, in its first lane; then place `p` of the 8 takes word `p / 2 + 4 (p % 2)`.
        for k in 1..4u32 {
            shfl.sync.down.b32(t, w, k, 31, 0xffffffff);
            bfi.b32(w, t, w, 8 * k, 8);
        }
        mov.u32(src, 0);
        shr.u32(t, lane, 3);
        bfi.b32(src, t, src, 2, 2);
        shr.u32(t, lane, 2);
        bfi.b32(src, t, src, 4, 1);
        shfl.sync.idx.b32(w, w, src, 31, 0xffffffff);
        setp.ge.u32(past, blk, steps);
        if past {
            ret();
        }
        setp.ge.u32(past, i, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, p, 8);
        if past {
            ret();
        }
        mad.lo.u32(e, row, steps, blk);
        mad.lo.u32(src, e, 8, p);
        mad.wide.u32(at, src, 4, codes);
        st.global.u32([at], w);
        setp.ge.u32(past, p, 1);
        if past {
            ret();
        }
        mad.wide.u32(at, e, 4, scales);
        st.global.u32([at], s);
    }

    /// The words that [`rows`] and [`cols`] give [`step`], of NVFP4 and of MXFP8: what its `mma` takes, or what whole
    /// numbers do.
    const ROWS: [usize; 2] = [[16, 24], [5, 5]][SCALED as usize];
    const COLS: [usize; 2] = [[12, 15], [3, 3]][SCALED as usize];

    /// The registers of a thread of [`batch`], of NVFP4 and of MXFP8: as many as its blocks an SM is best with.
    const REGISTERS: [usize; 2] = [[160, 128], [128, 128]][SCALED as usize];

    /// The doubled values of the 8 E2M1 codes of `w`, whole numbers from -12 to 12, a byte each, into `d`.
    fn doubled(d: [b32; 2], w: b32) {
        for h in 0..2 {
            let (codes, below): (b32, b32);
            shr.u32(codes, w, 16 * h as u32);
            // A code's sign has `prmt` give the sign of the magnitude's byte, 0: the values above 0, then those below.
            prmt.b32(d[h], 0x0302_0100, 0x0c08_0604, codes);
            xor.b32(codes, codes, 0x8888);
            prmt.b32(below, 0x0302_0100, 0x0c08_0604, codes);
            or.b32(d[h], d[h], 0x8080_8080);
            sub.u32(d[h], d[h], below);
            xor.b32(d[h], d[h], 0x8080_8080);
        }
    }

    /// The whole mantissas of the 4 E4M3 codes of `w`, a byte each, into `m`, and their exponents from that of the
    /// codes below 2^-5, 0, into `e`: a code's value is `m 2^(e - 9)`.
    fn parts(m: u32, e: u32, w: b32) {
        let normal: u32;
        shr.u32(e, w, 3);
        and.b32(e, e, 0x0f0f_0f0f);
        add.u32(normal, e, 0x0f0f_0f0f);
        shr.u32(normal, normal, 4);
        and.b32(normal, normal, 0x0101_0101);
        and.b32(m, w, 0x0707_0707);
        mad.lo.u32(m, normal, 8, m);
        sub.u32(e, e, normal);
    }

    /// The magnitudes of the 4 E4M3 codes of `w`, in whole numbers of 2^-9, below 2^18, into `v`, and their exponents
    /// into `e`, as [`parts`] gives them.
    fn whole(v: [u32; 4], e: u32, w: b32) {
        let m: u32;
        parts(m, e, w);
        for k in 0..4 {
            let by: u32;
            prmt.b32(v[k], m, 0, 0x4440 + k as u32);
            prmt.b32(by, e, 0, 0x4440 + k as u32);
            shl.b32(v[k], v[k], by);
        }
    }

    /// The greater of each byte of `a` and `b`, all below 128, into `a`.
    fn greater(a: u32, b: u32) {
        let (t, v): (u32, u32);
        or.b32(t, a, 0x8080_8080);
        sub.u32(t, t, b);
        shr.u32(t, t, 7);
        and.b32(t, t, 0x0101_0101);
        mul.lo.u32(t, t, 255);
        and.b32(v, a, t);
        not.b32(t, t);
        and.b32(t, b, t);
        or.b32(a, v, t);
    }

    /// The greatest of the bytes of `a` that the 4 lanes of a `g` have, all below 128, into byte 0 of `most`, and of
    /// those of `b` into byte 2; bytes 1 and 3 are of no use.
    fn greatest(most: u32, a: u32, b: u32) {
        let t: u32;
        prmt.b32(most, a, b, 0x5410);
        prmt.b32(t, a, b, 0x7632);
        greater(most, t);
        shr.u32(t, most, 8);
        greater(most, t);
        for by in [1u32, 2] {
            shfl.sync.bfly.b32(t, most, by, 31, 0xffffffff);
            greater(most, t);
        }
    }

    /// The 4 E4M3 codes of `w` as three words of bytes, `d`: a value, in whole numbers of 2^-9, is `d0 + 2^6 d1 + 2^12
    /// d2`, `d0` and `d1` from 0 to 63 and `d2` from -60 to 60. Their exponents, as [`parts`] gives them, into `e`; and
    /// of each, `2^(6 - e)` into its byte of `small`, 1 of an `e` of 7 or 8 and 0 past it.
    fn digits(d: [b32; 3], small: b32, e: u32, w: b32) {
        let (m, below, t): (u32, u32, u32);
        parts(m, e, w);
        // The mantissas with their signs: of one below 0, all its bits the other way and 1 more, kept in its byte.
        prmt.b32(below, w, 0, 0xba98);
        xor.b32(m, m, below);
        and.b32(m, m, 0x7f7f_7f7f);
        and.b32(t, below, 0x0101_0101);
        add.u32(m, m, t);
        and.b32(t, below, 0x8080_8080);
        xor.b32(m, m, t);
        let of: [b32; 4];
        for k in 0..4 {
            let (v, by, t): (u32, u32, u32);
            prmt.b32(v, m, 0, 0x8880 + 0x1111 * k as u32);
            prmt.b32(by, e, 0, 0x4440 + k as u32);
            shl.b32(v, v, by);
            and.b32(of[k], v, 63);
            shl.b32(t, v, 2);
            and.b32(t, t, 0x3f00);
            or.b32(of[k], of[k], t);
            shl.b32(t, v, 4);
            and.b32(t, t, 0xffff_0000);
            or.b32(of[k], of[k], t);
        }
        let (low, high): ([b32; 2], [b32; 2]);
        for h in 0..2 {
            prmt.b32(low[h], of[2 * h], of[2 * h + 1], 0x5140);
            prmt.b32(high[h], of[2 * h], of[2 * h + 1], 0x7362);
        }
        prmt.b32(d[0], low[0], low[1], 0x5410);
        prmt.b32(d[1], low[0], low[1], 0x7632);
        prmt.b32(d[2], high[0], high[1], 0x5410);
        // The codes' exponents, a digit each, as `prmt` takes them: a digit past 7 has it give the sign of a byte, 0.
        let (at, past): (u32, b32);
        shr.u32(at, w, 3);
        and.b32(at, at, 0x0f0f_0f0f);
        shr.u32(t, at, 4);
        or.b32(at, at, t);
        prmt.b32(at, at, 0, 0x4420);
        prmt.b32(small, 0x1020_4040, 0x0102_0408, at);
        xor.b32(at, at, 0x8888);
        prmt.b32(past, 0x0101, 0, at);
        or.b32(small, small, past);
    }

    /// The power of two `2^(s - 127)` of UE8M0 `s`, into `v`.
    fn power(v: f32, s: u32) {
        let t: u32;
        shl.b32(t, s, 23);
        max.u32(t, t, 0x40_0000);
        mov.b32(v, t);
    }

    /// The rows of a step for [`step`], into `r`: lane `(q, g)` has words `q` and `q + 4` of the step's 8 of rows `g`
    /// and `g + 8` in turn, `a`; and `s`, the scales of row `g`, of a lane of an even `q`, or `g + 8`.
    fn rows<const FP8: usize, const ONE: bool>(r: [b32; ROWS[FP8]], a: [b32; 4], s: u32) {
        if SCALED {
            for i in 0..4 {
                mov.b32(r[i], a[i]);
            }
            mov.b32(r[4], s);
        } else {
            for i in 0..2 {
                let (of, from): (u32, u32);
                mov.u32(from, laneid);
                and.b32(from, from, 30);
                add.u32(from, from, i as u32);
                shfl.sync.idx.b32(of, s, from, 31, 0xffffffff);
                if FP8 == 0 {
                    let e: u32;
                    let v: [u32; 4];
                    whole(v, e, of);
                    for k in 0..4 {
                        mov.b32(r[8 + 4 * i + k], v[k]);
                    }
                    for h in 0..2 {
                        let d: [b32; 2];
                        doubled(d, a[2 * h + i]);
                        mov.b32(r[4 * h + i], d[0]);
                        mov.b32(r[4 * h + i + 2], d[1]);
                    }
                } else {
                    let by: f32;
                    and.b32(of, of, 255);
                    power(by, of);
                    mov.b32(r[22 + i], by);
                }
            }
            if FP8 == 1 {
                let e: [u32; 4];
                for i in 0..4 {
                    mov.b32(r[i], a[i]);
                    if !ONE {
                        let d: [b32; 3];
                        digits(d, r[16 + i], e[i], a[i]);
                        for k in 0..3 {
                            mov.b32(r[4 + 4 * k + i], d[k]);
                        }
                    }
                }
                if !ONE {
                    let most: u32;
                    greater(e[0], e[2]);
                    greater(e[1], e[3]);
                    greatest(most, e[0], e[1]);
                    for i in 0..2 {
                        let t: u32;
                        prmt.b32(t, most, 0, 0x4440 + 2 * i as u32);
                        sub.u32(r[20 + i], 32, t);
                    }
                }
            }
        }
    }

    /// The columns of a step for [`step`], into `c`: lane `(q, g)` has words `q` and `q + 4` of the step's 8 of column
    /// `g`, `b`, and its scales, `s`.
    fn cols<const FP8: usize, const ONE: bool>(c: [b32; COLS[FP8]], b: [b32; 2], s: u32) {
        if SCALED || FP8 == 1 {
            mov.b32(c[0], b[0]);
            mov.b32(c[1], b[1]);
            mov.b32(c[2], s);
        }
        if !SCALED && (FP8 == 0 || !ONE) {
            // What lanes `(q, g)` have of columns `2 q` and `2 q + 1`: their scales, and of MXFP8 their greatest
            // exponents.
            let word: u32;
            mov.u32(word, s);
            if FP8 == 1 {
                let e: [u32; 2];
                for i in 0..2 {
                    let d: [b32; 3];
                    digits(d, c[9 + i], e[i], b[i]);
                    for k in 0..3 {
                        mov.b32(c[3 + 2 * k + i], d[k]);
                    }
                }
                greater(e[0], e[1]);
                greatest(e[1], e[0], e[0]);
                prmt.b32(word, s, e[1], 0x7740);
            }
            let (half, column): (u32, u32);
            let other: pred;
            // Of one token in every column, an even column has the first block of each two, and an odd one the second.
            mov.u32(half, tid.x);
            shr.u32(half, half, 1);
            mov.u32(column, tid.y);
            and.b32(column, column, 1);
            setp.ne.u32(other, half, column);
            for i in 0..2 {
                let (of, from): (u32, u32);
                mov.u32(from, tid.x);
                mad.lo.u32(from, from, 8, 4 * i as u32);
                mov.u32(of, word);
                if !ONE {
                    shfl.sync.idx.b32(of, word, from, 31, 0xffffffff);
                }
                if FP8 == 0 {
                    let d: [b32; 2];
                    if i == 0 || !ONE {
                        let (v, e): ([u32; 4], u32);
                        whole(v, e, of);
                        for k in 0..4 {
                            mov.b32(c[4 + 4 * i + k], v[k]);
                        }
                    }
                    doubled(d, b[i]);
                    for k in 0..2 {
                        if ONE {
                            selp.b32(d[k], 0, d[k], other);
                        }
                        mov.b32(c[2 * i + k], d[k]);
                    }
                } else {
                    let (t, by): (u32, f32);
                    prmt.b32(t, of, 0, 0x4441);
                    mov.b32(c[11 + i], t);
                    and.b32(of, of, 255);
                    power(by, of);
                    mul.rn.f32(by, by, 3.814_697_265_625e-6);
                    mov.b32(c[13 + i], by);
                }
            }
        }
    }

    /// The products of a step of 16 rows and 8 columns, [`rows`] and [`cols`], as `ik_model::numerics` has them: of
    /// NVFP4, 64 values, of MXFP8, with `FP8`, 32. Lane `(q, g)` gets those of rows `g` and `g + 8` and columns `2 q`
    /// and `2 q + 1`, into `p`, each the sum rounded toward 0: what one `mma` of an accumulator of 0 gives where the
    /// tensor cores take scaled blocks, and the same bits by whole numbers where they do not. With `ONE`, whose columns
    /// are all the same, `p[1]` and `p[3]` are none.
    fn step<const FP8: usize, const ONE: bool>(p: [f32; 4], r: [b32; ROWS[FP8]], c: [b32; COLS[FP8]]) {
        if SCALED {
            let z: u16;
            mov.u16(z, 0);
            for i in 0..4 {
                mov.f32(p[i], 0.0);
            }
            if FP8 == 0 {
                mma.sync.aligned.m16n8k64.row.col.kind__mxf4nvf4.block_scale.scale_vec__4X.f32.e2m1.e2m1.f32.ue4m3(
                    (p[0], p[1], p[2], p[3]),
                    (r[0], r[1], r[2], r[3]),
                    (c[0], c[1]),
                    (p[0], p[1], p[2], p[3]),
                    r[4],
                    (z, z),
                    c[2],
                    (z, z),
                );
            } else {
                mma.sync.aligned.m16n8k32.row.col.kind__mxf8f6f4.block_scale.f32.e4m3.e4m3.f32.ue8m0(
                    (p[0], p[1], p[2], p[3]),
                    (r[0], r[1], r[2], r[3]),
                    (c[0], c[1]),
                    (p[0], p[1], p[2], p[3]),
                    r[4],
                    (z, z),
                    c[2],
                    (z, z),
                );
            }
        } else if FP8 == 0 && !ONE {
            whole_nvfp4(p, r, c);
        } else if ONE {
            let two: [f32; 2];
            if FP8 == 0 {
                one_nvfp4(two, r, c);
            } else {
                let x: [b32; 3];
                for i in 0..3 {
                    mov.b32(x[i], c[i]);
                }
                cut_mxfp8(two, r, x);
            }
            for i in 0..2 {
                mov.f32(p[2 * i], two[i]);
                mov.f32(p[2 * i + 1], 0.0);
            }
        } else {
            whole_mxfp8(p, r, c);
        }
    }

    /// [`step`] of NVFP4 by whole numbers. A block's 16 doubled products are a whole number below 2^12, which `mma`s of
    /// bytes sum: of 32 values, two blocks, the sum of both and that of the first, whose lanes alone have values. Times
    /// the block's two scales they are whole numbers of 2^-20, below 2^47, and the 4 blocks' sum is one of 64 bits.
    fn whole_nvfp4(p: [f32; 4], r: [b32; ROWS[0]], c: [b32; COLS[0]]) {
        let (q, first, z): (u32, pred, s32);
        let sum: [s64; 4];
        mov.u32(q, tid.x);
        setp.lt.u32(first, q, 2);
        mov.s32(z, 0);
        for i in 0..4 {
            mov.s64(sum[i], 0);
        }
        for h in 0..2 {
            let (both, one, b): ([s32; 4], [s32; 4], [b32; 2]);
            mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32(
                (both[0], both[1], both[2], both[3]),
                (r[4 * h], r[4 * h + 1], r[4 * h + 2], r[4 * h + 3]),
                (c[2 * h], c[2 * h + 1]),
                (z, z, z, z),
            );
            selp.b32(b[0], c[2 * h], 0, first);
            selp.b32(b[1], c[2 * h + 1], 0, first);
            mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32(
                (one[0], one[1], one[2], one[3]),
                (r[4 * h], r[4 * h + 1], r[4 * h + 2], r[4 * h + 3]),
                (b[0], b[1]),
                (z, z, z, z),
            );
            for i in 0..4 {
                sub.s32(both[i], both[i], one[i]);
                for k in 0..2 {
                    let (t, w, x): (s32, s32, s32);
                    mov.b32(w, r[8 + 4 * (i / 2) + 2 * h + k]);
                    mov.b32(x, c[4 + 4 * (i % 2) + 2 * h + k]);
                    if k == 0 {
                        mul.lo.s32(t, one[i], w);
                    } else {
                        mul.lo.s32(t, both[i], w);
                    }
                    mad.wide.s32(sum[i], t, x, sum[i]);
                }
            }
        }
        for i in 0..4 {
            toward_0(p[i], sum[i]);
        }
    }

    /// [`whole_nvfp4`] of one token, which [`cols`] of `ONE` has in every column, the first of each two blocks in the
    /// even ones and the second in the odd, so that one `mma` sums each: the products of rows `g` and `g + 8`.
    fn one_nvfp4(p: [f32; 2], r: [b32; ROWS[0]], c: [b32; COLS[0]]) {
        let z: s32;
        let sum: [s64; 2];
        mov.s32(z, 0);
        for i in 0..2 {
            mov.s64(sum[i], 0);
        }
        for h in 0..2 {
            let of: [s32; 4];
            mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32(
                (of[0], of[1], of[2], of[3]),
                (r[4 * h], r[4 * h + 1], r[4 * h + 2], r[4 * h + 3]),
                (c[2 * h], c[2 * h + 1]),
                (z, z, z, z),
            );
            for i in 0..2 {
                for k in 0..2 {
                    let (t, w, x): (s32, s32, s32);
                    mov.b32(w, r[8 + 4 * i + 2 * h + k]);
                    mov.b32(x, c[4 + 2 * h + k]);
                    mul.lo.s32(t, of[2 * i + k], w);
                    mad.wide.s32(sum[i], t, x, sum[i]);
                }
            }
        }
        for i in 0..2 {
            toward_0(p[i], sum[i]);
        }
    }

    /// `sum` 2^-20s, below 2^49, rounded toward 0 to an f32: as `2^25 high + low`, of the `high` that leaves the least
    /// `low`, each of 24 bits, so that an f32 holds it and one addition rounds them once.
    fn toward_0(p: f32, sum: s64) {
        let (t, high, low, e): (s64, s32, s32, s32);
        let (fh, fl): (f32, f32);
        add.s64(t, sum, 0x100_0000);
        shr.s64(t, t, 25);
        cvt.s32.s64(high, t);
        cvt.s32.s64(low, sum);
        shl.b32(e, high, 25);
        sub.s32(low, low, e);
        cvt.rn.f32.s32(fh, high);
        cvt.rn.f32.s32(fl, low);
        mul.rn.f32(fl, fl, 9.536_743_164_062_5e-7);
        fma.rz.f32(p, fh, 32.0, fl);
    }

    /// [`step`] of MXFP8 by whole numbers: `mma`s of bytes sum the products of the values' three digits, so the sum of
    /// 32 products is one of 5 levels of 2^6, exact. Blackwell's cores cut a product whose exponents are 20 or more
    /// below the greatest of its sum: one more `mma`, of what [`digits`] says of small exponents, finds each sum that
    /// may have one, a few in a thousand, which [`cut_mxfp8`] then sums again, a column of each `g` at a time.
    fn whole_mxfp8(p: [f32; 4], r: [b32; ROWS[1]], c: [b32; COLS[1]]) {
        let z: s32;
        mov.s32(z, 0);
        let sums: [s32; 20];
        for i in 0..20 {
            mov.s32(sums[i], 0);
        }
        for i in 0..3 {
            for j in 0..3 {
                let at = 4 * (i + j);
                mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32(
                    (sums[at], sums[at + 1], sums[at + 2], sums[at + 3]),
                    (r[4 + 4 * i], r[5 + 4 * i], r[6 + 4 * i], r[7 + 4 * i]),
                    (c[3 + 2 * j], c[4 + 2 * j]),
                    (sums[at], sums[at + 1], sums[at + 2], sums[at + 3]),
                );
            }
        }
        let small: [s32; 4];
        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32(
            (small[0], small[1], small[2], small[3]),
            (r[16], r[17], r[18], r[19]),
            (c[9], c[10]),
            (z, z, z, z),
        );
        for i in 0..4 {
            // The sum as `2^18 high + low`, each of 24 bits, so that an f32 holds it and one addition rounds them,
            // toward 0; then times the two scales.
            let (low, high, t): (s32, s32, s32);
            let (fh, fl, by): (f32, f32, f32);
            mad.lo.s32(low, sums[4 + i], 64, sums[i]);
            mad.lo.s32(low, sums[8 + i], 4096, low);
            mad.lo.s32(high, sums[16 + i], 64, sums[12 + i]);
            shr.s32(t, low, 18);
            add.s32(high, high, t);
            and.b32(low, low, 0x3_ffff);
            cvt.rn.f32.s32(fh, high);
            cvt.rn.f32.s32(fl, low);
            fma.rz.f32(fh, fh, 262144.0, fl);
            mov.b32(by, c[13 + i % 2]);
            mul.rn.f32(fh, fh, by);
            mov.b32(by, r[22 + i / 2]);
            mul.rn.f32(p[i], fh, by);
        }
        // The columns of a sum that may have been cut, of the rows of a `g`, a bit each.
        let (mask, q, lanes): (u32, u32, u32);
        let some: pred;
        mov.u32(q, tid.x);
        mov.u32(mask, 0);
        for j in 0..2 {
            let (any, most): (u32, u32);
            mov.u32(any, 0);
            mov.b32(most, c[11 + j]);
            for h in 0..2 {
                let (t, by): (u32, u32);
                mov.b32(by, r[20 + h]);
                sub.u32(by, by, most);
                mov.b32(t, small[2 * h + j]);
                shr.u32(t, t, by);
                or.b32(any, any, t);
            }
            setp.ne.u32(some, any, 0);
            selp.b32(any, 1 << j as u32, 0, some);
            or.b32(mask, mask, any);
        }
        setp.ne.u32(some, mask, 0);
        vote.sync.ballot.b32(lanes, some, 0xffffffff);
        setp.eq.u32(some, lanes, 0);
        if some {
            bra(summed);
        }
        shl.b32(q, q, 1);
        shl.b32(mask, mask, q);
        for by in [1u32, 2] {
            let t: u32;
            shfl.sync.bfly.b32(t, mask, by, 31, 0xffffffff);
            or.b32(mask, mask, t);
        }
        label(column);
        let (j, from, bit): (u32, u32, u32);
        let (x, two): ([b32; 3], [f32; 2]);
        // A `g` of no such column sums one again as it was.
        bfind.u32(j, mask);
        and.b32(j, j, 7);
        shl.b32(bit, 1, j);
        not.b32(bit, bit);
        and.b32(mask, mask, bit);
        mov.u32(from, tid.x);
        mad.lo.u32(from, j, 4, from);
        for i in 0..3 {
            shfl.sync.idx.b32(x[i], c[i], from, 31, 0xffffffff);
        }
        cut_mxfp8(two, r, x);
        for h in 0..2 {
            let of: u32;
            add.u32(of, q, h as u32);
            setp.eq.u32(some, of, j);
            selp.f32(p[h], two[0], p[h], some);
            selp.f32(p[2 + h], two[1], p[2 + h], some);
        }
        setp.ne.u32(some, mask, 0);
        vote.sync.ballot.b32(lanes, some, 0xffffffff);
        setp.ne.u32(some, lanes, 0);
        if some {
            bra(column);
        }
        label(summed);
    }

    /// The products of a step of MXFP8 of rows `g` and `g + 8`, [`rows`], and a column whose words `q` and `q + 4` and
    /// scale are `c`, by whole numbers, cut as the tensor cores cut them, into `p`, of each lane `(q, g)`. A code is a
    /// whole number below 2^18. The lanes of a row multiply 8 values each: each product is shifted right by how far the
    /// greatest of the 32 products' exponents is past 19, and is below 2^28 then, so that 16 of them, two lanes', are
    /// below 2^31.
    fn cut_mxfp8(p: [f32; 2], r: [b32; ROWS[1]], c: [b32; 3]) {
        let (x, ex, e, w, most): ([u32; 8], [u32; 2], [u32; 4], [u32; 16], [u32; 2]);
        for h in 0..2 {
            let v: [u32; 4];
            whole(v, ex[h], c[h]);
            for k in 0..4 {
                mov.u32(x[4 * h + k], v[k]);
            }
            for i in 0..2 {
                whole(v, e[2 * i + h], r[2 * h + i]);
                add.u32(e[2 * i + h], e[2 * i + h], ex[h]);
                for k in 0..4 {
                    mov.u32(w[8 * i + 4 * h + k], v[k]);
                }
            }
        }
        // The greatest exponent of a row's 32 products: of row `g` in byte 0, and of `g + 8` in byte 2.
        let low: u32;
        greater(e[0], e[1]);
        greater(e[2], e[3]);
        greatest(low, e[0], e[2]);
        for i in 0..2 {
            let (cut, sums, f, fl, by): (u32, [s32; 2], f32, f32, f32);
            prmt.b32(most[i], low, 0, 0x4440 + 2 * i as u32);
            max.u32(most[i], most[i], 19);
            sub.u32(cut, most[i], 19);
            mov.s32(sums[0], 0);
            for h in 0..2 {
                let (signs, below): (b32, s32);
                xor.b32(signs, r[2 * h + i], c[h]);
                for k in 0..4 {
                    let (t, lo, hi, v, s): (u64, u32, u32, u32, u32);
                    mul.wide.u32(t, w[8 * i + 4 * h + k], x[4 * h + k]);
                    mov.b64((lo, hi), t);
                    shf.r.wrap.b32(v, lo, hi, cut);
                    // Of a product below 0, all its bits the other way, and 1 more below.
                    prmt.b32(s, signs, 0, 0x8888 + 0x1111 * k as u32);
                    xor.b32(v, v, s);
                    add.s32(sums[0], sums[0], v);
                }
                and.b32(signs, signs, 0x8080_8080);
                popc.b32(below, signs);
                add.s32(sums[0], sums[0], below);
            }
            shfl.sync.bfly.b32(sums[1], sums[0], 1, 31, 0xffffffff);
            add.s32(sums[0], sums[0], sums[1]);
            shfl.sync.bfly.b32(sums[1], sums[0], 2, 31, 0xffffffff);
            // The two in two parts, each a whole number that an f32 holds, so that one addition rounds them, toward 0.
            let (up, down, a): (s32, s32, s32);
            shr.s32(up, sums[0], 12);
            shr.s32(a, sums[1], 12);
            add.s32(up, up, a);
            and.b32(down, sums[0], 4095);
            and.b32(a, sums[1], 4095);
            add.s32(down, down, a);
            cvt.rn.f32.s32(f, up);
            cvt.rn.f32.s32(fl, down);
            fma.rz.f32(f, f, 4096.0, fl);
            // Times 2^(most - 37) and the two scales, 2^(s - 127) each: by two powers of two, each an f32.
            and.b32(a, c[2], 255);
            shr.u32(up, r[22 + i], 23);
            add.s32(a, a, up);
            add.s32(a, a, most[i]);
            sub.s32(a, a, 291);
            shr.s32(up, a, 1);
            sub.s32(down, a, up);
            for part in 0..2 {
                if part == 1 {
                    mov.s32(up, down);
                }
                add.s32(up, up, 127);
                shl.b32(up, up, 23);
                mov.b32(by, up);
                mul.rn.f32(f, f, by);
            }
            mov.f32(p[i], f);
        }
    }

    /// The products of tokens each alone, as `ik_model::numerics` works them out, bit for bit: of each token, those of
    /// its 8 experts that the cache holds, expert `ids[t][k]` in slot `places[t][k]`, below `slots`, as [`route`]
    /// writes them, times its input quantized, row `t tx + k xstride` of `xc`, `xs` and `xg`, which with `FP8` is not
    /// read; with `UP` its gate and up rows into the SITU of each pair, else its rows, rounded to BF16, into row `k` of
    /// `y` `[8][outs]`, `8 outs` words a token, of two values each. `factors` `[128]` are the layer's experts' factors.
    ///
    /// A block is `[4][8][warps]` and the grid `[tokens][8][blocks]`: block `(t, k, b)` is block `b` of token `t`'s
    /// expert `k`, so that the tokens' blocks of a block of rows run together. A warp has a tile of 16 rows of the
    /// `tiles` of a slot, and an `mma` a step of `steps`, of the token in each column: so lanes `(0, g)` have the sums
    /// of rows `g` and `g + 8`, with `UP` a pair's gate and up. A thread loads 3 steps before it uses any, past L1,
    /// which keeps the input. Of an expert that the cache does not hold, a block ends once its first thread has told
    /// the others so.
    #[instances((0, 0), (0, 1), (1, 0), (1, 1))]
    pub extern "ptx-kernel" fn alone<const UP: usize, const FP8: usize>(
        codes: *const u32,
        scales: *const u32,
        factors: *const f32,
        ids: *const u32,
        places: *const u32,
        xc: *const u32,
        xs: *const u32,
        xg: *const f32,
        y: *mut f32,
        tiles: u32,
        steps: u32,
        slots: u32,
        xstride: u32,
        tx: u32,
        outs: u32,
        beta: f32,
        lb: f32,
    ) {
        let common: shared<[u32; 1]>;
        let (c, g, wz, size, k, b, tile, token, slot, id, lane, s, e, at_tile, xrow, half, base, row): (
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
        let past: pred;
        let at: u64;
        let (f, gx): (f32, f32);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(wz, tid.z);
        mov.u32(size, ntid.z);
        mov.u32(token, ctaid.x);
        mov.u32(k, ctaid.y);
        mov.u32(b, ctaid.z);
        setp.ge.u32(past, k, 8);
        if past {
            ret();
        }
        mad.lo.u32(tile, b, size, wz);
        // The expert's slot, or none, and the factor of its sums.
        mad.lo.u32(e, token, 8, k);
        mad.wide.u32(at, e, 4, places);
        ld.global.nc.u32(slot, [at]);
        mad.wide.u32(at, e, 4, ids);
        ld.global.nc.u32(id, [at]);
        // The block's threads take one way of what its first says of the slot.
        mov.u32(base, common);
        setp.ge.u32(past, c, 1);
        if past {
            bra(told);
        }
        setp.ge.u32(past, g, 1);
        if past {
            bra(told);
        }
        setp.ge.u32(past, wz, 1);
        if past {
            bra(told);
        }
        st.shared.u32([base], slot);
        label(told);
        bar.sync(0);
        ld.shared.u32(slot, [base]);
        setp.ge.u32(past, slot, slots);
        if past {
            ret();
        }
        mov.f32(f, 0.0);
        setp.lt.u32(past, id, 128);
        mad.wide.u32(at, id, 4, factors);
        if past {
            ld.global.nc.f32(f, [at]);
        }
        mad.lo.u32(xrow, token, tx, 0);
        mad.lo.u32(xrow, k, xstride, xrow);
        if FP8 == 0 {
            mad.wide.u32(at, xrow, 4, xg);
            ld.global.nc.f32(gx, [at]);
            mul.rn.f32(f, f, gx);
        }
        // The lane's row of scales, of the tile's `[8][2]`: row `g` for its even `c`, and `g + 8` for its odd.
        and.b32(half, c, 1);
        mad.lo.u32(lane, g, 4, c);
        mad.lo.u32(at_tile, slot, tiles, tile);
        let acc: [f32; 4];
        for i in 0..4 {
            mov.f32(acc[i], 0.0);
        }
        mov.u32(s, 0);
        label(top);
        setp.ge.u32(past, s, steps);
        if past {
            bra(summed);
        }
        let (w, x): ([b32; 12], [b32; 6]);
        let (sa, sb): ([u32; 3], [u32; 3]);
        for u in 0..3 {
            for n in 0..4 {
                mov.b32(w[4 * u + n], 0);
            }
            mov.b32(x[2 * u], 0);
            mov.b32(x[2 * u + 1], 0);
            mov.u32(sa[u], 0);
            mov.u32(sb[u], 0);
        }
        setp.ge.u32(past, tile, tiles);
        if past {
            bra(loaded);
        }
        setp.gt.u32(past, half, 1);
        if past {
            bra(loaded);
        }
        mad.lo.u32(row, g, 2, half);
        // Of MXFP8, the row's byte of the 16 of the tile's step.
        let (word, byte): (u32, u32);
        if FP8 == 1 {
            shr.u32(word, row, 2);
            and.b32(byte, row, 3);
            shl.b32(byte, byte, 3);
            setp.gt.u32(past, word, 3);
            if past {
                bra(loaded);
            }
        }
        for u in 0..3 {
            let (i, xi, r): (u32, u32, u32);
            let has: pred;
            add.u32(e, s, u as u32);
            setp.lt.u32(has, e, steps);
            mad.lo.u32(i, at_tile, steps, e);
            mad.lo.u32(r, i, 32, lane);
            mad.wide.u32(at, r, 16, codes);
            if has {
                ld.global.nc.L1__no_allocate.v4.b32((w[4 * u], w[4 * u + 1], w[4 * u + 2], w[4 * u + 3]), [at]);
            }
            mad.lo.u32(xi, xrow, steps, e);
            mad.lo.u32(r, xi, 4, c);
            mad.wide.u32(at, r, 8, xc);
            if has {
                ld.global.nc.v2.b32((x[2 * u], x[2 * u + 1]), [at]);
            }
            mad.wide.u32(at, xi, 4, xs);
            if has {
                ld.global.nc.u32(sb[u], [at]);
            }
            if FP8 == 0 {
                mad.lo.u32(r, i, 16, row);
                mad.wide.u32(at, r, 4, scales);
                if has {
                    ld.global.nc.u32(sa[u], [at]);
                }
            } else {
                mad.lo.u32(r, i, 4, word);
                mad.wide.u32(at, r, 4, scales);
                if has {
                    ld.global.nc.u32(sa[u], [at]);
                }
                shr.u32(sa[u], sa[u], byte);
            }
        }
        label(loaded);
        for u in 0..3 {
            let (p, a, bb): ([f32; 4], [b32; 4], [b32; 2]);
            for n in 0..4 {
                mov.b32(a[n], w[4 * u + n]);
            }
            mov.b32(bb[0], x[2 * u]);
            mov.b32(bb[1], x[2 * u + 1]);
            let (r, x): ([b32; ROWS[FP8]], [b32; COLS[FP8]]);
            rows::<FP8, true>(r, a, sa[u]);
            cols::<FP8, true>(x, bb, sb[u]);
            step::<FP8, true>(p, r, x);
            for n in 0..4 {
                add.rn.f32(acc[n], acc[n], p[n]);
            }
        }
        add.u32(s, s, 3);
        bra(top);
        label(summed);
        // Each lane has the sums of its rows `g` and `g + 8`, of the token in every column.
        let (gate, up, v, two, out, pair): (f32, f32, f32, [f32; 2], u32, bf16x2);
        mul.rn.f32(gate, acc[0], f);
        mul.rn.f32(up, acc[2], f);
        if UP == 1 {
            let by: [f32; 3];
            situ_by(by, beta, lb);
            situ(v, gate, up, by);
        } else {
            let odd: pred;
            setp.eq.u32(odd, c, 1);
            selp.f32(v, up, gate, odd);
        }
        // Lanes `(c, 2 g)` and `(c, 2 g + 1)` give lane `(c, g)` the two values of a word.
        for j in 0..2 {
            mad.lo.u32(e, g, 2, j as u32);
            and.b32(e, e, 7);
            mad.lo.u32(e, e, 4, c);
            shfl.sync.idx.b32(two[j], v, e, 31, 0xffffffff);
        }
        setp.ge.u32(past, g, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, c, (2 - UP) as u32);
        if past {
            ret();
        }
        if UP == 1 {
            mov.u32(out, tile);
        } else {
            mad.lo.u32(out, tile, 2, c);
        }
        mad.lo.u32(out, out, 4, g);
        setp.ge.u32(past, out, outs);
        if past {
            ret();
        }
        mad.lo.u32(e, token, 8, k);
        mad.lo.u32(out, e, outs, out);
        mad.wide.u32(at, out, 4, y);
        cvt.rn.bf16x2.f32(pair, two[1], two[0]);
        st.global.b32([at], pair);
    }

    /// The end of the experts of a token: of each of its 8 picks in their order, from +0, its weight `wts[k]` times
    /// its output by an FMA: row `k` of `y` `[8][half]` of pairs, as [`alone`] writes them, where its expert's slot,
    /// `places[k]` as [`route`] writes it, is below `slots`, else the nodes' slot `picks[k]` of `cpu`,
    /// `[PARTS][most][len]` of pairs of BF16, node `p`'s output of its rows, `len = half / PARTS`; then the sum's short
    /// convolution with its ring and weights, each `[n][4]`, `n = 2 half`, `(w0 h0 + w1 h1 + w2 h2 + w3 a + a) scale`,
    /// added to `x`. The output joins the ring. A thread a channel. Where the GPU has each of the 8 experts, the kernel
    /// reads none of the host's memory.
    #[instances(1, 2, 4, 8)]
    pub extern "ptx-kernel" fn moe_res<const PARTS: usize>(
        y: *const f32,
        wts: *const f32,
        places: *const u32,
        cpu: *const u16,
        picks: *const u32,
        w: *const f32,
        ring: *mut f32,
        x: *mut f32,
        half: u32,
        slots: u32,
        most: u32,
        len: u32,
        scale: f32,
    ) {
        let (block, size, t, i, e, k, c, q, r, n): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (low, high): (b16, b16);
        shl.b32(n, half, 1);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        // The word of its value in a row, and which of the word's two it is.
        let own: u32;
        let second: pred;
        shr.u32(own, i, 1);
        setp.ge.u32(past, own, half);
        if past {
            ret();
        }
        and.b32(e, i, 1);
        setp.ne.u32(second, e, 0);
        div.u32(q, own, len);
        rem.u32(r, own, len);
        setp.ge.u32(past, q, PARTS as u32);
        if past {
            ret();
        }
        setp.ge.u32(past, r, len);
        if past {
            ret();
        }
        // All that the GPU's memory has of it, before the first use of any, so that it waits for them once: the picks'
        // slots and weights, what the short convolution takes, and then the picks' values, of those that have a slot.
        let (a, v, old, z): (f32, f32, f32, f32);
        let (held, all, absent): (pred, pred, pred);
        let (at, at_ring): (u64, u64);
        let (sl, wt): ([u32; 8], [f32; 8]);
        let words: [b32; 8];
        let (h, wq): ([f32; 3], [f32; 4]);
        for j in 0..2 {
            let p = 4 * j;
            ld.global.nc.v4.u32((sl[p], sl[p + 1], sl[p + 2], sl[p + 3]), [places + 4 * p as i32]);
            ld.global.nc.v4.f32((wt[p], wt[p + 1], wt[p + 2], wt[p + 3]), [wts + 4 * p as i32]);
        }
        mad.wide.u32(at, i, 16, w);
        ld.global.nc.v4.f32((wq[0], wq[1], wq[2], wq[3]), [at]);
        mad.wide.u32(at_ring, i, 16, ring);
        ld.global.v4.f32((h[0], h[1], h[2], z), [at_ring]);
        mad.wide.u32(at, i, 4, x);
        ld.global.f32(old, [at]);
        setp.eq.u32(all, 0, 0);
        for j in 0..8 {
            mov.b32(words[j], 0);
            setp.lt.u32(held, sl[j], slots);
            mad.lo.u32(e, half, j as u32, own);
            mad.wide.u32(at, e, 4, y);
            if held {
                ld.global.nc.b32(words[j], [at]);
            }
            setp.lt.and.u32(all, sl[j], slots, all);
        }
        if all {
            bra(loaded);
        }
        for j in 0..8 {
            setp.lt.u32(held, sl[j], slots);
            if held {
                bra(added);
            }
            mov.u32(k, j as u32);
            mad.wide.u32(at, k, 4, picks);
            ld.global.nc.u32(c, [at]);
            setp.ge.u32(absent, c, most);
            if absent {
                bra(added);
            }
            mad.lo.u32(e, q, most, c);
            mad.lo.u32(e, e, len, r);
            mad.wide.u32(at, e, 4, cpu);
            ld.global.nc.v2.b16((low, high), [at]);
            mov.b32(words[j], (low, high));
            label(added);
        }
        label(loaded);
        mov.f32(a, 0.0);
        for j in 0..8 {
            let two: [f32; 2];
            values(two, words[j]);
            selp.f32(v, two[1], two[0], second);
            fma.rn.f32(a, wt[j], v, a);
        }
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
        st.global.v4.f32([at_ring], (h[1], h[2], a, z));
        add.rn.f32(old, old, v);
        mad.wide.u32(at, i, 4, x);
        st.global.f32([at], old);
    }

    /// The experts' outputs of `tokens` tokens each alone, before their short convolution, as [`moe_res`] sums a
    /// token's: of token `ctaid.y` and channel `i`, of each of its 8 picks in their order, from +0, its weight times
    /// row `k` of its `y` `[tokens][8][half]` of pairs where its expert `ids[k]` has a slot of `table` below `slots`,
    /// else its slot `picks[k]` of the nodes' `cpu`, `[PARTS][most][len]` of pairs; into row `t` of `a`, `[tokens][2
    /// half]`. `ids`, `wts` and `picks` are `[tokens][8]`. A thread a channel, the token along y.
    #[instances(1, 2, 4, 8)]
    pub extern "ptx-kernel" fn moe_rows<const PARTS: usize>(
        y: *const f32,
        wts: *const f32,
        ids: *const u32,
        table: *const u32,
        cpu: *const u16,
        picks: *const u32,
        a: *mut f32,
        half: u32,
        slots: u32,
        tokens: u32,
        most: u32,
        len: u32,
    ) {
        let (block, size, t, i, e, id, slot, k, token): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (c, q, r, n): (u32, u32, u32, u32);
        let (low, high): (b16, b16);
        shl.b32(n, half, 1);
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
        // The word of its value in a row, and which of the word's two it is.
        let (word, own): (b32, u32);
        let second: pred;
        shr.u32(own, i, 1);
        setp.ge.u32(past, own, half);
        if past {
            ret();
        }
        and.b32(e, i, 1);
        setp.ne.u32(second, e, 0);
        div.u32(q, own, len);
        rem.u32(r, own, len);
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
            mad.wide.u32(at, k, 4, wts);
            ld.global.nc.f32(wt, [at]);
            setp.lt.u32(named, id, 128);
            mov.u32(slot, 0xffff_ffff);
            mad.wide.u32(at, id, 4, table);
            if named {
                ld.global.nc.u32(slot, [at]);
            }
            setp.lt.u32(held, slot, slots);
            mov.b32(word, 0);
            mad.lo.u32(e, k, half, own);
            mad.wide.u32(at, e, 4, y);
            if held {
                ld.global.nc.b32(word, [at]);
            }
            if held {
                bra(added);
            }
            mad.wide.u32(at, k, 4, picks);
            ld.global.nc.u32(c, [at]);
            setp.ge.u32(absent, c, most);
            if absent {
                bra(added);
            }
            mad.lo.u32(e, q, most, c);
            mad.lo.u32(e, e, len, r);
            mad.wide.u32(at, e, 4, cpu);
            ld.global.nc.v2.b16((low, high), [at]);
            mov.b32(word, (low, high));
            label(added);
            let two: [f32; 2];
            values(two, word);
            selp.f32(v, two[1], two[0], second);
            fma.rn.f32(a_, wt, v, a_);
        }
        mad.lo.u32(e, token, n, i);
        mad.wide.u32(at, e, 4, a);
        st.global.f32([at], a_);
    }

    /// The experts' outputs of a batch, before their short convolution: of token `ctaid.y` and channels `2 i` and `2 i
    /// + 1`, of each of its 8 picks in their order, from +0, its weight `wts[t][k]` times row `pos[t][k]` of `y`
    /// `[rows][half]` of pairs, as [`batch`] writes them, where the GPU worked it out, its row below `rows`, else its
    /// slot `picks[t][k]` of the nodes' `cpu`, `[PARTS][most][len]` of pairs of BF16, `len = half / PARTS`; into row
    /// `t` of `a`. `wts`, `pos` and `picks` are `[tokens][8]`, `a` `[tokens][2 half]`. A thread a word of a row, `i`,
    /// the token along y.
    #[instances(1, 2, 4, 8)]
    pub extern "ptx-kernel" fn moe_sum<const PARTS: usize>(
        y: *const f32,
        wts: *const f32,
        pos: *const u32,
        cpu: *const u16,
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
        let (s0, s1, wt): (f32, f32, f32);
        let (word, two): (b32, [f32; 2]);
        let (low, high): (b16, b16);
        mov.f32(s0, 0.0);
        mov.f32(s1, 0.0);
        mul.lo.u32(total, rows, half);
        for j in 0..8 {
            mad.lo.u32(k, t, 8, j as u32);
            mad.wide.u32(at, k, 4, wts);
            ld.global.nc.f32(wt, [at]);
            mad.wide.u32(at, k, 4, pos);
            ld.global.nc.u32(row, [at]);
            mov.b32(word, 0);
            setp.ge.u32(past, row, rows);
            if past {
                bra(nodes);
            }
            mad.lo.u32(e, row, half, i);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 4, y);
            if inside {
                ld.global.nc.b32(word, [at]);
            }
            bra(added);
            label(nodes);
            mad.lo.u32(k, t, 8, j as u32);
            mad.wide.u32(at, k, 4, picks);
            ld.global.nc.u32(c, [at]);
            setp.ge.u32(absent, c, most);
            if absent {
                bra(added);
            }
            mad.lo.u32(e, q, most, c);
            mad.lo.u32(e, e, len, r);
            mad.wide.u32(at, e, 4, cpu);
            ld.global.nc.v2.b16((low, high), [at]);
            mov.b32(word, (low, high));
            label(added);
            values(two, word);
            fma.rn.f32(s0, wt, two[0], s0);
            fma.rn.f32(s1, wt, two[1], s1);
        }
        shl.b32(c2, i, 1);
        mad.lo.u32(e, t, n, c2);
        mad.wide.u32(at, e, 4, a);
        st.global.v2.f32([at], (s0, s1));
    }

    /// The sums of a block of [`batch`]'s, `acc`, traded into `out` as kernite-dense's `gemm` trades its: with `UP`,
    /// first the SITU of each gate and up, rows g and g + 8 of tile `2 j + h`, into `acc[8 n + 4 j + 2 h + p]`, of pair
    /// 2c + p of tile n; then each lane takes 4 values of pair g of each tile, `out[4 v + i]`, of lane `g / 2 + 4 ((4c
    /// + i) % 8)`.
    fn trade<const UP: usize>(acc: [f32; 64], out: [f32; 64], beta: f32, lb: f32) {
        let (c, g, src, odd, e): (u32, u32, u32, u32, u32);
        let (upper, odd_p): (pred, pred);
        let parts: [f32; 4];
        let (lo, hi): (f32, f32);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        let tiles = 16 - 8 * UP;
        if UP == 1 {
            let by: [f32; 3];
            situ_by(by, beta, lb);
            for n in 0..4 {
                for j in 0..2 {
                    for h in 0..2 {
                        for p in 0..2 {
                            let k = 16 * n + 8 * j + 4 * h + p;
                            let act: f32;
                            situ(act, acc[k], acc[k + 2], by);
                            mov.f32(acc[8 * n + 4 * j + 2 * h + p], act);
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

    /// The two BF16 values of a word of the experts' rows, the first in its low half, as f32: a word of 0 is two 0s.
    fn values(v: [f32; 2], word: b32) {
        let (low, high): (bf16, bf16);
        mov.b32((low, high), word);
        cvt.f32.bf16(v[0], low);
        cvt.f32.bf16(v[1], high);
    }

    /// The products of a batch's pairs of a token and an expert that a bank holds, as `ik_model::numerics` works them
    /// out, bit for bit, so that a token's are those of it alone, [`alone`]: with `UP` each pair's gate and up rows
    /// times its token's row of `xc`, `xs` and `xg`, into the SITU of each, else its expert's rows times its own row of
    /// them; rounded to BF16 into the pair's row of `y`, `quads` runs of 4 values, two a word.
    ///
    /// A block is 4 warps, `[4][8][4]`, of an item of 32 pairs of one expert: item `ctaid.y` has slot `items[2
    /// ctaid.y]` and expert `items[2 ctaid.y + 1]`, and the pairs of rows `8 (ctaid.y + n nctaid.y) + i` of `y`, `n <
    /// 4` and `i < 8`, the rows of `xc` without `UP`, whose tokens `toks` has with it; a slot not below `slots` and a
    /// token not below `tokens` sum 0. Of the `tiles` of 16 rows of a slot, warp `X = ctaid.x 4 + tid.z` of the `NX` of
    /// the grid has 4, `X + m NX`, or with `UP`, whose tiles have 8 pairs each, `2 (X + j NX) + h`. The lanes then
    /// trade the sums, [`trade`], until each has 4 of a pair's, which it writes.
    ///
    /// The block copies each step's codes, scales and `x` to shared memory, `cp.async`, a step before it multiplies
    /// them: as the bank lays out a tile's step, a warp's copy of its codes is 4 whole lines of memory. Two stages, 21
    /// KB, leave room for four blocks an SM, as its 128 registers do. On an RTX 5070 Ti, of 576 items, a full visit's,
    /// it takes 758 µs with `UP` and 464 without, of MXFP8 1389 and 744.
    #[instances((0, 0), (0, 1), (1, 0), (1, 1))]
    #[maxnreg(REGISTERS[FP8])]
    pub extern "ptx-kernel" fn batch<const UP: usize, const FP8: usize>(
        codes: *const u32,
        scales: *const u32,
        factors: *const f32,
        items: *const u32,
        toks: *const u32,
        xc: *const u32,
        xs: *const u32,
        xg: *const f32,
        y: *mut f32,
        tiles: u32,
        steps: u32,
        slots: u32,
        quads: u32,
        tokens: u32,
        beta: f32,
        lb: f32,
    ) {
        let (c, g, w, e, r, lane, nbx, nby, slot, expert, s, sc, base, xn, nx): (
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
        let (tile, tn, pairs, xrows, pr, xr, xq, total, sq, banked, txs): (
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
        let (past, inside, odd): (pred, pred, pred);
        let at: u64;
        let f: f32;
        let zr: b32;
        mov.b32(zr, 0);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(w, tid.z);
        mov.u32(nbx, nctaid.x);
        mov.u32(nby, nctaid.y);
        and.b32(e, c, 1);
        setp.ne.u32(odd, e, 0);
        // The item's slot and expert, and the expert's factor.
        shl.b32(total, nby, 1);
        mov.u32(e, ctaid.y);
        shl.b32(e, e, 1);
        add.u32(r, e, 1);
        setp.ge.u32(past, r, total);
        if past {
            ret();
        }
        mad.wide.u32(at, e, 4, items);
        ld.global.nc.u32(slot, [at]);
        ld.global.nc.u32(expert, [at + 4]);
        mov.f32(f, 0.0);
        setp.lt.u32(inside, expert, 128);
        mad.wide.u32(at, expert, 4, factors);
        if inside {
            ld.global.nc.f32(f, [at]);
        }
        // The steps of all the slots' tiles, and of all the rows of `x`.
        mul.lo.u32(banked, slots, tiles);
        mul.lo.u32(banked, banked, steps);
        shl.b32(pairs, nby, 5);
        if UP == 1 {
            mov.u32(xrows, tokens);
        } else {
            mov.u32(xrows, pairs);
        }
        mul.lo.u32(txs, xrows, steps);
        // Warp `w`'s tiles of the matrix, `xn` and, of the block's others, `nx` on: 4, or with `UP` 2 and the one after
        // each.
        mad.lo.u32(lane, g, 4, c);
        mov.u32(e, ntid.z);
        mov.u32(xn, ctaid.x);
        mad.lo.u32(xn, xn, e, w);
        mul.lo.u32(nx, nbx, e);
        min.u32(sq, slot, slots);
        // The tile of the thread's pair, and its row of `x`.
        mov.u32(tn, ctaid.y);
        mad.lo.u32(tn, nby, w, tn);
        mad.lo.u32(pr, tn, 8, g);
        let wc0: shared<[u32; 2048], 16>;
        let wc1: shared<[u32; 2048], 16>;
        let ws0: shared<[u32; 256], 16>;
        let ws1: shared<[u32; 256], 16>;
        let xc0: shared<[u32; 256], 16>;
        let xc1: shared<[u32; 256], 16>;
        let xs0: shared<[u32; 32], 16>;
        let xs1: shared<[u32; 32], 16>;
        let (woff, soff, sread, xoff, xread, xsoff, xsread): (u32, u32, u32, u32, u32, u32, u32);
        mul.lo.u32(woff, lane, 16);
        mad.lo.u32(woff, w, 512, woff);
        if FP8 == 0 {
            mul.lo.u32(soff, lane, 8);
        } else {
            mul.lo.u32(soff, g, 16);
        }
        mad.lo.u32(soff, w, 256, soff);
        mul.lo.u32(sread, g, 8);
        mad.lo.u32(sread, w, 256, sread);
        mul.lo.u32(xoff, lane, 8);
        mad.lo.u32(xoff, w, 256, xoff);
        mul.lo.u32(xread, lane, 8);
        mul.lo.u32(xsoff, g, 4);
        mad.lo.u32(xsoff, w, 32, xsoff);
        mul.lo.u32(xsread, g, 4);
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
        for k in 0..2 {
            if k == 0 {
                mov.u32(base, wc0);
            } else {
                mov.u32(base, wc1);
            }
            add.u32(base, base, woff);
            for m in 0..4 {
                st.shared.v4.b32([base + (2048 * m) as u32], (zr, zr, zr, zr));
            }
            if k == 0 {
                mov.u32(base, xc0);
            } else {
                mov.u32(base, xc1);
            }
            add.u32(base, base, xoff);
            st.shared.v2.b32([base], (zr, zr));
            if FP8 == 0 {
                if k == 0 {
                    mov.u32(base, ws0);
                } else {
                    mov.u32(base, ws1);
                }
                add.u32(base, base, soff);
                st.shared.v2.b32([base], (zr, zr));
            }
        }
        setp.ge.u32(past, c, 1);
        if past {
            bra(zeroed);
        }
        for k in 0..2 {
            if k == 0 {
                mov.u32(base, xs0);
            } else {
                mov.u32(base, xs1);
            }
            add.u32(base, base, xsoff);
            st.shared.b32([base], zr);
            if FP8 == 1 {
                if k == 0 {
                    mov.u32(base, ws0);
                } else {
                    mov.u32(base, ws1);
                }
                add.u32(base, base, soff);
                st.shared.v4.b32([base], (zr, zr, zr, zr));
            }
        }
        label(zeroed);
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
        } else {
            mov.u32(xq, pr);
        }
        let acc: [f32; 64];
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        let steps1: u32;
        add.u32(steps1, steps, 1);
        mov.u32(s, 0);
        label(top);
        setp.ge.u32(past, s, steps1);
        if past {
            bra(done);
        }
        for k in 0..2 {
            let kk = 1 - k;
            cp.r#async.wait_group(0);
            bar.sync(0);
            add.u32(sc, s, k as u32);
            setp.ge.u32(past, sc, steps);
            if past {
                bra(copied);
            }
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
            setp.gt.u32(past, xq, xrows);
            if past {
                bra(copied);
            }
            if k == 0 {
                mov.u32(base, wc0);
            } else {
                mov.u32(base, wc1);
            }
            add.u32(base, base, woff);
            for m in 0..4 {
                if UP == 1 {
                    mad.lo.u32(tile, nx, (m / 2) as u32, xn);
                    mad.lo.u32(tile, tile, 2, (m % 2) as u32);
                } else {
                    mad.lo.u32(tile, nx, m as u32, xn);
                }
                mad.lo.u32(e, sq, tiles, tile);
                mad.lo.u32(e, e, steps, sc);
                setp.lt.u32(inside, e, banked);
                mad.lo.u32(e, e, 32, lane);
                mad.wide.u32(at, e, 16, codes);
                if inside {
                    cp.r#async.ca.shared.global([base + (2048 * m) as u32], [at], 16);
                }
            }
            if k == 0 {
                mov.u32(base, xc0);
            } else {
                mov.u32(base, xc1);
            }
            add.u32(base, base, xoff);
            mad.lo.u32(e, xq, steps, sc);
            setp.lt.u32(inside, e, txs);
            mad.lo.u32(r, e, 4, c);
            mad.wide.u32(at, r, 8, xc);
            if inside {
                cp.r#async.ca.shared.global([base], [at], 8);
            }
            mad.wide.u32(at, e, 4, xs);
            setp.ge.u32(past, c, 1);
            if past {
                bra(paired);
            }
            if k == 0 {
                mov.u32(base, xs0);
            } else {
                mov.u32(base, xs1);
            }
            add.u32(base, base, xsoff);
            if inside {
                cp.r#async.ca.shared.global([base], [at], 4);
            }
            label(paired);
            // The scales: of NVFP4 two of a row's 4 lanes, or with `FP8` the 16 of a tile by one.
            let (m, j, h, o): (u32, u32, u32, u32);
            if FP8 == 0 {
                shr.u32(m, g, 1);
                and.b32(o, g, 1);
                setp.gt.u32(past, o, 1);
                if past {
                    bra(copied);
                }
            } else {
                mov.u32(m, g);
                setp.ge.u32(past, c, 1);
                if past {
                    bra(copied);
                }
            }
            if UP == 1 {
                shr.u32(j, m, 1);
                and.b32(h, m, 1);
                setp.gt.u32(past, j, 1);
                if past {
                    bra(copied);
                }
                setp.gt.u32(past, h, 1);
                if past {
                    bra(copied);
                }
                mad.lo.u32(tile, nx, j, xn);
                mad.lo.u32(tile, tile, 2, h);
            } else {
                setp.gt.u32(past, m, 3);
                if past {
                    bra(copied);
                }
                mad.lo.u32(tile, nx, m, xn);
            }
            mad.lo.u32(e, sq, tiles, tile);
            mad.lo.u32(e, e, steps, sc);
            setp.lt.u32(inside, e, banked);
            if k == 0 {
                mov.u32(base, ws0);
            } else {
                mov.u32(base, ws1);
            }
            add.u32(base, base, soff);
            if FP8 == 0 {
                mad.lo.u32(e, e, 2, o);
                mad.lo.u32(e, e, 4, c);
                mad.wide.u32(at, e, 8, scales);
                if inside {
                    cp.r#async.ca.shared.global([base], [at], 8);
                }
            } else {
                mad.wide.u32(at, e, 16, scales);
                if inside {
                    cp.r#async.ca.shared.global([base], [at], 16);
                }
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
            let xb: [b32; 8];
            let sb: [u32; 4];
            if kk == 0 {
                mov.u32(base, xc0);
            } else {
                mov.u32(base, xc1);
            }
            add.u32(base, base, xread);
            for n in 0..4 {
                ld.shared.v2.b32((xb[2 * n], xb[2 * n + 1]), [base + (256 * n) as u32]);
            }
            if kk == 0 {
                mov.u32(base, xs0);
            } else {
                mov.u32(base, xs1);
            }
            add.u32(base, base, xsread);
            let xc: [b32; 4 * COLS[FP8]];
            for n in 0..4 {
                let (x, b): ([b32; COLS[FP8]], [b32; 2]);
                ld.shared.u32(sb[n], [base + (32 * n) as u32]);
                mov.b32(b[0], xb[2 * n]);
                mov.b32(b[1], xb[2 * n + 1]);
                cols::<FP8, false>(x, b, sb[n]);
                for i in 0..COLS[FP8] {
                    mov.b32(xc[COLS[FP8] * n + i], x[i]);
                }
            }
            for m in 0..4 {
                let wa: [b32; 4];
                let (s0, s1, sa): (u32, u32, u32);
                if kk == 0 {
                    mov.u32(base, wc0);
                } else {
                    mov.u32(base, wc1);
                }
                add.u32(base, base, woff);
                ld.shared.v4.b32((wa[0], wa[1], wa[2], wa[3]), [base + (2048 * m) as u32]);
                if kk == 0 {
                    mov.u32(base, ws0);
                } else {
                    mov.u32(base, ws1);
                }
                if FP8 == 0 {
                    add.u32(base, base, sread);
                    ld.shared.v2.u32((s0, s1), [base + (64 * m) as u32]);
                    selp.b32(sa, s1, s0, odd);
                } else {
                    let (v4, sh): ([u32; 4], u32);
                    let (hi, mid): (pred, pred);
                    // Row `2 g + c % 2` of the 16 bytes.
                    mad.lo.u32(base, w, 256, base);
                    ld.shared.v4.u32((v4[0], v4[1], v4[2], v4[3]), [base + (16 * m) as u32]);
                    setp.ge.u32(hi, g, 4);
                    and.b32(sh, g, 2);
                    setp.ne.u32(mid, sh, 0);
                    selp.b32(s0, v4[2], v4[0], hi);
                    selp.b32(s1, v4[3], v4[1], hi);
                    selp.b32(sa, s1, s0, mid);
                    mov.u32(sh, 0);
                    bfi.b32(sh, c, sh, 3, 1);
                    bfi.b32(sh, g, sh, 4, 1);
                    shr.u32(sa, sa, sh);
                }
                let r: [b32; ROWS[FP8]];
                rows::<FP8, false>(r, wa, sa);
                for n in 0..4 {
                    let p: [f32; 4];
                    let x: [b32; COLS[FP8]];
                    for i in 0..COLS[FP8] {
                        mov.b32(x[i], xc[COLS[FP8] * n + i]);
                    }
                    step::<FP8, false>(p, r, x);
                    for i in 0..4 {
                        add.rn.f32(acc[16 * n + 4 * m + i], acc[16 * n + 4 * m + i], p[i]);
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
        // Each sum times the factor, and of NVFP4 its pair's global scale: of tile n, pairs 2c and 2c + 1.
        let gp: [f32; 8];
        for n in 0..4 {
            for q in 0..2 {
                if FP8 == 1 {
                    mov.f32(gp[2 * n + q], f);
                } else {
                    mov.f32(gp[2 * n + q], 0.0);
                    mov.u32(tile, ctaid.y);
                    mad.lo.u32(tile, nby, n as u32, tile);
                    shl.b32(pr, tile, 3);
                    mad.lo.u32(pr, c, 2, pr);
                    add.u32(pr, pr, q as u32);
                    setp.ge.u32(past, pr, pairs);
                    if past {
                        bra(gained);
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
                    label(gained);
                    mul.rn.f32(gp[2 * n + q], f, gp[2 * n + q]);
                }
            }
            for m in 0..4 {
                for i in 0..4 {
                    mul.rn.f32(acc[16 * n + 4 * m + i], acc[16 * n + 4 * m + i], gp[2 * n + i % 2]);
                }
            }
        }
        let out: [f32; 64];
        trade::<UP>(acc, out, beta, lb);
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
        mad.lo.u32(e, t, quads, col);
        mad.wide.u32(at, e, 8, y);
        let (lo, hi): (bf16x2, bf16x2);
        cvt.rn.bf16x2.f32(lo, out[1], out[0]);
        cvt.rn.bf16x2.f32(hi, out[3], out[2]);
        st.global.v2.b32([at], (lo, hi));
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

    /// The bytes `b` as a word `w`, the first in the low bits.
    fn word_of(w: u32, b: [u8; 4]) {
        let (q, lo): ([u32; 4], u32);
        for v in 0..4 {
            cvt.u32.u8(q[v], b[v]);
        }
        prmt.b32(lo, q[0], q[1], 0x1140);
        prmt.b32(w, q[2], q[3], 0x1140);
        prmt.b32(w, lo, w, 0x5410);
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

    /// An expert's rows of a node, in ik-cpu's layout, as the bank has them, [`super::tile`]: of `laid`, `each` bytes
    /// an expert, of `experts`, step `ctaid.x` of `steps` of the node's tile `ctaid.y` of `tiles`, of expert `ctaid.z`,
    /// into slot `ctaid.z` of `slot` steps, of which the node's first is `base`. The layout has blocks of 8 rows, a
    /// tile's rows 0 to 7 and then 8 to 15, of gate and up 8 pairs' gates and then their ups. Of NVFP4, a block's step
    /// is 4 runs of 72 bytes, each of 16 values: the words at `4 r` and `32 + 4 r` are row `r`'s values 0 to 7 and 8 to
    /// 15, byte `v` of the first value `v` in its low nibble and `v + 4` in its high one, and the byte at `64 + r` its
    /// scale, whose exponent is over its whole mantissa. Of MXFP8, with `FP8`, it is 264 bytes: value `4 j + u` of row
    /// `r` is byte `32 j + 8 u + r`, and its scale `256 + r`. Thread `(q, g)` has words `q` and `q + 4` of rows `g` and
    /// `g + 8`.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn unlay<const FP8: usize>(
        laid: *const u8,
        codes: *mut u32,
        scales: *mut u32,
        steps: u32,
        tiles: u32,
        slot: u32,
        base: u32,
        each: u32,
        experts: u32,
    ) {
        let (q, g, s, t, z, e, f, part, half): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(q, tid.x);
        mov.u32(g, tid.y);
        mov.u32(s, ctaid.x);
        mov.u32(t, ctaid.y);
        mov.u32(z, ctaid.z);
        setp.ge.u32(past, z, experts);
        if past {
            ret();
        }
        setp.ge.u32(past, s, steps);
        if past {
            ret();
        }
        setp.ge.u32(past, t, tiles);
        if past {
            ret();
        }
        setp.ge.u32(past, q, 4);
        if past {
            ret();
        }
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        mad.lo.u32(f, t, steps, s);
        add.u32(f, f, base);
        setp.ge.u32(past, f, slot);
        if past {
            ret();
        }
        mad.lo.u32(f, z, slot, f);
        shr.u32(part, q, 1);
        and.b32(half, q, 1);
        setp.gt.u32(past, part, 1);
        if past {
            ret();
        }
        setp.gt.u32(past, half, 1);
        if past {
            ret();
        }
        // The step of the tile's rows `g` and `g + 8`, of two blocks of 8 rows of the layout: words `q` and `q + 4`.
        let size = 288 - 24 * FP8;
        let w: [u32; 4];
        for h in 0..2 {
            mad.lo.u32(e, t, 2, h as u32);
            mad.lo.u32(e, e, steps, s);
            mul.lo.u32(e, e, size as u32);
            mad.lo.u32(e, z, each, e);
            if FP8 == 0 {
                mad.lo.u32(e, part, 72, e);
                mad.lo.u32(e, half, 32, e);
                mad.lo.u32(e, g, 4, e);
                mad.wide.u32(at, e, 1, laid);
                for i in 0..2 {
                    let (b, x): ([u8; 4], u32);
                    for v in 0..4 {
                        ld.global.nc.u8(b[v], [at + (144 * i + v) as i32]);
                    }
                    word_of(x, b);
                    checkpoint_nibbles(w[2 * i + h], x);
                }
            } else {
                mad.lo.u32(e, q, 32, e);
                add.u32(e, e, g);
                mad.wide.u32(at, e, 1, laid);
                for i in 0..2 {
                    let b: [u8; 4];
                    for u in 0..4 {
                        ld.global.nc.u8(b[u], [at + (128 * i + 8 * u) as i32]);
                    }
                    word_of(w[2 * i + h], b);
                }
            }
        }
        mad.lo.u32(e, f, 8, g);
        mad.lo.u32(e, e, 4, q);
        mad.wide.u32(at, e, 16, codes);
        st.global.v4.u32([at], (w[0], w[1], w[2], w[3]));
        // The scales: of NVFP4 the 4 of the step of row `g + 8 q`, or with `FP8` those of rows `2 g`, `2 g + 1` and 8 on.
        let (b, c): ([u8; 4], u32);
        if FP8 == 0 {
            setp.ge.u32(past, q, 2);
            if past {
                ret();
            }
            mad.lo.u32(e, t, 2, q);
            mad.lo.u32(e, e, steps, s);
            mul.lo.u32(e, e, 288);
            mad.lo.u32(e, z, each, e);
            add.u32(e, e, g);
            mad.wide.u32(at, e, 1, laid);
            for i in 0..4 {
                ld.global.nc.u8(b[i], [at + (72 * i + 64) as i32]);
            }
            word_of(c, b);
            // Each byte, its whole mantissa and its exponent `e << 4`, as its code: `8 e` and the last 3 bits of the first.
            let (m, x): (u32, u32);
            and.b32(m, c, 0x0707_0707);
            shr.u32(x, c, 1);
            and.b32(x, x, 0x7878_7878);
            add.u32(c, m, x);
            mad.lo.u32(e, f, 8, g);
            mad.lo.u32(e, e, 2, q);
        } else {
            setp.ge.u32(past, q, 1);
            if past {
                ret();
            }
            setp.ge.u32(past, g, 4);
            if past {
                ret();
            }
            for h in 0..2 {
                mad.lo.u32(e, t, 2, h as u32);
                mad.lo.u32(e, e, steps, s);
                mul.lo.u32(e, e, 264);
                mad.lo.u32(e, z, each, e);
                mad.lo.u32(e, g, 2, e);
                mad.wide.u32(at, e, 1, laid);
                ld.global.nc.u8(b[h], [at + 256]);
                ld.global.nc.u8(b[2 + h], [at + 257]);
            }
            word_of(c, b);
            mad.lo.u32(e, f, 4, g);
        }
        mad.wide.u32(at, e, 4, scales);
        st.global.u32([at], c);
    }
}

/// Lays out a matrix of `rows` rows, its `codes` and `scales` as the checkpoint has them, as the bank holds it: tiles of
/// 16 rows, with `up` 8 pairs' gates and then their ups, which the checkpoint has in turn; of a tile, steps of 32 bytes
/// of codes a row, `[8][4][4]` words, of `(g, q)` words `q` of rows `g` and `g + 8` and then their words `q + 4`; and
/// `[8][2]` scales a row's of the step, of `(g, h)` row `g + 8 h`'s. A scale of NVFP4, 4 a step, loses its sign. Fails
/// where the rows are no whole tiles or steps.
pub fn tile(up: bool, rows: usize, codes: &mut [u8], scales: &mut [u8]) -> Result<(), &'static str> {
    let row = codes.len().checked_div(rows).unwrap_or(0);
    let steps = row / 32;
    let each = scales.len().checked_div(rows * steps).unwrap_or(0);
    if !rows.is_multiple_of(16)
        || codes.len() != rows * steps * 32
        || ![1, 4].contains(&each)
        || scales.len() != rows * steps * each
    {
        return Err("experts' rows of no whole tiles of 16, or of no whole steps of 32 bytes");
    }
    let from = (codes.to_vec(), scales.to_vec());
    for r in 0..rows {
        // A row's place in its tile, `g + 8 h`.
        let (t, i) = (r / 16, r % 16);
        let (g, h) = if up { (i / 2, i % 2) } else { (i % 8, i / 8) };
        for s in 0..steps {
            let (here, step) = (r * steps + s, (t * steps + s) * 8 + g);
            for (w, word) in from.0[here * 32..][..32].as_chunks::<4>().0.iter().enumerate() {
                let at = ((step * 4 + w % 4) * 4 + w / 4 * 2 + h) * 4;
                codes[at..at + 4].copy_from_slice(word);
            }
            let to = &mut scales[(step * 2 + h) * each..][..each];
            to.copy_from_slice(&from.1[here * each..][..each]);
            if each == 4 {
                to.iter_mut().for_each(|s| *s &= 0x7f);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use ik_cpu::{Experts, Format, Source};
    use ik_model::numerics::{self, Mxfp8, Nvfp4};
    use kernite_cuda::{Buffer, Cuda, Grid};
    const ITEM: usize = 32;
    const BLOCK: [usize; 3] = [4, 8, 4];

    use super::kernels::Kernels;

    /// `lay` and then `seat` of pairs of 5000 tokens and of some of 128 experts, of 3 sections of items: the items and
    /// the seats are the host's; each pair of an expert with a seat has a row of its own, of the first of the expert's
    /// as many as it has pairs, whose token is the pair's; the rows of no pair have none, and the pairs of the others
    /// no row. It runs where a GPU is.
    #[test]
    fn seat_gives_each_pair_a_row_of_its_experts_items() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut next = numbers(3);
        let ids: Vec<u32> = (0..8 * 5000).map(|_| ((next() >> 7) % 128 * (next() >> 9 & 1)) as u32).collect();
        let count = |e: usize| ids.iter().filter(|&&id| id as usize == e).count();
        // Every third expert has no seat; the others' items are of the section of their number.
        let (mut seats, mut items, mut first) = (vec![u32::MAX; 256], vec![], 0);
        for section in 0..3 {
            let of: Vec<(usize, usize)> =
                (0..128).filter(|e| e % 3 != 1 && e / 43 == section).map(|e| (e, count(e).div_ceil(32))).collect();
            let all: usize = of.iter().map(|x| x.1).sum();
            let mut y = 0;
            for &(e, mine) in of.iter().filter(|x| x.1 > 0) {
                (seats[2 * e], seats[2 * e + 1]) = ((32 * first + 8 * y) as u32, 8 * all as u32);
                items.extend((0..mine).flat_map(|_| [7 * e as u32, e as u32]));
                y += mine;
            }
            first += all;
        }
        let (n, room) = (items.len(), 16 * items.len());
        let host = |words: &[u32]| {
            let mut to = cuda.pinned::<u32>(words.len()).unwrap();
            to.host_mut().unwrap().copy_from_slice(words);
            to
        };
        let some = |len: usize| cuda.upload(&vec![5u32; len]).unwrap();
        let (mut i, mut s, mut taken, mut toks, mut rows) =
            (some(n), some(256), some(128), some(room), some(ids.len()));
        let g = Grid::of([(n + 384 + room).div_ceil(256), 1, 1], [256, 1, 1]);
        k.lay(g, &host(&items), &mut i, n, &host(&seats), &mut s, 256, &mut taken, 128, &mut toks, room).unwrap();
        let g = Grid::of([ids.len().div_ceil(256), 1, 1], [256, 1, 1]);
        k.seat(g, &cuda.upload(&ids).unwrap(), &s, &mut taken, &mut toks, &mut rows, ids.len(), room).unwrap();
        assert_eq!((i.read().unwrap(), s.read().unwrap()), (items, seats.clone()));
        let (toks, rows) = (toks.read().unwrap(), rows.read().unwrap());
        let mut want = vec![u32::MAX; room];
        for (p, (&id, &row)) in ids.iter().zip(&rows).enumerate() {
            let e = id as usize;
            if seats[2 * e] == u32::MAX {
                assert_eq!(row, u32::MAX, "pair {p}");
                continue;
            }
            // Row `f + 8 (r / 32) + (r / 8 % 4) apart + r % 8`: the pair is r of the expert's.
            let r = (0..count(e) as u32)
                .find(|r| seats[2 * e] + 8 * (r / 32) + (r / 8 % 4) * seats[2 * e + 1] + r % 8 == row);
            assert!(r.is_some(), "pair {p} of expert {e} at row {row}");
            assert_eq!(std::mem::replace(&mut want[row as usize], p as u32 / 8), u32::MAX, "row {row} of two pairs");
        }
        assert_eq!(toks, want);
    }

    /// The words of `bytes`.
    fn words(bytes: &[u8]) -> Vec<u32> {
        bytes.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect()
    }

    /// NVFP4 codes a byte each, two a byte, the first in the low bits.
    fn packed(codes: &[u8]) -> Vec<u8> {
        codes.as_chunks::<2>().0.iter().map(|&[lo, hi]| lo | hi << 4).collect()
    }

    /// The codes of an NVFP4 matrix as the checkpoint has them, two a byte, a code a byte.
    fn unpacked(codes: &[u8]) -> Vec<u8> {
        codes.iter().flat_map(|&b| [b & 15, b >> 4]).collect()
    }

    /// The values of a step of `format`.
    fn step(format: Format) -> usize {
        match format {
            Format::Nvfp4 => 64,
            Format::Mxfp8 => 32,
        }
    }

    /// A row as `ik_model::numerics` quantizes it.
    enum Quantized {
        Nvfp4(Nvfp4),
        Mxfp8(Mxfp8),
    }

    /// A row quantized as the kernels take it: its codes, of each step's 8 words `q` and `q + 4` together, a word of
    /// scales a step, and its global scale, of MXFP8 a NaN, which no kernel reads.
    struct Row {
        codes: Vec<u32>,
        scales: Vec<u32>,
        g: f32,
        of: Quantized,
    }

    impl Row {
        fn of(format: Format, x: &[f32]) -> Row {
            let laid = |codes: &[u8]| -> Vec<u32> {
                words(codes).as_chunks::<8>().0.iter().flat_map(|s| [0, 4, 1, 5, 2, 6, 3, 7].map(|w| s[w])).collect()
            };
            match format {
                Format::Nvfp4 => {
                    let q = numerics::nvfp4(x);
                    Row { codes: laid(&packed(&q.codes)), scales: words(&q.scales), g: q.g, of: Quantized::Nvfp4(q) }
                }
                Format::Mxfp8 => {
                    let q = numerics::mxfp8(x);
                    let scales = q.scales.iter().map(|&s| u32::from(s)).collect();
                    Row { codes: laid(&q.codes), scales, g: f32::NAN, of: Quantized::Mxfp8(q) }
                }
            }
        }
    }

    /// The rows of `k` values of `x` quantized, on the GPU: their codes, scales and global scales.
    fn laid(cuda: &Cuda, rows: &[Row]) -> (Buffer<u32>, Buffer<u32>, Buffer<f32>) {
        let of = |f: fn(&Row) -> &[u32]| cuda.upload(&rows.iter().flat_map(f).copied().collect::<Vec<_>>()).unwrap();
        let gs: Vec<f32> = rows.iter().map(|r| r.g).collect();
        (of(|r| &r.codes), of(|r| &r.scales), cuda.upload(&gs).unwrap())
    }

    /// The matrices of a format of `rows` rows of `k` values in the slots of a bank, as the checkpoint has them.
    struct Matrices {
        format: Format,
        up: bool,
        k: usize,
        rows: usize,
        slots: Vec<(Vec<u8>, Vec<u8>)>,
    }

    impl Matrices {
        /// Random codes, each a number, and scales of many octaves: of NVFP4 all that [`numerics::weighs`] takes, some of them 0, and
        /// of MXFP8 some far from 1.
        fn new(format: Format, up: bool, rows: usize, k: usize, slots: usize, next: &mut impl FnMut() -> u64) -> Self {
            let [qw, sw] = format.row(k);
            let mut slot = || {
                // E4M3's NaNs, 0x7F and 0xFF, which no checkpoint has, are the numbers before them.
                let number = |c: u8| if format == Format::Mxfp8 && c & 0x7F == 0x7F { c ^ 1 } else { c };
                let codes = (0..rows * qw).map(|_| number((next() >> 9) as u8)).collect();
                let scale = |r: usize| match format {
                    Format::Nvfp4 if r.is_multiple_of(23) => 0,
                    Format::Nvfp4 => 0x10 + (r >> 8) as u8 % 0x60,
                    Format::Mxfp8 if r.is_multiple_of(13) => [20u8, 230, 250][(r >> 8) % 3],
                    Format::Mxfp8 => 112 + (r >> 8) as u8 % 16,
                };
                let scales: Vec<u8> = (0..rows * sw).map(|_| scale((next() >> 9) as usize)).collect();
                assert!(format == Format::Mxfp8 || numerics::weighs(&scales));
                (codes, scales)
            };
            Matrices { format, up, k, rows, slots: (0..slots).map(|_| slot()).collect() }
        }

        /// The bank's codes and scales, on the GPU.
        fn bank(&self, cuda: &Cuda) -> (Buffer<u32>, Buffer<u32>) {
            let (mut codes, mut scales) = (vec![], vec![]);
            for (c, s) in &self.slots {
                let (mut c, mut s) = (c.clone(), s.clone());
                super::tile(self.up, self.rows, &mut c, &mut s).unwrap();
                codes.extend(words(&c));
                scales.extend(words(&s));
            }
            (cuda.upload(&codes).unwrap(), cuda.upload(&scales).unwrap())
        }

        /// Row `row` of slot `slot` times `x`, as `ik_model::numerics` gives it.
        fn dot(&self, slot: usize, row: usize, x: &Row, factor: f32) -> f32 {
            let ([qw, sw], (c, s)) = (self.format.row(self.k), &self.slots[slot]);
            let (c, s) = (&c[row * qw..][..qw], &s[row * sw..][..sw]);
            match &x.of {
                Quantized::Nvfp4(x) => numerics::dot_nvfp4(&unpacked(c), s, x, factor),
                Quantized::Mxfp8(x) => numerics::dot_mxfp8(c, s, x, factor),
            }
        }

        /// What a pair of slot `slot` and the row `x` has: with `up` the SITU of its gates and ups, else its rows.
        fn outputs(&self, slot: usize, x: &Row, factor: f32) -> Vec<f32> {
            let dot = |row: usize| self.dot(slot, row, x, factor);
            let outs: Vec<f32> = match self.up {
                true => (0..self.rows / 2).map(|p| numerics::situ(dot(2 * p), dot(2 * p + 1), BETA, LB)).collect(),
                false => (0..self.rows).map(dot).collect(),
            };
            outs.into_iter().map(numerics::bf16).collect()
        }
    }

    /// The BF16 values of `words`, two a word, the first in the low half.
    fn values(words: &[f32]) -> Vec<f32> {
        words.iter().flat_map(|w| [w.to_bits() << 16, w.to_bits() & 0xffff_0000].map(f32::from_bits)).collect()
    }

    const BETA: f32 = 4.0;
    const LB: f32 = 25.0;

    /// The first place at which two rows are not the same bits, and what each has there: a NaN is any NaN, as `inf -
    /// inf` is 0x7FFFFFFF on the GPU and 0xFFC00000 on x86.
    fn first(got: &[f32], want: &[f32]) -> Option<(usize, f32, f32)> {
        assert_eq!(got.len(), want.len());
        let same = |g: f32, w: f32| g.to_bits() == w.to_bits() || g.is_nan() && w.is_nan();
        got.iter().zip(want).position(|(&g, &w)| !same(g, w)).map(|i| (i, got[i], want[i]))
    }

    /// Of each format, two tokens' inputs times the gates and ups of their experts in 3 slots, and 16 pairs'
    /// activations times those experts' downs, each token's 8 experts some of them in no slot: `alone` gives each held
    /// pair's outputs as `ik_model::numerics` does, bit for bit, and writes nothing of the others. It runs where a GPU
    /// is.
    #[test]
    fn a_token_s_products_are_the_numerics_ones() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut next = numbers(19);
        let (n, pairs, slots, tokens) = (1024usize, 448usize, 3usize, 2usize);
        let ids: [u32; 16] = [5, 17, 127, 3, 60, 61, 62, 99, 1, 2, 4, 6, 8, 10, 12, 14];
        let places: [u32; 16] = [0, 1, 2, 7, 0, 2, 1, u32::MAX, 2, 0, 1, 1, 7, 0, 2, 2];
        let (ib, pb) = (cuda.upload(&ids).unwrap(), cuda.upload(&places).unwrap());
        for (format, up) in [Format::Nvfp4, Format::Mxfp8].into_iter().flat_map(|f| [(f, true), (f, false)]) {
            let (count, len, outs) = if up { (2 * pairs, n, pairs) } else { (n, pairs, n) };
            let m = Matrices::new(format, up, count, len, slots, &mut next);
            let factors: Vec<f32> = (0..128).map(|_| 0.5 + (next() % 1024) as f32 / 1024.0).collect();
            let x = rows(&mut next, if up { tokens } else { 8 * tokens }, len);
            let x: Vec<Row> = x.chunks_exact(len).map(|x| Row::of(format, x)).collect();
            let ((c, s), (xc, xs, xg)) = (m.bank(&cuda), laid(&cuda, &x));
            let f = cuda.upload(&factors).unwrap();
            let none = vec![f32::from_bits(0x7FC0_1234); tokens * 4 * outs];
            let mut y = cuda.upload(&none).unwrap();
            let g = Grid::of([tokens, 8, (count / 16).div_ceil(4)], [4, 8, 4]);
            let (each, a_token) = if up { (0, 1) } else { (1, 8) };
            let p = [count / 16, len / step(format), slots, each, a_token, outs / 2].map(|v| v as u32);
            macro_rules! run {
                ($up:literal, $fp8:literal) => {
                    k.alone::<$up, $fp8>(
                        g, &c, &s, &f, &ib, &pb, &xc, &xs, &xg, &mut y, p[0], p[1], p[2], p[3], p[4], p[5], BETA, LB,
                    )
                };
            }
            match (up, format) {
                (true, Format::Nvfp4) => run!(1, 0),
                (true, Format::Mxfp8) => run!(1, 1),
                (false, Format::Nvfp4) => run!(0, 0),
                (false, Format::Mxfp8) => run!(0, 1),
            }
            .unwrap();
            for (i, y) in y.read().unwrap().chunks_exact(outs / 2).enumerate() {
                let of = &x[if up { i / 8 } else { i }];
                match places[i] as usize {
                    slot if slot < slots => {
                        let want = m.outputs(slot, of, factors[ids[i] as usize]);
                        assert_eq!(first(&values(y), &want), None, "{format:?}, up {up}, pair {i}");
                    }
                    _ => assert!(y.iter().all(|v| v.to_bits() == 0x7FC0_1234), "{format:?}, up {up}, pair {i}"),
                }
            }
        }
    }

    /// Of each format, `batch` of 3 items of 32 pairs, one of a slot past the bank's and some pairs of no token, times
    /// matrices of 2 slots: each pair's outputs are `ik_model::numerics`', bit for bit, so those of [`Kernels::alone`]
    /// too, and those of no slot or no token are of sums of 0. It runs where a GPU is.
    #[test]
    fn a_batch_s_products_are_the_numerics_ones() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut next = numbers(11);
        let (slots, count, tokens) = (2usize, 3usize, 40usize);
        let pairs = 32 * count;
        let items = [1u32, 3, 0, 7, 5, 9];
        for (format, up) in [Format::Nvfp4, Format::Mxfp8].into_iter().flat_map(|f| [(f, true), (f, false)]) {
            let (count_of, len, outs) = if up { (512usize, 512usize, 256usize) } else { (512, 256, 512) };
            let m = Matrices::new(format, up, count_of, len, slots, &mut next);
            let factors: Vec<f32> = (0..128).map(|i| 0.5 + (i % 7) as f32 / 8.0).collect();
            let toks: Vec<u32> =
                (0..pairs).map(|p| if p % 11 == 10 { u32::MAX } else { (next() % 40) as u32 }).collect();
            let x = rows(&mut next, if up { tokens } else { pairs }, len);
            let x: Vec<Row> = x.chunks_exact(len).map(|x| Row::of(format, x)).collect();
            let ((c, s), (xc, xs, xg)) = (m.bank(&cuda), laid(&cuda, &x));
            let f = cuda.upload(&factors).unwrap();
            let (ib, tb) = (cuda.upload(&items).unwrap(), cuda.upload(&toks).unwrap());
            let mut y = cuda.alloc::<f32>(pairs * outs / 2).unwrap();
            let g = Grid::of([count_of / 256, count, 1], [4, 8, 4]);
            let p = [count_of / 16, len / step(format), slots, outs / 4, tokens].map(|v| v as u32);
            macro_rules! run {
                ($up:literal, $fp8:literal) => {
                    k.batch::<$up, $fp8>(
                        g, &c, &s, &f, &ib, &tb, &xc, &xs, &xg, &mut y, p[0], p[1], p[2], p[3], p[4], BETA, LB,
                    )
                };
            }
            match (up, format) {
                (true, Format::Nvfp4) => run!(1, 0),
                (true, Format::Mxfp8) => run!(1, 1),
                (false, Format::Nvfp4) => run!(0, 0),
                (false, Format::Mxfp8) => run!(0, 1),
            }
            .unwrap();
            let y = values(&y.read().unwrap());
            for item in 0..count {
                let (slot, expert) = (items[2 * item] as usize, items[2 * item + 1] as usize);
                for pr in (0..4).flat_map(|n| (0..8).map(move |i| 8 * (item + n * count) + i)) {
                    let of = x.get(if up { toks[pr] as usize } else { pr });
                    let want = match of {
                        Some(of) if slot < slots => m.outputs(slot, of, factors[expert]),
                        _ => vec![0.0; outs],
                    };
                    assert_eq!(first(&y[pr * outs..][..outs], &want), None, "{format:?}, up {up}, pair {pr}");
                }
            }
        }
    }

    /// How long the products of a batch take, of a prompt's visit of 2048 tokens: 16384 pairs of 118 experts, some of
    /// 10 times as many as others, of matrices of Inkling-2-Mini's sizes. Run it alone, with `--ignored --nocapture`.
    #[test]
    #[ignore = "a probe of a kernel's speed, for a GPU that runs nothing else"]
    fn bench_of_a_batch() {
        let cuda = Cuda::new().unwrap();
        let k = Kernels::load(&cuda).unwrap();
        let (slots, tokens, n, nff) = (118usize, 2048usize, 2304usize, 1152usize);
        // Of each expert, its pairs, in items one after another.
        let share = |e: usize| 1.0 / (12 + e * 37 % slots) as f64;
        let all: f64 = (0..slots).map(share).sum();
        let picked: Vec<usize> = (0..slots).map(|e| (share(e) / all * 16384.0) as usize).collect();
        let of: Vec<(usize, usize)> =
            (0..slots).flat_map(|e| (0..picked[e].div_ceil(ITEM)).map(move |i| (e, i))).collect();
        let count = of.len();
        let items: Vec<u32> = of.iter().flat_map(|&(e, _)| [e as u32, e as u32]).collect();
        let mut toks = vec![u32::MAX; ITEM * count];
        for (y, &(e, i)) in of.iter().enumerate() {
            for r in 0..(picked[e] - ITEM * i).min(ITEM) {
                toks[8 * (y + r / 8 * count) + r % 8] = ((e * 131 + (ITEM * i + r) * 7) % tokens) as u32;
            }
        }
        let words = |len: usize, of: fn(u32) -> u32| -> Buffer<u32> {
            let mut h = 0x9e37_79b9u32;
            let mut word = || {
                h = h.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                of(h ^ h >> 15)
            };
            cuda.upload(&(0..len).map(|_| word()).collect::<Vec<u32>>()).unwrap()
        };
        let low: fn(u32) -> u32 = |h| h & 0x3f3f_3f3f;
        // E4M3 codes of values as likely at each magnitude up to 256, so that their exponents are what a row's are.
        let even: fn(u32) -> u32 = |h| {
            let code = |b: u32| {
                let (e, m) = (15 - (b >> 16 | 1 << 17).trailing_zeros().min(14), b >> 12 & 7);
                (b >> 8 & 0x80 | e << 3 | m) as u8
            };
            u32::from_le_bytes([0x9e37_79b1u32, 0x85eb_ca77, 0xc2b2_ae3d, 0x27d4_eb2f].map(|k| code(h.wrapping_mul(k))))
        };
        let (ib, tb) = (cuda.upload(&items).unwrap(), cuda.upload(&toks).unwrap());
        let ones = cuda.upload(&vec![1.0f32; ITEM * count + tokens]).unwrap();
        for (up, fp8) in [(true, false), (false, false), (true, true), (false, true)] {
            let (rows, len, outs) = if up { (2 * nff, n, nff) } else { (n, nff, n) };
            let (each, step) = if fp8 { (4, 32) } else { (8, 64) };
            let (cells, inputs) = (slots * rows * len, if up { tokens } else { ITEM * count });
            let codes = if fp8 { even } else { low };
            let (c, s) = (words(cells / each, codes), words(cells / if fp8 { 128 } else { 64 }, low));
            let (xc, xs) = (words(inputs * len / each, codes), words(inputs * len / step, low));
            let mut y = cuda.alloc::<f32>(ITEM * count * outs).unwrap();
            let g = Grid::of([rows / 256, count, 1], BLOCK);
            let p = [rows / 16, len / step, slots, outs / 4, tokens].map(|v| v as u32);
            macro_rules! run {
                ($up:literal, $fp8:literal) => {
                    k.batch::<$up, $fp8>(
                        g, &c, &s, &ones, &ib, &tb, &xc, &xs, &ones, &mut y, p[0], p[1], p[2], p[3], p[4], BETA, LB,
                    )
                };
            }
            let mut best = f64::MAX;
            for _ in 0..12 {
                cuda.sync().unwrap();
                let from = std::time::Instant::now();
                for _ in 0..8 {
                    match (up, fp8) {
                        (true, false) => run!(1, 0),
                        (false, false) => run!(0, 0),
                        (true, true) => run!(1, 1),
                        (false, true) => run!(0, 1),
                    }
                    .unwrap();
                }
                cuda.sync().unwrap();
                best = best.min(from.elapsed().as_secs_f64() / 8.0);
            }
            let flops = 2.0 * 16384.0 * (rows * len) as f64;
            println!("BATCH up {up} fp8 {fp8}: {count} items, {:.0} us, {:.0} TFLOPS", best * 1e6, flops / best / 1e12);
        }
    }

    /// Each node's experts, as ik-cpu lays them out, of two nodes of 128 pairs and 64 rows of down each and rows of
    /// 128 values, `unlay` back to the slots of a bank: they are the checkpoint's codes and scales, of each expert in
    /// its slot, the node's rows where they are, as [`super::tile`] lays them out. It runs where a GPU is.
    #[test]
    fn unlay_gives_back_the_checkpoint_s_experts_from_each_node_s_layout() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut next = numbers(5);
        let (experts, n, pairs) = (3usize, 128usize, 256usize);
        for format in [Format::Nvfp4, Format::Mxfp8] {
            let of = [(true, 2 * pairs, n), (false, n, pairs)]
                .map(|(up, rows, len)| Matrices::new(format, up, rows, len, experts, &mut next));
            let all = |m: usize| -> [Vec<u8>; 2] {
                let slots = &of[m].slots;
                [slots.iter().flat_map(|s| s.0.clone()).collect(), slots.iter().flat_map(|s| s.1.clone()).collect()]
            };
            let ([gc, gs], [dc, ds]) = (all(0), all(1));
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
            let want = [0, 1].map(|m| of[m].bank(&cuda));
            let mut got = [0, 1]
                .map(|m| (cuda.alloc::<u32>(want[m].0.len()).unwrap(), cuda.alloc::<u32>(want[m].1.len()).unwrap()));
            for node in 0..2 {
                let (own, part) = (node * 128..(node + 1) * 128, node * 64..(node + 1) * 64);
                let memory = Experts::<Vec<u8>>::bytes(&source, &own, &part).map(|len| vec![0; len]);
                let laid =
                    Experts::new(kernite_cpu::Grid::new(1, 4), &source, own.clone(), part.clone(), memory).unwrap();
                for (m, (codes, scales)) in got.iter_mut().enumerate() {
                    let bytes = cuda.upload(laid.laid(m)).unwrap();
                    let (first, rows) = if m == 0 { (2 * own.start, 2 * own.len()) } else { (part.start, part.len()) };
                    let steps = of[m].k / step(format);
                    let g = Grid::of([steps, rows / 16, experts], [4, 8, 1]);
                    let [st, t, slot, base, each, ex] = [
                        steps,
                        rows / 16,
                        of[m].rows / 16 * steps,
                        first / 16 * steps,
                        laid.laid(m).len() / experts,
                        experts,
                    ]
                    .map(|x| x as u32);
                    match format {
                        Format::Nvfp4 => k.unlay::<0>(g, &bytes, codes, scales, st, t, slot, base, each, ex),
                        Format::Mxfp8 => k.unlay::<1>(g, &bytes, codes, scales, st, t, slot, base, each, ex),
                    }
                    .unwrap();
                }
            }
            for (m, (got, want)) in got.iter().zip(&want).enumerate() {
                assert_eq!(got.0.read().unwrap(), want.0.read().unwrap(), "{format:?} codes of matrix {m}");
                assert_eq!(got.1.read().unwrap(), want.1.read().unwrap(), "{format:?} scales of matrix {m}");
            }
        }
    }

    /// A matrix whose rows are no whole tiles or steps, or whose scales are of no format, is refused.
    #[test]
    fn a_matrix_of_no_whole_tiles_is_refused() {
        for (rows, codes, scales) in [(24, 24 * 32, 24 * 4), (16, 16 * 40, 16 * 4), (16, 16 * 32, 16 * 2), (0, 0, 0)] {
            assert!(super::tile(true, rows, &mut vec![0; codes], &mut vec![0; scales]).is_err(), "{rows} rows");
        }
    }

    /// `route` of 3 tokens, each with 2 of its 8 experts in no slot but the second's, of inputs of 256, 2304 and 4608
    /// values, the last of two rounds of its squares: the 8 of the greatest keys in order, their weights and slots,
    /// and the host's copies the same; where it lays the input out, the input normed, its codes, scales and global
    /// scale, `ik_model::reference::norm`'s of it and `ik_model::numerics::nvfp4`'s of that, and `x_h` it, where one of
    /// the 8 has no slot, bit for bit, and `to_host` after it those values into `x_b`; where it does not, none of
    /// them. It runs where a GPU is.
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
                let (quads, steps) = (n / 4, n / 64);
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
                let mut codes = cuda.upload(&vec![0u32; tokens * n / 8]).unwrap();
                let mut scales = cuda.upload(&vec![0u32; tokens * steps]).unwrap();
                let mut gs = cuda.upload(&vec![f32::NAN; tokens]).unwrap();
                let grid = Grid::of([1, tokens, 1], [(n / 16).next_multiple_of(32).max(128), 1 + lays as usize, 1]);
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
                    steps as u32,
                    scale,
                    eps,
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
                        assert!(codes.iter().chain(&scales).all(|&b| b == 0), "token {t} of {n}: codes, scales");
                        continue;
                    }
                    let want = ik_model::reference::norm(&x[t * n..(t + 1) * n], &g, eps);
                    for i in 0..n {
                        let got = x_n[t * n + i];
                        assert_eq!(got.to_bits(), want[i].to_bits(), "token {t}, value {i}: {got} {}", want[i]);
                    }
                    let q = Row::of(Format::Nvfp4, &x_n[t * n..][..n]);
                    assert_eq!(gs[t].to_bits(), q.g.to_bits(), "token {t} of {n}: the global scale");
                    assert_eq!(codes[t * n / 8..][..n / 8], q.codes[..], "token {t} of {n}: the codes");
                    assert_eq!(scales[t * steps..][..steps], q.scales[..], "token {t} of {n}: the scales");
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

    /// Rows of 64, 1152 and 2304 values quantized to each format: of zeros, of many magnitudes and of one far past the
    /// others; of NVFP4, of values each a few steps of f32 from a tie of E2M1's or the edge of its octaves, in units of
    /// a block's scale of 6, and a NaN, of global scales of 1 and of any last bits and size; and of MXFP8, of blocks
    /// whose largest magnitude is `448 2^k` or a step of f32 from it, of values far below the normal floats, of
    /// infinities and NaNs. Their codes, scales and global scales are `ik_model::numerics`', bit for bit. It runs where
    /// a GPU is.
    #[test]
    fn the_quantizers_are_the_numerics_ones() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut next = numbers(7);
        let around = |v: f32| (-3i32..=3).map(move |d| f32::from_bits(v.to_bits().wrapping_add_signed(d)));
        // Of a row of global scale 1, its largest magnitude 2688 alone in its first block, each other block's 6, of
        // scale 1, and the others near the edges, either sign.
        let near: Vec<f32> = [0.25f32, 0.75, 1.25, 1.75, 2.0, 2.5, 3.5, 4.0, 5.0, 6.0, 7.0, 1e-30]
            .into_iter()
            .flat_map(around)
            .flat_map(|v| [v, -v])
            .chain([f32::NAN, 0.0, -0.0])
            .collect();
        let tops: Vec<f32> = [-127i32, -100, -20, -1, 0, 1, 7, 50, 119, 120]
            .into_iter()
            .flat_map(|p| around(448.0 * 2f32.powi(p)))
            .chain([1e-42, 3e-39, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0, -0.0, f32::MAX])
            .collect();
        for len in [64usize, 1152, 2304] {
            for format in [Format::Nvfp4, Format::Mxfp8] {
                let mut x = rows(&mut next, 9, len);
                for i in 0..4 * len {
                    x.push(match format {
                        Format::Nvfp4 if i % len < 16 => [0.0, 2688.0][usize::from(i % len == 0)],
                        Format::Nvfp4 if i % 16 == 0 => 6.0,
                        Format::Nvfp4 => near[next() as usize % near.len()],
                        Format::Mxfp8 if i % 32 == 0 => tops[i / 32 % tops.len()],
                        Format::Mxfp8 => tops[i / 32 % tops.len()] * ((next() % 2049) as f32 / 1024.0 - 1.0),
                    });
                }
                // And of global scales of any last bits, from where a quotient by them is a division to there again.
                for p in [-120i32, -101, -100, -99, -40, 0, 1, 60, 99, 100, 101, 110] {
                    let g = (1.0 + (next() >> 41) as f32 / (1u64 << 23) as f32) * 2f32.powi(p);
                    x.extend((0..len).map(|i| match (i, i % 16) {
                        (0, _) => 2688.0 * g,
                        (1..16, _) => 0.0,
                        (_, 0) => 6.0 * g,
                        _ => {
                            let v = near[next() as usize % near.len()] * g;
                            f32::from_bits(v.to_bits().wrapping_add((next() % 5) as u32).wrapping_sub(2))
                        }
                    }));
                }
                let (count, steps) = (x.len() / len, len / step(format));
                let xb = cuda.upload(&x).unwrap();
                let mut codes = cuda.alloc::<u32>(count * steps * 8).unwrap();
                let mut scales = cuda.alloc::<u32>(count * steps).unwrap();
                let mut gs = cuda.upload(&vec![f32::NAN; count]).unwrap();
                let [r, s] = [count, steps].map(|v| v as u32);
                match format {
                    Format::Nvfp4 => {
                        let g = Grid::of([count, 1, 1], [4, steps.next_multiple_of(8), 1]);
                        k.quantize_nvfp4::<0>(g, &xb, &mut codes, &mut scales, &mut gs, r, s)
                    }
                    Format::Mxfp8 => {
                        let g = Grid::of([count, steps.div_ceil(4), 1], [4, 8, 4]);
                        k.quantize_mxfp8::<0>(g, &xb, &mut codes, &mut scales, r, s)
                    }
                }
                .unwrap();
                let (codes, scales, gs) = (codes.read().unwrap(), scales.read().unwrap(), gs.read().unwrap());
                for (r, row) in x.chunks_exact(len).enumerate() {
                    let want = Row::of(format, row);
                    let what = format!("{format:?}, row {r} of {len}");
                    assert_eq!(gs[r].to_bits(), want.g.to_bits(), "{what}: the global scale");
                    assert_eq!(scales[r * steps..][..steps], want.scales[..], "{what}: the scales");
                    assert_eq!(codes[r * steps * 8..][..steps * 8], want.codes[..], "{what}: the codes");
                }
            }
        }
    }
}
