//! The drafter on the GPU: DSpark's, which `ik_model::draft` has in plain Rust, by the kernels of [`ik_gpu::draft`] and
//! dense products near the reference's, of its largest matrices in 6 bits a value. Its context, of each position the
//! model has run, is each layer's key and value, f16 in caches of its own, and the head's mix of the last; a block's
//! guesses come of the layers' attention over it, and of the head's steps, a token after another, each that of the
//! greatest logit of the model's vocabulary head of the tokens a guess may be, or where the model's tokens are drawn,
//! of the greatest key of the draw's own noise.
//!
//! The calls at the GPU borrow the drafter's memory as they run, which only they reach: the GPU runs its calls in the
//! order they are written.

use std::cell::RefCell;
use std::rc::Rc;

use ik_gpu::coarse;
use ik_gpu::packed::{STEP, TILE};
use ik_model::reference::Mat;
use ik_model::{DraftHp, DraftWeights};
use kernite_cuda::{Buffer, Cuda, Frozen, Grid, Memory as Reads, MemoryMut as Writes, Part};

use crate::Result;
use crate::step::{Kernels, MMA_ROWS, gemm, mma_warps, set_words};
use crate::weights::{Packed, Sketch};

/// Of Inkling-2's vocabulary, padded, a bit of each token, the `t % 8`th of byte `t / 8`: those of the 32768 the most
/// frequent in text of the model's, of each the sum of its shares of the tokens of each source. The sources: the
/// model's greedy answers to 250 prompts of many kinds and 12 languages, and code, its documentation and manual pages,
/// and, as a quarter as much, other languages' messages and manual pages. They are of almost all the tokens the model
/// writes: of its answers to other prompts, 9 of 10 at least.
const GUESSED: &[u8] = include_bytes!("guessed.bits");

/// The tokens that a drafter's guesses of a model of `vocab` tokens, `padded` with those of none, are: of Inkling-2's
/// vocabulary, those of [`GUESSED`]; of another, all.
pub fn guessed(vocab: usize, padded: usize) -> Vec<u32> {
    let all = (0..vocab as u32).collect();
    if padded != 8 * GUESSED.len() {
        return all;
    }
    let of = |t: &u32| GUESSED.get(*t as usize / 8).is_some_and(|b| b >> (t % 8) & 1 == 1);
    all.into_iter().filter(of).collect()
}

/// The values of a query or key head, which the drafter's kernels take: 128.
const DIM: usize = 128;

/// The query heads of a kv head, which `attend` takes: 3.
const GROUP: usize = 3;

/// The keys of the block's attention that a block of `attend` takes at most, of the chunks of a launch: some 64
/// chunks, which keep the partials small and the GPU's SMs busy.
const CHUNKS: usize = 64;

/// The most tokens of a piece of a commit: a step's tokens are committed in pieces of as many.
const PIECE: usize = 64;

/// The BF16 value nearest `x`, of ties the even, as its bits.
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// The words of `m`'s rows as BF16, two values each, the first in the low half.
fn words(m: &Mat) -> Vec<u32> {
    m.w.as_chunks::<2>().0.iter().map(|&[a, b]| u32::from(bf16(a)) | u32::from(bf16(b)) << 16).collect()
}

/// The BF16 matrix on the GPU of the rows of `parts` one after another, as words.
fn matrix(cuda: &Cuda, parts: &[&Mat]) -> Result<Buffer<u32>> {
    let cols = parts.first().map_or(0, |m| m.cols);
    if parts.iter().any(|m| m.cols != cols) {
        return Err("the parts of a matrix of rows of more than one length".into());
    }
    let w: Vec<u32> = parts.iter().flat_map(|m| words(m)).collect();
    Ok(cuda.upload(&w)?)
}

/// A matrix on the GPU of `rows` rows of `cols` values, in 6 bits each, as [`coarse`](ik_gpu::coarse) has it: its
/// products are near those of the matrix as it was, and so are the guesses, which the model checks.
struct Coarse {
    codes: Buffer<u32>,
    scales: Buffer<f32>,
    rows: usize,
    cols: usize,
}

impl Coarse {
    /// The matrix of the rows of `parts` one after another.
    fn new(cuda: &Cuda, parts: &[&Mat]) -> Result<Coarse> {
        let (cols, rows) = (parts.first().map_or(0, |m| m.cols), parts.iter().map(|m| m.rows).sum::<usize>());
        let fits = cols > 0 && cols.is_multiple_of(coarse::STEP) && rows.is_multiple_of(coarse::TILE);
        if !fits || parts.iter().any(|m| m.cols != cols) {
            return Err(format!("a drafter's matrix of {rows} rows of {cols} values").into());
        }
        let w = parts.iter().flat_map(|m| &m.w).copied().collect::<Vec<_>>();
        let of = coarse::coarse(&w, cols);
        Ok(Coarse { codes: cuda.upload(&of.codes)?, scales: cuda.upload(&of.scales)?, rows, cols })
    }

    /// The pieces of an input: `sketch_input` takes 8192 values at most, a thread for each 8.
    fn pieces(&self) -> usize {
        self.cols.div_ceil(8192)
    }

    /// The products of the inputs `x` of `tokens` tokens, one after another, into `y`, of a token's rows after the one
    /// before's: of `normed`, of each input normed by its rms, with the eps, and times the weights. `xq` and
    /// `xs` hold the inputs in whole numbers, and their scales.
    fn product(
        &self,
        k: &Kernels,
        x: &impl Reads<f32>,
        normed: Option<(&Buffer<f32>, f32)>,
        y: &mut impl Writes<f32>,
        tokens: usize,
        (xq, xs): (&mut Buffer<u32>, &mut Buffer<f32>),
    ) -> Result<()> {
        let pieces = self.pieces();
        let quads = self.cols / pieces / 8;
        if !quads.is_multiple_of(coarse::STEP / 8) || (pieces > 1 && normed.is_some()) {
            return Err(format!("inputs of {} values in {pieces} pieces", self.cols).into());
        }
        let grid = Grid::of([tokens * pieces, 1, 1], [quads.next_multiple_of(32), 1, 1]);
        match normed {
            Some((g, eps)) => k.dense.sketch_input(grid, x, g, xq, xs, quads, eps, 1)?,
            None => k.dense.sketch_input(grid, x, x, xq, xs, quads, 0.0, 0)?,
        }
        let (tiles, steps) = (self.rows / coarse::TILE, 8 * quads / coarse::STEP);
        let (grid, rounds) = (Grid::of([tiles, 1, 1], [4, 8, 9]), steps.div_ceil(9));
        let (codes, scales, runs) = (&self.codes, &self.scales, self.rows / 4);
        Ok(k.coarse.product(grid, codes, scales, &*xq, &*xs, y, tiles, steps, rounds, pieces, tokens, runs)?)
    }
}

/// A drafter's layer on the GPU.
struct Layer {
    /// The projections of the block's rows normed, q's, k's and v's, `[nh + 2 kv][n]`; of their output, `[n][nh]`;
    /// and the SwiGLU's, gate's then up's, `[2 ff][n]`, and down's, `[n][ff]`.
    qkv: Coarse,
    wo: Coarse,
    gu: Coarse,
    down: Coarse,
    attn_norm: Buffer<f32>,
    ffn_norm: Buffer<f32>,
    q_norm: Buffer<f32>,
    k_norm: Buffer<f32>,
}

/// The drafter's weights on the GPU.
struct Weights {
    layers: Vec<Layer>,
    /// The projections of the layers' mixes to their keys and values, `[layers][2 kv][n]`; the norms of the mixes,
    /// the layers' and then the head's, `[layers + 1][n]`; and of the context's keys, `[layers][128]`.
    kv_ctx: Buffer<u32>,
    mix_norms: Buffer<f32>,
    k_ctx_norms: Buffer<f32>,
    /// The mixes' weights of the taps, `[layers + 1][targets]`.
    fuse: Buffer<f32>,
    /// The rows of a block after its token, `[block - 1][n]`, and the norm of its states.
    mask: Buffer<f32>,
    norm: Buffer<f32>,
    /// The head: the projection of its latent, `[n][rank]`, and its bias; the rows of the tokens, BF16 `[vocab] [rank]`
    /// as words, which the host has, and the GPU reads one of a guess; the recurrence, `[3 rank][4 n]`, each of its 4
    /// inputs `n` columns, of the state and the row of the token `rank` of them and 0 after, and its bias.
    hidden_out: Buffer<u32>,
    hidden_out_b: Buffer<f32>,
    w1: Frozen<Vec<u32>, u32>,
    vocab: usize,
    /// The tokens a guess may be, `[count]`.
    tokens: Buffer<u32>,
    count: usize,
    rnn: Buffer<u32>,
    rnn_b: Buffer<f32>,
    /// Of value `i` of a head's first half, the turn of a position, `theta^(-2i / 128)`.
    inv: Buffer<f32>,
}

/// A layer's caches of keys and values, `[cap][kv][128]` f16, the row of position `p` `p % cap`.
struct Caches {
    k: Buffer<u16>,
    v: Buffer<u16>,
    cap: usize,
}

/// The logits of a block of `noisy`: of 32768, 8 blocks.
const TOPS: usize = 4096;

/// The noise of the model's draws of the tokens after a cycle's, by which the drafter guesses the tokens drawn: the
/// bits of each draw's two numbers, `[draws][2]`, and which is the first guess's; and the draws' scale and least share,
/// and the soft cap of the logits.
pub struct Noise<'a, D> {
    pub draws: &'a D,
    pub first: usize,
    pub scale: f32,
    pub least: f32,
    pub cap: f32,
}

/// The drafter's memory on the GPU.
struct State {
    caches: Vec<Caches>,
    /// The block's rows, `[block][n]`; their projections, `[block][nh + 2 kv]`; their queries normed and turned,
    /// `[block][nh]`; the attention's partials, `[CHUNKS][kv][block][128]` each of the 3 heads of a kv head, and
    /// their most scores and sums, `[CHUNKS][kv][block][3]`; its output, `[block][nh]`; a product onto the rows,
    /// `[block][n]`; the SwiGLU's products, `[block][2 ff]`, and its output, `[block][ff]`; and the states, `[block]
    /// [n]`.
    x: Buffer<f32>,
    qkv: Buffer<f32>,
    q: Buffer<f32>,
    acc: [Buffer<f32>; 3],
    ms: Buffer<f32>,
    ls: Buffer<f32>,
    att: Buffer<f32>,
    o: Buffer<f32>,
    gu: Buffer<f32>,
    act: Buffer<f32>,
    states: Buffer<f32>,
    /// The head's: the input of its recurrence, `[4][n]`; its products, `[3 rank]`; its state and latent, `[rank]`;
    /// the latent's projection and the vocabulary head's input, `[n]`; and the logits.
    input: Buffer<f32>,
    raw: Buffer<f32>,
    state: Buffer<f32>,
    latent: Buffer<f32>,
    hout: Buffer<f32>,
    hidden: Buffer<f32>,
    logits: Buffer<f32>,
    /// The inputs of the matrices in 6 bits, and of the head's sketch where it has one, in two parts of 8 bits, and
    /// their scales and norms, `[4]` each, with room for the widest of the block's; and each tile of 16 logits' bounds,
    /// `[tiles]` each, of the 8 tokens that `screen` takes, of which only the first is the input.
    xq: Buffer<u32>,
    xs: Buffer<f32>,
    lo: Buffer<f32>,
    hi: Buffer<f32>,
    /// The token of the block and its guesses, `[block]`, and how sure the drafter is of each guess, `[block]`, and
    /// of the guesses so far, `[1]`.
    picks: Buffer<u32>,
    sure: Buffer<f32>,
    so_far: Buffer<f32>,
    /// The greatest keys of the blocks of `noisy`, `[32][8]`.
    tops: Buffer<f32>,
    /// A piece of a commit: the mixes of its taps, `[layers + 1][PIECE][n]`, normed, and a row of zeros after; and the
    /// layers' keys and values of its mixes, `[PIECE][layers][2 kv]`.
    mixes: Buffer<f32>,
    normed: Buffer<f32>,
    kv_ctx: Buffer<f32>,
    /// The position of the first token of the last piece committed, whose head's mixes `normed` has, of how many.
    base: usize,
    pieced: usize,
}

/// The drafter on the GPU.
pub struct Drafter {
    pub hp: DraftHp,
    w: Rc<Weights>,
    s: Rc<RefCell<State>>,
}

/// A grid of a thread for each of `n` elements of each of `tokens`, in blocks of 256, the token along y.
fn each(n: usize, tokens: usize) -> Grid {
    Grid::of([n.div_ceil(256), tokens, 1], [256, 1, 1])
}

/// The product of tokens, as `gemv` makes it: `y = w x` of `tokens` along x, their inputs `tx` floats apart in `x` and
/// their products `ty` apart in `y`, of which no row past `ty` is written; of `products` along z, of `rows` rows each,
/// `zx` floats apart in `x` and `zg` in `g`. Of `P = 1`, each input is normed by its rms with `eps` and times `g`
/// first; of `P = 0`, `g` is not read. Of 3 tokens or more, of [`MMA_ROWS`] rows or more, it is `gemv_mma`'s, which
/// takes 8 tokens as fast as one; else `gemv`'s, of a block for each 2, 8 or 32 rows and token, which takes one in less
/// time. A token's products are then not those of it alone, bit for bit, as the model's are, nor need they be: what
/// the drafter guesses, the model checks.
#[allow(clippy::too_many_arguments)]
fn gemv<const P: usize>(
    k: &Kernels,
    w: &impl Reads<u32>,
    (rows, cols): (usize, usize),
    x: &impl Reads<f32>,
    (g, eps, zg): (&impl Reads<f32>, f32, usize),
    y: &mut impl Writes<f32>,
    (tokens, tx, ty): (usize, usize, usize),
    (products, zx): (usize, usize),
) -> Result<()> {
    let quads = cols / 8;
    let xs = ((products - 1) * zx + (tokens - 1) * tx + cols) / 8;
    let r = match rows {
        8192.. => 32,
        4096.. => 8,
        _ => 2,
    };
    if !rows.is_multiple_of(r) || !cols.is_multiple_of(8) {
        return Err(format!("a product of {rows} rows of {cols}, which `gemv` does not take").into());
    }
    let (zx, tx, zg, gs, one) = (zx / 8, tx / 8, zg / 8, ((products - 1) * zg + cols) / 8, u32::MAX);
    let (d, n, p) = (&k.dense, tokens, products);
    if tokens >= 3 && rows >= MMA_ROWS {
        let grid = Grid::of([rows.div_ceil(16), tokens.div_ceil(8), products], [4, 8, mma_warps(cols)]);
        return Ok(match mma_warps(cols) {
            8 => d.gemv_mma::<8, P, 0>(
                grid, w, x, x, g, y, rows, quads, eps, zx, 0, xs, 0, p, one, one, zg, gs, tx, 0, ty, n, w,
            ),
            _ => d.gemv_mma::<16, P, 0>(
                grid, w, x, x, g, y, rows, quads, eps, zx, 0, xs, 0, p, one, one, zg, gs, tx, 0, ty, n, w,
            ),
        }?);
    }
    let threads = 32 * cols.div_ceil(256).clamp(1, 16);
    let grid = Grid::of([tokens, rows / r, products], [threads, 1, 1]);
    Ok(match r {
        32 => d.gemv::<32, P>(grid, w, x, x, g, y, rows, quads, eps, zx, 0, xs, 0, p, one, one, zg, gs, tx, 0, ty, n),
        8 => d.gemv::<8, P>(grid, w, x, x, g, y, rows, quads, eps, zx, 0, xs, 0, p, one, one, zg, gs, tx, 0, ty, n),
        _ => d.gemv::<2, P>(grid, w, x, x, g, y, rows, quads, eps, zx, 0, xs, 0, p, one, one, zg, gs, tx, 0, ty, n),
    }?)
}

/// The rows of `count` positions from `pos` on of a ring of `cap` rows, as runs that do not wrap: each its first
/// position's offset from `pos`, its first row and how many.
fn runs(pos: usize, count: usize, cap: usize) -> Vec<(usize, usize, usize)> {
    let row = pos % cap;
    let first = count.min(cap - row);
    let mut runs = vec![(0, row, first)];
    if count > first {
        runs.push((first, 0, count - first));
    }
    runs
}

impl Drafter {
    /// The drafter of `hp` and `dw` on the GPU of `cuda`, for sequences of `ctx` tokens at most, whose guesses are of
    /// `tokens`, those of the most likely in the model's text, which the fewer, the faster the guesses.
    pub fn new(cuda: &Cuda, hp: &DraftHp, dw: &DraftWeights, ctx: usize, tokens: &[u32]) -> Result<Drafter> {
        let (n, nh, kv, ff, rank, b) = (hp.n_embd, hp.n_head * hp.head_dim, hp.kv_dim(), hp.n_ff, hp.rank, hp.block);
        if hp.head_dim != DIM || hp.n_head != GROUP * hp.n_head_kv || !n.is_multiple_of(8) || rank % 16 != 0 || rank > n
        {
            return Err(format!("a drafter of a shape that the GPU's kernels do not take: {hp:?}").into());
        }
        if tokens.is_empty() {
            return Err("a drafter of no tokens to guess".into());
        }
        let up = |x: &[f32]| cuda.upload(x);
        let layers = dw
            .layers
            .iter()
            .map(|l| {
                Ok(Layer {
                    qkv: Coarse::new(cuda, &[&l.wq, &l.wk, &l.wv])?,
                    wo: Coarse::new(cuda, &[&l.wo])?,
                    gu: Coarse::new(cuda, &[&l.gate, &l.up])?,
                    down: Coarse::new(cuda, &[&l.down])?,
                    attn_norm: up(&l.attn_norm)?,
                    ffn_norm: up(&l.ffn_norm)?,
                    q_norm: up(&l.q_norm)?,
                    k_norm: up(&l.k_norm)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let ctx_parts: Vec<&Mat> = dw.layers.iter().flat_map(|l| [&l.wk_ctx, &l.wv_ctx]).collect();
        let mut mix_norms: Vec<f32> = dw.layers.iter().flat_map(|l| l.mix_norm.clone()).collect();
        mix_norms.extend(&dw.markov_norm);
        let k_ctx_norms: Vec<f32> = dw.layers.iter().flat_map(|l| l.k_ctx_norm.clone()).collect();
        let fuse: Vec<f32> = dw.fuse.iter().flatten().copied().collect();
        let mask: Vec<f32> = (1..b).flat_map(|_| dw.mask.clone()).collect();
        // The recurrence's columns of each input `n` apart.
        let mut rnn = vec![0.0; 3 * rank * 4 * n];
        for (r, row) in dw.rnn.w.chunks_exact(dw.rnn.cols).enumerate() {
            let to = &mut rnn[r * 4 * n..(r + 1) * 4 * n];
            to[..rank].copy_from_slice(&row[..rank]);
            to[n..n + rank].copy_from_slice(&row[rank..2 * rank]);
            to[2 * n..4 * n].copy_from_slice(&row[2 * rank..]);
        }
        let inv: Vec<f32> =
            (0..DIM / 2).map(|i| f64::from(hp.theta).powf(-2.0 * i as f64 / DIM as f64) as f32).collect();
        let w = Weights {
            layers,
            kv_ctx: matrix(cuda, &ctx_parts)?,
            mix_norms: up(&mix_norms)?,
            k_ctx_norms: up(&k_ctx_norms)?,
            fuse: up(&fuse)?,
            mask: up(&mask)?,
            norm: up(&dw.norm)?,
            hidden_out: matrix(cuda, &[&dw.hidden_out])?,
            hidden_out_b: up(&dw.hidden_out_b)?,
            w1: cuda.freeze(words(&dw.w1), |w| w)?,
            vocab: dw.w1.rows,
            tokens: cuda.upload(tokens)?,
            count: tokens.len(),
            rnn: matrix(cuda, &[&Mat::new(3 * rank, 4 * n, rnn)])?,
            rnn_b: up(&dw.rnn_b)?,
            inv: up(&inv)?,
        };
        let f = |len: usize| cuda.alloc::<f32>(len.max(1));
        let caches = hp
            .local
            .iter()
            .map(|&local| {
                let cap = if local { hp.window + b } else { ctx + b };
                Ok(Caches { k: cuda.alloc::<u16>(cap * kv)?, v: cuda.alloc::<u16>(cap * kv)?, cap })
            })
            .collect::<Result<Vec<_>>>()?;
        let (layers, kvh) = (hp.local.len(), hp.n_head_kv);
        // The widest input that goes to whole numbers.
        let widest = [n, nh, ff].into_iter().max().unwrap_or(n);
        let s = State {
            caches,
            x: f(b * n)?,
            qkv: f(b * (nh + 2 * kv))?,
            q: f(b * nh)?,
            acc: [f(CHUNKS * kvh * b * DIM)?, f(CHUNKS * kvh * b * DIM)?, f(CHUNKS * kvh * b * DIM)?],
            ms: f(CHUNKS * kvh * b * GROUP)?,
            ls: f(CHUNKS * kvh * b * GROUP)?,
            att: f(b * nh)?,
            o: f(b * n)?,
            gu: f(b * 2 * ff)?,
            act: f(b * ff)?,
            states: f(b * n)?,
            input: f(4 * n)?,
            raw: f(3 * rank)?,
            state: f(rank)?,
            latent: f(rank)?,
            hout: f(n)?,
            hidden: f(n)?,
            logits: f(tokens.len().next_multiple_of(4))?,
            xq: cuda.alloc::<u32>(8 * widest / 2)?,
            xs: f(8 * widest.div_ceil(8192) * 4)?,
            lo: f(8 * tokens.len().div_ceil(16))?,
            hi: f(8 * tokens.len().div_ceil(16))?,
            picks: cuda.alloc::<u32>(b)?,
            sure: f(b)?,
            so_far: f(1)?,
            tops: f(32 * 8)?,
            mixes: f((layers + 1) * PIECE * n)?,
            normed: f(((layers + 1) * PIECE + 1) * n)?,
            kv_ctx: f(PIECE * layers * 2 * kv)?,
            base: 0,
            pieced: 0,
        };
        Ok(Drafter { hp: hp.clone(), w: Rc::new(w), s: Rc::new(RefCell::new(s)) })
    }

    /// Commits the first `t` tokens of a step's at positions `pos..`, of the taps of the model's runs of them, `taps`
    /// `[targets][stride][n]`: the launches of a call at the GPU of a graph's.
    pub fn commit(
        &self,
        k: &Kernels,
        taps: &Part<&Buffer<f32>>,
        pos: usize,
        (t, stride): (usize, usize),
    ) -> Result<()> {
        let (hp, w) = (&self.hp, &*self.w);
        let mut s = self.s.borrow_mut();
        let s = &mut *s;
        let (n, kv, layers, targets) = (hp.n_embd, hp.kv_dim(), hp.local.len(), hp.targets.len());
        let (kvh, eps, mixes, kv2) = (hp.n_head_kv, hp.eps, layers + 1, 2 * kv);
        if t > stride || taps.len() < targets * stride * n {
            return Err(format!("taps of {} floats, of {t} tokens of {stride}", taps.len()).into());
        }
        for first in (0..t).step_by(PIECE) {
            let count = PIECE.min(t - first);
            // The mixes of the piece's taps, normed, each its own: the layers' and the head's.
            let grid = Grid::of([n.div_ceil(256), count, mixes], [256, 1, 1]);
            let at = first * n..(targets - 1) * stride * n + (first + count) * n;
            let taps = taps.part(at.clone())?;
            let out = &mut s.mixes.part_mut(0..mixes * count * n)?;
            k.draft.fuse(grid, &taps, &w.fuse, out, n, count, stride, targets)?;
            for z in 0..mixes {
                let grid = Grid::of([1, 1, count], [1024, 1, 1]);
                let at = z * count * n..(z + 1) * count * n;
                let (x, g) = (s.mixes.part(at.clone())?, w.mix_norms.part(z * n..(z + 1) * n)?);
                k.dense.rms_norm(grid, &x, &g, &mut s.normed.part_mut(at)?, n, count, n, eps)?;
            }
            // Each layer's keys and values of its mix, into its caches at the positions' rows.
            for (l, c) in s.caches.iter_mut().enumerate() {
                let x = s.normed.part(l * count * n..(l + 1) * count * n)?;
                let wl = w.kv_ctx.part(l * kv2 * n / 2..(l + 1) * kv2 * n / 2)?;
                let y = &mut s.kv_ctx.part_mut(0..count * kv2)?;
                match count {
                    ..=8 => gemv::<0>(k, &wl, (kv2, n), &x, (&x, 0.0, 0), y, (count, n, kv2), (1, 0))?,
                    _ => gemm(k, &wl, &x, y, (kv2, n), count)?,
                }
                // Of more positions than its ring's rows, the last of them.
                let kn = w.k_ctx_norms.part(l * DIM..(l + 1) * DIM)?;
                let skip = count.saturating_sub(c.cap);
                for (off, row, cnt) in runs(pos + first + skip, count - skip, c.cap) {
                    let off = skip + off;
                    let x = s.kv_ctx.part(off * kv2..count * kv2)?;
                    let grid = Grid::of([kvh, cnt, 1], [DIM, 1, 1]);
                    let q = &mut s.q.part_mut(0..DIM)?;
                    for kind in 1..3 {
                        let (at, p) = ((kind - 1) * kvh, pos + first + off);
                        k.draft.rows(
                            grid, &x, &kn, &kn, &w.inv, q, &mut c.k, &mut c.v, kv2, cnt, kind, at, 0, kvh, p, row, eps,
                        )?;
                    }
                }
            }
            s.base = pos + first;
            s.pieced = count;
        }
        Ok(())
    }

    /// Guesses `guesses` tokens after `anchor`, the token at position `pos` after those committed, whose embedding
    /// is `embedded` `[n]`, into `out`: each the token of the greatest logit of the first `head_rows` rows of the
    /// vocabulary head `head`, of those of its tokens, a token past the rows of none; and how sure the drafter is of
    /// each, its probability by the softmax of the logits, into `sure`, those after the first after which the product
    /// of how sure it is of them is below `least` as they are, of logits that none wants: the head does not make them.
    /// Of a `draw`, each the token of the greatest key, its logit plus the noise by which the model draws the token of
    /// that place, and as sure as how far the key is past the second says.
    /// The model's first state of a token is its embedding normed, by `tok_norm` and `eps`. The launches of a call at
    /// the GPU of a graph's.
    ///
    /// Where there is a `sketch` of the head's rows of the drafter's tokens, in their order, the logits are its
    /// products, which are near the head's: the guess is seldom another, and the model checks it.
    #[allow(clippy::too_many_arguments)]
    pub fn guess(
        &self,
        k: &Kernels,
        cuda: &Cuda,
        (tok_norm, eps): (&impl Reads<f32>, f32),
        embedded: &impl Reads<f32>,
        (head, head_rows, sketch): (&Packed, usize, Option<&Sketch>),
        (anchor, draw): (u32, Option<Noise<impl Reads<u32>>>),
        (out, sure, least): (&mut impl Writes<u32>, &mut impl Writes<f32>, f32),
        pos: usize,
        guesses: usize,
    ) -> Result<()> {
        let (hp, w) = (&self.hp, &*self.w);
        let mut s = self.s.borrow_mut();
        let s = &mut *s;
        let (n, nh, kv, ff, rank, b) = (hp.n_embd, hp.n_head * hp.head_dim, hp.kv_dim(), hp.n_ff, hp.rank, hp.block);
        let (kvh, heps) = (hp.n_head_kv, hp.eps);
        let qkv = nh + 2 * kv;
        if guesses == 0 || guesses >= b {
            return Err(format!("{guesses} guesses of a block of {b}").into());
        }
        set_words(k, &mut s.picks.part_mut(0..1)?, 1, &[[0, anchor]])?;
        // The block's rows: the token's first state, and the mask.
        let one = Grid::of([1, 1, 1], [1024, 1, 1]);
        k.dense.rms_norm(one, embedded, tok_norm, &mut s.x.part_mut(0..n)?, n, 1, n, eps)?;
        cuda.copy(&mut s.x.part_mut(n..b * n)?, &w.mask)?;
        for (l, (lw, c)) in w.layers.iter().zip(&mut s.caches).enumerate() {
            // q, k and v of the rows normed; q and k normed by head and turned, k and v into the caches.
            let normed = |g| Some((g, heps));
            lw.qkv.product(k, &s.x, normed(&lw.attn_norm), &mut s.qkv, b, (&mut s.xq, &mut s.xs))?;
            for (off, row, cnt) in runs(pos, b, c.cap) {
                let x = s.qkv.part(off * qkv..b * qkv)?;
                let q = &mut s.q.part_mut(off * nh..b * nh)?;
                let (heads, p) = (nh / DIM, pos + off);
                for (kind, at, count) in [(0, 0, heads), (1, heads, kvh), (2, heads + kvh, kvh)] {
                    let grid = Grid::of([count, cnt, 1], [DIM, 1, 1]);
                    let (qn, kn) = (&lw.q_norm, &lw.k_norm);
                    k.draft.rows(
                        grid, &x, qn, kn, &w.inv, q, &mut c.k, &mut c.v, qkv, cnt, kind, at, heads, kvh, p, row, heps,
                    )?;
                }
            }
            // The attention of the rows over the context's keys before them, of the window on a local layer, and
            // the block's; of the rows its ring holds on another.
            let from = if hp.local[l] { pos.saturating_sub(hp.window) } else { (pos + b).saturating_sub(c.cap) };
            let count = pos + b - from;
            let per = count.div_ceil(CHUNKS).next_multiple_of(32);
            let mut chunks = 0;
            for (_, row, cnt) in runs(from, count, c.cap) {
                let grid = Grid::of([kvh, cnt.div_ceil(per), 1], [32, b, 1]);
                let [a0, a1, a2] = &mut s.acc;
                let scale = 1.0 / (DIM as f32).sqrt();
                k.draft.attend(
                    grid, &s.q, &c.k, &c.v, a0, a1, a2, &mut s.ms, &mut s.ls, kvh, b, row, cnt, per, chunks, scale,
                )?;
                chunks += cnt.div_ceil(per);
            }
            let grid = Grid::of([kvh, b, GROUP], [DIM, 1, 1]);
            let [a0, a1, a2] = &s.acc;
            k.draft.merge(grid, a0, a1, a2, &s.ms, &s.ls, &mut s.att, kvh, b, chunks)?;
            lw.wo.product(k, &s.att, None, &mut s.o, b, (&mut s.xq, &mut s.xs))?;
            k.draft.add(each(b * n, 1), &mut s.x, &s.o, b * n)?;
            // The SwiGLU of the rows normed.
            lw.gu.product(k, &s.x, normed(&lw.ffn_norm), &mut s.gu, b, (&mut s.xq, &mut s.xs))?;
            k.draft.swiglu(each(ff, b), &s.gu, &mut s.act, ff, b)?;
            lw.down.product(k, &s.act, None, &mut s.o, b, (&mut s.xq, &mut s.xs))?;
            k.draft.add(each(b * n, 1), &mut s.x, &s.o, b * n)?;
        }
        let grid = Grid::of([1, 1, b], [1024, 1, 1]);
        k.dense.rms_norm(grid, &s.x, &w.norm, &mut s.states, n, b, n, heps)?;
        // The head, a guess after another, of the mix of the last position committed.
        s.state.zero()?;
        // Of a position that the last piece committed does not hold, as after the sequence went back, and of none, 0.
        let mix = match pos.checked_sub(1) {
            Some(last) if last >= s.base && last - s.base < s.pieced => (hp.local.len() * s.pieced + last - s.base) * n,
            _ => {
                let at = (hp.local.len() + 1) * PIECE * n;
                s.normed.part_mut(at..at + n)?.write(&vec![0.0; n])?;
                at
            }
        };
        let half = rank / 2;
        for guess in 1..=guesses {
            let grid = Grid::of([n.div_ceil(256), 4, 1], [256, 1, 1]);
            let mix = s.normed.part(mix..mix + n)?;
            k.draft.markov_in(
                grid,
                &s.state,
                &w.w1,
                &s.picks,
                &s.states,
                &mix,
                &mut s.input,
                guess,
                w.vocab,
                half,
                n,
            )?;
            gemv::<0>(
                k,
                &w.rnn,
                (3 * rank, 4 * n),
                &s.input,
                (&s.input, 0.0, 0),
                &mut s.raw,
                (1, 0, 3 * rank),
                (1, 0),
            )?;
            k.draft.markov(each(rank, 1), &s.raw, &w.rnn_b, &mut s.state, &mut s.latent, rank)?;
            gemv::<0>(k, &w.hidden_out, (n, rank), &s.latent, (&s.latent, 0.0, 0), &mut s.hout, (1, 0, n), (1, 0))?;
            k.draft.hidden(each(n, 1), &s.states, &s.hout, &w.hidden_out_b, &mut s.hidden, guess, n)?;
            let (count, quads) = (w.count, n / 8);
            let grid = Grid::of([w.count.div_ceil(8), 1, 1], [32, 8, 1]);
            // Of the first guess, whatever the drafter's last guesses left.
            let least = if guess == 1 { f32::NEG_INFINITY } else { least };
            let (logits, so_far) = (&mut s.logits, &s.so_far);
            match sketch {
                Some(sketch) => {
                    let one = Grid::of([1, 1, 1], [quads.next_multiple_of(32), 1, 1]);
                    k.dense.sketch_input(one, &s.hidden, &s.hidden, &mut s.xq, &mut s.xs, quads, 0.0, 0)?;
                    let (tiles, supers) = (count.div_ceil(16), n / 128);
                    let block = Grid::of([tiles, 1, 1], [4, 8, 9]);
                    let (sk, x) = ((&sketch.codes, &sketch.s, &sketch.e), (&s.xq, &s.xs));
                    let (lo, hi, rounds) = (&mut s.lo, &mut s.hi, supers / 9);
                    k.dense.screen::<1>(
                        block, sk.0, sk.1, sk.2, x.0, x.1, lo, hi, count, count, supers, rounds, tiles, 1, logits,
                        so_far, least,
                    )?
                }
                None => {
                    let (h, tiles, steps) = (head, head_rows / TILE, n / STEP);
                    k.packed.guesses(
                        grid, &h.codes, &h.marks, &h.sides, &w.tokens, &s.hidden, logits, so_far, least, count, tiles,
                        steps, h.base, h.count,
                    )?
                }
            }
            if let Some(d) = &draw {
                let blocks = count.div_ceil(TOPS).min(32);
                let (grid, place) = (Grid::of([blocks, 1, 1], [1024, 1, 1]), d.first + guess - 1);
                k.sample.noisy(grid, &s.logits, &w.tokens, d.draws, &mut s.tops, count, d.scale, d.cap, place)?;
                let warp = Grid::of([1, 1, 1], [32, 1, 1]);
                let (picks, so_far) = (&mut s.picks, &mut s.so_far);
                k.sample.chosen(warp, &s.tops, picks, &mut s.sure, so_far, blocks, d.scale, d.least, guess)?;
                continue;
            }
            let best = &mut s.picks.part_mut(guess..guess + 1)?;
            k.dense.argmax(one, &s.logits, w.count.div_ceil(4), count, best)?;
            let quads = w.count.div_ceil(4);
            k.draft.sure(one, &s.logits, &s.picks, &mut s.sure, &mut s.so_far, quads, count, guess)?;
            let single = Grid::of([1, 1, 1], [1, 1, 1]);
            k.draft.pick(single, &w.tokens, &mut s.picks, count, guess)?;
        }
        cuda.copy(out, &s.picks.part(1..1 + guesses)?)?;
        cuda.copy(sure, &s.sure.part(1..1 + guesses)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use ik_model::reference::{Mat, Numbers, rms_norm};
    use ik_model::{Draft, DraftHp, DraftWeights};
    use kernite_cuda::{Cuda, Grid};

    use super::{Drafter, Sketch, bf16};
    use crate::step::Kernels;
    use crate::weights::tests::packed_of;

    /// A drafter of the GPU's kernels' heads at small sizes: 2 kv heads of 3 queries each, of 128 values.
    fn hp() -> DraftHp {
        DraftHp {
            n_embd: 256,
            n_head: 6,
            n_head_kv: 2,
            head_dim: 128,
            n_ff: 512,
            eps: 1e-6,
            theta: 10000.0,
            local: vec![true, false, true],
            window: 6,
            block: 8,
            rank: 32,
            targets: vec![1, 2, 3, 4],
        }
    }

    /// `m`'s values made BF16 values, as the GPU has them.
    fn round(m: &mut Mat) {
        m.w.iter_mut().for_each(|x| *x = f32::from_bits(u32::from(bf16(*x)) << 16));
    }

    /// Of Inkling-2's vocabulary, the guesses are of the table's tokens, those below its size unpadded, in order; of
    /// another, of all its tokens.
    #[test]
    fn the_guesses_are_of_the_tables_tokens() {
        let tokens = super::guessed(200058, 201024);
        assert!(tokens.len() > 32000 && tokens.len() <= 32768, "{} tokens", tokens.len());
        assert!(tokens.is_sorted() && tokens.iter().all(|&t| t < 200058));
        assert_eq!(super::guessed(50, 64), (0..50).collect::<Vec<u32>>());
    }

    /// The GPU's guesses of a context committed in pieces and as a step's tokens, of a ring that wraps, are the
    /// reference's: each the token whose logit the reference gives is the greatest, but for what the caches' halves
    /// change. It runs where a GPU is.
    #[test]
    fn the_gpus_guesses_are_the_references() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the drafter is not run");
            return;
        };
        let (hp, vocab) = (hp(), 1024);
        let mut dw = DraftWeights::random(&hp, vocab, 5);
        for l in &mut dw.layers {
            // Of the matrices in 6 bits, the values that the codes stand for, which have the same codes.
            for m in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.gate, &mut l.up, &mut l.down] {
                m.w = ik_gpu::coarse::near(&m.w, m.cols);
            }
            for m in [&mut l.wk_ctx, &mut l.wv_ctx] {
                round(m);
            }
        }
        for m in [&mut dw.hidden_out, &mut dw.w1, &mut dw.rnn] {
            round(m);
        }
        let n = hp.n_embd;
        let mut r = Numbers::new(9);
        let mut head = Mat::new(vocab, n, r.floats(vocab * n, 1.0 / (n as f32).sqrt()));
        round(&mut head);
        let (embedded, tok_norm) = (r.floats(n, 1.0), r.floats(n, 0.25).iter().map(|x| 1.0 + x).collect::<Vec<_>>());
        let k = Kernels::load(&cuda).unwrap();
        // Guesses of two tokens of each three, and of one past the head's rows, which none is.
        let tokens: Vec<u32> = (0..vocab as u32).filter(|t| t % 3 != 1).chain([vocab as u32]).collect();
        let gpu = Drafter::new(&cuda, &hp, &dw, 256, &tokens).unwrap();
        let mut reference = Draft::new(hp.clone(), &dw);
        let targets = hp.targets.len();
        // A prompt's 70 positions in a step, then a step of 3.
        let mut pos = 0;
        for t in [70, 3] {
            let taps = r.floats(targets * t * n, 1.0);
            for i in 0..t {
                let tap: Vec<&[f32]> = (0..targets).map(|j| &taps[(j * t + i) * n..(j * t + i + 1) * n]).collect();
                reference.commit(pos + i, &tap).unwrap();
            }
            let buf = cuda.upload(&taps).unwrap();
            gpu.commit(&k, &buf.part(..).unwrap(), pos, (t, t)).unwrap();
            pos += t;
        }
        let (token, guesses) = (17u32, 7);
        let head_gpu = packed_of(&cuda, &super::words(&head), vocab, n);
        let (mut out, mut sures) = (cuda.alloc::<u32>(guesses).unwrap(), cuda.alloc::<f32>(guesses).unwrap());
        let e = cuda.upload(&embedded).unwrap();
        let norm = cuda.upload(&tok_norm).unwrap();
        let mut guess = |least| {
            let outs = (&mut out, &mut sures, least);
            let of = (token, None::<super::Noise<kernite_cuda::Buffer<u32>>>);
            gpu.guess(&k, &cuda, (&norm, 1e-6), &e, (&head_gpu, vocab, None), of, outs, pos, guesses).unwrap();
            (out.read().unwrap(), sures.read().unwrap())
        };
        let (picks, sure) = guess(0.0);
        // Where the product of how sure the drafter is of the guesses is below the least wanted from the first on, the
        // head makes no logits after the first's: each guess after it is the first again, of the first's logits.
        let (first, first_sure) = guess(2.0);
        assert_eq!((first, first_sure), (vec![picks[0]; guesses], vec![sure[0]; guesses]));
        let x = rms_norm(&embedded, Some(&tok_norm), 1e-6);
        let (want, logits) =
            reference.guesses(pos, &x, token, &head, &tokens[..tokens.len() - 1], Some(&picks)).unwrap();
        for (g, (l, &pick)) in logits.iter().zip(&picks).enumerate() {
            assert!(pick % 3 != 1 && (pick as usize) < vocab, "guess {g}: {pick}, not of the tokens");
            let most = tokens.iter().filter_map(|&t| l.get(t as usize)).copied().fold(f32::NEG_INFINITY, f32::max);
            let spread = (l.iter().map(|x| x * x).sum::<f32>() / l.len() as f32).sqrt();
            assert!(
                l[pick as usize] >= most - 0.01 * spread,
                "guess {g}: the GPU's {pick} of logit {}, the reference's {} of {most}; picks {picks:?}, {want:?}",
                l[pick as usize],
                want[g]
            );
            // How sure the drafter is of it: its probability by the softmax of the logits of the head's tokens.
            let of = |&t: &u32| l.get(t as usize).map(|x| f64::from(x - l[pick as usize]).exp());
            let p = 1.0 / tokens.iter().filter_map(of).sum::<f64>();
            assert!((f64::from(sure[g]) - p).abs() <= 0.02 * p, "guess {g}: sure {}, the reference's {p}", sure[g]);
        }
        eprintln!("picks {picks:?}, the reference's {want:?}");
    }

    /// The logits of a sketch of the head's rows of the drafter's tokens are each near the row's own product, within
    /// the bound of the sketch's error, so that the guess of the sketch is a token whose logit is as near the greatest;
    /// and of an input near a row's, that row's. Where the drafter is not sure enough, neither the sketch nor the head
    /// writes any logit. It runs where a GPU is.
    #[test]
    fn a_sketch_guesses_near_the_whole_head() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the head has no sketch");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (vocab, n) = (4096, crate::weights::SKETCH_STEP);
        let mut r = Numbers::new(11);
        let mut head = Mat::new(vocab, n, r.floats(vocab * n, 0.05));
        round(&mut head);
        let tokens: Vec<u32> = (0..vocab as u32).filter(|t| t % 3 != 1).collect();
        let (count, quads, steps) = (tokens.len(), n / 8, n / 128);
        let (tiles, supers) = (count.div_ceil(16), (n / 128) as u32);
        let picked = tokens.iter().flat_map(|&t| &head.w[t as usize * n..(t as usize + 1) * n]).copied().collect();
        let picked = super::words(&Mat::new(count, n, picked));
        let rows = crate::weights::Dense { w: cuda.upload(&picked).unwrap(), rows: count, k: n };
        let sketch = Sketch::of(&cuda, &k, &rows).unwrap();
        let e = sketch.e.read().unwrap();
        let (h, tokens_gpu) = (packed_of(&cuda, &super::words(&head), vocab, n), cuda.upload(&tokens).unwrap());
        let (mut xq, mut xs) = (cuda.alloc::<u32>(8 * n / 2).unwrap(), cuda.alloc::<f32>(8 * 4).unwrap());
        let (mut lo, mut hi) = (cuda.alloc::<f32>(8 * tiles).unwrap(), cuda.alloc::<f32>(8 * tiles).unwrap());
        let first = |y: &[f32]| (0..count).fold(0, |b, i| if y[i] > y[b] { i } else { b });
        for (case, so_far) in [(0, 1.0), (1, 1.0), (2, 1.0), (0, 0.25)] {
            // A random input, one near a row's, and 0s, each as a drafter's state is, not normed.
            let x: Vec<f32> = match case {
                0 => r.floats(n, 3.0),
                1 => head.w[702 * n..703 * n].iter().zip(r.floats(n, 0.5)).map(|(w, e)| 40.0 * w + e).collect(),
                _ => vec![0.0; n],
            };
            let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            let (x, sure) = (cuda.upload(&x).unwrap(), cuda.upload(&[so_far]).unwrap());
            let room = || cuda.upload(&vec![-7.0f32; count]).unwrap();
            let (mut whole, mut near) = (room(), room());
            let grid = Grid::of([count.div_ceil(8), 1, 1], [32, 8, 1]);
            k.packed
                .guesses(
                    grid,
                    &h.codes,
                    &h.marks,
                    &h.sides,
                    &tokens_gpu,
                    &x,
                    &mut whole,
                    &sure,
                    0.5,
                    count,
                    vocab / 8,
                    steps,
                    h.base,
                    h.count,
                )
                .unwrap();
            let one = Grid::of([1, 1, 1], [quads.next_multiple_of(32), 1, 1]);
            k.dense.sketch_input(one, &x, &x, &mut xq, &mut xs, quads, 0.0, 0).unwrap();
            let block = Grid::of([tiles, 1, 1], [4, 8, 9]);
            let sk = (&sketch.codes, &sketch.s, &sketch.e);
            k.dense
                .screen::<1>(
                    block,
                    sk.0,
                    sk.1,
                    sk.2,
                    &xq,
                    &xs,
                    &mut lo,
                    &mut hi,
                    count,
                    count,
                    supers,
                    supers / 9,
                    tiles,
                    1,
                    &mut near,
                    &sure,
                    0.5,
                )
                .unwrap();
            let (whole, near) = (whole.read().unwrap(), near.read().unwrap());
            if so_far < 0.5 {
                assert!(whole.iter().chain(&near).all(|&v| v == -7.0), "logits of a drafter not sure enough");
                continue;
            }
            // The bound of a row's product is `e (1 + 2^-6) |x|`, but for the sums' rounding.
            let bound = |i: usize| 1.02 * e[i] * norm;
            for i in 0..count {
                let apart = (whole[i] - near[i]).abs();
                assert!(apart <= bound(i), "case {case}, logit {i}: {} of {}, {} at most", near[i], whole[i], bound(i));
            }
            let (guess, best) = (first(&near), first(&whole));
            assert!(whole[guess] + bound(guess) + bound(best) >= whole[best], "case {case}: {guess} for {best}");
            assert!(case != 1 || tokens[guess] == 702, "case {case}: the guess {}", tokens[guess]);
            eprintln!("case {case}: the guess {}, of the whole head {}", tokens[guess], tokens[best]);
        }
    }
}
