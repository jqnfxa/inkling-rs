//! A step as a graph of calls, kernite-graph's: the GPU's kernels, a call each, the copies between the GPU and the
//! host, and a call at each NUMA node for its part of the experts that the GPU's cache does not hold. A step is of
//! `t` tokens: of one, a decode step, or of a batch of a prompt's, which the attention, the dense products and the
//! experts take at once. The graph is written once for a number of tokens, for the visits of [`Hp::schedule`], and run
//! for each step of that many: what a run changes, the tokens and their first position, the calls read from the
//! host's memory when they are made.
//!
//! The residual streams are rows of one buffer, `stack`, each `t` rows of `n`, a token's each: the blocks' streams, one
//! after another, and the current one after them, so that a mix reads the states as one run of rows. A visit that
//! starts a block writes its output to the row after its input's, which stays as the block's stream. A pass of the loop
//! after the first copies the bank of the pass before, its blocks after its first and its output, to `bank`, and starts
//! again from the prelude's output.
//!
//! The caches of K and V hold a position's row before the rows of the positions before it, so that a token's keys are
//! one run of rows, or two where a sliding window's ring wraps: the row of position `p` is `cap - 1 - p % cap`. They
//! are buffers of [`Kv`]'s, not the graph's memory, so that the full-attention ones are made anew with more rows as the
//! sequence grows: the calls that reach them are all at the GPU, whose calls run in the order they are written.
//!
//! A batch's experts: those that the GPU's cache holds go in items of 32 of a pair of a token and an expert, which the
//! host groups by slot; the nodes take the others, grouped by expert; and each token's sum is convolved onto its
//! stream. A batch's short convolutions read the 3 inputs of their rings before the batch's, and leave its last 3.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use ik_cpu::{Experts, Format, Matrix, Room};
use ik_gpu::packed::{STEP, TILE};
use ik_model::config::Hp;
use ik_model::vision::{PICTURES, Pictures};
use kernite_cuda::{Buffer, Cuda, Grid, Memory as Reads, MemoryMut as Writes, Part, Plain};
use kernite_graph::{Common, CpuPlace, Gpu, Graph, Mem, QueuePlace, Read, Writing};
use kernite_graph_engine::Near;

use crate::Result;
use crate::draft::{Drafter, Noise};
use crate::engine::{SURE, SURE_DRAWN};
use crate::experts::{self, Bank, NONE};
use crate::shape::{ALONE, CHUNK, EXPERTS, GATES, GROUP, HEAD, HEADS, KV, KV_HEADS, QUERIES, REL, STATES, T_MAX, USED};
use crate::weights::{Dense, Layer, Packed, Rows, SKETCH_COLS, SKETCH_STEP, Sketch, Weights};

pub mod far;
pub mod stream;

use far::Far;

/// The GPU's kernels.
pub struct Kernels {
    pub vector: ik_gpu::vector::kernels::Kernels,
    pub attention: ik_gpu::attention::kernels::Kernels,
    pub dense: kernite_dense::kernels::Kernels,
    pub products: ik_gpu::dense::kernels::Kernels,
    pub packed: ik_gpu::packed::kernels::Kernels,
    /// A prompt's products by the matrices that `packed` has, of the same bits.
    pub many: kernite_dense::packed::kernels::Kernels,
    pub experts: ik_gpu::experts::kernels::Kernels,
    pub prefill: ik_gpu::prefill::kernels::Kernels,
    pub draft: ik_gpu::draft::kernels::Kernels,
    pub coarse: ik_gpu::coarse::kernels::Kernels,
    pub vision: ik_gpu::vision::kernels::Kernels,
    pub sample: ik_gpu::sample::kernels::Kernels,
}

impl Kernels {
    pub fn load(cuda: &Cuda) -> Result<Kernels> {
        Ok(Kernels {
            vector: ik_gpu::vector::kernels::Kernels::load(cuda)?,
            attention: ik_gpu::attention::kernels::Kernels::load(cuda)?,
            dense: kernite_dense::kernels::Kernels::load(cuda)?,
            products: ik_gpu::dense::kernels::Kernels::load(cuda)?,
            packed: ik_gpu::packed::kernels::Kernels::load(cuda)?,
            many: kernite_dense::packed::kernels::Kernels::load(cuda)?,
            experts: ik_gpu::experts::kernels::Kernels::load(cuda)?,
            prefill: ik_gpu::prefill::kernels::Kernels::load(cuda)?,
            draft: ik_gpu::draft::kernels::Kernels::load(cuda)?,
            coarse: ik_gpu::coarse::kernels::Kernels::load(cuda)?,
            vision: ik_gpu::vision::kernels::Kernels::load(cuda)?,
            sample: ik_gpu::sample::kernels::Kernels::load(cuda)?,
        })
    }
}

/// What the graph's calls are given beside its memory: the GPU's calls share what the GPU has, and the nodes' calls,
/// on threads of their own, what the host has.
pub struct Given {
    pub hp: Hp,
    pub cuda: Cuda,
    pub kernels: Rc<Kernels>,
    pub weights: Rc<Weights>,
    /// Each layer's cache of experts, which a swap changes between runs, and a batch's steps at a visit's start too,
    /// whose calls read it as they run.
    pub cached: Vec<RefCell<experts::Cached>>,
    /// Each layer's experts at each node.
    pub at_nodes: Vec<Vec<Arc<Experts<Near<u8>>>>>,
    /// The rows of the vocabulary head past the GPU's, a part at each node, whose threads multiply them; none where the
    /// GPU holds them all, or lent its own to a long prompt's steps.
    pub head: Vec<Arc<Matrix<Near<u32>>>>,
    /// Of each layer, the attention's q, k and v projections at each node, as its `qkv` has their rows, and its output
    /// projection: none where the GPU has them.
    pub qkv: Vec<Vec<Arc<Matrix<Near<u32>>>>>,
    pub wo: Vec<Vec<Arc<Matrix<Near<u32>>>>>,
    /// The embedding, BF16 `[vocab][n]`, which the host has.
    pub embed: Arc<Vec<u16>>,
    /// The rows of the pictures that the sequence may read, which stand in for the embedding's of their ids.
    pub pictures: Arc<RwLock<Pictures>>,
    /// How often the routing chose each expert, which the first node counts.
    pub uses: Arc<experts::Uses>,
    /// What the GPU streams a batch's experts with, where its cache does not hold them all.
    pub stream: Option<Rc<RefCell<stream::Stream>>>,
    /// The drafter whose guesses a cycle's step takes, and how many, where there is one.
    pub draft: Option<(Rc<Drafter>, usize)>,
}

/// A visit of a layer, as the step's bookkeeping of the streams has it.
#[derive(Clone, Copy, Debug)]
struct Visit {
    /// The slot of its caches, and its layer.
    il: usize,
    ip: usize,
    /// Whether it is of the loop's second or third pass.
    looped: bool,
    /// The row of `stack` of the current stream, and so the states of a mix, the rows up to it.
    x: usize,
    /// Whether it starts a block: its output goes to the row after.
    starts: bool,
    /// What it does first at the loop's start: keeps the stream as the prelude's, or starts a pass after the first,
    /// whose bank is `stack`'s rows `from..from + count`, and whose stream starts at row `to`.
    keep: bool,
    pass: Option<(usize, usize, usize)>,
    /// The states of the bank of its pass.
    bank: usize,
}

/// The visits of a step, and the rows of `stack` that it uses, and that of the output's stream.
fn visits(hp: &Hp) -> Result<(Vec<Visit>, usize, usize)> {
    let (mut x, mut prelude, mut bank, mut rows) = (0, 0, 0, 1);
    let mut out = vec![];
    for st in hp.schedule() {
        let (mut keep, mut pass) = (false, None);
        if st.ip == hp.loop_start {
            if st.pass == 0 {
                keep = true;
                prelude = x;
            } else {
                bank = x - prelude;
                pass = Some((prelude + 1, bank, prelude));
                x = prelude;
            }
        }
        let starts = st.ip.is_multiple_of(hp.block_size);
        out.push(Visit { il: st.il, ip: st.ip, looped: st.pass > 0, x, starts, keep, pass, bank });
        if starts {
            x += 1;
        }
        rows = rows.max(x + 1);
        if x + 1 > STATES || bank > STATES {
            return Err(format!("a mix of {} states; the kernels mix {STATES} at most", (x + 1).max(bank)).into());
        }
    }
    Ok((out, rows, x))
}

/// The threads of a block of the products of an expert: a warp a tile of 16 rows, and 4 of them.
const PRODUCT: [usize; 3] = [4, 8, 4];

/// The values of a row that a step of the products of `format` takes, 32 bytes of codes: an `mma`'s.
fn step(format: Format) -> usize {
    match format {
        Format::Nvfp4 => 64,
        Format::Mxfp8 => 32,
    }
}

/// A grid of a thread for each of `n` elements of each of `tokens`, in blocks of 256, the token along y.
fn each(n: usize, tokens: usize) -> Grid {
    Grid::of([n.div_ceil(256), tokens, 1], [256, 1, 1])
}

/// A grid of [`norm`](ik_gpu::dense::kernels)'s of `tokens`: a block of a warp each.
fn norms(tokens: usize) -> Grid {
    Grid::of([tokens, 1, 1], [32, 1, 1])
}

/// How long a node's threads spin for the next launch, and its place's thread for the next call, before they sleep:
/// longer than a token takes, since a token misses the GPU's cache at some visits only, and a thread woken from its
/// sleep, once its core has gone idle, costs the visit about 100 us.
pub(crate) const NODE_SPIN: Duration = Duration::from_millis(30);

/// The tokens of a product of tokens each alone: how many, and in floats how far apart their inputs are in `x`, and
/// their products in `y`.
#[derive(Clone, Copy, Debug)]
struct Tokens {
    count: usize,
    x: usize,
    y: usize,
}

impl Tokens {
    /// One token, of products of `y` floats at most.
    fn one(y: usize) -> Tokens {
        Tokens { count: 1, x: 0, y }
    }

    /// `count` tokens, of inputs `x` floats apart and products `y` apart.
    fn of(count: usize, x: usize, y: usize) -> Tokens {
        Tokens { count, x, y }
    }
}

/// The dense product of tokens each alone, `y = d x`, of `x` as it is, as [`tokens_product`] has it.
fn gemv(k: &Kernels, d: &Dense, x: &impl Reads<f32>, y: &mut impl Writes<f32>, tokens: Tokens) -> Done {
    gemv_of::<0>(k, d, x, x, y, 0.0, tokens)
}

/// The dense product of tokens each alone, of `x` normed by its rms, `eps` and the weights `g`.
fn gemv_normed(
    k: &Kernels,
    d: &Dense,
    x: &impl Reads<f32>,
    g: &impl Reads<f32>,
    y: &mut impl Writes<f32>,
    eps: f32,
    tokens: Tokens,
) -> Done {
    gemv_of::<1>(k, d, x, g, y, eps, tokens)
}

/// `y = d x` of `x` as [`tokens_product`] takes it of `P`, of `tokens`, each of one input.
fn gemv_of<const P: usize>(
    k: &Kernels,
    d: &Dense,
    x: &impl Reads<f32>,
    g: &impl Reads<f32>,
    y: &mut impl Writes<f32>,
    e: f32,
    tokens: Tokens,
) -> Done {
    let xs = tokens.count.saturating_sub(1) * tokens.x + d.k;
    tokens_product::<P>(k, d, (x, g), y, e, [0, xs, ONE, ONE, 0, d.k], tokens)
}

/// The `second` and `third` of `token` that leave all rows to one input.
const ONE: usize = u32::MAX as usize;

/// The rows from which on the vocabulary head's products, and the drafter's, are `gemv_mma`'s, of a block for each 16
/// rows and 8 tokens, on the tensor cores, which takes 8 tokens as fast as one; of fewer, whose blocks are too few to
/// keep the GPU's reads in flight, `gemv`'s: on this PC, of 128 rows of 2304, `gemv` took 2.3 us where `gemv_mma` took
/// 3.9, of 1536 rows 9.9 us where it took 10.4, and of 8 tokens 33.5 where it took 10.4.
pub(crate) const MMA_ROWS: usize = 256;

/// The warps of a block of `gemv_mma` of `k` columns: 8 of 4608 at most, else 16, as many as keep the GPU's reads in
/// flight, each round of 64 columns of a warp's. Of 8608 rows of 2304, in the engine, 8 took 52.7 us where 4 took 54.5.
pub(crate) fn mma_warps(k: usize) -> usize {
    if k <= 4608 { 8 } else { 16 }
}

/// The values of a token's input of `token` at most, of `P = 0`, and of `P = 1`, which it norms.
const TOKEN_VALUES: [usize; 2] = [3072, 2304];

/// All the rows of the vocabulary head.
const WHOLE: Option<(&Buffer<u32>, usize)> = None;

/// `y = d x` of the tokens, each alone, as [`products_of`] has it, of `x` as it is of `P = 0`, and of `P = 1`, of one
/// token, normed by its rms, `eps` and the weights `g`, as [`norm`](ik_gpu::dense::kernels) norms it; of `[zx, xs,
/// second, third, zg, gs]`, in floats, of which `second` and `third`, where they are not [`ONE`], are multiples of 8.
/// Of a `keep`, only the rows of the tiles of 16 that it marks 1.
#[allow(clippy::too_many_arguments)]
fn tokens_product<const P: usize>(
    k: &Kernels,
    d: &Dense,
    (x, g): (&impl Reads<f32>, &impl Reads<f32>),
    y: &mut impl Writes<f32>,
    e: f32,
    places: [usize; 6],
    tokens: Tokens,
) -> Done {
    products_of::<P>(k, &d.w, (d.rows, d.k), (x, g), y, e, places, tokens)
}

/// `y = w x` of `rows` rows of `values`, a multiple of 128, of the tokens each alone, each sum `gemm_shared`'s of the
/// token, bit for bit, of any count: of one token, by [`token`](ik_gpu::dense::kernels), a block for each 8 rows, which
/// norms its input of `P = 1`; of more, of `P = 0`, by `tokens`, a block for each 8 rows and 8 tokens. `token`'s blocks
/// of 8 stages are for matrices of fewer than 1024 rows, too few blocks to keep the GPU's reads in flight else: on this
/// PC, of 8608 rows of 2304 normed, 4 stages took 50.7 us and 8 51.6, and of 128 rows 5.9 and 4.5; of 2304 rows of
/// 3072, 19.5 and 23.1. Of 8 tokens, `tokens` of 4 stages took 53.3 us of 8608 rows of 2304, where 8 took 55.3; of
/// fewer than 1024 rows, unkept, `token` takes each of them, as `tokens` keeps too few of the GPU's reads in flight: of
/// the router, 128 rows of 2304, 8 tokens' `tokens` took 7.9 us, and `token` of each 5.6 in the engine.
#[allow(clippy::too_many_arguments)]
fn products_of<const P: usize>(
    k: &Kernels,
    w: &impl Reads<u32>,
    (rows, values): (usize, usize),
    (x, g): (&impl Reads<f32>, &impl Reads<f32>),
    y: &mut impl Writes<f32>,
    e: f32,
    [zx, xs, s2, s3, zg, gs]: [usize; 6],
    tokens: Tokens,
) -> Done {
    if [s2, s3].iter().any(|&end| end != ONE && end % 8 != 0) {
        return Err(format!("inputs from rows {s2} and {s3} on, which are not multiples of 8").into());
    }
    let fits = rows.is_multiple_of(8) && values.is_multiple_of(128) && values <= TOKEN_VALUES[P];
    let apart = [zx, xs, zg, gs, tokens.x, tokens.y].iter().all(|f| f.is_multiple_of(4));
    let count = tokens.count;
    if !fits || !apart || count == 0 || (P == 1 && count > 1) {
        return Err(format!("a product of {count} tokens of {rows} rows of {values}, P {P}").into());
    }
    let runs = |f: usize| (f / 4) as u32;
    let (kp, rs, steps, n) = (&k.products, rows as u32, (values / 128) as u32, count as u32);
    let [s2, s3] = [s2, s3].map(|end| end as u32);
    let (tx, ty, ys) = (runs(tokens.x), runs(tokens.y), runs((count - 1) * tokens.y + rows));
    let [zx, xs, zg, gs] = [zx, xs, zg, gs].map(runs);
    let few = rows < 1024;
    if count > 1 && !few {
        let b = Grid::of([rows / 8, count.div_ceil(8), 1], [4, 2, 4]);
        return Ok(kp.tokens::<4>(b, w, x, y, rs, steps, s2, s3, zx, xs, tx, ty, ys, n)?);
    }
    let b = Grid::of([count, rows / 8, 1], [4, 2, 4]);
    match (P, few) {
        (0, false) => kp.token::<0, 4>(b, w, x, g, y, rs, steps, e, s2, s3, zx, xs, zg, gs, tx, ty, ys, n),
        (0, true) => kp.token::<0, 8>(b, w, x, g, y, rs, steps, e, s2, s3, zx, xs, zg, gs, tx, ty, ys, n),
        (_, false) => kp.token::<1, 4>(b, w, x, g, y, rs, steps, e, s2, s3, zx, xs, zg, gs, tx, ty, ys, n),
        (_, true) => kp.token::<1, 8>(b, w, x, g, y, rs, steps, e, s2, s3, zx, xs, zg, gs, tx, ty, ys, n),
    }?;
    Ok(())
}

/// The logits before the soft cap that the rows of the vocabulary head that the GPU has, `d`, give the tokens each
/// alone, `y = d x`, of their outputs `x` normed by its rms, `eps` and the weights `g`, into `xn` first: each sum
/// `gemm_shared`'s of the token, bit for bit, of any count. Of `keep`, the marks of so
/// many tokens, only the tiles of 16 rows that one of them has.
#[allow(clippy::too_many_arguments)]
fn head_product<X: Reads<f32> + Writes<f32>>(
    k: &Kernels,
    d: &Packed,
    (x, g): (&impl Reads<f32>, &impl Reads<f32>),
    xn: &mut X,
    y: &mut impl Writes<f32>,
    eps: f32,
    tokens: Tokens,
    keep: Option<(&impl Reads<u32>, usize)>,
) -> Done {
    let count = tokens.count;
    if tokens.x != d.k || count == 0 || !tokens.y.is_multiple_of(4) || !d.rows.is_multiple_of(16) {
        return Err(format!("{count} tokens' logits of {} rows, inputs {} floats apart", d.rows, tokens.x).into());
    }
    let runs = |f: usize| (f / 4) as u32;
    k.products.norm(norms(count), x, g, xn, runs(d.k), count as u32, eps)?;
    let (c, m, s, xn) = (&d.codes, &d.marks, &d.sides, &*xn);
    let (tiles, steps, b, sides, n) = ((d.rows / TILE) as u32, (d.k / STEP) as u32, d.base, d.count, count as u32);
    let (xs, tx, ty, ys) = (runs(count * d.k), runs(d.k), runs(tokens.y), runs((count - 1) * tokens.y + d.rows));
    let grid = Grid::of([d.rows / TILE, count.div_ceil(8), 1], [4, 2, 4]);
    let kp = &k.packed;
    match keep {
        Some((keep, of)) => {
            let kept = (d.rows / 16) as u32;
            kp.head::<1>(grid, c, m, s, xn, y, tiles, steps, b, sides, xs, tx, ty, ys, n, keep, kept, of as u32)?
        }
        None => kp.head::<0>(grid, c, m, s, xn, y, tiles, steps, b, sides, xs, tx, ty, ys, n, m, 0, 0)?,
    }
    Ok(())
}

/// The logits of a token whose output is `x`, as a step gives them where the GPU has all of the vocabulary head: of a
/// long prompt's last token, whose steps the GPU lent the head to, once it has the head again.
pub fn head_of(given: &Given, x: &[f32]) -> Result<Vec<f32>> {
    let (k, w, c) = (&given.kernels, &given.weights, &given.cuda);
    let (n, vocab) = (given.hp.n_embd, given.hp.n_vocab_padded);
    let (mut xn, mut y) = (c.alloc::<f32>(n)?, c.alloc::<f32>(vocab)?);
    let tokens = Tokens::of(1, n, vocab);
    head_product(k, &w.unembed, (&c.upload(x)?, &w.out_norm), &mut xn, &mut y, given.hp.eps, tokens, WHOLE)?;
    k.dense.softcap(each(vocab, 1), &mut y, vocab, given.hp.softcap)?;
    Ok(y.read()?)
}

/// The screen's buffers of [`screened_head`]: each token's input in two parts and their scales, the bounds of each
/// tile's logits, and the tiles it keeps.
type Screen<'a, U, F> = (&'a mut U, &'a mut F, &'a mut F, &'a mut F, &'a mut U);

/// The logits of the rows of the vocabulary head `d`, all of it, that may hold the most likely token of any of
/// `tokens`, of their outputs `x` normed by its rms, `eps` and the weights `g`, as [`head_product`] has them, bit for
/// bit, before the soft cap `cap`, of a vocabulary of the first `vocab` rows: [`sketch_input`](kernite_dense::kernels)
/// parts each token's input normed into two of 8 bits, `screen` bounds each tile of 16 rows' logits by the head's
/// `sketch`, `limit` keeps the tiles of the rows whose logits capped may be the greatest of a token's, and `head` sums
/// only those tiles' rows. Of a `draw` of each token, the numbers of the draws, the bounds of their greatest keys,
/// their scale and least share, [`bounds`](ik_gpu::sample::kernels) bounds the logits and gives each row's sketch
/// product in `y`, of room for [`ALONE`] tokens', and `limit_drawn` keeps the tiles that may hold the token `drawn`
/// draws, of those and the bounds, each token's its own.
#[allow(clippy::too_many_arguments)]
fn screened_head(
    k: &Kernels,
    d: &Packed,
    sketch: &Sketch,
    (x, g): (&impl Reads<f32>, &impl Reads<f32>),
    xn: &mut impl Writes<f32>,
    (xq, xs, lo, hi, keep): Screen<impl Writes<u32>, impl Writes<f32>>,
    y: &mut impl Writes<f32>,
    (eps, cap, vocab): (f32, f32, usize),
    tokens: Tokens,
    draw: Option<(&impl Reads<u32>, &mut impl Writes<f32>, f32, f32)>,
) -> Done {
    let (quads, tiles, count) = (d.k / 8, d.rows / 16, tokens.count);
    let (kd, rs) = (&k.dense, d.rows);
    let fits = d.rows >= MMA_ROWS && d.rows.is_multiple_of(16) && mma_warps(d.k) == 8 && d.k <= SKETCH_COLS;
    let fits = fits && d.k.is_multiple_of(SKETCH_STEP);
    if !fits || tokens.x != d.k || count > ALONE {
        return Err(format!("a screen of {count} tokens of a head of {} rows of {}", d.rows, d.k).into());
    }
    kd.sketch_input(Grid::of([count, 1, 1], [quads.next_multiple_of(32), 1, 1]), x, g, xq, xs, quads, eps, 1)?;
    let (block, supers) = (Grid::of([tiles, 1, 1], [4, 8, 9]), d.k / 128);
    let (sk, rounds) = ((&sketch.codes, &sketch.s, &sketch.e), supers / 9);
    let marks = match draw {
        Some((draws, most, scale, least)) => {
            let ks = &k.sample;
            ks.bounds(block, sk.0, sk.1, sk.2, &*xq, &*xs, lo, hi, rs, vocab, supers, rounds, tiles, count, y)?;
            let (grid, of) = (Grid::of([count, 1, 1], [1024, 1, 1]), (&*lo, &*hi, &*y, &*xs));
            ks.limit_drawn(grid, of.0, of.1, of.2, of.3, draws, keep, most, tiles, vocab, scale, least, cap, count)?;
            count
        }
        None => {
            // Of the head's tokens, no `mids`, nor how sure the drafter is.
            kd.screen::<0>(
                block, sk.0, sk.1, sk.2, &*xq, &*xs, lo, hi, rs, vocab, supers, rounds, tiles, count, y, &*xs, 0.0,
            )?;
            let one = Grid::of([1, 1, 1], [1024, 1, 1]);
            kd.limit(one, &*lo, &*hi, &*xs, keep, tiles, count, cap)?;
            1
        }
    };
    head_product(k, d, (x, g), xn, y, eps, tokens, Some((&*keep, marks)))
}

/// The columns of a round of `kernite_dense::packed`'s panels, and the rows of a panel.
const ROUND: usize = 192;
const PANEL: usize = 128;

/// The words and the scales of the panels of `rows` rows of `k` values, or of as many tokens.
fn panels(rows: usize, k: usize) -> (usize, usize) {
    let panels = rows.div_ceil(PANEL);
    (panels * k.div_ceil(ROUND) * 12288, panels * PANEL)
}

/// The threads along x of a block that packs a row of `k` values: one for each 16.
fn packers(k: usize) -> usize {
    12 * k.div_ceil(ROUND)
}

/// The `tokens` inputs `x`, `[tokens][k]`, packed into `to` as `kernite_dense::packed` has them: the token's kernels
/// take a few of them so, and `gemm` a prompt's.
fn pack_inputs(
    k: &Kernels,
    x: &impl Reads<f32>,
    to: (&mut impl Writes<u32>, &mut impl Writes<f32>),
    (tokens, values): (usize, usize),
) -> Done {
    let grid = Grid::of([16, 8, tokens.div_ceil(PANEL)], [packers(values), 2, 1]);
    let rounds = values.div_ceil(ROUND) as u32;
    Ok(k.many.pack_tokens(grid, x, to.0, to.1, (values / 8) as u32, rounds, tokens as u32)?)
}

/// The inputs of `t` tokens of `n` values, normed by their rms and `eps` and packed into `to` as [`pack_inputs`] has
/// them: of `inputs` of `x`, each `apart` floats on from the one before, by the weights `g`, each input's row `own`
/// floats on from the one before's.
fn pack_normed(
    k: &Kernels,
    (x, g): (&impl Reads<f32>, &impl Reads<f32>),
    to: (&mut impl Writes<u32>, &mut impl Writes<f32>),
    (t, n): (usize, usize),
    (inputs, apart, own): (usize, usize, usize),
    eps: f32,
) -> Done {
    if inputs == 0 || !apart.is_multiple_of(8) || !own.is_multiple_of(8) {
        return Err(format!("{inputs} inputs {apart} floats apart, no whole runs of 8").into());
    }
    let tokens = inputs * t;
    let grid = Grid::of([16, 8, tokens.div_ceil(PANEL)], [32, packers(n).div_ceil(32), 2]);
    let last = inputs - 1;
    let [runs, zx, xs, zg, gs] =
        [n, apart, last * apart + t * n, own, last * own + n].map(|floats| (floats / 8) as u32);
    let rounds = n.div_ceil(ROUND) as u32;
    Ok(k.products.pack_normed(grid, x, g, to.0, to.1, runs, rounds, tokens as u32, eps, t, inputs, zx, xs, zg, gs)?)
}

/// `y = d x` of all rows of the matrix packed `d` and a token `x`, each sum that of a prompt's products of its part,
/// bit for bit, by [`token`](ik_gpu::packed::kernels), a block for each 8 rows: of `P = 1`, of `x` normed by its rms,
/// `eps` and the weights `g`. Of `[zx, xs, second, third, zg, gs]`, in floats: `x` has `xs` and `g` `gs`, and rows
/// `second` on take the input `zx` on in `x` and the weights `zg` on in `g`, and rows `third` on those twice as far; of
/// [`ONE`] input, both are. On this PC, 8608 rows of 2304 normed took 40.5 us, and 2304 rows of 3072 16.
fn packed_token<const P: usize>(
    k: &Kernels,
    d: &Packed,
    at: &Range<usize>,
    (x, g): (&impl Reads<f32>, &impl Reads<f32>),
    y: &mut impl Writes<f32>,
    eps: f32,
    [zx, xs, second, third, zg, gs]: [usize; 6],
) -> Done {
    let ((codes, marks, words), [nt, ns]) = part_of(d, at)?;
    if [zx, xs, zg, gs].iter().any(|f| !f.is_multiple_of(4)) {
        return Err(format!("inputs {zx} floats apart, and weights {zg}, no whole runs of 4").into());
    }
    let runs = |f: usize| (f / 4) as u32;
    let ([s2, s3], ys) = ([tiles_to(second)?, tiles_to(third)?], runs(at.len()));
    let [zx, xs, zg, gs] = [zx, xs, zg, gs].map(runs);
    let (kp, c, m, s, r) = (&k.packed, &codes, &marks, &d.sides, &words);
    let (b, sides, grid) = (d.base, d.count, Grid::of([1, at.len() / TILE, 1], [4, 2, 4]));
    match P {
        0 => kp.token::<0, 2>(grid, c, m, s, r, x, g, y, nt, ns, b, sides, eps, s2, s3, zx, xs, zg, gs, xs, ys, ys, 1),
        _ => kp.token::<1, 2>(grid, c, m, s, r, x, g, y, nt, ns, b, sides, eps, s2, s3, zx, xs, zg, gs, xs, ys, ys, 1),
    }?;
    Ok(())
}

/// `y[t] = d x[t]` of rows `at` of the matrix packed `d` and each of `tokens` tokens, as [`packed_token`] has them, by
/// `tokens`, a block for each 8 rows and 8 tokens: of inputs that [`pack_inputs`] packed, [`FEW`] at most, of which
/// rows `second` on take those `tokens` on, and rows `third` on those twice as far.
fn packed_tokens(
    k: &Kernels,
    d: &Packed,
    at: &Range<usize>,
    (x, inv): (&impl Reads<u32>, &impl Reads<f32>),
    y: &mut impl Writes<f32>,
    (apart, [second, third]): (usize, [usize; 2]),
    tokens: usize,
) -> Done {
    let ((codes, marks, words), [nt, ns]) = part_of(d, at)?;
    let ([s2, s3], ty) = ([tiles_to(second)?, tiles_to(third)?], (at.len() / 4) as u32);
    let (c, m, s, r, n) = (&codes, &marks, &d.sides, &words, tokens as u32);
    let (grid, laid) = (Grid::of([at.len() / TILE, tokens.div_ceil(8), 1], [4, 2, 4]), panels(1, d.k).0 as u32);
    let (b, sides, zx, ys) = (d.base, d.count, apart as u32, n * ty);
    Ok(k.packed.tokens::<4>(grid, c, m, s, r, x, inv, y, nt, ns, b, sides, s2, s3, zx, laid, ty, ys, n)?)
}

/// The first tile of the rows from `end` on, or none of [`ONE`].
fn tiles_to(end: usize) -> Result<u32> {
    match end {
        ONE => Ok(u32::MAX),
        _ if end.is_multiple_of(TILE) => Ok((end / TILE) as u32),
        _ => Err(format!("an input's rows from {end} on, within a tile").into()),
    }
}

/// The codes, the marks and the words of rows `at` of the matrix packed `d`, whole tiles, and its tiles and its steps.
#[allow(clippy::type_complexity)]
fn part_of<'a>(
    d: &'a Packed,
    at: &Range<usize>,
) -> Result<((Part<&'a Buffer<u32>>, Part<&'a Buffer<u32>>, Part<&'a Buffer<u32>>), [u32; 2])> {
    if !at.start.is_multiple_of(TILE) || !at.end.is_multiple_of(TILE) {
        return Err(format!("a product of rows {at:?} of {}, no whole tiles", d.rows).into());
    }
    let (tiles, steps) = (at.len() / TILE, d.k / STEP);
    let of = |each: usize| at.start / TILE * each..at.end / TILE * each;
    let parts = (d.codes.part(of(384 * steps))?, d.marks.part(of(64))?, d.words.part(of(2 * TILE))?);
    Ok((parts, [tiles as u32, steps as u32]))
}

/// `y[t] = d x[t]` of rows `at` of the matrix packed `d`, a part of it, and each of a batch's `tokens` rows of `x`, as
/// [`packed_token`] has them: of [`FEW`] tokens at most by [`packed_tokens`], and of more by `kernite_dense::packed`'s
/// `gemm`, whose rows [`panels`](ik_gpu::packed::kernels) packs into `rows`. Its inputs are packed.
fn packed_rows(
    k: &Kernels,
    d: &Packed,
    at: &Range<usize>,
    x: (&impl Reads<u32>, &impl Reads<f32>),
    y: &mut impl Writes<f32>,
    rows: (&mut impl Writes<u32>, &mut impl Writes<f32>),
    tokens: usize,
) -> Done {
    if tokens <= FEW {
        return packed_tokens(k, d, at, x, y, (0, [ONE; 2]), tokens);
    }
    let ((codes, marks, words), [nt, ns]) = part_of(d, at)?;
    let (rounds, n) = (d.k.div_ceil(ROUND), at.len());
    let (wide, long) = (n.div_ceil(PANEL), tokens.div_ceil(PANEL));
    let grid = Grid::of([(rounds * ROUND).div_ceil(STEP), 16, wide], [4, 8, 1]);
    let (sides, rounds) = (&d.sides, rounds as u32);
    k.packed.panels(grid, &codes, &marks, sides, &words, rows.0, rows.1, nt, ns, d.base, d.count, rounds)?;
    let grid = Grid::of([wide, long, 1], [4, 32, 2]).with_shared(24576);
    Ok(k.many.gemm(grid, &*rows.0, &*rows.1, x.0, x.1, y, rounds, (n / 4) as u32, tokens as u32)?)
}

/// The rows of a full-attention slot's caches for a sequence of `len` tokens, of `ctx` at most: the sequence's, and the
/// [`QUERIES`] positions after it that a batch's last block of queries reads, in whole granules of the GPU's memory,
/// 1024 rows of 2 KiB, and `ctx + QUERIES` at most.
pub fn full_rows(len: usize, ctx: usize) -> usize {
    (len + QUERIES).next_multiple_of(1024).min((ctx + QUERIES).next_multiple_of(1024))
}

/// The rows of a sliding window's ring of `hp`, of steps of `batch` tokens at most: its window and the tokens of a
/// batch's step, or of a branch, the more.
fn ring(hp: &Hp, batch: usize) -> usize {
    (hp.n_swa + T_MAX.max(batch)).next_multiple_of(CHUNK)
}

/// The rows of each sliding window's ring of `hp`, of steps of `batch` tokens, and of the one that the visits share,
/// where the steps are of more than the `narrow` that a ring has room for at most.
fn rings(hp: &Hp, batch: usize, narrow: usize) -> (usize, usize) {
    (ring(hp, batch.min(narrow)), if batch > narrow { ring(hp, batch) } else { 0 })
}

/// The caches of K and V of each slot, `[rows][1024]` each, f16: a sliding window's hold its window, and a branch's
/// tokens after it, or a batch's, the more; a full-attention slot's the sequence, as [`full_rows`] gives them, a
/// multiple of 1024 rows, 2 MiB, which the GPU's memory is taken in. The windows' are parts of two buffers, of K and of
/// V, that hold them all, as a window's alone would take 4 MiB. The calls at the GPU borrow each while they are made.
///
/// The steps of a long prompt, of more tokens than a batch's, find no room in a window's ring: each visit of a window
/// works in one that they share, which its window is copied to and its last rows back from. Of steps of 4096 tokens,
/// the 32 windows' rings would take 671 MB, where they take 201, and the one 21.
pub struct Kv {
    /// The windows' K and V: each window's after those of the windows before it.
    windows: [RefCell<Buffer<u16>>; 2],
    /// The K and V of the ring that the visits of a long prompt's steps share, and its rows, none of other steps.
    shared: [RefCell<Buffer<u16>>; 2],
    wide: usize,
    /// Of each slot of full attention, K and V.
    fulls: Vec<[RefCell<Buffer<u16>>; 2]>,
    /// Of each slot, its rows, and where they are.
    rows: Vec<usize>,
    at: Vec<At>,
    /// The slots of full attention.
    full: Vec<usize>,
}

/// The buffers of a slot's K and V.
type Caches<'a> = [&'a RefCell<Buffer<u16>>; 2];

/// Where a slot's caches are: from a row of the windows' on, or the caches of the slot of full attention of an index.
#[derive(Clone, Copy)]
enum At {
    Window(usize),
    Full(usize),
}

impl Kv {
    /// The rows of each cache of full attention.
    fn full_rows(&self) -> Option<usize> {
        self.full.first().map(|&il| self.rows[il])
    }

    /// Slot `il`'s caches of K and V: the buffers they are in, and their elements in each.
    fn caches(&self, il: usize) -> std::result::Result<(Caches<'_>, Range<usize>), &'static str> {
        let rows = *self.rows.get(il).ok_or("a slot past the caches")?;
        match *self.at.get(il).ok_or("a slot past the caches")? {
            At::Window(row) => Ok((self.windows.each_ref(), row * KV..(row + rows) * KV)),
            At::Full(j) => Ok((self.fulls.get(j).ok_or("a slot past the caches")?.each_ref(), 0..rows * KV)),
        }
    }

    /// The caches that a visit of slot `il` works in, as [`caches`](Kv::caches) gives a slot's: of a sliding window,
    /// the ring that the visits share, where there is one.
    fn works(&self, il: usize) -> std::result::Result<(Caches<'_>, Range<usize>), &'static str> {
        match self.at.get(il) {
            Some(At::Window(_)) if self.wide > 0 => Ok((self.shared.each_ref(), 0..self.wide * KV)),
            _ => self.caches(il),
        }
    }

    /// Copies, by `cuda`, the rows of positions `at` of sliding window `il` to the ring that the visits share, or with
    /// `back` from it.
    fn share(&self, cuda: &Cuda, il: usize, at: Range<usize>, back: bool) -> Done {
        let (own, from) = self.caches(il)?;
        for (own, shared) in own.into_iter().zip(&self.shared) {
            let (mut own, mut shared) = (own.borrow_mut(), shared.borrow_mut());
            for (a, b, count) in moves(at.clone(), self.rows[il], self.wide) {
                let (a, b, len) = (from.start + a * KV, b * KV, count * KV);
                let (mut own, mut shared) = (own.part_mut(a..a + len)?, shared.part_mut(b..b + len)?);
                match back {
                    true => cuda.copy(&mut own, &shared)?,
                    false => cuda.copy(&mut shared, &own)?,
                }
            }
        }
        Ok(())
    }

    /// Makes the ring that the visits share one of `rows` rows, by `cuda`, or none.
    fn widen(&mut self, cuda: &Cuda, rows: usize) -> Result<()> {
        if self.wide != rows {
            for shared in &mut self.shared {
                *shared.get_mut() = cuda.alloc((rows * KV).max(1))?;
            }
            self.wide = rows;
        }
        Ok(())
    }

    /// Makes each sliding window's ring one of `cap` rows, by `cuda`, where it is not, with the `window` positions
    /// before `pos` in the rows they are at in the new, those that the tokens after read, and the others zero.
    fn rewindow(&mut self, cuda: &Cuda, cap: usize, pos: usize, window: usize) -> Result<()> {
        let windows: Vec<usize> = (0..self.at.len()).filter(|&il| matches!(self.at[il], At::Window(_))).collect();
        let Some(&old) = windows.first().map(|&il| &self.rows[il]).filter(|&&old| old != cap) else {
            return Ok(());
        };
        for buffer in &mut self.windows {
            let (mut new, buffer) = (cuda.alloc::<u16>(windows.len() * cap * KV)?, buffer.get_mut());
            for (k, &il) in windows.iter().enumerate() {
                let At::Window(from) = self.at[il] else { continue };
                for (was, to, count) in moves(pos.saturating_sub(window)..pos, old, cap) {
                    let (was, to) = (from + was, k * cap + to);
                    let to = new.part_mut(to * KV..(to + count) * KV)?;
                    let from = buffer.part(was * KV..(was + count) * KV)?;
                    cuda.copy(&mut { to }, &from)?;
                }
            }
            *buffer = new;
        }
        for (k, &il) in windows.iter().enumerate() {
            (self.rows[il], self.at[il]) = (cap, At::Window(k * cap));
        }
        Ok(())
    }

    /// Makes each cache of full attention one of `rows` rows, by `cuda`, with its first `used` positions in the rows
    /// they are at in the new, and the others zero: a cache at a time, so that the memory it takes beside the new rows
    /// is one cache's old rows.
    fn resize(&mut self, cuda: &Cuda, rows: usize, used: usize) -> Result<()> {
        for (&il, caches) in self.full.iter().zip(&mut self.fulls) {
            let old = self.rows[il];
            for cache in caches {
                let mut new = cuda.alloc::<u16>(rows * KV)?;
                if used > 0 {
                    let to = new.part_mut((rows - used) * KV..rows * KV)?;
                    let from = cache.get_mut();
                    let from = from.part((old - used) * KV..old * KV)?;
                    cuda.copy(&mut { to }, &from)?;
                }
                *cache.get_mut() = new;
            }
            self.rows[il] = rows;
        }
        Ok(())
    }
}

/// The most items of 32 pairs of a token and an expert that a batch of `batch` tokens gives the GPU's cache: of each
/// expert, its pairs in 32s, and one less than full.
fn most_items(batch: usize) -> usize {
    USED * batch / 32 + crate::shape::EXPERTS
}

/// What the engine saves of a sequence, to come back to: at the end of a prompt the rings of the convolutions and the
/// sliding windows' rows, which [`Memory::windows`] copies, at a checkpoint the rings alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Saved {
    Prompt,
    Checkpoint,
}

/// Writes to graph `g` a copy at `gpu`, by `cuda`, of part `from` of memory `a` to part `to` of `b`.
macro_rules! copy {
    ($g:expr, $gpu:expr, $cuda:expr, $a:expr, $from:expr, $b:expr, $to:expr) => {{
        let c = $cuda.clone();
        $gpu.call($g, ($a.part($from), $b.part_mut($to)), move |(f, mut t)| c.copy(&mut t, &f));
    }};
}

/// The step's memory, of a step of a batch's most tokens: the GPU's buffers, and what the host has. Of a step of fewer,
/// the first rows.
pub struct Memory {
    /// The most tokens of a step, which the sliding windows' rings have room for after their window.
    batch: usize,
    /// The most tokens of a step of any batch that the memory is made for again.
    most: usize,
    /// The most tokens of a step that a sliding window's ring has room for past its window.
    narrow: usize,
    stack: Mem<Buffer<f32>>,
    prelude: Mem<Buffer<f32>>,
    bank: Mem<Buffer<f32>>,
    /// A visit's rows of `[t][n]`, as [`Row`] lays them: the mixes of the attention's inputs, the inputs after their
    /// controllers, the experts' too, and the messages of the pass before, in whose place the q, k and v inputs normed
    /// go once the attention's controllers are done; and in the place of all, the experts' outputs, `y`, BF16, a row
    /// a pair of a token and an expert. Then the inverses of the rms of the rows that [`mix`] writes, of the messages,
    /// the attention's inputs, the experts' input and the output, `[9][t]`, as [`Inv`] lays them, which the controllers
    /// take; the gates of 3 controllers, `[3][t][64]`, or their 8 sums of tokens each alone, `[3][8][t][64]`.
    ///
    /// The memory that a visit's calls are done with is that of others after: the attention's is the experts', in five
    /// buffers each of a part of each, and the output's mix goes where the attention's projection was. Of a step of
    /// 4096 tokens, buffers of their own would take some 330 MB more, of the cache of experts.
    ins_y: Mem<Buffer<f32>>,
    inv: Mem<Buffer<f32>>,
    gates: Mem<Buffer<f32>>,
    /// The inputs of the projections and the rows of one, as `kernite_dense::packed` packs them, and their scales.
    x_panels: (Mem<Buffer<u32>>, Mem<Buffer<f32>>),
    w_panels: (Mem<Buffer<u32>>, Mem<Buffer<f32>>),
    /// The projections of the q, k and v inputs, `[t][rows]`: of a batch, those of k and v
    /// after the 3 rows of their convolutions' rings, and before a row that `kv_batch`'s bound of the taps reaches; of
    /// a token, all three in `qproj_act`, one after another, as the layer's `qkv` has their rows. The experts after
    /// have their activations in `qproj_act`, BF16.
    qproj_act: Mem<Buffer<f32>>,
    kproj: Mem<Buffer<f32>>,
    vproj: Mem<Buffer<f32>>,
    /// What a full-attention layer's clips are times, of each position of a sequence, and a sliding window's, 1s.
    taus: Mem<Buffer<f32>>,
    ones: Mem<Buffer<f32>>,
    /// The queries and relative states clipped; of tokens each alone, the scores of each tile of 16 positions of their
    /// keys, `[tiles][8][R][16]`, of the most `tiles` of a launch, `R` 3 of a token and 24 of more; and the attention's
    /// output, `[t][3072]`, and its projection, `[t][n]`, which the experts' sums take after it, before their short
    /// convolution, and the output's mix at the end. The experts after have their input mixed, `ffn`, in `q_ffn`, and
    /// normed, `xn`, in `att_xn`.
    q_ffn: Mem<Buffer<f32>>,
    r: Mem<Buffer<f32>>,
    scores: Mem<Buffer<f32>>,
    tiles: usize,
    att_xn: Mem<Buffer<f32>>,
    a: Mem<Buffer<f32>>,
    /// The router's logits, the experts, their weights and their slots of the cache, `[t][8]`; the cache's experts'
    /// activations and outputs, of a token `[8][nff]` and `[8][n]`, and of a batch of its pairs' rows, `[pairs][nff]`
    /// and `[pairs][n]`, are in `qproj_act` and `ins_y`.
    logits_r: Mem<Buffer<f32>>,
    ids: Mem<Buffer<u32>>,
    wts: Mem<Buffer<f32>>,
    places: Mem<Buffer<u32>>,
    /// The rows that the GPU's experts multiply, quantized, [`quantize`]: the tokens' inputs, once a visit, and the
    /// pairs' activations, of a batch each round's.
    x_q: Quantized,
    act_q: Quantized,
    /// A batch's items of the cache's experts and of those that the GPU streams, and the rows that each expert's pairs
    /// take, which the host writes, as [`group`] gives them, on the GPU and as the host has them; how many pairs of
    /// each expert have taken one, the token of each row, and the row of each pair of a token, as the GPU gives them;
    /// and how many items, of the cache and then of each round of the stream.
    items: Mem<Buffer<u32>>,
    seats: Mem<Buffer<u32>>,
    items_host: Mem<Common<u32>>,
    seats_host: Mem<Common<u32>>,
    taken: Mem<Buffer<u32>>,
    toks: Mem<Buffer<u32>>,
    rows: Mem<Buffer<u32>>,
    count: Mem<[u32]>,
    /// Of each expert, its place among those that the GPU streams for a batch, or [`NONE`]; and the counts of items
    /// of each round of them, after the cache's in `count`.
    stream_of: Mem<[u32]>,
    /// The experts whose copies [`Stream::prefetch`](stream::Stream::prefetch) began for a visit's batch, in order,
    /// [`NONE`] past them.
    guess: Mem<[u32]>,
    /// The logits.
    logits: Mem<Buffer<f32>>,
    /// Of a step that screens the vocabulary head by its sketch, as [`screened_head`] does: each token's input in two
    /// parts of 8 bits, `[ALONE][n / 8][4]`, and their scales and norm, `[ALONE][4]`; each token's bounds of the logits
    /// of each tile of 16 rows, `[ALONE][tiles]` each; which tiles any token's most likely may be in, or of a step that
    /// draws, which each token's draw may, `[ALONE][tiles]`; and of such a step, the bounds of the tokens' greatest
    /// keys that `limit_drawn` gives `drawn`, `[ALONE]`.
    screen_x: Mem<Buffer<u32>>,
    screen_s: Mem<Buffer<f32>>,
    screen_lo: Mem<Buffer<f32>>,
    screen_hi: Mem<Buffer<f32>>,
    keep: Mem<Buffer<u32>>,
    screen_k: Mem<Buffer<f32>>,
    /// The taps of a drafter, `[targets][tokens][n]`: of a visit of `tapped`, its input, the stream as it starts; of
    /// the visits' count, the output normed. No taps where it is empty.
    taps: Mem<Buffer<f32>>,
    tapped: Vec<usize>,
    /// The caches of K and V, which only the engine has between steps; the rings of the short convolutions of K, and of
    /// V, `[slots][1024][4]`, and of the attention's output and the experts', `[slots][2][n][4]`.
    kv: Rc<Kv>,
    /// The slots of a sliding window.
    swa: Vec<usize>,
    rings_k: Mem<Buffer<f32>>,
    rings_v: Mem<Buffer<f32>>,
    rings_n: Mem<Buffer<f32>>,
    /// Of a step of tokens each alone, the rings after each of its tokens, `[ALONE][.]` as `rings_k`, `rings_v` and
    /// `rings_n` each, which the sequence goes back to where it keeps the first tokens of a step alone, as it does a
    /// drafter's guesses that the model would have made; where there is no drafter, of K's and V's, a ring's alone,
    /// and of the others', none. Where they are kept, a step of tokens each alone has its rings of the others from
    /// them at its end.
    hist_k: Mem<Buffer<f32>>,
    hist_v: Mem<Buffer<f32>>,
    hist_n: Mem<Buffer<f32>>,
    /// Of a drafter's cycle, which the first node writes: of its step's tokens, how many the sequence keeps, how many
    /// there are, and the token after those kept; that token's embedding. And the drafter's guesses after it, and how
    /// sure it is of each.
    pub kept: Mem<[u32]>,
    anchor: Mem<Common<f32>>,
    pub picks: Mem<Common<u32>>,
    pub sure: Mem<Common<f32>>,
    /// The tokens, the first one's position, and what the host wants of the last one, as [`Want`] numbers it, with the
    /// bits of a draw's scale and least share, which the host writes before a run; and of a draw, the bits of the two
    /// numbers that each token from the next on is drawn by, `[DRAWS][2]`, as [`drawn`](ik_gpu::sample::kernels) takes
    /// them.
    pub token: Mem<[u32]>,
    pub pos: Mem<[u32]>,
    pub want: Mem<[u32]>,
    pub draws: Mem<Common<u32>>,
    /// What is saved of the sequence, as [`Saved`] numbers them: the rings, and the sliding windows' rows at the end of
    /// the prompt, `[slots of a window][2][window][1024]`.
    saved_kv: [Mem<Common<f32>>; 2],
    saved_n: [Mem<Common<f32>>; 2],
    windows: Mem<Common<u16>>,
    /// The tokens' embeddings, which a node's thread writes; what the nodes are given of the experts' input, the
    /// tokens' inputs normed, the experts and their weights; the activations of the nodes' pairs of their picks, each
    /// node's `[picks][its pairs]` after the parts of the nodes before; the nodes' outputs of their picks, each node's
    /// `[picks][its rows]`, `[nodes][t 8][n / nodes]`, BF16, and the slot of each pick there, `[t][8]`, none where the
    /// GPU has it; and the logits, `[vocab]`.
    embedded: Mem<Common<f32>>,
    xn_host: Mem<Common<f32>>,
    ids_host: Mem<Common<u32>>,
    wts_host: Mem<Common<f32>>,
    acts: Mem<[f32]>,
    cpu: Mem<Common<u16>>,
    picks_host: Mem<Common<u32>>,
    pub logits_host: Mem<Common<f32>>,
    /// The last token's output normed, which the nodes' rows of the vocabulary head take, and their logits.
    pub head_x: Mem<Common<f32>>,
    head_y: Mem<Common<f32>>,
    /// The attention's inputs normed, which the nodes' q, k and v projections take, and their products.
    normed_host: Mem<Common<f32>>,
    q_host: Mem<Common<f32>>,
    k_host: Mem<Common<f32>>,
    v_host: Mem<Common<f32>>,
    /// The attention's output, which the nodes' output projections take, and their products.
    att_host: Mem<Common<f32>>,
    wo_host: Mem<Common<f32>>,
    /// The index of the greatest logit, of a step that wants it alone.
    pub best_host: Mem<Common<u32>>,
    /// Each node's room for its part of a batch's experts, which its calls of all the visits share, one at a time,
    /// and the seconds that its last [`Experts::up`] took.
    rooms: Vec<Arc<Mutex<(Room, f64)>>>,
    /// The positions that the nodes hold, where a sequence may be longer than the rings of full attention.
    far: Option<Far>,
}

/// Part `p` of `parts` of `count` things: as many as another, or one more.
fn share(count: usize, p: usize, parts: usize) -> Range<usize> {
    p * count / parts..(p + 1) * count / parts
}

/// The rows of node `p` of `nodes` of `rows`, a multiple of 16 at least as many as the nodes: as many groups of 16 as
/// another, or one more.
pub fn node_rows(rows: usize, p: usize, nodes: usize) -> Range<usize> {
    let groups = share(rows / 16, p, nodes);
    16 * groups.start..16 * groups.end
}

/// A buffer of the GPU's of `len` elements, one at least, all zero, in `g`.
fn buffer<T: Plain + 'static>(g: &mut G<impl Sized>, cuda: &Cuda, len: usize) -> Result<Mem<Buffer<T>>> {
    Ok(g.memory(cuda.alloc::<T>(len.max(1))?)?)
}

/// Memory of `len` elements, all zero, that the host and the GPU of `cuda` both reach, in `g`.
fn common<T: Plain + 'static>(g: &mut G<impl Sized>, cuda: &Cuda, len: usize) -> Result<Mem<Common<T>>> {
    Ok(g.memory(Common::<T>::new(Some(cuda), len.max(1))?)?)
}

/// What sizes the GPU's memory of a batch: [`Memory::batched`] gives it each buffer whose elements a batch's tokens
/// count, with as many as a batch has.
trait Size {
    /// A buffer, all zero.
    fn gpu<T: Plain + 'static>(&mut self, x: &mut Mem<Buffer<T>>, len: usize) -> Result<()>;
    /// A buffer of `values`.
    fn values(&mut self, x: &mut Mem<Buffer<f32>>, values: &[f32]) -> Result<()>;
}

/// Counts the bytes of the GPU's memory of a batch, of each buffer in whole granules of `granule`.
struct Count {
    bytes: usize,
    granule: usize,
}

impl Size for Count {
    fn gpu<T: Plain + 'static>(&mut self, _: &mut Mem<Buffer<T>>, len: usize) -> Result<()> {
        self.bytes += (len.max(1) * size_of::<T>()).next_multiple_of(self.granule);
        Ok(())
    }

    fn values(&mut self, _: &mut Mem<Buffer<f32>>, values: &[f32]) -> Result<()> {
        self.bytes += (values.len().max(1) * size_of::<f32>()).next_multiple_of(self.granule);
        Ok(())
    }
}

/// Frees the memory of a batch in `g`, by `cuda`, before [`Make`] makes it again: a buffer of one element in the place
/// of each, so that the memory of the new and the old is never taken at once.
struct Empty<'a, E> {
    g: &'a mut G<E>,
    cuda: &'a Cuda,
}

impl<E> Size for Empty<'_, E> {
    fn gpu<T: Plain + 'static>(&mut self, x: &mut Mem<Buffer<T>>, _: usize) -> Result<()> {
        Ok(self.g.replace(x, self.cuda.alloc::<T>(1)?)?)
    }

    fn values(&mut self, x: &mut Mem<Buffer<f32>>, _: &[f32]) -> Result<()> {
        Ok(self.g.replace(x, self.cuda.upload(&[1.0])?)?)
    }
}

/// Makes the memory of a batch in `g`, by `cuda`, in the place of each memory there was.
struct Make<'a, E> {
    g: &'a mut G<E>,
    cuda: &'a Cuda,
}

impl<E> Size for Make<'_, E> {
    fn gpu<T: Plain + 'static>(&mut self, x: &mut Mem<Buffer<T>>, len: usize) -> Result<()> {
        Ok(self.g.replace(x, self.cuda.alloc::<T>(len.max(1))?)?)
    }

    fn values(&mut self, x: &mut Mem<Buffer<f32>>, values: &[f32]) -> Result<()> {
        Ok(self.g.replace(x, self.cuda.upload(values)?)?)
    }
}

/// Of K's, V's and the others' rings, each.
type Three<T> = (T, T, T);

/// The rings of `rings`, of K, V and the others, as they were after the `kept` first tokens of a step of tokens each
/// alone, of their history `hists`, `[ALONE][.]` each, of `lens`' floats of K's and V's, and of the others'.
fn back_to(
    c: &Cuda,
    (hk, hv, hn): &Three<Part<&Buffer<f32>>>,
    (rk, rv, rn): &mut Three<Part<&mut Buffer<f32>>>,
    kept: usize,
    (lk, ln): (usize, usize),
) -> Done {
    let at = |len: usize| (kept - 1) * len..kept * len;
    c.copy(rk, &hk.part(at(lk))?)?;
    c.copy(rv, &hv.part(at(lk))?)?;
    c.copy(rn, &hn.part(at(ln))?)?;
    Ok(())
}

impl Memory {
    /// The memory of steps of `batch` tokens at most, in `g`, for a model of `hp` and `w`, sequences of `ctx` tokens at
    /// most, and `nodes` nodes; whose GPU's buffers [`rebatch`](Memory::rebatch) makes again for batches of `most`
    /// tokens at most, and the rest of which has room for those.
    #[allow(clippy::too_many_arguments)]
    pub fn new<E>(
        g: &mut G<E>,
        hp: &Hp,
        cuda: &Cuda,
        w: &Weights,
        ctx: usize,
        nodes: usize,
        (batch, most): (usize, usize),
    ) -> Result<Memory> {
        let n = hp.n_embd;
        let sixteens = |b: usize| b > 0 && b.is_multiple_of(16);
        if batch > most || !sixteens(batch) || !sixteens(most) || most + QUERIES > w.pad {
            return Err(format!(
                "batches of {batch} to {most} tokens; the engine takes multiples of 16, {} at most",
                w.pad - QUERIES
            )
            .into());
        }
        let f = |g: &mut G<E>, len: usize| buffer::<f32>(g, cuda, len);
        let slots = hp.n_slots();
        let swa_of = |il: usize| {
            let st = hp.schedule().into_iter().find(|st| st.il == il);
            st.is_none_or(|st| hp.is_swa[st.ip])
        };
        // A full-attention slot's caches start with the rows of a batch, and a partial's room is for those of `ctx`, or
        // of as many as the GPU's free memory holds the caches of, where fewer.
        let full_slots = (0..slots).filter(|&il| !swa_of(il)).count();
        let holds = cuda.memory()?.0 / (2 * full_slots.max(1) * KV * size_of::<u16>());
        let taus = g.memory(cuda.upload(&(0..ctx).map(|p| hp.tau(p)).collect::<Vec<_>>())?)?;
        let ctx = ctx.min(holds);
        let (mut swa, mut fulls, mut rows_of, mut at, mut full) = (vec![], vec![], vec![], vec![], vec![]);
        // A window's ring has room for a batch's tokens after the window, and the scores of tokens each alone for the
        // tiles of the most rows of a ring, a full slot's as many as it grows to.
        let (window, mut tiles) = (ring(hp, batch), 1);
        for il in 0..slots {
            let (rows, most) = match swa_of(il) {
                true => {
                    at.push(At::Window(swa.len() * window));
                    swa.push(il);
                    (window, ring(hp, most))
                }
                false => {
                    let cache = || cuda.alloc::<u16>(full_rows(batch, ctx) * KV).map(RefCell::new);
                    at.push(At::Full(fulls.len()));
                    fulls.push([cache()?, cache()?]);
                    full.push(il);
                    (full_rows(batch, ctx), ctx + QUERIES)
                }
            };
            rows_of.push(rows);
            tiles = tiles.max(most.next_multiple_of(1024) / 16 + 1);
        }
        let windows = || cuda.alloc::<u16>(swa.len() * window * KV).map(RefCell::new);
        let shared = || cuda.alloc::<u16>(1).map(RefCell::new);
        let kv = Kv {
            windows: [windows()?, windows()?],
            shared: [shared()?, shared()?],
            wide: 0,
            fulls,
            rows: rows_of,
            at,
            full,
        };
        let (nh, b) = (HEADS * HEAD, most);
        let qrows = w.layers.first().map_or(1, |l| l.q.rows);
        let kvrows = w.layers.iter().map(|l| l.k.rows.max(l.v.rows)).max().unwrap_or(KV);
        // The GPU's buffers of a batch, which `rebatch` makes for steps of `batch` tokens.
        let (gf, gu) = (|g: &mut G<E>| f(g, 1), |g: &mut G<E>| buffer::<u32>(g, cuda, 1));
        let mut memory = Memory {
            batch: 0,
            most,
            narrow: batch,
            stack: gf(g)?,
            prelude: gf(g)?,
            bank: gf(g)?,
            ins_y: gf(g)?,
            inv: gf(g)?,
            gates: gf(g)?,
            x_panels: (gu(g)?, gf(g)?),
            w_panels: (gu(g)?, gf(g)?),
            qproj_act: gf(g)?,
            kproj: gf(g)?,
            vproj: gf(g)?,
            taus,
            ones: gf(g)?,
            q_ffn: gf(g)?,
            r: gf(g)?,
            scores: f(g, tiles * 384)?,
            tiles,
            att_xn: gf(g)?,
            a: gf(g)?,
            logits_r: gf(g)?,
            ids: gu(g)?,
            wts: gf(g)?,
            places: gu(g)?,
            x_q: (gu(g)?, gu(g)?, gf(g)?),
            act_q: (gu(g)?, gu(g)?, gf(g)?),
            items: gu(g)?,
            toks: gu(g)?,
            rows: gu(g)?,
            items_host: common(g, cuda, 2 * most_items(b))?,
            seats_host: common(g, cuda, 2 * EXPERTS)?,
            seats: buffer(g, cuda, 2 * EXPERTS)?,
            taken: buffer(g, cuda, EXPERTS)?,
            count: g.memory(vec![0u32; 1 + crate::shape::EXPERTS])?,
            stream_of: g.memory(vec![NONE; crate::shape::EXPERTS])?,
            guess: g.memory(vec![NONE; (stream::STAGES - 1) * stream::ROUND])?,
            taps: gf(g)?,
            tapped: vec![],
            logits: f(g, ALONE * hp.n_vocab_padded)?,
            screen_x: buffer(g, cuda, ALONE * 2 * n / 4)?,
            screen_s: f(g, ALONE * 4)?,
            screen_lo: f(g, ALONE * hp.n_vocab_padded / 16)?,
            screen_hi: f(g, ALONE * hp.n_vocab_padded / 16)?,
            screen_k: f(g, ALONE)?,
            keep: buffer(g, cuda, ALONE * hp.n_vocab_padded / 16)?,
            kv: Rc::new(kv),
            rings_k: f(g, slots * KV * 4)?,
            rings_v: f(g, slots * KV * 4)?,
            rings_n: f(g, slots * 2 * n * 4)?,
            hist_k: f(g, KV * 4)?,
            hist_v: f(g, KV * 4)?,
            hist_n: f(g, 1)?,
            kept: g.memory(vec![0u32; 3])?,
            anchor: common(g, cuda, n)?,
            picks: common(g, cuda, ALONE)?,
            sure: common(g, cuda, ALONE)?,
            token: g.memory(vec![0u32; b])?,
            pos: g.memory(vec![0u32])?,
            want: g.memory(vec![1u32, 0, 0])?,
            draws: common(g, cuda, 2 * DRAWS)?,
            saved_kv: [common(g, cuda, slots * 2 * KV * 4)?, common(g, cuda, slots * 2 * KV * 4)?],
            saved_n: [common(g, cuda, slots * 2 * n * 4)?, common(g, cuda, slots * 2 * n * 4)?],
            windows: common(g, cuda, swa.len() * 2 * hp.n_swa * KV)?,
            swa,
            embedded: common(g, cuda, b * n)?,
            xn_host: common(g, cuda, b * n)?,
            ids_host: common(g, cuda, b * USED)?,
            wts_host: common(g, cuda, b * USED)?,
            acts: g.memory(vec![0.0f32; b * USED * hp.n_ff_exp])?,
            cpu: common(g, cuda, b * USED * n)?,
            picks_host: common(g, cuda, b * USED)?,
            logits_host: common(g, cuda, ALONE * hp.n_vocab_padded)?,
            head_x: common(g, cuda, n)?,
            head_y: common(g, cuda, hp.n_vocab_padded)?,
            normed_host: common(g, cuda, 3 * b * n)?,
            q_host: common(g, cuda, b * qrows)?,
            k_host: common(g, cuda, b * kvrows)?,
            v_host: common(g, cuda, b * kvrows)?,
            att_host: common(g, cuda, b * nh)?,
            wo_host: common(g, cuda, b * n)?,
            best_host: common(g, cuda, ALONE)?,
            rooms: (0..nodes).map(|_| Arc::default()).collect(),
            far: None,
        };
        memory.batched(&mut Make { g, cuda }, hp, w, batch)?;
        memory.batch = batch;
        Ok(memory)
    }

    /// Gives `size` each of the GPU's buffers whose elements the tokens of a batch count, with as many as a batch of
    /// `b` has, for a model of `hp` and `w`.
    fn batched(&mut self, size: &mut impl Size, hp: &Hp, w: &Weights, b: usize) -> Result<()> {
        let (n, nff, nh) = (hp.n_embd, hp.n_ff_exp, HEADS * HEAD);
        let (each, rows, _) = visits(hp)?;
        let bank = each.iter().map(|v| v.bank).max().unwrap_or(0).max(1);
        let qrows = w.layers.first().map_or(1, |l| l.q.rows);
        let kvrows = w.layers.iter().map(|l| l.k.rows.max(l.v.rows)).max().unwrap_or(KV);
        let qkv = w.layers.iter().map(|l| l.qkv.rows).max().unwrap_or(0);
        // The panels of a batch's inputs, or of three each of tokens each alone, and of the rows of the largest part.
        let largest = |a: (usize, usize), b: (usize, usize)| (a.0.max(b.0), a.1.max(b.1));
        let inputs = b.max(3 * ALONE);
        let x_panels = largest(panels(inputs, n), panels(inputs, nh));
        let w_panels = if b > FEW { largest(panels(qrows.max(kvrows), n), panels(n, nh)) } else { (0, 0) };
        // The rows of a batch's pairs, or of tokens' each alone; and quantized, the words of codes and of scales that
        // as many values take in the wider format.
        let pairs = 32 * most_items(b);
        let rows_of = pairs.max(USED * b.min(ALONE));
        let quantized = |values: usize| (values / 4, values / 32);
        let ((xc, xs), (ac, a_s)) = (quantized(b * n), quantized(rows_of * nff));
        let floats = [
            (&mut self.stack, rows * b * n),
            (&mut self.prelude, b * n),
            (&mut self.bank, bank * b * n),
            (&mut self.ins_y, (Row::ALL[0] * b).max(Row::ALL[1] * b.min(ALONE)).max(rows_of / 2) * n),
            (&mut self.inv, Inv::ROWS * b),
            (&mut self.gates, 3 * b.max(8 * b.min(ALONE)) * GATES),
            (&mut self.x_panels.1, x_panels.1),
            (&mut self.w_panels.1, w_panels.1),
            (&mut self.qproj_act, (b * qrows).max(b.min(ALONE) * qkv).max(rows_of * nff / 2)),
            (&mut self.kproj, (b + 4) * kvrows),
            (&mut self.vproj, (b + 4) * kvrows),
            (&mut self.q_ffn, b * nh.max(n)),
            (&mut self.r, b * HEADS * REL),
            (&mut self.att_xn, b * nh.max(n)),
            (&mut self.a, b * n),
            (&mut self.logits_r, b * hp.n_expert),
            (&mut self.wts, b * USED),
            (&mut self.x_q.2, b),
            (&mut self.act_q.2, rows_of),
            (&mut self.taps, self.tapped.len() * b * n),
        ];
        for (x, len) in floats {
            size.gpu(x, len)?;
        }
        let words = [
            (&mut self.ids, b * USED),
            (&mut self.places, b * USED),
            (&mut self.x_q.0, xc),
            (&mut self.x_q.1, xs),
            (&mut self.act_q.0, ac),
            (&mut self.act_q.1, a_s),
            (&mut self.items, 2 * most_items(b)),
            (&mut self.x_panels.0, x_panels.0),
            (&mut self.w_panels.0, w_panels.0),
            (&mut self.toks, pairs),
            (&mut self.rows, b * USED),
        ];
        for (x, len) in words {
            size.gpu(x, len)?;
        }
        size.values(&mut self.ones, &vec![1.0; b])
    }

    /// Makes the memory again for steps of `b` tokens at most, of the model of `hp` and `w`, in `g`, by `cuda`, after
    /// `pos` positions of a sequence: a multiple of 16, as many as the memory was made for at most. It drops the
    /// calls of each page of the graph, which reach the memory there was.
    #[allow(clippy::too_many_arguments)]
    pub fn rebatch<E>(&mut self, g: &mut G<E>, cuda: &Cuda, hp: &Hp, w: &Weights, b: usize, pos: usize) -> Result<()> {
        if b == 0 || !b.is_multiple_of(16) || b > self.most || self.far.is_some() && b != self.batch {
            return Err(format!("batches of {b} tokens; the memory was made for {} at most", self.most).into());
        }
        g.clear_pages();
        self.batched(&mut Empty { g, cuda }, hp, w, b)?;
        let (own, wide) = rings(hp, b, self.narrow);
        let kv = Rc::get_mut(&mut self.kv).ok_or("the graph has calls that hold the caches of K and V")?;
        kv.widen(cuda, wide)?;
        kv.rewindow(cuda, own, pos, hp.n_swa)?;
        self.batched(&mut Make { g, cuda }, hp, w, b)?;
        self.batch = b;
        Ok(())
    }

    /// The bytes of the GPU's memory of a batch of `b` tokens, of the model of `hp` and `w`, of each buffer in whole
    /// granules of `granule`: its buffers, and the sliding windows' rings.
    pub fn bytes(&mut self, hp: &Hp, w: &Weights, b: usize, granule: usize) -> Result<usize> {
        let mut count = Count { bytes: 0, granule };
        self.batched(&mut count, hp, w, b)?;
        let (own, wide) = rings(hp, b, self.narrow);
        let bytes = |rows: usize| (rows * KV * size_of::<u16>()).next_multiple_of(granule);
        Ok(count.bytes + 2 * (bytes(self.swa.len() * own) + bytes(wide)))
    }

    /// Makes the nodes hold the positions of the slots of full attention of sequences of `ctx` at most, in `g`, by
    /// `cuda`, in the memory of each of `nodes`, of rings of `rows` rows at most and windows of `window` positions: the GPU's rings hold the window of each token, and the nodes all positions. This
    /// thread makes each node's memory on a CPU of the node's, and goes back to CPU `home` after, or to any.
    #[allow(clippy::too_many_arguments)]
    pub fn far<E>(
        &mut self,
        g: &mut G<E>,
        cuda: &Cuda,
        nodes: &[kernite_graph_engine::Node],
        (ctx, rows, window): (usize, usize, usize),
        home: Option<usize>,
    ) -> Result<()> {
        let (fulls, batch) = (self.kv.full.len(), self.batch);
        self.far = Some(Far::new(g, cuda, nodes, fulls, batch, (ctx, rows, window), home)?);
        Ok(())
    }

    /// Where the nodes hold the positions, the most rows of a ring of full attention.
    pub fn ring(&self) -> Option<usize> {
        self.far.as_ref().map(|far| far.layout.rows)
    }

    /// The rows of each sliding window's cache, where the model has them.
    pub fn window_rows(&self) -> Option<usize> {
        let kv = &self.kv;
        (0..kv.at.len()).find(|&il| matches!(kv.at[il], At::Window(_))).map(|il| kv.rows[il])
    }

    /// The most tokens of a step.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Has the steps write the taps of `targets`, as a drafter's context takes them: of a visit, its input; of the
    /// visits' count, the output normed. It makes the memory of a batch again, of the model of `hp` and `w`, in `g`,
    /// by `cuda`, which drops the calls of each page of the graph.
    pub fn tap<E>(&mut self, g: &mut G<E>, cuda: &Cuda, hp: &Hp, w: &Weights, targets: &[usize]) -> Result<()> {
        let count = visits(hp)?.0.len();
        if let Some(&far) = targets.iter().find(|&&t| t > count) {
            return Err(format!("a tap of visit {far}, of {count} visits").into());
        }
        g.clear_pages();
        self.tapped = targets.to_vec();
        self.batched(&mut Make { g, cuda }, hp, w, self.batch)
    }

    /// Makes room in `g`, by `cuda`, for the scores of the attention of [`ALONE`] tokens each alone, where it has
    /// none: it drops the calls of each page of the graph then.
    pub fn alone<E>(&mut self, g: &mut G<E>, cuda: &Cuda) -> Result<()> {
        let scores = self.tiles * 3072;
        if self.scores.len() >= scores {
            return Ok(());
        }
        g.clear_pages();
        Make { g, cuda }.gpu(&mut self.scores, scores)
    }

    /// Makes room for a drafter's cycles in `g`, by `cuda`: of each ring, its history after each token of a step of
    /// tokens each alone, and the partials of the tokens, as [`alone`](Memory::alone) makes it. It drops the calls of
    /// each page of the graph.
    pub fn draft<E>(&mut self, g: &mut G<E>, cuda: &Cuda) -> Result<()> {
        self.alone(g, cuda)?;
        g.clear_pages();
        let (lk, ln) = (self.rings_k.len(), self.rings_n.len());
        let make = &mut Make { g, cuda };
        make.gpu(&mut self.hist_k, ALONE * lk)?;
        make.gpu(&mut self.hist_v, ALONE * lk)?;
        make.gpu(&mut self.hist_n, ALONE * ln)
    }

    /// Whether the steps of tokens each alone keep the rings after each token, as a drafter's cycles take them.
    fn drafts(&self) -> bool {
        self.hist_n.len() >= ALONE * self.rings_n.len()
    }

    /// Writes to `g` the GPU's copy at `gpu` of the rings as they were after the `kept` first tokens of the last step
    /// of tokens each alone, 1 at least, of [`draft`](Memory::draft)'s history: in a run of its own.
    pub fn rewind<'e>(&mut self, g: &mut W<'e>, given: &'e Given, gpu: QueuePlace<Gpu>, kept: usize) -> Result<()> {
        let c = &given.cuda;
        if kept == 0 || kept > ALONE || !self.drafts() {
            return Err(format!("the rings after {kept} tokens of a step, of none kept").into());
        }
        let lens = (self.rings_k.len(), self.rings_n.len());
        let hists = (&self.hist_k, &self.hist_v, &self.hist_n);
        let rings = (&mut self.rings_k, &mut self.rings_v, &mut self.rings_n);
        gpu.call(g, (hists, rings), move |(hists, mut rings)| back_to(c, &hists, &mut rings, kept, lens));
        Ok(())
    }

    /// The taps of the last step's `t` tokens, as [`tap`](Memory::tap) has the steps write them, `[targets][t][n]`, by
    /// a run of its own of the page that `g` is at, on `gpu`.
    pub fn taps(&self, g: &mut G, gpu: QueuePlace<Gpu>, n: usize, t: usize) -> Result<Vec<f32>> {
        let out = Arc::new(Mutex::new(vec![]));
        let to = out.clone();
        let len = self.tapped.len() * t * n;
        g.clear();
        gpu.call(g, self.taps.part(..len), move |taps| -> Done {
            *to.lock().map_err(|_| "a lock that a thread let go of in a panic")? = taps.read()?;
            Ok(())
        });
        g.run()?;
        g.clear();
        let taps = out.lock().map_err(|_| "a lock that a thread let go of in a panic")?.clone();
        Ok(taps)
    }

    /// The most tokens of a step of any batch that [`rebatch`](Memory::rebatch) makes the memory for.
    pub fn most(&self) -> usize {
        self.most
    }

    /// The rows of each cache of full attention, where there is one: the sequence it holds, and the [`QUERIES`]
    /// positions after it, at most.
    pub fn rows(&self) -> Option<usize> {
        self.kv.full_rows()
    }

    /// The longest sequence whose caches of full attention grow, as [`full_rows`] has them grow, within `bytes` of
    /// memory more than they have now: the last growth takes its rows beside a cache's old ones, as [`growth`] has it.
    ///
    /// [`growth`]: Memory::growth
    pub fn longest(&self, bytes: usize) -> usize {
        let (caches, old) = (2 * self.kv.full.len(), self.kv.full_rows().unwrap_or(0));
        if caches == 0 {
            return usize::MAX;
        }
        let rows = (bytes / (KV * size_of::<u16>())).saturating_sub(old) / caches + old;
        (rows / 1024 * 1024).saturating_sub(QUERIES)
    }

    /// The bytes of the GPU's memory that making the caches of full attention `rows` rows each takes while they are
    /// made: the rows they gain, and a cache's old rows beside its new.
    pub fn growth(&self, rows: usize) -> usize {
        let (caches, old) = (2 * self.kv.full.len(), self.kv.full_rows().unwrap_or(0));
        (caches * rows.saturating_sub(old) + old) * KV * size_of::<u16>()
    }

    /// Makes the caches of full attention `rows` rows each, by `cuda`, with the sequence's first `used` positions as
    /// they were. The graph has no calls: they would have its caches of before.
    pub fn resize(&mut self, cuda: &Cuda, rows: usize, used: usize) -> Result<()> {
        let kv = Rc::get_mut(&mut self.kv).ok_or("the graph has calls that hold the caches of K and V")?;
        kv.resize(cuda, rows, used)
    }
}

/// The tokens whose draws' numbers a step has: of a drafter's cycle, those of its [`ALONE`] tokens at most, and after
/// the last of them that the sequence keeps, those of its next guesses.
pub const DRAWS: usize = 2 * ALONE;

/// What the host wants of the last token of a step, which it writes in [`Memory::want`] as this numbers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// Nothing: of a step of a prompt but its last.
    Nothing,
    /// The logits, in [`Memory::logits_host`].
    Logits,
    /// The index of the greatest logit, the most likely token, in [`Memory::best_host`], and not the logits.
    Best,
    /// A token drawn of the logits, as [`Memory::want`] and [`Memory::draws`] have the draw, in
    /// [`Memory::best_host`], and not the logits.
    Sample,
}

/// What a call gives the graph.
type Done = std::result::Result<(), kernite_graph::AnyError>;

/// The engine's graph, which holds `E`: what its calls use, the [`Given`], once it has it.
pub type G<E = Given> = Graph<'static, Gpu, E>;

/// The engine's graph as [`Graph::write`] lends it, whose calls borrow the [`Given`], `&'e`.
pub type W<'e> = Writing<'e, 'static, Gpu, Given>;

/// The rows of [`Memory::ins_y`], `[t][n]` each, before the experts' outputs take their place: the controllers'
/// outputs, 3; the mixes of the attention's inputs, 3 or 1; and the messages of the pass before, 4. Of a batch, 3
/// inputs are from row 1 on, so that each controller's output takes the place of the input of the one before, in a
/// launch of its own; of tokens each alone, of a few rows, they are apart, for one launch.
struct Row;

impl Row {
    const CTL: usize = 0;
    /// The rows of a batch, and of tokens each alone.
    const ALL: [usize; 2] = [8, 10];

    /// The first of the attention's inputs, of which there are so many.
    fn ins(inputs: usize, alone: bool) -> usize {
        if inputs == 3 && !alone { 1 } else { 3 }
    }

    /// The first of the messages.
    fn msgs(alone: bool) -> usize {
        Row::ALL[usize::from(alone)] - 4
    }
}

/// Where an input of the attention is: the current stream, a row of `t` tokens of the stack, or a [`Row`] of the
/// visit's, a mix of the streams or a controller's output.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Input {
    Stack(usize),
    Own(usize),
}

/// Where controllers' inputs are, of each token: in so many mixes of the streams, a controller's each or one of all, or
/// the experts' input.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cur {
    Ins(usize),
    Ffn,
}

/// A token's three inputs, `inputs`, of `size` floats each, as one part of the stack or of the visit's rows, `own`, and
/// the floats from one to the next: one row where they are one, else three rows after another.
fn inputs_of<'a>(
    stack: &'a Mem<Buffer<f32>>,
    own: &'a Mem<Buffer<f32>>,
    size: usize,
    inputs: [Input; 3],
) -> Result<(Read<'a, Buffer<f32>>, usize)> {
    match inputs {
        [a, b, c] if a == b && b == c => Ok(match a {
            Input::Stack(row) => (stack.part(row * size..(row + 1) * size), 0),
            Input::Own(row) => (own.part(row * size..(row + 1) * size), 0),
        }),
        [Input::Own(a), Input::Own(b), Input::Own(c)] if b == a + 1 && c == a + 2 => {
            Ok((own.part(a * size..(c + 1) * size), size))
        }
        _ => Err("a token's inputs are neither one row nor three in a row".into()),
    }
}

/// Sets words of `x`, `[at, to]` each of `words`, `at` below `n`, by `set_words`, 8 at a time, after the work that the
/// queue was given before: with no copy, which waits behind the copies over the bus that run beside the kernels. Of a
/// drafted run of 1024 tokens, 32 copies of a few words waited over 100 us each, 46.7 ms in all.
pub(crate) fn set_words(k: &Kernels, x: &mut impl Writes<u32>, n: usize, words: &[[u32; 2]]) -> Done {
    for eight in words.chunks(8) {
        let mut p = [[u32::MAX, 0]; 8];
        p[..eight.len()].copy_from_slice(eight);
        let [[a0, t0], [a1, t1], [a2, t2], [a3, t3], [a4, t4], [a5, t5], [a6, t6], [a7, t7]] = p;
        let g = Grid::of([n.div_ceil(128), 1, 1], [128, 1, 1]);
        k.vector.set_words(g, x, n, a0, t0, a1, t1, a2, t2, a3, t3, a4, t4, a5, t5, a6, t6, a7, t7)?;
    }
    Ok(())
}

/// The rows of the inverses of the rms of a batch's rows that [`mix`] writes, `[ROWS][t]`, in `inv`.
struct Inv;

impl Inv {
    /// Of the messages, 4, those of the attention's inputs, 3 at most, the experts' input's and the output's.
    const MSGS: usize = 0;
    const INS: usize = 4;
    const FFN: usize = 7;
    const OUT: usize = 8;
    const ROWS: usize = 9;
}

/// `mix::<s>`, of `s` states, 1 to 6, of each of `tokens`; and with `inverses`, the inverse of the rms of each row it
/// writes into `inv`, as a batch's controllers take them.
#[allow(clippy::too_many_arguments)]
fn mix(
    k: &Kernels,
    s: usize,
    stack: &impl Reads<f32>,
    q: &impl Reads<f32>,
    (out, inv): (&mut impl Writes<f32>, &mut impl Writes<f32>),
    (n, eps): (usize, f32),
    queries: usize,
    (tokens, inverses): (usize, bool),
) -> Done {
    if n > 2304 {
        return Err(format!("a mix of {n} channels, of 2304 at most").into());
    }
    let (g, n) = (Grid::of([1, queries, tokens], [16, 18, 1]), n / 4);
    let v = &k.vector;
    match (s, inverses) {
        (1, false) => v.mix::<1, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (2, false) => v.mix::<2, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (3, false) => v.mix::<3, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (4, false) => v.mix::<4, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (5, false) => v.mix::<5, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (6, false) => v.mix::<6, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (1, true) => v.mix::<1, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (2, true) => v.mix::<2, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (3, true) => v.mix::<3, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (4, true) => v.mix::<4, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (5, true) => v.mix::<5, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (6, true) => v.mix::<6, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        _ => return Err(format!("a mix of {s} states").into()),
    }
    Ok(())
}

/// `y[t] = d x[t]` of each of `tokens`, `x` `[tokens][d.k]` and `y` `[tokens][d.rows]`: by `gemv` of one, and by
/// `gemm` of more.
fn product(k: &Kernels, d: &Dense, x: &impl Reads<f32>, y: &mut impl Writes<f32>, tokens: usize) -> Done {
    match tokens {
        1 => gemv(k, d, x, y, Tokens::one(d.rows)),
        _ => gemm(k, &d.w, x, y, (d.rows, d.k), tokens),
    }
}

/// `y`, the products of the `tokens` rows of `x` and `rows` of `w`, of `values` each, each sum one chain of `mma`s, as
/// [`dense`](ik_gpu::dense) has it, the same bit for bit of any count of tokens. Of [`FEW`] tokens at most, of a
/// matrix that `tokens` takes, by [`products_of`]; else by `gemm_shared`, a block for each 128 rows and 128 tokens that
/// stages both in shared memory: the q of a batch of 2048 took 789 us, the o 437 and the k and v 140; of 512 tokens,
/// 72 blocks of an o, 182 us.
pub(crate) fn gemm(
    k: &Kernels,
    w: &impl Reads<u32>,
    x: &impl Reads<f32>,
    y: &mut impl Writes<f32>,
    (rows, values): (usize, usize),
    tokens: usize,
) -> Done {
    let fits = rows.is_multiple_of(8) && values.is_multiple_of(128) && values <= TOKEN_VALUES[0];
    if tokens <= FEW && fits {
        let places = [0, tokens * values, ONE, ONE, 0, 0];
        return products_of::<0>(k, w, (rows, values), (x, x), y, 0.0, places, Tokens::of(tokens, values, rows));
    }
    let grid = Grid::of([rows.div_ceil(128), tokens.div_ceil(128), 1], [4, 8, 8]).with_shared(49728);
    Ok(k.dense.gemm_shared(grid, w, x, y, rows / 4, values / 8, tokens)?)
}

/// The tokens of a product that [`gemm`] gives `tokens`, by blocks of 8.
const FEW: usize = 32;

/// The keys of a token at position `pos` of a cache of `cap` rows and a window of `window`: the runs of their rows, to
/// the ring's end and past it, each its first row and count.
fn keys(pos: usize, cap: usize, window: usize) -> [(usize, usize); 2] {
    let total = (pos + 1).min(window).min(cap);
    let row = cap - 1 - pos % cap;
    let first = total.min(cap - row);
    [(row, first), (0, total - first)]
}

/// The tiles of 16 positions of the keys of `t` tokens each alone at positions `pos` on, of a cache of `cap` rows and a
/// window of `window`, as `scores` and `chain` take them: the last token's, and how many from it down, to that of the
/// first token's first key, or of the position of the ring's last row, the oldest it holds.
fn tiles(pos: usize, t: usize, cap: usize, window: usize) -> (usize, usize) {
    let last = pos + t.max(1) - 1;
    let oldest = (pos + 1).saturating_sub(window).max((last + 1).saturating_sub(cap));
    (last / 16, last / 16 - oldest / 16 + 1)
}

/// The copies of the rows of positions `at` of a ring of `old` rows to one of `cap`: of each run of them that neither
/// ring wraps within, its first row in each, and how many. A ring of `cap` rows has position `p` at row `cap - 1 - p %
/// cap`.
fn moves(at: Range<usize>, old: usize, cap: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let mut a = at.start;
    std::iter::from_fn(move || {
        (a < at.end).then(|| {
            let b = at.end.min(a + old - a % old).min(a + cap - a % cap);
            let run = (old - 1 - (b - 1) % old, cap - 1 - (b - 1) % cap, b - a);
            a = b;
            run
        })
    })
}

/// The runs of a batch's `tokens`, at positions `pos` on, whose rows of a cache of `cap` rows, `tokens` at least, go
/// down one by one as the tokens go on: each its first token, how many, and the row of its last. The second has none
/// where the cache's ring does not wrap.
fn runs(pos: usize, tokens: usize, cap: usize) -> [(usize, usize, usize); 2] {
    let first = tokens.min(cap - pos % cap);
    let row = |last: usize| cap - 1 - (pos + last) % cap;
    let second = tokens - first;
    [(0, first, row(first.max(1) - 1)), (first, second, row((first + second).max(1) - 1))]
}

/// How many of the pairs of a token and an expert of `ids` are of each expert.
fn picked(ids: &[u32]) -> [u32; EXPERTS] {
    let mut picked = [0; EXPERTS];
    for &id in ids {
        if let Some(count) = picked.get_mut(id as usize) {
            *count += 1;
        }
    }
    picked
}

/// The items of a batch's experts in slots, as [`products`] takes them, in sections: of the pairs of a token and an
/// expert, `picked` of each expert, whose expert `places` gives a section and a slot, in items of 32 of a slot, `items[2
/// y]` the slot and `items[2 y + 1]` the expert, each section's after those of the sections before, its slots in order.
/// Of a section of `count` items from item `first` on, pair `i` of item `first + y` is row `32 first + 8 (y + (i / 8)
/// count) + i % 8`: `seats[2 e]` is the row of the first pair of expert `e`, or [`NONE`] of one that no section has,
/// and `seats[2 e + 1]` how far a run of 8 of an item's rows is past the run before, by which [`seat`] gives each pair
/// its row. `counts[s]` takes the count of section `s`, and of none after the last. Experts of one section have slots of
/// their own.
///
/// [`seat`]: ik_gpu::experts::kernels
fn group(
    (places, picked): (&[(u32, u32); EXPERTS], &[u32; EXPERTS]),
    (items, seats): (&mut [u32], &mut [u32]),
    counts: &mut [u32],
) -> std::result::Result<(), String> {
    let mut order: Vec<usize> = (0..EXPERTS).filter(|&e| places[e].0 != NONE && picked[e] > 0).collect();
    order.sort_unstable_by_key(|&e| places[e]);
    counts.fill(0);
    for &e in &order {
        let section = counts.get_mut(places[e].0 as usize).ok_or("a section past the counts' room")?;
        *section += picked[e].div_ceil(32);
    }
    let end = counts.iter().sum::<u32>() as usize;
    if 2 * end > items.len() || seats.len() != 2 * EXPERTS {
        return Err(format!("{end} items of experts in slots, for room of {}", items.len() / 2));
    }
    seats.fill(NONE);
    let (mut first, mut y, mut section) = (0, 0, 0);
    for &e in &order {
        let (s, slot) = places[e];
        if s != section {
            (first, y, section) = (first + counts[section as usize] as usize, 0, s);
        }
        let mine = picked[e].div_ceil(32) as usize;
        seats[2 * e..2 * e + 2].copy_from_slice(&[(32 * first + 8 * y) as u32, 8 * counts[s as usize]]);
        for item in items[2 * (first + y)..2 * (first + y + mine)].as_chunks_mut::<2>().0 {
            *item = [slot, e as u32];
        }
        y += mine;
    }
    Ok(())
}

/// The memory of rows quantized as [`ik_gpu::experts`] has them: the codes, the scales of their steps, and their global
/// scales, which NVFP4 alone has.
type Quantized = (Mem<Buffer<u32>>, Mem<Buffer<u32>>, Mem<Buffer<f32>>);

/// Those rows, as a call reads them, and as one writes them.
type QuantizedRef<'a, 'b> = (&'a Part<&'b Buffer<u32>>, &'a Part<&'b Buffer<u32>>, &'a Part<&'b Buffer<f32>>);
type QuantizedMut<'a, 'b> =
    (&'a mut Part<&'b mut Buffer<u32>>, &'a mut Part<&'b mut Buffer<u32>>, &'a mut Part<&'b mut Buffer<f32>>);

/// Quantizes `rows` rows of `len` values of `x` to `format` into `to`, as `ik_model::numerics` does.
fn quantize<const HALF: usize>(
    k: &Kernels,
    format: Format,
    x: &impl Reads<f32>,
    (rows, len): (usize, usize),
    (codes, scales, gs): (&mut impl Writes<u32>, &mut impl Writes<u32>, &mut impl Writes<f32>),
) -> Done {
    if rows == 0 {
        return Ok(());
    }
    let steps = len / step(format);
    match format {
        Format::Nvfp4 => {
            let g = Grid::of([rows, 1, 1], [4, steps.next_multiple_of(8), 1]);
            k.experts.quantize_nvfp4::<HALF>(g, x, codes, scales, gs, rows as u32, steps as u32)?
        }
        Format::Mxfp8 => {
            let g = Grid::of([rows, steps.div_ceil(4), 1], [4, 8, 4]);
            k.experts.quantize_mxfp8::<HALF>(g, x, codes, scales, rows as u32, steps as u32)?
        }
    }
    Ok(())
}

/// The products of `count` items of 32 pairs of the experts of `format` in the `slots` slots of `bank`, of `factors`,
/// of `items` and `toks` as [`group`] gives them, for `tokens` tokens: with `UP`, gate and up of the pairs' tokens'
/// inputs, `x`, into the SITU of each pair's in `out` `[pairs][nff]`; else down of the pairs' activations, `x`, into
/// `out` `[pairs][n]`.
#[allow(clippy::too_many_arguments)]
fn products<const UP: usize>(
    k: &Kernels,
    hp: &Hp,
    (bank, slots): (&Bank, usize),
    factors: &Buffer<f32>,
    (items, toks): (&impl Reads<u32>, &impl Reads<u32>),
    (xc, xs, xg): (&impl Reads<u32>, &impl Reads<u32>, &impl Reads<f32>),
    out: &mut impl Writes<f32>,
    (format, count, tokens): (Format, usize, usize),
) -> Done {
    if count == 0 {
        return Ok(());
    }
    let (n, nff, beta, lb, ex) = (hp.n_embd, hp.n_ff_exp, hp.situ_beta, hp.situ_lb, &k.experts);
    let (rows, len, outs) = [(n, nff, n), (2 * nff, n, nff)][UP];
    let g = Grid::of([rows.div_ceil(256), count, 1], PRODUCT);
    let (c, s) = (&bank.codes, &bank.scales);
    let [tiles, steps, slots, quads, tokens] =
        [rows / 16, len / step(format), slots, outs / 4, tokens].map(|v| v as u32);
    match format {
        Format::Nvfp4 => ex.batch::<UP, 0>(
            g, c, s, factors, items, toks, xc, xs, xg, out, tiles, steps, slots, quads, tokens, beta, lb,
        )?,
        Format::Mxfp8 => ex.batch::<UP, 1>(
            g, c, s, factors, items, toks, xc, xs, xg, out, tiles, steps, slots, quads, tokens, beta, lb,
        )?,
    }
    Ok(())
}

/// The products of `tokens` tokens each alone of their experts in the `slots` slots of `bank`, of `factors`, expert
/// `ids[t][k]` in slot `places[t][k]` where it has one: with `UP`, gate and up of the tokens' inputs, `x`, into the
/// SITU of each pair in `out` `[tokens][8][nff]`; else down of the pairs' activations, `x`, into `out`
/// `[tokens][8][n]`.
#[allow(clippy::too_many_arguments)]
fn alone<const UP: usize>(
    k: &Kernels,
    hp: &Hp,
    (bank, slots): (&Bank, usize),
    factors: &Buffer<f32>,
    (ids, places): (&impl Reads<u32>, &impl Reads<u32>),
    (xc, xs, xg): (&impl Reads<u32>, &impl Reads<u32>, &impl Reads<f32>),
    out: &mut impl Writes<f32>,
    (format, tokens): (Format, usize),
) -> Done {
    let (n, nff, beta, lb, ex) = (hp.n_embd, hp.n_ff_exp, hp.situ_beta, hp.situ_lb, &k.experts);
    // A pair's row of `x` is its token's, or its own.
    let (rows, len, outs, [each, a_token]) = [(n, nff, n, [1, USED]), (2 * nff, n, nff, [0, 1])][UP];
    let g = Grid::of([tokens, USED, rows.div_ceil(64)], PRODUCT);
    let (c, s) = (&bank.codes, &bank.scales);
    let [tiles, steps, slots, each, a_token, outs] =
        [rows / 16, len / step(format), slots, each, a_token, outs / 2].map(|v| v as u32);
    match format {
        Format::Nvfp4 => ex.alone::<UP, 0>(
            g, c, s, factors, ids, places, xc, xs, xg, out, tiles, steps, slots, each, a_token, outs, beta, lb,
        )?,
        Format::Mxfp8 => ex.alone::<UP, 1>(
            g, c, s, factors, ids, places, xc, xs, xg, out, tiles, steps, slots, each, a_token, outs, beta, lb,
        )?,
    }
    Ok(())
}

impl Memory {
    /// Writes the calls of a step of `tokens` to `g`, 1 to [`Memory::batch`]: the GPU's at `gpu`, and each node's at its
    /// place, of the threads given. Of tokens `alone`, [`ALONE`] at most, each token's sums are those of a step of it
    /// alone, bit for bit, and each has its logits, as a step of one token has; a step of one token is alone. Where
    /// there is a drafter, it commits the tokens after, or of a `cycle`, as [`cycle`](Memory::cycle) has it.
    #[allow(clippy::too_many_arguments)]
    pub fn write<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        tokens: usize,
        alone: bool,
        cycle: bool,
    ) -> Result<()> {
        let (k, w, c) = (&given.kernels, &given.weights, &given.cuda);
        let m = self;
        if tokens == 0 || tokens > m.batch {
            return Err(format!("a step of {tokens} tokens; the engine takes 1 to {}", m.batch).into());
        }
        let alone = alone || tokens == 1;
        // Tokens each alone have the GPU's projections and vocabulary head, and the caches of K and V.
        let of_nodes =
            given.qkv.iter().chain(&given.wo).any(|p| !p.is_empty()) || w.unembed.rows < given.hp.n_vocab_padded;
        if alone && tokens > 1 && (tokens > ALONE || of_nodes || m.far.is_some()) {
            return Err(
                format!("{tokens} tokens each alone; the engine takes {ALONE} at most, of the GPU's weights").into()
            );
        }
        if alone && tokens > 1 && m.scores.len() < m.tiles * 3072 {
            return Err(
                format!("{tokens} tokens each alone, of room for the scores of one: `Memory::alone` makes it").into()
            );
        }
        let hp = &given.hp;
        let (n, eps, t) = (hp.n_embd, hp.eps, tokens);
        let (t32, tn) = (t as u32, t * n);
        let (visits, _, last) = visits(hp)?;
        let count = visits.len();
        // The embeddings of the tokens, by node 0's threads, one of each 64 tokens, and of a picture's ids its rows. Of
        // steps of 2048 tokens, one thread took 4.8 ms, which the GPU waited for, and the threads 1.1.
        let (embed, &(cpu0, threads)) = (&given.embed, cpus.first().ok_or("an engine of no node")?);
        let threads = threads.min(t.div_ceil(64));
        let pictures = &given.pictures;
        cpu0.call(g, (m.token.part(..t), m.embedded.part_mut(..tn)), move |(tokens, x)| -> Done {
            let words = |token: u32| (token < PICTURES).then(|| token as usize * n..(token as usize + 1) * n);
            if let Some(&token) = tokens.iter().find(|&&token| words(token).is_some_and(|row| row.end > embed.len())) {
                return Err(format!("token {token} is past the embedding").into());
            }
            let rows = kernite_cpu::Rows::new(x, n).by_rows(1);
            kernite_cpu::launch_parts(cpu0.grid(1, threads), rows, |_, mut x| {
                for r in x.rows() {
                    let row = tokens.get(r).and_then(|&token| embed.get(words(token)?));
                    if let (Some(x), Some(row)) = (x.row_mut(r), row) {
                        x.iter_mut().zip(row).for_each(|(x, &b)| *x = f32::from_bits(u32::from(b) << 16));
                    }
                }
            })?;
            for (&token, x) in tokens.iter().zip(x.chunks_exact_mut(n)).filter(|&(&token, _)| token >= PICTURES) {
                let held = pictures.read().map_err(|_| "a thread that held the pictures failed")?;
                x.copy_from_slice(held.row(token).ok_or_else(|| format!("id {token} is of no picture held"))?);
            }
            Ok(())
        });
        // A sequence starts with its rings at 0.
        let zeros = (vec![0.0f32; m.rings_k.len()], vec![0.0f32; m.rings_n.len()]);
        let rings = (&mut m.rings_k, &mut m.rings_v, &mut m.rings_n);
        gpu.call(g, (&m.pos, rings), move |(pos, (mut rk, mut rv, mut rn))| -> Done {
            if pos.first() == Some(&0) {
                rk.write(&zeros.0)?;
                rv.write(&zeros.0)?;
                rn.write(&zeros.1)?;
            }
            Ok(())
        });
        // The embeddings over the bus once, into the GPU's memory, which the norm reads twice: of steps of 2048 tokens,
        // `rms_norm` took 3.0 to 3.6 ms where it read them over the bus, and the copy takes 1.7 to 2.3, beside the
        // copies of experts. The first visit writes `a` after.
        gpu.call(g, (m.embedded.part(..tn), m.a.part_mut(..tn)), move |(x, mut y)| {
            k.vision.raw_rows(Grid::of([t, 1, 1], [576, 1, 1]), &x, &mut y, (n / 4) as u32, 0, t32)
        });
        gpu.call(g, (m.a.part(..tn), m.stack.part_mut(..tn)), move |(x, mut y)| {
            k.products.norm(norms(t), &x, &w.tok_norm, &mut y, (n / 4) as u32, t32, eps)
        });
        // A picture's rows go in as they are, not normed: of a step that has one.
        let access = (m.token.part(..t), m.a.part(..tn), m.stack.part_mut(..tn));
        gpu.call(g, access, move |(tokens, x, mut y)| -> Done {
            let mut first = 0;
            for run in tokens.chunk_by(|a, b| (*a >= PICTURES) == (*b >= PICTURES)) {
                if run.first().is_some_and(|&token| token >= PICTURES) {
                    let g = Grid::of([run.len(), 1, 1], [576, 1, 1]);
                    k.vision.raw_rows(g, &x, &mut y, (n / 4) as u32, first, t32)?;
                }
                first += run.len();
            }
            Ok(())
        });
        for (visit, v) in visits.into_iter().enumerate() {
            let l = &given.weights.layers[v.ip];
            let swa = l.swa;
            let lp = l.controllers.as_ref().filter(|_| v.looped).is_some();
            let cuda = &given.cuda;
            // Of a batch, the copies of the experts that the visit's are likely to stream, while the GPU works out
            // the attention and the bus is idle. Of 8192 tokens of a prompt, the bus was busy 109 ms of the 781 that
            // the attention and the rest took, and the GPU waited for it 330 ms of the experts' 1026.
            if let (false, Some(st)) = (alone, &given.stream) {
                let (ip, mut guessed) = (v.ip, vec![]);
                gpu.call(g, &mut m.guess, move |guess| -> Done {
                    // First the swaps whose copies have ended, in their slots before the routing reads them: no node
                    // works, as the sum of the visit before waited for them.
                    let mut st = st.borrow_mut();
                    st.land((cuda, &given.kernels, &given.hp), &given.cached, false)?;
                    let held = given.cached[ip].borrow().held.all();
                    st.prefetch(cuda, ip, &held, &mut guessed)?;
                    st.head_piece(cuda)?;
                    guess.fill(NONE);
                    guess.iter_mut().zip(&guessed).for_each(|(at, &e)| *at = e as u32);
                    Ok(())
                });
            }
            if v.keep {
                gpu.call(
                    g,
                    (m.stack.part(v.x * tn..(v.x + 1) * tn), m.prelude.part_mut(..tn)),
                    move |(from, mut to)| cuda.copy(&mut to, &from),
                );
            }
            if let Some((from, count, to)) = v.pass {
                gpu.call(
                    g,
                    (m.stack.part(from * tn..(from + count) * tn), m.bank.part_mut(..count * tn)),
                    move |(f, mut t)| c.copy(&mut t, &f),
                );
                gpu.call(g, (m.prelude.part(..tn), m.stack.part_mut(to * tn..(to + 1) * tn)), move |(f, mut t)| {
                    c.copy(&mut t, &f)
                });
            }
            for (at, _) in m.tapped.iter().enumerate().filter(|&(_, &target)| target == visit) {
                let access = (m.stack.part(v.x * tn..(v.x + 1) * tn), m.taps.part_mut(at * tn..(at + 1) * tn));
                gpu.call(g, access, move |(from, mut to)| c.copy(&mut to, &from));
            }
            let ip = v.ip;
            // The messages of the pass before.
            if lp {
                let s = v.bank;
                let access = (
                    m.bank.part(..s * tn),
                    (
                        m.ins_y.part_mut(Row::msgs(alone) * tn..(Row::msgs(alone) + 4) * tn),
                        m.inv.part_mut(Inv::MSGS * t..(Inv::MSGS + 4) * t),
                    ),
                );
                gpu.call(g, access, move |(bank, (mut msgs, mut inv))| {
                    let msg_q = &w.layers[ip].controllers.as_ref().ok_or("no controllers")?.msg_q;
                    mix(k, s, &bank, msg_q, (&mut msgs, &mut inv), (n, eps), 4, (t, true))
                });
            }
            // The attention's inputs.
            let mut inputs = [Input::Stack(v.x); 3];
            if let Some((_, queries)) = &l.attn_q {
                let (s, queries) = (v.x + 1, *queries);
                let ins = Row::ins(queries, alone);
                let to = m.ins_y.part_mut(ins * tn..(ins + queries) * tn);
                let outs = (to, m.inv.part_mut(Inv::INS * t..(Inv::INS + queries) * t));
                gpu.call(g, (m.stack.part(..s * tn), outs), move |(stack, (mut ins, mut inv))| {
                    let aq = &w.layers[ip].attn_q.as_ref().ok_or("no queries")?.0;
                    mix(k, s, &stack, aq, (&mut ins, &mut inv), (n, eps), queries, (t, true))
                });
                inputs = [0, 1, 2].map(|j| Input::Own(ins + j.min(queries - 1)));
            }
            if lp {
                // Of a sliding window's, the one mix; of full attention, a mix each.
                let rows = match (&l.attn_q, swa) {
                    (Some(_), true) => 1,
                    (Some((_, 3)), false) => 3,
                    _ => return Err(format!("controllers of layer {ip}, whose inputs are no mixes").into()),
                };
                m.control(g, given, gpu, ip, 0..3, Cur::Ins(rows), (t, alone));
                inputs = [0, 1, 2].map(|j| Input::Own(Row::CTL + j));
            }
            let nin = if swa && !lp { 1 } else { 3 };
            let at_nodes = given.qkv.get(ip).ok_or("a layer past the projections")?;
            if alone && at_nodes.is_empty() && t == 1 {
                // A token's projections at once, each of its own input, which it norms.
                let (x, apart) = inputs_of(&m.stack, &m.ins_y, tn, inputs)?;
                let all = l.qkv.rows;
                let (xs, norms) = (if apart == 0 { tn } else { 3 * tn }, if swa { 0 } else { n });
                gpu.call(g, (x, m.qproj_act.part_mut(..t * all)), move |(x, mut y)| {
                    let l = &w.layers[ip];
                    let (ends, gs) = ([l.k.at.start, l.v.at.start], if swa { n } else { 3 * n });
                    let places = [apart, xs, ends[0], ends[1], norms, gs];
                    packed_token::<1>(k, &l.qkv, &(0..all), (&x, &l.in_norms), &mut y, eps, places)
                });
            } else if at_nodes.is_empty() && !alone {
                // A batch's projections, each of its input normed and packed, or all of the one input of a sliding
                // window's, k's and v's after the rows of their rings.
                for (which, p) in [&l.q, &l.k, &l.v].into_iter().enumerate() {
                    if which < nin {
                        let (x, _) = inputs_of(&m.stack, &m.ins_y, tn, [inputs[which]; 3])?;
                        let norm = if swa { 0..n } else { which * n..(which + 1) * n };
                        let (xp, xs) = &mut m.x_panels;
                        gpu.call(g, (x, xp, xs), move |(x, mut xp, mut xs)| -> Done {
                            let norm = w.layers[ip].in_norms.part(norm.clone())?;
                            pack_normed(k, (&x, &norm), (&mut xp, &mut xs), (t, n), (1, 0, 0), eps)
                        });
                    }
                    let (at, rows) = (&p.at, p.rows);
                    let y = match which {
                        0 => m.qproj_act.part_mut(..t * rows),
                        1 => m.kproj.part_mut(3 * rows..(3 + t) * rows),
                        _ => m.vproj.part_mut(3 * rows..(3 + t) * rows),
                    };
                    let (wp, ws) = &mut m.w_panels;
                    let access = ((&m.x_panels.0, &m.x_panels.1), y, (wp, ws));
                    gpu.call(g, access, move |((xp, xs), mut y, (mut wp, mut ws))| {
                        packed_rows(k, &w.layers[ip].qkv, at, (&xp, &xs), &mut y, (&mut wp, &mut ws), t)
                    });
                }
            } else if at_nodes.is_empty() {
                // Of tokens each alone, their projections at once, as a token's are, of their inputs normed and packed.
                let (x, apart) = inputs_of(&m.stack, &m.ins_y, tn, inputs)?;
                let all = l.qkv.rows;
                let access = (x, (&mut m.x_panels.0, &mut m.x_panels.1), m.qproj_act.part_mut(..t * all));
                gpu.call(g, access, move |(x, (mut xp, mut xs), mut y)| {
                    let l = &w.layers[ip];
                    pack_normed(
                        k,
                        (&x, &l.in_norms),
                        (&mut xp, &mut xs),
                        (t, n),
                        (nin, apart, if swa { 0 } else { n }),
                        eps,
                    )?;
                    let inputs = (if nin == 1 { 0 } else { t }, [l.k.at.start, l.v.at.start]);
                    packed_tokens(k, &l.qkv, &(0..all), (&xp, &xs), &mut y, inputs, t)
                });
            } else {
                // Else the inputs normed, in the place of the messages, which the attention's controllers are done
                // with, and their projections at the nodes.
                let normed = Row::msgs(alone) * tn;
                for (j, &at) in inputs.iter().enumerate().take(nin) {
                    let (own, to) = m.ins_y.part_mut(..normed + (j + 1) * tn).split_at(normed + j * tn);
                    let src = match at {
                        Input::Stack(row) => m.stack.part(row * tn..(row + 1) * tn),
                        Input::Own(row) => Read::from(own.split_at((row + 1) * tn).0.split_at(row * tn).1),
                    };
                    let norm = if swa { 0..n } else { j * n..(j + 1) * n };
                    gpu.call(g, (src, to), move |(x, mut y)| -> Done {
                        let norm = w.layers[ip].in_norms.part(norm.clone())?;
                        Ok(k.products.norm(norms(t), &x, &norm, &mut y, (n / 4) as u32, t32, eps)?)
                    });
                }
                m.qkv_at_nodes(g, given, gpu, cpus, ip, nin, (t, alone))?;
            }
            m.attention(g, given, gpu, cpus, v, (t, alone))?;
            m.experts(g, given, gpu, cpus, v, (t, alone))?;
        }
        // The output: the mix of the streams by its query; of the last token's, the unembedding, which norms it, and
        // the soft cap.
        let s = last + 1;
        let outs = (m.a.part_mut(..tn), m.inv.part_mut(Inv::OUT * t..(Inv::OUT + 1) * t));
        gpu.call(g, (m.stack.part(..s * tn), outs), move |(stack, (mut out, mut inv))| {
            mix(k, s, &stack, &w.out_q, (&mut out, &mut inv), (n, eps), 1, (t, false))
        });
        for (at, _) in m.tapped.iter().enumerate().filter(|&(_, &target)| target == count) {
            gpu.call(g, (m.a.part(..tn), m.taps.part_mut(at * tn..(at + 1) * tn)), move |(x, mut y)| {
                k.products.norm(norms(t), &x, &w.out_norm, &mut y, (n / 4) as u32, t32, eps)
            });
        }
        // A step of a prompt but its last makes no logits; of tokens each alone, each token's, `vocab` floats apart. The
        // GPU's rows of the vocabulary head, and the nodes' of the others, of the output normed, which the GPU then
        // has: the soft cap of all.
        let (cap, vocab) = (hp.softcap, hp.n_vocab_padded);
        let (rows, nodes, heads) = (given.weights.unembed.rows, given.head.len(), if alone { t } else { 1 });
        let nothing = |want: &[u32]| want.first() == Some(&(Want::Nothing as u32));
        let best = |want: &[u32]| want.first() == Some(&(Want::Best as u32));
        // Of a step that wants a token drawn after each token, the draws' scale and least share.
        let drawn = |want: &[u32]| match want {
            &[w, scale, least] if w == Want::Sample as u32 => Some((f32::from_bits(scale), f32::from_bits(least))),
            _ => None,
        };
        let (screens, words) = (rows == vocab && given.weights.sketch.is_some(), hp.n_vocab);
        // The bounds of a draw give the sketch's products of as many tokens as a step may have, whatever it has.
        let room = if screens { ALONE } else { heads };
        let (x, y) = (m.a.part(tn - heads * n..tn), m.logits.part_mut(..room * rows.max(1)));
        let screen = (&mut m.screen_x, &mut m.screen_s, &mut m.screen_lo);
        let xn = m.ins_y.part_mut(..heads * n);
        let access = ((&m.want, &m.draws, &mut m.screen_k), (x, xn), y, screen, &mut m.screen_hi, &mut m.keep);
        gpu.call(
            g,
            access,
            move |((want, draws, mut bound), (x, mut xn), mut y, (mut xq, mut xs, mut lo), mut hi, mut keep)| {
                if nothing(want) || w.unembed.rows == 0 {
                    return Ok(());
                }
                let tokens = Tokens::of(heads, n, rows);
                let draw = drawn(want).map(|(scale, least)| (&draws, &mut bound, scale, least));
                if let Some(sketch) = w.sketch.as_ref().filter(|_| screens && (best(want) || draw.is_some())) {
                    let screen = (&mut xq, &mut xs, &mut lo, &mut hi, &mut keep);
                    let numbers = (eps, cap, words);
                    let input = (&x, &w.out_norm);
                    return screened_head(k, &w.unembed, sketch, input, &mut xn, screen, &mut y, numbers, tokens, draw);
                }
                head_product(k, &w.unembed, (&x, &w.out_norm), &mut xn, &mut y, eps, tokens, WHOLE)?;
                // A draw caps the logits itself.
                if rows < vocab || drawn(want).is_some() {
                    return Ok(());
                }
                Ok(k.dense.softcap(each(heads * vocab, 1), &mut y, heads * vocab, cap)?)
            },
        );
        if rows < vocab && nodes == 0 {
            // The GPU lent its head to a long prompt's steps, and works out the last one's logits as it has it again,
            // of the output, which the host keeps.
            gpu.call(g, (&m.want, m.a.part(tn - n..tn), &mut m.head_x), move |(want, x, mut y)| -> Done {
                if nothing(want) {
                    return Ok(());
                }
                Ok(c.copy(&mut y, &x)?)
            });
        } else if rows < vocab {
            gpu.call(g, (&m.want, m.a.part(tn - n..tn), &mut m.head_x), move |(want, x, mut y)| -> Done {
                if nothing(want) {
                    return Ok(());
                }
                Ok(k.products.norm(norms(1), &x, &w.out_norm, &mut y, (n / 4) as u32, 1, eps)?)
            });
            for (p, &(place, threads)) in cpus.iter().enumerate() {
                let head = given.head.get(p).ok_or("a node of no rows of the vocabulary head")?.clone();
                let to = m.head_y.part_mut(node_rows(vocab - rows, p, nodes));
                place.call(g, (&m.want, &m.head_x, to), move |(want, x, y)| -> Done {
                    if nothing(want) {
                        return Ok(());
                    }
                    Ok(head.product(place.grid(1, threads), 0..head.rows(), x, y)?)
                });
            }
            let access = (&m.want, m.head_y.part(..vocab - rows), m.logits.part_mut(rows..vocab));
            gpu.call(g, access, move |(want, from, mut y)| -> Done {
                if nothing(want) {
                    return Ok(());
                }
                Ok(c.copy(&mut y, &from)?)
            });
            gpu.call(g, (&m.want, &mut m.logits), move |(want, mut y)| -> Done {
                if nothing(want) || drawn(want).is_some() {
                    return Ok(());
                }
                Ok(k.dense.softcap(each(vocab, 1), &mut y, vocab, cap)?)
            });
        }
        // Of a step that wants the most likely token alone, its index, and not the logits; of each token's: of the
        // tiles of rows that the screen keeps, where it screens. Of one that wants a token drawn, each token's.
        let (padded, vocab) = (hp.n_vocab_padded, hp.n_vocab);
        let screened = (&m.keep, &m.draws, &m.screen_k);
        let access = (&m.want, m.logits.part(..heads * padded), screened, m.best_host.part_mut(..heads));
        gpu.call(g, access, move |(want, logits, (keep, draws, bound), mut most)| -> Done {
            let (block, quads) = (Grid::of([heads, 1, 1], [1024, 1, 1]), padded / 4);
            if let Some((scale, least)) = drawn(want) {
                let (ks, tiles, y) = (&k.sample, (padded / 16) as u32, &logits);
                match screens {
                    true => ks.drawn::<1>(
                        block, y, &keep, &draws, &bound, &mut most, tiles, vocab, scale, least, cap, heads,
                    )?,
                    false => ks.drawn::<0>(
                        block, y, &keep, &draws, &bound, &mut most, tiles, vocab, scale, least, cap, heads,
                    )?,
                }
                return Ok(());
            }
            if !best(want) {
                return Ok(());
            }
            if screens {
                let tiles = (padded / 16) as u32;
                return Ok(k.dense.best(block, &logits, &keep, &mut most, tiles, quads, vocab, cap)?);
            }
            Ok(k.dense.argmax(block, &logits, quads, vocab, &mut most)?)
        });
        let access = (&m.want, m.logits.part(..heads * padded), m.logits_host.part_mut(..heads * padded));
        gpu.call(g, access, move |(want, from, mut to)| -> Done {
            if want.first() != Some(&(Want::Logits as u32)) {
                return Ok(());
            }
            Ok(c.copy(&mut to, &from)?)
        });
        // Where the steps keep the rings after each token, the rings after the last; a cycle's, after those it keeps.
        if alone && t > 1 && m.drafts() && !cycle {
            m.rewind(g, given, gpu, t)?;
        }
        match (&given.draft, cycle) {
            (Some((d, guesses)), true) => m.cycle(g, given, (gpu, cpus), d, *guesses, t),
            (Some((d, _)), false) => {
                let (d, len) = (d.clone(), m.tapped.len() * tn);
                gpu.call(g, (&m.pos, m.taps.part(..len)), move |(pos, taps)| {
                    d.commit(k, &taps, pos.first().map_or(0, |&p| p as usize), (t, t))
                });
                Ok(())
            }
            (None, true) => Err("a cycle of no drafter".into()),
            (None, false) => Ok(()),
        }
    }

    /// The calls of a drafter's cycle after its step of `t` tokens each alone, the first the token after the sequence
    /// and the others `d`'s guesses after it, which wants the most likely token after each: at the first node, how
    /// many of them the sequence keeps, the first and each guess that is the most likely after the one before, and the
    /// embedding of the most likely after them; at the GPU, the rings after them, of the step's history, the
    /// drafter's commit of them, and its `guesses` guesses after that token.
    fn cycle<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        (gpu, cpus): (QueuePlace<Gpu>, &[(CpuPlace, usize)]),
        d: &Rc<Drafter>,
        guesses: usize,
        t: usize,
    ) -> Result<()> {
        let (k, w, c) = (&given.kernels, &given.weights, &given.cuda);
        let m = self;
        let n = given.hp.n_embd;
        if !m.drafts() || t > ALONE || guesses >= ALONE || m.tapped.is_empty() {
            return Err(format!("a cycle of {t} tokens and {guesses} guesses, of an engine that does not draft").into());
        }
        let (embed, cpu0) = (&given.embed, cpus.first().ok_or("an engine of no node")?.0);
        let access = (m.token.part(..t), m.best_host.part(..t), &mut m.kept, m.anchor.part_mut(..n));
        cpu0.call(g, access, move |(tokens, best, kept, x)| -> Done {
            let taken = tokens.iter().skip(1).zip(best).take_while(|(guess, best)| guess == best).count();
            let next = *best.get(taken).ok_or("no most likely token")?;
            kept.copy_from_slice(&[taken as u32 + 1, t as u32, next]);
            let row = next as usize;
            let row = embed.get(row * n..(row + 1) * n).ok_or_else(|| format!("token {row} is past the embedding"))?;
            x.iter_mut().zip(row).for_each(|(x, &b)| *x = f32::from_bits(u32::from(b) << 16));
            Ok(())
        });
        if t > 1 {
            let lens = (m.rings_k.len(), m.rings_n.len());
            let hists = (&m.hist_k, &m.hist_v, &m.hist_n);
            let rings = (&mut m.rings_k, &mut m.rings_v, &mut m.rings_n);
            gpu.call(g, (&m.kept, hists, rings), move |(kept, hists, mut rings)| {
                back_to(c, &hists, &mut rings, kept.first().map_or(0, |&k| k as usize), lens)
            });
        }
        let first = |x: &[u32]| x.first().map_or(0, |&x| x as usize);
        let (dc, len) = (d.clone(), m.tapped.len() * t * n);
        gpu.call(g, (&m.kept, &m.pos, m.taps.part(..len)), move |(kept, pos, taps)| {
            dc.commit(k, &taps, first(pos), (first(kept), t))
        });
        let dc = d.clone();
        let (eps, rows) = (given.hp.eps, given.weights.unembed.rows.min(given.hp.n_vocab) / 32 * 32);
        let outs = (m.picks.part_mut(..guesses), m.sure.part_mut(..guesses));
        let (cap, access) = (given.hp.softcap, ((&m.kept, &m.pos), (&m.want, &m.draws), &m.anchor, outs));
        gpu.call(g, access, move |((kept, pos), (want, draws), x, (mut picks, mut sure))| {
            let next = *kept.get(2).ok_or("no token after those kept")?;
            let (head, at) = ((&w.unembed, rows, w.guessed.as_ref()), first(pos) + first(kept));
            // Of a draw, the guesses are of the noise that the model's draws of the tokens after take.
            let draw = match want {
                &[w, scale, least] if w == Want::Sample as u32 => Some(Noise {
                    draws: &draws,
                    first: first(kept),
                    scale: f32::from_bits(scale),
                    least: f32::from_bits(least),
                    cap,
                }),
                _ => None,
            };
            let outs = (&mut picks, &mut sure, if draw.is_some() { SURE_DRAWN } else { SURE });
            dc.guess(k, c, (&w.tok_norm, eps), &x, head, (next, draw), outs, at, guesses)
        });
        Ok(())
    }

    /// The attention of a visit: K and V of the tokens into its slot's caches, the queries and relative states clipped,
    /// the attention, and the output's projection and convolution onto the stream. Of tokens `alone`, the K and V of
    /// each after the one's before, and `scores` and `chain`, which give what `flash` gives of a batch, bit for bit;
    /// of a batch, `flash`.
    fn attention<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        v: Visit,
        (t, alone): (usize, bool),
    ) -> Result<()> {
        let (k, w, c) = (&given.kernels, &given.weights, &given.cuda);
        let m = self;
        let hp = &given.hp;
        let (n, eps, ip, il) = (hp.n_embd, hp.eps, v.ip, v.il);
        let (tn, nh) = (t * n, HEADS * HEAD);
        let l = &given.weights.layers[ip];
        let swa = l.swa;
        // A sliding window's visit of a long prompt's step works in the ring that they share: its window comes first.
        let shared = swa && m.kv.wide > 0;
        let cap = if shared { m.kv.wide } else { m.kv.rows[il] };
        let window = hp.n_swa;
        if shared {
            let kv = m.kv.clone();
            gpu.call(g, &m.pos, move |pos| {
                let first = pos.first().map_or(0, |&p| p as usize);
                kv.share(c, il, first.saturating_sub(window)..first, false)
            });
        }
        let (qk_clip, rel_clip) = (hp.qk_clip, hp.rel_clip);
        // K and V into the caches, and the queries and the relative states, clipped.
        let cscale = 1.0 / (((if swa { 1 } else { 2 }) * hp.n_conv + 1) as f32).sqrt();
        let (qp, gp, rp, sp) = (l.q.parts[0].clone(), l.q.parts[1].clone(), l.q.parts[2].clone(), l.q.parts[3].clone());
        let qrows = l.q.rows;
        // The clips' factors of the tokens, `posts(pos)` of `post()`: a sliding window's 1s, else their positions'.
        let post = || if swa { m.ones.part(..t) } else { m.taus.part(..) };
        let posts = move |pos: &[u32]| if swa { 0 } else { pos.first().map_or(0, |&p| p as usize) }..;
        let extent = l.extent;
        let ring = il * KV * 4..(il + 1) * KV * 4;
        // Of a slot of full attention, its index among them, and where the nodes hold its positions, where they are.
        let full = match m.kv.at[il] {
            At::Full(j) => Some(j),
            At::Window(_) => None,
        };
        let host = m.far.as_ref().map(|far| far.layout).filter(|_| full.is_some());
        let all = l.qkv.rows;
        // A token's projections, k's and v's after q's, and of tokens each alone, each token's after the one's before.
        let of = |i: usize, r: &Range<usize>| i * all + r.start..i * all + r.end;
        if alone {
            // The tokens' in one launch, of the queries and the relative states, and the K and V of each token after
            // the one's before, as the rings of K and V go on, and their history.
            let (drafts, lk) = (m.drafts(), m.rings_k.len());
            let kv = m.kv.clone();
            let tokens = |r: &Range<usize>| of(0, r).start..of(t - 1, r).end;
            let at = |rows: &Rows, part: usize| {
                rows.parts.get(part).map_or(0..0, |p| tokens(&(rows.at.start + p.start..rows.at.start + p.end)))
            };
            let (has_kt, has_vt) = (l.k.parts.len() > 1, l.v.parts.len() > 1);
            let heads = (
                &m.pos,
                (m.qproj_act.part(at(&l.k, 0)), m.qproj_act.part(at(&l.k, 1))),
                (m.qproj_act.part(at(&l.v, 0)), m.qproj_act.part(at(&l.v, 1))),
            );
            let rings = (m.rings_k.part_mut(ring.clone()), m.rings_v.part_mut(ring.clone()));
            // Of tokens whose step keeps the rings after each, a token's after the one's before; else the last's.
            let (hist, slots) = match drafts {
                true => (ring.start..(t - 1) * lk + ring.end, lk / ring.len()),
                false => (0..ring.len(), 0),
            };
            let hists = (m.hist_k.part_mut(hist.clone()), m.hist_v.part_mut(hist));
            let (q, r) = (m.q_ffn.part_mut(..t * nh), m.r.part_mut(..t * HEADS * REL));
            let queries = (post(), m.qproj_act.part(tokens(&qp)), m.qproj_act.part(tokens(&rp)), q, r);
            let access = ((heads, rings), hists, queries);
            let strides = [all, if has_kt { all } else { 0 }, if has_vt { all } else { 0 }, slots].map(|s| s as u32);
            gpu.call(
                g,
                access,
                move |(
                    ((pos, (kh, kt), (vh, vt)), (mut kr, mut vr)),
                    (mut kd, mut vd),
                    (post, qx, rx, mut q, mut r),
                )|
                      -> Done {
                    let (l, ([kc, vc], at), post) = (&w.layers[ip], kv.works(il)?, post.part(posts(pos))?);
                    let (mut kc, mut vc) = (kc.borrow_mut(), vc.borrow_mut());
                    let (mut kc, mut vc) = (kc.part_mut(at.clone())?, vc.part_mut(at)?);
                    let none = || w.no_taps.part(..);
                    let kt = if has_kt { kt } else { none()? };
                    let vt = if has_vt { vt } else { none()? };
                    let g = Grid::of([4, HEADS, t], [128, 1, 1]);
                    let row = (cap - 1 - pos.first().map_or(0, |&p| p as usize) % cap) as u32;
                    let (kc, vc, (kw, vw)) = (&mut kc, &mut vc, (&l.k_conv, &l.v_conv));
                    let (qs, rs) = (&l.q_clip, &l.rel_clip);
                    let ([stride, ks, vs, hs], clips) = (strides, (qk_clip, rel_clip));
                    k.vector.prep(
                        g, &kh, &kt, kw, &mut kr, &mut kd, kc, &vh, &vt, vw, &mut vr, &mut vd, vc, &qx, qs, &rx, rs,
                        &post, &mut q, &mut r, t, stride, ks, vs, hs, row, cap, cscale, clips.0, clips.1, eps,
                    )?;
                    Ok(())
                },
            );
            if let (Some(far), Some(j)) = (&mut m.far, full) {
                far.keep(g, gpu, &given.kernels, &m.kv, &m.pos, il, j, t);
            }
        } else {
            for (values, proj, d, rings) in
                [(0u32, &mut m.kproj, &l.k, &mut m.rings_k), (1, &mut m.vproj, &l.v, &mut m.rings_v)]
            {
                let (stride, kv) = (d.rows, m.kv.clone());
                let taps = d.parts.get(1).cloned();
                let has_taps = taps.is_some();
                // The ring's 3 inputs before the batch's rows, the batch's tokens a run at a time, and the last 3
                // inputs into the ring.
                let rows = (3 + t) * stride;
                let k3 = &given.kernels;
                gpu.call(g, (rings.part(ring.clone()), proj.part_mut(..3 * stride)), move |(r, mut a)| {
                    k3.vector.unring(each(KV, 3), &r, &mut a, KV, stride)
                });
                let taps = taps.map_or(0..0, |p| 3 * stride + p.start..rows + stride);
                let access = (&m.pos, proj.part(..rows), proj.part(taps));
                gpu.call(g, access, move |(pos, proj, taps)| -> Done {
                    let (l, (caches, at)) = (&w.layers[ip], kv.works(il)?);
                    let mut cache = caches.get(values as usize).ok_or("a cache past K and V")?.borrow_mut();
                    let cache = &mut cache.part_mut(at)?;
                    let conv = if values == 0 { &l.k_conv } else { &l.v_conv };
                    let first = pos.first().map_or(0, |&p| p as usize);
                    for (from, count, low) in runs(first, t, cap) {
                        if count == 0 {
                            continue;
                        }
                        let (g, v) = (Grid::of([KV_HEADS, count, 1], [HEAD, 1, 1]), &k.vector);
                        match has_taps {
                            true => v.kv_batch(
                                g, &proj, &taps, conv, cache, stride, stride, low, from, count, cscale, qk_clip, eps,
                                values,
                            )?,
                            false => v.kv_batch(
                                g, &proj, &w.no_taps, conv, cache, stride, 0, low, from, count, cscale, qk_clip, eps,
                                values,
                            )?,
                        }
                    }
                    Ok(())
                });
                gpu.call(g, (proj.part(3 * stride..rows), rings.part_mut(ring.clone())), move |(a, mut r)| {
                    k.vector.ring(each(KV, 1), &a, &mut r, KV, stride, t)
                });
            }
            if let (Some(far), Some(j)) = (&mut m.far, full) {
                far.keep(g, gpu, &given.kernels, &m.kv, &m.pos, il, j, t);
            }
            let of_tokens = |p: &std::ops::Range<usize>| p.start..(t - 1) * qrows + p.end;
            let q32 = qrows as u32;
            gpu.call(
                g,
                ((&m.pos, post()), m.qproj_act.part(of_tokens(&qp)), m.q_ffn.part_mut(..t * nh)),
                move |((pos, post), x, mut y)| -> Done {
                    let (g, post) = (Grid::of([HEADS, t, 1], [HEAD, 1, 1]), post.part(posts(pos))?);
                    Ok(k.vector.clip_q(g, &x, &w.layers[ip].q_clip, &post, &mut y, HEADS, t, q32, qk_clip)?)
                },
            );
            let access = ((&m.pos, post()), m.qproj_act.part(of_tokens(&rp)), m.r.part_mut(..t * HEADS * REL));
            gpu.call(g, access, move |((pos, post), x, mut y)| -> Done {
                let (rels, clip, post) = (HEADS * REL, &w.layers[ip].rel_clip, post.part(posts(pos))?);
                Ok(k.vector.clip_r(each(HEADS * REL, t), &x, clip, &post, &mut y, rels, t, q32, rel_clip)?)
            });
        }
        let scale = 1.0 / (HEAD as f32).sqrt();
        let first = |pos: &[u32]| pos.first().map_or(0, |&p| p as usize);
        if alone {
            // The scores of the tokens' keys, a tile of 16 positions a block, and their softmax, each tile in turn, a
            // warp for each kv head's 16 dimensions, gated: of a slot of full attention whose positions before the
            // token's window the nodes hold, of token 0, theirs last.
            let window = if swa { hp.n_swa } else { host.map_or(usize::MAX, |h| h.window) }.min(cap);
            if let (Some(far), Some(j)) = (&mut m.far, full) {
                far.token(g, gpu, cpus, &given.cuda, &m.pos, &m.q_ffn, &m.qproj_act, sp.clone(), j, scale);
            }
            let (kv, pad, one) = (m.kv.clone(), given.weights.pad, t == 1);
            let (sinks, gates) = (sp.start as u32, (gp.start / 4) as u32);
            let tokens = (m.q_ffn.part(..t * nh), m.r.part(..t * HEADS * REL), m.qproj_act.part(..t * all));
            gpu.call(g, ((&m.pos, tokens), &mut m.scores), move |((pos, (q, r, qp)), mut s)| -> Done {
                let ([kc, _], at) = kv.works(il)?;
                let kc = kc.borrow();
                let kc = kc.part(at)?;
                let (newest, count) = tiles(first(pos), t, cap, window);
                if count * if one { 384 } else { 3072 } > s.len() {
                    return Err(format!("the scores of {count} tiles, of room for {}", s.len()).into());
                }
                let g = Grid::of([count, KV_HEADS, 1], [4, 8, 1]);
                let a = [t, first(pos), cap, window, extent, pad, all / 4, newest, count].map(|x| x as u32);
                let (scores, p) = (&k.attention, &w.layers[ip].profiles);
                Ok(match one {
                    true => scores.scores::<3>(
                        g, &kc, &q, &r, &qp, p, &mut s, a[0], a[1], a[2], a[3], a[4], a[5], a[6], sinks, a[7], a[8],
                        scale,
                    ),
                    false => scores.scores::<24>(
                        g, &kc, &q, &r, &qp, p, &mut s, a[0], a[1], a[2], a[3], a[4], a[5], a[6], sinks, a[7], a[8],
                        scale,
                    ),
                }?)
            });
            let kv = m.kv.clone();
            let held = match (&m.far, full) {
                (Some(far), Some(_)) => &far.held,
                _ => &m.scores,
            };
            let access = ((&m.pos, &m.scores, held), (m.qproj_act.part(..t * all), m.att_xn.part_mut(..t * nh)));
            gpu.call(g, access, move |((pos, s, held), (qp, mut att))| -> Done {
                let ([_, vc], at) = kv.works(il)?;
                let vc = vc.borrow();
                let vc = vc.part(at)?;
                let (newest, count) = tiles(first(pos), t, cap, window);
                let [g, last] = [11, 8].map(|warps| Grid::of([KV_HEADS, HEAD / 16, 1], [4, 8, warps]));
                let [nodes, rows, blocks, more] = host.map_or([0; 4], |h| h.found(first(pos)));
                let a = [t, first(pos), cap, newest, count, nodes, rows, blocks, more, all / 4].map(|x| x as u32);
                let (c, v) = (&k.attention, &vc);
                Ok(match (one, (3 * t).div_ceil(8)) {
                    (true, _) => c.chain::<3, 3, 3, 11>(
                        g, v, &s, &held, &qp, &mut att, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9],
                        gates,
                    ),
                    (_, 1) => c.chain::<8, 24, 2, 11>(
                        g, v, &s, &held, &qp, &mut att, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9],
                        gates,
                    ),
                    (_, 2) => c.chain::<16, 24, 1, 11>(
                        g, v, &s, &held, &qp, &mut att, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9],
                        gates,
                    ),
                    _ => c.chain::<24, 24, 1, 8>(
                        last, v, &s, &held, &qp, &mut att, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9],
                        gates,
                    ),
                }?)
            });
        } else {
            // The query heads of each kv head's place, a launch of `flash`, a warp each: of a slot of full attention
            // whose positions before the queries' windows the nodes hold, after the softmax of those, which it merges.
            let window = if swa { hp.n_swa } else { host.map_or(cap, |h| h.window) }.min(cap);
            let pad = given.weights.pad;
            if let (Some(far), Some(jf)) = (&mut m.far, full) {
                let given = (&given.cuda, &given.kernels);
                far.batch(g, gpu, given, &m.pos, (&m.q_ffn, &m.qproj_act), (qrows, sp.clone()), (jf, t, scale));
            }
            let kv = m.kv.clone();
            let held = match (&m.far, full) {
                (Some(far), Some(_)) => (far.acc.part(..t * nh), far.ml.part(..t * far::STATS)),
                _ => (m.q_ffn.part(..t * nh), m.q_ffn.part(..t * far::STATS)),
            };
            let access = (
                (&m.pos, m.q_ffn.part(..t * nh), m.r.part(..t * HEADS * REL), m.qproj_act.part(..t * qrows)),
                held,
                m.att_xn.part_mut(..t * nh),
            );
            gpu.call(g, access, move |((pos, q, r, qp), (held, stats), mut out)| -> Done {
                let ([kc, vc], at) = kv.works(il)?;
                let (kc, vc) = (kc.borrow(), vc.borrow());
                let (kc, vc) = (kc.part(at.clone())?, vc.part(at)?);
                let first = pos.first().map_or(0, |&p| p as usize);
                let merged = u32::from(host.is_some_and(|h| h.before(first + t - 1) > 0));
                let g = Grid::of([KV_HEADS, t.div_ceil(QUERIES), 1], [4, QUERIES / 2, GROUP]);
                let [qstride, sinks, gates] = [qrows / 4, sp.start, gp.start / 4];
                Ok(k.prefill.flash(
                    g,
                    &q,
                    &r,
                    &qp,
                    &kc,
                    &vc,
                    &w.layers[ip].profiles,
                    &held,
                    &stats,
                    &mut out,
                    t,
                    first,
                    cap,
                    window,
                    extent,
                    pad,
                    qstride,
                    sinks,
                    gates,
                    merged,
                    scale,
                )?)
            });
        }
        // And its last rows go back.
        if shared {
            let kv = m.kv.clone();
            gpu.call(g, &m.pos, move |pos| {
                let first = pos.first().map_or(0, |&p| p as usize);
                kv.share(c, il, first + t.saturating_sub(window)..first + t, true)
            });
        }
        // The output's projection, and its convolution onto the stream: a visit that starts a block writes it to the
        // row after its input's. Where the nodes hold the projection, each takes a token's rows as many as another, or
        // a batch's tokens so, of the attention's output in page-locked memory, and the GPU takes their products back.
        let at_nodes = given.wo.get(ip).ok_or("a layer past the projections")?;
        if at_nodes.is_empty() {
            let (xp, wp) = (&mut m.x_panels, &mut m.w_panels);
            let panels = ((&mut xp.0, &mut xp.1), (&mut wp.0, &mut wp.1));
            let access = (m.att_xn.part(..t * nh), panels, m.a.part_mut(..t * n));
            gpu.call(g, access, move |(x, ((mut xp, mut xs), (mut wp, mut ws)), mut y)| {
                let d = &w.layers[ip].wo;
                if t == 1 {
                    return packed_token::<0>(k, d, &(0..n), (&x, &x), &mut y, 0.0, [0, nh, ONE, ONE, 0, nh]);
                }
                pack_inputs(k, &x, (&mut xp, &mut xs), (t, nh))?;
                packed_rows(k, d, &(0..n), (&xp, &xs), &mut y, (&mut wp, &mut ws), t)
            });
        } else {
            gpu.call(g, (m.att_xn.part(..t * nh), m.att_host.part_mut(..t * nh)), move |(x, mut y)| c.copy(&mut y, &x));
            for (p, (&(place, threads), wo)) in cpus.iter().zip(at_nodes).enumerate() {
                let (tokens, rows) = match t {
                    1 => (0..1, node_rows(n, p, cpus.len())),
                    _ => (share(t, p, cpus.len()), 0..n),
                };
                let wo = wo.clone();
                let x = m.att_host.part(tokens.start * nh..tokens.end * nh);
                let y = match t {
                    1 => m.wo_host.part_mut(rows.clone()),
                    _ => m.wo_host.part_mut(tokens.start * n..tokens.end * n),
                };
                place.call(g, (x, y), move |(x, y)| wo.product(place.grid(1, threads), rows.clone(), x, y));
            }
            gpu.call(g, (m.wo_host.part(..t * n), m.a.part_mut(..t * n)), move |(x, mut y)| c.copy(&mut y, &x));
        }
        let pscale = 1.0 / ((hp.n_conv + 1) as f32).sqrt();
        let (to, add) = if v.starts { (v.x + 1, 0) } else { (v.x, 1) };
        let ring = 2 * il * n * 4;
        if t > 1 {
            m.convolve(g, given, gpu, ip, |l| &l.post_conv, ring, (to, add), (t, alone));
            return Ok(());
        }
        let access = (m.a.part(..n), m.rings_n.part_mut(ring..ring + n * 4), m.stack.part_mut(to * tn..(to + 1) * tn));
        gpu.call(g, access, move |(a, mut ring, mut x)| {
            k.vector.conv_res(each(n, 1), &a, &w.layers[ip].post_conv, &mut ring, &mut x, n, pscale, add)
        });
        Ok(())
    }

    /// The q, k and v projections of layer `ip`, at the nodes, of the `nin` inputs of `t` tokens in `normed`, which the
    /// GPU copies to page-locked memory: of a token each node takes rows of each projection as many as another, of a
    /// batch its tokens so, in one launch. The GPU takes their products back, of a token to `qproj` one after another
    /// as the layer's `qkv` has their rows, of a batch q's to `qproj`, and k's and v's after the rows of their rings.
    #[allow(clippy::too_many_arguments)]
    fn qkv_at_nodes<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        ip: usize,
        nin: usize,
        (t, alone): (usize, bool),
    ) -> Result<()> {
        let c = &given.cuda;
        let m = self;
        let (n, l) = (given.hp.n_embd, &given.weights.layers[ip]);
        let tn = t * n;
        let msgs = Row::msgs(alone);
        let normed = m.ins_y.part(msgs * tn..(msgs + nin) * tn);
        gpu.call(g, (normed, m.normed_host.part_mut(..nin * tn)), move |(x, mut y)| c.copy(&mut y, &x));
        let (ats, inputs) = ([&l.q.at, &l.k.at, &l.v.at].map(Range::clone), [0, 1.min(nin - 1), 2.min(nin - 1)]);
        let copies = given.qkv.get(ip).ok_or("a layer past the projections")?;
        for (p, (&(place, threads), qkv)) in cpus.iter().zip(copies).enumerate() {
            let tokens = if t == 1 { 0..1 } else { share(t, p, cpus.len()) };
            // Each projection's rows that the node takes, and where its products go.
            let [rq, rk, rv] = ats.clone().map(|at| match t {
                1 => {
                    let r = node_rows(at.len(), p, cpus.len());
                    (at.start + r.start..at.start + r.end, r)
                }
                _ => (at.clone(), tokens.start * at.len()..tokens.end * at.len()),
            });
            let ys = (m.q_host.part_mut(rq.1), m.k_host.part_mut(rk.1), m.v_host.part_mut(rv.1));
            let (qkv, rows) = (qkv.clone(), [rq.0, rk.0, rv.0]);
            place.call(g, (m.normed_host.part(..nin * tn), ys), move |(x, (yq, yk, yv))| -> Done {
                let x = |j: usize| x.get(j * tn + tokens.start * n..j * tn + tokens.end * n).ok_or("an input past");
                let [rq, rk, rv] = rows.clone();
                let jobs = [(rq, x(inputs[0])?, yq), (rk, x(inputs[1])?, yk), (rv, x(inputs[2])?, yv)];
                Ok(qkv.products(place.grid(1, threads), jobs)?)
            });
        }
        let ends = [&m.q_host, &m.k_host, &m.v_host];
        for (which, (from, at)) in ends.into_iter().zip(ats).enumerate() {
            let rows = at.len();
            let to = match (t, which) {
                (1, _) => m.qproj_act.part_mut(at),
                (_, 0) => m.qproj_act.part_mut(..t * rows),
                (_, 1) => m.kproj.part_mut(3 * rows..(3 + t) * rows),
                _ => m.vproj.part_mut(3 * rows..(3 + t) * rows),
            };
            gpu.call(g, (from.part(..t * rows), to), move |(x, mut y)| c.copy(&mut y, &x));
        }
        Ok(())
    }

    /// The short convolution of a batch's `t` rows of `a`, the inputs after the 3 of its ring `ring..ring + 4n` of
    /// `rings_n`, by the weights `conv` of layer `ip`'s: onto row `to.0` of the streams, added where `to.1` is 1,
    /// written over it where 0. The batch's last 3 inputs go to the ring; of tokens each alone, where the steps keep
    /// the rings after each, those, in the same launch, of which the step's end has the ring.
    #[allow(clippy::too_many_arguments)]
    fn convolve<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        ip: usize,
        conv: fn(&Layer) -> &Buffer<f32>,
        ring: usize,
        (to, add): (usize, u32),
        (t, alone): (usize, bool),
    ) {
        let (k, w) = (&given.kernels, &given.weights);
        let m = self;
        let n = given.hp.n_embd;
        let tn = t * n;
        let pscale = 1.0 / ((given.hp.n_conv + 1) as f32).sqrt();
        let (drafts, ln) = (m.drafts(), m.rings_n.len());
        let (rings, x) = (m.rings_n.part(ring..ring + n * 4), m.stack.part_mut(to * tn..(to + 1) * tn));
        if alone && drafts {
            let access = (m.a.part(..tn), rings, x, m.hist_n.part_mut(ring..ring + (t - 1) * ln + n * 4));
            gpu.call(g, access, move |(a, r, mut x, mut h)| -> Done {
                let (c, quads) = (conv(&w.layers[ip]), ln / 4);
                Ok(k.vector.conv_batch::<1>(each(n, t), &a, &r, c, &mut x, &mut h, n, n, t, quads, pscale, add)?)
            });
            return;
        }
        gpu.call(g, (m.a.part(..tn), rings, x, m.hist_n.part_mut(..0)), move |(a, r, mut x, mut h)| -> Done {
            let c = conv(&w.layers[ip]);
            Ok(k.vector.conv_batch::<0>(each(n, t), &a, &r, c, &mut x, &mut h, n, n, t, 0, pscale, add)?)
        });
        gpu.call(g, (m.a.part(..tn), m.rings_n.part_mut(ring..ring + n * 4)), move |(a, mut r)| {
            k.vector.ring(each(n, 1), &a, &mut r, n, n, t)
        });
    }

    /// The experts of a visit: their input, mixed, controlled and normed; the router; the cache's experts on the GPU,
    /// and each node's part of the others; and their sum, convolved, onto the stream.
    fn experts<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        v: Visit,
        (t, alone): (usize, bool),
    ) -> Result<()> {
        let (k, w, c) = (&given.kernels, &given.weights, &given.cuda);
        let m = self;
        let hp = &given.hp;
        let (n, eps, ip, il) = (hp.n_embd, hp.eps, v.ip, v.il);
        let tn = t * n;
        let l = &given.weights.layers[ip];
        let lp = l.controllers.as_ref().filter(|_| v.looped).is_some();
        let x = if v.starts { v.x + 1 } else { v.x };
        let s = x + 1;
        let outs = (m.q_ffn.part_mut(..tn), m.inv.part_mut(Inv::FFN * t..(Inv::FFN + 1) * t));
        gpu.call(g, (m.stack.part(..s * tn), outs), move |(stack, (mut out, mut inv))| {
            mix(k, s, &stack, &w.layers[ip].ffn_q, (&mut out, &mut inv), (n, eps), 1, (t, true))
        });
        let src = if lp {
            m.control(g, given, gpu, ip, 3..4, Cur::Ffn, (t, alone));
            m.ins_y.part(Row::CTL * tn..(Row::CTL + 1) * tn)
        } else {
            m.q_ffn.part(..tn)
        };
        // A batch's input normed, for its router and the experts; a token's router and route norm it.
        let (scale, e) = (hp.w_scale, hp.n_expert);
        let cached = &given.cached;
        // The experts and their weights, on the GPU and for the nodes, with the input.
        let (used, outs) = (m.ids.part_mut(..t * USED), (m.wts.part_mut(..t * USED), m.places.part_mut(..t * USED)));
        let host = (m.xn_host.part_mut(..tn), m.ids_host.part_mut(..t * USED), m.wts_host.part_mut(..t * USED));
        let (inputs, logits) = ((src, m.att_xn.part_mut(..tn)), m.logits_r.part_mut(..t * e));
        // Of tokens each alone, their input quantized too, for the cache's experts.
        let q = &mut m.x_q;
        let quantized = (q.0.part_mut(..tn / 8), q.1.part_mut(..tn / 64), q.2.part_mut(..t));
        let access = ((inputs, logits, used, outs), (quantized, host));
        gpu.call(
            g,
            access,
            move |(((x, mut xn), mut logits, mut ids, outs), ((mut qc, mut qs, mut qg), host))| -> Done {
                let ((mut wts, mut slots), (l, (mut xh, mut ih, mut wh), c)) =
                    (outs, (&w.layers[ip], host, cached[ip].borrow()));
                let (norm, bias, table) = (&l.ffn_norm, &l.router_bias, &c.table);
                let steps = n / 64;
                let lays = match (alone, t) {
                    (true, 1) => {
                        gemv_normed(k, &l.router, &x, norm, &mut logits, eps, Tokens::of(t, n, e))?;
                        1
                    }
                    // A batch's input normed into `xn`, of which the route reads none; of tokens each alone, the route
                    // norms it again, for the experts.
                    _ => {
                        k.products.norm(norms(t), &x, norm, &mut xn, (n / 4) as u32, t, eps)?;
                        product(k, &l.router, &xn, &mut logits, t)?;
                        usize::from(alone)
                    }
                };
                let (ids, wts, xn) = (&mut ids, &mut wts, &mut xn);
                let g = Grid::of([1, t, 1], [(4 * steps).next_multiple_of(32).max(128), 1 + lays, 1]);
                k.experts.route(
                    g, &logits, bias, table, &x, norm, ids, wts, &mut slots, xn, &mut xh, &mut qc, &mut qs, &mut qg,
                    &mut ih, &mut wh, t, steps, scale, eps,
                )?;
                Ok(())
            },
        );
        if alone {
            m.token_experts(g, given, gpu, cpus, v, t);
            return Ok(());
        }
        // The cache's experts, in items that the host groups; and those that the GPU streams, chosen by what each part
        // costs, in rounds of items after them.
        let (held, slots) = (given.cached[ip].borrow().held.clone(), given.cached[ip].borrow().slots);
        let format = given.cached[ip].borrow().format;
        let cost = given.stream.as_ref().map(|s| (s.borrow().cost.clone(), s.borrow().round));
        // The tokens' inputs quantized, which each round's gate and up take: as the host groups the pairs, which they
        // need not wait for. Of steps of 2048 tokens, the GPU's first group of a visit began a median 297 us after the
        // routing where it came after the grouping, and 260 so.
        if slots > 0 || given.stream.is_some() {
            let q = (&mut m.x_q.0, &mut m.x_q.1, &mut m.x_q.2);
            gpu.call(g, (m.att_xn.part(..tn), q), move |(x, (mut qc, mut qs, mut qg))| {
                quantize::<0>(k, format, &x, (t, n), (&mut qc, &mut qs, &mut qg))
            });
        }
        let (cpu0, uses) = (cpus[0].0, &given.uses);
        let mut order = vec![];
        let access = (&mut m.items_host, &mut m.seats_host);
        let mut first = vec![];
        cpu0.call(
            g,
            ((m.ids_host.part(..t * USED), &m.guess), access, (&mut m.count, &mut m.stream_of)),
            move |((ids, guess), (items, seats), (count, stream_of))| -> Done {
                // The cache's experts, in section 0, and those of each round that the GPU streams in one after: first
                // those whose copies began before the routing, of which the cache's and those not picked have no
                // pairs.
                let (held, picked) = (held.all(), picked(ids));
                uses.add(ip, &picked, &held);
                let mut places: [(u32, u32); EXPERTS] =
                    std::array::from_fn(|e| (if held[e] == NONE { NONE } else { 0 }, held[e]));
                stream_of.fill(NONE);
                if let Some((cost, each)) = &cost {
                    first.clear();
                    first.extend(guess.iter().filter(|_| !alone).take_while(|&&e| e != NONE).map(|&e| e as usize));
                    stream::choose(&picked, &held, cost.of(format), &first, &mut order);
                    for (r, round) in order.chunks(*each).enumerate() {
                        for (z, &e) in round.iter().enumerate() {
                            stream_of[e] = (r * each + z) as u32;
                            if held[e] == NONE {
                                places[e] = (1 + r as u32, z as u32);
                            }
                        }
                    }
                }
                Ok(group((&places, &picked), (items, seats), count)?)
            },
        );
        // The host's have room for the items of any batch, and the GPU's for those of this one. The GPU gives the pairs
        // their rows, beside the quantizing: of a prompt's steps of 4096 tokens, where the host did and the SMs copied
        // what it wrote, the GPU waited 0.2 ms of each visit for them.
        let (ni, pairs) = (m.items.len(), t * USED);
        let from = (&m.count, m.items_host.part(..ni), &m.seats_host, m.ids.part(..pairs));
        let to = (&mut m.items, &mut m.seats, &mut m.taken, &mut m.toks, m.rows.part_mut(..pairs));
        gpu.call(g, (from, to), move |((count, items, seats, ids), to)| -> Done {
            let (mut i, mut s, mut taken, mut toks, mut rows) = to;
            let end = count.iter().sum::<u32>() as usize;
            let (n, room, lanes) = (2 * end, 32 * end, 256);
            if room > toks.len() {
                return Err(format!("{end} items of experts, for room of {}", toks.len() / 32).into());
            }
            let g = Grid::of([(n + 3 * EXPERTS + room).div_ceil(lanes), 1, 1], [lanes, 1, 1]);
            k.experts.lay(g, &items, &mut i, n, &seats, &mut s, 2 * EXPERTS, &mut taken, EXPERTS, &mut toks, room)?;
            let g = Grid::of([pairs.div_ceil(lanes), 1, 1], [lanes, 1, 1]);
            Ok(k.experts.seat(g, &ids, &s, &mut taken, &mut toks, &mut rows, pairs, room)?)
        });
        // The input of the tokens that the nodes have experts of, whose pairs have no row of the GPU's, to the host. Of
        // a prompt of 8192 tokens, 28% of the tokens of a visit had an expert that the cache did not hold, and
        // 3.9% one that the GPU did not stream either: copied before the grouping, they slowed the bus's copies of the
        // experts.
        let access = (m.rows.part(..t * USED), m.att_xn.part(..tn), m.xn_host.part_mut(..tn));
        gpu.call(g, access, move |(rows, xn, mut xh)| -> Done {
            let octs = (n / 8) as u32;
            Ok(k.experts.to_host(Grid::of([t, 1, 1], [128, 1, 1]), &rows, &xn, &mut xh, t, octs)?)
        });
        // The copies of the experts that the GPU streams, beside the work of the cache's.
        if let Some(st) = &given.stream {
            let mut order = vec![];
            gpu.call(g, &m.stream_of, move |stream_of| {
                order.clear();
                order.extend((0..crate::shape::EXPERTS).filter(|&e| stream_of[e] != NONE));
                order.sort_by_key(|&e| stream_of[e]);
                st.borrow_mut().begin(c, ip, &order)
            });
        }
        let (hp, nff) = (&given.hp, hp.n_ff_exp);
        if slots > 0 {
            let x = (&m.x_q.0, &m.x_q.1, &m.x_q.2);
            let access = ((&m.count, &m.items, &m.toks), x, &mut m.qproj_act);
            gpu.call(g, access, move |((count, items, toks), (qc, qs, qg), mut act)| {
                let (c, y) = (given.cached[ip].borrow(), count.first().map_or(0, |&y| y as usize));
                let (of, q) = ((c.format, y, t), (&qc, &qs, &qg));
                products::<1>(k, hp, (&c.gate_up, c.slots), &c.factors[0], (&items, &toks), q, &mut act, of)
            });
            let q = (&mut m.act_q.0, &mut m.act_q.1, &mut m.act_q.2);
            let access = ((&m.count, &m.items, &m.toks), &m.qproj_act, &mut m.ins_y);
            gpu.call(g, (access, q), move |(((count, items, toks), act, mut out), (mut qc, mut qs, mut qg))| {
                let (c, y) = (given.cached[ip].borrow(), count.first().map_or(0, |&y| y as usize));
                quantize::<1>(k, c.format, &act, (32 * y, nff), (&mut qc, &mut qs, &mut qg))?;
                let (of, q) = ((c.format, y, t), (&qc, &qs, &qg));
                products::<0>(k, hp, (&c.down, c.slots), &c.factors[1], (&items, &toks), q, &mut out, of)
            });
        }
        if let Some(st) = &given.stream {
            let mut order = vec![];
            let access = ((&m.count, &m.stream_of, &m.items, &m.toks), (&m.x_q.0, &m.x_q.1, &m.x_q.2));
            let q = (&mut m.act_q.0, &mut m.act_q.1, &mut m.act_q.2);
            let outs = (&mut m.qproj_act, &mut m.ins_y, q);
            gpu.call(g, (access, outs), move |(read, (mut act, mut y, (mut qc, mut qs, mut qg)))| {
                let ((count, stream_of, items, toks), (xc, xs, xg)) = read;
                order.clear();
                order.extend((0..crate::shape::EXPERTS).filter(|&e| stream_of[e] != NONE));
                order.sort_by_key(|&e| stream_of[e]);
                if order.is_empty() {
                    return Ok(());
                }
                let first = count.first().map_or(0, |&y| y as usize);
                let (cached, rounds) =
                    (given.cached[ip].borrow(), (order.as_slice(), count.get(1..).unwrap_or_default(), first));
                let outs = (&mut act, &mut y, (&mut qc, &mut qs, &mut qg));
                st.borrow_mut().run((c, k, hp), &cached, ip, rounds, (&items, &toks), (&xc, &xs, &xg), outs, t)
            });
        }
        // Each node's part of the others, which says what a group of an expert's tokens costs it.
        m.node_experts(g, given, cpus, ip, (t, true));
        // Their sum, convolved, onto the stream.
        let nodes = cpus.len();
        let (most, len) = (t * USED, n / 2 / nodes);
        let access = (&m.count, &m.ins_y, m.wts.part(..t * USED), m.rows.part(..t * USED));
        let cpu = (m.cpu.part(..t * USED * n), m.picks_host.part(..t * USED));
        gpu.call(g, (access, cpu, m.a.part_mut(..tn)), move |(sums, (cpu, picks), mut a)| {
            let (count, y, wts, rows) = sums;
            let (g, pairs, ex) = (each(n / 2, t), 32 * count.iter().sum::<u32>(), &k.experts);
            match nodes {
                1 => ex.moe_sum::<1>(g, &y, &wts, &rows, &cpu, &picks, &mut a, n / 2, t, pairs, most, len)?,
                2 => ex.moe_sum::<2>(g, &y, &wts, &rows, &cpu, &picks, &mut a, n / 2, t, pairs, most, len)?,
                4 => ex.moe_sum::<4>(g, &y, &wts, &rows, &cpu, &picks, &mut a, n / 2, t, pairs, most, len)?,
                8 => ex.moe_sum::<8>(g, &y, &wts, &rows, &cpu, &picks, &mut a, n / 2, t, pairs, most, len)?,
                _ => return Err(format!("{nodes} nodes; the engine has 1, 2, 4 or 8").into()),
            }
            Done::Ok(())
        });
        m.convolve(g, given, gpu, ip, |l| &l.ffn_conv, (2 * il + 1) * n * 4, (x, 1), (t, false));
        Ok(())
    }

    /// Each node's part of the experts of `t` tokens: of their 8, those whose expert the cache has no slot for, and of
    /// a batch, `batch`, that the GPU does not stream either, as `stream_of` says. Each node's [`Experts::up`] of its
    /// pairs, and when all the nodes' activations are there, its [`Experts::down`] of its rows, each pick's output at
    /// its slot of `cpu`, which node 0 writes into `picks_host`, `NONE` of the GPU's picks. A token's input is read
    /// where it has a pick of the nodes'. Of a batch, what the nodes took says what a group of an expert's tokens
    /// costs them; of tokens, node 0 counts the uses of the experts.
    fn node_experts<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        cpus: &[(CpuPlace, usize)],
        ip: usize,
        (t, batch): (usize, bool),
    ) {
        let m = self;
        let (n, nff, nodes) = (given.hp.n_embd, given.hp.n_ff_exp, cpus.len());
        let (most, len) = (t * USED, n / nodes);
        let (held, format) = (given.cached[ip].borrow().held.clone(), given.cached[ip].borrow().format);
        let cost = given.stream.as_ref().filter(|_| batch).map(|s| s.borrow().cost.clone());
        // The node's picks, each a token's number and an expert's, and the number of each of the tokens' 8s.
        let all = held.clone();
        let choose = move |ids: &[u32], stream_of: &[u32], picks: &mut Vec<(usize, usize)>, at: &mut Vec<usize>| {
            picks.clear();
            at.clear();
            for (i, &id) in ids.iter().enumerate() {
                let e = id as usize;
                if held.get(e) == NONE && (!batch || stream_of.get(e) == Some(&NONE)) {
                    picks.push((i / USED, e));
                    at.push(i);
                }
            }
        };
        let grid = move |place: CpuPlace, threads: usize| match batch {
            true => place.grid(1, threads),
            false => place.grid(1, threads).spin(NODE_SPIN),
        };
        for (p, &(place, threads)) in cpus.iter().enumerate() {
            let (node, room, choose, all) =
                (given.at_nodes[ip][p].clone(), m.rooms[p].clone(), choose.clone(), all.clone());
            let uses = (p == 0 && !batch).then_some(&given.uses);
            let ((mut picks, mut at), own) = ((vec![], vec![]), node.pairs());
            let reads = (m.xn_host.part(..t * n), m.ids_host.part(..most), &m.stream_of);
            let table = if p == 0 { ..most } else { ..0 };
            let writes = (m.acts.part_mut(most * own.start..most * own.end), m.picks_host.part_mut(table));
            place.call(g, (reads, writes), move |((xn, ids, stream_of), (act, table))| -> Done {
                if let Some(uses) = uses {
                    uses.add(ip, &picked(ids), &all.all());
                }
                choose(ids, stream_of, &mut picks, &mut at);
                table.fill(NONE);
                if picks.is_empty() {
                    return Ok(());
                }
                let mut room = room.lock().map_err(|_| "a node's room was left by a call that panicked")?;
                let start = Instant::now();
                node.up(grid(place, threads), xn, &picks, &mut room.0, &mut act[..picks.len() * own.len()])?;
                room.1 = start.elapsed().as_secs_f64();
                if !table.is_empty() {
                    for (&i, &slot) in at.iter().zip(room.0.slots()) {
                        table[i] = slot as u32;
                    }
                }
                Ok(())
            });
        }
        let owns: Vec<Range<usize>> = (0..nodes).map(|q| experts::pairs(nff, q, nodes)).collect();
        for (p, &(place, threads)) in cpus.iter().enumerate() {
            let (node, room, choose, owns) =
                (given.at_nodes[ip][p].clone(), m.rooms[p].clone(), choose.clone(), owns.clone());
            let (mut picks, mut at, cost) = (vec![], vec![], cost.clone());
            let reads = (m.ids_host.part(..most), &m.stream_of, m.acts.part(..most * nff));
            let out = m.cpu.part_mut(p * most * len..(p + 1) * most * len);
            place.call(g, (reads, out), move |((ids, stream_of, acts), out)| -> Done {
                choose(ids, stream_of, &mut picks, &mut at);
                if picks.is_empty() {
                    return Ok(());
                }
                let parts: Vec<&[f32]> =
                    owns.iter().map(|o| &acts[most * o.start..][..picks.len() * o.len()]).collect();
                let mut room = room.lock().map_err(|_| "a node's room was left by a call that panicked")?;
                let start = Instant::now();
                node.down(grid(place, threads), &parts, &picks, &mut room.0, &mut out[..picks.len() * len])?;
                if let Some(cost) = &cost {
                    let mut each = [0usize; EXPERTS];
                    picks.iter().for_each(|&(_, e)| each[e] += 1);
                    let groups = each.iter().map(|c| c.div_ceil(4)).sum();
                    cost.took(format, groups, room.1 + start.elapsed().as_secs_f64());
                }
                Ok(())
            });
        }
    }

    /// The experts of a token, after the router: the cache's on the GPU, each node's part of the others, and their sum,
    /// convolved, onto the stream. Of `t` tokens each alone, each token's so: the GPU's of all at once, the token along
    /// x, the nodes' of all at once too, and their sums, then convolved as a batch's are.
    fn token_experts<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        v: Visit,
        t: usize,
    ) {
        let (k, w, e) = (&given.kernels, &given.weights, &given.cached);
        let m = self;
        let hp = &given.hp;
        let (n, nff, ip, il) = (hp.n_embd, hp.n_ff_exp, v.ip, v.il);
        let tn = t * n;
        let x = if v.starts { v.x + 1 } else { v.x };
        let slots = given.cached[ip].borrow().slots;
        if slots > 0 {
            let (most, words) = (t * USED, t * USED * nff / 2);
            // Of NVFP4, the input as `route` quantized it; of MXFP8, quantized here.
            let q = (&mut m.x_q.0, &mut m.x_q.1, &mut m.x_q.2);
            let access = ((m.ids.part(..most), m.places.part(..most), m.att_xn.part(..tn)), q, &mut m.qproj_act);
            gpu.call(g, access, move |((ids, places, x), (mut qc, mut qs, mut qg), mut act)| -> Done {
                let c = e[ip].borrow();
                if c.format == Format::Mxfp8 {
                    quantize::<0>(k, c.format, &x, (t, n), (&mut qc, &mut qs, &mut qg))?;
                }
                let (q, of) = ((&qc, &qs, &qg), (c.format, t));
                alone::<1>(k, hp, (&c.gate_up, c.slots), &c.factors[0], (&ids, &places), q, &mut act, of)
            });
            let q = (&mut m.act_q.0, &mut m.act_q.1, &mut m.act_q.2);
            let routed = (m.ids.part(..most), m.places.part(..most));
            let access = (routed, m.qproj_act.part(..words), (q, &mut m.ins_y));
            gpu.call(g, access, move |((ids, places), act, ((mut qc, mut qs, mut qg), mut y))| -> Done {
                let c = e[ip].borrow();
                quantize::<1>(k, c.format, &act, (most, nff), (&mut qc, &mut qs, &mut qg))?;
                let (q, of) = ((&qc, &qs, &qg), (c.format, t));
                alone::<0>(k, hp, (&c.down, c.slots), &c.factors[1], (&ids, &places), q, &mut y, of)
            });
        }
        // Each node's part of the others, of the tokens at once, each token's as of it alone.
        m.node_experts(g, given, cpus, ip, (t, false));
        // Their sum, convolved, onto the stream: of a token, in one launch; of tokens each alone, the sums as one
        // token's, and their convolutions as a batch's, which are each as a token's.
        let nodes = cpus.len();
        let pscale = 1.0 / ((hp.n_conv + 1) as f32).sqrt();
        let ring = (2 * il + 1) * n * 4;
        let (most, len) = (t * USED, n / 2 / nodes);
        let cpu = (m.cpu.part(..t * USED * n), m.picks_host.part(..t * USED));
        if t > 1 {
            let access = (&m.ins_y, m.wts.part(..t * USED), m.ids.part(..t * USED), cpu);
            gpu.call(g, (access, m.a.part_mut(..tn)), move |((y, wts, ids, (cpu, picks)), mut a)| -> Done {
                let (c, ex) = (e[ip].borrow(), &k.experts);
                let (g, slots, table) = (each(n, t), c.slots, &c.table);
                match nodes {
                    1 => {
                        ex.moe_rows::<1>(g, &y, &wts, &ids, table, &cpu, &picks, &mut a, n / 2, slots, t, most, len)?
                    }
                    2 => {
                        ex.moe_rows::<2>(g, &y, &wts, &ids, table, &cpu, &picks, &mut a, n / 2, slots, t, most, len)?
                    }
                    4 => {
                        ex.moe_rows::<4>(g, &y, &wts, &ids, table, &cpu, &picks, &mut a, n / 2, slots, t, most, len)?
                    }
                    8 => {
                        ex.moe_rows::<8>(g, &y, &wts, &ids, table, &cpu, &picks, &mut a, n / 2, slots, t, most, len)?
                    }
                    _ => return Err(format!("{nodes} nodes; the engine has 1, 2, 4 or 8").into()),
                }
                Ok(())
            });
            m.convolve(g, given, gpu, ip, |l| &l.ffn_conv, ring, (x, 1), (t, true));
            return;
        }
        let access = (
            (&m.ins_y, m.wts.part(..USED), m.places.part(..USED), cpu),
            (m.rings_n.part_mut(ring..ring + n * 4), m.stack.part_mut(x * n..(x + 1) * n)),
        );
        gpu.call(g, access, move |((y, wts, places, (cpu, picks)), (mut ring, mut x))| -> Done {
            let (c, conv) = (e[ip].borrow(), &w.layers[ip].ffn_conv);
            let (g, slots, ex) = (each(n, 1), c.slots, &k.experts);
            let (r, s) = ((&mut ring, &mut x), (n / 2, slots, most, len, pscale));
            match nodes {
                1 => ex.moe_res::<1>(g, &y, &wts, &places, &cpu, &picks, conv, r.0, r.1, s.0, s.1, s.2, s.3, s.4)?,
                2 => ex.moe_res::<2>(g, &y, &wts, &places, &cpu, &picks, conv, r.0, r.1, s.0, s.1, s.2, s.3, s.4)?,
                4 => ex.moe_res::<4>(g, &y, &wts, &places, &cpu, &picks, conv, r.0, r.1, s.0, s.1, s.2, s.3, s.4)?,
                8 => ex.moe_res::<8>(g, &y, &wts, &places, &cpu, &picks, conv, r.0, r.1, s.0, s.1, s.2, s.3, s.4)?,
                _ => return Err(format!("{nodes} nodes; the engine has 1, 2, 4 or 8").into()),
            }
            Ok(())
        });
    }

    /// Writes to `g` the copies that save what `saved` is of the sequence at `pos`, or with `back` that bring it back
    /// to it from `len` tokens: and the positions of the window of `pos` that the rings of full attention have moved
    /// past, from the nodes. The sliding windows' rows are [`windows`](Memory::windows)'.
    #[allow(clippy::too_many_arguments)]
    pub fn save<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        saved: Saved,
        pos: usize,
        back: bool,
        len: usize,
    ) {
        let m = self;
        let (cuda, which) = (&given.cuda, saved as usize);
        // The rings of K, then those of V.
        let half = m.rings_k.len();
        match back {
            true => {
                copy!(g, gpu, cuda, m.saved_kv[which], ..half, m.rings_k, ..);
                copy!(g, gpu, cuda, m.saved_kv[which], half.., m.rings_v, ..);
                copy!(g, gpu, cuda, m.saved_n[which], .., m.rings_n, ..);
            }
            false => {
                copy!(g, gpu, cuda, m.rings_k, .., m.saved_kv[which], ..half);
                copy!(g, gpu, cuda, m.rings_v, .., m.saved_kv[which], half..);
                copy!(g, gpu, cuda, m.rings_n, .., m.saved_n[which], ..);
            }
        }
        if let Some(far) = m.far.as_ref().filter(|_| back) {
            for (j, &il) in m.kv.full.iter().enumerate() {
                far.back(g, gpu, &given.kernels, &m.kv, il, j, pos, len);
            }
        }
    }

    /// Writes to `g` the copies that save to the host the rows of each sliding window that the token at `pos` reads,
    /// but its own, those of the keys of the token before, or with `back` that bring them back.
    pub fn windows<'e>(&mut self, g: &mut W<'e>, given: &'e Given, gpu: QueuePlace<Gpu>, pos: usize, back: bool) {
        let m = self;
        let (cuda, window) = (&given.cuda, given.hp.n_swa);
        if pos == 0 {
            return;
        }
        for (k, &il) in m.swa.iter().enumerate() {
            let cap = m.kv.rows[il];
            let mut done = 0;
            for (row, count) in keys(pos - 1, cap, window).into_iter().filter(|l| l.1 > 0) {
                for values in 0..2 {
                    let (c, kv) = (cuda.clone(), m.kv.clone());
                    let (live, kept) = (row * KV, ((2 * k + values) * window + done) * KV);
                    let (live, kept) = (live..live + count * KV, kept..kept + count * KV);
                    match back {
                        true => gpu.call(g, m.windows.part(kept), move |w| -> Done {
                            let (caches, at) = kv.caches(il)?;
                            let mut cache = caches.get(values).ok_or("a cache past K and V")?.borrow_mut();
                            let live = at.start + live.start..at.start + live.end;
                            Ok(c.copy(&mut cache.part_mut(live)?, &w)?)
                        }),
                        false => gpu.call(g, m.windows.part_mut(kept), move |mut w| -> Done {
                            let (caches, at) = kv.caches(il)?;
                            let cache = caches.get(values).ok_or("a cache past K and V")?.borrow();
                            let live = at.start + live.start..at.start + live.end;
                            Ok(c.copy(&mut w, &cache.part(live)?)?)
                        }),
                    };
                }
                done += count;
            }
        }
    }

    /// Controllers `cs` of layer `ip`'s visit, of each of `t` tokens: of their inputs, at `at`, and their messages, into
    /// the rows of `ins_y` from [`Row::CTL`] on. Their gates are of the input and the message normed, by the inverses
    /// of their rms, which `mix` wrote. Of tokens `alone` the kernels are others, whose sums are in the same order.
    #[allow(clippy::too_many_arguments)]
    fn control<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        ip: usize,
        cs: Range<usize>,
        at: Cur,
        (t, alone): (usize, bool),
    ) {
        let (k, w) = (&given.kernels, &given.weights);
        let m = self;
        let (n, count) = (given.hp.n_embd, cs.len());
        let tn = t * n;
        // A controller's words of its down product, and of its forget and gain rows; and the sums of each gate.
        let (downs, fgs, sums) = (GATES * n, n * GATES, if alone { 8 } else { 1 });
        let (first, held) = match at {
            Cur::Ins(rows) => (Inv::INS, rows),
            Cur::Ffn => (Inv::FFN, 1),
        };
        let (ins, msgs) = (Row::ins(held, alone), Row::msgs(alone));
        let x = match at {
            Cur::Ins(_) => m.ins_y.part(ins * tn..(ins + held) * tn),
            Cur::Ffn => m.q_ffn.part(..tn),
        };
        let access = (
            (x, m.ins_y.part((msgs + cs.start) * tn..(msgs + cs.end) * tn)),
            (
                m.inv.part(first * t..(first + held) * t),
                m.inv.part((Inv::MSGS + cs.start) * t..(Inv::MSGS + cs.end) * t),
            ),
            m.gates.part_mut(..count * t * sums * GATES),
        );
        // The rows from a controller's inputs to the next's.
        let (of, apart) = (cs.clone(), if held > 1 { t } else { 0 });
        gpu.call(g, access, move |((x, msg), (ix, im), mut y)| -> Done {
            let down = &w.layers[ip].controllers.as_ref().ok_or("no controllers")?.down.w;
            let down = down.part(of.start * downs..of.end * downs)?;
            let (quads, runs) = (GATES / 4, n / 8);
            if !alone {
                let grid = Grid::of([1, t.div_ceil(32), count], [4, 8, 8]);
                return Ok(k.vector.gates(grid, &down, &x, &msg, &ix, &im, &mut y, quads, runs, t, apart)?);
            }
            if n > 2304 || t > ALONE {
                return Err(format!("controllers of {n} channels, of {t} tokens each alone").into());
            }
            let grid = Grid::of([GATES / 16, 8, count], [4, 8, 2]);
            Ok(k.vector.gates_alone(grid, &down, &x, &msg, &ix, &im, &mut y, quads, runs, t, apart)?)
        });
        // Each controller's, or all of them at once where no output is in an input's place.
        let each = if held > 1 && !alone { 1 } else { count };
        for of in (0..count).step_by(each).map(|c| c..c + each) {
            // Of the visit's rows, the outputs' to write, and the inputs and the messages to read, one after another.
            let first = if held > 1 { of.start } else { 0 };
            let (rows, _) = m.ins_y.part_mut(..).split_at((msgs + cs.start + of.end) * tn);
            let (rows, msg) = rows.split_at((msgs + cs.start + of.start) * tn);
            let (rows, cur) = rows.split_at((ins + first) * tn);
            let out = rows.split_at((Row::CTL + of.end) * tn).0.split_at((Row::CTL + of.start) * tn).1;
            let x = match at {
                Cur::Ins(_) => Read::from(cur.split_at(held.min(each) * tn).0),
                Cur::Ffn => m.q_ffn.part(..tn),
            };
            let gate = t * sums * GATES;
            let access = ((x, Read::from(msg)), m.gates.part(of.start * gate..of.end * gate), out);
            let fg = (cs.start + of.start) * fgs..(cs.start + of.end) * fgs;
            gpu.call(g, access, move |((cur, msg), gates, mut out)| -> Done {
                if !n.is_multiple_of(8) {
                    return Err(format!("controllers of {n} channels, not of 8 each").into());
                }
                let fg = w.layers[ip].controllers.as_ref().ok_or("no controllers")?.fg.part(fg.clone())?;
                let quads = n / 4;
                match alone {
                    true => {
                        let grid = Grid::of([(n / 8).div_ceil(4), t.div_ceil(8), each], [4, 8, 4]);
                        k.vector.control::<8, 1>(grid, &cur, &msg, &gates, &fg, &mut out, quads, t, apart)?;
                    }
                    false => {
                        let grid = Grid::of([n.div_ceil(64), t.div_ceil(16), each], [4, 8, 1]);
                        k.vector.control::<1, 8>(grid, &cur, &msg, &gates, &fg, &mut out, quads, t, apart)?;
                    }
                }
                Ok(())
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::tests::packed_of;

    /// The token of each of `room` rows and the row of each pair of `ids`, as [`ik_gpu::experts`]' `seat` gives them by
    /// `seats` where an expert's pairs take its rows in order.
    fn seated(ids: &[u32], seats: &[u32], room: usize) -> (Vec<u32>, Vec<u32>) {
        let (mut toks, mut rows, mut taken) = (vec![u32::MAX; room], vec![NONE; ids.len()], [0u32; EXPERTS]);
        for (p, &id) in ids.iter().enumerate().filter(|&(_, &id)| seats[2 * id as usize] != NONE) {
            let (r, e) = (taken[id as usize], 2 * id as usize);
            let row = seats[e] + 8 * (r / 32) + (r / 8 % 4) * seats[e + 1] + r % 8;
            (taken[id as usize], toks[row as usize], rows[p]) = (r + 1, (p / USED) as u32, row);
        }
        (toks, rows)
    }

    /// `group` lays the pairs out by section and slot, each slot's in the order of the batch, as sorting the pairs
    /// does: of batches at random, of slots that hold all experts, some, none, and of the rounds after of streamed
    /// experts, 4 a round, whose rows of `toks` are `u32::MAX` where an item has fewer than 32 pairs.
    #[test]
    fn group_lays_the_pairs_out_by_slot_as_a_sort_does() {
        let mut r = ik_model::reference::Numbers::new(5);
        for (tokens, slots, streamed) in [(1, 128, 0), (7, 40, 5), (300, 100, 8), (2048, 6, 13), (64, 0, 0)] {
            let ids: Vec<u32> = (0..tokens * USED).map(|_| (r.word() >> 40) as u32 % 128).collect();
            let mut places = [(NONE, NONE); EXPERTS];
            for (e, place) in places.iter_mut().enumerate().filter(|(e, _)| e % 3 != 1 && (e * 7) % 128 < slots) {
                *place = (0, ((e * 7) % 128) as u32);
            }
            let others: Vec<usize> = (0..EXPERTS).filter(|&e| places[e].0 == NONE).take(streamed).collect();
            for (k, e) in others.into_iter().enumerate() {
                places[e] = (1 + k as u32 / 4, 3 - k as u32 % 4);
            }
            let room = 2 * tokens * USED + 64;
            let (mut items, mut seats, mut counts) = (vec![7; 2 * room], vec![7; 2 * EXPERTS], vec![9; 1 + EXPERTS]);
            group((&places, &picked(&ids)), (&mut items, &mut seats), &mut counts).unwrap();
            let (toks, rows) = seated(&ids, &seats, 32 * room);
            let mut sorted: Vec<((u32, u32), u32)> = (0..ids.len())
                .map(|p| (places[ids[p] as usize], p as u32))
                .filter(|(place, _)| place.0 != NONE)
                .collect();
            sorted.sort_unstable();
            let (mut first, sections) = (0, 1 + streamed.div_ceil(4));
            for (section, count) in counts.iter().enumerate() {
                let of: Vec<_> = sorted.iter().filter(|(place, _)| place.0 == section as u32).collect();
                let chunks: Vec<&[&((u32, u32), u32)]> =
                    of.chunk_by(|a, b| a.0 == b.0).flat_map(|run| run.chunks(32)).collect();
                assert_eq!(*count as usize, chunks.len(), "section {section}");
                assert!(section < sections || *count == 0);
                let count = chunks.len();
                for (y, chunk) in chunks.iter().enumerate() {
                    let ((_, slot), p) = *chunk[0];
                    assert_eq!(items[2 * (first + y)..2 * (first + y) + 2], [slot, ids[p as usize]]);
                    for i in 0..32 {
                        let row = 32 * first + 8 * (y + i / 8 * count) + i % 8;
                        let want = chunk.get(i).map_or(u32::MAX, |&&(_, p)| p / USED as u32);
                        assert_eq!(toks[row], want, "item {y}, pair {i}");
                        if let Some(&&(_, p)) = chunk.get(i) {
                            assert_eq!(rows[p as usize], row as u32);
                        }
                    }
                }
                first += count;
            }
            let unplaced = (0..ids.len()).filter(|&p| places[ids[p] as usize].0 == NONE);
            assert!(unplaced.into_iter().all(|p| rows[p] == NONE));
        }
    }

    /// The screened vocabulary head gives each token the most likely token of the full head's logits soft capped, as
    /// `argmax` gives it, bit for bit: of 8 tokens, 3 and 1; of inputs at random, of one of the head's rows, which a
    /// later row has again, of the last of the vocabulary, of 0s and of a NaN; and of the norm's weights near 1 and
    /// 200 times those, whose logits are past the cap, many equal there. Each tile's bounds hold its rows' logits; and
    /// of a token whose input is a row's, of weights near 1, the screen keeps a few tiles. It runs where a GPU is.
    #[test]
    fn the_screened_head_gives_the_most_likely_token_of_the_full_head() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (rows, vocab, n, cap, eps) = (4096, 3990, 2304, 30.0f32, 1e-5f32);
        let tiles = rows / 16;
        let mut seed = 7u64;
        let mut u = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let mut values: Vec<u16> = (0..rows * n).map(|_| ((0.05 * u()).to_bits() >> 16) as u16).collect();
        let (twin, again) = (2900, 3100);
        values.copy_within(twin * n..(twin + 1) * n, again * n);
        let words: Vec<u32> = values.chunks(2).map(|p| u32::from(p[0]) | u32::from(p[1]) << 16).collect();
        let head = packed_of(&cuda, &words, rows, n);
        let sketch = Sketch::of_packed(&cuda, &k, &head).unwrap();
        let near: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * u()).collect();
        let value = |r: usize, j: usize| f32::from_bits(u32::from(values[r * n + j]) << 16);
        enum Input {
            Random,
            Row(usize),
            Zero,
            Nan,
        }
        use Input::*;
        let cases = [
            vec![Random, Row(twin), Random, Zero, Random, Row(17), Nan, Random],
            vec![Row(vocab - 1), Random, Row(again)],
            vec![Row(1234)],
            vec![Random],
        ];
        for (times, case) in [1.0, 200.0].into_iter().flat_map(|t| cases.iter().map(move |c| (t, c))) {
            let count = case.len();
            let g: Vec<f32> = near.iter().map(|g| times * g).collect();
            let x: Vec<f32> = case
                .iter()
                .flat_map(|input| -> Vec<f32> {
                    match *input {
                        Random => (0..n).map(|_| u()).collect(),
                        Row(r) => (0..n).map(|j| value(r, j) / g[j]).collect(),
                        Zero => vec![0.0; n],
                        Nan => (0..n).map(|j| if j == 5 { f32::NAN } else { 1.0 }).collect(),
                    }
                })
                .collect();
            let (x, g) = (cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
            let tokens = Tokens::of(count, n, rows);
            let (mut y, mut most) = (cuda.alloc::<f32>(count * rows).unwrap(), cuda.alloc::<u32>(count).unwrap());
            let mut xn = cuda.alloc::<f32>(count * n).unwrap();
            head_product(&k, &head, (&x, &g), &mut xn, &mut y, eps, tokens, WHOLE).unwrap();
            let logits = y.read().unwrap();
            k.dense.softcap(each(count * rows, 1), &mut y, count * rows, cap).unwrap();
            let block = Grid::of([count, 1, 1], [1024, 1, 1]);
            k.dense.argmax(block, &y, rows / 4, vocab, &mut most).unwrap();
            let want = most.read().unwrap();
            let (mut xq, mut xs) = (cuda.alloc::<u32>(ALONE * n / 2).unwrap(), cuda.alloc::<f32>(ALONE * 4).unwrap());
            let (mut lo, mut hi) =
                (cuda.alloc::<f32>(ALONE * tiles).unwrap(), cuda.alloc::<f32>(ALONE * tiles).unwrap());
            let (mut keep, mut y) = (cuda.alloc::<u32>(tiles).unwrap(), cuda.alloc::<f32>(count * rows).unwrap());
            let screen = (&mut xq, &mut xs, &mut lo, &mut hi, &mut keep);
            let draw = None::<(&Buffer<u32>, &mut Buffer<f32>, f32, f32)>;
            let numbers = (eps, cap, vocab);
            screened_head(&k, &head, &sketch, (&x, &g), &mut xn, screen, &mut y, numbers, tokens, draw).unwrap();
            let q32 = rows / 4;
            k.dense.best(block, &y, &keep, &mut most, tiles, q32, vocab, cap).unwrap();
            assert_eq!(most.read().unwrap(), want, "{count} tokens, the norm's weights {times} times");
            let (lo, hi, kept) = (lo.read().unwrap(), hi.read().unwrap(), keep.read().unwrap());
            for (t, input) in case.iter().enumerate().filter(|(_, input)| !matches!(input, Nan)) {
                for i in 0..vocab.div_ceil(16) {
                    let of = &logits[t * rows + 16 * i..(t * rows + 16 * (i + 1)).min(t * rows + vocab)];
                    let greatest = of.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let (low, high) = (lo[t * tiles + i], hi[t * tiles + i]);
                    assert!(
                        low <= greatest && of.iter().all(|&v| v <= high),
                        "token {t}, tile {i}: {low} {high} {of:?}"
                    );
                }
                if let (1, Row(r)) = (count, input)
                    && times < 2.0
                {
                    let of = kept.iter().filter(|&&k| k != 0).count();
                    assert!(of < tiles / 16 && kept[r / 16] != 0, "{of} tiles of {tiles} kept of row {r}");
                }
            }
        }
    }

    /// The states that each mix of a step takes, as the reference's streams have them, by names: of the attention's
    /// inputs, of the messages of the pass before, and of the experts' input, at each visit; and the output's.
    fn reference(hp: &Hp) -> (Vec<[Vec<String>; 3]>, Vec<String>) {
        let (mut x, mut blocks) = ("e".to_string(), Vec::<String>::new());
        let (mut prelude, mut prelude_blocks, mut bank, mut pass_out) = (String::new(), 0, vec![], vec![]);
        let mut out = vec![];
        for (k, st) in hp.schedule().into_iter().enumerate() {
            if st.ip == hp.loop_start {
                if st.pass == 0 {
                    prelude = x.clone();
                    prelude_blocks = blocks.len();
                } else {
                    bank = blocks[prelude_blocks + 1..].to_vec();
                    pass_out = vec![std::mem::replace(&mut x, prelude.clone())];
                    blocks.truncate(prelude_blocks);
                }
            }
            let msgs = match st.pass > 0 {
                true => [bank.clone(), pass_out.clone()].concat(),
                false => vec![],
            };
            let attn = [blocks.clone(), vec![x.clone()]].concat();
            let a = format!("a{k}");
            if st.ip.is_multiple_of(hp.block_size) {
                blocks.push(x);
                x = a;
            } else {
                x = format!("({x}+{a})");
            }
            let ffn = [blocks.clone(), vec![x.clone()]].concat();
            x = format!("({x}+f{k})");
            out.push([attn, msgs, ffn]);
        }
        (out, [blocks, vec![x]].concat())
    }

    /// The same, as the step's rows of `stack` and `bank` have them.
    fn rows(hp: &Hp) -> (Vec<[Vec<String>; 3]>, Vec<String>) {
        let (visits, rows, last) = visits(hp).unwrap();
        let (mut stack, mut bank, mut prelude) = (vec![String::new(); rows], vec![String::new(); rows], String::new());
        stack[0] = "e".into();
        let mut out = vec![];
        for (k, v) in visits.iter().enumerate() {
            if v.keep {
                prelude = stack[v.x].clone();
            }
            if let Some((from, count, to)) = v.pass {
                bank[..count].clone_from_slice(&stack[from..from + count]);
                stack[to] = prelude.clone();
            }
            let msgs = match v.looped {
                true => bank[..v.bank].to_vec(),
                false => vec![],
            };
            let attn = stack[..=v.x].to_vec();
            let a = format!("a{k}");
            let x = match v.starts {
                true => {
                    stack[v.x + 1] = a;
                    v.x + 1
                }
                false => {
                    stack[v.x] = format!("({}+{a})", stack[v.x]);
                    v.x
                }
            };
            let ffn = stack[..=x].to_vec();
            stack[x] = format!("({}+f{k})", stack[x]);
            out.push([attn, msgs, ffn]);
        }
        (out, stack[..=last].to_vec())
    }

    /// Each mix of the step takes the states that the reference's takes, of the small model and of others of its
    /// shape, the loop's core at other layers and blocks of other sizes.
    #[test]
    fn the_rows_of_the_streams_are_the_references_streams() {
        let mut models = vec![Hp::small()];
        for (loop_start, loop_end, block_size) in [(1, 5, 2), (2, 6, 3), (3, 7, 4), (0, 4, 2), (2, 8, 2)] {
            models.push(Hp { loop_start, loop_end, block_size, ..Hp::small() });
        }
        for hp in models {
            let (want, got) = (reference(&hp), rows(&hp));
            assert_eq!(got, want, "loop {}..{}, blocks of {}", hp.loop_start, hp.loop_end, hp.block_size);
        }
    }

    #[test]
    fn the_keys_of_a_ring_are_its_rows_from_the_token_on() {
        // A full cache: one run.
        assert_eq!(keys(0, 1000, usize::MAX), [(999, 1), (0, 0)]);
        assert_eq!(keys(300, 1000, usize::MAX), [(699, 301), (0, 0)]);
        // A window of 5 in a ring of 5: position 7 is row 2, then rows 3 and 4, then 0 and 1.
        assert_eq!(keys(7, 5, 5), [(2, 3), (0, 2)]);
        assert_eq!(keys(4, 5, 5), [(0, 5), (0, 0)]);
        assert_eq!(keys(1, 5, 5), [(3, 2), (0, 0)]);
    }

    /// The tiles of tokens each alone go from the last token's down to that of the first token's first key, or of the
    /// oldest position a ring holds.
    #[test]
    fn the_tiles_go_from_the_last_token_s_to_the_first_key_s() {
        // Position 0: its own tile alone.
        assert_eq!(tiles(0, 1, 1024, usize::MAX), (0, 1));
        // Positions 0 to 299 of a ring of 1024 rows: tiles 18 down to 0.
        assert_eq!(tiles(0, 300, 1024, usize::MAX), (18, 19));
        // A window of 1024 in a ring of 1280 rows: position 5000's keys from 3977, tiles 312 down to 248.
        assert_eq!(tiles(5000, 1, 1280, 1024), (312, 65));
        // Tokens at 5179 and 5180: from 5180's tile, 323, to 5179's first key's, 4156's, 259.
        assert_eq!(tiles(5179, 2, 1280, 1024), (323, 65));
        // A window as long as the ring: position 2000's keys from 977, the ring's oldest, tiles 125 down to 61.
        assert_eq!(tiles(2000, 1, 1024, 1024), (125, 65));
        // Tokens 1000 to 1007 of a ring of 1004 rows past them: the ring's oldest, 4, of tile 0.
        assert_eq!(tiles(1000, 8, 1004, usize::MAX), (62, 63));
    }

    /// A batch's tokens go into a cache's rows down from the first one's, and on from the cache's last row where they
    /// reach its first.
    #[test]
    fn the_runs_of_a_batch_go_down_its_rows() {
        // Positions 3 to 6 of 10 rows: rows 6 to 3, one run, of which the last token's row is 3.
        assert_eq!(runs(3, 4, 10), [(0, 4, 3), (4, 0, 3)]);
        // Positions 8 to 12: rows 1 and 0, then 9, 8 and 7.
        assert_eq!(runs(8, 5, 10), [(0, 2, 0), (2, 3, 7)]);
        // Positions 10 to 19: rows 9 to 0.
        assert_eq!(runs(10, 10, 10), [(0, 10, 0), (10, 0, 0)]);
        for (pos, tokens, cap) in [(0, 1, 5), (7, 3, 9), (1000, 256, 1280), (1279, 256, 1280)] {
            let mut rows = vec![];
            for (first, count, low) in runs(pos, tokens, cap) {
                assert!(first + count <= tokens);
                rows.extend((0..count).rev().map(|r| (first + count - 1 - r, low + r)));
            }
            rows.sort();
            let want: Vec<_> = (0..tokens).map(|i| (i, cap - 1 - (pos + i) % cap)).collect();
            assert_eq!(rows, want, "{pos} {tokens} {cap}");
        }
    }

    /// Each pair of a held expert has a row of its own, of its slot's item, whose token is the pair's; and so each pair
    /// of an expert that the GPU streams, of the items after: the pairs of the others, and the rows past an item's
    /// pairs, none.
    #[test]
    fn the_pairs_of_experts_in_slots_are_items_of_32_of_a_slot() {
        let tokens = 20;
        let (mut held, mut streamed) = (vec![NONE; 128], vec![NONE; 128]);
        (held[3], held[7], held[100]) = (0, 1, 2);
        (streamed[50], streamed[60]) = (1, 0);
        // Expert 3 of every token, 7 of every other, 100 of none, the others 60; the rest not held.
        let mut ids = vec![];
        for t in 0..tokens as u32 {
            ids.extend([3, 7, 50, 51, 52, 53, 54, 55].map(|e| if e == 7 && t % 2 == 1 { 60 } else { e }));
            ids.rotate_right(t as usize % 3);
        }
        let (mut items, mut seats) = (vec![0; 20], vec![0; 2 * EXPERTS]);
        let places: [(u32, u32); EXPERTS] = std::array::from_fn(|e| match (held[e], streamed[e]) {
            (NONE, NONE) => (NONE, NONE),
            (NONE, slot) => (1, slot),
            (slot, _) => (0, slot),
        });
        let (picked, mut counts) = (picked(&ids), [0; 3]);
        group((&places, &picked), (&mut items, &mut seats), &mut counts).unwrap();
        let (toks, rows) = seated(&ids, &seats, 320);
        // 20 pairs of slot 0 and 10 of slot 1: an item each; and of the stream's, 10 of slot 0 and 20 of slot 1.
        let [count, more, none] = counts.map(|c| c as usize);
        assert_eq!((count, more, none), (2, 2, 0));
        assert_eq!(items[..8], [0, 3, 1, 7, 0, 60, 1, 50]);
        let mut seen = vec![false; 32 * (count + more)];
        for (p, &id) in ids.iter().enumerate() {
            let row = rows[p];
            let (slot, first, count) = match (held[id as usize], streamed[id as usize]) {
                (NONE, NONE) => {
                    assert_eq!(row, NONE);
                    continue;
                }
                (NONE, slot) => (slot, count, more),
                (slot, _) => (slot, 0, count),
            };
            let row = row as usize;
            assert!(!seen[row]);
            seen[row] = true;
            let r = row - 32 * first;
            let (y, i) = (first + r / 8 % count, r % 8 + 8 * (r / 8 / count));
            assert_eq!((items[2 * y], items[2 * y + 1]), (slot, id));
            assert!(i < 32);
            assert_eq!(toks[row], (p / USED) as u32);
        }
        for (row, seen) in seen.iter().enumerate() {
            assert_eq!(!seen, toks[row] == u32::MAX, "row {row}");
        }
        // No room for the items: an error.
        assert!(group((&places, &picked), (&mut items[..2], &mut seats), &mut counts).is_err());
    }

    /// A sliding window's ring made again of another size has the window's positions before the sequence's end at the
    /// rows of the new ring that they go to, `cap - 1 - p % cap`, where either ring wraps, and nothing else; and the
    /// other windows', after it. So has the ring that the visits share, once a window is copied to it, and the window's
    /// own once it is copied back. It runs where a GPU is.
    #[test]
    fn a_ring_made_again_has_the_windows_positions_at_their_rows_in_the_new() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the ring is not made");
            return;
        };
        // What row `p` of window `k` holds, of K and of V: a number for each.
        let value = |k: usize, p: usize, v: usize| (1 + p + 100 * k + 1000 * v) as u16;
        let window = 5;
        for (old, cap, pos) in [(8, 12, 30usize), (12, 8, 30), (8, 12, 3), (12, 8, 11), (8, 12, 0), (8, 8, 21)] {
            let rings = |cap: usize, v: usize| {
                let mut rows = vec![0u16; 2 * cap * KV];
                for k in 0..2 {
                    for p in pos.saturating_sub(window)..pos {
                        let row = k * cap + cap - 1 - p % cap;
                        rows[row * KV..(row + 1) * KV].fill(value(k, p, v));
                    }
                }
                rows
            };
            let upload = |v| RefCell::new(cuda.upload(&rings(old, v)).unwrap());
            let at = vec![At::Window(0), At::Full(0), At::Window(old)];
            let shared = [(); 2].map(|_| RefCell::new(cuda.alloc(1).unwrap()));
            let windows = [upload(0), upload(1)];
            let rows = vec![old, 64, old];
            let mut kv = Kv { windows, shared, wide: 0, fulls: vec![], rows, at, full: vec![1] };
            // The second window's in the ring that the visits share, of `cap` rows, and back in its own.
            kv.widen(&cuda, cap).unwrap();
            let positions = || pos.saturating_sub(window)..pos;
            kv.share(&cuda, 2, positions(), false).unwrap();
            for (v, shared) in kv.shared.iter().enumerate() {
                assert_eq!(shared.borrow().read().unwrap(), rings(cap, v)[cap * KV..], "shared, of {cap} at {pos}");
            }
            for windows in &mut kv.windows {
                windows.get_mut().part_mut(old * KV..).unwrap().write(&vec![0; old * KV]).unwrap();
            }
            kv.share(&cuda, 2, positions(), true).unwrap();
            for (v, windows) in kv.windows.iter().enumerate() {
                assert_eq!(windows.borrow().read().unwrap(), rings(old, v), "back, of {cap} rows to {old} at {pos}");
            }
            kv.rewindow(&cuda, cap, pos, window).unwrap();
            for (v, buffer) in kv.windows.iter().enumerate() {
                assert_eq!(buffer.borrow().read().unwrap(), rings(cap, v), "{old} rows to {cap} at {pos}");
            }
            assert_eq!(kv.rows, [cap, 64, cap]);
            assert!(matches!(kv.at[..], [At::Window(0), At::Full(0), At::Window(row)] if row == cap));
        }
    }
}
