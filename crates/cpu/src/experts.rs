//! A layer's experts at a NUMA node, whose products follow `ik_model::numerics` bit for bit. Each node has a range of
//! each expert's pairs of gate and up rows and a range of the rows of down. A layer's picks at the nodes are two
//! launches at each: [`Experts::up`], of the activations of the node's pairs, and [`Experts::down`], when all the
//! nodes' are there, of each pick's activations quantized, of all its pairs, times the node's rows. A pick's output
//! is the same of any split of the pairs and the rows, of any grouping of the picks and whatever other picks are with
//! it: a product's sum is exact, or of a fixed order, and a pick's activations are quantized whole.

use std::array;
use std::ops::{Deref, DerefMut, Range};

use kernite_cpu::{Error, Grid, Items, Rows, launch};

use crate::{Format, interleave, situ};

/// Pairs of gate and up rows that a thread takes of a group at once.
const PAIRS: usize = 16;
/// Rows of down that a thread takes of a group at once.
const ROWS: usize = 16;
/// Values of a token's input that a thread quantizes at once.
const CHUNK: usize = 256;
/// The bytes of a cache line.
const LINE: usize = 64;
/// The picks of a group of each class, which a product takes at once.
const CLASSES: [usize; 3] = [4, 2, 1];

/// Picks of one expert, of different tokens or not, which its products take at once: of class `c`, the first
/// `CLASSES[c]` of `picks`, their numbers.
#[derive(Clone, Copy, Debug)]
struct Group {
    expert: usize,
    picks: [usize; 4],
}

/// Room for the work of a layer's picks at a node, which it keeps from one to the next: the groups of the picks, by
/// expert, 4 at a time, and 2 and 1 of the last; the slot of each pick, of its group's class's groups after those of
/// the classes before, a group's picks one after another; the tokens of the picks, the number of each among them,
/// their inputs quantized and their global scales, one of each chunk of each; of the classes of more than one, the
/// groups' inputs, interleaved; and of each class, the groups' activations, quantized and interleaved, and the
/// picks' global scales.
#[derive(Default)]
pub struct Room {
    order: Vec<usize>,
    groups: [Vec<Group>; 3],
    slots: Vec<usize>,
    tokens: Vec<usize>,
    index: Vec<usize>,
    x: Vec<u8>,
    g: Vec<f32>,
    inputs: [Vec<u8>; 3],
    act: [Vec<u8>; 3],
    scales: [Vec<f32>; 3],
}

impl Room {
    /// The groups of `picks`, each a token's number and an expert's, and their slots.
    fn group(&mut self, picks: &[(usize, usize)]) {
        self.order.clear();
        self.order.extend(0..picks.len());
        self.order.sort_unstable_by_key(|&p| (picks[p].1, p));
        self.groups.iter_mut().for_each(Vec::clear);
        for run in self.order.chunk_by(|&a, &b| picks[a].1 == picks[b].1) {
            let mut rest = run;
            while let Some(&first) = rest.first() {
                let c = match rest.len() {
                    1 => 2,
                    2 | 3 => 1,
                    _ => 0,
                };
                let (part, next) = rest.split_at(CLASSES[c]);
                let mut group = Group { expert: picks[first].1, picks: [first; 4] };
                group.picks[..part.len()].copy_from_slice(part);
                self.groups[c].push(group);
                rest = next;
            }
        }
        self.slots.resize(picks.len(), 0);
        let mut slot = 0;
        for (c, groups) in self.groups.iter().enumerate() {
            for group in groups {
                for &p in &group.picks[..CLASSES[c]] {
                    self.slots[p] = slot;
                    slot += 1;
                }
            }
        }
    }

    /// The tokens of `picks` of `tokens`, each its number among them.
    fn need(&mut self, picks: &[(usize, usize)], tokens: usize) {
        self.index.clear();
        self.index.resize(tokens, usize::MAX);
        self.tokens.clear();
        for &(t, _) in picks {
            if self.index[t] == usize::MAX {
                self.index[t] = self.tokens.len();
                self.tokens.push(t);
            }
        }
    }

    /// The slot of each of the last picks, of the outputs of [`Experts::up`] and [`Experts::down`].
    pub fn slots(&self) -> &[usize] {
        &self.slots
    }

    /// The slots of each class's groups.
    fn classes(&self) -> [Range<usize>; 3] {
        let mut at = 0;
        array::from_fn(|c| {
            at += self.groups[c].len() * CLASSES[c];
            at - self.groups[c].len() * CLASSES[c]..at
        })
    }
}

/// A layer's experts as the checkpoint has them: of each, `gate_up` `[2 pairs][n]`, gate `i` its row `2 i` and up `i`
/// its row `2 i + 1`, and `down` `[n][pairs]`, the codes and the scales of their rows, `[experts][rows][..]`; the
/// factor of each expert's gate_up and down, 1 of MXFP8; and the activation's `beta` and `lb`.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    pub format: Format,
    pub n: usize,
    pub pairs: usize,
    pub gate_up: [&'a [u8]; 2],
    pub down: [&'a [u8]; 2],
    pub factors: [&'a [f32]; 2],
    pub beta: f32,
    pub lb: f32,
}

/// A layer's experts at a node, of a range of the pairs of each and a range of its rows of down, in the layout, in
/// memory of type `B`.
pub struct Experts<B> {
    format: Format,
    n: usize,
    pairs: usize,
    own: Range<usize>,
    rows: Range<usize>,
    /// `[expert][own / 8][2][laid n]`: of each 8 of the node's pairs, their gate rows and then their up rows.
    gate_up: B,
    /// `[expert][rows / 8][laid pairs]`.
    down: B,
    factors: [Vec<f32>; 2],
    beta: f32,
    lb: f32,
}

impl<B: DerefMut<Target = [u8]>> Experts<B> {
    /// The bytes that the experts of `source` take, of gate and up and of down, at a node that has pairs `own` of each
    /// and rows `rows` of down, each whole 16s.
    pub fn bytes(source: &Source, own: &Range<usize>, rows: &Range<usize>) -> [usize; 2] {
        let Source { format, n, pairs, .. } = *source;
        assert!(
            [own.start, own.end, rows.start, rows.end].iter().all(|b| b.is_multiple_of(16))
                && own.end <= pairs
                && rows.end <= n,
            "pairs {own:?} of {pairs} and rows {rows:?} of {n}"
        );
        let count = source.factors[0].len();
        [count * own.len() / 4 * format.laid(n), count * rows.len() / 8 * format.laid(pairs)]
    }

    /// The experts of `source` at that node, in the memory `gate_up` and `down`, of the [`bytes`](Experts::bytes) they
    /// take, laid out there by launches of `grid`.
    pub fn new(
        grid: Grid,
        source: &Source,
        own: Range<usize>,
        rows: Range<usize>,
        [mut gate_up, mut down]: [B; 2],
    ) -> Result<Self, Error> {
        let Source { format, n, pairs, .. } = *source;
        let count = source.factors[0].len();
        assert_eq!([gate_up.len(), down.len()], Self::bytes(source, &own, &rows), "bytes of the experts' memory");
        let ([qw, sw], lw) = (format.row(n), format.laid(n));
        assert!(
            source.gate_up[0].len() == count * 2 * pairs * qw
                && source.gate_up[1].len() == count * 2 * pairs * sw
                && source.factors[1].len() == count
        );
        let blocks = own.len() / 4;
        fill(grid, &mut gate_up, lw, |block, out| {
            // Block `2 i + u` of an expert's is the gate rows, `u` 0, or the up rows of its pairs `8 i` to `8 i + 7`.
            let (e, b) = (block / blocks, block % blocks);
            let (mut codes, mut scales) = (Vec::with_capacity(8 * qw), Vec::with_capacity(8 * sw));
            for j in 0..8 {
                let at = e * 2 * pairs + 2 * (own.start + 8 * (b / 2) + j) + b % 2;
                codes.extend_from_slice(&source.gate_up[0][at * qw..][..qw]);
                scales.extend_from_slice(&source.gate_up[1][at * sw..][..sw]);
            }
            format.lay(&codes, &scales, n, out);
        })?;
        let ([qd, sd], ld) = (format.row(pairs), format.laid(pairs));
        assert!(source.down[0].len() == count * n * qd && source.down[1].len() == count * n * sd);
        let per = rows.len() / 8;
        fill(grid, &mut down, ld, |block, out| {
            let r = block / per * n + rows.start + 8 * (block % per);
            format.lay(&source.down[0][r * qd..][..8 * qd], &source.down[1][r * sd..][..8 * sd], pairs, out);
        })?;
        let factors = source.factors.map(<[f32]>::to_vec);
        Ok(Experts { format, n, pairs, own, rows, gate_up, down, factors, beta: source.beta, lb: source.lb })
    }
}

/// Each block of `out`, of `width` bytes, laid out by `lay`, given its number, by a launch of `grid`.
fn fill(grid: Grid, out: &mut [u8], width: usize, lay: impl Fn(usize, &mut [u8]) + Sync) -> Result<(), Error> {
    let blocks = Items::new(out.len() / width, Rows::new(out, width).by_rows(1));
    launch(grid, |_| {
        for (block, mut out) in &blocks {
            lay(block, out.row_mut(block).unwrap_or_default());
        }
    })
}

impl<B: Deref<Target = [u8]> + Sync> Experts<B> {
    /// The pairs of each expert whose gate and up rows the node has.
    pub fn pairs(&self) -> Range<usize> {
        self.own.clone()
    }

    /// The rows of down of each expert that the node has.
    pub fn rows(&self) -> Range<usize> {
        self.rows.clone()
    }

    /// The layout's bytes of the node's part of all the experts, of gate and up, `m` 0, else of down, an expert's after
    /// another's.
    pub fn laid(&self, m: usize) -> &[u8] {
        if m == 0 { &self.gate_up } else { &self.down }
    }

    /// The activations of the node's pairs of `picks`, each a token's number and an expert's, of the tokens' inputs
    /// `x` `[tokens][n]`: into `act` `[slots][own pairs]`, a pick's at its slot of [`Room::slots`], in `room`. The
    /// input of a token of no pick is not read. It is a launch of `grid` of the picks' tokens quantized, a thread 256
    /// values of one at once; of the groups of more than a pick, their inputs interleaved; and of the products, of
    /// which a thread takes 16 pairs of a group at once.
    pub fn up(
        &self,
        grid: Grid<'_>,
        x: &[f32],
        picks: &[(usize, usize)],
        room: &mut Room,
        act: &mut [f32],
    ) -> Result<(), Error> {
        let (format, n, width, count) = (self.format, self.n, self.own.len(), self.factors[0].len());
        let (inw, lw, block) = (format.input(n), format.laid(n), format.input(format.block()));
        let tokens = x.len() / n;
        assert!(x.len() == tokens * n && act.len() == picks.len() * width, "{} inputs, {} act", x.len(), act.len());
        assert!(picks.iter().all(|&(t, e)| t < tokens && e < count), "picks of {tokens} tokens and {count} experts");
        room.group(picks);
        room.need(picks, tokens);
        let classes = room.classes();
        let Room { groups, tokens: needed, index, x: quantized, g, inputs, .. } = room;
        let chunks = n.div_ceil(CHUNK);
        let quantized = lined(quantized, needed.len() * inw);
        g.resize(needed.len() * chunks, 0.0);
        let parts = (Rows::new(quantized, inw).by_tiles(1, format.input(CHUNK)), Rows::new(g, chunks).by_tiles(1, 1));
        let items = Items::new(needed.len() * chunks, parts);
        launch(grid, |_| {
            for (i, (mut q, mut s)) in &items {
                let (row, c) = (i / chunks, i % chunks);
                let token = &x[needed[row] * n..][..n];
                let global = format.global(token);
                let (q, s) = (q.row_mut(row).unwrap_or_default(), s.row_mut(row).unwrap_or_default());
                if !q.is_empty() {
                    format.quantize(&token[c * CHUNK..n.min(c * CHUNK + CHUNK)], global, q);
                }
                s.iter_mut().for_each(|s| *s = global);
            }
        })?;
        let (quantized, g): (&[u8], &[f32]) = (quantized, g);
        let input = |t: usize| &quantized[index[t] * inw..][..inw];
        let global = |t: usize| g[index[t] * chunks];
        let mut ins: Vec<_> =
            inputs.iter_mut().enumerate().map(|(c, v)| lined(v, groups[c].len() * CLASSES[c] * inw)).collect();
        if groups[..2].iter().any(|g| !g.is_empty()) {
            let items: Vec<_> = ins
                .iter_mut()
                .take(2)
                .enumerate()
                .map(|(c, v)| Items::new(groups[c].len(), Rows::new(v, CLASSES[c] * inw).by_tiles(1, CLASSES[c] * inw)))
                .collect();
            launch(grid, |_| {
                for (c, items) in items.iter().enumerate() {
                    for (i, mut tile) in items {
                        let tokens: [&[u8]; 4] = array::from_fn(|j| input(picks[groups[c][i].picks[j]].0));
                        interleave(&tokens[..CLASSES[c]], block, tile.row_mut(i).unwrap_or_default());
                    }
                }
            })?;
        }
        let ins: Vec<&[u8]> = ins.into_iter().map(|v| &*v).collect();
        let tiles = width / PAIRS;
        let items: Vec<_> = split(act, &classes, width)
            .into_iter()
            .enumerate()
            .map(|(c, r)| Items::new(groups[c].len() * tiles, Rows::new(r, width).by_tiles(CLASSES[c], PAIRS)))
            .collect();
        launch(grid, |_| {
            let (mut y, mut gu) = ([0.0; 2 * PAIRS * 4], [0.0; 16]);
            for (c, items) in items.iter().enumerate() {
                let np = CLASSES[c];
                for (_, mut tile) in items {
                    let (slots, pairs) = (tile.rows(), tile.columns());
                    let (i, group) = (slots.start / np, &groups[c][slots.start / np]);
                    let e = group.expert;
                    let x = if np == 1 { input(picks[group.picks[0]].0) } else { &ins[c][i * np * inw..][..np * inw] };
                    let scales: [f32; 4] = array::from_fn(|j| self.factors[0][e] * global(picks[group.picks[j]].0));
                    let w = &self.gate_up[(e * width + pairs.start) / 4 * lw..][..pairs.len() / 4 * lw];
                    let y = &mut y[..2 * pairs.len() * np];
                    self.format.rows(w, x, y, np, &scales[..np]);
                    for j in 0..np {
                        let out = tile.row_mut(slots.start + j).unwrap_or_default();
                        // Of each 8 pairs, the gates' block and the ups'.
                        for (b, out) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                            gu[..8].copy_from_slice(&y[(2 * b * np + j) * 8..][..8]);
                            gu[8..].copy_from_slice(&y[((2 * b + 1) * np + j) * 8..][..8]);
                            situ(&gu, out, self.beta, self.lb);
                        }
                    }
                }
            }
        })
    }

    /// The node's rows of the outputs of `picks`, each a token's number and an expert's, of all the nodes' activations
    /// of them, `act`, each node's `[slots][its pairs]` from its [`Experts::up`] of `picks`, in the order of their
    /// pairs: each pick's activations, of all its pairs, quantized, times the node's rows of down, as BF16 into `out`
    /// `[slots][own rows]`, a pick's at its slot of [`Room::slots`], in `room`. It is two launches of `grid`: of each
    /// group's activations quantized and interleaved, and of the products, of which a thread takes 16 rows of a group
    /// at once.
    pub fn down(
        &self,
        grid: Grid<'_>,
        act: &[&[f32]],
        picks: &[(usize, usize)],
        room: &mut Room,
        out: &mut [u16],
    ) -> Result<(), Error> {
        let (pairs, width, count) = (self.pairs, self.rows.len(), self.factors[0].len());
        let (inw, ld, block) =
            (self.format.input(pairs), self.format.laid(pairs), self.format.input(self.format.block()));
        let slots = picks.len();
        assert!(
            slots > 0
                && act.iter().all(|a| a.len().is_multiple_of(slots))
                && act.iter().map(|a| a.len()).sum::<usize>() == slots * pairs
                && out.len() == slots * width,
            "{slots} picks of {pairs} pairs, {width} rows"
        );
        assert!(picks.iter().all(|&(_, e)| e < count), "picks of {count} experts");
        room.group(picks);
        let classes = room.classes();
        let Room { groups, act: quantized, scales, .. } = room;
        let mut qs: Vec<_> =
            quantized.iter_mut().enumerate().map(|(c, v)| lined(v, groups[c].len() * CLASSES[c] * inw)).collect();
        let mut ss: Vec<_> = scales
            .iter_mut()
            .enumerate()
            .map(|(c, v)| {
                v.resize(groups[c].len() * CLASSES[c], 0.0);
                v.as_mut_slice()
            })
            .collect();
        let items: Vec<_> = qs
            .iter_mut()
            .zip(&mut ss)
            .enumerate()
            .map(|(c, (q, s))| {
                let np = CLASSES[c];
                let parts = (Rows::new(q, np * inw).by_tiles(1, np * inw), Rows::new(s, np).by_tiles(1, np));
                Items::new(groups[c].len(), parts)
            })
            .collect();
        launch(grid, |_| {
            let (mut whole, mut one) = (vec![0.0; pairs], vec![0; inw]);
            for (c, items) in items.iter().enumerate() {
                let np = CLASSES[c];
                for (i, (mut q, mut s)) in items {
                    let (q, s) = (q.row_mut(i).unwrap_or_default(), s.row_mut(i).unwrap_or_default());
                    for (j, s) in s.iter_mut().enumerate() {
                        let slot = classes[c].start + i * np + j;
                        let mut at = 0;
                        for part in act {
                            let w = part.len() / slots;
                            whole[at..at + w].copy_from_slice(&part[slot * w..][..w]);
                            at += w;
                        }
                        *s = self.format.global(&whole);
                        self.format.quantize(&whole, *s, &mut one);
                        for (b, one) in one.chunks_exact(block).enumerate() {
                            q[(b * np + j) * block..][..block].copy_from_slice(one);
                        }
                    }
                }
            }
        })?;
        let (qs, ss): (Vec<&[u8]>, Vec<&[f32]>) =
            (qs.into_iter().map(|v| &*v).collect(), ss.into_iter().map(|v| &*v).collect());
        let tiles = width / ROWS;
        let items: Vec<_> = split(out, &classes, width)
            .into_iter()
            .enumerate()
            .map(|(c, r)| Items::new(groups[c].len() * tiles, Rows::new(r, width).by_tiles(CLASSES[c], ROWS)))
            .collect();
        launch(grid, |_| {
            let mut y = [0.0; ROWS * 4];
            for (c, items) in items.iter().enumerate() {
                let np = CLASSES[c];
                for (_, mut tile) in items {
                    let (slots, rows) = (tile.rows(), tile.columns());
                    let (i, e) = (slots.start / np, groups[c][slots.start / np].expert);
                    let scales: [f32; 4] =
                        array::from_fn(|j| self.factors[1][e] * ss[c].get(i * np + j).copied().unwrap_or(0.0));
                    let w = &self.down[(e * width + rows.start) / 8 * ld..][..rows.len() / 8 * ld];
                    let y = &mut y[..rows.len() * np];
                    self.format.rows(w, &qs[c][i * np * inw..][..np * inw], y, np, &scales[..np]);
                    for j in 0..np {
                        for (r, o) in tile.row_mut(slots.start + j).unwrap_or_default().iter_mut().enumerate() {
                            *o = bf16(y[(r / 8 * np + j) * 8 + r % 8]);
                        }
                    }
                }
            }
        })
    }
}

/// The bits of the BF16 nearest `v`, of ties the even one; of a NaN, those that the GPU's are.
fn bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() { 0x7fff } else { ((bits + 0x7fff + (bits >> 16 & 1)) >> 16) as u16 }
}

/// `values` `[slots][width]`, split at the slots of each class.
fn split<'v, T>(values: &'v mut [T], classes: &[Range<usize>; 3], width: usize) -> Vec<&'v mut [T]> {
    let mut rest = values;
    classes
        .iter()
        .map(|c| {
            let (part, next) = std::mem::take(&mut rest).split_at_mut(c.len() * width);
            rest = next;
            part
        })
        .collect()
}

/// `len` elements of `room`, from a cache line on.
fn lined<T: Copy + Default>(room: &mut Vec<T>, len: usize) -> &mut [T] {
    let line = LINE / size_of::<T>();
    if room.len() < len + line {
        room.resize(len + line, T::default());
    }
    let at = room.as_ptr().align_offset(LINE).min(line);
    &mut room[at..][..len]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::tests::spread;
    use crate::tests::bytes;
    use ik_model::numerics::{self, Matrices};

    const BETA: f32 = 4.0;
    const LB: f32 = 25.0;

    /// A layer of 4 experts of a format, in the checkpoint's form: the codes and scales of gate_up and down, and the
    /// factors.
    struct Layer {
        format: Format,
        n: usize,
        pairs: usize,
        codes: [Vec<u8>; 4],
        factors: [Vec<f32>; 2],
    }

    impl Layer {
        fn new(format: Format, n: usize, pairs: usize) -> Layer {
            let matrix = |rows: usize, k: usize, seed: u64| {
                let [qw, sw] = format.row(k);
                let codes = bytes(seed, rows * qw).iter().map(|&c| if c & 0x7f == 0x7f { 0x7e } else { c }).collect();
                let scales = bytes(seed + 1, rows * sw).into_iter().map(|s| match format {
                    Format::Nvfp4 => 0x20 + s % 0x30,
                    Format::Mxfp8 => 118 + s % 12,
                });
                (codes, scales.collect())
            };
            let ((gq, gs), (dq, ds)) = (matrix(4 * 2 * pairs, n, 10), matrix(4 * n, pairs, 20));
            let factors = match format {
                Format::Nvfp4 => [vec![0.5, 1.5, 1.0, 2.0], vec![1.0, 0.25, 3.0, 0.5]],
                Format::Mxfp8 => [vec![1.0; 4], vec![1.0; 4]],
            };
            Layer { format, n, pairs, codes: [gq, gs, dq, ds], factors }
        }

        fn source(&self) -> Source<'_> {
            let [gq, gs, dq, ds] = &self.codes;
            let (format, n, pairs) = (self.format, self.n, self.pairs);
            let factors = [&self.factors[0][..], &self.factors[1][..]];
            Source { format, n, pairs, gate_up: [gq, gs], down: [dq, ds], factors, beta: BETA, lb: LB }
        }

        /// The numerics' output of expert `e` of a token `x`.
        fn output(&self, e: usize, x: &[f32]) -> Vec<f32> {
            let [gq, gs, dq, ds] = &self.codes;
            let (n, pairs) = (self.n, self.pairs);
            let ([gw, gsw], [dw, dsw]) = (self.format.row(n), self.format.row(pairs));
            let (gq, gs) = (&gq[e * 2 * pairs * gw..][..2 * pairs * gw], &gs[e * 2 * pairs * gsw..][..2 * pairs * gsw]);
            let (dq, ds) = (&dq[e * n * dw..][..n * dw], &ds[e * n * dsw..][..n * dsw]);
            let unpacked = |q: &[u8]| q.iter().flat_map(|b| [b & 15, b >> 4]).collect::<Vec<u8>>();
            let (gu, du) = (unpacked(gq), unpacked(dq));
            let m = match self.format {
                Format::Nvfp4 => {
                    Matrices::Nvfp4 { gate_up: (&gu, gs, self.factors[0][e]), down: (&du, ds, self.factors[1][e]) }
                }
                Format::Mxfp8 => Matrices::Mxfp8 { gate_up: (gq, gs), down: (dq, ds) },
            };
            numerics::expert(&m, x, pairs, BETA, LB)
        }
    }

    /// The outputs of `picks` of the nodes `nodes`, each pick's `[n]`, in the nodes' `rooms`, of tokens `x`.
    fn outputs(
        nodes: &[Experts<Vec<u8>>],
        rooms: &mut [Room],
        xs: &[Vec<f32>],
        picks: &[(usize, usize)],
    ) -> Vec<Vec<f32>> {
        let x = xs.concat();
        let grid = Grid::new(1, 3);
        let mut acts: Vec<Vec<f32>> = nodes.iter().map(|n| vec![f32::NAN; picks.len() * n.pairs().len()]).collect();
        for ((node, room), act) in nodes.iter().zip(rooms.iter_mut()).zip(&mut acts) {
            node.up(grid, &x, picks, room, act).unwrap();
        }
        let parts: Vec<&[f32]> = acts.iter().map(Vec::as_slice).collect();
        let mut outs: Vec<Vec<u16>> = nodes.iter().map(|n| vec![7; picks.len() * n.rows().len()]).collect();
        for ((node, room), out) in nodes.iter().zip(rooms.iter_mut()).zip(&mut outs) {
            node.down(grid, &parts, picks, room, out).unwrap();
        }
        let slots = rooms[0].slots();
        assert!(rooms.iter().all(|r| r.slots() == slots), "the nodes' slots differ");
        (0..picks.len())
            .map(|p| {
                let w = |o: &Vec<u16>| o.len() / picks.len();
                let value = |&b: &u16| f32::from_bits(u32::from(b) << 16);
                outs.iter().flat_map(|o| o[slots[p] * w(o)..][..w(o)].iter().map(value)).collect()
            })
            .collect()
    }

    /// Each pick's output, of the nodes of each split of the pairs and of the rows, is the numerics' of its expert and
    /// token alone, bit for bit, of each format: of an expert of 7 tokens, of 2, of 1 and of 5, groups of 4, 2 and 1;
    /// and in rooms that other picks left.
    #[test]
    fn each_pick_s_output_is_the_numerics_one() {
        let (n, pairs, tokens) = (256, 256, 9);
        let mut picks = vec![];
        for t in 0..7 {
            picks.push((t, 1));
        }
        picks.extend([(2, 3), (6, 3), (4, 0)]);
        picks.extend([0, 1, 3, 5, 7].map(|t| (t, 2)));
        let xs: Vec<Vec<f32>> = (0..tokens as u64).map(|t| spread(40 + t, n, t % 2 == 1)).collect();
        // Of 1, 2 and 3 nodes, the pairs' splits and the rows'.
        let splits: [(&[usize], &[usize]); 4] = [
            (&[0, 256], &[0, 256]),
            (&[0, 128, 256], &[0, 128, 256]),
            (&[0, 64, 256], &[0, 192, 256]),
            (&[0, 64, 160, 256], &[0, 96, 176, 256]),
        ];
        for format in [Format::Nvfp4, Format::Mxfp8] {
            let layer = Layer::new(format, n, pairs);
            let want: Vec<Vec<f32>> = picks.iter().map(|&(t, e)| layer.output(e, &xs[t])).collect();
            for (own, rows) in splits {
                let nodes: Vec<_> = own
                    .windows(2)
                    .zip(rows.windows(2))
                    .map(|(o, r)| {
                        let (source, own, rows) = (layer.source(), o[0]..o[1], r[0]..r[1]);
                        let memory = Experts::<Vec<u8>>::bytes(&source, &own, &rows).map(|len| vec![0; len]);
                        Experts::new(Grid::new(1, 4), &source, own, rows, memory)
                    })
                    .collect::<Result<_, _>>()
                    .unwrap();
                let mut rooms: Vec<Room> = nodes.iter().map(|_| Room::default()).collect();
                outputs(&nodes, &mut rooms, &xs, &picks[3..9]);
                let got = outputs(&nodes, &mut rooms, &xs, &picks);
                for (p, (got, want)) in got.iter().zip(&want).enumerate() {
                    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(got), bits(want), "{format:?} pairs {own:?} rows {rows:?} pick {p}");
                }
            }
        }
    }
}
