//! Whether the engine's logits of a token are the same whichever way the engine gets to it:
//! `ik-mismatch <checkpoint dir> [n_gen] [--draft N] [--slots N] [--nodes N]`. It decodes `n_gen` tokens (32) after a
//! chat's question, the most likely each time, and keeps the logits of each step; then it makes the logits of the same
//! positions again: by decoding the same tokens again, by prefilling each whole prefix in one prompt, by extending the
//! prompt by runs of 4 and 16, and by steps of 8 tokens each alone, as a drafter's cycle checks its guesses. Of each
//! way it says how many positions' logits are the same bit for bit, the largest difference of a logit, the mean and
//! the largest KL divergence of the softmax of the decoded logits from the other's, and how many positions' most
//! likely tokens differ, and maps the positions: `=` the same bits, `~` the same most likely token, `x` another.
//! Sampling that trains on what the engine samples, as reinforcement learning does, wants all of them 0. With
//! `--taps`, it says instead, of a step of the first 8 tokens and of a step of them each alone, from the same state,
//! how many tokens' inputs of each visit are the same bit for bit, and their largest difference.

use std::path::Path;

use ik_engine::{Decoder, Engine, Options, Result};
use ik_model::Checkpoint;

const QUESTION: &str = "<|message_user|><|content_text|>Write a detailed technical explanation of how a CPU cache \
                        hierarchy works, including L1, L2 and L3 caches, cache lines, associativity, and replacement \
                        policies.<|end_message|><|message_model|><|content_text|>";

/// The most likely token of `logits`, the first of ties.
fn best(logits: &[f32]) -> u32 {
    let (mut at, mut top) = (0, f32::NEG_INFINITY);
    for (i, &l) in logits.iter().enumerate() {
        if l > top {
            (at, top) = (i, l);
        }
    }
    at as u32
}

/// The KL divergence of the softmax of `q` from that of `p`, in binary64.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let soft = |x: &[f32]| {
        let top = x.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(f64::from(v)));
        let e: Vec<f64> = x.iter().map(|&v| (f64::from(v) - top).exp()).collect();
        let sum: f64 = e.iter().sum();
        e.into_iter().map(move |e| e / sum)
    };
    soft(p).zip(soft(q)).filter(|&(p, _)| p > 0.0).map(|(p, q)| p * (p / q.max(f64::MIN_POSITIVE)).ln()).sum()
}

/// What `name`'s logits, `got`, of the positions `at`, differ from the decoded ones, `want`: a line of numbers, and of
/// each position in turn `=` where all its logits are the same bit for bit, `~` where its most likely token is, `x`
/// where not.
fn compare(name: &str, want: &[Vec<f32>], got: &[(usize, Vec<f32>)]) {
    let (mut same, mut most, mut kls, mut flips, mut each) = (0, 0f32, vec![], 0, String::new());
    for (at, g) in got {
        let w = &want[*at];
        let alike = w.iter().zip(g).all(|(a, b)| a.to_bits() == b.to_bits());
        same += usize::from(alike);
        most = w.iter().zip(g).fold(most, |m, (a, b)| m.max((a - b).abs()));
        kls.push(kl(w, g));
        flips += usize::from(best(w) != best(g));
        each.push(if alike {
            '='
        } else if best(w) == best(g) {
            '~'
        } else {
            'x'
        });
    }
    let (mean, top) = (kls.iter().sum::<f64>() / kls.len().max(1) as f64, kls.iter().fold(0f64, |m, &k| m.max(k)));
    let n = got.len();
    println!(
        "{name:24} {same:3} of {n:3} the same, largest difference {most:.3e}, KL mean {mean:.3e} most {top:.3e}, \
              {flips} most likely differ"
    );
    println!("{:24} {each}", "");
}

/// Of a step of `tokens` and a step of them each alone, after `prompt`, each visit's inputs, as [`Engine::taps`] has
/// them: how many tokens' are the same bit for bit, and the largest difference.
fn taps(e: &mut Engine, prompt: &[u32], tokens: &[u32]) -> Result<()> {
    let (count, n, t) = (e.hp.schedule().len(), e.hp.n_embd, tokens.len());
    let targets: Vec<usize> = (0..=count).collect();
    e.tap(&targets)?;
    e.reset()?;
    e.feed(prompt, &mut |_, _| {})?;
    e.checkpoint()?;
    e.extend(tokens, &mut |_| {})?;
    let batch = e.taps(t)?;
    e.back_to_checkpoint()?;
    e.alone(tokens)?;
    let alone = e.taps(t)?;
    for (k, (b, a)) in batch.chunks_exact(t * n).zip(alone.chunks_exact(t * n)).enumerate() {
        let alike = |(b, a): &(&[f32], &[f32])| b.iter().zip(*a).all(|(x, y)| x.to_bits() == y.to_bits());
        let same = b.chunks_exact(n).zip(a.chunks_exact(n)).filter(alike).count();
        let most = b.iter().zip(a).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        println!("visit {k:3}: {same} of {t} the same, largest difference {most:.3e}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let usage = "usage: ik-mismatch <checkpoint dir> [n_gen] [--draft N] [--slots N] [--nodes N] [--taps]";
    let dir = Path::new(a.get(1).ok_or(usage)?);
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1));
    let n_gen = a.get(2).filter(|s| !s.starts_with("--")).map_or(Ok(32), |s| s.parse().map_err(|_| usage))?;
    let num = |k: &str| flag(k).map(|v| v.parse::<usize>().map_err(|_| format!("{k} {v}: not a number"))).transpose();
    let ck = Checkpoint::open(dir)?;
    let prompt = ck.tokenizer()?.encode(QUESTION, true);
    let d = Options::default();
    let (ctx, draft) = (d.ctx.max(prompt.len() + n_gen + 64), num("--draft")?.unwrap_or(0));
    let options = Options { ctx, draft, slots: num("--slots")?, nodes: num("--nodes")?, ..d };
    let mut e = Engine::load(dir, &options)?;
    if a.iter().any(|x| x == "--taps") {
        return taps(&mut e, &prompt, &[8, 8, 1, 2, 30, 5, 6, 7].map(|t| prompt[t]));
    }
    // The decoded tokens and the logits of each position after the prompt's last token.
    e.reset()?;
    let (first, _) = e.feed(&prompt, &mut |_, _| {})?;
    let (mut tokens, mut want) = (vec![], vec![first]);
    for _ in 0..n_gen {
        let token = best(want.last().ok_or("no logits")?);
        tokens.push(token);
        want.push(e.decode(token)?);
    }
    // The same tokens decoded again.
    e.reset()?;
    let (first, _) = e.feed(&prompt, &mut |_, _| {})?;
    let mut got = vec![(0, first)];
    for (i, &token) in tokens.iter().enumerate() {
        got.push((i + 1, e.decode(token)?));
    }
    compare("decoded again", &want, &got);
    // Each prefix prefilled in one prompt.
    let mut got = vec![];
    for at in 0..=n_gen {
        e.reset()?;
        let whole: Vec<u32> = prompt.iter().chain(&tokens[..at]).copied().collect();
        got.push((at, e.feed(&whole, &mut |_, _| {})?.0));
    }
    compare("prefilled", &want, &got);
    // The prompt extended by runs.
    for run in [4, 16] {
        e.reset()?;
        e.feed(&prompt, &mut |_, _| {})?;
        let mut got = vec![];
        for (i, part) in tokens.chunks_exact(run).enumerate() {
            got.push(((i + 1) * run, e.extend(part, &mut |_| {})?));
        }
        compare(&format!("extended by {run}"), &want, &got);
    }
    // Steps of tokens each alone.
    e.reset()?;
    e.feed(&prompt, &mut |_, _| {})?;
    let mut got = vec![];
    for (i, part) in tokens.as_chunks::<8>().0.iter().enumerate() {
        for (j, logits) in e.alone(part)?.into_iter().enumerate() {
            got.push((i * 8 + j + 1, logits));
        }
    }
    compare("8 each alone", &want, &got);
    Ok(())
}
