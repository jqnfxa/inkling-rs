//! A checkpoint of the engine's shape made from a seed, for tests: the reference's weights as a checkpoint holds them,
//! the matrices in BF16 and the experts in NVFP4 or MXFP8, and its files. The reference's weights are then those that
//! the checkpoint holds, so that the engine's logits are the reference's but for the order of the sums.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use ik_cpu::Format;
use ik_model::config::Hp;
use ik_model::reference::{Expert, Mat, Numbers, Weights};
use ik_model::vision::{self, VisionHp, VisionWeights};
use ik_model::{DraftHp, DraftWeights};

/// The denominator of an NVFP4 matrix's factor, as ModelOpt has it: the largest E2M1 times the largest E4M3.
const DENOMINATOR: f32 = 6.0 * 448.0;

/// A model of the engine's shape at small sizes: 4 layers, the middle 2 the loop's core, which runs three times, in
/// blocks of 2; layers 0 and 2 of full attention, 1 and 3 of a sliding window; experts of 128 pairs.
pub fn hp() -> Hp {
    Hp {
        n_embd: 128,
        n_head: 24,
        n_head_kv: 8,
        head_dim: 128,
        n_ff_exp: 128,
        n_expert: 128,
        n_used: 8,
        n_phys: 4,
        loop_start: 1,
        loop_end: 3,
        n_passes: 3,
        gate_rank: 64,
        block_size: 2,
        n_rel: 16,
        rel_extent: 1024,
        n_swa: 1024,
        n_conv: 4,
        is_swa: vec![false, true, false, true],
        n_vocab_padded: 64,
        n_vocab: 50,
        ..Hp::small()
    }
}

/// The format of layer `i`'s experts: MXFP8 in the last, as in Inkling-2-Mini, NVFP4 in the others.
pub fn format(hp: &Hp, i: usize) -> Format {
    if i + 1 == hp.n_phys { Format::Mxfp8 } else { Format::Nvfp4 }
}

/// A tensor of the checkpoint: the name of its type, its shape, and its bytes.
struct Tensor {
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

type Tensors = BTreeMap<String, Tensor>;

/// A checkpoint made from a seed, and the reference's weights of it.
pub struct Synthetic {
    pub hp: Hp,
    pub weights: Weights,
    tensors: Tensors,
}

/// The BF16 nearest `x`, of the two the even.
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + (b >> 16 & 1)) >> 16) as u16
}

fn put(t: &mut Tensors, name: String, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) {
    let size = match dtype {
        "F32" => 4,
        "BF16" => 2,
        _ => 1,
    };
    assert_eq!(bytes.len(), shape.iter().product::<usize>() * size, "{name}");
    t.insert(name, Tensor { dtype, shape: shape.to_vec(), bytes });
}

fn floats(t: &mut Tensors, name: String, shape: &[usize], x: &[f32]) {
    put(t, name, "F32", shape, x.iter().flat_map(|x| x.to_le_bytes()).collect());
}

/// `x` rounded to BF16, as tensor `name` of `shape`, whose values past `x`'s are 0.
fn bf16s(t: &mut Tensors, name: String, shape: &[usize], x: &mut [f32]) {
    let mut bytes = vec![];
    for x in x.iter_mut() {
        let h = bf16(*x);
        *x = f32::from_bits(u32::from(h) << 16);
        bytes.extend(h.to_le_bytes());
    }
    bytes.resize(shape.iter().product::<usize>() * 2, 0);
    put(t, name, "BF16", shape, bytes);
}

fn dense(t: &mut Tensors, name: String, m: &mut Mat) {
    bf16s(t, name, &[m.rows, m.cols], &mut m.w);
}

/// The weights `w` of a short convolution of `c` channels, `[4][c]` the oldest input's first: as a conv1d's,
/// `[c][1][4]` the oldest first, or as a static one's, `[4][c]` the token's own input's first.
fn conv(t: &mut Tensors, name: String, w: &[f32], c: usize, is_static: bool) {
    let mut out = vec![0.0; 4 * c];
    for j in 0..4 {
        for ch in 0..c {
            out[if is_static { (3 - j) * c + ch } else { ch * 4 + j }] = w[j * c + ch];
        }
    }
    let shape = if is_static { vec![4, c] } else { vec![c, 1, 4] };
    floats(t, name, &shape, &out);
}

/// An expert's matrix as the reference has it: its codes, its scales and its factor.
type Matrix = (Vec<u8>, Vec<u8>, f32);

/// The experts of layer `i` in `format`, from `r`, as tensors of `t`, and as the reference has them: the checkpoint's
/// codes, a code a value, and scales, and of NVFP4 the factors. Each value is about `1 / sqrt(k)`, and of the down
/// projections of `silent` experts 2^-20 of that.
fn experts(t: &mut Tensors, r: &mut Numbers, hp: &Hp, format: Format, i: usize, silent: bool) -> Vec<Expert> {
    let (n, nff, ne) = (hp.n_embd, hp.n_ff_exp, hp.n_expert);
    let name = |w: &str, part: &str| format!("model.llm.layers.{i}.mlp.experts.{w}_{part}");
    let mut mats: [Vec<Matrix>; 2] = [vec![], vec![]];
    for (m, (w, rows, k)) in [("w13", 2 * nff, n), ("w2", n, nff)].into_iter().enumerate() {
        let [qw, sw] = format.row(k);
        // The power of 2 that a silent expert's down projection is under.
        let under = if silent && m == 1 { 20 } else { 0 };
        let (mut codes, mut scales, mut amax) = (vec![], vec![], vec![]);
        for _ in 0..ne {
            let factor = match format {
                Format::Nvfp4 => {
                    let a = 0.5 / (k as f32).sqrt() * (1.0 + r.float(0.25)) * DENOMINATOR / (1u32 << under) as f32;
                    amax.push(a);
                    a / DENOMINATOR
                }
                Format::Mxfp8 => 1.0,
            };
            let (mut each, mut scaled) = (Vec::with_capacity(rows * k), Vec::with_capacity(rows * k / 16));
            for _ in 0..rows {
                let (c, s): (Vec<u8>, Vec<u8>) = match format {
                    // Scales from 0.5 to 1.875.
                    Format::Nvfp4 => (
                        (0..qw).map(|_| r.word() as u8).collect(),
                        (0..sw).map(|_| 0x30 + (r.word() % 16) as u8).collect(),
                    ),
                    // Values of 2^-3 to 3.75, and scales of 2^-5 to 2^-3.
                    Format::Mxfp8 => (
                        (0..qw)
                            .map(|_| {
                                let w = r.word();
                                (w as u8 & 0x80) | ((4 + (w >> 8) % 5) as u8) << 3 | (w >> 16) as u8 & 7
                            })
                            .collect(),
                        (0..sw).map(|_| 122 - under + (r.word() % 3) as u8).collect(),
                    ),
                };
                match format {
                    Format::Nvfp4 => each.extend(c.iter().flat_map(|b| [b & 15, b >> 4])),
                    Format::Mxfp8 => each.extend(&c),
                }
                scaled.extend(&s);
                codes.extend(c);
                scales.extend(s);
            }
            mats[m].push((each, scaled, factor));
        }
        let (qt, st) = match format {
            Format::Nvfp4 => ("U8", "F8_E4M3"),
            Format::Mxfp8 => ("F8_E4M3", "U8"),
        };
        put(t, name(w, "weight"), qt, &[ne, rows, qw], codes);
        put(t, name(w, "weight_scale"), st, &[ne, rows, sw], scales);
        if format == Format::Nvfp4 {
            floats(t, name(w, "weight_amax"), &[ne], &amax);
            floats(t, name(w, "weight_outer_scale_denominator"), &[1], &[DENOMINATOR]);
        }
    }
    let [gate_up, down] = mats;
    let expert = |((gc, gs, gf), (dc, ds, df))| match format {
        Format::Nvfp4 => Expert::Nvfp4 { gate_up: (gc, gs, gf), down: (dc, ds, df) },
        Format::Mxfp8 => Expert::Mxfp8 { gate_up: (gc, gs), down: (dc, ds) },
    };
    gate_up.into_iter().zip(down).map(expert).collect()
}

impl Synthetic {
    /// The checkpoint of [`hp`] from `seed`.
    pub fn new(seed: u64) -> Synthetic {
        Synthetic::of(hp(), seed, false, false)
    }

    /// The checkpoint of [`hp`] from `seed`, its router's bias such that each layer's tokens all take the same 8
    /// experts.
    pub fn pinned(seed: u64) -> Synthetic {
        Synthetic::of(hp(), seed, true, false)
    }

    /// The checkpoint of [`pinned`](Synthetic::pinned), whose experts give next to nothing. An expert takes its input
    /// as codes of 4 bits, and the last bit of a value may move its code by a step: of loud experts of random weights,
    /// the reference's logits move by a fifth of the largest where its dense weights do by what BF16 rounds, so that
    /// none are close to them. Of these the engine's are, whatever else it does.
    pub fn silent(seed: u64) -> Synthetic {
        Synthetic::of(hp(), seed, true, true)
    }

    /// The checkpoint of [`pinned`](Synthetic::pinned), of experts of 512 pairs: more bytes than the caches of full
    /// attention of a sequence of 2048 tokens.
    pub fn wide(seed: u64) -> Synthetic {
        Synthetic::of(Hp { n_ff_exp: 512, ..hp() }, seed, true, false)
    }

    fn of(hp: Hp, seed: u64, pinned: bool, silent: bool) -> Synthetic {
        let mut w = Weights::random(&hp, seed);
        if pinned {
            for (i, l) in w.layers.iter_mut().enumerate() {
                for (e, b) in l.router_bias.iter_mut().enumerate() {
                    *b = if (e + 5 * i) % 16 == 0 { 100.0 } else { 0.0 };
                }
            }
        }
        let (mut r, mut t) = (Numbers::new(seed + 1), Tensors::new());
        let (n, kv, core) = (hp.n_embd, hp.kv_dim(), hp.loop_end - hp.loop_start);
        let mut msg = (vec![0.0; 2 * core * n], vec![0.0; 2 * core * n]);
        for (i, l) in w.layers.iter_mut().enumerate() {
            let name = |s: &str| format!("model.llm.layers.{i}.{s}");
            let swa = hp.is_swa[i];
            match swa {
                true => floats(&mut t, name("attn_norm.weight"), &[n], &l.in_norms[0]),
                false => {
                    for (j, s) in ["q", "k", "v"].into_iter().enumerate() {
                        floats(&mut t, name(&format!("{s}_input_norm.weight")), &[n], &l.in_norms[j]);
                    }
                }
            }
            if let Some(q) = &l.attn_q {
                let shape = if swa { vec![n] } else { vec![3, n] };
                floats(&mut t, format!("model.llm.attn_res.attn_queries.{}", i - 1), &shape, q);
            }
            floats(&mut t, format!("model.llm.attn_res.mlp_queries.{i}"), &[n], &l.ffn_q);
            floats(&mut t, name("mlp_norm.weight"), &[n], &l.ffn_norm);
            let projections = [
                ("wq_du", &mut l.wq),
                ("gate_attn", &mut l.gate),
                ("wr_du", &mut l.wr),
                ("attn_sink_proj", &mut l.sink),
                ("wk_dv", &mut l.wk),
                ("wv_dv", &mut l.wv),
                ("wo_ud", &mut l.wo),
            ];
            for (s, m) in projections {
                dense(&mut t, name(&format!("attn.{s}.weight")), m);
            }
            match &mut l.taps {
                Some([tk, tv]) => {
                    dense(&mut t, name("attn.k_sconv.weight_proj"), tk);
                    dense(&mut t, name("attn.v_sconv.weight_proj"), tv);
                    conv(&mut t, name("attn.k_sconv.static_w"), &l.k_conv, kv, true);
                    conv(&mut t, name("attn.v_sconv.static_w"), &l.v_conv, kv, true);
                }
                None => {
                    conv(&mut t, name("attn.k_sconv.weight"), &l.k_conv, kv, false);
                    conv(&mut t, name("attn.v_sconv.weight"), &l.v_conv, kv, false);
                }
            }
            conv(&mut t, name("attn_sconv.weight"), &l.post_conv, n, false);
            conv(&mut t, name("mlp_sconv.weight"), &l.ffn_conv, n, false);
            dense(&mut t, name("mlp.gate.weight"), &mut l.router);
            floats(&mut t, name("mlp.gate.bias"), &[hp.n_expert], &l.router_bias);
            floats(&mut t, name("attn.q_l2_clip.scale"), &[hp.n_head, hp.head_dim], &l.q_clip);
            floats(&mut t, name("attn.rel_l2_clip.scale"), &[hp.n_head, hp.n_rel], &l.rel_clip);
            let extent = l.rel_proj.len() / hp.n_rel;
            bf16s(&mut t, name("attn.rel_logits_proj.proj"), &[hp.n_rel, extent], &mut l.rel_proj);
            if let Some(lp) = &mut l.lp {
                for (c, s) in ["attn", "k", "v", "mlp"].into_iter().enumerate() {
                    let ctl = |w: &str| name(&format!("controllers.{s}.{w}"));
                    dense(&mut t, ctl("down_weight"), &mut lp.down[c]);
                    dense(&mut t, ctl("forget_weight"), &mut lp.forget[c]);
                    dense(&mut t, ctl("gain_weight"), &mut lp.gain[c]);
                }
                let j = i - hp.loop_start;
                msg.0[2 * j * n..(2 * j + 2) * n].copy_from_slice(&lp.q_mlp);
                msg.1[2 * j * n..(2 * j + 2) * n].copy_from_slice(&lp.k_v);
            }
            l.experts = experts(&mut t, &mut r, &hp, format(&hp, i), i, silent);
        }
        floats(&mut t, "model.llm.middle_cycle_cross_pass_queries".into(), &[2 * core, n], &msg.0);
        floats(&mut t, "model.llm.middle_cycle_cross_pass_kv_queries".into(), &[2 * core, n], &msg.1);
        floats(&mut t, "model.llm.embed_norm.weight".into(), &[n], &w.tok_norm);
        floats(&mut t, "model.llm.attn_res.output_query".into(), &[n], &w.out_q);
        floats(&mut t, "model.llm.norm.weight".into(), &[n], &w.out_norm);
        dense(&mut t, "model.llm.embed.weight".into(), &mut w.embed);
        bf16s(&mut t, "model.llm.unembed.weight".into(), &[hp.n_vocab_padded, n], &mut w.unembed.w);
        Synthetic { hp, weights: w, tensors: t }
    }

    /// Writes the checkpoint's config.json and model.safetensors to `dir`.
    pub fn write(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("config.json"), config(&self.hp).to_string())?;
        std::fs::write(dir.join("model.safetensors"), safetensors(&self.tensors))
    }

    /// Writes a drafter of `dhp` from `seed` beside the checkpoint that [`write`](Synthetic::write) wrote to `dir`: its
    /// mtp.safetensors, and the mtp_config of config.json.
    pub fn write_draft(&self, dir: &Path, dhp: &DraftHp, seed: u64) -> std::io::Result<()> {
        let mut dw = DraftWeights::random(dhp, self.hp.n_vocab_padded, seed);
        let (mut t, hd) = (Tensors::new(), [dhp.head_dim]);
        let n = [dhp.n_embd];
        for (l, w) in dw.layers.iter_mut().enumerate() {
            let p = |s: &str| format!("layers.{l}.{s}");
            bf16s(&mut t, p("dflare_norm.weight"), &n, &mut w.mix_norm);
            bf16s(&mut t, p("input_layernorm.weight"), &n, &mut w.attn_norm);
            bf16s(&mut t, p("post_attention_layernorm.weight"), &n, &mut w.ffn_norm);
            bf16s(&mut t, p("self_attn.q_norm.weight"), &hd, &mut w.q_norm);
            bf16s(&mut t, p("self_attn.k_norm.weight"), &hd, &mut w.k_norm);
            bf16s(&mut t, p("self_attn.k_norm_ctx.weight"), &hd, &mut w.k_ctx_norm);
            let mats = [
                ("q_proj", &mut w.wq),
                ("k_proj", &mut w.wk),
                ("v_proj", &mut w.wv),
                ("k_proj_ctx", &mut w.wk_ctx),
                ("v_proj_ctx", &mut w.wv_ctx),
                ("o_proj", &mut w.wo),
            ];
            for (name, m) in mats {
                dense(&mut t, p(&format!("self_attn.{name}.weight")), m);
            }
            for (name, m) in [("gate_proj", &mut w.gate), ("up_proj", &mut w.up), ("down_proj", &mut w.down)] {
                dense(&mut t, p(&format!("mlp.{name}.weight")), m);
            }
        }
        let mut fuse: Vec<f32> = dw.fuse.iter().flatten().copied().collect();
        bf16s(&mut t, "fuse_weight".into(), &[dw.fuse.len(), dhp.targets.len()], &mut fuse);
        bf16s(&mut t, "norm.weight".into(), &n, &mut dw.norm);
        bf16s(&mut t, "mask_embed".into(), &n, &mut dw.mask);
        bf16s(&mut t, "markov_head.dflare_norm.weight".into(), &n, &mut dw.markov_norm);
        dense(&mut t, "markov_head.hidden_out.weight".into(), &mut dw.hidden_out);
        bf16s(&mut t, "markov_head.hidden_out.bias".into(), &n, &mut dw.hidden_out_b);
        dense(&mut t, "markov_head.markov_w1.weight".into(), &mut dw.w1);
        dense(&mut t, "markov_head.rnn_proj.weight".into(), &mut dw.rnn);
        bf16s(&mut t, "markov_head.rnn_proj.bias".into(), &[3 * dhp.rank], &mut dw.rnn_b);
        let mut config = config(&self.hp);
        let local: Vec<usize> = (0..dhp.local.len()).filter(|&l| dhp.local[l]).collect();
        config["mtp_config"] = serde_json::json!({
            "markov_head_type": "rnn_hidden",
            "num_hidden_layers": dhp.local.len(),
            "local_layer_ids": local,
            "hidden_size": dhp.n_embd,
            "num_attention_heads": dhp.n_head,
            "num_key_value_heads": dhp.n_head_kv,
            "head_dim": dhp.head_dim,
            "intermediate_size": dhp.n_ff,
            "rms_norm_eps": dhp.eps,
            "rope_theta": dhp.theta,
            "sliding_window_size": dhp.window,
            "block_size": dhp.block,
            "markov_rank": dhp.rank,
            "target_layer_ids": dhp.targets,
        });
        std::fs::write(dir.join("config.json"), config.to_string())?;
        std::fs::write(dir.join("mtp.safetensors"), safetensors(&t))
    }
}

impl Synthetic {
    /// Writes a vision tower of [`VisionHp::small`] from `seed` beside the checkpoint that [`write`](Synthetic::write)
    /// wrote to `dir`: its tensors in vision.safetensors, an index of both files, and the vision_config of
    /// config.json. The tower's shape and weights, as the checkpoint has them.
    pub fn write_vision(&self, dir: &Path, seed: u64) -> std::io::Result<(VisionHp, VisionWeights)> {
        let hp = VisionHp::small(self.hp.n_embd);
        let mut w = VisionWeights::random(&hp, seed);
        let (mut t, e, f) = (Tensors::new(), hp.n_embd, hp.n_ff);
        let embed = |s: &str| vision::tensor(&format!("backbone.embeddings.{s}"));
        dense(&mut t, embed("patch_embedding.weight"), &mut w.patch);
        bf16s(&mut t, embed("position_embedding"), &[hp.grid * hp.grid, e], &mut w.pos);
        bf16s(&mut t, embed("class_embedding"), &[e], &mut w.class);
        bf16s(&mut t, embed("cls_position_embedding"), &[e], &mut w.class_pos);
        let [pre_w, pre_b] = &mut w.pre;
        bf16s(&mut t, vision::tensor("backbone.ln_pre.weight"), &[e], pre_w);
        bf16s(&mut t, vision::tensor("backbone.ln_pre.bias"), &[e], pre_b);
        for (i, l) in w.layers.iter_mut().enumerate() {
            let p = |s: &str| vision::layer_tensor(i, s);
            for (name, [weight, bias]) in [("ln_1", &mut l.ln1), ("ln_2", &mut l.ln2)] {
                bf16s(&mut t, p(&format!("{name}.weight")), &[e], weight);
                bf16s(&mut t, p(&format!("{name}.bias")), &[e], bias);
            }
            bf16s(&mut t, p("ls_1.gamma"), &[e], &mut l.ls1);
            bf16s(&mut t, p("ls_2.gamma"), &[e], &mut l.ls2);
            for (j, s) in ["q", "k", "v"].iter().enumerate() {
                let mut rows = l.qkv.w[j * e * e..(j + 1) * e * e].to_vec();
                bf16s(&mut t, p(&format!("self_attn.{s}_proj.weight")), &[e, e], &mut rows);
                let mut b = l.qkv_b[j * e..(j + 1) * e].to_vec();
                bf16s(&mut t, p(&format!("self_attn.{s}_proj.bias")), &[e], &mut b);
            }
            dense(&mut t, p("self_attn.out_proj.weight"), &mut l.out);
            bf16s(&mut t, p("self_attn.out_proj.bias"), &[e], &mut l.out_b);
            dense(&mut t, p("mlp.c_fc.weight"), &mut l.fc);
            bf16s(&mut t, p("mlp.c_fc.bias"), &[f], &mut l.fc_b);
            dense(&mut t, p("mlp.c_proj.weight"), &mut l.proj);
            bf16s(&mut t, p("mlp.c_proj.bias"), &[e], &mut l.proj_b);
        }
        dense(&mut t, vision::tensor("proj_in.weight"), &mut w.proj_in);
        dense(&mut t, vision::tensor("proj_out.weight"), &mut w.proj_out);
        let mut map = serde_json::Map::new();
        for (names, file) in [(&self.tensors, "model.safetensors"), (&t, "vision.safetensors")] {
            map.extend(names.keys().map(|name| (name.clone(), file.into())));
        }
        let index = serde_json::json!({ "weight_map": map });
        std::fs::write(dir.join("model.safetensors.index.json"), index.to_string())?;
        std::fs::write(dir.join("vision.safetensors"), safetensors(&t))?;
        let mut config = config(&self.hp);
        config["vision_config"] = serde_json::json!({
            "model_type": "inkling2_vision",
            "projector_bias": false,
            "hidden_size": e,
            "num_attention_heads": hp.n_head,
            "num_hidden_layers": hp.n_layer,
            "mlp_ratio": f as f64 / e as f64,
            "native_patch_size": hp.patch,
            "adapter_merge_size": hp.merge,
            "posemb_grid_size": hp.grid,
            "layer_norm_eps": hp.eps,
            "projection_hidden_dim": hp.n_mid,
            "text_hidden_size": hp.n_out,
        });
        std::fs::write(dir.join("config.json"), config.to_string())?;
        Ok((hp, w))
    }
}

/// A drafter of a model of `hp` of the GPU's kernels' heads at small sizes: 2 kv heads of 3 queries each, of 128
/// values; a window of 6 positions, and blocks of 8.
pub fn draft_hp(hp: &Hp) -> DraftHp {
    let visits = hp.schedule().len();
    DraftHp {
        n_embd: hp.n_embd,
        n_head: 6,
        n_head_kv: 2,
        head_dim: 128,
        n_ff: 256,
        eps: 1e-6,
        theta: 10000.0,
        local: vec![true, false, true],
        window: 6,
        block: 8,
        rank: 16,
        targets: vec![1, visits / 2 + 1, visits],
    }
}

/// The bytes of a safetensors file of `tensors`.
fn safetensors(tensors: &Tensors) -> Vec<u8> {
    let (mut header, mut at) = (serde_json::Map::new(), 0);
    for (name, t) in tensors {
        let range = [at, at + t.bytes.len()];
        header.insert(name.clone(), serde_json::json!({ "dtype": t.dtype, "shape": t.shape, "data_offsets": range }));
        at += t.bytes.len();
    }
    let mut header = serde_json::Value::Object(header).to_string();
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut file = Vec::with_capacity(8 + header.len() + at);
    file.extend((header.len() as u64).to_le_bytes());
    file.extend(header.as_bytes());
    for t in tensors.values() {
        file.extend(&t.bytes);
    }
    file
}

/// The config.json of a model of `hp`.
fn config(hp: &Hp) -> serde_json::Value {
    let local: Vec<usize> = (0..hp.n_phys).filter(|&i| hp.is_swa[i]).collect();
    serde_json::json!({
        "model_type": "inkling2_loop",
        "text_config": {
            "num_hidden_layers": hp.n_phys,
            "local_layer_ids": local,
            "hidden_size": hp.n_embd,
            "num_attention_heads": hp.n_head,
            "num_key_value_heads": hp.n_head_kv,
            "head_dim": hp.head_dim,
            "swa_head_dim": hp.head_dim,
            "swa_num_attention_heads": hp.n_head,
            "swa_num_key_value_heads": hp.n_head_kv,
            "intermediate_size": hp.n_ff_exp,
            "n_routed_experts": hp.n_expert,
            "n_shared_experts": 0,
            "num_experts_per_tok": hp.n_used,
            "loop_config": {
                "core_start": hp.loop_start,
                "core_end": hp.loop_end,
                "num_passes": hp.n_passes,
                "gate_rank": hp.gate_rank,
                "is_varloop": false,
            },
            "n_layers_per_attn_res_block": hp.block_size,
            "d_rel": hp.n_rel,
            "rel_extent": hp.rel_extent,
            "sliding_window_size": hp.n_swa,
            "sconv_kernel_size": hp.n_conv,
            "rms_norm_eps": hp.eps,
            "qk_l2_clip_threshold": hp.qk_clip,
            "rel_l2_clip_threshold": hp.rel_clip,
            "log_scaling_n_floor": hp.log_floor,
            "log_scaling_alpha": hp.log_alpha,
            "mlp_gate_softcap": hp.situ_beta,
            "mlp_up_softcap": hp.situ_lb,
            "route_scale": hp.w_scale,
            "final_logit_softcapping": hp.softcap,
            "vocab_size": hp.n_vocab_padded,
            "unpadded_vocab_size": hp.n_vocab,
            "use_value_norm_no_gamma": true,
            "use_gate_bias": true,
            "attn_res_normalize_values": true,
            "q_bias": false,
            "o_bias": false,
        }
    })
}

/// A directory for a test's files, which is removed when this is dropped, and the test's share of the GPU until then.
pub struct Scratch(pub PathBuf, #[allow(dead_code)] Share);

/// A test's share of the GPU: beside others', or all of it.
#[allow(dead_code)]
enum Share {
    Beside(RwLockReadGuard<'static, ()>),
    Alone(RwLockWriteGuard<'static, ()>),
}

/// The GPU, which the tests share.
static GPU: RwLock<()> = RwLock::new(());

impl Scratch {
    /// Of a test that runs beside others.
    pub fn new(what: &str) -> Scratch {
        Scratch::of(what, Share::Beside(GPU.read().unwrap_or_else(PoisonError::into_inner)))
    }

    /// Of a test that runs while no other has a [`Scratch`], as one that counts the GPU's free memory does.
    pub fn alone(what: &str) -> Scratch {
        Scratch::of(what, Share::Alone(GPU.write().unwrap_or_else(PoisonError::into_inner)))
    }

    fn of(what: &str, share: Share) -> Scratch {
        Scratch(std::env::temp_dir().join(format!("ik-engine-{what}-{}", std::process::id())), share)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use ik_model::Decoder;
    use ik_model::checkpoint::Checkpoint;
    use ik_model::decoder::Cancelled;
    use ik_model::reference::{Model, Run};
    use ik_model::sampler::argmax;
    use ik_model::{Sampler, SamplingParams};

    use super::*;
    use crate::engine::{REST, SETTLE};
    use crate::shape::{self, USED};
    use crate::{Engine, Options, experts};

    /// How far from the reference's the logits of a [`silent`](Synthetic::silent) checkpoint are at most, of 1 or of the
    /// largest: the products round to BF16 and F16 for the tensor cores.
    const CLOSE: f32 = 2e-2;

    /// A sequence, and the logits after it.
    type After = (Vec<u32>, Vec<f32>);

    /// `d`'s sequence, and the logits after `prompt` fed.
    fn fed(d: &mut dyn Decoder, prompt: &[u32]) -> After {
        let logits = d.feed(prompt, &mut |_, _| {}).unwrap().0;
        (d.tokens().to_vec(), logits)
    }

    /// `d`'s sequence, and the logits after `token` decoded.
    fn decoded(d: &mut dyn Decoder, token: u32) -> After {
        let logits = d.decode(token).unwrap();
        (d.tokens().to_vec(), logits)
    }

    /// That the logits after each of the sequences of `got`, whatever steps gave them, are what `d` gives as it decodes
    /// the sequence's tokens one at a time from the first, bit for bit: no training on what the engine samples is of
    /// other logits than those it samples from.
    fn by_token(d: &mut dyn Decoder, mut got: Vec<After>) {
        got.sort_by(|a, b| a.0.cmp(&b.0));
        d.reset().unwrap();
        let mut want = vec![];
        for (tokens, logits) in &got {
            if !tokens.starts_with(d.tokens()) {
                d.reset().unwrap();
            }
            for &t in &tokens[d.tokens().len()..] {
                want = d.decode(t).unwrap();
            }
            assert!(same(logits, &want), "after {} tokens: {:?} apart", tokens.len(), apart(logits, &want));
        }
    }

    fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    /// That the logits `got` are as close to the reference's `want` as [`CLOSE`] says.
    fn close(got: &[After], want: &[After]) {
        assert_eq!(got.len(), want.len());
        for (k, ((sequence, got), (of, want))) in got.iter().zip(want).enumerate() {
            assert_eq!(sequence, of, "the sequence of logits {k}");
            let (worst, most) = apart(got, want);
            assert!(worst <= CLOSE * most.max(1.0), "logits {k}: {worst} apart");
        }
    }

    /// The largest difference of `got` and `want`, infinite where one is NaN, and the largest of `want`.
    fn apart(got: &[f32], want: &[f32]) -> (f32, f32) {
        assert_eq!(got.len(), want.len());
        let differ = |(a, b): (&f32, &f32)| if (a - b).is_nan() { f32::INFINITY } else { (a - b).abs() };
        let worst = got.iter().zip(want).map(differ).fold(0.0, f32::max);
        (worst, want.iter().map(|w| w.abs()).fold(0.0, f32::max))
    }

    /// A drafter's cycles decode the tokens that greedy decoding does, whether the model takes all of a cycle's
    /// guesses, some or none, and whatever calls come between them: the sequence and the rings go back to where the
    /// tokens that the calls have taken leave them, and its checkpoint is where they were. It runs where a GPU is.
    #[test]
    fn a_drafters_cycles_decode_the_tokens_of_greedy_decoding() {
        cycles_decode_as_steps("draft", Sampler::greedy, Sampler::greedy);
    }

    /// A draw of a temperature of `1e-4`, which the GPU makes, of steps and of a drafter's cycles, decodes the tokens
    /// that greedy decoding does: the weight of each token but the most likely is below the least share, `e^-30`,
    /// where the most likely's logit is `0.003` or more past its, as of a model of random weights, which gives none
    /// that near. It runs where a GPU is.
    #[test]
    fn a_draw_near_a_temperature_of_0_decodes_the_tokens_of_greedy_decoding_by_steps_and_by_cycles() {
        let params =
            SamplingParams { temperature: 1e-4, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 3, ..Default::default() };
        cycles_decode_as_steps("drawn", Sampler::greedy, || Sampler::new(params.clone()));
    }

    /// A sampler at a temperature of 1 draws the same tokens of a seed by a drafter's cycles as by steps of a token,
    /// whatever the drafter guesses. It runs where a GPU is.
    #[test]
    fn a_drafters_cycles_draw_the_tokens_of_steps_of_the_same_seed() {
        let params =
            SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 3, ..Default::default() };
        cycles_decode_as_steps("seeded", || Sampler::new(params.clone()), || Sampler::new(params.clone()));
    }

    /// Decoding of plain steps by `plain`, and then by `sampler` of plain steps and of a drafter's cycles, gives the
    /// same tokens, as [`a_drafters_cycles_decode_the_tokens_of_greedy_decoding`] says, of a checkpoint in a scratch
    /// directory `name`d.
    fn cycles_decode_as_steps(name: &str, plain: impl Fn() -> Sampler, sampler: impl Fn() -> Sampler) {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::new(11);
        let dir = Scratch::new(name);
        s.write(&dir.0).unwrap();
        let dhp = draft_hp(&s.hp);
        s.write_draft(&dir.0, &dhp, 5).unwrap();
        let (prompt, count, guesses) = ([3, 17, 42, 3, 9, 49, 0, 21, 5, 5, 8], 64, 3);
        let options = Options { ctx: 128, nodes: Some(1), ..Options::default() };
        let mut d = Engine::load(&dir.0, &options).unwrap();
        let mut want = vec![argmax(&d.feed(&prompt, &mut |_, _| {}).unwrap().0)];
        let mut s = plain();
        for _ in 0..count {
            want.push(d.decode_sampled(*want.last().unwrap(), &mut s).unwrap());
        }
        let mut s = sampler();
        let mut stepped = vec![argmax(&d.feed(&prompt, &mut |_, _| {}).unwrap().0)];
        for _ in 0..count {
            stepped.push(d.decode_sampled(*stepped.last().unwrap(), &mut s).unwrap());
        }
        assert_eq!(stepped, want);
        drop(d);
        let sequence = [&prompt[..], &want].concat();
        let mut d = Engine::load(&dir.0, &Options { draft: guesses, ..options }).unwrap();
        d.unpaced();
        d.feed(&prompt, &mut |_, _| {}).unwrap();
        let (mut got, mut cycle, mut s) = (vec![want[0]], 0, sampler());
        while got.len() <= count {
            // Of each cycle, the drafter's guesses, all the model's, or all but one; of which it checks all, or the
            // first alone, of which the drafter is sure and of the others not.
            if let Some((at, picks, sure)) = d.guesses() {
                for (j, (pick, sure)) in picks.iter_mut().zip(sure).enumerate() {
                    let right = *sequence.get(at + 1 + j).unwrap_or(&0);
                    *pick = match cycle % 3 {
                        0 => *pick,
                        2 if j == cycle / 3 % guesses => (right + 1) % 50,
                        _ => right,
                    };
                    *sure = if cycle / 3 % 2 == 1 && j > 0 { 0.5 } else { 1.0 };
                }
                cycle += 1;
            }
            if got.len() == 30 {
                d.checkpoint().unwrap();
            }
            got.push(d.decode_sampled(*got.last().unwrap(), &mut s).unwrap());
        }
        assert_eq!(got, want);
        assert_eq!(d.tokens(), &sequence[..prompt.len() + count]);
        let (cycles, kept) = d.cycles();
        assert!(kept > cycles + count / 4, "{cycles} cycles kept {kept} tokens");
        // Back at the checkpoint, the same tokens again, each in a cycle of the drafter's guesses.
        d.back_to_checkpoint().unwrap();
        let at = d.tokens().len() - prompt.len();
        let (mut again, mut s) = (vec![want[at]], sampler());
        (0..at).for_each(|_| s.drew());
        while again.len() < count - at {
            again.push(d.decode_sampled(*again.last().unwrap(), &mut s).unwrap());
        }
        assert_eq!(again, want[at..count]);
    }

    /// A checkpoint of NVFP4 with a scale that is not 0 and under 2^-5 is refused as its layer is read, and one of 2^-5
    /// is not: of a smaller, the GPU's products may drop a last bit that the nodes' keep.
    #[test]
    fn a_scale_too_small_for_the_same_products_everywhere_is_refused() {
        let mut s = Synthetic::new(5);
        let i = (0..s.hp.n_phys).find(|&i| super::format(&s.hp, i) == Format::Nvfp4).unwrap();
        let name = format!("model.llm.layers.{i}.mlp.experts.w2_weight_scale");
        let dir = Scratch::new("scales");
        // Of an E4M3, exponent 2 is 2^-5, and 1.875 times 2^-6 the greatest below it.
        for (scale, taken) in [(0x10, true), (0x0f, false), (0, true)] {
            let bytes = &mut s.tensors.get_mut(&name).unwrap().bytes;
            *bytes.last_mut().unwrap() = scale;
            s.write(&dir.0).unwrap();
            let ck = Checkpoint::open(&dir.0).unwrap();
            let hp = Hp::from_config(&ck.config).unwrap();
            let said = experts::read(&ck, &hp, i).err().map(|e| e.to_string());
            assert_eq!(said.is_none(), taken, "a scale of {scale:#x}: {said:?}");
            assert!(said.is_none_or(|e| e.contains(&name) && e.contains("under 2^-5")));
        }
    }

    /// The checkpoint has what the engine reads: each expert's codes and scales are the reference's values. And the
    /// nodes give the output of each pick of an expert that `ik_model::numerics` gives of the codes, bit for bit.
    #[test]
    fn the_checkpoint_has_what_the_engine_reads_and_its_nodes_give_the_numerics_experts() {
        let s = Synthetic::new(5);
        let dir = Scratch::new("experts");
        s.write(&dir.0).unwrap();
        let ck = Checkpoint::open(&dir.0).unwrap();
        let hp = Hp::from_config(&ck.config).unwrap();
        shape::check(&hp).unwrap();
        assert_eq!(hp.is_swa, s.hp.is_swa);
        let nodes = kernite_graph_engine::nodes::<2>().unwrap();
        let (n, nff) = (hp.n_embd, hp.n_ff_exp);
        let mut r = Numbers::new(9);
        let x = r.floats(n, 1.0);
        let picks = [(0, 5), (0, 17), (0, 127)];
        let grid = kernite_cpu::Grid::new(1, 4);
        for (i, l) in s.weights.layers.iter().enumerate() {
            let layer = experts::read(&ck, &hp, i).unwrap();
            let format = layer.format;
            assert_eq!(format, super::format(&hp, i));
            let at = experts::at_nodes(&hp, &layer, &nodes, None).unwrap();
            let mut rooms: Vec<ik_cpu::Room> = at.iter().map(|_| ik_cpu::Room::default()).collect();
            let mut acts: Vec<Vec<f32>> = at.iter().map(|node| vec![0.0; picks.len() * node.pairs().len()]).collect();
            for ((node, room), act) in at.iter().zip(&mut rooms).zip(&mut acts) {
                node.up(grid, &x, &picks, room, act).unwrap();
            }
            let parts: Vec<&[f32]> = acts.iter().map(Vec::as_slice).collect();
            let mut outs: Vec<Vec<u16>> = at.iter().map(|node| vec![0; picks.len() * node.rows().len()]).collect();
            for ((node, room), out) in at.iter().zip(&mut rooms).zip(&mut outs) {
                node.down(grid, &parts, &picks, room, out).unwrap();
            }
            for (p, &(_, e)) in picks.iter().enumerate() {
                let of = |m: usize, rows: usize, k: usize| {
                    let [q, s] = format.row(k);
                    (&layer.codes[m][e * rows * q..][..rows * q], &layer.scales[m][e * rows * s..][..rows * s])
                };
                let ((gq, gs), (dq, ds)) = (of(0, 2 * nff, n), of(1, n, nff));
                let nibbles = |q: &[u8]| q.iter().flat_map(|b| [b & 15, b >> 4]).collect::<Vec<u8>>();
                let (gs, ds) = (gs.to_vec(), ds.to_vec());
                let read = match format {
                    Format::Nvfp4 => Expert::Nvfp4 {
                        gate_up: (nibbles(gq), gs, layer.factors[0][e]),
                        down: (nibbles(dq), ds, layer.factors[1][e]),
                    },
                    Format::Mxfp8 => Expert::Mxfp8 { gate_up: (gq.to_vec(), gs), down: (dq.to_vec(), ds) },
                };
                assert!(read == l.experts[e], "layer {i}, expert {e}: the checkpoint's is not the reference's");
                let want = l.experts[e].output(&x, nff, hp.situ_beta, hp.situ_lb);
                let slot = rooms[0].slots()[p];
                let got: Vec<f32> = outs
                    .iter()
                    .flat_map(|o| o.chunks_exact(o.len() / picks.len()).nth(slot))
                    .flatten()
                    .map(|&b| f32::from_bits(u32::from(b) << 16))
                    .collect();
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "layer {i}, expert {e}");
            }
        }
    }

    /// The logits of a server's operations on a sequence of `d`: prompts that go on from the sequence, or from the end
    /// of the last prompt, or start again; a branch and the checkpoint it comes back to; a rollback; a reset.
    fn script(d: &mut dyn Decoder) -> Vec<After> {
        let mut out = vec![];
        let feed = |d: &mut dyn Decoder, prompt: &[u32], reuse: usize| {
            let (logits, reused) = d.feed(prompt, &mut |_, _| {}).unwrap();
            assert_eq!(reused, reuse, "{prompt:?}");
            (d.tokens().to_vec(), logits)
        };
        out.push(feed(d, &[3, 17, 42, 3], 0));
        out.extend([9, 49].map(|t| decoded(d, t)));
        out.push(feed(d, &[3, 17, 42, 3, 9, 49, 0, 21], 6));
        out.push(decoded(d, 5));
        out.push(feed(d, &[3, 17, 42, 3, 9, 49, 0, 21, 8, 8], 8));
        d.checkpoint().unwrap();
        let logits = d.extend(&[1, 2, 3], &mut |_| {}).unwrap();
        out.push((d.tokens().to_vec(), logits));
        d.back_to_checkpoint().unwrap();
        // The most likely token after 7 is the greatest of the logits after it.
        d.checkpoint().unwrap();
        let best = d.decode_sampled(7, &mut Sampler::greedy()).unwrap();
        d.back_to_checkpoint().unwrap();
        out.push(decoded(d, 7));
        assert_eq!(best, argmax(&out.last().unwrap().1), "the most likely token after 7");
        assert_eq!(d.rollback(0).unwrap(), 10);
        out.push(decoded(d, 6));
        d.reset().unwrap();
        out.push(feed(d, &[21, 3], 0));
        assert_eq!(d.tokens(), [21, 3]);
        out
    }

    /// The logits of a server's operations, batches among them, are those of each token decoded alone, bit for bit,
    /// with a random router: with the experts on the GPU, on the nodes, and on both, whose logits are the same too; and
    /// with the attention's projections and the vocabulary head's rows on the nodes, some or all, whose sums are in
    /// other steps than the GPU's, and whose logits are others, each case's one. It runs where a GPU is.
    #[test]
    fn a_servers_operations_give_the_logits_of_each_token_decoded_alone() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::new(11);
        let dir = Scratch::new("routes");
        s.write(&dir.0).unwrap();
        let mut first: Option<Vec<After>> = None;
        let cases = [
            (1, None, [None; 3]),
            (2, Some(0), [None; 3]),
            (2, Some(40), [None; 3]),
            (2, Some(0), [Some(0); 3]),
            (2, Some(40), [Some(1), Some(2), Some(32)]),
        ];
        for (nodes, slots, [outputs, qkv, head]) in cases {
            let options = Options { ctx: 64, nodes: Some(nodes), slots, outputs, qkv, head, ..Options::default() };
            let mut engine = Engine::load(&dir.0, &options).unwrap();
            let got = script(&mut engine);
            by_token(&mut engine, got.clone());
            if [outputs, qkv, head] == [None; 3] {
                for ((_, got), (_, want)) in got.iter().zip(first.get_or_insert_with(|| got.clone())) {
                    assert!(same(got, want), "{nodes} nodes, {slots:?} slots: {:?} apart", apart(got, want));
                }
            }
        }
    }

    /// The engine's logits are the reference's, as close as [`CLOSE`] says, of a server's operations, batches among
    /// them: with the experts on the GPU, on the nodes, and on both, and the attention's projections and the vocabulary
    /// head's rows likewise. It runs where a GPU is.
    #[test]
    fn the_engine_gives_the_references_logits() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::silent(11);
        let dir = Scratch::new("engine");
        s.write(&dir.0).unwrap();
        let want = script(&mut Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 64));
        let cases = [(1, None, [None; 3]), (2, Some(0), [Some(0); 3]), (2, Some(40), [Some(1), Some(2), Some(32)])];
        for (nodes, slots, [outputs, qkv, head]) in cases {
            let options = Options { ctx: 64, nodes: Some(nodes), slots, outputs, qkv, head, ..Options::default() };
            close(&script(&mut Engine::load(&dir.0, &options).unwrap()), &want);
        }
    }

    /// A PNG of `w` by `h` pixels of a pattern of `seed`'s.
    fn png(w: u32, h: u32, seed: u32) -> Vec<u8> {
        let picture = image::RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([(x * 7 + seed * 31) as u8, (y * 5 + x * seed) as u8, (x ^ y ^ seed) as u8])
        });
        let mut bytes = std::io::Cursor::new(vec![]);
        picture.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        bytes.into_inner()
    }

    /// A prompt that has pictures between its tokens gives the logits of each token, and each cell of a picture,
    /// decoded alone, bit for bit, and the reference's as close as [`CLOSE`] says, of the GPU's tower's rows, which
    /// are the reference's to some 0.3%: two pictures of 2 by 2 cells and 1 by 3, and a token after them. A picture
    /// sent again keeps its ids, and another in its place moves the logits, as the reference's: by 0.59 of 1.4. It
    /// runs where a GPU is.
    #[test]
    fn a_prompt_with_pictures_gives_the_references_logits() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::silent(5);
        let dir = Scratch::new("vision");
        s.write(&dir.0).unwrap();
        let (vhp, vw) = s.write_vision(&dir.0, 9).unwrap();
        let mut reference = Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 128).seeing(vhp, &vw);
        let mut engine = Engine::load(&dir.0, &Options { ctx: 128, ..Options::default() }).unwrap();
        let (a, b, c) = (png(70, 50, 1), png(30, 90, 2), png(70, 50, 3));
        let mut prompt = vec![3, 17];
        for (picture, cells) in [(&a, 4), (&b, 3)] {
            let ids = engine.picture(picture).unwrap();
            assert_eq!((ids.clone(), ids.len()), (reference.picture(picture).unwrap(), cells));
            prompt.extend(ids);
            prompt.extend([9, 42]);
        }
        assert_eq!(engine.picture(&a).unwrap(), prompt[2]..prompt[2] + 4);
        let want = [fed(&mut reference, &prompt), decoded(&mut reference, 5)];
        let mut got = vec![fed(&mut engine, &prompt), decoded(&mut engine, 5)];
        let other = engine.picture(&c).unwrap();
        assert_eq!(reference.picture(&c).unwrap(), other);
        let swapped: Vec<u32> = [&prompt[..2], &other.collect::<Vec<_>>(), &prompt[6..]].concat();
        let [first, second] = want;
        let want = [first, second, fed(&mut reference, &swapped)];
        got.push(fed(&mut engine, &swapped));
        close(&got, &want);
        let (by, most) = apart(&want[2].1, &want[0].1);
        assert!(by > 2.0 * CLOSE * most.max(1.0), "another picture moves the logits by {by} alone");
        by_token(&mut engine, got);
    }

    /// Tokens each alone, in one step, give the logits that each gives decoded alone, bit for bit: after a prompt, of
    /// 8 tokens and of 3, with the experts on the GPU, and on the nodes too, of one engine, whose nodes' threads sum
    /// as they sum each time, and whose batch is the least, 16. It runs where a GPU is.
    #[test]
    fn tokens_each_alone_give_the_logits_of_each_decoded() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::new(11);
        let dir = Scratch::new("alone");
        s.write(&dir.0).unwrap();
        let (prompt, tokens) = ([3, 17, 42, 3, 9, 49, 0, 21], [8, 8, 1, 2, 30, 5, 6, 7]);
        for (nodes, slots, batch) in [(1, None, None), (2, Some(40), Some(16))] {
            let options = Options { ctx: 64, nodes: Some(nodes), slots, batch, ..Options::default() };
            let mut d = Engine::load(&dir.0, &options).unwrap();
            d.feed(&prompt, &mut |_, _| {}).unwrap();
            d.checkpoint().unwrap();
            let want: Vec<Vec<f32>> = tokens.iter().chain(&[4, 4, 4]).map(|&t| d.decode(t).unwrap()).collect();
            let decoded = d.tokens().to_vec();
            d.back_to_checkpoint().unwrap();
            let got = [d.alone(&tokens).unwrap(), d.alone(&[4, 4, 4]).unwrap()].concat();
            for (k, (got, want)) in got.iter().zip(&want).enumerate() {
                assert!(same(got, want), "{nodes} nodes, {slots:?} slots, token {k}: {:?} apart", apart(got, want));
            }
            assert_eq!(d.tokens(), decoded);
        }
    }

    /// A decoding past [`SETTLE`] tokens has its steps take [`REST`] at most, and gives the memory of its batch's to
    /// the cache of experts, which the next prompt's steps take back: the logits are those of each token decoded alone
    /// all the while, and a drafter's cycles decode the tokens of greedy decoding across both. It runs where a GPU is.
    #[test]
    fn a_long_decoding_gives_its_batch_to_the_cache_and_a_prompt_takes_it_back() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::new(11);
        let dir = Scratch::new("settle");
        s.write(&dir.0).unwrap();
        s.write_draft(&dir.0, &draft_hp(&s.hp), 5).unwrap();
        let count = SETTLE + 44;
        let prompt: Vec<u32> = (0..40).map(|i| (i * 7 % 50) as u32).collect();
        let run: Vec<u32> = (0..count).map(|i| (i * 11 % 50) as u32).collect();
        let more: Vec<u32> = (0..30).map(|i| (i * 13 % 50) as u32).collect();
        let sequence = [&prompt[..], &run, &more].concat();
        let options = Options { ctx: 512, nodes: Some(1), batch: Some(64), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        // The logits of the prompt and of each token decoded; then of the prompt after them, and of some tokens after
        // it; and the batch of the engine's steps after each.
        let mut got = vec![fed(&mut engine, &prompt)];
        got.extend(run.iter().map(|&t| decoded(&mut engine, t)));
        let rested = engine.steps_batch();
        got.push(fed(&mut engine, &sequence));
        got.extend(more.iter().take(3).map(|&t| decoded(&mut engine, t)));
        assert_eq!((rested, engine.steps_batch()), (REST, 64));
        by_token(&mut engine, got);
        drop(engine);
        // Greedy decoding across both, of plain steps and of a drafter's cycles.
        let greedy = |options: &Options| {
            let mut d = Engine::load(&dir.0, options).unwrap();
            d.unpaced();
            let mut tokens = vec![argmax(&d.feed(&prompt, &mut |_, _| {}).unwrap().0)];
            while tokens.len() <= count {
                tokens.push(d.decode_sampled(*tokens.last().unwrap(), &mut Sampler::greedy()).unwrap());
            }
            let after = [&prompt[..], &tokens[..count], &more].concat();
            tokens.push(argmax(&d.feed(&after, &mut |_, _| {}).unwrap().0));
            for _ in 0..8 {
                tokens.push(d.decode_sampled(*tokens.last().unwrap(), &mut Sampler::greedy()).unwrap());
            }
            tokens
        };
        assert_eq!(greedy(&Options { draft: 3, ..options }), greedy(&options));
    }

    /// A sequence goes back to the end of its last prompt past steps that wrote over the rows of the sliding windows of
    /// it, which the engine copies to the host before: past a batch's step that wrote over the first of them, and past
    /// a rebatch that kept the window of the sequence's end alone. The logits of the tokens after are those of each token
    /// decoded alone from the first, bit for bit. It runs where a GPU is.
    #[test]
    fn a_sequence_goes_back_to_its_prompt_past_steps_that_wrote_over_the_windows_rows() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::new(11);
        let dir = Scratch::new("windows");
        s.write(&dir.0).unwrap();
        let tokens = |n: usize, k: usize| -> Vec<u32> { (0..n).map(|i| (i * k % 50) as u32).collect() };
        let (first, more, run) = (tokens(1024, 7), tokens(1024, 13), tokens(SETTLE + 8, 11));
        let second = [&first[..], &[33]].concat();
        let after = [5, 21, 8];
        let options = Options { ctx: 4096, nodes: Some(1), batch: Some(512), ..Options::default() };
        // Of steps of 512 tokens, a window's cache has 1024 + 512 rows: the steps of `more`, to position 2050, write
        // over the first 514 rows of the first prompt's window. Past `SETTLE`, at position 1281, the rebatch to `REST`
        // keeps the window of the sequence's end in rows of 1024 + 256, past the second prompt's first 256.
        let mut d = Engine::load(&dir.0, &options).unwrap();
        d.feed(&first, &mut |_, _| {}).unwrap();
        for t in [9, 49] {
            d.decode(t).unwrap();
        }
        d.extend(&more, &mut |_| {}).unwrap();
        assert_eq!(d.rollback(0).unwrap(), first.len());
        let mut got = after.map(|t| decoded(&mut d, t)).to_vec();
        assert_eq!(d.feed(&second, &mut |_, _| {}).unwrap().1, first.len());
        for &t in &run {
            d.decode(t).unwrap();
        }
        assert_eq!(d.rollback(0).unwrap(), second.len());
        got.extend(after.map(|t| decoded(&mut d, t)));
        by_token(&mut d, got);
    }

    /// The caches of full attention grow as a sequence does, past their first granule, with its rows where they were,
    /// and give the memory back to the cache of experts as a shorter one starts, which reads the experts it takes again
    /// from the checkpoint: the logits are those of each token decoded alone all the while. The cache of
    /// experts holds all the experts at first, and leaves free less than the growth takes, so that the growth takes
    /// some of its slots: the experts are wide, so that the sequence that the memory holds without them is long enough
    /// to grow past twice its first rows. Then the memory holds half of them at first: the GPU streams the others and
    /// copies those that the cache takes back from the nodes, and the caches of full attention are rings, past which
    /// the nodes hold the positions. It runs where a GPU is.
    #[test]
    fn the_caches_grow_with_the_sequence_and_give_back_what_a_shorter_one_does_not_need() {
        let Ok(cuda) = kernite_cuda::Cuda::new() else {
            eprintln!("no GPU: the engine is not run");
            return;
        };
        let s = Synthetic::wide(5);
        let dir = Scratch::alone("growth");
        s.write(&dir.0).unwrap();
        let prompt: Vec<u32> = (0..1100).map(|i| (i * 7 % 50) as u32).collect();
        // What the engine leaves free with no experts, and with all of them.
        let options = |slots, reserve| Options {
            ctx: 4096,
            nodes: Some(1),
            reserve: Some(reserve),
            slots,
            batch: Some(512),
            long: None,
            outputs: None,
            qkv: None,
            head: None,
            ring: None,
            draft: 0,
        };
        let free = || cuda.memory().unwrap().0;
        let left = Engine::load(&dir.0, &options(Some(0), 0)).map(|_engine| free()).unwrap();
        let all = Engine::load(&dir.0, &options(None, 0)).map(|engine| (left - free(), engine.slots())).unwrap();
        assert_eq!(all.1, s.hp.n_phys * s.hp.n_expert);
        for (reserve, holds_all) in [(left - all.0 - (8 << 20), true), (left - all.0 / 2, false)] {
            let mut engine = Engine::load(&dir.0, &options(None, reserve)).unwrap();
            let at_load = engine.slots();
            let mut got = vec![fed(&mut engine, &prompt)];
            let grown = engine.slots();
            got.push(decoded(&mut engine, 9));
            got.push(fed(&mut engine, &[21, 3]));
            let shorter = engine.slots();
            let says = format!("expert slots: {at_load} at load, {grown} as the caches grew, {shorter} after");
            assert!((at_load == all.1) == holds_all && grown < at_load && shorter > grown, "{says}");
            by_token(&mut engine, got);
        }
    }

    /// A sequence longer than the rings of full attention, whose positions before a token's window the nodes hold: the
    /// logits are those of each token decoded alone, bit for bit, of a long prompt whose batches' queries take
    /// positions before their windows, of the blocks of both nodes, of a longer one that goes on from it, and of
    /// tokens decoded past the window; and of a prompt gone back to, whose window the rings have moved past, which the
    /// nodes give back. It runs where a GPU is.
    #[test]
    fn the_nodes_hold_the_positions_past_the_rings_and_the_logits_stay_those_of_tokens_alone() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::new(7);
        let dir = Scratch::new("ring");
        s.write(&dir.0).unwrap();
        let mut engine = Engine::load(&dir.0, &RING).unwrap();
        let mut got = vec![];
        let long: Vec<u32> = (0..3300).map(|i| (i * 13 % 47) as u32).collect();
        let longer: Vec<u32> = long.iter().copied().chain((0..400).map(|i| (i * 3 % 50) as u32)).collect();
        for prompt in [&long[..1800], &long, &longer] {
            got.push(fed(&mut engine, prompt));
            got.extend([1, 2, 3].map(|t| decoded(&mut engine, t)));
        }
        by_token(&mut engine, got);
        // The window of position 1700 is from 0; the rings hold 1152 on.
        let prompt = &long[..1700];
        let mut got = vec![fed(&mut engine, prompt)];
        got.extend((0..1500).map(|i| decoded(&mut engine, (i * 11 % 50) as u32)));
        got.push(fed(&mut engine, &[prompt, &[9]].concat()));
        got.extend([5, 6, 7].map(|t| decoded(&mut engine, t)));
        by_token(&mut engine, got);
    }

    /// Rings of 2048 rows, whose windows are 1792 positions, past the 256 that the rings keep for steps.
    const RING: Options = Options {
        ctx: 4096,
        nodes: Some(2),
        reserve: None,
        slots: None,
        batch: Some(128),
        long: None,
        outputs: None,
        qkv: None,
        head: None,
        ring: Some(2048),
        draft: 0,
    };

    /// The softmax of the positions that the nodes hold and that of the window, merged, is the softmax of all: the
    /// logits are, as close as [`CLOSE`] says, those of the engine whose caches hold all the positions, of prompts whose
    /// batches' queries take positions before their windows, and of tokens after. It runs where a GPU is.
    #[test]
    fn the_logits_of_positions_at_the_nodes_are_those_of_caches_of_all() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::silent(7);
        let dir = Scratch::new("ring_of_all");
        s.write(&dir.0).unwrap();
        let long: Vec<u32> = (0..3300).map(|i| (i * 13 % 47) as u32).collect();
        let [ring, all] = [RING.ring, None].map(|ring| {
            let mut engine = Engine::load(&dir.0, &Options { ring, ..RING }).unwrap();
            let mut got = vec![fed(&mut engine, &long[..1800]), fed(&mut engine, &long)];
            got.extend([1, 2, 3].map(|t| decoded(&mut engine, t)));
            got
        });
        close(&ring, &all);
    }

    /// The experts of a batch that the GPU streams give the logits of each token decoded alone: of a cache of none, with every expert that a batch picks streamed, of NVFP4 and of MXFP8, in rounds of 4, which the copies
    /// beside lay in a stage by the layer's format while the GPU works out the round before. The router of each layer
    /// chooses the same 8 experts for every token. It runs where a GPU is.
    #[test]
    fn the_experts_that_the_gpu_streams_give_the_logits_of_tokens_alone() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(3);
        let dir = Scratch::new("stream");
        s.write(&dir.0).unwrap();
        let prompt: Vec<u32> = (0..300).map(|i| (i * 13 % 50) as u32).collect();
        let options = Options { ctx: 512, nodes: Some(2), slots: Some(0), batch: Some(128), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        let stream = engine.stream_all().expect("a cache of no slots streams");
        let got = vec![fed(&mut engine, &prompt), fed(&mut engine, &[21, 3])];
        // 3 batches of the prompt, and one of 2 tokens, each of 8 experts of each layer the tokens visit.
        let streamed = stream.borrow().streamed;
        assert!(streamed >= 4 * 8 * s.hp.n_phys, "{streamed} experts streamed");
        by_token(&mut engine, got);
    }

    /// A prompt of more tokens than a batch is taken in equal steps, of the most tokens of a long one's at most, with
    /// memory that the cache of experts gives back, and the sliding windows' rings made again for them, of more
    /// rows, and back, with the window's positions where they go: the logits are those of each token decoded alone, of the
    /// prompt, of a token decoded after it, of a few tokens more in steps of a batch, and of a
    /// long run of them after those, in steps of fewer. It runs where a GPU is.
    #[test]
    fn a_long_prompt_in_steps_of_more_tokens_gives_the_logits_of_tokens_alone() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::new(5);
        let dir = Scratch::new("long");
        s.write(&dir.0).unwrap();
        let tokens: Vec<u32> = (0..1000).map(|i| (i * 11 % 50) as u32).collect();
        let options = Options { ctx: 1024, nodes: Some(2), batch: Some(64), long: Some(512), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        let steps = [600, 43, 350].map(|len| engine.long(len).unwrap());
        assert_eq!(steps, [304, 64, 352], "the most tokens of a step");
        let d = &mut engine;
        let got = vec![fed(d, &tokens[..600]), decoded(d, 7), fed(d, &tokens[..650]), fed(d, &tokens)];
        by_token(d, got);
    }

    /// A prompt of more than 2 steps of more tokens than a batch's, of an engine that streams experts, lends its steps
    /// the GPU's vocabulary head, which the nodes hold all of: the logits of its last token, which the GPU works out
    /// once it has the head again, are those of each token decoded alone, bit for bit, and so are those of the tokens
    /// decoded after it, and those of a second prompt that lends it. It runs where a GPU is.
    #[test]
    fn a_prompt_that_lends_its_steps_the_vocabulary_head_gives_the_logits_of_tokens_alone() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::new(5);
        let dir = Scratch::new("lend");
        s.write(&dir.0).unwrap();
        let tokens: Vec<u32> = (0..700).map(|i| (i * 7 % 50) as u32).collect();
        let options = Options {
            ctx: 1024,
            nodes: Some(2),
            slots: Some(USED),
            batch: Some(32),
            long: Some(64),
            ..Options::default()
        };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        assert!(engine.lends(), "the nodes hold all of the head");
        assert_eq!([400, 300].map(|len| engine.long(len).unwrap()), [64, 64], "the most tokens of a step");
        let d = &mut engine;
        let got = vec![fed(d, &tokens[..400]), decoded(d, 7), fed(d, &tokens), decoded(d, 3)];
        by_token(d, got);
    }

    /// A feed whose flag is set stops at the end of the step it is in, with [`Cancelled`], and the sequence keeps the
    /// tokens of its steps: of a long prompt, a step of more tokens than a batch, whose memory goes back to the cache
    /// of experts. The prompt fed again goes on from them, and its logits are those of each token decoded
    /// alone, and so are those of a token after it. It runs where a GPU is.
    #[test]
    fn a_cancelled_feed_keeps_the_tokens_of_its_steps_and_the_prompt_goes_on_from_them() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::new(5);
        let dir = Scratch::new("cancel");
        s.write(&dir.0).unwrap();
        let tokens: Vec<u32> = (0..600).map(|i| (i * 11 % 50) as u32).collect();
        let options = Options { ctx: 1024, nodes: Some(2), batch: Some(64), long: Some(512), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        engine.cancel_on(Some(cancel.clone()));
        let stopped = engine.feed(&tokens, &mut |_, _| cancel.store(true, Ordering::Relaxed));
        assert!(stopped.is_err_and(|e| e.is::<Cancelled>()), "the feed stops with `Cancelled`");
        assert_eq!(engine.tokens(), &tokens[..304], "the tokens of the first step");
        cancel.store(false, Ordering::Relaxed);
        let (logits, reused) = engine.feed(&tokens, &mut |_, _| {}).unwrap();
        assert_eq!(reused, 304, "the prompt goes on from the tokens of the first step");
        let got = vec![(tokens, logits), decoded(&mut engine, 7)];
        by_token(&mut engine, got);
    }

    /// The taps that the steps write for a drafter, the inputs of a visit of the prelude, of one of the loop's second
    /// pass, and the output normed, are those of each token decoded alone, bit for bit, of the first tokens, of a batch
    /// after them, and of a token after it; and the reference's, as close as [`CLOSE`] says. Of loud experts, the
    /// first token's input of the visit after the first is the reference's to 4 steps of BF16 of the largest, of more
    /// than half of the first 7 models: a sum in 100 of the attention's is a rounding of FP16 from the reference's, by
    /// which some of an expert's outputs round to the BF16 beside the reference's, and in some models a code of its
    /// input moves by a step, and then all after it. It runs where a GPU is.
    #[test]
    fn the_taps_of_the_steps_are_the_references() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::silent(7);
        let dir = Scratch::new("taps");
        s.write(&dir.0).unwrap();
        let count = s.hp.schedule().len();
        let targets = [1, count / 2 + 1, count];
        let model = Model { hp: s.hp.clone(), w: &s.weights };
        let mut seq = ik_model::reference::Sequence::new(&s.hp);
        let tokens: Vec<u32> = (0..21).map(|i| (i * 13 % 50) as u32).collect();
        let options = Options { ctx: 64, nodes: Some(2), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        engine.tap(&targets).unwrap();
        let n = s.hp.n_embd;
        let mut alone = vec![];
        for (i, &t) in tokens.iter().enumerate() {
            engine.extend(&[t], &mut |_| {}).unwrap();
            alone.push(engine.taps(1).unwrap());
            for (k, (got, want)) in alone[i].chunks_exact(n).zip(&model.tapped(&mut seq, t, &targets).1).enumerate() {
                let (worst, most) = apart(got, want);
                assert!(worst <= CLOSE * most.max(1.0), "tap {k} of token {i}: {worst} apart of {most}");
            }
        }
        engine.reset().unwrap();
        for (from, to) in [(0, 1), (1, 3), (3, 20), (20, 21)] {
            engine.extend(&tokens[from..to], &mut |_| {}).unwrap();
            let got = engine.taps(to - from).unwrap();
            for (k, tap) in got.chunks_exact((to - from) * n).enumerate() {
                for (i, got) in tap.chunks_exact(n).enumerate() {
                    let want = &alone[from + i][k * n..][..n];
                    assert!(same(got, want), "tap {k} of token {}: {:?} apart", from + i, apart(got, want));
                }
            }
        }
        drop(engine);
        let far = (1..8).map(|seed| {
            let s = Synthetic::pinned(seed);
            s.write(&dir.0).unwrap();
            let mut engine = Engine::load(&dir.0, &options).unwrap();
            engine.tap(&[1, count]).unwrap();
            engine.extend(&tokens[..1], &mut |_| {}).unwrap();
            let model = Model { hp: s.hp.clone(), w: &s.weights };
            let want = model.tapped(&mut ik_model::reference::Sequence::new(&s.hp), tokens[0], &[1]).1;
            let (worst, most) = apart(&engine.taps(1).unwrap()[..n], &want[0]);
            worst / most
        });
        let far: Vec<f32> = far.collect();
        let close = far.iter().filter(|&&far| far <= 4.0 / 256.0).count();
        assert!(close > far.len() / 2, "of loud experts: {far:?} apart");
    }

    /// The experts that the routing chooses come into the cache, which holds others at first, in rounds as tokens are
    /// decoded, copied from the nodes beside the steps into the slots of those it does not choose: the logits, of the
    /// nodes' experts and of the GPU's, are the same all the while. The router of each layer chooses the same experts for every token. It runs where a
    /// GPU is.
    #[test]
    fn the_experts_chosen_come_into_the_cache_and_the_logits_stay() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(3);
        let dir = Scratch::new("swaps");
        s.write(&dir.0).unwrap();
        let tokens: Vec<u32> = (0..80).map(|i| (i * 13 % 50) as u32).collect();
        let options = Options { ctx: 128, nodes: Some(2), slots: Some(USED), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        let chosen = |i: usize, e: usize| (e + 5 * i).is_multiple_of(16);
        assert!(engine.held().iter().all(|held| held.iter().filter(|&&h| h).count() == USED));
        let mut got = vec![fed(&mut engine, &tokens[..1])];
        got.extend(tokens[1..].iter().map(|&t| decoded(&mut engine, t)));
        for (i, held) in engine.held().iter().enumerate() {
            let wanted: Vec<bool> = (0..held.len()).map(|e| chosen(i, e)).collect();
            assert_eq!(held, &wanted, "the experts of layer {i} that the cache holds");
        }
        by_token(&mut engine, got);
    }

    /// Where the GPU streams a batch's experts, the cache's swaps after a batch's step take the spare stage beside
    /// the next, which puts them in their slots at visits' starts as their copies end: the experts chosen come into
    /// the cache as a prompt of 5 steps is fed, and the logits of the prompt and of another after are those
    /// of each token decoded alone. The router of each layer chooses the same experts for every token.
    /// It runs where a GPU is.
    #[test]
    fn swaps_beside_a_prompts_steps_give_the_logits_of_tokens_alone() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(4);
        let dir = Scratch::new("swaps_beside");
        s.write(&dir.0).unwrap();
        let prompt: Vec<u32> = (0..320).map(|i| (i * 7 % 50) as u32).collect();
        let options = Options { ctx: 512, nodes: Some(2), slots: Some(USED), batch: Some(64), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        let got = vec![fed(&mut engine, &prompt), fed(&mut engine, &[21, 3])];
        let chosen = |i: usize, e: usize| (e + 5 * i).is_multiple_of(16);
        for (i, held) in engine.held().iter().enumerate() {
            let wanted: Vec<bool> = (0..held.len()).map(|e| chosen(i, e)).collect();
            assert_eq!(held, &wanted, "the experts of layer {i} that the cache holds");
        }
        by_token(&mut engine, got);
    }

    /// The reference's decoder goes back as it starts again: its script's logits are those of the same tokens fed
    /// to a new sequence.
    #[test]
    fn the_references_saves_are_its_sequence_again() {
        let s = Synthetic::new(3);
        let model = || Model { hp: s.hp.clone(), w: &s.weights };
        let got = script(&mut Run::new(model(), 64));
        let fresh = |tokens: &[u32]| Run::new(model(), 64).extend(tokens, &mut |_| {}).unwrap();
        assert_eq!(got[5].1, fresh(&[3, 17, 42, 3, 9, 49, 0, 21, 8, 8]));
        assert_eq!(got[7].1, fresh(&[3, 17, 42, 3, 9, 49, 0, 21, 8, 8, 7]));
        assert_eq!(got[8].1, fresh(&[3, 17, 42, 3, 9, 49, 0, 21, 8, 8, 6]));
        assert_eq!(got[9].1, fresh(&[21, 3]));
    }
}
