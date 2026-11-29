//! `trace`: what one forward pass actually does, read back from the buffers that pass wrote.
//!
//! Nothing here re-runs the model on the host. The device runs one `forward_only` pass over the
//! prompt and every number below comes from a buffer of that pass: `qkv` after RoPE and QK-Norm,
//! `attn_lse`, `mlp_down`, `x_final_norm`'s source and `logits`. The host work is only the part
//! the kernels deliberately do not keep: the attention matrix (no [seq, seq] score buffer is ever
//! materialised, so it is recomputed from Q, K and the stored LSE), the logit lens (final norm
//! plus LM head applied to an intermediate residual) and the tracked word's cosine.
//!
//! # Why the mask matters more than the arithmetic
//!
//! With `attention_mscale` the fast half of the heads (`h * 2 < num_heads`) only sees the last
//! `ModelConfig::attention_window()` keys, and the slow half sees the whole causal range. That
//! mask lives in the shader, not in a buffer, so a host recomputation that used a plain causal
//! mask would show keys the kernel never attended to and every conclusion drawn from the map
//! would be about a different model. The mask here is spelled from the config, the same way
//! `builder.rs` spells the uniform the kernel reads.
//!
//! Three self-checks run before anything is reported, and the command fails when one of them
//! disagrees: a trace that does not reproduce the kernels is worse than no trace at all.

use crate::cli::TraceArgs;
use crate::cmd::generate::{apply_loop, read_sidecar, resolve_default_asset};
use crate::data::{BpeTokenizer, ByteTokenizer, Tokenizer};
use crate::kernels::KernelRegistry;
use crate::nn::{ModelConfig, PolarisTransformer};
use crate::vulkan::VulkanEngine;
use anyhow::{bail, Result};
use colored::*;
use std::fmt::Write as _;
use std::io::{BufWriter, Write as _};
use std::path::Path;
use wgpu::CommandEncoderDescriptor;

const RULE: usize = 78;

/// One layer's findings, small enough to keep the whole stack in memory before anything prints.
struct LayerTrace {
    /// Shannon entropy of the last query row, per head, in bits.
    entropy: Vec<f64>,
    /// `(weight, key position)` of the last query row, per head, heaviest first.
    top: Vec<Vec<(f64, usize)>>,
    /// Whether this head was restricted to the local window.
    local: Vec<bool>,
    /// Keys that head could see at the last query row.
    visible: Vec<usize>,
    /// Top lens candidates at the last position: `(logit, token id)`.
    lens: Vec<(f64, u32)>,
    /// Rank of the model's own final prediction inside this layer's lens, 1-based.
    pred_rank: usize,
}

pub async fn run_trace(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    args: TraceArgs,
) -> Result<()> {
    // The sidecar is the only record of the graph switches that are not weights. `generate` can
    // fall back to defaults because a wrong guess still produces text; a trace would produce
    // numbers that agree with a model nobody trained, so this one refuses.
    let Some(arch) = read_sidecar(&args.checkpoint) else {
        bail!(
            "{} has no sidecar ({}): it records qk_norm, tie_embeddings and attention_mscale, \
             and tracing the wrong graph is worse than not tracing at all",
            args.checkpoint.display(),
            args.checkpoint.with_extension("json").display()
        );
    };

    let bpe_path = args.bpe_assets.clone().or_else(|| {
        let mentioned = args.checkpoint.to_string_lossy().into_owned();
        let names: [&str; 2] = if mentioned.contains("1024") {
            ["bpe_assets_1024.json", "bpe_assets_2048.json"]
        } else {
            ["bpe_assets_2048.json", "bpe_assets_1024.json"]
        };
        names
            .iter()
            .find_map(|name| resolve_default_asset(name, Some(&args.checkpoint)))
    });

    let (tokenizer, tokenizer_name) = match &bpe_path {
        Some(path) => (
            Tokenizer::from_assets_file(path)?,
            format!("BPE {}", path.display()),
        ),
        None => (Tokenizer::Byte(ByteTokenizer::new()), "byte".to_string()),
    };
    anyhow::ensure!(
        tokenizer.vocab_size() == arch.vocab_size,
        "the tokenizer has {} entries but the checkpoint's embedding has {} rows: {} does not \
         belong to this checkpoint (pass the assets it was trained with)",
        tokenizer.vocab_size(),
        arch.vocab_size,
        match &bpe_path {
            Some(p) => p.display().to_string(),
            None => "the byte tokenizer".to_string(),
        }
    );

    let mut config = ModelConfig::new(
        arch.vocab_size,
        arch.hidden_dim,
        arch.intermediate_dim,
        arch.num_layers,
        arch.num_heads,
        arch.seq_len,
    );
    config.qk_norm = arch.qk_norm;
    config.tie_embeddings = arch.tie_embeddings;
    config.train_depth_mix = arch.depth_mix;
    config.attention_mscale = arch.attention_mscale;
    apply_loop(&mut config, &arch);

    // The model keeps its own copy of the config; this one stays the trace's reference for the
    // mask, the window and the shapes every readback is sliced with.
    let mut model = PolarisTransformer::new(engine, kernels, config.clone(), 1)?;
    model.load_checkpoint(engine, kernels, &args.checkpoint)?;

    let mut prompt = tokenizer.encode_prompt(&args.prompt);
    if let Some(n) = args.tokens {
        anyhow::ensure!(n > 0, "--tokens must be at least 1, got 0");
        prompt.truncate(n);
    }
    prompt.truncate(config.seq_len);
    if prompt.is_empty() {
        // encode_prompt always prepends BOS, so this only guards a tokenizer that does not
        prompt.push(tokenizer.bos_token());
    }

    let mut padded = vec![0u32; config.seq_len];
    padded[..prompt.len()].copy_from_slice(&prompt);
    engine.write_u32_buffer(&model.input_buf, &padded);

    let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("Trace Encoder"),
    });
    model.forward_only(kernels, &mut encoder);
    engine.queue.submit(std::iter::once(encoder.finish()));

    let seq = config.seq_len;
    let d = config.hidden_dim;
    let hd = config.head_dim;
    let heads = config.num_heads;
    let vocab = config.vocab_size;
    let step = 3 * d;
    let scale = 1.0 / (hd as f64).sqrt();
    let window = config.attention_window();
    let mscale = config.attention_mscale;
    let prompt_len = prompt.len();
    let last = prompt_len - 1;

    // The head buffer of a tied model is `transpose(embed)`, refreshed by `load_checkpoint`, so
    // both cases read the same matrix here and no branch is needed.
    let gamma = engine.read_buffer(&model.final_norm.val).await?;
    let head = engine.read_buffer(&model.lm_head.val).await?;
    let all_logits = engine.read_buffer(&model.logits).await?;
    let final_logits = &all_logits[last * vocab..(last + 1) * vocab];
    let prediction = argmax(final_logits);

    let track_vec = match &args.track {
        Some(word) => {
            // A word tokenizes differently standing alone and in running text: this BPE keeps the
            // leading space in the piece (" снег" is one token, "снег" is another run entirely),
            // and it is case sensitive. Every form is a candidate, and the first one that occurs
            // in the prompt is the one whose positions the tracker follows.
            let mut forms: Vec<Vec<u32>> = Vec::new();
            for candidate in [
                word.clone(),
                format!(" {word}"),
                word.to_lowercase(),
                format!(" {}", word.to_lowercase()),
            ] {
                let ids: Vec<u32> = tokenizer
                    .encode_prompt(&candidate)
                    .into_iter()
                    .skip(1)
                    .collect();
                if !ids.is_empty() && !forms.contains(&ids) {
                    forms.push(ids);
                }
            }
            anyhow::ensure!(
                !forms.is_empty(),
                "--track {:?} encodes to no token with this tokenizer",
                word
            );
            let ids = forms
                .iter()
                .find(|ids| !occurrences(&prompt, ids).is_empty())
                .cloned()
                .unwrap_or_else(|| forms[0].clone());
            let embed = engine.read_buffer(&model.embed.val).await?;
            let mut v = vec![0.0f32; d];
            for &id in &ids {
                anyhow::ensure!(
                    (id as usize) < vocab,
                    "--track token id {} is outside the vocabulary of {}",
                    id,
                    vocab
                );
                let row = &embed[id as usize * d..(id as usize + 1) * d];
                for i in 0..d {
                    v[i] += row[i];
                }
            }
            let n = ids.len() as f32;
            for x in v.iter_mut() {
                *x /= n;
            }
            Some((v, ids))
        }
        None => None,
    };

    // Preallocated once: the row buffers are reused for every (layer, head, query), so the host
    // side allocates nothing inside the O(layers * heads * prompt^2) loop.
    let mut scores = vec![0.0f64; prompt_len];
    let mut probs = vec![0.0f64; prompt_len];
    let mut normed = vec![0.0f64; d];
    let mut lens_logits = vec![0.0f64; vocab];

    let mut layers: Vec<LayerTrace> = Vec::with_capacity(config.num_layers);
    let mut track_grid: Vec<Vec<f32>> = Vec::new();
    let mut row_err = 0.0f64;
    let mut masked_max = 0.0f64;
    let mut lse_err = 0.0f64;
    let mut lens_err = 0.0f64;

    for l in 0..config.num_layers {
        let qkv = engine.read_buffer(&model.layer_acts[l].qkv).await?;
        let lse = engine.read_buffer(&model.layer_acts[l].attn_lse).await?;
        let down = engine.read_buffer(&model.layer_acts[l].mlp_down).await?;

        let mut entropy = vec![0.0f64; heads];
        let mut top = vec![Vec::new(); heads];
        let mut local = vec![false; heads];
        let mut visible = vec![0usize; heads];

        for h in 0..heads {
            // The shader's rule, `head_idx * 2 < num_heads`, and its window test on the query
            // side: keys at or above `i + 1 - window` are the ones a local head can reach.
            let is_local = mscale && h * 2 < heads;
            local[h] = is_local;

            for i in 0..prompt_len {
                let j0 = if is_local {
                    (i + 1).saturating_sub(window)
                } else {
                    0
                };
                // Every position the mask removes must read as an exact zero, so the row starts
                // zeroed and a stale entry from a wider row cannot survive into the report.
                probs.fill(0.0);

                let q_base = i * step + h * hd;
                let mut row_max = f64::NEG_INFINITY;
                for j in j0..=i {
                    let s = score(&qkv, q_base, j * step + d + h * hd, hd, scale);
                    scores[j] = s;
                    if s > row_max {
                        row_max = s;
                    }
                }

                let mut sum = 0.0f64;
                for j in j0..=i {
                    sum += (scores[j] - row_max).exp();
                }
                let lse_stored = lse[h * seq + i] as f64;
                lse_err = lse_err.max(((row_max + sum.ln()) - lse_stored).abs());

                let mut row_sum = 0.0f64;
                for j in j0..=i {
                    let p = (scores[j] - lse_stored).exp();
                    probs[j] = p;
                    row_sum += p;
                }
                row_err = row_err.max((row_sum - 1.0).abs());
                for j in 0..j0 {
                    masked_max = masked_max.max(probs[j].abs());
                }
                for j in i + 1..prompt_len {
                    masked_max = masked_max.max(probs[j].abs());
                }

                if i == last {
                    let mut ent = 0.0f64;
                    for j in j0..=i {
                        let p = probs[j];
                        if p > 0.0 {
                            ent -= p * p.log2();
                        }
                        insert_top(&mut top[h], (p, j), args.top);
                    }
                    entropy[h] = ent;
                    visible[h] = i - j0 + 1;
                }
            }
        }

        // Logit lens: the block output is `mlp_down`, which is exactly the stream the next block
        // reads, so applying the final norm and the head to it answers "what would the model say
        // here if this were the last layer".
        lm_head_logits(
            &down[last * d..(last + 1) * d],
            &gamma,
            &head,
            config.eps,
            d,
            vocab,
            &mut normed,
            &mut lens_logits,
        );
        if l + 1 == config.num_layers {
            for v in 0..vocab {
                lens_err = lens_err.max((lens_logits[v] - final_logits[v] as f64).abs());
            }
        }
        let mut lens = Vec::with_capacity(args.top);
        for v in 0..vocab {
            insert_top(&mut lens, (lens_logits[v], v), args.top);
        }
        let pred_rank = 1 + lens_logits.iter().filter(|&&v| v > lens_logits[prediction as usize]).count();

        layers.push(LayerTrace {
            entropy,
            top,
            local,
            visible,
            lens: lens.into_iter().map(|(v, id)| (v, id as u32)).collect(),
            pred_rank,
        });

        if let Some((ref tv, _)) = track_vec {
            // One row per layer, one column per prompt position.
            let mut row = Vec::with_capacity(prompt_len);
            for p in 0..prompt_len {
                row.push(cosine(&down[p * d..(p + 1) * d], tv));
            }
            track_grid.push(row);
        }
    }

    // Where the tracked word actually sits in the prompt, and the strength it reaches there. The
    // fade test runs over those positions only: a position that never held the word would pull
    // the peak down and make an unrelated cell look like the word fading out.
    let track_stats = track_vec.as_ref().map(|(_, ids)| {
        let places = occurrences(&prompt, ids);
        let found = !places.is_empty();
        let counted: Vec<usize> = if found {
            places
        } else {
            (0..prompt_len).collect()
        };
        let mut peak = (f32::NEG_INFINITY, 0usize, 0usize);
        for &p in &counted {
            for (l, row) in track_grid.iter().enumerate() {
                if row[p] > peak.0 {
                    peak = (row[p], l, p);
                }
            }
        }
        (counted, peak, found)
    });

    // ---- the three self-checks, before any report is printed ----
    let ok_rows = row_err <= 1e-4 && masked_max == 0.0;
    let ok_lse = lse_err <= 1e-4;
    let ok_lens = lens_err <= 1e-4;

    println!();
    println!(
        "  {}",
        "Self-checks · host arithmetic against the kernels".cyan().bold()
    );
    println!("  {}", "─".repeat(RULE).dimmed());
    println!(
        "  1  rows sum to 1 after masking      max |sum - 1| {:.2e}   max masked |p| {:.1e}   {}",
        row_err,
        masked_max,
        verdict(ok_rows)
    );
    println!(
        "  2  stored LSE reproduced             max |lse - lse_hat| {:.2e}                     {}",
        lse_err,
        verdict(ok_lse)
    );
    println!(
        "  3  last-layer lens = model logits    max |lens - logits| {:.2e}                     {}",
        lens_err,
        verdict(ok_lens)
    );

    if !(ok_rows && ok_lse && ok_lens) {
        bail!(
            "the trace disagrees with the kernels: row sum {:.3e} (limit 1e-4), masked {:.3e} \
             (must be 0), lse {:.3e}, lens {:.3e}",
            row_err,
            masked_max,
            lse_err,
            lens_err
        );
    }

    // ---- report ----
    let head_desc = format!("{} layers x {} heads x {} per head", config.num_layers, heads, hd);
    println!();
    println!("  {}", "Trace · one forward pass".cyan().bold());
    println!("  {}", "─".repeat(RULE).dimmed());
    println!("  {:<16} {}", "checkpoint".dimmed(), args.checkpoint.display());
    println!("  {:<16} {}", "tokenizer".dimmed(), tokenizer_name);
    println!(
        "  {:<16} d={} inter={} heads={} ctx={} vocab={}  ({})",
        "model".dimmed(),
        d,
        config.intermediate_dim,
        heads,
        seq,
        vocab,
        head_desc
    );
    println!(
        "  {:<16} qk_norm={} tie_embeddings={} depth_mix={} attention_mscale={}",
        "graph".dimmed(),
        config.qk_norm,
        config.tie_embeddings,
        config.train_depth_mix,
        mscale
    );
    println!(
        "  {:<16} {}",
        "mask".dimmed(),
        if mscale {
            format!(
                "causal; heads h*2 < {} see the last {} keys, the rest see the whole prefix",
                heads, window
            )
        } else {
            "causal, every head sees the whole prefix".to_string()
        }
    );

    let mut shown = String::new();
    for (i, &id) in prompt.iter().enumerate() {
        if i > 0 {
            shown.push(' ');
        }
        let _ = write!(shown, "{}", quoted(&tokenizer, id, 10));
    }
    println!(
        "  {:<16} {} tokens: {}",
        "prompt".dimmed(),
        prompt_len,
        shown.dimmed()
    );

    println!();
    println!("  {}", "Attention · last prompt token".cyan().bold());
    println!("  {}", "─".repeat(RULE).dimmed());
    for (l, lt) in layers.iter().enumerate() {
        println!(
            "  Layer {} {}",
            l,
            format!(
                "query {} {}",
                last,
                quoted(&tokenizer, prompt[last], 14)
            )
            .dimmed()
        );
        for (h, head_top) in lt.top.iter().enumerate() {
            let mut line = format!(
                "    h{:<2} {:<6} H {:>5.2}  {:>3}k  ",
                h,
                if lt.local[h] { "local" } else { "global" },
                lt.entropy[h],
                lt.visible[h]
            );
            if head_top.is_empty() {
                line.push_str("(none)");
            }
            for (w, j) in head_top {
                let _ = write!(line, "{} {:.3}  ", quoted(&tokenizer, prompt[*j], 10), w);
            }
            println!("{}", line.trim_end());
        }
    }

    println!();
    println!(
        "  {}",
        "Logit lens · final norm + LM head on every block output".cyan().bold()
    );
    println!("  {}", "─".repeat(RULE).dimmed());
    for (l, lt) in layers.iter().enumerate() {
        let mut line = format!("  Layer {:<2} rank {:>5}  ", l, lt.pred_rank);
        for (v, id) in &lt.lens {
            let _ = write!(line, "{} {:.2}  ", quoted(&tokenizer, *id, 10), v);
        }
        println!("{}", line.trim_end());
    }
    println!(
        "  {}",
        format!(
            "rank = position of {} in that lens; the model's own argmax at the last position",
            quoted(&tokenizer, prediction, 14)
        )
        .dimmed()
    );

    if let (Some((_, ids)), Some((_, peak, found))) = (&track_vec, &track_stats) {
        let mut word = String::new();
        for (i, &id) in ids.iter().enumerate() {
            if i > 0 {
                word.push(' ');
            }
            let _ = write!(word, "{}", quoted(&tokenizer, id, 10));
        }
        println!();
        println!(
            "  {}",
            format!(
                "Track {} · cosine between its embedding and the residual per layer and position",
                word
            )
            .cyan()
            .bold()
        );
        println!("  {}", "─".repeat(RULE).dimmed());
        if !found {
            println!(
                "  {}",
                "the word does not occur as one token run in this prompt; every position is shown"
                    .dimmed()
            );
        }
        let mut header = String::from("  layer ");
        for p in 0..prompt_len {
            let _ = write!(header, " {:>5}", p);
        }
        println!("{}", header.dimmed());
        // A tied table starts at `1/d` scale, so on a barely trained checkpoint the block output
        // can outweigh the token's own row and leave the cosine negative everywhere at the word's
        // position. Half of a negative peak marks every cell, which says nothing, so the threshold
        // is only drawn when the peak is positive.
        let threshold = (peak.0 > 0.0).then(|| 0.5 * peak.0);
        for (l, row) in track_grid.iter().enumerate() {
            let mut line = format!("  {:<5} ", l);
            for &c in row {
                let mark = matches!(threshold, Some(t) if c < t);
                let _ = write!(line, " {:>5.2}{}", c, if mark { '*' } else { ' ' });
            }
            println!("{}", line.trim_end());
        }
        println!(
            "  {}",
            match threshold {
                Some(t) => format!(
                    "* below half the peak of {:.2} ({:.2}), measured at the word's own position(s)",
                    peak.0, t
                ),
                None => format!(
                    "peak {:.2} is not positive: the word's own position is carried by the block \
                     output, so no half-peak threshold is drawn",
                    peak.0
                ),
            }
            .dimmed()
        );
    }

    // ---- what it says ----
    let sharpest = layers
        .iter()
        .enumerate()
        .flat_map(|(l, lt)| {
            lt.entropy
                .iter()
                .enumerate()
                .map(move |(h, &e)| (e, l, h))
        })
        .fold((f64::INFINITY, 0usize, 0usize), |best, cur| if cur.0 < best.0 { cur } else { best });
    let diffuse = layers
        .iter()
        .enumerate()
        .flat_map(|(l, lt)| {
            lt.entropy
                .iter()
                .enumerate()
                .map(move |(h, &e)| (e, l, h))
        })
        .fold((f64::NEG_INFINITY, 0usize, 0usize), |best, cur| if cur.0 > best.0 { cur } else { best });

    println!();
    println!("  {}", "What this says".cyan().bold());
    println!("  {}", "─".repeat(RULE).dimmed());
    println!(
        "  {:<20} layer {} head {}, H {:.2} bits",
        "sharpest head".dimmed(),
        sharpest.1,
        sharpest.2,
        sharpest.0
    );
    println!(
        "  {:<20} layer {} head {}, H {:.2} bits",
        "most diffuse head".dimmed(),
        diffuse.1,
        diffuse.2,
        diffuse.0
    );

    let appears = layers.iter().position(|lt| lt.pred_rank <= args.top);
    let reaches_one = layers.iter().position(|lt| lt.pred_rank == 1);
    println!(
        "  {:<20} {}",
        "prediction".dimmed(),
        match (appears, reaches_one) {
            (Some(a), Some(o)) => format!(
                "{} enters the top {} at layer {} (rank {}) and is rank 1 at layer {}",
                quoted(&tokenizer, prediction, 14),
                args.top,
                a,
                layers[a].pred_rank,
                o
            ),
            (Some(a), None) => format!(
                "{} enters the top {} at layer {} (rank {}), never rank 1",
                quoted(&tokenizer, prediction, 14),
                args.top,
                a,
                layers[a].pred_rank
            ),
            _ => format!(
                "{} never enters the top {}: the lens disagrees with the last block",
                quoted(&tokenizer, prediction, 14),
                args.top
            ),
        }
    );

    if let (Some(_), Some((counted, peak, _))) = (&track_vec, &track_stats) {
        let threshold = (peak.0 > 0.0).then(|| 0.5 * peak.0);
        // Layer-major, so the first hit is the earliest depth at which the word is no longer
        // recognizable at one of the positions that held it.
        let mut fade: Option<(usize, usize, f32)> = None;
        if let Some(half) = threshold {
            'outer: for &p in counted {
                for (l, row) in track_grid.iter().enumerate() {
                    if row[p] < half {
                        fade = Some((l, p, row[p]));
                        break 'outer;
                    }
                }
            }
        }
        let at_last: Vec<(usize, f32)> = track_grid
            .iter()
            .enumerate()
            .map(|(l, row)| (l, row[last]))
            .collect();
        let mut trail = String::new();
        for (_, c) in &at_last {
            let _ = write!(trail, " {:.2}", c);
        }
        let last_fade = threshold.and_then(|half| at_last.iter().find(|(_, c)| *c < half).copied());
        println!(
            "  {:<20} peak {:.2} at layer {} position {}; {}",
            "entity".dimmed(),
            peak.0,
            peak.1,
            peak.2,
            match (threshold, fade) {
                (None, _) => "no positive peak, no fade threshold".to_string(),
                (_, Some((l, p, c))) => format!(
                    "first below half its peak at layer {} position {} ({:.2})",
                    l, p, c
                ),
                (_, None) => "never drops below half its peak".to_string(),
            }
        );
        println!(
            "  {:<20} cos{} over layers 0..{}; {}",
            "last position".dimmed(),
            trail.trim_end(),
            at_last.len().saturating_sub(1),
            match (threshold, last_fade) {
                (None, _) => "no positive peak to compare against".to_string(),
                (_, Some((l, _))) => {
                    format!("already below half its peak at layer {}", l)
                }
                (_, None) => "still above half its peak in the last block".to_string(),
            }
        );
    }

    // ---- CSV, after every check passed ----
    if let Some(path) = &args.out {
        let rows = write_matrix(engine, &model, &config, prompt_len, path).await?;
        println!();
        println!(
            "  {} {} rows -> {}",
            "attention matrix".dimmed(),
            rows,
            path.display()
        );
    }

    Ok(())
}

/// `q_i · k_j * scale`. The kernel loads Q already multiplied by `1/sqrt(head_dim)` and sums the
/// four lanes of each `vec4`; the host takes the whole row in one f64 sum, which is the same
/// number to within f32 rounding.
fn score(qkv: &[f32], qi: usize, ki: usize, hd: usize, scale: f64) -> f64 {
    let mut acc = 0.0f64;
    for c in 0..hd {
        acc += qkv[qi + c] as f64 * qkv[ki + c] as f64;
    }
    acc * scale
}

/// `logits[v] = sum_i rmsnorm(x)[i] * head[i, v]`, the final norm and the LM head of the graph.
///
/// `head` is `[d x vocab]` row-major, which is the layout the LM-head GEMM reads (`C[b_s x vocab]
/// = A[b_s x d] * B[d x vocab]`); a tied model's head buffer already holds `transpose(embed)`.
fn lm_head_logits(
    x: &[f32],
    gamma: &[f32],
    head: &[f32],
    eps: f32,
    d: usize,
    vocab: usize,
    normed: &mut [f64],
    out: &mut [f64],
) {
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64;
    let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    for i in 0..d {
        normed[i] = f64::from(x[i]) * inv_rms * f64::from(gamma[i]);
    }
    out.fill(0.0);
    for i in 0..d {
        let w = normed[i];
        let row = &head[i * vocab..(i + 1) * vocab];
        for v in 0..vocab {
            out[v] += w * f64::from(row[v]);
        }
    }
}

/// Positions where `ids` appears as a contiguous run: a word the tokenizer splits into several
/// pieces is still one place in the prompt.
fn occurrences(prompt: &[u32], ids: &[u32]) -> Vec<usize> {
    let mut out = Vec::new();
    if ids.is_empty() || ids.len() > prompt.len() {
        return out;
    }
    for start in 0..=prompt.len() - ids.len() {
        if prompt[start..start + ids.len()] == *ids {
            out.push(start);
        }
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..a.len() {
        let (x, y) = (f64::from(a[i]), f64::from(b[i]));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

/// Keeps the `k` heaviest entries, descending; equal weights keep the earlier position first.
fn insert_top<T: PartialOrd>(best: &mut Vec<(T, usize)>, item: (T, usize), k: usize) {
    if k == 0 {
        return;
    }
    if best.len() == k && item.0 <= best[k - 1].0 {
        return;
    }
    let pos = best.iter().position(|e| e.0 < item.0).unwrap_or(best.len());
    best.insert(pos, item);
    if best.len() > k {
        best.pop();
    }
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best as u32
}

fn verdict(ok: bool) -> ColoredString {
    if ok {
        "ok".green().bold()
    } else {
        "FAILED".red().bold()
    }
}

/// How a token id prints in a table: its own bytes, whitespace spelled out, and long pieces cut
/// so one subword cannot push a row out of alignment.
fn token_text(tokenizer: &Tokenizer, id: u32, max: usize) -> String {
    if id == tokenizer.bos_token() {
        return "<bos>".to_string();
    }
    if id == tokenizer.eos_token() {
        return "<eos>".to_string();
    }
    let mut bytes = Vec::new();
    tokenizer.extend_token_bytes(id, &mut bytes);
    let raw = String::from_utf8_lossy(&bytes);
    let mut escaped = String::with_capacity(raw.len() + 2);
    for ch in raw.chars() {
        match ch {
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            c if c.is_control() => escaped.push('?'),
            c => escaped.push(c),
        }
    }
    if escaped.is_empty() {
        return "<empty>".to_string();
    }
    if escaped.chars().count() > max {
        let cut: String = escaped.chars().take(max).collect();
        return format!("{cut}...");
    }
    escaped
}

fn quoted(tokenizer: &Tokenizer, id: u32, max: usize) -> String {
    format!("\"{}\"", token_text(tokenizer, id, max))
}

/// The attention matrix of the prompt positions, written by hand in the order the header names.
/// This is a second pass over the same arithmetic rather than a cached matrix: keeping
/// `layers x heads x prompt^2` f64 on the host to save one recomputation would cost more memory
/// than the pass costs time at every size this model runs at.
async fn write_matrix(
    engine: &VulkanEngine,
    model: &PolarisTransformer,
    config: &ModelConfig,
    prompt_len: usize,
    path: &Path,
) -> Result<usize> {
    let d = config.hidden_dim;
    let hd = config.head_dim;
    let heads = config.num_heads;
    let seq = config.seq_len;
    let step = 3 * d;
    let scale = 1.0 / (hd as f64).sqrt();
    let window = config.attention_window();
    let mscale = config.attention_mscale;

    let mut scores = vec![0.0f64; prompt_len];
    let mut w = BufWriter::new(std::fs::File::create(path)?);
    writeln!(w, "layer,head,query_pos,key_pos,weight")?;
    let mut rows = 0usize;

    for l in 0..config.num_layers {
        let qkv = engine.read_buffer(&model.layer_acts[l].qkv).await?;
        let lse = engine.read_buffer(&model.layer_acts[l].attn_lse).await?;
        for h in 0..heads {
            let is_local = mscale && h * 2 < heads;
            for i in 0..prompt_len {
                let j0 = if is_local {
                    (i + 1).saturating_sub(window)
                } else {
                    0
                };
                let q_base = i * step + h * hd;
                for j in j0..=i {
                    scores[j] = score(&qkv, q_base, j * step + d + h * hd, hd, scale);
                }
                let lse_i = f64::from(lse[h * seq + i]);
                for j in j0..=i {
                    writeln!(
                        w,
                        "{l},{h},{i},{j},{:.6}",
                        (scores[j] - lse_i).exp()
                    )?;
                    rows += 1;
                }
            }
        }
    }

    w.flush()?;
    Ok(rows)
}
