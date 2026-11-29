use crate::cli::GenerateArgs;
use crate::data::{BpeTokenizer, ByteTokenizer, Tokenizer};
use crate::kernels::KernelRegistry;
use crate::nn::{Decoder, ModelConfig, PolarisTransformer};
use crate::rng;
use crate::text::{sample_token_bpe, sample_token_semantic, BookLexicon};
use crate::vulkan::VulkanEngine;
use anyhow::Result;
use colored::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use wgpu::CommandEncoderDescriptor;

/// Candidate locations for a default BPE asset: the checkpoint's own directory first, then
/// the current directory. Hard-coded absolute paths only work on the machine that trained the
/// checkpoint, and on any other box the loader silently falls back to the byte tokenizer.
pub(crate) fn resolve_default_asset(name: &str, near: Option<&Path>) -> Option<PathBuf> {
    let mut candidates = Vec::with_capacity(2);
    if let Some(dir) = near.and_then(|p| p.parent()).filter(|d| !d.as_os_str().is_empty()) {
        candidates.push(dir.join(name));
    }
    candidates.push(PathBuf::from(name));
    candidates.into_iter().find(|p| p.exists())
}

/// Architecture recorded next to a checkpoint by the trainer. Reading it back is what makes
/// `generate` work without repeating five shape flags that must match the weights exactly.
/// `trace` reads the same record, so the two commands always rebuild the same graph.
pub(crate) struct SidecarArch {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub seq_len: usize,
    pub qk_norm: bool,
    pub depth_mix: bool,
    pub tie_embeddings: bool,
    /// Absent in a sidecar written before the flag existed: the standard attention, which is
    /// what those weights were trained on.
    pub attention_mscale: bool,
    /// Looped depth, which is part of the function and not a training setting: a `T = 4`
    /// checkpoint decoded by a graph that applies the block once answers as a different model.
    /// Absent in a sidecar written before the loop existed, and then it is the dense `T = 1`.
    pub loop_count: usize,
    pub loop_gates: bool,
    pub loop_input_inject: bool,
    pub loop_boundary_norm: bool,
}

pub(crate) fn read_sidecar(checkpoint: &Path) -> Option<SidecarArch> {
    let text = std::fs::read_to_string(checkpoint.with_extension("json")).ok()?;
    SidecarArch::parse(&text)
}

impl SidecarArch {
    /// The `model_config` object of a sidecar, or `None` when a required shape key is missing.
    /// Split from the file I/O so the defaults for the graph switches a sidecar may not carry
    /// are testable without a checkpoint on disk.
    fn parse(text: &str) -> Option<Self> {
        let parsed: serde_json::Value = serde_json::from_str(text).ok()?;
        let c = parsed.get("model_config")?;
        let num = |key: &str| c.get(key).and_then(|v| v.as_u64()).map(|v| v as usize);
        let flag = |key: &str| c.get(key).and_then(|v| v.as_bool()).unwrap_or(false);
        Some(SidecarArch {
            vocab_size: num("vocab_size")?,
            hidden_dim: num("hidden_dim")?,
            intermediate_dim: num("intermediate_dim")?,
            num_layers: num("num_layers")?,
            num_heads: num("num_heads")?,
            seq_len: num("seq_len")?,
            qk_norm: c.get("qk_norm").and_then(|v| v.as_bool()).unwrap_or(true),
            depth_mix: flag("train_depth_mix"),
            tie_embeddings: flag("tie_embeddings"),
            attention_mscale: flag("attention_mscale"),
            loop_count: num("loop_count").unwrap_or(1),
            loop_gates: flag("loop_gates"),
            loop_input_inject: flag("loop_input_inject"),
            loop_boundary_norm: flag("loop_boundary_norm"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::SidecarArch;

    /// Generation must rebuild the graph the weights were trained on. The loop is the switch this
    /// is easiest to get silently wrong — a `T = 4` checkpoint decoded by a density-1 graph
    /// produces fluent text from a model nobody trained — so the sidecar reader is held to both
    /// sides of it here, with no checkpoint and no device.
    #[test]
    fn the_sidecar_carries_the_loop_and_defaults_to_dense() {
        let dense = r#"{"model_config":{"vocab_size":256,"hidden_dim":8,"intermediate_dim":8,
                         "num_layers":1,"num_heads":2,"seq_len":64,"qk_norm":true,
                         "train_depth_mix":false}}"#;
        let arch = SidecarArch::parse(dense).expect("a sidecar without loop keys is still readable");
        assert_eq!(arch.loop_count, 1, "a missing loop_count is the dense model it describes");
        assert!(!arch.loop_gates && !arch.loop_input_inject && !arch.loop_boundary_norm);

        let looped = r#"{"model_config":{"vocab_size":256,"hidden_dim":8,"intermediate_dim":8,
                          "num_layers":1,"num_heads":2,"seq_len":64,"qk_norm":true,
                          "loop_count":4,"loop_gates":true,"loop_input_inject":true,
                          "loop_boundary_norm":true,"loop_inject_weight":0.989}}"#;
        let arch = SidecarArch::parse(looped).expect("a looped sidecar parses");
        assert_eq!(arch.loop_count, 4);
        assert!(arch.loop_gates && arch.loop_input_inject && arch.loop_boundary_norm);
    }
}

/// The loop fields of a config built from a sidecar. One function so `generate`, `trace` and
/// `analyse` cannot disagree about what a checkpoint's depth is.
pub(crate) fn apply_loop(config: &mut ModelConfig, arch: &SidecarArch) {
    config.loop_count = arch.loop_count.max(1);
    config.loop_gates = arch.loop_gates;
    config.loop_input_inject = arch.loop_input_inject;
    config.loop_boundary_norm = arch.loop_boundary_norm;
}

/// Where the logits of the next token come from.
///
/// The window is the whole context: `--no-cache` uploads it padded to `seq_len` and runs the
/// batched forward, `--cache` appends only the tokens the decoder has not seen yet. Both paths
/// produce the same logits row for the last token of the window; the cache path just does not
/// recompute the ones before it.
struct Inference<'a> {
    model: &'a mut PolarisTransformer,
    engine: &'a VulkanEngine,
    kernels: &'a KernelRegistry,
    window: Vec<u32>,
    seq_len: usize,
    vocab: usize,
    decoder: Option<Decoder>,
    /// tokens the decoder has already consumed
    fed: usize,
}

impl<'a> Inference<'a> {
    fn new(
        model: &'a mut PolarisTransformer,
        engine: &'a VulkanEngine,
        kernels: &'a KernelRegistry,
        prompt: Vec<u32>,
        seq_len: usize,
        vocab: usize,
        cache: bool,
    ) -> Self {
        // The decoder binds the model's weight buffers, so it has to be built after the
        // checkpoint is loaded and before the first step.
        let decoder = cache.then(|| Decoder::new(engine, kernels, model));
        Self {
            model,
            engine,
            kernels,
            window: prompt,
            seq_len,
            vocab,
            decoder,
            fed: 0,
        }
    }

    /// Logits of the last token of the window: exactly `vocab` floats.
    async fn last_logits(&mut self) -> Result<Vec<f32>> {
        anyhow::ensure!(!self.window.is_empty(), "generation needs at least one context token");

        let (engine, kernels) = (self.engine, self.kernels);
        if let Some(dec) = self.decoder.as_mut() {
            // One token per submit: `step` writes the position and the token id into the queue
            // ahead of the commands that read them.
            for pos in self.fed..self.window.len() {
                let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("Decode Encoder"),
                });
                dec.step(engine, kernels, &mut encoder, self.window[pos], pos);
                engine.queue.submit(std::iter::once(encoder.finish()));
            }
            self.fed = self.window.len();
            return engine.read_buffer(dec.logits()).await;
        }

        let mut padded = vec![0u32; self.seq_len];
        padded[..self.window.len()].copy_from_slice(&self.window);
        engine.write_u32_buffer(&self.model.input_buf, &padded);

        let mut encoder = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Inference Encoder"),
        });
        self.model.forward_only(kernels, &mut encoder);
        engine.queue.submit(std::iter::once(encoder.finish()));

        let logits = engine.read_buffer(&self.model.logits).await?;
        let last = self.window.len() - 1;
        Ok(logits[last * self.vocab..(last + 1) * self.vocab].to_vec())
    }

    /// Append a sampled token. A full window slides one token left, which moves every cached
    /// position out from under the decoder, so the cache is dropped and rebuilt from the window.
    fn push(&mut self, token: u32) {
        if self.window.len() >= self.seq_len {
            self.window.remove(0);
            if let Some(dec) = self.decoder.as_mut() {
                dec.reset();
                self.fed = 0;
            }
        }
        self.window.push(token);
    }
}

pub async fn run_generation(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    args: GenerateArgs,
) -> Result<()> {
    // Sampling reads the crate-wide RNG stream, so reseeding it here is what makes
    // `generate --seed N` reproduce the same text: every draw after this line follows from N.
    if let Some(seed) = args.seed {
        rng::seed(seed);
    }
    // `--no-cache` wins over `--cache`; with neither flag the default is the cache.
    let use_cache = args.cache && !args.no_cache;

    // The tokenizer has to match the one the checkpoint was trained with; the checkpoint name
    // carries the vocabulary size, so follow it when no asset was given explicitly.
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

    let arch = read_sidecar(&args.checkpoint);
    if let Some(ref a) = arch {
        println!(
            "  🧾 Checkpoint sidecar: d={} layers={} heads={} inter={} ctx={} vocab={}",
            a.hidden_dim, a.num_layers, a.num_heads, a.intermediate_dim, a.seq_len, a.vocab_size
        );
    }
    let hidden_dim = args.hidden_dim.or(arch.as_ref().map(|a| a.hidden_dim)).unwrap_or(256);
    let intermediate_dim = args.intermediate_dim.or(arch.as_ref().map(|a| a.intermediate_dim)).unwrap_or(512);
    let num_layers = args.num_layers.or(arch.as_ref().map(|a| a.num_layers)).unwrap_or(4);
    let num_heads = args.num_heads.or(arch.as_ref().map(|a| a.num_heads)).unwrap_or(4);
    let seq_len = args.seq_len.or(arch.as_ref().map(|a| a.seq_len)).unwrap_or(256);
    // A checkpoint trained without QK-Norm needs the matching forward pass, or the attention
    // reads differently shaped Q/K than it was trained with.
    let no_qk_norm = args.no_qk_norm || arch.as_ref().map(|a| !a.qk_norm).unwrap_or(false);
    // Both of these change the graph, not just a hyperparameter: a tied checkpoint decoded with
    // a free head has an untrained projection, and a depth-mixed one decoded without the mix
    // reads the wrong residual stream. The sidecar is the record of what the weights are.
    let tie_embeddings = arch.as_ref().map(|a| a.tie_embeddings).unwrap_or(false);
    let depth_mix = arch.as_ref().map(|a| a.depth_mix).unwrap_or(false);
    // A multi-scale checkpoint decoded with one frequency and one window is a different
    // attention, so this one comes from the sidecar like the other two graph switches.
    let attention_mscale = arch.as_ref().map(|a| a.attention_mscale).unwrap_or(false);
    // The loop is the fourth graph switch and the least forgiving: a `T = 4` checkpoint decoded
    // with one pass is a model nobody trained, and nothing about the text would say so.
    if let Some(arch) = arch.as_ref() {
        if arch.loop_count > 1 {
            println!(
                "  🔁 Looped depth from the checkpoint: T = {} (gates {}, injection {}, boundary norm {})",
                arch.loop_count, arch.loop_gates, arch.loop_input_inject, arch.loop_boundary_norm
            );
        }
    }
    let batch_size = 1;

    if let Some(ref bp) = bpe_path {
        println!("  🔤 Initializing BPE Tokenizer for Generation from: {}", bp.display());
        let tokenizer = Tokenizer::from_assets_file(bp)?;
        let vocab_size = tokenizer.vocab_size();

        let mut config = ModelConfig::new(
            vocab_size,
            hidden_dim,
            intermediate_dim,
            num_layers,
            num_heads,
            seq_len,
        );
        config.qk_norm = !no_qk_norm;
        config.tie_embeddings = tie_embeddings;
        config.train_depth_mix = depth_mix;
        config.attention_mscale = attention_mscale;
        if let Some(arch) = arch.as_ref() {
            apply_loop(&mut config, arch);
        }

        let mut model = PolarisTransformer::new(engine, kernels, config, batch_size)?;
        model.load_checkpoint(engine, kernels, &args.checkpoint)?;

        println!();
        println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
        println!("  ⚡ POLARISTHINK BPE SUBWORD AUTOREGRESSIVE GENERATION ON RX 580 (Vulkan Compute)");
        println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());

        let prompt_tokens = tokenizer.encode_prompt(&args.prompt);
        let mut window: Vec<u32> = prompt_tokens.iter().copied().take(seq_len).collect();
        if window.is_empty() {
            window.push(tokenizer.bos_token());
        }
        println!(
            "  🧠 KV cache: {} ({} positions per layer)",
            if use_cache { "on, one token per step" } else { "off, full context per token" },
            seq_len
        );

        let mut inference = Inference::new(&mut model, engine, kernels, window, seq_len, vocab_size, use_cache);
        let mut recent_tokens: Vec<u32> = prompt_tokens.clone();
        let mut generated_bytes: Vec<u8> = Vec::new();
        let mut printed_bytes_len = 0;

        print!("  Prompt: \"{}\"\n  Generated: \"{}", args.prompt.yellow(), args.prompt.green().bold());
        std::io::stdout().flush()?;

        for step in 0..args.max_tokens {
            let logits = inference.last_logits().await?;

            let next_token = sample_token_bpe(
                &logits,
                &recent_tokens,
                args.temperature,
                args.repetition_penalty,
                args.min_p,
                args.top_k,
                tokenizer.bos_token(),
                tokenizer.eos_token(),
                step < 25,
                !args.no_ngram_block,
            );

            if next_token == tokenizer.eos_token() {
                break;
            }

            recent_tokens.push(next_token);
            if recent_tokens.len() > 64 {
                recent_tokens.remove(0);
            }

            // Same byte path as the byte tokenizer: one token becomes its raw bytes, so a
            // multi-byte character is never split across two prints.
            tokenizer.extend_token_bytes(next_token, &mut generated_bytes);

            match std::str::from_utf8(&generated_bytes[printed_bytes_len..]) {
                Ok(valid_str) => {
                    print!("{}", valid_str.green().bold());
                    std::io::stdout().flush()?;
                    printed_bytes_len = generated_bytes.len();
                }
                Err(e) => {
                    // Only the complete characters before the split are printable.
                    let valid_up_to = printed_bytes_len + e.valid_up_to();
                    if valid_up_to > printed_bytes_len {
                        if let Ok(valid_str) = std::str::from_utf8(&generated_bytes[printed_bytes_len..valid_up_to]) {
                            print!("{}", valid_str.green().bold());
                            std::io::stdout().flush()?;
                            printed_bytes_len = valid_up_to;
                        }
                    }
                }
            }

            inference.push(next_token);
        }

        if printed_bytes_len < generated_bytes.len() {
            let remaining = String::from_utf8_lossy(&generated_bytes[printed_bytes_len..]);
            print!("{}", remaining.green().bold());
            std::io::stdout().flush()?;
        }

        println!("\"\n");
        return Ok(());
    }

    let tokenizer = ByteTokenizer::new();

    // Lexical grounding is opt-in: without --vocab-file the sampler runs unconstrained
    // instead of silently pointing at a book path that only existed on one machine.
    let lexicon = match args.vocab_file.as_ref() {
        Some(path) if path.exists() => {
            println!("  📖 Loading Book Lexicon for grounding from: {}", path.display());
            Some(BookLexicon::from_file(path)?)
        }
        Some(path) => {
            eprintln!("  ⚠️  Lexicon file not found: {} (continuing without grounding)", path.display());
            None
        }
        None => None,
    };

    let mut config = ModelConfig::new(
        tokenizer.vocab_size,
        hidden_dim,
        intermediate_dim,
        num_layers,
        num_heads,
        seq_len,
    );
    // The byte path records the same three graph switches as the BPE one above: a checkpoint's
    // architecture is in its sidecar, not in which tokenizer happened to be found next to it.
    config.qk_norm = !no_qk_norm;
    config.tie_embeddings = tie_embeddings;
    config.train_depth_mix = depth_mix;
    config.attention_mscale = attention_mscale;
    if let Some(arch) = arch.as_ref() {
        apply_loop(&mut config, arch);
    }

    let mut model = PolarisTransformer::new(engine, kernels, config, batch_size)?;
    model.load_checkpoint(engine, kernels, &args.checkpoint)?;

    println!();
    println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
    println!("  ⚡ POLARISTHINK SEMANTIC CONSTRAINED GENERATION ON RX 580 (Vulkan Compute)");
    println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());

    let prompt_tokens = tokenizer.encode_prompt(&args.prompt);
    let mut window: Vec<u32> = prompt_tokens.iter().copied().take(seq_len).collect();
    if window.is_empty() {
        window.push(tokenizer.bos_token);
    }
    println!(
        "  🧠 KV cache: {} ({} positions per layer)",
        if use_cache { "on, one token per step" } else { "off, full context per token" },
        seq_len
    );

    let mut inference = Inference::new(&mut model, engine, kernels, window, seq_len, tokenizer.vocab_size, use_cache);

    let mut generated_bytes: Vec<u8> = Vec::new();
    let mut printed_bytes_len = 0;
    let mut recent_tokens: Vec<u32> = Vec::with_capacity(64);
    let mut recent_words: Vec<String> = Vec::with_capacity(32);
    let mut current_word_bytes: Vec<u8> = Vec::with_capacity(32);

    print!("  Prompt: \"{}\"\n  Generated: \"{}", args.prompt.yellow(), args.prompt.green().bold());
    std::io::stdout().flush()?;

    for _ in 0..args.max_tokens {
        let logits = inference.last_logits().await?;

        // Advanced Semantic & Lexical Grounding Sampler
        let next_token = sample_token_semantic(
            &logits,
            &recent_tokens,
            &recent_words,
            &current_word_bytes,
            lexicon.as_ref(),
            args.temperature,
            args.repetition_penalty,
            args.vocab_penalty,
            args.min_p,
        );

        if next_token == tokenizer.eos_token {
            eprintln!("[EOS TRIGGERED at token pos {}]", inference.window.len());
        }

        recent_tokens.push(next_token);
        if recent_tokens.len() > 48 {
            recent_tokens.remove(0);
        }

        let mut piece: Vec<u8> = Vec::with_capacity(4);
        tokenizer.extend_token_bytes(next_token, &mut piece);
        generated_bytes.extend_from_slice(&piece);

        if let Some(&b) = piece.first() {
            let is_delimiter = b.is_ascii_whitespace()
                || b == b','
                || b == b'.'
                || b == b'!'
                || b == b'?'
                || b == b';'
                || b == b':'
                || b == b'-'
                || b == b'"';

            if is_delimiter {
                if !current_word_bytes.is_empty() {
                    if let Ok(w) = std::str::from_utf8(&current_word_bytes) {
                        let clean: String = w.chars().filter(|ch| ch.is_alphanumeric()).collect();
                        if !clean.is_empty() {
                            recent_words.push(clean.to_lowercase());
                            if recent_words.len() > 30 {
                                recent_words.remove(0);
                            }
                        }
                    }
                    current_word_bytes.clear();
                }
            } else {
                current_word_bytes.push(b);
            }
        }

        if !piece.is_empty() {
            if let Ok(valid_str) = std::str::from_utf8(&generated_bytes[printed_bytes_len..]) {
                print!("{}", valid_str.green().bold());
                std::io::stdout().flush()?;
                printed_bytes_len = generated_bytes.len();
            }
        } else if next_token == tokenizer.eos_token {
            break;
        }

        inference.push(next_token);
    }

    if printed_bytes_len < generated_bytes.len() {
        let remaining = String::from_utf8_lossy(&generated_bytes[printed_bytes_len..]);
        print!("{}", remaining.green().bold());
        std::io::stdout().flush()?;
    }

    println!("\"\n");
    Ok(())
}
