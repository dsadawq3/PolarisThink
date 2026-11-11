use crate::cli::GenerateArgs;
use crate::data::{BpeTokenizer, ByteTokenizer, Tokenizer};
use crate::kernels::KernelRegistry;
use crate::nn::{ModelConfig, PolarisTransformer};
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
fn resolve_default_asset(name: &str, near: Option<&Path>) -> Option<PathBuf> {
    let mut candidates = Vec::with_capacity(2);
    if let Some(dir) = near.and_then(|p| p.parent()).filter(|d| !d.as_os_str().is_empty()) {
        candidates.push(dir.join(name));
    }
    candidates.push(PathBuf::from(name));
    candidates.into_iter().find(|p| p.exists())
}

/// Architecture recorded next to a checkpoint by the trainer. Reading it back is what makes
/// `generate` work without repeating five shape flags that must match the weights exactly.
struct SidecarArch {
    vocab_size: usize,
    hidden_dim: usize,
    intermediate_dim: usize,
    num_layers: usize,
    num_heads: usize,
    seq_len: usize,
    qk_norm: bool,
}

fn read_sidecar(checkpoint: &Path) -> Option<SidecarArch> {
    let text = std::fs::read_to_string(checkpoint.with_extension("json")).ok()?;
    let parsed: serde_json::Value = serde_json::from_str(&text).ok()?;
    let c = parsed.get("model_config")?;
    let num = |key: &str| c.get(key).and_then(|v| v.as_u64()).map(|v| v as usize);
    Some(SidecarArch {
        vocab_size: num("vocab_size")?,
        hidden_dim: num("hidden_dim")?,
        intermediate_dim: num("intermediate_dim")?,
        num_layers: num("num_layers")?,
        num_heads: num("num_heads")?,
        seq_len: num("seq_len")?,
        qk_norm: c.get("qk_norm").and_then(|v| v.as_bool()).unwrap_or(true),
    })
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
    let batch_size = 1;

    if let Some(ref bp) = bpe_path {
        println!("  🔤 Initializing BPE Tokenizer for Generation from: {}", bp.display());
        let tokenizer = Tokenizer::Bpe(BpeTokenizer::from_assets_file(bp)?);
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

        let mut model = PolarisTransformer::new(engine, kernels, config, batch_size)?;
        model.load_checkpoint(engine, &args.checkpoint)?;

        println!();
        println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
        println!("  ⚡ POLARISTHINK BPE SUBWORD AUTOREGRESSIVE GENERATION ON RX 580 (Vulkan Compute)");
        println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
        print!("  Prompt: \"{}\"\n  Generated: \"{}", args.prompt.yellow(), args.prompt.green().bold());
        std::io::stdout().flush()?;

        let mut prompt_tokens = tokenizer.encode_prompt(&args.prompt);
        if prompt_tokens.is_empty() {
            prompt_tokens.push(tokenizer.bos_token());
        }

        let mut current_tokens = vec![0u32; seq_len];
        for (i, &t) in prompt_tokens.iter().enumerate().take(seq_len) {
            current_tokens[i] = t;
        }
        let mut current_len = prompt_tokens.len().min(seq_len);
        let mut recent_tokens: Vec<u32> = prompt_tokens.clone();
        let mut generated_bytes: Vec<u8> = Vec::new();
        let mut printed_bytes_len = 0;

        for step in 0..args.max_tokens {
            engine.write_u32_buffer(&model.input_buf, &current_tokens);

            let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Inference Encoder"),
            });
            model.forward_only(kernels, &mut encoder);
            engine.queue.submit(std::iter::once(encoder.finish()));

            let logits_vec = engine.read_buffer(&model.logits).await?;
            let last_pos = current_len - 1;
            let last_logits = &logits_vec[last_pos * vocab_size..(last_pos + 1) * vocab_size];

            let next_token = sample_token_bpe(
                last_logits,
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

            if current_len < seq_len {
                current_tokens[current_len] = next_token;
                current_len += 1;
            } else {
                current_tokens.copy_within(1..seq_len, 0);
                current_tokens[seq_len - 1] = next_token;
            }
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
    config.qk_norm = !no_qk_norm;

    let mut model = PolarisTransformer::new(engine, kernels, config, batch_size)?;
    model.load_checkpoint(engine, &args.checkpoint)?;

    println!();
    println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
    println!("  ⚡ POLARISTHINK SEMANTIC CONSTRAINED GENERATION ON RX 580 (Vulkan Compute)");
    println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
    print!("  Prompt: \"{}\"\n  Generated: \"{}", args.prompt.yellow(), args.prompt.green().bold());
    std::io::stdout().flush()?;

    let mut prompt_tokens = tokenizer.encode_prompt(&args.prompt);
    if prompt_tokens.is_empty() {
        prompt_tokens.push(tokenizer.bos_token);
    }

    let mut current_tokens = vec![0u32; seq_len];
    for (i, &t) in prompt_tokens.iter().enumerate().take(seq_len) {
        current_tokens[i] = t;
    }
    let mut current_len = prompt_tokens.len().min(seq_len);

    let mut generated_bytes: Vec<u8> = Vec::new();
    let mut printed_bytes_len = 0;
    let mut recent_tokens: Vec<u32> = Vec::with_capacity(64);
    let mut recent_words: Vec<String> = Vec::with_capacity(32);
    let mut current_word_bytes: Vec<u8> = Vec::with_capacity(32);

    for _ in 0..args.max_tokens {
        engine.write_u32_buffer(&model.input_buf, &current_tokens);

        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Inference Encoder"),
        });
        model.forward_only(kernels, &mut encoder);
        engine.queue.submit(std::iter::once(encoder.finish()));

        let logits_vec = engine.read_buffer(&model.logits).await?;
        let last_pos = current_len - 1;
        let vocab = tokenizer.vocab_size;
        let last_logits = &logits_vec[last_pos * vocab..(last_pos + 1) * vocab];

        // Advanced Semantic & Lexical Grounding Sampler
        let next_token = sample_token_semantic(
            last_logits,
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
            eprintln!("[EOS TRIGGERED at token pos {}]", current_len);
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

        if current_len < seq_len {
            current_tokens[current_len] = next_token;
            current_len += 1;
        } else {
            // Shift context left
            current_tokens.copy_within(1..seq_len, 0);
            current_tokens[seq_len - 1] = next_token;
        }
    }

    if printed_bytes_len < generated_bytes.len() {
        let remaining = String::from_utf8_lossy(&generated_bytes[printed_bytes_len..]);
        print!("{}", remaining.green().bold());
        std::io::stdout().flush()?;
    }

    println!("\"\n");
    Ok(())
}
