use crate::cli::GenerateArgs;
use crate::data::{BpeTokenizer, ByteTokenizer};
use crate::kernels::KernelRegistry;
use crate::nn::{ModelConfig, PolarisTransformer};
use crate::text::{sample_token_bpe, sample_token_semantic, BookLexicon};
use crate::vulkan::VulkanEngine;
use anyhow::Result;
use colored::*;
use std::io::Write;
use wgpu::CommandEncoderDescriptor;

pub async fn run_generation(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    args: GenerateArgs,
) -> Result<()> {
    let bpe_path = args.bpe_assets.clone().or_else(|| {
        let s = args.checkpoint.to_string_lossy();
        if s.contains("2048") {
            let p = std::path::PathBuf::from(r"C:\Users\PC MOD\PolarisThink\bpe_assets_2048.json");
            if p.exists() {
                return Some(p);
            }
        }
        let p2048 = std::path::PathBuf::from(r"C:\Users\PC MOD\PolarisThink\bpe_assets_2048.json");
        if p2048.exists() {
            return Some(p2048);
        }
        let p1024 = std::path::PathBuf::from(r"C:\Users\PC MOD\PolarisThink\bpe_assets_1024.json");
        if p1024.exists() {
            return Some(p1024);
        }
        None
    });

    let seq_len = args.seq_len;
    let batch_size = 1;

    if let Some(ref bp) = bpe_path {
        println!("  🔤 Initializing BPE Tokenizer for Generation from: {}", bp.display());
        let bpe = BpeTokenizer::from_assets_file(bp)?;
        let vocab_size = bpe.vocab_size;

        let mut config = ModelConfig::new(
            vocab_size,
            args.hidden_dim,
            args.intermediate_dim,
            args.num_layers,
            args.num_heads,
            seq_len,
        );
        config.qk_norm = !args.no_qk_norm;

        let mut model = PolarisTransformer::new(engine, kernels, config, batch_size)?;
        model.load_checkpoint(engine, &args.checkpoint)?;

        println!();
        println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
        println!("  ⚡ POLARISTHINK BPE SUBWORD AUTOREGRESSIVE GENERATION ON RX 580 (Vulkan Compute)");
        println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
        print!("  Prompt: \"{}\"\n  Generated: \"{}", args.prompt.yellow(), args.prompt.green().bold());
        std::io::stdout().flush()?;

        let mut prompt_tokens = bpe.encode_prompt(&args.prompt);
        if prompt_tokens.is_empty() {
            prompt_tokens.push(bpe.bos_token);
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
                bpe.bos_token,
                bpe.eos_token,
                step < 25,
                !args.no_ngram_block,
            );

            if next_token == bpe.eos_token {
                break;
            }

            recent_tokens.push(next_token);
            if recent_tokens.len() > 64 {
                recent_tokens.remove(0);
            }

            if (next_token as usize) < bpe.id_to_bytes.len() {
                generated_bytes.extend_from_slice(&bpe.id_to_bytes[next_token as usize]);
            }

            match std::str::from_utf8(&generated_bytes[printed_bytes_len..]) {
                Ok(valid_str) => {
                    print!("{}", valid_str.green().bold());
                    std::io::stdout().flush()?;
                    printed_bytes_len = generated_bytes.len();
                }
                Err(e) => {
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

    let default_book = std::path::PathBuf::from(r"C:\Users\PC MOD\Downloads\King_Stiven_Ono.txt");
    let vocab_path = args.vocab_file.clone().unwrap_or(default_book);

    let lexicon = if vocab_path.exists() {
        println!("  📖 Loading Book Lexicon for grounding from: {}", vocab_path.display());
        Some(BookLexicon::from_file(&vocab_path)?)
    } else {
        None
    };

    let mut config = ModelConfig::new(
        tokenizer.vocab_size,
        args.hidden_dim,
        args.intermediate_dim,
        args.num_layers,
        args.num_heads,
        seq_len,
    );
    config.qk_norm = !args.no_qk_norm;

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
        prompt_tokens.push(1); // BOS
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

        if next_token < 256 {
            let b = next_token as u8;
            generated_bytes.push(b);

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
