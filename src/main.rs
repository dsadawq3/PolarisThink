#![allow(dead_code)]

mod cli;
mod data;
mod kernels;
mod nn;
mod rng;
mod telemetry;
mod trainer;
mod vulkan;

use anyhow::Result;
use clap::Parser;
use cli::{BenchArgs, Commands, GenerateArgs, PolarisCli, TrainArgs};
use colored::*;
use data::{BpeTokenizer, ByteTokenizer, DataLoader};
use kernels::{GemmVariant, KernelRegistry};
use nn::{GemmUniforms, ModelConfig, PolarisTransformer};
use rand::Rng;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use telemetry::TelemetryLogger;
use trainer::{Trainer, TrainingArgs};
use vulkan::VulkanEngine;
use wgpu::util::DeviceExt;
use wgpu::*;

fn main() -> Result<()> {
    pollster::block_on(async_main())
}

async fn async_main() -> Result<()> {
    let args = PolarisCli::parse();

    let engine = VulkanEngine::new().await?;
    let kernels = KernelRegistry::new(&engine)?;

    match args.command {
        Commands::Info => {
            let dummy_telemetry = TelemetryLogger::new(0, 0, 0, None);
            dummy_telemetry.print_device_banner(&engine.info);
            println!("  Limits & Hardware Allocations:");
            println!("  • Active VRAM Allocated  : {:.2} MB", engine.allocated_vram_mb());
            println!("  • Workgroup Invocations  : 1024 max per block");
            println!("  • Wavefront Lockstep     : 64 threads (AMD GCN4)");
            println!("  • Local Data Share (LDS) : 64 KB per Compute Unit (Total: {} KB)", engine.info.compute_units * 64);
            println!();
        }

        Commands::Bench(bench_args) => {
            run_benchmark(&engine, &kernels, bench_args).await?;
        }

        Commands::Train(train_args) => {
            run_training(&engine, &kernels, train_args).await?;
        }

        Commands::Generate(gen_args) => {
            run_generation(&engine, &kernels, gen_args).await?;
        }
    }

    Ok(())
}

fn parse_gemm_shape(spec: &str) -> Result<(usize, usize, usize)> {
    let parts: Vec<&str> = spec.split(['x', 'X', '*']).collect();
    if parts.len() != 3 {
        return Err(anyhow::anyhow!(
            "bad shape '{}': expected MxKxN, e.g. 4096x256x1536",
            spec
        ));
    }
    let mut dims = [0usize; 3];
    for (slot, text) in dims.iter_mut().zip(parts) {
        *slot = text
            .trim()
            .parse::<usize>()
            .map_err(|_| anyhow::anyhow!("bad shape '{}': '{}' is not a positive integer", spec, text))?;
        if *slot == 0 {
            return Err(anyhow::anyhow!("bad shape '{}': dimensions must be greater than zero", spec));
        }
    }
    Ok((dims[0], dims[1], dims[2]))
}

/// Times one GEMM shape and returns the average wall-clock time of a single dispatch.
fn bench_gemm_shape(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    variant: GemmVariant,
    (m, k, n): (usize, usize, usize),
    warmup_iters: usize,
    bench_iters: usize,
) -> Result<f64> {
    let a_data = vec![1.0f32; m * k];
    let b_data = vec![1.0f32; k * n];
    let a = engine.create_buffer_init("bench_a", &a_data);
    let b = engine.create_buffer_init("bench_b", &b_data);
    let c = engine.create_buffer("bench_c", m * n);

    let u = GemmUniforms {
        m: m as u32,
        k: k as u32,
        n: n as u32,
        _pad: 0,
    };
    let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("Bench GEMM Uniforms"),
        contents: bytemuck::bytes_of(&u),
        usage: BufferUsages::UNIFORM,
    });
    let pipeline = kernels.gemm_forward_pipeline_for(variant);
    let bench_bg = engine.device.create_bind_group(&BindGroupDescriptor {
        label: Some("Bench GEMM BindGroup"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            BindGroupEntry { binding: 1, resource: a.buffer.as_entire_binding() },
            BindGroupEntry { binding: 2, resource: b.buffer.as_entire_binding() },
            BindGroupEntry { binding: 3, resource: c.buffer.as_entire_binding() },
        ],
    });

    let workgroups = KernelRegistry::gemm_forward_grid(variant, m, n);

    for _ in 0..warmup_iters {
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Bench Warmup Encoder"),
        });
        kernels.dispatch_prebaked(&mut encoder, "Bench GEMM", pipeline, &bench_bg, workgroups);
        engine.queue.submit(std::iter::once(encoder.finish()));
        engine.device.poll(Maintain::Wait);
    }

    let mut best = f64::MAX;
    let mut total = 0.0;

    // Time in batches: sync overhead per dispatch would otherwise dominate short shapes.
    const BATCH: usize = 10;
    let rounds = bench_iters.div_ceil(BATCH);
    for _ in 0..rounds {
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Bench Timed Encoder"),
        });
        for _ in 0..BATCH {
            kernels.dispatch_prebaked(&mut encoder, "Bench GEMM", pipeline, &bench_bg, workgroups);
        }
        let start = Instant::now();
        engine.queue.submit(std::iter::once(encoder.finish()));
        engine.device.poll(Maintain::Wait);
        let secs = start.elapsed().as_secs_f64() / BATCH as f64;
        total += secs * BATCH as f64;
        best = best.min(secs);
    }

    Ok(total / (rounds * BATCH) as f64)
}

async fn run_benchmark(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    args: BenchArgs,
) -> Result<()> {
    let dummy_telemetry = TelemetryLogger::new(0, 0, 0, None);
    dummy_telemetry.print_device_banner(&engine.info);

    let variant = GemmVariant::parse(&args.variant).ok_or_else(|| {
        anyhow::anyhow!(
            "unknown GEMM variant '{}': expected v1 or v3",
            args.variant
        )
    })?;

    let shapes: Vec<(usize, usize, usize)> = if args.shapes.is_empty() {
        let n = args.matrix_dim;
        vec![(n, n, n)]
    } else {
        args.shapes
            .iter()
            .map(|s| parse_gemm_shape(s))
            .collect::<Result<Vec<_>>>()?
    };

    println!(
        "{} Running Polaris GCN 4.0 Tiled GEMM Benchmark (kernel {}, {} warmup / {} timed iters)...",
        "⚡".yellow(),
        variant.label(),
        args.warmup_iters,
        args.bench_iters
    );

    let peak = engine.info.peak_fp32_tflops as f64;
    println!();
    println!(
        "  {:<22} {:>12} {:>12} {:>10} {:>14}",
        "Shape (M×K×N)", "Time", "GFLOPS", "% Peak", "Min GB/s"
    );
    println!("  {}", "─".repeat(74).dimmed());

    for shape @ (m, k, n) in shapes {
        let secs = bench_gemm_shape(
            engine,
            kernels,
            variant,
            shape,
            args.warmup_iters,
            args.bench_iters,
        )?;
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let tflops = (flops / secs) / 1e12;
        let gflops = tflops * 1000.0;
        let min_bytes = ((m * k) + (k * n) + (m * n)) as f64 * 4.0;
        let gb_sec = (min_bytes / secs) / 1e9;
        let eff = (tflops / peak) * 100.0;

        println!(
            "  {:<22} {:>9.3} ms {:>12} {:>9.2}% {:>14.2}",
            format!("{}×{}×{}", m, k, n),
            secs * 1000.0,
            if gflops >= 1000.0 {
                format!("{:.1} GF/s", gflops)
            } else {
                format!("{:.0} GF/s", gflops)
            },
            eff,
            gb_sec
        );
    }

    println!("  {}", "─".repeat(74).dimmed());
    println!("  % Peak is measured against {:.2} TFLOPS (RX 580 FP32).", peak);
    println!();
    println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
    println!();

    Ok(())
}

async fn run_training(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    args: TrainArgs,
) -> Result<()> {
    let bpe_path = args.bpe_assets.clone().or_else(|| {
        if let Some(ref path) = args.data_file {
            let s = path.to_string_lossy();
            if s.contains("2048") {
                let p = std::path::PathBuf::from(r"C:\Users\PC MOD\PolarisThink\bpe_assets_2048.json");
                if p.exists() {
                    return Some(p);
                }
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

    let (vocab_size, mut dataloader) = if let Some(ref bp) = bpe_path {
        println!("  🔤 Activating Polaris Subword BPE Engine from: {}", bp.display());
        let bpe = BpeTokenizer::from_assets_file(bp)?;
        let dl = if let Some(ref path) = args.data_file {
            if path.extension().map_or(false, |ext| ext == "bin") {
                println!("  ⚡ Pre-tokenized binary dataset detected: {}", path.display());
                DataLoader::from_binary_file(path, args.batch_size, args.seq_len)?
            } else {
                println!("  Loading text dataset and encoding via BPE: {}", path.display());
                DataLoader::from_file_bpe(path, &bpe, args.batch_size, args.seq_len)?
            }
        } else {
            let default_bin = std::path::PathBuf::from(r"C:\Users\PC MOD\PolarisThink\data_bpe_1024.bin");
            if default_bin.exists() {
                println!("  ⚡ Loading default pre-tokenized binary dataset: {}", default_bin.display());
                DataLoader::from_binary_file(&default_bin, args.batch_size, args.seq_len)?
            } else {
                let dummy_byte = ByteTokenizer::new();
                DataLoader::synthetic_corpus(&dummy_byte, 100_000, args.batch_size, args.seq_len)
            }
        };
        (bpe.vocab_size, dl)
    } else {
        let tokenizer = ByteTokenizer::new();
        let dl = if let Some(ref path) = args.data_file {
            println!("  Loading dataset from file: {}", path.display());
            DataLoader::from_file(path, &tokenizer, args.batch_size, args.seq_len)?
        } else {
            DataLoader::synthetic_corpus(&tokenizer, 100_000, args.batch_size, args.seq_len)
        };
        (tokenizer.vocab_size, dl)
    };

    // Seed the shared stream before any weights or batches are drawn, so two runs with the
    // same --seed are paired (identical init, identical batch order).
    rng::seed(args.seed);

    let mut config = ModelConfig::new(
        vocab_size,
        args.hidden_dim,
        args.intermediate_dim,
        args.num_layers,
        args.num_heads,
        args.seq_len,
    );
    config.qk_norm = !args.no_qk_norm;
    config.train_depth_mix = args.depth_mix;

    // Held-out batches are drawn once from a separate corpus file, so every run of an
    // ablation evaluates on exactly the same data (paired comparison across runs).
    let mut eval_data: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    if args.eval_batches > 0 {
        let eval_path = args
            .eval_file
            .clone()
            .unwrap_or_else(|| PathBuf::from(r"C:\Users\PC MOD\PolarisThink\data_val_2048.bin"));
        if eval_path.exists() {
            let mut loader = DataLoader::from_binary_file(&eval_path, args.batch_size, args.seq_len)?;
            println!(
                "  📏 Held-out eval: {} batches from {}",
                args.eval_batches,
                eval_path.display()
            );
            for _ in 0..args.eval_batches {
                eval_data.push(loader.next_batch());
            }
        } else {
            println!("  ⚠️  Eval file not found: {}", eval_path.display());
        }
    }

    let param_count = config.total_parameters();
    let mut telemetry = TelemetryLogger::new(
        param_count,
        args.batch_size,
        args.seq_len,
        Some(args.metrics_file.clone()),
    );

    telemetry.print_device_banner(&engine.info);

    let mut model = PolarisTransformer::new(engine, kernels, config, args.batch_size)?;

    let training_args = TrainingArgs {
        max_steps: args.steps,
        batch_size: args.batch_size,
        lr_max: args.lr,
        lr_min: args.lr_min,
        warmup_steps: args.warmup_steps,
        weight_decay: args.weight_decay,
        max_grad_norm: args.grad_clip,
        muon_lr: (args.muon_lr > 0.0).then_some(args.muon_lr),
        profile_step: args.profile_step,
        log_every: args.log_every,
        save_every: args.save_every,
        checkpoint_dir: args.checkpoint_dir,
        critic_file: args.critic_file,
        probe_every: args.probe_every,
        eval_every: args.eval_every,
        eval_data,
    };

    let mut trainer = Trainer::new(
        engine,
        kernels,
        &mut model,
        &mut dataloader,
        &mut telemetry,
        training_args,
    );

    trainer.train_loop().await?;

    Ok(())
}

use std::collections::HashSet;

pub struct BookLexicon {
    pub valid_prefixes: HashSet<String>,
    pub valid_words: HashSet<String>,
}

impl BookLexicon {
    pub fn from_file<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let mut valid_prefixes = HashSet::with_capacity(160_000);
        let mut valid_words = HashSet::with_capacity(60_000);

        for word in content.split(|c: char| !c.is_alphanumeric()) {
            if word.is_empty() {
                continue;
            }
            let lower = word.to_lowercase();
            valid_words.insert(lower.clone());

            let mut prefix = String::with_capacity(lower.len());
            for ch in lower.chars() {
                prefix.push(ch);
                valid_prefixes.insert(prefix.clone());
            }
        }

        Ok(Self {
            valid_prefixes,
            valid_words,
        })
    }

    pub fn is_valid_prefix(&self, s: &str) -> bool {
        self.valid_prefixes.contains(&s.to_lowercase())
    }

    pub fn is_valid_word(&self, s: &str) -> bool {
        self.valid_words.contains(&s.to_lowercase())
    }

    pub fn has_valid_extension_d0(&self, prefix: &str) -> bool {
        const D0_CHARS: [char; 17] = ['а', 'б', 'в', 'г', 'д', 'е', 'ж', 'з', 'и', 'й', 'к', 'л', 'м', 'н', 'о', 'п', 'ё'];
        let mut test = String::with_capacity(prefix.len() + 4);
        for &ch in &D0_CHARS {
            test.clear();
            test.push_str(prefix);
            test.push(ch);
            if self.valid_prefixes.contains(&test) {
                return true;
            }
        }
        false
    }

    pub fn has_valid_extension_d1(&self, prefix: &str) -> bool {
        const D1_CHARS: [char; 16] = ['р', 'с', 'т', 'у', 'ф', 'х', 'ц', 'ч', 'ш', 'щ', 'ъ', 'ы', 'ь', 'э', 'ю', 'я'];
        let mut test = String::with_capacity(prefix.len() + 4);
        for &ch in &D1_CHARS {
            test.clear();
            test.push_str(prefix);
            test.push(ch);
            if self.valid_prefixes.contains(&test) {
                return true;
            }
        }
        false
    }
}

async fn run_generation(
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

fn sample_token_bpe(
    raw_logits: &[f32],
    recent_tokens: &[u32],
    temperature: f32,
    repetition_penalty: f32,
    min_p: f32,
    top_k: usize,
    bos_token: u32,
    eos_token: u32,
    suppress_eos: bool,
    ngram_block: bool,
) -> u32 {
    let mut logits = raw_logits.to_vec();

    // Never generate BOS again in the middle of text
    if (bos_token as usize) < logits.len() {
        logits[bos_token as usize] = -100.0;
    }

    if suppress_eos && (eos_token as usize) < logits.len() {
        logits[eos_token as usize] -= 10.0;
    }

    // 1. 3-gram repetition blocking (Prevents loop traps like "на колени ... на колени")
    if ngram_block && recent_tokens.len() >= 3 {
        let l = recent_tokens.len();
        let target_pair = (recent_tokens[l - 2], recent_tokens[l - 1]);
        for i in 0..l - 2 {
            if (recent_tokens[i], recent_tokens[i + 1]) == target_pair {
                let banned_next = recent_tokens[i + 2] as usize;
                if banned_next < logits.len() {
                    logits[banned_next] -= 15.0;
                }
            }
        }
    }

    // 2. Frequency & Repetition penalty
    if repetition_penalty > 1.0 {
        let mut counts = std::collections::HashMap::new();
        for &t in recent_tokens {
            *counts.entry(t).or_insert(0usize) += 1;
        }
        for (&t, &count) in counts.iter() {
            let idx = t as usize;
            if idx < logits.len() {
                let factor = repetition_penalty + 0.15 * (count - 1) as f32;
                if logits[idx] > 0.0 {
                    logits[idx] /= factor;
                } else {
                    logits[idx] *= factor;
                }
            }
        }
    }

    // 3. Top-K filtering (keep top K candidates, zero out the rest)
    if top_k > 0 && logits.len() > top_k {
        let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        indexed.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let kth_val = indexed[top_k - 1].1;
        for logit in logits.iter_mut() {
            if *logit < kth_val {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    // 4. Softmax with temperature
    let temp = temperature.max(0.01);
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&l| ((l - max_logit) / temp).exp()).collect();
    let sum_exp: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum_exp).collect();

    // 5. Dynamic Min-P filtering
    let p_max = probs.iter().cloned().fold(0.0f32, f32::max);
    let threshold = p_max * min_p;
    let filtered_probs: Vec<f32> = probs
        .iter()
        .map(|&p| if p < threshold { 0.0 } else { p })
        .collect();
    let sum_filtered: f32 = filtered_probs.iter().sum();

    if sum_filtered <= 0.0 {
        let mut best_idx = 0;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if l > best_val {
                best_val = l;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    let mut rng = rand::thread_rng();
    let r: f32 = rng.gen_range(0.0..sum_filtered);
    let mut acc = 0.0;
    for (i, &p) in filtered_probs.iter().enumerate() {
        acc += p;
        if acc >= r {
            return i as u32;
        }
    }

    (logits.len() - 1) as u32
}

fn sample_token_semantic(
    raw_logits: &[f32],
    recent_tokens: &[u32],
    recent_words: &[String],
    current_word_bytes: &[u8],
    lexicon: Option<&BookLexicon>,
    temperature: f32,
    repetition_penalty: f32,
    vocab_penalty: f32,
    min_p: f32,
) -> u32 {
    let mut logits = raw_logits.to_vec();

    // 0. Strict UTF-8 State Machine Masking (100% Guaranteed Valid Cyrillic Encoding)
    if let Some(&lead) = current_word_bytes.last() {
        if lead == 0xD0 {
            for c in 0..256 {
                let valid = (0x90..=0xBF).contains(&c) || c == 0x81;
                if !valid {
                    logits[c] = -100.0;
                }
            }
            if logits.len() > 256 {
                logits[256] = -100.0;
            }
        } else if lead == 0xD1 {
            for c in 0..256 {
                let valid = (0x80..=0x8F).contains(&c) || c == 0x91;
                if !valid {
                    logits[c] = -100.0;
                }
            }
            if logits.len() > 256 {
                logits[256] = -100.0;
            }
        } else {
            for c in 0x80..=0xBF {
                logits[c] = -100.0;
            }
        }
    } else {
        for c in 0x80..=0xBF {
            logits[c] = -100.0;
        }
    }

    // Suppress premature EOS token (256) so the model generates a complete passage
    if logits.len() > 256 {
        logits[256] -= 8.0;
    }

    // Do not allow stopping in the middle of an incomplete word
    if !current_word_bytes.is_empty() && logits.len() > 256 {
        logits[256] = -100.0;
    }

    // 1. Demote ASCII digits (page numbers / footnotes in e-book) & brackets & Latin letters
    for d in b'0'..=b'9' {
        logits[d as usize] -= 4.5;
    }
    logits[b'[' as usize] -= 4.0;
    logits[b']' as usize] -= 4.0;
    logits[b'{' as usize] -= 4.0;
    logits[b'}' as usize] -= 4.0;

    // Demote raw control chars except newline (0x0A)
    for c in 0..0x20 {
        if c != 0x0A {
            logits[c] -= 8.0;
        }
    }

    // Demote random English ASCII letters in Russian text
    for b in b'a'..=b'z' {
        logits[b as usize] -= 4.5;
    }
    for b in b'A'..=b'Z' {
        logits[b as usize] -= 4.5;
    }

    // 2. Anti-Stuttering on raw bytes (Prevent single byte repetitions like "ооо" or "ннн")
    if recent_tokens.len() >= 2 {
        let last1 = recent_tokens[recent_tokens.len() - 1];
        let last2 = recent_tokens[recent_tokens.len() - 2];
        if last1 == last2 && last1 != 0x20 && (last1 as usize) < logits.len() {
            logits[last1 as usize] -= 5.5;
        }
    }
    // Prevent 2-byte ping-pong oscillation (e.g. A-B-A-B)
    if recent_tokens.len() >= 3 {
        let l = recent_tokens.len();
        if recent_tokens[l - 1] == recent_tokens[l - 3] {
            let next_expected_oscillation = recent_tokens[l - 2];
            if (next_expected_oscillation as usize) < logits.len() {
                logits[next_expected_oscillation as usize] -= 4.5;
            }
        }
    }

    // 3. Intelligent Byte Repetition penalty (PROTECT Cyrillic UTF-8 lead bytes and spaces)
    if repetition_penalty > 1.0 {
        let mut counts = [0u32; 320];
        for &t in recent_tokens {
            if t == 0x20 || t == 0xD0 || t == 0xD1 || t == 0x0A {
                continue;
            }
            if (t as usize) < counts.len() {
                counts[t as usize] += 1;
            }
        }

        for (idx, &count) in counts.iter().enumerate() {
            if count > 0 && idx < logits.len() {
                let factor = repetition_penalty + 0.15 * (count - 1) as f32;
                if logits[idx] > 0.0 {
                    logits[idx] /= factor;
                } else {
                    logits[idx] *= factor;
                }
            }
        }
    }

    // 4. Anti-Stuttering on "по-" prefix:
    if current_word_bytes.is_empty() {
        let po_word_count = recent_words.iter().rev().take(4).filter(|w| w.starts_with("по")).count();
        if po_word_count >= 2 {
            if let Some(&last) = recent_tokens.last() {
                if last == 0xD0 {
                    logits[0xBF] -= 4.0;
                }
            }
        }
    }

    // 5. HARDCORE LEXICAL GROUNDING (Trie / Dictionary prefix & word constraints)
    if let Some(lex) = lexicon {
        let penalty_strength = vocab_penalty.max(3.0);

        for c in 0..256 {
            let b = c as u8;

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
                // If candidate is a delimiter, we would END the current word!
                if !current_word_bytes.is_empty() {
                    if let Ok(w) = std::str::from_utf8(current_word_bytes) {
                        let clean: String = w.chars().filter(|ch| ch.is_alphanumeric()).collect();
                        if clean.chars().count() >= 2 {
                            let lower = clean.to_lowercase();
                            if !lex.is_valid_word(&lower) {
                                // CRITICAL: Ending an invalid word creates a hallucinated word!
                                // Heavily penalize the delimiter so the model MUST keep spelling a valid word!
                                logits[c] -= penalty_strength * 3.5;
                            } else {
                                // The word is valid! Check word-level repetition:
                                let rep_count = recent_words.iter().rev().take(15).filter(|&rw| rw == &lower).count();
                                if rep_count > 0 {
                                    logits[c] -= (rep_count as f32) * 3.5;
                                }
                            }
                        }
                    }
                }
            } else {
                // Candidate is a word continuation byte
                // If current_word_bytes ends with a Cyrillic lead byte (0xD0 or 0xD1),
                // then candidate 'b' completes a 2-byte Cyrillic character:
                if let Some(&lead) = current_word_bytes.last() {
                    if lead == 0xD0 || lead == 0xD1 {
                        let mut test_bytes = current_word_bytes.to_vec();
                        test_bytes.push(b);
                        if let Ok(test_str) = std::str::from_utf8(&test_bytes) {
                            let clean: String = test_str.chars().filter(|ch| ch.is_alphanumeric()).collect();
                            if !clean.is_empty() {
                                let prefix = clean.to_lowercase();
                                if !lex.is_valid_prefix(&prefix) {
                                    // This Cyrillic character creates a non-existent prefix in Russian!
                                    logits[c] -= penalty_strength * 3.0;
                                }
                            }
                        }
                    } else {
                        // At character boundary inside a word: check if 0xD0 or 0xD1 lead byte can extend
                        if c == 0xD0 {
                            if let Ok(prefix) = std::str::from_utf8(current_word_bytes) {
                                let clean: String = prefix.chars().filter(|ch| ch.is_alphanumeric()).collect();
                                if !clean.is_empty() && !lex.has_valid_extension_d0(&clean.to_lowercase()) {
                                    logits[c] -= penalty_strength * 3.5;
                                }
                            }
                        } else if c == 0xD1 {
                            if let Ok(prefix) = std::str::from_utf8(current_word_bytes) {
                                let clean: String = prefix.chars().filter(|ch| ch.is_alphanumeric()).collect();
                                if !clean.is_empty() && !lex.has_valid_extension_d1(&clean.to_lowercase()) {
                                    logits[c] -= penalty_strength * 3.5;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 6. Softmax with Temperature
    let temp = temperature.max(0.01);
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&l| ((l - max_logit) / temp).exp()).collect();
    let sum_exp: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum_exp).collect();

    // 7. Dynamic Min-P & Entropy Filtering
    let p_max = probs.iter().cloned().fold(0.0f32, f32::max);
    let entropy: f32 = probs
        .iter()
        .filter(|&&p| p > 1e-6)
        .map(|&p| -p * p.ln())
        .sum();

    let effective_min_p = if entropy < 1.4 {
        min_p * 1.5
    } else {
        min_p
    };

    let threshold = p_max * effective_min_p;
    let filtered_probs: Vec<f32> = probs
        .iter()
        .map(|&p| if p < threshold { 0.0 } else { p })
        .collect();
    let sum_filtered: f32 = filtered_probs.iter().sum();

    if sum_filtered <= 0.0 {
        let mut best_idx = 0;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if l > best_val {
                best_val = l;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    // Sample from filtered distribution
    let mut rng = rand::thread_rng();
    let r: f32 = rng.gen_range(0.0..sum_filtered);
    let mut acc = 0.0;
    for (i, &p) in filtered_probs.iter().enumerate() {
        acc += p;
        if acc >= r {
            return i as u32;
        }
    }

    (logits.len() - 1) as u32
}

