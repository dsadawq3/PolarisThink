use crate::cli::TrainArgs;
use crate::data::{BpeTokenizer, ByteTokenizer, DataLoader, Tokenizer};
use crate::kernels::KernelRegistry;
use crate::nn::{ModelConfig, PolarisTransformer};
use crate::rng;
use crate::telemetry::TelemetryLogger;
use crate::trainer::{Trainer, TrainingArgs};
use crate::vulkan::VulkanEngine;
use anyhow::Result;
use std::path::PathBuf;

pub async fn run_training(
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

    let (tokenizer, mut dataloader) = if let Some(ref bp) = bpe_path {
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
        (Tokenizer::Bpe(bpe), dl)
    } else {
        let tokenizer = ByteTokenizer::new();
        let dl = if let Some(ref path) = args.data_file {
            println!("  Loading dataset from file: {}", path.display());
            DataLoader::from_file(path, &tokenizer, args.batch_size, args.seq_len)?
        } else {
            DataLoader::synthetic_corpus(&tokenizer, 100_000, args.batch_size, args.seq_len)
        };
        (Tokenizer::Byte(tokenizer), dl)
    };
    let vocab_size = tokenizer.vocab_size();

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

    // The GEMM selector reads POLARIS_GEMM lazily on the first dispatch, so the override
    // has to land before the model is built.
    crate::runtime::apply_gemm_override(args.gemm.as_deref())?;

    let param_count = config.total_parameters();
    let mut telemetry = TelemetryLogger::new(
        param_count,
        args.batch_size,
        args.seq_len,
        Some(args.metrics_file.clone()),
    );

    telemetry.print_device_banner(&engine.info);

    let mut model = PolarisTransformer::new(engine, kernels, config, args.batch_size)?;
    crate::runtime::check_vram_budget(engine, args.max_vram_mb)?;
    model.optim = crate::nn::OptimConfig {
        beta2: args.beta2,
        eps: args.adam_eps,
        muon_momentum: args.muon_momentum,
        ..Default::default()
    };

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
        accum: args.accum.max(1),
        gpu_duty: args.gpu_duty,
        step_delay_ms: args.step_delay_ms,
        cooldown_every: args.cooldown_every,
        cooldown_ms: args.cooldown_ms,
        max_vram_mb: args.max_vram_mb,
    };

    let mut trainer = Trainer::new(
        engine,
        kernels,
        &mut model,
        &mut dataloader,
        &mut telemetry,
        tokenizer,
        training_args,
    );

    trainer.train_loop().await?;

    Ok(())
}
