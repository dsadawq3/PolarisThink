use crate::cli::TrainArgs;
use crate::data::{BpeTokenizer, ByteTokenizer, DataLoader, Tokenizer};
use crate::kernels::KernelRegistry;
use crate::nn::{ModelConfig, PolarisTransformer};
use crate::rng;
use crate::telemetry::TelemetryLogger;
use crate::trainer::{Trainer, TrainingArgs};
use crate::vulkan::VulkanEngine;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// Candidate locations for a default asset or corpus: the directory of the data file first,
/// then the current directory. Defaults used to be absolute build-machine paths, so on any
/// other machine the BPE assets were "missing" and a 2048-token corpus was trained with the
/// 320-token byte tokenizer.
fn resolve_default_asset(name: &str, data_file: Option<&Path>) -> Option<PathBuf> {
    let mut candidates = Vec::with_capacity(2);
    if let Some(dir) = data_file.and_then(|p| p.parent()).filter(|d| !d.as_os_str().is_empty()) {
        candidates.push(dir.join(name));
    }
    candidates.push(PathBuf::from(name));
    candidates.into_iter().find(|p| p.exists())
}

pub async fn run_training(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    args: TrainArgs,
) -> Result<()> {
    // The asset has to be the one the corpus was tokenized with: the 1024 vocabulary under a
    // 2048 corpus leaves half the logits row unreachable, and the reverse makes most target
    // ids out of range (validate_tokens below refuses to start in that case).
    let bpe_path = args.bpe_assets.clone().or_else(|| {
        let mentioned = args
            .data_file
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let names: [&str; 2] = if mentioned.contains("1024") {
            ["bpe_assets_1024.json", "bpe_assets_2048.json"]
        } else {
            ["bpe_assets_2048.json", "bpe_assets_1024.json"]
        };
        names
            .iter()
            .find_map(|name| resolve_default_asset(name, args.data_file.as_deref()))
    });

    let (tokenizer, mut dataloader, corpus_label) = if let Some(ref bp) = bpe_path {
        println!("  🔤 Activating Polaris Subword BPE Engine from: {}", bp.display());
        let bpe = BpeTokenizer::from_assets_file(bp)
            .with_context(|| format!("loading BPE assets {}", bp.display()))?;
        let (loader, label) = if let Some(ref path) = args.data_file {
            if path.extension().map_or(false, |ext| ext == "bin") {
                println!("  ⚡ Pre-tokenized binary dataset detected: {}", path.display());
                let dl = DataLoader::from_binary_file(path, args.batch_size, args.seq_len)
                    .with_context(|| format!("loading corpus {}", path.display()))?;
                (dl, path.display().to_string())
            } else {
                println!("  Loading text dataset and encoding via BPE: {}", path.display());
                let dl = DataLoader::from_file_bpe(path, &bpe, args.batch_size, args.seq_len)
                    .with_context(|| format!("encoding corpus {}", path.display()))?;
                (dl, path.display().to_string())
            }
        } else if let Some(default_bin) = resolve_default_asset("data_bpe_1024.bin", None) {
            println!("  ⚡ Loading default pre-tokenized binary dataset: {}", default_bin.display());
            let dl = DataLoader::from_binary_file(&default_bin, args.batch_size, args.seq_len)
                .with_context(|| format!("loading corpus {}", default_bin.display()))?;
            (dl, default_bin.display().to_string())
        } else {
            println!("  ⚠️  No dataset given and data_bpe_1024.bin not found in the current directory");
            println!("      Training on the 100k-token synthetic corpus instead of real text.");
            (
                DataLoader::synthetic_corpus(&ByteTokenizer::new(), 100_000, args.batch_size, args.seq_len),
                "<synthetic corpus>".to_string(),
            )
        };
        (Tokenizer::Bpe(bpe), loader, label)
    } else {
        let tokenizer = ByteTokenizer::new();
        let (loader, label) = if let Some(ref path) = args.data_file {
            println!("  Loading dataset from file: {}", path.display());
            let dl = DataLoader::from_file(path, &tokenizer, args.batch_size, args.seq_len)
                .with_context(|| format!("encoding corpus {}", path.display()))?;
            (dl, path.display().to_string())
        } else {
            println!("  ⚠️  No dataset given and no BPE assets found: training on the synthetic corpus");
            (
                DataLoader::synthetic_corpus(&tokenizer, 100_000, args.batch_size, args.seq_len),
                "<synthetic corpus>".to_string(),
            )
        };
        (Tokenizer::Byte(tokenizer), loader, label)
    };
    let vocab_size = tokenizer.vocab_size();

    // One id above the vocabulary is enough to make the cross-entropy kernel read past the
    // logits row on every step that samples that window, so this stops the run up front.
    if let Err(problem) = dataloader.validate_tokens(vocab_size) {
        anyhow::bail!("corpus {corpus_label} does not fit the tokenizer: {problem}");
    }
    println!(
        "  📊 Corpus: {} tokens ({}) | vocabulary: {} tokens",
        dataloader.len(),
        corpus_label,
        vocab_size
    );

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
    config.validate()?;
    println!(
        "  🧮 Model: {} parameters | {} layers x {} heads | context {}",
        config.total_parameters(),
        config.num_layers,
        config.num_heads,
        config.seq_len
    );

    // Held-out batches are drawn once from a separate corpus file, so every run of an
    // ablation evaluates on exactly the same data (paired comparison across runs).
    let mut eval_data: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    if args.eval_batches > 0 {
        let eval_path = args.eval_file.clone().or_else(|| {
            resolve_default_asset("data_val_2048.bin", args.data_file.as_deref())
        });
        match eval_path {
            Some(eval_path) if eval_path.exists() => {
                let mut loader = DataLoader::from_binary_file(&eval_path, args.batch_size, args.seq_len)
                    .with_context(|| format!("loading held-out corpus {}", eval_path.display()))?;
                if let Err(problem) = loader.validate_tokens(vocab_size) {
                    anyhow::bail!(
                        "held-out corpus {} does not fit the tokenizer: {problem}",
                        eval_path.display()
                    );
                }
                println!(
                    "  📏 Held-out eval: {} batches from {}",
                    args.eval_batches,
                    eval_path.display()
                );
                for _ in 0..args.eval_batches {
                    eval_data.push(loader.next_batch());
                }
            }
            Some(eval_path) => println!("  ⚠️  Eval file not found: {}", eval_path.display()),
            None => println!("  ⚠️  No --eval-file given and data_val_2048.bin not found"),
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
