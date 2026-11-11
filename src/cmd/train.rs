//! `train`: turn a resolved config into one training run.
//!
//! The split matters for the operator: `prepare_training` loads `polaris.toml`, merges it with
//! the flags and handles `--print-config` / `--emit-config` without opening a Vulkan device,
//! so a config can be checked on a machine with no driver. `run_training` then builds the
//! corpus, the tokenizer, the model and the trainer from the values nobody may change again.

use crate::cli::TrainArgs;
use crate::config::{self, FileConfig, ResolvedTrain};
use crate::data::{BpeTokenizer, ByteTokenizer, DataLoader, Tokenizer};
use crate::kernels::KernelRegistry;
use crate::nn::PolarisTransformer;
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

/// Read the config file, apply CLI > file > default, then honour `--print-config` (stop before
/// any GPU work) and `--emit-config` (write the file, keep going). `None` means the run was
/// asked to print and stop.
pub fn prepare_training(args: &TrainArgs) -> Result<Option<ResolvedTrain>> {
    let file = FileConfig::load(args.config.as_deref())?;
    if let Some(path) = file.source.as_deref() {
        // stderr: `--print-config` writes only TOML on stdout, so it can be piped into a file.
        eprintln!("  Run config: {} (explicit flags override it)", path.display());
    }
    let resolved = config::resolve(args, &file)?;

    if args.print_config {
        print!("{}", config::to_toml_string(&resolved)?);
        return Ok(None);
    }

    // Both config flags are inspection commands: they write and exit, so a mistyped run
    // never turns into two minutes of training on a settings dump.
    if let Some(path) = args.emit_config.as_deref() {
        std::fs::write(path, config::to_toml_string(&resolved)?)
            .with_context(|| format!("writing the resolved config to {}", path.display()))?;
        eprintln!(
            "  Resolved config written to {}; feed it back with --config",
            path.display()
        );
        return Ok(None);
    }

    Ok(Some(resolved))
}

pub async fn run_training(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    resolved: ResolvedTrain,
) -> Result<()> {
    let ResolvedTrain {
        model: model_spec,
        optim,
        data,
        run,
        runtime,
    } = resolved;

    // The asset has to be the one the corpus was tokenized with: the 1024 vocabulary under a
    // 2048 corpus leaves half the logits row unreachable, and the reverse makes most target
    // ids out of range (validate_tokens below refuses to start in that case).
    let bpe_path = data.bpe_assets.clone().or_else(|| {
        let mentioned = data
            .train_file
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
            .find_map(|name| resolve_default_asset(name, data.train_file.as_deref()))
    });

    let (tokenizer, mut dataloader, corpus_label) = if let Some(ref bp) = bpe_path {
        println!("  🔤 Activating Polaris Subword BPE Engine from: {}", bp.display());
        let bpe = BpeTokenizer::from_assets_file(bp)
            .with_context(|| format!("loading BPE assets {}", bp.display()))?;
        let (loader, label) = if let Some(ref path) = data.train_file {
            if path.extension().map_or(false, |ext| ext == "bin") {
                println!("  ⚡ Pre-tokenized binary dataset detected: {}", path.display());
                let dl = DataLoader::from_binary_file(path, data.batch_size, model_spec.seq_len)
                    .with_context(|| format!("loading corpus {}", path.display()))?;
                (dl, path.display().to_string())
            } else {
                println!("  Loading text dataset and encoding via BPE: {}", path.display());
                let dl = DataLoader::from_file_bpe(path, &bpe, data.batch_size, model_spec.seq_len)
                    .with_context(|| format!("encoding corpus {}", path.display()))?;
                (dl, path.display().to_string())
            }
        } else if let Some(default_bin) = resolve_default_asset("data_bpe_1024.bin", None) {
            println!("  ⚡ Loading default pre-tokenized binary dataset: {}", default_bin.display());
            let dl = DataLoader::from_binary_file(&default_bin, data.batch_size, model_spec.seq_len)
                .with_context(|| format!("loading corpus {}", default_bin.display()))?;
            (dl, default_bin.display().to_string())
        } else {
            println!("  ⚠️  No dataset given and data_bpe_1024.bin not found in the current directory");
            println!("      Training on the 100k-token synthetic corpus instead of real text.");
            (
                DataLoader::synthetic_corpus(&ByteTokenizer::new(), 100_000, data.batch_size, model_spec.seq_len),
                "<synthetic corpus>".to_string(),
            )
        };
        (Tokenizer::Bpe(bpe), loader, label)
    } else {
        let tokenizer = ByteTokenizer::new();
        let (loader, label) = if let Some(ref path) = data.train_file {
            println!("  Loading dataset from file: {}", path.display());
            let dl = DataLoader::from_file(path, &tokenizer, data.batch_size, model_spec.seq_len)
                .with_context(|| format!("encoding corpus {}", path.display()))?;
            (dl, path.display().to_string())
        } else {
            println!("  ⚠️  No dataset given and no BPE assets found: training on the synthetic corpus");
            (
                DataLoader::synthetic_corpus(&tokenizer, 100_000, data.batch_size, model_spec.seq_len),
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
    rng::seed(data.seed);

    // The spec was validated before the device was opened; this build repeats the check on the
    // real vocabulary, which the placeholder in `ModelSpec::validate` deliberately cannot see.
    let config = model_spec.to_model_config(vocab_size);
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
    if data.eval_batches > 0 {
        let eval_path = data
            .eval_file
            .clone()
            .or_else(|| resolve_default_asset("data_val_2048.bin", data.train_file.as_deref()));
        match eval_path {
            Some(eval_path) if eval_path.exists() => {
                let mut loader = DataLoader::from_binary_file(&eval_path, data.batch_size, model_spec.seq_len)
                    .with_context(|| format!("loading held-out corpus {}", eval_path.display()))?;
                if let Err(problem) = loader.validate_tokens(vocab_size) {
                    anyhow::bail!(
                        "held-out corpus {} does not fit the tokenizer: {problem}",
                        eval_path.display()
                    );
                }
                println!(
                    "  📏 Held-out eval: {} batches from {}",
                    data.eval_batches,
                    eval_path.display()
                );
                for _ in 0..data.eval_batches {
                    eval_data.push(loader.next_batch());
                }
            }
            Some(eval_path) => println!("  ⚠️  Eval file not found: {}", eval_path.display()),
            None => println!("  ⚠️  No --eval-file given and data_val_2048.bin not found"),
        }
    }

    // The GEMM selector reads POLARIS_GEMM lazily on the first dispatch, so the override
    // has to land before the model is built. `auto` is no override at all: the measured
    // per-shape table and POLARIS_GEMM decide.
    crate::runtime::apply_gemm_override(runtime.gemm.and_then(|choice| choice.selector()))?;

    let param_count = config.total_parameters();
    let mut telemetry = TelemetryLogger::new(
        param_count,
        data.batch_size,
        model_spec.seq_len,
        Some(run.metrics_file.clone()),
    );

    telemetry.print_device_banner(&engine.info);

    let mut model = PolarisTransformer::new(engine, kernels, config, data.batch_size)?;
    crate::runtime::check_vram_budget(engine, runtime.max_vram_mb)?;
    model.optim = crate::nn::OptimConfig {
        beta2: optim.beta2,
        eps: optim.adam_eps,
        muon_momentum: optim.muon_momentum,
        ..Default::default()
    };

    let training_args = TrainingArgs {
        max_steps: run.steps,
        batch_size: data.batch_size,
        lr_max: optim.lr,
        lr_min: optim.lr_min,
        warmup_steps: optim.warmup_steps,
        weight_decay: optim.weight_decay,
        max_grad_norm: optim.grad_clip,
        muon_lr: (optim.muon_lr > 0.0).then_some(optim.muon_lr),
        profile_step: run.profile_step,
        log_every: run.log_every,
        progress: run.progress,
        target_loss: run.target_loss,
        preflight: run.preflight == crate::cli::PreflightMode::On,
        on_divergence: run.on_divergence,
        retry: run.retry,
        retry_lr_scale: run.retry_lr_scale,
        grad_norm_limit: run.grad_norm_limit,
        spike_factor: run.spike_factor,
        patience: run.patience,
        save_every: run.save_every,
        checkpoint_dir: run.checkpoint_dir,
        // The trainer accepts a file or a directory and picks the newest step in the latter;
        // it also restores the step counter, so --steps keeps meaning the total budget.
        resume: run.resume,
        critic_file: run.critic_file,
        probe_every: run.probe_every,
        eval_every: data.eval_every,
        eval_data,
        accum: runtime.accum.max(1),
        gpu_duty: runtime.gpu_duty,
        step_delay_ms: runtime.step_delay_ms,
        cooldown_every: runtime.cooldown_every,
        cooldown_ms: runtime.cooldown_ms,
        max_vram_mb: runtime.max_vram_mb,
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
