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
        model: mut model_spec,
        optim,
        data,
        run,
        runtime,
    } = resolved;

    // A task directory owns its corpus end to end: byte tokens, its own sequence length, three
    // disjoint splits. Loading it before the tokenizer decision is what keeps a stray
    // bpe_assets.json in the working directory from hijacking a corpus of byte ids.
    let task_corpus = match data.task.as_deref() {
        Some(path) => Some(crate::cmd::task::load_corpus(
            path,
            data.batch_size,
            data.eval_batches,
        )?),
        None => None,
    };

    // A `.bin` corpus is a u32 stream, and reading it as text does not fail: ids of ASCII text
    // sit around 0x0061_0000, so the bytes decode as valid UTF-8 with three NULs per id and the
    // run trains on four NUL tokens for every real one. The extension picks the reader, before
    // any tokenizer is considered.
    let binary_corpus = data.train_file.as_deref().filter(|path| {
        path.extension()
            .map_or(false, |ext| ext.eq_ignore_ascii_case("bin"))
    });

    // An explicit --bpe-assets is a statement about the corpus and always wins. Auto-discovery
    // is for text: an asset file that happens to sit in the working directory must not be
    // forced onto a .bin written with the byte vocabulary, which leaves the logits rows past
    // 256 unreachable for the whole run.
    let bpe_path = match data.bpe_assets.clone() {
        Some(explicit) => Some(explicit),
        None if binary_corpus.is_some() => None,
        None => {
            // The asset has to be the one the corpus was tokenized with: the 1024 vocabulary
            // under a 2048 corpus leaves half the logits row unreachable, and the reverse
            // makes most target ids out of range (validate_tokens below refuses to start).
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
        }
    };

    // Shadowing: a task corpus is pre-tokenized and its document names the tokenizer, so the
    // discovery above decides nothing for it.
    let bpe_path = if task_corpus.is_some() { None } else { bpe_path };

    // A task document names the tokenizer its corpus was written with, and it wins: a 2048-token
    // BPE corpus read with the 320-token byte table has most of its targets past the logits row,
    // and `load_corpus` already checked every split against this one.
    let (tokenizer, vocabulary_note) = match task_corpus.as_ref() {
        Some(corpus) => (
            corpus.tokenizer.clone(),
            "recorded in the task document".to_string(),
        ),
        None => match bpe_path.as_deref() {
            Some(bp) => {
                let note = if data.bpe_assets.is_some() {
                    format!("explicit --bpe-assets {}", bp.display())
                } else {
                    format!("auto-discovered {} for a text corpus", bp.display())
                };
                let tokenizer = Tokenizer::from_assets_file(bp)
                    .with_context(|| format!("loading tokenizer assets {}", bp.display()))?;
                (tokenizer, note)
            }
            None => {
                let note = if binary_corpus.is_some() {
                    "pre-tokenized .bin without --bpe-assets, so the ids are byte ids".to_string()
                } else {
                    "no --bpe-assets for a text corpus".to_string()
                };
                (Tokenizer::Byte(ByteTokenizer::new()), note)
            }
        },
    };
    let vocab_size = tokenizer.vocab_size();
    println!(
        "  🔤 Tokenizer: {} | vocabulary {} ({})",
        match &tokenizer {
            Tokenizer::Bpe(_) => "BPE",
            Tokenizer::Word(_) => "word",
            Tokenizer::Byte(_) => "byte",
        },
        vocab_size,
        vocabulary_note
    );

    // A task hands over a loader that is already aligned to its own record layout, so it is the
    // first arm of the chain and the file-based discovery below never runs for it.
    type Splits = (
        Vec<(Vec<u32>, Vec<u32>)>,
        Vec<(Vec<u32>, Vec<u32>)>,
        Vec<(Vec<u32>, Vec<u32>)>,
        (usize, usize),
    );
    let mut task_splits: Option<Splits> = None;
    let task_loader = if let Some(mut tc) = task_corpus {
        model_spec.seq_len = tc.seq_len;
        task_splits = Some((
            std::mem::take(&mut tc.eval_data),
            std::mem::take(&mut tc.anti_data),
            std::mem::take(&mut tc.probe_data),
            tc.answer_span,
        ));
        Some((tc.loader, tc.label))
    } else {
        None
    };

    let (mut dataloader, corpus_label) = if let Some((loader, label)) = task_loader {
        (loader, label)
    } else if let Some(path) = binary_corpus {
        println!("  ⚡ Pre-tokenized binary dataset: {}", path.display());
        let dl = DataLoader::from_binary_file(path, data.batch_size, model_spec.seq_len)
            .with_context(|| format!("loading corpus {}", path.display()))?;
        (dl, path.display().to_string())
    } else if let Some(path) = data.train_file.as_deref() {
        println!("  Loading text dataset and encoding it: {}", path.display());
        let dl = match &tokenizer {
            Tokenizer::Bpe(bpe) => {
                DataLoader::from_file_bpe(path, bpe, data.batch_size, model_spec.seq_len)
            }
            Tokenizer::Byte(byte) => {
                DataLoader::from_file(path, byte, data.batch_size, model_spec.seq_len)
            }
            Tokenizer::Word(_) => {
                DataLoader::from_file_tokens(path, &tokenizer, data.batch_size, model_spec.seq_len)
            }
        }
        .with_context(|| format!("encoding corpus {}", path.display()))?;
        (dl, path.display().to_string())
    } else if bpe_path.is_some() {
        if let Some(default_bin) = resolve_default_asset("data_bpe_1024.bin", None) {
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
        }
    } else {
        println!("  ⚠️  No dataset given and no BPE assets found: training on the synthetic corpus");
        (
            DataLoader::synthetic_corpus(&ByteTokenizer::new(), 100_000, data.batch_size, model_spec.seq_len),
            "<synthetic corpus>".to_string(),
        )
    };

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
    if data.eval_batches > 0 && task_splits.is_none() {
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

    // A task carries its own three splits, so the file-based discovery above is a no-op for it.
    let mut eval_anti_data: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    let mut train_probe_data: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    let mut accuracy_span: Option<(usize, usize)> = None;
    if let Some((eval, anti, probe, span)) = task_splits {
        eval_data = eval;
        eval_anti_data = anti;
        train_probe_data = probe;
        accuracy_span = Some(span);
        println!(
            "  🎯 Accuracy: {} held-out and {} anti-shortcut batches, answer span {}..{}, plus a {} batch training probe",
            eval_data.len(),
            eval_anti_data.len(),
            span.0,
            span.1,
            train_probe_data.len()
        );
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

    // Baked after the weights, so the rank picks the subspace and not the initial model: two
    // runs that differ only in this value are paired. The basis comes out of the seeded stream,
    // so `--seed` and the rank together decide it.
    model.configure_subspace(engine, kernels, optim.subspace_rank);
    if let Some(subspace) = &model.subspace {
        let narrowest = model.config.hidden_dim.min(model.config.intermediate_dim);
        let clamp = if subspace.rank < optim.subspace_rank {
            format!(
                " (clamped from {}: the rank stays below half of the narrowest row count, {})",
                optim.subspace_rank, narrowest
            )
        } else {
            String::new()
        };
        println!(
            "  🧭 Subspace: rank {} of {} rows on {} hidden matrices, {:.0} KB of basis and scratch{}",
            subspace.rank,
            narrowest,
            subspace.params.len(),
            subspace.device_bytes() as f64 / 1024.0,
            clamp
        );
    }

    let training_args = TrainingArgs {
        max_steps: run.steps,
        batch_size: data.batch_size,
        lr_max: optim.lr,
        lr_min: optim.lr_min,
        loop_lr_scale: optim.loop_lr_scale,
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
        eval_anti_data,
        train_probe_data,
        accuracy_span,
        accum: runtime.accum.max(1),
        gpu_duty: runtime.gpu_duty,
        step_delay_ms: runtime.step_delay_ms,
        cooldown_every: runtime.cooldown_every,
        cooldown_ms: runtime.cooldown_ms,
        burst_ms: runtime.burst_ms,
        burst_gap_ms: runtime.burst_gap_ms,
        step_timeout_ms: runtime.step_timeout_ms,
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
