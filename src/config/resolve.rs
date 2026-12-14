//! One run's settings, decided once: CLI flag > `polaris.toml` > built-in default.
//!
//! Every default below is the `default_value_t` the flag carried while it was a plain clap
//! field, so a command line or an `experiments/*.sh` that predates the config file builds
//! exactly the same run.

use super::file::FileConfig;
use super::{DataSpec, ModelSpec, OptimSpec, RunSpec, RuntimeSpec};
use crate::cli::TrainArgs;
use anyhow::Result;

/// Everything `cmd::train` reads. Nothing downstream looks at `TrainArgs` again.
pub struct ResolvedTrain {
    pub model: ModelSpec,
    pub optim: OptimSpec,
    pub data: DataSpec,
    pub run: RunSpec,
    pub runtime: RuntimeSpec,
}

/// A knob with a value in every layer: the command line wins, then the file, then the default.
fn pick<T>(cli: Option<T>, file: Option<T>, default: T) -> T {
    cli.or(file).unwrap_or(default)
}

/// A knob whose absence is meaningful (paths, the GEMM choice, the profile step): there is no
/// default to fall back to, and `None` keeps its meaning.
fn pick_optional<T>(cli: Option<T>, file: Option<T>) -> Option<T> {
    cli.or(file)
}

pub fn resolve(raw: &TrainArgs, file: &FileConfig) -> Result<ResolvedTrain> {
    let model_file = file.model.as_ref();
    let model_default = ModelSpec::default();
    let model = ModelSpec {
        hidden_dim: pick(
            raw.hidden_dim,
            model_file.and_then(|s| s.hidden_dim),
            model_default.hidden_dim,
        ),
        intermediate_dim: pick(
            raw.intermediate_dim,
            model_file.and_then(|s| s.intermediate_dim),
            model_default.intermediate_dim,
        ),
        num_layers: pick(
            raw.num_layers,
            model_file.and_then(|s| s.num_layers),
            model_default.num_layers,
        ),
        num_heads: pick(
            raw.num_heads,
            model_file.and_then(|s| s.num_heads),
            model_default.num_heads,
        ),
        seq_len: pick(
            raw.seq_len,
            model_file.and_then(|s| s.seq_len),
            model_default.seq_len,
        ),
        // `--no-qk-norm` is the only CLI spelling and it can only turn the norm off, so it
        // outranks the file in one direction only.
        qk_norm: if raw.no_qk_norm {
            false
        } else {
            model_file.and_then(|s| s.qk_norm).unwrap_or(model_default.qk_norm)
        },
        depth_mix: raw.depth_mix || model_file.and_then(|s| s.depth_mix).unwrap_or(model_default.depth_mix),
        // Like `depth_mix`, the flag can only turn the option on, so it outranks the file in one
        // direction and is off unless one of the two asks for it.
        tie_embeddings: raw.tie_embeddings
            || model_file.and_then(|s| s.tie_embeddings).unwrap_or(model_default.tie_embeddings),
        attention_mscale: raw.attention_mscale
            || model_file
                .and_then(|s| s.attention_mscale)
                .unwrap_or(model_default.attention_mscale),
        // Looped depth has no CLI flag: it is an experiment, so it lives in the config file where
        // the arm of the A/B is written down next to the shape it was measured on.
        loop_count: model_file
            .and_then(|s| s.loop_count)
            .unwrap_or(model_default.loop_count),
        loop_gates: model_file.and_then(|s| s.loop_gates).unwrap_or(model_default.loop_gates),
        loop_input_inject: model_file
            .and_then(|s| s.loop_input_inject)
            .unwrap_or(model_default.loop_input_inject),
        loop_boundary_norm: model_file
            .and_then(|s| s.loop_boundary_norm)
            .unwrap_or(model_default.loop_boundary_norm),
        x0_shortcut: raw.x0_shortcut
            || model_file
                .and_then(|s| s.x0_shortcut)
                .unwrap_or(model_default.x0_shortcut),
        value_residual: raw.value_residual
            || model_file
                .and_then(|s| s.value_residual)
                .unwrap_or(model_default.value_residual),
        logit_softcap: raw.logit_softcap
            || model_file
                .and_then(|s| s.logit_softcap)
                .unwrap_or(model_default.logit_softcap),
    };

    let optim_file = file.optim.as_ref();
    let optim_default = OptimSpec::default();
    let optim = OptimSpec {
        lr: pick(raw.lr, optim_file.and_then(|s| s.lr), optim_default.lr),
        lr_min: pick(raw.lr_min, optim_file.and_then(|s| s.lr_min), optim_default.lr_min),
        warmup_steps: pick(
            raw.warmup_steps,
            optim_file.and_then(|s| s.warmup_steps),
            optim_default.warmup_steps,
        ),
        weight_decay: pick(
            raw.weight_decay,
            optim_file.and_then(|s| s.weight_decay),
            optim_default.weight_decay,
        ),
        grad_clip: pick(
            raw.grad_clip,
            optim_file.and_then(|s| s.grad_clip),
            optim_default.grad_clip,
        ),
        beta2: pick(raw.beta2, optim_file.and_then(|s| s.beta2), optim_default.beta2),
        adam_eps: pick(
            raw.adam_eps,
            optim_file.and_then(|s| s.adam_eps),
            optim_default.adam_eps,
        ),
        muon_lr: pick(raw.muon_lr, optim_file.and_then(|s| s.muon_lr), optim_default.muon_lr),
        muon_momentum: pick(
            raw.muon_momentum,
            optim_file.and_then(|s| s.muon_momentum),
            optim_default.muon_momentum,
        ),
        subspace_rank: pick(
            raw.subspace_rank,
            optim_file.and_then(|s| s.subspace_rank),
            optim_default.subspace_rank,
        ),
        loop_lr_scale: pick(
            None,
            optim_file.and_then(|s| s.loop_lr_scale),
            optim_default.loop_lr_scale,
        ),
    };

    let data_file = file.data.as_ref();
    let data_default = DataSpec::default();
    let data = DataSpec {
        train_file: pick_optional(
            raw.data_file.clone(),
            data_file.and_then(|s| s.train_file.clone()),
        ),
        eval_file: pick_optional(
            raw.eval_file.clone(),
            data_file.and_then(|s| s.eval_file.clone()),
        ),
        task: pick_optional(raw.task.clone(), data_file.and_then(|s| s.task.clone())),
        bpe_assets: pick_optional(
            raw.bpe_assets.clone(),
            data_file.and_then(|s| s.bpe_assets.clone()),
        ),
        batch_size: pick(
            raw.batch_size,
            data_file.and_then(|s| s.batch_size),
            data_default.batch_size,
        ),
        eval_batches: pick(
            raw.eval_batches,
            data_file.and_then(|s| s.eval_batches),
            data_default.eval_batches,
        ),
        seed: pick(raw.seed, data_file.and_then(|s| s.seed), data_default.seed),
        eval_every: pick(
            raw.eval_every,
            data_file.and_then(|s| s.eval_every),
            data_default.eval_every,
        ),
    };

    let run_file = file.run.as_ref();
    let run_default = RunSpec::default();
    let run = RunSpec {
        steps: pick(raw.steps, run_file.and_then(|s| s.steps), run_default.steps),
        log_every: pick(
            raw.log_every,
            run_file.and_then(|s| s.log_every),
            run_default.log_every,
        ),
        save_every: pick(
            raw.save_every,
            run_file.and_then(|s| s.save_every),
            run_default.save_every,
        ),
        probe_every: pick(
            raw.probe_every,
            run_file.and_then(|s| s.probe_every),
            run_default.probe_every,
        ),
        critic_file: pick_optional(
            raw.critic_file.clone(),
            run_file.and_then(|s| s.critic_file.clone()),
        ),
        profile_step: pick_optional(raw.profile_step, run_file.and_then(|s| s.profile_step)),
        metrics_file: pick(
            raw.metrics_file.clone(),
            run_file.and_then(|s| s.metrics_file.clone()),
            run_default.metrics_file,
        ),
        checkpoint_dir: pick(
            raw.checkpoint_dir.clone(),
            run_file.and_then(|s| s.checkpoint_dir.clone()),
            run_default.checkpoint_dir,
        ),
        resume: pick_optional(raw.resume.clone(), run_file.and_then(|s| s.resume.clone())),
        progress: pick(
            raw.progress,
            run_file.and_then(|s| s.progress),
            run_default.progress,
        ),
        target_loss: pick_optional(
            raw.target_loss,
            run_file.and_then(|s| s.target_loss),
        ),
        preflight: pick(
            raw.preflight,
            run_file.and_then(|s| s.preflight),
            run_default.preflight,
        ),
        on_divergence: pick(
            raw.on_divergence,
            run_file.and_then(|s| s.on_divergence),
            run_default.on_divergence,
        ),
        retry: pick(raw.retry, run_file.and_then(|s| s.retry), run_default.retry),
        retry_lr_scale: pick(
            raw.retry_lr_scale,
            run_file.and_then(|s| s.retry_lr_scale),
            run_default.retry_lr_scale,
        ),
        grad_norm_limit: pick(
            raw.grad_norm_limit,
            run_file.and_then(|s| s.grad_norm_limit),
            run_default.grad_norm_limit,
        ),
        spike_factor: pick(
            raw.spike_factor,
            run_file.and_then(|s| s.spike_factor),
            run_default.spike_factor,
        ),
        patience: pick(raw.patience, run_file.and_then(|s| s.patience), run_default.patience),
    };

    let runtime_file = file.runtime.as_ref();
    let runtime_default = RuntimeSpec::default();
    let runtime = RuntimeSpec {
        gpu_duty: pick(
            raw.gpu_duty,
            runtime_file.and_then(|s| s.gpu_duty),
            runtime_default.gpu_duty,
        ),
        step_delay_ms: pick(
            raw.step_delay_ms,
            runtime_file.and_then(|s| s.step_delay_ms),
            runtime_default.step_delay_ms,
        ),
        cooldown_every: pick(
            raw.cooldown_every,
            runtime_file.and_then(|s| s.cooldown_every),
            runtime_default.cooldown_every,
        ),
        cooldown_ms: pick(
            raw.cooldown_ms,
            runtime_file.and_then(|s| s.cooldown_ms),
            runtime_default.cooldown_ms,
        ),
        max_vram_mb: pick(
            raw.max_vram_mb,
            runtime_file.and_then(|s| s.max_vram_mb),
            runtime_default.max_vram_mb,
        ),
        burst_ms: pick(
            raw.burst_ms,
            runtime_file.and_then(|s| s.burst_ms),
            runtime_default.burst_ms,
        ),
        burst_gap_ms: pick(
            raw.burst_gap_ms,
            runtime_file.and_then(|s| s.burst_gap_ms),
            runtime_default.burst_gap_ms,
        ),
        step_timeout_ms: pick(
            raw.step_timeout_ms,
            runtime_file.and_then(|s| s.step_timeout_ms),
            runtime_default.step_timeout_ms,
        ),
        allow_shared_gpu: raw.allow_shared_gpu
            || runtime_file
                .and_then(|s| s.allow_shared_gpu)
                .unwrap_or(runtime_default.allow_shared_gpu),
        // The trainer clamps with `.max(1)` as it always has, so a 0 here means one
        // micro-batch per step, not an empty group.
        accum: pick(raw.accum, runtime_file.and_then(|s| s.accum), runtime_default.accum).max(1),
        gemm: pick_optional(raw.gemm, runtime_file.and_then(|s| s.gemm)),
    };

    let resolved = ResolvedTrain {
        model,
        optim,
        data,
        run,
        runtime,
    };

    // Checked here, before `--print-config` prints and before a device is opened: a config
    // that cannot run should not reach the GPU, the checkpoint directory or the metrics file.
    resolved.model.validate()?;
    resolved.optim.validate()?;
    resolved.data.validate()?;
    resolved.run.validate()?;
    resolved.runtime.validate()?;

    Ok(resolved)
}
