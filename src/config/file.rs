//! `polaris.toml`: a run described as data.
//!
//! Every key is optional, so a file carries only the knobs it changes and the rest keeps the
//! built-in default. Unknown keys are an error: a typo that silently does nothing is how a
//! three-hour run gets spent on the wrong configuration.
//!
//! Precedence is CLI > file > default, applied in `resolve`. `to_toml_string` writes the
//! resolved values back out, so `--emit-config` produces a file that reproduces the run and
//! `--print-config` shows exactly what the flags added up to.

use crate::cli::GemmChoice;
use crate::cli::{DivergenceAction, PreflightMode, ProgressStyle};
use crate::config::resolve::ResolvedTrain;
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

/// Looked up in the current directory when `train` gets no `--config`.
pub const DEFAULT_FILE_NAME: &str = "polaris.toml";

/// Header of every file this module writes, so a hand-edited copy keeps the precedence rule.
const HEADER: &str = "\
# PolarisThink run config.
# A key left out keeps the built-in default; a flag on the command line overrides the file.
# Unknown keys are an error: `deny_unknown_fields` reports the line.

";

#[derive(Debug, Default, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct FileConfig {
    /// Which file was read, for the startup line. Not part of the schema.
    #[serde(skip)]
    pub source: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelSection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optim: Option<OptimSection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<DataSection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run: Option<RunSection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime: Option<RuntimeSection>,
}

#[derive(Debug, Default, Clone, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSection {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hidden_dim: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intermediate_dim: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_layers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_heads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seq_len: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qk_norm: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth_mix: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tie_embeddings: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_mscale: Option<bool>,
    /// Looped (weight-shared) depth: applications of the shared block, 1 = off
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loop_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loop_gates: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loop_input_inject: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loop_boundary_norm: Option<bool>,
    /// The modded-nanogpt recipe upgrades, all off by default
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x0_shortcut: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value_residual: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_softcap: Option<bool>,
}

#[derive(Debug, Default, Clone, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct OptimSection {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr_min: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warmup_steps: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_decay: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grad_clip: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beta2: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adam_eps: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub muon_lr: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub muon_momentum: Option<f32>,
    /// 0 = off
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subspace_rank: Option<usize>,
    /// Multiplier on the schedule when looped depth is on
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loop_lr_scale: Option<f32>,
}

#[derive(Debug, Default, Clone, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct DataSection {
    /// Corpus for the run: a pre-tokenized `.bin` file or UTF-8 text (`--data-file`)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_file: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_file: Option<PathBuf>,
    /// Task document: three splits, byte tokenizer, its own sequence length
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bpe_assets: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_batches: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_every: Option<usize>,
}

#[derive(Debug, Default, Clone, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct RunSection {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log_every: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub save_every: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probe_every: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub critic_file: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_step: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics_file: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<PathBuf>,
    /// Checkpoint file, or a directory whose newest step wins
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume: Option<PathBuf>,
    /// off | steps | milestones
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<ProgressStyle>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_loss: Option<f32>,
    /// on | off
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preflight: Option<PreflightMode>,
    /// stop | retry | warn
    #[serde(skip_serializing_if = "Option::is_none")]
    pub on_divergence: Option<DivergenceAction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_lr_scale: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grad_norm_limit: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spike_factor: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patience: Option<usize>,
}

#[derive(Debug, Default, Clone, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeSection {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_duty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step_delay_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cooldown_every: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cooldown_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_vram_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub burst_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub burst_gap_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step_timeout_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_shared_gpu: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accum: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gemm: Option<GemmChoice>,
}

impl FileConfig {
    /// `Some(path)` must exist and parse or the run stops; `None` reads `polaris.toml` from
    /// the current directory when it is there and is silent when it is not, so a bare
    /// `train --steps 10` keeps working in a directory without a config.
    pub fn load(path: Option<&Path>) -> Result<FileConfig> {
        let path = match path {
            Some(p) => {
                if !p.is_file() {
                    bail!(
                        "config file {} does not exist or is not a regular file",
                        p.display()
                    );
                }
                p.to_path_buf()
            }
            None => {
                let candidate = PathBuf::from(DEFAULT_FILE_NAME);
                if !candidate.is_file() {
                    return Ok(FileConfig::default());
                }
                candidate
            }
        };

        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading config file {}", path.display()))?;
        // toml's parse error carries the line and column plus the offending source line; the
        // context only adds which file that line lives in.
        let mut parsed: FileConfig = toml::from_str(&text)
            .with_context(|| format!("parsing config file {}", path.display()))?;
        parsed.source = Some(path);
        Ok(parsed)
    }
}

/// The resolved run as a complete config file: every knob sits explicitly at the value the
/// run will use, so the output can be fed back with `--config` and reproduce it.
pub fn to_toml_string(resolved: &ResolvedTrain) -> Result<String> {
    let config = FileConfig {
        source: None,
        model: Some(ModelSection {
            hidden_dim: Some(resolved.model.hidden_dim),
            intermediate_dim: Some(resolved.model.intermediate_dim),
            num_layers: Some(resolved.model.num_layers),
            num_heads: Some(resolved.model.num_heads),
            seq_len: Some(resolved.model.seq_len),
            qk_norm: Some(resolved.model.qk_norm),
            depth_mix: Some(resolved.model.depth_mix),
            tie_embeddings: Some(resolved.model.tie_embeddings),
            attention_mscale: Some(resolved.model.attention_mscale),
            loop_count: Some(resolved.model.loop_count),
            loop_gates: Some(resolved.model.loop_gates),
            loop_input_inject: Some(resolved.model.loop_input_inject),
            loop_boundary_norm: Some(resolved.model.loop_boundary_norm),
            x0_shortcut: Some(resolved.model.x0_shortcut),
            value_residual: Some(resolved.model.value_residual),
            logit_softcap: Some(resolved.model.logit_softcap),
        }),
        optim: Some(OptimSection {
            lr: Some(resolved.optim.lr),
            lr_min: Some(resolved.optim.lr_min),
            warmup_steps: Some(resolved.optim.warmup_steps),
            weight_decay: Some(resolved.optim.weight_decay),
            grad_clip: Some(resolved.optim.grad_clip),
            beta2: Some(resolved.optim.beta2),
            adam_eps: Some(resolved.optim.adam_eps),
            muon_lr: Some(resolved.optim.muon_lr),
            muon_momentum: Some(resolved.optim.muon_momentum),
            subspace_rank: Some(resolved.optim.subspace_rank),
            loop_lr_scale: Some(resolved.optim.loop_lr_scale),
        }),
        data: Some(DataSection {
            train_file: resolved.data.train_file.clone(),
            eval_file: resolved.data.eval_file.clone(),
            task: resolved.data.task.clone(),
            bpe_assets: resolved.data.bpe_assets.clone(),
            batch_size: Some(resolved.data.batch_size),
            eval_batches: Some(resolved.data.eval_batches),
            seed: Some(resolved.data.seed),
            eval_every: Some(resolved.data.eval_every),
        }),
        run: Some(RunSection {
            steps: Some(resolved.run.steps),
            log_every: Some(resolved.run.log_every),
            save_every: Some(resolved.run.save_every),
            probe_every: Some(resolved.run.probe_every),
            critic_file: resolved.run.critic_file.clone(),
            profile_step: resolved.run.profile_step,
            metrics_file: Some(resolved.run.metrics_file.clone()),
            checkpoint_dir: Some(resolved.run.checkpoint_dir.clone()),
            resume: resolved.run.resume.clone(),
            progress: Some(resolved.run.progress),
            target_loss: resolved.run.target_loss,
            preflight: Some(resolved.run.preflight),
            on_divergence: Some(resolved.run.on_divergence),
            retry: Some(resolved.run.retry),
            retry_lr_scale: Some(resolved.run.retry_lr_scale),
            grad_norm_limit: Some(resolved.run.grad_norm_limit),
            spike_factor: Some(resolved.run.spike_factor),
            patience: Some(resolved.run.patience),
        }),
        runtime: Some(RuntimeSection {
            gpu_duty: Some(resolved.runtime.gpu_duty),
            step_delay_ms: Some(resolved.runtime.step_delay_ms),
            cooldown_every: Some(resolved.runtime.cooldown_every),
            cooldown_ms: Some(resolved.runtime.cooldown_ms),
            max_vram_mb: Some(resolved.runtime.max_vram_mb),
            burst_ms: Some(resolved.runtime.burst_ms),
            burst_gap_ms: Some(resolved.runtime.burst_gap_ms),
            step_timeout_ms: Some(resolved.runtime.step_timeout_ms),
            allow_shared_gpu: Some(resolved.runtime.allow_shared_gpu),
            accum: Some(resolved.runtime.accum),
            // Written as `auto` rather than omitted: the reader should see that the kernel
            // selector is on the measured table and was not silently left out.
            gemm: Some(resolved.runtime.gemm.unwrap_or(GemmChoice::Auto)),
        }),
    };

    let body = toml::to_string(&config).context("serializing the resolved config as TOML")?;
    Ok(format!("{HEADER}{}", shorten_floats(&body)))
}

/// Every float in the config is an f32, but the toml crate serialises f64 and prints the exact/// widening (`0.0020000000949949026`). Rendering the shortest f32 that round-trips keeps an
/// emitted config readable and identical to what the trainer actually uses.
fn shorten_floats(body: &str) -> String {
    body.lines()
        .map(|line| {
            let Some((key, value)) = line.split_once(" = ") else {
                return line.to_string();
            };
            let Ok(widened) = value.parse::<f64>() else {
                return line.to_string();
            };
            if !value.contains('.') || value.contains(['e', 'E']) {
                return line.to_string();
            }
            let mut short = (widened as f32).to_string();
            if !short.contains('.') {
                // TOML needs a float to carry a decimal point or an exponent, otherwise the
                // reader sees an integer and the field type no longer round-trips.
                short.push_str(".0");
            }
            format!("{key} = {short}")
        })
        .collect::<Vec<_>>()
        .join("
")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The looped-depth block is part of the schema, its keys are spelled the way the report and
    /// the A/B scripts spell them, and a typo in one of them is still an error rather than a
    /// silently dense run.
    #[test]
    fn the_loop_keys_parse_and_a_typo_still_fails() {
        let file: FileConfig = toml::from_str(
            r#"
[model]
loop_count = 4
loop_gates = true
loop_input_inject = true
loop_boundary_norm = true

[optim]
loop_lr_scale = 0.5
"#,
        )
        .expect("the loop keys are part of the schema");
        let model = file.model.expect("a [model] section");
        assert_eq!(model.loop_count, Some(4));
        assert_eq!(model.loop_gates, Some(true));
        assert_eq!(model.loop_input_inject, Some(true));
        assert_eq!(model.loop_boundary_norm, Some(true));
        assert_eq!(file.optim.and_then(|o| o.loop_lr_scale), Some(0.5));

        // Absent keys mean "keep the default", which is off — not an error and not a guess.
        let empty: FileConfig = toml::from_str("[model]\nnum_layers = 2\n").unwrap();
        assert_eq!(empty.model.unwrap().loop_count, None);

        let typo = toml::from_str::<FileConfig>("[model]\nloop_counts = 4\n");
        assert!(typo.is_err(), "a misspelled loop key must not pass silently");
    }
}
