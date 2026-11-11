//! Bookkeeping of one run: the `[run]` section, i.e. how many steps, how often they are
//! logged, saved and probed, and where the logs and checkpoints land.

use anyhow::Result;
use std::path::PathBuf;

use crate::cli::{DivergenceAction, PreflightMode, ProgressStyle};

#[derive(Debug, Clone, PartialEq)]
pub struct RunSpec {
    pub steps: usize,
    pub log_every: usize,
    pub save_every: usize,
    /// Rollout + critic evaluation interval; only used when a critic file is set
    pub probe_every: usize,
    pub critic_file: Option<PathBuf>,
    pub profile_step: Option<usize>,
    pub metrics_file: PathBuf,
    pub checkpoint_dir: PathBuf,
    /// Resume from this checkpoint file, or from the newest one in this directory
    pub resume: Option<PathBuf>,
    /// What the run prints while it trains; the metrics file is not affected
    pub progress: ProgressStyle,
    /// Stop-watch value: a logged loss below it prints one milestone and training continues
    pub target_loss: Option<f32>,
    /// Check the weights, the loss and the probe data before the first optimizer step
    pub preflight: PreflightMode,
    /// What a diverged step does
    pub on_divergence: DivergenceAction,
    /// Rollbacks allowed after a divergence
    pub retry: usize,
    /// LR multiplier applied after each rollback
    pub retry_lr_scale: f32,
    /// Gradient-norm ceiling that counts as a violation, 0 disables it
    pub grad_norm_limit: f32,
    /// Loss above this multiple of its running average counts as a spike
    pub spike_factor: f32,
    /// Consecutive violations before a step is treated as diverged
    pub patience: usize,
}

impl Default for RunSpec {
    fn default() -> Self {
        Self {
            steps: 50,
            log_every: 5,
            save_every: 25,
            probe_every: 40,
            critic_file: None,
            profile_step: None,
            metrics_file: PathBuf::from("training_metrics.jsonl"),
            checkpoint_dir: PathBuf::from("checkpoints"),
            resume: None,
            progress: ProgressStyle::Milestones,
            target_loss: None,
            preflight: PreflightMode::On,
            on_divergence: DivergenceAction::Stop,
            retry: 0,
            retry_lr_scale: 0.5,
            grad_norm_limit: 0.0,
            spike_factor: 4.0,
            patience: 3,
        }
    }
}

impl RunSpec {
    pub fn validate(&self) -> Result<()> {
        // The loop is `for step in 1..=steps`; 0 would open a device, upload the corpus and
        // finish without a single optimizer step.
        anyhow::ensure!(self.steps >= 1, "--steps must be at least 1: got {}", self.steps);
        // Both intervals are used as a modulo in the loop, where 0 is a division by zero.
        anyhow::ensure!(
            self.log_every >= 1,
            "--log-every must be at least 1 (got {}): it is used as a step modulo",
            self.log_every
        );
        anyhow::ensure!(
            self.save_every >= 1,
            "--save-every must be at least 1 (got {}): it is used as a step modulo",
            self.save_every
        );
        anyhow::ensure!(
            self.probe_every >= 1,
            "--probe-every must be at least 1 (got {}): it is used as a step modulo",
            self.probe_every
        );
        // A cross-entropy below zero is impossible, so a target there would fire on the first
        // logged step and say nothing.
        anyhow::ensure!(
            self.retry_lr_scale > 0.0 && self.retry_lr_scale <= 1.0,
            "retry_lr_scale must be in (0, 1]: a rollback has to lower the learning rate, and 1.0 \
             would repeat the step that just failed"
        );
        anyhow::ensure!(
            self.spike_factor >= 1.0,
            "spike_factor must be at least 1: a spike cannot be smaller than the running average"
        );
        anyhow::ensure!(
            self.grad_norm_limit >= 0.0,
            "grad_norm_limit cannot be negative (0 disables the check)"
        );
        anyhow::ensure!(self.patience >= 1, "patience must be at least 1 step");
        if let Some(target) = self.target_loss {
            anyhow::ensure!(
                target > 0.0,
                "--target-loss must be positive (got {}): cross-entropy is a positive number of nats",
                target
            );
        }
        Ok(())
    }
}
