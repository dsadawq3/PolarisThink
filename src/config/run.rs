//! Bookkeeping of one run: the `[run]` section, i.e. how many steps, how often they are
//! logged, saved and probed, and where the logs and checkpoints land.

use anyhow::Result;
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq)]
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
        Ok(())
    }
}
