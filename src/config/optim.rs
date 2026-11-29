//! Optimizer hyperparameters: the `[optim]` section, i.e. everything the LR schedule, the
//! gradient clip and the two optimizers read from `TrainingArgs`.
//!
//! `beta1` is not here: it is fixed in `OptimConfig::default` and no flag has ever exposed it.

use anyhow::Result;

#[derive(Debug, Clone, PartialEq)]
pub struct OptimSpec {
    pub lr: f32,
    pub lr_min: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub beta2: f32,
    pub adam_eps: f32,
    pub muon_lr: f32,
    pub muon_momentum: f32,
    /// Rank of the random subspace the hidden matrices may move in; 0 disables the constraint.
    /// A positive rank is clamped to half of the narrowest hidden dimension when the model is
    /// built, so nothing here has to be checked against the model shape.
    pub subspace_rank: usize,
    /// Multiplier on the scheduled LR when looped depth is on. Recurrent nets want a smaller rate
    /// than a parameter-matched dense one (the papers peak at 3e-4 for 1.4B); the schedule itself
    /// is unchanged. Exact 1.0 — the default — is the identity, so a non-looped run is bit-identical.
    pub loop_lr_scale: f32,
}

impl Default for OptimSpec {
    fn default() -> Self {
        Self {
            lr: 2e-3,
            lr_min: 1e-5,
            warmup_steps: 10,
            weight_decay: 0.01,
            grad_clip: 1.0,
            beta2: 0.95,
            adam_eps: 1e-8,
            muon_lr: 0.0,
            muon_momentum: 0.95,
            subspace_rank: 0,
            loop_lr_scale: 1.0,
        }
    }
}

impl OptimSpec {
    /// The rate the optimizer actually steps with. `loop_enabled` gates the multiplier rather than
    /// the value, so a looped arm never inherits a scale it did not ask for and a dense arm is
    /// untouched even if the key is present.
    pub fn lr_for(&self, scheduled: f32, loop_enabled: bool) -> f32 {
        if loop_enabled {
            scheduled * self.loop_lr_scale
        } else {
            scheduled
        }
    }

    pub fn validate(&self) -> Result<()> {
        // A zero or negative peak rate makes the whole schedule zero or NaN; the Muon rate is
        // scaled by `lr / lr_max`, so this also divides the run.
        anyhow::ensure!(
            self.lr.is_finite() && self.lr > 0.0,
            "--lr must be finite and greater than 0: got {}",
            self.lr
        );
        anyhow::ensure!(
            self.lr_min.is_finite() && self.lr_min >= 0.0,
            "--lr-min must be finite and zero or greater: got {}",
            self.lr_min
        );
        anyhow::ensure!(
            self.lr_min <= self.lr,
            "--lr-min ({}) must not exceed --lr ({}): the decay tail would raise the rate",
            self.lr_min,
            self.lr
        );
        anyhow::ensure!(
            self.weight_decay.is_finite() && self.weight_decay >= 0.0,
            "--weight-decay must be finite and zero or greater: got {}",
            self.weight_decay
        );
        // 0 disables the clip, which is a legitimate arm of an ablation.
        anyhow::ensure!(
            self.grad_clip.is_finite() && self.grad_clip >= 0.0,
            "--grad-clip must be finite and zero (disables clipping) or greater: got {}",
            self.grad_clip
        );
        anyhow::ensure!(
            self.beta2.is_finite() && self.beta2 > 0.0 && self.beta2 < 1.0,
            "--beta2 must be strictly between 0 and 1: got {}",
            self.beta2
        );
        anyhow::ensure!(
            self.adam_eps.is_finite() && self.adam_eps > 0.0,
            "--adam-eps must be finite and greater than 0: got {}",
            self.adam_eps
        );
        // Muon is switched on by a positive rate and off at 0, so 0 is the default, not an error.
        anyhow::ensure!(
            self.muon_lr.is_finite() && self.muon_lr >= 0.0,
            "--muon-lr must be finite and zero (AdamW for every matrix) or greater: got {}",
            self.muon_lr
        );
        anyhow::ensure!(
            self.muon_momentum.is_finite() && self.muon_momentum >= 0.0 && self.muon_momentum < 1.0,
            "--muon-momentum must be in [0, 1): got {}",
            self.muon_momentum
        );
        anyhow::ensure!(
            self.loop_lr_scale.is_finite() && self.loop_lr_scale > 0.0,
            "loop_lr_scale must be finite and greater than 0: got {}",
            self.loop_lr_scale
        );
        // --warmup-steps is deliberately not compared with --steps: a warmup longer than the
        // run is a single ramp from 0 to lr, which `schedule.rs` produces without a special
        // case, and a one-shot ramp is a legitimate experiment.
        Ok(())
    }
}
