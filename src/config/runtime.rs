//! How the run treats the card and the kernel selector: the `[runtime]` section.
//!
//! These knobs never change arithmetic. Pacing sleeps between steps, the VRAM cap aborts
//! before the model is built, and the GEMM choice only picks which of the two shipped tiles
//! computes the same product.

use crate::cli::GemmChoice;
use anyhow::Result;

#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeSpec {
    /// Target GPU duty cycle in percent; `Throttle` clamps it to 10..=100
    pub gpu_duty: f32,
    pub step_delay_ms: u64,
    pub cooldown_every: usize,
    pub cooldown_ms: u64,
    /// Abort before training when the model exceeds this VRAM budget (0 disables)
    pub max_vram_mb: u64,
    /// Micro-batches accumulated per optimizer step
    pub accum: usize,
    /// `--gemm`: forced kernel, or the measured per-shape pick
    pub gemm: Option<GemmChoice>,
}

impl Default for RuntimeSpec {
    fn default() -> Self {
        Self {
            gpu_duty: 85.0,
            step_delay_ms: 0,
            cooldown_every: 0,
            cooldown_ms: 0,
            max_vram_mb: 0,
            accum: 1,
            gemm: None,
        }
    }
}

impl RuntimeSpec {
    pub fn validate(&self) -> Result<()> {
        // Zero would mean "sleep the whole wall clock"; the throttle clamps to at least 10%,
        // so anything below that is silently a different run than the one requested.
        anyhow::ensure!(
            self.gpu_duty.is_finite() && self.gpu_duty > 0.0,
            "--gpu-duty must be finite and greater than 0 percent: got {}",
            self.gpu_duty
        );
        // The step counter is not the batch; a group of zero micro-batches has no warmup and
        // no optimizer step, so it is clamped to 1 in `resolve` rather than rejected.
        Ok(())
    }
}
