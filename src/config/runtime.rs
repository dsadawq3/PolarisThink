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
    /// Longest continuous GPU submission before the governor lengthens the pause (0 disables)
    pub burst_ms: u64,
    /// Extra pause after a step that exceeded `burst_ms`
    pub burst_gap_ms: u64,
    /// Upper bound on one wait for the device (0 = 20x the running step time, at least 5 s)
    pub step_timeout_ms: u64,
    /// Let a second training process share the card. Off by default: two Vulkan queues on one
    /// RX 580 is exactly what produces a driver timeout.
    pub allow_shared_gpu: bool,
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
            burst_ms: 250,
            burst_gap_ms: 0,
            step_timeout_ms: 0,
            allow_shared_gpu: false,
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
        // A burst limit below one dispatch is not a limit, it is a promise the loop cannot keep:
        // the smallest useful window on this card is a few milliseconds.
        anyhow::ensure!(
            self.burst_ms == 0 || self.burst_ms >= 5,
            "--burst-ms is {} ms: below 5 ms the limit would fire on every submit and only add \
             overhead; pass 0 to disable it",
            self.burst_ms
        );
        // The step counter is not the batch; a group of zero micro-batches has no warmup and
        // no optimizer step, so it is clamped to 1 in `resolve` rather than rejected.
        Ok(())
    }
}
