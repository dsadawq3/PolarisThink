//! Runtime pacing and safety rails for long training runs.
//!
//! A Vulkan compute queue with no back-pressure keeps an RX 580 pinned at its board power
//! limit: the card sits at maximum clocks and switching frequency, the fans ramp to 100%,
//! and at some point the driver starts timing out on a hot GPU. None of that buys any loss.
//! `Throttle` holds the GPU busy for a chosen fraction of wall-clock time instead, with an
//! optional pause every N steps, so a multi-hour run can be made quiet and cool without
//! touching the arithmetic.
//!
//! The sleeps are plain blocking sleeps: the trainer is a single-threaded pollster loop and
//! the GPU work is already submitted, so there is nothing else the host could be doing.

use crate::vulkan::VulkanEngine;
use anyhow::{bail, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Process-wide interrupt flag, registered once however often the trainer is built.
static INTERRUPT: OnceLock<Arc<AtomicBool>> = OnceLock::new();

/// Installs the Ctrl-C handler and returns the flag the training loop polls.
///
/// The handler runs on a signal thread, so it does nothing but flip the flag: no GPU call, no
/// allocation, no printing. The loop sees it between optimizer steps, saves an interrupted
/// checkpoint and returns. A second Ctrl-C during that save must not wait for a multi-gigabyte
/// write, so it exits immediately with the shell's interrupt status.
pub fn install_interrupt_handler() -> Arc<AtomicBool> {
    INTERRUPT
        .get_or_init(|| {
            let interrupted = Arc::new(AtomicBool::new(false));
            let flag = interrupted.clone();
            if let Err(err) = ctrlc::set_handler(move || {
                if flag.swap(true, Ordering::SeqCst) {
                    std::process::exit(130);
                }
            }) {
                // Another handler owns SIGINT: the flag then never flips and the run can only
                // be stopped by killing it, which is worth saying out loud.
                eprintln!(
                    "  ⚠️  Could not install the Ctrl-C handler ({err}): the run will not \
                     checkpoint on interrupt"
                );
            }
            interrupted
        })
        .clone()
}

/// Duty-cycle pacing and step-time trend tracking.
pub struct Throttle {
    duty: f32,
    fixed_delay: Duration,
    cooldown_every: usize,
    cooldown: Duration,
    ema_step: Option<Duration>,
    paused_total: Duration,
    slow_steps: usize,
}

impl Throttle {
    /// `duty_percent` is clamped to 10..=100: below 10% the run is no longer a training run.
    pub fn new(duty_percent: f32, step_delay_ms: u64, cooldown_every: usize, cooldown_ms: u64) -> Self {
        Self {
            duty: duty_percent.clamp(10.0, 100.0) / 100.0,
            fixed_delay: Duration::from_millis(step_delay_ms),
            cooldown_every,
            cooldown: Duration::from_millis(cooldown_ms),
            ema_step: None,
            paused_total: Duration::ZERO,
            slow_steps: 0,
        }
    }

    /// True when the pacing settings actually cost wall-clock time.
    pub fn is_limiting(&self) -> bool {
        self.duty < 0.999
            || !self.fixed_delay.is_zero()
            || (self.cooldown_every > 0 && !self.cooldown.is_zero())
    }

    /// Feed the wall time of the step that just finished and report an anomaly.
    ///
    /// Returns `Some(step_ms)` when the step is more than three times the running average,
    /// which on this driver is the signature of a device loss or a thermal downclock that
    /// is about to turn into a hang.
    pub fn observe_step(&mut self, step_duration: Duration) -> Option<f64> {
        let anomaly = match self.ema_step {
            Some(prev) if step_duration > prev.mul_f64(3.0) && prev > Duration::from_millis(5) => {
                self.slow_steps += 1;
                Some(step_duration.as_secs_f64() * 1000.0)
            }
            _ => None,
        };
        self.ema_step = Some(match self.ema_step {
            None => step_duration,
            Some(prev) => prev.mul_f64(0.8) + step_duration.mul_f64(0.2),
        });
        anomaly
    }

    /// Sleeps out the rest of the duty-cycle budget plus the periodic cooldown.
    /// Returns the time spent asleep.
    pub fn pace(&mut self, step: usize) -> Duration {
        let mut slept = Duration::ZERO;

        if self.duty < 0.999 {
            if let Some(avg) = self.ema_step {
                // busy fraction = avg / period  =>  period = avg / duty
                let period = avg.div_f64(self.duty as f64);
                if let Some(rest) = period.checked_sub(avg) {
                    std::thread::sleep(rest);
                    slept += rest;
                }
            }
        }

        if !self.fixed_delay.is_zero() {
            std::thread::sleep(self.fixed_delay);
            slept += self.fixed_delay;
        }

        if self.cooldown_every > 0 && !self.cooldown.is_zero() && step % self.cooldown_every == 0 {
            std::thread::sleep(self.cooldown);
            slept += self.cooldown;
        }

        self.paused_total += slept;
        slept
    }

    pub fn duty_percent(&self) -> f32 {
        self.duty * 100.0
    }

    pub fn ema_step_ms(&self) -> f64 {
        self.ema_step.map(|d| d.as_secs_f64() * 1000.0).unwrap_or(0.0)
    }

    pub fn paused(&self) -> Duration {
        self.paused_total
    }

    pub fn slow_steps(&self) -> usize {
        self.slow_steps
    }
}

/// Fails before the training loop starts if the model already ate more VRAM than the
/// operator allows. A 100% oversized model otherwise surfaces as a driver reset 300 steps
/// into the run, with no checkpoint and no message.
pub fn check_vram_budget(engine: &VulkanEngine, max_vram_mb: u64) -> Result<()> {
    if max_vram_mb == 0 {
        return Ok(());
    }
    let used = engine.allocated_vram_mb();
    if used > max_vram_mb as f64 {
        bail!(
            "model needs {used:.0} MB of VRAM but --max-vram-mb caps it at {max_vram_mb} MB; \
             lower --batch-size, --seq-len or --num-layers"
        );
    }
    Ok(())
}

/// `--gemm` CLI override for the kernel selector, which otherwise reads POLARIS_GEMM.
/// Must run before the first `GemmVariant::select` call, i.e. before the model is built.
pub fn apply_gemm_override(choice: Option<&str>) -> Result<()> {
    match choice {
        Some(v) => {
            let lowered = v.trim().to_ascii_lowercase();
            if crate::kernels::GemmVariant::parse(&lowered).is_none() {
                bail!("unknown --gemm '{v}': expected v1 or v3");
            }
            std::env::set_var("POLARIS_GEMM", lowered);
            Ok(())
        }
        None => Ok(()),
    }
}

/// Wall-clock of a step, for callers that only need the measurement.
pub fn step_elapsed(start: Instant) -> Duration {
    start.elapsed()
}
