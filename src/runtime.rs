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
//!
//! The governor has three habits, all of them wall clock:
//! - **burst accounting** — one step is one submit, and a submit cannot be cut in half, so a
//!   step longer than `--burst-ms` only earns a longer pause plus one honest line about the
//!   real fix (`--accum K` with `--batch-size` divided by K, which are separate submits);
//! - **adaptive duty** — fast and slow EMAs of the step time; a fast/slow ratio that stays high
//!   is a thermal downclock, and the effective duty drops five points at a time (floor 50%),
//!   climbing back only after the ratio stays low for much longer, never above what was asked;
//! - **a bounded pause** — no single sleep exceeds `max(2 s, 10 x step time)`, because a governor
//!   that oversleeps hides a hang inside a pause that looks deliberate.
//!
//! Nothing in this module touches the arithmetic, the RNG stream or the batch order: only sleeps
//! and counters. Two runs that differ only in `--gpu-duty`, `--burst-ms` or `--burst-gap-ms`
//! produce bit-identical weights for the same seed and step budget.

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

/// Weight of the newest sample in the fast step-time EMA. Five observations is short enough to
/// see a clock drop while it is happening and long enough to ignore a single scheduling blip.
const FAST_WEIGHT: f64 = 0.2;
/// Weight of the newest sample in the slow step-time EMA: a baseline of about fifty observations,
/// which normal jitter on a warm card cannot move.
const SLOW_WEIGHT: f64 = 0.02;
/// fast/slow ratio above which the card is treated as drifting: one downclock step on an RX 580
/// is already well past fifteen percent.
const DRIFT_RATIO: f64 = 1.15;
/// fast/slow ratio below which the card counts as back at its old speed.
const CALM_RATIO: f64 = 0.95;
/// Consecutive drifting observations before the effective duty drops one step.
const DRIFT_OBSERVATIONS: usize = 10;
/// Consecutive calm observations before it climbs back one step.
const CALM_OBSERVATIONS: usize = 50;
/// One duty adjustment: five percentage points, as a duty fraction.
const DUTY_STEP: f64 = 0.05;
/// The governor never takes the effective duty below this. Half the clock is still a training
/// run; a quarter of it is a stalled one pretending to be thermal protection.
const DUTY_FLOOR: f64 = 0.5;
/// Floor of the per-call sleep cap, in case the step time is not known yet.
const SLEEP_CAP_FLOOR: Duration = Duration::from_secs(2);

/// Wall-clock settings of the load governor.
///
/// Every field is a sleep, a limit or a label. None of them reaches the arithmetic, the RNG
/// stream or the batch order: two runs that differ only in these values produce bit-identical
/// weights for the same seed and step count.
#[derive(Debug, Clone)]
pub struct ThrottleSpec {
    /// Duty cycle the operator asked for, in percent (clamped to 10..=100).
    pub duty_percent: f32,
    pub step_delay_ms: u64,
    pub cooldown_every: usize,
    pub cooldown_ms: u64,
    /// Longest continuous submission accepted, in milliseconds; `0` disables burst accounting.
    pub burst_ms: u64,
    /// Extra pause after a step that exceeded `burst_ms`.
    pub burst_gap_ms: u64,
    /// Optimizer micro-batch size. Only used to spell the `--accum` advice out with the real
    /// numbers instead of a placeholder.
    pub batch_size: usize,
}

impl Default for ThrottleSpec {
    fn default() -> Self {
        Self {
            duty_percent: 85.0,
            step_delay_ms: 0,
            cooldown_every: 0,
            cooldown_ms: 0,
            burst_ms: 250,
            burst_gap_ms: 0,
            batch_size: 16,
        }
    }
}

/// Load governor: duty-cycle pacing, burst accounting and step-time drift tracking.
///
/// It is a supervisor, not a scheduler. It measures wall clock, it sleeps, and it keeps counters
/// and one-shot notices for the training loop to print. It never rewrites a batch size, a sample
/// order or a kernel: the only thing a run can lose here is throughput.
pub struct Throttle {
    /// What the operator asked for; never changes during a run.
    requested_duty: f64,
    /// What `pace` actually uses. Drifts down on a thermal downclock and back up when it clears.
    effective_duty: f64,
    burst: Duration,
    burst_gap: Duration,
    burst_gap_pending: bool,
    burst_warned: bool,
    over_burst_steps: usize,
    observations: usize,
    fixed_delay: Duration,
    cooldown_every: usize,
    cooldown: Duration,
    fast_ms: Option<f64>,
    slow_ms: Option<f64>,
    drift_streak: usize,
    calm_streak: usize,
    paused_total: Duration,
    slow_steps: usize,
    /// Only used to spell the `--accum` advice out with the run's real batch size.
    batch_size: usize,
    /// Lines the loop prints between steps: advisory and duty changes, never timing-critical.
    notices: Vec<String>,
}

impl Throttle {
    /// `duty_percent` is clamped to 10..=100: below 10% the run is no longer a training run.
    pub fn new(spec: ThrottleSpec) -> Self {
        let requested = (spec.duty_percent.clamp(10.0, 100.0) as f64) / 100.0;
        Self {
            requested_duty: requested,
            effective_duty: requested,
            burst: Duration::from_millis(spec.burst_ms),
            burst_gap: Duration::from_millis(spec.burst_gap_ms),
            burst_gap_pending: false,
            burst_warned: false,
            over_burst_steps: 0,
            observations: 0,
            fixed_delay: Duration::from_millis(spec.step_delay_ms),
            cooldown_every: spec.cooldown_every,
            cooldown: Duration::from_millis(spec.cooldown_ms),
            fast_ms: None,
            slow_ms: None,
            drift_streak: 0,
            calm_streak: 0,
            paused_total: Duration::ZERO,
            slow_steps: 0,
            batch_size: spec.batch_size,
            notices: Vec::with_capacity(4),
        }
    }

    /// True when the pacing settings actually cost wall-clock time.
    pub fn is_limiting(&self) -> bool {
        self.effective_duty < 0.999
            || !self.fixed_delay.is_zero()
            || (self.cooldown_every > 0 && !self.cooldown.is_zero())
            || !self.burst_gap.is_zero()
    }

    /// Feed the wall time of the step that just finished and report an anomaly.
    ///
    /// `step_duration` is one step, or the per-step average of the window the loop measured; the
    /// governor has no way to tell those apart and does not need to.
    ///
    /// Returns `Some(step_ms)` when the step is more than three times the running average,
    /// which on this driver is the signature of a device loss or a thermal downclock that
    /// is about to turn into a hang.
    pub fn observe_step(&mut self, step_duration: Duration) -> Option<f64> {
        let sample_ms = step_duration.as_secs_f64() * 1000.0;
        self.observations += 1;

        let anomaly = match self.fast_ms {
            Some(prev) if sample_ms > prev * 3.0 && prev > 5.0 => {
                self.slow_steps += 1;
                Some(sample_ms)
            }
            _ => None,
        };

        self.fast_ms = Some(match self.fast_ms {
            None => sample_ms,
            Some(prev) => prev * (1.0 - FAST_WEIGHT) + sample_ms * FAST_WEIGHT,
        });
        self.slow_ms = Some(match self.slow_ms {
            None => sample_ms,
            Some(prev) => prev * (1.0 - SLOW_WEIGHT) + sample_ms * SLOW_WEIGHT,
        });

        self.observe_burst(sample_ms);
        self.observe_drift();
        anomaly
    }

    /// Burst accounting. One step is one submit and the governor cannot cut inside it, so all it
    /// can honestly do is notice, lengthen the next pause, and say the real fix once.
    fn observe_burst(&mut self, step_ms: f64) {
        let limit = self.burst.as_secs_f64() * 1000.0;
        if limit <= 0.0 || step_ms <= limit {
            return;
        }
        self.over_burst_steps += 1;
        // One gap per measured overshoot, not one per paced step: the loop observes a window
        // every few steps, and a flag left standing would charge the gap to all of them.
        self.burst_gap_pending = true;
        if self.burst_warned {
            return;
        }
        self.burst_warned = true;
        self.notices.push(self.burst_advice(step_ms, limit));
    }

    /// The one line a burst overshoot earns. It names the only real fix: a submit cannot be
    /// shortened, but it can be split, and gradient accumulation splits it without changing the
    /// arithmetic. Rewriting the batch size automatically would change the sampling, which is the
    /// operator's call and not the governor's.
    fn burst_advice(&self, step_ms: f64, limit: f64) -> String {
        let ratio = step_ms / limit;
        // A split into K pieces of at most the burst limit; two is the smallest split that exists.
        let wanted = ratio.ceil().max(2.0) as usize;
        let batch = self.batch_size.max(1);
        let k = wanted.min(batch);
        let split = if batch >= 2 && k >= 2 {
            let per = (batch / k).max(1);
            format!(
                "--accum {k} with --batch-size {per} makes {k} separate submits of about {:.0} ms each",
                step_ms / k as f64
            )
        } else {
            "--batch-size 1 leaves nothing to split into micro-batches, so only a shorter \
             --seq-len shortens this submit"
                .to_string()
        };
        let gap = if self.burst_gap.is_zero() {
            "The pause after an over-limit step is unchanged: --burst-gap-ms is 0.".to_string()
        } else {
            format!(
                "The pause after every over-limit step grows by --burst-gap-ms ({:.0} ms).",
                self.burst_gap.as_secs_f64() * 1000.0
            )
        };
        format!(
            "  ⏱️  Burst: one step measured {step_ms:.0} ms against a --burst-ms of {limit:.0} ms \
             ({ratio:.1}x the limit). A step is a single submit and the governor cannot cut inside \
             it, only pace around it: {split}. {gap}"
        )
    }

    /// Drift detection: fast against slow step time is the cheapest thermal sensor on the card.
    fn observe_drift(&mut self) {
        let (Some(fast), Some(slow)) = (self.fast_ms, self.slow_ms) else {
            return;
        };
        if slow <= 0.0 {
            return;
        }
        let ratio = fast / slow;
        if ratio > DRIFT_RATIO {
            self.calm_streak = 0;
            self.drift_streak += 1;
            if self.drift_streak >= DRIFT_OBSERVATIONS {
                self.drift_streak = 0;
                self.lower_duty(fast, slow, ratio);
            }
        } else if ratio < CALM_RATIO {
            self.drift_streak = 0;
            self.calm_streak += 1;
            if self.calm_streak >= CALM_OBSERVATIONS {
                self.calm_streak = 0;
                self.raise_duty(fast, slow, ratio);
            }
        } else {
            self.drift_streak = 0;
            self.calm_streak = 0;
        }
    }

    fn lower_duty(&mut self, fast: f64, slow: f64, ratio: f64) {
        let floor = DUTY_FLOOR.min(self.requested_duty);
        let next = (self.effective_duty - DUTY_STEP).max(floor).min(self.requested_duty);
        if next >= self.effective_duty {
            // Already at the floor (or the operator asked for less than the floor): the card is
            // hot, but there is nothing left for the governor to give without silencing the run.
            return;
        }
        let from = self.effective_duty * 100.0;
        self.effective_duty = next;
        self.notices.push(format!(
            "  🌡️  Drift: {fast:.0} ms per step against a {slow:.0} ms baseline ({ratio:.2}x) for \
             {DRIFT_OBSERVATIONS} observations: the card is downclocking, so the effective duty \
             drops {from:.0}% -> {:.0}% (requested {:.0}%). Only the pauses change; the weights do not.",
            next * 100.0,
            self.requested_duty * 100.0
        ));
    }

    fn raise_duty(&mut self, fast: f64, slow: f64, ratio: f64) {
        let next = (self.effective_duty + DUTY_STEP).min(self.requested_duty);
        if next <= self.effective_duty {
            // Back at the requested duty: that is the ceiling, whatever the card could take.
            return;
        }
        let from = self.effective_duty * 100.0;
        self.effective_duty = next;
        self.notices.push(format!(
            "  🌡️  Drift cleared: {fast:.0} ms per step against a {slow:.0} ms baseline \
             ({ratio:.2}x) for {CALM_OBSERVATIONS} observations: the effective duty climbs back \
             {from:.0}% -> {:.0}% (requested {:.0}%).",
            next * 100.0,
            self.requested_duty * 100.0
        ));
    }

    /// The pause this step should sleep: duty budget, plus the one-shot burst gap, plus any fixed
    /// delay and cooldown.
    ///
    /// Consumes the burst-gap flag, so a gap measured once is paid once instead of by every step
    /// until the next observation.
    pub fn pause_for(&mut self, step: usize) -> Duration {
        let mut total = Duration::ZERO;

        if self.effective_duty < 0.999 {
            if let Some(ms) = self.fast_ms {
                // busy fraction = avg / period  =>  period = avg / duty
                let avg = Duration::from_secs_f64(ms / 1000.0);
                let period = avg.div_f64(self.effective_duty);
                if let Some(rest) = period.checked_sub(avg) {
                    total += rest;
                }
            }
        }

        if std::mem::take(&mut self.burst_gap_pending) {
            total += self.burst_gap;
        }

        total += self.fixed_delay;

        if self.cooldown_every > 0 && !self.cooldown.is_zero() && step % self.cooldown_every == 0 {
            total += self.cooldown;
        }

        total
    }

    /// Ceiling for one `pace` call: ten step times, but never less than two seconds.
    ///
    /// A governor that can oversleep its own budget hides a hang inside a legitimate-looking
    /// pause: the run looks busy and nothing is being submitted. Capping the sleep keeps every
    /// stall visible to the loop and to the watchdog.
    pub fn sleep_cap(&self) -> Duration {
        let ten_steps = self
            .fast_ms
            .map(|ms| Duration::from_secs_f64(ms / 100.0))
            .unwrap_or(Duration::ZERO);
        ten_steps.max(SLEEP_CAP_FLOOR)
    }

    /// `pause_for` clamped to `sleep_cap`: exactly what `pace` sleeps.
    pub fn scheduled_pause(&mut self, step: usize) -> Duration {
        self.pause_for(step).min(self.sleep_cap())
    }

    /// Sleeps out the rest of the duty-cycle budget plus the periodic cooldown.
    /// Returns the time spent asleep.
    pub fn pace(&mut self, step: usize) -> Duration {
        let pause = self.scheduled_pause(step);
        if pause.is_zero() {
            return Duration::ZERO;
        }
        std::thread::sleep(pause);
        self.paused_total += pause;
        pause
    }

    /// Lines the loop should print now, drained once. Empty on almost every step.
    pub fn drain_notices(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notices)
    }

    /// Duty the operator asked for, in percent.
    pub fn duty_percent(&self) -> f32 {
        (self.requested_duty * 100.0) as f32
    }

    /// Duty `pace` is using right now, in percent: the requested value, less any drift step.
    pub fn effective_duty_percent(&self) -> f32 {
        (self.effective_duty * 100.0) as f32
    }

    pub fn burst_ms(&self) -> u64 {
        self.burst.as_millis() as u64
    }

    pub fn burst_gap_ms(&self) -> u64 {
        self.burst_gap.as_millis() as u64
    }

    /// Observations whose step time was above the burst limit.
    pub fn over_burst_steps(&self) -> usize {
        self.over_burst_steps
    }

    /// Observed steps, the denominator for `over_burst_steps`.
    pub fn observations(&self) -> usize {
        self.observations
    }

    pub fn ema_step_ms(&self) -> f64 {
        self.fast_ms.unwrap_or(0.0)
    }

    pub fn paused(&self) -> Duration {
        self.paused_total
    }

    pub fn slow_steps(&self) -> usize {
        self.slow_steps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(duty: f32, burst_ms: u64, burst_gap_ms: u64) -> ThrottleSpec {
        ThrottleSpec {
            duty_percent: duty,
            burst_ms,
            burst_gap_ms,
            ..Default::default()
        }
    }

    fn ms(d: Duration) -> f64 {
        d.as_secs_f64() * 1000.0
    }

    /// Feed `count` observations of a linearly changing step time: a real downclock keeps
    /// getting slower, a recovering card keeps getting faster. A constant step time would only
    /// let the two EMAs converge and reset the streak, which is not what either phase looks like.
    fn ramp(t: &mut Throttle, from_ms: f64, step_ms: f64, count: usize) {
        let mut sample = from_ms;
        for _ in 0..count {
            sample += step_ms;
            t.observe_step(Duration::from_secs_f64(sample / 1000.0));
        }
    }

    #[test]
    fn pause_at_half_duty_is_the_step_time() {
        // duty 50: a 100 ms step occupies a 200 ms period, so 100 ms of it is idle.
        let mut t = Throttle::new(spec(50.0, 0, 0));
        t.observe_step(Duration::from_millis(100));
        let pause = t.pause_for(1);
        assert!((ms(pause) - 100.0).abs() < 0.5, "pause was {} ms", ms(pause));
    }

    #[test]
    fn over_burst_step_adds_the_gap_once() {
        let mut t = Throttle::new(spec(50.0, 250, 40));
        t.observe_step(Duration::from_millis(800));
        assert_eq!(t.over_burst_steps(), 1);
        // 800 ms at duty 50 is an 800 ms pause, plus the configured gap.
        let first = t.pause_for(1);
        assert!((ms(first) - 840.0).abs() < 0.5, "pause was {} ms", ms(first));
        // The gap is one-shot: the next step pays only the duty budget.
        let second = t.pause_for(2);
        assert!((ms(second) - 800.0).abs() < 0.5, "pause was {} ms", ms(second));
    }

    #[test]
    fn burst_advice_is_printed_once_and_spells_out_the_split() {
        let mut t = Throttle::new(ThrottleSpec {
            batch_size: 16,
            ..spec(50.0, 250, 0)
        });
        t.observe_step(Duration::from_millis(800));
        let notices = t.drain_notices();
        assert_eq!(notices.len(), 1, "notices: {notices:?}");
        let line = &notices[0];
        assert!(line.contains("--accum 4"), "line: {line}");
        assert!(line.contains("--batch-size 4"), "line: {line}");
        assert!(line.contains("3.2x"), "line: {line}");
        // A second over-limit step is counted but not repeated on the console.
        t.observe_step(Duration::from_millis(800));
        assert!(t.drain_notices().is_empty());
        assert_eq!(t.over_burst_steps(), 2);
    }

    #[test]
    fn drift_lowers_the_duty_after_ten_observations_and_stops_at_the_floor() {
        let mut t = Throttle::new(spec(85.0, 0, 0));
        t.observe_step(Duration::from_millis(600));
        assert_eq!(t.effective_duty_percent() as i32, 85);

        // A real downclock keeps sliding: 20 ms more per observation. A constant step time would
        // only let the slow EMA converge on the fast one, and the streak would reset itself.
        ramp(&mut t, 1000.0, 20.0, 10);
        assert!(
            (t.effective_duty_percent() - 85.0).abs() < 0.01,
            "nine drifting observations must not move the duty: {}",
            t.effective_duty_percent()
        );
        ramp(&mut t, 1200.0, 20.0, 1);
        assert!((t.effective_duty_percent() - 80.0).abs() < 0.01, "{}", t.effective_duty_percent());
        assert_eq!(t.duty_percent() as i32, 85, "the requested duty must not move");
        let notices = t.drain_notices();
        assert_eq!(notices.len(), 1, "notices: {notices:?}");
        assert!(notices[0].contains("-> 80%"), "line: {}", notices[0]);

        // Keep hammering: the floor is 50% (seven drops from 85), and it never goes below it.
        ramp(&mut t, 1220.0, 20.0, 200);
        assert!((t.effective_duty_percent() - 50.0).abs() < 0.01, "{}", t.effective_duty_percent());
        t.drain_notices();
        ramp(&mut t, 5220.0, 20.0, 200);
        assert!((t.effective_duty_percent() - 50.0).abs() < 0.01, "{}", t.effective_duty_percent());
        assert!(t.drain_notices().is_empty(), "a clamped duty must not repeat the line");
    }

    #[test]
    fn calm_steps_climb_back_after_fifty_observations_and_not_above_the_request() {
        let mut t = Throttle::new(spec(85.0, 0, 0));
        t.observe_step(Duration::from_millis(600));
        // One drop first, so there is room to climb back into.
        ramp(&mut t, 1000.0, 20.0, 11);
        assert!((t.effective_duty_percent() - 80.0).abs() < 0.01, "{}", t.effective_duty_percent());
        t.drain_notices();

        // The card recovers: 300 ms steps. The slow EMA is still ~700 ms and needs its own decay
        // before the ratio reads as calm, so the streak only starts a few observations in.
        for _ in 0..120 {
            t.observe_step(Duration::from_millis(300));
        }
        assert!((t.effective_duty_percent() - 85.0).abs() < 0.01, "{}", t.effective_duty_percent());
        let notices = t.drain_notices();
        assert!(notices.iter().any(|n| n.contains("-> 85%")), "notices: {notices:?}");

        // The requested duty is the ceiling, however calm the card stays.
        for _ in 0..500 {
            t.observe_step(Duration::from_millis(300));
        }
        assert!((t.effective_duty_percent() - 85.0).abs() < 0.01, "{}", t.effective_duty_percent());
        assert!(t.drain_notices().is_empty(), "a duty already at the ceiling must not print");
    }

    #[test]
    fn one_sleep_never_exceeds_the_cap() {
        // 50 ms step, but 5 s of requested fixed delay: the cap is max(2 s, 10 x 50 ms) = 2 s.
        let mut t = Throttle::new(ThrottleSpec {
            step_delay_ms: 5000,
            ..spec(50.0, 0, 0)
        });
        t.observe_step(Duration::from_millis(50));
        assert_eq!(t.sleep_cap(), Duration::from_secs(2));
        let ideal = t.pause_for(1);
        assert!((ms(ideal) - 5050.0).abs() < 0.5, "ideal was {} ms", ms(ideal));
        let capped = t.scheduled_pause(1);
        assert_eq!(capped, Duration::from_secs(2));

        // With a long step the cap follows the step: 10 x 500 ms beats the 2 s floor.
        let mut slow = Throttle::new(spec(100.0, 0, 0));
        slow.observe_step(Duration::from_millis(500));
        assert_eq!(slow.sleep_cap(), Duration::from_secs(5));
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
