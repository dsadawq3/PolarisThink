//! What a step costs in wall clock, printed next to what its kernels cost in GPU time.
//!
//! `--profile-step` sums the timestamp pair of every compute pass, which answers "how long do
//! the kernels run". It does not answer "what does a step cost", because a step is not a pass:
//! the host loads a batch, records a command buffer, submits it, waits for the device at a sink,
//! maps scalars back and sleeps out the duty budget. Those phases are timed here, in the same
//! run as the pass sum they are printed under, so the two tables can be read together.
//!
//! # The window
//!
//! The device is only waited on at a sink (`SINK_EVERY_STEPS`), so a budget over an arbitrary
//! run of steps would charge several steps' GPU work to the wall clock of whichever step the
//! wait landed on. The window is therefore the sink interval that contains the profile step: it
//! opens at the step after one sink and closes on the next. A step's wall clock is measured from
//! `begin` of that step to `begin` of the next one, which is exactly the period the operator
//! waits through, readbacks, guard arithmetic and the progress row included.
//!
//! The block is printed at the first step *after* the window, because that is the first moment
//! at which the last step of the window has a complete wall clock; a window that ends with the
//! last step of the run is closed and printed on the way out of the loop.
//!
//! # Reading the two together
//!
//! The wall clock is `batch load + host encode + submit + readback + sleep + the rest`, and the
//! rest is either a device wait (the GPU is the limiter) or host code that touches no queue.
//! When `device wait` is a large part of the step, the GPU is the limiter, the step's wall clock
//! is the queue's own time, and `wall - gpu pass times` is what the pass boundaries cost. When
//! `device wait` is near zero the host is the limiter, and the host columns are the ones to fix.

use std::time::{Duration, Instant};

/// The wall-clock phases a step is split into. Every variant has exactly one instrumented call
/// site in `train_loop.rs`, and each site starts its own `Instant` immediately before the work.
#[derive(Clone, Copy)]
pub enum Phase {
    /// Taking the next batch out of the corpus and handing it to the queue. The two
    /// `write_buffer` calls are host copies into staging memory, so they belong to the load.
    BatchLoad,
    /// Recording the step's forward and backward passes into a `CommandEncoder`.
    Encode,
    /// Recording the optimizer pass of the same encoder: `step_optimizer` writes 40 uniform
    /// buffers from the host and then records the grad-norm and AdamW passes.
    OptimizerEncode,
    /// `Queue::submit`, including `CommandEncoder::finish`.
    Submit,
    /// `Device::poll(Maintain::Wait)` at a sink: the device draining the submitted window.
    DeviceWait,
    /// Mapping `grad_sq` and `loss_scalar` back to the host. `Engine::read_buffer` submits the
    /// copy and then waits for the device, so on a step that is not a sink this is also a drain
    /// of the whole queue, which is what makes `--log-every` a scheduling parameter.
    Readback,
    /// The profiler's own readback and table, which maps the timestamp buffer and waits for it.
    ProfileReadback,
    /// The duty-cycle sleep.
    Sleep,
}

/// Every phase, in print order, which is also the index its timer accumulates under.
const PHASES: [Phase; 8] = [
    Phase::BatchLoad,
    Phase::Encode,
    Phase::OptimizerEncode,
    Phase::Submit,
    Phase::DeviceWait,
    Phase::Readback,
    Phase::ProfileReadback,
    Phase::Sleep,
];

impl Phase {
    fn index(self) -> usize {
        self as usize
    }

    /// The name printed in the budget, in the wording `train_loop.rs` uses for the same work.
    fn label(self) -> &'static str {
        match self {
            Phase::BatchLoad => "batch load + upload",
            Phase::Encode => "host encode, fwd+bwd",
            Phase::OptimizerEncode => "host encode, optimizer",
            Phase::Submit => "submit",
            Phase::DeviceWait => "device wait at the sink",
            Phase::Readback => "readback + its drain",
            Phase::ProfileReadback => "readback (profile table)",
            Phase::Sleep => "pacing sleep",
        }
    }
}

/// Accumulates one sink window of wall-clock phases, then prints them against the pass sum the
/// GPU profiler measured inside the same window.
pub struct StepBudget {
    enabled: bool,
    /// First and last step of the window, inclusive. `end` is a sink step by construction.
    start: usize,
    end: usize,
    /// True while the loop is inside the window; every `record` is a no-op outside it.
    open: bool,
    /// Start of the step that is currently open, if any.
    open_since: Option<Instant>,
    /// Wall clock of every closed step of the window, in step order.
    step_walls: Vec<(usize, Duration)>,
    phases: [Duration; 8],
    /// Pass sum and pass count of the profiled step, once its table has been read.
    pass_ms: Option<f64>,
    pass_count: usize,
    pass_step: usize,
    /// Set when the window is complete and the block still has to be printed.
    ready: bool,
}

impl StepBudget {
    /// Opens a budget for the sink window that contains `profile_step`. A run without
    /// `--profile-step`, or one whose profile step lies outside the steps that run, gets a
    /// disabled budget that records nothing and prints nothing.
    pub fn new(
        first_step: usize,
        profile_step: Option<usize>,
        max_steps: usize,
        sink_every: usize,
    ) -> Self {
        let mut budget = Self {
            enabled: false,
            start: 0,
            end: 0,
            open: false,
            open_since: None,
            step_walls: Vec::new(),
            phases: [Duration::ZERO; 8],
            pass_ms: None,
            pass_count: 0,
            pass_step: 0,
            ready: false,
        };
        let Some(profile_step) = profile_step else {
            return budget;
        };
        if sink_every == 0 || profile_step > max_steps || profile_step < first_step {
            return budget;
        }
        // The sink that closes the window is the first multiple of `sink_every` at or after the
        // profile step; the loop also waits on the last step of the run, so that one closes a
        // window too. The window opens on the step after the previous sink.
        let end = profile_step
            .div_ceil(sink_every)
            .saturating_mul(sink_every)
            .min(max_steps);
        let start = end
            .saturating_sub(sink_every)
            .saturating_add(1)
            .max(first_step)
            .min(end);
        budget.enabled = true;
        budget.start = start;
        budget.end = end;
        budget
    }

    /// Starts the clock of `step` and closes the one before it. Called once per step, before the
    /// micro-batch loop; the previous step is closed here because its readback, guard arithmetic
    /// and progress row are part of its wall clock and all happen before this point.
    #[inline]
    pub fn begin(&mut self, step: usize) {
        if self.open {
            if let Some(since) = self.open_since.take() {
                self.step_walls.push((step.saturating_sub(1), since.elapsed()));
            }
            self.open = false;
            if step > self.end {
                self.ready = true;
            }
        }
        if self.enabled && step >= self.start && step <= self.end {
            self.open = true;
            self.open_since = Some(Instant::now());
        }
    }

    /// Adds the time since `since` to `phase`. A no-op outside the window, so an uninstrumented
    /// run pays one branch per call site and nothing else.
    #[inline]
    pub fn record(&mut self, phase: Phase, since: Instant) {
        if self.open {
            self.phases[phase.index()] += since.elapsed();
        }
    }

    /// Adds a duration the caller already has, for a phase that returns its own time instead of
    /// leaving it in a clock: the pacing sleep knows exactly how long it slept.
    #[inline]
    pub fn record_slept(&mut self, slept: Duration) {
        if self.open {
            self.phases[Phase::Sleep.index()] += slept;
        }
    }

    /// Hands over the pass sum the GPU profiler measured for `step`. Only the profiled step has
    /// one; it is a per-step figure, so it is comparable with the window's per-step mean.
    pub fn set_pass_sum(&mut self, step: usize, ms: f64, passes: usize) {
        if self.enabled {
            self.pass_step = step;
            self.pass_ms = Some(ms);
            self.pass_count = passes;
        }
    }

    /// Closes the window on the way out of the loop, for a run whose window ends with its last
    /// step and therefore never reaches the next `begin`.
    pub fn finish(&mut self) {
        if let Some(since) = self.open_since.take() {
            self.step_walls.push((self.end, since.elapsed()));
            self.open = false;
            self.ready = true;
        }
    }

    /// True once, when the window is complete: the caller prints the block and the flag clears.
    pub fn take_ready(&mut self) -> bool {
        std::mem::take(&mut self.ready)
    }

    /// Prints the wall clock of a step split into the phases above, the wall clock of every step
    /// of the window, and the pass sum of the profiled step beside them.
    pub fn print(&self) {
        let Some(mean) = self.mean_wall_ms() else {
            return;
        };
        println!();
        println!(
            "  ┌─── STEP BUDGET, steps {}-{} ({} steps, {:.2} ms of wall clock each) ───",
            self.start,
            self.end,
            self.step_walls.len(),
            mean
        );
        let mut accounted = Duration::ZERO;
        for phase in PHASES {
            let total = self.phases[phase.index()];
            accounted += total;
            let ms = self.per_step_ms(total);
            println!(
                "  │ {:<30} {:>8.2} ms  {:>5.1}%  total {:.1} ms",
                phase.label(),
                ms,
                ms / mean * 100.0,
                total.as_secs_f64() * 1000.0
            );
        }
        // Host code that touches no queue: the guard's arithmetic, the telemetry row, the
        // progress line, the checkpoint bookkeeping.
        let unaccounted = mean - self.per_step_ms(accounted);
        println!(
            "  │ {:<30} {:>8.2} ms  {:>5.1}%",
            "unaccounted (host, no queue)",
            unaccounted,
            unaccounted / mean * 100.0
        );
        match self.pass_ms {
            Some(pass_ms) => {
                let passes = self.pass_count.max(1) as f64;
                println!(
                    "  │ {:<30} {:>8.2} ms  {:>5.1}%  step {}, {} passes, {:.3} ms each",
                    "gpu pass times",
                    pass_ms,
                    pass_ms / mean * 100.0,
                    self.pass_step,
                    self.pass_count,
                    pass_ms / passes
                );
                println!(
                    "  │ {:<30} {:>8.2} ms  {:>5.1}%  {:.1} us per pass boundary",
                    "wall - gpu pass times",
                    mean - pass_ms,
                    (mean - pass_ms) / mean * 100.0,
                    (mean - pass_ms) * 1000.0 / passes
                );
                println!(
                    "  └─── host spends {:.1} us recording each pass, {} passes in the step ───",
                    self.per_step_ms(
                        self.phases[Phase::Encode.index()]
                            + self.phases[Phase::OptimizerEncode.index()]
                    ) * 1000.0
                        / passes,
                    self.pass_count
                );
            }
            None => println!("  └─── gpu pass times: unavailable, no timestamp queries ───"),
        }
        // One line per step, so a step that carries the profiler, a log readback or a drain can
        // be told apart from a clean one instead of hiding inside the mean.
        let per_step: Vec<String> = self
            .step_walls
            .iter()
            .map(|(step, wall)| format!("{step}:{:.1}", wall.as_secs_f64() * 1000.0))
            .collect();
        println!("    per step, ms: {}", per_step.join("  "));
    }

    fn mean_wall_ms(&self) -> Option<f64> {
        if self.step_walls.is_empty() {
            return None;
        }
        let total: Duration = self.step_walls.iter().map(|(_, d)| *d).sum();
        Some(total.as_secs_f64() * 1000.0 / self.step_walls.len() as f64)
    }

    fn per_step_ms(&self, total: Duration) -> f64 {
        total.as_secs_f64() * 1000.0 / self.step_walls.len().max(1) as f64
    }
}
