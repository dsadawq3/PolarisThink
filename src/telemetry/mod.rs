use crate::cli::ProgressStyle;
use crate::vulkan::PolarisDeviceInfo;
use colored::*;
use serde::Serialize;
use std::fs::OpenOptions;
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Version of the metrics JSONL row.
///
/// Append a key and bump this; never rename or drop one. The readers
/// (`experiments/report.py`, and `ab_report.py` which forwards to it) look rows up by key, so a
/// renamed key turns into a silently missing metric rather than an error. Version 2 appended
/// `loss_delta`, `grad_norm` and `tokens_seen`; version 4 appended `loop`.
pub const SCHEMA_VERSION: u32 = 4;

/// The looped model's per-step evidence, written as the `loop` object of a metrics row.
///
/// The recipe is explicit that the LM loss does not reveal gate collapse while it happens: a
/// run whose gates have all slid to `sigmoid(-4) = 0.02` trains one pass and reports the loss of
/// one pass, and no loss column can tell that from a healthy deeper model. These three numbers
/// per pass can, which is why they are logged on every logged step rather than on request.
#[derive(Debug, Serialize, Clone)]
pub struct LoopMetrics {
    /// Block applications per token (`T`).
    pub passes: usize,
    /// `[pass] -> (w, alpha_attn, alpha_ff)` of the last block: what the last block's pass
    /// actually multiplied its residuals by, and the injection weight it used.
    pub gates: Vec<LoopGateRow>,
    /// `[layer][pass]` of the same, for a model with more than one block.
    pub layer_gates: Vec<Vec<LoopGateRow>>,
    /// `[pass] -> nats`: the loss read at each pass's own output of the last block, mean over the
    /// micro-batches of the step. This is the number the recipe's claim is about (the later
    /// passes finishing below the first with the injection on, above it without).
    pub pass_loss: Vec<f32>,
    /// The smallest gate or injection weight anywhere in the model at this step. A run that
    /// keeps this above ~0.3 is using its passes; one that does not has learned to skip them.
    pub min_gate: f32,
}

/// One pass's `(w, alpha_attn, alpha_ff)`, named so the JSON row reads without a legend.
#[derive(Debug, Serialize, Clone, Copy)]
pub struct LoopGateRow {
    pub w: f32,
    pub alpha_attn: f32,
    pub alpha_ff: f32,
}

/// One row of the metrics JSONL file, exactly one per logged optimizer step.
///
/// # Schema contract
///
/// This struct is the on-disk schema: the field names are the JSON keys, written as one object
/// per line by `log_step`. `schema` carries [`SCHEMA_VERSION`]. A row describes the whole
/// accumulated group (all `micro_batches` of one optimizer step), not a single micro-batch.
///
/// | key | unit | meaning |
/// |---|---|---|
/// | `schema` | int | [`SCHEMA_VERSION`] of this row |
/// | `step` | 1-based index | optimizer step the row reports |
/// | `total_steps` | steps | planned length of the run (`--max-steps`) |
/// | `loss` | nats | mean cross-entropy over the micro-batches of this step |
/// | `loss_delta` | nats | this row's `loss` minus the previous row's `loss`; `0.0` on the first row |
/// | `perplexity` | - | `exp(loss)`; `inf` once `loss >= 20` instead of overflowing `f32` |
/// | `learning_rate` | - | learning rate applied at this step |
/// | `grad_norm` | - | L2 norm of every gradient summed over the whole group, **before** clipping |
/// | `tokens_seen` | tokens | cumulative tokens the weights have consumed, resumed runs included |
/// | `tokens_per_second` | tokens/s | tokens of the group divided by the wall time of the period |
/// | `tflops` | TFLOP/s | `6 * parameters * tokens / period`, the usual fwd+bwd estimate |
/// | `vram_mb` | MiB | resident device memory at the step |
/// | `step_duration_ms` | ms/step | wall time of the period divided by the steps in it |
/// | `elapsed_seconds` | s | wall time since the logger was created |
/// | `paused_ms` | ms | part of the period spent paused by `--gpu-duty` pacing |
/// | `busy_ms` | ms | the rest of the same period; `paused_ms + busy_ms` is the period |
///
/// `paused_ms` and `busy_ms` are per logged period (not running totals), and their sum is
/// exactly the window `tokens_per_second` and `tflops` were measured over, which is what tells
/// a duty-cycled run from a slow one. `grad_norm` is the pre-clip norm, so a run that relies on
/// clipping shows it: the optimizer then scales every gradient by `max_grad_norm / grad_norm`.
#[derive(Debug, Serialize, Clone)]
pub struct StepMetrics {
    pub schema: u32,
    pub step: usize,
    pub total_steps: usize,
    pub loss: f32,
    pub loss_delta: f32,
    pub perplexity: f32,
    pub learning_rate: f32,
    pub grad_norm: f32,
    pub tokens_seen: u64,
    pub tokens_per_second: f64,
    pub tflops: f64,
    pub vram_mb: f64,
    pub step_duration_ms: f64,
    pub elapsed_seconds: f64,
    /// Answer accuracy on the frozen training probe, percent. Null until an evaluation ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acc_train: Option<f32>,
    /// Answer accuracy on the held-out split, percent
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acc_answer: Option<f32>,
    /// Answer accuracy on the anti-shortcut split, percent
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acc_anti: Option<f32>,
    /// acc_answer - acc_anti: how much of the score the easy solution explains
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acc_gap: Option<f32>,
    /// Wall-clock totals for the logged period, so `paused_ms + busy_ms` is exactly the window
    /// `tokens_per_second` and `tflops` were measured over. Pausing is decided by --gpu-duty
    /// pacing, not by the GPU, and the difference is what tells a throttled run from a slow one.
    pub paused_ms: f64,
    pub busy_ms: f64,
    /// Looped depth only: the gates and the per-pass losses. Absent for a dense run, so a dense
    /// row stays byte-identical to the row it always was.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loop_metrics: Option<LoopMetrics>,
}

/// The three numbers that separate a model that learned the task from one that learned the
/// shortcut: accuracy on a training slice, on the held-out split, and on the split the cheap
/// solution cannot serve. All three in percent, all three answer-span only.
#[derive(Debug, Clone, Copy)]
pub struct Accuracies {
    pub train: f32,
    pub answer: f32,
    pub anti: f32,
}

impl Accuracies {
    pub fn gap(&self) -> f32 {
        self.answer - self.anti
    }
}

pub struct TelemetryLogger {
    start_time: Instant,
    last_step_time: Instant,
    last_logged_step: usize,
    log_file_path: Option<PathBuf>,
    moving_avg_step_duration: Option<Duration>,
    param_count: usize,
    batch_size: usize,
    seq_len: usize,
    /// Micro-batches one optimizer step consumes, so a row's token and FLOP counts cover the
    /// whole accumulated group instead of a single micro-batch
    micro_batches: usize,
    /// Answer accuracies of the most recent evaluation, carried into every row until the next
    /// one. `None` on a run that does not evaluate accuracy at all.
    accuracies: Option<Accuracies>,
    /// The loop's row for this step: set right before the row is written and cleared after, so
    /// it can never be carried into a step whose gates were not measured.
    loop_metrics: Option<LoopMetrics>,
    /// Console mode the operator asked for; `effective_progress` downgrades it for a pipe
    progress: ProgressStyle,
    /// Whether stdout is a terminal. A redirected stdout must never receive carriage returns:
    /// the log file would carry one long broken line instead of one line per logged step.
    stdout_is_terminal: bool,
    /// A rewritten line is on screen and has not been terminated yet
    line_open: bool,
    /// Previous `progress` call's clock, token count and step count. Kept apart from the
    /// `log_step` period so a per-step line does not shorten the window a row is averaged over.
    progress_last_time: Instant,
    progress_last_tokens: u64,
    progress_steps: usize,
    /// Realized duty cycle of the last steps, smoothed: measuring one step is too noisy for a
    /// number the operator reads at a glance.
    duty_ema: Option<f64>,
    /// The last loss that was read back, and its change against the one before it. The console
    /// reuses both between reads instead of stalling the queue for a fresher number.
    last_logged_loss: Option<f32>,
    last_loss_delta: f32,
}

impl TelemetryLogger {
    pub fn new(
        param_count: usize,
        batch_size: usize,
        seq_len: usize,
        log_file: Option<PathBuf>,
    ) -> Self {
        let now = Instant::now();
        Self {
            start_time: now,
            last_step_time: now,
            last_logged_step: 0,
            log_file_path: log_file,
            moving_avg_step_duration: None,
            param_count,
            batch_size,
            seq_len,
            micro_batches: 1,
            accuracies: None,
            loop_metrics: None,
            progress: ProgressStyle::Milestones,
            stdout_is_terminal: std::io::stdout().is_terminal(),
            line_open: false,
            progress_last_time: now,
            progress_last_tokens: 0,
            progress_steps: 0,
            duty_ema: None,
            last_logged_loss: None,
            last_loss_delta: 0.0,
        }
    }

    /// Tells the logger how many micro-batches one optimizer step consumes. One row then stands
    /// for the whole accumulated group, which is what its token rate and TFLOPs describe.
    pub fn set_micro_batches(&mut self, micro_batches: usize) {
        self.micro_batches = micro_batches.max(1);
    }

    pub fn set_progress(&mut self, style: ProgressStyle) {
        self.progress = style;
    }

    /// `false` when the per-step line was asked for but stdout is not a terminal: the caller
    /// says so once instead of letting the operator wonder why the display is missing.
    pub fn progress_is_terminal(&self) -> bool {
        self.stdout_is_terminal
    }

    /// `steps` needs a cursor to rewrite; everywhere else, and on a pipe, the historical table
    /// is what the run prints.
    fn effective_progress(&self) -> ProgressStyle {
        match self.progress {
            ProgressStyle::Steps if !self.stdout_is_terminal => ProgressStyle::Milestones,
            style => style,
        }
    }

    pub fn print_device_banner(&self, info: &PolarisDeviceInfo) {
        println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
        println!("  {}  {}", "⚡ POLARISTHINK LLM ENGINE".yellow().bold(), "[VULKAN COMPUTE / GCN 4.0]".green().bold());
        println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
        println!("  {:<24} : {}", "Hardware Adapter".white(), info.name.bright_green().bold());
        println!("  {:<24} : 0x{:04X} : 0x{:04X} ({})", "Vendor / Device ID".white(), info.vendor_id, info.device_id, if info.is_polaris { "AMD Polaris 10/20 / Ellesmere".green() } else { "Generic GPU".yellow() });
        println!("  {:<24} : {:?}", "Compute Backend".white(), info.backend);
        println!("  {:<24} : {}", "Driver Build".white(), info.driver_info.cyan());
        println!("  {:<24} : {} CUs ({} Stream Processors)", "Polaris Architecture".white(), info.compute_units.to_string().bright_yellow().bold(), (info.compute_units * 64).to_string().bright_yellow().bold());
        println!("  {:<24} : {} threads lockstep", "Native Wavefront Size".white(), info.wavefront_size.to_string().bright_magenta().bold());
        println!("  {:<24} : {} KiB per Compute Unit (32 banks, 4 bytes/bank)", "Local Data Share (LDS)".white(), (info.lds_per_cu_bytes / 1024).to_string().cyan());
        println!("  {:<24} : {:.2} TFLOPS Single-Precision (FP32)", "Theoretical Peak FP32".white(), info.peak_fp32_tflops);
        println!("  {:<24} : {:?} (256-bit GDDR5 memory bus)", "Device Type".white(), info.device_type);
        println!("{}", "──────────────────────────────────────────────────────────────────────────────────".cyan());
        println!("  {:<24} : {} parameters ({:.2} M)", "Active Model Parameters".white(), self.param_count.to_string().green().bold(), self.param_count as f64 / 1e6);
        println!("  {:<24} : Batch: {} | Context: {} tokens ({} tokens/batch)", "Workload Batch Setup".white(), self.batch_size, self.seq_len, self.batch_size * self.seq_len);
        println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
        println!();
    }

    pub fn print_table_header(&self) {
        match self.effective_progress() {
            // A redirected `steps` run and a `milestones` run both print rows, so both want
            // the header; the in-place line explains itself and needs none.
            ProgressStyle::Steps => {}
            ProgressStyle::Off => {}
            ProgressStyle::Milestones => {
                println!(
                    "{:<8} {:<10} {:<10} {:<12} {:<10} {:<11} {:<10} {:<10}",
                    "STEP".yellow().bold(),
                    "LOSS".bright_red().bold(),
                    "PPL".bright_cyan().bold(),
                    "TOKENS/S".bright_green().bold(),
                    "TFLOPS".bright_yellow().bold(),
                    "VRAM (MB)".magenta().bold(),
                    "ELAPSED".blue().bold(),
                    "ETA".white().bold()
                );
                println!("{}", "────────────────────────────────────────────────────────────────────────────────────────".bright_black());
            }
        }
    }

    /// Times the period since the previous call, prints the console line and, when a log file
    /// is configured, appends one [`StepMetrics`] object as a JSONL line.
    ///
    /// `grad_norm` is the pre-clip global gradient norm and `tokens_seen` the cumulative token
    /// count of the run; both are read back by the trainer on logged steps only.
    /// Records the accuracies of the evaluation that just ran; every following row repeats them
    /// until the next one, so a row always describes the model of that step.
    pub fn set_accuracies(&mut self, accuracies: Accuracies) {
        self.accuracies = Some(accuracies);
    }

    /// The looped depth row of the step about to be logged. Taken by `log_step`, so a step that
    /// does not measure the gates cannot report the previous step's.
    pub fn set_loop_metrics(&mut self, metrics: LoopMetrics) {
        self.loop_metrics = Some(metrics);
    }

    pub fn log_step(
        &mut self,
        step: usize,
        total_steps: usize,
        loss: f32,
        lr: f32,
        vram_mb: f64,
        paused: Duration,
        grad_norm: f32,
        tokens_seen: u64,
    ) -> StepMetrics {
        let now = Instant::now();
        let period_duration = now.duration_since(self.last_step_time);
        self.last_step_time = now;

        // A pause can only have happened inside the period; clamping keeps a caller that hands
        // over a longer span than the period from underflowing the subtraction below.
        let period_paused = paused.min(period_duration);
        let period_busy = period_duration - period_paused;

        let steps_in_period = (step - self.last_logged_step).max(1);
        self.last_logged_step = step;

        let step_duration = period_duration.div_f64(steps_in_period as f64);

        // Exponential moving average for smooth ETA
        self.moving_avg_step_duration = Some(match self.moving_avg_step_duration {
            None => step_duration,
            Some(prev) => prev.mul_f64(0.8) + step_duration.mul_f64(0.2),
        });

        let period_secs = period_duration.as_secs_f64().max(1e-6);
        let tokens_in_period =
            (steps_in_period * self.micro_batches * self.batch_size * self.seq_len) as f64;
        let tokens_per_sec = tokens_in_period / period_secs;

        // Standard Transformer FP32 compute estimate:
        // Forward + Backward pass = ~6 FLOPs per parameter per token
        let flops_in_period = 6.0 * (self.param_count as f64) * tokens_in_period;
        let tflops = (flops_in_period / period_secs) / 1e12;

        let perplexity = if loss < 20.0 { loss.exp() } else { f32::INFINITY };
        let elapsed = now.duration_since(self.start_time);

        // Against the previous row, not the previous step: a row is one logged group, so the
        // difference is the same window the two losses were averaged over.
        let loss_delta = self.last_logged_loss.map_or(0.0, |prev| loss - prev);
        self.last_logged_loss = Some(loss);
        self.last_loss_delta = loss_delta;

        let remaining_steps = total_steps.saturating_sub(step);
        let eta_str = if let Some(avg_dur) = self.moving_avg_step_duration {
            let eta_dur = avg_dur * (remaining_steps as u32);
            format_duration(eta_dur)
        } else {
            "--:--:--".to_string()
        };

        let metrics = StepMetrics {
            schema: SCHEMA_VERSION,
            step,
            total_steps,
            loss,
            loss_delta,
            perplexity,
            learning_rate: lr,
            grad_norm,
            tokens_seen,
            tokens_per_second: tokens_per_sec,
            tflops,
            vram_mb,
            step_duration_ms: step_duration.as_secs_f64() * 1000.0,
            elapsed_seconds: elapsed.as_secs_f64(),
            paused_ms: period_paused.as_secs_f64() * 1000.0,
            busy_ms: period_busy.as_secs_f64() * 1000.0,
            acc_train: self.accuracies.map(|a| a.train),
            acc_answer: self.accuracies.map(|a| a.answer),
            acc_anti: self.accuracies.map(|a| a.anti),
            acc_gap: self.accuracies.map(|a| a.gap()),
            loop_metrics: self.loop_metrics.take(),
        };

        // Live Console Print with ANSI-safe width padding
        if self.effective_progress() == ProgressStyle::Milestones {
            println!(
                "{:<8} {} {} {} {} {} {} {}",
                format!("{}/{}", step, total_steps).white().bold(),
                format!("{:<10.4}", loss).bright_red(),
                format!("{:<10.2}", perplexity).bright_cyan(),
                format!("{:<12.1}", tokens_per_sec).bright_green(),
                format!("{:<10.3}", tflops).bright_yellow(),
                format!("{:<11.1}", vram_mb).magenta(),
                format!("{:<10}", format_duration(elapsed)).blue(),
                format!("{:<10}", eta_str).white()
            );
        }

        // JSONL file write
        if let Some(ref path) = self.log_file_path {
            if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
                if let Ok(json_line) = serde_json::to_string(&metrics) {
                    let _ = writeln!(file, "{}", json_line);
                }
            }
        }

        metrics
    }

    /// One rewritten console line per optimizer step, for `--progress steps`.
    ///
    /// `measured_loss` is `Some` only on the steps the trainer actually read the loss scalar
    /// back; on the others the last value is shown behind a `~`, because stalling the queue for
    /// four bytes on every step would cost more than the line is worth.
    pub fn progress(
        &mut self,
        step: usize,
        total_steps: usize,
        lr: f32,
        tokens_seen: u64,
        measured_loss: Option<f32>,
        paused: Duration,
    ) {
        if self.effective_progress() != ProgressStyle::Steps {
            return;
        }
        let now = Instant::now();
        let period = now.duration_since(self.progress_last_time).as_secs_f64().max(1e-6);
        self.progress_last_time = now;
        self.progress_steps += 1;

        // Realized duty of this step: the wall clock it occupied against the wall clock it
        // would have occupied without the pacing sleep. A number under the requested duty is
        // the honest sign that the host, not the GPU, is setting the pace.
        let busy = (period - paused.as_secs_f64().min(period)).max(0.0);
        let duty = busy / period * 100.0;
        self.duty_ema = Some(match self.duty_ema {
            None => duty,
            Some(prev) => prev * 0.8 + duty * 0.2,
        });

        let tokens = tokens_seen.saturating_sub(self.progress_last_tokens);
        self.progress_last_tokens = tokens_seen;
        let tokens_per_sec = tokens as f64 / period;

        let elapsed = now.duration_since(self.start_time);
        let per_step = elapsed.as_secs_f64() / self.progress_steps as f64;
        // Clamped before `Duration::from_secs_f64`, which panics outside its range: a wild ETA
        // is not worth killing a run over.
        let eta_secs = (per_step * total_steps.saturating_sub(step) as f64).clamp(0.0, 1.0e9);
        let eta = Duration::from_secs_f64(eta_secs);

        let percent = if total_steps == 0 {
            0.0
        } else {
            step as f64 / total_steps as f64 * 100.0
        };
        // `~` marks a value carried over from the last logged step; the fresh read of a logged
        // step drops it.
        let loss_text = match measured_loss {
            Some(value) => format!("{value:.4}"),
            None => match self.last_logged_loss {
                Some(previous) => format!("~{previous:.4}"),
                None => "--".to_string(),
            },
        };

        // Pad before colouring: ANSI escapes count as characters to `format!`, so padding a
        // coloured string would shift every column after it.
        let step_col = format!("{:<7}", format!("{step}/{total_steps}")).white().bold();
        let loss_col = format!("{loss_text:<9}").bright_red();
        let delta_col = format!("{:<9}", format!("{:.4}", self.last_loss_delta)).bright_cyan();
        let line = format!(
            "step {} {:>5.1}%  loss {} Δ{} lr {:<9.2e} {:>7.0} tok/s  duty {:>3.0}%  ETA {:<8}",
            step_col,
            percent,
            loss_col,
            delta_col,
            lr,
            tokens_per_sec.max(0.0),
            self.duty_ema.unwrap_or(100.0),
            format_duration(eta),
        );

        // `\r` returns the cursor, the erase sequence drops whatever the previous, longer line
        // left behind. Both are safe here: this branch only runs on a terminal.
        print!("\r{line}\x1b[K");
        let _ = std::io::stdout().flush();
        self.line_open = true;
    }

    /// Terminates the rewritten line so an ordinary `println!` can land on its own line.
    /// Call it before every message the loop prints while a progress line is on screen.
    pub fn break_progress_line(&mut self) {
        if self.line_open {
            println!();
            self.line_open = false;
        }
    }

    /// Same as [`Self::break_progress_line`], spelled for the end of the run.
    pub fn finish_progress(&mut self) {
        self.break_progress_line();
    }
}

fn format_duration(dur: Duration) -> String {
    let total_secs = dur.as_secs();
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if hours > 0 {
        format!("{:02}:{:02}:{:02}", hours, mins, secs)
    } else {
        format!("{:02}:{:02}", mins, secs)
    }
}
