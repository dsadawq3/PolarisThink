use crate::vulkan::PolarisDeviceInfo;
use colored::*;
use serde::Serialize;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Debug, Serialize, Clone)]
pub struct StepMetrics {
    pub step: usize,
    pub total_steps: usize,
    pub loss: f32,
    pub perplexity: f32,
    pub learning_rate: f32,
    pub tokens_per_second: f64,
    pub tflops: f64,
    pub vram_mb: f64,
    pub step_duration_ms: f64,
    pub elapsed_seconds: f64,
    /// Wall-clock totals for the logged period, so `paused_ms + busy_ms` is exactly the window
    /// `tokens_per_second` and `tflops` were measured over. Pausing is decided by --gpu-duty
    /// pacing, not by the GPU, and the difference is what tells a throttled run from a slow one.
    pub paused_ms: f64,
    pub busy_ms: f64,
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
        }
    }

    /// Tells the logger how many micro-batches one optimizer step consumes. One row then stands
    /// for the whole accumulated group, which is what its token rate and TFLOPs describe.
    pub fn set_micro_batches(&mut self, micro_batches: usize) {
        self.micro_batches = micro_batches.max(1);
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

    pub fn log_step(
        &mut self,
        step: usize,
        total_steps: usize,
        loss: f32,
        lr: f32,
        vram_mb: f64,
        paused: Duration,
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

        let remaining_steps = total_steps.saturating_sub(step);
        let eta_str = if let Some(avg_dur) = self.moving_avg_step_duration {
            let eta_dur = avg_dur * (remaining_steps as u32);
            format_duration(eta_dur)
        } else {
            "--:--:--".to_string()
        };

        let metrics = StepMetrics {
            step,
            total_steps,
            loss,
            perplexity,
            learning_rate: lr,
            tokens_per_second: tokens_per_sec,
            tflops,
            vram_mb,
            step_duration_ms: step_duration.as_secs_f64() * 1000.0,
            elapsed_seconds: elapsed.as_secs_f64(),
            paused_ms: period_paused.as_secs_f64() * 1000.0,
            busy_ms: period_busy.as_secs_f64() * 1000.0,
        };

        // Live Console Print with ANSI-safe width padding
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
