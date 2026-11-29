pub mod critic;

pub use critic::LexicalCritic;
// `inspect` reads a checkpoint without a trainer, but the save order must stay in one file:
// the layout helpers live here and are re-exported instead of duplicated in the command.
pub use checkpoint_format::{
    infer_vocab, TensorSlot, WeightLayout, MOMENTS_HEADER_BYTES, MOMENTS_MAGIC,
};

/// How many training steps may be submitted before the host blocks on the GPU. Each
/// submitted step pins over a hundred MB of host memory in wgpu until the device is
/// waited on, so this bounds peak commit at a few GB instead of letting it grow unbounded.
const SINK_EVERY_STEPS: usize = 8;

mod accuracy;
mod checkpoint;
mod checkpoint_format;
mod eval;
mod loop_metrics;
mod probe;
mod profile;
mod resume;
mod schedule;
mod train_loop;

use crate::data::{DataLoader, Tokenizer};
use crate::kernels::KernelRegistry;
use crate::nn::PolarisTransformer;
use crate::telemetry::TelemetryLogger;
use crate::vulkan::VulkanEngine;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub struct TrainingArgs {
    pub max_steps: usize,
    pub batch_size: usize,
    pub lr_max: f32,
    pub lr_min: f32,
    /// Multiplier on the scheduled rate when the model loops (`[optim] loop_lr_scale`).
    /// A recurrent net stacked `T` times wants a smaller rate than its dense twin; exact `1.0`
    /// is the identity, so a dense run is untouched.
    pub loop_lr_scale: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    /// Some(lr) switches the hidden matrices to Muon with this peak learning rate
    pub muon_lr: Option<f32>,
    /// Print a per-kernel GPU time breakdown of this training step
    pub profile_step: Option<usize>,
    pub log_every: usize,
    /// What the console shows while the run trains
    pub progress: crate::cli::ProgressStyle,
    /// Run the numerical preflight before the first optimizer step
    pub preflight: bool,
    /// What a diverged step does
    pub on_divergence: crate::cli::DivergenceAction,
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
    /// A logged loss below this prints one milestone and the run continues
    pub target_loss: Option<f32>,
    pub save_every: usize,
    pub checkpoint_dir: PathBuf,
    /// Continue a previous run: a checkpoint file, or a directory whose newest
    /// `polaris_model_step_<N>.bin` wins. Weights, optimizer state and the step all come back.
    pub resume: Option<PathBuf>,
    pub critic_file: Option<PathBuf>,
    pub probe_every: usize,
    /// Evaluate the held-out batches every N steps (0 disables)
    pub eval_every: usize,
    pub eval_data: Vec<(Vec<u32>, Vec<u32>)>,
    /// The anti-shortcut split: the region the cheap solution cannot serve. Empty unless a
    /// task declared one.
    pub eval_anti_data: Vec<(Vec<u32>, Vec<u32>)>,
    /// A frozen slice of the training split, so training accuracy can be compared with held-out
    /// accuracy on the same scale. Empty unless a task asked for accuracy reporting.
    pub train_probe_data: Vec<(Vec<u32>, Vec<u32>)>,
    /// Positions of the answer inside a sequence, from the task document. None means no
    /// accuracy evaluation is configured.
    pub accuracy_span: Option<(usize, usize)>,
    /// Micro-batches accumulated per optimizer step
    pub accum: usize,
    /// Target GPU duty cycle in percent (100 = no pacing)
    pub gpu_duty: f32,
    pub step_delay_ms: u64,
    pub cooldown_every: usize,
    pub cooldown_ms: u64,
    /// Longest continuous submission the governor accepts, in ms (0 disables burst accounting)
    pub burst_ms: u64,
    /// Extra pause after every step that exceeded `burst_ms`
    pub burst_gap_ms: u64,
    /// Upper bound on one wait for the device; 0 means 20x the running step time, at least 5 s
    pub step_timeout_ms: u64,
}

pub struct Trainer<'a> {
    engine: &'a VulkanEngine,
    kernels: &'a KernelRegistry,
    model: &'a mut PolarisTransformer,
    dataloader: &'a mut DataLoader,
    telemetry: &'a mut TelemetryLogger,
    args: TrainingArgs,
    critic: Option<LexicalCritic>,
    /// Exactly the tokenizer the training corpus was encoded with
    tokenizer: Tokenizer,
    /// Duty-cycle pacing and step-time watchdog
    throttle: crate::runtime::Throttle,
    /// Bounds one wait for the device. A queue that stops draining is a driver reset in
    /// progress; stopping at the deadline keeps the desktop and the log instead of losing both.
    watchdog: crate::supervisor::Watchdog,
    /// Last training loss written to telemetry. The loss scalar on the device is overwritten
    /// by held-out evaluation and by the critic probe, so the checkpoint sidecar reads this.
    last_loss: f32,
    /// Set by the Ctrl-C handler; the loop reads it once per optimizer step
    interrupt: Arc<AtomicBool>,
    /// Tokens consumed since the beginning of the run, resumed runs included. `step` alone
    /// cannot say how much text the weights have seen once --accum or --batch-size changed.
    tokens_seen: u64,
}

impl<'a> Trainer<'a> {
    pub fn new(
        engine: &'a VulkanEngine,
        kernels: &'a KernelRegistry,
        model: &'a mut PolarisTransformer,
        dataloader: &'a mut DataLoader,
        telemetry: &'a mut TelemetryLogger,
        tokenizer: Tokenizer,
        args: TrainingArgs,
    ) -> Self {
        let throttle = crate::runtime::Throttle::new(crate::runtime::ThrottleSpec {
            duty_percent: args.gpu_duty,
            step_delay_ms: args.step_delay_ms,
            cooldown_every: args.cooldown_every,
            cooldown_ms: args.cooldown_ms,
            burst_ms: args.burst_ms,
            burst_gap_ms: args.burst_gap_ms,
            // Only the burst advisory reads it: it names the split with the run's real batch size.
            batch_size: args.batch_size,
        });
        let critic = if let Some(ref path) = args.critic_file {
            println!("  🛡️  Activating Online Lexical & Semantic Critic from: {}", path.display());
            match LexicalCritic::from_file(path) {
                Ok(c) => Some(c),
                Err(e) => {
                    eprintln!("  ⚠️ Failed to initialize Lexical Critic: {e}");
                    None
                }
            }
        } else {
            None
        };

        // Read before `args` moves into the struct: the watchdog owns its deadline, not the flags.
        let step_timeout_ms = args.step_timeout_ms;

        Self {
            engine,
            kernels,
            model,
            dataloader,
            telemetry,
            args,
            critic,
            tokenizer,
            throttle,
            // Built from the configured bound; while it runs it learns the step time and, at 0,
            // raises its own deadline to 20x that average.
            watchdog: crate::supervisor::Watchdog::new(step_timeout_ms),
            last_loss: 0.0,
            // Installed once for the process, whoever asks: two registrations of the same
            // signal would hand the second one an error and leave the flag dead.
            interrupt: crate::runtime::install_interrupt_handler(),
            tokens_seen: 0,
        }
    }
}
