pub mod critic;

pub use critic::LexicalCritic;

/// How many training steps may be submitted before the host blocks on the GPU. Each
/// submitted step pins over a hundred MB of host memory in wgpu until the device is
/// waited on, so this bounds peak commit at a few GB instead of letting it grow unbounded.
const SINK_EVERY_STEPS: usize = 8;

mod checkpoint;
mod eval;
mod train_loop;
mod probe;
mod profile;
mod schedule;

use crate::data::{DataLoader, Tokenizer};
use crate::kernels::KernelRegistry;
use crate::nn::PolarisTransformer;
use crate::telemetry::TelemetryLogger;
use crate::vulkan::VulkanEngine;
use std::path::PathBuf;

pub struct TrainingArgs {
    pub max_steps: usize,
    pub batch_size: usize,
    pub lr_max: f32,
    pub lr_min: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    /// Some(lr) switches the hidden matrices to Muon with this peak learning rate
    pub muon_lr: Option<f32>,
    /// Print a per-kernel GPU time breakdown of this training step
    pub profile_step: Option<usize>,
    pub log_every: usize,
    pub save_every: usize,
    pub checkpoint_dir: PathBuf,
    pub critic_file: Option<PathBuf>,
    pub probe_every: usize,
    /// Evaluate the held-out batches every N steps (0 disables)
    pub eval_every: usize,
    pub eval_data: Vec<(Vec<u32>, Vec<u32>)>,
    /// Micro-batches accumulated per optimizer step
    pub accum: usize,
    /// Target GPU duty cycle in percent (100 = no pacing)
    pub gpu_duty: f32,
    pub step_delay_ms: u64,
    pub cooldown_every: usize,
    pub cooldown_ms: u64,
    /// Abort before training when the model exceeds this VRAM budget (0 disables)
    pub max_vram_mb: u64,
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
    /// Last training loss written to telemetry. The loss scalar on the device is overwritten
    /// by held-out evaluation and by the critic probe, so the checkpoint sidecar reads this.
    last_loss: f32,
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
        let throttle = crate::runtime::Throttle::new(
            args.gpu_duty,
            args.step_delay_ms,
            args.cooldown_every,
            args.cooldown_ms,
        );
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
            last_loss: 0.0,
        }
    }
}
