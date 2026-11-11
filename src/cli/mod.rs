use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "PolarisThink",
    author = "AI RHAMZ",
    version = "1.0.0",
    about = "Ultra-Fast LLM Training Engine Engineered for AMD Radeon RX 580 (Polaris GCN 4.0) via Vulkan Compute"
)]
pub struct PolarisCli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Train a Transformer LLM model from scratch on RX 580
    Train(TrainArgs),

    /// Generate text tokens using a trained checkpoint on RX 580
    Generate(GenerateArgs),

    /// Run Polaris GCN 4.0 Wave64 Compute & Memory Bandwidth Benchmark
    Bench(BenchArgs),

    /// Display physical AMD Radeon RX 580 Vulkan Hardware Architecture & Limits
    Info,
}

#[derive(Parser, Debug)]
pub struct TrainArgs {
    /// Hidden dimension of Transformer (must be divisible by num_heads)
    #[arg(long, default_value_t = 256)]
    pub hidden_dim: usize,

    /// Intermediate feed-forward dimension (SwiGLU)
    #[arg(long, default_value_t = 512)]
    pub intermediate_dim: usize,

    /// Number of Transformer blocks
    #[arg(long, default_value_t = 4)]
    pub num_layers: usize,

    /// Number of attention heads
    #[arg(long, default_value_t = 4)]
    pub num_heads: usize,

    /// Context sequence length (tokens per sample)
    #[arg(long, default_value_t = 64)]
    pub seq_len: usize,

    /// Training batch size (Polaris 8GB GDDR5 optimal: 64 to 256)
    #[arg(long, default_value_t = 64)]
    pub batch_size: usize,

    /// Total training steps
    #[arg(long, default_value_t = 50)]
    pub steps: usize,

    /// Seed for weight init and batch sampling. Equal seeds make two runs paired.
    #[arg(long, default_value_t = 1)]
    pub seed: u64,

    /// Maximum learning rate
    #[arg(long, default_value_t = 2e-3)]
    pub lr: f32,

    /// Minimum learning rate after cosine decay
    #[arg(long, default_value_t = 1e-5)]
    pub lr_min: f32,

    /// Linear warmup steps
    #[arg(long, default_value_t = 10)]
    pub warmup_steps: usize,

    /// AdamW weight decay
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f32,

    /// Clip the global gradient norm to this value (0 disables clipping)
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f32,

    /// Disable per-head QK-Norm (the model trains without it, as before)
    #[arg(long)]
    pub no_qk_norm: bool,

    /// Learn the depth-mixing scalars (attention over previous layer outputs).
    /// Off keeps them frozen at identity, which is the plain residual chain.
    #[arg(long)]
    pub depth_mix: bool,

    /// Evaluate held-out loss every N steps (0 disables)
    #[arg(long, default_value_t = 0)]
    pub eval_every: usize,

    /// Number of held-out batches to average over at each evaluation
    #[arg(long, default_value_t = 4)]
    pub eval_batches: usize,

    /// Pre-tokenized corpus used only for held-out evaluation
    #[arg(long)]
    pub eval_file: Option<PathBuf>,

    /// Muon learning rate for the hidden matrices (0 = plain AdamW for everything)
    #[arg(long, default_value_t = 0.0)]
    pub muon_lr: f32,

    /// Muon momentum (only read when --muon-lr > 0)
    #[arg(long, default_value_t = 0.95)]
    pub muon_momentum: f32,

    /// AdamW second-moment decay
    #[arg(long, default_value_t = 0.95)]
    pub beta2: f32,

    /// AdamW epsilon
    #[arg(long, default_value_t = 1e-8)]
    pub adam_eps: f32,

    /// Micro-batches accumulated per optimizer step (effective batch = batch-size * accum)
    #[arg(long, default_value_t = 1)]
    pub accum: usize,

    /// Keep the GPU busy for this percentage of wall-clock time (100 = no pacing).
    /// The default leaves one step in six idle, which is the difference between an RX 580
    /// at 80 C and one at 68 C at the same loss; pass 100 for raw throughput.
    #[arg(long, default_value_t = 85.0)]
    pub gpu_duty: f32,

    /// Extra fixed sleep after every step, in milliseconds
    #[arg(long, default_value_t = 0)]
    pub step_delay_ms: u64,

    /// Pause for --cooldown-ms every N steps (0 disables)
    #[arg(long, default_value_t = 0)]
    pub cooldown_every: usize,

    /// Length of the periodic cooldown pause, in milliseconds
    #[arg(long, default_value_t = 0)]
    pub cooldown_ms: u64,

    /// Abort before training if the model already exceeds this much VRAM (0 disables)
    #[arg(long, default_value_t = 0)]
    pub max_vram_mb: u64,

    /// Force a GEMM kernel: v1 (portable) or v3 (float4; needs K % 16 == 0 and N % 4 == 0)
    #[arg(long)]
    pub gemm: Option<String>,

    /// Print a per-kernel GPU time breakdown for this training step (needs timestamp queries)
    #[arg(long)]
    pub profile_step: Option<usize>,

    /// Log telemetry to console every N steps
    #[arg(long, default_value_t = 5)]
    pub log_every: usize,

    /// Save model checkpoint every N steps
    #[arg(long, default_value_t = 25)]
    pub save_every: usize,

    /// Optional path to custom text dataset (UTF-8)
    #[arg(long)]
    pub data_file: Option<PathBuf>,

    /// Optional path to BPE tokenizer assets JSON file (e.g. bpe_assets_1024.json)
    #[arg(long)]
    pub bpe_assets: Option<PathBuf>,

    /// Optional path to lexicon/book file for online Semantic Critic & Hallucination Penalty
    #[arg(long)]
    pub critic_file: Option<PathBuf>,

    /// Run online Critic evaluation & semantic correction every N steps
    #[arg(long, default_value_t = 40)]
    pub probe_every: usize,

    /// Checkpoint output directory
    #[arg(long, default_value = "checkpoints")]
    pub checkpoint_dir: PathBuf,

    /// JSONL file path for persistent telemetry logs
    #[arg(long, default_value = "training_metrics.jsonl")]
    pub metrics_file: PathBuf,
}

#[derive(Parser, Debug)]
pub struct GenerateArgs {
    /// Path to binary checkpoint file (.bin)
    #[arg(long, default_value = "checkpoints/polaris_model_step_20.bin")]
    pub checkpoint: PathBuf,

    /// Text prompt to seed generation
    #[arg(long, default_value = "Polaris")]
    pub prompt: String,

    /// Number of tokens to generate
    #[arg(long, default_value_t = 64)]
    pub max_tokens: usize,

    /// Sampling temperature (higher = more random)
    #[arg(long, default_value_t = 0.8)]
    pub temperature: f32,

    /// Hidden dimension (defaults to the value in the checkpoint sidecar, else 256)
    #[arg(long)]
    pub hidden_dim: Option<usize>,

    /// Intermediate feed-forward dimension (SwiGLU; sidecar, else 512)
    #[arg(long)]
    pub intermediate_dim: Option<usize>,

    /// Number of Transformer blocks (sidecar, else 4)
    #[arg(long)]
    pub num_layers: Option<usize>,

    /// Number of attention heads (sidecar, else 4)
    #[arg(long)]
    pub num_heads: Option<usize>,

    /// Repetition penalty factor (1.0 = none, 1.2 - 1.5 = recommended)
    #[arg(long, default_value_t = 1.35)]
    pub repetition_penalty: f32,

    /// Optional path to vocabulary/book text file for lexical grounding penalty
    #[arg(long)]
    pub vocab_file: Option<PathBuf>,

    /// Optional path to BPE tokenizer assets JSON file (e.g. bpe_assets_1024.json)
    #[arg(long)]
    pub bpe_assets: Option<PathBuf>,

    /// Context sequence length (sidecar, else 256)
    #[arg(long)]
    pub seq_len: Option<usize>,

    /// Top-K sampling threshold (0 = disabled)
    #[arg(long, default_value_t = 40)]
    pub top_k: usize,

    /// Disable per-head QK-Norm: required for checkpoints trained before QK-Norm was added
    #[arg(long)]
    pub no_qk_norm: bool,

    /// Soft penalty applied to token branches that form non-existent word prefixes
    #[arg(long, default_value_t = 2.0)]
    pub vocab_penalty: f32,

    /// Dynamic min-p threshold (prunes tokens with prob < min_p * max_p)
    #[arg(long, default_value_t = 0.05)]
    pub min_p: f32,

    /// Disable 3-gram repetition blocking (shows the raw "the the the" loops of an undertrained model)
    #[arg(long)]
    pub no_ngram_block: bool,

    /// Seed for sampling; equal seeds reproduce the same text
    #[arg(long)]
    pub seed: Option<u64>,
}

#[derive(Parser, Debug)]
pub struct BenchArgs {
    /// Matrix dimension for Tiled GEMM benchmark (e.g. 1024, 2048)
    #[arg(long, default_value_t = 1024)]
    pub matrix_dim: usize,

    /// Number of benchmark warmup iterations
    #[arg(long, default_value_t = 10)]
    pub warmup_iters: usize,

    /// Number of benchmark timed iterations
    #[arg(long, default_value_t = 50)]
    pub bench_iters: usize,

    /// Rectangular GEMM shape to time as MxKxN (repeatable); replaces the square benchmark
    #[arg(long = "shape", value_name = "MxKxN")]
    pub shapes: Vec<String>,

    /// GEMM kernel variant to time (v1 = 64x64 scalar tile, v3 = 128x64 float4 tile)
    #[arg(long, default_value = "v1")]
    pub variant: String,

    /// Benchmark the five GEMM shapes of the reference model (QKV, out, gate+up, down, LM head)
    #[arg(long)]
    pub model_shapes: bool,
}
