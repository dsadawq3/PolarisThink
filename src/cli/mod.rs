//! The command line.
//!
//! Every `train` knob is an `Option`: the value may come from the flag, from `polaris.toml`
//! or from the built-in default, and `config::resolve` decides which. The doc comment of each
//! field names the config key and the default, so `--help` is enough to write a config file.
//! The other subcommands are self-contained and keep their clap defaults.

use clap::{Parser, Subcommand, ValueEnum};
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

    /// Show a checkpoint's size, float count, optimizer state and sidecar metadata (no GPU)
    Inspect(InspectArgs),

    /// Encode a UTF-8 text file into a little-endian u32 token corpus (no GPU)
    Tokenize(TokenizeArgs),

    /// Report a pre-tokenized corpus: token count, vocabulary fit, most frequent tokens (no GPU)
    Dataset(DatasetArgs),
}

/// Which GEMM tile the run forces, or the measured per-shape pick.
///
/// The same enum is the `[runtime] gemm` value in a config file and the `--gemm` flag, so the
/// two spellings cannot drift apart.
#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GemmChoice {
    /// Let `GemmVariant::select*` pick per shape from the measured table (POLARIS_GEMM still wins)
    #[default]
    Auto,
    /// Force the portable 64x64 scalar tile
    V1,
    /// Force the 128x64 float4 tile (needs K % 16 == 0 and N % 4 == 0)
    V3,
}

impl GemmChoice {
    /// Selector string for `runtime::apply_gemm_override`; `None` leaves POLARIS_GEMM and the
    /// measured table in charge.
    pub fn selector(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::V1 => Some("v1"),
            Self::V3 => Some("v3"),
        }
    }
}

#[derive(Parser, Debug)]
pub struct TrainArgs {
    /// Run config to read before the defaults (default: ./polaris.toml if it exists)
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Print the resolved config as TOML and exit before any GPU work
    #[arg(long)]
    pub print_config: bool,

    /// Write the resolved config as TOML to this path, then train
    #[arg(long, value_name = "PATH")]
    pub emit_config: Option<PathBuf>,

    /// Hidden dimension of Transformer (must be divisible by num_heads; `[model] hidden_dim`, default 256)
    #[arg(long)]
    pub hidden_dim: Option<usize>,

    /// Intermediate feed-forward dimension (SwiGLU; `[model] intermediate_dim`, default 512)
    #[arg(long)]
    pub intermediate_dim: Option<usize>,

    /// Number of Transformer blocks (`[model] num_layers`, default 4)
    #[arg(long)]
    pub num_layers: Option<usize>,

    /// Number of attention heads (`[model] num_heads`, default 4)
    #[arg(long)]
    pub num_heads: Option<usize>,

    /// Context sequence length, tokens per sample (`[model] seq_len`, default 64)
    #[arg(long)]
    pub seq_len: Option<usize>,

    /// Training batch size, Polaris 8GB GDDR5 optimal 64 to 256 (`[data] batch_size`, default 64)
    #[arg(long)]
    pub batch_size: Option<usize>,

    /// Total training steps (`[run] steps`, default 50)
    #[arg(long)]
    pub steps: Option<usize>,

    /// Seed for weight init and batch sampling; equal seeds make two runs paired
    /// (`[data] seed`, default 1)
    #[arg(long)]
    pub seed: Option<u64>,

    /// Maximum learning rate (`[optim] lr`, default 2e-3)
    #[arg(long)]
    pub lr: Option<f32>,

    /// Minimum learning rate at the end of the decay (`[optim] lr_min`, default 1e-5)
    #[arg(long)]
    pub lr_min: Option<f32>,

    /// Linear warmup steps (`[optim] warmup_steps`, default 10)
    #[arg(long)]
    pub warmup_steps: Option<usize>,

    /// AdamW weight decay (`[optim] weight_decay`, default 0.01)
    #[arg(long)]
    pub weight_decay: Option<f32>,

    /// Clip the global gradient norm to this value, 0 disables clipping
    /// (`[optim] grad_clip`, default 1.0)
    #[arg(long)]
    pub grad_clip: Option<f32>,

    /// Disable per-head QK-Norm (the model trains without it, as before); overrides
    /// `[model] qk_norm = true` in a config file
    #[arg(long)]
    pub no_qk_norm: bool,

    /// Learn the depth-mixing scalars (attention over previous layer outputs).
    /// Off keeps them frozen at identity, which is the plain residual chain
    /// (`[model] depth_mix`, default false)
    #[arg(long)]
    pub depth_mix: bool,

    /// Evaluate held-out loss every N steps, 0 disables (`[data] eval_every`, default 0)
    #[arg(long)]
    pub eval_every: Option<usize>,

    /// Number of held-out batches to average over at each evaluation
    /// (`[data] eval_batches`, default 4)
    #[arg(long)]
    pub eval_batches: Option<usize>,

    /// Pre-tokenized corpus used only for held-out evaluation (`[data] eval_file`)
    #[arg(long)]
    pub eval_file: Option<PathBuf>,

    /// Muon learning rate for the hidden matrices, 0 = plain AdamW for everything
    /// (`[optim] muon_lr`, default 0)
    #[arg(long)]
    pub muon_lr: Option<f32>,

    /// Muon momentum, only read when --muon-lr > 0 (`[optim] muon_momentum`, default 0.95)
    #[arg(long)]
    pub muon_momentum: Option<f32>,

    /// AdamW second-moment decay (`[optim] beta2`, default 0.95)
    #[arg(long)]
    pub beta2: Option<f32>,

    /// AdamW epsilon (`[optim] adam_eps`, default 1e-8)
    #[arg(long)]
    pub adam_eps: Option<f32>,

    /// Micro-batches accumulated per optimizer step, effective batch = batch-size * accum
    /// (`[runtime] accum`, default 1)
    #[arg(long)]
    pub accum: Option<usize>,

    /// Keep the GPU busy for this percentage of wall-clock time, 100 = no pacing.
    /// The default leaves one step in six idle, which is the difference between an RX 580
    /// at 80 C and one at 68 C at the same loss; pass 100 for raw throughput
    /// (`[runtime] gpu_duty`, default 85)
    #[arg(long)]
    pub gpu_duty: Option<f32>,

    /// Extra fixed sleep after every step, in milliseconds (`[runtime] step_delay_ms`, default 0)
    #[arg(long)]
    pub step_delay_ms: Option<u64>,

    /// Pause for --cooldown-ms every N steps, 0 disables (`[runtime] cooldown_every`, default 0)
    #[arg(long)]
    pub cooldown_every: Option<usize>,

    /// Length of the periodic cooldown pause, in milliseconds (`[runtime] cooldown_ms`, default 0)
    #[arg(long)]
    pub cooldown_ms: Option<u64>,

    /// Abort before training if the model already exceeds this much VRAM, 0 disables
    /// (`[runtime] max_vram_mb`, default 0)
    #[arg(long)]
    pub max_vram_mb: Option<u64>,

    /// Force a GEMM kernel: v1 (portable), v3 (float4; needs K % 16 == 0 and N % 4 == 0)
    /// or auto for the measured per-shape pick (`[runtime] gemm`, default auto)
    #[arg(long, value_enum, ignore_case = true)]
    pub gemm: Option<GemmChoice>,

    /// Print a per-kernel GPU time breakdown for this training step (needs timestamp queries;
    /// `[run] profile_step`)
    #[arg(long)]
    pub profile_step: Option<usize>,

    /// Log telemetry to console every N steps (`[run] log_every`, default 5)
    #[arg(long)]
    pub log_every: Option<usize>,

    /// Save model checkpoint every N steps (`[run] save_every`, default 25)
    #[arg(long)]
    pub save_every: Option<usize>,

    /// Optional path to custom text dataset, UTF-8 or pre-tokenized .bin (`[data] train_file`)
    #[arg(long)]
    pub data_file: Option<PathBuf>,

    /// Optional path to BPE tokenizer assets JSON file, e.g. bpe_assets_1024.json
    /// (`[data] bpe_assets`)
    #[arg(long)]
    pub bpe_assets: Option<PathBuf>,

    /// Optional path to lexicon/book file for online Semantic Critic & Hallucination Penalty
    /// (`[run] critic_file`)
    #[arg(long)]
    pub critic_file: Option<PathBuf>,

    /// Run online Critic evaluation & semantic correction every N steps
    /// (`[run] probe_every`, default 40)
    #[arg(long)]
    pub probe_every: Option<usize>,

    /// Checkpoint output directory (`[run] checkpoint_dir`, default checkpoints)
    #[arg(long)]
    pub checkpoint_dir: Option<PathBuf>,

    /// JSONL file path for persistent telemetry logs
    /// (`[run] metrics_file`, default training_metrics.jsonl)
    #[arg(long)]
    pub metrics_file: Option<PathBuf>,

    /// Resume from this checkpoint file, or from the newest polaris_model_step_<N>.bin in this
    /// directory (`[run] resume`)
    #[arg(long, value_name = "PATH")]
    pub resume: Option<PathBuf>,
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

    /// GEMM kernel variant to time: v1 (64x64 scalar tile), v3 (128x64 float4 tile), both, a
    /// v1+v3 list, or auto for both rows tagged with the per-shape pick the trainer would use
    #[arg(long, default_value = "v1")]
    pub variant: String,

    /// Benchmark the five GEMM shapes of the reference model (QKV, out, gate+up, down, LM head)
    #[arg(long)]
    pub model_shapes: bool,
}

#[derive(Parser, Debug)]
pub struct InspectArgs {
    /// Checkpoint file to inspect, e.g. checkpoints/polaris_model_step_25.bin
    #[arg(value_name = "CHECKPOINT")]
    pub checkpoint: Option<PathBuf>,

    /// Same as the positional, for callers that build flags mechanically
    #[arg(long = "checkpoint", value_name = "PATH", conflicts_with = "checkpoint")]
    pub checkpoint_flag: Option<PathBuf>,

    /// Print the sidecar merged with the file facts as JSON instead of the table
    #[arg(long)]
    pub json: bool,

    /// Compare against another checkpoint: max/mean absolute difference, cosine similarity and
    /// the number of differing values per tensor
    #[arg(long, value_name = "PATH")]
    pub diff: Option<PathBuf>,

    /// Read the manifest and the file headers only, without touching the tensor stream
    #[arg(long)]
    pub fast: bool,

    /// Take the model shape from this polaris.toml when the checkpoint has no manifest; the
    /// vocab size is then inferred from the weights-file length
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Rows per diff table, biggest movers first; 0 prints every row
    #[arg(long, value_name = "N", default_value_t = 20)]
    pub top: usize,
}

#[derive(Parser, Debug)]
pub struct TokenizeArgs {
    /// UTF-8 text file to encode
    #[arg(long, value_name = "PATH")]
    pub input: PathBuf,

    /// Destination for the little-endian u32 token stream (the .bin a run trains on)
    #[arg(long, value_name = "PATH")]
    pub output: PathBuf,

    /// BPE assets JSON; required unless --byte
    #[arg(long, value_name = "PATH")]
    pub bpe_assets: Option<PathBuf>,

    /// Encode with the 320-token byte tokenizer instead of BPE
    #[arg(long)]
    pub byte: bool,
}

#[derive(Parser, Debug)]
pub struct DatasetArgs {
    /// Pre-tokenized corpus to read (.bin, little-endian u32 tokens)
    #[arg(long, value_name = "PATH")]
    pub file: PathBuf,

    /// BPE assets the corpus was tokenized with; without it the 320-token byte vocabulary is used
    #[arg(long, value_name = "PATH")]
    pub bpe_assets: Option<PathBuf>,

    /// Number of most frequent tokens to decode
    #[arg(long, value_name = "N", default_value_t = 20)]
    pub top: usize,
}
