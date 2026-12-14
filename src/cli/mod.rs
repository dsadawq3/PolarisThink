//! The command line.
//!
//! Every `train` knob is an `Option`: the value may come from the flag, from `polaris.toml`
//! or from the built-in default, and `config::resolve` decides which. The doc comment of each
//! field names the config key and the default, so `--help` is enough to write a config file.
//! The other subcommands are self-contained and keep their clap defaults.

use crate::cmd::task::TaskArgs;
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

    /// Write a shortcut-measurement corpus: three disjoint splits, no GPU
    Task(TaskArgs),

    /// Show a checkpoint's size, float count, optimizer state and sidecar metadata (no GPU)
    Inspect(InspectArgs),

    /// Encode a UTF-8 text file into a little-endian u32 token corpus (no GPU)
    Tokenize(TokenizeArgs),

    /// Report a pre-tokenized corpus: token count, vocabulary fit, most frequent tokens (no GPU)
    Dataset(DatasetArgs),

    /// Clean text files into one corpus and write the JSON report that proves the cleaning:
    /// normalisation, junk filters, paragraph dedup by shingles, distinct 16-word shingle share
    /// before and after (no GPU)
    Corpus(CorpusArgs),

    /// Explain one training step: its stages in dispatch order, the kernel behind each, and
    /// the buffers it reads and writes (no GPU)
    Explain(ExplainArgs),

    /// Trace one forward pass of a checkpoint: attention map, logit lens and a tracked word,
    /// read back from the buffers the kernels wrote
    Trace(TraceArgs),

    /// Score a checkpoint on a task's three splits and print the sequence-level report: token,
    /// sequence-exact and answer accuracy, NLL, top-5, the copy baseline, the rank of the true
    /// token, accuracy by position, run lengths and a few decoded examples
    Analyse(AnalyseArgs),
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

/// What the run prints while it trains.
///
/// Only the console is affected: the JSONL metrics file gets one row per logged step whatever
/// this says, so an experiment can run with the display off and still be compared.
/// Whether the run checks its own arithmetic before the first optimizer step.
#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PreflightMode {
    /// Run the six checks and refuse to train if any of them fails
    #[default]
    On,
    /// Skip the checks; for a deliberate fine-tune on a corpus that intentionally looks broken
    Off,
}

/// What happens when the per-step guard sees a non-finite or exploding step.
#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DivergenceAction {
    /// Save an interrupted checkpoint and end the run with an error
    #[default]
    Stop,
    /// Roll back to the last checkpoint older than the failing step and continue at a lower LR
    Retry,
    /// Print the warning and keep training
    Warn,
}

#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ProgressStyle {
    /// No per-step console line at all
    Off,
    /// One line rewritten in place on every step; falls back to `milestones` when stdout is
    /// redirected, so a log file never fills with carriage returns
    Steps,
    /// One table row per `--log-every` steps, which is the table every earlier run printed
    #[default]
    Milestones,
}

impl ProgressStyle {
    /// How a redirected `steps` run presents itself. `telemetry` applies the same rule at
    /// runtime; this is the spelling used in messages.
    pub fn fallback(self) -> Self {
        match self {
            Self::Steps => Self::Milestones,
            style => style,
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

    /// Tie the input embedding and the output projection to one matrix: the LM head is
    /// `transpose(embed)`, refreshed after every update and never optimised on its own
    /// (`[model] tie_embeddings`, default false)
    #[arg(long)]
    pub tie_embeddings: bool,

    /// Multi-scale attention: per-head RoPE bases from 1e2 to 1e6 and a local window on the
    /// fast-rotation half of the heads, at no extra parameter (`[model] attention_mscale`,
    /// default false)
    #[arg(long)]
    pub attention_mscale: bool,

    /// x0 embedding shortcut: every block input becomes `l0 * x + l1 * x0` with one learned
    /// scalar pair per block, started at the identity `(1, 0)` so the run begins exactly where
    /// its baseline begins (`[model] x0_shortcut`, default false)
    #[arg(long)]
    pub x0_shortcut: bool,

    /// Value residual: every block application after the first blends its V branch with the
    /// first application's, `lv` learned per application from the identity `1`
    /// (`[model] value_residual`, default false)
    #[arg(long)]
    pub value_residual: bool,

    /// Cap the logits at 15 nats through `15 * tanh(logits / 15)` before the cross-entropy
    /// (`[model] logit_softcap`, default false)
    #[arg(long)]
    pub logit_softcap: bool,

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

    /// Task document written by `task`: it decides the tokenizer, the sequence length and the
    /// three splits, and turns on answer-accuracy reporting (`[data] task`)
    #[arg(long, value_name = "TASK_JSON")]
    pub task: Option<PathBuf>,

    /// Muon learning rate for the hidden matrices, 0 = plain AdamW for everything
    /// (`[optim] muon_lr`, default 0)
    #[arg(long)]
    pub muon_lr: Option<f32>,

    /// Muon momentum, only read when --muon-lr > 0 (`[optim] muon_momentum`, default 0.95)
    #[arg(long)]
    pub muon_momentum: Option<f32>,

    /// Rank of the fixed random subspace the hidden matrices may move in, 0 = unconstrained
    /// (`[optim] subspace_rank`, default 0). Clamped to half of the narrowest hidden dimension
    #[arg(long)]
    pub subspace_rank: Option<usize>,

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

    /// Longest single continuous GPU submission the governor allows before it lengthens the
    /// pause, in milliseconds; 0 disables the burst limit (`[runtime] burst_ms`, default 250)
    #[arg(long, value_name = "MS")]
    pub burst_ms: Option<u64>,

    /// Extra pause added after every step that exceeded `--burst-ms`, in milliseconds
    /// (`[runtime] burst_gap_ms`, default 0)
    #[arg(long, value_name = "MS")]
    pub burst_gap_ms: Option<u64>,

    /// Abort the run when one wait for the device takes longer than this, instead of letting the
    /// driver time out; 0 picks 20x the running step time, at least 5 s
    /// (`[runtime] step_timeout_ms`, default 0)
    #[arg(long, value_name = "MS")]
    pub step_timeout_ms: Option<u64>,

    /// Allow a second training process on the same card. Off by default: two Vulkan queues on
    /// one RX 580 is what produces a driver timeout, and the second process now refuses instead
    /// (`[runtime] allow_shared_gpu`, default false)
    #[arg(long)]
    pub allow_shared_gpu: bool,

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

    /// Console progress: steps rewrites one line per step, milestones prints a row per
    /// --log-every, off prints none. Falls back to milestones when stdout is redirected
    /// (`[run] progress`, default milestones)
    #[arg(long, value_enum, ignore_case = true)]
    pub progress: Option<ProgressStyle>,

    /// Print one TARGET REACHED milestone when the logged loss drops below this value, then
    /// keep training (`[run] target_loss`, default: none)
    #[arg(long, value_name = "LOSS")]
    pub target_loss: Option<f32>,

    /// Refuse to start when the numerical preflight finds broken weights, loss or data
    /// (`[run] preflight`, default on)
    #[arg(long, value_enum, ignore_case = true)]
    pub preflight: Option<PreflightMode>,

    /// What a diverged step does: stop the run, roll back to the last good checkpoint, or
    /// only warn (`[run] on_divergence`, default stop)
    #[arg(long, value_enum, ignore_case = true)]
    pub on_divergence: Option<DivergenceAction>,

    /// Rollbacks allowed after a divergence; each one restarts from the last good checkpoint
    /// with the LR scaled by --retry-lr-scale (`[run] retry`, default 0)
    #[arg(long, value_name = "N")]
    pub retry: Option<usize>,

    /// LR multiplier applied after each rollback (`[run] retry_lr_scale`, default 0.5)
    #[arg(long, value_name = "FACTOR")]
    pub retry_lr_scale: Option<f32>,

    /// Gradient-norm ceiling that counts as a violation, 0 disables it
    /// (`[run] grad_norm_limit`, default 0)
    #[arg(long, value_name = "NORM")]
    pub grad_norm_limit: Option<f32>,

    /// A loss above this multiple of its running average counts as a spike
    /// (`[run] spike_factor`, default 4)
    #[arg(long, value_name = "FACTOR")]
    pub spike_factor: Option<f32>,

    /// Consecutive violations before a step is treated as diverged
    /// (`[run] patience`, default 3)
    #[arg(long, value_name = "N")]
    pub patience: Option<usize>,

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

    /// Serve generation from a per-layer KV cache: one token per step instead of a forward over
    /// the whole context. On by default; `--no-cache` takes the full-context path
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true", action = clap::ArgAction::Set, overrides_with = "no_cache")]
    pub cache: bool,

    /// Force the full-context forward (one pass per generated token, no cache), for comparison
    #[arg(long = "no-cache", overrides_with = "cache")]
    pub no_cache: bool,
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

    /// Time one forward GEMM from several offsets inside one allocation: the same bytes, the
    /// same kernel, only the VRAM address changes. Answers whether placement matters at all.
    #[arg(long)]
    pub offset_probe: bool,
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

#[derive(Parser, Debug)]
pub struct CorpusArgs {
    /// Text file or directory scanned recursively for *.txt; repeat for several sources
    #[arg(long, value_name = "PATH", required = true)]
    pub input: Vec<PathBuf>,

    /// Cleaned UTF-8 text destination
    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,

    /// JSON report destination: filter counts, paragraphs, distinct-shingle shares
    #[arg(long, value_name = "PATH")]
    pub report: PathBuf,
}

#[derive(Parser, Debug)]
pub struct ExplainArgs {
    /// Which part of the step to print (default: all)
    #[arg(long, value_enum, ignore_case = true)]
    pub stage: Option<ExplainStage>,

    /// Print one kernel family only: gemm, attention, norm, rope, swiglu, embed, mix, loss, optim
    #[arg(long, value_name = "FAMILY")]
    pub kernel: Option<String>,

    /// Print the last measured per-kernel split from PERF.md next to the stages
    #[arg(long)]
    pub cost: bool,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExplainStage {
    /// Embedding, attention, MLP and the cross-entropy: everything before the backward
    Forward,
    /// The same graph in reverse plus the gradient reduction
    Backward,
    /// Global gradient norm, AdamW and the Muon update
    Optimizer,
    /// Forward, backward and optimizer in dispatch order
    All,
}

#[derive(Parser, Debug)]
pub struct TraceArgs {
    /// Checkpoint to trace; its .json sidecar supplies the architecture and the graph switches
    #[arg(long, value_name = "PATH")]
    pub checkpoint: PathBuf,

    /// Prompt text, tokenized with the model's own tokenizer (default: BOS only)
    #[arg(long, default_value = "")]
    pub prompt: String,

    /// BPE assets JSON; without it the checkpoint's directory is searched, then the byte tokenizer
    #[arg(long, value_name = "PATH")]
    pub bpe_assets: Option<PathBuf>,

    /// Attended positions per head and lens candidates per layer
    #[arg(long, value_name = "N", default_value_t = 5)]
    pub top: usize,

    /// Write the full attention matrix of the prompt positions as
    /// `layer,head,query_pos,key_pos,weight`
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Follow this word through the residual stream: cosine per layer and prompt position
    #[arg(long, value_name = "WORD")]
    pub track: Option<String>,

    /// Feed only this many prompt tokens (default: the whole prompt, up to the model's seq_len)
    #[arg(long, value_name = "N")]
    pub tokens: Option<usize>,
}

/// `analyse`: a sequence-level report of one checkpoint on a task's frozen splits.
///
/// It reads the task document rather than taking the corpus apart by hand, because the three
/// splits, the sequence length, the tokenizer and the answer span have to be the ones the model
/// was trained and measured against — a report on a different split is a report about nothing.
#[derive(Parser, Debug)]
pub struct AnalyseArgs {
    /// Task document (`task.json`) written by `task`
    #[arg(long, value_name = "TASK_JSON")]
    pub task: PathBuf,

    /// Checkpoint to score; its .json sidecar supplies the architecture and graph switches
    #[arg(long, value_name = "PATH")]
    pub checkpoint: PathBuf,

    /// Batches scored per split
    #[arg(long, default_value_t = 8)]
    pub batches: usize,

    /// Sequences per batch; the model is built for this batch size
    #[arg(long, default_value_t = 16)]
    pub batch_size: usize,

    /// Decoded examples printed per split, taken from its first batch
    #[arg(long, default_value_t = 3)]
    pub samples: usize,
}
