# Architecture

One process, one Vulkan device, one command buffer per training step. There is no framework and
no Python in the loop: the model graph, its backward pass and the optimizer are WGSL shaders,
dispatched from Rust in a pre-baked order.

This file is the map. It answers three questions: what each module owns, where a new idea goes,
and which invariants will bite if ignored.

```
main.rs            clap parse, lazy device + kernel registry per command, dispatch to cmd::*
  cli/mod.rs       every flag (all optional where a config file may supply it)
  config/          typed specs, polaris.toml file and the CLI > file > default resolver
  cmd/             one function per subcommand: train, generate, bench, inspect, tokenize,
                   dataset, explain
    train.rs       resolve config, data + tokenizer + eval batches + model build -> Trainer
  trainer/         the loop around the model (schedule, eval, checkpoints, resume, pacing)
  nn/              the model: buffers, bind groups, dispatch graph, backward, optimizers
  kernels/         WGSL sources + the pipeline registry
  data/            tokenizers and the batch sampler
  text/            lexicon and sampling penalties used by generation and the probe
  telemetry/       console table and the append-only JSONL metrics
  vulkan/          instance/device/queue, buffers, upload and readback
  runtime.rs       duty-cycle throttle, VRAM budget, GEMM override
  rng.rs           the one seeded stream (init and batch order)
```

## Module map

### `cli/mod.rs`

The clap structs: `TrainArgs`, `GenerateArgs`, `BenchArgs`, `InspectArgs`, `TokenizeArgs`,
`DatasetArgs`, `ExplainArgs` and the `Commands` enum. Every `TrainArgs` field that a config file
may supply is `Option<T>`: the value is resolved in `config/resolve.rs`, not by clap, so the same
knob can come from a flag, a `polaris.toml` file or the built-in default. A new training knob is
added here first, then to the matching `config` spec, then threaded through `cmd/train.rs` into
`TrainingArgs`.

Presentation knobs live in `[run]` with the rest of the bookkeeping: `--progress`
(`off|steps|milestones`, `ProgressStyle`) chooses what the console shows and `--target-loss`
prints one milestone when a logged loss drops below it, without stopping the run.

### `config/`

`polaris.toml`, typed end to end. Each section is a struct with `validate()` and a comment that
names the flag to change when it fails.

| File | Owns |
|---|---|
| `file.rs` | `FileConfig` (all-optional sections, `deny_unknown_fields`), loading with line/column errors, and the TOML writer used by `--print-config` / `--emit-config` |
| `resolve.rs` | `resolve(&TrainArgs, &FileConfig) -> ResolvedTrain`, precedence **flag > file > default** |
| `model.rs`, `optim.rs`, `data.rs`, `run.rs`, `runtime.rs` | one typed spec per section, with the constraints the kernels impose |

`train --print-config` prints the resolved config and exits before the GPU is opened;
`--emit-config <path>` writes it and exits too. The output round-trips: feeding it back with
`--config` reproduces itself byte for byte.

### `cmd/`

- `cmd/train.rs` — picks the reader from the corpus (`.bin` goes through the binary loader, a
  text file through the tokenizer), then the tokenizer (an explicit `--bpe-assets` wins,
  auto-discovery applies to text only, byte otherwise), builds the `DataLoader`, seeds `rng`
  before anything is drawn, draws the frozen held-out
  batches from `--eval-file`, builds `ModelConfig`, applies the `--gemm` / `--max-vram-mb`
  overrides, constructs the model and the `Trainer`, then calls `train_loop`.
- `cmd/generate.rs` — loads a checkpoint into a fresh model and runs the sampler with the
  repetition, n-gram, min-p and lexicon penalties from `text/`.
- `cmd/bench.rs` — times GEMM shapes (`--shape MxKxN`, or `--shape model` for the five
  shapes one training step issues) across kernel variants, plus the square float benchmark.
  No training state.
- `cmd/inspect.rs` — a checkpoint rendered from the files themselves: the tensor map, weight
  statistics, optimizer-state health, and `--diff` against another checkpoint. Runs without a GPU.
- `cmd/tokenize.rs` — text to a pre-tokenized `.bin`, with the same tokenizer the trainer uses.
- `cmd/dataset.rs` — what a `.bin` corpus contains and whether the vocabulary can index it.
- `cmd/explain.rs` — one training step as an ordered list of passes: the profiler label, the
  shader, the buffers read and written, one sentence of math per pass, and optionally the last
  measured per-kernel split parsed out of `PERF.md`. `--stage` and `--kernel` filter it. The
  table mirrors `nn/forward.rs` and `nn/optim.rs`; `explain --cost` never invents a number.

`cmd/inspect.rs`, `cmd/tokenize.rs`, `cmd/dataset.rs` and `cmd/explain.rs` never open a device:
`main.rs` builds the engine inside each command arm that needs one.

### `kernels/`

WGSL sources only, plus the registry that compiles them. Shader families:

| File | Owns |
|---|---|
| `common.rs` | `dispatch_1d_safe`: splits a 1D grid over the 32768-workgroup axis |
| `gemm.rs` | hand-written `v1` 64×64 scalar and `v3` 128×64 float4 tiles plus three generated tiles (`v5` 128×64 4×8, `v6` 128×64 8×8, `v7` 64×64 4×8, one WGSL module per geometry × direction from `gemm_tile_wgsl`) over the three GEMM directions, and the split-K `dB` pass with its tree reduce; `GemmVariant::select*` picks per shape and reads `POLARIS_GEMM` |
| `embed.rs` | token embedding gather and scatter-add |
| `norm.rs` | RMSNorm forward/backward, per-head QK-norm forward/backward, column sums |
| `rope.rs` | rotary embedding in place on the fused QKV layout, `sign = +1/-1` |
| `swiglu.rs` | fused gate-up SwiGLU forward and backward |
| `loss.rs` | fused cross-entropy + softmax gradient, per-parameter squared gradient norm |
| `optim.rs` | AdamW, Muon momentum and Newton-Schulz update, axpby, gradient scaling |
| `mix.rs` | depth-mixing passes: `y += alpha[i] * x` and the alpha gradient dot |
| `attention.rs` | flash-style causal attention forward (online softmax + LSE) and the dQ, dK, dV backward passes |
| `registry.rs` | compiles every pipeline once, keeps the optional timestamp profiler, exposes `dispatch_prebaked*` helpers and the per-variant GEMM accessors |

The shaders assume a wave of 64 and a head row of at most 16 `vec4`. Anything that reads
`head_dim` in registers carries that limit.

### `nn/`

- `config.rs` — `ModelConfig` (`vocab_size`, `hidden_dim`, `intermediate_dim`, `num_layers`,
  `num_heads`, `head_dim`, `seq_len`, `eps`, `qk_norm`, `train_depth_mix`), its asserts and
  `total_parameters`.
- `uniforms.rs` — every `#[repr(C)]` uniform struct the bind groups upload, and the small
  helpers that build uniform buffers and bind groups.
- `param.rs` — `Parameter`: `val`, `grad`, `m`, `v` device buffers plus the pre-baked AdamW and
  squared-norm bind groups. One `Parameter` is one learnable tensor.
- `model.rs` — `PolarisTransformer` and its parts: `LayerWeights`, `LayerActivations`,
  `LayerBindGroups`, `GlobalBindGroups`, plus `OptimConfig { beta1, beta2, eps, muon_momentum }`.
- `builder.rs` — `PolarisTransformer::new`: allocates every weight, activation and gradient
  buffer, then builds every bind group and the pre-baked dispatch lists. This is where a new
  buffer or binding goes.
- `forward.rs` — the graph itself: `forward_backward`, `forward_backward_accum` (gradient
  accumulation over micro-batches), `loss_only` (held-out eval), `forward_only` (generation),
  and the depth-mixing passes.
- `optim.rs` — the optimizer step: global gradient norm, then AdamW over every parameter with
  weight decay only on 2D matrices, and Muon instead for the hidden matrices when enabled.
- `muon.rs` — Nesterov momentum plus a quintic Newton-Schulz iteration composed from the GEMM
  kernels.
- `checkpoint.rs` — loads the raw little-endian f32 stream into VRAM.
- `kv.rs` — `KvCache`: one K and one V buffer per block, `[num_heads][capacity][head_dim]`,
  appended one position at a time and read by the decode attention.
- `decode.rs` — `Decoder`, the single-token graph `generate --cache` runs. Its bind groups are
  baked for `m = 1` / `rows = 1` against the model's own weight buffers, because the training
  graph is baked for `batch_size * seq_len` rows and feeding it one row recomputes everything.
  Three shaders are its own: RoPE at an explicit position (the batched one takes the position
  from the row index, always 0 for one row), the KV-cache append, and a cached causal attention
  that keeps the batched kernel's key order, so a cached token equals the full-context one and
  `--cache` / `--no-cache` produce the same text. A step is `O(1)` in the context length instead
  of `O(seq_len)`, but it costs about as many dispatches as one whole-context forward, so it pays
  off as the context or the model widens, not on a 256-token six-layer model; prefill is one
  token per step until a batched-prefill graph exists.
- `tests.rs` — finite-difference gradient check over the whole model. The per-kernel reference
  tests live next to their kernels: `kernels/attention.rs` (CPU match + `attention_bench`),
  `kernels/registry.rs` (both GEMM variants, forward and backward), `nn/muon.rs`
  (Newton-Schulz against a CPU iteration).

### `trainer/`

Owns everything about running, not computing.

| File | Owns |
|---|---|
| `mod.rs` | `TrainingArgs`, the `Trainer` struct and its fields, `SINK_EVERY_STEPS` |
| `train_loop.rs` | the step: batch upload, forward+backward, optimizer, queue submit, poll every N steps, telemetry, eval, probe, checkpoint, pacing |
| `schedule.rs` | warmup-stable-decay LR and the Muon LR that follows it |
| `eval.rs` | held-out loss over the frozen eval batches (`loss_only`) |
| `profile.rs` | the step-0 hardware micro-profile and the per-kernel profile print |
| `probe.rs` | online rollout with the critic and the corrective penalty step |
| `critic.rs` | lexicon and prefix sets behind the critic |
| `checkpoint.rs` | writes the v2 checkpoint: weights, optimizer state, manifest, each atomic |
| `checkpoint_format.rs` | the format itself: file naming, manifest struct, `PLRSOPT1` moments reader/writer, `WeightLayout` |
| `resume.rs` | resolving `--resume` (file or newest in a directory) and restoring weights + moments |
| `interrupt` (in `mod.rs` / `runtime.rs`) | the Ctrl-C flag, checked once per step, saving `_interrupted` |

### Rest

- `data/mod.rs` — `ByteTokenizer`, `BpeTokenizer`, the `Tokenizer` enum and `DataLoader`
  (`from_file`, `from_file_bpe`, `from_binary_file`, `synthetic_corpus`, `next_batch`,
  `chunks`), plus the aligned pair `from_binary_file_aligned` /
  `from_binary_file_aligned_sequential` for a corpus of one anchor token and whole windows.
  Only the text paths keep a token vector: `from_binary_file` keeps the file open and reads
  one `seq_len + 1` window per sample, so the loader holds O(batch × seq_len) — the returned
  batch plus one reused window buffer — and the corpus is bounded by the file system, not by
  RAM. `validate_tokens` scans the same file in 1 MiB blocks and `chunks` walks it a block at
  a time for `dataset`. The price is one seek and one ~1 KB read per sample: 16 seeks and
  ~16 KB per optimizer step at batch 16 / seq_len 256, against the 32 KB of inputs and
  targets the batch then uploads. The aligned constructors put every sample at a multiple of
  `seq_len` after the anchor token, and the sequential one walks those windows without
  drawing from `rng`, so an evaluation pass neither shifts nor is shifted by the training
  stream.
- `text/` — `BookLexicon` and the sampling functions with the repetition and n-gram rules.
- `telemetry/mod.rs` — `StepMetrics` and `TelemetryLogger`: console row plus one JSONL line per
  logged step, flushed on every write. The row now also carries `grad_norm` (global L2 norm
  **before** clipping), `tokens_seen` (cumulative, resume-aware) and `loss_delta` (against the
  previous row); `schema` is 2. The logger also owns the `--progress` display: `milestones`
  prints the table, `steps` rewrites one line per step and falls back to `milestones` when
  stdout is not a terminal, `off` prints nothing per step.
- `vulkan/` — `VulkanEngine`: instance, adapter, device, queue, buffer allocation with VRAM
  accounting, upload, blocking readback, and `PolarisDeviceInfo`.
- `runtime.rs` — `Throttle` (duty cycle, fixed delay, periodic cooldown, slow-step watchdog),
  `check_vram_budget`, `apply_gemm_override`, `install_interrupt_handler`.
- `rng.rs` — xorshift64* in a thread-local cell, seeded once per process. Weight init and batch
  sampling share it, which is what makes two runs with the same `--seed` paired.

## One training step

`trainer/train_loop.rs` builds one command encoder and submits it once. Inside it:

1. `DataLoader::next_batch` on the host, uploaded into `input_buf` / `target_buf`.
2. Embedding gather.
3. Per layer, forward: depth mix (one pass per earlier source; the mixed graph is always
   built, and identity weights make it the plain residual chain — `--depth-mix` only lets the
   scalars train), RMSNorm, QKV GEMM, RoPE in place, QK-norm, causal attention, output GEMM,
   residual add, RMSNorm, gate-up GEMM, SwiGLU, down GEMM, residual add.
4. Final RMSNorm, LM head GEMM, fused cross-entropy (writes `loss_scalar` and `d_logits`).
5. Backward in reverse: LM head, final norm, then per layer down, SwiGLU, gate-up, MLP norm,
   residual, output projection, attention dQ/dK/dV, QK-norm, RoPE, QKV, attention norm,
   residual, depth-mix gradient distribution; then the embedding scatter-add.
6. Optimizer: gradient squared norm over every parameter in one pass, then AdamW (and Muon for
   the hidden matrices) in one pass.
7. `queue.submit`, `device.poll(Wait)` every `SINK_EVERY_STEPS` (8) steps to bound host commit,
   telemetry readback only on logged steps (the loss scalar and the four-byte `grad_sq`, which
   is the pre-clip global gradient norm), held-out eval every `--eval-every`, and
   `throttle.pace(step)` at the end when pacing is on. The `--progress` line is printed after
   that sleep, so its duty column is what the step actually cost in wall clock.

## Checkpoints

Three files per save, all written to `<name>.tmp` and renamed into place, manifest last:

| File | Content |
|---|---|
| `polaris_model_step_<N>.bin` | weights, raw f32 LE, frozen order: embed, per layer the six tensors, final_norm, lm_head, alpha |
| `polaris_model_step_<N>.opt.bin` | `PLRSOPT1` header, then AdamW `m`/`v` per weight tensor, then Muon momentum per matrix |
| `polaris_model_step_<N>.json` | manifest: format 2, step, tokens seen, loss, model shape |

`--resume <file-or-dir>` restores the weights, the AdamW moments and the Muon momentum and
continues from `step + 1`; the global step still drives the LR schedule and the AdamW bias
correction. Ctrl-C saves `..._interrupted.{bin,opt.bin,json}` and exits cleanly. `inspect`
explains any of these files without loading a model.

## Where to add something

**A kernel.** Write the WGSL as a `pub(crate) const` in the matching `kernels/*.rs` file (a new
file needs `mod` + `pub use` in `kernels/mod.rs`). Compile its pipeline in
`KernelRegistry::new`. Allocate its buffers in `nn/builder.rs` and build the bind group there,
then dispatch it from `nn/forward.rs` in the right place in the graph. New uniform structs go in
`nn/uniforms.rs`. Keep the old shader alive and gate the new one on a flag or a preset, or the
A/B that justifies it becomes impossible.

**An optimizer.** Parameters already carry `val`, `grad`, `m`, `v` and baked bind groups. Add the
WGSL to `kernels/optim.rs`, a pipeline in the registry, then extend
`PolarisTransformer::step_optimizer` in `nn/optim.rs` (per-parameter decision) or add a module
next to `nn/muon.rs` for state that does not fit `m`/`v`. Hyperparameters belong in `OptimConfig`
and reach it through `cmd/train.rs` after `PolarisTransformer::new`.

**A model change.** `ModelConfig` field -> allocation and bind group in `nn/builder.rs` ->
dispatch in `nn/forward.rs` -> the trainer's checkpoint write and `nn/checkpoint.rs` read. The
checkpoint byte layout is frozen: only append a new tensor at the tail, after `alpha`, and make
its absence on load mean "identity/default".

**A telemetry field.** `StepMetrics` and `log_step` in `telemetry/mod.rs`. Append only: never
rename or remove a field, `experiments/report.py` and `ab_report.py` parse the same file, and a
new key bumps `SCHEMA_VERSION`. A field that needs a device read is read on logged steps only —
`grad_norm` comes from the `grad_sq` scalar the optimizer already reduced, so it costs one
four-byte copy every `--log-every` steps and nothing in between.

**A new experiment.** `experiments/<name>.sh` sets `PRESET`, `EXTRA_FLAGS`, optionally
`PRESET_STEPS` / `PRESET_EVAL_EVERY`, and sources `experiments/run.sh`. Everything it turns on
must be a plain `train` flag, so the run is reproducible from its log. Then:

```sh
./experiments/base.sh --seeds 3 --steps 3000      # control
./experiments/<name>.sh --seeds 3 --steps 3000    # variant, same seeds
```

The harness reports the paired difference against `base` at every eval step, with the error bar
it can honestly support. One seed prints no error bar — do not read a single-seed table as a
verdict.

## Invariants

- **Checkpoints**: little-endian f32, `embed`, per layer `attn_norm, w_qkv, w_o, mlp_norm,
  w_gate_up, w_down`, then `final_norm`, `lm_head`, `alpha`. Append-only, old files must load.
- **Metrics schema**: append-only JSONL, one row per logged step.
- **Shapes**: `hidden_dim <= 1024`, `hidden_dim % num_heads == 0`, `head_dim <= 64` and
  divisible by 4. The asserts live in `ModelConfig::new`.
- **One command encoder per step**, one submit. Anything that reads a result back mid-step
  stalls the queue and costs more than the kernel it measures.
- **`rng` is the only randomness.** A new random draw anywhere changes both arms of every
  pairing equally; a draw from somewhere else breaks the pairing silently.
- **Pacing never changes arithmetic.** `Throttle` sleeps between steps, never inside one, so a
  70% duty run and a 100% duty run see the same loss curve at the same step.

## Reading order for a newcomer

1. `cli/mod.rs` — what the binary accepts.
2. `cmd/train.rs` — what it builds from those flags.
3. `trainer/train_loop.rs` — the step, in order.
4. `nn/forward.rs` — the graph the step dispatches.
5. `nn/builder.rs` — where every buffer and binding in that graph comes from.
6. `docs/KERNELS.md` — what each shader computes, the layout it assumes, and how to read a run.
7. `experiments/run.sh` + `README.md` — how to compare two ideas without fooling yourself.
