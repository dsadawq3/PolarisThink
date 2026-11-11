# PolarisThink swarm contract

Shared rules for every agent working in `C:\Users\PC MOD\PolarisThink` at the same time.
Read this before your first edit.

## What the project is

A single-binary Rust trainer for small LLMs on an AMD RX 580 through Vulkan compute
(`wgpu`). Forward, backward, AdamW, Muon and checkpoints all run on the GPU. Commands:
`train`, `generate`, `bench`, `info`, `inspect`, `tokenize`, `dataset`. The monoliths were
split into modules; do not merge them back.

## Hard rules

1. **Only edit files inside your write domain.** Another agent is editing right now.
2. **`cargo check --message-format short` is your verification.** No `cargo test`, no training
   runs, no A/B experiments, no benchmarks, except the single exception written in your task
   (agent M only). Errors in files outside your domain are expected: ignore them.
3. **No placeholders.** No `TODO`, `unimplemented!()`, dead branches, commented-out code.
4. **Match the code.** Comments explain *why*, in the same voice and density. No emoji in code
   or comments, no AI attribution.
5. **Do not change** model arithmetic, the checkpoint byte layout, existing JSONL metric keys, or
   the meaning of an existing CLI flag.
6. Do not touch `Cargo.toml`, `.rhamz/`, `experiments/`, or `polaris.toml.example`.

## Interfaces (current, do not rename)

```rust
// config: polaris.toml, precedence flag > file > default
struct ResolvedTrain { model: ModelSpec, optim: OptimSpec, data: DataSpec, run: RunSpec, runtime: RuntimeSpec }
// train --config <path> --print-config --emit-config <path> --resume <path>
// inspect <ckpt> [--diff <ckpt>] [--fast] [--config <toml>] [--json] [--top N]
// tokenize --input <text> --output <bin> [--bpe-assets <j>] [--byte]
// dataset --file <bin> [--bpe-assets <j>] [--top N]

// checkpoint v2: polaris_model_step_<N>.{bin,opt.bin,json}; weights layout frozen;
// trainer/checkpoint_format.rs owns the stream order (WeightLayout, TensorSlot).

// trainer: TrainingArgs { ..., resume: Option<PathBuf> }, Trainer { engine, kernels, model,
// dataloader, telemetry, args, critic, tokenizer, throttle, last_loss, interrupt, tokens_seen }
// telemetry: StepMetrics (append-only) + TelemetryLogger::log_step(step, total, loss, lr, vram, paused)
```

## Write domains

| Agent | Files |
|---|---|
| L — observability, explain, docs | `src/telemetry/mod.rs`, `src/trainer/train_loop.rs`, `src/trainer/mod.rs`, `src/cli/mod.rs`, `src/cmd/explain.rs` (new), `src/cmd/mod.rs`, `src/main.rs`, `docs/**` |
| M — kernel subtypes | `src/kernels/attention.rs`, `src/kernels/registry.rs`, `src/nn/{builder,forward}.rs`, `src/trainer/profile.rs`, `PERF.md` |

## Report format

Files touched, what changed and why (one line each), what you verified, what is still open,
and a final line

`STATUS: done | partial | blocked — <phrase>`
