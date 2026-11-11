# PolarisThink swarm contract

Shared rules for every agent working in `C:\Users\PC MOD\PolarisThink` at the same time.
Read this before your first edit.

## What the project is

A single-binary Rust trainer for small LLMs on an AMD RX 580 through Vulkan compute
(`wgpu`). Forward, backward, AdamW, Muon and checkpoints all run on the GPU. Commands:
`train`, `generate`, `bench`, `info`. The monoliths were already split into modules; do not
merge them back.

## Hard rules

1. **Only edit files inside your write domain.** Two other agents are editing right now.
2. **`cargo check --message-format short` is the only verification you run.** No `cargo test`,
   no training runs, no benchmarks, no A/B experiments — the operator owns the GPU and has
   asked for code work only. Errors whose path is outside your domain are expected: ignore
   them, do not fix them.
3. **No placeholders.** No `TODO`, `unimplemented!()`, dead branches, commented-out code.
4. **Match the code.** Comments explain *why*, in the same voice and density. No emoji in code
   or comments, no AI attribution, no first-person pronouns.
5. **Do not change**: model arithmetic, the checkpoint weights layout (listed below), the
   JSONL metrics keys, or the meaning of an existing CLI flag. Everything else is fair game.
6. Do not touch `Cargo.toml` (dependencies are already in place: `toml`, `ctrlc`, `serde`,
   `serde_json`, `anyhow`, `clap`), `.rhamz/`, or `experiments/`.

## Wave-2 interfaces (agreed up front, do not rename)

```rust
// src/config/** (agent G)
struct FileConfig { model: Option<ModelSection>, optim: Option<OptimSection>,
                    data: Option<DataSection>, run: Option<RunSection>,
                    runtime: Option<RuntimeSection> }          // all serde, deny_unknown_fields
struct ResolvedTrain { model: ModelSpec, optim: OptimSpec, data: DataSpec,
                       run: RunSpec, runtime: RuntimeSpec }
fn resolve(raw: &cli::TrainArgs, file: &FileConfig) -> anyhow::Result<ResolvedTrain>  // CLI > file > default
// train --config <path>   --print-config   --emit-config <path>
// new commands: inspect <checkpoint>, tokenize --input <text> --output <bin> [--bpe-assets <j>],
//               dataset --file <bin> [--bpe-assets <j>]      (all three work without a GPU)

// checkpoint (agent H)
//   weights:  polaris_model_step_<N>.bin          byte layout unchanged
//   moments:  polaris_model_step_<N>.opt.bin      raw f32 arrays, order = save order below
//   metadata: polaris_model_step_<N>.json         format_version: 2, has_optimizer_state, tokens_seen
// TrainingArgs gains: resume: Option<PathBuf>      (file or directory: newest step wins)
// Trainer starts at manifest.step + 1 when resuming and restores AdamW m/v and Muon momentum.

// runtime (agent H)
fn install_interrupt_handler() -> Arc<AtomicBool>   // Ctrl-C sets it, the loop checkpoints and exits cleanly
```

Checkpoint weights order (frozen): `embed`, then per layer
`attn_norm, w_qkv, w_o, mlp_norm, w_gate_up, w_down`, then `final_norm`, `lm_head`, `alpha`.

`KernelRegistry` public fields are used directly by `src/nn`, so registry internals may be
refactored but the fields and the `dispatch_*` helpers stay as they are.

## Write domains

| Agent | Files |
|---|---|
| G — CLI, config, commands | `src/cli/**`, `src/config/**` (new), `src/cmd/**`, `src/main.rs` |
| H — checkpoints, resume, Ctrl-C | `src/trainer/**` (all files), `src/nn/checkpoint.rs`, `src/nn/param.rs`, `src/nn/muon.rs`, `src/runtime.rs` |
| K — readability of the core | `src/kernels/registry.rs`, `src/kernels/{gemm,norm,loss,optim,mix,embed,rope,swiglu}.rs` (docs only), `src/nn/{builder,forward,uniforms,config}.rs`, `src/telemetry/mod.rs` |

## Report format

Files touched, what changed and why (one line each), what you verified, what is still open,
and a final line

`STATUS: done | partial | blocked — <phrase>`
