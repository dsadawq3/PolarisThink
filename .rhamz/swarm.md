# PolarisThink swarm contract

Shared rules for every agent working in `C:\Users\PC MOD\PolarisThink` at the same time.
Read this before your first edit. It exists because several agents edit one Rust crate in
parallel: the tree only has to make sense as a whole at the end, so nobody wanders.

## What the project is

A single-binary Rust trainer for small LLMs on an AMD RX 580 through Vulkan compute
(`wgpu`). Everything (forward, backward, AdamW, Muon, checkpoints) runs on the GPU; there is
no PyTorch anywhere. The binary has four commands: `train`, `generate`, `bench`, `info`.

The crate was just split from monoliths into modules. Do not merge them back.

## Hard rules

1. **Only edit files inside your write domain.** Another agent is editing the rest right now.
2. **`cargo check` is the only verification you run.** Concurrent edits mean errors in files
   you do not own are expected: read the path in each error and ignore everything that is not
   yours. Do not try to fix other agents' files, do not run `cargo test`, do not run the
   trainer, do not touch the GPU (one exception: agent B's short benchmark).
3. **No placeholders.** No `TODO`, `unimplemented!()`, "left for later", commented-out code.
   Everything you write must compile and be complete.
4. **Match the existing code.** Comments explain *why*, in the same voice and density as the
   surrounding code. No emoji in code or comments, no personal pronouns, no AI attribution.
5. **Keep the public interfaces below exactly.** Add to them, never rename or re-shape them.
6. **Never change the checkpoint byte layout** (see below) or the arithmetic of the model.
   This is a performance and structure pass, not a new model.
7. Do not touch: `src/main.rs`, `src/cli/mod.rs`, `Cargo.toml`, `src/vulkan/engine.rs`
   (agent A owns the last one). Ask the parent agent if you think you must.

## Interfaces that already exist (do not re-invent)

```rust
// src/runtime.rs
runtime::Throttle::new(duty_percent: f32, step_delay_ms: u64, cooldown_every: usize, cooldown_ms: u64) -> Throttle
throttle.observe_step(step_duration: Duration) -> Option<f64>   // Some(ms) on a >3x anomaly
throttle.pace(step: usize) -> Duration                          // blocks, returns slept time
throttle.is_limiting() / duty_percent() / ema_step_ms() / paused() / slow_steps()
runtime::check_vram_budget(engine: &VulkanEngine, max_vram_mb: u64) -> anyhow::Result<()>
runtime::apply_gemm_override(choice: Option<&str>) -> anyhow::Result<()>   // sets POLARIS_GEMM

// src/data/mod.rs
enum Tokenizer { Byte(ByteTokenizer), Bpe(BpeTokenizer) }   // plus vocab_size/bos/eos/encode/decode
tokenizer.extend_token_bytes(id: u32, out: &mut Vec<u8>)

// src/nn
model.optim: OptimConfig { beta1, beta2, eps, muon_momentum }   // CLI sets it after build
model.forward_backward(kernels, encoder)                        // clears grads, then fwd+bwd
```

`Trainer` already holds `engine`, `kernels`, `model`, `dataloader`, `telemetry`, `args`,
`critic`, `tokenizer`, `throttle`. Its fields are private to the `trainer` module tree, and
every `trainer/*.rs` file is a child of it, so all of them may use those fields.

`TrainingArgs` already carries `accum`, `gpu_duty`, `step_delay_ms`, `cooldown_every`,
`cooldown_ms`, `max_vram_mb` and the existing fields.

## Checkpoint format (frozen)

Little-endian f32, in this exact order, element counts implied by the model config:
`embed`, then per layer `attn_norm, w_qkv, w_o, mlp_norm, w_gate_up, w_down`, then
`final_norm`, `lm_head`, `alpha` (identity-initialised depth-mixing table, optional tail for
checkpoints written before it existed). `nn/checkpoint.rs` and `trainer/checkpoint.rs` must
stay byte-compatible: a checkpoint from the previous build has to load.

## Metrics schema (append-only)

`StepMetrics` in `src/telemetry/mod.rs` is written as JSONL and parsed by `ab_report.py` and
`experiments/report.py`. Add fields, never rename or remove them.

## Write domains

| Agent | Files |
|---|---|
| A — runtime, heat, stability | `src/runtime.rs`, `src/vulkan/engine.rs`, `src/trainer/mod.rs`, `src/trainer/train_loop.rs`, `src/trainer/profile.rs`, `src/telemetry/mod.rs` |
| B — kernels, performance | `src/kernels/**` except `src/kernels/mix.rs`, `src/cmd/bench.rs`, `PERF.md` |
| C — model core | `src/nn/**` except `src/nn/optim.rs` and `src/nn/muon.rs`, plus `src/kernels/mix.rs` |
| D — data, IO, probe | `src/data/**`, `src/cmd/train.rs`, `src/cmd/generate.rs`, `src/text/**`, `src/trainer/{probe,eval,checkpoint}.rs` |
| E — experiments, docs | `experiments/**`, `*.sh`, `ab_report.py`, `README.md`, `.gitignore`, `docs/**` (no Rust) |

## Report format

Reply with: files touched, what changed and why (one line each), what you verified, what is
still open, and a final line

`STATUS: done | partial | blocked — <phrase>`
