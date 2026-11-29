# PolarisThink performance notes

Everything below was measured on the machine the trainer runs on, unless a line says
`inferred`. Numbers marked `measured` are single-run observations of the GPU's own timestamp
queries or of the GEMM microbenchmark in `src/cmd/bench.rs`; nothing here is copied from a
vendor spec sheet except the 6.17 TFLOPS peak the percentage column divides by.

## Setup

- Radeon RX 580 (Polaris 10, 36 CU, 2304 stream processors, wave64), Vulkan driver 22.5.1,
  FP32 peak 6.17 TFLOPS, 256-bit GDDR5.
- Model, the A/B configuration: `d=192`, 6 layers, 6 heads (`head_dim = 32`),
  `intermediate = 512`, `seq_len = 256`, `batch = 16` (= 4096 tokens/row block), vocab 2048 BPE.
- Corpus `data_train_lit2048.bin`, tokenizer `bpe_assets_2048.json`, seed 1.
- Every GEMM of this model has `m = batch * seq_len = 4096`. The five weight matrices per
  layer and the LM head give exactly five `m x k x n` uniforms, and each of them appears three
  times in a step: forward `C = A·B`, `dA = dC·Bᵀ`, `dB = Aᵀ·dC`.

```
QKV       4096x192x576      out       4096x192x192      gate+up   4096x192x1024
down      4096x512x192      lm head   4096x192x2048
```

Reproduce:

```
cargo build --release
target/release/PolarisThink train --hidden-dim 192 --num-layers 6 --num-heads 6 \
  --intermediate-dim 512 --seq-len 256 --batch-size 16 \
  --data-file data_train_lit2048.bin --bpe-assets bpe_assets_2048.json \
  --steps 45 --profile-step 40 --log-every 15 --save-every 999999 \
  --checkpoint-dir checkpoints_perf --metrics-file perf_profile.jsonl

target/release/PolarisThink bench --model-shapes --variant both --warmup-iters 3 --bench-iters 30
```

`bench --model-shapes` times the five shapes forward, `dA` and `dB`, both kernels, in one
invocation. `--variant both` pairs v1 against v3; `auto` marks the kernel `GemmVariant::select*`
actually hands to the trainer.

## 1. Per-kernel profile of one training step (measured)

`--profile-step` records a timestamp pair around every dispatch. Step 40, before any change,
sum of all pass times 131.84 ms. The telemetry of the same run reports 31097 tokens/s at step
30, i.e. 131.7 ms per step for 4096 tokens, so the pass sum is the whole step: the host is not
the limiter.

| kernel (label in the profiler) | ms | share | dispatches | ms/dispatch |
|---|---:|---:|---:|---:|
| Attention Backward dK | 21.51 | 16.3% | 6 | 3.585 |
| Attention Backward dQ | 15.84 | 12.0% | 6 | 2.640 |
| Attention Backward dV | 14.62 | 11.1% | 6 | 2.437 |
| Causal Attention Forward | 10.69 | 8.1% | 6 | 1.782 |
| Gate-Up Forward | 5.82 | 4.4% | 6 | 0.970 |
| Gate-Up Backward dB | 5.74 | 4.4% | 6 | 0.957 |
| Gate-Up Backward dA | 5.73 | 4.3% | 6 | 0.955 |
| QKV Backward dB | 5.64 | 4.3% | 6 | 0.940 |
| Down Backward dB | 5.59 | 4.2% | 6 | 0.932 |
| Attn Out Backward dB | 5.59 | 4.2% | 6 | 0.932 |
| Down Backward dA | 3.36 | 2.5% | 6 | 0.560 |
| QKV Projection Forward | 3.21 | 2.4% | 6 | 0.535 |
| Down Forward | 2.73 | 2.1% | 6 | 0.455 |
| QKV Backward dA | 2.53 | 1.9% | 6 | 0.422 |
| LM Head Backward dA | 2.31 | 1.8% | 1 | 2.310 |
| LM Head Forward | 1.84 | 1.4% | 1 | 1.840 |
| Depth Mix Backward | 1.79 | 1.4% | 6 | 0.298 |
| CrossEntropy Forward/Backward | 1.63 | 1.2% | 1 | 1.630 |
| LM Head Backward dB | 1.40 | 1.1% | 1 | 1.400 |
| Attn Out Backward dA | 1.37 | 1.0% | 6 | 0.228 |
| Attn Out Forward | 1.33 | 1.0% | 6 | 0.222 |
| QK-Norm Backward | 1.29 | 1.0% | 6 | 0.215 |
| QK-Norm Forward | 1.29 | 1.0% | 6 | 0.215 |
| SwiGLU Backward | 1.27 | 1.0% | 6 | 0.212 |
| Depth Mix Forward | 1.01 | 0.8% | 6 | 0.168 |
| 15 further passes, below the 25-row print cap | 6.71 | 5.1% | — | — |

The capped tail is embedding forward/backward, `RMSNorm 1/2` forward/backward plus the two
`dGamma` column sums, RoPE forward/backward, SwiGLU forward, the global grad-norm reduction and
the fused AdamW pass. Their 5.1% is an upper bound for any housekeeping work left to shave.

Cross-check between the two measurements: the profiler's per-dispatch dB times (0.940, 0.957,
0.932, 0.932) agree with the microbenchmark's v3 dB times below (0.948, 0.950, 0.952, 0.952) to
within 2%. The forward GEMMs disagree by up to 13% (profiler is lower), which is why the tuning
decision below is based on the microbenchmark's paired numbers and not on a single-profile delta.

## 2. GEMM microbenchmark (measured)

Method: `--warmup-iters 3 --bench-iters 30` gives three interleaved rounds of ten dispatches per
kernel per shape. Rounds alternate kernel order (A B, then B A) and each kernel runs its batch
back to back, so both kernels of a pair see the same clock and power state; the reported number
is the fastest batch. An unpaired measurement on this machine is worthless: repeating the same
command with the same binary on the same shape moved the result between 0.61 ms and 1.14 ms
(±50%) depending on what else the desktop and other agents were doing. Paired, the same
measurements repeat to better than 1%.

`v1` = 64x64 tile, 4x4 per thread, scalar loads. `v3` = 128x64 tile, 8x4 per thread, float4
loads and stores. Both accumulate over k (or the reduction axis) in the same ascending order of
16-wide tiles, so they are bit-identical, not just equivalent. That is why the selection below
can switch between them without touching the arithmetic of the model.

### Forward, `C[m x n] = A[m x k] · B[k x n]`

| shape | v1 ms | v3 ms | selected | selected GFLOPS | % of 6.17 peak | delta v3 vs v1 |
|---|---:|---:|---|---:|---:|---:|
| 4096x192x576 | 0.752 | 0.613 | v3 | 1477 | 23.9% | +22.6% |
| 4096x192x192 | 0.317 | 0.262 | v3 | 1154 | 18.7% | +21.0% |
| 4096x192x1024 | 1.247 | 0.988 | v3 | 1630 | 26.4% | +26.2% |
| 4096x512x192 | 0.451 | 0.489 | v1 | 1784 | 28.9% | -7.6% |
| 4096x192x2048 | 2.413 | 1.872 | v3 | 1721 | 27.9% | +28.9% |

### Backward dA, `dA[m x k] = dC[m x n] · B[k x n]ᵀ` (reduction over n)

| shape | v1 ms | v3 ms | selected | selected GFLOPS | % of 6.17 peak | delta |
|---|---:|---:|---|---:|---:|---:|
| 4096x192x576 | 0.520 | 0.438 | v3 | 2071 | 33.6% | +18.9% |
| 4096x192x192 | 0.313 | 0.245 | v3 | 1231 | 19.9% | +27.4% |
| 4096x192x1024 | 0.889 | 0.915 | v1 | 1812 | 29.4% | -2.8% |
| 4096x512x192 | 0.716 | 0.575 | v3 | 1400 | 22.7% | +24.6% |
| 4096x192x2048 | 1.525 | 1.925 | v1 | 2112 | 34.2% | -20.8% |

### Backward dB, `dB[k x n] = A[m x k]ᵀ · dC[m x n]` (reduction over m = 4096)

| shape | v1 ms | v3 ms | selected | selected GFLOPS | % of 6.17 peak | delta |
|---|---:|---:|---|---:|---:|---:|
| 4096x192x576 | 0.578 | 0.948 | v1 | 1568 | 25.4% | -39.0% |
| 4096x192x192 | 0.574 | 0.952 | v1 | 526 | 8.5% | -39.7% |
| 4096x192x1024 | 0.815 | 0.950 | v1 | 1977 | 32.1% | -14.3% |
| 4096x512x192 | 0.576 | 0.952 | v1 | 1398 | 22.7% | -39.5% |
| 4096x192x2048 | 1.106 | 1.420 | v1 | 2911 | 47.2% | -22.1% |

The `dA` row for 4096x192x1024 was -11.9% in an earlier run and -2.8% here; v1 is not worse
than v3 on that shape in either run, but the margin is inside the run-to-run spread of the
machine, so treat it as a tie rather than a win.

## 3. Where the ~132 ms of a step goes

Measured split of the 131.84 ms baseline (shares from the table above):

| group | ms | share |
|---|---:|---:|
| attention, backward (dK + dQ + dV) | 51.97 | 39.4% |
| attention, forward | 10.69 | 8.1% |
| GEMM backward, dB (5 weight matrices incl. LM head) | 23.96 | 18.2% |
| GEMM backward, dA (5 weight matrices incl. LM head) | 15.30 | 11.6% |
| GEMM forward, the four layer matrices | 13.09 | 9.9% |
| LM head forward | 1.84 | 1.4% |
| QK-Norm, RoPE, RMSNorm, SwiGLU, depth mix, embedding, | | |
| cross-entropy, AdamW, grad norm (8.28 printed + 6.71 capped) | 14.99 | 11.4% |

So: attention 47.5%, GEMMs 41.1%, everything else 11.4%. The GEMMs are the part that can be
fixed by choosing a kernel; attention is the part that needs a different kernel.

### Attention (the 47.5%)

`measured`: dK was the slowest kernel in the step at 3.585 ms per dispatch, dQ 2.640, dV 2.437,
forward 1.782. Per layer and head, one (query, key) pair below the diagonal does 3 x 16 vec4
FMA in dK (score, dP, dK accumulation) with `head_dim = 32`, i.e. `head_dim / 4 = 8` useful vec4
lanes out of the 16 the shader always runs.

`inferred` from that structure and the measured time: dK moves 28.8 GFLOP of issued FMA over
its 21.51 ms, i.e. 1.34 TFLOPS, of which half is arithmetic on zeros, so 0.67 TFLOPS of useful
work (11% of peak). Instruction-issue alone would allow 1.2 ms for the same work, so the kernel
spends roughly 18x its issue-bound time waiting: 64 threads per workgroup is one wave, the
kernels hold three 16-deep `vec4` arrays (`q`, `dout`, `dq` = 192 VGPRs) before anything else,
and with that register footprint there is at most one wave per SIMD to hide LDS latency and
`exp`. The kernels are latency-bound, not ALU-bound, which is why the bank-conflict fix in
section 6 changed nothing.

The 2x that structure promised, compiling the inner loops for the head width in use (8 instead
of 16 at `head_dim = 32`), is section 5. It paid 2.3x to 4.4x per pass, not 2x, and the extra is
the register half of the same change: halving the row also halves what a wave holds, which is the
part the 18x waiting time above was made of.

### GEMMs (the 44%)

`inferred` occupancy, from the shader's shared-memory declarations: v3 allocates 25.5 KiB of LDS
per workgroup (17 KiB A + 8.5 KiB B, both double buffered) so two workgroups fit one 64 KiB LDS,
i.e. two waves per SIMD. v1 allocates 17 KiB, so three workgroups and three waves per SIMD
fit. Four waves per workgroup on a wave64 part means one workgroup spans all four SIMDs; a
barrier therefore stalls a whole CU when only one workgroup is resident.

That explains the dB column: its output is only `k x n` (the weight), the smallest grid in the
step, 6 to 64 workgroups for 36 CUs, and v3's 128-row tile both halves that count and pads 33%
of the rows when `k = 192`. v1's 64x64 tile has no tail and 50% more resident workgroups, and
it wins every dB shape by 14 to 40%. The forward and dA directions have a big `m = 4096`, so
the grid is not the constraint there and the wider tile wins, except where the reduction is
long and the output narrow (`down` forward, `lm head`/`gate+up` dA).

## 4. What was changed and what it bought (measured)

Two things, both in `src/kernels/gemm.rs`, both selectable/revertible with `POLARIS_GEMM=v1|v3`:

1. `select_backward_b` now prefers v1 when the v3 grid would have fewer than four workgroups
   per CU or when `k % 128 != 0`; `select_backward_a` prefers v1 when the reduction `n >= 1024`;
   `select` keeps v3 except for `k >= 512 && n <= 192`. Every rule is stated with its measured
   numbers in the code next to it.
2. `src/cmd/bench.rs`: `--model-shapes` (five reference shapes, forward + dA + dB, both
   kernels), paired interleaved timing, best-batch-of-rounds reporting, `auto` marker.

End-to-end, same command and same seed, profile at step 40 before against step 15 after:

| | before | after | delta |
|---|---:|---:|---:|
| sum of pass times | 131.84 ms | 122.85 ms | -8.99 ms, -6.8% |
| tokens/s | 31097 (step 30) | 32270 (step 15) | +3.8% |
| loss at step 15 | 6.1626 | 6.1626 | identical |

The identical loss to four decimals after the kernel switch is the bit-comparability check:
same sums, same order, different tiles.

Per-dispatch, measured in both places, before -> after:

| kernel | before | after | delta |
|---|---:|---:|---:|
| QKV Backward dB | 0.940 | 0.570 | -39% |
| Attn Out Backward dB | 0.932 | 0.560 | -40% |
| Down Backward dB | 0.932 | 0.570 | -39% |
| Gate-Up Backward dB | 0.957 | 0.803 | -16% |
| LM Head Backward dB | 1.400 | 1.090 | -22% |
| Gate-Up Backward dA | 0.955 | 0.845 | -12% |
| LM Head Backward dA | 2.310 | 1.540 | -33% |
| Down Forward | 0.455 | 0.433 | -5% |

Everything not listed is unchanged within the profiler's noise (attention forward moved
10.69 -> 11.02 ms run to run and is not part of the change).

## 5. Attention specialised on head width (measured)

Every attention shader is now a template on `HD4`, the head width in vec4 units, and the registry
compiles it twice at startup: `HD4 = 8` (`head_dim = 32`, the reference model) and `HD4 = 16`
(`head_dim = 64`, the widest the register budget allows). `nn/forward.rs`, `nn/builder.rs` and
`trainer/profile.rs` pick the variant from `config.head_dim` through
`attn_*_pipeline_for(head_dim)`; the old plain `attn_*_pipeline` fields still exist and hold the
`HD4 = 16` variant, so any caller that does not know the width keeps working.

What the width controls: the `array<vec4<f32>, HD4>` register rows (two or three per kernel), the
`array<array<vec4<f32>, HD4>, 32>` LDS tiles, the staging round count (`HD4 / 2` instead of 8) and
every inner-loop trip count. Nothing else: `head_dim`, `num_heads` and the strides stay runtime
uniforms, and the row loops still guard `i < hd4`, so a width narrower than the compiled one keeps
its tail lanes at zero exactly as before.

`measured`, same command, same seed, profile at step 40. `before` is the step-40 profile of
section 1: the attention rows were not touched by the GEMM change of section 4.

| pass | before ms | before ms/dispatch | after ms | after ms/dispatch | delta |
|---|---:|---:|---:|---:|---:|
| Causal Attention Forward | 10.69 | 1.782 | 2.40 | 0.400 | -77.6% |
| Attention Backward dQ | 15.84 | 2.640 | 6.96 | 1.160 | -56.1% |
| Attention Backward dK | 21.51 | 3.585 | 6.78 | 1.130 | -68.5% |
| Attention Backward dV | 14.62 | 2.437 | 3.38 | 0.563 | -76.9% |
| the four attention passes | 62.66 | — | 19.52 | — | -43.14 ms, -68.9% |
| sum of all pass times | 122.85 | — | 79.37 | — | -43.48 ms, -35.4% |

The step sum `before` is the 122.85 ms of section 4, i.e. this tree with the GEMM selection and
the old attention kernels; the -43.48 ms measured matches the -43.14 ms of the four changed passes
to within the 0.4 ms of run-to-run spread. End to end: 32270 -> 49632 tokens/s (+53.8%),
`122.85 / 79.37 = 1.548` as predicted by the pass sum alone, and the loss at step 15 is 6.1626 in
both runs, to the four decimals the log prints. That is the expected outcome and not a proof of
it: the removed terms are `fma(0, 0, acc)`, which is `acc` itself, and the accumulation order of
the live lanes is untouched, so the sums are the same sums. What the test compares, exactly, is in
`attention_matches_cpu_and_is_deterministic` below.

`inferred`: that the gain is 4.4x on the forward pass and 2.3x on dQ rather than the 2x the FMA
count predicts is the register half of the same change. dK drops from three 16-lane `vec4` rows to
three 8-lane ones (192 -> 96 VGPRs of row state) and the forward pass from 128 to 64 (the compiler
may hold fewer, not more), so a SIMD that fits one wave of the old kernel now fits two and has
something to switch to while a wave waits on LDS or `exp` — which is what the 18x waiting time of
section 3 was made of. Not measured directly: this driver reports nothing about occupancy.

Why not `override HD4: u32 = 16u` plus `PipelineCompilationOptions::constants`: wgpu 22 / naga 22
lowers an array length through `array_size`, which evaluates a const-expression, and the constant
evaluator rejects `Expression::Override`. A width that cannot size `array<vec4<f32>, HD4>` cannot
shrink the register rows, so `registry::specialise_attn` substitutes the value into the template
at startup instead; the reasoning is in the module docs of `src/kernels/attention.rs`.

Both widths of one kernel share a single `BindGroupLayout`: the widest is compiled with a reflected
layout and every other width against an explicit `PipelineLayout` built from that same object, so
the bind groups `nn/builder.rs` bakes are valid for either. `attention_matches_cpu_and_is_deterministic`
now covers `head_dim` 16, 20 (neither a variant nor a power of two, so the padding path), 32 and 64
against the f64 CPU reference, checks the backward pass is bit-identical across repeats, and runs
one shape with bind groups baked from the *other* width's layout to prove the sharing.

## 6. Rejected experiment (measured, then deleted)

Hypothesis: the v3 forward kernel's per-thread rows are eight apart (`r = local_id.y * 8`) while
the A tile is padded to 17 floats, so `8 * 17 = 136 == 8 (mod 32)` and the sixteen rows a
workgroup reads at a given k only ever touch four of the 32 LDS banks, i.e. a four-way bank
conflict on every A fetch.

Built as `v4` (identical shader, rows interleaved 16 apart so `17 * r` walks all 32 banks,
same accumulation order) and measured paired against v3 on all five shapes, three runs:

```
4096x192x576   v3 0.553  v4 0.551     4096x512x192  v3 0.479  v4 0.474
4096x192x192   v3 0.236  v4 0.239     4096x192x2048 v3 1.868  v4 1.867
4096x192x1024  v3 0.985  v4 0.987
```

Within 0.5% on every shape, i.e. no effect. The kernel is not shared-memory bound, so the
interleaved variant was deleted rather than left selectable: it is neither faster nor a
different trade-off, only a maintenance cost. `POLARIS_GEMM=v4` does not parse any more.

## 7. The step budget: what the 79 ms is made of (measured)

`--profile-step` sums the GPU's own timestamp pairs; it does not say what a step costs the
operator. `src/trainer/budget.rs` now measures both in the same run and prints a second block
under the pass table: the wall clock of one step split into batch load, host encode, submit,
device wait, readback, pacing sleep and the rest, plus the per-step wall clock of every step in
the window. The pass table also prints every label now instead of the top 25, and closes with the
pass count by stage (forward / backward / optimizer).

The window is the sink interval that contains the profile step, i.e. the span one
`Maintain::Wait` is measured over (`SINK_EVERY_STEPS = 8`); any other window would charge several
steps' GPU work to the wall clock of whichever step the wait landed on.

Same command as section 1, same reference flags. Step 40, pass sum 79.23 ms, window steps 33-40,
wall clock 80.70 ms per step:

| phase | ms/step | share | total, 8 steps |
|---|---:|---:|---:|
| batch load + upload | 0.16 | 0.2% | 1.3 ms |
| host encode, forward + backward | 3.51 | 4.3% | 28.1 ms |
| host encode, optimizer | 0.24 | 0.3% | 1.9 ms |
| submit | 0.35 | 0.4% | 2.8 ms |
| device wait at the sink | 47.13 | 58.4% | 377.0 ms |
| readback + the drain it forces | 28.99 | 35.9% | 231.9 ms |
| readback of the profile table | 0.09 | 0.1% | 0.7 ms |
| pacing sleep (`--gpu-duty 100`) | 0.00 | 0.0% | 0.0 ms |
| unaccounted (host, no queue) | 0.23 | 0.3% | — |
| **wall clock** | **80.70** | 100.0% | 645.7 ms |
| gpu pass times (step 40) | 79.23 | 98.2% | — |
| wall − gpu pass times | 1.47 | 1.8% | 6.8 µs per pass |

Per-step wall clock, ms: `33:3.4 34:3.3 35:235.4 36:4.1 37:4.1 38:4.5 39:4.7 40:386.2`.

Read it like this. Six of the eight steps cost 3-5 ms of host time and return immediately from
`submit`: the queue absorbs the work. The GPU's time shows up in exactly two places, the log
readback at step 35 (235.4 ms) and the sink at step 40 (386.2 ms), and 98.2% of the window's wall
clock is inside a timestamped pass. **The step is the kernels.** There is no hidden host stall and
no idle GPU to recover: the pass table *is* the budget.

The two drains are not a loss while the GPU is the limiter — they only stop the host from running
further ahead. They do mean the queue is never deeper than five steps, and they are why
`--log-every` is a scheduling parameter: a readback calls `Device::poll(Maintain::Wait)`, so every
`--log-every` step (default 5) is a full pipeline drain.

The host's own cost is 3.75 ms of encode for 215 passes (17.4 µs each) plus 0.35 ms of submit and
0.16 ms of load time — 5.3% of the step, entirely hidden behind the GPU today. It is the floor
under any further kernel work: at 215 passes nothing can make a step cheaper than ~4 ms without
also cutting the pass count. The same phase measured 13.41 ms/step in the first run of this
instrumentation and 3.51 ms in the second (62 µs against 16 µs per pass) with the same binary and
the same pass sum; host timing on this machine moves with whatever else runs on the CPU, so treat
the encode column as a range and the GPU columns as the measurement.

### The 215 passes of one optimizer step

Counted from `src/nn/forward.rs`, `optim.rs` and confirmed by the profiler's own sum:

| stage | passes | how |
|---|---:|---|
| forward | 81 | embedding, 13 per layer (`depth mix`, 2 RMSNorm, QKV, RoPE, QK-Norm, attention, out, residual, gate-up, SwiGLU, down, residual), final norm, LM head |
| backward | 132 | cross-entropy, 21 per layer (5 GEMM, 3 attention backward, 2 norm backward + 3 dGamma sums, 4 residual/SwiGLU, RoPE, QK-Norm, depth mix), final norm + dGamma, embedding |
| optimizer | 2 | global grad norm (40 dispatches in one pass), AdamW (40 dispatches in one pass) |
| **total** | **215** | 43 distinct labels |

Pass boundaries cost at most 1.47 ms of the step (6.8 µs each), and part of that is the 61
`clear_buffer` commands (73.6 MB of fills, ~0.35 ms at the 208 GB/s a residual add reaches) that
the profiler cannot see because they are not passes. Merging passes is therefore worth ~1 ms at
most on the GPU; it is worth 17 µs of host time each.

### Ranked: where the 79.23 ms is

`measured`, step 40. Rate = the arithmetic the kernel exists to do, divided by its own time:
GFLOPS for the GEMM and attention families, GB/s of DRAM traffic for the elementwise ones.

| # | pass | ms | share | per dispatch | work / rate | padded? | one-line fix (ceiling) |
|---:|---|---:|---:|---:|---|---|---|
| 1 | Attention Backward dQ | 7.01 | 8.8% | 1.17 | 3.64 GFLOP, 519 GFLOPS (8.4%) | no, `HD4 = 8` is exact | two query rows per workgroup for a second resident wave (+unknown) |
| 2 | Attention Backward dK | 6.79 | 8.6% | 1.13 | 3.64 GFLOP, 536 GFLOPS (8.7%) | no | same shape of change as dQ |
| 3 | Gate-Up Forward | 5.81 | 7.3% | 0.97 | 1.61 GFLOP, 1664 GFLOPS (27%) | no, 512 workgroups | tile, not shape: every forward shape lands at 1373-1859 GFLOPS |
| 4 | Gate-Up Backward dA | 5.13 | 6.5% | 0.86 | 1.61 GFLOP, 1884 GFLOPS (31%) | no | as above |
| 5 | Gate-Up Backward dB | 4.81 | 6.1% | 0.80 | 1.61 GFLOP, 2009 GFLOPS (33%) | no, 48 workgroups | A is re-read once per 64-column block, 16x: a 128-wide column tile halves it (~0.15 ms/layer) |
| 6 | Down Backward dB | 3.42 | 4.3% | 0.57 | 0.805 GFLOP, 1412 GFLOPS (23%) | no, 24 workgroups | split the 4096-long reduction over 4 groups (~0.6 ms) |
| 7 | QKV Backward dB | 3.40 | 4.3% | 0.57 | 0.906 GFLOP, 1598 GFLOPS (26%) | no, 27 workgroups | same split (~0.6 ms) |
| 8 | Attn Out Backward dB | 3.36 | 4.2% | 0.56 | 0.302 GFLOP, **539 GFLOPS (8.7%)** | no, **9 workgroups** | same split, worst case of the three (~1.2 ms) |
| 9 | Down Backward dA | 3.36 | 4.2% | 0.56 | 0.805 GFLOP, 1437 GFLOPS (23%) | no | shorter tile in the reduction, same class |
| 10 | Attention Backward dV | 3.25 | 4.1% | 0.54 | 1.21 GFLOP, 372 GFLOPS (6.0%) | no | one accumulator row per key: lowest rate in the step, needs the same treatment |
| 11 | QKV Projection Forward | 3.21 | 4.1% | 0.54 | 0.906 GFLOP, 1693 GFLOPS (27%) | no | tile |
| 12 | Down Forward | 2.60 | 3.3% | 0.43 | 0.805 GFLOP, 1859 GFLOPS (30%) | no | tile |
| 13 | QKV Backward dA | 2.52 | 3.2% | 0.42 | 0.906 GFLOP, 2157 GFLOPS (35%) | no | tile |
| 14 | Causal Attention Forward | 2.36 | 3.0% | 0.39 | 2.42 GFLOP, 1028 GFLOPS (17%) | no | — |
| 15 | LM Head Forward | 1.84 | 2.3% | 1.84 | 3.22 GFLOP, 1751 GFLOPS (28%) | no, 1024 workgroups | tile |
| 16 | Depth Mix Backward | 1.75 | 2.2% | 0.29 | 132 MB of read-modify-write | 21 dispatches for one weighted sum | fuse into the RMSNorm 1 that consumes it (~0.9 ms) |
| 17 | LM Head Backward dA | 1.57 | 2.0% | 1.57 | 3.22 GFLOP, 2052 GFLOPS (33%) | no | — |
| 18 | CrossEntropy | 1.56 | 2.0% | 1.56 | 134 MB moved, 86 GB/s | the row is read three times | hold the 2048-wide row in registers: two reads and a write (~1.0 ms) |
| 19 | Attn Out Backward dA | 1.37 | 1.7% | 0.23 | 0.302 GFLOP, 1325 GFLOPS (21%) | no | tile |
| 20 | SwiGLU Backward | 1.35 | 1.7% | 0.23 | 42 MB, 31 GB/s | no | sigmoid is the cost, not the traffic |
| 21 | Attn Out Forward | 1.32 | 1.7% | 0.22 | 0.302 GFLOP, 1373 GFLOPS (22%) | no | tile |
| 22 | QK-Norm Backward | 1.29 | 1.6% | 0.21 | 24.6k workgroups, 64 lanes for a 32-wide head | **half the lanes idle, 6-step reduction for 5 needed** | two heads per workgroup (~0.6 ms) |
| 23 | QK-Norm Forward | 1.28 | 1.6% | 0.21 | as above | **as above** | as above (~0.6 ms) |
| 24 | LM Head Backward dB | 1.09 | 1.4% | 1.09 | 3.22 GFLOP, **2955 GFLOPS (48%)** | no, 96 workgroups | the best rate in the step: leave it alone |
| 25 | Depth Mix Forward | 1.01 | 1.3% | 0.17 | 132 MB, 131 GB/s | 21 dispatches | fuse with the mix that builds it (~0.6 ms) |
| 26 | RMSNorm 1/2 Backward | 1.82 | 2.3% | 0.14 | `dim = 192` in a 16-wide `dg` | **13 of 16 loop steps dead** | template on `dim / 64` (~0.5 ms) |
| 27 | SwiGLU Forward | 0.74 | 0.9% | 0.12 | 25 MB, 34 GB/s | no | — |
| 28 | Global Grad Norm | 0.58 | 0.7% | — | 13.6 MB, **23 GB/s** | 32-workgroup grid for 36 CUs | 4x the grid, 4x the atomics (~0.4 ms) |
| 29 | Fused AdamW | 0.53 | 0.7% | — | 81 MB, 153 GB/s | no | at the memory limit, leave it |
| 30 | RoPE fwd/bwd, residuals, RMSNorm fwd, embedding, column sums | 3.08 | 3.9% | ≤0.05 | bandwidth-bound, residual adds run at 208 GB/s | residual: a pass for `dst += src` | fuse into the GEMM store (~0.8 ms) |

Grouped (measured): GEMM 44.81 ms (56.6%) at 1.67 TFLOPS = 27.1% of peak, attention 19.41 ms
(24.5%) at 688 GFLOPS = 11.1%, everything else 15.01 ms (18.9%). The whole step issues
88.3 GFLOP of useful work in 79.23 ms, i.e. 1.11 TFLOPS, 18% of the 6.17 peak — which is what the
telemetry's `tflops` column reports as 1.05.

### The suspects, confirmed or refuted with numbers

- **Embedding Backward: refuted.** One float CAS per element, 786,432 of them over 4096 tokens
  and a 2048-row table, costs **0.09 ms, 0.11%** of the step. Each of the 393k addresses takes two
  atomics on average, and L2 absorbs both.
- **CrossEntropy: confirmed, but the ceiling is 1 ms, not 7.** The kernel reads the 33.5 MB logits
  matrix three times (max, sum, gradient) and writes 33.5 MB again: 134 MB in 1.56 ms is 86 GB/s
  against the 208 GB/s a residual add reaches. `d_logits` is then read once by each LM-head
  backward, 67 MB more, which is already counted in the LM-head rows and is not removable without
  fusing cross-entropy into the `dB` GEMM.
- **RMSNorm Backward: the padding is real and the cost is not.** At `dim = 192` the `dg[16]` array
  and both 16-iteration loops keep 3 live lanes and 13 dead ones, exactly the class of waste the
  attention specialisation removed. It is worth 1.82 ms in total (2.3%), so templating it buys
  ~0.5 ms; it is a maintenance win, not a speed win.
- **The LM-head pair: refuted as a target.** `dB` is the fastest kernel in the step (2955 GFLOPS,
  47.9% of peak, 96 workgroups) and `dA` is 2052 GFLOPS. The two widest reductions are the two
  best-scheduled passes in the model.
- **The 64-column tile: refuted as padding.** Every `n` in the reference model is a multiple of 64
  (192, 576, 1024, 2048) and every `m` is a multiple of 128, so no column block is ever idle; the
  only padding in the family is v3's 128-row tile on a 192-row `dB` output, and
  `select_backward_b` already refuses it. The measured problem is the *grid*, not the edge: the
  same `dB` kernel runs at 539 GFLOPS with 9 workgroups, 1412 with 24, 1598 with 27, 2009 with 48
  and 2955 with 96.

### Three fixes, in the order I would do them

1. **CrossEntropy holds the row in registers** (`src/kernels/loss.rs`). 2048 floats over 64 lanes
   is 32 VGPRs; the max and the sum then come from registers instead of from DRAM. 1.56 ms ->
   ~0.5 ms, **-1.0 ms, 1.3% of the step**, bit-identical: same values, same summation order, only
   two loads of the row removed. Cheapest real millisecond on the list.
2. **QK-Norm puts two heads in one 64-lane workgroup** (or templates the workgroup width on
   `head_dim` the way attention templates on `HD4`). 2.57 ms -> ~1.4 ms, **-1.2 ms, 1.5%**. Same
   class as the section 5 win and the same mechanism, one kernel, ~30 lines.
3. **The three narrow `dB` products get a split reduction** (`Out`, `QKV`, `Down` Backward dB =
   10.18 ms at 539-1598 GFLOPS, 9-27 workgroups). Four partial sums over `m = 4096`, then one
   deterministic tree reduce: 36-108 workgroups, i.e. the grid the same kernel needs to reach
   GateUp-dB's 2009 GFLOPS. **-3.6 ms at 2009 GFLOPS, -6.1 ms at the LM-head's 2955**, 4.5-7.7% of
   the step. The price is a different summation order, so this is the one item on the list that
   gives up bit-identity with existing checkpoints.

Everything above is design: nothing in this section changed a kernel. The pass sum, the loss and
the checkpoint layout at this commit are exactly those of section 5.

## 8. Not changed, and why

- The v3 tile itself (128x64, 8 rows per thread, k-tile 16). Alternative tilings were not
  measured, so no claim is made about them.
- Any arithmetic: no kernel computes a different sum, in a different order, or in a different
  precision than before this pass.

## 8. Cross-entropy registers and QK-Norm at the head width

Both are the same class of waste the attention specialisation removed: a kernel shaped for the
largest case, doing guaranteed-dead work at this model's shape.

| pass | before | after | note |
|---|---:|---:|---|
| CrossEntropy | 1.56 | 0.52 | one row in registers instead of three DRAM passes; **bit-identical** |
| QK-Norm forward | 2.57 (fwd+bwd) | 1.35 | one workgroup per head pair at `head_dim <= 32`, templated like attention |
| sum of passes | 79.37 | 77.07 | step 40, same flags and seed |

`cross_entropy_register_kernel_is_bit_identical` compares the two kernels element by element;
`attention_matches_cpu_and_is_deterministic` and `qk_norm` cover the specialised paths.

**Split-K on the narrow `dB` products is on by default.** The rule selects `Out`, `QKV` and
`Down` in the reference model and leaves `Gate-Up` and the LM head on the plain kernel.

It was switched off for one release because
`split_k_backward_b_matches_cpu_and_follows_the_grid_rule` reproduced a completely wrong tile at
`1024x64x64`. Two defects were behind that, both found and fixed in the same pass:

- the tree reduce read its partials from binding 3 and wrote `dB` at binding 4, the reverse of the
  six-entry layout the split pass and `nn/builder.rs` bake — so it summed the previous step's
  output out of the scratch buffer and left `dB` untouched;
- a split that owns no tile computed `tile_end - tile_begin` in `u32`, wrapped to `0xFFFF_FFFF`
  and walked the reduction four billion times. `select(0u, …, tile_end > tile_begin)` clamps it;
  the zero-tile split still writes its whole slice as zeros, so the reduce stays correct.

The test now poisons the output and the partials with NaN before every dispatch, so a pass that
writes the wrong binding, skips a slice or never runs cannot pass on a zeroed allocation, and it
covers a tile count that is not a multiple of the split factor (`1040` rows = 65 tiles =
17/17/17/14), a ragged `k x n`, and split counts the rule never picks.

Measured on this machine, current build, same tiles on both arms, the only difference
`POLARIS_SPLIT_K=0` (step 11 of a 12-step run, `--gpu-duty 85`, seed 1, reference model):

| pass (total over its dispatches) | split off | split on | note |
|---|---:|---:|---|
| Attn Out Forward dB (`192x192`, 6x) | 3.33 ms | 1.11 ms | −67% |
| QKV Backward dB (`192x576`, 6x) | 3.42 ms | 2.12 ms | −38% |
| Down Backward dB (`512x192`, 6x) | 3.40 ms | 2.10 ms | −38% |
| dB Split-K Reduce (18x) | — | 0.13 ms | the added pass |
| Gate-Up Backward dB (`192x1024`, 6x) | 4.80 ms | 4.84 ms | control: the rule does not split it |
| LM Head Backward dB (`192x2048`, 1x) | 1.09 ms | 1.09 ms | control: the rule does not split it |
| sum of GPU pass times | 77.55 ms | 72.82 ms | **−4.73 ms, −6.1% of the step's GPU time** |

The two controls move by under 1%, which is what makes the three split rows attributable. `dB` is
a different summation order (four partials added ascending) and therefore not bit-identical to the
plain kernel; on this pair of runs the step-12 loss agrees to six decimals (`6.411715` against
`6.411715`) and the gradient norm to seven digits (`0.7966648` against `0.7966647`).

Reproduce: the same command twice, once with `POLARIS_SPLIT_K=0` and once without it. `POLARIS_GEMM`
still turns the split off along with the tile choice, because that switch exists to compare tiles
and nothing else.

Not measured: `dB` sizes outside the reference model. The rule's cut (one workgroup per compute
unit, `m / 16 >= 64`) is the measured part; a different `batch x seq` moves shapes across it and
this build makes no claim about the new side.

**Fused dK+dV loses at this head width, and the reason is a register cliff.** `dK` and `dV` walk
the same `(query, key)` pairs and both recompute `S = q·k` and `P = exp(S − LSE)`, so a fused pass
computes them once: 4.85 GFLOP instead of 6.06, half the `exp`, bit-identical `dqkv` (asserted, not
merely compared — the fusion shares values and never reassociates a chain). Measured on the
reference model, step 11:

| pass | ms | live `HD4` rows | VGPRs | waves/SIMD | GFLOPS |
|---|---:|---:|---:|---:|---:|
| dQ | 6.94 | 3 | ~96 | 2 | 524 |
| dK | 6.85 | 3 | 96 | 2 | 531 |
| dV | 3.37 | 2 | 64 | 4 | 720 |
| dK+dV fused | **11.56** | 4 | 128 | **1** | 420 |

Four rows of `head_dim` floats are intrinsic to a fused dK+dV: `k`, `v`, `dk`, `dv`. At
`head_dim = 32` that is 128 VGPRs, which is exactly the occupancy cliff — `256/128` leaves no room
for a temporary, so the kernel runs **one** wave per SIMD where dK runs two. It computes 20% fewer
flops and needs 531 GFLOPS to break even; it gets 420. dV's 720 GFLOPS on four waves is the same
mechanism in the other direction.

So `CAUSAL_ATTN_BACKWARD_DKV_WGSL` ships compiled and tested but dispatch-gated to
`head_dim <= 16` (`ATTN_DKV_FUSED_MAX_HEAD_DIM`), where four rows are 64 VGPRs and clear the cliff;
a test fails if that constant is raised past 32 without a fresh measurement. Flipping it at the
reference width costs **+1.34 ms per step**. A fusion that avoids the fourth row — dK writing
`p`/`ds` to scratch for a slim dV — would need ~25 MB per layer per step of traffic against a
~2.4 ms saving, and it would materialise the `[S, S]` matrix the attention module is built to avoid,
so it was rejected rather than built.

## 9. Weight tying (measured; off by default)

`--tie-embeddings` (`[model] tie_embeddings`) makes `lm_head` the transpose of `embed`: one
393,216-weight table read in both roles instead of two trained independently. The head keeps its
own buffers, its `Parameter` and every bind group it always had, so no kernel, dispatch or
checkpoint slot changed. What changed:

- `params_with_decay` drops the head, so AdamW and the gradient-sq-norm pass skip it: 3,443,136 ->
  3,049,920 parameters, **-11.4%**.
- `lm_head.val = transpose(embed.val)` after every optimizer step, after a checkpoint load and at
  build (`TRANSPOSE_WGSL`, 16x16 tiled, LDS-skewed).
- `embed.grad += transpose(lm_head.grad)` at the start of `step_optimizer`, before clipping reads
  the norm (`TRANSPOSE_ADD_WGSL`). The head's own gradient is then cleared, so a second optimizer
  step over the same backward cannot fold it twice.

One non-obvious consequence: a tied head cannot start at zero, and the first layer's RMSNorm
renormalises the token vector to unit RMS, so the head's dot with its own row is exactly
`hidden_dim * std`. That diagonal logit is the initial loss: a unit-scale table measured
`loss 187.63`, and even `1/sqrt(hidden_dim)` measured `13.48`. The tied build therefore draws the
shared table at `1 / hidden_dim` (a one-nat diagonal), which puts step 0 at `loss 7.607` against
`ln(2048) = 7.625` — the uniform baseline the untied zero head starts from. The draw stream is the
same either way, only scaled.

### Result: identical flags, 1500 steps, three seeds, paired by seed

Held-out loss (`--eval-batches 16` from `data_val_2048.bin`):

| seed | arm | 250 | 500 | 750 | 1000 | 1250 | 1500 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | untied | 4.31636 | 3.80330 | 3.52218 | 3.37202 | 3.28302 | 3.20257 |
| 1 | tied | **4.11079** | **3.65261** | **3.41734** | **3.28591** | **3.21828** | **3.15698** |
| 2 | untied | 4.28878 | 3.77899 | 3.50099 | 3.34306 | 3.24831 | 3.16224 |
| 2 | tied | **4.10154** | **3.63376** | **3.41866** | **3.29149** | **3.20612** | **3.12115** |
| 3 | untied | 4.26748 | 3.75629 | 3.51088 | 3.34687 | 3.24435 | 3.17130 |
| 3 | tied | **4.11710** | **3.61645** | **3.43037** | **3.28169** | **3.19395** | **3.12619** |

Tied wins every one of the 18 eval points. Gap in nats (untied − tied): seed 1 −0.205/−0.151/
−0.105/−0.086/−0.065/−0.046, seed 2 −0.187/−0.145/−0.082/−0.052/−0.042/−0.041, seed 3 −0.150/
−0.140/−0.081/−0.065/−0.050/−0.045. The advantage is largest early and narrows to ~0.04 nats by
step 1500, where the seed-to-seed spread of the untied arm alone is 0.04 — so the size at 1500 is
at the resolution of one run, but the sign is not: 3 of 3 seeds, 6 of 6 eval points each.

Training loss at the logged steps, seed 1: untied 4.2076 / 3.6338 / 3.3320 / 3.2517 / 3.0108 /
2.9929, tied 4.0008 / 3.4910 / 3.2413 / 3.1740 / 2.9537 / 2.9645.

Cost: **none measurable.** Mean step over the 18 logged steps of each arm, 3 seeds: 81.0 ms untied
against 81.3 ms tied, and the LM head's `dB` GEMM still runs in both arms (it writes the head
gradient the fold consumes), so tying removes only its AdamW and sq-norm passes. The two
transposes move 1.5 MB each, once per step.

Caveat on the comparison: the tied arm is not only tied, it is tied *and* drawn at `1/d` for the
reason above. RMSNorm erases the embedding's scale for everything downstream, so the init change
reaches the loss only through the head diagonal (one nat at step 0, and the untied arm starts at
exactly ln V), which is a handicap on the tied side, not a help.

Kept off by default: the flag changes the model, and an untied run must build the graph it always
built. `cargo test --release --bin PolarisThink` covers both graphs with the same finite-difference
check (`gradients_match_finite_differences`, `tied_gradients_match_finite_differences`); the tied
one skips the head (it is derived, not independent) and checks the embedding, which is the tensor
that now carries both roles.

## 10. Looped (weight-shared) depth: ported, and what it measured here

The recipe (`src/nn/loop_depth.rs`) is `T` applications of one block with three mechanisms: per-pass
residual gates `alpha = sigmoid(theta)` starting at 0.5 (pass 1 ungated), input re-injection
`z_t = w*e + (1-w)*h_{t-1}` with `w = sigmoid(a)` starting at 0.99, and a parameter-free RMSNorm at
the loop boundary. The graph, the backward, the decoder and the checkpoint sidecar now apply it;
`T = 1` dispatches exactly the command stream it always did (the fingerprint test in
`src/nn/tests.rs` compares bit patterns, not tolerances).

**Correctness.** `cargo test` 71 green. The port is held to the CPU reference by
`nn/loop_tests.rs::the_gpu_loop_is_the_cpu_reference` — same weights, `T = 4`, all mechanisms on,
loss within 2e-5 and every gradient (shared block, both token tables, norm gains, the loop's own
scalars) within 5e-4 relative to the reference's largest entry — and to its own numerics by four
finite-difference sweeps, one per ablation. The decoder is held to the training forward by
`looped_decode_matches_the_full_context_forward`: `T = 4`, gates off their start, 24 positions, and
the last row's 64 logits identical bit for bit.

**The A/B** (`experiments/loop_ab.sh`, configs from `experiments/loop_ab_configs.py`, report from
`experiments/loop_ab_report.py`). Book corpus at vocabulary 256 (`data_book256_train.bin`,
2.0M tokens; 236k held out), hidden 8, inter 8, 2 heads, window 64, batch 16: 2000 optimizer steps
= 2,048,000 tokens per arm, seed 1, `lr` 2e-3 with 50 warmup steps and a linear cooldown to 1e-4.
`D1` and `L4` report a bit-identical step-1 loss and gradient norm, so the arms are paired.

| arm | blocks | T | applications | params | held-out nats/token | train | vs D1 | vs D4 | wall s |
|---|---|---|---|---|---|---|---|---|---|
| D1 | 1 | 1 | 1 | 4568 | 3.71203 | 3.52647 | — | +0.05930 | 5.5 |
| D2 | 2 | 1 | 2 | 5032 | 3.66477 | 3.44079 | −0.03760 | +0.02170 | 8.7 |
| D4 | 4 | 1 | 4 | 5960 | 3.65036 | 3.44808 | −0.05930 | — | 15.3 |
| L2 | 1 | 2 | 2 | 4571 | 3.71542 | 3.52456 | +0.00233 | +0.06163 | 9.2 |
| L3 | 1 | 3 | 3 | 4573 | 3.71582 | 3.52395 | +0.00292 | +0.06221 | 12.9 |
| L4 | 1 | 4 | 4 | 4575 | 3.71578 | 3.52395 | +0.00286 | +0.06216 | 16.5 |
| L4 no_inject | 1 | 4 | 4 | 4574 | 3.72076 | 3.53806 | +0.01065 | +0.06994 | 16.2 |
| L4 no_gates | 1 | 4 | 4 | 4569 | 3.71187 | 3.52664 | −0.00036 | +0.05893 | 16.1 |
| L4 no_boundary | 1 | 4 | 4 | 4575 | 3.71607 | 3.52405 | +0.00299 | +0.06228 | 16.0 |

`vs D1` / `vs D4` are the mean of the paired per-eval differences over the last five evaluations
(steps 1200–2000); held-out is the step-2000 value over 16 frozen batches x 1024 tokens.

**Verdict at 5k parameters, 2M tokens.** The loop recovers **−6%** of the depth four real blocks
buy: `D4` is 0.0617 nats better than `D1`, `L4` is 0.0038 nats *worse*. Against its parameter twin
`L4` loses 0.0029 nats (held-out) and costs 3x the wall clock; against its application twin it
loses 0.062. `T = 2, 3, 4` are indistinguishable from each other (spread 0.0004 nats), so the
second, third and fourth pass add nothing measurable even though each one improves the state it is
looking at.

**The mechanism itself works, and the log shows it.** Inside one run the passes do make the state
better: `L4`'s per-pass losses at step 2000 are 3.6138 → 3.5733 → 3.5397 → 3.5239, which is the
recipe's own measured claim (later passes finishing below the first *with* injection). What does
not follow is a better model: with `w` still at 0.992 after 2000 steps, every pass re-reads 99% of
its own input, so `T` passes are `T` near-parallel applications of one block rather than a
composition, and the shared weights end up a compromise whose first pass (3.6138) is worse than
`D1`'s only pass (3.5265). The ablation ordering matches the recipe: removing the injection costs
0.005 nats (the largest single term), removing the boundary norm 0.0003, and removing the gates is
the one change that does not hurt (0.0004 better) — the gates are holding at 0.39–0.72 and halving
each pass's contribution, which at this width is a loss, not a saving.

**Gates did not collapse.** Smallest gate anywhere in any looped run: L2 0.475, L3 0.449, L4 0.447,
no_inject 0.464, no_boundary 0.386, all above the 0.3 tripwire, all logged in every metrics row.

Caveat, stated plainly: this is the recipe's own configuration at a size the recipe does not claim.
The published measurements are 1.4B-parameter models over hundreds of billions of tokens, where a
loop recovers about a third of real depth; a 4.5k-parameter model with an 8-wide residual stream
and 2M tokens is two to three orders of magnitude away from that, and the negative result here is
about *this* scale, not about looped depth.
