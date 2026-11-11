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

## 7. Not changed, and why

- The v3 tile itself (128x64, 8 rows per thread, k-tile 16). Alternative tilings were not
  measured, so no claim is made about them.
- Any arithmetic: no kernel computes a different sum, in a different order, or in a different
  precision than before this pass.
