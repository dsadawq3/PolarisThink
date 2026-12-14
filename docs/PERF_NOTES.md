# Step budget notes: what a step costs, and where the remaining waste is

Companion to `PERF.md` section 7. That section holds the conclusions; this one holds the method,
the full numbers, and the arithmetic behind every "one-line fix" so the next change can be
written without re-deriving it.

Everything here was measured on the reference model (`d = 192`, 6 layers, 6 heads,
`intermediate = 512`, `seq_len = 256`, `batch = 16`, v3 GEMM selection, AdamW, `qk_norm` on,
`train_depth_mix` on) in one run at commit `2f572d0` plus the budget instrumentation.

**Every number in this file is historical.** It was measured at commit `2f572d0`, before
`5f73eb4` (the cross-entropy row computed in registers and the QK-Norm variant specialised per
head width, pass sum 79.37 -> 77.07 ms), so the absolute columns and the pass table no longer
describe the current build. The method sections — what the budget measures, how the window is
chosen, how a change is judged against it — remain valid.

## What the budget measures

`--profile-step` sums the GPU's timestamp pairs: how long the kernels run. A step is more than
that — the host loads a batch, records a command buffer, submits, waits, reads scalars back and
sleeps — so `src/trainer/budget.rs` times those phases in the same run and prints them under the
pass table.

The window is the **sink interval that contains the profile step**: the device is only waited on
every `SINK_EVERY_STEPS = 8` steps (and on logged steps), so any other window would charge eight
steps of GPU work to the wall clock of one. Step 40 is a sink, so the window is steps 33-40 and it
closes on exactly one `Maintain::Wait`.

A step's wall clock is taken from the first statement of the step to the first statement of the
next one, so it contains everything the operator pays for: the readback, the guard arithmetic, the
progress row. The block is printed at the first step *after* the window, because that is the first
moment the last step of the window has a complete clock; a window that ends with the last step of
the run is closed on the way out of the loop.

Phases, and what each one is bound to:

| phase | call site | what it is |
|---|---|---|
| batch load + upload | `dataloader.next_batch` + two `write_u32_buffer` | host copy of 2 × 16 KiB into staging |
| host encode, fwd+bwd | `create_command_encoder` + `forward_backward_accum` | 213 of the 215 passes |
| host encode, optimizer | `step_optimizer` + `resolve_profiler` | 2 passes, 40 uniform writes |
| submit | `queue.submit(finish())` | one submission per micro-batch |
| device wait | `device.poll(Maintain::Wait)` | the sink, once per window |
| readback + its drain | the two `read_buffer` calls | 8 bytes, and a full `poll(Wait)` each |
| readback (profile table) | `print_profile` | maps the timestamp buffer, prints 43 rows |
| pacing sleep | `throttle.pace` | 0 at `--gpu-duty 100` |
| unaccounted | — | guard, telemetry row, progress line |

## What it printed

Same command as `PERF.md` section 1, `--steps 45 --profile-step 40 --gpu-duty 100`:

```
  ┌─── GPU PROFILE, step 40 (sum of pass times: 79.23 ms over 215 passes) ───
  ...
  └─── 215 passes: 81 forward, 132 backward, 2 optimizer ───

  ┌─── STEP BUDGET, steps 33-40 (8 steps, 80.70 ms of wall clock each) ───
  │ batch load + upload                0.16 ms    0.2%  total 1.3 ms
  │ host encode, fwd+bwd               3.51 ms    4.3%  total 28.1 ms
  │ host encode, optimizer             0.24 ms    0.3%  total 1.9 ms
  │ submit                             0.35 ms    0.4%  total 2.8 ms
  │ device wait at the sink           47.13 ms   58.4%  total 377.0 ms
  │ readback + its drain              28.99 ms   35.9%  total 231.9 ms
  │ readback (profile table)           0.09 ms    0.1%  total 0.7 ms
  │ pacing sleep                       0.00 ms    0.0%  total 0.0 ms
  │ unaccounted (host, no queue)       0.23 ms    0.3%
  │ gpu pass times                    79.23 ms   98.2%  step 40, 215 passes, 0.369 ms each
  │ wall - gpu pass times              1.47 ms    1.8%  6.8 us per pass boundary
  └─── host spends 17.4 us recording each pass, 215 passes in the step ───
    per step, ms: 33:3.4  34:3.3  35:235.4  36:4.1  37:4.1  38:4.5  39:4.7  40:386.2
```

## Reading the per-step line

Six of the eight steps cost **3-5 ms** and return immediately from `submit`: the queue absorbs
their work and the host runs ahead. The GPU's time appears in exactly two steps:

- **step 35, 235.4 ms** — a `--log-every 5` step. Its readback is the first thing after the
  submission that blocks, so the host waits there for steps 33-35 to drain.
- **step 40, 386.2 ms** — the sink plus the profiler's own readback.

So the 27 ms/step of "readback + its drain" is not a readback: it is the host blocked at
`poll(Maintain::Wait)` inside `read_buffer` while the GPU catches up. Nothing is lost while the
GPU is the limiter — the queue would simply be deeper — but it hard-caps the pipeline at five
steps, and it means `--log-every` changes the shape of the schedule, not the arithmetic.

The two numbers that matter: `wall` 80.70 ms and `gpu pass times` 79.23 ms. **98.2% of a step is
inside a timestamped pass.** The remaining 1.47 ms contains the 61 `clear_buffer` commands the
profiler cannot see (73.6 MB of fills, ~0.35 ms at the 208 GB/s a residual add reaches), the pass
boundaries, and whatever the timestamp writes themselves cost — so pass boundaries are **at most
1.1 ms, ~5 µs each**, and plausibly less.

That closes the budget: there is no idle GPU between passes worth chasing, and no host stall. The
next millisecond has to come out of a kernel.

## The 215 passes

From `src/nn/forward.rs` + `src/nn/optim.rs`, confirmed by the profiler's summed counts at
`accum = 1`:

```
forward   81 = 1 embedding + 6 x 13 (mix, rms, qkv, rope, qk-norm, attn, out, res, rms,
                                    gate-up, swiglu, down, res) + final norm + lm head
backward 132 = 1 cross-entropy + 6 x 21 + 2 final-norm + 1 dgamma + 1 embedding
optimizer  2 = global grad norm (40 dispatches), AdamW (40 dispatches)
```

21 backward passes per layer, each with its own boundary: 5 GEMMs (dA/dB of down, gate-up, out,
qkv + the LM head's), 3 attention backward, 1 SwiGLU, 2 norm backward + 3 dGamma column sums,
4 residual/attention-out, RoPE, QK-Norm, depth mix, embedding.

At 17.4 µs of host encode per pass this is 3.75 ms of host work per step, 4.7% of the step and the
floor under any further kernel work: nothing makes a step cheaper than ~4 ms without also removing
passes. The 61 clears are the other candidate: `d_mix[l]` and `d_mlp_down[l]` (3.15 MB each,
18.9 MB per set) plus the embedding and LM-head gradients account for most of the 73.6 MB.

## Complete table with derived rates

`ms` is the profiler's total for the label; `per` is per dispatch; the rate is the arithmetic or
the bytes the pass exists to move, divided by its time. GFLOPS as a percentage of the card's
6.17 TFLOPS, GB/s against the **208 GB/s measured** on a residual add (a pure read-read-write
elementwise pass at `b_s x d`).

| pass | ms | x | per | rate | note |
|---|---:|---:|---:|---|---|
| Attention Backward dQ | 7.01 | 6 | 1.17 | 519 GFLOPS, 8.4% | 3.64 GFLOP |
| Attention Backward dK | 6.79 | 6 | 1.13 | 536 GFLOPS, 8.7% | 3.64 GFLOP |
| Gate-Up Forward | 5.81 | 6 | 0.97 | 1664 GFLOPS, 27% | 512 workgroups |
| Gate-Up Backward dA | 5.13 | 6 | 0.86 | 1884 GFLOPS, 31% | v1, 192 workgroups |
| Gate-Up Backward dB | 4.81 | 6 | 0.80 | 2009 GFLOPS, 33% | 48 workgroups |
| Down Backward dB | 3.42 | 6 | 0.57 | 1412 GFLOPS, 23% | 24 workgroups |
| QKV Backward dB | 3.40 | 6 | 0.57 | 1598 GFLOPS, 26% | 27 workgroups |
| Attn Out Backward dB | 3.36 | 6 | 0.56 | 539 GFLOPS, 8.7% | **9 workgroups** |
| Down Backward dA | 3.36 | 6 | 0.56 | 1437 GFLOPS, 23% | 256 workgroups |
| Attention Backward dV | 3.25 | 6 | 0.54 | 372 GFLOPS, 6.0% | 1.21 GFLOP |
| QKV Projection Forward | 3.21 | 6 | 0.54 | 1693 GFLOPS, 27% | 288 workgroups |
| Down Forward | 2.60 | 6 | 0.43 | 1859 GFLOPS, 30% | v1, 192 workgroups |
| QKV Backward dA | 2.52 | 6 | 0.42 | 2157 GFLOPS, 35% | 96 workgroups |
| Causal Attention Forward | 2.36 | 6 | 0.39 | 1028 GFLOPS, 17% | 2.42 GFLOP |
| LM Head Forward | 1.84 | 1 | 1.84 | 1751 GFLOPS, 28% | 1024 workgroups |
| Depth Mix Backward | 1.75 | 6 | 0.29 | 198 MB, 113 GB/s | 21 dispatches in 6 passes |
| LM Head Backward dA | 1.57 | 1 | 1.57 | 2052 GFLOPS, 33% | 192 workgroups |
| CrossEntropy | 1.56 | 1 | 1.56 | 134 MB, 86 GB/s | row read 3x |
| Attn Out Backward dA | 1.37 | 6 | 0.23 | 1325 GFLOPS, 21% | 96 workgroups |
| SwiGLU Backward | 1.35 | 6 | 0.23 | 42 MB, 186 GB/s | sigmoid + traffic |
| Attn Out Forward | 1.32 | 6 | 0.22 | 1373 GFLOPS, 22% | 96 workgroups |
| QK-Norm Backward | 1.29 | 6 | 0.21 | 19 MB, 88 GB/s | 64 lanes for 32 values |
| QK-Norm Forward | 1.28 | 6 | 0.21 | 12.6 MB, 59 GB/s | as above |
| LM Head Backward dB | 1.09 | 1 | 1.09 | 2955 GFLOPS, 48% | 96 workgroups |
| Depth Mix Forward | 1.01 | 6 | 0.17 | 132 MB, 131 GB/s | 21 dispatches in 6 passes |
| RMSNorm 1 Backward | 0.91 | 6 | 0.15 | 9.5 MB, 62 GB/s | `dg[16]` for `dim/64 = 3` |
| RMSNorm 2 Backward | 0.91 | 6 | 0.15 | 9.5 MB, 62 GB/s | as above |
| SwiGLU Forward | 0.74 | 6 | 0.12 | 25 MB, 204 GB/s | at the limit |
| RMSNorm dGamma Sum | 0.59 | 13 | 0.045 | 0.1 MB | 3 workgroups per dispatch |
| Global Grad Norm | 0.58 | 1 | 0.58 | 13.6 MB, 23 GB/s | `SQNORM_GROUPS = 32` |
| Fused AdamW | 0.53 | 1 | 0.53 | 81 MB, 153 GB/s | near the limit |
| RoPE Forward | 0.37 | 6 | 0.06 | 12.6 MB, 204 GB/s | at the limit |
| RoPE Backward | 0.37 | 6 | 0.06 | 12.6 MB, 204 GB/s | at the limit |
| Residual 1/2 Backward | 0.27 | 6 | 0.045 | 9.4 MB, 210 GB/s | at the limit |
| Residual 1/2 Forward | 0.27 | 6 | 0.045 | 9.4 MB, 210 GB/s | at the limit |
| RMSNorm 1/2 Forward | 0.19 | 6 | 0.03 | 6.3 MB, 197 GB/s | at the limit |
| Final RMSNorm Backward | 0.15 | 1 | 0.15 | 9.5 MB, 63 GB/s | as the per-layer one |
| Embedding Backward | 0.09 | 1 | 0.09 | 6.3 MB, 70 GB/s | 786k CAS atomics |
| Final RMSNorm Forward | 0.03 | 1 | 0.03 | 6.3 MB | — |
| Embedding Forward | 0.02 | 1 | 0.02 | 6.3 MB, 315 GB/s | gather, L2 hits |

Grouped: GEMM 44.81 ms (56.6%) at 1.67 TFLOPS = 27.1% of peak; attention 19.41 ms (24.5%) at
688 GFLOPS = 11.1%; the other 15.01 ms (18.9%) at 23-210 GB/s. The step as a whole issues
88.3 GFLOP of useful work in 79.23 ms: 1.11 TFLOPS, 18% of peak.

## GEMM: the grid, not the tile edge

The reference shapes never pad: `m = 4096` is 32 blocks of 128 or 64 of 64, and every `n` is a
multiple of 64 (576, 192, 1024, 2048), so the last column block is full in every one of the 15
products. The one real padding in the family is v3's 128-row tile on a 192-row `dB` output (33%),
and `select_backward_b` already refuses v3 there.

What the tile *does* cost is occupancy. Same kernel, same instruction stream, ordered by grid:

| dB product | output | workgroups (v1) | ms | GFLOPS |
|---|---|---:|---:|---:|
| Out | 192x192 | 9 | 0.560 | 539 |
| Down | 512x192 | 24 | 0.570 | 1412 |
| QKV | 192x576 | 27 | 0.567 | 1598 |
| Gate-Up | 192x1024 | 48 | 0.802 | 2009 |
| LM head | 192x2048 | 96 | 1.090 | 2955 |

Monotone in the grid, 5.5x between 9 and 96 workgroups. The 64x64 tile is the right size for the
output; the *reduction* is what does not scale — each workgroup walks all 4096 rows of `A` and
`dC` by itself, so the machine has 9-27 workgroups' worth of parallelism for a 4096-deep loop.
Splitting the reduction is the fix, and the table above is its ceiling.

The forward and `dA` families have big grids and still land at 1373-2157 GFLOPS on every shape,
i.e. the tile's own ceiling at `k = 192` is ~27%, close to what the `bench --model-shapes` numbers
in `PERF.md` section 2 already said for both variants. Nothing in the shape is wasted there; a
different tile is an experiment for the bench, not a conclusion to draw from this profile.

## Traffic: which passes are at the memory limit and which are not

At 208 GB/s (measured, residual add) a step could move 16.5 GB in 79 ms; inferred from the tiling the model
moves 3-4 GB, so DRAM is not the global limiter. Per pass it decides whether a rewrite can win at all:

- **At the limit (do not touch, or fuse to remove a pass):** residual add 210 GB/s, RoPE 204,
  SwiGLU forward 204, RMSNorm forward 197, SwiGLU backward 186, AdamW 153.
- **Far from it, with traffic to spare:** RMSNorm backward 62 GB/s (3.3x below the limit, and the
  reason is the `dg[16]`/64-lane serial structure), QK-Norm forward 59 (4x below, 64 lanes for a
  32-value head), QK-Norm backward 88, CrossEntropy 86 (three passes over the same 33.5 MB),
  Grad norm 23 (a fixed 32-workgroup grid over 13.6 MB), embedding backward 70 (atomics).
- **Bound by the number of passes, not by bytes:** the depth mix — 21 dispatches per forward and
  21 per backward, each a read-modify-write of a whole `[4096 x 192]` stream, to compute a
  7-term weighted sum; 132 MB and 198 MB respectively at 131 and 113 GB/s.

## The same-class candidates, in detail

The section 5 win was a kernel compiled for the widest case doing guaranteed-zero work at the
actual shape. Four places still do that:

1. **QK-Norm: a 64-lane workgroup for a 32-element head.** `in_bounds = lane < head_dim` selects
   zeros for lanes 32-63 and guards the write, so half the workgroup idles while the 6-step LDS
   tree reduces 64 values of which 32 are zero. Two heads per workgroup (lane bit 5 picks the
   head, 5-step tree) or a template on `head_dim` in the style of `specialise_attn`. Cost: 12.6 MB
   per forward dispatch at 59 GB/s, 19 MB per backward dispatch at 88 GB/s; half the workgroups,
   five reduction steps instead of six, no arithmetic change beyond the tree order.
2. **RMSNorm Backward: `array<f32, 16>` and two 16-iteration loops for `dim = 192`.** Live lanes
   are `dim / 64 = 3`, so 13 of 16 iterations and 13 of 16 `dg` registers are dead, and the whole
   `dg` array is declared regardless. Templating the `16` on `ceil(dim / 64)` (3 here) removes the
   dead iterations and the register pressure: 62 GB/s -> the 197 the forward pass reaches, i.e.
   0.15 ms per dispatch -> ~0.05.
3. **Depth Mix: 42 dispatches for a weighted sum of streams that are already resident.** The
   forward rebuilds `mix[l]` from `l+1` sources with one read-modify-write per source, and the
   pass that follows (RMSNorm 1) immediately reads it again. Fusing the mix into the norm —
   accumulate the `l+1` weighted rows in registers (3 floats per lane at `d = 192`), form the sum
   of squares on the fly, and write `mix[l]` once for the backward to use — removes 21 read-modify
   -writes (66 MB) and 6 passes of the 215.
4. **Global grad norm: 32 workgroups for the whole model.** `SQNORM_GROUPS` was chosen to bound
   CAS contention, and it bounds the bandwidth too: 23 GB/s. The graph is 40 dispatches in one
   pass, so the grid could be `4 * 36` without touching the kernel's arithmetic, at the cost of
   four times the atomics on one scalar.

Two more that are not padding but are passes that exist because a buffer exists: the **residual
adds** (24 passes, 226 MB, at the memory limit — fusing `dst += src` into the producer's store
removes 2/3 of that traffic) and the **CrossEntropy** three-pass row.

## The three fixes, with the arithmetic

**1. CrossEntropy holds the row in registers.** `vocab = 2048` over 64 lanes is 32 floats per
lane: 32 VGPRs, affordable in a kernel that keeps almost nothing else. The max pass fills them,
the sum pass and the gradient pass read them back, and the row is loaded from DRAM once instead
of three times. 134 MB -> 67 MB, 1.56 ms -> ~0.5-0.6 ms: **-1.0 ms, 1.3% of the step**, with the
same summation order and the same tree, i.e. bit-identical. One kernel, no new variant.

**2. QK-Norm at the head width.** 2.57 ms for the pair -> ~1.4 ms: **-1.2 ms, 1.5%**, less if the
two-heads-per-workgroup form also removes the idle-lane register traffic.

**3. Split-K on the three narrow `dB` products.** `Out`, `QKV` and `Down` Backward dB are 10.18 ms
together at 539-1598 GFLOPS because their grids are 9, 27 and 24 workgroups. Four partial sums
over `m = 4096` per output, reduced by one deterministic tree in a second pass: 36-108
workgroups, `+0.6` MB … `+1.8 MB` of partials (cheap), and the rate the same kernel already reaches
at 48 and 96 workgroups. At 2009 GFLOPS: 10.18 -> 6.6 ms (**-3.6 ms**); at 2955: -> 4.1 ms
(**-6.1 ms**). The price is that the sums are grouped differently, so it is not bit-identical with
checkpoints written before it, and its partials need their own buffers in the builder.

After those three, in the same class but smaller: RMSNorm backward template (~0.5 ms), depth mix
fusion (~0.9 ms), grad-norm grid (~0.4 ms), residual fusion into the GEMM epilogue (~0.8 ms).
Together with the three above they are ~9 ms of the 79, i.e. 11%, without touching attention or
the GEMM tiles.

Attention dQ + dK is the largest single pool left (13.8 ms, 8.4-8.7% of peak) and the only one
without a known mechanism: the pass is one 64-lane wave per workgroup holding two `vec4` rows,
so it is latency-bound in the same way the old attention kernels were, and the next step is a
structural change (two query rows per workgroup, or two lanes per query row splitting the key
stream), not a template. It is the item to design after these, not instead of them.

## Caveats

- The profiler's `END_OF_PASS` timestamp writes serialise the queue, so the profiled step is a
  little slower than the seven clean steps around it. The window's mean (80.70 ms) absorbs that;
  `wall - gpu pass times = 1.47 ms` is therefore an upper bound on the pass-boundary cost.
- Host timings on this machine move: the same encode phase measured 13.41 ms/step in one run and
  3.51 ms in the next, same binary, same pass sum. GPU columns repeat to ~0.2%; host columns do
  not.
- Another agent may be using the GPU. A profile whose pass sum is not within ~1% of the commit's
  reference (79.2-79.4 ms here) should be repeated before anything is concluded from it.
- The first run of the instrumentation had the pass table capped at 25 rows; `print_profile` now
  prints every label and closes with the forward/backward/optimizer split, which is where the 215
  above comes from.
