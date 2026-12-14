# Kernels, buffers and how to read a run

This page answers two questions the rest of the documentation does not: **what does each shader
actually compute, on what memory layout, and with what shape constraint**, and **what do the
numbers a run prints mean**. It is the page to read before touching a kernel, and the page to
read while watching a run.

`explain` (below) prints the same information for the step you are about to run, in dispatch
order, straight from the binary:

```sh
cargo run -- explain                        # the whole step, in order
cargo run -- explain --kernel attention     # one family only
cargo run -- explain --stage optimizer      # just the update
cargo run -- explain --cost                 # plus the measured split from PERF.md
```

The order `explain` prints is the order `src/nn/forward.rs` records its passes in. That file is
the source of truth; the table in `src/cmd/explain.rs` has to be updated with it.

## Conventions every family shares

- **Row-major f32.** A tensor `[rows × cols]` is `t[row * cols + col]`. There is no transposed
  or blocked on-device layout anywhere; the GEMM kernels do the tiling in shared memory.
- **Matrices are `m × k` (input) and `k × n` (weight).** `d = hidden_dim`,
  `inter = intermediate_dim`, `vocab = vocabulary`, `rows = batch · seq_len`. Every activation
  the model holds is `[rows × something]`, because the batch and the sequence are multiplied
  into one leading dimension before any kernel sees them.
- **vec4 views.** Kernels that declare `array<vec4<f32>>` read four floats per load, so the
  element count of every buffer they touch must be divisible by 4. `nn/builder.rs` allocates
  whole `vec4`s; a new buffer in that family has to follow.
- **Wave64.** A workgroup is a multiple of 64 threads (one GCN wavefront), so every reduction
  is a per-lane accumulator plus an LDS tree over 64 lanes.
- **Two dispatch shapes.** Fixed 2D grids (`dispatch_workgroups(x, y, 1)`) where the shape is
  known, and the flat virtual grid of `dispatch_1d_safe`
  (`tid = (group.y * 32768 + group.x) * 64 + lane`) for elementwise work, which keeps both
  grid axes inside the 65535 limit for any tensor this model allocates.
- **No [seq × seq] matrix exists.** Attention never materialises scores; only the log-sum-exp
  per row is saved and the probabilities are recomputed in the backward passes.

## Families

### `gemm.rs` — every matmul of the step

**Computes.** Three directions, one equation each:

| direction | equation | lm shape (reference model) |
|---|---|---|
| forward | `C[m×n] = A[m×k] · B[k×n]` | `4096×192 · 192×576` |
| `dA` (input gradient) | `dA[m×k] = dC[m×n] · B[k×n]ᵀ` | reduction over `n` |
| `dB` (weight gradient) | `dB[k×n] = A[m×k]ᵀ · dC[m×n]` | reduction over `m` |

**Layout.** All three row-major. Uniforms are `{ m, k, n, _pad }`, with `m/k/n` meaning fixed
per direction as above; every variant of one direction declares identical bindings (uniform,
two inputs, output), so one bind group serves whichever pipeline runs and only the pipeline and
the grid differ. `dB` is the exception: its tile kernels, the split pass and the reduce compile
against one six-entry layout — shape uniform, `A`, `dC`, `dB`, the split partials, the reduce
uniform — because `registry::dispatch_gemm_backward_b` owns both passes of a split `dB`.

**Variants and the constraint that makes one selectable.**

- `v1`: 64×64 tile, 256 threads (4 Wave64 waves), 4×4 fp32 per thread, scalar loads and stores,
  double-buffered LDS. Any shape: scalar loads bound-check.
- `v3`: 128×64 tile, 8×4 per thread, `vec4` loads and stores, double-buffered LDS. Forward and
  `dB` need `k % 16 == 0 && n % 4 == 0`; `dA` needs `n % 16 == 0 && k % 4 == 0` (its reduction
  axis is `n`). Each rule is a whole-`vec4` stage or store on that axis.
- `v5` (`TILE_WIDE`): generated 128×64 tile, 4×8 per thread, 256 threads (4 waves), 16-deep
  k-tile, single-buffered LDS. 32 accumulators per thread stay under ~64 VGPRs, so four waves
  fit one SIMD, and one 12.8 KiB LDS stage fits four workgroups per 64 KiB compute unit: 16
  waves per CU where `v3`'s ping-pong pair allows 8.
- `v6` (`TILE_DEEP`): generated 128×64 tile, 8×8 per thread, 128 threads (2 waves), 16-deep.
  Same output tile, twice the arithmetic per thread: 64 accumulators cost ~96 VGPRs and half
  the occupancy, traded for twice the FLOPs per LDS word.
- `v7` (`TILE_SMALL`): generated 64×64 tile, 4×8 per thread, 128 threads (2 waves), 16-deep. A
  64-row tile has no tail on the reference output heights (192, 512) and keeps four workgroups
  per CU.

`v5`-`v7` are not hand-written: one Rust generator, `gemm_tile_wgsl`, emits one WGSL module per
(geometry, direction) pair — the three directions are one product with the operand roles
permuted — because naga 22 cannot size an LDS array from a pipeline override. The generated
kernels read every operand as whole `vec4`s, so any source row they address must be a multiple
of 4 (`k % 4 == 0 && n % 4 == 0` forward and `dB`, `n % 4 == 0 && k % 4 == 0` for `dA`); output
rows and columns are guarded in the epilogue, so the output size itself is free. A fourth
geometry, 128×128 (`TILE_BIG`), was measured and not shipped: halving the A re-read traffic did
not pay for the occupancy it cost (`bench/bench-30m-v8.log`: forward 2.507 ms against 1.981 for
the 64×64 tile at `4096×512×1536`), and the constant stays so the measurement can be repeated.

All five accumulate over the reduction axis in the same ascending order of 16-wide tiles, so
switching variant changes the tiling, not the arithmetic — the sums are bit-identical, which
is why a kernel change can be checked against the old loss to four decimals.

Selection is measured, not guessed (`GemmVariant::select*`, `PERF.md` section 2).
`POLARIS_GEMM=v1|v3|v5|v6|v7` forces one kernel (when it supports the shape) and `--gemm` does
the same per run; otherwise:

- **Forward** (`GemmVariant::select`): `v1` when `k >= 512 && n <= 192`, else `v7` when its
  shape constraint holds, then `v3`, then `v1`. The scalar win is the one measured family where
  a long reduction into a narrow output pays: `4096×512×192` (the small model's `down`) is
  0.452 ms on `v1` against 0.537 on `v5` and 0.746 on `v7`. `v7` wins every forward shape of
  both reference models; the 30M table (`m = 4096`, two independent runs, kernels interleaved
  in one round):

  ```text
  shape            v5      v6      v7     (+ v3 for reference, from the 6-kernel run)
  4096x512x1536   2.229   2.181   1.940        2.492      v7 by 15% over v3
  4096x512x512    0.819   0.858   0.742        0.943      v7 by 21%
  4096x512x3328   4.667   4.794   4.239        5.180      v7 by 18%
  4096x1664x512   2.211   2.312   2.168        2.302      v7 by 6%
  4096x512x2048   2.800   3.012   2.574        3.268      v7 by 21%
  ```

  The 128-row tiles lose here for the reason the `dB` rule gives in the other direction: at
  `n = 512..3328` the output has 8..52 column blocks either way, so the taller tile buys
  nothing and costs a wave of residency.

- **`dA`** (`select_backward_a`): `v1` when the output `k < 512` and the reduction `n >= 1024`
  — the 128-row tiles pad a 192-row output and their 8×8 fragment reads four LDS words per
  column group where the scalar kernel reads one `vec4` — else `v6` when `n >= 1024 || k >=
  1024`, then `v5`, then `v3`, then `v1`. Measured per shape on both reference models, best
  batch, kernels interleaved (`bench/bench-model192-all.log`, `bench/bench-30m-t3.log`):

  ```text
  small model (d = 192)        best      large model (d = 512)      best
  k=192 n=576   0.373 v5        v5       k=512  n=1536  2.438 v6    v6
  k=192 n=192   0.183 v5        v5       k=512  n=512   0.896 v5    v5
  k=192 n=1024  0.884 v1        v1       k=512  n=3328  4.546 v6    v6
  k=512 n=192   0.355 v7 (v5 0.418)      k=1664 n=512   2.586 v6    v6
  k=192 n=2048  1.556 v1        v1       k=512  n=2048  3.227 v6    v6
  ```

  The rule leaves one shape on the table: at `k=512 n=192` `v7` measures 18% faster than the
  `v5` it gets, 0.06 ms per layer, and the rule stays simple rather than special-casing a shape
  one model has.

- **`dB`** (`select_backward_b`): `v7` when `n >= 2048 && k >= 512`; else `v3` when its grid
  reaches `36 × 4` workgroups with no 128-row padding (`k % 128 == 0`); else `v1`. `dB`'s
  output is the weight, so it launches the smallest grid of the step and the tile height
  decides how much of the GPU idles: `v1`'s tail-free 64×64 tile keeps three workgroups per CU
  resident and is measured 13..41% faster than `v3` on all five reference shapes of the small
  model (best batch, kernels interleaved):

  ```text
  large model                      small model
  512x1536   v1  2.054  (v7 2.166)   192x1024  v1 0.819  (v7 0.894)
  512x512    v1  0.824  (v7 0.908)   192x2048  v1 1.108  (v7 1.316)
  512x3328   v7  3.984  (v1 9.473)   (Out/QKV/Down are split-K here, not this rule's)
  1664x512   v1  2.054  (v5 2.190)
  512x2048   v7  2.665  (v1 2.742)
  ```

  `k >= 512` is the load-bearing half: at `k = 192` the output is three 64-row blocks and
  `v1`'s four waves beat `v7`'s two by 11..19% even at `n = 2048`, while at `k = 512` the same
  width has eight blocks and `v7`'s leaner single LDS stage wins. `512×3328` is where `v1`'s
  ping-pong pair falls off a cliff (2.4×).

- **split-K** (`db_split_factor`): a `dB` whose 64×64 grid is below one workgroup per compute
  unit (fewer than 36 workgroups) with a long enough reduction (`m / 16 >= 64`) splits the
  reduction four ways. The split kernel walks only its slice of `m` and writes a private
  `k × n` partial at binding 4; `GEMM_BACKWARD_B_REDUCE_WGSL` (label `dB Split-K Reduce`) folds
  the partials in ascending split order, so the result is the same on every run. Measured on
  the reference model, step 40, the same 64×64 kernel at (`PERF.md` section 7):

  ```text
  grid  9 workgroups  539 GFLOPS   (Out,  192x192)
  grid 24            1412          (Down, 512x192)
  grid 27            1598          (QKV,  192x576)
  grid 48            2009          (Gate-Up, 192x1024)
  grid 96            2955          (LM head, 192x2048)
  ```

  The cut is one workgroup per CU: `Out`, `QKV` and `Down` split, `Gate-Up` and the LM head do
  not. Two switches turn the split off: `POLARIS_GEMM` forces one tile for every GEMM, leaving
  nothing for the split to compare against, and `POLARIS_SPLIT_K=0` keeps the tile choice and
  disables only the split.

**Where it sits.** Four shapes per layer (`QKV`, `out`, `gate+up`, `down`) plus the LM head,
each appearing forward, `dA` and `dB`: 15 of the ~40 distinct pass labels (each layer pass
repeats `L` times), and, measured, about 41% of the step's GPU time. A `dB` the split rule
selects runs as two passes, the split kernel plus `dB Split-K Reduce`.

### `attention.rs` — causal self-attention

**Computes.** `out = softmax(Q·Kᵀ · scale + causal mask) · V`, per head, per query row. Forward
keeps one running total per query: a max, a rescaling factor and the running `out`, and saves
only `LSE = log-sum-exp` per (row, head). The backward recomputes the probabilities `p` from
`LSE` instead of storing a `seq × seq` matrix: `dQ` per query row, `dK` per key row, `dV` per
value row.

**Layout.** Q, K and V live in one buffer, `QKV[rows × 3·d]`, with stride `3·d` between a
token's Q start and its K start. Head `h` of a token owns the 8 floats at
`[h·head_dim, (h+1)·head_dim)` inside each of the three slices. `out` is `[rows × d]` and `LSE`
is `[rows × H]`.

**Constraint.** One 64-lane workgroup handles 64 query rows (forward, dQ) or 64 key rows (dK,
dV), streams the other side in 32-row LDS tiles, and holds its own row vectors as 16 `vec4`s in
registers — so `head_dim <= 64` and `head_dim % 4 == 0`. Each thread owns its rows, so no
atomics and no run-to-run variation.

**Where it sits.** Forward: after RoPE (and QK-Norm when enabled), before the output projection.
Backward: `dQ`, `dK`, `dV` in that order after the output projection's `dA`, before QK-Norm
backward and RoPE backward. It is the slowest part of the step (~47% measured) because the
kernels are latency-bound at one wave per workgroup.

### `norm.rs` — RMSNorm, its gradient, and QK-Norm

**Computes.**

- Forward: `y[r, i] = x[r, i] · inv_rms(r) · gamma[i]`, where
  `inv_rms = 1 / sqrt(mean_i(x[r,i]²) + eps)`. It also **writes `inv_rms` per row**, because the
  backward needs it and recomputing it would read the row twice.
- Backward: `dx = inv_rms · (dy·gamma − x · inv_rms² · mean_i(dy·gamma·x))`, plus
  `dgamma_partial[group, i] = Σ_{rows of the group} dy·x·inv_rms`.
- `COLUMN_SUM_WGSL` then adds the per-group partials down each column into `dgamma[i]`.

**Layout.** Rows of `dim` contiguous floats. `rsqrt_var[rows]` is per row, not per group.
`dgamma_partial` is `[ceil(rows / 32) × dim]` because one backward workgroup owns
`RMSNORM_BWD_ROWS = 32` rows.

**Constraint.** `dim <= 1024`: the backward keeps `dim/64 <= 16` accumulator values per lane in
a fixed `array<f32, 16>`. Loops are bound-checked, so a `dim` that is not a multiple of 64 only
leaves the tail lanes idle. Forward and backward must run in that order for the same rows.

**QK-Norm** is the gain-free variant on a head vector: one 64-lane workgroup per (token, head)
reduces the whole head in one LDS buffer, rewrites Q and K in place inside `QKV`, and stores the
two inverse RMS values in `rsqrt_qk[rows · H · 2]`. It needs `head_dim <= 64`. It runs after
RoPE on purpose: a rotation preserves the norm, so normalising afterwards equals normalising
before, and the backward can reuse the normalised values still in `QKV`.

**Where it sits.** `RMSNorm 1` before QKV, `RMSNorm 2` before gate-up, final norm before the LM
head; each followed by its dGamma column sum in the backward.

### `rope.rs` — rotary position encoding

**Computes.** For each adjacent pair `(x0, x1)` of a Q or K head vector at position `p`:
`x0' = x0·cos − x1·sin`, `x1' = x0·sin + x1·cos`, with `theta^(-2i/head_dim)`, `theta = 10000`
and `p = row % seq_len`. With `sign = -1` the same shader is the inverse rotation, which is
exactly what the backward needs.

**Layout.** In place inside `QKV[rows × 3·d]`; V is never touched. One thread rotates one
(token, head, pair).

**Constraint.** `head_dim` even (pairs are adjacent floats); launch is
`rows · H · head_dim / 2` elements on the flat grid.

**Where it sits.** Immediately after the QKV projection (and after the QK-Norm backward, in the
backward pass). It is one of the cheapest passes of the step.

### `swiglu.rs` — the fused feed-forward activation

**Computes.** `out[r, i] = silu(gate_up[r, i]) · gate_up[r, i + inter]`, with
`silu(x) = x · sigmoid(x)`. Backward splits the incoming gradient into both halves:
`d(gate) = d_out · sigmoid(gate) · (1 + gate·(1−sigmoid(gate)))`, `d(up) = d_out · silu(gate)`.

**Layout.** `gate_up[rows × 2·inter]`, the gate half in columns `[0, inter)` and the up half in
`[inter, 2·inter)`, so the two halves of a row are `inter/4` `vec4`s apart. Both directions read
their halves as `vec4` and the backward stores into both halves (no accumulation).

**Constraint.** `inter % 4 == 0` so the up half starts on a `vec4` boundary; `rows` is free.

**Where it sits.** Between the gate-up GEMM and the down GEMM, forward; between `dA` of down and
`dB` of gate-up, backward.

### `embed.rs` — embedding gather and scatter

**Computes.** Forward is a gather: `out[t] = weight[token[t]]`. Backward is a scatter-add:
`weight.grad[token[t]] += d_out[t]`, with a float CAS atomic per element because two tokens of
one batch can hit the same row.

**Layout.** `weight[vocab × d]` row-major, read as `vec4` in the forward (`d % 4 == 0`), scalar
`f32` in the backward. `tokens[rows]` are u32 ids. A token id `>= vocab_size` writes a zero row
and is skipped by the backward, so padded batches cannot read past the table.

**Where it sits.** First pass of the step; the scatter is the last pass of the backward. Its
gradient is the only place in the model where an atomic is part of the arithmetic.

### `mix.rs` — depth mixing and the residual add

**Computes.**

- Forward, one dispatch per (layer, source): `mix[l] += alpha[l][j] · X_j`, where `X_0` is the
  embedding and `X_j` the output of block `j`. `mix[l]` is zeroed by `forward_pass` first.
- Backward: `dX_j += alpha[l][j] · d_mix[l]` and, in the same grid-stride pass,
  `alpha.grad[l][j] += dot(d_mix[l], X_j)`.
- Residual add: `dst += src`, used for both forward residual connections and, in the backward,
  to fold the block gradient into the accumulator.

**Layout.** Everything is `array<vec4<f32>>`; the depth-mix scalar is not in a uniform but in
VRAM, addressed by an index baked into the bind group, so no uniform is rewritten per step.
`alpha` is `[L × L]`, layer-major; identity at init, which makes the mixed graph bit-identical
to a plain residual chain.

**Constraint.** Buffers padded to a multiple of 4 floats. The backward launches a fixed
`SQNORM_GROUPS = 32` grid and strides over the tensor, so exactly 32 workgroups contend on the
alpha gradient.

**Where it sits.** Mixed input at the head of every block; its gradient after the block's
normalisation backward; residual adds after both projections.

### `loss.rs` — cross-entropy and the gradient norm

**Computes.** One 64-lane workgroup per row: row max, sum of `exp`, then
`loss_out += mean_i(−log p[target])` and `d_logits[r, i] = (softmax_i − onehot_i) / rows`.
Dividing each row by `rows` makes the atomic sum over rows the **mean** loss, so the kernel
writes the loss scalar and the gradient in one pass.

`GRAD_SQNORM_WGSL` is the other half of the family: it sums `grad²` over a tensor into one
scalar, with a fixed 32-workgroup grid striding the tensor so only 32 atomic updates contend.

**Layout.** `logits[rows × vocab]`, `targets[rows]` (u32), `d_logits[rows × vocab]`,
`loss_out[1]` kept as `atomic<u32>` because every row adds into it. The row is walked with a
stride of 64, so `vocab` need not be a multiple of 64 (it is a multiple of 4 because the LM head
reads it as `vec4`). `GRAD_SQNORM` reads `array<vec4<f32>>`, so the tensor must be a multiple of
4 floats.

**Constraint.** `loss_out` must be zero before it runs: the training prologue clears it, and
`loss_only` (evaluation) clears it explicitly because evaluation never runs that prologue.

**Where it sits.** After the LM head, before the whole backward; the norm reduction is the
first pass of the optimizer step and its scalar is what `grad_norm` in the metrics file reports.

### `optim.rs` — AdamW and Muon

**Computes.**

- AdamW, per element: `g' = g · min(1, max_grad_norm / (sqrt(Σg²) + 1e-6))`,
  `m = β1·m + (1−β1)·g'`, `v = β2·v + (1−β2)·g'²`,
  `p = p·(1 − lr·wd) − lr · m̂ / (sqrt(v̂) + eps)` with `m̂, v̂` bias-corrected by `step`.
  `max_grad_norm <= 0` disables the clip; `step` is 1-based and drives both corrections, which
  is why a resumed run must restore it with the moments.
- Muon (hidden matrices only, `--muon-lr > 0`): Nesterov momentum, Frobenius normalisation, two
  quintic Newton–Schulz steps `X ← aX + b(XXᵀ)X + c(XXᵀ)²X` built from the GEMM pipelines, then
  `param = param·(1 − lr·wd) − lr·update`, scaled by `sqrt(cols/rows)` so the update RMS does not
  shrink for wide matrices.

**Layout.** Every tensor is `array<vec4<f32>>` with `count_vec4 = elements / 4`; every parameter,
gradient and moment buffer is padded to a multiple of 4 floats. One flat 2D dispatch mapping
serves all five Muon kernels.

**Where it sits.** After the last micro-batch of an accumulation group: global gradient norm,
then one AdamW pass over every parameter (weight decay only on 2D matrices), then the Muon
sequence for each hidden matrix.

## How to read a training run

### The console

`--progress` decides what the run prints; the JSONL file is unaffected.

| mode | what you see |
|---|---|
| `milestones` (default) | the table: one row per `--log-every` steps |
| `steps` | one line rewritten in place every step: step/total, loss, Δloss since the last log, lr, tok/s, realized duty, ETA. It needs a terminal; redirected, it falls back to `milestones` so a log file never fills with carriage returns |
| `off` | nothing per step; the metrics file still gets its row |

On a `steps` line, a `~` in front of the loss means "carried over from the last logged step" —
the loss is only read back every `--log-every` steps, because a readback stalls the queue.

`--target-loss <n>` prints exactly one `TARGET REACHED step=N loss=…` line the first time a
logged loss drops below `n`, and the run keeps going. A target is a milestone, not a stop.

### What to watch

- **Loss slope over 250 steps, not over 5.** Compare the mean of the last ~50 logged rows with
  the mean of the first ~50. A noisy but falling curve is healthy; two windows 250 steps apart
  that differ by less than the noise are a flat run: the LR is too low, the data is too easy, or
  the model is already at the floor of what it can fit.
- **`grad_norm` rising means the LR is too high or the data is unbalanced.** It is measured
  **before** clipping, so a run that quietly relies on `--grad-clip` shows it here: the optimizer
  scales every gradient by `max_grad_norm / grad_norm`. A norm that climbs for a few hundred
  steps and then spikes is the usual precursor of a loss blow-up; a norm that is pinned far
  above the clip value means the clip, not the LR, is setting your effective step size.
- **Duty below the requested value means the host is the bottleneck.** `--gpu-duty` asks for a
  percentage of wall clock on the GPU; if `paused_ms` in a row is much smaller than the
  pacing requested, the host (batch upload, encoder, validation, a slow disk) is already taking
  longer than the GPU needs, and lowering the duty further does nothing. In `steps` mode the
  `duty` column is the realized value, smoothed.
- **`step_duration_ms` flat while `tokens_per_second` drops** is a thermal downclock: the same
  wall time bought fewer tokens. The watchdog prints a `STEP … Nx the average` warning when a
  step suddenly costs several times the running average; that is the same event caught early.
  Check the GPU clock, airflow and `--gpu-duty` before blaming a kernel.
- **`tflops` is an estimate, not a measurement.** It is `6 · params · tokens / time`, the usual
  forward+backward flop count. Treat it as a proxy for "how much work per second", and read the
  real per-kernel split from `--profile-step` or `explain --cost`.

### The metrics keys

One row per logged optimizer step in the JSONL file (`--metrics-file`). Append-only: never
rename a key, readers look rows up by name.

| key | unit | meaning |
|---|---|---|
| `schema` | int | row schema version (currently 4: 2 appended `loss_delta`/`grad_norm`/`tokens_seen`, 3 the `acc_*` keys, 4 the `loop` object) |
| `step` | index | optimizer step (global; resumed runs continue the count) |
| `total_steps` | steps | planned length of the run |
| `loss` | nats | mean cross-entropy over the step's micro-batches |
| `loss_delta` | nats | this row's loss minus the previous row's; `0.0` on the first row |
| `perplexity` | - | `exp(loss)`, `inf` once loss ≥ 20 |
| `learning_rate` | - | LR applied at this step |
| `grad_norm` | - | global L2 norm of every gradient, **before** clipping |
| `tokens_seen` | tokens | cumulative tokens consumed, resumed runs included |
| `tokens_per_second` | tokens/s | tokens of the period / wall time of the period |
| `tflops` | TFLOP/s | `6 · params · tokens / period` |
| `vram_mb` | MiB | device memory resident at the step |
| `step_duration_ms` | ms/step | wall time of the period / steps in it |
| `elapsed_seconds` | s | wall time since the logger started |
| `paused_ms` | ms | pacing sleep inside the period |
| `busy_ms` | ms | the rest of the period (`paused + busy = period`) |
| `acc_train` / `acc_answer` / `acc_anti` / `acc_gap` | % | answer accuracy on the training probe, the held-out split and the anti-shortcut split, and their gap; absent until an accuracy evaluation ran |
| `loop` | object | looped depth only: the gates of every pass and the loss read at each pass's output; absent on a dense run |

`paused_ms` and `busy_ms` are per period, not running totals, and they sum to exactly the window
`tokens_per_second` and `tflops` were measured over — which is what distinguishes a duty-cycled
run from a slow one.
