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
per direction as above; both variants of one direction declare identical bindings (uniform,
two inputs, output), so one bind group serves either pipeline and only the pipeline and the grid
differ.

**Variants and the constraint that makes one selectable.**

- `v1`: 64×64 tile, 256 threads, 4×4 fp32 per thread, scalar loads. Any shape.
- `v3`: 128×64 tile, 8×4 fp32 per thread, `vec4` loads and stores. Forward and `dB` need
  `k % 16 == 0 && n % 4 == 0`; `dA` needs `n % 16 == 0 && k % 4 == 0` (its reduction axis is
  `n`). Each rule is a whole-`vec4` stage or store on that axis.

Both accumulate over `k` (or the reduction axis) in the same ascending order of 16-wide tiles,
so switching variant changes the tiling, not the arithmetic — the sums are bit-identical, which
is why a kernel change can be checked against the old loss to four decimals.

Selection is measured, not guessed (`GemmVariant::select*`, `PERF.md` section 2):
forward takes `v3` unless `k >= 512 && n <= 192`; `dA` takes `v1` when the reduction `n >= 1024`;
`dB` takes `v1` whenever the v3 grid would have fewer than four workgroups per CU or the output
rows would be padded (`k % 128 != 0`). `POLARIS_GEMM=v1|v3` forces one, `--gemm` does the same
per run.

**Where it sits.** Five shapes per layer (`QKV`, `out`, `gate+up`, `down`) plus the LM head,
each appearing forward, `dA` and `dB`: 15 dispatches per optimizer step, 15 of the ~40 distinct
pass labels (each layer pass repeats `L` times), and, measured, about 41% of the step's GPU time.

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
| `schema` | int | row schema version (currently 2) |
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

`paused_ms` and `busy_ms` are per period, not running totals, and they sum to exactly the window
`tokens_per_second` and `tflops` were measured over — which is what distinguishes a duty-cycled
run from a slow one.
