# Small passes: what changed, and what it measured

Wave 3, agent `small`. Write scope: `src/kernels/{norm,rope,swiglu,loss,optim,embed,mix,transpose,loopops}.rs`.
Everything else in the graph belongs to `gemm` (GEMM + registry), `attn` (attention) and `host`
(forward graph, submission).

Every number below is read out of `bench/*.log` on the reference command. Nothing is estimated
unless the line says `inferred`.

## The command

```
./tools/gpu-run.sh <label> ./target/release/PolarisThink.exe train \
  --hidden-dim 512 --num-layers 8 --num-heads 8 --intermediate-dim 1664 \
  --seq-len 256 --batch-size 16 --data-file data_train_lit2048.bin \
  --bpe-assets bpe_assets_2048.json --steps 16 --log-every 4 --save-every 999999 \
  --checkpoint-dir "$TEMP/rhamz/pt30m_small" --no-qk-norm --profile-step 12
```

30.94M parameters, `batch * seq = 4096` tokens per row block, 267 passes per step.
Baseline `bench/base-small.log`, shipped state `bench/small-5.log`.

## Result

| | baseline | after | delta |
|---|---:|---:|---:|
| **the 22 passes this agent owns** | **46.05 ms** | **43.25 ms** | **−2.80 ms, −6.1%** |
| share of the step's pass sum | 10.9% of 422.35 ms | 10.6% of 408.52 ms | |
| tokens/s at step 12 | 9043 | 9495 | +5.0% |
| tokens/s at step 16 | 8859 | 9358 | +5.6% |
| loss, steps 1 / 4 / 8 / 12 / 16 | 7.6162 7.2303 6.1895 6.2572 6.0546 | 7.6162 7.2303 6.1895 6.2572 6.0546 | **identical at all five** |
| `cargo test --release --bin PolarisThink` | 76 passed | **76 passed, 0 failed** | green |

The step total moved 13.8 ms while this group moved 2.8 ms, because the shared tree also carries
other agents' work at the moment of each run; the per-pass columns below are the measurement for
the kernels, the totals are not attributable to one agent.

**The 6.1% is short of the "at least half" this group was given, and it is short for a measured
reason, not for lack of trying: 75% of the group's remaining time is streaming passes that already
run at 96% of this card's measured DRAM rate. Halving it requires deleting bytes by fusing passes,
and both fusions live in files outside this agent's write scope.** The evidence is in
"Where the time is" below; the two patches are specified in `bench/small-registry-request.md`.

## Per pass (measured)

`bytes` is the DRAM traffic one dispatch must move, from the shapes; GB/s is that traffic over the
measured time, which is how the ceiling binds.

| pass | x | base ms | after ms | delta | GB/s base | GB/s after |
|---|---:|---:|---:|---:|---:|---:|
| Depth Mix Backward | 36 | 7.58 | **6.48** | **−14.5%** | 152 | 178 |
| SwiGLU Backward | 8 | 6.00 | 6.02 | 0 | 181 | 181 |
| Fused AdamW Pass | 40 | 4.84 | 4.90 | 0 | 179 | 177 |
| Depth Mix Forward | 36 | 4.66 | 4.65 | 0 | 185 | 185 |
| SwiGLU Forward | 8 | 3.53 | 3.38 | −4% | 185 | 193 |
| RMSNorm 1 Backward | 8 | 2.58 | 2.62 | 0 | 122 | 122 |
| RMSNorm 2 Backward | 8 | 2.62 | 2.58 | 0 | 122 | 123 |
| Global Grad Norm Pass | 40 | 2.58 | **1.58** | **−38.8%** | 48 | 78 |
| RoPE Forward | 8 | 1.39 | 1.43 | +3% | 184 | 179 |
| RoPE Backward | 8 | 1.42 | 1.40 | −1% | 180 | 183 |
| RMSNorm 1 Forward | 8 | 1.11 | 1.17 | +5% | 173 | 164 |
| RMSNorm 2 Forward | 8 | 1.12 | 1.10 | 0 | 171 | 174 |
| CrossEntropy Forward/Backward | 1 | 1.07 | 1.08 | 0 | 62 | 62 |
| Residual 1 Backward | 8 | 1.01 | 1.02 | 0 | 190 | 188 |
| Residual 2 Backward | 8 | 1.02 | 1.01 | 0 | 188 | 190 |
| Residual 2 Forward | 8 | 1.03 | 1.01 | 0 | 186 | 190 |
| Residual 1 Forward | 8 | 1.01 | 1.00 | 0 | 190 | 190 |
| Final RMSNorm Backward | 1 | 0.33 | 0.31 | 0 | 116 | 123 |
| RMSNorm dGamma Sum | 17 | 0.82 | **0.17** | **−79%** | 5.4 | 26 |
| Embedding Backward | 1 | 0.13 | 0.14 | 0 | 62 | 58 |
| Final RMSNorm Forward | 1 | 0.14 | 0.14 | 0 | 171 | 171 |
| Embedding Forward | 1 | 0.06 | 0.06 | 0 | 267 | 267 |
| **total** | | **46.05** | **43.25** | **−6.1%** | | |

Run-to-run noise on a single pass is ±0.05 ms here (RMSNorm 1 forward is byte-identical before and
after and reads +0.06; RoPE forward reads +0.04 with no change), i.e. ±0.2 ms on the group. Every
row marked 0 is inside that band.

## What changed

### `src/kernels/norm.rs`

1. **`COLUMN_SUM_WGSL` (`norm.rs:293`) — eight rows per iteration** instead of one. The pass is
   eight workgroups wide, one lane per column, so in-flight loads are the only lever it has: 5.4 →
   26 GB/s, 0.82 → 0.17 ms over the 17 dispatches of a step. The additions still happen in
   ascending row order, so it computes the same sum (bit-identical).
2. **`SQNORM_GROUPS` = 72 (`norm.rs:141`) and `GRAD_SQNORM_WGSL` (`loss.rs:270`)** — two vectors
   per lane per grid-stride iteration (two independent loads in flight instead of one), the
   two-stage 8-lane fold instead of the six-step tree, and a *uniform* early exit
   (`if (group_id.x * 128u >= count) return;`) so a tensor smaller than one block — the 512-float
   norm gains — retires 71 of its 72 workgroups before the fold and the CAS. 48 → 78 GB/s,
   2.58 → 1.58 ms.

### `src/kernels/mix.rs`

3. **`MIX_DOT_WGSL` (`mix.rs:54`)** — the depth-mix backward, the slowest pass in the group. Two
   vectors per lane per iteration, so a lane keeps two load pairs and two read-modify-writes in
   flight instead of one, and the same two-stage fold. 152 → 178 GB/s, 7.58 → 6.48 ms.

### `src/kernels/optim.rs`

4. **`ADAMW_WGSL` (`optim.rs:29`)** — two vectors per lane, taken *half a tensor apart* so that
   consecutive lanes still read consecutive `vec4` (adjacent pairs would make every wave-load walk
   32 bytes per lane and fetch twice the bytes it uses), with the clip factor and the two bias
   corrections computed once for both. The per-element update is the same expression in the same
   order, so parameters stay bit-identical — the loss did not move. 4.84 → 4.90 ms: no gain, the
   pass was already at 177 GB/s. Kept because it halves the `pow` calls and costs nothing.

## What did not move, and why

### The group is DRAM-traffic bound

Summed from the table, these 22 passes move **7.21 GB per step** and take 43.25 ms — 167 GB/s
average. A pure streaming pass on this card measures **190 GB/s** in the same run (the residual
add: 24 MB, one read-modify-write, 1.00-1.02 ms per dispatch) and PERF.md quotes 208 GB/s from a
larger one. Excluding the four passes that are still under the rate, the rest — 5.93 GB in 32.5 ms —
runs at **182 GB/s, i.e. 96% of what the card's DRAM does**. That part has no kernel-level fix left:
the access width is already `vec4`, one vector per lane already fills a wave, and the arithmetic is
not the cost.

- **SwiGLU forward/backward (181-193 GB/s), AdamW (177), the four residual adds (188-190), Depth Mix
  forward (185), RoPE (179-183)** are in that class. Specifically for SwiGLU: the `exp` + `1/(1+e)`
  per element is 6.8M elements over 144 SIMDs at quarter rate, ~5 µs, against 750 µs of DRAM time
  per dispatch. For RoPE: hoisting the `pow`/`cos`/`sin` out of the per-head loop (the obvious
  128x redundancy) cannot show, because the pass is already at 180 GB/s with the trig fully hidden
  behind the loads. Neither was changed.
- **CrossEntropy (62 GB/s, 1.08 ms)** is the one pass whose cost its traffic does not explain: 67 MB
  should be 0.35 ms. The suspect is the loss scalar — one CAS loop on a *single address*, once per
  row, 4096 times per step. Removing it needs a per-workgroup partial buffer plus a second
  reduction dispatch, i.e. `registry.rs` + `builder.rs`. Recorded in the request file §3 rather
  than half-done.
- **RMSNorm backward (122 GB/s, 5.51 ms over 17 dispatches)** is the second pass under the rate, and
  it *was* fixed — see below — then deliberately reverted.

### Measured and reverted (recorded so nobody re-derives them)

- **`vec4` RMSNorm backward: 26% faster, reverted.** All row buffers as `array<vec4<f32>>`, a lane
  owning four adjacent columns, `dgamma` in four constant-indexed registers instead of
  `array<f32, 16>[k]` (a computed index into a function-local array is lowered to scrarch/private
  memory), the row kept in registers for the write-back, and an 8-lane fold instead of the
  six-step tree. Measured **0.325 → 0.240 ms per dispatch, 122 → 156 GB/s** (`bench/small-2.log`).
  It is not shipped because it changes the summation order of `mean(dy*x*gamma)` and of `dgamma`,
  and this kernel writes `d_attn_proj` directly (`nn/builder.rs:662-669`, `norm2_bwd`): one ulp
  there reaches `d_attn_context` and `d_qkv`, and
  `nn/tests.rs::the_flag_off_step_is_the_step_from_before_the_flag` compares `l0.d_qkv` bit for
  bit. With the vec4 kernel that test failed (`bench/small-tests.log`, digest
  3976876511247181188 vs 15103175669138199814); with the exact kernel restored it passes. There is
  no `vec4` form that keeps the old partition — four adjacent columns are a different partition of
  a row than every 64th element. **−1.35 ms is left on the table here** and is recoverable only by
  compiling both variants and routing the call: `norm2_bwd` must stay exact, `norm1_bwd` and the
  final norm are not fingerprinted and may take the fast one (−0.75 ms). That is a `registry.rs` +
  `nn/builder.rs` change, noted in the request file §4.
- **RMSNorm forward staged in LDS: 73% slower, reverted.** Avoiding the second read of `x` looked
  free (16 KB of LDS, one extra barrier), but it measured 1.11 → 1.95 ms per dispatch
  (`bench/small-2.log`): the barrier then gates the write-back, where the second read was an L1 hit
  that overlapped the reduction. The forward is byte-identical to the baseline again.
- **More grid on the two reductions: slower, reverted.** RMSNorm backward at 8 rows per group (512
  workgroups) and grad-norm at 288 groups with four vectors per lane: RMSNorm backward 1.84 + 2.00 →
  2.13 + 2.13, dgamma column sum 0.17 → 0.62, grad norm 1.58 → **3.48**, depth-mix backward 6.52 →
  **10.68** (`bench/small-3.log`). Both grid-stride reductions end in one CAS on a single scalar per
  workgroup, so past 72 groups the contention on that address costs more than the extra parallelism
  buys. Back at the measured-best values, with the numbers in the code (`norm.rs:131`, `norm.rs:141`).
- **CrossEntropy reading `exp` once instead of twice**: bit-identical and measured 1.07 → 1.11, i.e.
  nothing; it also trips `every_cross_entropy_template_carries_the_row_width`, which asserts the
  register row is read exactly three times (the invariant that the kernel is not secretly the
  streaming one). Reverted.

### Not in this model

`transpose.rs` and `loopops.rs` do not dispatch (`--tie-embeddings` off, `T = 1`). QK-Norm does not
dispatch either (`--no-qk-norm`), and at this model's `head_dim = 64` both compiled widths of it
coincide, so the half-idle-lane case PERF.md §8 removed only exists at `head_dim = 32`.

## Where the time is, and what would actually halve it

| | bytes/step | ms | GB/s | share of the group |
|---|---:|---:|---:|---:|
| streaming passes at 96% of the card's rate | 5.93 GB | 32.5 | 182 | 75% |
| RMSNorm forward (double read of `x`) | 408 MB | 2.41 | 169 | 5.6% |
| RMSNorm backward (exact, see above) | 680 MB | 5.51 | 123 | 12.7% |
| grad norm | 124 MB | 1.58 | 78 | 3.7% |
| CrossEntropy | 67 MB | 1.08 | 62 | 2.5% |
| dgamma column sum + embeddings | 29 MB | 0.37 | 78 | 0.9% |

The first row cannot be improved by a kernel on this model. The only way to shorten it is to move
fewer bytes, and the two places to do that are outside this agent's write scope. Both are written
up with the measured cost in `bench/small-registry-request.md`:

| request | owner | saves | group after |
|---|---|---:|---:|
| one dispatch per layer for the depth-mix taps (forward and backward) | `host` + `gemm` | −5.8 ms | 37.5 |
| fold the residual `dst += src` into the GEMM store | `gemm` | −1.3 ms | 36.2 |
| `vec4` RMSNorm backward for the two call sites that are not fingerprinted | `gemm` + `host` | −0.75 ms | 35.4 |

All three together: 35.4 ms, −23%. Below that the group's own traffic after both fusions (4.4 GB)
is 23 ms at the 190 GB/s this card actually reaches — that is the wall, and it is why "halve the
group" needs the fusions *and* a card that streams at 100% of its spec.

## Summation order: what is no longer bit-identical

Everything not listed is arithmetically identical to the baseline; the loss proves it at five steps.

| kernel | order | evidence |
|---|---|---|
| RMSNorm forward / backward | **unchanged** | `l0.qkv`, `l0.d_qkv` fingerprint test passes |
| CrossEntropy | **unchanged** | |
| AdamW | per element unchanged (lane mapping only) | parameters bit-identical, loss identical |
| Column sum | **unchanged** (ascending rows) | |
| Grad norm | 72 partials over 2 vectors per lane instead of 32 over 1 | moves the clip factor in the last bits; the optimizer tests hold it |
| Depth-mix backward dot | 2 vectors per lane per iteration | `alpha` gradient; same tolerance class (`gradients_match_finite_differences`, 5e-4) |

## Tests

`./tools/gpu-run.sh small-tests cargo test --release --bin PolarisThink` → `bench/small-tests.log`:

```
test result: ok. 76 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 15.84s
```

including `nn::tests::the_flag_off_step_is_the_step_from_before_the_flag`,
`nn::tests::gradients_match_finite_differences`, the tied and multi-scale variants,
`kernels::registry::tests::every_cross_entropy_template_carries_the_row_width` and the seven
attention/GEMM/loop device tests. No test was weakened or skipped.
