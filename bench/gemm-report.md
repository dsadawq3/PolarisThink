# GEMM rewrite: generated register-tiled kernels (wave 3, agent `gemm`)

Scope: `src/kernels/gemm.rs`, `src/kernels/registry.rs`, `src/cmd/bench.rs`. No other file touched,
no git commit. Every number below is from a log under `bench/` and names it.

Machine: RX 580 (36 CU, wave64, 64 KiB LDS/CU), Vulkan 22.5.1, peak 6.17 TFLOP/s fp32.

## 1. What changed

| file:line | change |
|---|---|
| `gemm.rs:1752` | `TileShape` + `gemm_tile_wgsl(shape, dir)` (`gemm.rs:1935`): **one generated WGSL body** serves all three products (`C = A·B`, `dA = dC·Bᵀ`, `dB = Aᵀ·dC`) with `rows`/`red`/`cols` and the two operand orientations as parameters. Tile sizes are Rust constants substituted into the module (the `specialise_attn`/`HD4` trick), because naga 22 cannot size an LDS array from a pipeline override. |
| `gemm.rs:1821,1836,1850` | three geometries: 128x64 4x8 4-waves, 128x64 8x8 2-waves, 64x64 4x8 2-waves. |
| `gemm.rs` `gemm_tile_wgsl` body | per-thread `4x8` (or `8x8`) `vec4` accumulator block, LDS tiles stored `a_lds[k][row]` / `b_lds[k][col]` so a four-row A fragment and a four-column B fragment are one `LDS.128` each, **one** LDS stage with prefetch-into-registers and two barriers per k-tile (half the LDS of the old ping-pong pair → twice the resident workgroups), `vec4` global loads on both operands, guarded epilogue for any `m/k/n`. |
| `gemm.rs:1394` | `GemmVariant::V5..V7`: the three generated tiles, parseable as `POLARIS_GEMM=v5|v6|v7` and `bench --variant …`. |
| `gemm.rs:1508,1593,1643` | `select*` per-shape rules, each with the measured table in its doc comment. |
| `registry.rs:623,888` | `GemmTilePipelines` + `gemm_tile_pipelines` compile the three geometries × three directions at startup; `gemm_*_pipeline_for` resolves a variant to its set. |
| `registry.rs` tests | `gemm_variants_match_cpu` / `gemm_backward_variants_match_cpu` now cover all five variants; new `generated_tiles_create_pipelines` (`registry.rs:1979`) compiles the GEMM group alone (so a broken shader elsewhere cannot hide a WGSL error here) and dispatches all nine pipelines; new `selection_rules_match_the_measured_table` pins both models' shapes to their winners. |
| `bench.rs:30,125` | `--shape 30m` (the 30M training model's five shapes), `--variant all`, and a legend for whichever model table matched. |

### Why the old kernels stopped at 27% of peak

`inferred` from the shaders' declarations: `v3` allocates 25.5 KiB of LDS per workgroup (two 12 KiB
stages), so two workgroups of four waves fit a 64 KiB LDS — two waves per SIMD, which is not enough
to cover a ~600-cycle GDDR5 load plus a barrier per 16-wide k-tile. The generated kernels halve the
LDS per workgroup (one stage) and give the machine 4-7 workgroups per CU to switch between, which
is the part the measurements below reward.

## 2. Before / after, 30M model (the training configuration)

**One paired run, all six kernels interleaved in the same rounds** (`bench/bench-30m-v8.log`,
`--warmup-iters 3 --bench-iters 30`, best batch of three). `old` is what `select*` dispatched
before this work, `new` what it dispatches now. Replication run with three kernels and 60
iterations: `bench/bench-30m-t3.log`.

### forward `C = A·B` (m = 4096)

| k x n | old | ms | new | ms | Δ |
|---|---|---:|---|---:|---:|
| 512x1536 | v3 | 2.492 | v7 | 1.981 | **-20.5%** |
| 512x512 | v3 | 0.943 | v7 | 0.737 | **-21.8%** |
| 512x3328 | v3 | 5.180 | v7 | 4.226 | **-18.4%** |
| 1664x512 | v3 | 2.302 | v7 | 2.123 | **-7.8%** |
| 512x2048 | v3 | 3.268 | v7 | 2.611 | **-20.1%** |
| **8 layers + head** | | **90.6** | | **75.2** | **-17.0%** |

GFLOPS at the new picks: 2890 / 2621 / 2991 / 3156 / 3068 (`bench/bench-30m-t3.log`), i.e.
47-54% of peak against 40-43% for v3.

### backward `dA = dC·Bᵀ` (output m x k, `n` is the reduction)

| k x n | old | ms | new | ms | Δ |
|---|---|---:|---|---:|---:|
| 512x1536 | v1 | 3.047 | v6 | 2.454 | **-19.5%** |
| 512x512 | v3 | 1.123 | v5 | 0.926 | **-17.5%** |
| 512x3328 | v1 | 5.232 | v6 | 4.520 | **-13.6%** |
| 1664x512 | v3 | 2.937 | v6 | 2.586 | **-11.9%** |
| 512x2048 | v1 | 3.494 | v6 | 3.236 | **-7.4%** |
| **8 layers + head** | | **102.2** | | **87.1** | **-14.8%** |

### backward `dB = Aᵀ·dC` (output k x n, reduction m = 4096)

| k x n | old | ms | new | ms | Δ |
|---|---|---:|---|---:|---:|
| 512x1536 | v1 | 2.054 | v1 | 2.054 | 0 |
| 512x512 | v1 | 0.824 | v1 | 0.824 | 0 |
| 512x3328 | v3 | 4.013 | v7 | 3.910 | -2.6% |
| 1664x512 | v1 | 2.054 | v1 | 2.054 | 0 |
| 512x2048 | v1 | 2.742 | v7 | 2.676 | -2.4% |
| **8 layers + head** | | **74.3** | | **73.4** | **-1.2%** |

The `dB` column is the honest negative result and it is **not** a defect of the new kernels: the
pre-change rule already routed the one shape where the old 64x64 kernel falls off a cliff
(`512x3328`, 208 workgroups) to `v3` at 4.013 ms, and `v1` is already at 45-56% of peak on the
other four.

**Sum over the three directions: 267.1 ms → 235.7 ms, -11.8%.**

### Measured on the GPU, same binary, same command

`bench/base-gemm.log` (baseline) against `bench/after-gemm.log`:

| | before | after | delta |
|---|---:|---:|---:|
| forward pass GPU | 129.79 ms | 114.54 ms | -15.25 |
| of which GEMMs (banner) | 86.21 ms | 77.24 ms | **-8.97, -10.4%** |
| of which attention | 18.87 ms | 19.58 ms | +0.71 (the `attn` agent's, not mine) |
| backward pass GPU | 319.99 ms | 314.11 ms | -5.88 |
| AdamW | 7.87 ms | 6.68 ms | -1.19 (the `small` agent's, not mine) |
| **total GPU step** | **457.68 ms** | **435.37 ms** | **-22.31, -4.9%** |
| tokens/s (step 16) | 8741.3 | 10081.5 | **+15.3%** |
| loss at step 16 / 12 / 8 / 4 / 1 | 6.0546 / 6.2572 / 6.1895 / 7.2303 / 7.6162 | **identical, all five** | 0 |

Read the attribution honestly: of the -22.31 ms step, **-8.97 ms is the forward GEMMs**; the rest
is the other agents' work on the optimizer and the host. The +15.3% tokens/s is theirs and mine
together, and it is larger than the step delta because the wall clock also carries pacing and the
per-`--log-every` readback.

`inferred`: the -10.4% measured here against -17.0% in the paired benchmark is the two measurements'
different windows (the banner sums its own probe passes; the benchmark times interleaved batches)
plus background load — the two runs' attention times differ by 3.8%. The paired table is the
trustworthy delta; the banner is the number the operator sees.

### Step breakdown, after (step 8, 267 passes, 381.76 ms)

`bench/after-gemm-prof.log`. The fifteen GEMM passes and their share:

| pass | ms | x | ms/dispatch | GFLOPS |
|---|---:|---:|---:|---:|
| Gate-Up Forward | 33.58 | 8 | 4.20 | 3322 |
| Gate-Up Backward dA | 36.08 | 8 | 4.51 | 3093 |
| Gate-Up Backward dB | 34.23 | 8 | 4.28 | 3260 |
| Down Backward dA | 20.55 | 8 | 2.57 | 2716 |
| Down Forward | 17.22 | 8 | 2.15 | 3244 |
| Down Backward dB | 16.42 | 8 | 2.05 | 3402 |
| QKV Backward dA | 19.42 | 8 | 2.43 | 2662 |
| QKV Backward dB | 16.33 | 8 | 2.04 | 3165 |
| QKV Projection Forward | 15.93 | 8 | 1.99 | 3233 |
| Attn Out Backward dA | 7.14 | 8 | 0.89 | 2412 |
| Attn Out Backward dB | 6.56 | 8 | 0.82 | 2618 |
| Attn Out Forward | 5.86 | 8 | 0.73 | 2942 |
| LM Head Backward dA | 3.27 | 1 | 3.27 | 2627 |
| LM Head Backward dB | 2.76 | 1 | 2.76 | 3112 |
| LM Head Forward | 2.63 | 1 | 2.63 | 3266 |
| **GEMM total** | **238.0** | | | **3086 (50.0% of peak)** |

The GEMMs are 62.3% of that step's GPU time (734.3 GFLOP of useful work in 238.0 ms). The weakest
passes are the `dA` products at 2412-2716 GFLOPS: dA reads its second operand transposed, so its B
tile is staged as scattered scalars rather than as `vec4`s, which is the one place the generator
still pays for the orientation (see `GemmDir::b_along_cols`).

## 3. No regression on the other model (`d = 192`, 6 layers)

`bench/bench-model192-fixed.log` (final rules; first column `v3` is the old forward pick) and
`bench/base-bench.log` (the pre-change v1/v3 pair):

| product | shape | old | ms | new | ms | Δ |
|---|---|---|---:|---|---:|---:|
| forward | 4096x192x576 | v3 | 0.616 | v7 | 0.414 | -32.8% |
| forward | 4096x192x192 | v3 | 0.264 | v7 | 0.214 | -18.9% |
| forward | 4096x192x1024 | v3 | 1.023 | v7 | 0.638 | -37.6% |
| forward | 4096x512x192 | v1 | 0.452 | v1 | 0.452 | 0 (rule preserved) |
| forward | 4096x192x2048 | v3 | 1.868 | v7 | 1.207 | -35.4% |
| dA | 4096x192x576 | v3 | 0.435 | v5 | 0.376 | -13.6% |
| dA | 4096x192x192 | v3 | 0.247 | v5 | 0.180 | -27.1% |
| dA | 4096x192x1024 | v1 | 0.884 | v1 | 0.884 | 0 (rule preserved) |
| dA | 4096x512x192 | v3 | 0.578 | v5 | 0.418 | -27.7% |
| dA | 4096x192x2048 | v1 | 1.556 | v1 | 1.556 | 0 (rule preserved) |
| dB | all five | split-K / v1 | — | unchanged | — | 0 (rule preserved) |

The first version of the rules did regress this model — `down` forward +65% (`v7` 0.746 against
`v1` 0.452) and `gate+up` dA +94% (`v6` 1.714 against `v1` 0.884), both with `bench/bench-model192-all.log`
as the evidence. That is why `select` keeps the old narrow-output rule ahead of the generated
tiles and why `select_backward_a` sends a narrow output with a long reduction to `V1`:
`selection_rules_match_the_measured_table` now fails if a threshold moves a shipped shape off its
measured winner.

## 4. What did not improve, in numbers

1. **`dB` (-1.2%).** The pre-change rule already picked `v3` for the one wide shape where the old
   64x64 kernel collapses (`512x3328`: `v1` 9.473 ms against `v3` 4.013); the other four shapes are
   at 45-56% of peak and the generated 64x64 tile moves them by ±5% (`512x1536` `v7` 2.283 against
   `v1` 2.054, so `v1` stays). Eleven of the sixteen `dB` dispatches in a step are split-K or `v1`
   at the small model, which this change deliberately does not touch.
2. **A 128x128 tile (`TILE_BIG`, measured, not shipped).** Built on the hypothesis that the A
   operand's per-column-block re-reads are the limit. It lost all fifteen products of the 30M model
   (`bench/bench-30m-v8.log`): forward `512x1536` 2.507 against 1.981 for the 64x64 tile, `dB`
   3.017 against 2.054, `dA` +6% at best. 16.9 KiB of LDS keeps only three workgroups per CU and
   64 accumulators keep two waves per SIMD, so the wider tile pays in occupancy what it saves in
   traffic. The constant is kept in `gemm.rs` with the numbers next to it.
3. **fp16.** `Features::SHADER_F16` is not exposed by this adapter: `Shader f16 (fp16 ALU): no` in
   `bench/info-f16.log`. Nothing to build. Separately (vendor spec, not measured here): Polaris 10
   has no packed-fp16 rate advantage over fp32 — 6.17 TFLOP/s is quoted for both — so this was never
   the path to 3x on this card.
4. **The 2-3x target was not reached.** The GEMMs went from 267.1 to 235.7 ms (-11.8%) with the
   forward direction at -17.0%. The reason is measured, not inferred: the best single shape in the
   whole set is `512x3328` forward at 3303 GFLOPS = 53.5% of peak, and the best `dB` shape 3570
   GFLOPS = 57.8% (`bench/bench-30m-t3.log`, `bench/bench-30m-v8.log`). Every shape now runs within
   15% of the best measured rate for its family, so 2x would need 6.2 TFLOP/s sustained — 100% of
   the card's fp32 peak — and 3x more than peak. The remaining measurable headroom is the `dA`
   orientation (2412-2716 GFLOPS against 3100-3400 for forward and `dB`), where the transposed B
   tile is written into LDS as four scattered scalars instead of one `vec4` store.

## 5. Accumulation order

**Unchanged.** Every accumulator is a single `fma` chain over ascending `k` (or over the reduction
axis for `dA`/`dB`), one product per step, exactly as `v1`/`v3` — only the order the *tiles* are
visited, the register blocking and the LDS layout changed. Evidence, not assertion:

- `bench/test-gemm-variants.log`: all five variants return the **same** relative error against the
  f64 CPU reference on the same shapes, digit for digit (`2.358e-7`, `3.314e-7`, `7.795e-7`,
  `3.918e-8`, `3.434e-7`), including non-tile-multiple shapes (`37x64x128`, `129x96x68`, `1x16x4`,
  `300x80x96`), for all three directions.
- `bench/after-gemm.log` against `bench/base-gemm.log`: the loss is identical at every logged step
  (7.6162 / 7.2303 / 6.1895 / 6.2572 / 6.0546), i.e. bit-identical to the four decimals the log
  prints.
- The `dB` split-K path is untouched and keeps its documented four-partial order.

## 6. Tests

- `cargo test --release --bin PolarisThink gemm_` — `kernels::registry::tests::gemm_variants_match_cpu`
  and `gemm_backward_variants_match_cpu`, both green, five variants each, `bench/test-gemm-variants.log`.
- `generated_tiles_create_pipelines` — all nine generated pipelines compile and dispatch,
  `bench/test-gemm-pipes2.log`.
- `tile_tests::{generated_tiles_are_well_formed, generated_tiles_fit_the_intended_workgroups_per_cu,
  selection_rules_match_the_measured_table, generated_tiles_can_be_dumped}` — no device needed.
- One full green pass: **77 passed, 0 failed, 1 ignored** (`cargo test --release --bin PolarisThink`,
  `bench/final-tests.log`, exit 0), which includes the attention, optimizer, checkpoint and
  finite-difference suites of the other agents' work in the same tree.

## 7. For the other agents (registry API)

- `KernelRegistry::gemm_pipelines(&engine) -> Result<GemmPipelines>` is now the *only* way the GEMM
  group is built, and it is `pub(crate)`-visible to the tests module only in practice; it compiles
  the three generated geometries × three directions **in addition** to the four hand-written
  kernels. Startup cost: nine shader modules, all accepted by naga 22 (no `override` in an array
  length, no `T*HD4*4u` product — see the `specialise_*` comments).
- **wgpu 22 does not let two pipelines share a reflected `BindGroupLayout`** — a bind group built
  from the forward pipeline's layout is rejected by the `dA` pipeline even when the entries are
  identical ("Exclusive pipelines don't match"). `nn/builder.rs` already bakes one bind group per
  direction, which is why nothing broke; anyone adding a path that reuses one bind group across two
  reflected layouts must compile both against one explicit `PipelineLayout` (the pattern
  `specialise_attn` uses).
- `GemmVariant::select*` are pure functions of `(k, n)`; `POLARIS_GEMM=v5|v6|v7` forces one tile,
  `POLARIS_SPLIT_K=0` still turns the `dB` split off.
- `bench --shape 30m` and `--variant all` are available for whoever needs the 30M table next.
- Not taken, recorded because it needs this file: fusing `dst += src` into the generated epilogue
  (`small`'s `bench/small-registry-request.md` item 2, ~-1.3 ms/step of DRAM traffic). It is a
  `beta`-style second bound input plus one `dst` read-modify-write in `gemm_tile_wgsl`, i.e. a
  fourth binding and a variant of both the forward and `dA` epilogues. It touches the model's
  command stream (`nn/forward.rs` must stop dispatching the residual pass), which is outside this
  scope, and it is worth ~0.3% of the step against the ~12% the tiling bought.
