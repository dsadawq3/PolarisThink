# Attention: what moved, what did not, and the redesign that lost (measured)

Scope of this change: `src/kernels/attention.rs` only. Five constants, no arithmetic touched:

| kernel | line | `TILE` before | after | LDS per workgroup, `head_dim = 64` |
|---|---|---:|---:|---:|
| `CAUSAL_ATTN_FORWARD_WGSL` | 90 | 32 | **8** | 16 KB -> 4 KB |
| `CAUSAL_ATTN_BACKWARD_DQ_WGSL` | 234 | 32 | **8** | 16 KB -> 4 KB |
| `CAUSAL_ATTN_BACKWARD_DK_WGSL` | 368 | 32 | **16** | 16 KB -> 8 KB |
| `CAUSAL_ATTN_BACKWARD_DV_WGSL` | 517 | 32 | **8** | 16 KB -> 4 KB |
| `CAUSAL_ATTN_BACKWARD_DKV_WGSL` | 670 | 32 | **16** | (not dispatched at 64) |

`TILE` is only the number of rows of the streamed side staged per LDS round, so the change is
bit-exact: same values, same fma chains, same key order. `flag_off_reproduces_the_kernels_from_before_the_flag`
still lands on its pre-change fingerprints (check it ran, `bench/attn-tests.log`), and the loss at
steps 12 and 16 is identical to the baseline to the four decimals the log prints, in every run below.

Also one comment per staging loop, which said "32 staged rows" — it now says `TILE`.

## Result, 30.94M model (d=512, 8 layers, 8 heads, `head_dim = 64`, inter 1664, seq 256, batch 16, no qk-norm)

Step-12 profile, 8 dispatches each. `before` is `bench/base-attn.log` (this tree's attention
kernels at `TILE = 32`), `after` is `bench/attn-final.log`.

| pass | before ms | ms/dispatch | after ms | ms/dispatch | delta |
|---|---:|---:|---:|---:|---:|
| Attention Backward dK | 38.12 | 4.765 | **31.45** | 3.931 | **-17.5%** |
| Attention Backward dV | 25.02 | 3.128 | **19.84** | 2.480 | **-20.7%** |
| Attention Backward dQ | 29.33 | 3.666 | 28.53 | 3.566 | -2.7% |
| Causal Attention Forward | 20.09 | 2.511 | 19.82 | 2.478 | -1.3% |
| **the four passes** | **112.56** | | **99.64** | | **-12.92 ms, -11.5%** |
| sum of all pass times | 424.47 | | 406.31 | | -18.16 ms, -4.3% |
| tokens/s, step 12 / step 16 | 9153.5 / 8960.2 | | 9503.1 / 9472.2 | | +3.8% / +5.7% |
| loss, step 12 / step 16 | 6.2572 / 6.0546 | | 6.2572 / 6.0546 | | identical |

The pass sum fell by more than the four attention passes because the two runs straddle other
agents' work in the same tree (`src/kernels/gemm.rs`, `norm.rs`, ... are modified); only the four
attention rows above are attributable to this change. An independent run of the same tree by the
`gemm` agent (`bench/after-gemm-prof.log`, step 8) reproduces them within 0.5%:
dK 31.60, dQ 28.72, dV 19.91, fwd 20.20.

## The `TILE` sweep it came from, and why the split is per kernel

`attn-tile16.log` is `TILE = 16` everywhere, `attn-tile8.log` is `TILE = 8` everywhere,
`attn-final.log` is 8/8/16/8/16 (forward/dQ/dK/dV order in the table above).

| config | dK | dQ | dV | fwd | four passes |
|---|---:|---:|---:|---:|---:|
| 32 (baseline) | 38.12 | 29.33 | 25.02 | 20.09 | 112.56 |
| 16 everywhere | 31.51 | 28.94 | 19.98 | 19.91 | 100.34 |
| 8 everywhere | 32.16 | 28.44 | 19.86 | 19.62 | 100.08 |
| 8/8/16/8/16 (shipped) | 31.45 | 28.53 | 19.84 | 19.82 | 99.64 |

dK prefers 16 by 2.2% (31.51 against 32.16); the other three differ by under 1% between 8 and 16,
which is the profiler's run-to-run spread, so "8" for them is weakly held. The shipped mix is the
best observed combination, not a fitted one.

## `head_dim = 32` does not regress (paired, same tree)

d=192, 6 layers, 6 heads (`head_dim = 32`, LDS 8 KB -> 2 KB per workgroup), seq 256, batch 16,
8 steps, profile at step 6. Both arms are this tree with only the `TILE` constants changed:

| pass | `TILE = 32` (`attn-d192-tile32.log`) | shipped (`attn-d192-tile8.log`) | delta |
|---|---:|---:|---:|
| dK | 6.78 | 6.78 | 0% |
| dQ | 6.94 | 6.87 | -1.0% |
| dV | 3.36 | 2.49 | **-25.9%** |
| forward | 2.51 | 2.38 | -5.2% |
| four passes | 19.59 | 18.52 | **-5.5%** |
| sum of pass times | 76.72 | 74.08 | -3.4% |
| loss, step 8 | 6.9022 | 6.9022 | identical |

## The occupancy reading (measured where it can be, inferred where it cannot)

LDS per workgroup is `2 * TILE * HD4 * 16` bytes and the CU has 64 KB: at `TILE = 32` that is 16 KB
and **four** workgroups per CU, i.e. four 64-thread waves on four SIMDs = one wave per SIMD. At
`TILE = 8` it is 4 KB and the LDS cap is gone (16 workgroups, the hardware maximum).

- **dV and the forward pass (two row arrays, 128 VGPRs).** `256 / 128 = 2` waves per SIMD is the
  register limit, so at `TILE = 32` the *LDS* cap of one wave per SIMD was binding below it. Halving
  and quartering the LDS is therefore worth real time, and it was: dV -20.7%, forward -1.3% (the
  forward keeps `q` and `acc` but its loop is the online softmax, serial per row, so it responds
  least).
- **dQ (three row arrays, 192 VGPRs).** `256 / 192 = 1`, so no `TILE` choice can put a second wave
  on a SIMD; measured -2.7%, consistent with the LDS change being irrelevant to it.
- **dK (three row arrays).** Its declared rows are also 192, which predicts no change, but it moved
  -17.5%. The honest reading is that its real allocation is below 192 (the compiler does not have to
  keep `v` live across the whole tile loop, for instance) and that the LDS cap was binding for it
  too. This driver reports no VGPR counts, so that is inference from the sweep, not a reading.

The 3-4x this pass was aimed at did not come out of `TILE`; the ceiling `TILE` can reach is the one
above (2 waves per SIMD for the two-row passes, 1 for the three-row ones).

## Rejected and deleted: four lanes per row (measured, then removed)

The design the brief pointed at — split a row across four lanes, one per `vec4` component, 256
threads = four wave64s per 64-row block, exchange the four component partials of `s` and `dp` in LDS
once per key tile, reduce them in the kernel's own order — was built in full for all four kernels,
verified bit-exact, and measured. It is slower, so it is not in the tree.

Each row array becomes `head_dim / 4` floats per lane, so three rows are 48 VGPRs instead of 192
and four waves per SIMD are reachable in principle. The exchange, however, needs one LDS buffer of
`4 components * TILE keys * 64 rows` partials, which inside 64 KB caps `TILE` at 4 — that is three
barriers per four keys, 16x the baseline's barrier rate.

| pass | baseline | split, scalar LDS tiles (`attn-wip3.log`) | split, `vec4`-over-`i` tiles + `vec2` partials (`attn-wip5.log`) |
|---|---:|---:|---:|
| dK | 38.12 | 42.72 (+12.1%) | 41.60 (+9.1%) |
| dQ | 29.33 | 37.90 (+29.2%) | 37.31 (+27.2%) |
| dV | 25.02 | 25.42 (+1.6%) | 24.74 (-1.1%) |
| forward | 20.09 | 27.25 (+35.7%) | 26.11 (+30.0%) |
| four passes | 112.56 | 133.29 (+18.4%) | 129.76 (+15.3%) |

Both arms are bit-exact: loss 6.2572 / 6.0546, the same as the baseline, in both logs.

The second arm is the interesting measurement. Its inner loops read one 16-byte LDS word per four
fma instead of one scalar per fma — a ~19% cut in issued instructions — and it bought only 2.6%. So
LDS *read issue* was not the limiter; the phase barriers were, and the barrier rate is forced by the
exchange buffer size, which `TILE` cannot grow without leaving LDS. That is the measured reason the
split loses on this card at `head_dim = 64`, and it is why the shuffle-based exchange (no LDS, no
barrier) is the variant worth trying next — `subgroupShuffle` needs `Features::SUBGROUP` at device
creation (`src/vulkan/engine.rs` requests only `TIMESTAMP_QUERY`), which is the `host` agent's file,
not this one.

## What did not move, and why

- dQ and the forward pass: -2.7% and -1.3%. One lane still owns a whole row, so at `head_dim = 64`
  they hold 192 and 128 VGPRs and stay at one or two waves per SIMD; `TILE` only removes an LDS cap
  that was not binding for dQ and barely binding for the forward's serial softmax.
- The fused dK+dV kernel: untouched apart from its `TILE`. It stays dispatch-gated at
  `head_dim <= 16`; nothing here changes that measurement.
- The decode / RoPE-at / KV-append kernels: untouched, no numbers claimed.

## Tests

`cargo test --release attention` — `bench/attn-tests.log`: **6 passed, 0 failed, 1 ignored**
(`attention_bench` is `#[ignore]` by design), including

- `attention_matches_cpu_and_is_deterministic` (head_dim 16, 20, 32, 64; all four `mscale`/RoPE-flag
  combinations; backward bit-identical across repeats; bind groups shared across widths),
- `flag_off_reproduces_the_kernels_from_before_the_flag` (the pre-change fingerprints, unchanged),
- `every_attention_template_carries_the_head_width`, `the_fused_attention_backward_stops_at_forty_eight`,
  `rope_spreads_one_base_per_head_and_the_inverse_undoes_it`.

Then one full pass, `cargo test --release` — `bench/attn-fulltest.log`: **77 passed, 0 failed,
1 ignored** over the whole crate (GEMM, norms, QK-Norm, loop depth, decode, checkpoint format,
runtime/supervisor).

No registry change was needed for this diff: no entry point, pipeline, bind group or grid changed,
so `bench/attn-registry-request.md` is withdrawn (it belonged to the deleted split, which changed
the binding view types).

## Logs

| log | what it is |
|---|---|
| `bench/base-attn.log` | 30.94M baseline, `TILE = 32`, step-12 profile |
| `bench/attn-final.log` | 30.94M, shipped 8/8/16/8/16 — the headline |
| `bench/attn-tile16.log`, `bench/attn-tile8.log` | the sweep |
| `bench/attn-d192-tile32.log`, `bench/attn-d192-tile8.log` | head_dim=32 paired check |
| `bench/attn-wip3.log`, `bench/attn-wip5.log` | the rejected four-lane split |
| `bench/attn-tests.log` | the attention test run |
| `bench/attn-fulltest.log` | the full `cargo test --release` pass |
| `bench/after-gemm-prof.log` | independent reproduction by the `gemm` agent |

All device runs went through `./tools/gpu-run.sh`, one at a time, `--save-every 999999`, no
`--profile-step` on the last step, 16 steps maximum.
