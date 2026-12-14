# Host and submission overhead: what the host layer costs a step, and what of it can be removed

Agent `host` (runtime), wave 3. Scope: `Cargo.toml`, `src/runtime.rs`, `src/trainer/train_loop.rs`,
`src/nn/forward.rs`, `src/nn/builder.rs`, `src/nn/uniforms.rs`. Nothing in `src/kernels/` was
touched. Every number below comes from a log under `bench/`, on the machine in PERF.md, model
30.94 M parameters (`d = 512`, 8 layers, 8 heads, `inter = 1664`, `seq = 256`, `batch = 16`,
`--no-qk-norm`, `data_train_lit2048.bin`).

## 0. The short version

The host is not the limiter and cannot become one. On a clean step (duty 100, no log readback in
the window) the host spends **6.0-7.5 ms** of wall clock on a step whose GPU pass times are
**422-424 ms** and whose wall clock is **442-465 ms**. That is 60x of headroom: the queue is
always several steps deep, so cutting host work changes nothing except the length of the *idle
bubbles* that a device drain creates, and those are one every 4-8 steps.

What was actually changed here:

1. `[profile.release]`: `lto = "fat"`, `codegen-units = 1`, `opt-level = 3`, `panic = "abort"`,
   `debug = false` (`Cargo.toml:13-18`). Halves the binary (16.93 MB -> 8.09 MB), triples the
   build (107 s -> 339 s cold), and does not move the step.
2. The two scalar readbacks a logged step paid for (`grad_sq`, `loss_scalar`) are now one
   submission and one device wait instead of two of each (`src/trainer/train_loop.rs:26-80`,
   `:235`, `:267-268`, `:317-322`, `:458`). Measured saving: 0.05-0.07 ms per guard-due step
   (`readback + its drain` 0.05/0.06/0.07 ms -> 0.00/0.00/0.00 ms). That is 0.01% of a step at
   `--log-every 4`: real, structurally right, and far below the noise floor of the wall clock.

And two things about the pacing that the mission's premise gets wrong; both are measured in §4.

## 1. Where a step's wall clock goes (measured, `bench/host-baseab.log`)

Protocol used for every comparison in this report, because PERF.md §2 says an unpaired number on
this desktop is worth nothing:

```
PolarisThink train --hidden-dim 512 --num-layers 8 --num-heads 8 --intermediate-dim 1664 \
  --seq-len 256 --batch-size 16 --data-file data_train_lit2048.bin \
  --bpe-assets bpe_assets_2048.json --steps 25 --profile-step 24 --log-every 999999 \
  --gpu-duty 100 --save-every 999999 --checkpoint-dir <fresh> --no-qk-norm
```

`--steps 25` with `--profile-step 24` puts the budget window on steps 17-24, so the profile step is
a sink (24 % 8 == 0) but not the last step: the 370 MB checkpoint write at `--steps` lands *outside*
the window and cannot poison it. `--log-every 999999` removes every readback drain from the window,
so what is left is the steady state.

Base binary, three runs, one window each:

| run | wall/step | gpu pass sum | wall - pass | host encode | submit | load |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 442.30 ms | 424.08 ms | 18.22 ms | 6.01 ms | 0.61 ms | 0.24 ms |
| 2 | 465.08 ms | 423.09 ms | 42.00 ms | 8.86 ms | 0.97 ms | 0.37 ms |
| 3 | 442.54 ms | 422.42 ms | 20.12 ms | 5.92 ms | 0.63 ms | 0.25 ms |
| **median** | **442.54** | **423.09** | **20.12** | **6.01** | **0.63** | **0.25** |

Read it like this:

- **The pass sum is stable to 0.4%** (422.4-424.1 ms) and the wall clock is not (442-465 ms, 5%).
  A GPU downclock would have moved both (the timestamp pair is cycles x the driver's tick period),
  so the wall spread here is not clock: it is drain and idle time plus host jitter from the other
  three agents' concurrent builds moving the recording phases.
- **Host work per step is 7.0-10.8 ms** (load + encode + optimizer encode + submit), i.e. the host
  has a 60x budget. Steps 17-23 of every run took 6.4-15.1 ms of host wall each (per-step list in
  the log) while the GPU needed 423 ms per step: the host finishes its step and runs ahead.
- **The 18-20 ms of `wall - pass times` is not host time.** It is 68-75 us per pass boundary:
  ~1.5 ms of it is the 78 `clear_buffer` commands (~322 MB of fills, `inferred` below), the rest is
  the driver's inter-pass synchronisation, which no host-side change can touch. That 4.2-4.5% is
  the dilution factor on every kernel win in this wave: the kernel agents' timestamps under-report
  the step by that much.
- One reading of the budget that will mislead a future reader: in a *paced* window
  (`--log-every 4`, duty 85, `bench/base-host-prof.log`) the table shows
  `readback + its drain 199.38 ms/step`. Almost all of that is the queue backlog the host already
  submitted — the readback at step 36 waits for GPU work that was going to run regardless — not
  host work. The host's share of a drain is one encode: ~7 ms, and it lands after the queue is
  empty, which is the only place where host speed reaches the wall clock at all.

## 2. Submission inventory of one optimizer step at `--accum 1` (verified by reading the code)

| what | count | where |
|---|---:|---|
| command buffers | 1 | `train_loop.rs:313` |
| `queue.submit` | 1 | `train_loop.rs:313` |
| `write_buffer` staging uploads | 2 | tokens + targets, `train_loop.rs:274-275` |
| uniform writes per step | 40 | `nn/optim.rs:104`, one 32-byte `AdamWUniforms` per parameter |
| buffers created per step | 0 | all in `nn/builder.rs`, at build time |
| bind groups created per step | 0 | `nn/builder.rs:66`, `:1237-1259` etc., at build time |
| compute passes | 267 | 99 forward, 166 backward, 2 optimizer |

So the "one encoder, one submit" part of the mission was already true; the only redundancy left in
the step path was the pair of readbacks, and that is change 2.

The `clear_buffer` count (`inferred`, counted from `nn/forward.rs:192-224` and `:296-298` at this
configuration, i.e. 70 + 8): `loss_scalar`, `embed.grad` (4 MB), six parameter gradients per layer
(14.2 MB/layer), `final_norm.grad`, `lm_head.grad` (4 MB), `d_x` (8 MB), `d_mix` (8 MB/layer),
`d_mlp_down` (8 MB/layer), `mix` (8 MB/layer). 78 commands, ~322 MB. At the 208 GB/s a residual add
reaches that is **1.5 ms/step**, and it is invisible to the pass table because a fill is not a
compute pass. It cannot be removed without changing a kernel: every one of those buffers is
accumulated into with `+=` or an atomic, so it must start at zero. Making the first producer *store*
instead of *add* is a kernel change (`mix.rs`, `norm.rs`, `gemm.rs`), not a host one.

## 3. Before/after, with run counts

Both arms are built from the same frozen tree (`git archive HEAD` of this commit, extracted outside
the repo), so the other three agents' kernel edits cannot contaminate the pair. Arm `base` is
`HEAD`; arm `after` is `HEAD` + the two changes of §0. Order was `base, after, base, after, base,
after` so a thermal drift hits both arms equally. Exes kept at `%TEMP%/rhamz/host/{base,after}.exe`.

Clean protocol of §1, 3 runs per arm:

| metric | base (n=3) | after (n=3) | delta |
|---|---|---|---|
| wall/step, median | 442.54 ms | 450.73 ms | +1.8% (see note) |
| wall/step, all runs | 442.30 / 465.08 / 442.54 | 450.73 / 453.64 / 444.38 | spread 5% |
| gpu pass sum, all runs | 424.08 / 423.09 / 422.42 | 423.77 / 422.93 / 422.35 | unchanged, 0.4% spread |
| host encode fwd+bwd, all runs | 6.01 / 8.86 / 5.92 | 10.02 / 5.64 / 9.89 | not resolvable, see note |
| submit, all runs | 0.61 / 0.97 / 0.63 | 0.99 / 0.63 / 0.97 | not resolvable |
| readback + its drain, all runs | 0.05 / 0.07 / 0.06 | 0.00 / 0.00 / 0.00 | **-0.06 ms per guard step** |
| binary size | 16.93 MB | 8.09 MB | -52% |

Note on the wall column: **the +1.8% on the median is not attributable to the change.** The host
phases in the same runs move together (a run with 10.02 ms of encode also shows 0.99 ms of submit
and 0.44 ms of load; a run with 5.64 ms of encode shows 0.63 and 0.22), which is machine-level
contention from the other agents' concurrent `cargo` builds, not a property of either binary. The
`after` arm drew two of its three runs from a contended stretch. The honest statement is: **the
step time did not move, in either direction, by anything this agent can resolve on this machine**,
and it cannot, because the host is 60x ahead of the limiter (§1).

The task's own baseline command, same exes, 3 runs per arm (16 steps, `--log-every 4`, duty 85):

| metric | base (n=3) | after (n=3) |
|---|---|---|
| tok/s at step 12 | 9059.4 / 9199.3 / 9172.8 (median 9172.8) | 9189.1 / 9158.0 / 9237.6 (median 9189.1) |
| tok/s at step 16 | 7839.3 / 8907.9 / 7490.2 | 9014.1 / 9018.8 / 9077.5 |
| micro-profiler total GPU step | 465.63 / 465.77 / 465.72 ms | 467.38 / 465.89 / 467.50 ms |
| loss at steps 1/4/8/12/16 | 7.6162 7.2303 6.1895 6.2572 6.0546 | identical to four decimals in all six runs |

- Step 12 is the only row of that table that is worth reading: its period contains no checkpoint
  write and no `--steps` boundary. **+0.18%**, i.e. nothing.
- Step 16 is the last step: its period carries the final sink wait and both arms write the same
  370 MB checkpoint, so its 15% spread is disk and drain, not host work.
- Loss and gradient norm agree across the arms to the 1e-6 that the *same* binary varies
  run-to-run (base itself gives step-1 loss 7.6161656 / 7.6161633 / 7.6161637), so the batched
  readback reads the same two scalars the two-submit path did.
- The contract's 8757 tok/s for this model sits inside my 9059-9238 spread at step 12, on the low
  side; my micro-profiler total is 465.6-467.5 ms against the contract's 459.98 ms (+1.2%).

Logs: `bench/host-ab.log` (12 runs, all six arms), `bench/host-baseab.log` (the first base-only
sequence), `bench/host-tests2.log`. Metrics rows for the task-baseline runs:
`%TEMP%/rhamz/host/m_tb_{base,after}_{1,2,3}.jsonl`.

## 4. Two things the pacing does that its own report line says it does not

Both measured on the task baseline command, from the per-step `paused_ms` and `step_duration_ms`
columns of the JSONL (`%TEMP%/rhamz/host/m_tb_*.jsonl`, `bench/base-host-prof.jsonl`); neither was
changed, because both are wall-clock policy and changing them would move the tok/s number the rest
of the wave is comparing against.

**4.1 `duty 85%` sleeps 8.5% of the wall clock, i.e. an effective duty near 91.5%, not 85%.** The run
prints "duty 85% requested, 85% effective (a step of GPU work becomes 1.18x its own time in wall
clock)". The per-step sleep it actually takes is 35-39 ms in every one of the six task-baseline
runs, against a step of 443-457 ms: 8.3-8.6% of wall, where an honest 85% duty needs 15.2%, i.e.
~79 ms. The cause is `train_loop.rs:389-391`: the governor's step-time sample is
`elapsed(sink step) / steps_since_sink`, but `elapsed` starts at *this* step's `step_start`
(`:240`), so the numerator is one step's wall clock with the sink wait in it, not the window's wall
clock. Invert the pause it took (37 ms = 0.1765 x sample) and the governor believes a step costs
~210 ms while it costs ~450: a factor 2.1, which is exactly the factor by which the duty is short.
The summary line's "96.8% of wall not deliberately slept" is not the pacing number either: it
divides by the whole run wall, which includes the startup and the 370 MB checkpoint write.
The one-line fix is to hold the window's start (`sink_start: Instant`, replaced at each sink) and
divide *that* by `steps_since_sink`; it would sleep 37 -> ~79 ms per step and cost ~7.5% of tok/s
**by design**, so it is reported here and left to the operator.

**4.2 The tok/s column includes the sleep; it does not exclude it.** The mission's premise says the
reported tok/s excludes sleeps. It does not, and the JSONL says so exactly: at step 40 of
`bench/base-host-prof.jsonl`, `tokens_per_second = 9073` and `step_duration_ms = 451.4`, which is
`4096 / 0.4514`; the same row's four-step period carries `paused_ms = 147.2`, i.e. 36.8 ms of sleep
per step inside the 451.4 ms the tok/s divides by. `telemetry/mod.rs:304-326` divides by
`now.duration_since(self.last_step_time)`, plain wall clock between two log rows, and `pace`
(`train_loop.rs:426`) sleeps inside that span. What *does* exclude sleeps is the GPU pass table
(`budget.rs`, timestamps only) and the governor/watchdog sample (`train_loop.rs:378`, snapshotted
before `pace` at `:426`) — so no sleep lands inside a timed region, the ETA is computed from that
same sleep-free sample (`telemetry/mod.rs:315-348`), and the tok/s is wall throughput *with* the
pacing included. Both are defensible; they are just not the same number, and a kernel claim should
quote the pass sum, not the tok/s.

## 5. Things that were checked and did not need changing

- **No per-step allocation in the GPU path.** `nn/builder.rs` creates every buffer, every uniform
  buffer and every bind group once (`:375-395`, `:473-758`, `:1149-1259`, `:1554-1676`); `nn/forward.rs`
  only dispatches pre-baked bind groups and never formats a label on the training path (the two
  `format!` labels at `:248-260` are the optional per-pass loss probe, off unless the loop is on
  and the step logs). `nn/uniforms.rs` has no writer outside build time. The one host allocation per
  step is the `CommandEncoder`, which is the submission itself.
- **`begin_pass` allocates nothing when the profiler is off** (`kernels/registry.rs:1121-1139`: one
  `RefCell` borrow and a `None` for `timestamp_writes`), so the profiler costs the non-profiled steps
  nothing.
- **The 40 uniform writes per step** (`nn/optim.rs:104`) are the one remaining piece of write churn
  a persistently mapped ring would remove; they are part of the 0.34-0.52 ms "host encode,
  optimizer" column, they are in a file outside this agent's write scope, and they are 0.1% of a
  step that the host has 60x of headroom to absorb. Not worth a kernel-adjacent change.
- **`src/runtime.rs` was read in full and left untouched**: the sleeps are plain blocking sleeps
  outside every timed region, the governor never touches the arithmetic, and §4.1 is the only defect
  in it that a measurement can see.

## 6. Build result

Same tree (`git archive HEAD` + this agent's two files), 20-core machine, `cargo build --release`,
cold (empty `target/`):

| profile | cold build | one-file incremental | binary |
|---|---:|---:|---:|
| default release (`opt-level 3`, 16 CGUs, unwind) | 107 s | ~40 s | 16,928,687 B |
| `lto = "fat"`, `codegen-units = 1`, `panic = "abort"` | 339 s | 205 s | 8,089,286 B |
| `lto = "thin"`, `codegen-units = 16`, `panic = "abort"` (measured for the build cost only) | 149 s | 50 s | 12,648,027 B |
| test harness, `cargo test --release --no-run`, fat LTO | 402 s | — | — |

3.2x the build for half the binary. Step time is unchanged (§3), so the profile is taken for the
host-work reason it was asked for, not for a kernel win: `panic = "abort"` is safe in this crate
(no `extern "C"` entry point, no `catch_unwind`, no `#[should_panic]`), and `codegen-units = 1` is
what lets the wgpu wrapper inline into the 267-pass recording loop. The cost that a future reader
will feel is the test cycle: a release test build is now ~7 minutes instead of ~2, and **every
kernel edit costs 205 s instead of 40 s** — which, in a wave whose whole point is kernel iteration,
is the one thing to weigh. The thin row is the same `panic` and `opt-level` with a 4x cheaper loop
and a 12.6 MB binary; it was built and measured for build time only, and since nothing kernel-side
or arithmetic-side differs, the step cannot distinguish them. Flipping `Cargo.toml:15-16` is the
whole change if the operator prefers that trade.

## 7. Tests

`cargo test --release` on the frozen tree with both changes, through `tools/gpu-run.sh` so no other
agent's device run overlapped (`bench/host-tests2.log`): **72 passed, 0 failed, 1 ignored** in 7.87 s.
The first run of the same suite (`bench/host-tests.log`) reported 69 passed / 3 failed because the
extracted tree had no `bpe_assets_1024.json` next to it — `trainer::probe` reads that file from the
working directory. With the asset present, all three pass. No test was modified, weakened or
skipped.

The shipped binary (the shared tree, other agents' kernels included) was built and run through the
slot as well (`bench/host-smoke.log`, `--steps 9 --profile-step 8 --log-every 4`): steps 8 and 9
report loss 6.1895 / 6.1472 — 6.1895 is the value the pre-change binary reports at step 8 in every
run above — and the budget's `readback + its drain` shows the batched path in use with no panic,
so the two-scalar slot works in the tree as merged, not only in the frozen one. That run's pass sum
was 442.70 ms over 267 passes (mean wall 466.96), i.e. +4.5% against the 422-424 ms of §1; the tree
at that moment carried three agents' in-flight kernel edits and the run is a single unpaired
sample, so it is reported as an observation and not attributed to anything.

## 8. Reproduce

```
# clean A/B, 3 runs per arm, duty 100, no readback in the window
./tools/gpu-run.sh host-ab bash -c '<loop over base.exe / after.exe> train --hidden-dim 512 \
  --num-layers 8 --num-heads 8 --intermediate-dim 1664 --seq-len 256 --batch-size 16 \
  --data-file data_train_lit2048.bin --bpe-assets bpe_assets_2048.json --steps 25 \
  --profile-step 24 --log-every 999999 --gpu-duty 100 --save-every 999999 \
  --checkpoint-dir <fresh> --no-qk-norm'

# pacing audit: the same run with --log-every 4 --gpu-duty 85 --steps 16
# and read the "Pacing summary" line against "duty 85% effective"
```
