# Requests outside the small-pass write scope

Written by the `small` agent (wave 3). Everything here is a change to `registry.rs`,
`nn/builder.rs` or `nn/forward.rs` — files owned by `gemm` and `host`, not by `small`. Each item
carries the measured number that justifies it, taken from `bench/base-small.log` (step 12,
267 passes, 422.35 ms; model 30.94M params: d=512, 8 layers, 8 heads, inter=1664, seq 256,
batch 16, vocab 2048, `--no-qk-norm`).

The group `small` owns is 46.05 ms of that step (10.9%). After the in-scope rewrites
(`bench/small-report.md`) the group is **43.25 ms**, and what is left is almost entirely DRAM
traffic: 7.21 GB of it at 167 GB/s average, with 75% of the group's time in passes that already
run at 182 GB/s — 96% of the 190 GB/s this card measures on a plain residual add, 91% of the
208 GB/s PERF.md quotes. The items below are the only way to remove bytes instead of moving them
faster, and none of them can be done from the nine kernel files.

---

## 1. Fuse the depth-mix taps into one dispatch per layer (worth ~5.8 ms)

### Measured

| pass | ms | dispatches | bytes / dispatch | GB/s |
|---|---:|---:|---:|---:|
| Depth Mix Forward | 4.66 | 36 (one per (layer, source)) | 24 MB | 185 |
| Depth Mix Backward | 7.58 | 36 | 32 MB | 152 |

`mix_fwd_bg[l]` holds `l + 1` bind groups and `dispatch_mix_forward` runs one pass per source:

```rust
// src/nn/forward.rs:64
fn dispatch_mix_forward(&self, kernels: &KernelRegistry, encoder: &mut CommandEncoder, l: usize) {
    let mut pass = kernels.begin_pass(encoder, "Depth Mix Forward");
    pass.set_pipeline(&kernels.mix_axpby_pipeline);
    for bg in &self.mix_fwd_bg[l] { pass.set_bind_group(0, bg, &[]); ... dispatch }
}
```

Per source that is `read x_j (8 MB) + read y (8 MB) + write y (8 MB)`, so layer 7 pays 192 MB to
produce one 8 MB buffer. Across the step the forward moves 864 MB and needs 44 MB of unique data;
the backward moves 1152 MB and re-reads the same `din` once per source (28 of its 36 reads are
re-reads). Both are fully DRAM bound, so the redundant bytes are the whole cost.

### What it needs

One kernel `MIX_SUM_WGSL`:

```
y = sum over k < K of alpha[idx_k] * src_k          // K <= 8, taps in the alpha buffer
```

with bindings `(uniform, alpha, y, src0..src7)`. Two ways to bind 8 sources, in the order I would
try them:

1. **`BindingArray`** (`binding_array<storage, vec4<f32>>`) — needs
   `Features::BUFFER_BINDING_ARRAY` and `limits.max_binding_array_elements_per_shader_stage`.
   Probe `engine.device.features()` / `.limits()` before committing to it; wgpu 22 has the feature,
   the question is whether this 2022 driver exposes it.
2. **One pipeline with 9 fixed bindings** — `dst` plus `src0..src7`, `K` in the uniform. A layer
   with fewer than 8 sources binds `dst` to the unused slots and passes a zero coefficient for
   them (`alpha` already lives in VRAM and is indexed per tap, so a spare tap costs one multiply
   on data that is already in flight, not a branch). This needs `max_storage_buffers_per_shader_stage >= 9`;
   `wgpu::Limits::downlevel_defaults()` is 8, so check `engine.device.limits()` — if it is 8,
   compile two variants (5 sources / 9 sources is not enough: `l + 1` runs 1..8).

The backward is the same shape with `d_src_k += alpha[idx_k] * din` and one `dot(din, src_k)` per
tap into `alpha_grad[k]`; it needs its own kernel because the tap count is the same but the
gather is a scatter.

### Expected

Forward: 864 MB -> 352 MB, 4.66 ms -> ~1.9 ms. Backward: 1152 MB -> 576 MB (each `din` read once
per layer instead of once per source, and each `d_src` read-modify-written once per layer that
consumes it), 7.58 ms -> ~4.5 ms. **-5.8 ms, 1.4% of the step's pass sum at the current 422 ms,
2.4% of the ~35 ms the small group will hold.** The arithmetic is unchanged: the same taps are
added in the same ascending order, only the y read-modify-write round trips collapse.

Wiring: `prebake_mix` builds `mix_fwd_bg[l]`/`mix_bwd_bg[l]` as `Vec<BindGroup>`; a fused kernel
needs one bind group per layer (max 9 bindings) instead of `l + 1`. `dispatch_mix_forward` and
`dispatch_mix_backward` then issue one dispatch per layer instead of `l + 1`. That also removes
`forward.rs`'s 8 `clear_buffer` calls for `mix[l]` (~64 MB of fills per step, ~0.3 ms) because the
fused kernel starts from the first tap instead of accumulating into a zeroed buffer.

---

## 2. Residual add in the GEMM store (`dst += src` as the epilogue) (worth ~2.8 ms)

### Measured

| pass | ms | dispatches | bytes / dispatch | GB/s |
|---|---:|---:|---:|---:|
| Residual 1 Forward + Residual 2 Forward | 2.04 | 16 | 24 MB | 188 |
| Residual 1 Backward + Residual 2 Backward | 2.03 | 16 | 24 MB | 189 |

Each of these 32 dispatches is `dst += src` over an 8 MB stream, run immediately after a GEMM that
just *wrote* `dst`. Fusing `+ src` into the store makes it `read src (8) + write dst (8)` = 16 MB
instead of 24 MB, and removes the pass.

### What it needs

`gemm.rs` (gemm's file): a `beta`/`add_bind` variant of the forward and `dA` stores. This is
already item 2 of PERF.md section 7's "one-line fix" for the residual row and it is the GEMM
agent's call whether it lands; I am only recording the number for the small group's budget.

### Expected

32 x 8 MB of reads removed = 256 MB, ~1.3 ms at 200 GB/s, plus 32 pass boundaries. I count
**-1.3 ms** as the conservative number (PERF.md's own estimate for the forward half alone is
0.8 ms).

---

## 3. Not requested, recorded because it changes a small pass: `--log-every` and the loss readback

`CrossEntropy` is 1.08 ms and is the only small pass whose cost is not explained by its traffic
(67 MB, i.e. 62 GB/s). The suspicion is the loss scalar: one CAS loop on a single address, 4096
times per step (one per row). Reducing that to a per-workgroup partial needs a second reduction
pass and a bigger `loss_scalar` buffer, i.e. `builder.rs`. Not worth a registry change on its own;
noted here so it is not re-derived. If it is ever picked up, the shape is
`loss_partials[SQNORM_GROUPS]` + one 64-lane final reduce, ~0.5 ms.

---

## 4. `vec4` RMSNorm backward at the two call sites that are not fingerprinted (worth ~0.75 ms)

### Measured

A `vec4` rewrite of `RMSNORM_BACKWARD_WGSL` — lane owning four adjacent columns, `dgamma` in four
constant-indexed registers instead of `array<f32, 16>[k]`, the row kept in registers, an 8-lane
fold instead of the six-step tree — measured **0.325 → 0.240 ms per dispatch, 122 → 156 GB/s,
−26%** (`bench/small-2.log`: RMSNorm 1 backward 2.58 → 1.84, RMSNorm 2 backward 2.62 → 2.00,
final norm backward 0.33 → 0.21).

It is *not* shipped because it changes the reduction order, and `norm2_bwd` writes `d_attn_proj`
directly (`nn/builder.rs:662-669`, `dx` = `acts.d_attn_proj.buffer`): one ulp there propagates to
`d_attn_context` → `d_qkv`, which `nn/tests.rs::the_flag_off_step_is_the_step_from_before_the_flag`
compares bit for bit. With the vec4 kernel that test fails; with the exact kernel it passes.

### What it needs

Only `norm2_bwd` has to stay exact. `norm1_bwd` writes the block's input gradient (`prev_d_x`,
which reaches `d_mix` / the embedding), and the final-norm backward writes the LM-head input
gradient; **neither is fingerprinted** — `nn/tests.rs` says so in a comment ("the loss and the
embedding gradient are not fingerprinted"), and the embedding scatter is already order-dependent.

So: compile `RMSNORM_BACKWARD_WGSL` twice, exactly as `ATTN_HD4_VARIANTS` and `CE_VC_VARIANTS`
already do (`norm.rs` would export two templates; `registry.rs` gains
`rmsnorm_backward_pipeline_for(norm_index)` or a `NormKind::{Fingerprinted, Free}` selector), and
have `builder.rs`'s `normalise_bwd_bg` pick per node: `norm2_bwd` → exact, `norm1_bwd` and
`final_norm_bwd` → vec4. The two kernels declare the same seven bindings in the same order, so one
bind group works for either and no layout changes.

Expected: −0.66 ms (norm 1) − 0.09 ms (final) = **−0.75 ms**, and the bit-exact test stays green
because the node it guards still runs the exact kernel.

