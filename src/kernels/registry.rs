//! Pipeline registry: compiles every shader once, keeps the optional GPU profiler and
//! exposes the pre-baked dispatch helpers the model graph calls.
//!
//! # Pipeline families
//!
//! The registry holds 79 compute pipelines in six groups, each compiled by one private
//! helper in `KernelRegistry::new`:
//!
//! | group | count | what it computes |
//! |---|---|---|
//! | `GemmPipelines` | 17 | `C = A * B` forward and `dA = dC * B^T` in two hand-written tile variants, `dB = A^T * dC` in two tile variants plus a split reduction and its tree reduce, and the three generated tile geometries (`V5`, `V6`, `V7`) in all three directions |
//! | `EmbedPipelines` | 2 | token lookup into the embedding table, and its scatter-add gradient |
//! | `NormPipelines` | 9 | RMSNorm forward/backward (the backward at three per-lane counts), QK-Norm forward/backward at two head widths, dgamma column sum |
//! | `AttnPipelines` | 14 | causal flash-attention forward plus the dQ, dK and dV passes, the fused dK+dV pass and the cached single-row decode pass, at two head widths, plus the fused dK+dV at a third width and the 128-row dQ workgroup |
//! | `OptimPipelines` | 5 | AdamW, the three Muon passes, and the Newton-Schulz `axpby` term |
//! | `ElementwisePipelines` | 32 | RoPE (batched and at an explicit position), the KV-cache append, SwiGLU forward/backward, cross-entropy (streaming and two register widths), residual add, grad-sq-norm, depth-mix axpby and dot, the fused mix+norm (one pipeline per source count up to the device's storage limit), and the tiled transpose in its overwriting and accumulating forms |
//!
//! Compilation order inside `new` is the order of these calls; the pipelines do not depend on
//! each other, so the order only affects which shader the driver reports first in a log.
//!
//! # Why attention is compiled per head width
//!
//! Every attention kernel keeps its row vectors and its LDS tiles as `HD4` vec4 lanes, where
//! `HD4 = head_dim / 4`. Compiled at the worst case (16 lanes, `head_dim = 64`) a `head_dim = 32`
//! model runs twice the FMA trip count and holds twice the registers, half of them zero. The
//! shaders are therefore templated on `HD4` and compiled once per entry of
//! [`ATTN_HD4_VARIANTS`]; `specialise_attn` fills the width in at startup.
//!
//! `override HD4: u32 = 16u` plus `PipelineCompilationOptions::constants` would be the tidier
//! mechanism, and naga does carry pipeline constants through to SPIR-V specialization constants
//! for loop bounds, but it evaluates an array length as a const-expression only: see
//! `naga::front::wgsl::lower::Lowerer::array_size`, which lowers the length through
//! `GlobalContext::as_const` and then `eval_expr_to_u32`, and the constant evaluator's
//! `Expression::Override(_) => Err(ConstantEvaluatorError::Override)`. A width that cannot size
//! `array<vec4<f32>, HD4>` cannot remove the padding, so the source is substituted instead.
//!
//! All variants of one kernel share a single `BindGroupLayout`: the widest width is compiled
//! first with a reflected layout, and every other width is compiled against an explicit
//! `PipelineLayout` built from that same object. A bind group baked for one width therefore binds
//! to all of them, which is what lets `nn/builder.rs` keep one bind group per node.
//!
//! QK-Norm is specialised the same way and for the same class of waste, on `QK_HD_VARIANTS`: at
//! `head_dim = 32` the fixed 64-lane kernel reduced 32 real values and 32 zeros in a 6-step
//! tree, with half the wave idle. The narrow variant reduces one head per 32-lane group, two
//! heads per workgroup, in a 5-step tree, and `qk_norm_grid` halves the grid to match.
//!
//! # Why the RMSNorm backward is compiled per row width
//!
//! The backward keeps its `dgamma` accumulator in `LANES = ceil(dim / 64)` registers per lane
//! and walks the row in the same `lane + k * 64` order, so `LANES` sizes a register array and is
//! substituted into the template for the same reason `HD4`, `HD` and `VC` are: an array length
//! cannot be a pipeline override on naga 22. Compiled only at the widest case the reference
//! model ran 13 of 16 iterations and 13 of 16 registers dead, at 62 GB/s against the 197 its
//! forward reaches; the variants are [`RMSNORM_BWD_LANES_VARIANTS`] and
//! `rmsnorm_backward_pipeline_for(dim)` is the only place that decides. A narrower instance is
//! bit-identical to the widest one: every dropped iteration was guarded by `i < dim` and touched
//! nothing, and the live iterations run in the same order.
//!
//! # Why the fused depth mix exists
//!
//! The unfused forward builds `mix[l]` with one read-modify-write dispatch per source
//! (`MIX_AXPBY_WGSL`, 21 dispatches over 6 layers at the reference model) and the block's first
//! RMSNorm reads that row again right after. `mix::mix_norm_wgsl` generates one kernel per
//! source count that accumulates the weighted sources into one register, stores `mix[l]` once
//! and forms the row's sum of squares from those same register values, then norm output and
//! `rsqrt` exactly as the forward kernel writes them. The per-component accumulation chain over
//! the sources is the unfused path's own chain in its own order, so the three outputs are the
//! unfused pair's bits; `mix_norm_variants_are_bit_identical` holds every compiled count to
//! that, and `nn/forward.rs::the_fused_mix_norm_forward_is_the_unfused_passes` holds the whole
//! forward graph to it through the logits. Measured at the reference model the unfused pair is
//! 1.19 ms per step and the fused kernel 0.54 ms, pass sum 64.93 -> 64.14 ms, losses unchanged
//! at the logged steps; the default runs it on every `train_depth_mix` model
//! ([`MIX_NORM_FUSED_DEFAULT`]) and `POLARIS_MIX_NORM=0` pins the unfused passes back.
//!
//! # Why dQ has a 128-row workgroup
//!
//! The dQ pass is one 64-lane wave per workgroup walking the keys serially with its row in
//! registers, the largest single pool in the profile and the one that is latency-bound rather
//! than throughput-bound. `CAUSAL_ATTN_BACKWARD_DQ128_WGSL` covers a 128-row block with 128
//! threads, each lane still one query row, so the arithmetic is the classic pass bit for bit
//! and the only change is placement: a workgroup's waves always land on one SIMD, so the wide
//! workgroup is two of those waves co-resident by construction and one wave's stalls hide
//! behind the other's FMAs. Two waves of three `HD4`-deep rows must fit the 256-VGPR file,
//! which ends at `HD4 = 8` ([`ATTN_DQ128_HD4_VARIANTS`]); above it the accessor answers `None`
//! and the classic pass stays. `attn_backward_dq_dispatch` is the only place that decides
//! which one runs, and `POLARIS_ATTN_DQ128=0|1` forces either for an A/B.
//!
//! Measured, the guarantee buys nothing here: the classic grid at the reference model is 384
//! workgroups of 64 threads over 144 SIMDs, and with the rows at 96 VGPRs two of them fit per
//! SIMD, so the scheduler already keeps a second wave on every active SIMD — the paired bench
//! rounds put the two structures at 1.267 against 1.262 ms per dispatch and the profiled step
//! at 6.89 against 7.04 ms (the wide 2.2% behind), both at `head_dim = 32`. What the wide
//! workgroup pays for its guarantee is a shared barrier — its two waves run the same tile loop
//! and can only drift within a tile, where two co-resident classic workgroups barrier
//! independently — and an idle half during staging (`TILE * HD4` vec4s over 128 lanes at
//! `HD4 = 8`). The dK pass, same three rows and same 64-row workgroup, runs the same shape at
//! 1.195 ms in the same bench, so the wide variant sits at the classic rate and below the
//! budget's best; the lesson the RMSNorm backward taught (one wave per SIMD below a
//! 128-workgroup grid) does not transfer to a grid 384 workgroups wide. The variant is kept
//! behind `POLARIS_ATTN_DQ128=1` because the measurement is shape-specific, not because it
//! won.
//!
//! # Why the five GEMM kernels all exist
//!
//! The two hand-written kernels date from a two-variant world; the three generated tile
//! geometries were measured against them and kept where they win. `GemmVariant::select`,
//! `select_backward_a` and `select_backward_b` in `gemm.rs` hold the measured rules; in short,
//! forward takes `V7` wherever the shape lets it and `V1` for long reductions into narrow
//! outputs, `dA` takes `V1`/`V6`/`V5` by output width and reduction length, and `dB` takes `V1`
//! for residency unless the shape is both wide and tall, with a split-K reduction over `m` (and
//! its deterministic tree reduce) wherever the plain grid would fall below one workgroup per
//! compute unit. All five share one bind group layout byte for byte, so a node keeps one bind
//! group no matter which of them runs.
//!
//! # Why cross-entropy is compiled per row width
//!
//! The register cross-entropy keeps a whole logits row in `CE_VC_VARIANTS[i]` registers per lane
//! and takes the max, the sum of `exp` and the gradient from them, so `VC` sizes a register
//! array and is substituted into the template for the same reason `HD4` is: an array length
//! cannot be a pipeline override on naga 22. A vocabulary wider than every variant streams the
//! row three times with the plain kernel; `cross_entropy_pipeline_for(vocab_size)` is the only
//! place that decides, and every variant shares the streaming kernel's bind group layout.
//!
//! # Why the scalar and the float4 GEMM both exist
//! All five share one bind group layout byte for byte (`M, K, N` uniform, then `A`, `B`, `C`
//! as storage buffers), so a bind group built for one is valid for the others and only the
//! pipeline and the dispatch grid change.
//!
//! - `V1` is a 64x64 workgroup tile with a 4x4 per-thread tile and scalar `f32` loads. It
//!   guards every access against `M`, `N` and `K`, so it runs any shape, including odd row
//!   counts and `K` that does not tile.
//! - `V3` is a 128x64 tile with a 8x4 per-thread tile, `vec4` global loads and `vec4` stores.
//!   It needs whole 16-wide `k` tiles and 16-byte aligned rows (`K % 16 == 0 && N % 4 == 0`
//!   forward), because it stages and stores `vec4`s without a scalar tail. Halving the number
//!   of memory transactions and doubling the rows per workgroup is what buys its speed; the
//!   tail cases are what make it unusable on arbitrary shapes.
//! - `V5`, `V6` and `V7` are generated by `gemm::gemm_tile_wgsl` from three [`TileShape`]s —
//!   one module per (geometry, direction) pair, the tile sizes substituted at startup, for the
//!   same naga-22 reason the other templates exist (a tile size cannot be a pipeline
//!   override). `V5` and `V6` are 128x64 output tiles at 4x8 and 8x8 per thread (four and two
//!   waves per workgroup), `V7` is 64x64 at 4x8 (two waves). All three read whole `vec4`s on
//!   every operand, so they need the direction's row lengths to be multiples of four
//!   (`GemmVariant::supports*`), and their tiles guard the edges.
//!
//! # How a variant is chosen
//!
//! `GemmVariant::select`, `select_backward_a` and `select_backward_b` hold the measured
//! rules (the comment blocks in `gemm.rs` carry the numbers). In short:
//!
//! - forward: a long reduction into a narrow output (`k >= 512 && n <= 192`) takes `V1` —
//!   4096x512x192 measured 0.452 ms on v1 against 0.537 on v5 and 0.746 on v7 — and every
//!   other shape `V7` supports takes `V7`: it won all five forward shapes of both reference
//!   models by 6..21% over v3 (4096x512x512: 0.742 against v3's 0.943). `V3`, then `V1`,
//!   take what `V7` cannot.
//! - `dA`: a narrow output with a long reduction (`k < 512 && n >= 1024`) takes `V1`
//!   (192x1024: 0.884, 192x2048: 1.556); otherwise `V6` once `n >= 1024 || k >= 1024` (512x1536:
//!   2.438, 512x3328: 4.546), `V5` below that (192x576: 0.373, 512x512: 0.896), `V3`/`V1` as
//!   fallbacks. The 128-row tiles lose the 192-row output to padding, which is what keeps the
//!   narrow shapes on the generated 64x64 tile.
//! - `dB`: the output is the weight, the smallest grid of the step, so the rule is residency:
//!   `V1` wins unless the shape is both wide and tall (`n >= 2048 && k >= 512`, where `V7`'s
//!   leaner single LDS stage wins: 512x3328 v7 3.984 against v1's 9.473) or the `V3` grid has
//!   at least four workgroups per compute unit and no 128-row padding. v1 measured 13..41%
//!   faster than v3 on all five reference shapes of the small model.
//! - `dB` additionally splits its `m` reduction (`GemmVariant::db_split_factor`): when the
//!   plain kernel's grid is below one workgroup per compute unit and the reduction is long
//!   enough, the split pass writes four `k x n` partials and `dB Split-K Reduce` folds them in
//!   ascending split order. The measured case for it is the grid: the same 64x64 kernel ran
//!   9/24/27-workgroup grids at 539/1412/1598 GFLOPS against 2009/2955 at 48/96, and the split
//!   is what puts the narrow products back at the wide ones' rate. The split changes the
//!   summation order, so it is not bit-identical to the unsplit kernel; the shapes it applies
//!   to are listed next to the rule.
//! - `POLARIS_GEMM=v1|v3|v5|v6|v7` forces one variant when it supports the shape, for A/B
//!   runs, and turns the split off with it; `POLARIS_SPLIT_K=0` disables only the split.
//!
//! Because the pick depends on the shape, a bind group must be built with the layout of the
//! kernel that will run: `gemm_forward_layout`, `gemm_backward_a_layout` and
//! `gemm_backward_b_layout` answer with the layout of the pipeline the matching dispatch
//! helper selects.

use super::attention::{
    ATTN_HD4_MARKER, CAUSAL_ATTN_BACKWARD_DKV_WGSL, CAUSAL_ATTN_BACKWARD_DK_WGSL,
    CAUSAL_ATTN_BACKWARD_DQ128_WGSL, CAUSAL_ATTN_BACKWARD_DQ_WGSL, CAUSAL_ATTN_BACKWARD_DV_WGSL,
    CAUSAL_ATTN_DECODE_WGSL, CAUSAL_ATTN_FORWARD_WGSL, KV_APPEND_WGSL, ROPE_AT_WGSL,
};
use super::common::dispatch_1d_safe;
use super::embed::{EMBEDDING_BACKWARD_WGSL, EMBEDDING_FORWARD_WGSL};
use super::gemm::*;
use super::loss::{
    CE_VC_MARKER, CROSS_ENTROPY_REGISTER_WGSL, CROSS_ENTROPY_WGSL, GRAD_SQNORM_WGSL,
};
use super::loopops::{
    LOOP_BLEND_DOT_WGSL, LOOP_BLEND_WGSL, LOOP_DOT_WGSL, LOOP_GATE_FINALIZE_WGSL,
    LOOP_SCALED_ADD_WGSL, LOOP_SCALE_WGSL, RECIPE_DOT_WGSL, RECIPE_SCALE_WGSL, SOFTCAP_BACKWARD_WGSL,
    SOFTCAP_FORWARD_WGSL, VR_BACKWARD_WGSL, VR_BLEND_WGSL, VR_DOT_WGSL, VR_FIRST_ADD_WGSL,
    X0_BLEND_WGSL,
};
use super::mix::{ADD_TENSORS_WGSL, MIX_AXPBY_WGSL, MIX_DOT_WGSL, mix_norm_wgsl};
use super::norm::{
    COLUMN_SUM_WGSL, QK_HD_MARKER, QK_NORM_BACKWARD_WGSL, QK_NORM_FORWARD_WGSL,
    RMSNORM_BACKWARD_WGSL, RMSNORM_BWD_LANES_MARKER, RMSNORM_FORWARD_WGSL,
};
use super::optim::{
    ADAMW_WGSL, AXPBY_WGSL, MUON_MOMENTUM_WGSL, MUON_UPDATE_WGSL, SCALE_BY_INV_NORM_WGSL,
};
use super::rope::ROPE_WGSL;
use super::swiglu::{SWIGLU_BACKWARD_WGSL, SWIGLU_FORWARD_WGSL};
use super::transpose::{TRANSPOSE_ADD_WGSL, TRANSPOSE_TILE, TRANSPOSE_WGSL};
use crate::vulkan::VulkanEngine;
use anyhow::Result;
use std::cell::RefCell;
use wgpu::*;

pub struct KernelRegistry {
    pub gemm_forward_pipeline: ComputePipeline,
    pub gemm_forward_v3_pipeline: ComputePipeline,
    pub gemm_backward_a_pipeline: ComputePipeline,
    pub gemm_backward_b_pipeline: ComputePipeline,
    pub gemm_backward_a_v3_pipeline: ComputePipeline,
    pub gemm_backward_b_v3_pipeline: ComputePipeline,
    /// The generated register-tiled kernels, one set per [`TileShape`]. `gemm_tile_pipeline`
    /// resolves a [`GemmVariant`] to the right one.
    gemm_tiles: Vec<GemmTilePipelines>,
    /// The split reduction of the narrow `dB` products and the tree reduce that folds its
    /// partials; both are dispatched by `dispatch_gemm_backward_b`.
    gemm_backward_b_split_pipeline: ComputePipeline,
    gemm_reduce_pipeline: ComputePipeline,
    pub embedding_forward_pipeline: ComputePipeline,
    pub embedding_backward_pipeline: ComputePipeline,
    pub rmsnorm_forward_pipeline: ComputePipeline,
    pub rmsnorm_backward_pipeline: ComputePipeline,
    /// The same backward compiled for the narrower per-lane counts of
    /// [`RMSNORM_BWD_LANES_VARIANTS`] (every entry but the widest). Reach both through
    /// `rmsnorm_backward_pipeline_for(dim)`, never directly.
    rmsnorm_backward_narrow: Vec<ComputePipeline>,
    pub rope_pipeline: ComputePipeline,
    pub swiglu_forward_pipeline: ComputePipeline,
    pub swiglu_backward_pipeline: ComputePipeline,
    pub cross_entropy_forward_backward_pipeline: ComputePipeline,
    /// The same cross-entropy with the logits row in registers, one pipeline per entry of
    /// [`CE_VC_VARIANTS`]. Reach it through `cross_entropy_pipeline_for(vocab_size)`.
    cross_entropy_register: Vec<ComputePipeline>,
    pub adamw_pipeline: ComputePipeline,
    pub add_tensors_pipeline: ComputePipeline,
    /// Tiled `f32` transpose: `dst[cols x rows] = src[rows x cols]` and its accumulating form,
    /// both walked by [`TRANSPOSE_TILE`] workgroups. Weight tying refreshes the LM head with the
    /// first and folds the head's gradient into the embedding with the second.
    pub transpose_pipeline: ComputePipeline,
    pub transpose_add_pipeline: ComputePipeline,
    pub attn_forward_pipeline: ComputePipeline,
    pub attn_backward_dq_pipeline: ComputePipeline,
    pub attn_backward_dk_pipeline: ComputePipeline,
    pub attn_backward_dv_pipeline: ComputePipeline,
    /// The same four attention kernels plus the fused dK+dV pass compiled for the narrow head
    /// width; the plain fields above hold the widest variant. Reach both through the
    /// `*_pipeline_for(head_dim)` accessors, never directly.
    attn_narrow: AttnPipelines,
    /// The fused dK+dV pass at `HD4 = 12`, the widest width whose four live vec4 rows
    /// (`k`, `v`, `dk`, `dv`) still fit the register budget (see [`ATTN_DKV_HD4_VARIANTS`]).
    /// `attn_narrow` holds the `HD4 = 8` one and the widest variant has none, so
    /// `attn_backward_dkv_pipeline_for` is what decides between fused and two-pass.
    attn_dkv_mid: ComputePipeline,
    /// The dQ pass whose workgroup covers 128 query rows with 128 threads — two waves on one
    /// SIMD — compiled only for the width where both waves fit the register budget
    /// ([`ATTN_DQ128_HD4_VARIANTS`]). Reach it through `attn_backward_dq128_pipeline_for`;
    /// `attn_backward_dq_dispatch` picks between it and the classic pass for the trainer.
    attn_backward_dq128: ComputePipeline,
    /// The cached one-row attention kernel for the widest head width; `attn_narrow` holds the
    /// narrow one. `attn_decode_pipeline_for(head_dim)` picks.
    pub attn_decode_pipeline: ComputePipeline,
    pub qk_norm_forward_pipeline: ComputePipeline,
    pub qk_norm_backward_pipeline: ComputePipeline,
    /// The two QK-Norm kernels compiled for the narrow head width; the plain fields above hold
    /// the widest. Reach both through `qk_norm_*_pipeline_for(head_dim)`.
    qk_norm_narrow: QkNormPipelines,
    pub grad_sqnorm_pipeline: ComputePipeline,
    pub column_sum_pipeline: ComputePipeline,
    pub muon_momentum_pipeline: ComputePipeline,
    pub scale_by_inv_norm_pipeline: ComputePipeline,
    pub axpby_pipeline: ComputePipeline,
    pub mix_axpby_pipeline: ComputePipeline,
    pub mix_dot_pipeline: ComputePipeline,
    /// The fused forward depth mix + RMSNorm 1, one pipeline per source count
    /// `1..=[MIX_NORM_MAX_SOURCES]` (`mix::mix_norm_wgsl`). Reach it through
    /// `mix_norm_pipeline_for(nsrc)`; a layer mixing more sources than the widest keeps the
    /// unfused passes.
    mix_norm: Vec<ComputePipeline>,
    /// Whether the trainer dispatches the fused mix+norm kernel where the model trains the
    /// mixing scalars. Read from `POLARIS_MIX_NORM` (0|1) at startup against
    /// [`MIX_NORM_FUSED_DEFAULT`]; `pub(crate)` so the tests can pin either side of the A/B
    /// without env races.
    pub(crate) mix_norm_fused: bool,
    /// Looped depth (`nn::loop_depth`, `kernels/loopops.rs`): the gated residual, the input
    /// re-injection, the scaled gradient copies, the two gate reductions and the chain rule
    /// that turns them into `dL/dtheta`. Never dispatched at `loop_count = 1`.
    pub loop_scaled_add_pipeline: ComputePipeline,
    pub loop_blend_pipeline: ComputePipeline,
    pub loop_scale_pipeline: ComputePipeline,
    pub loop_dot_pipeline: ComputePipeline,
    pub loop_blend_dot_pipeline: ComputePipeline,
    pub loop_gate_finalize_pipeline: ComputePipeline,
    /// The recipe upgrades (`ModelConfig::x0_shortcut` / `value_residual` / `logit_softcap`),
    /// compiled alongside the loop's own kernels because they are the same family of
    /// residual-stream scalar arithmetic. The builder bakes their bind groups only where the
    /// matching flag is on, so a flag-off model never dispatches one.
    pub x0_blend_pipeline: ComputePipeline,
    pub recipe_dot_pipeline: ComputePipeline,
    pub recipe_scale_pipeline: ComputePipeline,
    pub vr_blend_pipeline: ComputePipeline,
    pub vr_dot_pipeline: ComputePipeline,
    pub vr_backward_pipeline: ComputePipeline,
    pub vr_first_add_pipeline: ComputePipeline,
    pub softcap_forward_pipeline: ComputePipeline,
    pub softcap_backward_pipeline: ComputePipeline,
    pub muon_update_pipeline: ComputePipeline,
    /// Incremental decoding, one token per dispatch: position encoding at an explicit `pos`,
    /// the KV-cache append, and the cached attention (which has its own per-width variants).
    pub rope_at_pipeline: ComputePipeline,
    pub kv_append_pipeline: ComputePipeline,
    profiler: RefCell<Option<GpuProfiler>>,
}

/// Per-pass GPU timing with timestamp queries. While enabled, every pass begun through
/// `KernelRegistry::begin_pass` records its start and end time under its label.
struct GpuProfiler {
    query_set: QuerySet,
    resolve: Buffer,
    readback: Buffer,
    labels: Vec<String>,
    capacity: u32,
}

const PROFILER_MAX_PASSES: u32 = 2048;

/// The profiler label of the tree reduce that folds a split `dB` into the weight gradient. One
/// label for every product, so the pass table shows the reduce of the whole step in one row; the
/// split pass that precedes it carries the node's own label.
const DB_SPLIT_REDUCE_LABEL: &str = "dB Split-K Reduce";

/// The head widths, in vec4 units (`head_dim / 4`), that every attention kernel is compiled for,
/// narrowest first. `head_dim = 32`, the reference model, is the narrow one; a model whose
/// `head_dim / 4` falls between two entries runs on the next wider one and leaves its tail lanes
/// at zero, which is the same arithmetic a fixed 16-lane kernel did, only with fewer of them.
pub const ATTN_HD4_VARIANTS: [u32; 2] = [8, 16];

/// The width the plain `attn_*_pipeline` fields hold: the widest, so every caller that does not
/// know the model's head width keeps the kernel that works for any `head_dim` up to 64.
const ATTN_HD4_WIDEST: u32 = ATTN_HD4_VARIANTS[ATTN_HD4_VARIANTS.len() - 1];

/// The head widths, in vec4 units, the fused dK+dV kernel is compiled for, narrowest first. It is
/// its own list and not [`ATTN_HD4_VARIANTS`] because the fused pass stops where the two separate
/// passes stop being cheaper than the registers: `k`, `v`, `dk` and `dv` live at once, four
/// `HD4`-deep vec4 rows, `16 * HD4` VGPRs — 128 at `head_dim = 32`, 192 at 48, 256 at 64 where no
/// wave of this shape fits the gfx803 budget.
///
/// Compiled is not the same as dispatched: at `head_dim = 32` the four rows are 128 VGPRs, the
/// exact point where `256 / V` drops from two waves per SIMD to one, and the fused pass measured
/// 11.56 ms against 10.22 ms for the dK/dV pair (step 11, S=256, b=16, h=6) on the RX 580 — see
/// `CAUSAL_ATTN_BACKWARD_DKV_WGSL`. `nn/forward.rs` therefore dispatches it only up to
/// `KernelRegistry::ATTN_DKV_FUSED_MAX_HEAD_DIM`; above that this list says what *could* run, not
/// what should.
pub const ATTN_DKV_HD4_VARIANTS: [u32; 2] = [8, 12];

/// The head widths, in vec4 units, the 128-row dQ workgroup is compiled for, narrowest first.
/// A workgroup of 128 threads is two waves that must land on one SIMD, so two waves of the
/// kernel's three `HD4`-deep rows (`q`, `dout`, `dq`, `12 * HD4` VGPRs per lane) have to fit
/// the 256-VGPR file together: `24 * HD4` plus everything the kernel keeps besides its rows
/// has to stay under 128. At `HD4 = 8` that leaves 32 VGPRs for the walk's state and the
/// staging; at `HD4 = 12` the rows alone are 144 per wave and the workgroup cannot be placed
/// at all — the same cliff that keeps `head_dim = 64` on the dK/dV pair.
pub const ATTN_DQ128_HD4_VARIANTS: [u32; 1] = [8];

/// The default of `attn_backward_dq_dispatch`: whether the trainer runs the 128-row dQ
/// workgroup where it exists. Measured against the classic pass at the reference shape it is
/// a wash, not a win: paired interleaved bench rounds put the two at 1.267 against 1.262 ms
/// per dispatch (b=16, s=256, h=6, hd=32, `bench/dq128-bench3.log`), and the profiled step
/// puts the wide pass 2.2% behind (7.04 against 6.89 ms over six dispatches,
/// `bench/dq128-profile-wide.log` against `bench/dq128-profile.log`), because the classic
/// grid already keeps two of its 96-VGPR waves per SIMD and the wide workgroup only couples
/// the pair to one barrier. The variant stays compiled, tested and reachable behind
/// `POLARIS_ATTN_DQ128=1`; the classic pass stays the default.
pub const ATTN_DQ128_DEFAULT: bool = false;

/// The values per lane every cross-entropy register variant is compiled for, narrowest first.
/// A row wider than `64 * vc` runs the streaming kernel instead: at `vc = 32` a lane holds the
/// 32 floats of a 2048-row vocabulary, which is the reference model's table, and `vc = 64`
/// covers 4096. Both are compiled once at startup; the choice is per model, by vocabulary.
pub const CE_VC_VARIANTS: [u32; 2] = [32, 64];

/// The head widths, in floats, that both QK-Norm kernels are compiled for, narrowest first.
/// `head_dim = 32`, the reference model, is the narrow one: a 64-lane workgroup normalises two
/// heads at that width. A model whose width falls between two entries runs on the next wider
/// one, whose workgroup normalises fewer heads and leaves that head's tail lanes at zero — the
/// same arithmetic the single fixed kernel did, for any width up to 64.
pub const QK_HD_VARIANTS: [u32; 2] = [32, 64];

/// The width the plain `qk_norm_*_pipeline` fields hold: the widest, so one workgroup is one
/// head and every caller that does not know the model's head width keeps working.
const QK_HD_WIDEST: u32 = QK_HD_VARIANTS[QK_HD_VARIANTS.len() - 1];

/// The per-lane accumulator counts, `ceil(dim / 64)`, the RMSNorm backward is compiled for,
/// narrowest first. `dim = 192`, the reference model, needs 3: the widest instance kept 13 of 16
/// iterations and 13 of 16 `dg` registers dead and ran the pass at 62 GB/s against the 197 the
/// forward reaches (`PERF_NOTES` item 2). A `dim` between two entries runs on the next wider one
/// and leaves its tail iterations guarded no-ops, which is the same arithmetic the single fixed
/// kernel did, for any width up to 1024. Three is the widest list worth compiling: a variant per
/// multiple of 64 would be 16 pipelines for the four shapes the repo trains.
pub const RMSNORM_BWD_LANES_VARIANTS: [u32; 3] = [3, 8, 16];

/// The per-lane count the plain `rmsnorm_backward_pipeline` field holds: the widest, so every
/// caller that does not know the model's row width keeps the kernel that works for any `dim` up
/// to 1024.
const RMSNORM_BWD_LANES_WIDEST: u32 = RMSNORM_BWD_LANES_VARIANTS[RMSNORM_BWD_LANES_VARIANTS.len() - 1];

/// The widest source count the fused depth-mix + RMSNorm-1 kernel is compiled for. Layer `l`
/// mixes `l + 1` sources, so this covers models of up to [`MIX_NORM_MAX_SOURCES`] layers. The
/// list actually compiled is bounded below this by the device: the kernel binds one storage
/// buffer per source on top of its [`MIX_NORM_FIXED_STORAGE`] fixed ones, and
/// `mix_norm_pipeline_for` answers `None` for a count past whichever bound is narrower, which
/// keeps those layers on the unfused passes.
pub const MIX_NORM_MAX_SOURCES: usize = 12;

/// Storage bindings the fused mix+norm kernel holds besides its sources: alpha, gamma, `mix`,
/// the norm output and its rsqrt. The uniform does not count against
/// `max_storage_buffers_per_shader_stage`.
pub const MIX_NORM_FIXED_STORAGE: usize = 5;

/// Whether the trainer replaces the unfused depth-mix passes and the block's first RMSNorm with
/// the fused kernel (`mix::mix_norm_wgsl`) on a model that trains the mixing scalars
/// (`train_depth_mix`). `POLARIS_MIX_NORM=0|1` forces either side for an A/B.
///
/// Landed on the measured profile of the reference model (`--depth-mix`, step 40): the unfused
/// pair is 1.00 ms of Depth Mix Forward (21 dispatches) plus 0.19 ms of RMSNorm 1 Forward, the
/// fused kernel is 0.54 ms over its 6 dispatches, and the step's pass sum moves 64.93 -> 64.14 ms
/// (233 -> 227 passes) with the skipped `mix` clears and 6 pass boundaries included
/// (`bench/mixnorm-profile-base.log` against `bench/mixnorm-profile-fused.log`). The losses at
/// steps 1/15/30/45 are identical to the printed precision: the fused kernel is the unfused
/// pair's arithmetic bit for bit (`mix_norm_variants_are_bit_identical`).
///
/// The dense graph (`train_depth_mix` off) never runs the fused kernel whatever the flag says:
/// at identity alpha its command stream is pinned byte for byte to the plain residual chain,
/// mix passes included, so the fusion may only ever change a depth-mix-trained run.
pub const MIX_NORM_FUSED_DEFAULT: bool = true;

impl KernelRegistry {
    /// The narrowest cross-entropy variant whose register row still holds the whole vocabulary,
    /// or `None` when the table is wider than every variant and the row has to be streamed.
    /// `vocab_size` is a multiple of 4 (`ModelConfig::validate`), not of 64, so the last lane
    /// of a variant's row may be partly empty.
    fn ce_variant(vocab_size: usize) -> Option<usize> {
        let vc_needed = (vocab_size as u32).div_ceil(64);
        CE_VC_VARIANTS.iter().position(|&vc| vc >= vc_needed)
    }

    /// The cross-entropy kernel for a vocabulary of `vocab_size` rows of logits: the register
    /// variant when one holds the row, the three-read streaming kernel otherwise. Both declare
    /// the same five bindings, so the model's bind group works for either.
    pub fn cross_entropy_pipeline_for(&self, vocab_size: usize) -> &ComputePipeline {
        match Self::ce_variant(vocab_size) {
            Some(i) => &self.cross_entropy_register[i],
            None => &self.cross_entropy_forward_backward_pipeline,
        }
    }

    /// Bind group layout of the cross-entropy kernel that `cross_entropy_pipeline_for` will
    /// pick. All variants were compiled against this one layout object.
    pub fn cross_entropy_layout(&self, vocab_size: usize) -> BindGroupLayout {
        self.cross_entropy_pipeline_for(vocab_size).get_bind_group_layout(0)
    }

    /// The QK-Norm variant a model with `head_dim` runs: the narrowest width that still holds a
    /// head. `ModelConfig` has already rejected `head_dim > 64`; a width above every variant
    /// falls back to the widest, which is the kernel that works for any width up to 64.
    fn qk_variant(head_dim: usize) -> usize {
        QK_HD_VARIANTS
            .iter()
            .position(|&v| v as usize >= head_dim)
            .unwrap_or(QK_HD_VARIANTS.len() - 1)
    }

    /// The QK-Norm forward kernel for a model with `head_dim` (see [`QK_HD_VARIANTS`]).
    pub fn qk_norm_forward_pipeline_for(&self, head_dim: usize) -> &ComputePipeline {
        match Self::qk_variant(head_dim) {
            0 => &self.qk_norm_narrow.forward,
            _ => &self.qk_norm_forward_pipeline,
        }
    }

    /// The QK-Norm backward kernel for a model with `head_dim`.
    pub fn qk_norm_backward_pipeline_for(&self, head_dim: usize) -> &ComputePipeline {
        match Self::qk_variant(head_dim) {
            0 => &self.qk_norm_narrow.backward,
            _ => &self.qk_norm_backward_pipeline,
        }
    }

    /// Dispatch grid for both QK-Norm directions: one workgroup per `(token, head group)`, where
    /// a group is `64 / HD` heads of the variant the model runs. `x` is the token, so the grid
    /// is the same shape the old one-head-per-workgroup kernel took with `y = num_heads`.
    pub fn qk_norm_grid(b_s: u32, num_heads: u32, head_dim: usize) -> (u32, u32, u32) {
        let lanes_per_head = QK_HD_VARIANTS[Self::qk_variant(head_dim)];
        (b_s, num_heads.div_ceil(64 / lanes_per_head), 1)
    }

    /// The entry of [`RMSNORM_BWD_LANES_VARIANTS`] a model with row width `dim` runs: the
    /// narrowest per-lane count that still holds the row. `ModelConfig` has already rejected
    /// `dim > 1024`; a count above every variant falls back to the widest, which is the kernel
    /// that works for any width up to 1024.
    fn rmsnorm_bwd_variant(dim: usize) -> usize {
        let lanes_needed = dim.div_ceil(64) as u32;
        RMSNORM_BWD_LANES_VARIANTS
            .iter()
            .position(|&v| v >= lanes_needed)
            .unwrap_or(RMSNORM_BWD_LANES_VARIANTS.len() - 1)
    }

    /// The RMSNorm backward kernel for a model with row width `dim` (see
    /// [`RMSNORM_BWD_LANES_VARIANTS`]). All variants declare the same seven bindings and were
    /// compiled against one layout object — the widest one's, reflected — so the bind groups
    /// `nn/builder.rs` bakes per norm node are valid for whichever of them this answers.
    pub fn rmsnorm_backward_pipeline_for(&self, dim: usize) -> &ComputePipeline {
        let i = Self::rmsnorm_bwd_variant(dim);
        if i + 1 == RMSNORM_BWD_LANES_VARIANTS.len() {
            &self.rmsnorm_backward_pipeline
        } else {
            &self.rmsnorm_backward_narrow[i]
        }
    }

    /// The fused depth-mix + RMSNorm-1 kernel whose source bindings hold `nsrc` sources, or
    /// `None` past the counts this device allowed the registry to compile (see
    /// [`MIX_NORM_MAX_SOURCES`]): a layer mixing more sources than the widest keeps the unfused
    /// passes. Each count is its own bind group layout (the source buffers are one binding per
    /// source), so `nn/builder.rs` bakes every fused bind group against the layout of the
    /// pipeline this answers for its layer.
    pub fn mix_norm_pipeline_for(&self, nsrc: usize) -> Option<&ComputePipeline> {
        (nsrc >= 1 && nsrc <= self.mix_norm.len()).then(|| &self.mix_norm[nsrc - 1])
    }

    /// `POLARIS_MIX_NORM=0|1` forces either side of the fused-mix A/B, else
    /// [`MIX_NORM_FUSED_DEFAULT`]. Read once at startup.
    fn mix_norm_fused_from_env() -> bool {
        match std::env::var("POLARIS_MIX_NORM").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => MIX_NORM_FUSED_DEFAULT,
        }
    }
}

impl KernelRegistry {
    /// The widest head width (in floats) at which `nn/forward.rs` dispatches the fused dK+dV pass:
    /// at `head_dim = 16` its four live rows are 64 VGPRs, well clear of the two-wave cliff the
    /// dK/dV pair already sits on, so its 20% fewer flops and half the `exp` calls are free. From
    /// 32 up the fusion costs more occupancy than it saves arithmetic — measured 11.56 ms fused
    /// against 10.22 ms for the pair, step 11, S=256, b=16, h=6 on the RX 580 — so the trainer
    /// keeps dK and dV there even though `attn_backward_dkv_pipeline_for` answers `Some`.
    pub const ATTN_DKV_FUSED_MAX_HEAD_DIM: usize = 16;

    /// The entry of [`ATTN_HD4_VARIANTS`] a model with `head_dim` runs: the narrowest variant that
    /// still holds one row. `ModelConfig` has already rejected `head_dim > 64` and
    /// `head_dim % 4 != 0`; a wider width than every variant falls back to the widest.
    fn attn_variant(head_dim: usize) -> usize {
        let hd4 = (head_dim / 4) as u32;
        ATTN_HD4_VARIANTS
            .iter()
            .position(|&v| v >= hd4)
            .unwrap_or(ATTN_HD4_VARIANTS.len() - 1)
    }

    /// The attention forward kernel for a model with `head_dim` (see [`ATTN_HD4_VARIANTS`]).
    pub fn attn_forward_pipeline_for(&self, head_dim: usize) -> &ComputePipeline {
        match Self::attn_variant(head_dim) {
            0 => &self.attn_narrow.forward,
            _ => &self.attn_forward_pipeline,
        }
    }

    pub fn attn_backward_dq_pipeline_for(&self, head_dim: usize) -> &ComputePipeline {
        match Self::attn_variant(head_dim) {
            0 => &self.attn_narrow.backward_dq,
            _ => &self.attn_backward_dq_pipeline,
        }
    }

    /// The 128-row dQ workgroup for a model with `head_dim`, or `None` when two waves of its
    /// three register rows would not fit the 256-VGPR budget of one SIMD (see
    /// [`ATTN_DQ128_HD4_VARIANTS`]) and the caller has to keep the classic pass. It declares
    /// the dQ bindings exactly and shares their layout, so a caller that has the dQ bind group
    /// already has this one.
    pub fn attn_backward_dq128_pipeline_for(&self, head_dim: usize) -> Option<&ComputePipeline> {
        ((head_dim / 4) as u32 <= ATTN_DQ128_HD4_VARIANTS[0]).then_some(&self.attn_backward_dq128)
    }

    /// The dQ pass and its dispatch grid a model with `head_dim` runs over `seq_len` query rows
    /// of `batch_heads` `(batch, head)` pairs: the classic 64-row workgroup, or the 128-row one
    /// where the head width fits it and the measured default says so. `POLARIS_ATTN_DQ128=0`
    /// forces the classic pass, `=1` forces the 128-row one, for A/B runs; read once on the
    /// first dQ dispatch like `POLARIS_GEMM`.
    pub fn attn_backward_dq_dispatch(
        &self,
        head_dim: usize,
        seq_len: u32,
        batch_heads: u32,
    ) -> (&ComputePipeline, (u32, u32, u32)) {
        if dq128_forced().unwrap_or(ATTN_DQ128_DEFAULT) && self.attn_backward_dq128_pipeline_for(head_dim).is_some() {
            (&self.attn_backward_dq128, (seq_len.div_ceil(128), batch_heads, 1))
        } else {
            (
                self.attn_backward_dq_pipeline_for(head_dim),
                (seq_len.div_ceil(64), batch_heads, 1),
            )
        }
    }

    pub fn attn_backward_dk_pipeline_for(&self, head_dim: usize) -> &ComputePipeline {
        match Self::attn_variant(head_dim) {
            0 => &self.attn_narrow.backward_dk,
            _ => &self.attn_backward_dk_pipeline,
        }
    }

    pub fn attn_backward_dv_pipeline_for(&self, head_dim: usize) -> &ComputePipeline {
        match Self::attn_variant(head_dim) {
            0 => &self.attn_narrow.backward_dv,
            _ => &self.attn_backward_dv_pipeline,
        }
    }

    /// The fused dK+dV kernel for a model with `head_dim`, or `None` when the head width does not
    /// fit its register budget (see [`ATTN_DKV_HD4_VARIANTS`]) and the caller has to dispatch
    /// `attn_backward_dk_pipeline_for` and `attn_backward_dv_pipeline_for` instead. The fused
    /// kernel declares the dK bindings exactly (uniform, dOut, QKV, Out, LSE, dQKV), so a caller
    /// that has the dK bind group already has this one.
    pub fn attn_backward_dkv_pipeline_for(&self, head_dim: usize) -> Option<&ComputePipeline> {
        let hd4 = (head_dim / 4) as u32;
        if hd4 <= ATTN_DKV_HD4_VARIANTS[0] {
            self.attn_narrow.backward_dkv.as_ref()
        } else if hd4 <= *ATTN_DKV_HD4_VARIANTS.last().expect("the list is never empty") {
            Some(&self.attn_dkv_mid)
        } else {
            None
        }
    }

    /// The cached single-row attention kernel for a model with `head_dim`.
    pub fn attn_decode_pipeline_for(&self, head_dim: usize) -> &ComputePipeline {
        match Self::attn_variant(head_dim) {
            0 => &self.attn_narrow.decode,
            _ => &self.attn_decode_pipeline,
        }
    }
}

impl KernelRegistry {
    pub fn gemm_forward_pipeline_for(&self, variant: GemmVariant) -> &ComputePipeline {
        match variant {
            GemmVariant::V1 => &self.gemm_forward_pipeline,
            GemmVariant::V3 => &self.gemm_forward_v3_pipeline,
            other => &self.gemm_tile(other).forward,
        }
    }

    /// The generated kernel set of a tile variant.
    fn gemm_tile(&self, variant: GemmVariant) -> &GemmTilePipelines {
        let shape = variant
            .tile_shape()
            .expect("only a generated tile variant has a TileShape");
        self.gemm_tiles
            .iter()
            .find(|set| set.shape == shape)
            .expect("every generated tile is compiled at startup")
    }

    /// Dispatch grid for `C[m x n] = A[m x k] * B[k x n]`.
    pub fn gemm_forward_grid(variant: GemmVariant, m: usize, n: usize) -> (u32, u32, u32) {
        (
            n.div_ceil(variant.block_cols()) as u32,
            m.div_ceil(variant.block_rows()) as u32,
            1,
        )
    }

    /// Executes `C[m x n] = A[m x k] * B[k x n]` with the fastest kernel that handles the shape.
    pub fn dispatch_gemm_forward(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        m: u32,
        k: u32,
        n: u32,
    ) {
        let variant = GemmVariant::select(k as usize, n as usize);
        self.dispatch_prebaked(
            encoder,
            label,
            self.gemm_forward_pipeline_for(variant),
            bind_group,
            Self::gemm_forward_grid(variant, m as usize, n as usize),
        );
    }

    /// Bind group layout of the forward GEMM kernel that `dispatch_gemm_forward` will pick.
    pub fn gemm_forward_layout(&self, k: usize, n: usize) -> BindGroupLayout {
        self.gemm_forward_pipeline_for(GemmVariant::select(k, n)).get_bind_group_layout(0)
    }

    pub fn gemm_backward_a_pipeline_for(&self, variant: GemmVariant) -> &ComputePipeline {
        match variant {
            GemmVariant::V3 => &self.gemm_backward_a_v3_pipeline,
            GemmVariant::V1 => &self.gemm_backward_a_pipeline,
            other => &self.gemm_tile(other).backward_a,
        }
    }

    pub fn gemm_backward_b_pipeline_for(&self, variant: GemmVariant) -> &ComputePipeline {
        match variant {
            GemmVariant::V3 => &self.gemm_backward_b_v3_pipeline,
            GemmVariant::V1 => &self.gemm_backward_b_pipeline,
            other => &self.gemm_tile(other).backward_b,
        }
    }

    /// Bind group layout of the dA kernel that `dispatch_gemm_backward_a` will pick.
    pub fn gemm_backward_a_layout(&self, k: usize, n: usize) -> BindGroupLayout {
        self.gemm_backward_a_pipeline_for(GemmVariant::select_backward_a(k, n)).get_bind_group_layout(0)
    }

    /// Bind group layout of the `dB` kernel that `dispatch_gemm_backward_b` will pick: the
    /// six-entry split layout (partials at binding 4, the reduce uniform at 5) for a shape the
    /// split applies to, otherwise the plain tile kernel's four-entry layout.
    pub fn gemm_backward_b_layout(&self, m: usize, k: usize, n: usize) -> BindGroupLayout {
        if Self::db_split_factor(m, k, n).is_some() {
            self.gemm_backward_b_split_pipeline.get_bind_group_layout(0)
        } else {
            self.gemm_backward_b_pipeline_for(GemmVariant::select_backward_b(k, n))
                .get_bind_group_layout(0)
        }
    }

    /// The split of the `dB` reduction `dispatch_gemm_backward_b` runs for this shape, or `None`
    /// when the plain kernel is the right one. See `GemmVariant::db_split_factor` for the rule.
    pub fn db_split_factor(m: usize, k: usize, n: usize) -> Option<u32> {
        GemmVariant::db_split_factor(m, k, n)
    }

    /// Dispatch grid for a `rows x cols` output.
    pub fn gemm_backward_grid(variant: GemmVariant, rows: usize, cols: usize) -> (u32, u32, u32) {
        (
            cols.div_ceil(variant.block_cols()) as u32,
            rows.div_ceil(variant.block_rows()) as u32,
            1,
        )
    }

    /// Dispatches `dA[m x k] = dC[m x n] * B[k x n]^T`.
    pub fn dispatch_gemm_backward_a(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        m: u32,
        k: u32,
        n: u32,
    ) {
        let variant = GemmVariant::select_backward_a(k as usize, n as usize);
        self.dispatch_prebaked(
            encoder,
            label,
            self.gemm_backward_a_pipeline_for(variant),
            bind_group,
            Self::gemm_backward_grid(variant, m as usize, k as usize),
        );
    }

    /// Dispatches `dB[k x n] = A[m x k]^T * dC[m x n]`. `m` is the reduction length.
    ///
    /// When the plain kernel's grid would be smaller than one workgroup per compute unit
    /// (`GemmVariant::db_split_factor`) the reduction is cut in four: the split pass writes one
    /// `k x n` partial per group and a second pass adds them in ascending split order. That is a
    /// different summation order, so `dB` is not bit-identical to the unsplit kernel — the three
    /// products it applies to are listed, with their measured reason, next to the rule. The split
    /// runs by default for those shapes; `POLARIS_GEMM` turns it off along with the tile choice.
    pub fn dispatch_gemm_backward_b(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        m: u32,
        k: u32,
        n: u32,
    ) {
        if let Some(splits) = GemmVariant::db_split_factor(m as usize, k as usize, n as usize) {
            let grid = Self::gemm_backward_grid(GemmVariant::V1, k as usize, n as usize);
            self.dispatch_prebaked(
                encoder,
                label,
                &self.gemm_backward_b_split_pipeline,
                bind_group,
                (grid.0, grid.1, splits),
            );
            self.dispatch_prebaked_1d(
                encoder,
                DB_SPLIT_REDUCE_LABEL,
                &self.gemm_reduce_pipeline,
                bind_group,
                (k * n) as usize,
            );
            return;
        }
        let variant = GemmVariant::select_backward_b(k as usize, n as usize);
        self.dispatch_prebaked(
            encoder,
            label,
            self.gemm_backward_b_pipeline_for(variant),
            bind_group,
            Self::gemm_backward_grid(variant, k as usize, n as usize),
        );
    }
}

impl KernelRegistry {
    /// Dispatch grid for a `rows x cols` transpose: one [`TRANSPOSE_TILE`]-square workgroup per
    /// tile of the source. Both kernels are compiled at that tile and guard every edge, so a
    /// shape that does not divide evenly still covers its last row and column.
    pub fn transpose_grid(rows: usize, cols: usize) -> (u32, u32, u32) {
        (
            cols.div_ceil(TRANSPOSE_TILE) as u32,
            rows.div_ceil(TRANSPOSE_TILE) as u32,
            1,
        )
    }

    /// Dispatches `dst[cols x rows] = src[rows x cols]`.
    pub fn dispatch_transpose(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        rows: u32,
        cols: u32,
    ) {
        self.dispatch_prebaked(
            encoder,
            label,
            &self.transpose_pipeline,
            bind_group,
            Self::transpose_grid(rows as usize, cols as usize),
        );
    }

    /// Dispatches `dst[cols x rows] += src[rows x cols]`.
    pub fn dispatch_transpose_add(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        rows: u32,
        cols: u32,
    ) {
        self.dispatch_prebaked(
            encoder,
            label,
            &self.transpose_add_pipeline,
            bind_group,
            Self::transpose_grid(rows as usize, cols as usize),
        );
    }
}

/// The two GEMM variants of the forward pass and the four of the backward passes.
struct GemmPipelines {
    forward: ComputePipeline,
    forward_v3: ComputePipeline,
    backward_a: ComputePipeline,
    backward_b: ComputePipeline,
    backward_a_v3: ComputePipeline,
    backward_b_v3: ComputePipeline,
    backward_b_split: ComputePipeline,
    backward_b_reduce: ComputePipeline,
    /// One set per [`TileShape`], generated by `gemm::gemm_tile_wgsl`.
    tiles: Vec<GemmTilePipelines>,
}

/// The three generated kernels of one [`TileShape`]: the same body with the operand roles
/// permuted, so all three share one bind group layout and one geometry.
struct GemmTilePipelines {
    shape: TileShape,
    forward: ComputePipeline,
    backward_a: ComputePipeline,
    backward_b: ComputePipeline,
}

/// Token lookup into the embedding table and its scatter-add gradient.
struct EmbedPipelines {
    forward: ComputePipeline,
    backward: ComputePipeline,
}

/// RMSNorm and QK-Norm in both directions, plus the column sum that folds the dgamma
/// partials of every backward pass into the gradient buffer.
struct NormPipelines {
    forward: ComputePipeline,
    backward: ComputePipeline,
    /// The same backward at the narrower per-lane counts; `backward` holds the widest.
    backward_narrow: Vec<ComputePipeline>,
    qk_forward: ComputePipeline,
    qk_backward: ComputePipeline,
    /// The same two QK-Norm kernels at the narrow head width; `qk_forward`/`qk_backward` hold
    /// the widest.
    qk_narrow: QkNormPipelines,
    column_sum: ComputePipeline,
}

/// One QK-Norm pair at one head width.
struct QkNormPipelines {
    forward: ComputePipeline,
    backward: ComputePipeline,
}

/// Causal flash attention: the forward pass and the three backward passes it needs, for one head
/// width, plus the fused dK+dV pass when that width fits its register budget.
/// `KernelRegistry` keeps two of these, one per entry of [`ATTN_HD4_VARIANTS`].
struct AttnPipelines {
    forward: ComputePipeline,
    backward_dq: ComputePipeline,
    backward_dk: ComputePipeline,
    backward_dv: ComputePipeline,
    /// `None` at the widest width: four `HD4 = 16` vec4 rows do not fit (see
    /// [`ATTN_DKV_HD4_VARIANTS`]), and that model keeps the dK/dV pair.
    backward_dkv: Option<ComputePipeline>,
    decode: ComputePipeline,
}

/// The bind group layouts the attention shaders declare, wrapped in pipeline layouts so a
/// variant compiled later can be created against the very same objects.
struct AttnLayouts {
    forward: PipelineLayout,
    backward_qk: PipelineLayout,
    backward_v: PipelineLayout,
    decode: PipelineLayout,
}

/// Fills one head width into an attention shader template. `HD4` sizes the register rows and the
/// LDS tiles, so it has to be a const-expression of the module: naga 22 rejects a pipeline
/// override in that position (see the module docs), which is why the template carries the
/// `ATTN_HD4_MARKER` token instead.
fn specialise_attn(template: &str, hd4: u32) -> String {
    template.replace(ATTN_HD4_MARKER, &format!("{hd4}u"))
}

/// `POLARIS_ATTN_DQ128` forces one dQ structure for A/B runs the way `POLARIS_GEMM` forces a
/// GEMM tile: `0` the classic 64-row workgroup, `1` the 128-row one (where the head width fits
/// it), anything else left to the measured default. Read once on the first dQ dispatch.
fn dq128_forced() -> Option<bool> {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *FORCED.get_or_init(|| match std::env::var("POLARIS_ATTN_DQ128").as_deref() {
        Ok("0") => Some(false),
        Ok("1") => Some(true),
        _ => None,
    })
}

/// Fills one row width into the cross-entropy template. `VC` sizes the register row, so it has
/// to be a const-expression of the module for the same reason `HD4` does.
fn specialise_ce(template: &str, vc: u32) -> String {
    template.replace(CE_VC_MARKER, &format!("{vc}u"))
}

/// Compiles one GEMM kernel against an explicit layout. Only the `dB` family needs one: its four
/// kernels share the six-entry bind group layout that lets a node keep a single bind group.
fn gemm_pipeline(device: &Device, label: &str, source: &str, layout: &PipelineLayout) -> ComputePipeline {
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(label),
        source: ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point: "main",
        compilation_options: PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// A pipeline layout over one bind group layout, for the variant families whose other members
/// are compiled against an explicitly shared layout instead of a reflected one.
fn pipeline_layout_for(device: &Device, label: &str, layout: &BindGroupLayout) -> PipelineLayout {
    device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    })
}

/// Fills one head width into a QK-Norm template. `HD` sizes the reduction tree and the heads
/// per workgroup, so it has to be a const-expression of the module for the same reason `HD4`
/// does.
fn specialise_qk(template: &str, hd: u32) -> String {
    template.replace(QK_HD_MARKER, &format!("{hd}u"))
}

/// Fills one per-lane accumulator count into the RMSNorm backward template. `LANES` sizes the
/// `dg` register array and bounds the row walks, so it has to be a const-expression of the
/// module for the same reason `HD4` and `HD` do.
fn specialise_norm_bwd(template: &str, lanes: u32) -> String {
    template.replace(RMSNORM_BWD_LANES_MARKER, &format!("{lanes}u"))
}

/// Compiles one RMSNorm-backward kernel for `lanes` accumulator values per lane. `layout` is the
/// pipeline layout shared by every width of that kernel; `None` reflects one from the shader,
/// which only the widest width does.
fn rmsnorm_bwd_pipeline(
    device: &Device,
    template: &str,
    lanes: u32,
    layout: Option<&PipelineLayout>,
) -> ComputePipeline {
    let label = format!("RMSNorm Backward lanes={lanes}");
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(&label),
        source: ShaderSource::Wgsl(specialise_norm_bwd(template, lanes).into()),
    });
    device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(&label),
        layout,
        module: &module,
        entry_point: "main",
        compilation_options: PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// Compiles one QK-Norm kernel for `hd` lanes per head. `layout` is the pipeline layout shared
/// by every width of that kernel; `None` reflects one from the shader, which only the widest
/// width does.
fn qk_norm_pipeline(
    device: &Device,
    label: &str,
    template: &str,
    hd: u32,
    layout: Option<&PipelineLayout>,
) -> ComputePipeline {
    let label = format!("{label} hd={hd}");
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(&label),
        source: ShaderSource::Wgsl(specialise_qk(template, hd).into()),
    });
    device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(&label),
        layout,
        module: &module,
        entry_point: "main",
        compilation_options: PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// Compiles one cross-entropy register variant against the layout the streaming kernel
/// reflected, so one bind group per model is valid for every variant.
fn ce_pipeline(device: &Device, template: &str, vc: u32, layout: &PipelineLayout) -> ComputePipeline {
    let label = format!("CrossEntropy rows={vc}");
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(&label),
        source: ShaderSource::Wgsl(specialise_ce(template, vc).into()),
    });
    device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(&label),
        layout: Some(layout),
        module: &module,
        entry_point: "main",
        compilation_options: PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// Compiles one attention kernel for `hd4` lanes. `layout` is the pipeline layout shared by every
/// width of that kernel; `None` reflects one from the shader, which only the widest width does.
fn attn_pipeline(
    device: &Device,
    label: &str,
    template: &str,
    hd4: u32,
    layout: Option<&PipelineLayout>,
) -> ComputePipeline {
    let label = format!("{label} hd4={hd4}");
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(&label),
        source: ShaderSource::Wgsl(specialise_attn(template, hd4).into()),
    });
    device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(&label),
        layout,
        module: &module,
        entry_point: "main",
        compilation_options: PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// AdamW, the three Muon passes and the Newton-Schulz linear combination between them.
struct OptimPipelines {
    adamw: ComputePipeline,
    muon_momentum: ComputePipeline,
    scale_by_inv_norm: ComputePipeline,
    axpby: ComputePipeline,
    muon_update: ComputePipeline,
}

/// Everything that walks a whole tensor once: position encoding, activation, loss, residual
/// add, the gradient sq-norm reduction and the two depth-mixing passes.
struct ElementwisePipelines {
    rope: ComputePipeline,
    rope_at: ComputePipeline,
    kv_append: ComputePipeline,
    swiglu_forward: ComputePipeline,
    swiglu_backward: ComputePipeline,
    cross_entropy: ComputePipeline,
    /// The register cross-entropy, one per [`CE_VC_VARIANTS`] entry, widest last.
    cross_entropy_rows: Vec<ComputePipeline>,
    add_tensors: ComputePipeline,
    grad_sqnorm: ComputePipeline,
    mix_axpby: ComputePipeline,
    mix_dot: ComputePipeline,
    /// The fused mix+norm, one per source count `1..=MIX_NORM_MAX_SOURCES`.
    mix_norm: Vec<ComputePipeline>,
    transpose: ComputePipeline,
    transpose_add: ComputePipeline,
    loop_scaled_add: ComputePipeline,
    loop_blend: ComputePipeline,
    loop_scale: ComputePipeline,
    loop_dot: ComputePipeline,
    loop_blend_dot: ComputePipeline,
    loop_gate_finalize: ComputePipeline,
    x0_blend: ComputePipeline,
    recipe_dot: ComputePipeline,
    recipe_scale: ComputePipeline,
    vr_blend: ComputePipeline,
    vr_dot: ComputePipeline,
    vr_backward: ComputePipeline,
    vr_first_add: ComputePipeline,
    softcap_forward: ComputePipeline,
    softcap_backward: ComputePipeline,
}

impl KernelRegistry {
    /// The layout every `dB` kernel is compiled against: `0` the shape uniform, `1` `A`, `2`
    /// `dC`, `3` `dB`, `4` the split partials, `5` the reduce uniform. The plain and split tile
    /// kernels use 0-3 and 0-4, the reduce uses 3-5; that is what lets one bind group per node
    /// serve whichever of the four runs.
    fn backward_b_bind_layout(device: &Device) -> BindGroupLayout {
        let uniform = |binding| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |binding, read_only| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("GEMM Backward B Layout"),
            entries: &[
                uniform(0),
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, false),
                uniform(5),
            ],
        })
    }

    fn gemm_pipelines(engine: &VulkanEngine) -> Result<GemmPipelines> {
        let device = &engine.device;
        let backward_b_layout = Self::backward_b_bind_layout(device);
        let db_layout = pipeline_layout_for(device, "GEMM Backward B Pipeline Layout", &backward_b_layout);
        let mut tiles = Vec::new();
        for shape in [TILE_WIDE, TILE_DEEP, TILE_SMALL] {
            tiles.push(Self::gemm_tile_pipelines(engine, shape)?);
        }
        Ok(GemmPipelines {
            forward: engine.create_compute_pipeline("GEMM Forward", GEMM_FORWARD_WGSL, "main")?,
            forward_v3: engine.create_compute_pipeline("GEMM Forward v3", GEMM_FORWARD_V3_WGSL, "main")?,
            backward_a: engine.create_compute_pipeline("GEMM Backward A", GEMM_BACKWARD_A_WGSL, "main")?,
            backward_b: engine.create_compute_pipeline("GEMM Backward B", GEMM_BACKWARD_B_WGSL, "main")?,
            backward_a_v3: engine.create_compute_pipeline("GEMM Backward A v3", GEMM_BACKWARD_A_V3_WGSL, "main")?,
            backward_b_v3: engine.create_compute_pipeline("GEMM Backward B v3", GEMM_BACKWARD_B_V3_WGSL, "main")?,
            backward_b_split: gemm_pipeline(device, "GEMM Backward B split-K", GEMM_BACKWARD_B_SPLIT_WGSL, &db_layout),
            backward_b_reduce: gemm_pipeline(device, "GEMM Backward B reduce", GEMM_BACKWARD_B_REDUCE_WGSL, &db_layout),
            tiles,
        })
    }

    /// Compiles the three directions of one generated tile geometry.
    fn gemm_tile_pipelines(engine: &VulkanEngine, shape: TileShape) -> Result<GemmTilePipelines> {
        assert!(shape.valid(), "tile geometry {shape:?} does not tile evenly");
        let tag = format!("{}x{}t{}x{}w{}", shape.block_rows, shape.block_cols, shape.thread_rows, shape.thread_cols, shape.waves);
        Ok(GemmTilePipelines {
            shape,
            forward: engine.create_compute_pipeline(
                &format!("GEMM Forward {tag}"),
                &gemm_tile_wgsl(shape, GemmDir::Forward),
                "main",
            )?,
            backward_a: engine.create_compute_pipeline(
                &format!("GEMM Backward A {tag}"),
                &gemm_tile_wgsl(shape, GemmDir::BackwardA),
                "main",
            )?,
            backward_b: engine.create_compute_pipeline(
                &format!("GEMM Backward B {tag}"),
                &gemm_tile_wgsl(shape, GemmDir::BackwardB),
                "main",
            )?,
        })
    }

    fn embed_pipelines(engine: &VulkanEngine) -> Result<EmbedPipelines> {
        Ok(EmbedPipelines {
            forward: engine.create_compute_pipeline("Embedding Forward", EMBEDDING_FORWARD_WGSL, "main")?,
            backward: engine.create_compute_pipeline("Embedding Backward", EMBEDDING_BACKWARD_WGSL, "main")?,
        })
    }

    fn norm_pipelines(engine: &VulkanEngine) -> Result<NormPipelines> {
        let device = &engine.device;
        // The widest width goes first with a reflected bind group layout; the narrow width is
        // then compiled against those exact layout objects, so one bind group per QK-Norm node
        // serves either width.
        let qk_forward = qk_norm_pipeline(device, "QK-Norm Forward", QK_NORM_FORWARD_WGSL, QK_HD_WIDEST, None);
        let qk_backward = qk_norm_pipeline(device, "QK-Norm Backward", QK_NORM_BACKWARD_WGSL, QK_HD_WIDEST, None);
        let forward_layout = pipeline_layout_for(device, "QK-Norm Forward Layout", &qk_forward.get_bind_group_layout(0));
        let backward_layout = pipeline_layout_for(device, "QK-Norm Backward Layout", &qk_backward.get_bind_group_layout(0));
        let qk_narrow = QkNormPipelines {
            forward: qk_norm_pipeline(device, "QK-Norm Forward", QK_NORM_FORWARD_WGSL, QK_HD_VARIANTS[0], Some(&forward_layout)),
            backward: qk_norm_pipeline(device, "QK-Norm Backward", QK_NORM_BACKWARD_WGSL, QK_HD_VARIANTS[0], Some(&backward_layout)),
        };
        // The RMSNorm backward is specialised the same way, on the per-lane accumulator count:
        // the widest count goes first with a reflected layout and every narrower count reuses
        // that exact layout object, so one bind group per norm node serves every width.
        let backward = rmsnorm_bwd_pipeline(device, RMSNORM_BACKWARD_WGSL, RMSNORM_BWD_LANES_WIDEST, None);
        let backward_layout = pipeline_layout_for(device, "RMSNorm Backward Layout", &backward.get_bind_group_layout(0));
        let backward_narrow = RMSNORM_BWD_LANES_VARIANTS[..RMSNORM_BWD_LANES_VARIANTS.len() - 1]
            .iter()
            .map(|&lanes| rmsnorm_bwd_pipeline(device, RMSNORM_BACKWARD_WGSL, lanes, Some(&backward_layout)))
            .collect();
        Ok(NormPipelines {
            forward: engine.create_compute_pipeline("RMSNorm Forward", RMSNORM_FORWARD_WGSL, "main")?,
            backward,
            backward_narrow,
            qk_forward,
            qk_backward,
            qk_narrow,
            column_sum: engine.create_compute_pipeline("Column Sum", COLUMN_SUM_WGSL, "main")?,
        })
    }

    /// Compiles the four attention kernels at every width in [`ATTN_HD4_VARIANTS`], plus the
    /// fused dK+dV pass at every width in [`ATTN_DKV_HD4_VARIANTS`] and the 128-row dQ
    /// workgroup at every width in [`ATTN_DQ128_HD4_VARIANTS`], and returns
    /// `(narrow, widest, fused mid, dq128)`. The widest width goes first with a reflected bind group
    /// layout; every other width — including both fused widths — then reuses those exact layout
    /// objects as explicit pipeline layouts, so a bind group baked for one width is valid for all
    /// of them.
    fn attn_pipelines(engine: &VulkanEngine) -> (AttnPipelines, AttnPipelines, ComputePipeline, ComputePipeline) {
        let device = &engine.device;
        let forward = attn_pipeline(device, "Attn Forward", CAUSAL_ATTN_FORWARD_WGSL, ATTN_HD4_WIDEST, None);
        let backward_dq = attn_pipeline(device, "Attn Backward dQ", CAUSAL_ATTN_BACKWARD_DQ_WGSL, ATTN_HD4_WIDEST, None);
        let backward_dv = attn_pipeline(device, "Attn Backward dV", CAUSAL_ATTN_BACKWARD_DV_WGSL, ATTN_HD4_WIDEST, None);
        let decode = attn_pipeline(device, "Attn Decode", CAUSAL_ATTN_DECODE_WGSL, ATTN_HD4_WIDEST, None);
        let layouts = AttnLayouts {
            forward: pipeline_layout_for(device, "Attn Forward Layout", &forward.get_bind_group_layout(0)),
            // dQ and dK declare the same six bindings, so they share one layout as well. The
            // fused dK+dV kernel declares that same set, which is what lets the trainer hand it
            // the bind group it already bakes for dK.
            backward_qk: pipeline_layout_for(device, "Attn Backward QK Layout", &backward_dq.get_bind_group_layout(0)),
            backward_v: pipeline_layout_for(device, "Attn Backward V Layout", &backward_dv.get_bind_group_layout(0)),
            decode: pipeline_layout_for(device, "Attn Decode Layout", &decode.get_bind_group_layout(0)),
        };
        let backward_dk = attn_pipeline(device, "Attn Backward dK", CAUSAL_ATTN_BACKWARD_DK_WGSL, ATTN_HD4_WIDEST, Some(&layouts.backward_qk));
        // The fused pass has no widest variant: at HD4 = 16 its four live rows would spill, so the
        // widest `AttnPipelines` carries `None` and the mid width gets its own pipeline.
        let widest = AttnPipelines { forward, backward_dq, backward_dk, backward_dv, backward_dkv: None, decode };

        let backward_dkv = attn_pipeline(
            device,
            "Attn Backward dK+dV",
            CAUSAL_ATTN_BACKWARD_DKV_WGSL,
            ATTN_DKV_HD4_VARIANTS[0],
            Some(&layouts.backward_qk),
        );
        let narrow = AttnPipelines {
            forward: attn_pipeline(device, "Attn Forward", CAUSAL_ATTN_FORWARD_WGSL, ATTN_HD4_VARIANTS[0], Some(&layouts.forward)),
            backward_dq: attn_pipeline(device, "Attn Backward dQ", CAUSAL_ATTN_BACKWARD_DQ_WGSL, ATTN_HD4_VARIANTS[0], Some(&layouts.backward_qk)),
            backward_dk: attn_pipeline(device, "Attn Backward dK", CAUSAL_ATTN_BACKWARD_DK_WGSL, ATTN_HD4_VARIANTS[0], Some(&layouts.backward_qk)),
            backward_dv: attn_pipeline(device, "Attn Backward dV", CAUSAL_ATTN_BACKWARD_DV_WGSL, ATTN_HD4_VARIANTS[0], Some(&layouts.backward_v)),
            backward_dkv: Some(backward_dkv),
            decode: attn_pipeline(device, "Attn Decode", CAUSAL_ATTN_DECODE_WGSL, ATTN_HD4_VARIANTS[0], Some(&layouts.decode)),
        };
        let dkv_mid = attn_pipeline(
            device,
            "Attn Backward dK+dV",
            CAUSAL_ATTN_BACKWARD_DKV_WGSL,
            *ATTN_DKV_HD4_VARIANTS.last().expect("the list is never empty"),
            Some(&layouts.backward_qk),
        );
        // The 128-row dQ workgroup shares the dQ bindings and layout, and is compiled at the
        // width where its two waves fit the register budget (see [`ATTN_DQ128_HD4_VARIANTS`]);
        // `attn_backward_dq128_pipeline_for` gates it by head width.
        let dq128 = attn_pipeline(
            device,
            "Attn Backward dQ 128-row",
            CAUSAL_ATTN_BACKWARD_DQ128_WGSL,
            ATTN_DQ128_HD4_VARIANTS[0],
            Some(&layouts.backward_qk),
        );

        (narrow, widest, dkv_mid, dq128)
    }

    fn optim_pipelines(engine: &VulkanEngine) -> Result<OptimPipelines> {
        Ok(OptimPipelines {
            adamw: engine.create_compute_pipeline("AdamW", ADAMW_WGSL, "main")?,
            muon_momentum: engine.create_compute_pipeline("Muon Momentum", MUON_MOMENTUM_WGSL, "main")?,
            scale_by_inv_norm: engine.create_compute_pipeline("Scale By Inv Norm", SCALE_BY_INV_NORM_WGSL, "main")?,
            axpby: engine.create_compute_pipeline("AXPBY", AXPBY_WGSL, "main")?,
            muon_update: engine.create_compute_pipeline("Muon Update", MUON_UPDATE_WGSL, "main")?,
        })
    }

    fn elementwise_pipelines(engine: &VulkanEngine) -> Result<ElementwisePipelines> {
        let cross_entropy = engine.create_compute_pipeline("CrossEntropy", CROSS_ENTROPY_WGSL, "main")?;
        // The streaming kernel goes first and reflects the layout; every register variant is
        // compiled against that same layout object, so the model's one cross-entropy bind group
        // binds to whichever of them `cross_entropy_pipeline_for` picks.
        let ce_layout = pipeline_layout_for(
            &engine.device,
            "CrossEntropy Layout",
            &cross_entropy.get_bind_group_layout(0),
        );
        let cross_entropy_rows = CE_VC_VARIANTS
            .iter()
            .map(|&vc| ce_pipeline(&engine.device, CROSS_ENTROPY_REGISTER_WGSL, vc, &ce_layout))
            .collect();
        // The fused mix+norm is generated per source count, like the register cross-entropy is
        // per row width; each count has its own bind group layout. The compiled list is bounded
        // by the device's per-stage storage limit: one binding per source on top of the five
        // fixed ones.
        let nsrc_max = MIX_NORM_MAX_SOURCES.min(
            (engine.device.limits().max_storage_buffers_per_shader_stage as usize)
                .saturating_sub(MIX_NORM_FIXED_STORAGE),
        );
        Ok(ElementwisePipelines {
            rope: engine.create_compute_pipeline("RoPE", ROPE_WGSL, "main")?,
            rope_at: engine.create_compute_pipeline("RoPE At Position", ROPE_AT_WGSL, "main")?,
            kv_append: engine.create_compute_pipeline("KV Cache Append", KV_APPEND_WGSL, "main")?,
            swiglu_forward: engine.create_compute_pipeline("SwiGLU Forward", SWIGLU_FORWARD_WGSL, "main")?,
            swiglu_backward: engine.create_compute_pipeline("SwiGLU Backward", SWIGLU_BACKWARD_WGSL, "main")?,
            cross_entropy,
            cross_entropy_rows,
            add_tensors: engine.create_compute_pipeline("Add Tensors", ADD_TENSORS_WGSL, "main")?,
            grad_sqnorm: engine.create_compute_pipeline("Grad SqNorm", GRAD_SQNORM_WGSL, "main")?,
            mix_axpby: engine.create_compute_pipeline("Mix AXPBY", MIX_AXPBY_WGSL, "main")?,
            mix_dot: engine.create_compute_pipeline("Mix Dot", MIX_DOT_WGSL, "main")?,
            mix_norm: (1..=nsrc_max)
                .map(|nsrc| {
                    engine.create_compute_pipeline(&format!("Mix Norm s={nsrc}"), &mix_norm_wgsl(nsrc), "main")
                })
                .collect::<Result<Vec<_>>>()?,
            transpose: engine.create_compute_pipeline("Transpose", TRANSPOSE_WGSL, "main")?,
            transpose_add: engine.create_compute_pipeline("Transpose Add", TRANSPOSE_ADD_WGSL, "main")?,
            loop_scaled_add: engine.create_compute_pipeline("Loop Scaled Add", LOOP_SCALED_ADD_WGSL, "main")?,
            loop_blend: engine.create_compute_pipeline("Loop Blend", LOOP_BLEND_WGSL, "main")?,
            loop_scale: engine.create_compute_pipeline("Loop Scale", LOOP_SCALE_WGSL, "main")?,
            loop_dot: engine.create_compute_pipeline("Loop Dot", LOOP_DOT_WGSL, "main")?,
            loop_blend_dot: engine.create_compute_pipeline("Loop Blend Dot", LOOP_BLEND_DOT_WGSL, "main")?,
            loop_gate_finalize: engine.create_compute_pipeline("Loop Gate Finalize", LOOP_GATE_FINALIZE_WGSL, "main")?,
            x0_blend: engine.create_compute_pipeline("X0 Shortcut Blend", X0_BLEND_WGSL, "main")?,
            recipe_dot: engine.create_compute_pipeline("Recipe Scalar Dot", RECIPE_DOT_WGSL, "main")?,
            recipe_scale: engine.create_compute_pipeline("Recipe Scalar Scale", RECIPE_SCALE_WGSL, "main")?,
            vr_blend: engine.create_compute_pipeline("Value Residual Blend", VR_BLEND_WGSL, "main")?,
            vr_dot: engine.create_compute_pipeline("Value Residual Dot", VR_DOT_WGSL, "main")?,
            vr_backward: engine.create_compute_pipeline("Value Residual Backward", VR_BACKWARD_WGSL, "main")?,
            vr_first_add: engine.create_compute_pipeline("Value Residual First Add", VR_FIRST_ADD_WGSL, "main")?,
            softcap_forward: engine.create_compute_pipeline("Logit Softcap Forward", SOFTCAP_FORWARD_WGSL, "main")?,
            softcap_backward: engine.create_compute_pipeline("Logit Softcap Backward", SOFTCAP_BACKWARD_WGSL, "main")?,
        })
    }
}

impl KernelRegistry {
    /// Compiles every shader once, one named group at a time. The groups are independent, so a
    /// shader that fails to compile is named by the pipeline label handed to
    /// `create_compute_pipeline`.
    pub fn new(engine: &VulkanEngine) -> Result<Self> {
        let gemm = Self::gemm_pipelines(engine)?;
        let embed = Self::embed_pipelines(engine)?;
        let norm = Self::norm_pipelines(engine)?;
        let (attn_narrow, attn, attn_dkv_mid, attn_dq128) = Self::attn_pipelines(engine);
        let optim = Self::optim_pipelines(engine)?;
        let elementwise = Self::elementwise_pipelines(engine)?;

        Ok(Self {
            gemm_forward_pipeline: gemm.forward,
            gemm_forward_v3_pipeline: gemm.forward_v3,
            gemm_backward_a_pipeline: gemm.backward_a,
            gemm_backward_b_pipeline: gemm.backward_b,
            gemm_backward_a_v3_pipeline: gemm.backward_a_v3,
            gemm_backward_b_v3_pipeline: gemm.backward_b_v3,
            gemm_tiles: gemm.tiles,
            gemm_backward_b_split_pipeline: gemm.backward_b_split,
            gemm_reduce_pipeline: gemm.backward_b_reduce,
            embedding_forward_pipeline: embed.forward,
            embedding_backward_pipeline: embed.backward,
            rmsnorm_forward_pipeline: norm.forward,
            rmsnorm_backward_pipeline: norm.backward,
            rmsnorm_backward_narrow: norm.backward_narrow,
            rope_pipeline: elementwise.rope,
            swiglu_forward_pipeline: elementwise.swiglu_forward,
            swiglu_backward_pipeline: elementwise.swiglu_backward,
            cross_entropy_forward_backward_pipeline: elementwise.cross_entropy,
            cross_entropy_register: elementwise.cross_entropy_rows,
            adamw_pipeline: optim.adamw,
            add_tensors_pipeline: elementwise.add_tensors,
            transpose_pipeline: elementwise.transpose,
            transpose_add_pipeline: elementwise.transpose_add,
            attn_forward_pipeline: attn.forward,
            attn_backward_dq_pipeline: attn.backward_dq,
            attn_backward_dk_pipeline: attn.backward_dk,
            attn_backward_dv_pipeline: attn.backward_dv,
            attn_decode_pipeline: attn.decode,
            attn_narrow,
            attn_dkv_mid,
            attn_backward_dq128: attn_dq128,
            qk_norm_forward_pipeline: norm.qk_forward,
            qk_norm_backward_pipeline: norm.qk_backward,
            qk_norm_narrow: norm.qk_narrow,
            grad_sqnorm_pipeline: elementwise.grad_sqnorm,
            column_sum_pipeline: norm.column_sum,
            muon_momentum_pipeline: optim.muon_momentum,
            scale_by_inv_norm_pipeline: optim.scale_by_inv_norm,
            axpby_pipeline: optim.axpby,
            mix_axpby_pipeline: elementwise.mix_axpby,
            mix_dot_pipeline: elementwise.mix_dot,
            mix_norm: elementwise.mix_norm,
            mix_norm_fused: Self::mix_norm_fused_from_env(),
            loop_scaled_add_pipeline: elementwise.loop_scaled_add,
            loop_blend_pipeline: elementwise.loop_blend,
            loop_scale_pipeline: elementwise.loop_scale,
            loop_dot_pipeline: elementwise.loop_dot,
            loop_blend_dot_pipeline: elementwise.loop_blend_dot,
            loop_gate_finalize_pipeline: elementwise.loop_gate_finalize,
            x0_blend_pipeline: elementwise.x0_blend,
            recipe_dot_pipeline: elementwise.recipe_dot,
            recipe_scale_pipeline: elementwise.recipe_scale,
            vr_blend_pipeline: elementwise.vr_blend,
            vr_dot_pipeline: elementwise.vr_dot,
            vr_backward_pipeline: elementwise.vr_backward,
            vr_first_add_pipeline: elementwise.vr_first_add,
            softcap_forward_pipeline: elementwise.softcap_forward,
            softcap_backward_pipeline: elementwise.softcap_backward,
            muon_update_pipeline: optim.muon_update,
            rope_at_pipeline: elementwise.rope_at,
            kv_append_pipeline: elementwise.kv_append,
            profiler: RefCell::new(None),
        })
    }

    /// Starts recording per-pass GPU times. Returns false when the device has no timestamp queries.
    pub fn enable_profiler(&self, engine: &VulkanEngine) -> bool {
        if !engine.device.features().contains(Features::TIMESTAMP_QUERY) {
            return false;
        }
        let count = PROFILER_MAX_PASSES * 2;
        let bytes = count as u64 * 8;
        *self.profiler.borrow_mut() = Some(GpuProfiler {
            query_set: engine.device.create_query_set(&QuerySetDescriptor {
                label: Some("Profiler Timestamps"),
                ty: QueryType::Timestamp,
                count,
            }),
            resolve: engine.device.create_buffer(&BufferDescriptor {
                label: Some("Profiler Resolve"),
                size: bytes,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: engine.device.create_buffer(&BufferDescriptor {
                label: Some("Profiler Readback"),
                size: bytes,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            labels: Vec::new(),
            capacity: PROFILER_MAX_PASSES,
        });
        true
    }

    /// Records the timestamp resolve into `encoder`; submit it, then call `read_profiler`.
    pub fn resolve_profiler(&self, encoder: &mut CommandEncoder) {
        if let Some(p) = self.profiler.borrow().as_ref() {
            let n = p.labels.len() as u32 * 2;
            if n > 0 {
                encoder.resolve_query_set(&p.query_set, 0..n, &p.resolve, 0);
                encoder.copy_buffer_to_buffer(&p.resolve, 0, &p.readback, 0, n as u64 * 8);
            }
        }
    }

    /// Disables the profiler and returns (label, total ms, pass count), slowest first.
    pub fn read_profiler(&self, engine: &VulkanEngine) -> Vec<(String, f64, usize)> {
        let Some(p) = self.profiler.borrow_mut().take() else {
            return Vec::new();
        };
        let n = p.labels.len() * 2;
        if n == 0 {
            return Vec::new();
        }
        let slice = p.readback.slice(0..n as u64 * 8);
        slice.map_async(MapMode::Read, |_| {});
        engine.device.poll(Maintain::Wait);
        let ticks: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        let ns_per_tick = engine.queue.get_timestamp_period() as f64;

        let mut totals: Vec<(String, f64, usize)> = Vec::new();
        for (i, label) in p.labels.iter().enumerate() {
            let ms = ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * ns_per_tick / 1e6;
            match totals.iter_mut().find(|(l, _, _)| l == label) {
                Some(entry) => {
                    entry.1 += ms;
                    entry.2 += 1;
                }
                None => totals.push((label.clone(), ms, 1)),
            }
        }
        totals.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        totals
    }

    /// Begins a compute pass, timestamped when the profiler is on
    pub fn begin_pass<'e>(&self, encoder: &'e mut CommandEncoder, label: &str) -> ComputePass<'e> {
        let mut prof = self.profiler.borrow_mut();
        let timestamp_writes = match prof.as_mut() {
            Some(p) if (p.labels.len() as u32) < p.capacity => {
                let i = p.labels.len() as u32;
                p.labels.push(label.to_string());
                Some(ComputePassTimestampWrites {
                    query_set: &p.query_set,
                    beginning_of_pass_write_index: Some(2 * i),
                    end_of_pass_write_index: Some(2 * i + 1),
                })
            }
            _ => None,
        };
        encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes,
        })
    }

    /// Fast pre-baked compute pass dispatch with ZERO CPU memory allocation
    #[inline(always)]
    pub fn dispatch_prebaked(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        pipeline: &ComputePipeline,
        bind_group: &BindGroup,
        workgroups: (u32, u32, u32),
    ) {
        let mut pass = self.begin_pass(encoder, label);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
    }

    /// Fast pre-baked 1D virtual grid compute pass dispatch
    #[inline(always)]
    pub fn dispatch_prebaked_1d(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        pipeline: &ComputePipeline,
        bind_group: &BindGroup,
        total_elements: usize,
    ) {
        let mut pass = self.begin_pass(encoder, label);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        dispatch_1d_safe(&mut pass, total_elements);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::RMSNORM_BWD_ROWS;
    use crate::vulkan::VulkanEngine;
    use rand::Rng;
    use wgpu::util::DeviceExt;

    /// The depth-mix AXPBY uniform, byte for byte what `nn::uniforms::MixUniforms` lays out.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct MixU {
        count_vec4: u32,
        idx: u32,
        _pad0: u32,
        _pad1: u32,
    }

    /// The RMSNorm-forward uniform, byte for byte what `nn::uniforms::RmsNormUniforms` lays out.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct NormFwdU {
        rows: u32,
        dim: u32,
        eps: f32,
        _pad: u32,
    }

    /// The fused mix+norm uniform, byte for byte what `nn::uniforms::MixNormUniforms` lays out.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct MixNormU {
        rows: u32,
        dim: u32,
        eps: f32,
        alpha_base: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct TestUniforms {
        m: u32,
        k: u32,
        n: u32,
        _pad: u32,
    }

    /// Every kernel the three products are held to the CPU reference on: the two hand-written
    /// tiles and the three generated ones.
    const ALL_VARIANTS: [GemmVariant; 5] = [
        GemmVariant::V1,
        GemmVariant::V3,
        GemmVariant::V5,
        GemmVariant::V6,
        GemmVariant::V7,
    ];

    /// A template that lost its marker would still compile, at `HD4 = 16` for every width, and the
    /// step would silently go back to the padded loops this specialisation exists to remove.
    #[test]
    fn every_attention_template_carries_the_head_width() {
        for (name, template) in [
            ("forward", CAUSAL_ATTN_FORWARD_WGSL),
            ("dQ", CAUSAL_ATTN_BACKWARD_DQ_WGSL),
            // The 128-row workgroup variant of dQ: same marker, same specialisation, a head
            // width that lost the token would silently run the padded 16-lane loops again.
            ("dQ 128-row", CAUSAL_ATTN_BACKWARD_DQ128_WGSL),
            ("dK", CAUSAL_ATTN_BACKWARD_DK_WGSL),
            ("dV", CAUSAL_ATTN_BACKWARD_DV_WGSL),
            // The fused pass sizes four register rows and two LDS tiles by HD4, so it has to be
            // specialised exactly like the pair it replaces.
            ("dK+dV", CAUSAL_ATTN_BACKWARD_DKV_WGSL),
        ] {
            let narrow = specialise_attn(template, ATTN_HD4_VARIANTS[0]);
            assert!(!narrow.contains(ATTN_HD4_MARKER), "{name}: marker left in the specialised source");
            assert!(narrow.contains("const HD4: u32 = 8u;"), "{name}: the width did not reach the constant");
            // The width has to size the LDS tile and the per-thread rows, and bound every loop.
            assert!(narrow.contains("array<array<vec4<f32>, HD4>, TILE>"), "{name}: the LDS tile is not sized by HD4");
            assert!(narrow.contains("array<vec4<f32>, HD4>;"), "{name}: no register row is sized by HD4");
            assert!(narrow.contains("i < HD4"), "{name}: no inner loop is bounded by HD4");
            assert!(!narrow.contains("i < 16u"), "{name}: an inner loop still runs the widest width");
            assert!(specialise_attn(template, ATTN_HD4_WIDEST).contains("const HD4: u32 = 16u;"), "{name}: the widest width did not substitute");
        }

        // The decode kernel keeps its query and accumulator rows in HD4-sized register arrays too,
        // but has no LDS tile: one lane owns a whole head and streams the cache from VRAM.
        let decode = specialise_attn(CAUSAL_ATTN_DECODE_WGSL, ATTN_HD4_VARIANTS[0]);
        assert!(!decode.contains(ATTN_HD4_MARKER), "decode: marker left in the specialised source");
        assert!(decode.contains("const HD4: u32 = 8u;"), "decode: the width did not reach the constant");
        assert!(decode.contains("array<vec4<f32>, HD4>;"), "decode: no register row is sized by HD4");
        assert!(decode.contains("i < HD4"), "decode: no inner loop is bounded by HD4");
    }

    /// The grid helper and the two transpose shaders share one tile width. A shader tiled at some
    /// other width than `transpose_grid` assumes would leave part of every transpose unwritten,
    /// and weight tying would drift a little further from `lm_head = transpose(embed)` each step.
    #[test]
    fn transpose_grid_matches_the_shader_tile() {
        for (name, source) in [("transpose", TRANSPOSE_WGSL), ("transpose_add", TRANSPOSE_ADD_WGSL)] {
            assert!(
                source.contains(&format!("const TILE: u32 = {TRANSPOSE_TILE}u;")),
                "{name}: the shader tile does not match TRANSPOSE_TILE = {TRANSPOSE_TILE}"
            );
            assert!(
                source.contains(&format!("@workgroup_size({TRANSPOSE_TILE}, {TRANSPOSE_TILE}, 1)")),
                "{name}: one workgroup is not one tile"
            );
            assert!(
                source.contains(&format!("const TILE_STRIDE: u32 = {}u;", TRANSPOSE_TILE + 1)),
                "{name}: the LDS row stride is not one wider than the tile"
            );
        }
    }

    /// The cross-entropy template sizes its register row from `VC`: a marker left in place would
    /// compile one row width for every variant and read the row three times anyway, i.e. the
    /// streaming kernel under a faster name.
    #[test]
    fn every_cross_entropy_template_carries_the_row_width() {
        for &vc in CE_VC_VARIANTS.iter() {
            let source = specialise_ce(CROSS_ENTROPY_REGISTER_WGSL, vc);
            assert!(!source.contains(CE_VC_MARKER), "vc={vc}: marker left in the specialised source");
            assert!(source.contains(&format!("const VC: u32 = {vc}u;")), "vc={vc}: the width did not reach the constant");
            assert!(source.contains("array<f32, VC>;"), "vc={vc}: no register row is sized by VC");
            assert!(source.contains("j < VC"), "vc={vc}: no walk over the row is bounded by VC");
            // Each of the three values the row is walked for has to come from the registers.
            assert_eq!(source.matches("vals[j]").count(), 3, "vc={vc}: not every pass reads the register row");
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct CeUniforms {
        batch_seq: u32,
        vocab_size: u32,
        _pad0: u32,
        _pad1: u32,
    }

    /// One cross-entropy dispatch: `(d_logits, loss)`.
    fn run_cross_entropy(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        pipeline: &wgpu::ComputePipeline,
        rows: usize,
        vocab: usize,
        logits: &[f32],
        targets: &[u32],
    ) -> (Vec<f32>, f32) {
        let logits_buf = engine.create_buffer_init("ce_logits", logits);
        let targets_buf = engine.create_u32_buffer_init("ce_targets", targets);
        let d_logits = engine.create_buffer("ce_d_logits", rows * vocab);
        let loss = engine.create_buffer("ce_loss", 1);
        let u = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("ce_uniforms"),
            contents: bytemuck::bytes_of(&CeUniforms { batch_seq: rows as u32, vocab_size: vocab as u32, _pad0: 0, _pad1: 0 }),
            usage: BufferUsages::UNIFORM,
        });
        let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("ce_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: logits_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: targets_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: d_logits.buffer.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: loss.buffer.as_entire_binding() },
            ],
        });

        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        encoder.clear_buffer(&loss.buffer, 0, None);
        kernels.dispatch_prebaked(&mut encoder, "test_ce", pipeline, &bind_group, (rows as u32, 1, 1));
        engine.queue.submit(std::iter::once(encoder.finish()));
        let d = pollster::block_on(engine.read_buffer(&d_logits)).expect("read back d_logits");
        let l = pollster::block_on(engine.read_buffer(&loss)).expect("read back loss");
        (d, l[0])
    }

    /// The register cross-entropy exists to remove two reads of the logits row, not to change a
    /// sum: same per-lane index order, same LDS tree, so both kernels have to agree bit for bit.
    #[test]
    fn cross_entropy_register_kernel_is_bit_identical() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        // A multiple of 4 but not of 64, so the last lane of a variant's row is partly empty.
        let (rows, vocab) = (5usize, 644usize);
        let logits: Vec<f32> = (0..rows * vocab).map(|_| rng.gen_range(-9.0f32..9.0)).collect();
        let targets: Vec<u32> = (0..rows).map(|_| rng.gen_range(0..vocab as u32)).collect();
        let streamed = &kernels.cross_entropy_forward_backward_pipeline;

        let (want, _) = run_cross_entropy(&engine, &kernels, streamed, rows, vocab, &logits, &targets);
        for (i, &vc) in CE_VC_VARIANTS.iter().enumerate() {
            assert!(vc as usize * 64 >= vocab, "vc={vc} cannot hold a {vocab} row");
            let (got, _) = run_cross_entropy(&engine, &kernels, &kernels.cross_entropy_register[i], rows, vocab, &logits, &targets);
            for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "vc={vc}: d_logits[{idx}] (row {}, col {}) is {g} against {w}",
                    idx / vocab,
                    idx % vocab
                );
            }
        }

        // The loss leaves through one atomic add per row, and the order of those adds is the
        // GPU's, so it is compared on a single row, where the atomic has exactly one term.
        let (one_row_logits, one_row_target) = (&logits[..vocab], &targets[..1]);
        let (_, want_loss) = run_cross_entropy(&engine, &kernels, streamed, 1, vocab, one_row_logits, one_row_target);
        for (i, &vc) in CE_VC_VARIANTS.iter().enumerate() {
            let (_, got_loss) = run_cross_entropy(&engine, &kernels, &kernels.cross_entropy_register[i], 1, vocab, one_row_logits, one_row_target);
            assert_eq!(got_loss.to_bits(), want_loss.to_bits(), "vc={vc}: loss is {got_loss} against {want_loss}");
        }
    }

    /// A QK-Norm template that lost its marker would compile every width at 64 lanes, i.e. the
    /// padded tree and the half-idle wave this specialisation removes.
    #[test]
    fn every_qk_norm_template_carries_the_head_width() {
        for (name, template) in [
            ("forward", QK_NORM_FORWARD_WGSL),
            ("backward", QK_NORM_BACKWARD_WGSL),
        ] {
            let narrow = specialise_qk(template, QK_HD_VARIANTS[0]);
            assert!(!narrow.contains(QK_HD_MARKER), "{name}: marker left in the specialised source");
            assert!(narrow.contains("const HD: u32 = 32u;"), "{name}: the width did not reach the constant");
            assert!(narrow.contains("const HEADS_PER_GROUP: u32 = 64u / HD;"), "{name}: the heads per workgroup is not derived from the width");
            assert!(narrow.contains("stride = HD / 2u"), "{name}: the tree does not start at the head width");
            assert!(!narrow.contains("stride = 32u"), "{name}: the tree still starts at the widest width");
            let widest = specialise_qk(template, QK_HD_WIDEST);
            assert!(widest.contains("const HD: u32 = 64u;"), "{name}: the widest width did not substitute");
        }

        // The grid follows the grouping: two heads per workgroup at the narrow width, one at the
        // widest, and an odd head count still rounds up.
        assert_eq!(KernelRegistry::qk_norm_grid(7, 4, 32), (7, 2, 1));
        assert_eq!(KernelRegistry::qk_norm_grid(7, 5, 32), (7, 3, 1));
        assert_eq!(KernelRegistry::qk_norm_grid(7, 4, 64), (7, 4, 1));
        assert_eq!(KernelRegistry::qk_norm_grid(7, 4, 20), (7, 2, 1));
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct QkUniforms {
        batch_seq: u32,
        num_heads: u32,
        head_dim: u32,
        eps: f32,
    }

    /// QK-Norm forward then backward at one head width: `(normalised qkv, rsqrt, dqkv)`.
    fn run_qk_norm(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        forward: &wgpu::ComputePipeline,
        backward: &wgpu::ComputePipeline,
        grid: (u32, u32, u32),
        head_dim: usize,
        tokens: usize,
        heads: usize,
        qkv: &[f32],
        rsqrt: &[f32],
        dqkv: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let qkv_buf = engine.create_buffer_init("qk_qkv", qkv);
        let rsqrt_buf = engine.create_buffer_init("qk_rsqrt", rsqrt);
        let dqkv_buf = engine.create_buffer_init("qk_dqkv", dqkv);
        let u = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("qk_uniforms"),
            contents: bytemuck::bytes_of(&QkUniforms {
                batch_seq: tokens as u32,
                num_heads: heads as u32,
                head_dim: head_dim as u32,
                eps: 1e-5,
            }),
            usage: BufferUsages::UNIFORM,
        });
        let fwd_bg = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("qk_fwd_bg"),
            layout: &forward.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: qkv_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: rsqrt_buf.buffer.as_entire_binding() },
            ],
        });
        let bwd_bg = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("qk_bwd_bg"),
            layout: &backward.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: qkv_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: rsqrt_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: dqkv_buf.buffer.as_entire_binding() },
            ],
        });

        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        kernels.dispatch_prebaked(&mut encoder, "test_qk_fwd", forward, &fwd_bg, grid);
        kernels.dispatch_prebaked(&mut encoder, "test_qk_bwd", backward, &bwd_bg, grid);
        engine.queue.submit(std::iter::once(encoder.finish()));
        (
            pollster::block_on(engine.read_buffer(&qkv_buf)).expect("read back qkv"),
            pollster::block_on(engine.read_buffer(&rsqrt_buf)).expect("read back rsqrt"),
            pollster::block_on(engine.read_buffer(&dqkv_buf)).expect("read back dqkv"),
        )
    }

    /// The narrow QK-Norm kernel normalises two heads per workgroup with a shorter tree; every
    /// head has to come out of it exactly as the one-head-per-workgroup kernel left it.
    #[test]
    fn qk_norm_variants_are_bit_identical() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        // 32 is the reference width; 20 and 16 exercise a head that does not fill the lanes a
        // narrow group has, which is what a model between two variants runs.
        for (tokens, heads, head_dim) in [(3usize, 6usize, 32usize), (2, 5, 32), (4, 3, 20), (2, 2, 16)] {
            let n = tokens * 3 * heads * head_dim;
            let qkv: Vec<f32> = (0..n).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
            let dqkv: Vec<f32> = (0..n).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
            let rsqrt = vec![0.0f32; tokens * heads * 2];
            let label = format!("head_dim={head_dim} heads={heads} tokens={tokens}");

            let (qkv_w, rsqrt_w, dqkv_w) = run_qk_norm(
                &engine, &kernels,
                &kernels.qk_norm_forward_pipeline, &kernels.qk_norm_backward_pipeline,
                (tokens as u32, heads as u32, 1),
                head_dim, tokens, heads, &qkv, &rsqrt, &dqkv,
            );
            let (qkv_n, rsqrt_n, dqkv_n) = run_qk_norm(
                &engine, &kernels,
                kernels.qk_norm_forward_pipeline_for(head_dim),
                kernels.qk_norm_backward_pipeline_for(head_dim),
                KernelRegistry::qk_norm_grid(tokens as u32, heads as u32, head_dim),
                head_dim, tokens, heads, &qkv, &rsqrt, &dqkv,
            );

            for (idx, (a, b)) in qkv_w.iter().zip(&qkv_n).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{label}: normalised QKV[{idx}] is {a} against {b}");
            }
            for (idx, (a, b)) in rsqrt_w.iter().zip(&rsqrt_n).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{label}: rsqrt_qk[{idx}] is {a} against {b}");
            }
            for (idx, (a, b)) in dqkv_w.iter().zip(&dqkv_n).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{label}: dqkv[{idx}] is {a} against {b}");
            }
        }
    }

    /// `head_dim = 64` is the one width with a single variant, so its tree and its head indexing
    /// have no second width to be compared against: check the forward against an f64 reference.
    #[test]
    fn qk_norm_forward_matches_cpu_at_the_widest_width() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        let (tokens, heads, head_dim) = (2usize, 3usize, 64usize);
        let hidden = heads * head_dim;
        let n = tokens * 3 * hidden;
        let qkv: Vec<f32> = (0..n).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let dqkv = vec![0.0f32; n];
        let rsqrt = vec![0.0f32; tokens * heads * 2];

        let (got, got_rsqrt, _) = run_qk_norm(
            &engine, &kernels,
            &kernels.qk_norm_forward_pipeline, &kernels.qk_norm_backward_pipeline,
            (tokens as u32, heads as u32, 1),
            head_dim, tokens, heads, &qkv, &rsqrt, &dqkv,
        );

        let mut worst = 0.0f64;
        for token in 0..tokens {
            for head in 0..heads {
                // 0 is the Q block, 1 the K block: both are normalised the same way.
                for half in 0..2usize {
                    let base = token * 3 * hidden + half * hidden + head * head_dim;
                    let sum_sq: f64 = (0..head_dim).map(|i| (qkv[base + i] as f64).powi(2)).sum();
                    let r = 1.0 / (sum_sq / head_dim as f64 + 1e-5).sqrt();
                    for i in 0..head_dim {
                        worst = worst.max((got[base + i] as f64 - qkv[base + i] as f64 * r).abs());
                    }
                    worst = worst.max((got_rsqrt[(token * heads + head) * 2 + half] as f64 - r).abs());
                }
            }
        }
        assert!(worst < 1e-5, "head_dim=64: forward differs from the f64 reference by {worst:.3e}");
    }

    /// An RMSNorm-backward template that lost its marker would compile every width at 16
    /// accumulators per lane, i.e. the dead iterations and dead registers this specialisation
    /// removes; one that failed to substitute would not compile at all (a `const LANES` left as
    /// a token).
    #[test]
    fn every_rmsnorm_backward_template_carries_the_lane_count() {
        for &lanes in RMSNORM_BWD_LANES_VARIANTS.iter() {
            let source = specialise_norm_bwd(RMSNORM_BACKWARD_WGSL, lanes);
            assert!(!source.contains(RMSNORM_BWD_LANES_MARKER), "lanes={lanes}: marker left in the specialised source");
            assert!(source.contains(&format!("const LANES: u32 = {lanes}u;")), "lanes={lanes}: the count did not reach the constant");
            assert!(source.contains("array<f32, LANES>;"), "lanes={lanes}: the dg array is not sized by LANES");
            assert_eq!(
                source.matches("k < LANES").count(),
                4,
                "lanes={lanes}: not every walk over the row is bounded by LANES"
            );
            assert!(!source.contains("k < 16u"), "lanes={lanes}: a loop still runs the widest count");
        }

        // The selection: the narrowest count that holds ceil(dim / 64), the widest as the
        // fallback. 64 needs one lane but the narrowest compiled count is 3; 260 needs 5; 1024
        // is exactly the widest and the only width that runs it.
        assert_eq!(KernelRegistry::rmsnorm_bwd_variant(64), 0);
        assert_eq!(KernelRegistry::rmsnorm_bwd_variant(192), 0);
        assert_eq!(KernelRegistry::rmsnorm_bwd_variant(260), 1);
        assert_eq!(KernelRegistry::rmsnorm_bwd_variant(512), 1);
        assert_eq!(KernelRegistry::rmsnorm_bwd_variant(1024), 2);
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct NormBwdUniforms {
        rows: u32,
        dim: u32,
        eps: f32,
        rows_per_group: u32,
    }

    /// One RMSNorm-backward dispatch at `rows x dim`: `(dx, dgamma_partial)`.
    fn run_rmsnorm_backward(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        pipeline: &wgpu::ComputePipeline,
        rows: usize,
        dim: usize,
        dy: &[f32],
        x: &[f32],
        gamma: &[f32],
        rsqrt: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let dy_buf = engine.create_buffer_init("nb_dy", dy);
        let x_buf = engine.create_buffer_init("nb_x", x);
        let gamma_buf = engine.create_buffer_init("nb_gamma", gamma);
        let rsqrt_buf = engine.create_buffer_init("nb_rsqrt", rsqrt);
        let dx_buf = engine.create_buffer("nb_dx", rows * dim);
        let groups = rows.div_ceil(RMSNORM_BWD_ROWS);
        let dgamma_buf = engine.create_buffer("nb_dgamma", groups * dim);
        // Poisoned: a pass that skips a row, writes a wrong binding or stops at the old 16-wide
        // loop cannot pass by landing on a zeroed allocation.
        engine.write_buffer(&dx_buf, &vec![f32::NAN; rows * dim]);
        engine.write_buffer(&dgamma_buf, &vec![f32::NAN; groups * dim]);
        let u = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("nb_uniforms"),
            contents: bytemuck::bytes_of(&NormBwdUniforms {
                rows: rows as u32,
                dim: dim as u32,
                eps: 1e-5,
                rows_per_group: RMSNORM_BWD_ROWS as u32,
            }),
            usage: BufferUsages::UNIFORM,
        });
        let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("nb_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: dy_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: x_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: gamma_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: rsqrt_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 5, resource: dx_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 6, resource: dgamma_buf.buffer.as_entire_binding() },
            ],
        });

        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        kernels.dispatch_prebaked(
            &mut encoder,
            "test_norm_bwd",
            pipeline,
            &bind_group,
            (groups as u32, 1, 1),
        );
        engine.queue.submit(std::iter::once(encoder.finish()));
        (
            pollster::block_on(engine.read_buffer(&dx_buf)).expect("read back dx"),
            pollster::block_on(engine.read_buffer(&dgamma_buf)).expect("read back dgamma partials"),
        )
    }

    /// The narrow RMSNorm backward runs the same live iterations in the same order as the widest
    /// one and drops only iterations the `i < dim` guard made no-ops, so both must leave `dx`
    /// and the dgamma partials bit for bit equal. The widths cover every variant (192 -> 3,
    /// 260 and 512 -> 8, 1024 -> the widest itself) and the row counts cover a partial group, a
    /// group boundary and a single row.
    #[test]
    fn rmsnorm_backward_variants_are_bit_identical() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        for (rows, dim) in [(70usize, 192usize), (70, 260), (33, 512), (1, 1024)] {
            let n = rows * dim;
            let dy: Vec<f32> = (0..n).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
            let x: Vec<f32> = (0..n).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
            let gamma: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
            let rsqrt: Vec<f32> = (0..rows).map(|_| rng.gen_range(0.5f32..2.0)).collect();
            let label = format!("dim={dim} rows={rows}");

            let (dx_w, dg_w) = run_rmsnorm_backward(
                &engine, &kernels,
                &kernels.rmsnorm_backward_pipeline,
                rows, dim, &dy, &x, &gamma, &rsqrt,
            );
            let (dx_n, dg_n) = run_rmsnorm_backward(
                &engine, &kernels,
                kernels.rmsnorm_backward_pipeline_for(dim),
                rows, dim, &dy, &x, &gamma, &rsqrt,
            );

            for (idx, (a, b)) in dx_w.iter().zip(&dx_n).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{label}: dx[{idx}] (row {}, col {}) is {a} against {b}",
                    idx / dim,
                    idx % dim
                );
            }
            for (idx, (a, b)) in dg_w.iter().zip(&dg_n).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{label}: dgamma_partial[{idx}] is {a} against {b}");
            }
        }
    }

    /// The fused mix+norm kernel has no template marker to check for: it is generated per source
    /// count. Each generated module must carry exactly `nsrc` source bindings numbered from 6,
    /// exactly `nsrc` accumulation terms in the unfused chain's order, and the norm's own
    /// structure (the reduction, the rsqrt store, the output expression).
    #[test]
    fn every_mix_norm_generation_carries_its_source_count() {
        for nsrc in 1..=MIX_NORM_MAX_SOURCES {
            let source = mix_norm_wgsl(nsrc);
            assert_eq!(
                source.matches("var<storage, read> src").count(),
                nsrc,
                "nsrc={nsrc}: the module does not declare exactly {nsrc} source bindings"
            );
            assert!(
                source.contains(&format!("@binding({}) var<storage, read> src{}: array<f32>;", 6 + nsrc - 1, nsrc - 1)),
                "nsrc={nsrc}: the last source binding is not where the layout expects it"
            );
            assert!(!source.contains(&format!("src{nsrc}")), "nsrc={nsrc}: a source binding past the count");
            assert_eq!(
                source.matches("acc = acc + alpha[u.alpha_base +").count(),
                nsrc,
                "nsrc={nsrc}: not one accumulation term per source"
            );
            for j in 0..nsrc {
                assert!(
                    source.contains(&format!("alpha[u.alpha_base + {j}u] * src{j}[base + i];")),
                    "nsrc={nsrc}: term {j} is not the chain's {j}-th step"
                );
            }
            assert!(source.contains("var<workgroup> lds_sum: array<f32, 64>;"), "nsrc={nsrc}: the reduction is not the forward's");
            assert!(source.contains("rsqrt[row] = inv_rms;"), "nsrc={nsrc}: the rsqrt store is missing");
            assert!(source.contains("mix[base + i] = acc;"), "nsrc={nsrc}: mix is not written once");
            assert!(source.contains("y[base + i] = val * inv_rms * gamma[i];"), "nsrc={nsrc}: the output is not the norm's expression");
        }
    }

    /// One unfused build of layer-mix + first norm at `rows x dim`: `nsrc` AXPBY dispatches into
    /// a zeroed `mix`, then the plain RMSNorm forward. Returns `(mix, y, rsqrt)`.
    fn run_mix_unfused(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        rows: usize,
        dim: usize,
        alpha: &[f32],
        alpha_base: usize,
        sources: &[&[f32]],
        gamma: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = rows * dim;
        // Zeroed: that is the state the forward pass clears `mix` into.
        let mix_buf = engine.create_buffer_init("mx_mix", &vec![0.0f32; n]);
        let y_buf = engine.create_buffer("mx_y", n);
        let rsqrt_buf = engine.create_buffer("mx_rsqrt", rows);
        // Poisoned: a pass that skips a row or a write cannot pass by landing on a zeroed
        // allocation.
        engine.write_buffer(&y_buf, &vec![f32::NAN; n]);
        engine.write_buffer(&rsqrt_buf, &vec![f32::NAN; rows]);
        let gamma_buf = engine.create_buffer_init("mx_gamma", gamma);
        let alpha_buf = engine.create_buffer_init("mx_alpha", alpha);
        let src_bufs: Vec<_> = sources.iter().map(|s| engine.create_buffer_init("mx_src", s)).collect();

        let vec4 = (n / 4) as u32;
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        for (j, src) in src_bufs.iter().enumerate() {
            let u = engine.device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("mx_uniforms"),
                contents: bytemuck::bytes_of(&MixU {
                    count_vec4: vec4,
                    idx: (alpha_base + j) as u32,
                    _pad0: 0,
                    _pad1: 0,
                }),
                usage: BufferUsages::UNIFORM,
            });
            let bg = engine.device.create_bind_group(&BindGroupDescriptor {
                label: Some("mx_axpby_bg"),
                layout: &kernels.mix_axpby_pipeline.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: alpha_buf.buffer.as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: src.buffer.as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: mix_buf.buffer.as_entire_binding() },
                ],
            });
            kernels.dispatch_prebaked_1d(&mut encoder, "test_mix_axpby", &kernels.mix_axpby_pipeline, &bg, n / 4);
        }
        let u = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("mx_norm_uniforms"),
            contents: bytemuck::bytes_of(&NormFwdU {
                rows: rows as u32,
                dim: dim as u32,
                eps: 1e-5,
                _pad: 0,
            }),
            usage: BufferUsages::UNIFORM,
        });
        let bg = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("mx_norm_bg"),
            layout: &kernels.rmsnorm_forward_pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: mix_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: gamma_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: y_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: rsqrt_buf.buffer.as_entire_binding() },
            ],
        });
        kernels.dispatch_prebaked(&mut encoder, "test_norm_fwd", &kernels.rmsnorm_forward_pipeline, &bg, (rows as u32, 1, 1));
        engine.queue.submit(std::iter::once(encoder.finish()));
        (
            pollster::block_on(engine.read_buffer(&mix_buf)).expect("read back mix"),
            pollster::block_on(engine.read_buffer(&y_buf)).expect("read back y"),
            pollster::block_on(engine.read_buffer(&rsqrt_buf)).expect("read back rsqrt"),
        )
    }

    /// One fused build: the generated mix+norm kernel over the same sources. The `mix` buffer is
    /// poisoned with NaNs, because the kernel is expected to store every element of it; a skipped
    /// row would fail the comparison with NaN bits instead of passing on a zeroed allocation.
    fn run_mix_fused(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        nsrc: usize,
        rows: usize,
        dim: usize,
        alpha: &[f32],
        alpha_base: usize,
        sources: &[&[f32]],
        gamma: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = rows * dim;
        let mix_buf = engine.create_buffer("mx_fused_mix", n);
        engine.write_buffer(&mix_buf, &vec![f32::NAN; n]);
        let y_buf = engine.create_buffer("mx_fused_y", n);
        engine.write_buffer(&y_buf, &vec![f32::NAN; n]);
        let rsqrt_buf = engine.create_buffer("mx_fused_rsqrt", rows);
        engine.write_buffer(&rsqrt_buf, &vec![f32::NAN; rows]);
        let gamma_buf = engine.create_buffer_init("mx_fused_gamma", gamma);
        let alpha_buf = engine.create_buffer_init("mx_fused_alpha", alpha);
        let src_bufs: Vec<_> = sources.iter().map(|s| engine.create_buffer_init("mx_fused_src", s)).collect();

        let pipeline = kernels.mix_norm_pipeline_for(nsrc).expect("the test only asks compiled counts");
        let u = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("mx_fused_uniforms"),
            contents: bytemuck::bytes_of(&MixNormU {
                rows: rows as u32,
                dim: dim as u32,
                eps: 1e-5,
                alpha_base: alpha_base as u32,
            }),
            usage: BufferUsages::UNIFORM,
        });
        let mut refs: Vec<&wgpu::Buffer> = vec![
            &u,
            &*alpha_buf.buffer,
            &*gamma_buf.buffer,
            &*mix_buf.buffer,
            &*y_buf.buffer,
            &*rsqrt_buf.buffer,
        ];
        for src in &src_bufs {
            refs.push(&*src.buffer);
        }
        let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("mx_fused_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &refs
                .iter()
                .enumerate()
                .map(|(i, b)| BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
                .collect::<Vec<_>>(),
        });

        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        kernels.dispatch_prebaked(&mut encoder, "test_mix_norm_fused", pipeline, &bind_group, (rows as u32, 1, 1));
        engine.queue.submit(std::iter::once(encoder.finish()));
        (
            pollster::block_on(engine.read_buffer(&mix_buf)).expect("read back mix"),
            pollster::block_on(engine.read_buffer(&y_buf)).expect("read back y"),
            pollster::block_on(engine.read_buffer(&rsqrt_buf)).expect("read back rsqrt"),
        )
    }

    /// The fused mix+norm kernel claims to be the unfused pair bit for bit: the accumulation
    /// chain over the sources is the unfused path's own chain in its own order, and the
    /// reduction and the output expression are the forward kernel's own. The cases cover every
    /// source count up to the reference model's six, a partial tail row (dim 260), the widest
    /// compiled count (12) and a nonzero alpha base, so the tap indexing is exercised off zero.
    #[test]
    fn mix_norm_variants_are_bit_identical() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        // The selection itself: every compiled count answers a pipeline, one past it answers
        // None. The compiled list is bounded by the device's storage limit, so the widest is
        // whatever the registry managed, not the nominal constant.
        let widest = kernels.mix_norm.len();
        assert!(widest >= 1, "the device compiled no fused mix+norm variant at all");
        for nsrc in 1..=widest {
            assert!(kernels.mix_norm_pipeline_for(nsrc).is_some(), "nsrc={nsrc}: no pipeline");
        }
        assert!(kernels.mix_norm_pipeline_for(widest + 1).is_none());

        let alpha: Vec<f32> = (0..32).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        for (rows, dim, alpha_base, nsrcs) in [
            (7usize, 192usize, 0usize, (1..=6usize).filter(|&n| n <= widest).collect::<Vec<_>>()),
            (5, 260, 8, vec![4.min(widest)]),
            (2, 1024, 0, vec![widest]),
            (1, 64, 16, vec![1]),
        ] {
            let sources: Vec<Vec<f32>> = (0..widest)
                .map(|_| (0..rows * dim).map(|_| rng.gen_range(-2.0f32..2.0)).collect())
                .collect();
            let gamma: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
            for &nsrc in &nsrcs {
                let label = format!("nsrc={nsrc} dim={dim} rows={rows} alpha_base={alpha_base}");
                let refs: Vec<&[f32]> = sources[..nsrc].iter().map(|s| s.as_slice()).collect();
                let (mix_w, y_w, rsqrt_w) = run_mix_unfused(&engine, &kernels, rows, dim, &alpha, alpha_base, &refs, &gamma);
                let (mix_f, y_f, rsqrt_f) = run_mix_fused(&engine, &kernels, nsrc, rows, dim, &alpha, alpha_base, &refs, &gamma);
                for (idx, (a, b)) in mix_w.iter().zip(&mix_f).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{label}: mix[{idx}] is {a} against {b}");
                }
                for (idx, (a, b)) in y_w.iter().zip(&y_f).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{label}: y[{idx}] (row {}, col {}) is {a} against {b}", idx / dim, idx % dim);
                }
                for (idx, (a, b)) in rsqrt_w.iter().zip(&rsqrt_f).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{label}: rsqrt[{idx}] is {a} against {b}");
                }
            }
        }
    }

    fn cpu_gemm(m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f64> {
        let mut c = vec![0.0f64; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f64;
                for t in 0..k {
                    acc += a[row * k + t] as f64 * b[t * n + col] as f64;
                }
                c[row * n + col] = acc;
            }
        }
        c
    }

    fn run_gemm(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        variant: GemmVariant,
        m: usize,
        k: usize,
        n: usize,
        a: &[f32],
        b: &[f32],
    ) -> Vec<f32> {
        let a_buf = engine.create_buffer_init("test_a", a);
        let b_buf = engine.create_buffer_init("test_b", b);
        let c_buf = engine.create_buffer("test_c", m * n);
        let uniforms = TestUniforms { m: m as u32, k: k as u32, n: n as u32, _pad: 0 };
        let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("test_gemm_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM,
        });
        let pipeline = kernels.gemm_forward_pipeline_for(variant);
        let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("test_gemm_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: a_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: b_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: c_buf.buffer.as_entire_binding() },
            ],
        });

        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        kernels.dispatch_prebaked(
            &mut encoder,
            "test_gemm",
            pipeline,
            &bind_group,
            KernelRegistry::gemm_forward_grid(variant, m, n),
        );
        engine.queue.submit(std::iter::once(encoder.finish()));
        pollster::block_on(engine.read_buffer(&c_buf)).expect("read back GEMM result")
    }

    fn run_backward(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        variant: GemmVariant,
        direction: Backward,
        m: usize,
        k: usize,
        n: usize,
        first: &[f32],
        second: &[f32],
    ) -> Vec<f32> {
        let (pipeline, out_len, rows, cols) = match direction {
            Backward::A => (kernels.gemm_backward_a_pipeline_for(variant), m * k, m, k),
            Backward::B => (kernels.gemm_backward_b_pipeline_for(variant), k * n, k, n),
        };
        let a_buf = engine.create_buffer_init("test_first", first);
        let b_buf = engine.create_buffer_init("test_second", second);
        let out_buf = engine.create_buffer("test_out", out_len);
        let uniforms = TestUniforms { m: m as u32, k: k as u32, n: n as u32, _pad: 0 };
        let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("test_backward_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM,
        });
        let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("test_backward_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: a_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: b_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: out_buf.buffer.as_entire_binding() },
            ],
        });
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        kernels.dispatch_prebaked(
            &mut encoder,
            "test_backward",
            pipeline,
            &bind_group,
            KernelRegistry::gemm_backward_grid(variant, rows, cols),
        );
        engine.queue.submit(std::iter::once(encoder.finish()));
        pollster::block_on(engine.read_buffer(&out_buf)).expect("read back backward result")
    }

    #[derive(Clone, Copy)]
    enum Backward {
        A,
        B,
    }

    fn cpu_backward_a(m: usize, k: usize, n: usize, dc: &[f32], b: &[f32]) -> Vec<f64> {
        let mut out = vec![0.0f64; m * k];
        for i in 0..m {
            for j in 0..k {
                let mut acc = 0.0f64;
                for t in 0..n {
                    acc += dc[i * n + t] as f64 * b[j * n + t] as f64;
                }
                out[i * k + j] = acc;
            }
        }
        out
    }

    fn cpu_backward_b(m: usize, k: usize, n: usize, a: &[f32], dc: &[f32]) -> Vec<f64> {
        let mut out = vec![0.0f64; k * n];
        for j in 0..k {
            for i in 0..n {
                let mut acc = 0.0f64;
                for t in 0..m {
                    acc += a[t * k + j] as f64 * dc[t * n + i] as f64;
                }
                out[j * n + i] = acc;
            }
        }
        out
    }

    #[test]
    fn gemm_backward_variants_match_cpu() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        let shapes = [
            (64usize, 256usize, 128usize),
            (37, 64, 96),
            (16, 16, 16),
            (100, 32, 64),
            (48, 40, 40),
        ];

        for (m, k, n) in shapes {
            let dc: Vec<f32> = (0..m * n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

            let ref_a = cpu_backward_a(m, k, n, &dc, &b);
            let ref_b = cpu_backward_b(m, k, n, &a, &dc);

            for variant in ALL_VARIANTS {
                if variant.supports_backward_a(k, n) {
                    let got = run_backward(&engine, &kernels, variant, Backward::A, m, k, n, &dc, &b);
                    let scale = ref_a.iter().fold(0.0f64, |acc, v| acc.max(v.abs())).max(1.0);
                    let worst = got.iter().zip(&ref_a).map(|(&g, &e)| (e - g as f64).abs()).fold(0.0f64, f64::max) / scale;
                    if worst >= 3e-5 {
                        println!("dA {} {}x{}x{} sample got {:?} want {:?}", variant.label(), m, k, n, &got[..4], &ref_a[..4]);
                        println!("   row0 cols 60..68 got {:?} want {:?}", &got[60..68], &ref_a[60..68]);
                    }
                    assert!(worst < 3e-5, "dA {} {}x{}x{}: rel err {:.3e}", variant.label(), m, k, n, worst);
                }
                if variant.supports_backward_b(k, n) {
                    let got = run_backward(&engine, &kernels, variant, Backward::B, m, k, n, &a, &dc);
                    let scale = ref_b.iter().fold(0.0f64, |acc, v| acc.max(v.abs())).max(1.0);
                    let worst = got.iter().zip(&ref_b).map(|(&g, &e)| (e - g as f64).abs()).fold(0.0f64, f64::max) / scale;
                    assert!(worst < 3e-5, "dB {} {}x{}x{}: rel err {:.3e}", variant.label(), m, k, n, worst);
                }
            }
        }
    }

    /// The split reduction and the grid rule that selects it: the reference model's three
    /// narrow `dB` products split, the two wide ones keep their plain kernel.
    ///
    /// Every case poisons the output and the partial scratch with NaN first, so a pass that
    /// writes the wrong binding, skips a slice or never runs at all cannot pass by landing on a
    /// zeroed allocation. Shapes with a tile count that is not a multiple of the split factor
    /// (1040 rows = 65 tiles = 17/17/17/14) and a ragged `k x n` (96x68) are covered, plus two
    /// dispatches the grid rule refuses (too short a reduction) but the kernel must still get
    /// right, including one where the last split owns no tile at all.
    #[test]
    fn split_k_backward_b_matches_cpu_and_follows_the_grid_rule() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        // The rule is stated in workgroups of the 64x64 tile against 36 compute units, with a
        // reduction long enough to leave every split a real loop.
        for (m, k, n, want) in [
            (4096usize, 192usize, 192usize, Some(4u32)), // Out, 9 workgroups
            (4096, 512, 192, Some(4)),                   // Down, 24
            (4096, 192, 576, Some(4)),                   // QKV, 27
            (4096, 192, 1024, None),                     // Gate-Up, 48
            (4096, 192, 2048, None),                     // LM head, 96
            (512, 192, 192, None),                       // reduction too short to split
            (1024, 64, 64, Some(4)),                     // exactly at the reduction cut
            (1040, 64, 64, Some(4)),                     // 65 tiles over 4 splits: 17/17/17/14
            (1037, 96, 68, Some(4)),                     // ragged tail row, ragged k x n
        ] {
            assert_eq!(KernelRegistry::db_split_factor(m, k, n), want, "dB rule on {m}x{k}x{n}");
        }

        // `via_rule` runs the dispatcher the trainer uses; otherwise the two passes are
        // dispatched directly with a split count the rule would not pick for that shape.
        let mut check = |m: usize, k: usize, n: usize, splits: u32, via_rule: bool| {
            let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let dc: Vec<f32> = (0..m * n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

            let a_buf = engine.create_buffer_init("split_a", &a);
            let dc_buf = engine.create_buffer_init("split_dc", &dc);
            let out_buf = engine.create_buffer("split_out", k * n);
            let partials = engine.create_buffer("split_partials", splits as usize * k * n);
            engine.write_buffer(&out_buf, &vec![f32::NAN; k * n]);
            engine.write_buffer(&partials, &vec![f32::NAN; splits as usize * k * n]);
            let shape = TestUniforms { m: m as u32, k: k as u32, n: n as u32, _pad: 0 };
            let reduce = TestUniforms { m: splits, k: k as u32, n: n as u32, _pad: 0 };
            let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("split_uniforms"),
                contents: bytemuck::bytes_of(&shape),
                usage: BufferUsages::UNIFORM,
            });
            let reduce_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("split_reduce_uniforms"),
                contents: bytemuck::bytes_of(&reduce),
                usage: BufferUsages::UNIFORM,
            });
            let layout = if via_rule {
                kernels.gemm_backward_b_layout(m, k, n)
            } else {
                kernels.gemm_backward_b_split_pipeline.get_bind_group_layout(0)
            };
            let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
                label: Some("split_bg"),
                layout: &layout,
                entries: &[
                    BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: a_buf.buffer.as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: dc_buf.buffer.as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: out_buf.buffer.as_entire_binding() },
                    BindGroupEntry { binding: 4, resource: partials.buffer.as_entire_binding() },
                    BindGroupEntry { binding: 5, resource: reduce_buf.as_entire_binding() },
                ],
            });

            let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
            if via_rule {
                kernels.dispatch_gemm_backward_b(&mut encoder, "test_dB_split", &bind_group, m as u32, k as u32, n as u32);
            } else {
                kernels.dispatch_prebaked(
                    &mut encoder,
                    "test_dB_split",
                    &kernels.gemm_backward_b_split_pipeline,
                    &bind_group,
                    (n.div_ceil(64) as u32, k.div_ceil(64) as u32, splits),
                );
                kernels.dispatch_prebaked_1d(
                    &mut encoder,
                    "test_dB_split_reduce",
                    &kernels.gemm_reduce_pipeline,
                    &bind_group,
                    k * n,
                );
            }
            engine.queue.submit(std::iter::once(encoder.finish()));
            let got = pollster::block_on(engine.read_buffer(&out_buf)).expect("read back split dB");

            let reference = cpu_backward_b(m, k, n, &a, &dc);
            let scale = reference.iter().fold(0.0f64, |acc, v| acc.max(v.abs())).max(1.0);
            let worst = got.iter().zip(&reference).map(|(&g, &e)| (e - g as f64).abs()).fold(0.0f64, f64::max) / scale;
            assert!(worst < 3e-5, "split-K dB {m}x{k}x{n} in {splits} splits: rel err {worst:.3e}");
        };

        // One workgroup of output, four groups over the reduction: the class the split exists
        // for, through the dispatcher the trainer calls.
        for (m, k, n) in [
            (1024usize, 64usize, 64usize),
            (2048, 128, 128),
            (1040, 64, 64),   // 65 tiles over 4 splits
            (1037, 96, 68),   // ragged reduction and ragged k x n
            (4096, 192, 192), // the reference model's Out product
        ] {
            let splits = KernelRegistry::db_split_factor(m, k, n)
                .unwrap_or_else(|| panic!("the rule must select the split for {m}x{k}x{n}"));
            check(m, k, n, splits, true);
        }

        // Split counts the rule does not pick, dispatched straight into the two passes: 5 tiles
        // over 4 splits is 2/2/1/0, so the last split owns nothing and its whole NaN slice has
        // to be overwritten with zeros; 3 tiles over 4 splits is 1/1/1/0; 7 splits is an odd
        // group count over 256 tiles.
        for (m, k, n, splits) in [
            (72usize, 64usize, 64usize, 4u32),
            (48, 64, 64, 4),
            (4096, 192, 192, 7),
        ] {
            check(m, k, n, splits, false);
        }
    }

    #[test]
    fn gemm_variants_match_cpu() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        // Rows that are not multiples of the 64/128 blocks, odd column counts, tiny matrices.
        let shapes = [
            (37usize, 64usize, 128usize),
            (129, 96, 68),
            (64, 256, 512),
            (1, 16, 4),
            (300, 80, 96),
        ];

        for (m, k, n) in shapes {
            let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let reference = cpu_gemm(m, k, n, &a, &b);
            let scale = reference.iter().fold(0.0f64, |acc, v| acc.max(v.abs())).max(1.0);

            for variant in ALL_VARIANTS {
                if !variant.supports(k, n) {
                    continue;
                }
                let got = run_gemm(&engine, &kernels, variant, m, k, n, &a, &b);
                let (worst_idx, worst) = got
                    .iter()
                    .zip(&reference)
                    .enumerate()
                    .map(|(i, (&g, &e))| (i, (e - g as f64).abs()))
                    .fold((0usize, 0.0f64), |acc, cur| if cur.1 > acc.1 { cur } else { acc });
                let rel = worst / scale;
                println!(
                    "  {} {:>4}x{:>4}x{:>4}  rel err {:.3e}{}",
                    variant.label(),
                    m,
                    k,
                    n,
                    rel,
                    if rel >= 3e-5 {
                        format!(
                            "  (worst at row {}, col {}, got {}, want {})",
                            worst_idx / n,
                            worst_idx % n,
                            got[worst_idx],
                            reference[worst_idx]
                        )
                    } else {
                        String::new()
                    }
                );
                assert!(
                    rel < 3e-5,
                    "{} on {}x{}x{}: relative max abs err {:.3e}",
                    variant.label(),
                    m,
                    k,
                    n,
                    rel
                );
            }
        }
    }

    /// Every generated shader parses, creates a pipeline, and dispatches.
    ///
    /// This compiles the GEMM group only, not `KernelRegistry::new`, so a shader family broken
    /// elsewhere in the tree cannot hide a WGSL error in a generated tile: naga's message reaches
    /// the assert instead of the registry startup.
    ///
    /// Each direction is dispatched with a bind group built from *its own* pipeline layout. That is
    /// not a shortcut: wgpu 22 marks a layout reflected from a shader as exclusive to that
    /// pipeline ("Exclusive pipelines don't match"), so one bind group is not interchangeable
    /// between two reflected layouts even when the entries are identical. It is why
    /// `nn/builder.rs` bakes a separate bind group per direction, and why
    /// `gemm_forward_layout`/`gemm_backward_a_layout` answer with the layout of the pipeline their
    /// own dispatcher will run instead of a shared one.
    #[test]
    fn generated_tiles_create_pipelines() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let pipelines = KernelRegistry::gemm_pipelines(&engine).unwrap();
        assert_eq!(pipelines.tiles.len(), 3);

        let m = 16usize;
        let (k, n) = (16usize, 16usize);
        let a = engine.create_buffer("tile_a", m * k);
        let b = engine.create_buffer("tile_b", k * n);
        let c = engine.create_buffer("tile_c", m * n);
        let uniforms = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("tile uniforms"),
            contents: bytemuck::bytes_of(&TestUniforms { m: m as u32, k: k as u32, n: n as u32, _pad: 0 }),
            usage: BufferUsages::UNIFORM,
        });

        for set in &pipelines.tiles {
            let grid = |rows: usize, cols: usize| {
                (
                    cols.div_ceil(set.shape.block_cols) as u32,
                    rows.div_ceil(set.shape.block_rows) as u32,
                    1,
                )
            };
            engine.device.push_error_scope(ErrorFilter::Validation);
            for (label, pipeline, workgroups) in [
                ("probe forward", &set.forward, grid(m, n)),
                ("probe dA", &set.backward_a, grid(m, k)),
                ("probe dB", &set.backward_b, grid(k, n)),
            ] {
                let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
                    label: Some(label),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() },
                        BindGroupEntry { binding: 1, resource: a.buffer.as_entire_binding() },
                        BindGroupEntry { binding: 2, resource: b.buffer.as_entire_binding() },
                        BindGroupEntry { binding: 3, resource: c.buffer.as_entire_binding() },
                    ],
                });
                let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
                    label: Some(label),
                });
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
                drop(pass);
                engine.queue.submit(std::iter::once(encoder.finish()));
            }
            engine.device.poll(Maintain::Wait);
            let error = pollster::block_on(engine.device.pop_error_scope());
            assert!(error.is_none(), "{:?}: {error:?}", set.shape);
        }
    }
}
