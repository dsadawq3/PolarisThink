//! Pipeline registry: compiles every shader once, keeps the optional GPU profiler and
//! exposes the pre-baked dispatch helpers the model graph calls.
//!
//! # Pipeline families
//!
//! The registry holds 48 compute pipelines in six groups, each compiled by one private
//! helper in `KernelRegistry::new`:
//!
//! | group | count | what it computes |
//! |---|---|---|
//! | `GemmPipelines` | 8 | `C = A * B` forward and `dA = dC * B^T` in two tile variants, `dB = A^T * dC` in two tile variants plus a split reduction and its tree reduce |
//! | `EmbedPipelines` | 2 | token lookup into the embedding table, and its scatter-add gradient |
//! | `NormPipelines` | 7 | RMSNorm forward/backward, QK-Norm forward/backward at two head widths, dgamma column sum |
//! | `AttnPipelines` | 12 | causal flash-attention forward plus the dQ, dK and dV passes, the fused dK+dV pass and the cached single-row decode pass, at two head widths |
//! | `OptimPipelines` | 5 | AdamW, the three Muon passes, and the Newton-Schulz `axpby` term |
//! | `ElementwisePipelines` | 14 | RoPE (batched and at an explicit position), the KV-cache append, SwiGLU forward/backward, cross-entropy (streaming and two register widths), residual add, grad-sq-norm, depth-mix axpby and dot, and the tiled transpose in its overwriting and accumulating forms |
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
//! Both forward kernels share one bind group layout byte for byte (`M, K, N` uniform, then
//! `A`, `B`, `C` as storage buffers), so a bind group built for one is valid for the other and
//! only the pipeline and the dispatch grid change.
//!
//! - `V1` is a 64x64 workgroup tile with a 4x4 per-thread tile and scalar `f32` loads. It
//!   guards every access against `M`, `N` and `K`, so it runs any shape, including odd row
//!   counts and `K` that does not tile.
//! - `V3` is a 128x64 tile with a 8x4 per-thread tile, `vec4` global loads and `vec4` stores.
//!   It needs whole 16-wide `k` tiles and 16-byte aligned rows (`K % 16 == 0 && N % 4 == 0`
//!   forward), because it stages and stores `vec4`s without a scalar tail. Halving the number
//!   of memory transactions and doubling the rows per workgroup is what buys its speed; the
//!   tail cases are what make it unusable on arbitrary shapes.
//!
//! # How a variant is chosen
//!
//! `GemmVariant::select`, `select_backward_a` and `select_backward_b` hold the measured
//! rules (the comment blocks in `gemm.rs` carry the numbers). In short:
//!
//! - forward: a long reduction into a narrow output (`k >= 512 && n <= 192`) prefers `V1`,
//!   because 4096x512x192 measured 0.451 ms on v1 against 0.482 ms on v3; every other shape
//!   that `V3` supports takes `V3`.
//! - `dA`: `V3` wins short reductions (`n == 192, 576`), `V1` wins the long ones
//!   (`n >= 1024`), so the cut is a single `n >= 1024` check.
//! - `dB`: the output is the weight, the smallest grid of the step, so `V1` wins unless the
//!   `V3` grid has at least four workgroups per compute unit and no 128-row padding.
//! - `POLARIS_GEMM=v1|v3` forces one variant when it supports the shape, for A/B runs.
//!
//! Because the pick depends on the shape, a bind group must be built with the layout of the
//! kernel that will run: `gemm_forward_layout`, `gemm_backward_a_layout` and
//! `gemm_backward_b_layout` answer with the layout of the pipeline the matching dispatch
//! helper selects.

use super::attention::{
    ATTN_HD4_MARKER, CAUSAL_ATTN_BACKWARD_DKV_WGSL, CAUSAL_ATTN_BACKWARD_DK_WGSL,
    CAUSAL_ATTN_BACKWARD_DQ_WGSL, CAUSAL_ATTN_BACKWARD_DV_WGSL, CAUSAL_ATTN_DECODE_WGSL,
    CAUSAL_ATTN_FORWARD_WGSL, KV_APPEND_WGSL, ROPE_AT_WGSL,
};
use super::common::dispatch_1d_safe;
use super::embed::{EMBEDDING_BACKWARD_WGSL, EMBEDDING_FORWARD_WGSL};
use super::gemm::*;
use super::loss::{
    CE_VC_MARKER, CROSS_ENTROPY_REGISTER_WGSL, CROSS_ENTROPY_WGSL, GRAD_SQNORM_WGSL,
};
use super::loopops::{
    LOOP_BLEND_DOT_WGSL, LOOP_BLEND_WGSL, LOOP_DOT_WGSL, LOOP_GATE_FINALIZE_WGSL,
    LOOP_SCALED_ADD_WGSL, LOOP_SCALE_WGSL,
};
use super::mix::{ADD_TENSORS_WGSL, MIX_AXPBY_WGSL, MIX_DOT_WGSL};
use super::norm::{
    COLUMN_SUM_WGSL, QK_HD_MARKER, QK_NORM_BACKWARD_WGSL, QK_NORM_FORWARD_WGSL,
    RMSNORM_BACKWARD_WGSL, RMSNORM_FORWARD_WGSL,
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
    /// The split reduction of the narrow `dB` products and the tree reduce that folds its
    /// partials; both are dispatched by `dispatch_gemm_backward_b`.
    gemm_backward_b_split_pipeline: ComputePipeline,
    gemm_reduce_pipeline: ComputePipeline,
    pub embedding_forward_pipeline: ComputePipeline,
    pub embedding_backward_pipeline: ComputePipeline,
    pub rmsnorm_forward_pipeline: ComputePipeline,
    pub rmsnorm_backward_pipeline: ComputePipeline,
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
    /// Looped depth (`nn::loop_depth`, `kernels/loopops.rs`): the gated residual, the input
    /// re-injection, the scaled gradient copies, the two gate reductions and the chain rule
    /// that turns them into `dL/dtheta`. Never dispatched at `loop_count = 1`.
    pub loop_scaled_add_pipeline: ComputePipeline,
    pub loop_blend_pipeline: ComputePipeline,
    pub loop_scale_pipeline: ComputePipeline,
    pub loop_dot_pipeline: ComputePipeline,
    pub loop_blend_dot_pipeline: ComputePipeline,
    pub loop_gate_finalize_pipeline: ComputePipeline,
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
        }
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
        }
    }

    pub fn gemm_backward_b_pipeline_for(&self, variant: GemmVariant) -> &ComputePipeline {
        match variant {
            GemmVariant::V3 => &self.gemm_backward_b_v3_pipeline,
            GemmVariant::V1 => &self.gemm_backward_b_pipeline,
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
    transpose: ComputePipeline,
    transpose_add: ComputePipeline,
    loop_scaled_add: ComputePipeline,
    loop_blend: ComputePipeline,
    loop_scale: ComputePipeline,
    loop_dot: ComputePipeline,
    loop_blend_dot: ComputePipeline,
    loop_gate_finalize: ComputePipeline,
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
        Ok(GemmPipelines {
            forward: engine.create_compute_pipeline("GEMM Forward", GEMM_FORWARD_WGSL, "main")?,
            forward_v3: engine.create_compute_pipeline("GEMM Forward v3", GEMM_FORWARD_V3_WGSL, "main")?,
            backward_a: engine.create_compute_pipeline("GEMM Backward A", GEMM_BACKWARD_A_WGSL, "main")?,
            backward_b: engine.create_compute_pipeline("GEMM Backward B", GEMM_BACKWARD_B_WGSL, "main")?,
            backward_a_v3: engine.create_compute_pipeline("GEMM Backward A v3", GEMM_BACKWARD_A_V3_WGSL, "main")?,
            backward_b_v3: engine.create_compute_pipeline("GEMM Backward B v3", GEMM_BACKWARD_B_V3_WGSL, "main")?,
            backward_b_split: gemm_pipeline(device, "GEMM Backward B split-K", GEMM_BACKWARD_B_SPLIT_WGSL, &db_layout),
            backward_b_reduce: gemm_pipeline(device, "GEMM Backward B reduce", GEMM_BACKWARD_B_REDUCE_WGSL, &db_layout),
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
        Ok(NormPipelines {
            forward: engine.create_compute_pipeline("RMSNorm Forward", RMSNORM_FORWARD_WGSL, "main")?,
            backward: engine.create_compute_pipeline("RMSNorm Backward", RMSNORM_BACKWARD_WGSL, "main")?,
            qk_forward,
            qk_backward,
            qk_narrow,
            column_sum: engine.create_compute_pipeline("Column Sum", COLUMN_SUM_WGSL, "main")?,
        })
    }

    /// Compiles the four attention kernels at every width in [`ATTN_HD4_VARIANTS`], plus the
    /// fused dK+dV pass at every width in [`ATTN_DKV_HD4_VARIANTS`], and returns
    /// `(narrow, widest, fused mid)`. The widest width goes first with a reflected bind group
    /// layout; every other width — including both fused widths — then reuses those exact layout
    /// objects as explicit pipeline layouts, so a bind group baked for one width is valid for all
    /// of them.
    fn attn_pipelines(engine: &VulkanEngine) -> (AttnPipelines, AttnPipelines, ComputePipeline) {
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

        (narrow, widest, dkv_mid)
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
            transpose: engine.create_compute_pipeline("Transpose", TRANSPOSE_WGSL, "main")?,
            transpose_add: engine.create_compute_pipeline("Transpose Add", TRANSPOSE_ADD_WGSL, "main")?,
            loop_scaled_add: engine.create_compute_pipeline("Loop Scaled Add", LOOP_SCALED_ADD_WGSL, "main")?,
            loop_blend: engine.create_compute_pipeline("Loop Blend", LOOP_BLEND_WGSL, "main")?,
            loop_scale: engine.create_compute_pipeline("Loop Scale", LOOP_SCALE_WGSL, "main")?,
            loop_dot: engine.create_compute_pipeline("Loop Dot", LOOP_DOT_WGSL, "main")?,
            loop_blend_dot: engine.create_compute_pipeline("Loop Blend Dot", LOOP_BLEND_DOT_WGSL, "main")?,
            loop_gate_finalize: engine.create_compute_pipeline("Loop Gate Finalize", LOOP_GATE_FINALIZE_WGSL, "main")?,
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
        let (attn_narrow, attn, attn_dkv_mid) = Self::attn_pipelines(engine);
        let optim = Self::optim_pipelines(engine)?;
        let elementwise = Self::elementwise_pipelines(engine)?;

        Ok(Self {
            gemm_forward_pipeline: gemm.forward,
            gemm_forward_v3_pipeline: gemm.forward_v3,
            gemm_backward_a_pipeline: gemm.backward_a,
            gemm_backward_b_pipeline: gemm.backward_b,
            gemm_backward_a_v3_pipeline: gemm.backward_a_v3,
            gemm_backward_b_v3_pipeline: gemm.backward_b_v3,
            gemm_backward_b_split_pipeline: gemm.backward_b_split,
            gemm_reduce_pipeline: gemm.backward_b_reduce,
            embedding_forward_pipeline: embed.forward,
            embedding_backward_pipeline: embed.backward,
            rmsnorm_forward_pipeline: norm.forward,
            rmsnorm_backward_pipeline: norm.backward,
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
            loop_scaled_add_pipeline: elementwise.loop_scaled_add,
            loop_blend_pipeline: elementwise.loop_blend,
            loop_scale_pipeline: elementwise.loop_scale,
            loop_dot_pipeline: elementwise.loop_dot,
            loop_blend_dot_pipeline: elementwise.loop_blend_dot,
            loop_gate_finalize_pipeline: elementwise.loop_gate_finalize,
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
    use crate::vulkan::VulkanEngine;
    use rand::Rng;
    use wgpu::util::DeviceExt;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct TestUniforms {
        m: u32,
        k: u32,
        n: u32,
        _pad: u32,
    }

    /// A template that lost its marker would still compile, at `HD4 = 16` for every width, and the
    /// step would silently go back to the padded loops this specialisation exists to remove.
    #[test]
    fn every_attention_template_carries_the_head_width() {
        for (name, template) in [
            ("forward", CAUSAL_ATTN_FORWARD_WGSL),
            ("dQ", CAUSAL_ATTN_BACKWARD_DQ_WGSL),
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

            for variant in [GemmVariant::V1, GemmVariant::V3] {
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

            for variant in [GemmVariant::V1, GemmVariant::V3] {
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
}
