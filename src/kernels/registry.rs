//! Pipeline registry: compiles every shader once, keeps the optional GPU profiler and
//! exposes the pre-baked dispatch helpers the model graph calls.
//!
//! # Pipeline families
//!
//! The registry holds 38 compute pipelines in six groups, each compiled by one private
//! helper in `KernelRegistry::new`:
//!
//! | group | count | what it computes |
//! |---|---|---|
//! | `GemmPipelines` | 6 | `C = A * B` forward, `dA = dC * B^T` and `dB = A^T * dC`, in two tile variants |
//! | `EmbedPipelines` | 2 | token lookup into the embedding table, and its scatter-add gradient |
//! | `NormPipelines` | 5 | RMSNorm forward/backward, QK-Norm forward/backward, dgamma column sum |
//! | `AttnPipelines` | 10 | causal flash-attention forward plus the dQ, dK and dV passes and the cached single-row decode pass, at two head widths |
//! | `OptimPipelines` | 5 | AdamW, the three Muon passes, and the Newton-Schulz `axpby` term |
//! | `ElementwisePipelines` | 10 | RoPE (batched and at an explicit position), the KV-cache append, SwiGLU forward/backward, cross-entropy, residual add, grad-sq-norm, depth-mix axpby and dot |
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
//! # Why the scalar and the float4 GEMM both exist
//!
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
    ATTN_HD4_MARKER, CAUSAL_ATTN_BACKWARD_DK_WGSL, CAUSAL_ATTN_BACKWARD_DQ_WGSL,
    CAUSAL_ATTN_BACKWARD_DV_WGSL, CAUSAL_ATTN_DECODE_WGSL, CAUSAL_ATTN_FORWARD_WGSL,
    KV_APPEND_WGSL, ROPE_AT_WGSL,
};
use super::common::dispatch_1d_safe;
use super::embed::{EMBEDDING_BACKWARD_WGSL, EMBEDDING_FORWARD_WGSL};
use super::gemm::*;
use super::loss::{CROSS_ENTROPY_WGSL, GRAD_SQNORM_WGSL};
use super::mix::{ADD_TENSORS_WGSL, MIX_AXPBY_WGSL, MIX_DOT_WGSL};
use super::norm::{
    COLUMN_SUM_WGSL, QK_NORM_BACKWARD_WGSL, QK_NORM_FORWARD_WGSL, RMSNORM_BACKWARD_WGSL,
    RMSNORM_FORWARD_WGSL,
};
use super::optim::{
    ADAMW_WGSL, AXPBY_WGSL, MUON_MOMENTUM_WGSL, MUON_UPDATE_WGSL, SCALE_BY_INV_NORM_WGSL,
};
use super::rope::ROPE_WGSL;
use super::swiglu::{SWIGLU_BACKWARD_WGSL, SWIGLU_FORWARD_WGSL};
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
    pub embedding_forward_pipeline: ComputePipeline,
    pub embedding_backward_pipeline: ComputePipeline,
    pub rmsnorm_forward_pipeline: ComputePipeline,
    pub rmsnorm_backward_pipeline: ComputePipeline,
    pub rope_pipeline: ComputePipeline,
    pub swiglu_forward_pipeline: ComputePipeline,
    pub swiglu_backward_pipeline: ComputePipeline,
    pub cross_entropy_forward_backward_pipeline: ComputePipeline,
    pub adamw_pipeline: ComputePipeline,
    pub add_tensors_pipeline: ComputePipeline,
    pub attn_forward_pipeline: ComputePipeline,
    pub attn_backward_dq_pipeline: ComputePipeline,
    pub attn_backward_dk_pipeline: ComputePipeline,
    pub attn_backward_dv_pipeline: ComputePipeline,
    /// The same four attention kernels compiled for the narrow head width; the plain fields
    /// above hold the widest variant. Reach both through the `*_pipeline_for(head_dim)`
    /// accessors, never directly.
    attn_narrow: AttnPipelines,
    /// The cached one-row attention kernel for the widest head width; `attn_narrow` holds the
    /// narrow one. `attn_decode_pipeline_for(head_dim)` picks.
    pub attn_decode_pipeline: ComputePipeline,
    pub qk_norm_forward_pipeline: ComputePipeline,
    pub qk_norm_backward_pipeline: ComputePipeline,
    pub grad_sqnorm_pipeline: ComputePipeline,
    pub column_sum_pipeline: ComputePipeline,
    pub muon_momentum_pipeline: ComputePipeline,
    pub scale_by_inv_norm_pipeline: ComputePipeline,
    pub axpby_pipeline: ComputePipeline,
    pub mix_axpby_pipeline: ComputePipeline,
    pub mix_dot_pipeline: ComputePipeline,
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

/// The head widths, in vec4 units (`head_dim / 4`), that every attention kernel is compiled for,
/// narrowest first. `head_dim = 32`, the reference model, is the narrow one; a model whose
/// `head_dim / 4` falls between two entries runs on the next wider one and leaves its tail lanes
/// at zero, which is the same arithmetic a fixed 16-lane kernel did, only with fewer of them.
pub const ATTN_HD4_VARIANTS: [u32; 2] = [8, 16];

/// The width the plain `attn_*_pipeline` fields hold: the widest, so every caller that does not
/// know the model's head width keeps the kernel that works for any `head_dim` up to 64.
const ATTN_HD4_WIDEST: u32 = ATTN_HD4_VARIANTS[ATTN_HD4_VARIANTS.len() - 1];

impl KernelRegistry {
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

    /// Bind group layout of the dB kernel that `dispatch_gemm_backward_b` will pick.
    pub fn gemm_backward_b_layout(&self, k: usize, n: usize) -> BindGroupLayout {
        self.gemm_backward_b_pipeline_for(GemmVariant::select_backward_b(k, n)).get_bind_group_layout(0)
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

    /// Dispatches `dB[k x n] = A[m x k]^T * dC[m x n]`. `m` is the reduction length and does not
    /// affect the dispatch grid.
    pub fn dispatch_gemm_backward_b(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        _m: u32,
        k: u32,
        n: u32,
    ) {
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

/// The two GEMM variants of the forward pass and the four of the backward passes.
struct GemmPipelines {
    forward: ComputePipeline,
    forward_v3: ComputePipeline,
    backward_a: ComputePipeline,
    backward_b: ComputePipeline,
    backward_a_v3: ComputePipeline,
    backward_b_v3: ComputePipeline,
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
    column_sum: ComputePipeline,
}

/// Causal flash attention: the forward pass and the three backward passes it needs, for one head
/// width. `KernelRegistry` keeps two of these, one per entry of [`ATTN_HD4_VARIANTS`].
struct AttnPipelines {
    forward: ComputePipeline,
    backward_dq: ComputePipeline,
    backward_dk: ComputePipeline,
    backward_dv: ComputePipeline,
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

fn attn_layout(device: &Device, label: &str, layout: &BindGroupLayout) -> PipelineLayout {
    device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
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
    add_tensors: ComputePipeline,
    grad_sqnorm: ComputePipeline,
    mix_axpby: ComputePipeline,
    mix_dot: ComputePipeline,
}

impl KernelRegistry {
    fn gemm_pipelines(engine: &VulkanEngine) -> Result<GemmPipelines> {
        Ok(GemmPipelines {
            forward: engine.create_compute_pipeline("GEMM Forward", GEMM_FORWARD_WGSL, "main")?,
            forward_v3: engine.create_compute_pipeline("GEMM Forward v3", GEMM_FORWARD_V3_WGSL, "main")?,
            backward_a: engine.create_compute_pipeline("GEMM Backward A", GEMM_BACKWARD_A_WGSL, "main")?,
            backward_b: engine.create_compute_pipeline("GEMM Backward B", GEMM_BACKWARD_B_WGSL, "main")?,
            backward_a_v3: engine.create_compute_pipeline("GEMM Backward A v3", GEMM_BACKWARD_A_V3_WGSL, "main")?,
            backward_b_v3: engine.create_compute_pipeline("GEMM Backward B v3", GEMM_BACKWARD_B_V3_WGSL, "main")?,
        })
    }

    fn embed_pipelines(engine: &VulkanEngine) -> Result<EmbedPipelines> {
        Ok(EmbedPipelines {
            forward: engine.create_compute_pipeline("Embedding Forward", EMBEDDING_FORWARD_WGSL, "main")?,
            backward: engine.create_compute_pipeline("Embedding Backward", EMBEDDING_BACKWARD_WGSL, "main")?,
        })
    }

    fn norm_pipelines(engine: &VulkanEngine) -> Result<NormPipelines> {
        Ok(NormPipelines {
            forward: engine.create_compute_pipeline("RMSNorm Forward", RMSNORM_FORWARD_WGSL, "main")?,
            backward: engine.create_compute_pipeline("RMSNorm Backward", RMSNORM_BACKWARD_WGSL, "main")?,
            qk_forward: engine.create_compute_pipeline("QK-Norm Forward", QK_NORM_FORWARD_WGSL, "main")?,
            qk_backward: engine.create_compute_pipeline("QK-Norm Backward", QK_NORM_BACKWARD_WGSL, "main")?,
            column_sum: engine.create_compute_pipeline("Column Sum", COLUMN_SUM_WGSL, "main")?,
        })
    }

    /// Compiles the four attention kernels at every width in [`ATTN_HD4_VARIANTS`] and returns
    /// `(narrow, widest)`. The widest width goes first with a reflected bind group layout; the
    /// other widths then reuse those exact layout objects as explicit pipeline layouts, so a bind
    /// group baked for one width is valid for all of them.
    fn attn_pipelines(engine: &VulkanEngine) -> (AttnPipelines, AttnPipelines) {
        let device = &engine.device;
        let forward = attn_pipeline(device, "Attn Forward", CAUSAL_ATTN_FORWARD_WGSL, ATTN_HD4_WIDEST, None);
        let backward_dq = attn_pipeline(device, "Attn Backward dQ", CAUSAL_ATTN_BACKWARD_DQ_WGSL, ATTN_HD4_WIDEST, None);
        let backward_dv = attn_pipeline(device, "Attn Backward dV", CAUSAL_ATTN_BACKWARD_DV_WGSL, ATTN_HD4_WIDEST, None);
        let decode = attn_pipeline(device, "Attn Decode", CAUSAL_ATTN_DECODE_WGSL, ATTN_HD4_WIDEST, None);
        let layouts = AttnLayouts {
            forward: attn_layout(device, "Attn Forward Layout", &forward.get_bind_group_layout(0)),
            // dQ and dK declare the same six bindings, so they share one layout as well.
            backward_qk: attn_layout(device, "Attn Backward QK Layout", &backward_dq.get_bind_group_layout(0)),
            backward_v: attn_layout(device, "Attn Backward V Layout", &backward_dv.get_bind_group_layout(0)),
            decode: attn_layout(device, "Attn Decode Layout", &decode.get_bind_group_layout(0)),
        };
        let backward_dk = attn_pipeline(device, "Attn Backward dK", CAUSAL_ATTN_BACKWARD_DK_WGSL, ATTN_HD4_WIDEST, Some(&layouts.backward_qk));
        let widest = AttnPipelines { forward, backward_dq, backward_dk, backward_dv, decode };

        let narrow = AttnPipelines {
            forward: attn_pipeline(device, "Attn Forward", CAUSAL_ATTN_FORWARD_WGSL, ATTN_HD4_VARIANTS[0], Some(&layouts.forward)),
            backward_dq: attn_pipeline(device, "Attn Backward dQ", CAUSAL_ATTN_BACKWARD_DQ_WGSL, ATTN_HD4_VARIANTS[0], Some(&layouts.backward_qk)),
            backward_dk: attn_pipeline(device, "Attn Backward dK", CAUSAL_ATTN_BACKWARD_DK_WGSL, ATTN_HD4_VARIANTS[0], Some(&layouts.backward_qk)),
            backward_dv: attn_pipeline(device, "Attn Backward dV", CAUSAL_ATTN_BACKWARD_DV_WGSL, ATTN_HD4_VARIANTS[0], Some(&layouts.backward_v)),
            decode: attn_pipeline(device, "Attn Decode", CAUSAL_ATTN_DECODE_WGSL, ATTN_HD4_VARIANTS[0], Some(&layouts.decode)),
        };

        (narrow, widest)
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
        Ok(ElementwisePipelines {
            rope: engine.create_compute_pipeline("RoPE", ROPE_WGSL, "main")?,
            rope_at: engine.create_compute_pipeline("RoPE At Position", ROPE_AT_WGSL, "main")?,
            kv_append: engine.create_compute_pipeline("KV Cache Append", KV_APPEND_WGSL, "main")?,
            swiglu_forward: engine.create_compute_pipeline("SwiGLU Forward", SWIGLU_FORWARD_WGSL, "main")?,
            swiglu_backward: engine.create_compute_pipeline("SwiGLU Backward", SWIGLU_BACKWARD_WGSL, "main")?,
            cross_entropy: engine.create_compute_pipeline("CrossEntropy", CROSS_ENTROPY_WGSL, "main")?,
            add_tensors: engine.create_compute_pipeline("Add Tensors", ADD_TENSORS_WGSL, "main")?,
            grad_sqnorm: engine.create_compute_pipeline("Grad SqNorm", GRAD_SQNORM_WGSL, "main")?,
            mix_axpby: engine.create_compute_pipeline("Mix AXPBY", MIX_AXPBY_WGSL, "main")?,
            mix_dot: engine.create_compute_pipeline("Mix Dot", MIX_DOT_WGSL, "main")?,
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
        let (attn_narrow, attn) = Self::attn_pipelines(engine);
        let optim = Self::optim_pipelines(engine)?;
        let elementwise = Self::elementwise_pipelines(engine)?;

        Ok(Self {
            gemm_forward_pipeline: gemm.forward,
            gemm_forward_v3_pipeline: gemm.forward_v3,
            gemm_backward_a_pipeline: gemm.backward_a,
            gemm_backward_b_pipeline: gemm.backward_b,
            gemm_backward_a_v3_pipeline: gemm.backward_a_v3,
            gemm_backward_b_v3_pipeline: gemm.backward_b_v3,
            embedding_forward_pipeline: embed.forward,
            embedding_backward_pipeline: embed.backward,
            rmsnorm_forward_pipeline: norm.forward,
            rmsnorm_backward_pipeline: norm.backward,
            rope_pipeline: elementwise.rope,
            swiglu_forward_pipeline: elementwise.swiglu_forward,
            swiglu_backward_pipeline: elementwise.swiglu_backward,
            cross_entropy_forward_backward_pipeline: elementwise.cross_entropy,
            adamw_pipeline: optim.adamw,
            add_tensors_pipeline: elementwise.add_tensors,
            attn_forward_pipeline: attn.forward,
            attn_backward_dq_pipeline: attn.backward_dq,
            attn_backward_dk_pipeline: attn.backward_dk,
            attn_backward_dv_pipeline: attn.backward_dv,
            attn_decode_pipeline: attn.decode,
            attn_narrow,
            qk_norm_forward_pipeline: norm.qk_forward,
            qk_norm_backward_pipeline: norm.qk_backward,
            grad_sqnorm_pipeline: elementwise.grad_sqnorm,
            column_sum_pipeline: norm.column_sum,
            muon_momentum_pipeline: optim.muon_momentum,
            scale_by_inv_norm_pipeline: optim.scale_by_inv_norm,
            axpby_pipeline: optim.axpby,
            mix_axpby_pipeline: elementwise.mix_axpby,
            mix_dot_pipeline: elementwise.mix_dot,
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
