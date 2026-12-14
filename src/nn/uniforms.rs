//! Uniform payloads and the two helpers that bake them into buffers.
//!
//! Every struct is `#[repr(C)]` and `Pod`, and a wgpu uniform buffer must be a multiple of 16
//! bytes: all of these are 16 or 32 bytes, and the `_pad*` fields exist for that rule and
//! nothing else. Field names match the WGSL `struct` of the shader that reads them, so the
//! payload reads the same on both sides of the pipe:
//!
//! | struct | shader |
//! |---|---|
//! | `GemmUniforms` | all six GEMM kernels (`gemm.rs`), also the Muon scratch GEMMs |
//! | `RmsNormUniforms` | `RMSNORM_FORWARD_WGSL` / `RMSNORM_BACKWARD_WGSL` (`rows_per_group` backward only) |
//! | `ColumnSumUniforms` | `COLUMN_SUM_WGSL` |
//! | `RoPEUniforms` | `ROPE_WGSL` |
//! | `AttnUniforms` | attention forward and the three backward kernels |
//! | `SwiGLUUniforms` | `SWIGLU_FORWARD_WGSL` / `SWIGLU_BACKWARD_WGSL` |
//! | `EmbeddingForwardUniforms` | `EMBEDDING_FORWARD_WGSL` |
//! | `EmbeddingBackwardUniforms` | `EMBEDDING_BACKWARD_WGSL` |
//! | `CrossEntropyUniforms` | `CROSS_ENTROPY_WGSL` |
//! | `AddTensorsUniforms` | `ADD_TENSORS_WGSL`, also the plain buffer adds in `param.rs` and `muon.rs` |
//! | `MixUniforms` | `MIX_AXPBY_WGSL` / `MIX_DOT_WGSL` |
//! | `MixNormUniforms` | the fused mix+norm of `MIX_NORM_WGSL` (`mix.rs`) |
//! | `TransposeUniforms` | `TRANSPOSE_WGSL` / `TRANSPOSE_ADD_WGSL` |
//! | `AdamWUniforms` | `ADAMW_WGSL` |
//! | `QkNormUniforms` | `QK_NORM_FORWARD_WGSL` / `QK_NORM_BACKWARD_WGSL` |
//! | `LoopUniforms` | every `LOOP_*_WGSL` that walks the residual stream (`loopops.rs`) |
//! | `LoopCountUniforms` | `LOOP_GATE_FINALIZE_WGSL` |
//! | `X0Uniforms` | `X0_BLEND_WGSL` |
//! | `RecipeUniforms` | `RECIPE_DOT_WGSL` / `RECIPE_SCALE_WGSL` |
//! | `VrUniforms` | the `VR_*_WGSL` that address a QKV buffer's V slice |
//! | `SoftcapUniforms` | `SOFTCAP_FORWARD_WGSL` / `SOFTCAP_BACKWARD_WGSL` |
//!
//! Most uniforms are uploaded once: bind groups are baked when the model is built, so anything
//! that varies per node (the depth-mixing index, the sign of a rotation) is part of the uniform
//! instead. The exception is the optimizer: `AdamWUniforms` is rewritten into its buffer before
//! every update because `lr` and `step` change with the schedule (`src/nn/optim.rs`).
//!
//! `make_bind_group` turns a flat buffer list into a bind group, binding `i` for element `i`,
//! which is why every shader's bindings are numbered from 0 without gaps.

use wgpu::util::DeviceExt;
use wgpu::*;

// =========================================================================
// POD UNIFORM STRUCTS FOR PRE-BAKED BUFFERS
// =========================================================================

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GemmUniforms {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RmsNormUniforms {
    pub rows: u32,
    pub dim: u32,
    pub eps: f32,
    /// only read by the backward kernel
    pub rows_per_group: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColumnSumUniforms {
    pub rows: u32,
    pub cols: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RoPEUniforms {
    pub batch_seq: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
    pub sign: f32,
    /// 0 = one base (10000) for every head, 1 = the per-head bases of `ROPE_WGSL`
    pub mscale: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AttnUniforms {
    pub batch_size: u32,
    pub seq_len: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
    /// keys a local head may reach back over; 0 with `mscale` off
    pub window: u32,
    /// 0 = every head sees the whole causal range, 1 = the fast half is local
    pub mscale: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SwiGLUUniforms {
    pub rows: u32,
    pub inter_dim_vec4: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EmbeddingForwardUniforms {
    pub num_tokens: u32,
    pub dim_vec4: u32,
    pub vocab_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EmbeddingBackwardUniforms {
    pub num_tokens: u32,
    pub dim: u32,
    pub vocab_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CrossEntropyUniforms {
    pub batch_seq: u32,
    pub vocab_size: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AddTensorsUniforms {
    pub count_vec4: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TransposeUniforms {
    /// rows of the source, i.e. the stride of the destination
    pub rows: u32,
    /// columns of the source, i.e. the number of destination rows
    pub cols: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MixUniforms {
    pub count_vec4: u32,
    /// index into the depth-mixing scalar table, baked once per (layer, source) pair
    pub idx: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// The fused forward depth mix and RMSNorm 1 (`mix::mix_norm_wgsl`). One dispatch per layer;
/// the layer's `nsrc` source buffers are baked as the bindings after `rsqrt`, and `alpha_base`
/// addresses the layer's first tap in the flat mixing table (`l * num_layers`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MixNormUniforms {
    pub rows: u32,
    pub dim: u32,
    pub eps: f32,
    pub alpha_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AdamWUniforms {
    pub count_vec4: u32,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step: f32,
    pub max_grad_norm: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QkNormUniforms {
    pub batch_seq: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub eps: f32,
}

/// The looped-depth kernels (`LOOP_*_WGSL`). `idx` addresses the model's one loop-scalar
/// buffer, `mode` picks which multiplier of that scalar the kernel applies (see
/// `kernels/loopops.rs`), and `count_vec4` walks the residual stream as `vec4`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LoopUniforms {
    pub count_vec4: u32,
    pub idx: u32,
    pub mode: u32,
    pub _pad: u32,
}

/// `LOOP_GATE_FINALIZE_WGSL`: how many scalars of the loop buffer to convert.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LoopCountUniforms {
    pub count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

/// `X0_BLEND_WGSL` / `RECIPE_SCALE_WGSL` (`kernels/loopops.rs`): the x0 shortcut's forward
/// blend (`dst = scalars[idx0] * dst + scalars[idx1] * x0`) and the in-place scalar
/// multiply the x0 backward needs. Both walk the residual stream as `vec4`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct X0Uniforms {
    pub count_vec4: u32,
    pub idx0: u32,
    pub idx1: u32,
    pub _pad: u32,
}

/// One plain scalar address in the recipe-scalar buffer, for the kernels that accumulate a
/// gradient (`RECIPE_DOT_WGSL`) or multiply by one scalar (`RECIPE_SCALE_WGSL`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RecipeUniforms {
    pub count_vec4: u32,
    pub idx: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// The value-residual kernels' addressing of a fused QKV buffer's V slice. A V-slice element
/// `e` of `rows` rows lives at buffer index `e / dim * row_stride + col_base + e % dim`; for
/// the real QKV layout that is `row_stride = 3 * hidden_dim`, `col_base = 2 * hidden_dim`,
/// and `dim = hidden_dim`, while the raw-V copy and the first-application scatter are plain
/// `rows x dim` streams addressed by the same element index. All four fields are baked once
/// per node; `dim`, `row_stride` and `col_base` are multiples of 4, so the kernels walk the
/// slice as `vec4`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VrUniforms {
    pub count_vec4: u32,
    pub idx: u32,
    pub rows: u32,
    pub dim: u32,
    pub row_stride: u32,
    pub col_base: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// `SOFTCAP_*_WGSL`: how many `vec4`s of the logits row block to cap, and the cap.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SoftcapUniforms {
    pub count_vec4: u32,
    pub cap: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

pub(crate) fn make_uniform_buf<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    val: &T,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(val),
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    })
}

pub(crate) fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    buffers: &[&wgpu::Buffer],
) -> BindGroup {
    let entries: Vec<BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();

    device.create_bind_group(&BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}
