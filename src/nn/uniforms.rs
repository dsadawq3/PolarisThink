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
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AttnUniforms {
    pub batch_size: u32,
    pub seq_len: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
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
pub struct MixUniforms {
    pub count_vec4: u32,
    /// index into the depth-mixing scalar table, baked once per (layer, source) pair
    pub idx: u32,
    pub _pad0: u32,
    pub _pad1: u32,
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
