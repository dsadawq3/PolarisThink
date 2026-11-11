//! Depth-mixing kernels and the residual add: layer `l` reads a learnable mix of every earlier
//! stream (the embedding and the outputs of blocks `0..l-1`), one dispatch per (layer, source).
//!
//! Memory layout: `x`, `y`, `din` and `d_src` are `array<vec4<f32>>` of `count_vec4` elements,
//! one vector per four residual-stream floats; `alpha` is the flat f32 table of
//! `num_layers * num_layers` scalars addressed by the `idx` baked into the uniform, so no
//! uniform is rewritten per step.
//!
//! `MIX_AXPBY_WGSL` is the forward half: `y += alpha[idx] * x`, one source per dispatch, over
//! `y` starting at zero (the forward pass clears every `mix` buffer first).
//! `MIX_DOT_WGSL` is the backward half: it scatters `d_src += alpha[idx] * din` into the
//! source's gradient and, in the same grid-stride pass, accumulates
//! `alpha_grad[idx] += dot(din, x)` through a float CAS atomic.
//!
//! Both need the buffers padded to a multiple of 4 floats. The forward launches the 2D virtual
//! grid of `dispatch_1d_safe`; the backward launches a fixed `SQNORM_GROUPS` grid and strides
//! over the tensor, so exactly that many workgroups touch the alpha gradient.
//! `ADD_TENSORS_WGSL` is the residual add `dst += src` on the same vec4 layout and is
//! registered with this family because it has the same shape rules.

/// Depth mixing pass 1: y += alpha[idx] * x. Collects one source into the mixed
/// input of a block (forward) or one source gradient (backward). The scalar lives in
/// VRAM and is addressed by a baked index, so no uniform is rewritten per step.
pub(crate) const MIX_AXPBY_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> alpha: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    y[tid] = y[tid] + alpha[u.idx] * x[tid];
}
"#;

/// Depth mixing pass 2: d_src += alpha[idx] * din, and the gradient of that scalar
/// accumulates dot(din, x). One dispatch per (layer, source) pair; the dot uses the
/// same grid-stride + LDS reduce + CAS float add as GRAD_SQNORM_WGSL.
pub(crate) const MIX_DOT_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> alpha: array<f32>;
@group(0) @binding(2) var<storage, read_write> alpha_grad: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> din: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> d_src: array<vec4<f32>>;

var<workgroup> lds: array<f32, 64>;

fn atomic_add_float(idx: u32, val: f32) {
    var old_u = atomicLoad(&alpha_grad[idx]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&alpha_grad[idx], old_u, new_u);
        if (res.exchanged) {
            break;
        }
        old_u = res.old_value;
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(num_workgroups) num_groups: vec3<u32>
) {
    let lane = local_id.x;
    let a = alpha[u.idx];
    var s: f32 = 0.0;
    for (var tid = group_id.x * 64u + lane; tid < u.count_vec4; tid = tid + num_groups.x * 64u) {
        let dv = din[tid];
        let xv = x[tid];
        s = s + dot(dv, xv);
        d_src[tid] = d_src[tid] + a * dv;
    }
    lds[lane] = s;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
            lds[lane] = lds[lane] + lds[lane + stride];
        }
        workgroupBarrier();
    }

    if (lane == 0u) {
        atomic_add_float(u.idx, lds[0]);
    }
}
"#;
/// Fast Elementwise Tensor Addition with 128-bit vec4 Memory Bursts
pub(crate) const ADD_TENSORS_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    dst[tid] = dst[tid] + src[tid];
}
"#;
