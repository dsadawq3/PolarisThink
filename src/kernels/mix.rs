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
/// same grid-stride + LDS reduce as GRAD_SQNORM_WGSL, two vectors per lane per iteration so a
/// lane keeps both a 32-byte load pair and two read-modify-writes in flight.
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
    let count = u.count_vec4;
    let block = group_id.x * 128u;
    if (block >= count) {
        return;
    }
    let step = num_groups.x * 128u;
    var s: f32 = 0.0;
    for (var b = block + lane; b < count; b = b + step) {
        let dv0 = din[b];
        let xv0 = x[b];
        var t = dot(dv0, xv0);
        d_src[b] = d_src[b] + a * dv0;
        let b1 = b + 64u;
        if (b1 < count) {
            let dv1 = din[b1];
            let xv1 = x[b1];
            t = t + dot(dv1, xv1);
            d_src[b1] = d_src[b1] + a * dv1;
        }
        s = s + t;
    }
    lds[lane] = s;
    workgroupBarrier();

    if (lane < 8u) {
        let at = lane * 8u;
        var t: f32 = 0.0;
        for (var j = 0u; j < 8u; j = j + 1u) {
            t = t + lds[at + j];
        }
        lds[lane] = t;
    }
    workgroupBarrier();

    if (lane == 0u) {
        atomic_add_float(u.idx, lds[0] + lds[1] + lds[2] + lds[3] + lds[4] + lds[5] + lds[6] + lds[7]);
    }
}
"#;
/// The fused forward depth mix and RMSNorm 1, one generated module per source count
/// ([`mix_norm_wgsl`]). What it removes: the unfused forward builds `mix[l]` with one
/// read-modify-write dispatch per source and then the block's first norm reads that row again,
/// so the row crosses the memory system `l + 1` times on the way in and once more on the way
/// into the norm.
///
/// One workgroup of 64 lanes per row, the RMSNorm forward's own shape: the first walk over the
/// row accumulates the weighted sources into one register per lane, stores that register to
/// `mix` and adds its square into the row's partial sum; the reduction and the second walk are
/// `RMSNORM_FORWARD_WGSL` verbatim, with `mix` read back the way the plain forward re-reads its
/// input. The arithmetic the unfused pair performed is unchanged, term for term in the same
/// order:
///
/// - the unfused path builds every component of `mix[l]` as `0 + alpha[0]*src_0 + ... +
///   alpha[l]*src_l`, one dispatch per term, ascending in `j`; the fused kernel accumulates the
///   same chain in the same order into one register, so `mix` carries the same bits (and the
///   sum of squares reads those same values, where the plain forward read them back from
///   memory);
/// - the reduction tree, `mean_sq`, `inv_rms` and the output expression are copied from the
///   forward kernel untouched, so `y` and `rsqrt` match the unfused pair bit for bit.
///
/// The kernel writes `mix[l]` although nothing in the fused graph reads it back: the buffer
/// stays meaningful for inspection, and the unfused path stays a drop-in A/B on the same bind
/// groups. The backward (`MIX_DOT_WGSL`) is untouched: it reads `d_mix[l]` and the sources, not
/// `mix[l]`.
pub(crate) fn mix_norm_wgsl(nsrc: usize) -> String {
    use std::fmt::Write as _;
    assert!(nsrc >= 1, "a layer mixes at least one source (the embedding)");

    let mut s = String::with_capacity(3 * 1024 + 96 * nsrc);
    let _ = write!(
        s,
        r#"// Generated by mix::mix_norm_wgsl: {nsrc} sources. Do not edit by hand; edit the generator.
struct Uniforms {{
    rows: u32,
    dim: u32,
    eps: f32,
    alpha_base: u32,
}};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> alpha: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> mix: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read_write> rsqrt: array<f32>;
"#
    );
    for j in 0..nsrc {
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, read> src{}: array<f32>;", 6 + j, j);
    }
    let _ = write!(
        s,
        r#"
var<workgroup> lds_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {{
    let row = group_id.x;
    if (row >= u.rows) {{
        return;
    }}

    let lane = local_id.x;
    let base = row * u.dim;
    var partial_sum: f32 = 0.0;

    for (var i = lane; i < u.dim; i = i + 64u) {{
        var acc: f32 = 0.0;
"#
    );
    for j in 0..nsrc {
        let _ = writeln!(s, "        acc = acc + alpha[u.alpha_base + {j}u] * src{j}[base + i];");
    }
    let _ = write!(
        s,
        r#"        mix[base + i] = acc;
        partial_sum = partial_sum + acc * acc;
    }}

    lds_sum[lane] = partial_sum;
    workgroupBarrier();

    if (lane < 8u) {{
        let base_lane = lane * 8u;
        var s: f32 = 0.0;
        for (var j = 0u; j < 8u; j = j + 1u) {{
            s = s + lds_sum[base_lane + j];
        }}
        lds_sum[lane] = s;
    }}
    workgroupBarrier();

    let mean_sq = (lds_sum[0] + lds_sum[1] + lds_sum[2] + lds_sum[3] + lds_sum[4] + lds_sum[5] + lds_sum[6] + lds_sum[7]) / f32(u.dim);
    let inv_rms = 1.0 / sqrt(mean_sq + u.eps);

    if (lane == 0u) {{
        rsqrt[row] = inv_rms;
    }}

    // `mix` is read a second time here, the row this workgroup just wrote, and served out of
    // cache the way `RMSNORM_FORWARD_WGSL` re-reads its input.
    for (var i = lane; i < u.dim; i = i + 64u) {{
        let val = mix[base + i];
        y[base + i] = val * inv_rms * gamma[i];
    }}
}}
"#
    );
    s
}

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
