//! Optimizer kernels: AdamW, and the four Muon passes (momentum, Frobenius rescale, the
//! Newton-Schulz AXPBY term, and the final decoupled-decay update).
//!
//! Memory layout: every tensor is `array<vec4<f32>>` and `count_vec4` is its element count
//! divided by 4, so each parameter, gradient and moment buffer is padded to a multiple of 4
//! floats. All five kernels share one flat 2D dispatch mapping,
//! `tid = (group.y * 32768 + group.x) * 64 + lane`, which keeps both grid axes inside the
//! 65535 workgroup limit for any tensor this model size allocates.
//!
//! Per kernel:
//!
//! - `ADAMW_WGSL`: param, grad, m and v in the same layout, plus `grad_sq_sum[1]` read by
//!   every lane. The gradient is scaled by `min(1, max_grad_norm / (sqrt(sq) + 1e-6))`, and
//!   `max_grad_norm <= 0` disables the clip. `step` is 1-based: it drives both bias
//!   corrections, so a resumed run must restore it with the moments.
//! - `MUON_MOMENTUM_WGSL`: the clipped Nesterov momentum, `mom = beta * mom + g` written back,
//!   and `x = g + beta * mom` into the working buffer.
//! - `SCALE_BY_INV_NORM_WGSL`: `x /= ||x||_F`, with `sq_sum[0]` already reduced by
//!   `GRAD_SQNORM_WGSL`, so the two dispatches are ordered.
//! - `AXPBY_WGSL`: `y = alpha * x + beta * y`, one Newton-Schulz polynomial term per dispatch.
//! - `MUON_UPDATE_WGSL`: `param = param * (1 - lr * weight_decay) - lr * update`.

/// GPU-Resident 128-bit vec4 AdamW Optimizer with 2D Grid Mapping.
/// Gradients are scaled by min(1, max_grad_norm / global_norm) first (off when max_grad_norm <= 0).
///
/// Two vectors per lane: the four read-modify-write streams (param, m, v, grad) are independent
/// between the two, so a lane keeps twice the memory in flight, and the two bias corrections —
/// the only two `pow` calls in the kernel — are computed once for both.
pub(crate) const ADAMW_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: f32,
    max_grad_norm: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> param: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> grad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> m: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> v: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> grad_sq_sum: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lane_tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    // The two vectors a lane owns are half a tensor apart, not adjacent: consecutive lanes must
    // keep reading consecutive `vec4`, or every wave-load walks 32 bytes per lane and fetches
    // twice the bytes it uses.
    let half = (u.count_vec4 + 1u) / 2u;
    let i0 = lane_tid;
    if (i0 >= half) {
        return;
    }
    let i1 = i0 + half;

    var clip: f32 = 1.0;
    if (u.max_grad_norm > 0.0) {
        clip = min(1.0, u.max_grad_norm / (sqrt(grad_sq_sum[0]) + 1e-6));
    }

    let bc1 = 1.0 - pow(u.beta1, u.step);
    let bc2 = 1.0 - pow(u.beta2, u.step);
    let decay = 1.0 - u.lr * u.weight_decay;

    var w0 = param[i0];
    let g0 = grad[i0] * clip;
    let m0 = u.beta1 * m[i0] + (1.0 - u.beta1) * g0;
    let v0 = u.beta2 * v[i0] + (1.0 - u.beta2) * g0 * g0;
    m[i0] = m0;
    v[i0] = v0;
    w0 = w0 * decay - u.lr * ((m0 / bc1) / (sqrt(v0 / bc2) + vec4<f32>(u.eps)));
    param[i0] = w0;

    if (i1 < u.count_vec4) {
        var w1 = param[i1];
        let g1 = grad[i1] * clip;
        let m1 = u.beta1 * m[i1] + (1.0 - u.beta1) * g1;
        let v1 = u.beta2 * v[i1] + (1.0 - u.beta2) * g1 * g1;
        m[i1] = m1;
        v[i1] = v1;
        w1 = w1 * decay - u.lr * ((m1 / bc1) / (sqrt(v1 / bc2) + vec4<f32>(u.eps)));
        param[i1] = w1;
    }
}
"#;

/// Muon step 1: clipped Nesterov momentum. mom = beta * mom + g; x = g + beta * mom
pub(crate) const MUON_MOMENTUM_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    beta: f32,
    max_grad_norm: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> grad: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> grad_sq_sum: array<f32>;
@group(0) @binding(3) var<storage, read_write> mom: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> x: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    var clip: f32 = 1.0;
    if (u.max_grad_norm > 0.0) {
        clip = min(1.0, u.max_grad_norm / (sqrt(grad_sq_sum[0]) + 1e-6));
    }
    let g = grad[tid] * clip;
    let m = u.beta * mom[tid] + g;
    mom[tid] = m;
    x[tid] = g + u.beta * m;
}
"#;

/// Muon step 2: x /= ||x||_F (sum of squares precomputed by GRAD_SQNORM_WGSL)
pub(crate) const SCALE_BY_INV_NORM_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> sq_sum: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    x[tid] = x[tid] / (sqrt(sq_sum[0]) + 1e-7);
}
"#;

/// y = alpha * x + beta * y (Newton-Schulz polynomial terms)
pub(crate) const AXPBY_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    alpha: f32,
    beta: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    y[tid] = u.alpha * x[tid] + u.beta * y[tid];
}
"#;
/// Muon final step: decoupled weight decay, then w -= lr * orthogonalized update
pub(crate) const MUON_UPDATE_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    lr: f32,
    weight_decay: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> update: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> param: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    param[tid] = param[tid] * (1.0 - u.lr * u.weight_decay) - u.lr * update[tid];
}
"#;
