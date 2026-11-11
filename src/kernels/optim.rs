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
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }

    var clip: f32 = 1.0;
    if (u.max_grad_norm > 0.0) {
        clip = min(1.0, u.max_grad_norm / (sqrt(grad_sq_sum[0]) + 1e-6));
    }

    var w = param[tid];
    let g = grad[tid] * clip;

    w = w * (1.0 - u.lr * u.weight_decay);

    let m_new = u.beta1 * m[tid] + (1.0 - u.beta1) * g;
    let v_new = u.beta2 * v[tid] + (1.0 - u.beta2) * g * g;

    m[tid] = m_new;
    v[tid] = v_new;

    let bc1 = 1.0 - pow(u.beta1, u.step);
    let bc2 = 1.0 - pow(u.beta2, u.step);

    let m_hat = m_new / bc1;
    let v_hat = v_new / bc2;

    w = w - u.lr * (m_hat / (sqrt(v_hat) + vec4<f32>(u.eps)));
    param[tid] = w;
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
