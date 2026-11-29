//! Looped-depth kernels: the three mechanisms of `nn::loop_depth` as arithmetic on the
//! residual stream, and the two reductions their backward needs.
//!
//! The loop is *T applications of one block* with
//!
//! - per-pass residual gates `x <- x + alpha * f(x)`, `alpha = sigmoid(theta)`;
//! - input re-injection `z_t = w*e + (1-w)*h_{t-1}`, `w = sigmoid(a)`;
//! - a parameter-free RMSNorm at the loop boundary, which is `RMSNORM_*_WGSL` with an
//!   all-ones gain and therefore not a kernel of its own.
//!
//! # One scalar buffer, no rebinding
//!
//! Every scalar the loop owns lives in one f32 buffer in logit space: the injection logit,
//! then `(theta_attn, theta_ff)` per gated pass. The kernels below read it directly and
//! evaluate `sigmoid` themselves, so a step never rewrites a uniform and the graph is baked
//! once — the same rule `MIX_AXPBY_WGSL` follows for the depth-mixing taps. The index is a
//! baked uniform field. `LOOP_GATE_FINALIZE_WGSL` is the one exception in the other direction:
//! it turns the raw `dL/dalpha` accumulations into `dL/dtheta` in the parameter's gradient
//! buffer, because the optimizer reads that buffer and knows nothing about the chain rule.
//!
//! # Modes
//!
//! `LOOP_SCALED_ADD_WGSL` and `LOOP_SCALE_WGSL` both take a mode instead of a sign, so the
//! backward's three different multipliers cost one pipeline each rather than three:
//!
//! | mode | scalar |
//! |---|---|
//! | 0 | `sigmoid(x[idx])` — a gate `alpha`, or the injection weight `w` |
//! | 1 | `1 - sigmoid(x[idx])` — the `(1 - w)` the blend hands to the previous pass |
//! | 2 | `1.0` — a plain copy, used when the loop ends without a boundary norm |
//!
//! # What is bit-identical to the dense chain
//!
//! `count = 1` never dispatches any of this file: the first pass runs the same
//! `add_tensors` residual and the same graph it ran before the loop existed, so a dense run
//! is not "close to" its old self, it is the same command stream.

/// `dst = a + k * b` with `k` from the loop-scalar buffer: the gated residual of a pass, and
/// the plain residual at `mode = 2`.
///
/// `dst` must be distinct from both inputs: the sum is written element by element and the
/// caller binds the block's own residual buffer here, never the projection it is summing.
pub(crate) const LOOP_SCALED_ADD_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    mode: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> loop_scalars: array<f32>;
@group(0) @binding(2) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4<f32>>;

fn multiplier() -> f32 {
    if (u.mode == 2u) {
        return 1.0;
    }
    let s = 1.0 / (1.0 + exp(-loop_scalars[u.idx]));
    if (u.mode == 1u) {
        return 1.0 - s;
    }
    return s;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    let k = multiplier();
    dst[tid] = a[tid] + k * b[tid];
}
"#;

/// `z = w * e + (1 - w) * h`, `w = sigmoid(x[idx])`: the input re-injection of a looped pass.
///
/// The expression is the reference's `blend` verbatim (`w * e + (1-w) * h`), evaluated in that
/// order so the two implementations round the same way.
pub(crate) const LOOP_BLEND_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> loop_scalars: array<f32>;
@group(0) @binding(2) var<storage, read> e: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> h: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> z: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    let w = 1.0 / (1.0 + exp(-loop_scalars[u.idx]));
    z[tid] = w * e[tid] + (1.0 - w) * h[tid];
}
"#;

/// `dst = k * src` with `k` from the loop-scalar buffer and the same three modes: the backward's
/// `d_down = alpha_ff * d_out`, `d_proj = alpha_attn * d_x_mid`, `(1 - w) * dz` on the way to
/// the previous pass, and the identity copy when the loop has no boundary norm.
pub(crate) const LOOP_SCALE_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    mode: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> loop_scalars: array<f32>;
@group(0) @binding(2) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    var k: f32 = 1.0;
    if (u.mode != 2u) {
        let s = 1.0 / (1.0 + exp(-loop_scalars[u.idx]));
        if (u.mode == 1u) {
            k = 1.0 - s;
        } else {
            k = s;
        }
    }
    dst[tid] = k * src[tid];
}
"#;

/// `raw[idx] += <a, b>`: the gradient of one gate with respect to its own weight, before the
/// chain rule through `sigmoid`. Fixed 64-group grid, grid-stride over the tensor, one atomic
/// float add per group — the shape `MIX_DOT_WGSL` already uses for the depth-mixing taps.
pub(crate) const LOOP_DOT_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> raw: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<f32>>;

var<workgroup> lds: array<f32, 64>;

fn atomic_add_float(idx: u32, val: f32) {
    var old_u = atomicLoad(&raw[idx]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&raw[idx], old_u, new_u);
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
    var s: f32 = 0.0;
    for (var tid = group_id.x * 64u + lane; tid < u.count_vec4; tid = tid + num_groups.x * 64u) {
        s = s + dot(a[tid], b[tid]);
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

/// `raw[idx] += <dz, e - h>`: `dL/dw` of the input re-injection, which is the dot product with
/// the blend's derivative `dz/dw = e - h`. Same reduction as `LOOP_DOT_WGSL`; it reads the two
/// blend inputs instead of a second gradient because the difference has to be formed before the
/// dot product, not after.
pub(crate) const LOOP_BLEND_DOT_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> raw: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> dz: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> e: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> h: array<vec4<f32>>;

var<workgroup> lds: array<f32, 64>;

fn atomic_add_float(idx: u32, val: f32) {
    var old_u = atomicLoad(&raw[idx]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&raw[idx], old_u, new_u);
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
    var s: f32 = 0.0;
    for (var tid = group_id.x * 64u + lane; tid < u.count_vec4; tid = tid + num_groups.x * 64u) {
        s = s + dot(dz[tid], e[tid] - h[tid]);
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

/// `grad[i] = raw[i] * a * (1 - a)` with `a = sigmoid(val[i])`: the chain rule from the gates'
/// weights to their logits, one workgroup over the whole scalar buffer.
///
/// It writes the parameter's gradient buffer, so it runs once after the last pass of the last
/// layer and before the optimizer reads that buffer.
pub(crate) const LOOP_GATE_FINALIZE_WGSL: &str = r#"
struct Uniforms {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> val: array<f32>;
@group(0) @binding(2) var<storage, read> raw: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.count) {
        return;
    }
    let a = 1.0 / (1.0 + exp(-val[i]));
    grad[i] = raw[i] * a * (1.0 - a);
}
"#;
