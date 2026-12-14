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
//!
//! # The recipe upgrades (`ModelConfig::x0_shortcut` / `value_residual` / `logit_softcap`)
//!
//! The second family in this file serves the modded-nanogpt recipe upgrades, which keep
//! their own scalar buffer (the "recipe scalars") and read it unconstrained — no sigmoid, no
//! finalize pass, the dots accumulate into the parameter's gradient directly:
//!
//! - `X0_BLEND_WGSL` is the x0 shortcut's `in_x = l0 * in_x + l1 * x0`, one `(l0, l1)` pair
//!   per block;
//! - `VR_BLEND_WGSL`, `VR_DOT_WGSL`, `VR_BACKWARD_WGSL` and `VR_FIRST_ADD_WGSL` are the value
//!   residual's forward blend and the three reductions it needs, all addressing a fused QKV
//!   buffer's V slice through `VrUniforms`;
//! - `RECIPE_DOT_WGSL` and `RECIPE_SCALE_WGSL` are the x0 backward's two dots and its `l0`
//!   factor;
//! - `SOFTCAP_FORWARD_WGSL` and `SOFTCAP_BACKWARD_WGSL` cap the logits and scale the
//!   gradient, and carry no scalar at all.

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

// =============================================================================================
// The recipe upgrades (modded-nanogpt x0 shortcut, value residual, logit softcap): the same
// residual-stream arithmetic as the loop above, reading the recipe-scalar buffer instead of
// the loop's. Every scalar is learned directly (no sigmoid), so none of these kernels
// evaluates a chain rule and the dots accumulate into the parameter's gradient itself.
//
// The V-slice kernels address a fused `[batch_seq x 3 * hidden_dim]` QKV buffer through
// `VrUniforms`: element `e` of the slice sits at `(e / dim) * row_stride + col_base + e % dim`,
// which for QKV is `row_stride = 3 * hidden_dim`, `col_base = 2 * hidden_dim`. The same
// element index addresses the plain `rows x dim` copies (raw V, first-application scatter),
// so one uniform serves the strided and the dense operand of each node.
// =============================================================================================

/// `dst = scalars[idx0] * src + scalars[idx1] * x0`: the x0 shortcut's forward blend. `src`
/// is the application's pre-blend input (the depth-mixed stream on the first pass, the loop
/// boundary's output after it) and stays intact, because the weight's gradient dot reads it
/// against the block-input gradient after the block has run.
pub(crate) const X0_BLEND_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx0: u32,
    idx1: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> scalars: array<f32>;
@group(0) @binding(2) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> x0: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    let l0 = scalars[u.idx0];
    let l1 = scalars[u.idx1];
    dst[tid] = l0 * src[tid] + l1 * x0[tid];
}
"#;

/// `grad[idx] += <a, b>`: the gradient of one unconstrained recipe scalar, before no chain
/// rule at all. Same grid-stride + LDS reduce as `LOOP_DOT_WGSL`, one float CAS atomic per
/// group into the parameter's gradient buffer.
pub(crate) const RECIPE_DOT_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> grad: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<f32>>;

var<workgroup> lds: array<f32, 64>;

fn atomic_add_float(idx: u32, val: f32) {
    var old_u = atomicLoad(&grad[idx]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&grad[idx], old_u, new_u);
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

/// `dst = scalars[idx] * dst`, in place: the x0 backward's `l0` factor on the block-input
/// gradient, which is what turns `dL/d(in_x)` into `dL/d(src)` before the mix scatter or the
/// pass boundary continue with it.
pub(crate) const RECIPE_SCALE_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> scalars: array<f32>;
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
    dst[tid] = scalars[u.idx] * dst[tid];
}
"#;

/// The value residual's forward blend, in place on the V slice of a QKV buffer:
/// `v = scalars[idx] * v + (1 - scalars[idx]) * v_first`. The pre-blend V is copied out to
/// `v_raw` in the same pass, because the gate gradient below is the dot with the raw values
/// and the slice itself is about to hold the blend.
pub(crate) const VR_BLEND_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    rows: u32,
    dim: u32,
    row_stride: u32,
    col_base: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> scalars: array<f32>;
@group(0) @binding(2) var<storage, read_write> qkv: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_first: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> v_raw: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    let dq = u.dim / 4u;
    let row = tid / dq;
    let col = tid % dq;
    let base = row * (u.row_stride / 4u) + u.col_base / 4u + col;
    let lv = scalars[u.idx];
    let v = qkv[base];
    v_raw[tid] = v;
    qkv[base] = lv * v + (1.0 - lv) * v_first[base];
}
"#;

/// `grad[idx] += <dv, v_raw - v_first>` over a V slice: the value-residual weight's gradient.
/// `dv` is the slice of the QKV gradient (`dL/dv_blend`), `v_raw` the pre-blend copy, and
/// `v_first` the first application's slice the blend pulled towards.
pub(crate) const VR_DOT_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    rows: u32,
    dim: u32,
    row_stride: u32,
    col_base: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> grad: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> dqkv: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_raw: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> v_first: array<vec4<f32>>;

var<workgroup> lds: array<f32, 64>;

fn atomic_add_float(idx: u32, val: f32) {
    var old_u = atomicLoad(&grad[idx]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&grad[idx], old_u, new_u);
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
        let dq = u.dim / 4u;
        let row = tid / dq;
        let col = tid % dq;
        let base = row * (u.row_stride / 4u) + u.col_base / 4u + col;
        s = s + dot(dqkv[base], v_raw[tid] - v_first[base]);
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

/// The value residual's backward, one pass over the V slice: `d_qkv = lv * dv_blend` (the
/// factor the QKV backward has to read) and, in the same walk,
/// `d_v_first += (1 - lv) * dv_blend` into the plain scratch every application accumulates
/// into. The read happens before either write, so the in-place scale cannot corrupt the
/// scatter.
pub(crate) const VR_BACKWARD_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    rows: u32,
    dim: u32,
    row_stride: u32,
    col_base: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> scalars: array<f32>;
@group(0) @binding(2) var<storage, read_write> dqkv: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> d_v_first: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    let dq = u.dim / 4u;
    let row = tid / dq;
    let col = tid % dq;
    let base = row * (u.row_stride / 4u) + u.col_base / 4u + col;
    let lv = scalars[u.idx];
    let dv = dqkv[base];
    dqkv[base] = lv * dv;
    d_v_first[tid] = d_v_first[tid] + (1.0 - lv) * dv;
}
"#;

/// The first application's V gradient collects the value residual's scatter:
/// `d_qkv_v += d_v_first`, once per backward after the first application's own attention
/// backward has stored its slice. The recipe scalars carry no factor here, so the kernel does
/// not bind them at all.
pub(crate) const VR_FIRST_ADD_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    rows: u32,
    dim: u32,
    row_stride: u32,
    col_base: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> dqkv: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> d_v_first: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    let dq = u.dim / 4u;
    let row = tid / dq;
    let col = tid % dq;
    let base = row * (u.row_stride / 4u) + u.col_base / 4u + col;
    dqkv[base] = dqkv[base] + d_v_first[tid];
}
"#;

/// `logits = cap * tanh(logits / cap)`, in place: the logit softcap between the LM head and
/// the cross-entropy. Monotone, so an argmax over the capped logits is the argmax over the
/// raw ones, and at the cap the row block leaves the tanh band exactly where it entered it.
pub(crate) const SOFTCAP_FORWARD_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    cap: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> logits: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    logits[tid] = u.cap * tanh(logits[tid] / u.cap);
}
"#;

/// `d_logits *= 1 - tanh^2(logits / cap)` against the capped logits the forward left behind
/// (`tanh(z/cap) = logits / cap` there), in place, before the LM-head backward reads the
/// gradient.
pub(crate) const SOFTCAP_BACKWARD_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    cap: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> d_logits: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    let t = logits[tid] / u.cap;
    d_logits[tid] = d_logits[tid] * (1.0 - t * t);
}
"#;
