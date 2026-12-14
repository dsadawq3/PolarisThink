//! Loss kernels: the fused cross-entropy that terminates the LM head, and the global gradient
//! sq-norm reduction the optimizers take their clip factor from.
//!
//! Memory layout: `logits[batch_seq x vocab_size]` row-major f32, `targets[batch_seq]` u32
//! token ids, `d_logits` the same shape as `logits`, `loss_out[1]` an f32 kept as
//! `atomic<u32>` because every row adds into it. One 64-lane workgroup per row: row max, then
//! the sum of `exp`, then the gradient `(p - onehot) / batch_seq`. Dividing each row by
//! `batch_seq` makes the atomic sum over rows the mean loss, so the kernel both writes the loss
//! scalar and the gradient in one pass and `loss_out` must be zero before it runs (the
//! training prologue and `loss_only` clear it).
//!
//! The row is walked with a stride of 64, so `vocab_size` need not be a multiple of 64; it is
//! a multiple of 4 only because the LM head GEMM reads it as vec4.
//!
//! # Two cross-entropy kernels
//!
//! `CROSS_ENTROPY_REGISTER_WGSL` reads the row from DRAM once and keeps it in registers: the
//! max, the sum of `exp` and the gradient all come from the same `VC` values per lane, where
//! `VC * 64 >= vocab_size`. `V1` in the profile read the row three times (max, sum, gradient)
//! and moved 134 MB for the 33.5 MB matrix. The value order inside a lane is the same in both
//! (`i = lane + j * 64`, `j` ascending) and so is the LDS tree, so the two kernels produce bit
//! identical `d_logits` and loss — `cross_entropy_register_kernel_is_bit_identical` holds them
//! to that.
//!
//! A row of `64 * VC` floats is the whole point, so the variant is compiled for a fixed `VC`
//! (`CE_VC_VARIANTS`) and a vocabulary wider than every variant falls back to
//! `CROSS_ENTROPY_WGSL`, the streaming kernel. At `vocab_size = 2048` the register variant
//! holds 32 floats per lane; the streaming kernel exists for the tables that would need more
//! registers than a lane has.
//!
//! `GRAD_SQNORM_WGSL` reads `grad` as `array<vec4<f32>>` with `count_vec4 = elements / 4`, so
//! every tensor it scans is padded to a multiple of 4 floats. It runs a fixed `SQNORM_GROUPS`
//! grid with a grid-stride loop, so only that many CAS updates contend on the shared scalar.

/// Cross-Entropy Loss & Fused Softmax Gradient, streaming form: walks the row three times
/// (max, sum, gradient) and is what a vocabulary wider than every `CE_VC_VARIANTS` entry runs.
pub(crate) const CROSS_ENTROPY_WGSL: &str = r#"
struct Uniforms {
    batch_seq: u32,
    vocab_size: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> d_logits: array<f32>;
@group(0) @binding(4) var<storage, read_write> loss_out: array<atomic<u32>>;

var<workgroup> lds_val: array<f32, 64>;

fn atomic_add_float(val: f32) {
    var old_u = atomicLoad(&loss_out[0]);
    loop {
        let old_f = bitcast<f32>(old_u);
        let new_f = old_f + val;
        let new_u = bitcast<u32>(new_f);
        let res = atomicCompareExchangeWeak(&loss_out[0], old_u, new_u);
        if (res.exchanged) {
            break;
        }
        old_u = res.old_value;
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let row = group_id.x;
    if (row >= u.batch_seq) {
        return;
    }

    let lane = local_id.x;
    let target_idx = targets[row];

    var local_max: f32 = -1e30;
    for (var i = lane; i < u.vocab_size; i = i + 64u) {
        local_max = max(local_max, logits[row * u.vocab_size + i]);
    }
    lds_val[lane] = local_max;
    workgroupBarrier();

    if (lane < 8u) {
        let base = lane * 8u;
        var m: f32 = -1e30;
        for (var j = 0u; j < 8u; j = j + 1u) {
            m = max(m, lds_val[base + j]);
        }
        lds_val[lane] = m;
    }
    workgroupBarrier();

    let max_val = max(max(max(lds_val[0], lds_val[1]), max(lds_val[2], lds_val[3])), max(max(lds_val[4], lds_val[5]), max(lds_val[6], lds_val[7])));

    var local_sum_exp: f32 = 0.0;
    for (var i = lane; i < u.vocab_size; i = i + 64u) {
        local_sum_exp = local_sum_exp + exp(logits[row * u.vocab_size + i] - max_val);
    }
    lds_val[lane] = local_sum_exp;
    workgroupBarrier();

    if (lane < 8u) {
        let base = lane * 8u;
        var s: f32 = 0.0;
        for (var j = 0u; j < 8u; j = j + 1u) {
            s = s + lds_val[base + j];
        }
        lds_val[lane] = s;
    }
    workgroupBarrier();

    let sum_exp = lds_val[0] + lds_val[1] + lds_val[2] + lds_val[3] + lds_val[4] + lds_val[5] + lds_val[6] + lds_val[7];
    let inv_sum_exp = 1.0 / sum_exp;

    if (lane == 0u) {
        let target_logit = logits[row * u.vocab_size + target_idx];
        let loss = (log(sum_exp) + max_val) - target_logit;
        let norm_loss = loss / f32(u.batch_seq);
        atomic_add_float(norm_loss);
    }

    let norm_factor = 1.0 / f32(u.batch_seq);
    for (var i = lane; i < u.vocab_size; i = i + 64u) {
        let prob = exp(logits[row * u.vocab_size + i] - max_val) * inv_sum_exp;
        let is_target = select(0.0, 1.0, i == target_idx);
        d_logits[row * u.vocab_size + i] = (prob - is_target) * norm_factor;
    }
}
"#;

/// The token the registry replaces with the variant's values per lane. It sizes the register
/// row and the three walks over it, so it has to be a const-expression of the module — same
/// reason as `ATTN_HD4_MARKER`, see the module docs of `registry.rs`.
pub(crate) const CE_VC_MARKER: &str = "@VC@";

/// Cross-Entropy Loss & Fused Softmax Gradient, one read of the row: the logits are loaded
/// into `VC` registers per lane, and the max, the sum of `exp` and the gradient `(p - onehot)`
/// are all taken from them. Bit-identical to `CROSS_ENTROPY_WGSL`: the per-lane index order and
/// the 8-wide LDS tree are unchanged, only the two extra reads of the row are gone.
pub(crate) const CROSS_ENTROPY_REGISTER_WGSL: &str = r#"
struct Uniforms {
    batch_seq: u32,
    vocab_size: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> d_logits: array<f32>;
@group(0) @binding(4) var<storage, read_write> loss_out: array<atomic<u32>>;

// The row this lane walks: `VC` logits, `lane + j * 64` for j in 0..VC.
const VC: u32 = @VC@;

var<workgroup> lds_val: array<f32, 64>;

fn atomic_add_float(val: f32) {
    var old_u = atomicLoad(&loss_out[0]);
    loop {
        let old_f = bitcast<f32>(old_u);
        let new_f = old_f + val;
        let new_u = bitcast<u32>(new_f);
        let res = atomicCompareExchangeWeak(&loss_out[0], old_u, new_u);
        if (res.exchanged) {
            break;
        }
        old_u = res.old_value;
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let row = group_id.x;
    if (row >= u.batch_seq) {
        return;
    }

    let lane = local_id.x;
    let target_idx = targets[row];
    let row_base = row * u.vocab_size;

    // The only read of the row. A lane past the end of a short row holds -1e30, which the max
    // ignores and the sum contributes nothing for, so the tail costs no branch.
    var vals: array<f32, VC>;
    var local_max: f32 = -1e30;
    for (var j = 0u; j < VC; j = j + 1u) {
        let i = lane + j * 64u;
        let v = select(-1e30, logits[row_base + i], i < u.vocab_size);
        vals[j] = v;
        local_max = max(local_max, v);
    }
    lds_val[lane] = local_max;
    workgroupBarrier();

    if (lane < 8u) {
        let base = lane * 8u;
        var m: f32 = -1e30;
        for (var j = 0u; j < 8u; j = j + 1u) {
            m = max(m, lds_val[base + j]);
        }
        lds_val[lane] = m;
    }
    workgroupBarrier();

    let max_val = max(max(max(lds_val[0], lds_val[1]), max(lds_val[2], lds_val[3])), max(max(lds_val[4], lds_val[5]), max(lds_val[6], lds_val[7])));

    var local_sum_exp: f32 = 0.0;
    for (var j = 0u; j < VC; j = j + 1u) {
        let i = lane + j * 64u;
        local_sum_exp = local_sum_exp + select(0.0, exp(vals[j] - max_val), i < u.vocab_size);
    }
    lds_val[lane] = local_sum_exp;
    workgroupBarrier();

    if (lane < 8u) {
        let base = lane * 8u;
        var s: f32 = 0.0;
        for (var j = 0u; j < 8u; j = j + 1u) {
            s = s + lds_val[base + j];
        }
        lds_val[lane] = s;
    }
    workgroupBarrier();

    let sum_exp = lds_val[0] + lds_val[1] + lds_val[2] + lds_val[3] + lds_val[4] + lds_val[5] + lds_val[6] + lds_val[7];
    let inv_sum_exp = 1.0 / sum_exp;

    if (lane == 0u) {
        let target_logit = logits[row_base + target_idx];
        let loss = (log(sum_exp) + max_val) - target_logit;
        let norm_loss = loss / f32(u.batch_seq);
        atomic_add_float(norm_loss);
    }

    let norm_factor = 1.0 / f32(u.batch_seq);
    for (var j = 0u; j < VC; j = j + 1u) {
        let i = lane + j * 64u;
        if (i < u.vocab_size) {
            let prob = exp(vals[j] - max_val) * inv_sum_exp;
            let is_target = select(0.0, 1.0, i == target_idx);
            d_logits[row_base + i] = (prob - is_target) * norm_factor;
        }
    }
}
"#;

/// Sum of squares of a gradient tensor, accumulated into a single global scalar
/// (all parameters add into the same scalar, giving the global grad norm squared).
///
/// Grid-stride over `count_vec4` vectors with a fixed `SQNORM_GROUPS` grid, two vectors per lane
/// per iteration: the two loads are independent, so a lane keeps 32 bytes in flight instead of
/// 16, and the 2x2 KiB a wave holds is what puts the pass within reach of the card's DRAM
/// bandwidth — at one vector per lane it measured 48 GB/s of the 208 GB/s a residual add
/// reaches. The reduction is the same two-stage 8-lane fold the RMSNorm forward uses instead of
/// a six-step tree, so a workgroup spends two barriers on it instead of seven.
pub(crate) const GRAD_SQNORM_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> grad: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> sq_sum: array<atomic<u32>>;

var<workgroup> lds: array<f32, 64>;

fn atomic_add_float(val: f32) {
    var old_u = atomicLoad(&sq_sum[0]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&sq_sum[0], old_u, new_u);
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
    // Grid-stride over the tensor with a fixed, small number of workgroups, so only
    // SQNORM_GROUPS CAS updates per tensor contend on the shared scalar. The block test is
    // uniform across the workgroup on purpose (it must be, to return before the barrier): a
    // 512-float gain covers one block, so 71 of the 72 workgroups retire without a CAS.
    let lane = local_id.x;
    let count = u.count_vec4;
    let block = group_id.x * 128u;
    if (block >= count) {
        return;
    }
    let step = num_groups.x * 128u;
    var s: f32 = 0.0;
    for (var b = block + lane; b < count; b = b + step) {
        let g0 = grad[b];
        var t = dot(g0, g0);
        let b1 = b + 64u;
        if (b1 < count) {
            let g1 = grad[b1];
            t = t + dot(g1, g1);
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
        atomic_add_float(lds[0] + lds[1] + lds[2] + lds[3] + lds[4] + lds[5] + lds[6] + lds[7]);
    }
}
"#;
