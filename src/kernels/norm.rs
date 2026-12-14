//! Normalisation kernels: RMSNorm forward and backward, the dgamma column sum that folds the
//! backward's partials, and the gain-free QK-Norm that keeps a head vector at unit RMS.
//!
//! Memory layout: rows of `dim` contiguous f32. The forward reads `x[rows x dim]` and writes
//! `y[rows x dim]` plus `rsqrt_var[rows]` (the shared 1/RMS the backward needs). The backward
//! reads `dy`, `x`, `gamma[dim]` and `rsqrt_var`, and writes `dx[rows x dim]` and
//! `dgamma_partial[groups x dim]`, one row per group of `rows_per_group` rows. `COLUMN_SUM_WGSL`
//! then reduces the partials into `dgamma[dim]`: two stages instead of a float CAS per row,
//! which serialized thousands of retries once gradients were non-zero.
//!
//! One workgroup of 64 lanes handles one row (forward) or one group of `RMSNORM_BWD_ROWS` rows
//! (backward). Shape constraints:
//!
//! - `dim <= 1024` and `dim % 4 == 0` (`ModelConfig::validate`): the backward keeps the row it is
//!   working on in four constant-indexed `vec4` registers per lane, so it needs `dim / 4 <= 4 * 64`.
//! - the forward writes `rsqrt_var` and the backward reads it, so the two dispatches must run in
//!   that order for the same rows; `rsqrt_var` is per row, not per group.
//! - QK-Norm gets one 64-lane workgroup per (token, head group) and reduces a whole head row in
//!   a single `array<f32, 64>` LDS buffer, so it needs `head_dim <= 64`. It rewrites Q and K in
//!   place inside the fused QKV buffer and saves the two RMS values per (token, head) in
//!   `rsqrt_qk[token * num_heads * 2]`. Running it after RoPE is equivalent to running it
//!   before, because a rotation preserves the vector norm, and the backward then reuses the
//!   normalised values still stored in QKV.
//!
//! # Why the backward stays scalar
//!
//! A `vec4` rewrite of the backward — lane `l` owning four adjacent columns, the `dgamma`
//! accumulator in four constant-indexed registers, an 8-lane two-stage fold instead of the
//! six-step tree — measured 0.325 -> 0.240 ms per dispatch (122 -> 156 GB/s) and is not kept.
//! It changes the summation order of `mean(dy*x*gamma)` and of `dgamma`, and this kernel writes
//! `d_attn_proj` directly (`nn/builder.rs`, `norm2_bwd`): one ulp there reaches `d_attn_context`
//! and `d_qkv`, and `nn/tests.rs::the_flag_off_step_is_the_step_from_before_the_flag` compares
//! `l0.d_qkv` bit for bit — the vec4 form moved that digest. There is no vec4 form that keeps the
//! old partition, because a lane's four adjacent columns are a different partition of the row
//! than its every-64th elements. The measurement is recorded so the trade-off is a decision, not
//! an oversight; the same experiment at 8 rows per group and the same one in `GRAD_SQNORM_WGSL`
//! at 288 groups both came out slower (`bench/small-3.log`).
//!
//! The forward is untouched arithmetically: it still walks the row with a stride of 64 in the
//! same order, so `rsqrt_var` is bit-identical.
//!
//! # QK-Norm at the head width
//!
//! Both QK-Norm kernels are templates on `HD`, the lanes one head occupies, and the registry
//! compiles them once per entry of `QK_HD_VARIANTS` (`registry.rs`). `HD` sizes the reduction:
//! the tree runs `HD / 2 .. 1` inside one head's lanes, and `64 / HD` heads share a workgroup.
//! Compiled at the widest case (`HD = 64`) with `head_dim = 32` the reference model ran two
//! heads per workgroup's worth of lanes as zeros — half the wave idle and a 6-step tree for 5
//! needed steps, measured at 59 GB/s forward and 88 backward. At `HD = 32` a workgroup
//! normalises two heads, the grid halves and the tree starts at 16.
//!
//! The arithmetic is untouched: a head's lanes hold exactly what they held before (`pos =
//! lane % HD` walks it in the same order), the tree over those lanes is the old tree with its
//! leading stride-32 step (`+= 0.0`) left out, and the RMS and the write are the same
//! expressions. `qk_norm_variants_are_bit_identical` holds the two widths to that.
//!
//! # The backward at the row width
//!
//! The backward is templated the same way, on `LANES`, the per-lane accumulator count
//! `ceil(dim / 64)` of `RMSNORM_BWD_LANES_VARIANTS` (`registry.rs`): with `dim = 192` the
//! widest instance ran 16 iterations of which 3 were live and 16 `dg` registers of which 13 were
//! dead, at 62 GB/s against the 197 the forward reaches. The narrow instance runs the same
//! three iterations in the same order and drops only the guarded no-ops, so the two agree bit
//! for bit — `rmsnorm_backward_variants_are_bit_identical` holds every width to that.

/// RMSNorm Forward
pub(crate) const RMSNORM_FORWARD_WGSL: &str = r#"
struct Uniforms {
    rows: u32,
    dim: u32,
    eps: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read_write> rsqrt_var: array<f32>;

var<workgroup> lds_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let row = group_id.x;
    if (row >= u.rows) {
        return;
    }

    let lane = local_id.x;
    let base = row * u.dim;
    var partial_sum: f32 = 0.0;

    for (var i = lane; i < u.dim; i = i + 64u) {
        let val = x[base + i];
        partial_sum = partial_sum + val * val;
    }

    lds_sum[lane] = partial_sum;
    workgroupBarrier();

    if (lane < 8u) {
        let base_lane = lane * 8u;
        var s: f32 = 0.0;
        for (var j = 0u; j < 8u; j = j + 1u) {
            s = s + lds_sum[base_lane + j];
        }
        lds_sum[lane] = s;
    }
    workgroupBarrier();

    let mean_sq = (lds_sum[0] + lds_sum[1] + lds_sum[2] + lds_sum[3] + lds_sum[4] + lds_sum[5] + lds_sum[6] + lds_sum[7]) / f32(u.dim);
    let inv_rms = 1.0 / sqrt(mean_sq + u.eps);

    if (lane == 0u) {
        rsqrt_var[row] = inv_rms;
    }

    // `x` is read a second time here and served out of L1: staging the row in workgroup memory
    // to avoid it was measured 73% *slower* (1.11 -> 1.95 ms over the eight dispatches, step 12,
    // `bench/small-2.log`), because the barrier then gates the write-back instead of letting the
    // cache hit overlap the reduction.
    for (var i = lane; i < u.dim; i = i + 64u) {
        let val = x[base + i];
        y[base + i] = val * inv_rms * gamma[i];
    }
}
"#;

/// Rows handled by one RMSNorm-backward workgroup (its dgamma partial covers these rows).
///
/// Measured twice. At 8 rows per group (512 workgroups instead of 128) both RMSNorm-backward
/// passes went 1.84 + 2.00 -> 2.13 + 2.13 ms and the dgamma column sum 0.17 -> 0.62 ms, i.e.
/// more parallelism is not what this kernel is short of. 32 stays.
pub const RMSNORM_BWD_ROWS: usize = 32;

/// Number of workgroups each GRAD_SQNORM_WGSL dispatch uses (grid-stride over the tensor).
///
/// Measured per single big tensor: 32 groups = 48 GB/s, 72 groups with two vectors per lane =
/// 78 GB/s, 288 groups with four vectors per lane = 36 GB/s. The pass ends in one CAS on a single
/// scalar per workgroup, so past 72 the contention on that address costs more than the extra
/// parallelism buys. 72 is two workgroups per compute unit.
///
/// The model-wide pass does not reach those rates and does not want more groups: over the
/// reference model's 40 parameter dispatches the Global Grad Norm pass measures ~19 GB/s
/// effective (13.8 MB in 0.71 ms), bound by the 40 pass boundaries and the CAS contention on one
/// shared scalar, not by per-dispatch parallelism — measured 72 against 144 groups, 0.71 -> 1.08 ms
/// on the pass and 1.62 -> 2.21 ms on the same-grid Depth Mix Backward dot (`bench/sqnorm-base2.log`
/// vs `bench/sqnorm-144b.log`, identical control pass). 72 stays.
pub const SQNORM_GROUPS: u32 = 72;

/// RMSNorm Backward. One workgroup handles RMSNORM_BWD_ROWS rows and writes its dgamma
/// contribution to dgamma_partial[group]; COLUMN_SUM_WGSL then adds the partials up.
/// (Accumulating dgamma with float CAS atomics from every row serialized thousands of
/// retries on the same addresses once gradients were non-zero.) Supports dim <= 1024.
///
/// The kernel is a template on [`RMSNORM_BWD_LANES_MARKER`], the per-lane accumulator count
/// `ceil(dim / 64)` the registry fills in per variant (`registry.rs`). `LANES` sizes the `dg`
/// register array and bounds all three loops over the row, which is what removes the dead
/// iterations: an iteration past the row (`i >= dim`) was a guarded no-op for `s`, for `dg` and
/// for `dx`, so dropping it leaves every live value bit-identical — same argument as the QK-Norm
/// specialisation below. The widest instance (16) is kept compiled and reachable as the fallback
/// for any `dim` up to 1024.
///
/// # Why this is the scalar form and not the vec4 one
///
/// The vec4 rewrite measured well — 0.325 -> 0.240 ms per dispatch, 122 -> 156 GB/s, lane
/// `l` owning four adjacent columns instead of every 64th — and it is not kept, because it
/// changes the summation order of `mean(dy*x*gamma)` and `dgamma`, and this pass writes
/// `d_attn_proj` directly (`nn/builder.rs`, `norm2_bwd`). One ulp there propagates to
/// `d_attn_context`, to `d_qkv` and out, and `nn/tests.rs::the_flag_off_step_is_the_step_from_before_the_flag`
/// compares `l0.d_qkv` bit for bit: the vec4 form moved that digest (`708earlier` -> see
/// `bench/small-5.log` for the failing run). The alternative, honouring the order exactly and
/// still loading vec4, is not possible — the two partitions of a row are different partitions.
///
/// What the vec4 form *did* prove is that the `dg` array is not the problem: keeping it in
/// constant-indexed registers instead made the pass 26% faster, and that cannot be separated from
/// the reordering here.
pub(crate) const RMSNORM_BACKWARD_WGSL: &str = r#"
struct Uniforms {
    rows: u32,
    dim: u32,
    eps: f32,
    rows_per_group: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> gamma: array<f32>;
@group(0) @binding(4) var<storage, read> rsqrt_var: array<f32>;
@group(0) @binding(5) var<storage, read_write> dx: array<f32>;
@group(0) @binding(6) var<storage, read_write> dgamma_partial: array<f32>;

// Per-lane accumulator count, ceil(dim / 64) for the width this instance is compiled for. It
// sizes the `dg` register array and bounds the three walks over the row, so it has to be a
// const-expression of the module — naga 22 rejects a pipeline override in that position, see the
// module docs of `registry.rs`.
const LANES: u32 = @RNBL@;

var<workgroup> lds: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let lane = local_id.x;
    let row0 = group_id.x * u.rows_per_group;
    let row_end = min(row0 + u.rows_per_group, u.rows);

    var dg: array<f32, LANES>;
    for (var k = 0u; k < LANES; k = k + 1u) {
        dg[k] = 0.0;
    }

    for (var row = row0; row < row_end; row = row + 1u) {
        let inv_rms = rsqrt_var[row];
        var s: f32 = 0.0;
        for (var k = 0u; k < LANES; k = k + 1u) {
            let i = lane + k * 64u;
            if (i < u.dim) {
                let idx = row * u.dim + i;
                let gv = dy[idx] * x[idx];
                s = s + gv * gamma[i];
                dg[k] = dg[k] + gv * inv_rms;
            }
        }

        lds[lane] = s;
        workgroupBarrier();
        for (var stride = 32u; stride > 0u; stride = stride / 2u) {
            if (lane < stride) {
                lds[lane] = lds[lane] + lds[lane + stride];
            }
            workgroupBarrier();
        }
        let mean_dy_x_gamma = lds[0] / f32(u.dim);
        workgroupBarrier();

        for (var k = 0u; k < LANES; k = k + 1u) {
            let i = lane + k * 64u;
            if (i < u.dim) {
                let idx = row * u.dim + i;
                dx[idx] = inv_rms * (dy[idx] * gamma[i] - x[idx] * (inv_rms * inv_rms) * mean_dy_x_gamma);
            }
        }
    }

    for (var k = 0u; k < LANES; k = k + 1u) {
        let i = lane + k * 64u;
        if (i < u.dim) {
            dgamma_partial[group_id.x * u.dim + i] = dg[k];
        }
    }
}
"#;

/// The token the registry replaces with the backward's per-lane accumulator count, `ceil(dim /
/// 64)`. It sizes a register array, so it has to be a const-expression of the module — naga 22
/// rejects a pipeline override in that position, see the module docs of `registry.rs`.
pub(crate) const RMSNORM_BWD_LANES_MARKER: &str = "@RNBL@";

/// out[c] = sum over r of input[r, c] (adds up per-workgroup partials, deterministic)
pub(crate) const COLUMN_SUM_WGSL: &str = r#"
struct Uniforms {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= u.cols) {
        return;
    }
    // Eight rows per iteration, added in ascending order: the sum is the same sum, and the eight
    // loads are independent, so a lane keeps eight of them in flight instead of one. The pass is
    // eight workgroups wide (one per 64 columns), one lane per column, so in-flight loads are the
    // only lever it has: at one load per lane it measured 5.4 GB/s.
    var s: f32 = 0.0;
    let rows8 = (u.rows / 8u) * 8u;
    var r: u32 = 0u;
    for (; r < rows8; r = r + 8u) {
        s = s + input[(r + 0u) * u.cols + c];
        s = s + input[(r + 1u) * u.cols + c];
        s = s + input[(r + 2u) * u.cols + c];
        s = s + input[(r + 3u) * u.cols + c];
        s = s + input[(r + 4u) * u.cols + c];
        s = s + input[(r + 5u) * u.cols + c];
        s = s + input[(r + 6u) * u.cols + c];
        s = s + input[(r + 7u) * u.cols + c];
    }
    for (; r < u.rows; r = r + 1u) {
        s = s + input[r * u.cols + c];
    }
    out[c] = s;
}
"#;

/// The token the registry replaces with the lanes one head occupies. It sizes the reduction tree
/// and the heads per workgroup, so it has to be a const-expression of the module — naga 22
/// rejects a pipeline override in a loop bound, see the module docs of `registry.rs`.
pub(crate) const QK_HD_MARKER: &str = "@QKHD@";

/// QK-Norm forward: RMS-normalizes every Q and K head vector in place inside the fused QKV
/// buffer (no learnable gain). Runs after RoPE: a rotation keeps the vector norm, so this
/// equals normalizing before RoPE, and the backward can reuse the normalized values in QKV.
/// One workgroup per (token, group of `64 / HD` heads); requires head_dim <= 64.
pub(crate) const QK_NORM_FORWARD_WGSL: &str = r#"
struct Uniforms {
    batch_seq: u32,
    num_heads: u32,
    head_dim: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> QKV: array<f32>;
@group(0) @binding(2) var<storage, read_write> rsqrt_qk: array<f32>;

// Lanes per head, and how many heads one 64-lane workgroup normalises.
const HD: u32 = @QKHD@;
const HEADS_PER_GROUP: u32 = 64u / HD;

var<workgroup> lds_q: array<f32, 64>;
var<workgroup> lds_k: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lane = local_id.x;
    let token = group_id.x;
    let head = group_id.y * HEADS_PER_GROUP + lane / HD;
    let pos = lane % HD;
    let hidden_dim = u.num_heads * u.head_dim;
    let q_idx = token * 3u * hidden_dim + head * u.head_dim + pos;
    let k_idx = q_idx + hidden_dim;
    let in_bounds = pos < u.head_dim && head < u.num_heads;

    let q = select(0.0, QKV[q_idx], in_bounds);
    let k = select(0.0, QKV[k_idx], in_bounds);
    lds_q[lane] = q * q;
    lds_k[lane] = k * k;
    workgroupBarrier();

    // One head's lanes reduce among themselves: the tree never reaches across a head boundary.
    for (var stride = HD / 2u; stride > 0u; stride = stride / 2u) {
        if (pos < stride) {
            lds_q[lane] = lds_q[lane] + lds_q[lane + stride];
            lds_k[lane] = lds_k[lane] + lds_k[lane + stride];
        }
        workgroupBarrier();
    }

    let head_base = lane - pos;
    let r_q = 1.0 / sqrt(lds_q[head_base] / f32(u.head_dim) + u.eps);
    let r_k = 1.0 / sqrt(lds_k[head_base] / f32(u.head_dim) + u.eps);

    if (in_bounds) {
        QKV[q_idx] = q * r_q;
        QKV[k_idx] = k * r_k;
    }
    if (pos == 0u && head < u.num_heads) {
        let r_base = (token * u.num_heads + head) * 2u;
        rsqrt_qk[r_base] = r_q;
        rsqrt_qk[r_base + 1u] = r_k;
    }
}
"#;

/// QK-Norm backward, in place on dQKV: dx = r * (dy - y * mean(dy * y)),
/// where y is the normalized value still stored in QKV. Same head width as the forward.
pub(crate) const QK_NORM_BACKWARD_WGSL: &str = r#"
struct Uniforms {
    batch_seq: u32,
    num_heads: u32,
    head_dim: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> QKV: array<f32>;
@group(0) @binding(2) var<storage, read> rsqrt_qk: array<f32>;
@group(0) @binding(3) var<storage, read_write> dQKV: array<f32>;

const HD: u32 = @QKHD@;
const HEADS_PER_GROUP: u32 = 64u / HD;

var<workgroup> lds_q: array<f32, 64>;
var<workgroup> lds_k: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lane = local_id.x;
    let token = group_id.x;
    let head = group_id.y * HEADS_PER_GROUP + lane / HD;
    let pos = lane % HD;
    let hidden_dim = u.num_heads * u.head_dim;
    let q_idx = token * 3u * hidden_dim + head * u.head_dim + pos;
    let k_idx = q_idx + hidden_dim;
    let in_bounds = pos < u.head_dim && head < u.num_heads;

    let yq = select(0.0, QKV[q_idx], in_bounds);
    let yk = select(0.0, QKV[k_idx], in_bounds);
    let dyq = select(0.0, dQKV[q_idx], in_bounds);
    let dyk = select(0.0, dQKV[k_idx], in_bounds);
    lds_q[lane] = dyq * yq;
    lds_k[lane] = dyk * yk;
    workgroupBarrier();

    for (var stride = HD / 2u; stride > 0u; stride = stride / 2u) {
        if (pos < stride) {
            lds_q[lane] = lds_q[lane] + lds_q[lane + stride];
            lds_k[lane] = lds_k[lane] + lds_k[lane + stride];
        }
        workgroupBarrier();
    }

    let head_base = lane - pos;
    let mean_q = lds_q[head_base] / f32(u.head_dim);
    let mean_k = lds_k[head_base] / f32(u.head_dim);

    if (in_bounds) {
        let r_base = (token * u.num_heads + head) * 2u;
        dQKV[q_idx] = rsqrt_qk[r_base] * (dyq - yq * mean_q);
        dQKV[k_idx] = rsqrt_qk[r_base + 1u] * (dyk - yk * mean_k);
    }
}
"#;
