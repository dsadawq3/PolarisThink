//! Polaris Causal Self-Attention Shaders (FlashAttention-style)
//! Fused QKV layout: Q, K, V are stored contiguously in a single buffer with stride 3*D.
//! No [S, S] score matrix is ever materialized: the forward pass keeps an online softmax
//! per query and saves only its log-sum-exp; the backward passes recompute the
//! probabilities from it. Every kernel uses 64 threads = 64 query (or key) rows,
//! streams the other side through LDS in tiles of 32 rows, and keeps its own row
//! vectors in registers as HD4 x vec4 (so head_dim must be <= 64 and divisible by 4).
//! Each thread owns its output rows, so there are no atomics and results are deterministic.
//!
//! # HD4
//!
//! `HD4` is the head width in vec4 units, `head_dim / 4`, and it sizes every register row and
//! every LDS tile, so it must be a constant of the module. Each shader says
//! `const HD4: u32 = HD4_LANES;` and `HD4_LANES` is a placeholder: `registry::specialise_attn`
//! replaces it with the width of the pipeline being compiled. That is not the nicer
//! `override HD4: u32 = 16u` with a pipeline constant because naga 22 evaluates an array length
//! as a const-expression only (`front/wgsl/lower/mod.rs`, `array_size`) and its constant
//! evaluator rejects `Expression::Override` in that position, so an override could bound the
//! loops but not the arrays, which is exactly the padding this specialisation removes.
//!
//! The three kernels at the bottom of the file (`ROPE_AT_WGSL`, `KV_APPEND_WGSL`,
//! `CAUSAL_ATTN_DECODE_WGSL`) are the incremental-decoding family: one query row, keys and
//! values in a per-layer cache instead of a `[batch_seq, ...]` buffer. They live here because
//! they are the same attention at a different shape, and they keep the same arithmetic order so
//! a cached answer equals the full-context answer bit for bit.
//!
//! A model whose `head_dim / 4` is below the compiled width simply leaves the tail lanes at
//! zero, as every kernel did when the width was fixed at 16: the removed terms are
//! `fma(0, 0, acc)` and add nothing, so the accumulation order of the live lanes does not change
//! and the result is the same sum it was before (an exact zero is the only value whose sign the
//! removed `+ 0.0` could have touched, and it never enters a lane that is written out).

/// Placeholder for the compiled head width in the shader templates below. Every attention shader
/// is passed through `kernels::registry::specialise_attn` before it reaches the device, which
/// replaces this token with the width of the variant being compiled.
pub const ATTN_HD4_MARKER: &str = "HD4_LANES";

/// Forward: Out = softmax(Q K^T * scale + causal mask) V, LSE = log-sum-exp per query row
pub const CAUSAL_ATTN_FORWARD_WGSL: &str = r#"
struct AttnUniforms {
    batch_size: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: AttnUniforms;
@group(0) @binding(1) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> LSE: array<f32>;

// Filled in by `registry::specialise_attn`: the head width in vec4 units (see the module docs).
const HD4: u32 = HD4_LANES;

const TILE: u32 = 32u;
var<workgroup> k_tile: array<array<vec4<f32>, HD4>, TILE>;
var<workgroup> v_tile: array<array<vec4<f32>, HD4>, TILE>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let lane = local_id.x;
    let head_batch = group_id.y;
    let head_idx = head_batch % u.num_heads;
    let b_idx = head_batch / u.num_heads;
    let hd4 = u.head_dim / 4u;
    let hidden4 = u.num_heads * hd4;
    let stride4 = 3u * hidden4;
    let row_base = b_idx * u.seq_len;

    let block_start = group_id.x * 64u;
    let q_pos = block_start + lane;
    let q_valid = q_pos < u.seq_len;

    var q: array<vec4<f32>, HD4>;
    var acc: array<vec4<f32>, HD4>;
    for (var i = 0u; i < HD4; i = i + 1u) {
        acc[i] = vec4<f32>(0.0);
        q[i] = vec4<f32>(0.0);
        if (q_valid && i < hd4) {
            q[i] = QKV[(row_base + q_pos) * stride4 + head_idx * hd4 + i] * u.scale;
        }
    }

    var m: f32 = -1e30;
    var l: f32 = 0.0;
    let block_end = min(block_start + 64u, u.seq_len);

    for (var t0 = 0u; t0 < block_end; t0 = t0 + TILE) {
        workgroupBarrier();
        // 32 staged rows x HD4 lanes, covered by 64 lanes in HD4 / 2 rounds.
        for (var r = 0u; r < (TILE * HD4) / 64u; r = r + 1u) {
            let idx = lane + r * 64u;
            let kk = idx / HD4;
            let c = idx % HD4;
            let key = t0 + kk;
            var kv = vec4<f32>(0.0);
            var vv = vec4<f32>(0.0);
            if (key < u.seq_len && c < hd4) {
                let base = (row_base + key) * stride4 + head_idx * hd4 + c;
                kv = QKV[base + hidden4];
                vv = QKV[base + 2u * hidden4];
            }
            k_tile[kk][c] = kv;
            v_tile[kk][c] = vv;
        }
        workgroupBarrier();

        // keys t0 .. min(t0 + TILE, q_pos + 1) are visible to this query
        var n = 0u;
        if (q_valid && q_pos >= t0) {
            n = min(TILE, q_pos - t0 + 1u);
        }
        for (var jj = 0u; jj < n; jj = jj + 1u) {
            var sv = vec4<f32>(0.0);
            for (var i = 0u; i < HD4; i = i + 1u) {
                sv = fma(q[i], k_tile[jj][i], sv);
            }
            let s = sv.x + sv.y + sv.z + sv.w;
            if (s > m) {
                let corr = exp(m - s);
                l = l * corr;
                for (var i = 0u; i < HD4; i = i + 1u) {
                    acc[i] = acc[i] * corr;
                }
                m = s;
            }
            let p = exp(s - m);
            l = l + p;
            for (var i = 0u; i < HD4; i = i + 1u) {
                acc[i] = fma(vec4<f32>(p), v_tile[jj][i], acc[i]);
            }
        }
    }

    if (q_valid) {
        let inv_l = 1.0 / l;
        let out_base = (row_base + q_pos) * hidden4 + head_idx * hd4;
        for (var i = 0u; i < HD4; i = i + 1u) {
            if (i < hd4) {
                Out[out_base + i] = acc[i] * inv_l;
            }
        }
        LSE[head_batch * u.seq_len + q_pos] = m + log(l);
    }
}
"#;

/// Backward dQ (one thread per query row):
/// P = exp(S - LSE), dP = dO V^T, D = rowsum(dO * O), dS = P * (dP - D), dQ = scale * dS K
pub const CAUSAL_ATTN_BACKWARD_DQ_WGSL: &str = r#"
struct AttnUniforms {
    batch_size: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: AttnUniforms;
@group(0) @binding(1) var<storage, read> dOut: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> LSE: array<f32>;
@group(0) @binding(5) var<storage, read_write> dQKV: array<vec4<f32>>;

// Filled in by `registry::specialise_attn`: the head width in vec4 units (see the module docs).
const HD4: u32 = HD4_LANES;

const TILE: u32 = 32u;
var<workgroup> k_tile: array<array<vec4<f32>, HD4>, TILE>;
var<workgroup> v_tile: array<array<vec4<f32>, HD4>, TILE>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let lane = local_id.x;
    let head_batch = group_id.y;
    let head_idx = head_batch % u.num_heads;
    let b_idx = head_batch / u.num_heads;
    let hd4 = u.head_dim / 4u;
    let hidden4 = u.num_heads * hd4;
    let stride4 = 3u * hidden4;
    let row_base = b_idx * u.seq_len;

    let block_start = group_id.x * 64u;
    let q_pos = block_start + lane;
    let q_valid = q_pos < u.seq_len;

    var q: array<vec4<f32>, HD4>;
    var dout: array<vec4<f32>, HD4>;
    var dq: array<vec4<f32>, HD4>;
    var d_acc = vec4<f32>(0.0);
    for (var i = 0u; i < HD4; i = i + 1u) {
        q[i] = vec4<f32>(0.0);
        dout[i] = vec4<f32>(0.0);
        dq[i] = vec4<f32>(0.0);
        if (q_valid && i < hd4) {
            let o_idx = (row_base + q_pos) * hidden4 + head_idx * hd4 + i;
            q[i] = QKV[(row_base + q_pos) * stride4 + head_idx * hd4 + i] * u.scale;
            dout[i] = dOut[o_idx];
            d_acc = fma(dout[i], Out[o_idx], d_acc);
        }
    }
    let d_row = d_acc.x + d_acc.y + d_acc.z + d_acc.w;
    var lse: f32 = 0.0;
    if (q_valid) {
        lse = LSE[head_batch * u.seq_len + q_pos];
    }

    let block_end = min(block_start + 64u, u.seq_len);
    for (var t0 = 0u; t0 < block_end; t0 = t0 + TILE) {
        workgroupBarrier();
        // 32 staged rows x HD4 lanes, covered by 64 lanes in HD4 / 2 rounds.
        for (var r = 0u; r < (TILE * HD4) / 64u; r = r + 1u) {
            let idx = lane + r * 64u;
            let kk = idx / HD4;
            let c = idx % HD4;
            let key = t0 + kk;
            var kv = vec4<f32>(0.0);
            var vv = vec4<f32>(0.0);
            if (key < u.seq_len && c < hd4) {
                let base = (row_base + key) * stride4 + head_idx * hd4 + c;
                kv = QKV[base + hidden4];
                vv = QKV[base + 2u * hidden4];
            }
            k_tile[kk][c] = kv;
            v_tile[kk][c] = vv;
        }
        workgroupBarrier();

        var n = 0u;
        if (q_valid && q_pos >= t0) {
            n = min(TILE, q_pos - t0 + 1u);
        }
        for (var jj = 0u; jj < n; jj = jj + 1u) {
            var sv = vec4<f32>(0.0);
            var dpv = vec4<f32>(0.0);
            for (var i = 0u; i < HD4; i = i + 1u) {
                sv = fma(q[i], k_tile[jj][i], sv);
                dpv = fma(dout[i], v_tile[jj][i], dpv);
            }
            let p = exp(sv.x + sv.y + sv.z + sv.w - lse);
            let ds = p * (dpv.x + dpv.y + dpv.z + dpv.w - d_row);
            for (var i = 0u; i < HD4; i = i + 1u) {
                dq[i] = fma(vec4<f32>(ds), k_tile[jj][i], dq[i]);
            }
        }
    }

    if (q_valid) {
        let q_base = (row_base + q_pos) * stride4 + head_idx * hd4;
        for (var i = 0u; i < HD4; i = i + 1u) {
            if (i < hd4) {
                dQKV[q_base + i] = dq[i] * u.scale;
            }
        }
    }
}
"#;

/// Backward dK (one thread per key row): dK = scale * sum over queries q >= k of dS[q, k] Q[q]
pub const CAUSAL_ATTN_BACKWARD_DK_WGSL: &str = r#"
struct AttnUniforms {
    batch_size: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: AttnUniforms;
@group(0) @binding(1) var<storage, read> dOut: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> LSE: array<f32>;
@group(0) @binding(5) var<storage, read_write> dQKV: array<vec4<f32>>;

// Filled in by `registry::specialise_attn`: the head width in vec4 units (see the module docs).
const HD4: u32 = HD4_LANES;

const TILE: u32 = 32u;
var<workgroup> q_tile: array<array<vec4<f32>, HD4>, TILE>;
var<workgroup> do_tile: array<array<vec4<f32>, HD4>, TILE>;
var<workgroup> lse_tile: array<f32, 32>;
var<workgroup> d_tile: array<f32, 32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let lane = local_id.x;
    let head_batch = group_id.y;
    let head_idx = head_batch % u.num_heads;
    let b_idx = head_batch / u.num_heads;
    let hd4 = u.head_dim / 4u;
    let hidden4 = u.num_heads * hd4;
    let stride4 = 3u * hidden4;
    let row_base = b_idx * u.seq_len;

    let block_start = group_id.x * 64u;
    let k_pos = block_start + lane;
    let k_valid = k_pos < u.seq_len;

    var k: array<vec4<f32>, HD4>;
    var v: array<vec4<f32>, HD4>;
    var dk: array<vec4<f32>, HD4>;
    for (var i = 0u; i < HD4; i = i + 1u) {
        k[i] = vec4<f32>(0.0);
        v[i] = vec4<f32>(0.0);
        dk[i] = vec4<f32>(0.0);
        if (k_valid && i < hd4) {
            let base = (row_base + k_pos) * stride4 + head_idx * hd4 + i;
            k[i] = QKV[base + hidden4];
            v[i] = QKV[base + 2u * hidden4];
        }
    }

    // Only queries at or after the first key of this block can see it
    for (var t0 = block_start; t0 < u.seq_len; t0 = t0 + TILE) {
        workgroupBarrier();
        // 32 staged rows x HD4 lanes, covered by 64 lanes in HD4 / 2 rounds.
        for (var r = 0u; r < (TILE * HD4) / 64u; r = r + 1u) {
            let idx = lane + r * 64u;
            let qq = idx / HD4;
            let c = idx % HD4;
            let query = t0 + qq;
            var qv = vec4<f32>(0.0);
            var dov = vec4<f32>(0.0);
            if (query < u.seq_len && c < hd4) {
                qv = QKV[(row_base + query) * stride4 + head_idx * hd4 + c] * u.scale;
                dov = dOut[(row_base + query) * hidden4 + head_idx * hd4 + c];
            }
            q_tile[qq][c] = qv;
            do_tile[qq][c] = dov;
        }
        if (lane < TILE) {
            let query = t0 + lane;
            var lse = 0.0;
            var d_acc = vec4<f32>(0.0);
            if (query < u.seq_len) {
                lse = LSE[head_batch * u.seq_len + query];
                let o_base = (row_base + query) * hidden4 + head_idx * hd4;
                for (var i = 0u; i < HD4; i = i + 1u) {
                    if (i < hd4) {
                        d_acc = fma(dOut[o_base + i], Out[o_base + i], d_acc);
                    }
                }
            }
            lse_tile[lane] = lse;
            d_tile[lane] = d_acc.x + d_acc.y + d_acc.z + d_acc.w;
        }
        workgroupBarrier();

        if (k_valid) {
            var start = 0u;
            if (k_pos > t0) {
                start = k_pos - t0;
            }
            let end = min(TILE, u.seq_len - t0);
            for (var ii = start; ii < end; ii = ii + 1u) {
                var sv = vec4<f32>(0.0);
                var dpv = vec4<f32>(0.0);
                for (var i = 0u; i < HD4; i = i + 1u) {
                    sv = fma(q_tile[ii][i], k[i], sv);
                    dpv = fma(do_tile[ii][i], v[i], dpv);
                }
                let p = exp(sv.x + sv.y + sv.z + sv.w - lse_tile[ii]);
                let ds = p * (dpv.x + dpv.y + dpv.z + dpv.w - d_tile[ii]);
                // q_tile is pre-scaled, so this already includes the softmax scale
                for (var i = 0u; i < HD4; i = i + 1u) {
                    dk[i] = fma(vec4<f32>(ds), q_tile[ii][i], dk[i]);
                }
            }
        }
    }

    if (k_valid) {
        let k_base = (row_base + k_pos) * stride4 + hidden4 + head_idx * hd4;
        for (var i = 0u; i < HD4; i = i + 1u) {
            if (i < hd4) {
                dQKV[k_base + i] = dk[i];
            }
        }
    }
}
"#;

/// Backward dV (one thread per key row): dV = sum over queries q >= k of P[q, k] dO[q].
/// Separate from dK to stay within the register budget (k, v and dk would be three HD4-deep
/// vec4 arrays, 192 VGPRs at the widest head).
pub const CAUSAL_ATTN_BACKWARD_DV_WGSL: &str = r#"
struct AttnUniforms {
    batch_size: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: AttnUniforms;
@group(0) @binding(1) var<storage, read> dOut: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> LSE: array<f32>;
@group(0) @binding(4) var<storage, read_write> dQKV: array<vec4<f32>>;

// Filled in by `registry::specialise_attn`: the head width in vec4 units (see the module docs).
const HD4: u32 = HD4_LANES;

const TILE: u32 = 32u;
var<workgroup> q_tile: array<array<vec4<f32>, HD4>, TILE>;
var<workgroup> do_tile: array<array<vec4<f32>, HD4>, TILE>;
var<workgroup> lse_tile: array<f32, 32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let lane = local_id.x;
    let head_batch = group_id.y;
    let head_idx = head_batch % u.num_heads;
    let b_idx = head_batch / u.num_heads;
    let hd4 = u.head_dim / 4u;
    let hidden4 = u.num_heads * hd4;
    let stride4 = 3u * hidden4;
    let row_base = b_idx * u.seq_len;

    let block_start = group_id.x * 64u;
    let k_pos = block_start + lane;
    let k_valid = k_pos < u.seq_len;

    var k: array<vec4<f32>, HD4>;
    var dv: array<vec4<f32>, HD4>;
    for (var i = 0u; i < HD4; i = i + 1u) {
        k[i] = vec4<f32>(0.0);
        dv[i] = vec4<f32>(0.0);
        if (k_valid && i < hd4) {
            k[i] = QKV[(row_base + k_pos) * stride4 + hidden4 + head_idx * hd4 + i];
        }
    }

    for (var t0 = block_start; t0 < u.seq_len; t0 = t0 + TILE) {
        workgroupBarrier();
        // 32 staged rows x HD4 lanes, covered by 64 lanes in HD4 / 2 rounds.
        for (var r = 0u; r < (TILE * HD4) / 64u; r = r + 1u) {
            let idx = lane + r * 64u;
            let qq = idx / HD4;
            let c = idx % HD4;
            let query = t0 + qq;
            var qv = vec4<f32>(0.0);
            var dov = vec4<f32>(0.0);
            if (query < u.seq_len && c < hd4) {
                qv = QKV[(row_base + query) * stride4 + head_idx * hd4 + c] * u.scale;
                dov = dOut[(row_base + query) * hidden4 + head_idx * hd4 + c];
            }
            q_tile[qq][c] = qv;
            do_tile[qq][c] = dov;
        }
        if (lane < TILE) {
            let query = t0 + lane;
            var lse = 0.0;
            if (query < u.seq_len) {
                lse = LSE[head_batch * u.seq_len + query];
            }
            lse_tile[lane] = lse;
        }
        workgroupBarrier();

        if (k_valid) {
            var start = 0u;
            if (k_pos > t0) {
                start = k_pos - t0;
            }
            let end = min(TILE, u.seq_len - t0);
            for (var ii = start; ii < end; ii = ii + 1u) {
                var sv = vec4<f32>(0.0);
                for (var i = 0u; i < HD4; i = i + 1u) {
                    sv = fma(q_tile[ii][i], k[i], sv);
                }
                let p = exp(sv.x + sv.y + sv.z + sv.w - lse_tile[ii]);
                for (var i = 0u; i < HD4; i = i + 1u) {
                    dv[i] = fma(vec4<f32>(p), do_tile[ii][i], dv[i]);
                }
            }
        }
    }

    if (k_valid) {
        let v_base = (row_base + k_pos) * stride4 + 2u * hidden4 + head_idx * hd4;
        for (var i = 0u; i < HD4; i = i + 1u) {
            if (i < hd4) {
                dQKV[v_base + i] = dv[i];
            }
        }
    }
}
"#;

// ---------------------------------------------------------------------------------------------
// Incremental decoding (`nn/decode.rs`)
//
// The three kernels below serve one token at a time out of a KV cache, so a generated token
// costs one row of every GEMM instead of the whole context. They read and write the same fused
// QKV row the batched graph leaves behind, at the same scale, with the same instruction order as
// the batched kernels above: that is what makes the cached and the full-context forward
// bit-identical instead of merely close.
//
// All three take `DecodeUniforms`, which the decoder rewrites once per step (position and cache
// shape are the only things that change), so one uniform buffer is shared by every layer.
// ---------------------------------------------------------------------------------------------

/// RoPE at an explicit position: the same rotation as `rope::ROPE_WGSL`, on a one-row fused QKV
/// buffer. That kernel takes the position from the row index (`bs_idx % seq_len`), which is
/// always 0 for a single row, so incremental decoding needs this variant. `sign` is folded in
/// as `+1` (the decode path only ever rotates forward) and `x * 1.0 == x` exactly, so the
/// angles match the training shader bit for bit.
pub const ROPE_AT_WGSL: &str = r#"
struct DecodeUniforms {
    pos: u32,
    capacity: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: DecodeUniforms;
@group(0) @binding(1) var<storage, read_write> QKV: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let half_dim = u.head_dim / 2u;
    let total_pairs = u.num_heads * half_dim;
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= total_pairs) {
        return;
    }

    let pair_idx = tid % half_dim;
    let head_idx = tid / half_dim;

    let freq = 1.0 / pow(10000.0, f32(2u * pair_idx) / f32(u.head_dim));
    let angle = f32(u.pos) * freq;
    let cos_val = cos(angle);
    let sin_val = sin(angle);

    let hidden_dim = u.num_heads * u.head_dim;

    let q_offset = head_idx * u.head_dim + pair_idx * 2u;
    let k_offset = hidden_dim + head_idx * u.head_dim + pair_idx * 2u;

    let q0 = QKV[q_offset];
    let q1 = QKV[q_offset + 1u];
    QKV[q_offset]      = q0 * cos_val - q1 * sin_val;
    QKV[q_offset + 1u] = q0 * sin_val + q1 * cos_val;

    let k0 = QKV[k_offset];
    let k1 = QKV[k_offset + 1u];
    QKV[k_offset]      = k0 * cos_val - k1 * sin_val;
    QKV[k_offset + 1u] = k0 * sin_val + k1 * cos_val;
}
"#;

/// Append this token's K and V rows to the cache at `pos`. The fused QKV GEMM has already
/// produced both for the single row of the buffer, post-RoPE and post-QK-Norm, so this is a copy
/// of `hidden4` vec4 out of each of the two halves into `[num_heads][capacity][head_dim]`.
pub const KV_APPEND_WGSL: &str = r#"
struct DecodeUniforms {
    pos: u32,
    capacity: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: DecodeUniforms;
@group(0) @binding(1) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> K: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> V: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let hd4 = u.head_dim / 4u;
    let hidden4 = u.num_heads * hd4;
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= hidden4) {
        return;
    }

    let head = tid / hd4;
    let c = tid % hd4;
    let dst = (head * u.capacity + u.pos) * hd4 + c;

    // Row 0 of the buffer: the K half starts at `hidden4`, the V half at `2 * hidden4`.
    K[dst] = QKV[hidden4 + tid];
    V[dst] = QKV[2u * hidden4 + tid];
}
"#;

/// Decode attention: one lens per head, one query row, keys and values read from the cache.
///
/// The key loop walks `0 ..= pos` in one thread, exactly as the tile loop of
/// `CAUSAL_ATTN_FORWARD_WGSL` does for the block that holds the query, so the online-softmax
/// `m`/`l`/`acc` sequence is the same sequence of roundings. One lane per head leaves the rest
/// of the wave idle, which is the point: a second lane changing the reduction order would make
/// the cache answer differently instead of faster.
pub const CAUSAL_ATTN_DECODE_WGSL: &str = r#"
struct DecodeUniforms {
    pos: u32,
    capacity: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: DecodeUniforms;
@group(0) @binding(1) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> K: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> V: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> LSE: array<f32>;

// Filled in by `registry::specialise_attn`, exactly like the batched kernels: the head width in
// vec4 units sizes the register rows, so a narrow head does not run the padded trip count.
const HD4: u32 = HD4_LANES;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let lane = local_id.x;
    let head_idx = group_id.x * 64u + lane;
    if (head_idx >= u.num_heads) {
        return;
    }

    let hd4 = u.head_dim / 4u;
    let q_base = head_idx * hd4;
    let cache_base = head_idx * u.capacity * hd4;

    var q: array<vec4<f32>, HD4>;
    var acc: array<vec4<f32>, HD4>;
    for (var i = 0u; i < HD4; i = i + 1u) {
        acc[i] = vec4<f32>(0.0);
        q[i] = vec4<f32>(0.0);
        if (i < hd4) {
            q[i] = QKV[q_base + i] * u.scale;
        }
    }

    var m: f32 = -1e30;
    var l: f32 = 0.0;
    let n = u.pos + 1u;

    for (var key = 0u; key < n; key = key + 1u) {
        let row = cache_base + key * hd4;
        var sv = vec4<f32>(0.0);
        for (var i = 0u; i < HD4; i = i + 1u) {
            var kv = vec4<f32>(0.0);
            if (i < hd4) {
                kv = K[row + i];
            }
            sv = fma(q[i], kv, sv);
        }
        let s = sv.x + sv.y + sv.z + sv.w;
        if (s > m) {
            let corr = exp(m - s);
            l = l * corr;
            for (var i = 0u; i < HD4; i = i + 1u) {
                acc[i] = acc[i] * corr;
            }
            m = s;
        }
        let p = exp(s - m);
        l = l + p;
        for (var i = 0u; i < HD4; i = i + 1u) {
            var vv = vec4<f32>(0.0);
            if (i < hd4) {
                vv = V[row + i];
            }
            acc[i] = fma(vec4<f32>(p), vv, acc[i]);
        }
    }

    let inv_l = 1.0 / l;
    for (var i = 0u; i < HD4; i = i + 1u) {
        if (i < hd4) {
            Out[q_base + i] = acc[i] * inv_l;
        }
    }
    LSE[head_idx] = m + log(l);
}
"#;

#[cfg(test)]
mod tests {
    use crate::kernels::KernelRegistry;
    use crate::nn::AttnUniforms;
    use crate::vulkan::{GpuBuffer, VulkanEngine};
    use rand::Rng;
    use wgpu::util::DeviceExt;
    use wgpu::*;

    #[derive(Clone, Copy)]
    struct Shape {
        b: usize,
        h: usize,
        s: usize,
        hd: usize,
    }

    impl Shape {
        fn d(&self) -> usize {
            self.h * self.hd
        }
        fn q(&self, b: usize, t: usize, h: usize, i: usize) -> usize {
            (b * self.s + t) * 3 * self.d() + h * self.hd + i
        }
        fn k(&self, b: usize, t: usize, h: usize, i: usize) -> usize {
            self.q(b, t, h, i) + self.d()
        }
        fn v(&self, b: usize, t: usize, h: usize, i: usize) -> usize {
            self.q(b, t, h, i) + 2 * self.d()
        }
        fn o(&self, b: usize, t: usize, h: usize, i: usize) -> usize {
            (b * self.s + t) * self.d() + h * self.hd + i
        }
    }

    /// f64 reference: returns (context, d_qkv)
    fn cpu_attention(sh: Shape, qkv: &[f32], dout: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let scale = 1.0 / (sh.hd as f64).sqrt();
        let x = |i: usize| qkv[i] as f64;
        let mut ctx = vec![0.0f64; sh.b * sh.s * sh.d()];
        let mut dqkv = vec![0.0f64; sh.b * sh.s * 3 * sh.d()];
        for b in 0..sh.b {
            for h in 0..sh.h {
                for t in 0..sh.s {
                    let scores: Vec<f64> = (0..=t)
                        .map(|j| (0..sh.hd).map(|i| x(sh.q(b, t, h, i)) * x(sh.k(b, j, h, i))).sum::<f64>() * scale)
                        .collect();
                    let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                    let sum: f64 = exps.iter().sum();
                    let w: Vec<f64> = exps.iter().map(|e| e / sum).collect();
                    for i in 0..sh.hd {
                        ctx[sh.o(b, t, h, i)] = (0..=t).map(|j| w[j] * x(sh.v(b, j, h, i))).sum();
                    }

                    let g = |i: usize| dout[sh.o(b, t, h, i)] as f64;
                    let dw: Vec<f64> = (0..=t).map(|j| (0..sh.hd).map(|i| g(i) * x(sh.v(b, j, h, i))).sum()).collect();
                    let sum_dw_w: f64 = (0..=t).map(|j| dw[j] * w[j]).sum();
                    for j in 0..=t {
                        let ds = w[j] * (dw[j] - sum_dw_w) * scale;
                        for i in 0..sh.hd {
                            dqkv[sh.q(b, t, h, i)] += ds * x(sh.k(b, j, h, i));
                            dqkv[sh.k(b, j, h, i)] += ds * x(sh.q(b, t, h, i));
                            dqkv[sh.v(b, j, h, i)] += w[j] * g(i);
                        }
                    }
                }
            }
        }
        (ctx, dqkv)
    }

    fn bind(engine: &VulkanEngine, pipeline: &ComputePipeline, uniforms: &Buffer, bufs: &[&GpuBuffer]) -> BindGroup {
        let mut entries = vec![BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() }];
        for (i, b) in bufs.iter().enumerate() {
            entries.push(BindGroupEntry { binding: i as u32 + 1, resource: b.buffer.as_entire_binding() });
        }
        engine.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    struct GpuAttention {
        fwd: BindGroup,
        bwd_q: BindGroup,
        bwd_k: BindGroup,
        bwd_v: BindGroup,
        ctx: GpuBuffer,
        dqkv: GpuBuffer,
        grid: (u32, u32, u32),
        /// The head width the bind groups were baked for, i.e. the kernel variant to dispatch.
        hd: usize,
    }

    fn setup(engine: &VulkanEngine, kernels: &KernelRegistry, sh: Shape, qkv: &[f32], dout: &[f32], layout_from: usize) -> GpuAttention {
        let u = AttnUniforms {
            batch_size: sh.b as u32,
            seq_len: sh.s as u32,
            num_heads: sh.h as u32,
            head_dim: sh.hd as u32,
            scale: 1.0 / (sh.hd as f32).sqrt(),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&u),
            usage: BufferUsages::UNIFORM,
        });
        let qkv_b = engine.create_buffer_init("qkv", qkv);
        let dout_b = engine.create_buffer_init("dout", dout);
        // NaN-filled outputs: every element must be written by the kernels
        let ctx = engine.create_buffer_init("ctx", &vec![f32::NAN; sh.b * sh.s * sh.d()]);
        let lse = engine.create_buffer("lse", sh.b * sh.h * sh.s);
        let dqkv = engine.create_buffer_init("dqkv", &vec![f32::NAN; sh.b * sh.s * 3 * sh.d()]);

        GpuAttention {
            // Every variant of a kernel shares one bind group layout object, so a group baked
            // from another head width's pipeline binds here too; the pipeline, not the group,
            // is what follows the model's head_dim.
            fwd: bind(engine, kernels.attn_forward_pipeline_for(layout_from), &u_buf, &[&qkv_b, &ctx, &lse]),
            bwd_q: bind(engine, kernels.attn_backward_dq_pipeline_for(layout_from), &u_buf, &[&dout_b, &qkv_b, &ctx, &lse, &dqkv]),
            bwd_k: bind(engine, kernels.attn_backward_dk_pipeline_for(layout_from), &u_buf, &[&dout_b, &qkv_b, &ctx, &lse, &dqkv]),
            bwd_v: bind(engine, kernels.attn_backward_dv_pipeline_for(layout_from), &u_buf, &[&dout_b, &qkv_b, &lse, &dqkv]),
            ctx,
            dqkv,
            grid: ((sh.s as u32).div_ceil(64), (sh.b * sh.h) as u32, 1),
            hd: sh.hd,
        }
    }

    fn record_forward(kernels: &KernelRegistry, a: &GpuAttention, e: &mut CommandEncoder) {
        kernels.dispatch_prebaked(e, "attn fwd", kernels.attn_forward_pipeline_for(a.hd), &a.fwd, a.grid);
    }

    fn record_backward(kernels: &KernelRegistry, a: &GpuAttention, e: &mut CommandEncoder) {
        kernels.dispatch_prebaked(e, "attn dq", kernels.attn_backward_dq_pipeline_for(a.hd), &a.bwd_q, a.grid);
        kernels.dispatch_prebaked(e, "attn dk", kernels.attn_backward_dk_pipeline_for(a.hd), &a.bwd_k, a.grid);
        kernels.dispatch_prebaked(e, "attn dv", kernels.attn_backward_dv_pipeline_for(a.hd), &a.bwd_v, a.grid);
    }

    fn run(engine: &VulkanEngine, kernels: &KernelRegistry, a: &GpuAttention) -> (Vec<f32>, Vec<f32>) {
        let mut e = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        record_forward(kernels, a, &mut e);
        record_backward(kernels, a, &mut e);
        engine.queue.submit(std::iter::once(e.finish()));
        (
            pollster::block_on(engine.read_buffer(&a.ctx)).unwrap(),
            pollster::block_on(engine.read_buffer(&a.dqkv)).unwrap(),
        )
    }

    fn max_err(expected: &[f64], got: &[f32]) -> f64 {
        expected
            .iter()
            .zip(got)
            .map(|(&e, &g)| if g.is_nan() { f64::INFINITY } else { (e - g as f64).abs() })
            .fold(0.0, f64::max)
    }

    #[test]
    fn attention_matches_cpu_and_is_deterministic() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        // Odd lengths cover partial tiles and 150 spans three query/key blocks. The head widths
        // are both variants and the padding between them: 64 is the widest (HD4 = 16), 32 is the
        // reference model (HD4 = 8, no padding), 16 and 20 (HD4 = 4 and 5) run on the HD4 = 8
        // kernel with its tail lanes at zero, 20 also not being a power of two.
        for sh in [
            Shape { b: 2, h: 3, s: 37, hd: 16 },
            Shape { b: 1, h: 2, s: 150, hd: 64 },
            Shape { b: 2, h: 4, s: 150, hd: 32 },
            Shape { b: 1, h: 3, s: 37, hd: 20 },
        ] {
            let qkv: Vec<f32> = (0..sh.b * sh.s * 3 * sh.d()).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let dout: Vec<f32> = (0..sh.b * sh.s * sh.d()).map(|_| rng.gen_range(-1.0..1.0)).collect();

            let (ctx_ref, dqkv_ref) = cpu_attention(sh, &qkv, &dout);
            let a = setup(&engine, &kernels, sh, &qkv, &dout, sh.hd);
            let (ctx, dqkv) = run(&engine, &kernels, &a);

            let ctx_err = max_err(&ctx_ref, &ctx);
            let grad_err = max_err(&dqkv_ref, &dqkv);
            assert!(ctx_err < 1e-4, "S={} hd={}: forward max abs err {ctx_err}", sh.s, sh.hd);
            assert!(grad_err < 1e-4, "S={} hd={}: backward max abs err {grad_err}", sh.s, sh.hd);

            for _ in 0..3 {
                let (_, again) = run(&engine, &kernels, &a);
                assert!(again.iter().zip(&dqkv).all(|(x, y)| x.to_bits() == y.to_bits()), "attention backward is not deterministic");
            }

            // The same shape whose bind groups were baked from the other head width's pipeline:
            // one layout per kernel means this must bind and produce the identical bytes.
            let other = if sh.hd == 64 { 32 } else { 64 };
            let b = setup(&engine, &kernels, sh, &qkv, &dout, other);
            let (ctx_b, dqkv_b) = run(&engine, &kernels, &b);
            assert!(ctx_b.iter().zip(&ctx).all(|(x, y)| x.to_bits() == y.to_bits()), "S={} hd={}: a bind group of the hd={other} layout changed the forward", sh.s, sh.hd);
            assert!(dqkv_b.iter().zip(&dqkv).all(|(x, y)| x.to_bits() == y.to_bits()), "S={} hd={}: a bind group of the hd={other} layout changed the backward", sh.s, sh.hd);
        }
    }

    /// cargo test --release attention_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn attention_bench() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();
        let sh = Shape { b: 32, h: 4, s: 128, hd: 64 };
        let qkv: Vec<f32> = (0..sh.b * sh.s * 3 * sh.d()).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let dout: Vec<f32> = (0..sh.b * sh.s * sh.d()).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let a = setup(&engine, &kernels, sh, &qkv, &dout, sh.hd);

        let time = |f: &dyn Fn(&mut CommandEncoder)| {
            let go = |n: usize| {
                let mut e = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
                for _ in 0..n {
                    f(&mut e);
                }
                engine.queue.submit(std::iter::once(e.finish()));
                engine.device.poll(Maintain::Wait);
            };
            go(3);
            let t = std::time::Instant::now();
            go(20);
            t.elapsed().as_secs_f64() * 1000.0 / 20.0
        };
        let f_ms = time(&|e| record_forward(&kernels, &a, e));
        let b_ms = time(&|e| record_backward(&kernels, &a, e));
        let dq_ms = time(&|e| kernels.dispatch_prebaked(e, "dq", kernels.attn_backward_dq_pipeline_for(a.hd), &a.bwd_q, a.grid));
        let dk_ms = time(&|e| kernels.dispatch_prebaked(e, "dk", kernels.attn_backward_dk_pipeline_for(a.hd), &a.bwd_k, a.grid));
        let dv_ms = time(&|e| kernels.dispatch_prebaked(e, "dv", kernels.attn_backward_dv_pipeline_for(a.hd), &a.bwd_v, a.grid));
        println!("ATTN BENCH per layer: forward {f_ms:.2} ms, backward {b_ms:.2} ms (dQ {dq_ms:.2}, dK {dk_ms:.2}, dV {dv_ms:.2})");
    }
}
