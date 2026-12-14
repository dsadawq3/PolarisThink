//! Polaris Causal Self-Attention Shaders (FlashAttention-style)
//! Fused QKV layout: Q, K, V are stored contiguously in a single buffer with stride 3*D.
//! No [S, S] score matrix is ever materialized: the forward pass keeps an online softmax
//! per query and saves only its log-sum-exp; the backward passes recompute the
//! probabilities from it. Every kernel uses 64 threads = 64 query (or key) rows,
//! streams the other side through LDS in tiles of 32 rows, and keeps its own row
//! vectors in registers as HD4 x vec4 (so head_dim must be <= 64 and divisible by 4).
//! Each thread owns its output rows, so there are no atomics and results are deterministic.
//!
//! # Multi-scale attention (`ModelConfig::attention_mscale`)
//!
//! With the flag set, the heads stop sharing one view, and nothing is added to the parameter
//! count:
//!
//! - `rope::ROPE_WGSL` rotates head `h` of `H` with its own base, `10^(2 + 4h/(H-1))`, so the
//!   raw position signal runs from a fast `1e2` to a slow `1e6`. The backward is the same kernel
//!   with `sign = -1`, which is the inverse rotation *of that head's* frequency, so the spread
//!   costs nothing on the way back.
//! - The half of the heads with the fast bases attends only to the last `window` keys (the local
//!   window lives here, in the four kernels that compute the scores and their gradients); the
//!   slow half keeps the whole causal range. What falls out of the window is carried by the
//!   global heads, so no head has to reconstruct a scale it cannot see.
//!
//! The mask is applied in the forward and in dQ, dK *and* dV. dK/dV own a key and walk the
//! queries that attend to it, so there the test is on the query side (`query_end`, and the `end`
//! clamp inside the tile) instead of on the key. A mask in the forward without the same mask in
//! all three backward passes trains the gradient of a different function, which is why the CPU
//! comparison in this file runs all four kernel families for every flag combination.
//!
//! # Fused dK+dV
//!
//! dK and dV are the same walk over the same `(query, key)` pairs, and each recomputed `S`, `P`
//! and `dP` to use half of them. `CAUSAL_ATTN_BACKWARD_DKV_WGSL` computes them once and feeds
//! both accumulators, with the arithmetic and the mask of the two passes it replaces, so it
//! produces their bytes and the trainer dispatches it whenever the head width fits its register
//! budget (`head_dim <= 48`); `head_dim = 64` keeps the two dispatches. dQ stays separate: it
//! maps a thread to a query row, not a key row, so its tile loop walks the other side.
//!
//! # The dQ workgroup at 128 rows
//!
//! dQ is the pass the profile names the largest single pool left: one 64-lane wave per
//! workgroup, each lane holding one query row in registers and walking the keys serially,
//! ~519 GFLOPS (8.4% of peak) at the reference model, latency-bound the same way the fused
//! dK+dV pass above was. `CAUSAL_ATTN_BACKWARD_DQ128_WGSL` is the same pass with the workgroup
//! covering a 128-row query block: 128 threads, each lane still owning one row with the same
//! three `HD4`-deep rows in registers, so the per-wave register cost and the arithmetic are
//! unchanged and the result is the classic pass bit for bit — the key order per lane comes
//! from the per-lane `n` and `jj0` clamps, not from the block bounds, and every tile the wider
//! block adds beyond a lane's own 64-row block is cut by those clamps before it can contribute.
//! What the wider block buys is placement: a workgroup's waves always land on one SIMD, so a
//! 128-thread workgroup is two of these latency-bound waves co-resident by construction, and
//! one wave's stalls hide behind the other wave's FMAs.
//!
//! The budget says where that is possible: the rows are `12 * HD4` VGPRs per lane and both
//! waves must fit the 256-VGPR file of one SIMD, so `24 * HD4` plus the kernel's other live
//! values has to stay under 128 — that is `HD4 = 8` and nothing wider
//! ([`ATTN_DQ128_HD4_VARIANTS`], the same cliff the fused dK+dV pass sits behind). Above it
//! `attn_backward_dq128_pipeline_for` answers `None` and the trainer keeps the classic pass.
//!
//! Measured, the placement guarantee buys nothing at the reference model: the classic grid is
//! 384 workgroups over 144 SIMDs and its 96 VGPRs per wave already let two co-reside, so the
//! scheduler had the second wave on every active SIMD without it. Paired interleaved bench
//! rounds put the two structures at 1.267 against 1.262 ms per dispatch (b=16, s=256, h=6,
//! hd=32), and the profiled step at 6.89 against 7.04 ms — the wide 2.2% behind, paying for
//! its guarantee with a shared barrier (its two waves can only drift within a tile, where two
//! co-resident classic workgroups barrier independently) and an idle half during staging. The
//! classic pass stays the default (`ATTN_DQ128_DEFAULT`); the variant stays compiled, tested
//! and reachable behind `POLARIS_ATTN_DQ128=1`, because the verdict is a measurement at one
//! shape, not a law.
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
    // Keys a local head may still reach back over; read only when `mscale` is 1.
    window: u32,
    // 0: every head sees the whole causal range. 1: the fast half of the heads is local.
    mscale: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: AttnUniforms;
@group(0) @binding(1) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> LSE: array<f32>;

// Filled in by `registry::specialise_attn`: the head width in vec4 units (see the module docs).
const HD4: u32 = HD4_LANES;

const TILE: u32 = 8u;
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

    // Multi-scale attention: the fast-rotation half of the heads (`nn::config` says why that is
    // the half below `num_heads / 2`) may only see the last `window` keys, so order and immediate
    // syntax stay with them while the other half carries everything older. With the flag off
    // `window_start` is 0 and every loop below runs the trip count it ran before.
    var window_start = 0u;
    if (u.mscale != 0u && head_idx * 2u < u.num_heads && q_pos + 1u > u.window) {
        window_start = q_pos + 1u - u.window;
    }

    // The tile loop is workgroup-wide — every lane stages the same tile through LDS between two
    // barriers — so its bounds may only depend on the block, never on the lane. `block_start` is
    // the block's first query, and no query in the block can see a key below its own
    // `q_pos + 1 - window`, so the block's own first query bounds the tiles from below.
    let block_end = min(block_start + 64u, u.seq_len);
    var tile_start = 0u;
    if (u.mscale != 0u && head_idx * 2u < u.num_heads && block_start + 1u > u.window) {
        tile_start = ((block_start + 1u - u.window) / TILE) * TILE;
    }
    for (var t0 = tile_start; t0 < block_end; t0 = t0 + TILE) {
        workgroupBarrier();
        // TILE staged rows x HD4 lanes, covered by 64 lanes in (TILE * HD4) / 64 rounds.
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

        // keys t0 .. min(t0 + TILE, q_pos + 1) are visible to this query, less the ones a local
        // head's window has already left behind
        var n = 0u;
        if (q_valid && q_pos >= t0) {
            n = min(TILE, q_pos - t0 + 1u);
        }
        var jj0 = 0u;
        if (window_start > t0) {
            jj0 = window_start - t0;
        }
        for (var jj = jj0; jj < n; jj = jj + 1u) {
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
///
/// The 128-row workgroup variant of this pass is `CAUSAL_ATTN_BACKWARD_DQ128_WGSL` below; it
/// computes the same bytes and exists for the occupancy its two waves buy, not new arithmetic.
pub const CAUSAL_ATTN_BACKWARD_DQ_WGSL: &str = r#"
struct AttnUniforms {
    batch_size: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    // Keys a local head may still reach back over; read only when `mscale` is 1.
    window: u32,
    // 0: every head sees the whole causal range. 1: the fast half of the heads is local.
    mscale: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: AttnUniforms;
@group(0) @binding(1) var<storage, read> dOut: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> LSE: array<f32>;
@group(0) @binding(5) var<storage, read_write> dQKV: array<vec4<f32>>;

// Filled in by `registry::specialise_attn`: the head width in vec4 units (see the module docs).
const HD4: u32 = HD4_LANES;

const TILE: u32 = 8u;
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

    // The same window as the forward pass: a head that was evaluated local has a local gradient,
    // otherwise dQ would be the gradient of a function the forward never computed.
    var window_start = 0u;
    if (u.mscale != 0u && head_idx * 2u < u.num_heads && q_pos + 1u > u.window) {
        window_start = q_pos + 1u - u.window;
    }

    let block_end = min(block_start + 64u, u.seq_len);
    var tile_start = 0u;
    if (u.mscale != 0u && head_idx * 2u < u.num_heads && block_start + 1u > u.window) {
        tile_start = ((block_start + 1u - u.window) / TILE) * TILE;
    }
    for (var t0 = tile_start; t0 < block_end; t0 = t0 + TILE) {
        workgroupBarrier();
        // TILE staged rows x HD4 lanes, covered by 64 lanes in (TILE * HD4) / 64 rounds.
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
        var jj0 = 0u;
        if (window_start > t0) {
            jj0 = window_start - t0;
        }
        for (var jj = jj0; jj < n; jj = jj + 1u) {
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

/// Backward dQ at 128 threads per workgroup: the classic pass with the workgroup covering a
/// 128-row query block instead of 64. A lane's work is untouched — it still owns one query row,
/// still holds the same three `HD4`-deep rows (`q`, `dout`, `dq`) in registers, still walks the
/// same keys in the same order between the same two barriers per tile — so its result is the
/// classic pass bit for bit. What changes is the placement: a workgroup's waves always land on
/// one SIMD, so 128 threads are two of these latency-bound waves co-resident by construction,
/// where the 64-thread workgroup left a second wave on the same SIMD to the scheduler. The
/// rows cost `12 * HD4` VGPRs per lane and both waves must fit the 256-VGPR file, which holds
/// only at `HD4 = 8` (`ATTN_DQ128_HD4_VARIANTS` in `kernels::registry`); wider heads keep the
/// classic pass, the same cliff that keeps `head_dim = 64` on the dK/dV pair.
///
/// The staging loop is the one place the wider workgroup shows: `TILE * HD4` vec4s over 128
/// lanes is one guarded round where the 64-lane kernel made exact unguarded ones, and at
/// `HD4 = 8` half the workgroup idles through it. Both waves reach both barriers together,
/// which is the price of the pairing: the two waves run the same tile loop and can only fall
/// behind each other within a tile, never across one.
///
/// Measured at the reference shape (b=16, s=256, h=6, hd=32), the guarantee is free in neither
/// direction: paired interleaved bench rounds (`dq128_bench`) put the classic pass at 1.267 ms
/// and this one at 1.262, and the profiled step at 6.89 against 7.04 ms over six dispatches —
/// the pairing costs what the forced co-residency gives, because the classic grid already
/// keeps two of its 96-VGPR waves per SIMD. The classic pass stays the default; see
/// `ATTN_DQ128_DEFAULT` in `kernels::registry` for the numbers and the log paths.
pub const CAUSAL_ATTN_BACKWARD_DQ128_WGSL: &str = r#"
struct AttnUniforms {
    batch_size: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    // Keys a local head may still reach back over; read only when `mscale` is 1.
    window: u32,
    // 0: every head sees the whole causal range. 1: the fast half of the heads is local.
    mscale: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: AttnUniforms;
@group(0) @binding(1) var<storage, read> dOut: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> LSE: array<f32>;
@group(0) @binding(5) var<storage, read_write> dQKV: array<vec4<f32>>;

// Filled in by `registry::specialise_attn`: the head width in vec4 units (see the module docs).
const HD4: u32 = HD4_LANES;

const TILE: u32 = 8u;
var<workgroup> k_tile: array<array<vec4<f32>, HD4>, TILE>;
var<workgroup> v_tile: array<array<vec4<f32>, HD4>, TILE>;

@compute @workgroup_size(128, 1, 1)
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

    let block_start = group_id.x * 128u;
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

    // The same window as the forward pass: a head that was evaluated local has a local gradient,
    // otherwise dQ would be the gradient of a function the forward never computed.
    var window_start = 0u;
    if (u.mscale != 0u && head_idx * 2u < u.num_heads && q_pos + 1u > u.window) {
        window_start = q_pos + 1u - u.window;
    }

    // The tile loop is workgroup-wide — every lane stages the same tile through LDS between two
    // barriers — so its bounds may only depend on the block, never on the lane. The block's own
    // first query bounds the tiles from below, as in the 64-row kernel: the extra tiles the
    // doubled block adds past a lane's own 64-row block are cut by the per-lane `n` and `jj0`
    // clamps below (keys beyond `q_pos` by `n`, keys the window left behind by `jj0`), so every
    // lane accumulates exactly the keys it accumulated there, in the same order.
    let block_end = min(block_start + 128u, u.seq_len);
    var tile_start = 0u;
    if (u.mscale != 0u && head_idx * 2u < u.num_heads && block_start + 1u > u.window) {
        tile_start = ((block_start + 1u - u.window) / TILE) * TILE;
    }
    for (var t0 = tile_start; t0 < block_end; t0 = t0 + TILE) {
        workgroupBarrier();
        // TILE staged rows x HD4 lanes: at most TILE * HD4 vec4s, one guarded round over 128
        // lanes (exact at HD4 = 16, half the workgroup idle at HD4 = 8).
        for (var r = 0u; r < (TILE * HD4 + 127u) / 128u; r = r + 1u) {
            let idx = lane + r * 128u;
            if (idx < TILE * HD4) {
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
        }
        workgroupBarrier();

        var n = 0u;
        if (q_valid && q_pos >= t0) {
            n = min(TILE, q_pos - t0 + 1u);
        }
        var jj0 = 0u;
        if (window_start > t0) {
            jj0 = window_start - t0;
        }
        for (var jj = jj0; jj < n; jj = jj + 1u) {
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
    // Keys a local head may still reach back over; read only when `mscale` is 1.
    window: u32,
    // 0: every head sees the whole causal range. 1: the fast half of the heads is local.
    mscale: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: AttnUniforms;
@group(0) @binding(1) var<storage, read> dOut: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> LSE: array<f32>;
@group(0) @binding(5) var<storage, read_write> dQKV: array<vec4<f32>>;

// Filled in by `registry::specialise_attn`: the head width in vec4 units (see the module docs).
const HD4: u32 = HD4_LANES;

const TILE: u32 = 16u;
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

    // Only queries at or after the first key of this block can see it, and only the ones inside a
    // local head's window: the window test belongs on the query side here, because this thread
    // owns a key and walks the queries that attend to it.
    //
    // The tile loop itself stays workgroup-wide, because every lane stages the same tile through
    // LDS between two barriers. `query_end` is per-lane and only clamps the inner loop; the loop
    // bounds use the block's first key, which no lane in the block can differ on.
    var query_end = u.seq_len;
    var tile_end = u.seq_len;
    if (u.mscale != 0u && head_idx * 2u < u.num_heads) {
        query_end = min(u.seq_len, k_pos + u.window);
        tile_end = min(u.seq_len, block_start + 64u + u.window);
    }
    for (var t0 = block_start; t0 < tile_end; t0 = t0 + TILE) {
        workgroupBarrier();
        // TILE staged rows x HD4 lanes, covered by 64 lanes in (TILE * HD4) / 64 rounds.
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
            var end = 0u;
            if (t0 < query_end) {
                end = min(min(TILE, u.seq_len - t0), query_end - t0);
            }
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
    // Keys a local head may still reach back over; read only when `mscale` is 1.
    window: u32,
    // 0: every head sees the whole causal range. 1: the fast half of the heads is local.
    mscale: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: AttnUniforms;
@group(0) @binding(1) var<storage, read> dOut: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> LSE: array<f32>;
@group(0) @binding(4) var<storage, read_write> dQKV: array<vec4<f32>>;

// Filled in by `registry::specialise_attn`: the head width in vec4 units (see the module docs).
const HD4: u32 = HD4_LANES;

const TILE: u32 = 8u;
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

    // Same query-side window as the dK pass: a local head's key receives gradient only from the
    // queries that could see it, and the tile loop stays workgroup-wide for the same reason.
    var query_end = u.seq_len;
    var tile_end = u.seq_len;
    if (u.mscale != 0u && head_idx * 2u < u.num_heads) {
        query_end = min(u.seq_len, k_pos + u.window);
        tile_end = min(u.seq_len, block_start + 64u + u.window);
    }
    for (var t0 = block_start; t0 < tile_end; t0 = t0 + TILE) {
        workgroupBarrier();
        // TILE staged rows x HD4 lanes, covered by 64 lanes in (TILE * HD4) / 64 rounds.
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
            var end = 0u;
            if (t0 < query_end) {
                end = min(min(TILE, u.seq_len - t0), query_end - t0);
            }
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

/// Backward dK+dV in one pass (one thread per key row): both gradients walk the same
/// `(query, key)` pairs, so `S = q·k`, `P = exp(S - LSE)`, `dP = do·v` and `dS = P (dP - D)` are
/// computed once and feed both accumulators. The two separate kernels recomputed `S` and `P` and
/// then each threw away half of what they had: dK dropped `P do` and dV dropped `dS q`. The
/// arithmetic of each accumulator is the two passes' own, in their own order — same tile bounds,
/// same query-side window, same FMA chain — so the result is the same gradient, not a new one.
///
/// # Register budget, measured
///
/// The reason dK and dV were split is the one `CAUSAL_ATTN_BACKWARD_DV_WGSL` documents: `k`, `v`,
/// `dk` and `dv` are four `HD4`-deep vec4 rows, `16 * HD4` VGPRs — 128 at `head_dim = 32`, 192 at
/// `head_dim = 48`, 256 at 64. dK holds three of those rows (96 at 32) and dV two (64).
///
/// 128 VGPRs is not a comfortable number on gfx803, it is *the* number: the register file gives
/// `256 / V` waves per SIMD, so 128 VGPRs of live rows plus any temporary at all is one wave where
/// dK gets two and dV four. Measured on the RX 580, same step, same shape (`head_dim = 32`,
/// S=256, b=16, h=6, step 11): dK 6.85 ms at 531 GFLOPS, dV 3.37 ms at 720, the fused pass
/// 11.56 ms at 420 — the pair took 10.22 ms. The fusion computes 20% fewer flops (4.85 GFLOP
/// against 6.06) and half the `exp`, and loses more than that to the second wave it no longer
/// fits: it would have to run at dK's 531 GFLOPS to break even, and that needs a third wave's worth
/// of registers the four rows do not leave.
///
/// So `HD4 = 12` is the widest width this kernel is *compiled* for (`ATTN_DKV_HD4_VARIANTS` in
/// `kernels::registry`) because above it the rows do not fit the hardware's 256 at all, and
/// `nn/forward.rs` dispatches it only below the point where four rows cost the occupancy the pair
/// already has. The kernel is kept, and tested against the two passes it replaces, because the
/// arithmetic fusion is the right one and a head width narrow enough to pay for it exists; it just
/// is not `head_dim = 32` on this card.
pub const CAUSAL_ATTN_BACKWARD_DKV_WGSL: &str = r#"
struct AttnUniforms {
    batch_size: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    // Keys a local head may still reach back over; read only when `mscale` is 1.
    window: u32,
    // 0: every head sees the whole causal range. 1: the fast half of the heads is local.
    mscale: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: AttnUniforms;
@group(0) @binding(1) var<storage, read> dOut: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> LSE: array<f32>;
@group(0) @binding(5) var<storage, read_write> dQKV: array<vec4<f32>>;

// Filled in by `registry::specialise_attn`: the head width in vec4 units (see the module docs).
const HD4: u32 = HD4_LANES;

const TILE: u32 = 16u;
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

    // The four rows that have to stay live: this key's own k and v, and the two gradients.
    var k: array<vec4<f32>, HD4>;
    var v: array<vec4<f32>, HD4>;
    var dk: array<vec4<f32>, HD4>;
    var dv: array<vec4<f32>, HD4>;
    for (var i = 0u; i < HD4; i = i + 1u) {
        k[i] = vec4<f32>(0.0);
        v[i] = vec4<f32>(0.0);
        dk[i] = vec4<f32>(0.0);
        dv[i] = vec4<f32>(0.0);
        if (k_valid && i < hd4) {
            let base = (row_base + k_pos) * stride4 + head_idx * hd4 + i;
            k[i] = QKV[base + hidden4];
            v[i] = QKV[base + 2u * hidden4];
        }
    }

    // Identical to the dK pass: only queries at or after the first key of this block can see it,
    // and only the ones inside a local head's window, so the window test is on the query side.
    // The tile loop stays workgroup-wide because every lane stages the same tile through LDS
    // between two barriers; `query_end` is per-lane and only clamps the inner loop.
    var query_end = u.seq_len;
    var tile_end = u.seq_len;
    if (u.mscale != 0u && head_idx * 2u < u.num_heads) {
        query_end = min(u.seq_len, k_pos + u.window);
        tile_end = min(u.seq_len, block_start + 64u + u.window);
    }
    for (var t0 = block_start; t0 < tile_end; t0 = t0 + TILE) {
        workgroupBarrier();
        // TILE staged rows x HD4 lanes, covered by 64 lanes in (TILE * HD4) / 64 rounds.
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
            var end = 0u;
            if (t0 < query_end) {
                end = min(min(TILE, u.seq_len - t0), query_end - t0);
            }
            for (var ii = start; ii < end; ii = ii + 1u) {
                var sv = vec4<f32>(0.0);
                var dpv = vec4<f32>(0.0);
                for (var i = 0u; i < HD4; i = i + 1u) {
                    sv = fma(q_tile[ii][i], k[i], sv);
                    dpv = fma(do_tile[ii][i], v[i], dpv);
                }
                let p = exp(sv.x + sv.y + sv.z + sv.w - lse_tile[ii]);
                let ds = p * (dpv.x + dpv.y + dpv.z + dpv.w - d_tile[ii]);
                // q_tile is pre-scaled, so dK already includes the softmax scale; dV does not
                // want it, which is why the scale is applied to q on staging and nowhere else.
                for (var i = 0u; i < HD4; i = i + 1u) {
                    dk[i] = fma(vec4<f32>(ds), q_tile[ii][i], dk[i]);
                    dv[i] = fma(vec4<f32>(p), do_tile[ii][i], dv[i]);
                }
            }
        }
    }

    if (k_valid) {
        let k_base = (row_base + k_pos) * stride4 + hidden4 + head_idx * hd4;
        let v_base = (row_base + k_pos) * stride4 + 2u * hidden4 + head_idx * hd4;
        for (var i = 0u; i < HD4; i = i + 1u) {
            if (i < hd4) {
                dQKV[k_base + i] = dk[i];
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
    window: u32,
    mscale: u32,
    _pad0: u32,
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

    // The per-head bases of `ROPE_WGSL`, from the same expression in the same order: a cached
    // token and a batched one have to carry the identical rotation for the answer to agree.
    var freq: f32;
    if (u.mscale != 0u) {
        let base = pow(10.0, 2.0 + 4.0 * f32(head_idx) / f32(max(u.num_heads, 2u) - 1u));
        freq = 1.0 / pow(base, f32(2u * pair_idx) / f32(u.head_dim));
    } else {
        freq = 1.0 / pow(10000.0, f32(2u * pair_idx) / f32(u.head_dim));
    }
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
    window: u32,
    mscale: u32,
    _pad0: u32,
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
/// The key loop walks `key_start ..= pos` in one thread, where `key_start` is 0 for a global
/// head and `pos + 1 - window` for a local one — exactly as the tile loop of
/// `CAUSAL_ATTN_FORWARD_WGSL` walks the block that holds the query, so the online-softmax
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
    window: u32,
    mscale: u32,
    _pad0: u32,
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

    // A local head starts at the same first key the batched kernel's first visible tile holds,
    // so the cache answer stays the batched answer: same keys, same order, same roundings.
    var key_start = 0u;
    if (u.mscale != 0u && head_idx * 2u < u.num_heads && n > u.window) {
        key_start = n - u.window;
    }

    for (var key = key_start; key < n; key = key + 1u) {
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

    /// f64 reference: returns (context, d_qkv).
    ///
    /// `window` is the local range the fast half of the heads is restricted to, or `None` for the
    /// standard all-heads-causal attention. The rule is the shader's, `h * 2 < num_heads`, and it
    /// has to be: a mask in the forward that dK/dV do not apply would leave this comparison
    /// passing while the gradients belonged to a different function.
    fn cpu_attention(sh: Shape, qkv: &[f32], dout: &[f32], window: Option<usize>) -> (Vec<f64>, Vec<f64>) {
        let scale = 1.0 / (sh.hd as f64).sqrt();
        let x = |i: usize| qkv[i] as f64;
        let mut ctx = vec![0.0f64; sh.b * sh.s * sh.d()];
        let mut dqkv = vec![0.0f64; sh.b * sh.s * 3 * sh.d()];
        for b in 0..sh.b {
            for h in 0..sh.h {
                let win = match window {
                    Some(w) if h * 2 < sh.h => w,
                    _ => sh.s,
                };
                for t in 0..sh.s {
                    let keys: Vec<usize> = (t.saturating_sub(win - 1)..=t).collect();
                    let scores: Vec<f64> = keys
                        .iter()
                        .map(|&j| (0..sh.hd).map(|i| x(sh.q(b, t, h, i)) * x(sh.k(b, j, h, i))).sum::<f64>() * scale)
                        .collect();
                    let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                    let sum: f64 = exps.iter().sum();
                    let w: Vec<f64> = exps.iter().map(|e| e / sum).collect();
                    for i in 0..sh.hd {
                        ctx[sh.o(b, t, h, i)] = keys.iter().zip(&w).map(|(&j, &wj)| wj * x(sh.v(b, j, h, i))).sum();
                    }

                    let g = |i: usize| dout[sh.o(b, t, h, i)] as f64;
                    let dw: Vec<f64> = keys
                        .iter()
                        .map(|&j| (0..sh.hd).map(|i| g(i) * x(sh.v(b, j, h, i))).sum())
                        .collect();
                    let sum_dw_w: f64 = dw.iter().zip(&w).map(|(&d, &wj)| d * wj).sum();
                    for (idx, (&j, &wj)) in keys.iter().zip(&w).enumerate() {
                        let ds = wj * (dw[idx] - sum_dw_w) * scale;
                        for i in 0..sh.hd {
                            dqkv[sh.q(b, t, h, i)] += ds * x(sh.k(b, j, h, i));
                            dqkv[sh.k(b, j, h, i)] += ds * x(sh.q(b, t, h, i));
                            dqkv[sh.v(b, j, h, i)] += wj * g(i);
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

    fn setup(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        sh: Shape,
        qkv: &[f32],
        dout: &[f32],
        layout_from: usize,
        window: u32,
        mscale: u32,
    ) -> GpuAttention {
        let u = AttnUniforms {
            batch_size: sh.b as u32,
            seq_len: sh.s as u32,
            num_heads: sh.h as u32,
            head_dim: sh.hd as u32,
            scale: 1.0 / (sh.hd as f32).sqrt(),
            window,
            mscale,
            _pad0: 0,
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

    /// The two-pass backward, exactly as the trainer ran it before the fused kernel existed:
    /// dQ, dK and dV as three dispatches. `flag_off_reproduces_the_kernels_from_before_the_flag`
    /// pins the bytes of this path, and `attention_matches_cpu_and_is_deterministic` compares the
    /// fused pass against it.
    fn record_backward(kernels: &KernelRegistry, a: &GpuAttention, e: &mut CommandEncoder) {
        kernels.dispatch_prebaked(e, "attn dq", kernels.attn_backward_dq_pipeline_for(a.hd), &a.bwd_q, a.grid);
        kernels.dispatch_prebaked(e, "attn dk", kernels.attn_backward_dk_pipeline_for(a.hd), &a.bwd_k, a.grid);
        kernels.dispatch_prebaked(e, "attn dv", kernels.attn_backward_dv_pipeline_for(a.hd), &a.bwd_v, a.grid);
    }

    /// The backward the trainer dispatches: dQ, then one fused dK+dV pass where the head width has
    /// one, the dK/dV pair where it does not (`head_dim = 64`). The fused dispatch is handed
    /// `bwd_k` — the bind group baked for the dK pipeline — on purpose: that is exactly what
    /// `nn/forward.rs` does, so a layout that stopped matching the fused shader fails here instead
    /// of in the trainer.
    fn record_backward_fused(kernels: &KernelRegistry, a: &GpuAttention, e: &mut CommandEncoder) {
        kernels.dispatch_prebaked(e, "attn dq", kernels.attn_backward_dq_pipeline_for(a.hd), &a.bwd_q, a.grid);
        match kernels.attn_backward_dkv_pipeline_for(a.hd) {
            Some(dkv) => kernels.dispatch_prebaked(e, "attn dk+dv", dkv, &a.bwd_k, a.grid),
            // No fused variant at this width: the same two dispatches the trainer falls back to.
            None => record_backward_kv(kernels, a, e),
        }
    }

    fn record_backward_kv(kernels: &KernelRegistry, a: &GpuAttention, e: &mut CommandEncoder) {
        kernels.dispatch_prebaked(e, "attn dk", kernels.attn_backward_dk_pipeline_for(a.hd), &a.bwd_k, a.grid);
        kernels.dispatch_prebaked(e, "attn dv", kernels.attn_backward_dv_pipeline_for(a.hd), &a.bwd_v, a.grid);
    }

    fn run(engine: &VulkanEngine, kernels: &KernelRegistry, a: &GpuAttention) -> (Vec<f32>, Vec<f32>) {
        run_with(engine, kernels, a, false)
    }

    fn run_with(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        a: &GpuAttention,
        fused: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut e = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        record_forward(kernels, a, &mut e);
        if fused {
            record_backward_fused(kernels, a, &mut e);
        } else {
            record_backward(kernels, a, &mut e);
        }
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

    /// The base `ROPE_WGSL` gives head `head` of `heads`, as the shader spells it. Duplicated here
    /// on purpose: the test compares two independent implementations of one formula.
    fn head_base(head: usize, heads: usize) -> f64 {
        10f64.powf(2.0 + 4.0 * head as f64 / (heads.max(2) - 1) as f64)
    }

    /// Rotate the fused QKV of `sh` with `ROPE_WGSL` and read it back: the kernel the graph runs
    /// between the QKV projection and attention, so the attention comparison below sees the same
    /// vectors the model produces. `sign = 1` forward, `-1` the inverse.
    fn rotate(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        sh: Shape,
        qkv: &[f32],
        mscale: u32,
        sign: f32,
    ) -> Vec<f32> {
        let u = crate::nn::RoPEUniforms {
            batch_seq: (sh.b * sh.s) as u32,
            num_heads: sh.h as u32,
            head_dim: sh.hd as u32,
            seq_len: sh.s as u32,
            sign,
            mscale,
            _pad0: 0,
            _pad1: 0,
        };
        let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&u),
            usage: BufferUsages::UNIFORM,
        });
        let qkv_b = engine.create_buffer_init("rope_qkv", qkv);
        let bg = bind(engine, &kernels.rope_pipeline, &u_buf, &[&qkv_b]);
        let mut e = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        kernels.dispatch_prebaked_1d(
            &mut e,
            "rope",
            &kernels.rope_pipeline,
            &bg,
            sh.b * sh.s * sh.h * (sh.hd / 2),
        );
        engine.queue.submit(std::iter::once(e.finish()));
        pollster::block_on(engine.read_buffer(&qkv_b)).unwrap()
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
            let qkv_plain: Vec<f32> = (0..sh.b * sh.s * 3 * sh.d()).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let dout: Vec<f32> = (0..sh.b * sh.s * sh.d()).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let window = (sh.s / 4).max(16) as u32;

            // Every combination of the two halves of the flag: the unchanged kernel, the window
            // on the standard frequencies, the per-head frequencies with the full range, and
            // both. The window case must be in all four kernels — dQ, dK and dV included — or the
            // gradient is the gradient of another function and this loop is what says so.
            for (rope_mscale, attn_mscale) in [(0u32, 0u32), (0, 1), (1, 0), (1, 1)] {
                let label = format!("S={} hd={} rope_mscale={rope_mscale} attn_mscale={attn_mscale}", sh.s, sh.hd);
                let qkv = if rope_mscale == 1 {
                    rotate(&engine, &kernels, sh, &qkv_plain, 1, 1.0)
                } else {
                    qkv_plain.clone()
                };
                let win = if attn_mscale == 1 { Some(window as usize) } else { None };
                let (ctx_ref, dqkv_ref) = cpu_attention(sh, &qkv, &dout, win);
                let a = setup(&engine, &kernels, sh, &qkv, &dout, sh.hd, window, attn_mscale);
                let (ctx, dqkv) = run(&engine, &kernels, &a);

                let ctx_err = max_err(&ctx_ref, &ctx);
                let grad_err = max_err(&dqkv_ref, &dqkv);
                assert!(ctx_err < 1e-4, "{label}: forward max abs err {ctx_err}");
                assert!(grad_err < 1e-4, "{label}: backward max abs err {grad_err}");

                for _ in 0..3 {
                    let (_, again) = run(&engine, &kernels, &a);
                    assert!(again.iter().zip(&dqkv).all(|(x, y)| x.to_bits() == y.to_bits()), "{label}: attention backward is not deterministic");
                }

                // The fused dK+dV pass the trainer dispatches for this shape: the same reference
                // and the same tolerance, and the same bytes as the two dispatches it replaces —
                // it computes S, P, dP and dS once and feeds both accumulators from the values the
                // separate kernels computed separately, in the same order, so nothing re-rounds.
                match kernels.attn_backward_dkv_pipeline_for(sh.hd) {
                    Some(_) => {
                        let (ctx_f, dqkv_f) = run_with(&engine, &kernels, &a, true);
                        let ctx_f_err = max_err(&ctx_ref, &ctx_f);
                        let grad_f_err = max_err(&dqkv_ref, &dqkv_f);
                        assert!(ctx_f_err < 1e-4, "{label}: fused forward max abs err {ctx_f_err}");
                        assert!(grad_f_err < 1e-4, "{label}: fused dK+dV max abs err {grad_f_err}");
                        assert!(
                            ctx_f.iter().zip(&ctx).all(|(x, y)| x.to_bits() == y.to_bits()),
                            "{label}: the fused pass changed the forward"
                        );
                        assert!(
                            dqkv_f.iter().zip(&dqkv).all(|(x, y)| x.to_bits() == y.to_bits()),
                            "{label}: fused dK+dV is not the two-pass dK and dV byte for byte"
                        );
                        for i in 0..3 {
                            let (_, again) = run_with(&engine, &kernels, &a, true);
                            assert!(
                                again.iter().zip(&dqkv_f).all(|(x, y)| x.to_bits() == y.to_bits()),
                                "{label}: fused attention backward run {i} is not deterministic"
                            );
                        }
                    }
                    // Only a head width whose four live rows no longer fit the register budget:
                    // `head_dim = 64` keeps the two dispatches (`ATTN_DKV_HD4_VARIANTS`).
                    None => assert_eq!(sh.hd, 64, "head_dim {} has no fused dK+dV pass", sh.hd),
                }

                // The same shape whose bind groups were baked from the other head width's
                // pipeline: one layout per kernel means this must bind and produce identical bytes.
                let other = if sh.hd == 64 { 32 } else { 64 };
                let b = setup(&engine, &kernels, sh, &qkv, &dout, other, window, attn_mscale);
                let (ctx_b, dqkv_b) = run(&engine, &kernels, &b);
                assert!(ctx_b.iter().zip(&ctx).all(|(x, y)| x.to_bits() == y.to_bits()), "{label}: a bind group of the hd={other} layout changed the forward");
                assert!(dqkv_b.iter().zip(&dqkv).all(|(x, y)| x.to_bits() == y.to_bits()), "{label}: a bind group of the hd={other} layout changed the backward");
            }
        }
    }

    /// The choice `nn/forward.rs` makes is the register budget, not the shape list: every head
    /// width up to 48 has a fused dK+dV kernel, and from 52 up the two dispatches stay. Tested
    /// through the accessor because that boundary is the whole reason the fused kernel is not
    /// compiled at `HD4 = 16`: four live rows there do not fit and every lane would spill.
    #[test]
    fn the_fused_attention_backward_stops_at_forty_eight() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        for hd in [4usize, 8, 16, 20, 32, 40, 48] {
            assert!(
                kernels.attn_backward_dkv_pipeline_for(hd).is_some(),
                "head_dim {hd} lost its fused dK+dV pass"
            );
        }
        for hd in [52usize, 56, 60, 64] {
            assert!(
                kernels.attn_backward_dkv_pipeline_for(hd).is_none(),
                "head_dim {hd} would run a fused pass it has no registers for"
            );
        }
        // Availability is not profitability: the fused pass measured slower than dK+dV at
        // `head_dim = 32` (11.56 against 10.22 ms, step 11), because four live rows are 128 VGPRs
        // there and 128 is the last width that still gets two waves per SIMD. Raising this gate
        // past 32 without a fresh measurement would put the trainer back on the slower path.
        assert!(
            KernelRegistry::ATTN_DKV_FUSED_MAX_HEAD_DIM < 32,
            "the fused dK+dV dispatch gate was raised past the width it was measured to lose at"
        );
    }

    /// The 128-row dQ workgroup against the classic pass it replaces, byte for byte. Both see
    /// the same forward (`Out`, `LSE`, `QKV`, `dOut` are read-only to dQ), then dQ alone runs
    /// into its own NaN-filled gradient buffer: whatever the classic pass leaves at NaN the new
    /// one must leave at NaN too, and every element either wrote must be the same bits. The
    /// per-lane walk is the same keys in the same order through the same FMA chain, so only a
    /// reordering could break this — and the window test runs here for the same reason it runs
    /// in the CPU comparison: the wider block must not let a local head see a key its 64-row
    /// block never staged for it.
    #[test]
    fn dq128_matches_the_classic_pass_byte_for_byte() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();

        // Two waves of three HD4-deep rows are `24 * HD4` VGPRs against the 256 of one SIMD,
        // which ends at `HD4 = 8`: head_dim 32 has the variant, 64 cannot place the workgroup.
        assert!(
            kernels.attn_backward_dq128_pipeline_for(32).is_some(),
            "head_dim 32 lost its 128-row dQ pass"
        );
        assert!(
            kernels.attn_backward_dq128_pipeline_for(64).is_none(),
            "head_dim 64 would run a dQ workgroup its registers cannot place"
        );

        let mut rng = rand::thread_rng();
        // 150 spans three of the 128-row blocks with a partial last one, 37 is partial at both
        // ends, and head_dim 20 runs the padded HD4 = 8 variant with its tail lanes at zero.
        for sh in [
            Shape { b: 2, h: 4, s: 150, hd: 32 },
            Shape { b: 2, h: 3, s: 37, hd: 16 },
            Shape { b: 1, h: 3, s: 37, hd: 20 },
        ] {
            let qkv_plain: Vec<f32> = (0..sh.b * sh.s * 3 * sh.d()).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let dout: Vec<f32> = (0..sh.b * sh.s * sh.d()).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let window = (sh.s / 4).max(16) as u32;

            // The flag combinations that move the tile bounds: the plain causal pass, the
            // window over standard frequencies, and window and per-head rotation together.
            for (rope_mscale, attn_mscale) in [(0u32, 0u32), (0, 1), (1, 1)] {
                let label = format!("S={} hd={} rope_mscale={rope_mscale} attn_mscale={attn_mscale}", sh.s, sh.hd);
                let qkv = if rope_mscale == 1 {
                    rotate(&engine, &kernels, sh, &qkv_plain, 1, 1.0)
                } else {
                    qkv_plain.clone()
                };

                // One uniform buffer and one set of inputs; each dQ bind group writes its own
                // gradient buffer, so neither run can see the other's bytes.
                let u = AttnUniforms {
                    batch_size: sh.b as u32,
                    seq_len: sh.s as u32,
                    num_heads: sh.h as u32,
                    head_dim: sh.hd as u32,
                    scale: 1.0 / (sh.hd as f32).sqrt(),
                    window,
                    mscale: attn_mscale,
                    _pad0: 0,
                };
                let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::bytes_of(&u),
                    usage: BufferUsages::UNIFORM,
                });
                let qkv_b = engine.create_buffer_init("qkv", &qkv);
                let dout_b = engine.create_buffer_init("dout", &dout);
                let ctx = engine.create_buffer_init("ctx", &vec![f32::NAN; sh.b * sh.s * sh.d()]);
                let lse = engine.create_buffer("lse", sh.b * sh.h * sh.s);
                let dqkv_a = engine.create_buffer_init("dqkv classic", &vec![f32::NAN; sh.b * sh.s * 3 * sh.d()]);
                let dqkv_b = engine.create_buffer_init("dqkv wide", &vec![f32::NAN; sh.b * sh.s * 3 * sh.d()]);

                let classic = kernels.attn_backward_dq_pipeline_for(sh.hd);
                let wide = kernels
                    .attn_backward_dq128_pipeline_for(sh.hd)
                    .expect("the head widths above are inside the register budget");
                let fwd_bg = bind(&engine, kernels.attn_forward_pipeline_for(sh.hd), &u_buf, &[&qkv_b, &ctx, &lse]);
                let classic_bg = bind(&engine, classic, &u_buf, &[&dout_b, &qkv_b, &ctx, &lse, &dqkv_a]);
                let wide_bg = bind(&engine, wide, &u_buf, &[&dout_b, &qkv_b, &ctx, &lse, &dqkv_b]);

                let dispatch = |label: &str, pipeline: &ComputePipeline, bg: &BindGroup, grid: (u32, u32, u32)| {
                    let mut e = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
                    kernels.dispatch_prebaked(&mut e, label, pipeline, bg, grid);
                    engine.queue.submit(std::iter::once(e.finish()));
                };
                let head_batches = (sh.b * sh.h) as u32;
                let fwd_grid = ((sh.s as u32).div_ceil(64), head_batches, 1);
                let classic_grid = ((sh.s as u32).div_ceil(64), head_batches, 1);
                let wide_grid = ((sh.s as u32).div_ceil(128), head_batches, 1);

                dispatch("fwd", kernels.attn_forward_pipeline_for(sh.hd), &fwd_bg, fwd_grid);
                dispatch("dq classic", classic, &classic_bg, classic_grid);
                let a: Vec<f32> = pollster::block_on(engine.read_buffer(&dqkv_a)).unwrap();
                dispatch("dq wide", wide, &wide_bg, wide_grid);
                let b: Vec<f32> = pollster::block_on(engine.read_buffer(&dqkv_b)).unwrap();

                // The query slice is what dQ owns; the K/V thirds stay NaN in both buffers, so
                // the whole-buffer comparison covers the slice and the untouched parts at once.
                let q_slice = sh.b * sh.s * sh.d();
                assert!(
                    a[..q_slice].iter().zip(b[..q_slice].iter()).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{label}: the 128-row dQ query slice is not the classic pass"
                );
                assert!(
                    a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{label}: the 128-row dQ pass wrote outside its query slice or re-rounded it"
                );

                for i in 0..3 {
                    dispatch("dq wide", wide, &wide_bg, wide_grid);
                    let again: Vec<f32> = pollster::block_on(engine.read_buffer(&dqkv_b)).unwrap();
                    assert!(
                        again.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "{label}: 128-row dQ run {i} is not deterministic"
                    );
                }
            }
        }
    }

    /// FNV-1a over the bits of a buffer, for the fingerprinted comparison below.
    fn fnv(words: impl Iterator<Item = u32>) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for w in words {
            h ^= w as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// The four attention kernels and the rotation, over fixed pseudo-random input, must still
    /// produce the bytes they produced before the multi-scale flag existed. Those numbers were
    /// taken from the build at `HEAD` before this change; the extra uniform fields and the extra
    /// branches are allowed to cost instructions, not results.
    #[test]
    fn flag_off_reproduces_the_kernels_from_before_the_flag() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();

        // A plain LCG, not `rand`: the fingerprints below only mean anything if the input is
        // reproduced bit for bit on every run and every machine.
        let mut state = 0x12345678u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / 16777216.0) * 2.0 - 1.0
        };

        for (sh, ctx_bits, dqkv_bits) in [
            (Shape { b: 2, h: 3, s: 37, hd: 16 }, 0x4bf12a0189e43029u64, 0xe87b25935440a810u64),
            (Shape { b: 1, h: 4, s: 150, hd: 32 }, 0xc7522a3949863055u64, 0xeecbf77227a501afu64),
        ] {
            let qkv: Vec<f32> = (0..sh.b * sh.s * 3 * sh.d()).map(|_| next()).collect();
            let dout: Vec<f32> = (0..sh.b * sh.s * sh.d()).map(|_| next()).collect();
            let a = setup(&engine, &kernels, sh, &qkv, &dout, sh.hd, 0, 0);
            let (ctx, dqkv) = run(&engine, &kernels, &a);
            assert_eq!(ctx.len(), sh.b * sh.s * sh.d());
            assert_eq!(
                fnv(ctx.iter().map(|v| v.to_bits())),
                ctx_bits,
                "S={} hd={}: the flag-off forward is not the kernel it was",
                sh.s,
                sh.hd
            );
            assert_eq!(
                fnv(dqkv.iter().map(|v| v.to_bits())),
                dqkv_bits,
                "S={} hd={}: the flag-off backward is not the kernel it was",
                sh.s,
                sh.hd
            );

            // And the pass the trainer now dispatches is that same backward, not a near copy: the
            // fused dK+dV kernel has to land on the fingerprint the two dispatches were taken at.
            if kernels.attn_backward_dkv_pipeline_for(sh.hd).is_some() {
                let (_, fused) = run_with(&engine, &kernels, &a, true);
                assert_eq!(
                    fnv(fused.iter().map(|v| v.to_bits())),
                    dqkv_bits,
                    "S={} hd={}: the fused dK+dV backward is not the kernel it replaces",
                    sh.s,
                    sh.hd
                );
            }
        }

        // 6 rows of 3 heads x 16, i.e. `batch_seq = 6` over `seq_len = 3`, in both directions.
        let sh = Shape { b: 2, h: 3, s: 3, hd: 16 };
        let data: Vec<f32> = (0..sh.b * sh.s * 3 * sh.d()).map(|_| next()).collect();
        for (sign, bits) in [(1.0f32, 0x7fb90adfd681b132u64), (-1.0f32, 0x3c112b19475e194cu64)] {
            let out = rotate(&engine, &kernels, sh, &data, 0, sign);
            assert_eq!(
                fnv(out.iter().map(|v| v.to_bits())),
                bits,
                "sign={sign}: the flag-off rotation is not the kernel it was"
            );
        }
    }

    /// The rotation the flag turns on: one base per head, and the inverse that the backward gets
    /// for free. The window is not involved — this is the input the attention kernels see.
    #[test]
    fn rope_spreads_one_base_per_head_and_the_inverse_undoes_it() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        let sh = Shape { b: 2, h: 4, s: 11, hd: 16 };
        let qkv: Vec<f32> = (0..sh.b * sh.s * 3 * sh.d()).map(|_| rng.gen_range(-1.0..1.0)).collect();

        // f64 reference for both rotations this kernel can apply. `per_head` selects the base
        // table of the flag; `sign` flips the angle, exactly as the shader does.
        let cpu_rope = |per_head: bool, sign: f64| -> Vec<f64> {
            let mut out: Vec<f64> = qkv.iter().map(|&v| v as f64).collect();
            let hidden = sh.h;
            for bs in 0..sh.b * sh.s {
                let pos = (bs % sh.s) as f64;
                for head in 0..sh.h {
                    let base = if per_head { head_base(head, sh.h) } else { 10000.0 };
                    for pair in 0..sh.hd / 2 {
                        let freq = 1.0 / base.powf(2.0 * pair as f64 / sh.hd as f64);
                        let angle = pos * freq * sign;
                        let (c, s) = (angle.cos(), angle.sin());
                        let q = bs * 3 * hidden * sh.hd + head * sh.hd + pair * 2;
                        let k = q + hidden * sh.hd;
                        for at in [q, k] {
                            let (a, b) = (out[at] as f64, out[at + 1] as f64);
                            let (v0, v1) = (a * c - b * s, a * s + b * c);
                            out[at] = v0;
                            out[at + 1] = v1;
                        }
                    }
                }
            }
            out
        };

        let plain = rotate(&engine, &kernels, sh, &qkv, 0, 1.0);
        let spread = rotate(&engine, &kernels, sh, &qkv, 1, 1.0);
        let plain_err = max_err(&cpu_rope(false, 1.0), &plain);
        let spread_err = max_err(&cpu_rope(true, 1.0), &spread);
        assert!(plain_err < 1e-6, "one base for every head: max abs err {plain_err}");
        assert!(spread_err < 1e-6, "one base per head: max abs err {spread_err}");

        // The bases have to reach the kernel: a head that rotated at 1e4 would match the plain
        // buffer, and the two would be the same attention with two names.
        let spread_delta = plain
            .iter()
            .zip(&spread)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(spread_delta > 1e-3, "the per-head bases changed nothing ({spread_delta})");
        assert_eq!(head_base(0, sh.h), 100.0, "head 0 is the fast end of the range");
        assert!((head_base(sh.h - 1, sh.h) - 1e6).abs() < 1e-3, "the last head is the slow end");

        // V is never touched, and the inverse rotation the backward applies restores the input.
        for bs in 0..sh.b * sh.s {
            for head in 0..sh.h {
                for i in 0..sh.hd {
                    let v = bs * 3 * sh.h * sh.hd + 2 * sh.h * sh.hd + head * sh.hd + i;
                    assert_eq!(spread[v].to_bits(), qkv[v].to_bits(), "V must not be rotated");
                }
            }
        }
        let back = rotate(&engine, &kernels, sh, &spread, 1, -1.0);
        let round_trip = back
            .iter()
            .zip(&qkv)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(round_trip < 1e-5, "the inverse rotation left {round_trip} behind");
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
        let a = setup(&engine, &kernels, sh, &qkv, &dout, sh.hd, 0, 0);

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
        let dkv_ms = kernels
            .attn_backward_dkv_pipeline_for(a.hd)
            .map(|p| time(&|e| kernels.dispatch_prebaked(e, "dkv", p, &a.bwd_k, a.grid)));
        println!("ATTN BENCH per layer: forward {f_ms:.2} ms, backward {b_ms:.2} ms (dQ {dq_ms:.2}, dK {dk_ms:.2}, dV {dv_ms:.2})");
        match dkv_ms {
            Some(ms) => println!("ATTN BENCH fused dK+dV: {ms:.2} ms against dK+dV {:.2} ms", dk_ms + dv_ms),
            None => println!("ATTN BENCH fused dK+dV: none at head_dim 64 (register budget)"),
        }
    }

    /// cargo test --release dq128_bench -- --ignored --nocapture
    ///
    /// The dQ A/B at the reference shape of the profile (`PERF.md` setup: b=16, s=256, h=6,
    /// hd=32): the classic 64-row workgroup against the 128-row one, then the widest head
    /// width, where the wide workgroup cannot be placed and the classic pass is all there is.
    #[test]
    #[ignore]
    fn dq128_bench() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        for sh in [Shape { b: 16, h: 6, s: 256, hd: 32 }, Shape { b: 8, h: 4, s: 128, hd: 64 }] {
            let qkv: Vec<f32> = (0..sh.b * sh.s * 3 * sh.d()).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let dout: Vec<f32> = (0..sh.b * sh.s * sh.d()).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let a = setup(&engine, &kernels, sh, &qkv, &dout, sh.hd, 0, 0);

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
            let head_batches = (sh.b * sh.h) as u32;
            let grid64 = ((sh.s as u32).div_ceil(64), head_batches, 1);
            let grid128 = ((sh.s as u32).div_ceil(128), head_batches, 1);
            let wide = kernels.attn_backward_dq128_pipeline_for(sh.hd);

            // Three interleaved rounds of (classic, wide, dK): the card shares its 3D queue with
            // the desktop, so single-shot readings drift by whole percent points between runs
            // and only measurements taken next to each other are a pair.
            let mut dq64s: Vec<f64> = Vec::new();
            let mut dq128s: Vec<f64> = Vec::new();
            let mut dk64s: Vec<f64> = Vec::new();
            for _ in 0..3 {
                dq64s.push(time(&|e| {
                    kernels.dispatch_prebaked(e, "dq 64-row", kernels.attn_backward_dq_pipeline_for(sh.hd), &a.bwd_q, grid64)
                }));
                if let Some(p) = wide {
                    dq128s.push(time(&|e| kernels.dispatch_prebaked(e, "dq 128-row", p, &a.bwd_q, grid128)));
                }
                // dK is the occupancy comparator: the same three HD4-deep rows in registers and
                // the same per-pair FMA structure at the same 64-row workgroup, so its rate says
                // what the register budget alone allows this shape.
                dk64s.push(time(&|e| {
                    kernels.dispatch_prebaked(e, "dk 64-row", kernels.attn_backward_dk_pipeline_for(sh.hd), &a.bwd_k, grid64)
                }));
            }
            let median = |mut v: Vec<f64>| {
                v.sort_by(|x, y| x.partial_cmp(y).unwrap());
                v[v.len() / 2]
            };
            println!(
                "DQ128 ROUNDS b={} s={} h={} hd={}: dq64 {:?}, dq128 {:?}, dk64 {:?}",
                sh.b, sh.s, sh.h, sh.hd, dq64s, dq128s, dk64s
            );
            let dq64 = median(dq64s);
            let dq128 = (!dq128s.is_empty()).then(|| median(dq128s));
            let dk64 = median(dk64s);
            // FLOP per (query, key) pair: the sv and dpv chains and the dq fold, three HD4-deep
            // vec4 FMA chains of 8 flops, over the causal pair count of the head.
            let pairs = (sh.b * sh.h) as u64 * ((sh.s * (sh.s + 1) / 2) as u64);
            let flops = pairs as f64 * 24.0 * (sh.hd / 4) as f64;
            let gflops = |ms: f64| flops / (ms * 1e-3) / 1e9;
            match dq128 {
                Some(dq128) => println!(
                    "DQ128 BENCH b={} s={} h={} hd={}: classic {:.3} ms ({:.0} GFLOPS), 128-row {:.3} ms ({:.0} GFLOPS), {:.1}%, dK comparator {:.3} ms ({:.0} GFLOPS)",
                    sh.b, sh.s, sh.h, sh.hd, dq64, gflops(dq64), dq128, gflops(dq128), (dq64 - dq128) / dq64 * 100.0, dk64, gflops(dk64)
                ),
                None => println!(
                    "DQ128 BENCH b={} s={} h={} hd={}: classic {:.3} ms ({:.0} GFLOPS), 128-row none (register budget), dK comparator {:.3} ms ({:.0} GFLOPS)",
                    sh.b, sh.s, sh.h, sh.hd, dq64, gflops(dq64), dk64, gflops(dk64)
                ),
            }
        }
    }
}
