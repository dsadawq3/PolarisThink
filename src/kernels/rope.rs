//! Rotary position encoding on the fused QKV buffer, forward and backward.
//!
//! Memory layout: `QKV[batch_seq x 3 x hidden_dim]` with `hidden_dim = num_heads * head_dim`,
//! i.e. per token a contiguous `[Q | K | V]` of `hidden_dim` floats each. One thread rotates
//! one (token, head, pair) — a pair being two adjacent floats — with
//! `base^(-2i/head_dim)` and the position taken as `row % seq_len`. The stride between Q and K is
//! `hidden_dim` inside the token, and V is never touched.
//!
//! `base` is `10000` for the whole model unless `mscale` is set, in which case head `h` of `H`
//! gets `10^(2 + 4h/(H-1))`: `1e2` on the first head (fast rotation, so position is resolved
//! sharply and neighbours dominate) and `1e6` on the last (slow rotation, so a position barely
//! moves the vector and the head can look far). The wavelength spread is what gives the heads
//! different views at an unchanged parameter count, and it is why the same kernel can serve the
//! local half of `nn/attention.rs` as well as the global half.
//!
//! `sign = 1.0` rotates (`q0 c - q1 s`, `q0 s + q1 c`), `sign = -1.0` is the inverse rotation
//! the backward applies in place, which is why one pipeline serves both directions. Because the
//! inverse is the same rotation of the same head's frequency, the backward needs nothing new for
//! the multi-scale case.
//!
//! Constraints: `head_dim` must be even (pairs are adjacent floats) and the launch is
//! `batch_seq * num_heads * head_dim / 2` elements on the flat 2D grid.

/// Rotary Position Embeddings (RoPE) on Fused QKV layout with stride 3*D
/// Supports sign = 1.0 (forward) and sign = -1.0 (backward rotation)
pub(crate) const ROPE_WGSL: &str = r#"
struct RoPEUniforms {
    batch_seq: u32,
    num_heads: u32,
    head_dim: u32,
    seq_len: u32,
    sign: f32,
    mscale: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: RoPEUniforms;
@group(0) @binding(1) var<storage, read_write> QKV: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let half_dim = u.head_dim / 2u;
    let total_pairs = u.batch_seq * u.num_heads * half_dim;
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= total_pairs) {
        return;
    }

    let pair_idx = tid % half_dim;
    let head_and_seq = tid / half_dim;
    let head_idx = head_and_seq % u.num_heads;
    let bs_idx = head_and_seq / u.num_heads;
    let pos = bs_idx % u.seq_len;

    // The uniform plain path is spelled out exactly as it was before the per-head bases existed,
    // so a model with the flag off rotates bit for bit as it used to.
    var freq: f32;
    if (u.mscale != 0u) {
        let base = pow(10.0, 2.0 + 4.0 * f32(head_idx) / f32(max(u.num_heads, 2u) - 1u));
        freq = 1.0 / pow(base, f32(2u * pair_idx) / f32(u.head_dim));
    } else {
        freq = 1.0 / pow(10000.0, f32(2u * pair_idx) / f32(u.head_dim));
    }
    let angle = f32(pos) * freq * u.sign;
    let cos_val = cos(angle);
    let sin_val = sin(angle);

    let hidden_dim = u.num_heads * u.head_dim;
    let stride_qkv = 3u * hidden_dim;

    let q_offset = bs_idx * stride_qkv + head_idx * u.head_dim + pair_idx * 2u;
    let k_offset = bs_idx * stride_qkv + hidden_dim + head_idx * u.head_dim + pair_idx * 2u;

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
