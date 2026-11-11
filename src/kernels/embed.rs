//! Embedding lookup and its gradient.
//!
//! Memory layout: `weight[vocab_size x dim]` row-major f32; the forward reads it as
//! `array<vec4<f32>>` (`dim_vec4 = dim / 4`), the backward reads the incoming gradient as
//! scalar f32 (`dim`). `tokens[num_tokens]` holds u32 ids and `output` / `d_output` are
//! `[num_tokens x dim]`.
//!
//! A token id `>= vocab_size` writes a zero row in the forward and is skipped by the backward,
//! so a batch padded with an out-of-table id cannot read past the table. The forward therefore
//! needs `dim % 4 == 0` (vec4 rows); the backward accumulates gradients through a float CAS
//! atomic per element, because two tokens of the same batch can hit the same row and their
//! gradients have to be summed.
//!
//! Both dispatch on the flat 2D mapping `tid = (group.y * 32768 + group.x) * 64 + lane`.

pub(crate) const EMBEDDING_FORWARD_WGSL: &str = r#"
struct Uniforms {
    num_tokens: u32,
    dim_vec4: u32,
    vocab_size: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> tokens: array<u32>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    let total_elements = u.num_tokens * u.dim_vec4;
    if (tid >= total_elements) {
        return;
    }

    let token_idx = tid / u.dim_vec4;
    let dim_idx = tid % u.dim_vec4;

    let token_id = tokens[token_idx];
    if (token_id < u.vocab_size) {
        output[tid] = weight[token_id * u.dim_vec4 + dim_idx];
    } else {
        output[tid] = vec4<f32>(0.0);
    }
}
"#;

/// Embedding Backward with 2D Virtual Grid Mapping
pub(crate) const EMBEDDING_BACKWARD_WGSL: &str = r#"
struct Uniforms {
    num_tokens: u32,
    dim: u32,
    vocab_size: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> tokens: array<u32>;
@group(0) @binding(2) var<storage, read> d_output: array<f32>;
@group(0) @binding(3) var<storage, read_write> d_weight: array<atomic<u32>>;

fn atomic_add_float(idx: u32, val: f32) {
    var old_u = atomicLoad(&d_weight[idx]);
    loop {
        let old_f = bitcast<f32>(old_u);
        let new_f = old_f + val;
        let new_u = bitcast<u32>(new_f);
        let res = atomicCompareExchangeWeak(&d_weight[idx], old_u, new_u);
        if (res.exchanged) {
            break;
        }
        old_u = res.old_value;
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    let total_elements = u.num_tokens * u.dim;
    if (tid >= total_elements) {
        return;
    }

    let token_idx = tid / u.dim;
    let dim_idx = tid % u.dim;
    let token_id = tokens[token_idx];

    if (token_id < u.vocab_size) {
        let grad = d_output[tid];
        atomic_add_float(token_id * u.dim + dim_idx, grad);
    }
}
"#;
