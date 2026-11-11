/// Fused 128-bit vec4 SwiGLU Forward: takes contiguous gate_up [rows, 2 * inter_dim_vec4]
pub(crate) const SWIGLU_FORWARD_WGSL: &str = r#"
struct SwiGLUUniforms {
    rows: u32,
    inter_dim_vec4: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: SwiGLUUniforms;
@group(0) @binding(1) var<storage, read> gate_up: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    let total_elements = u.rows * u.inter_dim_vec4;
    if (tid >= total_elements) {
        return;
    }

    let r = tid / u.inter_dim_vec4;
    let c = tid % u.inter_dim_vec4;

    let stride_2x = 2u * u.inter_dim_vec4;
    let g = gate_up[r * stride_2x + c];
    let u_val = gate_up[r * stride_2x + u.inter_dim_vec4 + c];

    let ones = vec4<f32>(1.0);
    let sig = ones / (ones + exp(-g));
    output[tid] = (g * sig) * u_val;
}
"#;

/// Fused 128-bit vec4 SwiGLU Backward: writes contiguous d_gate_up [rows, 2 * inter_dim_vec4]
pub(crate) const SWIGLU_BACKWARD_WGSL: &str = r#"
struct SwiGLUUniforms {
    rows: u32,
    inter_dim_vec4: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: SwiGLUUniforms;
@group(0) @binding(1) var<storage, read> d_out: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gate_up: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> d_gate_up: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    let total_elements = u.rows * u.inter_dim_vec4;
    if (tid >= total_elements) {
        return;
    }

    let r = tid / u.inter_dim_vec4;
    let c = tid % u.inter_dim_vec4;
    let stride_2x = 2u * u.inter_dim_vec4;

    let grad = d_out[tid];
    let g = gate_up[r * stride_2x + c];
    let u_val = gate_up[r * stride_2x + u.inter_dim_vec4 + c];

    let ones = vec4<f32>(1.0);
    let sig = ones / (ones + exp(-g));
    let silu_g = g * sig;
    let d_silu = sig * (ones + g * (ones - sig));

    d_gate_up[r * stride_2x + c] = grad * u_val * d_silu;
    d_gate_up[r * stride_2x + u.inter_dim_vec4 + c] = grad * silu_g;
}
"#;
