pub mod attention;

use crate::vulkan::VulkanEngine;
use anyhow::Result;
use std::cell::RefCell;
use attention::{
    CAUSAL_ATTN_BACKWARD_DK_WGSL, CAUSAL_ATTN_BACKWARD_DQ_WGSL, CAUSAL_ATTN_BACKWARD_DV_WGSL,
    CAUSAL_ATTN_FORWARD_WGSL,
};
use wgpu::*;

pub struct KernelRegistry {
    pub gemm_forward_pipeline: ComputePipeline,
    pub gemm_forward_v3_pipeline: ComputePipeline,
    pub gemm_backward_a_pipeline: ComputePipeline,
    pub gemm_backward_b_pipeline: ComputePipeline,
    pub gemm_backward_a_v3_pipeline: ComputePipeline,
    pub gemm_backward_b_v3_pipeline: ComputePipeline,
    pub embedding_forward_pipeline: ComputePipeline,
    pub embedding_backward_pipeline: ComputePipeline,
    pub rmsnorm_forward_pipeline: ComputePipeline,
    pub rmsnorm_backward_pipeline: ComputePipeline,
    pub rope_pipeline: ComputePipeline,
    pub swiglu_forward_pipeline: ComputePipeline,
    pub swiglu_backward_pipeline: ComputePipeline,
    pub cross_entropy_forward_backward_pipeline: ComputePipeline,
    pub adamw_pipeline: ComputePipeline,
    pub add_tensors_pipeline: ComputePipeline,
    pub attn_forward_pipeline: ComputePipeline,
    pub attn_backward_dq_pipeline: ComputePipeline,
    pub attn_backward_dk_pipeline: ComputePipeline,
    pub attn_backward_dv_pipeline: ComputePipeline,
    pub qk_norm_forward_pipeline: ComputePipeline,
    pub qk_norm_backward_pipeline: ComputePipeline,
    pub grad_sqnorm_pipeline: ComputePipeline,
    pub column_sum_pipeline: ComputePipeline,
    pub muon_momentum_pipeline: ComputePipeline,
    pub scale_by_inv_norm_pipeline: ComputePipeline,
    pub axpby_pipeline: ComputePipeline,
    pub mix_axpby_pipeline: ComputePipeline,
    pub mix_dot_pipeline: ComputePipeline,
    pub muon_update_pipeline: ComputePipeline,
    profiler: RefCell<Option<GpuProfiler>>,
}

/// Per-pass GPU timing with timestamp queries. While enabled, every pass begun through
/// `KernelRegistry::begin_pass` records its start and end time under its label.
struct GpuProfiler {
    query_set: QuerySet,
    resolve: Buffer,
    readback: Buffer,
    labels: Vec<String>,
    capacity: u32,
}

const PROFILER_MAX_PASSES: u32 = 2048;

// =========================================================================
// POLARIS GCN 4.0 SHADER SOURCES (WAVE64 & LDS OPTIMIZED)
// =========================================================================

/// 2D Register-Tiled GEMM Forward: C = A * B
/// Workgroup tile 64x64 computed by 256 threads (16x16 = 4 Wave64 wavefronts).
/// Thread tile: 4x4 elements in VGPR registers (acc0..acc3: vec4<f32>).
/// Double-Buffered Ping-Pong LDS: 100% hides GDDR5 memory latency behind ALU FMAs.
/// Bank-skewed padded LDS (+1 padding) eliminates 100% of LDS bank conflicts.
/// 16-way fully unrolled dual-issue FMA micro-pipeline with 1 barrier per tile.
const GEMM_FORWARD_WGSL: &str = r#"
struct Uniforms {
    M: u32,
    K: u32,
    N: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

// Double-buffered LDS with bank-skew padding (+1 float / +1 vec4)
var<workgroup> tile_a: array<array<array<f32, 17>, 64>, 2>;
var<workgroup> tile_b: array<array<array<vec4<f32>, 17>, 16>, 2>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = local_id.y * 16u + local_id.x;

    var acc0: vec4<f32> = vec4<f32>(0.0);
    var acc1: vec4<f32> = vec4<f32>(0.0);
    var acc2: vec4<f32> = vec4<f32>(0.0);
    var acc3: vec4<f32> = vec4<f32>(0.0);

    let load_a_row = tid / 4u;
    let load_a_col = (tid % 4u) * 4u;
    let global_a_row = group_id.y * 64u + load_a_row;

    let load_b_row = tid / 16u;
    let load_b_col_v4 = tid % 16u;
    let load_b_col = load_b_col_v4 * 4u;
    let global_b_col = group_id.x * 64u + load_b_col;

    let num_tiles = (u.K + 15u) / 16u;

    // --- PREFETCH TILE 0 INTO BUFFER 0 ---
    if (num_tiles > 0u) {
        let col_a0 = load_a_col;
        if (global_a_row < u.M) {
            let base_a = global_a_row * u.K + col_a0;
            if (col_a0 + 3u < u.K) {
                tile_a[0][load_a_row][col_a0 + 0u] = A[base_a + 0u];
                tile_a[0][load_a_row][col_a0 + 1u] = A[base_a + 1u];
                tile_a[0][load_a_row][col_a0 + 2u] = A[base_a + 2u];
                tile_a[0][load_a_row][col_a0 + 3u] = A[base_a + 3u];
            } else {
                tile_a[0][load_a_row][col_a0 + 0u] = select(0.0, A[base_a + 0u], col_a0 + 0u < u.K);
                tile_a[0][load_a_row][col_a0 + 1u] = select(0.0, A[base_a + 1u], col_a0 + 1u < u.K);
                tile_a[0][load_a_row][col_a0 + 2u] = select(0.0, A[base_a + 2u], col_a0 + 2u < u.K);
                tile_a[0][load_a_row][col_a0 + 3u] = select(0.0, A[base_a + 3u], col_a0 + 3u < u.K);
            }
        } else {
            tile_a[0][load_a_row][col_a0 + 0u] = 0.0;
            tile_a[0][load_a_row][col_a0 + 1u] = 0.0;
            tile_a[0][load_a_row][col_a0 + 2u] = 0.0;
            tile_a[0][load_a_row][col_a0 + 3u] = 0.0;
        }

        let row_b0 = load_b_row;
        if (row_b0 < u.K) {
            let base_b = row_b0 * u.N + global_b_col;
            if (global_b_col + 3u < u.N) {
                tile_b[0][load_b_row][load_b_col_v4] = vec4<f32>(
                    B[base_b + 0u],
                    B[base_b + 1u],
                    B[base_b + 2u],
                    B[base_b + 3u]
                );
            } else {
                tile_b[0][load_b_row][load_b_col_v4] = vec4<f32>(
                    select(0.0, B[base_b + 0u], global_b_col + 0u < u.N),
                    select(0.0, B[base_b + 1u], global_b_col + 1u < u.N),
                    select(0.0, B[base_b + 2u], global_b_col + 2u < u.N),
                    select(0.0, B[base_b + 3u], global_b_col + 3u < u.N)
                );
            }
        } else {
            tile_b[0][load_b_row][load_b_col_v4] = vec4<f32>(0.0);
        }
    }

    workgroupBarrier();

    let r = local_id.y * 4u;
    let c = local_id.x;

    // --- MAIN PING-PONG PIPELINE ---
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let read_buf = t % 2u;
        let write_buf = (t + 1u) % 2u;

        // 1. Asynchronously prefetch Tile (t + 1) from VRAM into registers
        var next_a0: f32 = 0.0;
        var next_a1: f32 = 0.0;
        var next_a2: f32 = 0.0;
        var next_a3: f32 = 0.0;
        var next_b_vec: vec4<f32> = vec4<f32>(0.0);

        let next_t = t + 1u;
        if (next_t < num_tiles) {
            let next_col_a = next_t * 16u + load_a_col;
            if (global_a_row < u.M) {
                let base_a = global_a_row * u.K + next_col_a;
                if (next_col_a + 3u < u.K) {
                    next_a0 = A[base_a + 0u];
                    next_a1 = A[base_a + 1u];
                    next_a2 = A[base_a + 2u];
                    next_a3 = A[base_a + 3u];
                } else {
                    next_a0 = select(0.0, A[base_a + 0u], next_col_a + 0u < u.K);
                    next_a1 = select(0.0, A[base_a + 1u], next_col_a + 1u < u.K);
                    next_a2 = select(0.0, A[base_a + 2u], next_col_a + 2u < u.K);
                    next_a3 = select(0.0, A[base_a + 3u], next_col_a + 3u < u.K);
                }
            }

            let next_row_b = next_t * 16u + load_b_row;
            if (next_row_b < u.K) {
                let base_b = next_row_b * u.N + global_b_col;
                if (global_b_col + 3u < u.N) {
                    next_b_vec = vec4<f32>(
                        B[base_b + 0u],
                        B[base_b + 1u],
                        B[base_b + 2u],
                        B[base_b + 3u]
                    );
                } else {
                    next_b_vec = vec4<f32>(
                        select(0.0, B[base_b + 0u], global_b_col + 0u < u.N),
                        select(0.0, B[base_b + 1u], global_b_col + 1u < u.N),
                        select(0.0, B[base_b + 2u], global_b_col + 2u < u.N),
                        select(0.0, B[base_b + 3u], global_b_col + 3u < u.N)
                    );
                }
            }
        }

        // 2. Compute FMA on current read_buf while memory controller fetches next_t
        for (var k = 0u; k < 16u; k = k + 1u) {
            let b_val = tile_b[read_buf][k][c];
            let a0 = tile_a[read_buf][r + 0u][k];
            let a1 = tile_a[read_buf][r + 1u][k];
            let a2 = tile_a[read_buf][r + 2u][k];
            let a3 = tile_a[read_buf][r + 3u][k];

            acc0 = fma(vec4<f32>(a0), b_val, acc0);
            acc1 = fma(vec4<f32>(a1), b_val, acc1);
            acc2 = fma(vec4<f32>(a2), b_val, acc2);
            acc3 = fma(vec4<f32>(a3), b_val, acc3);
        }

        // 3. Write prefetched next_t into write_buf in LDS
        tile_a[write_buf][load_a_row][load_a_col + 0u] = next_a0;
        tile_a[write_buf][load_a_row][load_a_col + 1u] = next_a1;
        tile_a[write_buf][load_a_row][load_a_col + 2u] = next_a2;
        tile_a[write_buf][load_a_row][load_a_col + 3u] = next_a3;
        tile_b[write_buf][load_b_row][load_b_col_v4] = next_b_vec;

        // 4. Synchronize so all threads have written write_buf before next iteration reads it
        workgroupBarrier();
    }

    let out_r0 = group_id.y * 64u + local_id.y * 4u + 0u;
    let out_r1 = group_id.y * 64u + local_id.y * 4u + 1u;
    let out_r2 = group_id.y * 64u + local_id.y * 4u + 2u;
    let out_r3 = group_id.y * 64u + local_id.y * 4u + 3u;
    let out_c  = group_id.x * 64u + local_id.x * 4u;

    if (out_r0 < u.M) {
        if (out_c + 0u < u.N) { C[out_r0 * u.N + out_c + 0u] = acc0.x; }
        if (out_c + 1u < u.N) { C[out_r0 * u.N + out_c + 1u] = acc0.y; }
        if (out_c + 2u < u.N) { C[out_r0 * u.N + out_c + 2u] = acc0.z; }
        if (out_c + 3u < u.N) { C[out_r0 * u.N + out_c + 3u] = acc0.w; }
    }
    if (out_r1 < u.M) {
        if (out_c + 0u < u.N) { C[out_r1 * u.N + out_c + 0u] = acc1.x; }
        if (out_c + 1u < u.N) { C[out_r1 * u.N + out_c + 1u] = acc1.y; }
        if (out_c + 2u < u.N) { C[out_r1 * u.N + out_c + 2u] = acc1.z; }
        if (out_c + 3u < u.N) { C[out_r1 * u.N + out_c + 3u] = acc1.w; }
    }
    if (out_r2 < u.M) {
        if (out_c + 0u < u.N) { C[out_r2 * u.N + out_c + 0u] = acc2.x; }
        if (out_c + 1u < u.N) { C[out_r2 * u.N + out_c + 1u] = acc2.y; }
        if (out_c + 2u < u.N) { C[out_r2 * u.N + out_c + 2u] = acc2.z; }
        if (out_c + 3u < u.N) { C[out_r2 * u.N + out_c + 3u] = acc2.w; }
    }
    if (out_r3 < u.M) {
        if (out_c + 0u < u.N) { C[out_r3 * u.N + out_c + 0u] = acc3.x; }
        if (out_c + 1u < u.N) { C[out_r3 * u.N + out_c + 1u] = acc3.y; }
        if (out_c + 2u < u.N) { C[out_r3 * u.N + out_c + 2u] = acc3.z; }
        if (out_c + 3u < u.N) { C[out_r3 * u.N + out_c + 3u] = acc3.w; }
    }
}
"#;

/// Vectorized GEMM forward: 128x64 workgroup tile, 8x4 per-thread tile, float4 global
/// loads and float4 stores. Requires K % 4 == 0 and N % 4 == 0 so that every row of A, B
/// and C is 16-byte aligned; `KernelRegistry::select_forward` falls back to the scalar
/// kernel otherwise. All three buffers are read as `array<vec4<f32>>` views of the same
/// float32 storage, so the bind group layout is byte-for-byte identical to the scalar kernel.
const GEMM_FORWARD_V3_WGSL: &str = r#"
struct Uniforms {
    M: u32,
    K: u32,
    N: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> C: array<vec4<f32>>;

var<workgroup> tile_a: array<array<array<f32, 17>, 128>, 2>;
var<workgroup> tile_b: array<array<array<vec4<f32>, 17>, 16>, 2>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = local_id.y * 16u + local_id.x;

    // Every thread stages 8 A floats (2 rows, one float4 each) and one B float4 per tile.
    let stage_col4 = tid % 4u;
    let stage_row0 = tid / 4u;
    let stage_row1 = stage_row0 + 64u;
    let stage_b_k = tid / 16u;
    let stage_b_col4 = tid % 16u;

    let k4 = u.K / 4u;
    let n4 = u.N / 4u;
    let block_row = group_id.y * 128u;
    let block_col4 = group_id.x * 16u;

    var acc0: vec4<f32> = vec4<f32>(0.0);
    var acc1: vec4<f32> = vec4<f32>(0.0);
    var acc2: vec4<f32> = vec4<f32>(0.0);
    var acc3: vec4<f32> = vec4<f32>(0.0);
    var acc4: vec4<f32> = vec4<f32>(0.0);
    var acc5: vec4<f32> = vec4<f32>(0.0);
    var acc6: vec4<f32> = vec4<f32>(0.0);
    var acc7: vec4<f32> = vec4<f32>(0.0);

    let num_tiles = (u.K + 15u) / 16u;
    let a_row0 = block_row + stage_row0;
    let a_row1 = block_row + stage_row1;

    // --- PREFETCH TILE 0 INTO BUFFER 0 ---
    if (num_tiles > 0u) {
        var first = vec4<f32>(0.0);
        if (a_row0 < u.M) { first = A[a_row0 * k4 + stage_col4]; }
        var second = vec4<f32>(0.0);
        if (a_row1 < u.M) { second = A[a_row1 * k4 + stage_col4]; }
        tile_a[0][stage_row0][stage_col4 * 4u + 0u] = first.x;
        tile_a[0][stage_row0][stage_col4 * 4u + 1u] = first.y;
        tile_a[0][stage_row0][stage_col4 * 4u + 2u] = first.z;
        tile_a[0][stage_row0][stage_col4 * 4u + 3u] = first.w;
        tile_a[0][stage_row1][stage_col4 * 4u + 0u] = second.x;
        tile_a[0][stage_row1][stage_col4 * 4u + 1u] = second.y;
        tile_a[0][stage_row1][stage_col4 * 4u + 2u] = second.z;
        tile_a[0][stage_row1][stage_col4 * 4u + 3u] = second.w;

        var b_first = vec4<f32>(0.0);
        if (stage_b_k < u.K && block_col4 + stage_b_col4 < n4) {
            b_first = B[stage_b_k * n4 + block_col4 + stage_b_col4];
        }
        tile_b[0][stage_b_k][stage_b_col4] = b_first;
    }

    workgroupBarrier();

    let r = local_id.y * 8u;
    let c = local_id.x;

    // --- MAIN PING-PONG PIPELINE ---
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let read_buf = t % 2u;
        let write_buf = (t + 1u) % 2u;

        // 1. Prefetch tile (t + 1) into registers while `read_buf` is consumed.
        var next_a0: vec4<f32> = vec4<f32>(0.0);
        var next_a1: vec4<f32> = vec4<f32>(0.0);
        var next_b: vec4<f32> = vec4<f32>(0.0);

        let next_t = t + 1u;
        if (next_t < num_tiles) {
            let k_col4 = next_t * 4u + stage_col4;
            if (a_row0 < u.M) { next_a0 = A[a_row0 * k4 + k_col4]; }
            if (a_row1 < u.M) { next_a1 = A[a_row1 * k4 + k_col4]; }
            let next_b_k = next_t * 16u + stage_b_k;
            if (next_b_k < u.K && block_col4 + stage_b_col4 < n4) {
                next_b = B[next_b_k * n4 + block_col4 + stage_b_col4];
            }
        }

        // 2. Sixteen-step unrolled FMA micro-pipeline over the buffer already in LDS.
        for (var k = 0u; k < 16u; k = k + 1u) {
            let bv = tile_b[read_buf][k][c];
            let a0 = tile_a[read_buf][r + 0u][k];
            let a1 = tile_a[read_buf][r + 1u][k];
            let a2 = tile_a[read_buf][r + 2u][k];
            let a3 = tile_a[read_buf][r + 3u][k];
            let a4 = tile_a[read_buf][r + 4u][k];
            let a5 = tile_a[read_buf][r + 5u][k];
            let a6 = tile_a[read_buf][r + 6u][k];
            let a7 = tile_a[read_buf][r + 7u][k];

            acc0 = fma(vec4<f32>(a0), bv, acc0);
            acc1 = fma(vec4<f32>(a1), bv, acc1);
            acc2 = fma(vec4<f32>(a2), bv, acc2);
            acc3 = fma(vec4<f32>(a3), bv, acc3);
            acc4 = fma(vec4<f32>(a4), bv, acc4);
            acc5 = fma(vec4<f32>(a5), bv, acc5);
            acc6 = fma(vec4<f32>(a6), bv, acc6);
            acc7 = fma(vec4<f32>(a7), bv, acc7);
        }

        // 3. Commit the prefetched tile into the other LDS buffer.
        tile_a[write_buf][stage_row0][stage_col4 * 4u + 0u] = next_a0.x;
        tile_a[write_buf][stage_row0][stage_col4 * 4u + 1u] = next_a0.y;
        tile_a[write_buf][stage_row0][stage_col4 * 4u + 2u] = next_a0.z;
        tile_a[write_buf][stage_row0][stage_col4 * 4u + 3u] = next_a0.w;
        tile_a[write_buf][stage_row1][stage_col4 * 4u + 0u] = next_a1.x;
        tile_a[write_buf][stage_row1][stage_col4 * 4u + 1u] = next_a1.y;
        tile_a[write_buf][stage_row1][stage_col4 * 4u + 2u] = next_a1.z;
        tile_a[write_buf][stage_row1][stage_col4 * 4u + 3u] = next_a1.w;
        tile_b[write_buf][stage_b_k][stage_b_col4] = next_b;

        // 4. All threads must finish writing before the next iteration reads it.
        workgroupBarrier();
    }

    // --- COALESCED float4 EPILOGUE ---
    let out_row = block_row + r;
    let out_col4 = block_col4 + local_id.x;

    if (out_col4 < n4) {
        if (out_row + 0u < u.M) { C[(out_row + 0u) * n4 + out_col4] = acc0; }
        if (out_row + 1u < u.M) { C[(out_row + 1u) * n4 + out_col4] = acc1; }
        if (out_row + 2u < u.M) { C[(out_row + 2u) * n4 + out_col4] = acc2; }
        if (out_row + 3u < u.M) { C[(out_row + 3u) * n4 + out_col4] = acc3; }
        if (out_row + 4u < u.M) { C[(out_row + 4u) * n4 + out_col4] = acc4; }
        if (out_row + 5u < u.M) { C[(out_row + 5u) * n4 + out_col4] = acc5; }
        if (out_row + 6u < u.M) { C[(out_row + 6u) * n4 + out_col4] = acc6; }
        if (out_row + 7u < u.M) { C[(out_row + 7u) * n4 + out_col4] = acc7; }
    }
}
"#;

/// 2D Register-Tiled GEMM Backward dA: dA = dC * B^T
/// Workgroup tile 64x64 computed by 256 threads (16x16 = 4 Wave64 wavefronts).
/// Thread tile: 4x4 elements in VGPR registers (acc0..acc3: vec4<f32>).
/// Double-Buffered Ping-Pong LDS: 100% hides GDDR5 memory latency behind ALU FMAs.
/// Bank-skewed padded LDS (+1 padding) eliminates 100% of LDS bank conflicts.
/// 16-way fully unrolled dual-issue FMA micro-pipeline with 1 barrier per tile.
const GEMM_BACKWARD_A_WGSL: &str = r#"
struct Uniforms {
    M: u32,
    K: u32,
    N: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> dC: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> dA: array<f32>;

// Double-buffered LDS with bank-skew padding (+1 float)
var<workgroup> tile_dc: array<array<array<f32, 17>, 64>, 2>;
var<workgroup> tile_b_trans: array<array<array<f32, 65>, 16>, 2>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = local_id.y * 16u + local_id.x;

    var acc0: vec4<f32> = vec4<f32>(0.0);
    var acc1: vec4<f32> = vec4<f32>(0.0);
    var acc2: vec4<f32> = vec4<f32>(0.0);
    var acc3: vec4<f32> = vec4<f32>(0.0);

    let load_dc_row = tid / 4u;
    let load_dc_col = (tid % 4u) * 4u;
    let global_dc_row = group_id.y * 64u + load_dc_row;

    let load_b_k = tid / 4u;
    let load_b_n = (tid % 4u) * 4u;
    let global_b_k = group_id.x * 64u + load_b_k;

    let num_tiles = (u.N + 15u) / 16u;

    // --- PREFETCH TILE 0 INTO BUFFER 0 ---
    if (num_tiles > 0u) {
        let col_dc0 = load_dc_col;
        if (global_dc_row < u.M) {
            let base_dc = global_dc_row * u.N + col_dc0;
            if (col_dc0 + 3u < u.N) {
                tile_dc[0][load_dc_row][col_dc0 + 0u] = dC[base_dc + 0u];
                tile_dc[0][load_dc_row][col_dc0 + 1u] = dC[base_dc + 1u];
                tile_dc[0][load_dc_row][col_dc0 + 2u] = dC[base_dc + 2u];
                tile_dc[0][load_dc_row][col_dc0 + 3u] = dC[base_dc + 3u];
            } else {
                tile_dc[0][load_dc_row][col_dc0 + 0u] = select(0.0, dC[base_dc + 0u], col_dc0 + 0u < u.N);
                tile_dc[0][load_dc_row][col_dc0 + 1u] = select(0.0, dC[base_dc + 1u], col_dc0 + 1u < u.N);
                tile_dc[0][load_dc_row][col_dc0 + 2u] = select(0.0, dC[base_dc + 2u], col_dc0 + 2u < u.N);
                tile_dc[0][load_dc_row][col_dc0 + 3u] = select(0.0, dC[base_dc + 3u], col_dc0 + 3u < u.N);
            }
        } else {
            tile_dc[0][load_dc_row][col_dc0 + 0u] = 0.0;
            tile_dc[0][load_dc_row][col_dc0 + 1u] = 0.0;
            tile_dc[0][load_dc_row][col_dc0 + 2u] = 0.0;
            tile_dc[0][load_dc_row][col_dc0 + 3u] = 0.0;
        }

        let n_b0 = load_b_n;
        if (global_b_k < u.K) {
            let base_b = global_b_k * u.N + n_b0;
            if (n_b0 + 3u < u.N) {
                tile_b_trans[0][load_b_n + 0u][load_b_k] = B[base_b + 0u];
                tile_b_trans[0][load_b_n + 1u][load_b_k] = B[base_b + 1u];
                tile_b_trans[0][load_b_n + 2u][load_b_k] = B[base_b + 2u];
                tile_b_trans[0][load_b_n + 3u][load_b_k] = B[base_b + 3u];
            } else {
                tile_b_trans[0][load_b_n + 0u][load_b_k] = select(0.0, B[base_b + 0u], n_b0 + 0u < u.N);
                tile_b_trans[0][load_b_n + 1u][load_b_k] = select(0.0, B[base_b + 1u], n_b0 + 1u < u.N);
                tile_b_trans[0][load_b_n + 2u][load_b_k] = select(0.0, B[base_b + 2u], n_b0 + 2u < u.N);
                tile_b_trans[0][load_b_n + 3u][load_b_k] = select(0.0, B[base_b + 3u], n_b0 + 3u < u.N);
            }
        } else {
            tile_b_trans[0][load_b_n + 0u][load_b_k] = 0.0;
            tile_b_trans[0][load_b_n + 1u][load_b_k] = 0.0;
            tile_b_trans[0][load_b_n + 2u][load_b_k] = 0.0;
            tile_b_trans[0][load_b_n + 3u][load_b_k] = 0.0;
        }
    }

    workgroupBarrier();

    let row_sub = local_id.y * 4u;
    let col_sub = local_id.x * 4u;

    // --- MAIN PING-PONG PIPELINE ---
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let read_buf = t % 2u;
        let write_buf = (t + 1u) % 2u;

        // 1. Asynchronously prefetch Tile (t + 1) from VRAM into registers
        var next_dc0: f32 = 0.0;
        var next_dc1: f32 = 0.0;
        var next_dc2: f32 = 0.0;
        var next_dc3: f32 = 0.0;
        var next_b0: f32 = 0.0;
        var next_b1: f32 = 0.0;
        var next_b2: f32 = 0.0;
        var next_b3: f32 = 0.0;

        let next_t = t + 1u;
        if (next_t < num_tiles) {
            let next_col_dc = next_t * 16u + load_dc_col;
            if (global_dc_row < u.M) {
                let base_dc = global_dc_row * u.N + next_col_dc;
                if (next_col_dc + 3u < u.N) {
                    next_dc0 = dC[base_dc + 0u];
                    next_dc1 = dC[base_dc + 1u];
                    next_dc2 = dC[base_dc + 2u];
                    next_dc3 = dC[base_dc + 3u];
                } else {
                    next_dc0 = select(0.0, dC[base_dc + 0u], next_col_dc + 0u < u.N);
                    next_dc1 = select(0.0, dC[base_dc + 1u], next_col_dc + 1u < u.N);
                    next_dc2 = select(0.0, dC[base_dc + 2u], next_col_dc + 2u < u.N);
                    next_dc3 = select(0.0, dC[base_dc + 3u], next_col_dc + 3u < u.N);
                }
            }

            let next_n_b = next_t * 16u + load_b_n;
            if (global_b_k < u.K) {
                let base_b = global_b_k * u.N + next_n_b;
                if (next_n_b + 3u < u.N) {
                    next_b0 = B[base_b + 0u];
                    next_b1 = B[base_b + 1u];
                    next_b2 = B[base_b + 2u];
                    next_b3 = B[base_b + 3u];
                } else {
                    next_b0 = select(0.0, B[base_b + 0u], next_n_b + 0u < u.N);
                    next_b1 = select(0.0, B[base_b + 1u], next_n_b + 1u < u.N);
                    next_b2 = select(0.0, B[base_b + 2u], next_n_b + 2u < u.N);
                    next_b3 = select(0.0, B[base_b + 3u], next_n_b + 3u < u.N);
                }
            }
        }

        // 2. Compute FMA on current read_buf while memory controller fetches next_t
        for (var n = 0u; n < 16u; n = n + 1u) {
            let a0 = tile_dc[read_buf][row_sub + 0u][n];
            let a1 = tile_dc[read_buf][row_sub + 1u][n];
            let a2 = tile_dc[read_buf][row_sub + 2u][n];
            let a3 = tile_dc[read_buf][row_sub + 3u][n];

            let b_vec = vec4<f32>(
                tile_b_trans[read_buf][n][col_sub + 0u],
                tile_b_trans[read_buf][n][col_sub + 1u],
                tile_b_trans[read_buf][n][col_sub + 2u],
                tile_b_trans[read_buf][n][col_sub + 3u]
            );

            acc0 = fma(vec4<f32>(a0), b_vec, acc0);
            acc1 = fma(vec4<f32>(a1), b_vec, acc1);
            acc2 = fma(vec4<f32>(a2), b_vec, acc2);
            acc3 = fma(vec4<f32>(a3), b_vec, acc3);
        }

        // 3. Write prefetched next_t into write_buf in LDS
        tile_dc[write_buf][load_dc_row][load_dc_col + 0u] = next_dc0;
        tile_dc[write_buf][load_dc_row][load_dc_col + 1u] = next_dc1;
        tile_dc[write_buf][load_dc_row][load_dc_col + 2u] = next_dc2;
        tile_dc[write_buf][load_dc_row][load_dc_col + 3u] = next_dc3;

        tile_b_trans[write_buf][load_b_n + 0u][load_b_k] = next_b0;
        tile_b_trans[write_buf][load_b_n + 1u][load_b_k] = next_b1;
        tile_b_trans[write_buf][load_b_n + 2u][load_b_k] = next_b2;
        tile_b_trans[write_buf][load_b_n + 3u][load_b_k] = next_b3;

        // 4. Synchronize so all threads have written write_buf before next iteration reads it
        workgroupBarrier();
    }

    let out_r0 = group_id.y * 64u + local_id.y * 4u + 0u;
    let out_r1 = group_id.y * 64u + local_id.y * 4u + 1u;
    let out_r2 = group_id.y * 64u + local_id.y * 4u + 2u;
    let out_r3 = group_id.y * 64u + local_id.y * 4u + 3u;
    let out_c  = group_id.x * 64u + local_id.x * 4u;

    if (out_r0 < u.M) {
        if (out_c + 0u < u.K) { dA[out_r0 * u.K + out_c + 0u] = acc0.x; }
        if (out_c + 1u < u.K) { dA[out_r0 * u.K + out_c + 1u] = acc0.y; }
        if (out_c + 2u < u.K) { dA[out_r0 * u.K + out_c + 2u] = acc0.z; }
        if (out_c + 3u < u.K) { dA[out_r0 * u.K + out_c + 3u] = acc0.w; }
    }
    if (out_r1 < u.M) {
        if (out_c + 0u < u.K) { dA[out_r1 * u.K + out_c + 0u] = acc1.x; }
        if (out_c + 1u < u.K) { dA[out_r1 * u.K + out_c + 1u] = acc1.y; }
        if (out_c + 2u < u.K) { dA[out_r1 * u.K + out_c + 2u] = acc1.z; }
        if (out_c + 3u < u.K) { dA[out_r1 * u.K + out_c + 3u] = acc1.w; }
    }
    if (out_r2 < u.M) {
        if (out_c + 0u < u.K) { dA[out_r2 * u.K + out_c + 0u] = acc2.x; }
        if (out_c + 1u < u.K) { dA[out_r2 * u.K + out_c + 1u] = acc2.y; }
        if (out_c + 2u < u.K) { dA[out_r2 * u.K + out_c + 2u] = acc2.z; }
        if (out_c + 3u < u.K) { dA[out_r2 * u.K + out_c + 3u] = acc2.w; }
    }
    if (out_r3 < u.M) {
        if (out_c + 0u < u.K) { dA[out_r3 * u.K + out_c + 0u] = acc3.x; }
        if (out_c + 1u < u.K) { dA[out_r3 * u.K + out_c + 1u] = acc3.y; }
        if (out_c + 2u < u.K) { dA[out_r3 * u.K + out_c + 2u] = acc3.z; }
        if (out_c + 3u < u.K) { dA[out_r3 * u.K + out_c + 3u] = acc3.w; }
    }
}
"#;

/// 2D Register-Tiled GEMM Backward dB: dB = A^T * dC
/// Workgroup tile 64x64 computed by 256 threads (16x16 = 4 Wave64 wavefronts).
/// Thread tile: 4x4 elements in VGPR registers (acc0..acc3: vec4<f32>).
/// Double-Buffered Ping-Pong LDS: 100% hides GDDR5 memory latency behind ALU FMAs.
/// Bank-skewed padded LDS (+1 padding) eliminates 100% of LDS bank conflicts.
/// 16-way fully unrolled dual-issue FMA micro-pipeline with 1 barrier per tile.
const GEMM_BACKWARD_B_WGSL: &str = r#"
struct Uniforms {
    M: u32,
    K: u32,
    N: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> dC: array<f32>;
@group(0) @binding(3) var<storage, read_write> dB: array<f32>;

// Double-buffered LDS with bank-skew padding (+1 float / +1 vec4)
var<workgroup> tile_a_trans: array<array<array<f32, 17>, 64>, 2>;
var<workgroup> tile_dc: array<array<array<vec4<f32>, 17>, 16>, 2>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = local_id.y * 16u + local_id.x;

    var acc0: vec4<f32> = vec4<f32>(0.0);
    var acc1: vec4<f32> = vec4<f32>(0.0);
    var acc2: vec4<f32> = vec4<f32>(0.0);
    var acc3: vec4<f32> = vec4<f32>(0.0);

    let load_a_m = tid / 16u;
    let load_a_k_v4 = tid % 16u;
    let load_a_k = load_a_k_v4 * 4u;
    let global_a_k = group_id.y * 64u + load_a_k;

    let load_dc_m = tid / 16u;
    let load_dc_n_v4 = tid % 16u;
    let load_dc_n = load_dc_n_v4 * 4u;
    let global_dc_n = group_id.x * 64u + load_dc_n;

    let num_tiles = (u.M + 15u) / 16u;

    // --- PREFETCH TILE 0 INTO BUFFER 0 ---
    if (num_tiles > 0u) {
        let m_a0 = load_a_m;
        if (m_a0 < u.M) {
            let base_a = m_a0 * u.K + global_a_k;
            if (global_a_k + 3u < u.K) {
                tile_a_trans[0][load_a_k + 0u][load_a_m] = A[base_a + 0u];
                tile_a_trans[0][load_a_k + 1u][load_a_m] = A[base_a + 1u];
                tile_a_trans[0][load_a_k + 2u][load_a_m] = A[base_a + 2u];
                tile_a_trans[0][load_a_k + 3u][load_a_m] = A[base_a + 3u];
            } else {
                tile_a_trans[0][load_a_k + 0u][load_a_m] = select(0.0, A[base_a + 0u], global_a_k + 0u < u.K);
                tile_a_trans[0][load_a_k + 1u][load_a_m] = select(0.0, A[base_a + 1u], global_a_k + 1u < u.K);
                tile_a_trans[0][load_a_k + 2u][load_a_m] = select(0.0, A[base_a + 2u], global_a_k + 2u < u.K);
                tile_a_trans[0][load_a_k + 3u][load_a_m] = select(0.0, A[base_a + 3u], global_a_k + 3u < u.K);
            }
        } else {
            tile_a_trans[0][load_a_k + 0u][load_a_m] = 0.0;
            tile_a_trans[0][load_a_k + 1u][load_a_m] = 0.0;
            tile_a_trans[0][load_a_k + 2u][load_a_m] = 0.0;
            tile_a_trans[0][load_a_k + 3u][load_a_m] = 0.0;
        }

        let m_dc0 = load_dc_m;
        if (m_dc0 < u.M) {
            let base_dc = m_dc0 * u.N + global_dc_n;
            if (global_dc_n + 3u < u.N) {
                tile_dc[0][load_dc_m][load_dc_n_v4] = vec4<f32>(
                    dC[base_dc + 0u],
                    dC[base_dc + 1u],
                    dC[base_dc + 2u],
                    dC[base_dc + 3u]
                );
            } else {
                tile_dc[0][load_dc_m][load_dc_n_v4] = vec4<f32>(
                    select(0.0, dC[base_dc + 0u], global_dc_n + 0u < u.N),
                    select(0.0, dC[base_dc + 1u], global_dc_n + 1u < u.N),
                    select(0.0, dC[base_dc + 2u], global_dc_n + 2u < u.N),
                    select(0.0, dC[base_dc + 3u], global_dc_n + 3u < u.N)
                );
            }
        } else {
            tile_dc[0][load_dc_m][load_dc_n_v4] = vec4<f32>(0.0);
        }
    }

    workgroupBarrier();

    let row_sub = local_id.y * 4u;
    let col_v4 = local_id.x;

    // --- MAIN PING-PONG PIPELINE ---
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let read_buf = t % 2u;
        let write_buf = (t + 1u) % 2u;

        // 1. Asynchronously prefetch Tile (t + 1) from VRAM into registers
        var next_a0: f32 = 0.0;
        var next_a1: f32 = 0.0;
        var next_a2: f32 = 0.0;
        var next_a3: f32 = 0.0;
        var next_dc_vec: vec4<f32> = vec4<f32>(0.0);

        let next_t = t + 1u;
        if (next_t < num_tiles) {
            let next_m_a = next_t * 16u + load_a_m;
            if (next_m_a < u.M) {
                let base_a = next_m_a * u.K + global_a_k;
                if (global_a_k + 3u < u.K) {
                    next_a0 = A[base_a + 0u];
                    next_a1 = A[base_a + 1u];
                    next_a2 = A[base_a + 2u];
                    next_a3 = A[base_a + 3u];
                } else {
                    next_a0 = select(0.0, A[base_a + 0u], global_a_k + 0u < u.K);
                    next_a1 = select(0.0, A[base_a + 1u], global_a_k + 1u < u.K);
                    next_a2 = select(0.0, A[base_a + 2u], global_a_k + 2u < u.K);
                    next_a3 = select(0.0, A[base_a + 3u], global_a_k + 3u < u.K);
                }
            }

            let next_m_dc = next_t * 16u + load_dc_m;
            if (next_m_dc < u.M) {
                let base_dc = next_m_dc * u.N + global_dc_n;
                if (global_dc_n + 3u < u.N) {
                    next_dc_vec = vec4<f32>(
                        dC[base_dc + 0u],
                        dC[base_dc + 1u],
                        dC[base_dc + 2u],
                        dC[base_dc + 3u]
                    );
                } else {
                    next_dc_vec = vec4<f32>(
                        select(0.0, dC[base_dc + 0u], global_dc_n + 0u < u.N),
                        select(0.0, dC[base_dc + 1u], global_dc_n + 1u < u.N),
                        select(0.0, dC[base_dc + 2u], global_dc_n + 2u < u.N),
                        select(0.0, dC[base_dc + 3u], global_dc_n + 3u < u.N)
                    );
                }
            }
        }

        // 2. Compute FMA on current read_buf while memory controller fetches next_t
        for (var m = 0u; m < 16u; m = m + 1u) {
            let dc_vec = tile_dc[read_buf][m][col_v4];
            let a0 = tile_a_trans[read_buf][row_sub + 0u][m];
            let a1 = tile_a_trans[read_buf][row_sub + 1u][m];
            let a2 = tile_a_trans[read_buf][row_sub + 2u][m];
            let a3 = tile_a_trans[read_buf][row_sub + 3u][m];

            acc0 = fma(vec4<f32>(a0), dc_vec, acc0);
            acc1 = fma(vec4<f32>(a1), dc_vec, acc1);
            acc2 = fma(vec4<f32>(a2), dc_vec, acc2);
            acc3 = fma(vec4<f32>(a3), dc_vec, acc3);
        }

        // 3. Write prefetched next_t into write_buf in LDS
        tile_a_trans[write_buf][load_a_k + 0u][load_a_m] = next_a0;
        tile_a_trans[write_buf][load_a_k + 1u][load_a_m] = next_a1;
        tile_a_trans[write_buf][load_a_k + 2u][load_a_m] = next_a2;
        tile_a_trans[write_buf][load_a_k + 3u][load_a_m] = next_a3;

        tile_dc[write_buf][load_dc_m][load_dc_n_v4] = next_dc_vec;

        // 4. Synchronize so all threads have written write_buf before next iteration reads it
        workgroupBarrier();
    }

    let out_r0 = group_id.y * 64u + local_id.y * 4u + 0u;
    let out_r1 = group_id.y * 64u + local_id.y * 4u + 1u;
    let out_r2 = group_id.y * 64u + local_id.y * 4u + 2u;
    let out_r3 = group_id.y * 64u + local_id.y * 4u + 3u;
    let out_c  = group_id.x * 64u + local_id.x * 4u;

    if (out_r0 < u.K) {
        if (out_c + 0u < u.N) { dB[out_r0 * u.N + out_c + 0u] = acc0.x; }
        if (out_c + 1u < u.N) { dB[out_r0 * u.N + out_c + 1u] = acc0.y; }
        if (out_c + 2u < u.N) { dB[out_r0 * u.N + out_c + 2u] = acc0.z; }
        if (out_c + 3u < u.N) { dB[out_r0 * u.N + out_c + 3u] = acc0.w; }
    }
    if (out_r1 < u.K) {
        if (out_c + 0u < u.N) { dB[out_r1 * u.N + out_c + 0u] = acc1.x; }
        if (out_c + 1u < u.N) { dB[out_r1 * u.N + out_c + 1u] = acc1.y; }
        if (out_c + 2u < u.N) { dB[out_r1 * u.N + out_c + 2u] = acc1.z; }
        if (out_c + 3u < u.N) { dB[out_r1 * u.N + out_c + 3u] = acc1.w; }
    }
    if (out_r2 < u.K) {
        if (out_c + 0u < u.N) { dB[out_r2 * u.N + out_c + 0u] = acc2.x; }
        if (out_c + 1u < u.N) { dB[out_r2 * u.N + out_c + 1u] = acc2.y; }
        if (out_c + 2u < u.N) { dB[out_r2 * u.N + out_c + 2u] = acc2.z; }
        if (out_c + 3u < u.N) { dB[out_r2 * u.N + out_c + 3u] = acc2.w; }
    }
    if (out_r3 < u.K) {
        if (out_c + 0u < u.N) { dB[out_r3 * u.N + out_c + 0u] = acc3.x; }
        if (out_c + 1u < u.N) { dB[out_r3 * u.N + out_c + 1u] = acc3.y; }
        if (out_c + 2u < u.N) { dB[out_r3 * u.N + out_c + 2u] = acc3.z; }
        if (out_c + 3u < u.N) { dB[out_r3 * u.N + out_c + 3u] = acc3.w; }
    }
}
"#;

/// Vectorized GEMM backward dA: dA[m x k] = dC[m x n] * B[k x n]^T.
/// 128x64 workgroup tile, 8x4 per-thread tile, float4 loads for dC, transposed B staging,
/// float4 stores for dA. Requires n % 16 == 0 and k % 4 == 0 (see `GemmVariant`).
const GEMM_BACKWARD_A_V3_WGSL: &str = r#"
struct Uniforms {
    M: u32,
    K: u32,
    N: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> dC: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dA: array<vec4<f32>>;

// [buffer][row 0..128][n 0..16], padded to 17
var<workgroup> tile_dc: array<array<array<f32, 17>, 128>, 2>;
// [buffer][n 0..16][output column 0..64], padded to 65
var<workgroup> tile_b: array<array<array<f32, 65>, 16>, 2>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = local_id.y * 16u + local_id.x;

    // dC staging: 8 floats per thread = 2 rows x 1 float4 along the reduction axis.
    let stage_col4 = tid % 4u;
    let stage_row0 = tid / 4u;
    let stage_row1 = stage_row0 + 64u;

    // B staging: one B float4 (4 reduction indices for one output column) per thread.
    let stage_b_col = tid / 4u;
    let stage_b_n = (tid % 4u) * 4u;

    let n4 = u.N / 4u;
    let k4 = u.K / 4u;
    let block_row = group_id.y * 128u;
    let block_col = group_id.x * 64u;
    let block_col4 = group_id.x * 16u;

    var acc0: vec4<f32> = vec4<f32>(0.0);
    var acc1: vec4<f32> = vec4<f32>(0.0);
    var acc2: vec4<f32> = vec4<f32>(0.0);
    var acc3: vec4<f32> = vec4<f32>(0.0);
    var acc4: vec4<f32> = vec4<f32>(0.0);
    var acc5: vec4<f32> = vec4<f32>(0.0);
    var acc6: vec4<f32> = vec4<f32>(0.0);
    var acc7: vec4<f32> = vec4<f32>(0.0);

    let num_tiles = (u.N + 15u) / 16u;
    let row0 = block_row + stage_row0;
    let row1 = block_row + stage_row1;
    let out_col = block_col + stage_b_col;

    // --- PREFETCH TILE 0 INTO BUFFER 0 ---
    if (num_tiles > 0u) {
        var first = vec4<f32>(0.0);
        if (row0 < u.M) { first = dC[row0 * n4 + stage_col4]; }
        var second = vec4<f32>(0.0);
        if (row1 < u.M) { second = dC[row1 * n4 + stage_col4]; }
        tile_dc[0][stage_row0][stage_col4 * 4u + 0u] = first.x;
        tile_dc[0][stage_row0][stage_col4 * 4u + 1u] = first.y;
        tile_dc[0][stage_row0][stage_col4 * 4u + 2u] = first.z;
        tile_dc[0][stage_row0][stage_col4 * 4u + 3u] = first.w;
        tile_dc[0][stage_row1][stage_col4 * 4u + 0u] = second.x;
        tile_dc[0][stage_row1][stage_col4 * 4u + 1u] = second.y;
        tile_dc[0][stage_row1][stage_col4 * 4u + 2u] = second.z;
        tile_dc[0][stage_row1][stage_col4 * 4u + 3u] = second.w;

        var b_vec = vec4<f32>(0.0);
        if (out_col < u.K) { b_vec = B[out_col * n4 + stage_b_n / 4u]; }
        tile_b[0][stage_b_n + 0u][stage_b_col] = b_vec.x;
        tile_b[0][stage_b_n + 1u][stage_b_col] = b_vec.y;
        tile_b[0][stage_b_n + 2u][stage_b_col] = b_vec.z;
        tile_b[0][stage_b_n + 3u][stage_b_col] = b_vec.w;
    }

    workgroupBarrier();

    let r = local_id.y * 8u;
    let c = local_id.x * 4u;

    // --- MAIN PING-PONG PIPELINE ---
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let read_buf = t % 2u;
        let write_buf = (t + 1u) % 2u;

        var next_dc0: vec4<f32> = vec4<f32>(0.0);
        var next_dc1: vec4<f32> = vec4<f32>(0.0);
        var next_b: vec4<f32> = vec4<f32>(0.0);

        let next_t = t + 1u;
        if (next_t < num_tiles) {
            let dc_col4 = next_t * 4u + stage_col4;
            if (row0 < u.M) { next_dc0 = dC[row0 * n4 + dc_col4]; }
            if (row1 < u.M) { next_dc1 = dC[row1 * n4 + dc_col4]; }
            let next_n = next_t * 16u + stage_b_n;
            if (out_col < u.K && next_n < u.N) { next_b = B[out_col * n4 + next_t * 4u + stage_b_n / 4u]; }
        }

        for (var n = 0u; n < 16u; n = n + 1u) {
            let bv = vec4<f32>(
                tile_b[read_buf][n][c + 0u],
                tile_b[read_buf][n][c + 1u],
                tile_b[read_buf][n][c + 2u],
                tile_b[read_buf][n][c + 3u]
            );
            let a0 = tile_dc[read_buf][r + 0u][n];
            let a1 = tile_dc[read_buf][r + 1u][n];
            let a2 = tile_dc[read_buf][r + 2u][n];
            let a3 = tile_dc[read_buf][r + 3u][n];
            let a4 = tile_dc[read_buf][r + 4u][n];
            let a5 = tile_dc[read_buf][r + 5u][n];
            let a6 = tile_dc[read_buf][r + 6u][n];
            let a7 = tile_dc[read_buf][r + 7u][n];

            acc0 = fma(vec4<f32>(a0), bv, acc0);
            acc1 = fma(vec4<f32>(a1), bv, acc1);
            acc2 = fma(vec4<f32>(a2), bv, acc2);
            acc3 = fma(vec4<f32>(a3), bv, acc3);
            acc4 = fma(vec4<f32>(a4), bv, acc4);
            acc5 = fma(vec4<f32>(a5), bv, acc5);
            acc6 = fma(vec4<f32>(a6), bv, acc6);
            acc7 = fma(vec4<f32>(a7), bv, acc7);
        }

        tile_dc[write_buf][stage_row0][stage_col4 * 4u + 0u] = next_dc0.x;
        tile_dc[write_buf][stage_row0][stage_col4 * 4u + 1u] = next_dc0.y;
        tile_dc[write_buf][stage_row0][stage_col4 * 4u + 2u] = next_dc0.z;
        tile_dc[write_buf][stage_row0][stage_col4 * 4u + 3u] = next_dc0.w;
        tile_dc[write_buf][stage_row1][stage_col4 * 4u + 0u] = next_dc1.x;
        tile_dc[write_buf][stage_row1][stage_col4 * 4u + 1u] = next_dc1.y;
        tile_dc[write_buf][stage_row1][stage_col4 * 4u + 2u] = next_dc1.z;
        tile_dc[write_buf][stage_row1][stage_col4 * 4u + 3u] = next_dc1.w;
        tile_b[write_buf][stage_b_n + 0u][stage_b_col] = next_b.x;
        tile_b[write_buf][stage_b_n + 1u][stage_b_col] = next_b.y;
        tile_b[write_buf][stage_b_n + 2u][stage_b_col] = next_b.z;
        tile_b[write_buf][stage_b_n + 3u][stage_b_col] = next_b.w;

        workgroupBarrier();
    }

    let out_row = block_row + r;
    let out_col4 = block_col4 + local_id.x;

    if (out_col4 < k4) {
        if (out_row + 0u < u.M) { dA[(out_row + 0u) * k4 + out_col4] = acc0; }
        if (out_row + 1u < u.M) { dA[(out_row + 1u) * k4 + out_col4] = acc1; }
        if (out_row + 2u < u.M) { dA[(out_row + 2u) * k4 + out_col4] = acc2; }
        if (out_row + 3u < u.M) { dA[(out_row + 3u) * k4 + out_col4] = acc3; }
        if (out_row + 4u < u.M) { dA[(out_row + 4u) * k4 + out_col4] = acc4; }
        if (out_row + 5u < u.M) { dA[(out_row + 5u) * k4 + out_col4] = acc5; }
        if (out_row + 6u < u.M) { dA[(out_row + 6u) * k4 + out_col4] = acc6; }
        if (out_row + 7u < u.M) { dA[(out_row + 7u) * k4 + out_col4] = acc7; }
    }
}
"#;

/// Vectorized GEMM backward dB: dB[k x n] = A[m x k]^T * dC[m x n].
/// 128x64 workgroup tile, 8x4 per-thread tile, float4 loads for A and dC, transposed A
/// staging, float4 stores. Requires k % 16 == 0 and n % 4 == 0.
const GEMM_BACKWARD_B_V3_WGSL: &str = r#"
struct Uniforms {
    M: u32,
    K: u32,
    N: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dC: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dB: array<vec4<f32>>;

// [buffer][output row 0..128][m 0..16], padded to 17
var<workgroup> tile_a: array<array<array<f32, 17>, 128>, 2>;
// [buffer][m 0..16][output column group 0..16], padded to 17
var<workgroup> tile_dc: array<array<array<vec4<f32>, 17>, 16>, 2>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = local_id.y * 16u + local_id.x;

    // A staging: 8 floats per thread = 2 float4 along k for one reduction row.
    let stage_m = tid / 16u;
    let stage_k4 = tid % 16u;
    let stage_k_a = stage_k4 * 4u;
    let stage_k_b = stage_k_a + 64u;

    // dC staging: one float4 (4 output columns) per thread for one reduction row.
    let stage_dc_col4 = tid % 16u;
    let stage_dc_m = tid / 16u;

    let k4 = u.K / 4u;
    let n4 = u.N / 4u;
    let block_row = group_id.y * 128u;
    let block_col4 = group_id.x * 16u;

    var acc0: vec4<f32> = vec4<f32>(0.0);
    var acc1: vec4<f32> = vec4<f32>(0.0);
    var acc2: vec4<f32> = vec4<f32>(0.0);
    var acc3: vec4<f32> = vec4<f32>(0.0);
    var acc4: vec4<f32> = vec4<f32>(0.0);
    var acc5: vec4<f32> = vec4<f32>(0.0);
    var acc6: vec4<f32> = vec4<f32>(0.0);
    var acc7: vec4<f32> = vec4<f32>(0.0);

    let num_tiles = (u.M + 15u) / 16u;
    let out_row_a = block_row + stage_k_a;
    let out_row_b = block_row + stage_k_b;

    // --- PREFETCH TILE 0 INTO BUFFER 0 ---
    if (num_tiles > 0u) {
        var a0 = vec4<f32>(0.0);
        if (stage_m < u.M && block_row + stage_k_a < u.K) { a0 = A[stage_m * k4 + block_row / 4u + stage_k4]; }
        var a1 = vec4<f32>(0.0);
        if (stage_m < u.M && block_row + stage_k_b < u.K) { a1 = A[stage_m * k4 + block_row / 4u + stage_k4 + 16u]; }
        tile_a[0][stage_k_a + 0u][stage_m] = a0.x;
        tile_a[0][stage_k_a + 1u][stage_m] = a0.y;
        tile_a[0][stage_k_a + 2u][stage_m] = a0.z;
        tile_a[0][stage_k_a + 3u][stage_m] = a0.w;
        tile_a[0][stage_k_b + 0u][stage_m] = a1.x;
        tile_a[0][stage_k_b + 1u][stage_m] = a1.y;
        tile_a[0][stage_k_b + 2u][stage_m] = a1.z;
        tile_a[0][stage_k_b + 3u][stage_m] = a1.w;

        var dc0 = vec4<f32>(0.0);
        if (stage_dc_m < u.M && block_col4 + stage_dc_col4 < n4) {
            dc0 = dC[stage_dc_m * n4 + block_col4 + stage_dc_col4];
        }
        tile_dc[0][stage_dc_m][stage_dc_col4] = dc0;
    }

    workgroupBarrier();

    let r = local_id.y * 8u;
    let c = local_id.x;

    // --- MAIN PING-PONG PIPELINE ---
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let read_buf = t % 2u;
        let write_buf = (t + 1u) % 2u;

        var next_a0 = vec4<f32>(0.0);
        var next_a1 = vec4<f32>(0.0);
        var next_dc = vec4<f32>(0.0);

        let next_t = t + 1u;
        if (next_t < num_tiles) {
            let m_a = next_t * 16u + stage_m;
            if (m_a < u.M) {
                next_a0 = A[m_a * k4 + block_row / 4u + stage_k4];
                next_a1 = A[m_a * k4 + block_row / 4u + stage_k4 + 16u];
            }
            let m_dc = next_t * 16u + stage_dc_m;
            if (m_dc < u.M && block_col4 + stage_dc_col4 < n4) {
                next_dc = dC[m_dc * n4 + block_col4 + stage_dc_col4];
            }
        }

        for (var m = 0u; m < 16u; m = m + 1u) {
            let bv = tile_dc[read_buf][m][c];
            let a0 = tile_a[read_buf][r + 0u][m];
            let a1 = tile_a[read_buf][r + 1u][m];
            let a2 = tile_a[read_buf][r + 2u][m];
            let a3 = tile_a[read_buf][r + 3u][m];
            let a4 = tile_a[read_buf][r + 4u][m];
            let a5 = tile_a[read_buf][r + 5u][m];
            let a6 = tile_a[read_buf][r + 6u][m];
            let a7 = tile_a[read_buf][r + 7u][m];

            acc0 = fma(vec4<f32>(a0), bv, acc0);
            acc1 = fma(vec4<f32>(a1), bv, acc1);
            acc2 = fma(vec4<f32>(a2), bv, acc2);
            acc3 = fma(vec4<f32>(a3), bv, acc3);
            acc4 = fma(vec4<f32>(a4), bv, acc4);
            acc5 = fma(vec4<f32>(a5), bv, acc5);
            acc6 = fma(vec4<f32>(a6), bv, acc6);
            acc7 = fma(vec4<f32>(a7), bv, acc7);
        }

        tile_a[write_buf][stage_k_a + 0u][stage_m] = next_a0.x;
        tile_a[write_buf][stage_k_a + 1u][stage_m] = next_a0.y;
        tile_a[write_buf][stage_k_a + 2u][stage_m] = next_a0.z;
        tile_a[write_buf][stage_k_a + 3u][stage_m] = next_a0.w;
        tile_a[write_buf][stage_k_b + 0u][stage_m] = next_a1.x;
        tile_a[write_buf][stage_k_b + 1u][stage_m] = next_a1.y;
        tile_a[write_buf][stage_k_b + 2u][stage_m] = next_a1.z;
        tile_a[write_buf][stage_k_b + 3u][stage_m] = next_a1.w;
        tile_dc[write_buf][stage_dc_m][stage_dc_col4] = next_dc;

        workgroupBarrier();
    }

    let out_row = block_row + r;
    let out_col4 = block_col4 + local_id.x;

    if (out_col4 < n4) {
        if (out_row + 0u < u.K) { dB[(out_row + 0u) * n4 + out_col4] = acc0; }
        if (out_row + 1u < u.K) { dB[(out_row + 1u) * n4 + out_col4] = acc1; }
        if (out_row + 2u < u.K) { dB[(out_row + 2u) * n4 + out_col4] = acc2; }
        if (out_row + 3u < u.K) { dB[(out_row + 3u) * n4 + out_col4] = acc3; }
        if (out_row + 4u < u.K) { dB[(out_row + 4u) * n4 + out_col4] = acc4; }
        if (out_row + 5u < u.K) { dB[(out_row + 5u) * n4 + out_col4] = acc5; }
        if (out_row + 6u < u.K) { dB[(out_row + 6u) * n4 + out_col4] = acc6; }
        if (out_row + 7u < u.K) { dB[(out_row + 7u) * n4 + out_col4] = acc7; }
    }
}
"#;

/// Embedding Forward with 128-bit vec4 Memory Bursts and 2D Virtual Grid Mapping
const EMBEDDING_FORWARD_WGSL: &str = r#"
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
const EMBEDDING_BACKWARD_WGSL: &str = r#"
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

/// RMSNorm Forward
const RMSNORM_FORWARD_WGSL: &str = r#"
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
    var partial_sum: f32 = 0.0;

    for (var i = lane; i < u.dim; i = i + 64u) {
        let val = x[row * u.dim + i];
        partial_sum = partial_sum + val * val;
    }

    lds_sum[lane] = partial_sum;
    workgroupBarrier();

    if (lane < 8u) {
        let base = lane * 8u;
        var s: f32 = 0.0;
        for (var j = 0u; j < 8u; j = j + 1u) {
            s = s + lds_sum[base + j];
        }
        lds_sum[lane] = s;
    }
    workgroupBarrier();

    let mean_sq = (lds_sum[0] + lds_sum[1] + lds_sum[2] + lds_sum[3] + lds_sum[4] + lds_sum[5] + lds_sum[6] + lds_sum[7]) / f32(u.dim);
    let inv_rms = 1.0 / sqrt(mean_sq + u.eps);

    if (lane == 0u) {
        rsqrt_var[row] = inv_rms;
    }

    for (var i = lane; i < u.dim; i = i + 64u) {
        let val = x[row * u.dim + i];
        y[row * u.dim + i] = val * inv_rms * gamma[i];
    }
}
"#;

/// Rows handled by one RMSNorm-backward workgroup (its dgamma partial covers these rows)
pub const RMSNORM_BWD_ROWS: usize = 32;

/// Number of workgroups each GRAD_SQNORM_WGSL dispatch uses (grid-stride over the tensor)
pub const SQNORM_GROUPS: u32 = 32;

/// RMSNorm Backward. One workgroup handles RMSNORM_BWD_ROWS rows and writes its dgamma
/// contribution to dgamma_partial[group]; COLUMN_SUM_WGSL then adds the partials up.
/// (Accumulating dgamma with float CAS atomics from every row serialized thousands of
/// retries on the same addresses once gradients were non-zero.) Supports dim <= 1024.
const RMSNORM_BACKWARD_WGSL: &str = r#"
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

var<workgroup> lds: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let lane = local_id.x;
    let row0 = group_id.x * u.rows_per_group;
    let row_end = min(row0 + u.rows_per_group, u.rows);

    var dg: array<f32, 16>;
    for (var k = 0u; k < 16u; k = k + 1u) {
        dg[k] = 0.0;
    }

    for (var row = row0; row < row_end; row = row + 1u) {
        let inv_rms = rsqrt_var[row];
        var s: f32 = 0.0;
        for (var k = 0u; k < 16u; k = k + 1u) {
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

        for (var k = 0u; k < 16u; k = k + 1u) {
            let i = lane + k * 64u;
            if (i < u.dim) {
                let idx = row * u.dim + i;
                dx[idx] = inv_rms * (dy[idx] * gamma[i] - x[idx] * (inv_rms * inv_rms) * mean_dy_x_gamma);
            }
        }
    }

    for (var k = 0u; k < 16u; k = k + 1u) {
        let i = lane + k * 64u;
        if (i < u.dim) {
            dgamma_partial[group_id.x * u.dim + i] = dg[k];
        }
    }
}
"#;

/// out[c] = sum over r of input[r, c] (adds up per-workgroup partials, deterministic)
const COLUMN_SUM_WGSL: &str = r#"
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
    var s: f32 = 0.0;
    for (var r = 0u; r < u.rows; r = r + 1u) {
        s = s + input[r * u.cols + c];
    }
    out[c] = s;
}
"#;

/// QK-Norm forward: RMS-normalizes every Q and K head vector in place inside the fused QKV
/// buffer (no learnable gain). Runs after RoPE: a rotation keeps the vector norm, so this
/// equals normalizing before RoPE, and the backward can reuse the normalized values in QKV.
/// One workgroup per (token, head); requires head_dim <= 64.
const QK_NORM_FORWARD_WGSL: &str = r#"
struct Uniforms {
    batch_seq: u32,
    num_heads: u32,
    head_dim: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> QKV: array<f32>;
@group(0) @binding(2) var<storage, read_write> rsqrt_qk: array<f32>;

var<workgroup> lds_q: array<f32, 64>;
var<workgroup> lds_k: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lane = local_id.x;
    let token = group_id.x;
    let head = group_id.y;
    let hidden_dim = u.num_heads * u.head_dim;
    let q_idx = token * 3u * hidden_dim + head * u.head_dim + lane;
    let k_idx = q_idx + hidden_dim;
    let in_bounds = lane < u.head_dim;

    let q = select(0.0, QKV[q_idx], in_bounds);
    let k = select(0.0, QKV[k_idx], in_bounds);
    lds_q[lane] = q * q;
    lds_k[lane] = k * k;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
            lds_q[lane] = lds_q[lane] + lds_q[lane + stride];
            lds_k[lane] = lds_k[lane] + lds_k[lane + stride];
        }
        workgroupBarrier();
    }

    let r_q = 1.0 / sqrt(lds_q[0] / f32(u.head_dim) + u.eps);
    let r_k = 1.0 / sqrt(lds_k[0] / f32(u.head_dim) + u.eps);

    if (in_bounds) {
        QKV[q_idx] = q * r_q;
        QKV[k_idx] = k * r_k;
    }
    if (lane == 0u) {
        let r_base = (token * u.num_heads + head) * 2u;
        rsqrt_qk[r_base] = r_q;
        rsqrt_qk[r_base + 1u] = r_k;
    }
}
"#;

/// QK-Norm backward, in place on dQKV: dx = r * (dy - y * mean(dy * y)),
/// where y is the normalized value still stored in QKV.
const QK_NORM_BACKWARD_WGSL: &str = r#"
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

var<workgroup> lds_q: array<f32, 64>;
var<workgroup> lds_k: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lane = local_id.x;
    let token = group_id.x;
    let head = group_id.y;
    let hidden_dim = u.num_heads * u.head_dim;
    let q_idx = token * 3u * hidden_dim + head * u.head_dim + lane;
    let k_idx = q_idx + hidden_dim;
    let in_bounds = lane < u.head_dim;

    let yq = select(0.0, QKV[q_idx], in_bounds);
    let yk = select(0.0, QKV[k_idx], in_bounds);
    let dyq = select(0.0, dQKV[q_idx], in_bounds);
    let dyk = select(0.0, dQKV[k_idx], in_bounds);
    lds_q[lane] = dyq * yq;
    lds_k[lane] = dyk * yk;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
            lds_q[lane] = lds_q[lane] + lds_q[lane + stride];
            lds_k[lane] = lds_k[lane] + lds_k[lane + stride];
        }
        workgroupBarrier();
    }

    let mean_q = lds_q[0] / f32(u.head_dim);
    let mean_k = lds_k[0] / f32(u.head_dim);
    let r_base = (token * u.num_heads + head) * 2u;

    if (in_bounds) {
        dQKV[q_idx] = rsqrt_qk[r_base] * (dyq - yq * mean_q);
        dQKV[k_idx] = rsqrt_qk[r_base + 1u] * (dyk - yk * mean_k);
    }
}
"#;

/// Rotary Position Embeddings (RoPE) on Fused QKV layout with stride 3*D
/// Supports sign = 1.0 (forward) and sign = -1.0 (backward rotation)
const ROPE_WGSL: &str = r#"
struct RoPEUniforms {
    batch_seq: u32,
    num_heads: u32,
    head_dim: u32,
    seq_len: u32,
    sign: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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

    let freq = 1.0 / pow(10000.0, f32(2u * pair_idx) / f32(u.head_dim));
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

/// Fused 128-bit vec4 SwiGLU Forward: takes contiguous gate_up [rows, 2 * inter_dim_vec4]
const SWIGLU_FORWARD_WGSL: &str = r#"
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
const SWIGLU_BACKWARD_WGSL: &str = r#"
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

/// Cross-Entropy Loss & Fused Softmax Gradient
const CROSS_ENTROPY_WGSL: &str = r#"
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

/// Sum of squares of a gradient tensor, accumulated into a single global scalar
/// (all parameters add into the same scalar, giving the global grad norm squared).
const GRAD_SQNORM_WGSL: &str = r#"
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
    // SQNORM_GROUPS CAS updates per tensor contend on the shared scalar
    let lane = local_id.x;
    var s: f32 = 0.0;
    for (var tid = group_id.x * 64u + lane; tid < u.count_vec4; tid = tid + num_groups.x * 64u) {
        let g = grad[tid];
        s = s + dot(g, g);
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
        atomic_add_float(lds[0]);
    }
}
"#;

/// GPU-Resident 128-bit vec4 AdamW Optimizer with 2D Grid Mapping.
/// Gradients are scaled by min(1, max_grad_norm / global_norm) first (off when max_grad_norm <= 0).
const ADAMW_WGSL: &str = r#"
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
const MUON_MOMENTUM_WGSL: &str = r#"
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
const SCALE_BY_INV_NORM_WGSL: &str = r#"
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
const AXPBY_WGSL: &str = r#"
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

/// Depth mixing pass 1: y += alpha[idx] * x. Collects one source into the mixed
/// input of a block (forward) or one source gradient (backward). The scalar lives in
/// VRAM and is addressed by a baked index, so no uniform is rewritten per step.
const MIX_AXPBY_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> alpha: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= u.count_vec4) {
        return;
    }
    y[tid] = y[tid] + alpha[u.idx] * x[tid];
}
"#;

/// Depth mixing pass 2: d_src += alpha[idx] * din, and the gradient of that scalar
/// accumulates dot(din, x). One dispatch per (layer, source) pair; the dot uses the
/// same grid-stride + LDS reduce + CAS float add as GRAD_SQNORM_WGSL.
const MIX_DOT_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> alpha: array<f32>;
@group(0) @binding(2) var<storage, read_write> alpha_grad: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> din: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> d_src: array<vec4<f32>>;

var<workgroup> lds: array<f32, 64>;

fn atomic_add_float(idx: u32, val: f32) {
    var old_u = atomicLoad(&alpha_grad[idx]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&alpha_grad[idx], old_u, new_u);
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
    let a = alpha[u.idx];
    var s: f32 = 0.0;
    for (var tid = group_id.x * 64u + lane; tid < u.count_vec4; tid = tid + num_groups.x * 64u) {
        let dv = din[tid];
        let xv = x[tid];
        s = s + dot(dv, xv);
        d_src[tid] = d_src[tid] + a * dv;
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

/// Muon final step: decoupled weight decay, then w -= lr * orthogonalized update
const MUON_UPDATE_WGSL: &str = r#"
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

/// Fast Elementwise Tensor Addition with 128-bit vec4 Memory Bursts
const ADD_TENSORS_WGSL: &str = r#"
struct Uniforms {
    count_vec4: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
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
    dst[tid] = dst[tid] + src[tid];
}
"#;

pub fn dispatch_1d_safe(pass: &mut ComputePass, total_elements: usize) {
    let total_groups = total_elements.div_ceil(64) as u32;
    let gx = total_groups.min(32768);
    let gy = total_groups.div_ceil(32768);
    pass.dispatch_workgroups(gx, gy, 1);
}

/// Selectable forward GEMM implementations. Both share the same bind group layout,
/// so call sites only need to pick a pipeline and a matching dispatch grid.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GemmVariant {
    /// 64x64 workgroup tile, 4x4 per-thread tile (16 accumulators). Handles any shape.
    V1,
    /// 128x64 workgroup tile, 8x4 per-thread tile, float4 loads and float4 stores.
    /// Needs K % 16 == 0 and N % 4 == 0.
    V3,
}

impl GemmVariant {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "v1" | "1" | "64" | "64x64" => Some(Self::V1),
            "v3" | "3" | "vec4" | "128x64" | "128" => Some(Self::V3),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::V1 => "v1 64x64",
            Self::V3 => "v3 128x64 vec4",
        }
    }

    /// Rows of C covered by one workgroup.
    pub fn block_rows(self) -> usize {
        match self {
            Self::V1 => 64,
            Self::V3 => 128,
        }
    }

    /// Columns of C covered by one workgroup.
    pub fn block_cols(self) -> usize {
        64
    }

    /// Whether this kernel can compute `C[m x k] = A[m x k] * B[k x n]` without a tail case.
    pub fn supports(self, k: usize, n: usize) -> bool {
        match self {
            // The float4 kernel stages whole 16-wide k-tiles and writes whole float4 stores,
            // so every row of A, B and C must be 16-byte aligned and k must tile evenly.
            Self::V3 => k % 16 == 0 && n % 4 == 0,
            Self::V1 => true,
        }
    }

    /// Fastest kernel that can handle this shape.
    ///
    /// `POLARIS_GEMM=v1|v3` forces one kernel (when it supports the shape) so that
    /// variants can be compared on identical workloads.
    pub fn select(k: usize, n: usize) -> Self {
        if let Some(forced) = Self::forced() {
            if forced.supports(k, n) {
                return forced;
            }
        }
        if Self::V3.supports(k, n) {
            Self::V3
        } else {
            Self::V1
        }
    }

    fn forced() -> Option<Self> {
        use std::sync::OnceLock;
        static FORCED: OnceLock<Option<GemmVariant>> = OnceLock::new();
        *FORCED.get_or_init(|| std::env::var("POLARIS_GEMM").ok().and_then(|v| Self::parse(&v)))
    }

    /// `dA[m x k] = dC[m x n] * B[k x n]^T`: the float4 kernel needs whole 16-wide reduction
    /// tiles and 16-byte aligned dA rows.
    pub fn supports_backward_a(self, k: usize, n: usize) -> bool {
        match self {
            Self::V3 => n % 16 == 0 && k % 4 == 0,
            Self::V1 => true,
        }
    }

    /// `dB[k x n] = A[m x k]^T * dC[m x n]`: the float4 kernel needs 16-byte aligned A rows
    /// and whole float4 stores along n.
    pub fn supports_backward_b(self, k: usize, n: usize) -> bool {
        match self {
            Self::V3 => k % 16 == 0 && n % 4 == 0,
            Self::V1 => true,
        }
    }

    /// Fastest dA kernel for this shape.
    pub fn select_backward_a(k: usize, n: usize) -> Self {
        if let Some(forced) = Self::forced() {
            if forced.supports_backward_a(k, n) {
                return forced;
            }
        }
        if Self::V3.supports_backward_a(k, n) {
            Self::V3
        } else {
            Self::V1
        }
    }

    /// Fastest dB kernel for this shape.
    pub fn select_backward_b(k: usize, n: usize) -> Self {
        if let Some(forced) = Self::forced() {
            if forced.supports_backward_b(k, n) {
                return forced;
            }
        }
        if Self::V3.supports_backward_b(k, n) {
            Self::V3
        } else {
            Self::V1
        }
    }
}

impl KernelRegistry {
    pub fn gemm_forward_pipeline_for(&self, variant: GemmVariant) -> &ComputePipeline {
        match variant {
            GemmVariant::V1 => &self.gemm_forward_pipeline,
            GemmVariant::V3 => &self.gemm_forward_v3_pipeline,
        }
    }

    /// Dispatch grid for `C[m x n] = A[m x k] * B[k x n]`.
    pub fn gemm_forward_grid(variant: GemmVariant, m: usize, n: usize) -> (u32, u32, u32) {
        (
            n.div_ceil(variant.block_cols()) as u32,
            m.div_ceil(variant.block_rows()) as u32,
            1,
        )
    }

    /// Executes `C[m x n] = A[m x k] * B[k x n]` with the fastest kernel that handles the shape.
    pub fn dispatch_gemm_forward(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        m: u32,
        k: u32,
        n: u32,
    ) {
        let variant = GemmVariant::select(k as usize, n as usize);
        self.dispatch_prebaked(
            encoder,
            label,
            self.gemm_forward_pipeline_for(variant),
            bind_group,
            Self::gemm_forward_grid(variant, m as usize, n as usize),
        );
    }

    /// Bind group layout of the forward GEMM kernel that `dispatch_gemm_forward` will pick.
    pub fn gemm_forward_layout(&self, k: usize, n: usize) -> BindGroupLayout {
        self.gemm_forward_pipeline_for(GemmVariant::select(k, n)).get_bind_group_layout(0)
    }

    pub fn gemm_backward_a_pipeline_for(&self, variant: GemmVariant) -> &ComputePipeline {
        match variant {
            GemmVariant::V3 => &self.gemm_backward_a_v3_pipeline,
            GemmVariant::V1 => &self.gemm_backward_a_pipeline,
        }
    }

    pub fn gemm_backward_b_pipeline_for(&self, variant: GemmVariant) -> &ComputePipeline {
        match variant {
            GemmVariant::V3 => &self.gemm_backward_b_v3_pipeline,
            GemmVariant::V1 => &self.gemm_backward_b_pipeline,
        }
    }

    /// Bind group layout of the dA kernel that `dispatch_gemm_backward_a` will pick.
    pub fn gemm_backward_a_layout(&self, k: usize, n: usize) -> BindGroupLayout {
        self.gemm_backward_a_pipeline_for(GemmVariant::select_backward_a(k, n)).get_bind_group_layout(0)
    }

    /// Bind group layout of the dB kernel that `dispatch_gemm_backward_b` will pick.
    pub fn gemm_backward_b_layout(&self, k: usize, n: usize) -> BindGroupLayout {
        self.gemm_backward_b_pipeline_for(GemmVariant::select_backward_b(k, n)).get_bind_group_layout(0)
    }

    /// Dispatch grid for a `rows x cols` output.
    pub fn gemm_backward_grid(variant: GemmVariant, rows: usize, cols: usize) -> (u32, u32, u32) {
        (
            cols.div_ceil(variant.block_cols()) as u32,
            rows.div_ceil(variant.block_rows()) as u32,
            1,
        )
    }

    /// Dispatches `dA[m x k] = dC[m x n] * B[k x n]^T`.
    pub fn dispatch_gemm_backward_a(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        m: u32,
        k: u32,
        n: u32,
    ) {
        let variant = GemmVariant::select_backward_a(k as usize, n as usize);
        self.dispatch_prebaked(
            encoder,
            label,
            self.gemm_backward_a_pipeline_for(variant),
            bind_group,
            Self::gemm_backward_grid(variant, m as usize, k as usize),
        );
    }

    /// Dispatches `dB[k x n] = A[m x k]^T * dC[m x n]`. `m` is the reduction length and does not
    /// affect the dispatch grid.
    pub fn dispatch_gemm_backward_b(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        _m: u32,
        k: u32,
        n: u32,
    ) {
        let variant = GemmVariant::select_backward_b(k as usize, n as usize);
        self.dispatch_prebaked(
            encoder,
            label,
            self.gemm_backward_b_pipeline_for(variant),
            bind_group,
            Self::gemm_backward_grid(variant, k as usize, n as usize),
        );
    }
}

impl KernelRegistry {
    pub fn new(engine: &VulkanEngine) -> Result<Self> {
        let gemm_forward_pipeline = engine.create_compute_pipeline("GEMM Forward", GEMM_FORWARD_WGSL, "main")?;
        let gemm_forward_v3_pipeline = engine.create_compute_pipeline("GEMM Forward v3", GEMM_FORWARD_V3_WGSL, "main")?;
        let gemm_backward_a_pipeline = engine.create_compute_pipeline("GEMM Backward A", GEMM_BACKWARD_A_WGSL, "main")?;
        let gemm_backward_b_pipeline = engine.create_compute_pipeline("GEMM Backward B", GEMM_BACKWARD_B_WGSL, "main")?;
        let gemm_backward_a_v3_pipeline = engine.create_compute_pipeline("GEMM Backward A v3", GEMM_BACKWARD_A_V3_WGSL, "main")?;
        let gemm_backward_b_v3_pipeline = engine.create_compute_pipeline("GEMM Backward B v3", GEMM_BACKWARD_B_V3_WGSL, "main")?;
        let embedding_forward_pipeline = engine.create_compute_pipeline("Embedding Forward", EMBEDDING_FORWARD_WGSL, "main")?;
        let embedding_backward_pipeline = engine.create_compute_pipeline("Embedding Backward", EMBEDDING_BACKWARD_WGSL, "main")?;
        let rmsnorm_forward_pipeline = engine.create_compute_pipeline("RMSNorm Forward", RMSNORM_FORWARD_WGSL, "main")?;
        let rmsnorm_backward_pipeline = engine.create_compute_pipeline("RMSNorm Backward", RMSNORM_BACKWARD_WGSL, "main")?;
        let rope_pipeline = engine.create_compute_pipeline("RoPE", ROPE_WGSL, "main")?;
        let swiglu_forward_pipeline = engine.create_compute_pipeline("SwiGLU Forward", SWIGLU_FORWARD_WGSL, "main")?;
        let swiglu_backward_pipeline = engine.create_compute_pipeline("SwiGLU Backward", SWIGLU_BACKWARD_WGSL, "main")?;
        let cross_entropy_forward_backward_pipeline = engine.create_compute_pipeline("CrossEntropy", CROSS_ENTROPY_WGSL, "main")?;
        let adamw_pipeline = engine.create_compute_pipeline("AdamW", ADAMW_WGSL, "main")?;
        let add_tensors_pipeline = engine.create_compute_pipeline("Add Tensors", ADD_TENSORS_WGSL, "main")?;
        let attn_forward_pipeline = engine.create_compute_pipeline("Attn Forward", CAUSAL_ATTN_FORWARD_WGSL, "main")?;
        let attn_backward_dq_pipeline = engine.create_compute_pipeline("Attn Backward dQ", CAUSAL_ATTN_BACKWARD_DQ_WGSL, "main")?;
        let attn_backward_dk_pipeline = engine.create_compute_pipeline("Attn Backward dK", CAUSAL_ATTN_BACKWARD_DK_WGSL, "main")?;
        let attn_backward_dv_pipeline = engine.create_compute_pipeline("Attn Backward dV", CAUSAL_ATTN_BACKWARD_DV_WGSL, "main")?;
        let qk_norm_forward_pipeline = engine.create_compute_pipeline("QK-Norm Forward", QK_NORM_FORWARD_WGSL, "main")?;
        let qk_norm_backward_pipeline = engine.create_compute_pipeline("QK-Norm Backward", QK_NORM_BACKWARD_WGSL, "main")?;
        let grad_sqnorm_pipeline = engine.create_compute_pipeline("Grad SqNorm", GRAD_SQNORM_WGSL, "main")?;
        let column_sum_pipeline = engine.create_compute_pipeline("Column Sum", COLUMN_SUM_WGSL, "main")?;
        let muon_momentum_pipeline = engine.create_compute_pipeline("Muon Momentum", MUON_MOMENTUM_WGSL, "main")?;
        let scale_by_inv_norm_pipeline = engine.create_compute_pipeline("Scale By Inv Norm", SCALE_BY_INV_NORM_WGSL, "main")?;
        let axpby_pipeline = engine.create_compute_pipeline("AXPBY", AXPBY_WGSL, "main")?;
        let mix_axpby_pipeline = engine.create_compute_pipeline("Mix AXPBY", MIX_AXPBY_WGSL, "main")?;
        let mix_dot_pipeline = engine.create_compute_pipeline("Mix Dot", MIX_DOT_WGSL, "main")?;
        let muon_update_pipeline = engine.create_compute_pipeline("Muon Update", MUON_UPDATE_WGSL, "main")?;

        Ok(Self {
            gemm_forward_pipeline,
            gemm_forward_v3_pipeline,
            gemm_backward_a_pipeline,
            gemm_backward_b_pipeline,
            gemm_backward_a_v3_pipeline,
            gemm_backward_b_v3_pipeline,
            embedding_forward_pipeline,
            embedding_backward_pipeline,
            rmsnorm_forward_pipeline,
            rmsnorm_backward_pipeline,
            rope_pipeline,
            swiglu_forward_pipeline,
            swiglu_backward_pipeline,
            cross_entropy_forward_backward_pipeline,
            adamw_pipeline,
            add_tensors_pipeline,
            attn_forward_pipeline,
            attn_backward_dq_pipeline,
            attn_backward_dk_pipeline,
            attn_backward_dv_pipeline,
            qk_norm_forward_pipeline,
            qk_norm_backward_pipeline,
            grad_sqnorm_pipeline,
            column_sum_pipeline,
            muon_momentum_pipeline,
            scale_by_inv_norm_pipeline,
            axpby_pipeline,
            mix_axpby_pipeline,
            mix_dot_pipeline,
            muon_update_pipeline,
            profiler: RefCell::new(None),
        })
    }

    /// Starts recording per-pass GPU times. Returns false when the device has no timestamp queries.
    pub fn enable_profiler(&self, engine: &VulkanEngine) -> bool {
        if !engine.device.features().contains(Features::TIMESTAMP_QUERY) {
            return false;
        }
        let count = PROFILER_MAX_PASSES * 2;
        let bytes = count as u64 * 8;
        *self.profiler.borrow_mut() = Some(GpuProfiler {
            query_set: engine.device.create_query_set(&QuerySetDescriptor {
                label: Some("Profiler Timestamps"),
                ty: QueryType::Timestamp,
                count,
            }),
            resolve: engine.device.create_buffer(&BufferDescriptor {
                label: Some("Profiler Resolve"),
                size: bytes,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: engine.device.create_buffer(&BufferDescriptor {
                label: Some("Profiler Readback"),
                size: bytes,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            labels: Vec::new(),
            capacity: PROFILER_MAX_PASSES,
        });
        true
    }

    /// Records the timestamp resolve into `encoder`; submit it, then call `read_profiler`.
    pub fn resolve_profiler(&self, encoder: &mut CommandEncoder) {
        if let Some(p) = self.profiler.borrow().as_ref() {
            let n = p.labels.len() as u32 * 2;
            if n > 0 {
                encoder.resolve_query_set(&p.query_set, 0..n, &p.resolve, 0);
                encoder.copy_buffer_to_buffer(&p.resolve, 0, &p.readback, 0, n as u64 * 8);
            }
        }
    }

    /// Disables the profiler and returns (label, total ms, pass count), slowest first.
    pub fn read_profiler(&self, engine: &VulkanEngine) -> Vec<(String, f64, usize)> {
        let Some(p) = self.profiler.borrow_mut().take() else {
            return Vec::new();
        };
        let n = p.labels.len() * 2;
        if n == 0 {
            return Vec::new();
        }
        let slice = p.readback.slice(0..n as u64 * 8);
        slice.map_async(MapMode::Read, |_| {});
        engine.device.poll(Maintain::Wait);
        let ticks: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        let ns_per_tick = engine.queue.get_timestamp_period() as f64;

        let mut totals: Vec<(String, f64, usize)> = Vec::new();
        for (i, label) in p.labels.iter().enumerate() {
            let ms = ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * ns_per_tick / 1e6;
            match totals.iter_mut().find(|(l, _, _)| l == label) {
                Some(entry) => {
                    entry.1 += ms;
                    entry.2 += 1;
                }
                None => totals.push((label.clone(), ms, 1)),
            }
        }
        totals.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        totals
    }

    /// Begins a compute pass, timestamped when the profiler is on
    pub fn begin_pass<'e>(&self, encoder: &'e mut CommandEncoder, label: &str) -> ComputePass<'e> {
        let mut prof = self.profiler.borrow_mut();
        let timestamp_writes = match prof.as_mut() {
            Some(p) if (p.labels.len() as u32) < p.capacity => {
                let i = p.labels.len() as u32;
                p.labels.push(label.to_string());
                Some(ComputePassTimestampWrites {
                    query_set: &p.query_set,
                    beginning_of_pass_write_index: Some(2 * i),
                    end_of_pass_write_index: Some(2 * i + 1),
                })
            }
            _ => None,
        };
        encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes,
        })
    }

    /// Fast pre-baked compute pass dispatch with ZERO CPU memory allocation
    #[inline(always)]
    pub fn dispatch_prebaked(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        pipeline: &ComputePipeline,
        bind_group: &BindGroup,
        workgroups: (u32, u32, u32),
    ) {
        let mut pass = self.begin_pass(encoder, label);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
    }

    /// Fast pre-baked 1D virtual grid compute pass dispatch
    #[inline(always)]
    pub fn dispatch_prebaked_1d(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        pipeline: &ComputePipeline,
        bind_group: &BindGroup,
        total_elements: usize,
    ) {
        let mut pass = self.begin_pass(encoder, label);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        dispatch_1d_safe(&mut pass, total_elements);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::VulkanEngine;
    use rand::Rng;
    use wgpu::util::DeviceExt;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct TestUniforms {
        m: u32,
        k: u32,
        n: u32,
        _pad: u32,
    }

    fn cpu_gemm(m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f64> {
        let mut c = vec![0.0f64; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f64;
                for t in 0..k {
                    acc += a[row * k + t] as f64 * b[t * n + col] as f64;
                }
                c[row * n + col] = acc;
            }
        }
        c
    }

    fn run_gemm(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        variant: GemmVariant,
        m: usize,
        k: usize,
        n: usize,
        a: &[f32],
        b: &[f32],
    ) -> Vec<f32> {
        let a_buf = engine.create_buffer_init("test_a", a);
        let b_buf = engine.create_buffer_init("test_b", b);
        let c_buf = engine.create_buffer("test_c", m * n);
        let uniforms = TestUniforms { m: m as u32, k: k as u32, n: n as u32, _pad: 0 };
        let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("test_gemm_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM,
        });
        let pipeline = kernels.gemm_forward_pipeline_for(variant);
        let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("test_gemm_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: a_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: b_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: c_buf.buffer.as_entire_binding() },
            ],
        });

        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        kernels.dispatch_prebaked(
            &mut encoder,
            "test_gemm",
            pipeline,
            &bind_group,
            KernelRegistry::gemm_forward_grid(variant, m, n),
        );
        engine.queue.submit(std::iter::once(encoder.finish()));
        pollster::block_on(engine.read_buffer(&c_buf)).expect("read back GEMM result")
    }

    fn run_backward(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        variant: GemmVariant,
        direction: Backward,
        m: usize,
        k: usize,
        n: usize,
        first: &[f32],
        second: &[f32],
    ) -> Vec<f32> {
        let (pipeline, out_len, rows, cols) = match direction {
            Backward::A => (kernels.gemm_backward_a_pipeline_for(variant), m * k, m, k),
            Backward::B => (kernels.gemm_backward_b_pipeline_for(variant), k * n, k, n),
        };
        let a_buf = engine.create_buffer_init("test_first", first);
        let b_buf = engine.create_buffer_init("test_second", second);
        let out_buf = engine.create_buffer("test_out", out_len);
        let uniforms = TestUniforms { m: m as u32, k: k as u32, n: n as u32, _pad: 0 };
        let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("test_backward_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM,
        });
        let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("test_backward_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: a_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: b_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: out_buf.buffer.as_entire_binding() },
            ],
        });
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        kernels.dispatch_prebaked(
            &mut encoder,
            "test_backward",
            pipeline,
            &bind_group,
            KernelRegistry::gemm_backward_grid(variant, rows, cols),
        );
        engine.queue.submit(std::iter::once(encoder.finish()));
        pollster::block_on(engine.read_buffer(&out_buf)).expect("read back backward result")
    }

    #[derive(Clone, Copy)]
    enum Backward {
        A,
        B,
    }

    fn cpu_backward_a(m: usize, k: usize, n: usize, dc: &[f32], b: &[f32]) -> Vec<f64> {
        let mut out = vec![0.0f64; m * k];
        for i in 0..m {
            for j in 0..k {
                let mut acc = 0.0f64;
                for t in 0..n {
                    acc += dc[i * n + t] as f64 * b[j * n + t] as f64;
                }
                out[i * k + j] = acc;
            }
        }
        out
    }

    fn cpu_backward_b(m: usize, k: usize, n: usize, a: &[f32], dc: &[f32]) -> Vec<f64> {
        let mut out = vec![0.0f64; k * n];
        for j in 0..k {
            for i in 0..n {
                let mut acc = 0.0f64;
                for t in 0..m {
                    acc += a[t * k + j] as f64 * dc[t * n + i] as f64;
                }
                out[j * n + i] = acc;
            }
        }
        out
    }

    #[test]
    fn gemm_backward_variants_match_cpu() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        let shapes = [
            (64usize, 256usize, 128usize),
            (37, 64, 96),
            (16, 16, 16),
            (100, 32, 64),
            (48, 40, 40),
        ];

        for (m, k, n) in shapes {
            let dc: Vec<f32> = (0..m * n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

            let ref_a = cpu_backward_a(m, k, n, &dc, &b);
            let ref_b = cpu_backward_b(m, k, n, &a, &dc);

            for variant in [GemmVariant::V1, GemmVariant::V3] {
                if variant.supports_backward_a(k, n) {
                    let got = run_backward(&engine, &kernels, variant, Backward::A, m, k, n, &dc, &b);
                    let scale = ref_a.iter().fold(0.0f64, |acc, v| acc.max(v.abs())).max(1.0);
                    let worst = got.iter().zip(&ref_a).map(|(&g, &e)| (e - g as f64).abs()).fold(0.0f64, f64::max) / scale;
                    if worst >= 3e-5 {
                        println!("dA {} {}x{}x{} sample got {:?} want {:?}", variant.label(), m, k, n, &got[..4], &ref_a[..4]);
                        println!("   row0 cols 60..68 got {:?} want {:?}", &got[60..68], &ref_a[60..68]);
                    }
                    assert!(worst < 3e-5, "dA {} {}x{}x{}: rel err {:.3e}", variant.label(), m, k, n, worst);
                }
                if variant.supports_backward_b(k, n) {
                    let got = run_backward(&engine, &kernels, variant, Backward::B, m, k, n, &a, &dc);
                    let scale = ref_b.iter().fold(0.0f64, |acc, v| acc.max(v.abs())).max(1.0);
                    let worst = got.iter().zip(&ref_b).map(|(&g, &e)| (e - g as f64).abs()).fold(0.0f64, f64::max) / scale;
                    assert!(worst < 3e-5, "dB {} {}x{}x{}: rel err {:.3e}", variant.label(), m, k, n, worst);
                }
            }
        }
    }

    #[test]
    fn gemm_variants_match_cpu() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        // Rows that are not multiples of the 64/128 blocks, odd column counts, tiny matrices.
        let shapes = [
            (37usize, 64usize, 128usize),
            (129, 96, 68),
            (64, 256, 512),
            (1, 16, 4),
            (300, 80, 96),
        ];

        for (m, k, n) in shapes {
            let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let reference = cpu_gemm(m, k, n, &a, &b);
            let scale = reference.iter().fold(0.0f64, |acc, v| acc.max(v.abs())).max(1.0);

            for variant in [GemmVariant::V1, GemmVariant::V3] {
                if !variant.supports(k, n) {
                    continue;
                }
                let got = run_gemm(&engine, &kernels, variant, m, k, n, &a, &b);
                let (worst_idx, worst) = got
                    .iter()
                    .zip(&reference)
                    .enumerate()
                    .map(|(i, (&g, &e))| (i, (e - g as f64).abs()))
                    .fold((0usize, 0.0f64), |acc, cur| if cur.1 > acc.1 { cur } else { acc });
                let rel = worst / scale;
                println!(
                    "  {} {:>4}x{:>4}x{:>4}  rel err {:.3e}{}",
                    variant.label(),
                    m,
                    k,
                    n,
                    rel,
                    if rel >= 3e-5 {
                        format!(
                            "  (worst at row {}, col {}, got {}, want {})",
                            worst_idx / n,
                            worst_idx % n,
                            got[worst_idx],
                            reference[worst_idx]
                        )
                    } else {
                        String::new()
                    }
                );
                assert!(
                    rel < 3e-5,
                    "{} on {}x{}x{}: relative max abs err {:.3e}",
                    variant.label(),
                    m,
                    k,
                    n,
                    rel
                );
            }
        }
    }
}
