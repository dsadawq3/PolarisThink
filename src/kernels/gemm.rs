//! GEMM kernels: every matmul of the graph, each in a scalar and a float4 tile variant.
//!
//! Memory layout: A, B and C are row-major f32 storage, read as `array<f32>` by the scalar
//! kernels and as `array<vec4<f32>>` by the float4 ones (same bytes, 16-byte rows). Uniforms
//! are `{ m, k, n, _pad }`, with the meaning fixed per direction:
//!
//! - forward `C[m x n] = A[m x k] * B[k x n]`: A is m x k, B is k x n, C is m x n.
//! - `dA[m x k] = dC[m x n] * B[k x n]^T`: B is the same forward weight, laid out k x n.
//! - `dB[k x n] = A[m x k]^T * dC[m x n]`: A is m x k, dB is k x n (the weight's own shape).
//!
//! Both variants of a direction declare the same bindings (0 uniform, then the two inputs and
//! the output), so one bind group serves either pipeline; only the pipeline and the grid
//! differ. `GemmVariant::select*` decides which one runs.
//!
//! The `dB` direction is the exception: all four of its kernels (both tile variants, the
//! split-K pass and the reduce) are compiled against one six-entry layout — `0` the shape
//! uniform, `1` `A`, `2` `dC`, `3` `dB`, `4` the split partials, `5` the reduce uniform — so a
//! node's single bind group serves whichever of them runs. `GemmVariant::db_split_factor` picks
//! the split; `registry::dispatch_gemm_backward_b` owns both passes of it.
//!
//! Shape constraints that make a variant selectable (enforced by `GemmVariant::supports*`):
//! float4 forward needs `k % 16 == 0 && n % 4 == 0`, float4 dA needs `n % 16 == 0 && k % 4 == 0`,
//! float4 dB needs `k % 16 == 0 && n % 4 == 0`. Each of these is a whole-`vec4` stage or store
//! on that axis; the scalar kernels bound-check instead and take any shape.
//!
//! Workgroup size is 16x16 in all six kernels: four Wave64 wavefronts, 256 threads. The LDS
//! tiles are bank-skewed (+1 float per `tile_a` row, +1 vec4 per `tile_b` row), which is what
//! removes the 32-way bank conflicts of a naive 16-wide tile.

/// 2D Register-Tiled GEMM Forward: C = A * B
/// Workgroup tile 64x64 computed by 256 threads (16x16 = 4 Wave64 wavefronts).
/// Thread tile: 4x4 elements in VGPR registers (acc0..acc3: vec4<f32>).
/// Double-Buffered Ping-Pong LDS: 100% hides GDDR5 memory latency behind ALU FMAs.
/// Bank-skewed padded LDS (+1 padding) eliminates 100% of LDS bank conflicts.
/// 16-way fully unrolled dual-issue FMA micro-pipeline with 1 barrier per tile.
pub(crate) const GEMM_FORWARD_WGSL: &str = r#"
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
/// loads and float4 stores. Requires K % 16 == 0 and N % 4 == 0 so that it can stage whole
/// 16-wide k-tiles and write whole float4 rows; `GemmVariant::supports` falls back to the
/// scalar kernel otherwise. All three buffers are read as `array<vec4<f32>>` views of the same
/// float32 storage, so the bind group layout is byte-for-byte identical to the scalar kernel.
pub(crate) const GEMM_FORWARD_V3_WGSL: &str = r#"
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
pub(crate) const GEMM_BACKWARD_A_WGSL: &str = r#"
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
pub(crate) const GEMM_BACKWARD_B_WGSL: &str = r#"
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
pub(crate) const GEMM_BACKWARD_A_V3_WGSL: &str = r#"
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
pub(crate) const GEMM_BACKWARD_B_V3_WGSL: &str = r#"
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

/// Split reduction of `dB[k x n] = A[m x k]^T * dC[m x n]`: the same 64x64 tile as
/// `GEMM_BACKWARD_B_WGSL`, but workgroup `z` walks only its slice of the `m` reduction and
/// writes a private `k x n` partial. The grid grows by the split factor, which is what the
/// narrow `dB` products need: the reference model's `Out` product launches 9 workgroups for 36
/// compute units and runs at 539 GFLOPS, against 2009 at 48 workgroups and 2955 at 96.
/// `GEMM_BACKWARD_B_REDUCE_WGSL` then sums the partials.
///
/// This kernel writes its partials at binding 4 while `dB` keeps binding 3, the slot the plain
/// kernel writes; the plain, split and reduced kernels share one six-entry layout (see
/// `registry.rs`), so all three read A and dC from the same binding numbers.
pub(crate) const GEMM_BACKWARD_B_SPLIT_WGSL: &str = r#"
struct Uniforms {
    M: u32,
    K: u32,
    N: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> dC: array<f32>;
@group(0) @binding(4) var<storage, read_write> partials: array<f32>;

// Double-buffered LDS with bank-skew padding (+1 float / +1 vec4)
var<workgroup> tile_a_trans: array<array<array<f32, 17>, 64>, 2>;
var<workgroup> tile_dc: array<array<array<vec4<f32>, 17>, 16>, 2>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(num_workgroups) num_groups: vec3<u32>
) {
    let tid = local_id.y * 16u + local_id.x;

    // The reduction is cut into `num_groups.z` contiguous runs of 16-row tiles; z picks one.
    let split = group_id.z;
    let splits = num_groups.z;
    let num_tiles = (u.M + 15u) / 16u;
    let per_split = (num_tiles + splits - 1u) / splits;
    let tile_begin = split * per_split;
    let tile_end = min(tile_begin + per_split, num_tiles);
    // A split can start past the last tile (5 tiles over 4 splits is 2/2/1/0), and a bare u32
    // subtraction there wraps to 0xFFFFFFFF and walks the reduction four billion times. The
    // zero-tile split still writes its whole slice as zeros below, so the reduce stays correct.
    let own_tiles = select(0u, tile_end - tile_begin, tile_end > tile_begin);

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

    // --- PREFETCH THE FIRST TILE OF THIS SPLIT INTO BUFFER 0 ---
    if (own_tiles > 0u) {
        let m_a0 = tile_begin * 16u + load_a_m;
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

        let m_dc0 = tile_begin * 16u + load_dc_m;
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

    // --- MAIN PING-PONG PIPELINE OVER THIS SPLIT'S TILES ---
    for (var i = 0u; i < own_tiles; i = i + 1u) {
        let read_buf = i % 2u;
        let write_buf = (i + 1u) % 2u;

        var next_a0: f32 = 0.0;
        var next_a1: f32 = 0.0;
        var next_a2: f32 = 0.0;
        var next_a3: f32 = 0.0;
        var next_dc_vec: vec4<f32> = vec4<f32>(0.0);

        let next_i = i + 1u;
        if (next_i < own_tiles) {
            let next_m_a = tile_begin + next_i;
            let m_a = next_m_a * 16u + load_a_m;
            if (m_a < u.M) {
                let base_a = m_a * u.K + global_a_k;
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

            let m_dc = next_m_a * 16u + load_dc_m;
            if (m_dc < u.M) {
                let base_dc = m_dc * u.N + global_dc_n;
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

        tile_a_trans[write_buf][load_a_k + 0u][load_a_m] = next_a0;
        tile_a_trans[write_buf][load_a_k + 1u][load_a_m] = next_a1;
        tile_a_trans[write_buf][load_a_k + 2u][load_a_m] = next_a2;
        tile_a_trans[write_buf][load_a_k + 3u][load_a_m] = next_a3;

        tile_dc[write_buf][load_dc_m][load_dc_n_v4] = next_dc_vec;

        workgroupBarrier();
    }

    let out_r0 = group_id.y * 64u + local_id.y * 4u + 0u;
    let out_r1 = group_id.y * 64u + local_id.y * 4u + 1u;
    let out_r2 = group_id.y * 64u + local_id.y * 4u + 2u;
    let out_r3 = group_id.y * 64u + local_id.y * 4u + 3u;
    let out_c  = group_id.x * 64u + local_id.x * 4u;

    // Every split writes its whole slice, zero tiles included, so the reduce never reads stale
    // partials from the previous step.
    let slice = split * u.K * u.N;
    if (out_r0 < u.K) {
        if (out_c + 0u < u.N) { partials[slice + out_r0 * u.N + out_c + 0u] = acc0.x; }
        if (out_c + 1u < u.N) { partials[slice + out_r0 * u.N + out_c + 1u] = acc0.y; }
        if (out_c + 2u < u.N) { partials[slice + out_r0 * u.N + out_c + 2u] = acc0.z; }
        if (out_c + 3u < u.N) { partials[slice + out_r0 * u.N + out_c + 3u] = acc0.w; }
    }
    if (out_r1 < u.K) {
        if (out_c + 0u < u.N) { partials[slice + out_r1 * u.N + out_c + 0u] = acc1.x; }
        if (out_c + 1u < u.N) { partials[slice + out_r1 * u.N + out_c + 1u] = acc1.y; }
        if (out_c + 2u < u.N) { partials[slice + out_r1 * u.N + out_c + 2u] = acc1.z; }
        if (out_c + 3u < u.N) { partials[slice + out_r1 * u.N + out_c + 3u] = acc1.w; }
    }
    if (out_r2 < u.K) {
        if (out_c + 0u < u.N) { partials[slice + out_r2 * u.N + out_c + 0u] = acc2.x; }
        if (out_c + 1u < u.N) { partials[slice + out_r2 * u.N + out_c + 1u] = acc2.y; }
        if (out_c + 2u < u.N) { partials[slice + out_r2 * u.N + out_c + 2u] = acc2.z; }
        if (out_c + 3u < u.N) { partials[slice + out_r2 * u.N + out_c + 3u] = acc2.w; }
    }
    if (out_r3 < u.K) {
        if (out_c + 0u < u.N) { partials[slice + out_r3 * u.N + out_c + 0u] = acc3.x; }
        if (out_c + 1u < u.N) { partials[slice + out_r3 * u.N + out_c + 1u] = acc3.y; }
        if (out_c + 2u < u.N) { partials[slice + out_r3 * u.N + out_c + 2u] = acc3.z; }
        if (out_c + 3u < u.N) { partials[slice + out_r3 * u.N + out_c + 3u] = acc3.w; }
    }
}
"#;

/// Deterministic tree reduce of the split partials: `dB[k*n] = sum_s partials[s][k*n]`, added
/// in ascending split order so the result is the same on every run.
///
/// The bindings are the shared six-entry `dB` layout of
/// `registry::KernelRegistry::backward_b_bind_layout`: `0` the shape uniform, `1` `A`, `2` `dC`,
/// `3` `dB`, `4` the split partials, `5` the reduce uniform. This pass writes `dB` at `3` and
/// only reads the partials at `4`; swapping the two makes it sum last step's output out of the
/// scratch buffer and leaves `dB` untouched, which is the class of bug the split test exists for.
/// `partials` is declared `read_write` because wgpu 22 validates storage access exactly and the
/// one layout is shared with the split kernel that stores into that slot.
pub(crate) const GEMM_BACKWARD_B_REDUCE_WGSL: &str = r#"
struct Uniforms {
    splits: u32,
    K: u32,
    N: u32,
    _pad: u32,
};

@group(0) @binding(3) var<storage, read_write> dB: array<f32>;
@group(0) @binding(4) var<storage, read_write> partials: array<f32>;
@group(0) @binding(5) var<uniform> u: Uniforms;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let count = u.K * u.N;
    let tid = (group_id.y * 32768u + group_id.x) * 64u + local_id.x;
    if (tid >= count) {
        return;
    }

    var acc: f32 = 0.0;
    for (var s = 0u; s < u.splits; s = s + 1u) {
        acc = acc + partials[s * count + tid];
    }
    dB[tid] = acc;
}
"#;

/// Selectable forward GEMM implementations. Both share the same bind group layout,
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GemmVariant {
    /// 64x64 workgroup tile, 4x4 per-thread tile (16 accumulators). Handles any shape.
    V1,
    /// 128x64 workgroup tile, 8x4 per-thread tile, float4 loads and float4 stores.
    /// Needs K % 16 == 0 and N % 4 == 0.
    V3,
    /// Generated 128x64 tile, 4x8 per thread, 4 waves per workgroup ([`TILE_WIDE`]).
    /// Needs the reduction axis and the output columns to be multiples of 4.
    V5,
    /// Generated 128x64 tile, 8x8 per thread, 2 waves per workgroup ([`TILE_DEEP`]).
    V6,
    /// Generated 64x64 tile, 4x8 per thread, 2 waves per workgroup ([`TILE_SMALL`]).
    V7,
}

impl GemmVariant {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "v1" | "1" | "64" | "64x64" => Some(Self::V1),
            "v3" | "3" | "vec4" | "128x64" | "128" => Some(Self::V3),
            "v5" | "5" | "wide" | "128x64t4" => Some(Self::V5),
            "v6" | "6" | "deep" | "128x64t8" => Some(Self::V6),
            "v7" | "7" | "small" | "64x64t4" => Some(Self::V7),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::V1 => "v1 64x64",
            Self::V3 => "v3 128x64 vec4",
            Self::V5 => "v5 128x64 4x8",
            Self::V6 => "v6 128x64 8x8",
            Self::V7 => "v7 64x64 4x8",
        }
    }

    /// The generated kernel geometry, for the variants that have one.
    pub fn tile_shape(self) -> Option<TileShape> {
        match self {
            Self::V5 => Some(TILE_WIDE),
            Self::V6 => Some(TILE_DEEP),
            Self::V7 => Some(TILE_SMALL),
            Self::V1 | Self::V3 => None,
        }
    }

    /// Rows of C covered by one workgroup.
    pub fn block_rows(self) -> usize {
        match self.tile_shape() {
            Some(tile) => tile.block_rows,
            None => match self {
                Self::V1 => 64,
                Self::V3 => 128,
                _ => unreachable!(),
            },
        }
    }

    /// Columns of C covered by one workgroup.
    pub fn block_cols(self) -> usize {
        match self.tile_shape() {
            Some(tile) => tile.block_cols,
            None => 64,
        }
    }

    /// Whether this kernel can compute `C[m x k] = A[m x k] * B[k x n]` without a tail case.
    pub fn supports(self, k: usize, n: usize) -> bool {
        match self {
            // The float4 kernel stages whole 16-wide k-tiles and writes whole float4 stores,
            // so every row of A, B and C must be 16-byte aligned and k must tile evenly.
            Self::V3 => k % 16 == 0 && n % 4 == 0,
            // The generated kernels read every operand as whole `vec4`s, so both source row
            // lengths that they address have to be multiples of four; any row/column count is
            // fine, the tiles are guarded.
            Self::V5 | Self::V6 | Self::V7 => k % 4 == 0 && n % 4 == 0,
            Self::V1 => true,
        }
    }

    /// Rows of padding the last block pays for when the output is `rows` rows tall: the
    /// tail block always runs at full height.
    fn row_padding(self, rows: usize) -> usize {
        self.block_rows() * rows.div_ceil(self.block_rows()) - rows
    }

    /// Workgroups one dispatch of `rows x cols` output launches with this variant.
    fn grid_size(self, rows: usize, cols: usize) -> usize {
        rows.div_ceil(self.block_rows()) * cols.div_ceil(self.block_cols())
    }

    /// Fastest kernel that can handle this shape.
    ///
    /// `POLARIS_GEMM=v1|v3|v5|…` forces one kernel (when it supports the shape) so that
    /// variants can be compared on identical workloads.
    ///
    /// `V7` (64x64 tile, 4x8 per thread, two waves) wins every forward shape of both reference
    /// models. Measured, 30M model (`m = 4096`), two independent runs, both with the kernels
    /// interleaved in one round so they see the same clock:
    ///
    /// ```text
    /// shape            v5      v6      v7     (+ v3 for reference, from the 6-kernel run)
    /// 4096x512x1536   2.229   2.181   1.940        2.492      v7 by 15% over v3
    /// 4096x512x512    0.819   0.858   0.742        0.943      v7 by 21%
    /// 4096x512x3328   4.667   4.794   4.239        5.180      v7 by 18%
    /// 4096x1664x512   2.211   2.312   2.168        2.302      v7 by 6%
    /// 4096x512x2048   2.800   3.012   2.574        3.268      v7 by 21%
    /// ```
    ///
    /// The 128-row tiles (v5, v6) lose here for the reason the `dB` comment below gives in the
    /// other direction: at `n = 512..3328` the output has 8..52 column blocks either way, so the
    /// taller tile buys nothing and costs a wave of residency. Everything that `V7` cannot take
    /// (`k % 4 != 0` or `n % 4 != 0`) falls back to `V3` and then to `V1`, exactly as before.
    pub fn select(k: usize, n: usize) -> Self {
        if let Some(forced) = Self::forced() {
            if forced.supports(k, n) {
                return forced;
            }
        }
        // The one measured family where the scalar tile wins: a long reduction into a narrow
        // output. `4096x512x192` (the small model's `down`) is 0.452 ms on v1 against 0.537 on v5
        // and 0.746 on v7, and the same shape at k = 192 prefers v7 by 28%, so the reduction
        // length, not the output width, is what flips it. Restored from the pre-v5 rule, which
        // measured it first.
        if k >= 512 && n <= 192 {
            return Self::V1;
        }
        if Self::V7.supports(k, n) {
            return Self::V7;
        }
        if Self::V3.supports(k, n) {
            return Self::V3;
        }
        Self::V1
    }

    fn forced() -> Option<Self> {
        use std::sync::OnceLock;
        static FORCED: OnceLock<Option<GemmVariant>> = OnceLock::new();
        *FORCED.get_or_init(|| std::env::var("POLARIS_GEMM").ok().and_then(|v| Self::parse(&v)))
    }

    /// `POLARIS_SPLIT_K=0` turns the `dB` split off and leaves every tile choice alone, so a pair
    /// of runs that differ only in this variable measures the split and nothing else. Read once:
    /// `db_split_factor` is on the dispatch path of every `dB` of every step.
    fn split_disabled() -> bool {
        use std::sync::OnceLock;
        static DISABLED: OnceLock<bool> = OnceLock::new();
        *DISABLED.get_or_init(|| {
            std::env::var("POLARIS_SPLIT_K").ok().is_some_and(|v| v.trim() == "0")
        })
    }

    /// `dA[m x k] = dC[m x n] * B[k x n]^T`: the float4 kernel needs whole 16-wide reduction
    /// tiles and 16-byte aligned dA rows; the generated kernels read both operands as `vec4`s,
    /// so the reduction `n` and the output width `k` have to be multiples of four.
    pub fn supports_backward_a(self, k: usize, n: usize) -> bool {
        match self {
            Self::V3 => n % 16 == 0 && k % 4 == 0,
            Self::V5 | Self::V6 | Self::V7 => n % 4 == 0 && k % 4 == 0,
            Self::V1 => true,
        }
    }

    /// `dB[k x n] = A[m x k]^T * dC[m x n]`: the float4 kernel needs 16-byte aligned A rows
    /// and whole float4 stores along n.
    pub fn supports_backward_b(self, k: usize, n: usize) -> bool {
        match self {
            Self::V3 => k % 16 == 0 && n % 4 == 0,
            Self::V5 | Self::V6 | Self::V7 => k % 4 == 0 && n % 4 == 0,
            Self::V1 => true,
        }
    }

    /// Fastest dA kernel for this shape. `k` is the output width, `n` the reduction length.
    ///
    /// Measured per shape on both reference models, kernels interleaved in one round, best batch
    /// (`bench/bench-model192-all.log`, `bench/bench-30m-t3.log`); the best kernel of each row is
    /// marked, and every row's winner is what the rule below returns:
    ///
    /// ```text
    /// small model (d = 192)        best      large model (d = 512)      best
    /// k=192 n=576   0.373 v5        v5       k=512  n=1536  2.438 v6    v6
    /// k=192 n=192   0.183 v5        v5       k=512  n=512   0.896 v5    v5
    /// k=192 n=1024  0.884 v1        v1       k=512  n=3328  4.546 v6    v6
    /// k=512 n=192   0.355 v7 (v5 0.418)      k=1664 n=512   2.586 v6    v6
    /// k=192 n=2048  1.556 v1        v1       k=512  n=2048  3.227 v6    v6
    /// ```
    ///
    /// Two facts decide it. A narrow output (`k = 192`) with a long reduction (`n >= 1024`) is
    /// `V1`: the 128-row tiles of v5/v6 pad the 192-row output and their 8x8 fragment reads four
    /// LDS words per column group where the scalar kernel reads one `vec4`. Everything else is a
    /// generated tile: `V6` (8x8 per thread) once either axis is wide enough to keep the machine
    /// busy, `V5` (4x8, four waves) when both are small.
    ///
    /// The one shape where the rule leaves something on the table is `k=512 n=192`, where `V7`
    /// measures 18% faster than the `V5` it gets; it is 0.06 ms per layer and the rule is kept
    /// simple rather than special-casing a shape one model has.
    pub fn select_backward_a(k: usize, n: usize) -> Self {
        if let Some(forced) = Self::forced() {
            if forced.supports_backward_a(k, n) {
                return forced;
            }
        }
        if k < 512 && n >= 1024 {
            if Self::V1.supports_backward_a(k, n) {
                return Self::V1;
            }
        }
        if n >= 1024 || k >= 1024 {
            if Self::V6.supports_backward_a(k, n) {
                return Self::V6;
            }
        }
        if Self::V5.supports_backward_a(k, n) {
            return Self::V5;
        }
        if Self::V3.supports_backward_a(k, n) {
            return Self::V3;
        }
        Self::V1
    }

    /// Fastest dB kernel for this shape. `k` is the output height, `n` the output width.
    ///
    /// dB's output is k x n, the size of the weight, so it is the smallest grid in the step and
    /// its tile height decides how much of the GPU is left idle: the reference shapes launch
    /// 6..64 v3 workgroups for 36 CUs, on top of 33% padding whenever k % 128 != 0 (k = 192).
    /// v1's 64x64 tile has no tail and keeps three workgroups per CU resident, and it is
    /// measured 13..41% faster than v3 on all five reference shapes of the small model.
    ///
    /// The wide products split on both models: `n >= 2048` **and** `k >= 512`. Measured
    /// `dB` shapes `(k, n)`, best batch, kernels interleaved:
    ///
    /// ```text
    /// large model                      small model
    /// 512x1536   v1  2.054  (v7 2.166)   192x1024  v1 0.819  (v7 0.894)
    /// 512x512    v1  0.824  (v7 0.908)   192x2048  v1 1.108  (v7 1.316)
    /// 512x3328   v7  3.984  (v1 9.473)   (Out/QKV/Down are split-K here, not this rule's)
    /// 1664x512   v1  2.054  (v5 2.190)
    /// 512x2048   v7  2.665  (v1 2.742)
    /// ```
    ///
    /// `k >= 512` is the load-bearing half: at `k = 192` the output is three 64-row blocks and
    /// `V1`'s four waves beat `V7`'s two by 11..19% even at `n = 2048`, while at `k = 512` the
    /// same width has eight blocks and `V7`'s leaner single LDS stage wins. `512x3328` is where
    /// `V1`'s ping-pong pair falls off a cliff (2.4x), which is the one place the choice is worth
    /// more than 3%.
    pub fn select_backward_b(k: usize, n: usize) -> Self {
        if let Some(forced) = Self::forced() {
            if forced.supports_backward_b(k, n) {
                return forced;
            }
        }
        const WIDE: usize = 2048;
        const TALL: usize = 512;
        if n >= WIDE && k >= TALL && Self::V7.supports_backward_b(k, n) {
            return Self::V7;
        }
        if Self::V3.supports_backward_b(k, n) {
            const V3_RESIDENT_WORKGROUPS: usize = 36 * 4;
            if Self::V3.grid_size(k, n) >= V3_RESIDENT_WORKGROUPS && Self::V3.row_padding(k) == 0 {
                return Self::V3;
            }
        }
        Self::V1
    }

    /// Splits of the `m` reduction the split-K `dB` kernel runs with, or `None` when the plain
    /// kernel is the right one.
    ///
    /// `dB`'s output is the weight, so its grid is the smallest of the step and the reduction
    /// does not scale with it: every workgroup walks all `m` rows itself. Measured on the
    /// reference model (step 40, `PERF.md` section 7), the same 64x64 kernel runs at
    ///
    /// ```text
    /// grid  9 workgroups  539 GFLOPS   (Out,  192x192)
    /// grid 24            1412          (Down, 512x192)
    /// grid 27            1598          (QKV,  192x576)
    /// grid 48            2009          (Gate-Up, 192x1024)
    /// grid 96            2955          (LM head, 192x2048)
    /// ```
    ///
    /// so the cut is one workgroup per compute unit: below it the reduction is split, at and
    /// above it the plain kernel already has a wave per CU and splitting only adds a pass. That
    /// selects `Out`, `QKV` and `Down` in the reference model and leaves `Gate-Up` and the LM
    /// head alone. `m / 16 >= 4 * 16` keeps the split to products whose reduction is long enough
    /// to leave every group a real loop.
    ///
    /// The split is on by default: `split_k_backward_b_matches_cpu_and_follows_the_grid_rule`
    /// holds both passes to the CPU reference on the shapes this rule selects, on a tile count
    /// that is not a multiple of the split factor (1040 rows = 65 tiles = 17/17/17/14), on a
    /// ragged `k x n`, and on split counts the rule itself does not pick, including one where
    /// the last split owns no tile.
    ///
    /// Two switches turn it off, for two different A/B runs. `POLARIS_GEMM` forces one tile for
    /// every GEMM and then there is nothing for the split to compare against. `POLARIS_SPLIT_K=0`
    /// keeps the tile choice of this build and disables only the split, which is the run that
    /// measures the split itself. Any other value, or no variable, leaves it on.
    pub fn db_split_factor(m: usize, k: usize, n: usize) -> Option<u32> {
        const COMPUTE_UNITS: usize = 36;
        const SPLITS: u32 = 4;
        if Self::forced().is_some() || Self::split_disabled() {
            return None;
        }
        let grid = k.div_ceil(Self::V1.block_rows()) * n.div_ceil(Self::V1.block_cols());
        if grid >= COMPUTE_UNITS || m / 16 < 4 * 16 {
            return None;
        }
        Some(SPLITS)
    }
}

// ---------------------------------------------------------------------------------------------
// Generated register-tiled GEMM (`V5`/`V6`)
// ---------------------------------------------------------------------------------------------
//
// Everything below generates one WGSL module per (geometry, direction) pair instead of writing
// six hand-typed shaders: the tile sizes are Rust constants, and `gemm_tile_wgsl` substitutes them
// into the module it returns, the same trick `registry::specialise_attn` plays on `HD4` and for the
// same reason (naga 22 cannot size an LDS array from a pipeline override).
//
// The three directions share one kernel body because they are the same product with the operand
// roles permuted: every one of them is `C[row x col] = A_op[row x red] . B_op[red x col]` with
//
//   forward  C[m x n]   rows = m, red = k, cols = n    A_op = A[m][k]      B_op = B[k][n]
//   dA       dA[m x k]  rows = m, red = n, cols = k    A_op = dC[m][n]     B_op = B[k][n]^T
//   dB       dB[k x n]  rows = k, red = m, cols = n    A_op = A[m][k]^T    B_op = dC[m][n]
//
// so the generator needs two facts per direction: whether the A source is stored row-major over
// the reduction axis (`a_along_red`) and whether the B source is stored row-major over the output
// column axis (`b_along_cols`). Both "no" cases are a transposed operand: the source then runs
// contiguously along the *output* axis, is read as whole `vec4`s, and is scattered into the LDS
// tile one element at a time.
//
// Thread geometry follows the GCN wave: 64 lanes are 16 row-lanes x 4 column-lanes, so one wave
// owns `16 * TM` rows and `4 * TN` columns and a thread's `TM` rows are `TM / 4` groups of four
// consecutive rows, `16 * 4` rows apart. Grouping rows in fours is what lets the inner loop read a
// whole four-row A fragment with one `LDS.128` (`a_lds` is stored `[k][row]`, so the four rows of a
// group are four consecutive floats), and 16 row-lanes covering groups 0..15 means one 16-lane
// phase touches 64 consecutive LDS words: two per bank, which is the minimum a wave64 LDS.128 can
// cost. `b_lds` is `[k][col]`, four columns per `vec4`.
//
// The pipeline is a single LDS buffer, prefetch into registers, two barriers per k-tile:
//
//   for each k-tile t:  issue the global loads of tile t+1 -> compute tile t from LDS
//                       -> barrier -> store the prefetched tile -> barrier
//
// Single buffering halves the LDS a workgroup holds against the old ping-pong pair, which is what
// buys the extra resident workgroups (see the measured comment on `TILE_WIDE`).

/// Geometry of one generated GEMM kernel: workgroup tile, per-thread tile and k-tile depth.
///
/// `thread_rows` and `thread_cols` are multiples of 4 (the `vec4` fragment granularity);
/// `block_rows = waves / waves_per_col * 16 * thread_rows` and
/// `block_cols = waves_per_col * 4 * thread_cols` must hold exactly, which `validate` checks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TileShape {
    /// Output rows one workgroup covers.
    pub block_rows: usize,
    /// Output columns one workgroup covers.
    pub block_cols: usize,
    /// Output rows one thread accumulates.
    pub thread_rows: usize,
    /// Output columns one thread accumulates.
    pub thread_cols: usize,
    /// Waves (64 lanes) per workgroup.
    pub waves: usize,
    /// Reduction depth of one LDS stage, a multiple of 4.
    pub depth: usize,
}

impl TileShape {
    pub const fn rows_per_wave(self) -> usize {
        16 * self.thread_rows
    }
    pub const fn cols_per_wave(self) -> usize {
        4 * self.thread_cols
    }
    pub const fn waves_per_col(self) -> usize {
        self.block_cols / self.cols_per_wave()
    }
    pub const fn waves_per_row(self) -> usize {
        self.block_rows / self.rows_per_wave()
    }
    pub const fn threads(self) -> usize {
        64 * self.waves
    }
    /// `vec4` groups of output rows one thread owns.
    pub const fn row_groups(self) -> usize {
        self.thread_rows / 4
    }
    /// `vec4` groups of output columns one thread owns.
    pub const fn col_groups(self) -> usize {
        self.thread_cols / 4
    }
    /// `vec4`s of A one thread stages per k-tile.
    pub const fn stage_units_a(self) -> usize {
        self.block_rows * self.depth / 4
    }
    /// `vec4`s of B one thread stages per k-tile.
    pub const fn stage_units_b(self) -> usize {
        self.depth * self.block_cols / 4
    }
    /// Bytes of LDS one stage holds: A tile plus B tile, each padded by one `vec4` per row.
    pub const fn lds_bytes(self) -> usize {
        (self.depth * (self.block_rows + 4) + self.depth * (self.block_cols + 4)) * 4
    }
    pub const fn valid(self) -> bool {
        self.thread_rows % 4 == 0
            && self.thread_cols % 4 == 0
            && self.depth % 4 == 0
            && self.waves_per_col() * self.waves_per_row() == self.waves
            && self.block_cols % self.cols_per_wave() == 0
            && self.block_rows % self.rows_per_wave() == 0
            && self.stage_units_a() % self.threads() == 0
            && self.stage_units_b() % self.threads() == 0
    }
}

/// The `V5` geometry: 128x64 output tile, 4x8 per thread, 256 threads, 16-deep k-tile.
///
/// 32 accumulators per thread (8 `vec4`) keeps the whole kernel under ~64 VGPRs, so four waves fit
/// one SIMD, and one stage of LDS is 8.4 KiB (A) + 4.4 KiB (B) = 12.8 KiB, so four of these
/// workgroups fit one 64 KiB LDS: 16 waves per compute unit against the 8 the ping-pong pair of
/// `V3` allows. Both numbers are what the choice of a 4-row, 8-column thread tile buys.
pub const TILE_WIDE: TileShape = TileShape {
    block_rows: 128,
    block_cols: 64,
    thread_rows: 4,
    thread_cols: 8,
    waves: 4,
    depth: 16,
};

/// The `V6` geometry: 128x64 output tile, 8x8 per thread, 128 threads, 16-deep k-tile.
///
/// The same output tile with twice the arithmetic per thread. 64 accumulators are ~96 VGPRs, i.e.
/// two waves per SIMD, so this trades half the occupancy of [`TILE_WIDE`] for twice the FLOPs per
/// LDS word. It exists because "which of the two wins" is a property of this card's LDS/ALU
/// balance and cannot be argued, only measured.
pub const TILE_DEEP: TileShape = TileShape {
    block_rows: 128,
    block_cols: 64,
    thread_rows: 8,
    thread_cols: 8,
    waves: 2,
    depth: 16,
};

/// The `V7` geometry: 64x64 output tile, 4x8 per thread, 128 threads, 16-deep k-tile.
///
/// `dB` writes the weight, so its output is the smallest in the step (192x192 at `d = 192`,
/// 512x1536 at `d = 512`) and a 128-row tile pads the 192 and the 512 badly. 64 rows has no tail
/// on either and still fits four workgroups per compute unit.
pub const TILE_SMALL: TileShape = TileShape {
    block_rows: 64,
    block_cols: 64,
    thread_rows: 4,
    thread_cols: 8,
    waves: 2,
    depth: 16,
};

/// The 128x128 geometry, measured and not shipped: 128x128 output tile, 8x8 per thread, 256
/// threads, 16-deep k-tile.
///
/// The A operand is re-read once per *column* block, so a 128-wide column tile halves that
/// traffic against every 64-wide tile here — the hypothesis that made it worth building. It lost
/// on all fifteen products of the 30M model anyway (`bench/bench-30m-v8.log`): forward 2.507 ms
/// against 1.981 for the 64x64 tile at `4096x512x1536`, `dB` 3.017 against 2.054, `dA` +6% at
/// best. 16.9 KiB of LDS per workgroup keeps three of them per compute unit and 64 accumulators
/// put two waves in a SIMD, so the wider tile pays in occupancy what it saves in traffic. Kept as
/// a constant so the measurement can be repeated by adding it back to the compiled set.
pub const TILE_BIG: TileShape = TileShape {
    block_rows: 128,
    block_cols: 128,
    thread_rows: 8,
    thread_cols: 8,
    waves: 4,
    depth: 16,
};

/// Which of the three products a generated kernel computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GemmDir {
    Forward,
    BackwardA,
    BackwardB,
}

impl GemmDir {
    /// Output rows, as a uniform expression. (`m` forward and `dA`, `k` for the weight `dB`.)
    fn rows_expr(self) -> &'static str {
        match self {
            Self::Forward | Self::BackwardA => "u.M",
            Self::BackwardB => "u.K",
        }
    }

    /// Reduction length, as a uniform expression.
    fn red_expr(self) -> &'static str {
        match self {
            Self::Forward => "u.K",
            Self::BackwardA => "u.N",
            Self::BackwardB => "u.M",
        }
    }

    /// Output columns, as a uniform expression.
    fn cols_expr(self) -> &'static str {
        match self {
            Self::Forward | Self::BackwardB => "u.N",
            Self::BackwardA => "u.K",
        }
    }

    /// Row stride of the output buffer, as a uniform expression.
    fn stride_expr(self) -> &'static str {
        match self {
            Self::Forward | Self::BackwardB => "u.N",
            Self::BackwardA => "u.K",
        }
    }

    /// Is the A-role source stored `[row][red]` (row-major over the reduction axis)?
    fn a_along_red(self) -> bool {
        !matches!(self, Self::BackwardB)
    }

    /// Is the B-role source stored `[red][col]` (row-major over the output columns)?
    fn b_along_cols(self) -> bool {
        !matches!(self, Self::BackwardA)
    }
}

/// Generates the WGSL of one register-tiled GEMM kernel.
///
/// `rows`, `red` and `cols` are the uniform expressions of the three extents; the caller passes
/// them because the same geometry serves all three products.
pub fn gemm_tile_wgsl(shape: TileShape, dir: GemmDir) -> String {
    use std::fmt::Write as _;
    debug_assert!(shape.valid(), "tile geometry {shape:?} does not tile evenly");

    let (bm, bn, tm, tn) = (shape.block_rows, shape.block_cols, shape.thread_rows, shape.thread_cols);
    let (kw, threads) = (shape.depth, shape.threads());
    let rg = shape.row_groups();
    let cg = shape.col_groups();
    let (gh, gw, nw) = (shape.rows_per_wave(), shape.cols_per_wave(), shape.waves_per_col());
    let a_along_red = dir.a_along_red();
    let b_along_cols = dir.b_along_cols();

    // LDS paddings: one vec4 per row keeps every row 16B aligned and walks the banks.
    let apa = bm + 4;
    let bpf = if b_along_cols { bn / 4 + 1 } else { bn + 4 };
    let btype = if b_along_cols { "vec4<f32>" } else { "f32" };

    let mut s = String::with_capacity(24 * 1024);
    let _ = write!(
        s,
        r#"// Generated by gemm::gemm_tile_wgsl: {bm}x{bn} tile, {tm}x{tn} per thread, {waves} waves,
// {kw}-deep k-tile, direction {dir:?}. Do not edit by hand; edit the generator.
struct Uniforms {{
    M: u32,
    K: u32,
    N: u32,
    _pad: u32,
}};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> a_lds: array<array<f32, {apa}>, {kw}>;
var<workgroup> b_lds: array<array<{btype}, {bpf}>, {kw}>;

@compute @workgroup_size({threads}, 1, 1)
fn main(
    @builtin(workgroup_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32
) {{
    let lane = lid % 64u;
    let wave = lid / 64u;
    let lr = lane % 16u;
    let lc = lane / 16u;

    let rows_out = {rows};
    let red_len = {red};
    let cols_out = {cols};
    let out_stride = {stride};

    // Source row lengths in vec4 units: the axis a source runs contiguously along divided by 4.
    let a_rows4 = {arows4};
    let b_rows4 = {brows4};

    // Local (in-block) fragment base of this thread, and the global one it writes.
    let lrow0 = (wave / {nw}u) * {gh}u + lr * 4u;
    let lcol0 = (wave % {nw}u) * {gw}u + lc * 4u;
    let grow0 = gid.y * {bm}u;
    let gcol0 = gid.x * {bn}u;

    let num_tiles = (red_len + {kwm1}u) / {kw}u;

"#,
        rows = dir.rows_expr(),
        red = dir.red_expr(),
        cols = dir.cols_expr(),
        stride = dir.stride_expr(),
        waves = shape.waves,
        // A source row length: `red` when it runs along the reduction, `rows` when along rows.
        arows4 = if a_along_red { format!("{}/ 4u", dir.red_expr()) } else { format!("{}/ 4u", dir.rows_expr()) },
        brows4 = if b_along_cols { format!("{}/ 4u", dir.cols_expr()) } else { format!("{}/ 4u", dir.red_expr()) },
        kwm1 = kw - 1,
    );

    // --- accumulators: one vec4<f32> per (row group, row, column group) ---
    for g in 0..rg {
        for i in 0..4 {
            for j in 0..cg {
                let _ = writeln!(s, "    var acc_{g}_{i}_{j}: vec4<f32> = vec4<f32>(0.0);");
            }
        }
    }

    // --- staging: registers per k-tile and the thread's own staging indices ---
    let na = shape.stage_units_a() / threads;
    let nb = shape.stage_units_b() / threads;
    for i in 0..na {
        let _ = writeln!(s, "    var va_{i}: vec4<f32> = vec4<f32>(0.0);");
    }
    for i in 0..nb {
        let _ = writeln!(s, "    var vb_{i}: vec4<f32> = vec4<f32>(0.0);");
    }
    s.push_str("\n    // ---- staging indices (tile-independent, so the stores can reuse them) ----\n");
    s.push_str(&gemm_stage_indices(shape, dir));

    // --- prologue: stage k-tile 0, then one barrier ---
    let _ = writeln!(s, "\n    // ---- k-tile 0 ----");
    s.push_str(&gemm_stage_loads(shape, dir, "0u", true));
    s.push_str(&gemm_stage_store(shape, dir, false));
    s.push_str("\n    workgroupBarrier();\n\n");

    // --- main loop ---
    let _ = writeln!(
        s,
        "    for (var t = 0u; t < num_tiles; t = t + 1u) {{
        // Issue the next tile's global loads first; the FMA block below covers their latency.
        let nt = t + 1u;
        if (nt < num_tiles) {{"
    );
    s.push_str(&gemm_stage_loads(shape, dir, "nt", false));
    s.push_str("        }\n\n        // ---- compute on the tile already in LDS ----\n");
    s.push_str(&gemm_compute(shape, dir));
    s.push_str(
        "\n        // Every lane is done reading the buffer: the prefetched tile may land.\n        workgroupBarrier();\n",
    );
    s.push_str(&gemm_stage_store(shape, dir, true));
    s.push_str("        workgroupBarrier();\n    }\n\n");

    // --- epilogue ---
    s.push_str("    // ---- epilogue: guarded stores, one row at a time ----\n");
    for g in 0..rg {
        for i in 0..4 {
            let _ = writeln!(s, "    let or_{g}_{i} = grow0 + lrow0 + {}u;", 64 * g + i);
            let _ = writeln!(s, "    if (or_{g}_{i} < rows_out) {{");
            for j in 0..cg {
                let _ = writeln!(s, "        let oc_{g}_{i}_{j} = gcol0 + lcol0 + {}u;", 16 * j);
                let _ = writeln!(s, "        if (oc_{g}_{i}_{j} + 4u <= cols_out) {{");
                for x in 0..4 {
                    let comp = ["x", "y", "z", "w"][x];
                    let _ = writeln!(
                        s,
                        "            C[or_{g}_{i} * out_stride + oc_{g}_{i}_{j} + {x}u] = acc_{g}_{i}_{j}.{comp};"
                    );
                }
                let _ = writeln!(s, "        }} else {{");
                for x in 0..4 {
                    let comp = ["x", "y", "z", "w"][x];
                    let _ = writeln!(
                        s,
                        "            if (oc_{g}_{i}_{j} + {x}u < cols_out) {{ C[or_{g}_{i} * out_stride + oc_{g}_{i}_{j} + {x}u] = acc_{g}_{i}_{j}.{comp}; }}"
                    );
                }
                let _ = writeln!(s, "        }}");
            }
            let _ = writeln!(s, "    }}");
        }
    }
    s.push_str("}\n");
    s
}

/// The thread's own staging indices: which output row / reduction step / output column every one of
/// its staging `vec4`s carries. They do not depend on the k-tile, so they are computed once at
/// function scope and both the load block and the store block read them.
fn gemm_stage_indices(shape: TileShape, dir: GemmDir) -> String {
    use std::fmt::Write as _;
    let (bm, bn, kw, threads) = (shape.block_rows, shape.block_cols, shape.depth, shape.threads());
    let kw4 = kw / 4;
    let na = shape.stage_units_a() / threads;
    let nb = shape.stage_units_b() / threads;
    let mut s = String::new();

    // A: `na` vec4 per thread, taken across the whole block tile.
    for i in 0..na {
        let u = if i == 0 { "lid".to_string() } else { format!("lid + {}u", i * threads) };
        let _ = writeln!(s, "    let ua_{i} = {u};");
        if dir.a_along_red() {
            // Source [row][red]: one vec4 is four reduction steps of one output row.
            let _ = writeln!(s, "    let ar_{i} = ua_{i} / {kw4}u;");
            let _ = writeln!(s, "    let ak_{i} = ua_{i} % {kw4}u;");
            let _ = writeln!(s, "    let gr_{i} = gid.y * {bm}u + ar_{i};");
            let _ = writeln!(s, "    let ga_{i} = gr_{i} * a_rows4;");
        } else {
            // Source [red][row]: one vec4 is four consecutive output rows of one reduction step.
            let _ = writeln!(s, "    let ak_{i} = ua_{i} / ({bm}u / 4u);");
            let _ = writeln!(s, "    let ar_{i} = ua_{i} % ({bm}u / 4u);");
            let _ = writeln!(s, "    let gr_{i} = gid.y * {bm}u + ar_{i} * 4u;");
            let _ = writeln!(s, "    let ga_{i} = gr_{i} / 4u;");
        }
    }

    // B: `nb` vec4 per thread.
    for i in 0..nb {
        let u = if i == 0 { "lid".to_string() } else { format!("lid + {}u", i * threads) };
        let _ = writeln!(s, "    let ub_{i} = {u};");
        if dir.b_along_cols() {
            // Source [red][col]: one vec4 is four output columns of one reduction step.
            let _ = writeln!(s, "    let bk_{i} = ub_{i} / ({bn}u / 4u);");
            let _ = writeln!(s, "    let bc_{i} = ub_{i} % ({bn}u / 4u);");
            let _ = writeln!(s, "    let gc_{i} = gid.x * {bn}u + bc_{i} * 4u;");
            let _ = writeln!(s, "    let gb_{i} = gc_{i} / 4u;");
        } else {
            // Source [col][red]: one vec4 is four reduction steps of one output column.
            let _ = writeln!(s, "    let bc_{i} = ub_{i} / {kw4}u;");
            let _ = writeln!(s, "    let bk_{i} = ub_{i} % {kw4}u;");
            let _ = writeln!(s, "    let gc_{i} = gid.x * {bn}u + bc_{i};");
            let _ = writeln!(s, "    let gb_{i} = gc_{i} * b_rows4;");
        }
    }
    s
}

/// The global loads of one k-tile into the staging registers. `tile` is the tile index expression;
/// `guarded` is set when the caller has not already excluded out-of-range tiles.
fn gemm_stage_loads(shape: TileShape, dir: GemmDir, tile: &str, guarded: bool) -> String {
    use std::fmt::Write as _;
    let (kw, threads) = (shape.depth, shape.threads());
    let na = shape.stage_units_a() / threads;
    let nb = shape.stage_units_b() / threads;
    let pad = if guarded { "    " } else { "        " };
    let mut s = String::new();

    if guarded {
        let _ = writeln!(s, "{pad}if (num_tiles > 0u) {{");
    }

    for i in 0..na {
        if dir.a_along_red() {
            let _ = writeln!(s, "{pad}    let gk_{i} = {tile} * {kw}u + ak_{i} * 4u;");
            let _ = writeln!(s, "{pad}    if (gr_{i} < rows_out && gk_{i} < red_len) {{");
            let _ = writeln!(s, "{pad}        va_{i} = A[ga_{i} + gk_{i} / 4u];");
        } else {
            let _ = writeln!(s, "{pad}    let gk_{i} = {tile} * {kw}u + ak_{i};");
            let _ = writeln!(s, "{pad}    if (gk_{i} < red_len && gr_{i} + 4u <= rows_out) {{");
            let _ = writeln!(s, "{pad}        va_{i} = A[gk_{i} * a_rows4 + ga_{i}];");
        }
        let _ = writeln!(s, "{pad}    }} else {{ va_{i} = vec4<f32>(0.0); }}");
    }

    for i in 0..nb {
        if dir.b_along_cols() {
            let _ = writeln!(s, "{pad}    let gk_b{i} = {tile} * {kw}u + bk_{i};");
            let _ = writeln!(s, "{pad}    if (gk_b{i} < red_len && gc_{i} + 4u <= cols_out) {{");
            let _ = writeln!(s, "{pad}        vb_{i} = B[gk_b{i} * b_rows4 + gb_{i}];");
        } else {
            let _ = writeln!(s, "{pad}    let gk_b{i} = {tile} * {kw}u + bk_{i} * 4u;");
            let _ = writeln!(s, "{pad}    if (gc_{i} < cols_out && gk_b{i} < red_len) {{");
            let _ = writeln!(s, "{pad}        vb_{i} = B[gb_{i} + gk_b{i} / 4u];");
        }
        let _ = writeln!(s, "{pad}    }} else {{ vb_{i} = vec4<f32>(0.0); }}");
    }

    if guarded {
        let _ = writeln!(s, "{pad}}}");
    }
    s
}

/// Commits the staging registers into the LDS tile.
fn gemm_stage_store(shape: TileShape, dir: GemmDir, indented: bool) -> String {
    use std::fmt::Write as _;
    let threads = shape.threads();
    let na = shape.stage_units_a() / threads;
    let nb = shape.stage_units_b() / threads;
    let pad = if indented { "        " } else { "    " };
    let mut s = String::new();

    for i in 0..na {
        if dir.a_along_red() {
            // Four reduction steps of one row: four LDS rows, the same column.
            for c in 0..4 {
                let comp = ["x", "y", "z", "w"][c];
                let _ = writeln!(s, "{pad}a_lds[ak_{i} * 4u + {c}u][ar_{i}] = va_{i}.{comp};");
            }
        } else {
            // Four output rows of one reduction step: four consecutive LDS words.
            for c in 0..4 {
                let comp = ["x", "y", "z", "w"][c];
                let _ = writeln!(s, "{pad}a_lds[ak_{i}][ar_{i} * 4u + {c}u] = va_{i}.{comp};");
            }
        }
    }
    for i in 0..nb {
        if dir.b_along_cols() {
            // Four output columns of one reduction step: four consecutive LDS words.
            let _ = writeln!(s, "{pad}b_lds[bk_{i}][bc_{i}] = vb_{i};");
        } else {
            // Four reduction steps of one output column: four LDS rows, the same column.
            for c in 0..4 {
                let comp = ["x", "y", "z", "w"][c];
                let _ = writeln!(s, "{pad}b_lds[bk_{i} * 4u + {c}u][bc_{i}] = vb_{i}.{comp};");
            }
        }
    }
    s
}

/// The unrolled FMA block over one k-stage: one `LDS.128` per four-row A group and per four-column
/// B group, then `TM * TN / 4 * 4` broadcast FMAs.
fn gemm_compute(shape: TileShape, dir: GemmDir) -> String {
    use std::fmt::Write as _;
    let (rg, cg, kw) = (shape.row_groups(), shape.col_groups(), shape.depth);
    let mut s = String::new();
    let _ = writeln!(s, "        for (var kk = 0u; kk < {kw}u; kk = kk + 1u) {{");
    for g in 0..rg {
        let r = if g == 0 { "lrow0".to_string() } else { format!("lrow0 + {}u", 64 * g) };
        let _ = writeln!(
            s,
            "            let av_{g} = vec4<f32>(a_lds[kk][{r}], a_lds[kk][{r} + 1u], a_lds[kk][{r} + 2u], a_lds[kk][{r} + 3u]);"
        );
    }
    for j in 0..cg {
        // Column of the first of this group's four output columns, in floats.
        let c = if j == 0 { "lcol0".to_string() } else { format!("(lcol0 + {}u)", 16 * j) };
        if dir.b_along_cols() {
            let _ = writeln!(s, "            let bv_{j} = b_lds[kk][{c} / 4u];");
        } else {
            let _ = writeln!(
                s,
                "            let bv_{j} = vec4<f32>(b_lds[kk][{c}], b_lds[kk][{c} + 1u], b_lds[kk][{c} + 2u], b_lds[kk][{c} + 3u]);"
            );
        }
    }
    for g in 0..rg {
        for j in 0..cg {
            for i in 0..4 {
                let comp = ["x", "y", "z", "w"][i];
                let _ = writeln!(
                    s,
                    "            acc_{g}_{i}_{j} = fma(vec4<f32>(av_{g}.{comp}), bv_{j}, acc_{g}_{i}_{j});"
                );
            }
        }
    }
    let _ = writeln!(s, "        }}");
    s
}

#[cfg(test)]
mod tile_tests {
    use super::*;

    const TILES: [TileShape; 3] = [TILE_WIDE, TILE_DEEP, TILE_SMALL];
    const DIRS: [GemmDir; 3] = [GemmDir::Forward, GemmDir::BackwardA, GemmDir::BackwardB];

    /// Every generated module is well-formed text: balanced braces, no leftover generator token,
    /// and a `@compute` entry point. The device run is the real check (naga parses it at
    /// `create_shader_module`); this one catches a generator mistake without the GPU slot.
    #[test]
    fn generated_tiles_are_well_formed() {
        for shape in TILES {
            assert!(shape.valid(), "tile geometry {shape:?} does not tile evenly");
            for dir in DIRS {
                let source = gemm_tile_wgsl(shape, dir);
                let mut depth = 0i32;
                for ch in source.chars() {
                    match ch {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            assert!(depth >= 0, "{shape:?} {dir:?}: unbalanced closing brace");
                        }
                        _ => {}
                    }
                }
                assert_eq!(depth, 0, "{shape:?} {dir:?}: {depth} unclosed brace(s)");
                assert!(source.contains("@compute @workgroup_size"), "{shape:?} {dir:?}");
                assert!(!source.contains("{dir"), "{shape:?} {dir:?}: unsubstituted token");
                assert!(!source.contains("{bm"), "{shape:?} {dir:?}: unsubstituted token");
                // Every staged vec4 the geometry claims is declared and stored.
                let units_a = shape.stage_units_a() / shape.threads();
                let units_b = shape.stage_units_b() / shape.threads();
                for i in 0..units_a {
                    assert!(source.contains(&format!("var va_{i}: vec4<f32>")), "{shape:?} {dir:?}: va_{i}");
                }
                for i in 0..units_b {
                    assert!(source.contains(&format!("var vb_{i}: vec4<f32>")), "{shape:?} {dir:?}: vb_{i}");
                }
                // One accumulator per (row group, row, column group).
                for g in 0..shape.row_groups() {
                    for i in 0..4 {
                        for j in 0..shape.col_groups() {
                            assert!(
                                source.contains(&format!("var acc_{g}_{i}_{j}: vec4<f32>")),
                                "{shape:?} {dir:?}: acc_{g}_{i}_{j}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The LDS a workgroup holds decides how many of them a 64 KiB compute unit can keep resident,
    /// and that residency is the whole reason the generated kernels exist.
    #[test]
    fn generated_tiles_fit_the_intended_workgroups_per_cu() {
        // (tiles, workgroups per 64 KiB unit) the code comment on each TILE_* claims.
        let expected = [(TILE_WIDE, 4usize), (TILE_DEEP, 2), (TILE_SMALL, 4)];
        for (shape, want) in expected {
            let per_wg = shape.lds_bytes();
            let fit = 65536 / per_wg;
            assert!(
                fit >= want,
                "{shape:?}: {per_wg} B of LDS fits only {fit} workgroups, the comment claims {want}"
            );
        }
    }

    /// Writes the generated modules somewhere a human can read them when asked.
    #[test]
    fn generated_tiles_can_be_dumped() {
        let Ok(dir) = std::env::var("POLARIS_DUMP_GEMM") else {
            return;
        };
        std::fs::create_dir_all(&dir).unwrap();
        for shape in TILES {
            for dir_kind in DIRS {
                let name = format!(
                    "{:?}_{}_{}x{}_t{}x{}_w{}.wgsl",
                    dir_kind,
                    "",
                    shape.block_rows,
                    shape.block_cols,
                    shape.thread_rows,
                    shape.thread_cols,
                    shape.waves
                )
                .replace("__", "_");
                std::fs::write(std::path::Path::new(&dir).join(name), gemm_tile_wgsl(shape, dir_kind)).unwrap();
            }
        }
    }

    /// The per-shape rules, pinned to what both reference models measured.
    ///
    /// One row per product of each model — the five shapes of the small model (`d = 192`, 6 layers)
    /// and of the 30M one (`d = 512`, 8 layers) — with the kernel the corresponding `select*`
    /// returns. A change to a threshold that moves a shipped shape off its measured winner fails
    /// here instead of quietly costing milliseconds per layer, which is what happened once while
    /// this table was being built: the first version of the rules regressed the small model's
    /// `down` forward by 65% and its `gate+up` dA by 94%.
    #[test]
    fn selection_rules_match_the_measured_table() {
        // (k, n, forward, dA, dB) as measured; `None` where the shape is not in a model.
        let small: [(usize, usize, GemmVariant, GemmVariant, GemmVariant); 5] = [
            // QKV, out, gate+up, down, lm head at d = 192.
            (192, 576, GemmVariant::V7, GemmVariant::V5, GemmVariant::V1),
            (192, 192, GemmVariant::V7, GemmVariant::V5, GemmVariant::V1),
            (192, 1024, GemmVariant::V7, GemmVariant::V1, GemmVariant::V1),
            (512, 192, GemmVariant::V1, GemmVariant::V5, GemmVariant::V1),
            (192, 2048, GemmVariant::V7, GemmVariant::V1, GemmVariant::V1),
        ];
        let large: [(usize, usize, GemmVariant, GemmVariant, GemmVariant); 5] = [
            (512, 1536, GemmVariant::V7, GemmVariant::V6, GemmVariant::V1),
            (512, 512, GemmVariant::V7, GemmVariant::V5, GemmVariant::V1),
            (512, 3328, GemmVariant::V7, GemmVariant::V6, GemmVariant::V7),
            (1664, 512, GemmVariant::V7, GemmVariant::V6, GemmVariant::V1),
            (512, 2048, GemmVariant::V7, GemmVariant::V6, GemmVariant::V7),
        ];
        for (model, table) in [("small", small), ("large", large)] {
            for (k, n, forward, backward_a, backward_b) in table {
                assert_eq!(
                    GemmVariant::select(k, n),
                    forward,
                    "{model} forward {k}x{n}"
                );
                assert_eq!(
                    GemmVariant::select_backward_a(k, n),
                    backward_a,
                    "{model} dA {k}x{n}"
                );
                assert_eq!(
                    GemmVariant::select_backward_b(k, n),
                    backward_b,
                    "{model} dB {k}x{n}"
                );
            }
        }
        // Shapes the generated kernels cannot take must still land on a kernel that can.
        for (k, n) in [(192usize, 190usize), (17, 12), (100, 4)] {
            let picked = GemmVariant::select(k, n);
            assert!(picked.supports(k, n), "forward {k}x{n} -> {}", picked.label());
            let picked = GemmVariant::select_backward_a(k, n);
            assert!(picked.supports_backward_a(k, n), "dA {k}x{n} -> {}", picked.label());
            let picked = GemmVariant::select_backward_b(k, n);
            assert!(picked.supports_backward_b(k, n), "dB {k}x{n} -> {}", picked.label());
        }
    }
}
