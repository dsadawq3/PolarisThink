//! Ternary-weight GEMM race: the fastest WGSL mechanism for `C[m x n] = A[m x k] * W[k x n]`
//! with `W` on the ternary lattice {-1, 0, +1}, on gfx803 (fp32 ALU only, no dot instructions,
//! `countOneBits` measured quarter-rate in `isa.rs`). The file name is the hunt's name; what
//! lives inside is the mechanism race the ternary branch of the trainer needs if its stored
//! ternary weights become the shipped mode and every GEMM consumes a ternary matrix times an
//! fp32 matrix.
//!
//! The product raced is the forward role (and `dA = dC * W^T`, same B-role structure): A is
//! fp32 activations, W is exactly {-1, 0, +1}. The per-group scales of `ternary.md` multiply
//! one output unit each after the GEMM, identically for every variant, so they are folded out
//! of the race. `dB = A^T * dC` has the ternary matrix as its *output* (the fp32 gradient) and
//! is not a ternary product at all. Ternary GEMM in f32 sums is exact math: the bar is speed,
//! not precision.
//!
//! # Mechanisms and their arithmetic, before any kernel
//!
//! Per output element per k, the dense control (generated v7 tile, 4x8 per thread) issues
//! 32 FMAs + 4 scalar A reads + 2 vec4 B reads per 32 products = 1.22 wave-instructions per
//! product and moves 48 B per lane-k = 1.5 LDS B per product. Measured, it runs at 3305 GF/s
//! on `4096x512x1536`, i.e. 54% of the 6.17 TFLOPS VALU peak: dense is VALU-issue-bound.
//!
//! - (a) skip-zero CSR, built below in three variants: two thread geometries (R=4 and R=8
//!   rows x 4 columns of the 64x64 tile) and one pipelined walk (`csr 4x4p`, next code loaded
//!   before the current A fragment). Per nonzero entry a thread with
//!   R rows issues R FMAs + R/4 LDS.128 + 1 code read + ~3 loop ops = (1.25 + 5/R)
//!   wave-instructions per product, and moves (4R + 4)/R = 4 + 4/R LDS B per product (5.0 at
//!   R=4, 4.5 at R=8) against dense's 1.5. So CSR trades 1.5-3.3x more LDS bytes and
//!   1.4-1.8x more issue slots per product for walking only the nonzero share p = 1 - z of
//!   the k axis. Issue crossover: p < 0.54 (R=4) / p < 0.70 (R=8), i.e. zero share above
//!   ~0.46 / ~0.30 before divergence; the wave runs to the longest list among its columns,
//!   which inflates the effective p by ~+0.1 at p = 0.4..0.6 (E[max] of 16-32 binomials) and
//!   moves the real crossover lower. Training starts at ~57% zeros and drifts to ~20%, so the
//!   interesting question is exactly where the crossover lands; the bench measures it.
//! - (b) LUT / T-MAC style, killed by the LDS wall before building. A group of 8 ternary
//!   weights needs a 256-entry partial-sum table per row per group = 16 KiB per wave for one
//!   k-group of 8, 64 KiB double-buffered: over the 32 KiB workgroup cap the Windows driver
//!   enforces. The only LDS-feasible group is 4: one 16-entry subset table per row-group per
//!   k-group of 4, result `t[pos_code] - t[neg_code]`. Per v7-geometry lane per 16-deep
//!   k-tile that is 32 outputs x 4 groups x 2 lookups = 256 dynamic LDS reads (dynamic index
//!   must go through LDS, not VGPRs) plus ~64 table reads, 64 writes and 240 build adds
//!   (redundant 4x across the col-lanes that share rows, or divergent) against dense's 96
//!   LDS ops. ~100 KiB per wave-k-tile = 2x dense LDS traffic, and the ALU saving evaporates:
//!   128 results x 2 ops + 240 build adds = ~500 against dense's 512 FMAs. Two times the LDS
//!   for zero ALU savings on a VALU-bound kernel: dead, and the group-8 form is unbuildable.
//! - (c) two-bit-plane sign-fold, killed by arithmetic. W = pos_plane - neg_plane doubles the
//!   per-k work to 2 FMAs + 2 plane loads where dense does 1 + 1; planes are the same size as
//!   W so nothing is saved on loads. Its only value is as the representation a skip mechanism
//!   consumes, and the CSR code `(local_k << 1) | sign` already is that folded form: the sign
//!   select costs ~2 ops per entry and is inside CSR's measured numbers. Nothing to build.
//! - (d) dense f32 control on ternary-valued data: the shipped v7 and v1 tiles on the same
//!   {-1, 0, +1} distribution, the bar every variant must beat.
//! - popcount/XNOR paths are dead on arrival with fp32 activations: they replace the FMA with
//!   `countOneBits` at quarter rate (~4 slots, `isa.rs`) plus unpack and shift work, and there
//!   is no dot instruction to fold the reduction into. Not built.
//!
//! # What is measured
//!
//! `ternary_gemm_variants_match_cpu` holds every variant to an f64 CPU reference at the repo's
//! 3e-5 relative bar on ragged small shapes, including a 95%-zero weight. `ternary_gemm_speed_race`
//! times all variants at the five GEMM shapes of the reference model (`cmd/bench.rs::MODEL_SHAPES`,
//! m = 4096) at zero shares {0.2, 0.4, 0.6}, kernels interleaved in alternating rounds of ten
//! dispatches, best batch wins, the whole grid swept twice, the way `bench.rs` pairs kernels on
//! a card that swings 30-50% with the desktop. Log: `bench/pctgemm.log`.
//!
//! The measured race (best of two sweeps, ms, GFLOPS on the nominal 2*m*k*n, delta vs the v7
//! control; `D` marks the shape where the shipped `GemmVariant::select` picks v1, not v7):
//!
//! ```text
//! shape            zeros   v7 dense      v1 dense     csr 4x4      csr 8x4     csr 4x4p
//! 4096x192x576      20%   0.376 2411   0.716 -48%   0.990 -62%   0.922 -59%   1.009 -63%
//!  (QKV)            40%   0.375 2418   0.712 -47%   0.864 -57%   0.803 -53%   0.875 -57%
//!                   60%   0.376 2411   0.715 -48%   0.716 -48%   0.663 -43%   0.718 -48%
//! 4096x192x192      20%   0.174 1736   0.289 -40%   0.430 -60%   0.434 -60%   0.434 -60%
//!  (out)            40%   0.178 1700   0.292 -39%   0.382 -54%   0.378 -53%   0.381 -53%
//!                   61%   0.180 1675   0.294 -39%   0.316 -43%   0.308 -42%   0.316 -43%
//! 4096x192x1024     20%   0.671 2399   1.308 -49%   1.834 -63%   1.747 -62%   1.866 -64%
//!  (gate+up)        40%   0.636 2532   1.293 -51%   1.637 -61%   1.439 -56%   1.515 -58%
//!                   60%   0.686 2347   1.412 -51%   1.411 -51%   1.179 -42%   1.375 -50%
//! 4096x512x192 D    20%   0.715 1127   0.456 +57%   1.000 -29%   1.067 -33%   1.069 -33%
//!  (down)           40%   0.730 1104   0.459 +59%   0.929 -21%   0.967 -25%   0.883 -17%
//!                   60%   0.735 1096   0.452 +63%   0.702  +5%   0.813 -10%   0.706  +4%
//! 4096x192x2048     20%   1.290 2497   2.581 -50%   3.534 -64%   3.212 -60%   3.638 -65%
//!  (lm head)        40%   1.282 2513   2.540 -50%   3.086 -59%   2.923 -56%   3.052 -58%
//!                   60%   1.278 2520   2.630 -51%   2.376 -46%   2.374 -46%   2.355 -46%
//! ```
//!
//! # Verdict
//!
//! Dense wins. The v7 control's speed is flat across the zero shares (2411-2520 GF/s on QKV):
//! the dense FMA count does not care what the weights are, and the ternary branch should keep
//! shipping the dense fp32 GEMM reading `s*T` values. Skip-zero CSR improves roughly linearly,
//! ~9-10% of its time back per +10 points of zero share, but from a hole so deep that at the
//! widest measurement (60% zeros) it is still 42-48% behind v7 on every shape except the one
//! where v7 is the wrong dense tile: `down` (k=512, n=192), where csr 4x4 edges v7 by 5% while
//! the shipped `GemmVariant::select` pick v1 beats both by ~63%. Against the shipped auto-pick,
//! CSR loses at every measured cell, best case -35%. Extrapolated breakeven against v7 sits
//! beyond ~100% zeros on the wide shapes and at ~57% on `down`-vs-v7: outside or at the very
//! start of the training drift (57% zeros at init, 20% late), and the drift moves every step
//! toward dense. The honest sentence: **skip-zero CSR wins at zero share >= ~60% only on the
//! narrow-output long-reduction shape class (k >= 512, n <= 192) and only against v7, loses to
//! the shipped v1 pick there by 36%, and loses everywhere else at every measured zero share.**
//!
//! The arithmetic issue-model predicted crossover near p = 0.5 (zero share ~0.5); the machine
//! says it is far higher, and the pipelined-code variant (`csr 4x4p`, next code loaded before
//! the current A fragment) lands within noise of the plain walk, so latency hiding is not the
//! missing factor. What the model missed is structural: the dense inner loop is a 16-deep
//! fully-unrolled straight-line block with static LDS indices, while the CSR walk is a dynamic
//! loop whose per-entry decode, branch and index arithmetic issue at wave rate for every lane
//! including the ones whose column list already ended, and the wave runs to the longest list
//! among its columns. On a wave64 SIMT machine with no dot instructions, a data-dependent inner
//! loop cannot amortize itself the way a static k-loop does; the ~1.9x-per-product issue
//! overhead of the walk swamps the (1-p) FMA saving until p is very small.

/// WGSL of one skip-zero CSR kernel. `rows_per_thread` is the R of the doc comment: the thread
/// owns R consecutive rows x 4 columns of the 64x64 workgroup tile and walks the CSR list of
/// each of its columns over every 16-deep k-tile.
///
/// Layouts. The ternary weight is precompressed on the host into fixed 17-u32 slots per
/// (k-tile, column): slot `[count, code...]`, code = `(local_k << 1) | sign`, sign 1 = +1.
/// The A tile is staged k-major (`a_tile[k][row_group_of_4]`, +1 vec4 of skew per k-row) so
/// one entry's R-row fragment is R/4 whole-vec4 LDS reads; the 4 lanes that share a row-group
/// broadcast the same read and the 4..8 row-groups of a wave land in distinct banks. Codes are
/// staged cooperatively into `code_tile[col][0..17]` before the compute barrier. Pipelining is
/// the generated tiles': prefetch tile t+1 into registers, compute tile t from LDS, barrier,
/// commit, barrier.
fn csr_wgsl(rows_per_thread: usize, pipelined: bool) -> String {
    use std::fmt::Write as _;
    let r = rows_per_thread;
    let frags = r / 4; // vec4 accs per column
    let threads = 1024 / r; // 64x64 tile / (R x 4 per thread)
    let cols_per_wave = 4 * r; // each wave covers all 64 rows x this many columns
    let waves = 16 / r;
    let slots = frags; // A vec4 slots staged per thread (256 slots / threads)

    let mut acc_decls = String::new();
    let mut walk = String::new();
    let mut epilogue = String::new();
    let mut stage_regs = String::new();
    let mut stage_load = String::new();
    let mut stage_store = String::new();
    let mut code_regs = String::new();
    let mut code_load = String::new();
    let mut code_store = String::new();

    for q in 0..frags {
        for ci in 0..4 {
            let _ = writeln!(acc_decls, "    var acc_{q}_{ci}: vec4<f32> = vec4<f32>(0.0);");
        }
    }
    // Per column block: count from LDS, then one entry at a time: decode, one LDS.128 A
    // fragment per R/4 rows, R FMAs. The pipelined form loads entry i+1's code before entry
    // i's A fragment, so the two LDS latencies overlap instead of chaining; the index of the
    // prefetch is clamped because select() evaluates both sides and slot 1 + cnt is past the
    // 17-word slot.
    for ci in 0..4 {
        let _ = writeln!(
            walk,
            "        let colL_{ci} = wave * {cols_per_wave}u + lcc * 4u + {ci}u;"
        );
        let _ = writeln!(
            walk,
            "        let cnt_{ci} = min(code_tile[colL_{ci}][0u], 16u);"
        );
        if pipelined {
            let _ = writeln!(walk, "        if (cnt_{ci} > 0u) {{");
            let _ = writeln!(walk, "            var cn = code_tile[colL_{ci}][1u];");
            let _ = writeln!(walk, "            for (var i = 0u; i < cnt_{ci}; i = i + 1u) {{");
            let _ = writeln!(walk, "                let code = cn;");
            let _ = writeln!(
                walk,
                "                cn = code_tile[colL_{ci}][1u + min(i + 1u, cnt_{ci} - 1u)];"
            );
            let _ = writeln!(walk, "                let idx = code >> 1u;");
            let _ = writeln!(
                walk,
                "                let sgn = select(-1.0, 1.0, (code & 1u) == 1u);"
            );
            for q in 0..frags {
                let _ = writeln!(
                    walk,
                    "                acc_{q}_{ci} = fma(a_tile[idx][arow + {q}u], vec4<f32>(sgn), acc_{q}_{ci});"
                );
            }
            let _ = writeln!(walk, "            }}");
            let _ = writeln!(walk, "        }}");
        } else {
            let _ = writeln!(walk, "        for (var i = 0u; i < cnt_{ci}; i = i + 1u) {{");
            let _ = writeln!(walk, "            let code = code_tile[colL_{ci}][1u + i];");
            let _ = writeln!(walk, "            let idx = code >> 1u;");
            let _ = writeln!(
                walk,
                "            let sgn = select(-1.0, 1.0, (code & 1u) == 1u);"
            );
            for q in 0..frags {
                let _ = writeln!(
                    walk,
                    "            acc_{q}_{ci} = fma(a_tile[idx][arow + {q}u], vec4<f32>(sgn), acc_{q}_{ci});"
                );
            }
            let _ = writeln!(walk, "        }}");
        }
    }
    // Epilogue: R rows x 4 columns per thread. The thread's 4 columns are one vec4 of C, and
    // acc_{q}_{ci} holds 4 rows of one column, so each row stores one vec4 built from the
    // four column accumulators' same component.
    let _ = writeln!(epilogue, "    let n4 = u.N / 4u;");
    let _ = writeln!(epilogue, "    let col4 = gid.x * 16u + wave * {r}u + lcc;");
    let _ = writeln!(epilogue, "    if (col4 < n4) {{");
    for q in 0..frags {
        for i in 0..4 {
            let comp = ["x", "y", "z", "w"][i];
            let row = q * 4 + i;
            let _ = writeln!(epilogue, "        let orow_{q}_{i} = gid.y * 64u + lr * {r}u + {row}u;");
            let _ = writeln!(epilogue, "        if (orow_{q}_{i} < u.M) {{");
            let _ = writeln!(
                epilogue,
                "            c_out[orow_{q}_{i} * n4 + col4] = vec4<f32>(acc_{q}_0.{comp}, acc_{q}_1.{comp}, acc_{q}_2.{comp}, acc_{q}_3.{comp});"
            );
            let _ = writeln!(epilogue, "        }}");
        }
    }
    let _ = writeln!(epilogue, "    }}");

    // A staging: the 64x16 k-tile is 256 vec4 slots; thread j-th slot is vid = lid + j*threads.
    for j in 0..slots {
        let vid = j * threads;
        let _ = writeln!(stage_regs, "    let sr_{j} = ({vid}u + lid) / 16u;");
        let _ = writeln!(stage_regs, "    let sk_{j} = ({vid}u + lid) % 16u;");
        for i in 0..4 {
            let _ = writeln!(stage_regs, "    var na_{j}_{i}: f32 = 0.0;");
        }
        let _ = writeln!(stage_load, "        let gk_{j} = {{tile}} * 16u + sk_{j};");
        let _ = writeln!(stage_load, "        let gr_{j} = gid.y * 64u + sr_{j} * 4u;");
        for i in 0..4 {
            let _ = writeln!(
                stage_load,
                "        na_{j}_{i} = select(0.0, a_in[(gr_{j} + {i}u) * u.K + gk_{j}], gr_{j} + {i}u < u.M);"
            );
        }
        let _ = writeln!(
            stage_store,
            "        a_tile[sk_{j}][sr_{j}] = vec4<f32>(na_{j}_0, na_{j}_1, na_{j}_2, na_{j}_3);"
        );
    }
    // Code staging: 64 columns x (1 count + 16 codes); R codes per thread, count by lane 0.
    let _ = writeln!(code_regs, "    let cp = lid % 64u;");
    let _ = writeln!(code_regs, "    let cq = lid / 64u;");
    let _ = writeln!(code_regs, "    var ncnt: u32 = 0u;");
    for j in 0..r {
        let _ = writeln!(code_regs, "    var nc_{j}: u32 = 0u;");
    }
    let _ = writeln!(code_load, "        let gcp = gid.x * 64u + cp;");
    let _ = writeln!(code_load, "        let cb = ({{tile}} * u.N + gcp) * 17u;");
    let _ = writeln!(code_load, "        if (gcp < u.N) {{");
    let _ = writeln!(code_load, "            ncnt = min(codes_in[cb], 16u);");
    for j in 0..r {
        // This thread's slice of the column's 16 codes: ci = cq * R + j.
        let _ = writeln!(
            code_load,
            "            nc_{j} = select(0u, codes_in[cb + 1u + cq * {r}u + {j}u], cq * {r}u + {j}u < ncnt);"
        );
    }
    let _ = writeln!(code_load, "        }}");
    let _ = writeln!(code_store, "        if (cq == 0u) {{ code_tile[cp][0u] = ncnt; }}");
    for j in 0..r {
        let _ = writeln!(code_store, "        code_tile[cp][1u + cq * {r}u + {j}u] = nc_{j};");
    }

    // The prologue stages tile 0 straight into LDS; the loop prefetches tile t+1 into the same
    // registers. One snippet serves both, parameterised by the tile expression.
    let a_loads = |tile: &str| stage_load.replace("{tile}", tile);
    let c_loads = |tile: &str| code_load.replace("{tile}", tile);

    format!(
        r#"// Generated by popcount_gemm::csr_wgsl: 64x64 tile, {r} rows x 4 cols per thread,
// {threads} threads ({waves} waves), skip-zero CSR over 16-deep k-tiles. Do not edit by hand.
struct Uniforms {{
    M: u32,
    K: u32,
    N: u32,
    _pad: u32,
}};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> a_in: array<f32>;
@group(0) @binding(2) var<storage, read> codes_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> c_out: array<vec4<f32>>;

// A tile, k-major: [k][row group of 4], +1 vec4 of skew per k-row. One entry's fragment is
// whole-vec4 reads; the lanes sharing a row-group broadcast them.
var<workgroup> a_tile: array<array<vec4<f32>, 17>, 16>;
// One k-tile of codes per column: [count, (local_k << 1) | sign ...].
var<workgroup> code_tile: array<array<u32, 17>, 64>;

@compute @workgroup_size({threads}, 1, 1)
fn main(
    @builtin(workgroup_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32
) {{
    let wave = lid / 64u;
    let lane = lid % 64u;
    let lr = lane / {r}u;
    let lcc = lane % {r}u;
    let arow = lr * {frags}u;
    let num_tiles = u.K / 16u;

{acc_decls}
{stage_regs}
{code_regs}
    // ---- k-tile 0: load into registers, commit straight into LDS ----
{a0}
{c0}
{store}
    workgroupBarrier();

    for (var t = 0u; t < num_tiles; t = t + 1u) {{
        // ---- prefetch tile t + 1 into registers ----
        let nt = t + 1u;
        if (nt < num_tiles) {{
{an}
{cn}
        }}

        // ---- compute tile t: walk each column's nonzero list ----
{walk}
        workgroupBarrier();

        // ---- commit the prefetched tile ----
{store}
        workgroupBarrier();
    }}

{epilogue}
}}
"#,
        acc_decls = acc_decls,
        stage_regs = stage_regs,
        code_regs = code_regs,
        a0 = a_loads("0u"),
        c0 = c_loads("0u"),
        an = a_loads("nt"),
        cn = c_loads("nt"),
        walk = walk,
        store = format!("{stage_store}\n{code_store}"),
        epilogue = epilogue,
    )
}

#[cfg(test)]
mod pct_tests {
    use super::csr_wgsl;
    use crate::kernels::gemm::{gemm_tile_wgsl, GemmDir, GEMM_FORWARD_WGSL, TILE_SMALL};
    use crate::nn::GemmUniforms;
    use crate::vulkan::{GpuBuffer, VulkanEngine};
    use anyhow::Result;
    use std::time::Instant;
    use wgpu::util::DeviceExt;
    use wgpu::*;

    /// The five GEMM shapes of the reference model, m = 4096 (`cmd/bench.rs::MODEL_SHAPES`).
    const MODEL_SHAPES: [(usize, usize, usize); 5] = [
        (4096, 192, 576),
        (4096, 192, 192),
        (4096, 192, 1024),
        (4096, 512, 192),
        (4096, 192, 2048),
    ];
    const MODEL_SHAPE_NAMES: [&str; 5] = ["QKV", "out", "gate+up", "down", "lm head"];

    /// Zero shares the race is run at: training starts near 57% zeros and drifts to ~20%.
    const ZERO_PERMILLE: [u32; 3] = [200, 400, 600];

    /// One raced variant: a pipeline plus how its bind group maps the operands.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Variant {
        V1,
        V7,
        CsrR4,
        CsrR8,
        CsrP,
    }

    impl Variant {
        fn label(self) -> &'static str {
            match self {
                Self::V1 => "v1 dense ",
                Self::V7 => "v7 dense ",
                Self::CsrR4 => "csr 4x4  ",
                Self::CsrR8 => "csr 8x4  ",
                Self::CsrP => "csr 4x4p ",
            }
        }
        fn wgsl(self) -> String {
            match self {
                Self::V1 => GEMM_FORWARD_WGSL.to_string(),
                Self::V7 => gemm_tile_wgsl(TILE_SMALL, GemmDir::Forward),
                Self::CsrR4 => csr_wgsl(4, false),
                Self::CsrR8 => csr_wgsl(8, false),
                Self::CsrP => csr_wgsl(4, true),
            }
        }
        /// Workgroups of one forward dispatch: (column blocks, row blocks).
        fn grid(self, m: usize, n: usize) -> (u32, u32, u32) {
            match self {
                Self::V1 | Self::V7 | Self::CsrR4 | Self::CsrR8 | Self::CsrP => {
                    (((n + 63) / 64) as u32, ((m + 63) / 64) as u32, 1)
                }
            }
        }
        /// The dense controls read A, W, C; the CSR kernels read A, codes, C (vec4 rows).
        fn uses_codes(self) -> bool {
            matches!(self, Self::CsrR4 | Self::CsrR8 | Self::CsrP)
        }
    }

    const VARIANTS: [Variant; 5] = [
        Variant::V7,
        Variant::V1,
        Variant::CsrR4,
        Variant::CsrR8,
        Variant::CsrP,
    ];

    /// Small LCG so every run of the race sees the same operands.
    struct Lcg(u32);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            self.0
        }
        fn f32(&mut self) -> f32 {
            (self.next() >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0
        }
    }

    /// A ternary weight of shape k x n at ~`zero_permille` zeros: values exactly -1, 0, +1
    /// (scales folded out of the race), plus its CSR compression over 16-deep k-tiles.
    /// Returns the dense f32 view, the code slots and the zero share actually drawn.
    fn ternary_weight(k: usize, n: usize, zero_permille: u32, seed: u32) -> (Vec<f32>, Vec<u32>, f64) {
        let mut rng = Lcg(seed);
        let mut w = vec![0.0f32; k * n];
        let mut zeros = 0usize;
        for value in w.iter_mut() {
            if rng.next() % 1000 < zero_permille {
                *value = 0.0;
                zeros += 1;
            } else if rng.next() % 2 == 0 {
                *value = 1.0;
            } else {
                *value = -1.0;
            }
        }
        let tiles = k / 16;
        let mut codes = vec![0u32; tiles * n * 17];
        for t in 0..tiles {
            for j in 0..n {
                let base = (t * n + j) * 17;
                let mut count = 0u32;
                for i in 0..16 {
                    let v = w[(t * 16 + i) * n + j];
                    if v != 0.0 {
                        let sign = if v > 0.0 { 1u32 } else { 0u32 };
                        codes[base + 1 + count as usize] = (i as u32) << 1 | sign;
                        count += 1;
                    }
                }
                codes[base] = count;
            }
        }
        (w, codes, zeros as f64 / (k * n) as f64)
    }

    fn cpu_forward(m: usize, k: usize, n: usize, a: &[f32], w: &[f32]) -> Vec<f64> {
        let mut out = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for t in 0..k {
                    acc += a[i * k + t] as f64 * w[t * n + j] as f64;
                }
                out[i * n + j] = acc;
            }
        }
        out
    }

    struct Race {
        pipeline: ComputePipeline,
        bind_group: BindGroup,
        grid: (u32, u32, u32),
    }

    /// One variant bound to one shape's operands, pipelines created directly (`isa.rs` style).
    /// `a`, `w` and `c` are the engine's f32 buffers; `codes` is a raw u32 buffer.
    fn prepare(
        engine: &VulkanEngine,
        variant: Variant,
        shape: (usize, usize, usize),
        a: &GpuBuffer,
        w: &GpuBuffer,
        codes: &Buffer,
        c: &GpuBuffer,
        uniforms: &Buffer,
    ) -> Result<Race> {
        let pipeline = engine.create_compute_pipeline("pctgemm", &variant.wgsl(), "main")?;
        let second = if variant.uses_codes() {
            codes.as_entire_binding()
        } else {
            w.buffer.as_entire_binding()
        };
        let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("pctgemm bind"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: a.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: second },
                BindGroupEntry { binding: 3, resource: c.buffer.as_entire_binding() },
            ],
        });
        Ok(Race { pipeline, bind_group, grid: variant.grid(shape.0, shape.2) })
    }

    fn dispatch(engine: &VulkanEngine, race: &Race) {
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("pctgemm"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&race.pipeline);
            pass.set_bind_group(0, &race.bind_group, &[]);
            pass.dispatch_workgroups(race.grid.0, race.grid.1, race.grid.2);
        }
        engine.queue.submit(std::iter::once(encoder.finish()));
        engine.device.poll(Maintain::Wait);
    }

    /// Correctness: every variant against the f64 CPU reference at the repo's 3e-5 bar, on
    /// ragged small shapes (csr needs k % 16, the tiles need k % 4 and n % 4) and a 95%-zero
    /// weight that exercises empty CSR slots. GPU test, ignored like the other device probes.
    #[test]
    #[ignore]
    fn ternary_gemm_variants_match_cpu() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let shapes = [
            (64usize, 64usize, 48usize),
            (37, 64, 96),
            (100, 80, 36),
            (16, 16, 16),
            (48, 32, 64),
        ];
        let mut rng = Lcg(7);
        for &(m, k, n) in &shapes {
            let share = if (m, k, n) == (48, 32, 64) { 950u32 } else { 500u32 };
            let a: Vec<f32> = (0..m * k).map(|_| rng.f32()).collect();
            let (w, codes, zeros) = ternary_weight(k, n, share, 11);
            let reference = cpu_forward(m, k, n, &a, &w);

            let a_buf = engine.create_buffer_init("pct_a", &a);
            let w_buf = engine.create_buffer_init("pct_w", &w);
            let c_buf = engine.create_buffer("pct_c", m * n);
            let codes_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("pct_codes"),
                contents: bytemuck::cast_slice(&codes),
                usage: BufferUsages::STORAGE,
            });
            let uniforms = engine.device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("pct_uniforms"),
                contents: bytemuck::bytes_of(&GemmUniforms {
                    m: m as u32,
                    k: k as u32,
                    n: n as u32,
                    _pad: 0,
                }),
                usage: BufferUsages::UNIFORM,
            });

            for variant in VARIANTS {
                let race = prepare(&engine, variant, (m, k, n), &a_buf, &w_buf, &codes_buf, &c_buf, &uniforms)
                    .unwrap();
                dispatch(&engine, &race);
                let got = pollster::block_on(engine.read_buffer(&c_buf)).expect("read back");
                let scale = reference.iter().fold(0.0f64, |acc, v| acc.max(v.abs())).max(1.0);
                let worst = got
                    .iter()
                    .zip(&reference)
                    .map(|(&g, &e)| (e - g as f64).abs())
                    .fold(0.0f64, f64::max)
                    / scale;
                assert!(
                    worst < 3e-5,
                    "{:?} {m}x{k}x{n} zeros {zeros:.3}: rel err {worst:.3e}",
                    variant.label()
                );
            }
        }
    }

    /// Best-batch time per dispatch for every variant, kernels interleaved in alternating
    /// rounds so they share the clock window, the whole grid swept twice (`bench.rs` style).
    fn race_once(engine: &VulkanEngine, races: &[Race], warmup: usize, rounds: usize) -> Vec<f64> {
        const BATCH: usize = 10;
        for race in races {
            for _ in 0..warmup {
                dispatch(engine, race);
            }
        }
        let mut best = vec![f64::MAX; races.len()];
        for round in 0..rounds {
            let forward = round % 2 == 0;
            for slot in 0..races.len() {
                let idx = if forward { slot } else { races.len() - 1 - slot };
                let race = &races[idx];
                let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("pctgemm timed"),
                });
                for _ in 0..BATCH {
                    {
                        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                            label: None,
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&race.pipeline);
                        pass.set_bind_group(0, &race.bind_group, &[]);
                        pass.dispatch_workgroups(race.grid.0, race.grid.1, race.grid.2);
                    }
                }
                let start = Instant::now();
                engine.queue.submit(std::iter::once(encoder.finish()));
                engine.device.poll(Maintain::Wait);
                best[idx] = best[idx].min(start.elapsed().as_secs_f64() / BATCH as f64);
            }
        }
        best
    }

    /// The race: five reference shapes x three zero shares x four variants, two sweeps, the
    /// per-cell minimum across sweeps. GPU test, ignored, run through tools/gpu-run.sh.
    #[test]
    #[ignore]
    fn ternary_gemm_speed_race() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let mut rng = Lcg(3);

        for (shape_index, &(m, k, n)) in MODEL_SHAPES.iter().enumerate() {
            assert!(k % 16 == 0, "csr segments k in 16-deep tiles");
            for &zero_permille in &ZERO_PERMILLE {
                let a: Vec<f32> = (0..m * k).map(|_| rng.f32()).collect();
                let (w, codes, zeros) = ternary_weight(k, n, zero_permille, 1000 + shape_index as u32);

                let a_buf = engine.create_buffer_init("pct_a", &a);
                let w_buf = engine.create_buffer_init("pct_w", &w);
                let c_buf = engine.create_buffer("pct_c", m * n);
                let codes_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
                    label: Some("pct_codes"),
                    contents: bytemuck::cast_slice(&codes),
                    usage: BufferUsages::STORAGE,
                });
                let uniforms = engine.device.create_buffer_init(&util::BufferInitDescriptor {
                    label: Some("pct_uniforms"),
                    contents: bytemuck::bytes_of(&GemmUniforms {
                        m: m as u32,
                        k: k as u32,
                        n: n as u32,
                        _pad: 0,
                    }),
                    usage: BufferUsages::UNIFORM,
                });

                let races: Vec<Race> = VARIANTS
                    .iter()
                    .map(|&v| prepare(&engine, v, (m, k, n), &a_buf, &w_buf, &codes_buf, &c_buf, &uniforms).unwrap())
                    .collect();

                let first = race_once(&engine, &races, 3, 12);
                let second = race_once(&engine, &races, 1, 12);
                let best: Vec<f64> = first
                    .iter()
                    .zip(&second)
                    .map(|(x, y)| x.min(*y))
                    .collect();

                println!();
                println!(
                    "  {}x{}x{} ({})  zeros {:.1}%",
                    m,
                    k,
                    n,
                    MODEL_SHAPE_NAMES[shape_index],
                    zeros * 100.0
                );
                let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
                let base = best[0];
                for (idx, secs) in best.iter().enumerate() {
                    let delta = if idx == 0 {
                        String::from("  control")
                    } else {
                        format!("{:+7.1}% vs v7", (base / secs - 1.0) * 100.0)
                    };
                    println!(
                        "    {} {:>8.3} ms {:>7.0} GF/s{}",
                        VARIANTS[idx].label(),
                        secs * 1000.0,
                        flops / secs / 1e9,
                        delta
                    );
                }

                drop(races);
                drop(uniforms);
                drop(codes_buf);
                drop(c_buf);
                drop(w_buf);
                drop(a_buf);
            }
        }
    }
}
