use crate::cli::BenchArgs;
use crate::kernels::{GemmVariant, KernelRegistry};
use crate::nn::GemmUniforms;
use crate::telemetry::TelemetryLogger;
use crate::vulkan::{GpuBuffer, VulkanEngine};
use anyhow::Result;
use colored::*;
use std::time::Instant;
use wgpu::util::DeviceExt;
use wgpu::*;

/// The five GEMMs one training step of the reference model (d=192, 6 layers, 6 heads,
/// intermediate=512, seq_len=256, batch=16, vocab=2048) issues per layer, plus the LM head.
/// Every one of them appears in three places of the step: `C = A·B` forward, `dA = dC·Bᵀ`
/// and `dB = Aᵀ·dC` backward, all with these same m/k/n uniforms.
pub const MODEL_SHAPES: [(usize, usize, usize); 5] = [
    (4096, 192, 576),
    (4096, 192, 192),
    (4096, 192, 1024),
    (4096, 512, 192),
    (4096, 192, 2048),
];

/// Human labels for `MODEL_SHAPES`, in the same order.
const MODEL_SHAPE_NAMES: [&str; 5] = ["QKV", "out", "gate+up", "down", "lm head"];

/// The same five products of the 30.94M-parameter model (`d = 512`, 8 layers, `inter = 1664`,
/// `seq 256 x batch 16` = 4096 rows), which is the training configuration the kernel work is
/// measured against. `dB`'s output is the weight: 512x1536, 512x512, 512x3328, 1664x512, 512x2048.
pub const MODEL_SHAPES_30M: [(usize, usize, usize); 5] = [
    (4096, 512, 1536),
    (4096, 512, 512),
    (4096, 512, 3328),
    (4096, 1664, 512),
    (4096, 512, 2048),
];

fn parse_gemm_shape(spec: &str) -> Result<(usize, usize, usize)> {
    let parts: Vec<&str> = spec.split(['x', 'X', '*']).collect();
    if parts.len() != 3 {
        return Err(anyhow::anyhow!(
            "bad shape '{}': expected MxKxN, e.g. 4096x256x1536",
            spec
        ));
    }
    let mut dims = [0usize; 3];
    for (slot, text) in dims.iter_mut().zip(parts) {
        *slot = text
            .trim()
            .parse::<usize>()
            .map_err(|_| anyhow::anyhow!("bad shape '{}': '{}' is not a positive integer", spec, text))?;
        if *slot == 0 {
            return Err(anyhow::anyhow!("bad shape '{}': dimensions must be greater than zero", spec));
        }
    }
    Ok((dims[0], dims[1], dims[2]))
}

/// `--shape model` / `--shape model-shapes` expands to the reference-model workload,
/// `--shape 30m` / `--shape model-30m` to the 30.94M-parameter one, anything else is parsed as one
/// MxKxN triple.
fn expand_shape_spec(spec: &str, out: &mut Vec<(usize, usize, usize)>) -> Result<()> {
    let lowered = spec.trim().to_ascii_lowercase();
    if lowered == "model" || lowered == "model-shapes" {
        out.extend_from_slice(&MODEL_SHAPES);
        return Ok(());
    }
    if lowered == "30m" || lowered == "model-30m" {
        out.extend_from_slice(&MODEL_SHAPES_30M);
        return Ok(());
    }
    out.push(parse_gemm_shape(spec)?);
    Ok(())
}

/// Which of the three GEMMs a shape runs as. The uniform triple is the same for all three;
/// only the operand roles and the output extent change.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    /// `C[m x n] = A[m x k] · B[k x n]`, output m x n.
    Forward,
    /// `dA[m x k] = dC[m x n] · B[k x n]ᵀ`, output m x k.
    BackwardA,
    /// `dB[k x n] = A[m x k]ᵀ · dC[m x n]`, output k x n.
    BackwardB,
}

impl Direction {
    fn title(self) -> &'static str {
        match self {
            Self::Forward => "forward  C = A·B",
            Self::BackwardA => "backward dA = dC·Bᵀ",
            Self::BackwardB => "backward dB = Aᵀ·dC",
        }
    }

    /// Rows and columns of the buffer this direction writes.
    fn output(self, (m, k, n): (usize, usize, usize)) -> (usize, usize) {
        match self {
            Self::Forward => (m, n),
            Self::BackwardA => (m, k),
            Self::BackwardB => (k, n),
        }
    }
}

/// Which kernels a bench run times: one variant, or a paired comparison of several.
struct VariantSet {
    list: Vec<GemmVariant>,
}

impl VariantSet {
    /// `both` keeps the reference pair (v1 against v3); `all` adds the three generated tiles;
    /// otherwise a `+`/`,` separated list of kernel names, e.g. `v5+v6`, prints one row per
    /// kernel over the same shapes.
    ///
    /// `auto` times the same pair and leaves the decision to `is_auto_pick`, which tags the
    /// row the training run would actually dispatch for each shape: the answer to "what does
    /// auto cost" is one row per kernel, not one number.
    fn parse(text: &str) -> Option<Self> {
        let lowered = text.trim().to_ascii_lowercase();
        if lowered == "both" || lowered == "compare" || lowered == "v1v3" || lowered == "auto" {
            return Some(Self { list: vec![GemmVariant::V1, GemmVariant::V3] });
        }
        if lowered == "all" {
            return Some(Self {
                list: vec![
                    GemmVariant::V1,
                    GemmVariant::V3,
                    GemmVariant::V5,
                    GemmVariant::V6,
                    GemmVariant::V7,
                ],
            });
        }
        let mut list = Vec::new();
        for part in lowered.split(['+', ',']) {
            if part.trim().is_empty() {
                continue;
            }
            list.push(GemmVariant::parse(part)?);
        }
        if list.is_empty() {
            None
        } else {
            Some(Self { list })
        }
    }

    fn variants(&self) -> &[GemmVariant] {
        &self.list
    }

    fn label(&self) -> String {
        self.list
            .iter()
            .map(|v| v.label())
            .collect::<Vec<_>>()
            .join(" vs ")
    }
}

/// The three operands of every direction, allocated once per shape and rebound per direction:
/// `a` is A[m x k] and dA[m x k], `b` is B[k x n] and dB[k x n], `c` is C[m x n] and dC[m x n].
struct Operands {
    a: GpuBuffer,
    b: GpuBuffer,
    c: GpuBuffer,
    uniforms: Buffer,
}

/// One kernel bound to one shape, ready to dispatch repeatedly.
struct BenchJob<'a> {
    pipeline: &'a ComputePipeline,
    bind_group: BindGroup,
    grid: (u32, u32, u32),
}

fn prepare_operands(engine: &VulkanEngine, (m, k, n): (usize, usize, usize)) -> Operands {
    let a_data = vec![1.0f32; m * k];
    let b_data = vec![1.0f32; k * n];
    let a = engine.create_buffer_init("bench_a", &a_data);
    let b = engine.create_buffer_init("bench_b", &b_data);
    let c = engine.create_buffer("bench_c", m * n);

    let uniforms = GemmUniforms {
        m: m as u32,
        k: k as u32,
        n: n as u32,
        _pad: 0,
    };
    let uniforms = engine.device.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("Bench GEMM Uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: BufferUsages::UNIFORM,
    });

    Operands { a, b, c, uniforms }
}

fn prepare_job<'a>(
    engine: &VulkanEngine,
    kernels: &'a KernelRegistry,
    ops: &Operands,
    variant: GemmVariant,
    direction: Direction,
    shape: (usize, usize, usize),
) -> BenchJob<'a> {
    let (m, _k, n) = shape;
    // Every direction has the same bind group layout, only the operand order differs.
    let (pipeline, input, weight, output) = match direction {
        Direction::Forward => (
            kernels.gemm_forward_pipeline_for(variant),
            &ops.a,
            &ops.b,
            &ops.c,
        ),
        Direction::BackwardA => (
            kernels.gemm_backward_a_pipeline_for(variant),
            &ops.c,
            &ops.b,
            &ops.a,
        ),
        Direction::BackwardB => (
            kernels.gemm_backward_b_pipeline_for(variant),
            &ops.a,
            &ops.c,
            &ops.b,
        ),
    };

    let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
        label: Some("Bench GEMM BindGroup"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry { binding: 0, resource: ops.uniforms.as_entire_binding() },
            BindGroupEntry { binding: 1, resource: input.buffer.as_entire_binding() },
            BindGroupEntry { binding: 2, resource: weight.buffer.as_entire_binding() },
            BindGroupEntry { binding: 3, resource: output.buffer.as_entire_binding() },
        ],
    });

    let (rows, cols) = direction.output(shape);
    let grid = match direction {
        Direction::Forward => KernelRegistry::gemm_forward_grid(variant, m, n),
        _ => KernelRegistry::gemm_backward_grid(variant, rows, cols),
    };

    BenchJob { pipeline, bind_group, grid }
}

/// Times every prepared kernel and returns the fastest per-dispatch time of each, in input
/// order.
///
/// Rounds alternate the kernel order (A B … then B A …) and each kernel gets its batch back
/// to back, so all kernels of one round see the same clock and power state and no kernel is
/// systematically measured first. An RX 580 shared with the desktop swings 30-50% between
/// seconds, which is far more than any tiling change is worth, so an unpaired A/B means nothing.
fn bench_prepared(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    jobs: &[BenchJob],
    warmup_iters: usize,
    bench_iters: usize,
) -> Vec<f64> {
    // Time in batches: sync overhead per dispatch would otherwise dominate short shapes.
    const BATCH: usize = 10;
    let rounds = bench_iters.div_ceil(BATCH).max(1);

    for _ in 0..warmup_iters {
        for job in jobs {
            let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Bench Warmup Encoder"),
            });
            kernels.dispatch_prebaked(&mut encoder, "Bench GEMM", job.pipeline, &job.bind_group, job.grid);
            engine.queue.submit(std::iter::once(encoder.finish()));
            engine.device.poll(Maintain::Wait);
        }
    }

    let mut best = vec![f64::MAX; jobs.len()];
    for round in 0..rounds {
        let forward = round % 2 == 0;
        for slot in 0..jobs.len() {
            let idx = if forward { slot } else { jobs.len() - 1 - slot };
            let job = &jobs[idx];
            let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Bench Timed Encoder"),
            });
            for _ in 0..BATCH {
                kernels.dispatch_prebaked(&mut encoder, "Bench GEMM", job.pipeline, &job.bind_group, job.grid);
            }
            let start = Instant::now();
            engine.queue.submit(std::iter::once(encoder.finish()));
            engine.device.poll(Maintain::Wait);
            let secs = start.elapsed().as_secs_f64() / BATCH as f64;
            best[idx] = best[idx].min(secs);
        }
    }
    best
}

/// `(flops, min_bytes)` of one GEMM: 2*M*K*N FLOPs and one read of each operand+result.
fn shape_work((m, k, n): (usize, usize, usize)) -> (f64, f64) {
    (
        2.0 * (m as f64) * (k as f64) * (n as f64),
        ((m * k) + (k * n) + (m * n)) as f64 * 4.0,
    )
}

/// One bind group for the offset probe: A, B and C each read from `offset` inside their own arena,
/// so the kernel sees the same three operands at a different address.
fn bind_offset_group<'a>(
    device: &Device,
    layout: &BindGroupLayout,
    uniforms: &'a Buffer,
    arenas: (&'a Buffer, &'a Buffer, &'a Buffer),
    sizes: (u64, u64, u64),
    offset: u64,
) -> BindGroup {
    let slice = |arena: &'a Buffer, size: u64| {
        BindingResource::Buffer(BufferBinding {
            buffer: arena,
            offset,
            size: wgpu::BufferSize::new(size),
        })
    };
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("Offset Probe BindGroup"),
        layout,
        entries: &[
            BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() },
            BindGroupEntry { binding: 1, resource: slice(arenas.0, sizes.0) },
            BindGroupEntry { binding: 2, resource: slice(arenas.1, sizes.1) },
            BindGroupEntry { binding: 3, resource: slice(arenas.2, sizes.2) },
        ],
    })
}

/// The peak the percentage columns divide by: RX 580 FP32 at 1340 MHz.
const PEAK_FLOPS: f64 = crate::vulkan::POLARIS_PEAK_FP32_TFLOPS as f64 * 1e12;

/// Does where a buffer sits in VRAM change how fast a kernel reads it?
///
/// One allocation holds A, B and C, and the same forward GEMM is timed with the three operands
/// starting at different byte offsets inside it. Same bytes, same kernel, same grid, same clock
/// window — the only variable is the address. If the spread across offsets is inside the run-to-run
/// noise, then "put the data in a good spot in VRAM" is not a lever on this card: GDDR5 is
/// interleaved across its channels by an address hash, so every offset is a different colouring of
/// the same uniform memory, and the differences that do exist are the channel hash, not locality.
///
/// What this probe deliberately does not test is the thing that *does* matter: which heap the
/// buffer lives in (device-local versus host-visible over PCIe), the access pattern (coalesced
/// rows versus one lane walking a strided row), and how many consecutive passes touch the same
/// bytes while they are still in L2.
fn run_offset_probe(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    shape: (usize, usize, usize),
    variant: GemmVariant,
    warmup_iters: usize,
    bench_iters: usize,
) -> Result<()> {
    let (m, k, n) = shape;
    let bytes = |floats: usize| (floats * std::mem::size_of::<f32>()) as u64;
    let (a_bytes, b_bytes, c_bytes) = (bytes(m * k), bytes(k * n), bytes(m * n));

    // 256 B is wgpu's guaranteed alignment for a storage-buffer offset; the adapter may allow
    // less, never more.
    let align = engine.adapter.limits().min_storage_buffer_offset_alignment.max(16) as u64;
    let requested: [u64; 7] = [0, 256, 2 << 10, 64 << 10, 1 << 20, 4 << 20, 16 << 20];
    let mut offsets: Vec<u64> = Vec::with_capacity(requested.len());
    for raw in requested {
        let rounded = raw.div_ceil(align) * align;
        if !offsets.contains(&rounded) {
            offsets.push(rounded);
        }
    }
    let max_offset = *offsets.iter().max().unwrap_or(&0);
    // One arena per operand: the output is read_write while the inputs are read, and wgpu refuses
    // two different uses of the same buffer inside one dispatch.
    let arena_bytes = max_offset + a_bytes.max(b_bytes).max(c_bytes);
    let total = arena_bytes * 3;

    let make_arena = |label: &str| {
        engine.device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: arena_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let (arena_a, arena_b, arena_c) = (
        make_arena("Offset Probe Arena A"),
        make_arena("Offset Probe Arena B"),
        make_arena("Offset Probe Arena C"),
    );

    // Values in a sane range: a buffer of NaN or denormals would time the same instructions but
    // is not what a real operand looks like.
    let floats = (arena_bytes / 4) as usize;
    let mut state = 0x1234_5678u32;
    let mut host = vec![0.0f32; floats];
    for value in host.iter_mut() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *value = ((state >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0;
    }
    for arena in [&arena_a, &arena_b, &arena_c] {
        engine.queue.write_buffer(arena, 0, bytemuck::cast_slice(&host));
    }
    drop(host);

    let uniforms = engine.device.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("Offset Probe Uniforms"),
        contents: bytemuck::bytes_of(&GemmUniforms { m: m as u32, k: k as u32, n: n as u32, _pad: 0 }),
        usage: BufferUsages::UNIFORM,
    });
    let pipeline = kernels.gemm_forward_pipeline_for(variant);
    let layout = pipeline.get_bind_group_layout(0);
    let grid = KernelRegistry::gemm_forward_grid(variant, m, n);

    // All three operands move to the same offset together: the question is whether that address
    // changes how the kernel reads and writes, not how the three operands interleave.
    let bind_at = |offset: u64| -> BindGroup {
        bind_offset_group(
            &engine.device,
            &layout,
            &uniforms,
            (&arena_a, &arena_b, &arena_c),
            (a_bytes, b_bytes, c_bytes),
            offset,
        )
    };

    println!(
        "{} Offset probe: {} × {} × {} forward on {}, {:.1} MB of arenas, same data at every offset",
        "⚡".yellow(),
        m,
        k,
        n,
        variant.label(),
        total as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  {:<12} {:>10} {:>11} {:>9} {:>9}",
        "offset", "Time", "GFLOPS", "% Peak", "Δ vs 0"
    );
    println!("  {}", "─".repeat(56).dimmed());

    let mut times: Vec<(u64, f64)> = Vec::with_capacity(offsets.len());
    let groups: Vec<BindGroup> = offsets.iter().map(|&offset| bind_at(offset)).collect();

    // Warmup on every offset, then rounds that rotate which offset goes first. A card shared with
    // the desktop swings 30-50% between seconds, and an offset measured once, first, comes out
    // fastest for reasons that have nothing to do with its address.
    for bind_group in &groups {
        for _ in 0..warmup_iters {
            let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Offset Probe Warmup"),
            });
            kernels.dispatch_prebaked(&mut encoder, "Offset Probe", pipeline, bind_group, grid);
            engine.queue.submit(std::iter::once(encoder.finish()));
            engine.device.poll(Maintain::Wait);
        }
    }

    // Batches of ten, like the shape bench: one wait per ten dispatches, best batch wins.
    const BATCH: usize = 10;
    let rounds = bench_iters.div_ceil(BATCH).max(offsets.len());
    let mut best = vec![f64::MAX; offsets.len()];
    for round in 0..rounds {
        for slot in 0..offsets.len() {
            let index = (slot + round) % offsets.len();
            let bind_group = &groups[index];
            let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Offset Probe Timed"),
            });
            for _ in 0..BATCH {
                kernels.dispatch_prebaked(&mut encoder, "Offset Probe", pipeline, bind_group, grid);
            }
            let start = Instant::now();
            engine.queue.submit(std::iter::once(encoder.finish()));
            engine.device.poll(Maintain::Wait);
            best[index] = best[index].min(start.elapsed().as_secs_f64() / BATCH as f64);
        }
    }
    for (offset, secs) in offsets.iter().zip(best) {
        times.push((*offset, secs));
    }

    let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
    let base = times.first().map(|&(_, t)| t).unwrap_or(1.0);
    for &(offset, secs) in &times {
        println!(
            "  {:<12} {:>8.3} ms {:>8.0} {:>8.1}% {:>+8.1}%",
            format!("{:.2} MB", offset as f64 / (1024.0 * 1024.0)),
            secs * 1000.0,
            flops / secs / 1e9,
            flops / secs / PEAK_FLOPS * 100.0,
            (base / secs - 1.0) * 100.0,
        );
    }
    let slowest = times.iter().map(|&(_, t)| t).fold(0.0f64, f64::max);
    let fastest = times.iter().map(|&(_, t)| t).fold(f64::MAX, f64::min);
    println!(
        "  spread across offsets: {:.1}% (fastest {:.3} ms, slowest {:.3} ms)",
        (slowest / fastest - 1.0) * 100.0,
        fastest * 1000.0,
        slowest * 1000.0
    );
    println!(
        "  {}",
        "a spread inside the run-to-run noise means the address is not a lever; heap, access pattern \
         and L2 reuse are"
            .bright_black()
    );
    Ok(())
}

fn print_header(title: &str) {
    println!("  {}", title.cyan().bold());
    println!(
        "  {:<26} {:>11} {:>11} {:>10} {:>9} {:>9}",
        "Shape (M×K×N)", "Time", "GFLOPS", "% Peak", "Min GB/s", "Δ vs v1"
    );
    println!("  {}", "─".repeat(82).dimmed());
}

fn println_row(shape: (usize, usize, usize), label: &str, secs: f64, peak: f64, best_v1: Option<f64>) {
    let (flops, bytes) = shape_work(shape);
    let gflops = (flops / secs) / 1e9;
    let gb_sec = (bytes / secs) / 1e9;
    let delta = match best_v1 {
        Some(v1) if v1 > 0.0 => format!("{:+.1}%", (v1 / secs - 1.0) * 100.0),
        _ => "—".to_string(),
    };
    println!(
        "  {:<26} {:>8.3} ms {:>9.0} GF/s {:>8.2}% {:>9.2} {:>9}",
        label,
        secs * 1000.0,
        gflops,
        (gflops / (peak * 1000.0)) * 100.0,
        gb_sec,
        delta
    );
}

/// Whether `GemmVariant::select*` hands this kernel to the trainer for this shape, i.e. the
/// row the model will actually run unless `POLARIS_GEMM` overrides it.
fn is_auto_pick(direction: Direction, variant: GemmVariant, (_, k, n): (usize, usize, usize)) -> bool {
    let picked = match direction {
        Direction::Forward => GemmVariant::select(k, n),
        Direction::BackwardA => GemmVariant::select_backward_a(k, n),
        Direction::BackwardB => GemmVariant::select_backward_b(k, n),
    };
    picked == variant
}

fn print_model_legend(shapes: &[(usize, usize, usize)]) {
    let sets: [(&str, &[(usize, usize, usize)], [&str; 5]); 2] = [
        (
            "reference model: d=192, 6 layers, 6 heads, intermediate=512, batch×ctx=4096",
            &MODEL_SHAPES,
            MODEL_SHAPE_NAMES,
        ),
        (
            "training model: d=512, 8 layers, 8 heads, intermediate=1664, batch×ctx=4096",
            &MODEL_SHAPES_30M,
            MODEL_SHAPE_NAMES,
        ),
    ];
    for (title, set, names) in sets {
        if shapes.len() != set.len() || !shapes.iter().zip(set.iter()).all(|(a, b)| a == b) {
            continue;
        }
        println!("  {}", title.dimmed());
        for (shape, name) in set.iter().zip(names.iter()) {
            println!(
                "  {} {}×{}×{}",
                format!("{:<8}", name).dimmed(),
                shape.0,
                shape.1,
                shape.2
            );
        }
    }
}

pub async fn run_benchmark(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    args: BenchArgs,
) -> Result<()> {
    let dummy_telemetry = TelemetryLogger::new(0, 0, 0, None);
    dummy_telemetry.print_device_banner(&engine.info);

    let variant_set = VariantSet::parse(&args.variant).ok_or_else(|| {
        anyhow::anyhow!(
            "unknown GEMM variant '{}': expected v1, v3, auto, both, or a 'v1+v3' list",
            args.variant
        )
    })?;

    let mut shapes: Vec<(usize, usize, usize)> = Vec::new();
    let mut reference_workload = args.model_shapes;
    if args.model_shapes {
        shapes.extend_from_slice(&MODEL_SHAPES);
    }
    if args.shapes.is_empty() {
        if !args.model_shapes {
            let n = args.matrix_dim;
            shapes.push((n, n, n));
        }
    } else {
        for spec in &args.shapes {
            let lowered = spec.trim().to_ascii_lowercase();
            if matches!(lowered.as_str(), "model" | "model-shapes" | "30m" | "model-30m") {
                reference_workload = true;
            }
            expand_shape_spec(spec, &mut shapes)?;
        }
    }

    // A bare shape is a forward GEMM; the reference workload only makes sense as the whole
    // set, so it reports the two backward kernels of every shape as well.
    let directions: &[Direction] = if reference_workload {
        &[Direction::Forward, Direction::BackwardA, Direction::BackwardB]
    } else {
        &[Direction::Forward]
    };

    if args.offset_probe {
        let shape = shapes
            .first()
            .copied()
            .unwrap_or((args.matrix_dim, args.matrix_dim, args.matrix_dim));
        let variant = variant_set.variants()[0];
        return run_offset_probe(engine, kernels, shape, variant, args.warmup_iters, args.bench_iters);
    }

    println!(
        "{} Running Polaris GCN 4.0 Tiled GEMM Benchmark (kernel {}, {} warmup / {} timed iters)...",
        "⚡".yellow(),
        variant_set.label(),
        args.warmup_iters,
        args.bench_iters
    );

    let peak = engine.info.peak_fp32_tflops as f64;
    let variants = variant_set.variants();
    println!();

    for direction in directions.iter().copied() {
        print_header(direction.title());
        for &shape in &shapes {
            let ops = prepare_operands(engine, shape);
            let jobs: Vec<BenchJob> = variants
                .iter()
                .map(|&variant| prepare_job(engine, kernels, &ops, variant, direction, shape))
                .collect();
            let timings = bench_prepared(engine, kernels, &jobs, args.warmup_iters, args.bench_iters);
            // The first timed kernel is the reference column; every further kernel gets its
            // own indented row carrying the delta against it on the same shape.
            for (idx, (secs, variant)) in timings.iter().zip(variants.iter()).enumerate() {
                let mut label = if idx == 0 {
                    format!("{}×{}×{}", shape.0, shape.1, shape.2)
                } else {
                    format!("  ↳ {}", variant.label())
                };
                if is_auto_pick(direction, *variant, shape) {
                    label.push_str(" auto");
                }
                let reference = if idx == 0 { None } else { Some(timings[0]) };
                println_row(shape, &label, *secs, peak, reference);
            }
        }
        println!();
    }

    println!("  {}", "─".repeat(82).dimmed());
    print_model_legend(&shapes);
    println!("  % Peak is measured against {:.2} TFLOPS (RX 580 FP32).", peak);
    println!(
        "  {} --model-shapes (or --shape model) runs the five reference GEMMs forward, dA and dB; --variant both pairs kernels.",
        "hint:".dimmed()
    );
    println!();
    println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
    println!();

    Ok(())
}
