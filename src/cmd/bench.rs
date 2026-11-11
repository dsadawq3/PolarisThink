use crate::cli::BenchArgs;
use crate::kernels::{GemmVariant, KernelRegistry};
use crate::nn::GemmUniforms;
use crate::telemetry::TelemetryLogger;
use crate::vulkan::VulkanEngine;
use anyhow::Result;
use colored::*;
use std::time::Instant;
use wgpu::util::DeviceExt;
use wgpu::*;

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

/// Times one GEMM shape and returns the average wall-clock time of a single dispatch.
fn bench_gemm_shape(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    variant: GemmVariant,
    (m, k, n): (usize, usize, usize),
    warmup_iters: usize,
    bench_iters: usize,
) -> Result<f64> {
    let a_data = vec![1.0f32; m * k];
    let b_data = vec![1.0f32; k * n];
    let a = engine.create_buffer_init("bench_a", &a_data);
    let b = engine.create_buffer_init("bench_b", &b_data);
    let c = engine.create_buffer("bench_c", m * n);

    let u = GemmUniforms {
        m: m as u32,
        k: k as u32,
        n: n as u32,
        _pad: 0,
    };
    let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("Bench GEMM Uniforms"),
        contents: bytemuck::bytes_of(&u),
        usage: BufferUsages::UNIFORM,
    });
    let pipeline = kernels.gemm_forward_pipeline_for(variant);
    let bench_bg = engine.device.create_bind_group(&BindGroupDescriptor {
        label: Some("Bench GEMM BindGroup"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            BindGroupEntry { binding: 1, resource: a.buffer.as_entire_binding() },
            BindGroupEntry { binding: 2, resource: b.buffer.as_entire_binding() },
            BindGroupEntry { binding: 3, resource: c.buffer.as_entire_binding() },
        ],
    });

    let workgroups = KernelRegistry::gemm_forward_grid(variant, m, n);

    for _ in 0..warmup_iters {
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Bench Warmup Encoder"),
        });
        kernels.dispatch_prebaked(&mut encoder, "Bench GEMM", pipeline, &bench_bg, workgroups);
        engine.queue.submit(std::iter::once(encoder.finish()));
        engine.device.poll(Maintain::Wait);
    }

    let mut best = f64::MAX;
    let mut total = 0.0;

    // Time in batches: sync overhead per dispatch would otherwise dominate short shapes.
    const BATCH: usize = 10;
    let rounds = bench_iters.div_ceil(BATCH);
    for _ in 0..rounds {
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Bench Timed Encoder"),
        });
        for _ in 0..BATCH {
            kernels.dispatch_prebaked(&mut encoder, "Bench GEMM", pipeline, &bench_bg, workgroups);
        }
        let start = Instant::now();
        engine.queue.submit(std::iter::once(encoder.finish()));
        engine.device.poll(Maintain::Wait);
        let secs = start.elapsed().as_secs_f64() / BATCH as f64;
        total += secs * BATCH as f64;
        best = best.min(secs);
    }

    Ok(total / (rounds * BATCH) as f64)
}

pub async fn run_benchmark(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    args: BenchArgs,
) -> Result<()> {
    let dummy_telemetry = TelemetryLogger::new(0, 0, 0, None);
    dummy_telemetry.print_device_banner(&engine.info);

    let variant = GemmVariant::parse(&args.variant).ok_or_else(|| {
        anyhow::anyhow!(
            "unknown GEMM variant '{}': expected v1 or v3",
            args.variant
        )
    })?;

    let shapes: Vec<(usize, usize, usize)> = if args.shapes.is_empty() {
        let n = args.matrix_dim;
        vec![(n, n, n)]
    } else {
        args.shapes
            .iter()
            .map(|s| parse_gemm_shape(s))
            .collect::<Result<Vec<_>>>()?
    };

    println!(
        "{} Running Polaris GCN 4.0 Tiled GEMM Benchmark (kernel {}, {} warmup / {} timed iters)...",
        "⚡".yellow(),
        variant.label(),
        args.warmup_iters,
        args.bench_iters
    );

    let peak = engine.info.peak_fp32_tflops as f64;
    println!();
    println!(
        "  {:<22} {:>12} {:>12} {:>10} {:>14}",
        "Shape (M×K×N)", "Time", "GFLOPS", "% Peak", "Min GB/s"
    );
    println!("  {}", "─".repeat(74).dimmed());

    for shape @ (m, k, n) in shapes {
        let secs = bench_gemm_shape(
            engine,
            kernels,
            variant,
            shape,
            args.warmup_iters,
            args.bench_iters,
        )?;
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let tflops = (flops / secs) / 1e12;
        let gflops = tflops * 1000.0;
        let min_bytes = ((m * k) + (k * n) + (m * n)) as f64 * 4.0;
        let gb_sec = (min_bytes / secs) / 1e9;
        let eff = (tflops / peak) * 100.0;

        println!(
            "  {:<22} {:>9.3} ms {:>12} {:>9.2}% {:>14.2}",
            format!("{}×{}×{}", m, k, n),
            secs * 1000.0,
            if gflops >= 1000.0 {
                format!("{:.1} GF/s", gflops)
            } else {
                format!("{:.0} GF/s", gflops)
            },
            eff,
            gb_sec
        );
    }

    println!("  {}", "─".repeat(74).dimmed());
    println!("  % Peak is measured against {:.2} TFLOPS (RX 580 FP32).", peak);
    println!();
    println!("{}", "══════════════════════════════════════════════════════════════════════════════════".cyan().bold());
    println!();

    Ok(())
}
