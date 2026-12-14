//! ISA rate probes: one ignored bench per instruction whose throughput no fetched document
//! states, each timed against a control kernel with identical scaffolding.
//!
//! The first question this file answers is Gate 1 of the popcount ternary GEMM: at what rate
//! does `v_bcnt_u32_b32` (`countOneBits` in WGSL) execute on gfx803? The ISA manuals name the
//! instruction (GCN3 rev 1.1, opcode 651) and every source agrees it exists, but no document
//! fetched states its rate — and the save bracket of the ternary weight GEMM is ~10-12 ms of
//! the step at quarter rate against ~18-24 ms at full rate. The probe times `countOneBits`
//! against `fma` in the same kernel shape, so the scaffolding cancels in the difference.
//!
//! # Method
//!
//! Each kernel runs four independent accumulator chains per lane (enough ILP to hide the
//! four-cycle latency of one chain behind the others), and every chain does one inner float
//! op plus the same xorshift state update per iteration. The accumulators are written to
//! storage, so nothing folds away. Timing is batches of submits, `attention_bench` style:
//! warmup, then N batches of K dispatches, best batch wins, because a card shared with the
//! desktop swings tens of percent between seconds.
//!
//! The slots-per-iteration arithmetic reads off the card's own identity: 6.17 TFLOPS peak
//! counts two flops per instruction slot, so a full-rate slot is 2304 lanes x 1.34 GHz =
//! 3.088e12 slots/s. The MAC kernel calibrates the scaffolding — `fma` is a documented
//! full-rate slot — and the BCNT kernel's excess over it is the `countOneBits` rate. The two
//! bodies are identical except that the MAC inner op is one full-rate `fma` and the BCNT
//! inner op is one full-rate `add` plus the `countOneBits` itself, so the rate is the plain
//! difference: `r_bcnt = S_bcnt - S_mac` in slots per lane-iteration. 1 means full rate,
//! ~4 means the quarter-rate DP path. (Absolute S values inflate under clock droop, but the
//! difference between the two kernels stays proportional at whatever clock both ran at.)

/// Both probes in one module, two entry points: `mac_main` (the control) and `bcnt_main`
/// (the instruction under test). The two bodies are line-for-line identical except for the
/// inner float op — `fma(1.05, a, f32(x & 7u))` against `a + f32(countOneBits(x ^ 7u))` —
/// which is what makes the time difference name one instruction.
const PROBE_WGSL: &str = r#"
struct Probe {
    iters: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Probe;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;

// Three full-rate integer ops per call on both paths, so the scaffolding is identical.
fn step(x: u32) -> u32 {
    var y = x;
    y = y ^ (y << 13u);
    y = y ^ (y >> 7u);
    y = y ^ (y << 17u);
    return y;
}

@compute @workgroup_size(64, 1, 1)
fn mac_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = gid.x;
    var x0 = lane * 2654435761u + 1u;
    var x1 = x0 ^ 0x9e3779b9u;
    var x2 = x0 + 0x853c49e6u;
    var x3 = x0 * 3u + 5u;
    var a0 = 0.5;
    var a1 = 0.25;
    var a2 = 0.125;
    var a3 = 0.0625;
    for (var i = 0u; i < u.iters; i = i + 1u) {
        x0 = step(x0);
        x1 = step(x1);
        x2 = step(x2);
        x3 = step(x3);
        a0 = fma(1.05, a0, f32(x0 & 7u));
        a1 = fma(1.05, a1, f32(x1 & 7u));
        a2 = fma(1.05, a2, f32(x2 & 7u));
        a3 = fma(1.05, a3, f32(x3 & 7u));
    }
    out[lane] = vec4<f32>(a0, a1, a2, a3);
}

@compute @workgroup_size(64, 1, 1)
fn bcnt_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = gid.x;
    var x0 = lane * 2654435761u + 1u;
    var x1 = x0 ^ 0x9e3779b9u;
    var x2 = x0 + 0x853c49e6u;
    var x3 = x0 * 3u + 5u;
    var a0 = 0.5;
    var a1 = 0.25;
    var a2 = 0.125;
    var a3 = 0.0625;
    for (var i = 0u; i < u.iters; i = i + 1u) {
        x0 = step(x0);
        x1 = step(x1);
        x2 = step(x2);
        x3 = step(x3);
        a0 = a0 + f32(countOneBits(x0 ^ 7u));
        a1 = a1 + f32(countOneBits(x1 ^ 7u));
        a2 = a2 + f32(countOneBits(x2 ^ 7u));
        a3 = a3 + f32(countOneBits(x3 ^ 7u));
    }
    out[lane] = vec4<f32>(a0, a1, a2, a3);
}
"#;

#[cfg(test)]
mod isa_tests {
    use super::PROBE_WGSL;
    use crate::vulkan::VulkanEngine;
    use anyhow::Result;
    use std::time::Instant;
    use wgpu::util::DeviceExt;
    use wgpu::*;

    /// Lanes per dispatch: 8192 workgroups x 64 lanes saturates the 36 CUs several waves
    /// deep, and 4096 iterations per lane put one dispatch near a millisecond of pure ALU.
    const WORKGROUPS: u32 = 8192;
    const ITERATIONS: u32 = 4096;

    struct Probe {
        mac: ComputePipeline,
        bcnt: ComputePipeline,
        uniform: Buffer,
        out: Buffer,
        grid: (u32, u32, u32),
    }

    fn setup(engine: &VulkanEngine) -> Result<Probe> {
        let mac = engine.create_compute_pipeline("ISA Probe MAC", PROBE_WGSL, "mac_main")?;
        let bcnt = engine.create_compute_pipeline("ISA Probe BCNT", PROBE_WGSL, "bcnt_main")?;
        let uniform = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("ISA Probe Uniforms"),
            contents: bytemuck::bytes_of(&[ITERATIONS, 0u32, 0u32, 0u32]),
            usage: BufferUsages::UNIFORM,
        });
        let out = engine.device.create_buffer(&BufferDescriptor {
            label: Some("ISA Probe Out"),
            // vec4 per lane, whole dispatch writes its lanes once at the end.
            size: (WORKGROUPS * 64 * 16) as u64,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        Ok(Probe {
            mac,
            bcnt,
            uniform,
            out,
            grid: (WORKGROUPS, 1, 1),
        })
    }

    fn dispatch(engine: &VulkanEngine, kernels: &Probe, pipeline: &ComputePipeline, n: usize) {
        let mut encoder = engine
            .device
            .create_command_encoder(&CommandEncoderDescriptor { label: None });
        for _ in 0..n {
            let bind = engine.device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: kernels.uniform.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: kernels.out.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(kernels.grid.0, kernels.grid.1, kernels.grid.2);
        }
        engine.queue.submit(std::iter::once(encoder.finish()));
        engine.device.poll(Maintain::Wait);
    }

    /// Best-batch time per dispatch, in milliseconds, for one pipeline.
    fn time(engine: &VulkanEngine, kernels: &Probe, pipeline: &ComputePipeline) -> f64 {
        dispatch(engine, kernels, pipeline, 3); // warmup
        let batches = 6;
        let per_batch = 8;
        let mut best = f64::MAX;
        for _ in 0..batches {
            let start = Instant::now();
            dispatch(engine, kernels, pipeline, per_batch);
            let secs = start.elapsed().as_secs_f64() / per_batch as f64;
            best = best.min(secs);
        }
        best * 1000.0
    }

    /// Gate 1 of the popcount ternary GEMM. cargo test --release isa -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bcnt_rate_probe() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let probes = setup(&engine).unwrap();

        let mac_ms = time(&engine, &probes, &probes.mac);
        let bcnt_ms = time(&engine, &probes, &probes.bcnt);
        // Interleave a second round so a clock drift between the two runs shows itself.
        let mac_ms2 = time(&engine, &probes, &probes.mac);
        let bcnt_ms2 = time(&engine, &probes, &probes.bcnt);
        let mac = mac_ms.min(mac_ms2);
        let bcnt = bcnt_ms.min(bcnt_ms2);

        let lanes = (WORKGROUPS * 64) as f64;
        let iters = f64::from(ITERATIONS);
        // Nominal-clock slots per lane-iteration: 2304 lanes x 1.34 GHz.
        let slots_per_second = 2304.0 * 1.34e9;
        let s_mac = mac * 1e-3 * slots_per_second / (lanes * iters);
        let s_bcnt = bcnt * 1e-3 * slots_per_second / (lanes * iters);
        let r_bcnt = s_bcnt - s_mac;

        println!();
        println!("  ISA probe, gfx803, best of {batches_round} interleaved batches:", batches_round = 2);
        println!(
            "  │ MAC control : {mac_ms:.3} ms/dispatch (best {mac:.3})  ≈ {s_mac:.1} slots/lane-iter at nominal clock"
        );
        println!(
            "  │ BCNT probe  : {bcnt_ms:.3} ms/dispatch (best {bcnt:.3})  ≈ {s_bcnt:.1} slots/lane-iter"
        );
        println!(
            "  └── countOneBits ≈ {r_bcnt:.1} slots (1 = full rate, ~4 = the quarter-rate DP path)"
        );
        // The judgement the ternary GEMM needs, spelled out: both readings clear the gate,
        // they only differ in which end of the save bracket they pick.
        if r_bcnt < 2.0 {
            println!("  verdict: full-rate popcount — the ternary GEMM save bracket sits at ~18-24 ms/step");
        } else {
            println!("  verdict: quarter-rate popcount — the bracket sits at ~10-12 ms/step, still worth building");
        }
    }
}
