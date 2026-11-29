//! Looped depth on the device: the GPU graph against the CPU reference of `loop_depth.rs`, and
//! against its own finite differences.
//!
//! The reference is the specification the graph was ported from, so the first test here is the
//! acceptance test of the whole feature: same weights, same batch, `T = 4`, every gradient equal
//! to the reference's. The second checks the graph against itself, which is what catches a
//! backward that disagrees with its own forward even when both are wrong in the same way.

use super::*;
use crate::kernels::KernelRegistry;
use crate::nn::loop_depth::{LoopGates, RefBatch, RefDims, RefLoopModel};
use crate::vulkan::{GpuBuffer, VulkanEngine};
use rand::{Rng, SeedableRng};
use wgpu::CommandEncoderDescriptor;

/// The GPU model of the reference's shape: one block, no depth mix beyond the identity, no
/// QK-Norm (the reference has none) and the standard single-base RoPE.
fn looped_model(engine: &VulkanEngine, kernels: &KernelRegistry, spec: LoopSpec, seq: usize) -> PolarisTransformer {
    let mut config = ModelConfig::new(64, 32, 64, 1, 2, seq);
    config.qk_norm = false;
    config.loop_count = spec.count;
    config.loop_gates = spec.gates;
    config.loop_input_inject = spec.input_inject;
    config.loop_boundary_norm = spec.boundary_norm;
    PolarisTransformer::new(engine, kernels, config, 3).unwrap()
}

/// `[rows, cols]` written out column-major. The LM head is the one tensor the two
/// implementations keep differently: the reference holds the token table it is read against
/// (`[vocab, hidden]`, `x · wᵀ`), the graph holds the GEMM's `[hidden, vocab]`.
fn transposed(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = v[r * cols + c];
        }
    }
    out
}

fn loss_and_grads(engine: &VulkanEngine, kernels: &KernelRegistry, model: &mut PolarisTransformer) -> f32 {
    let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    model.refresh_tied_head(kernels, &mut encoder);
    model.forward_backward(kernels, &mut encoder);
    model.fold_tied_gradient(kernels, &mut encoder);
    engine.queue.submit(std::iter::once(encoder.finish()));
    pollster::block_on(engine.read_buffer(&model.loss_scalar)).unwrap()[0]
}

fn loss_at(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    model: &mut PolarisTransformer,
    buf: &GpuBuffer,
    vals: &[f32],
    i: usize,
    delta: f32,
) -> f32 {
    let mut v = vals.to_vec();
    v[i] = vals[i] + delta;
    engine.write_buffer(buf, &v);
    loss_and_grads(engine, kernels, model)
}

/// The whole loop as one statement: for the same weights, the same batch and `T = 4` with all
/// three mechanisms on, the GPU graph's loss and every gradient are the CPU reference's.
///
/// This is the check the port exists for. The reference sums dot products in `f64` and the GPU
/// tiles them in `f32`, so the agreement is to f32 noise rather than bit for bit; the loss is
/// compared absolutely and every gradient relative to its own largest entry, which is what
/// catches a missing term (a gate without its `sigmoid'`, a boundary norm whose backward drops
/// the mean) instead of the summation order.
#[test]
fn the_gpu_loop_is_the_cpu_reference() {
    let engine = pollster::block_on(VulkanEngine::new()).unwrap();
    let kernels = KernelRegistry::new(&engine).unwrap();
    let spec = LoopSpec::recipe(4);
    let (batch_n, seq) = (3usize, 13usize);
    let mut model = looped_model(&engine, &kernels, spec, seq);
    let dims = RefDims { vocab: 64, hidden: 32, inter: 64, heads: 2, seq, batch: batch_n };
    let reference = RefLoopModel::seeded(dims, spec, 0x5eed_10c4);

    // Same weights on both sides.
    engine.write_buffer(&model.embed.val, &reference.weights.embed);
    engine.write_buffer(&model.lm_head.val, &transposed(&reference.weights.lm_head, dims.vocab, dims.hidden));
    engine.write_buffer(&model.final_norm.val, &reference.weights.final_norm);
    engine.write_buffer(&model.layers[0].attn_norm.val, &reference.weights.attn_norm);
    engine.write_buffer(&model.layers[0].w_qkv.val, &reference.weights.w_qkv);
    engine.write_buffer(&model.layers[0].w_o.val, &reference.weights.w_o);
    engine.write_buffer(&model.layers[0].mlp_norm.val, &reference.weights.mlp_norm);
    engine.write_buffer(&model.layers[0].w_gate_up.val, &reference.weights.w_gate_up);
    engine.write_buffer(&model.layers[0].w_down.val, &reference.weights.w_down);

    // The gates, off their initial values so nothing can pass by coincidence.
    let mut scalars = vec![0.0f32; model.config.loop_scalar_elements()];
    scalars[0] = 1.7;
    for i in 0..spec.gated_passes() {
        scalars[1 + 2 * i] = 0.4 - 0.35 * i as f32;
        scalars[2 + 2 * i] = -0.6 + 0.2 * i as f32;
    }
    engine.write_buffer(&model.loop_gates.as_ref().unwrap().val, &scalars);
    let mut gates = LoopGates::new(&spec);
    gates.inject = scalars[0];
    gates.attn = (0..spec.gated_passes()).map(|i| scalars[1 + 2 * i]).collect();
    gates.ff = (0..spec.gated_passes()).map(|i| scalars[2 + 2 * i]).collect();
    let reference = RefLoopModel { gates, ..reference };

    let mut rng = rand::thread_rng();
    let inputs: Vec<u32> = (0..batch_n * seq).map(|_| rng.gen_range(0..dims.vocab as u32)).collect();
    let targets: Vec<u32> = (0..batch_n * seq).map(|_| rng.gen_range(0..dims.vocab as u32)).collect();
    engine.write_u32_buffer(&model.input_buf, &inputs);
    engine.write_u32_buffer(&model.target_buf, &targets);
    let batch = RefBatch { inputs: inputs.clone(), targets: targets.clone() };

    let gpu_loss = loss_and_grads(&engine, &kernels, &mut model);
    let (ref_loss, ref_grads) = reference.forward_backward(&batch);
    assert!(
        (gpu_loss - ref_loss).abs() < 2e-5,
        "loss: gpu {gpu_loss} vs reference {ref_loss}"
    );

    let layer = &model.layers[0];
    let read = |b: &GpuBuffer| -> Vec<f32> { pollster::block_on(engine.read_buffer(b)).unwrap() };
    let close = |what: &str, got: &[f32], want: &[f32], tol: f32| {
        assert_eq!(got.len(), want.len(), "{what}: length");
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
        let worst = got
            .iter()
            .zip(want)
            .map(|(&g, &w)| (g - w).abs() / scale)
            .fold(0.0f32, f32::max);
        assert!(worst <= tol, "{what}: worst relative error {worst:e} (scale {scale:e})");
    };

    close("embed.grad", &read(&model.embed.grad), &ref_grads.embed, 5e-4);
    close("lm_head.grad", &read(&model.lm_head.grad), &transposed(&ref_grads.lm_head, dims.vocab, dims.hidden), 5e-4);
    close("final_norm.grad", &read(&model.final_norm.grad), &ref_grads.final_norm, 5e-4);
    close("attn_norm.grad", &read(&layer.attn_norm.grad), &ref_grads.block.attn_norm, 5e-4);
    close("w_qkv.grad", &read(&layer.w_qkv.grad), &ref_grads.block.w_qkv, 5e-4);
    close("w_o.grad", &read(&layer.w_o.grad), &ref_grads.block.w_o, 5e-4);
    close("mlp_norm.grad", &read(&layer.mlp_norm.grad), &ref_grads.block.mlp_norm, 5e-4);
    close("w_gate_up.grad", &read(&layer.w_gate_up.grad), &ref_grads.block.w_gate_up, 5e-4);
    close("w_down.grad", &read(&layer.w_down.grad), &ref_grads.block.w_down, 5e-4);

    // The loop's own scalars: the injection weight and both gates of every pass.
    let got = read(&model.loop_gates.as_ref().unwrap().grad);
    let mut want = vec![ref_grads.inject];
    for i in 0..spec.gated_passes() {
        want.push(ref_grads.attn[i]);
        want.push(ref_grads.ff[i]);
    }
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 5e-4 * scale, "loop scalar {i}: gpu {g} vs reference {w}");
    }
}

/// The same graph checked against its own numerics, which is what catches a backward that
/// disagrees with its forward: every shared weight and every loop scalar, at `T = 3`.
///
/// `spec` is the recipe's switch set. The three ablations are checked as well as the full
/// recipe, because each of them removes a different node from the backward — without the gates
/// there is no gate reduction and no scaled copy, without the injection there is no blend
/// derivative and no embedding scatter, without the boundary norm there is no norm backward —
/// and a gradient that is merely *missing* a term still looks plausible.
fn finite_differences_through_loop(spec: LoopSpec) {
    let engine = pollster::block_on(VulkanEngine::new()).unwrap();
    let kernels = KernelRegistry::new(&engine).unwrap();
    let mut model = looped_model(&engine, &kernels, spec, 13);

    let mut rng = rand::rngs::StdRng::seed_from_u64(0x1067_3ead);
    let mut randomise = |p: &GpuBuffer, scale: f32, offset: f32| {
        let data: Vec<f32> = (0..p.elements).map(|_| offset + rng.gen_range(-scale..scale)).collect();
        engine.write_buffer(p, &data);
    };
    randomise(&model.embed.val, 1.0, 0.0);
    {
        let layer = &model.layers[0];
        randomise(&layer.attn_norm.val, 0.2, 1.0);
        randomise(&layer.w_qkv.val, 0.3, 0.0);
        randomise(&layer.w_o.val, 0.3, 0.0);
        randomise(&layer.mlp_norm.val, 0.2, 1.0);
        randomise(&layer.w_gate_up.val, 0.3, 0.0);
        randomise(&layer.w_down.val, 0.3, 0.0);
    }
    randomise(&model.final_norm.val, 0.2, 1.0);
    randomise(&model.lm_head.val, 0.3, 0.0);
    // The gates live in logit space; a draw this wide puts them anywhere in (0, 1).
    randomise(&model.loop_gates.as_ref().unwrap().val, 1.5, 0.0);

    let (vocab, rows) = (model.config.vocab_size as u32, 3 * 13);
    let inputs: Vec<u32> = (0..rows).map(|_| rng.gen_range(0..vocab)).collect();
    let targets: Vec<u32> = (0..rows).map(|_| rng.gen_range(0..vocab)).collect();
    engine.write_u32_buffer(&model.input_buf, &inputs);
    engine.write_u32_buffer(&model.target_buf, &targets);

    loss_and_grads(&engine, &kernels, &mut model);
    let mut checks: Vec<(String, GpuBuffer, Vec<f32>, Vec<f32>)> = Vec::new();
    let mut add = |name: &str, p: &Parameter| {
        let vals = pollster::block_on(engine.read_buffer(&p.val)).unwrap();
        let grads = pollster::block_on(engine.read_buffer(&p.grad)).unwrap();
        checks.push((name.to_string(), p.val.clone(), vals, grads));
    };
    add("embed", &model.embed);
    add("attn_norm", &model.layers[0].attn_norm);
    add("w_qkv", &model.layers[0].w_qkv);
    add("w_o", &model.layers[0].w_o);
    add("mlp_norm", &model.layers[0].mlp_norm);
    add("w_gate_up", &model.layers[0].w_gate_up);
    add("w_down", &model.layers[0].w_down);
    add("final_norm", &model.final_norm);
    add("lm_head", &model.lm_head);
    add("loop_gates", model.loop_gates.as_ref().unwrap());

    let h = 1e-2f32;
    let mut failures = Vec::new();
    for (name, buf, vals, grads) in &checks {
        let mut idx: Vec<usize> = (0..vals.len()).collect();
        idx.sort_by(|&a, &b| grads[b].abs().partial_cmp(&grads[a].abs()).unwrap());
        let mut picks: Vec<usize> = idx[..3.min(idx.len())].to_vec();
        picks.push(rng.gen_range(0..vals.len()));
        for i in picks {
            let p2 = loss_at(&engine, &kernels, &mut model, buf, vals, i, 2.0 * h);
            let p1 = loss_at(&engine, &kernels, &mut model, buf, vals, i, h);
            let m1 = loss_at(&engine, &kernels, &mut model, buf, vals, i, -h);
            let m2 = loss_at(&engine, &kernels, &mut model, buf, vals, i, -2.0 * h);
            engine.write_buffer(buf, vals);
            let numeric = (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / (12.0 * h);
            let analytic = grads[i];
            if (numeric - analytic).abs() > 5e-4 + 0.05 * numeric.abs().max(analytic.abs()) {
                failures.push(format!("{name}[{i}]: analytic {analytic:.6} vs numeric {numeric:.6}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{spec:?}: gradient mismatches through the loop:
{}",
        failures.join("
")
    );
}

#[test]
fn loop_gradients_match_finite_differences() {
    finite_differences_through_loop(LoopSpec::recipe(3));
}

#[test]
fn loop_gradients_match_without_the_injection() {
    finite_differences_through_loop(LoopSpec { input_inject: false, ..LoopSpec::recipe(3) });
}

#[test]
fn loop_gradients_match_without_the_gates() {
    finite_differences_through_loop(LoopSpec { gates: false, ..LoopSpec::recipe(3) });
}

#[test]
fn loop_gradients_match_without_the_boundary_norm() {
    finite_differences_through_loop(LoopSpec { boundary_norm: false, ..LoopSpec::recipe(3) });
}

/// Generation must be the model that was trained. A looped checkpoint whose decoder applied the
/// block once would be a different function wearing the same weights, and every number measured
/// afterwards would describe that other function.
///
/// The test is the strongest form available without a checkpoint on disk: one token at a time
/// through the cached decoder and the whole context through the training graph, `T = 4`, gates,
/// injection and boundary norm on, gates off their 0.5 start. Bit-for-bit, not "close".
#[test]
fn looped_decode_matches_the_full_context_forward() {
    let engine = pollster::block_on(VulkanEngine::new()).unwrap();
    let kernels = KernelRegistry::new(&engine).unwrap();
    let (seq, vocab) = (24usize, 64usize);
    let mut config = ModelConfig::new(vocab, 32, 64, 2, 2, seq);
    config.loop_count = 4;
    config.loop_gates = true;
    config.loop_input_inject = true;
    config.loop_boundary_norm = true;
    let mut model = PolarisTransformer::new(&engine, &kernels, config, 1).unwrap();

    let mut rng = rand::thread_rng();
    let mut randomise = |p: &GpuBuffer, scale: f32, offset: f32| {
        let data: Vec<f32> = (0..p.elements).map(|_| offset + rng.gen_range(-scale..scale)).collect();
        engine.write_buffer(p, &data);
    };
    randomise(&model.embed.val, 1.0, 0.0);
    for layer in &model.layers {
        randomise(&layer.attn_norm.val, 0.2, 1.0);
        randomise(&layer.w_qkv.val, 0.3, 0.0);
        randomise(&layer.w_o.val, 0.3, 0.0);
        randomise(&layer.mlp_norm.val, 0.2, 1.0);
        randomise(&layer.w_gate_up.val, 0.3, 0.0);
        randomise(&layer.w_down.val, 0.3, 0.0);
    }
    randomise(&model.final_norm.val, 0.2, 1.0);
    randomise(&model.lm_head.val, 0.3, 0.0);
    randomise(&model.alpha.val, 0.5, 0.0);
    // The gates shaping the answer, not sitting at their initial 0.5 / 0.99.
    randomise(&model.loop_gates.as_ref().unwrap().val, 1.2, 0.0);

    let tokens: Vec<u32> = (0..seq).map(|_| rng.gen_range(0..vocab as u32)).collect();
    engine.write_u32_buffer(&model.input_buf, &tokens);

    let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    model.forward_only(&kernels, &mut encoder);
    engine.queue.submit(std::iter::once(encoder.finish()));
    let logits = pollster::block_on(engine.read_buffer(&model.logits)).unwrap();
    let full = logits[(seq - 1) * vocab..seq * vocab].to_vec();

    let mut decoder = Decoder::new(&engine, &kernels, &model);
    assert_eq!(decoder.passes(), 4, "the decoder must run every pass the trainer runs");
    for (pos, &token) in tokens.iter().enumerate() {
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        decoder.step(&engine, &kernels, &mut encoder, token, pos);
        engine.queue.submit(std::iter::once(encoder.finish()));
    }
    let cached = pollster::block_on(engine.read_buffer(decoder.logits())).unwrap();
    let mismatched = cached
        .iter()
        .zip(&full)
        .enumerate()
        .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        mismatched, 0,
        "the looped decoder disagrees with the training forward on {mismatched} of {vocab} logits"
    );
}
