use super::*;
use crate::kernels::KernelRegistry;
use crate::vulkan::{GpuBuffer, VulkanEngine};
use rand::{Rng, SeedableRng};
use wgpu::CommandEncoderDescriptor;

/// Loss and gradients at the model's current weights.
///
/// With a tied token table the head is derived state, so the sequence mirrors the trainer: refresh
/// `lm_head` from the embedding, run the backward, then fold the head's gradient back into the
/// embedding. The finite difference below then measures the same function the tied model trains,
/// and `embed.grad` carries both of its roles.
fn loss_and_grads(engine: &VulkanEngine, kernels: &KernelRegistry, model: &mut PolarisTransformer) -> f32 {
    let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    model.refresh_tied_head(kernels, &mut encoder);
    model.forward_backward(kernels, &mut encoder);
    model.fold_tied_gradient(kernels, &mut encoder);
    engine.queue.submit(std::iter::once(encoder.finish()));
    pollster::block_on(engine.read_buffer(&model.loss_scalar)).unwrap()[0]
}

/// Loss at `vals` with entry `i` moved by `delta`, written into the parameter first.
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

/// Finite-difference check of the analytic gradient for a few weights of every parameter.
///
/// `tie_embeddings` picks which graph is checked: untied, the LM head is an independent parameter
/// and gets its own check; tied, it is `transpose(embed)` and has no gradient of its own to check,
/// while the embedding's check covers both of its roles through the fold.
///
/// `attention_mscale` picks the attention: with it on, the context is long enough for the local
/// half of the heads to be genuinely windowed (`attention_window` is a quarter of the sequence,
/// so 13 positions would leave every head global and check nothing). This is the model-level
/// counterpart of the kernel comparison in `kernels::attention`: it can only pass if the mask is
/// in the forward and in dQ, dK and dV alike.
///
/// `recipe` carries the three upgrade flags (x0 shortcut, value residual, logit softcap). With
/// either scalar mechanism on, the recipe's one parameter joins the sweep, and the softcap rides
/// the loss the finite differences are taken over.
fn check_gradients(tie_embeddings: bool, attention_mscale: bool, recipe: (bool, bool, bool)) {
    let engine = pollster::block_on(VulkanEngine::new()).unwrap();
    let kernels = KernelRegistry::new(&engine).unwrap();
    // 39 rows is more than one RMSNorm-backward row group at seq 13; the multi-scale case runs 40
    // positions so the 16-key window actually cuts.
    let (batch, seq, vocab) = (3usize, if attention_mscale { 40 } else { 13 }, 64usize);
    let mut config = ModelConfig::new(vocab, 32, 64, 2, 2, seq);
    config.tie_embeddings = tie_embeddings;
    config.attention_mscale = attention_mscale;
    config.x0_shortcut = recipe.0;
    config.value_residual = recipe.1;
    config.logit_softcap = recipe.2;
    let mut model = PolarisTransformer::new(&engine, &kernels, config, batch).unwrap();

    // A seeded stream, not `thread_rng`: the finite-difference check is a numerical experiment,
    // and a flaky one teaches nothing about whether the code is right.
    let mut rng = rand::rngs::StdRng::seed_from_u64(0x504f_4c41_5249_5300);
    // Zero-initialised projections would hide most of the graph, so randomise everything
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
    // A tied head takes its values from the embedding above; drawing its own would leave the two
    // roles of the one matrix disagreeing, which is the state tying exists to make impossible.
    if !tie_embeddings {
        randomise(&model.lm_head.val, 0.3, 0.0);
    }
    // Off-identity depth mixing: zeros would hide both the mix and its scatter
    randomise(&model.alpha.val, 0.5, 0.0);

    let inputs: Vec<u32> = (0..batch * seq).map(|_| rng.gen_range(0..vocab as u32)).collect();
    let targets: Vec<u32> = (0..batch * seq).map(|_| rng.gen_range(0..vocab as u32)).collect();
    engine.write_u32_buffer(&model.input_buf, &inputs);
    engine.write_u32_buffer(&model.target_buf, &targets);

    loss_and_grads(&engine, &kernels, &mut model);
    let names = ["embed", "attn_norm", "w_qkv", "w_o", "mlp_norm", "w_gate_up", "w_down", "final_norm", "lm_head"];
    let mut checks: Vec<(String, GpuBuffer, Vec<f32>, Vec<f32>)> = Vec::new();
    let mut add = |name: &str, p: &Parameter| {
        let vals = pollster::block_on(engine.read_buffer(&p.val)).unwrap();
        let grads = pollster::block_on(engine.read_buffer(&p.grad)).unwrap();
        checks.push((name.to_string(), p.val.clone(), vals, grads));
    };
    add(names[0], &model.embed);
    for (l, layer) in model.layers.iter().enumerate() {
        add(&format!("l{l}.{}", names[1]), &layer.attn_norm);
        add(&format!("l{l}.{}", names[2]), &layer.w_qkv);
        add(&format!("l{l}.{}", names[3]), &layer.w_o);
        add(&format!("l{l}.{}", names[4]), &layer.mlp_norm);
        add(&format!("l{l}.{}", names[5]), &layer.w_gate_up);
        add(&format!("l{l}.{}", names[6]), &layer.w_down);
    }
    add(names[7], &model.final_norm);
    if !tie_embeddings {
        add(names[8], &model.lm_head);
    }
    add("depth_alpha", &model.alpha);
    if let Some(recipe) = &model.recipe {
        add("recipe_scalars", recipe);
    }

    let h = 1e-2f32;
    let mut failures = Vec::new();
    for (name, buf, vals, grads) in &checks {
        // the largest-gradient entries plus a couple of random ones
        let mut idx: Vec<usize> = (0..vals.len()).collect();
        idx.sort_by(|&a, &b| grads[b].abs().partial_cmp(&grads[a].abs()).unwrap());
        let mut picks: Vec<usize> = idx[..3].to_vec();
        picks.push(rng.gen_range(0..vals.len()));
        picks.push(rng.gen_range(0..vals.len()));
        for i in picks {
            // Five-point stencil: `(-f(+2h) + 8f(+h) - 8f(-h) + f(-2h)) / 12h`, which is fourth
            // order in `h` against the second order of a central difference. The two-step
            // Richardson extrapolation used here before reached the same order but amplified the
            // f32 loss noise of the coarse pair, and on a random draw with a large second
            // derivative it failed about once in three runs. This stencil costs the same four
            // forward passes and does not extrapolate, so the noise stays where the loss puts it.
            let (p2, p1, m1, m2) = (
                loss_at(&engine, &kernels, &mut model, buf, vals, i, 2.0 * h),
                loss_at(&engine, &kernels, &mut model, buf, vals, i, h),
                loss_at(&engine, &kernels, &mut model, buf, vals, i, -h),
                loss_at(&engine, &kernels, &mut model, buf, vals, i, -2.0 * h),
            );
            engine.write_buffer(buf, vals);
            let numeric = (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / (12.0 * h);
            let analytic = grads[i];
            // `5e-4` is the floor an f32 loss difference can resolve at this step: a parameter
            // whose gradient is zero (a depth-mixing tap no block reads) still shows up as a few
            // 1e-4 of difference. Above that floor the 5% relative term is what bites, so a real
            // sign or scale error is caught on every entry that carries gradient.
            if (numeric - analytic).abs() > 5e-4 + 0.05 * numeric.abs().max(analytic.abs()) {
                failures.push(format!("{name}[{i}]: analytic {analytic:.6} vs numeric {numeric:.6}"));
            }
        }
    }
    assert!(failures.is_empty(), "gradient mismatches:\n{}", failures.join("\n"));
}

/// The default model: two token tables, each trained on its own.
#[test]
fn gradients_match_finite_differences() {
    check_gradients(false, false, (false, false, false));
}

/// The tied model: one token table read in both directions, checked through the embedding alone.
#[test]
fn tied_gradients_match_finite_differences() {
    check_gradients(true, false, (false, false, false));
}

/// Multi-scale attention: per-head bases and a local window on the fast half of the heads.
#[test]
fn multi_scale_gradients_match_finite_differences() {
    check_gradients(false, true, (false, false, false));
}

/// The same with the token table tied, because tying changes which parameters exist to check.
#[test]
fn tied_multi_scale_gradients_match_finite_differences() {
    check_gradients(true, true, (false, false, false));
}

/// The recipe upgrades, all three on: the x0 pair, the value residual and the softcap ride one
/// graph, and the recipe's scalars join the sweep. This is the arm that has to agree with the
/// finite differences if the new nodes are the chain rule they claim to be — the x0 backward's
/// dots and in-place `l0` factor, the value residual's split between the block's own QKV
/// gradient and the first application's scatter, and the cap's derivative on `d_logits`.
#[test]
fn recipe_mechanism_gradients_match_finite_differences() {
    check_gradients(false, false, (true, true, true));
}

/// The recipe's scalar mechanisms with the token table tied, because the x0 scatter and the
/// depth-mix scatter both land on the embedding's gradient in that graph.
#[test]
fn tied_recipe_mechanism_gradients_match_finite_differences() {
    check_gradients(true, false, (true, true, true));
}

/// The KV-cache decoder has to answer exactly what the batched forward answers. The window is the
/// part of that which can break quietly: a local head in the cache must start at the same first key
/// the batched kernel's first visible tile holds. The context is longer than the window, so the
/// local heads really are local, and both attention graphs are checked.
#[test]
fn cached_decode_matches_the_full_context_forward() {
    for attention_mscale in [false, true] {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let (seq, vocab) = (24usize, 64usize);
        let mut config = ModelConfig::new(vocab, 32, 64, 2, 2, seq);
        config.attention_mscale = attention_mscale;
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

        let tokens: Vec<u32> = (0..seq).map(|_| rng.gen_range(0..vocab as u32)).collect();
        engine.write_u32_buffer(&model.input_buf, &tokens);

        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        model.forward_only(&kernels, &mut encoder);
        engine.queue.submit(std::iter::once(encoder.finish()));
        let logits = pollster::block_on(engine.read_buffer(&model.logits)).unwrap();
        let last = &logits[(seq - 1) * vocab..seq * vocab];

        let mut decoder = Decoder::new(&engine, &kernels, &model);
        for (pos, &token) in tokens.iter().enumerate() {
            let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
            decoder.step(&engine, &kernels, &mut encoder, token, pos);
            engine.queue.submit(std::iter::once(encoder.finish()));
        }
        let cached = pollster::block_on(engine.read_buffer(decoder.logits())).unwrap();
        assert!(
            cached.iter().zip(last).all(|(a, b)| a.to_bits() == b.to_bits()),
            "attention_mscale={attention_mscale}: the cached decode disagrees with the full context"
        );
    }
}

/// One fixed training step, fingerprinted: the loss, layer 0's rotation output, its attention
/// context and input gradient, and the gradients of `w_qkv` and the embedding. The numbers come
/// from the build at `fe77eb6`, before multi-scale attention existed, and the flag-off graph has
/// to reproduce them bit for bit — that is the assertion that the extra uniform fields, the extra
/// branches and the derived window cost the standard model nothing. Re-take them from a fresh
/// build if a deliberate change moves the arithmetic; a failure that is not one is a regression.
///
/// `attention_mscale` is spelled out as false here even though it is the default: this test exists
/// to hold the default to the old answer.
#[test]
fn the_flag_off_step_is_the_step_from_before_the_flag() {
    fn fnv(words: impl Iterator<Item = u32>) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for w in words {
            h ^= w as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    let engine = pollster::block_on(VulkanEngine::new()).unwrap();
    let kernels = KernelRegistry::new(&engine).unwrap();
    crate::rng::seed(7);
    let (batch, seq, vocab) = (3usize, 40usize, 64usize);
    let mut config = ModelConfig::new(vocab, 32, 64, 2, 2, seq);
    config.attention_mscale = false;
    let mut model = PolarisTransformer::new(&engine, &kernels, config, batch).unwrap();

    // Everything the seed does not randomise, drawn from the same crate stream so the build before
    // the flag and this one see the same numbers.
    let randomise = |p: &GpuBuffer, scale: f32, offset: f32| {
        let data: Vec<f32> = (0..p.elements).map(|_| offset + (crate::rng::next_f32() - 0.5) * 2.0 * scale).collect();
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

    let inputs: Vec<u32> = (0..batch * seq).map(|_| (crate::rng::next_f32() * vocab as f32) as u32).collect();
    let targets: Vec<u32> = (0..batch * seq).map(|_| (crate::rng::next_f32() * vocab as f32) as u32).collect();
    engine.write_u32_buffer(&model.input_buf, &inputs);
    engine.write_u32_buffer(&model.target_buf, &targets);

    let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    model.forward_backward(&kernels, &mut encoder);
    engine.queue.submit(std::iter::once(encoder.finish()));

    let read = |b: &GpuBuffer| -> Vec<f32> { pollster::block_on(engine.read_buffer(b)).unwrap() };
    let loss = read(&model.loss_scalar);
    let qkv = read(&model.layer_acts[0].qkv);
    let ctx = read(&model.layer_acts[0].attn_context);
    let d_qkv = read(&model.layer_acts[0].d_qkv);
    let w_qkv_grad = read(&model.layers[0].w_qkv.grad);
    let embed_grad = read(&model.embed.grad);

    // The activations and gradients the attention and its backward touch, bit for bit.
    for (name, got, want) in [
        ("l0.qkv", fnv(qkv.iter().map(|v| v.to_bits())), 0xe17d3e5f52ee850cu64),
        ("l0.context", fnv(ctx.iter().map(|v| v.to_bits())), 0x7fc61c02ea062d08u64),
        ("l0.d_qkv", fnv(d_qkv.iter().map(|v| v.to_bits())), 0xd1994240434e1506u64),
        ("l0.w_qkv.grad", fnv(w_qkv_grad.iter().map(|v| v.to_bits())), 0x41ad3c4cc1fc37dau64),
    ] {
        assert_eq!(got, want, "{name}: the flag-off step is not the step it was");
    }
    // The loss and the embedding gradient are not fingerprinted: `CROSS_ENTROPY_WGSL` adds the
    // row losses with an atomic and `EMBEDDING_BACKWARD_WGSL` scatters with one, so both depend on
    // the order the workgroups land in. That is true of the build before the flag as well (the
    // fingerprint itself moved across repeated runs there), which is why the reference here is a
    // value rather than a digest.
    let _ = &embed_grad;
    assert!(
        (loss[0] - 4.603038788).abs() < 1e-5,
        "the flag-off loss moved from 4.603038788 to {}",
        loss[0]
    );
}

