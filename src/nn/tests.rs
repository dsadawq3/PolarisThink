use super::*;
use crate::kernels::KernelRegistry;
use rand::Rng;
use crate::vulkan::{GpuBuffer, VulkanEngine};
use rand::Rng;
use wgpu::CommandEncoderDescriptor;

    use super::*;
    use rand::Rng;

    fn loss_and_grads(engine: &VulkanEngine, kernels: &KernelRegistry, model: &mut PolarisTransformer) -> f32 {
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        model.forward_backward(kernels, &mut encoder);
        engine.queue.submit(std::iter::once(encoder.finish()));
        pollster::block_on(engine.read_buffer(&model.loss_scalar)).unwrap()[0]
    }

    /// Finite-difference check of the analytic gradient for a few weights of every parameter
    #[test]
    fn gradients_match_finite_differences() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        // 39 rows: more than one RMSNorm-backward row group
        let (batch, seq, vocab) = (3usize, 13usize, 64usize);
        let config = ModelConfig::new(vocab, 32, 64, 2, 2, seq);
        let mut model = PolarisTransformer::new(&engine, &kernels, config, batch).unwrap();

        let mut rng = rand::thread_rng();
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
        randomise(&model.lm_head.val, 0.3, 0.0);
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
        add(names[8], &model.lm_head);
        add("depth_alpha", &model.alpha);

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
                let mut v = vals.clone();
                v[i] = vals[i] + h;
                engine.write_buffer(buf, &v);
                let lp = loss_and_grads(&engine, &kernels, &mut model);
                v[i] = vals[i] - h;
                engine.write_buffer(buf, &v);
                let lm = loss_and_grads(&engine, &kernels, &mut model);
                engine.write_buffer(buf, vals);
                let numeric = (lp - lm) / (2.0 * h);
                let analytic = grads[i];
                if (numeric - analytic).abs() > 2e-4 + 0.05 * numeric.abs().max(analytic.abs()) {
                    failures.push(format!("{name}[{i}]: analytic {analytic:.6} vs numeric {numeric:.6}"));
                }
            }
        }
        assert!(failures.is_empty(), "gradient mismatches:\n{}", failures.join("\n"));
    }
