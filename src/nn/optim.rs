use super::model::PolarisTransformer;
use super::param::Parameter;
use super::uniforms::AdamWUniforms;
use crate::kernels::{KernelRegistry, SQNORM_GROUPS};
use crate::vulkan::VulkanEngine;
use wgpu::CommandEncoder;

impl PolarisTransformer {
    /// Update all model parameters in VRAM using GPU 128-bit vec4 AdamW Kernel with pre-baked bind groups
    /// All trainable parameters as (param, weight-decay multiplier, is a hidden matrix):
    /// decay only on the 2D matrices, embeddings and norm gains are left alone.
    fn params_with_decay(&self) -> Vec<(&Parameter, f32, bool)> {
        let mut out = vec![(&self.embed, 0.0, false)];
        if self.config.train_depth_mix {
            out.push((&self.alpha, 0.0, false));
        }
        for layer in &self.layers {
            out.push((&layer.attn_norm, 0.0, false));
            out.push((&layer.w_qkv, 1.0, true));
            out.push((&layer.w_o, 1.0, true));
            out.push((&layer.mlp_norm, 0.0, false));
            out.push((&layer.w_gate_up, 1.0, true));
            out.push((&layer.w_down, 1.0, true));
        }
        // The loop's scalars: `alpha = sigmoid(theta)` and `w = sigmoid(a)`. No weight decay —
        // the recipe is explicit that decaying a gate's logit drags it toward `sigmoid(0) = 0.5`
        // and that is the collapse the gates exist to make visible, not to cause.
        if let Some(gates) = &self.loop_gates {
            out.push((gates, 0.0, false));
        }
        // The recipe upgrades' scalars, same rule: `l0`, `l1` and `lv` are learned directly at
        // identity start values, and decaying them would drag `l1` and `(1 - lv)` toward the
        // zero contribution they start at — the opposite of what the A/B is measuring.
        if let Some(recipe) = &self.recipe {
            out.push((recipe, 0.0, false));
        }
        out.push((&self.final_norm, 0.0, false));
        // A tied head is `transpose(embed)`, refreshed after every update: giving it its own AdamW
        // state would train a copy that is thrown away before the next forward, and clip its
        // gradient twice once the fold has put it on the embedding.
        if !self.config.tie_embeddings {
            out.push((&self.lm_head, 1.0, false));
        }
        out
    }

    /// The subspace projection of every constrained hidden matrix, then global-norm gradient
    /// clipping (max_grad_norm <= 0 disables it), then AdamW for every parameter, or, with
    /// `muon_lr`, Muon for the hidden matrices and AdamW for the rest.
    ///
    /// The projection has to be the first thing recorded: everything below reads the gradient
    /// buffer, and clipping a gradient the optimizer will not step on would set the norm of a
    /// different vector than the one that moves the weights. It rewrites the buffer in place, so
    /// AdamW and Muon read it through the bind groups they already had.
    ///
    /// `step` is the 1-based count of optimizer updates, not a micro-batch index: AdamW
    /// bias-corrects with `beta^step`, so a group of accumulated micro-batches must pass
    /// the update counter of the group and advance it once, when the optimizer runs.
    pub fn step_optimizer(
        &mut self,
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
        lr: f32,
        weight_decay: f32,
        max_grad_norm: f32,
        muon_lr: Option<f32>,
        step: usize,
    ) {
        // beta2 = 0.95 is the usual LLM setting: 0.999 reacts too slowly to loss spikes
        let (beta1, beta2, eps) = (self.optim.beta1, self.optim.beta2, self.optim.eps);

        // The tied head's gradient belongs to the embedding, and the clipping pass below reads
        // `embed.grad`: fold it in first, or the update would see only the token-lookup half.
        self.fold_tied_gradient(kernels, encoder);

        if let Some(subspace) = &self.subspace {
            subspace.apply(kernels, encoder);
        }

        let params = self.params_with_decay();

        encoder.clear_buffer(&self.grad_sq.buffer, 0, None);
        {
            let mut pass = kernels.begin_pass(encoder, "Global Grad Norm Pass");
            pass.set_pipeline(&kernels.grad_sqnorm_pipeline);
            for (p, _, _) in &params {
                pass.set_bind_group(0, &p.sqnorm_bind_group, &[]);
                pass.dispatch_workgroups(SQNORM_GROUPS, 1, 1);
            }
        }

        {
            let mut pass = kernels.begin_pass(encoder, "Fused AdamW Pass");
            pass.set_pipeline(&kernels.adamw_pipeline);
            for (p, wd_scale, is_matrix) in &params {
                if *is_matrix && muon_lr.is_some() {
                    continue;
                }
                let u = AdamWUniforms {
                    count_vec4: (p.elements / 4) as u32,
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay: weight_decay * wd_scale,
                    step: step as f32,
                    max_grad_norm,
                };
                engine.queue.write_buffer(&p.adamw_uniform_buf, 0, bytemuck::bytes_of(&u));
                pass.set_bind_group(0, &p.adamw_bind_group, &[]);
                crate::kernels::dispatch_1d_safe(&mut pass, p.elements / 4);
            }
        }

        if let Some(muon_lr) = muon_lr {
            // The optimizer hyperparameters live in `self.optim` because the CLI sets them
            // after the model is built; the momentum baked into each MuonParam at build time
            // is only a placeholder, so the live value is pushed before every update.
            let momentum = self.optim.muon_momentum;
            for m in &mut self.muon {
                m.set_momentum(momentum);
                m.step(engine, kernels, encoder, muon_lr, weight_decay, max_grad_norm);
            }
        }

        // Last, so the head the next forward reads is the transposed master the step just wrote.
        self.refresh_tied_head(kernels, encoder);
    }

    /// Weight tying: `lm_head.val = transpose(embed.val)`. A no-op unless the two are tied.
    ///
    /// The head is derived state, never optimised, so this runs after every update in
    /// `step_optimizer`, once at build and once after a checkpoint load. Everything that reads
    /// `lm_head.val` (the forward GEMM, the `dA` GEMM of its backward) therefore sees a table that
    /// is exactly the master, and none of those nodes changed shape or binding.
    pub fn refresh_tied_head(&self, kernels: &KernelRegistry, encoder: &mut CommandEncoder) {
        let Some(bg) = &self.global_bind_groups.tie_refresh else {
            return;
        };
        kernels.dispatch_transpose(
            encoder,
            "Tied LM Head Refresh",
            bg,
            self.config.vocab_size as u32,
            self.config.hidden_dim as u32,
        );
    }

    /// Weight tying: `embed.grad += transpose(lm_head.grad)`, then the head's gradient is cleared.
    ///
    /// The LM head backward writes `lm_head.grad` for the head as it stood in the forward, i.e.
    /// `transpose(embed)`; one `transpose_add` puts it where the master's update reads. The clear
    /// keeps the fold once-per-backward: a second optimizer step recorded over the same backward
    /// would otherwise add the same gradient to the embedding twice, and the next backward
    /// overwrites `lm_head.grad` anyway (the `dB` kernel stores, it does not accumulate).
    pub fn fold_tied_gradient(&self, kernels: &KernelRegistry, encoder: &mut CommandEncoder) {
        let Some(bg) = &self.global_bind_groups.tie_fold else {
            return;
        };
        kernels.dispatch_transpose_add(
            encoder,
            "Tied LM Head dEmbedding",
            bg,
            self.config.hidden_dim as u32,
            self.config.vocab_size as u32,
        );
        encoder.clear_buffer(&self.lm_head.grad.buffer, 0, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::ModelConfig;
    use crate::rng;
    use wgpu::CommandEncoderDescriptor;

    /// The seeded stream decides both the weights and the basis, so two calls here build the
    /// same model — which is what the rank-0 comparison below rests on.
    fn build(engine: &VulkanEngine, kernels: &KernelRegistry) -> PolarisTransformer {
        rng::seed(11);
        PolarisTransformer::new(engine, kernels, ModelConfig::new(32, 32, 64, 1, 2, 9), 3).unwrap()
    }

    /// `P · Pᵀ · g` for a row-major `[rows, cols]` matrix, in f64: the tensor the pair of GEMMs
    /// in `SubspaceParam::apply` is supposed to produce.
    fn project(basis: &[f32], rank: usize, rows: usize, cols: usize, g: &[f32]) -> Vec<f64> {
        let mut out = vec![0.0f64; rows * cols];
        for j in 0..cols {
            let mut reduced = vec![0.0f64; rank];
            for i in 0..rank {
                let mut sum = 0.0f64;
                for a in 0..rows {
                    sum += basis[i * rows + a] as f64 * g[a * cols + j] as f64;
                }
                reduced[i] = sum;
            }
            for a in 0..rows {
                let mut sum = 0.0f64;
                for i in 0..rank {
                    sum += basis[i * rows + a] as f64 * reduced[i];
                }
                out[a * cols + j] = sum;
            }
        }
        out
    }

    fn norm(v: &[f64]) -> f64 {
        v.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    fn max_abs(v: &[f64]) -> f64 {
        v.iter().fold(0.0f64, |m, &x| m.max(x.abs()))
    }

    /// Elementwise comparison against a scale, not a per-element ratio: the reference has
    /// entries near zero by construction and a relative tolerance there measures nothing.
    fn assert_close(what: &str, got: &[f32], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        let scale = max_abs(want).max(1e-6);
        let worst = got
            .iter()
            .zip(want)
            .map(|(&g, &w)| (g as f64 - w).abs())
            .fold(0.0f64, f64::max);
        assert!(worst <= tol * scale, "{what}: max abs error {worst:e}, scale {scale:e}");
    }

    /// One optimizer step over a known raw gradient, and the two facts that define the feature:
    /// the tensor AdamW reads is exactly `P · Pᵀ · g`, and the weight moved by AdamW's formula
    /// applied to *that* tensor rather than to the raw one.
    ///
    /// The constraint is asserted on the gradient and not on the step. AdamW divides the first
    /// moment element by element by `sqrt(v̂)`, so the update leaves the span of `P` as soon as
    /// the second moment is not uniform — `P · Pᵀ · Δw = Δw` is false for the real optimizer, and
    /// the last check in this test states how far from the span the step lands.
    #[test]
    fn the_gradient_the_optimizer_reads_is_the_projection_of_the_raw_one() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let (rows, cols) = (32usize, 32usize);

        let mut model = build(&engine, &kernels);
        assert_eq!(model.configure_subspace(&engine, &kernels, 8), 8);
        let rank = model.subspace.as_ref().unwrap().rank;
        // Build order inside `configure_subspace`: qkv, o, gate_up, down per layer.
        let basis = model.subspace.as_ref().unwrap().param(1).basis_host().to_vec();
        assert_eq!(basis.len(), rank * rows);

        let raw: Vec<f32> = (0..rows * cols).map(|_| rng::next_f32() * 2.0 - 1.0).collect();
        engine.write_buffer(&model.layers[0].w_o.grad, &raw);

        let mut encoder = engine
            .device
            .create_command_encoder(&CommandEncoderDescriptor { label: None });
        // No decay and no clip: decay moves the weight along a direction the subspace does not
        // cover, and clipping only rescales the vector the projection already produced.
        model.step_optimizer(&engine, &kernels, &mut encoder, 1e-3, 0.0, 0.0, None, 1);
        engine.queue.submit(std::iter::once(encoder.finish()));

        let used = pollster::block_on(engine.read_buffer(&model.layers[0].w_o.grad)).unwrap();
        let expected = project(&basis, rank, rows, cols, &raw);
        assert_close("projected gradient", &used, &expected, 1e-5);
        // The same statement in the operator's terms: the projection is idempotent on what the
        // optimizer read, i.e. that tensor is already in the span of `P`.
        let reprojected = project(&basis, rank, rows, cols, &used);
        assert_close("projection idempotent", &used, &reprojected, 1e-5);

        // The projection must actually have changed the gradient, or the check above would also
        // hold for a `P` of full rank.
        let raw64: Vec<f64> = raw.iter().map(|&v| v as f64).collect();
        let residual = (0..rows * cols)
            .map(|i| (used[i] as f64 - raw64[i]).powi(2))
            .sum::<f64>()
            .sqrt()
            / norm(&raw64);
        assert!(residual > 0.5, "rank {rank} of {rows} kept {residual:.3} of the raw gradient");

        // AdamW at step 1 from zero moments: Δw = -lr · g/(|g| + eps), and w_o starts at zero,
        // so the weight itself is the step.
        let w = pollster::block_on(engine.read_buffer(&model.layers[0].w_o.val)).unwrap();
        let lr = 1e-3f64;
        let eps = model.optim.eps as f64;
        let adamw: Vec<f64> = used.iter().map(|&g| -lr * g as f64 / (g.abs() as f64 + eps)).collect();
        assert_close("AdamW step on the projected gradient", &w, &adamw, 1e-4);

        // And here is the part the constraint does not reach: the step is not in the span.
        let step = project(&basis, rank, rows, cols, &w);
        let w64: Vec<f64> = w.iter().map(|&v| v as f64).collect();
        let off_span = norm(&(0..rows * cols).map(|i| step[i] - w64[i]).collect::<Vec<f64>>()) / norm(&w64);
        assert!(
            off_span > 0.3,
            "the step landed {off_span:.3} outside the span; the elementwise rescaling is \
             expected to take it there, so this assertion is what keeps the test honest"
        );
    }

    /// `--subspace-rank 0` has to be the model it was before the feature existed: same graph,
    /// same dispatch order, bit-identical weights after an update with decay on.
    ///
    /// Clipping is off here on purpose. `grad_sq` is an atomic float reduction whose summation
    /// order the driver decides, so its last bits move under load; a clipped step would compare
    /// that noise instead of the graph, and the two arms of the A/B above inherit the same noise
    /// whether the feature is on or not.
    #[test]
    fn rank_zero_is_bit_identical_to_no_subspace_at_all() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();

        let mut off = build(&engine, &kernels);
        assert_eq!(off.configure_subspace(&engine, &kernels, 0), 0);
        assert!(off.subspace.is_none());
        let mut plain = build(&engine, &kernels);
        assert!(plain.subspace.is_none());

        // A deterministic gradient on the two matrices with different shapes.
        let gradient = |n: usize| -> Vec<f32> {
            (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect()
        };
        let (o, qkv) = (gradient(32 * 32), gradient(32 * 96));
        for model in [&mut off, &mut plain] {
            engine.write_buffer(&model.layers[0].w_o.grad, &o);
            engine.write_buffer(&model.layers[0].w_qkv.grad, &qkv);
        }

        for model in [&mut off, &mut plain] {
            let mut encoder = engine
                .device
                .create_command_encoder(&CommandEncoderDescriptor { label: None });
            model.step_optimizer(&engine, &kernels, &mut encoder, 1e-3, 0.1, 0.0, None, 3);
            engine.queue.submit(std::iter::once(encoder.finish()));
        }

        let pairs = [
            (&off.layers[0].w_o.val, &plain.layers[0].w_o.val),
            (&off.layers[0].w_qkv.val, &plain.layers[0].w_qkv.val),
        ];
        for (i, (a, b)) in pairs.iter().enumerate() {
            let a = pollster::block_on(engine.read_buffer(a)).unwrap();
            let b = pollster::block_on(engine.read_buffer(b)).unwrap();
            let a: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
            let b: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
            assert_eq!(a, b, "matrix {i} differs between rank 0 and no subspace at all");
        }
    }
}
