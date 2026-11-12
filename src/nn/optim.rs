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
        out.push((&self.final_norm, 0.0, false));
        // A tied head is `transpose(embed)`, refreshed after every update: giving it its own AdamW
        // state would train a copy that is thrown away before the next forward, and clip its
        // gradient twice once the fold has put it on the embedding.
        if !self.config.tie_embeddings {
            out.push((&self.lm_head, 1.0, false));
        }
        out
    }

    /// Global-norm gradient clipping (max_grad_norm <= 0 disables it), then AdamW for every
    /// parameter, or, with `muon_lr`, Muon for the hidden matrices and AdamW for the rest.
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
