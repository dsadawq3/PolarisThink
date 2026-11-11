use super::model::PolarisTransformer;
use crate::kernels::{KernelRegistry, RMSNORM_BWD_ROWS, SQNORM_GROUPS};
use wgpu::CommandEncoder;

impl PolarisTransformer {
    /// Forward depth mixing: mix[l] += alpha[l][j] * X_j for every earlier output
    /// (j == 0 is the embedding, j == l is the previous block). One pass per source.
    fn dispatch_mix_forward(&self, kernels: &KernelRegistry, encoder: &mut CommandEncoder, l: usize) {
        let vec4 = ((self.batch_size * self.config.seq_len * self.config.hidden_dim) / 4) as usize;
        let mut pass = kernels.begin_pass(encoder, "Depth Mix Forward");
        pass.set_pipeline(&kernels.mix_axpby_pipeline);
        for bg in &self.mix_fwd_bg[l] {
            pass.set_bind_group(0, bg, &[]);
            crate::kernels::dispatch_1d_safe(&mut pass, vec4);
        }
    }

    /// Backward depth mixing: dX_j += alpha[l][j] * d_mix[l] and, in the same pass,
    /// d_alpha[l][j] += <d_mix[l], X_j>. Fixed small grid, the kernel strides over the tensor.
    fn dispatch_mix_backward(&self, kernels: &KernelRegistry, encoder: &mut CommandEncoder, l: usize) {
        let mut pass = kernels.begin_pass(encoder, "Depth Mix Backward");
        pass.set_pipeline(&kernels.mix_dot_pipeline);
        for bg in &self.mix_bwd_bg[l] {
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(SQNORM_GROUPS, 1, 1);
        }
    }

    /// Full GPU Forward and Backward Pass:
    /// Executes pre-baked pipeline graphs with ZERO CPU memory allocations!
    /// Full forward and backward for one batch, clearing gradients first.
    pub fn forward_backward(&mut self, kernels: &KernelRegistry, encoder: &mut CommandEncoder) {
        self.forward_backward_accum(kernels, encoder, true);
    }

    /// One micro-batch of forward+backward. `clear_grads` zeroes every gradient and
    /// accumulator first, so a run of micro-batches accumulates into the same buffers and
    /// the optimizer steps once for the whole group.
    pub fn forward_backward_accum(
        &mut self,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
        clear_grads: bool,
    ) {
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        let d = self.config.hidden_dim as u32;
        let inter = self.config.intermediate_dim as u32;
        let vocab = self.config.vocab_size as u32;
        let seq = self.config.seq_len as u32;
        let heads = self.config.num_heads as u32;
        let head_d = self.config.head_dim as u32;

        // 1. Clear loss scalar and parameter gradients via direct hardware DMA fill
        if clear_grads {
        encoder.clear_buffer(&self.loss_scalar.buffer, 0, None);
        encoder.clear_buffer(&self.embed.grad.buffer, 0, None);
        for l in 0..self.config.num_layers {
            encoder.clear_buffer(&self.layers[l].attn_norm.grad.buffer, 0, None);
            encoder.clear_buffer(&self.layers[l].w_qkv.grad.buffer, 0, None);
            encoder.clear_buffer(&self.layers[l].w_o.grad.buffer, 0, None);
            encoder.clear_buffer(&self.layers[l].mlp_norm.grad.buffer, 0, None);
            encoder.clear_buffer(&self.layers[l].w_gate_up.grad.buffer, 0, None);
            encoder.clear_buffer(&self.layers[l].w_down.grad.buffer, 0, None);
        }
        encoder.clear_buffer(&self.final_norm.grad.buffer, 0, None);
        encoder.clear_buffer(&self.lm_head.grad.buffer, 0, None);

        // The depth-mixed inputs, their gradients and the per-source gradient buffers are
        // pure accumulators, so they all start every step at zero.
        encoder.clear_buffer(&self.alpha.grad.buffer, 0, None);
        encoder.clear_buffer(&self.d_x.buffer, 0, None);
        for l in 0..self.config.num_layers {
            encoder.clear_buffer(&self.mix[l].buffer, 0, None);
            encoder.clear_buffer(&self.d_mix[l].buffer, 0, None);
            encoder.clear_buffer(&self.layer_acts[l].d_mlp_down.buffer, 0, None);
        }
        }

        // ==========================================
        // 2. FORWARD PASS
        // ==========================================

        // Token Embedding lookup: input_buf -> x_embed (128-bit vec4 memory bursts)
        kernels.dispatch_prebaked_1d(
            encoder,
            "Embedding Forward",
            &kernels.embedding_forward_pipeline,
            &self.global_bind_groups.embed_fwd,
            ((b_s * d) / 4) as usize,
        );

        // Transformer Layer Blocks
        for l in 0..self.config.num_layers {
            let bg = &self.layer_bind_groups[l];

            // Build the mixed input of this block from every earlier output
            self.dispatch_mix_forward(kernels, encoder, l);

            // Attention Pre-Norm
            kernels.dispatch_prebaked(
                encoder,
                "RMSNorm 1 Forward",
                &kernels.rmsnorm_forward_pipeline,
                &bg.norm1_fwd,
                (b_s, 1, 1),
            );

            // Fused QKV Projection: [b_s, d] x [d, 3*d] -> [b_s, 3*d]
            kernels.dispatch_gemm_forward(encoder, "QKV Projection Forward", &bg.qkv_fwd, b_s, d, 3 * d);

            // In-place RoPE on Q and K slices inside QKV
            kernels.dispatch_prebaked_1d(
                encoder,
                "RoPE Forward",
                &kernels.rope_pipeline,
                &bg.rope_fwd,
                ((head_d / 2) * heads * b_s) as usize,
            );

            if self.config.qk_norm {
                kernels.dispatch_prebaked(
                    encoder,
                    "QK-Norm Forward",
                    &kernels.qk_norm_forward_pipeline,
                    &bg.qk_norm_fwd,
                    (b_s, heads, 1),
                );
            }

            // Causal Self Attention (In-LDS Softmax + context accumulation)
            kernels.dispatch_prebaked(
                encoder,
                "Causal Attention Forward",
                &kernels.attn_forward_pipeline,
                &bg.attn_fwd,
                (seq.div_ceil(64), (self.batch_size * self.config.num_heads) as u32, 1),
            );

            // Attention Out projection: [b_s, d] x [d, d] -> [b_s, d]
            kernels.dispatch_gemm_forward(encoder, "Attn Out Forward", &bg.out_fwd, b_s, d, d);

            // Residual connection 1: attn_proj += cur_x (128-bit vec4)
            kernels.dispatch_prebaked_1d(
                encoder,
                "Residual 1 Forward",
                &kernels.add_tensors_pipeline,
                &bg.residual1_fwd,
                ((b_s * d) / 4) as usize,
            );

            // MLP Pre-Norm
            kernels.dispatch_prebaked(
                encoder,
                "RMSNorm 2 Forward",
                &kernels.rmsnorm_forward_pipeline,
                &bg.norm2_fwd,
                (b_s, 1, 1),
            );

            // Fused Gate-Up Projection: [b_s, d] x [d, 2*inter] -> [b_s, 2*inter]
            kernels.dispatch_gemm_forward(encoder, "Gate-Up Forward", &bg.gate_up_fwd, b_s, d, 2 * inter);

            // Fused SwiGLU Activation: gate_up -> swiglu_out (128-bit vec4)
            kernels.dispatch_prebaked_1d(
                encoder,
                "SwiGLU Forward",
                &kernels.swiglu_forward_pipeline,
                &bg.swiglu_fwd,
                ((b_s * inter) / 4) as usize,
            );

            // Down Projection: [b_s, inter] x [inter, d] -> [b_s, d]
            kernels.dispatch_gemm_forward(encoder, "Down Forward", &bg.down_fwd, b_s, inter, d);

            // Residual connection 2: mlp_down += attn_proj (128-bit vec4)
            kernels.dispatch_prebaked_1d(
                encoder,
                "Residual 2 Forward",
                &kernels.add_tensors_pipeline,
                &bg.residual2_fwd,
                ((b_s * d) / 4) as usize,
            );
        }

        // Final RMSNorm
        kernels.dispatch_prebaked(
            encoder,
            "Final RMSNorm Forward",
            &kernels.rmsnorm_forward_pipeline,
            &self.global_bind_groups.final_norm_fwd,
            (b_s, 1, 1),
        );

        // LM Head Projection: [b_s, d] x [d, vocab] -> [b_s, vocab]
        kernels.dispatch_gemm_forward(
            encoder,
            "LM Head Forward",
            &self.global_bind_groups.lm_head_fwd,
            b_s,
            d,
            vocab,
        );

        // Fused Cross-Entropy Loss & Softmax Backprop Gradient d_logits
        kernels.dispatch_prebaked(
            encoder,
            "CrossEntropy Forward/Backward",
            &kernels.cross_entropy_forward_backward_pipeline,
            &self.global_bind_groups.cross_entropy,
            (b_s, 1, 1),
        );

        // ==========================================
        // 3. BACKWARD PASS (AUTOGRAD REVERSE GRAPH)
        // ==========================================

        // LM Head backward:
        // d_lm_head = x_final_norm^T x d_logits
        kernels.dispatch_gemm_backward_b(
            encoder,
            "LM Head Backward dB",
            &self.global_bind_groups.lm_head_bwd_b,
            b_s,
            d,
            vocab,
        );

        // d_x = d_logits x lm_head^T
        kernels.dispatch_gemm_backward_a(
            encoder,
            "LM Head Backward dA",
            &self.global_bind_groups.lm_head_bwd_a,
            b_s,
            d,
            vocab,
        );

        // Final RMSNorm backward, then sum the per-group dgamma partials
        let norm_groups = b_s.div_ceil(RMSNORM_BWD_ROWS as u32);
        kernels.dispatch_prebaked(
            encoder,
            "Final RMSNorm Backward",
            &kernels.rmsnorm_backward_pipeline,
            &self.global_bind_groups.final_norm_bwd,
            (norm_groups, 1, 1),
        );
        kernels.dispatch_prebaked(encoder, "RMSNorm dGamma Sum", &kernels.column_sum_pipeline, &self.global_bind_groups.final_norm_gamma_sum, (d.div_ceil(64), 1, 1));

        // Backprop through Transformer layers in reverse order
        for l in (0..self.config.num_layers).rev() {
            let bg = &self.layer_bind_groups[l];

            // MLP Down projection backward:
            // d_w_down = swiglu_out^T x d_mlp_down
            kernels.dispatch_gemm_backward_b(encoder, "Down Backward dB", &bg.down_bwd_b, b_s, inter, d);

            // d_swiglu = d_mlp_down x w_down^T
            kernels.dispatch_gemm_backward_a(encoder, "Down Backward dA", &bg.down_bwd_a, b_s, inter, d);

            // Fused SwiGLU activation backward (128-bit vec4)
            kernels.dispatch_prebaked_1d(
                encoder,
                "SwiGLU Backward",
                &kernels.swiglu_backward_pipeline,
                &bg.swiglu_bwd,
                ((b_s * inter) / 4) as usize,
            );

            // Fused Gate-Up projection backward:
            // d_w_gate_up = norm2_out^T x d_gate_up
            kernels.dispatch_gemm_backward_b(encoder, "Gate-Up Backward dB", &bg.gate_up_bwd_b, b_s, d, 2 * inter);

            // d_norm2_out = d_gate_up x w_gate_up^T
            kernels.dispatch_gemm_backward_a(encoder, "Gate-Up Backward dA", &bg.gate_up_bwd_a, b_s, d, 2 * inter);

            // MLP Norm backward
            kernels.dispatch_prebaked(
                encoder,
                "RMSNorm 2 Backward",
                &kernels.rmsnorm_backward_pipeline,
                &bg.norm2_bwd,
                (norm_groups, 1, 1),
            );
            kernels.dispatch_prebaked(encoder, "RMSNorm dGamma Sum", &kernels.column_sum_pipeline, &bg.norm2_gamma_sum, (d.div_ceil(64), 1, 1));

            // Residual connection from down proj: d_attn_proj += d_mlp_down (128-bit vec4)
            kernels.dispatch_prebaked_1d(
                encoder,
                "Residual 2 Backward",
                &kernels.add_tensors_pipeline,
                &bg.residual_bwd2,
                ((b_s * d) / 4) as usize,
            );

            // Attention out proj backward:
            // d_w_o = attn_context^T x d_attn_proj
            kernels.dispatch_gemm_backward_b(encoder, "Attn Out Backward dB", &bg.out_bwd_b, b_s, d, d);

            // d_attn_context = d_attn_proj x w_o^T
            kernels.dispatch_gemm_backward_a(encoder, "Attn Out Backward dA", &bg.out_bwd_a, b_s, d, d);

            // Flash attention backward: dQ per query row, dK and dV per key row
            let attn_grid = (seq.div_ceil(64), (self.batch_size * self.config.num_heads) as u32, 1);
            kernels.dispatch_prebaked(encoder, "Attention Backward dQ", &kernels.attn_backward_dq_pipeline, &bg.attn_bwd_q, attn_grid);
            kernels.dispatch_prebaked(encoder, "Attention Backward dK", &kernels.attn_backward_dk_pipeline, &bg.attn_bwd_k, attn_grid);
            kernels.dispatch_prebaked(encoder, "Attention Backward dV", &kernels.attn_backward_dv_pipeline, &bg.attn_bwd_v, attn_grid);

            // QK-Norm backward in-place on d_qkv (undo the norm before undoing RoPE)
            if self.config.qk_norm {
                kernels.dispatch_prebaked(
                    encoder,
                    "QK-Norm Backward",
                    &kernels.qk_norm_backward_pipeline,
                    &bg.qk_norm_bwd,
                    (b_s, heads, 1),
                );
            }

            // RoPE backward in-place on d_qkv
            kernels.dispatch_prebaked_1d(
                encoder,
                "RoPE Backward",
                &kernels.rope_pipeline,
                &bg.rope_bwd,
                ((head_d / 2) * heads * b_s) as usize,
            );

            // Fused QKV proj backward:
            // d_w_qkv = norm1_out^T x d_qkv
            kernels.dispatch_gemm_backward_b(encoder, "QKV Backward dB", &bg.qkv_bwd_b, b_s, d, 3 * d);

            // d_norm1_out = d_qkv x w_qkv^T
            kernels.dispatch_gemm_backward_a(encoder, "QKV Backward dA", &bg.qkv_bwd_a, b_s, d, 3 * d);

            // Attention Norm backward: backpropagates into prev_d_x
            kernels.dispatch_prebaked(
                encoder,
                "RMSNorm 1 Backward",
                &kernels.rmsnorm_backward_pipeline,
                &bg.norm1_bwd,
                (norm_groups, 1, 1),
            );
            kernels.dispatch_prebaked(encoder, "RMSNorm dGamma Sum", &kernels.column_sum_pipeline, &bg.norm1_gamma_sum, (d.div_ceil(64), 1, 1));

            // Residual connection from attention: prev_d_x += d_attn_proj (128-bit vec4)
            kernels.dispatch_prebaked_1d(
                encoder,
                "Residual 1 Backward",
                &kernels.add_tensors_pipeline,
                &bg.residual_bwd1,
                ((b_s * d) / 4) as usize,
            );

            // Distribute this block's input gradient to every source it was mixed from
            self.dispatch_mix_backward(kernels, encoder, l);
        }

        // Embedding backward: scatter gradients from d_x into embed.grad
        kernels.dispatch_prebaked_1d(
            encoder,
            "Embedding Backward",
            &kernels.embedding_backward_pipeline,
            &self.global_bind_groups.embed_bwd,
            (b_s * d) as usize,
        );
    }
    /// Fast forward-only pass for real-time text inference on RX 580 (zero autograd overhead)
    pub fn forward_only(
        &mut self,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
    ) {
        self.forward_pass(kernels, encoder);
    }

    /// Forward pass plus the fused cross-entropy: writes `loss_scalar` and `d_logits` but
    /// never runs the backward. This is what held-out evaluation needs, at half the cost
    /// of `forward_backward`.
    pub fn loss_only(&mut self, kernels: &KernelRegistry, encoder: &mut CommandEncoder) {
        self.forward_pass(kernels, encoder);
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        kernels.dispatch_prebaked(
            encoder,
            "CrossEntropy Forward/Backward",
            &kernels.cross_entropy_forward_backward_pipeline,
            &self.global_bind_groups.cross_entropy,
            (b_s, 1, 1),
        );
    }

    /// The shared forward body of `forward_only` and `loss_only`.
    fn forward_pass(&mut self, kernels: &KernelRegistry, encoder: &mut CommandEncoder) {
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        let d = self.config.hidden_dim as u32;
        let inter = self.config.intermediate_dim as u32;
        let vocab = self.config.vocab_size as u32;
        let seq = self.config.seq_len as u32;
        let heads = self.config.num_heads as u32;
        let head_d = self.config.head_dim as u32;

        // Embedding Forward
        kernels.dispatch_prebaked_1d(
            encoder,
            "Embedding Forward",
            &kernels.embedding_forward_pipeline,
            &self.global_bind_groups.embed_fwd,
            ((b_s * d) / 4) as usize,
        );

        // Transformer Layer Blocks
        for l in 0..self.config.num_layers {
            let bg = &self.layer_bind_groups[l];

            self.dispatch_mix_forward(kernels, encoder, l);

            kernels.dispatch_prebaked(
                encoder,
                "RMSNorm 1 Forward",
                &kernels.rmsnorm_forward_pipeline,
                &bg.norm1_fwd,
                (b_s, 1, 1),
            );

            kernels.dispatch_gemm_forward(encoder, "QKV Projection Forward", &bg.qkv_fwd, b_s, d, 3 * d);

            kernels.dispatch_prebaked_1d(
                encoder,
                "RoPE Forward",
                &kernels.rope_pipeline,
                &bg.rope_fwd,
                ((head_d / 2) * heads * b_s) as usize,
            );

            if self.config.qk_norm {
                kernels.dispatch_prebaked(
                    encoder,
                    "QK-Norm Forward",
                    &kernels.qk_norm_forward_pipeline,
                    &bg.qk_norm_fwd,
                    (b_s, heads, 1),
                );
            }

            kernels.dispatch_prebaked(
                encoder,
                "Causal Attention Forward",
                &kernels.attn_forward_pipeline,
                &bg.attn_fwd,
                (seq.div_ceil(64), (self.batch_size * self.config.num_heads) as u32, 1),
            );

            kernels.dispatch_gemm_forward(encoder, "Attn Out Forward", &bg.out_fwd, b_s, d, d);

            kernels.dispatch_prebaked_1d(
                encoder,
                "Residual 1 Forward",
                &kernels.add_tensors_pipeline,
                &bg.residual1_fwd,
                ((b_s * d) / 4) as usize,
            );

            kernels.dispatch_prebaked(
                encoder,
                "RMSNorm 2 Forward",
                &kernels.rmsnorm_forward_pipeline,
                &bg.norm2_fwd,
                (b_s, 1, 1),
            );

            kernels.dispatch_gemm_forward(encoder, "Gate-Up Forward", &bg.gate_up_fwd, b_s, d, 2 * inter);

            kernels.dispatch_prebaked_1d(
                encoder,
                "SwiGLU Forward",
                &kernels.swiglu_forward_pipeline,
                &bg.swiglu_fwd,
                ((b_s * inter) / 4) as usize,
            );

            kernels.dispatch_gemm_forward(encoder, "Down Forward", &bg.down_fwd, b_s, inter, d);

            kernels.dispatch_prebaked_1d(
                encoder,
                "Residual 2 Forward",
                &kernels.add_tensors_pipeline,
                &bg.residual2_fwd,
                ((b_s * d) / 4) as usize,
            );
        }

        // Final RMSNorm
        kernels.dispatch_prebaked(
            encoder,
            "Final RMSNorm Forward",
            &kernels.rmsnorm_forward_pipeline,
            &self.global_bind_groups.final_norm_fwd,
            (b_s, 1, 1),
        );

        // LM Head Projection -> logits
        kernels.dispatch_gemm_forward(
            encoder,
            "LM Head Forward",
            &self.global_bind_groups.lm_head_fwd,
            b_s,
            d,
            vocab,
        );
    }
}
