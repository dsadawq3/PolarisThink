use super::model::{PassBindGroups, PolarisTransformer};
use crate::kernels::{KernelRegistry, RMSNORM_BWD_ROWS, SQNORM_GROUPS};
use wgpu::CommandEncoder;

/// The dispatch graph of one step. Every node below is a pre-baked bind group from
/// `builder.rs`; nothing in this file allocates or compiles.
///
/// # Forward (`forward_pass`, shared by training, `loss_only` and `forward_only`)
///
/// `embed` then, per layer: `mix[l] += sum_j alpha[l][j] * X_j`, then the block. A block is
/// applied `loop_count` times with the same weights; between two applications the loop's
/// boundary runs (`pass_boundary_forward`): a parameter-free RMSNorm on the previous state, then
/// `z = w*e + (1-w)*h`, then the next application with `x += alpha * f(x)` in both residual
/// adds. At `loop_count = 1` not one loop node is dispatched and the stream is the dense chain.
/// Then `final_norm`, `lm_head`, `logits`.
///
/// On a model that trains the mixing scalars (`train_depth_mix`) and with the fused kernel
/// enabled (`POLARIS_MIX_NORM`, see `MIX_NORM_FUSED_DEFAULT`), the mix and the block's first
/// RMSNorm become one dispatch (`dispatch_mix_norm_forward`): it accumulates the weighted
/// sources, writes `mix[l]` once and produces the norm's output and rsqrt directly, so the
/// unfused pair's 21 dispatches become 6. The dense graph never runs it — at identity alpha its
/// command stream is pinned byte for byte to the plain residual chain, mix passes included.
///
/// A block's residual add writes into the projection output itself (`attn_proj`, `mlp_down`),
/// so `X_l` is `mlp_down` of layer `l` and the residual stream the next block sees is the
/// depth mix, not a dedicated buffer. A gated pass keeps the raw projection in its own buffer
/// instead, because the gate's gradient is the dot product with it.
///
/// # Loss
///
/// `dispatch_cross_entropy` reads `logits` and `targets`, adds into `loss_scalar` and writes
/// `d_logits`. Training and held-out evaluation share it. The per-pass probe at the end of the
/// backward reuses it once per pass of the last block with its own scalar, which is how a run
/// reports that pass 3 is doing worse than pass 1 while the LM loss looks fine.
///
/// # Backward (`forward_backward_accum`), the forward in reverse
///
/// LM head `dB`/`dA`, final norm, then per layer in reverse, and inside a layer per pass in
/// reverse: `down` `dB`/`dA`, `swiglu`, `gate_up` `dB`/`dA`, `rmsnorm2`, residual, the gate
/// reductions and the scaled copies when the pass is gated, `out` `dB`/`dA`, attention `dQ` then
/// `dK`+`dV` (one fused pass at a head width narrow enough to keep its four register rows off the
/// occupancy cliff; the pair above that — see the comment at the dispatch), `qk_norm` and `rope`
/// in place on `d_qkv`, `qkv` `dB`/`dA`, `rmsnorm1`, residual, then the pass boundary backwards
/// (`pass_boundary_backward`): the injection's three gradients, then the boundary norm's.
/// Finally the depth-mix scatter and the embedding scatter.
///
/// Nothing is truncated: the passes run in reverse and the block's weight gradients are summed
/// over all of them, the highest pass storing and every later one adding through the shared
/// `dB` scratch. `loop_gate_finalize` turns the raw `dL/dalpha` sums into `dL/dtheta`.
///
/// # What a micro-batch clears, and what an optimizer step clears
///
/// The two classes of accumulator are cleared in different places, on purpose:
///
/// - **Per micro-batch, forward accumulators**, cleared by `forward_pass`: `mix[l]`. A block
///   input is built by `+=` from every earlier stream, so it has to start at zero for every
///   forward. Clearing it with the gradients would let the second micro-batch of a group read
///   the first one's activations, and would leak held-out evaluation into the next step.
///   The fused mix+norm path is the exception: its kernel stores every element of `mix[l]`
///   instead of accumulating, so that path clears nothing.
/// - **Per optimizer step, gradient accumulators**, cleared by `clear_gradients` when
///   `clear_grads` is set: every parameter gradient, `alpha.grad`, `d_x` (the embedding
///   gradient, accumulated by the depth-mix scatter), `d_mix[l]`,
///   `layer_acts[l].d_mlp_down` (which receives the LM head gradient through the final norm
///   backward), the loop's raw gate gradient and the per-pass loss scalars. They sum over every
///   micro-batch of a group, so a group runs this once.
///
/// `loss_scalar` belongs to the second class; `loss_only` zeroes it itself because evaluation
/// never runs the training prologue.
impl PolarisTransformer {
    /// Profiler label of the fused forward depth mix + RMSNorm 1. New label: `src/cmd/explain.rs`
    /// lists the step's pass labels and needs this name added when the fusion is landed.
    const MIX_NORM_FWD_LABEL: &'static str = "Depth Mix + Norm1 Forward";

    /// Forward depth mixing: mix[l] += alpha[l][j] * X_j for every earlier output
    /// (j == 0 is the embedding, j == l is the previous block). One pass per source.
    ///
    /// The row may carry one more bind group after the per-source prefix, the fused mix+norm
    /// one (`prebake_mix`); the prefix is what this dispatches.
    fn dispatch_mix_forward(&self, kernels: &KernelRegistry, encoder: &mut CommandEncoder, l: usize) {
        let vec4 = ((self.batch_size * self.config.seq_len * self.config.hidden_dim) / 4) as usize;
        let mut pass = kernels.begin_pass(encoder, "Depth Mix Forward");
        pass.set_pipeline(&kernels.mix_axpby_pipeline);
        for bg in self.mix_fwd_bg[l].iter().take(l + 1) {
            pass.set_bind_group(0, bg, &[]);
            crate::kernels::dispatch_1d_safe(&mut pass, vec4);
        }
    }

    /// Forward depth mixing fused with the block's first RMSNorm: one dispatch accumulates the
    /// weighted sources, writes `mix[l]` once and produces `norm1_out` and its rsqrt directly.
    /// The bind group is the fused one `prebake_mix` appended to the layer's row, and the grid
    /// is one 64-lane workgroup per row like the norm it replaces. The backward is untouched by
    /// this fusion: `MIX_DOT_WGSL` reads `d_mix[l]` and the sources, not `mix[l]`.
    fn dispatch_mix_norm_forward(&self, kernels: &KernelRegistry, encoder: &mut CommandEncoder, l: usize) {
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        let pipeline = kernels
            .mix_norm_pipeline_for(l + 1)
            .expect("the fused bind group is only baked where this answers a pipeline");
        let bg = self.mix_fwd_bg[l]
            .last()
            .expect("the fused row always ends with the fused bind group");
        let mut pass = kernels.begin_pass(encoder, Self::MIX_NORM_FWD_LABEL);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(b_s, 1, 1);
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

    /// The x0 shortcut's backward: the two gradient dots against the untouched source and the
    /// embedding, the `l1` scatter into the embedding gradient, then the in-place `l0` factor
    /// that turns the block-input gradient into the source gradient. Everything downstream of
    /// it (the pass boundary on a later pass, the depth-mix scatter on the first) reads the
    /// scaled gradient, which is the chain rule through the blend.
    fn dispatch_x0_backward(
        &self,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
        x0: &super::model::X0Nodes,
    ) {
        let vec4 = ((self.batch_size * self.config.seq_len * self.config.hidden_dim) / 4) as usize;
        kernels.dispatch_prebaked(encoder, "X0 dL/dl0", &kernels.recipe_dot_pipeline, &x0.dot0, (SQNORM_GROUPS, 1, 1));
        kernels.dispatch_prebaked(encoder, "X0 dL/dl1", &kernels.recipe_dot_pipeline, &x0.dot1, (SQNORM_GROUPS, 1, 1));
        kernels.dispatch_prebaked_1d(encoder, "X0 dEmbedding", &kernels.mix_axpby_pipeline, &x0.dx_add, vec4);
        kernels.dispatch_prebaked_1d(encoder, "X0 l0 Factor", &kernels.recipe_scale_pipeline, &x0.scale, vec4);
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
        let vocab = self.config.vocab_size as u32;

        // The optimizer-step prologue: gradients and every accumulator that sums across the
        // micro-batches of this group go to zero once, before the first of them runs.
        // `forward_pass` clears the per-micro-batch accumulators itself (see `clear_gradients`).
        if clear_grads {
            self.clear_gradients(encoder);
        }

        self.forward_pass(kernels, encoder);

        self.dispatch_cross_entropy(kernels, encoder);

        // The softcap's chain rule, before the LM head reads the gradient: the cross-entropy
        // produced `dL/d(capped logits)` and the head was applied before the cap.
        if let Some(bg) = &self.global_bind_groups.softcap_backward {
            kernels.dispatch_prebaked_1d(
                encoder,
                "Logit Softcap Backward",
                &kernels.softcap_backward_pipeline,
                bg,
                ((b_s * vocab) / 4) as usize,
            );
        }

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
            kernels.rmsnorm_backward_pipeline_for(d as usize),
            &self.global_bind_groups.final_norm_bwd,
            (norm_groups, 1, 1),
        );
        kernels.dispatch_prebaked(encoder, "RMSNorm dGamma Sum", &kernels.column_sum_pipeline, &self.global_bind_groups.final_norm_gamma_sum, (d.div_ceil(64), 1, 1));

        // Backprop through Transformer layers in reverse order, and inside a block through its
        // passes in reverse: the pass boundary hands each pass's input gradient to the one below
        // it, so every pass contributes to the shared weights.
        for l in (0..self.config.num_layers).rev() {
            for p in (1..=self.loop_passes()).rev() {
                let nodes = &self.layer_bind_groups[l][p - 1];
                self.dispatch_block_backward(kernels, encoder, nodes);

                // The x0 backward reads the block-input gradient the block's backward just
                // wrote and scales it in place; the pass boundary below (and, on the first
                // pass, the depth-mix scatter) must see the scaled gradient.
                if let Some(x0) = &nodes.x0 {
                    self.dispatch_x0_backward(kernels, encoder, x0);
                }

                if p > 1 {
                    self.dispatch_pass_boundary_backward(kernels, encoder, nodes);
                }
            }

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

        // The gates' chain rule, then the optional per-pass loss probe. Both are loop-only.
        if let Some(bg) = &self.global_bind_groups.loop_gate_finalize {
            let count = self.config.loop_scalar_count().max(1) as usize;
            kernels.dispatch_prebaked_1d(
                encoder,
                "Loop Gate Finalize",
                &kernels.loop_gate_finalize_pipeline,
                bg,
                count.div_ceil(64) * 64,
            );
        }
        if self.pass_loss_probe && !self.global_bind_groups.pass_loss.is_empty() {
            self.dispatch_pass_loss_probe(kernels, encoder);
        }
    }

    /// Zero the loss scalar, every parameter gradient and the depth-mix accumulators.
    /// A separate step because accumulated micro-batches run the rest of the graph without it.
    fn clear_gradients(&self, encoder: &mut CommandEncoder) {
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

        // Gradients, not activations: these are the backward accumulators that have to sum
        // over every micro-batch of the group. The depth-mixed inputs are forward
        // accumulators and are cleared by `forward_pass` instead, once per micro-batch.
        encoder.clear_buffer(&self.alpha.grad.buffer, 0, None);
        encoder.clear_buffer(&self.d_x.buffer, 0, None);
        for l in 0..self.config.num_layers {
            encoder.clear_buffer(&self.d_mix[l].buffer, 0, None);
            encoder.clear_buffer(&self.layer_acts[l].d_mlp_down.buffer, 0, None);
            for pass in &self.loop_passes[l] {
                encoder.clear_buffer(&pass.acts.d_mlp_down.buffer, 0, None);
            }
        }
        if let Some(raw) = &self.loop_gate_raw {
            encoder.clear_buffer(&raw.buffer, 0, None);
        }
        if let Some(recipe) = &self.recipe {
            encoder.clear_buffer(&recipe.grad.buffer, 0, None);
        }
        for scalar in &self.pass_loss_scalar {
            encoder.clear_buffer(&scalar.buffer, 0, None);
        }
    }

    /// The fused cross-entropy both trainings and evaluation need: softmax, the loss
    /// contribution into `loss_scalar` and the gradient into `d_logits`.
    fn dispatch_cross_entropy(&self, kernels: &KernelRegistry, encoder: &mut CommandEncoder) {
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        kernels.dispatch_prebaked(
            encoder,
            "CrossEntropy Forward/Backward",
            kernels.cross_entropy_pipeline_for(self.config.vocab_size),
            &self.global_bind_groups.cross_entropy,
            (b_s, 1, 1),
        );
    }

    /// One final norm, LM head and cross-entropy per pass of the last block, each into its own
    /// loss scalar. Runs after the backward, where `d_logits` is dead.
    fn dispatch_pass_loss_probe(&self, kernels: &KernelRegistry, encoder: &mut CommandEncoder) {
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        let d = self.config.hidden_dim as u32;
        let vocab = self.config.vocab_size as u32;
        for (p, nodes) in self.global_bind_groups.pass_loss.iter().enumerate() {
            kernels.dispatch_prebaked(
                encoder,
                &format!("Pass {} Final RMSNorm", p + 1),
                &kernels.rmsnorm_forward_pipeline,
                &nodes.final_norm,
                (b_s, 1, 1),
            );
            kernels.dispatch_gemm_forward(encoder, &format!("Pass {} LM Head", p + 1), &nodes.lm_head, b_s, d, vocab);
            if let Some(bg) = &nodes.softcap {
                kernels.dispatch_prebaked_1d(
                    encoder,
                    &format!("Pass {} Logit Softcap", p + 1),
                    &kernels.softcap_forward_pipeline,
                    bg,
                    ((b_s * vocab) / 4) as usize,
                );
            }
            kernels.dispatch_prebaked(
                encoder,
                &format!("Pass {} CrossEntropy", p + 1),
                kernels.cross_entropy_pipeline_for(self.config.vocab_size),
                &nodes.cross_entropy,
                (b_s, 1, 1),
            );
        }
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
        // The cross-entropy kernel adds into the scalar, and evaluation does not run the
        // training prologue that clears it, so zero it here or every batch would report the
        // sum of this loss and whatever the previous forward pass left behind.
        encoder.clear_buffer(&self.loss_scalar.buffer, 0, None);
        self.forward_pass(kernels, encoder);
        self.dispatch_cross_entropy(kernels, encoder);
    }

    /// The one forward body: embedding, every block (applied `T` times), final norm, LM head.
    /// `forward_only`, `loss_only` and `forward_backward_accum` all run exactly this sequence.
    fn forward_pass(&mut self, kernels: &KernelRegistry, encoder: &mut CommandEncoder) {
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        let d = self.config.hidden_dim as u32;
        let vocab = self.config.vocab_size as u32;

        // The fused mix+norm replaces the per-source passes and the block's first norm, but only
        // on a model that trains the mixing scalars: at identity alpha the dense graph's command
        // stream is pinned byte for byte, mix passes included. Every layer has to be covered by
        // a compiled source count or the whole forward stays on the unfused path. The x0
        // shortcut sits between the mix and the block's first norm, which the fused kernel has
        // no slot for, so a shortcut run keeps the unfused pair the blend can live in.
        let fused_mix = self.config.train_depth_mix
            && !self.config.x0_shortcut
            && kernels.mix_norm_fused
            && self
                .mix_fwd_bg
                .iter()
                .enumerate()
                .all(|(l, row)| row.len() == l + 2);

        // The mixed input of a block is built by accumulating one term per source, so it has
        // to start at zero for every forward pass. Clearing it with the gradients would leave
        // the second micro-batch of an accumulation group reading the first one's activations
        // on top of its own, and would leak held-out evaluation into the next training step.
        // The fused kernel stores `mix[l]` whole instead of accumulating into it, so its rows
        // need no clear at all.
        if !fused_mix {
            for l in 0..self.config.num_layers {
                encoder.clear_buffer(&self.mix[l].buffer, 0, None);
            }
        }
        // Same class of accumulator, same timing: the value residual's scatter target collects
        // `(1 - lv) * d_v` over the applications of one backward and is read once at the end
        // of it, so the next micro-batch has to start from zero.
        if let Some(d_v_first) = &self.d_v_first {
            encoder.clear_buffer(&d_v_first.buffer, 0, None);
        }

        // Token Embedding lookup: input_buf -> x_embed (128-bit vec4 memory bursts)
        kernels.dispatch_prebaked_1d(
            encoder,
            "Embedding Forward",
            &kernels.embedding_forward_pipeline,
            &self.global_bind_groups.embed_fwd,
            ((b_s * d) / 4) as usize,
        );

        // Transformer Layer Blocks, each applied `T` times over the same weights
        for l in 0..self.config.num_layers {
            // Build the mixed input of this block from every earlier output
            if fused_mix {
                self.dispatch_mix_norm_forward(kernels, encoder, l);
            } else {
                self.dispatch_mix_forward(kernels, encoder, l);
            }

            // First application: the dense graph's own bind groups, untouched
            self.dispatch_block_forward(kernels, encoder, &self.layer_bind_groups[l][0], fused_mix);

            for p in 2..=self.loop_passes() {
                let nodes = &self.layer_bind_groups[l][p - 1];
                self.dispatch_pass_boundary_forward(kernels, encoder, nodes);
                self.dispatch_block_forward(kernels, encoder, nodes, false);
            }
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

        // The logit softcap, in place before the cross-entropy reads the head's output. On
        // the flag-off model nothing is dispatched here and the logits are the head's own.
        if let Some(bg) = &self.global_bind_groups.softcap_forward {
            kernels.dispatch_prebaked_1d(
                encoder,
                "Logit Softcap Forward",
                &kernels.softcap_forward_pipeline,
                bg,
                ((b_s * vocab) / 4) as usize,
            );
        }
    }

    /// One application of one block: the twelve nodes a dense model runs, with the gated
    /// residual substitutions when this pass has gates. `norm1_precomputed` skips the block's
    /// first norm: the fused depth-mix pass already wrote `norm1_out` and its rsqrt when it
    /// built this pass's input, which only happens on a layer's first pass.
    fn dispatch_block_forward(
        &self,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
        nodes: &PassBindGroups,
        norm1_precomputed: bool,
    ) {
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        let d = self.config.hidden_dim as u32;
        let inter = self.config.intermediate_dim as u32;
        let seq = self.config.seq_len as u32;
        let heads = self.config.num_heads as u32;
        let head_d = self.config.head_dim as u32;
        let bg = &nodes.block;

        // The x0 shortcut blends this application's input before the block's norm reads it;
        // the pre-blend stream stays where it was for the weight's gradient dot.
        if let Some(x0) = &nodes.x0 {
            kernels.dispatch_prebaked_1d(
                encoder,
                "X0 Shortcut Forward",
                &kernels.x0_blend_pipeline,
                &x0.fwd,
                ((b_s * d) / 4) as usize,
            );
        }

        // Attention Pre-Norm
        if !norm1_precomputed {
            kernels.dispatch_prebaked(encoder, "RMSNorm 1 Forward", &kernels.rmsnorm_forward_pipeline, &bg.norm1_fwd, (b_s, 1, 1));
        }

        // Fused QKV Projection: [b_s, d] x [d, 3*d] -> [b_s, 3*d]
        kernels.dispatch_gemm_forward(encoder, "QKV Projection Forward", &bg.qkv_fwd, b_s, d, 3 * d);

        // The value residual pulls this application's V slice towards the first application's,
        // in place, with the pre-blend values copied out for the weight's gradient. RoPE and
        // the QK-Norm never touch V, so the blend can sit anywhere between the projection and
        // the attention; it sits here, right after the write.
        if let Some(vr) = &nodes.vr {
            kernels.dispatch_prebaked_1d(
                encoder,
                "Value Residual Blend",
                &kernels.vr_blend_pipeline,
                &vr.fwd,
                ((b_s * d) / 4) as usize,
            );
        }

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
                kernels.qk_norm_forward_pipeline_for(self.config.head_dim),
                &bg.qk_norm_fwd,
                KernelRegistry::qk_norm_grid(b_s, heads, self.config.head_dim),
            );
        }

        // Causal Self Attention (In-LDS Softmax + context accumulation)
        kernels.dispatch_prebaked(
            encoder,
            "Causal Attention Forward",
            kernels.attn_forward_pipeline_for(self.config.head_dim),
            &bg.attn_fwd,
            (seq.div_ceil(64), (self.batch_size * self.config.num_heads) as u32, 1),
        );

        // Attention Out projection: [b_s, d] x [d, d] -> [b_s, d]. A gated pass writes the raw
        // projection into its own buffer, because the gate's gradient needs it.
        match &nodes.gate {
            Some(g) => kernels.dispatch_gemm_forward(encoder, "Attn Out Forward (gated)", &g.out_fwd, b_s, d, d),
            None => kernels.dispatch_gemm_forward(encoder, "Attn Out Forward", &bg.out_fwd, b_s, d, d),
        }

        // Residual connection 1: attn_proj += cur_x, or attn_proj = z + alpha_attn * proj
        match &nodes.gate {
            Some(g) => kernels.dispatch_prebaked_1d(
                encoder,
                "Residual 1 Forward (gated)",
                &kernels.loop_scaled_add_pipeline,
                &g.residual1,
                ((b_s * d) / 4) as usize,
            ),
            None => kernels.dispatch_prebaked_1d(
                encoder,
                "Residual 1 Forward",
                &kernels.add_tensors_pipeline,
                &bg.residual1_fwd,
                ((b_s * d) / 4) as usize,
            ),
        }

        // MLP Pre-Norm
        kernels.dispatch_prebaked(encoder, "RMSNorm 2 Forward", &kernels.rmsnorm_forward_pipeline, &bg.norm2_fwd, (b_s, 1, 1));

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
        match &nodes.gate {
            Some(g) => kernels.dispatch_gemm_forward(encoder, "Down Forward (gated)", &g.down_fwd, b_s, inter, d),
            None => kernels.dispatch_gemm_forward(encoder, "Down Forward", &bg.down_fwd, b_s, inter, d),
        }

        // Residual connection 2: mlp_down += attn_proj, or mlp_down = x_mid + alpha_ff * down
        match &nodes.gate {
            Some(g) => kernels.dispatch_prebaked_1d(
                encoder,
                "Residual 2 Forward (gated)",
                &kernels.loop_scaled_add_pipeline,
                &g.residual2,
                ((b_s * d) / 4) as usize,
            ),
            None => kernels.dispatch_prebaked_1d(
                encoder,
                "Residual 2 Forward",
                &kernels.add_tensors_pipeline,
                &bg.residual2_fwd,
                ((b_s * d) / 4) as usize,
            ),
        }
    }

    /// The loop boundary before pass `p > 1`: parameter-free RMSNorm on the previous pass's
    /// state, then the input re-injection. Both are optional and each is skipped when off.
    fn dispatch_pass_boundary_forward(
        &self,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
        nodes: &PassBindGroups,
    ) {
        let Some(entry) = &nodes.entry else { return };
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        let d = self.config.hidden_dim as u32;
        if let Some(bg) = &entry.boundary_fwd {
            kernels.dispatch_prebaked(encoder, "Loop Boundary RMSNorm", &kernels.rmsnorm_forward_pipeline, bg, (b_s, 1, 1));
        }
        if let Some(bg) = &entry.blend {
            kernels.dispatch_prebaked_1d(
                encoder,
                "Loop Input Re-injection",
                &kernels.loop_blend_pipeline,
                bg,
                ((b_s * d) / 4) as usize,
            );
        }
    }

    /// The pass boundary backwards: the injection's three gradients (the embedding, the weight
    /// and the state that continues down) and then the boundary norm's.
    fn dispatch_pass_boundary_backward(
        &self,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
        nodes: &PassBindGroups,
    ) {
        let Some(entry) = &nodes.entry else { return };
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        let d = self.config.hidden_dim as u32;
        let vec4 = ((b_s * d) / 4) as usize;

        if let Some(bg) = &entry.blend_dot {
            kernels.dispatch_prebaked(
                encoder,
                "Loop Injection dW",
                &kernels.loop_blend_dot_pipeline,
                bg,
                (SQNORM_GROUPS, 1, 1),
            );
        }
        if let Some(bg) = &entry.embed_scale {
            kernels.dispatch_prebaked_1d(encoder, "Loop Injection w*dz", &kernels.loop_scale_pipeline, bg, vec4);
        }
        if let Some(bg) = &entry.embed_bwd {
            kernels.dispatch_prebaked_1d(
                encoder,
                "Loop Injection Embedding Backward",
                &kernels.embedding_backward_pipeline,
                bg,
                (b_s * d) as usize,
            );
        }
        if let Some(bg) = &entry.handoff {
            kernels.dispatch_prebaked_1d(encoder, "Loop (1-w)*dz", &kernels.loop_scale_pipeline, bg, vec4);
        }
        if let Some(bg) = &entry.boundary_bwd {
            let norm_groups = b_s.div_ceil(RMSNORM_BWD_ROWS as u32);
            kernels.dispatch_prebaked(encoder, "Loop Boundary RMSNorm Backward", kernels.rmsnorm_backward_pipeline_for(d as usize), bg, (norm_groups, 1, 1));
        }
    }

    /// One application of one block backwards: the forward in reverse, with the gate reductions
    /// and the scaled copies inserted where a gated pass needs them.
    fn dispatch_block_backward(
        &self,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
        nodes: &PassBindGroups,
    ) {
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        let d = self.config.hidden_dim as u32;
        let inter = self.config.intermediate_dim as u32;
        let seq = self.config.seq_len as u32;
        let heads = self.config.num_heads as u32;
        let head_dim = self.config.head_dim;
        let norm_groups = b_s.div_ceil(RMSNORM_BWD_ROWS as u32);
        let bg = &nodes.block;
        let vec4 = ((b_s * d) / 4) as usize;

        // A gated pass scales the residual's gradient before it reaches the projection, and
        // records `<dL/dx, f(x)>` for each gate.
        if let Some(g) = &nodes.gate {
            kernels.dispatch_prebaked_1d(encoder, "Loop d_down = alpha_ff * d_out", &kernels.loop_scale_pipeline, &g.d_down_scale, vec4);
            kernels.dispatch_prebaked(encoder, "Loop FFN Gate dW", &kernels.loop_dot_pipeline, &g.gate_ff_dot, (SQNORM_GROUPS, 1, 1));
        }

        // MLP Down projection backward:
        // d_w_down = swiglu_out^T x d_mlp_down
        match &nodes.gate {
            Some(g) => kernels.dispatch_gemm_backward_b(encoder, "Down Backward dB (gated)", &g.down_bwd_b, b_s, inter, d),
            None => kernels.dispatch_gemm_backward_b(encoder, "Down Backward dB", &bg.down_bwd_b, b_s, inter, d),
        }
        if let Some(add) = &bg.down_bwd_add {
            kernels.dispatch_prebaked_1d(encoder, "Down Backward dB Sum", &kernels.add_tensors_pipeline, add, (inter * d / 4) as usize);
        }

        // d_swiglu = d_mlp_down x w_down^T
        match &nodes.gate {
            Some(g) => kernels.dispatch_gemm_backward_a(encoder, "Down Backward dA (gated)", &g.down_bwd_a, b_s, inter, d),
            None => kernels.dispatch_gemm_backward_a(encoder, "Down Backward dA", &bg.down_bwd_a, b_s, inter, d),
        }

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
        if let Some(add) = &bg.gate_up_bwd_add {
            kernels.dispatch_prebaked_1d(encoder, "Gate-Up Backward dB Sum", &kernels.add_tensors_pipeline, add, (d * 2 * inter / 4) as usize);
        }

        // d_norm2_out = d_gate_up x w_gate_up^T
        kernels.dispatch_gemm_backward_a(encoder, "Gate-Up Backward dA", &bg.gate_up_bwd_a, b_s, d, 2 * inter);

        // MLP Norm backward
        kernels.dispatch_prebaked(
            encoder,
            "RMSNorm 2 Backward",
            kernels.rmsnorm_backward_pipeline_for(d as usize),
            &bg.norm2_bwd,
            (norm_groups, 1, 1),
        );
        kernels.dispatch_prebaked(encoder, "RMSNorm dGamma Sum", &kernels.column_sum_pipeline, &bg.norm2_gamma_sum, (d.div_ceil(64), 1, 1));
        if let Some(add) = &bg.norm2_gamma_add {
            kernels.dispatch_prebaked_1d(encoder, "RMSNorm 2 dGamma Sum", &kernels.add_tensors_pipeline, add, (d / 4) as usize);
        }

        // Residual connection from down proj: d_attn_proj += d_mlp_down (128-bit vec4)
        kernels.dispatch_prebaked_1d(
            encoder,
            "Residual 2 Backward",
            &kernels.add_tensors_pipeline,
            &bg.residual_bwd2,
            ((b_s * d) / 4) as usize,
        );

        // Attention gates: the scaled copy the projection backwards read, and the gate's own
        // gradient against the raw projection.
        if let Some(g) = &nodes.gate {
            kernels.dispatch_prebaked_1d(encoder, "Loop d_proj = alpha_attn * d_x_mid", &kernels.loop_scale_pipeline, &g.d_proj_scale, vec4);
            kernels.dispatch_prebaked(encoder, "Loop Attention Gate dW", &kernels.loop_dot_pipeline, &g.gate_attn_dot, (SQNORM_GROUPS, 1, 1));
        }

        // Attention out proj backward:
        // d_w_o = attn_context^T x d_attn_proj
        match &nodes.gate {
            Some(g) => kernels.dispatch_gemm_backward_b(encoder, "Attn Out Backward dB (gated)", &g.out_bwd_b, b_s, d, d),
            None => kernels.dispatch_gemm_backward_b(encoder, "Attn Out Backward dB", &bg.out_bwd_b, b_s, d, d),
        }
        if let Some(add) = &bg.out_bwd_add {
            kernels.dispatch_prebaked_1d(encoder, "Attn Out Backward dB Sum", &kernels.add_tensors_pipeline, add, (d * d / 4) as usize);
        }

        // d_attn_context = d_attn_proj x w_o^T
        match &nodes.gate {
            Some(g) => kernels.dispatch_gemm_backward_a(encoder, "Attn Out Backward dA (gated)", &g.out_bwd_a, b_s, d, d),
            None => kernels.dispatch_gemm_backward_a(encoder, "Attn Out Backward dA", &bg.out_bwd_a, b_s, d, d),
        }

        // Flash attention backward: dQ per query row, then dK and dV per key row. dK and dV
        // walk the same (query, key) pairs and recomputed S and P each, so the fused pass does
        // it once and writes both slices. dQ keeps its own pass: a thread there owns a query
        // row, not a key row, so its tile loop walks the other side.
        //
        // The fused pass is dispatched only where its four live register rows (k, v, dk, dv)
        // leave the occupancy the dK/dV pair already had: below
        // `ATTN_DKV_FUSED_MAX_HEAD_DIM` they are at most 64 VGPRs and the fusion is a straight
        // win in instructions. At `head_dim = 32` the four rows are 128 VGPRs — one wave per
        // SIMD instead of dK's two — and the fusion measured 11.56 ms against the pair's
        // 10.22 (step 11, S=256, b=16, h=6; see `CAUSAL_ATTN_BACKWARD_DKV_WGSL`), so the pair
        // stays. `attn_backward_dkv_pipeline_for` answers availability; this is profitability.
        //
        // dQ is the same register-cliff arithmetic in the other direction: its three rows are
        // 96 VGPRs at `head_dim = 32`, and `attn_backward_dq_dispatch` picks between the
        // classic 64-row workgroup and the 128-row one, which fits where two waves of those
        // rows still fit the 256-VGPR file — two latency-bound waves co-resident on one SIMD
        // by construction, each lane still one query row and the result bit-identical to the
        // classic pass (`POLARIS_ATTN_DQ128=0|1` forces either for the A/B). Measured at this
        // shape the classic grid already keeps the second wave co-resident on its own, so the
        // 128-row workgroup is a wash in paired bench rounds (1.267 against 1.262 ms) and
        // 2.2% behind in the profiled step (6.89 against 7.04 ms); it stays behind the flag,
        // and the classic pass is what runs here.
        let batch_heads = (self.batch_size * self.config.num_heads) as u32;
        let (dq_pipeline, dq_grid) = kernels.attn_backward_dq_dispatch(head_dim, seq, batch_heads);
        kernels.dispatch_prebaked(encoder, "Attention Backward dQ", dq_pipeline, &bg.attn_bwd_q, dq_grid);
        let attn_grid = (seq.div_ceil(64), batch_heads, 1);
        match kernels.attn_backward_dkv_pipeline_for(head_dim) {
            Some(dkv) if head_dim <= KernelRegistry::ATTN_DKV_FUSED_MAX_HEAD_DIM => {
                kernels.dispatch_prebaked(encoder, "Attention Backward dK+dV", dkv, &bg.attn_bwd_k, attn_grid)
            }
            _ => {
                kernels.dispatch_prebaked(encoder, "Attention Backward dK", kernels.attn_backward_dk_pipeline_for(head_dim), &bg.attn_bwd_k, attn_grid);
                kernels.dispatch_prebaked(encoder, "Attention Backward dV", kernels.attn_backward_dv_pipeline_for(head_dim), &bg.attn_bwd_v, attn_grid);
            }
        }

        // The value residual's backward, against the gradient the attention just wrote: the
        // weight's dot against the raw V it blended away from, then the split that leaves the
        // block's own QKV gradient scaled by `lv` and hands `(1 - lv)` to the first
        // application's scatter. RoPE and the QK-Norm below touch only the Q and K slices.
        if let Some(vr) = &nodes.vr {
            kernels.dispatch_prebaked(encoder, "Value Residual dL/dlv", &kernels.vr_dot_pipeline, &vr.dot, (SQNORM_GROUPS, 1, 1));
            kernels.dispatch_prebaked_1d(encoder, "Value Residual Backward", &kernels.vr_backward_pipeline, &vr.backward, ((b_s * d) / 4) as usize);
        }

        // QK-Norm backward in-place on d_qkv (undo the norm before undoing RoPE)
        if self.config.qk_norm {
            kernels.dispatch_prebaked(
                encoder,
                "QK-Norm Backward",
                kernels.qk_norm_backward_pipeline_for(head_dim),
                &bg.qk_norm_bwd,
                KernelRegistry::qk_norm_grid(b_s, heads, head_dim),
            );
        }

        // RoPE backward in-place on d_qkv
        kernels.dispatch_prebaked_1d(
            encoder,
            "RoPE Backward",
            &kernels.rope_pipeline,
            &bg.rope_bwd,
            (((self.config.head_dim as u32) / 2) * heads * b_s) as usize,
        );

        // The value residual's scatter closes on the first application only, after its own
        // attention backward has stored the slice and before the QKV backward reads it: the
        // first application's V is what every later one blended towards.
        if let Some(bg_add) = &bg.vr_first_add {
            kernels.dispatch_prebaked_1d(
                encoder,
                "Value Residual First Add",
                &kernels.vr_first_add_pipeline,
                bg_add,
                ((b_s * d) / 4) as usize,
            );
        }

        // Fused QKV proj backward:
        // d_w_qkv = norm1_out^T x d_qkv
        kernels.dispatch_gemm_backward_b(encoder, "QKV Backward dB", &bg.qkv_bwd_b, b_s, d, 3 * d);
        if let Some(add) = &bg.qkv_bwd_add {
            kernels.dispatch_prebaked_1d(encoder, "QKV Backward dB Sum", &kernels.add_tensors_pipeline, add, (d * 3 * d / 4) as usize);
        }

        // d_norm1_out = d_qkv x w_qkv^T
        kernels.dispatch_gemm_backward_a(encoder, "QKV Backward dA", &bg.qkv_bwd_a, b_s, d, 3 * d);

        // Attention Norm backward: backpropagates into prev_d_x
        kernels.dispatch_prebaked(
            encoder,
            "RMSNorm 1 Backward",
            kernels.rmsnorm_backward_pipeline_for(d as usize),
            &bg.norm1_bwd,
            (norm_groups, 1, 1),
        );
        kernels.dispatch_prebaked(encoder, "RMSNorm dGamma Sum", &kernels.column_sum_pipeline, &bg.norm1_gamma_sum, (d.div_ceil(64), 1, 1));
        if let Some(add) = &bg.norm1_gamma_add {
            kernels.dispatch_prebaked_1d(encoder, "RMSNorm 1 dGamma Sum", &kernels.add_tensors_pipeline, add, (d / 4) as usize);
        }

        // Residual connection from attention: prev_d_x += d_attn_proj (128-bit vec4)
        kernels.dispatch_prebaked_1d(
            encoder,
            "Residual 1 Backward",
            &kernels.add_tensors_pipeline,
            &bg.residual_bwd1,
            ((b_s * d) / 4) as usize,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::ModelConfig;
    use crate::vulkan::VulkanEngine;
    use wgpu::CommandEncoderDescriptor;

    /// The fused depth-mix forward is the unfused passes, through the whole graph: a model with
    /// `train_depth_mix` on produces the same logits bit for bit with the fusion pinned off and
    /// on, same seeded weights and same inputs. The flag is pinned per registry rather than
    /// through `POLARIS_MIX_NORM`, so the A/B races no other test that builds a registry. The
    /// dense graph (`train_depth_mix` off) is held to its own stream by
    /// `nn/tests.rs::the_flag_off_step_is_the_step_from_before_the_flag` and never runs the
    /// fused dispatch.
    #[test]
    fn the_fused_mix_norm_forward_is_the_unfused_passes() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let mut kernels_fused = KernelRegistry::new(&engine).unwrap();
        kernels_fused.mix_norm_fused = true;
        let kernels_plain = KernelRegistry::new(&engine).unwrap();

        for (loop_count, tag) in [(1usize, "dense"), (2, "looped")] {
            // Three layers, so the fused path runs source counts 1, 2 and 3; looped exercises
            // the second application of every block, whose norm is never the fused one.
            let mut config = ModelConfig::new(64, 64, 64, 3, 2, 20);
            config.train_depth_mix = true;
            config.loop_count = loop_count;

            let mut logits: Vec<Vec<f32>> = Vec::new();
            for kernels in [&kernels_plain, &kernels_fused] {
                crate::rng::seed(0x0d1ce + loop_count as u64);
                let mut model = PolarisTransformer::new(&engine, kernels, config.clone(), 1).unwrap();
                // Identical draws for both models: the seed is reset per model, so any
                // difference in the logits is the dispatch's, not the data's.
                macro_rules! same {
                    ($buf:expr) => {{
                        let vals: Vec<f32> = (0..$buf.elements).map(|_| (crate::rng::next_f32() - 0.5) * 2.0).collect();
                        engine.write_buffer(&$buf, &vals);
                    }};
                }
                same!(model.embed.val);
                same!(model.alpha.val);
                for layer in &model.layers {
                    same!(layer.attn_norm.val);
                    same!(layer.w_qkv.val);
                    same!(layer.w_o.val);
                    same!(layer.mlp_norm.val);
                    same!(layer.w_gate_up.val);
                    same!(layer.w_down.val);
                }
                same!(model.final_norm.val);
                same!(model.lm_head.val);
                let inputs: Vec<u32> = (0..config.seq_len)
                    .map(|_| (crate::rng::next_f32() * config.vocab_size as f32) as u32)
                    .collect();
                engine.write_u32_buffer(&model.input_buf, &inputs);

                let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
                model.forward_only(kernels, &mut encoder);
                engine.queue.submit(std::iter::once(encoder.finish()));
                logits.push(pollster::block_on(engine.read_buffer(&model.logits)).unwrap());
            }

            for (idx, (x, y)) in logits[0].iter().zip(&logits[1]).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "{tag}: logits[{idx}] is {x} against {y}");
            }
        }
    }
}
