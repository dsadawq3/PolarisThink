use super::config::ModelConfig;
use super::model::{
    GlobalBindGroups, LayerActivations, LayerBindGroups, LayerWeights, OptimConfig, PolarisTransformer,
};
use super::muon::{MuonParam, MuonScratch};
use super::param::Parameter;
use super::uniforms::*;
use crate::kernels::{KernelRegistry, RMSNORM_BWD_ROWS};
use crate::vulkan::{GpuBuffer, VulkanEngine};
use anyhow::Result;
use wgpu::BindGroup;

/// Everything the pre-bake helpers need that does not belong to a single layer: the device,
/// the kernel registry, the model dimensions and the scratch buffers shared by every norm.
struct Prebake<'a> {
    engine: &'a VulkanEngine,
    kernels: &'a KernelRegistry,
    config: &'a ModelConfig,
    batch_size: usize,
    /// tokens per step: `batch_size * seq_len`
    b_s: usize,
    grad_sq: &'a GpuBuffer,
    /// RMSNorm backward writes one dgamma partial per row group; every norm reuses this
    norm_partials: GpuBuffer,
    /// The split-K `dB` partials, shared by every `dB` node that splits.
    db_split_scratch: &'a GpuBuffer,
    gamma_sum_uniform: wgpu::Buffer,
}

/// Every helper here bakes one node of the graph. The node's name doubles as the label of its
/// uniform buffer (`u_<node>`) and of its bind group (`<node>_bg`); shape arguments follow the
/// node name and the buffer arguments come in binding order, so a call site reads like the
/// kernel signature plus its shape.
impl<'a> Prebake<'a> {
    fn uniform<T: bytemuck::Pod>(&self, node: &str, val: &T) -> wgpu::Buffer {
        make_uniform_buf(&self.engine.device, &format!("u_{node}"), val)
    }

    fn bind(&self, node: &str, layout: &wgpu::BindGroupLayout, buffers: &[&wgpu::Buffer]) -> BindGroup {
        make_bind_group(&self.engine.device, layout, &format!("{node}_bg"), buffers)
    }

    /// RMSNorm forward over `b_s` rows of `hidden_dim`: `out = rms(src) * gamma`, with the
    /// `1/rms` of every row kept in `rsqrt` for the backward.
    fn normalise_bg(
        &self,
        node: &str,
        src: &wgpu::Buffer,
        gamma: &wgpu::Buffer,
        out: &wgpu::Buffer,
        rsqrt: &wgpu::Buffer,
    ) -> BindGroup {
        let u = self.uniform(node, &self.norm_uniforms());
        self.bind(
            node,
            &self.kernels.rmsnorm_forward_pipeline.get_bind_group_layout(0),
            &[&u, src, gamma, out, rsqrt],
        )
    }

    /// RMSNorm backward: `dx` from `dy` against the forward input `src`, plus this group's
    /// slice of the dgamma partials that `gamma_sum` reduces.
    fn normalise_bwd_bg(
        &self,
        node: &str,
        dy: &wgpu::Buffer,
        src: &wgpu::Buffer,
        gamma: &wgpu::Buffer,
        rsqrt: &wgpu::Buffer,
        dx: &wgpu::Buffer,
    ) -> BindGroup {
        let u = self.uniform(node, &self.norm_uniforms());
        self.bind(
            node,
            &self.kernels.rmsnorm_backward_pipeline.get_bind_group_layout(0),
            &[&u, dy, src, gamma, rsqrt, dx, &self.norm_partials.buffer],
        )
    }

    /// The uniform both norm directions take; `rows_per_group` is read by the backward only.
    fn norm_uniforms(&self) -> RmsNormUniforms {
        RmsNormUniforms {
            rows: self.b_s as u32,
            dim: self.config.hidden_dim as u32,
            eps: self.config.eps,
            rows_per_group: RMSNORM_BWD_ROWS as u32,
        }
    }

    /// `C[b_s x n] = A[b_s x k] * B[k x n]`, laid out for the forward variant the dispatcher
    /// will pick for `(k, n)`.
    fn gemm_fwd_bg(
        &self,
        node: &str,
        k: usize,
        n: usize,
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        c: &wgpu::Buffer,
    ) -> BindGroup {
        let u = self.uniform(node, &self.gemm_uniforms(k, n));
        self.bind(node, &self.kernels.gemm_forward_layout(k, n), &[&u, a, b, c])
    }

    /// `dA[b_s x k] = dC[b_s x n] * B[k x n]^T`, the input-gradient GEMM: `dc` carries the
    /// incoming gradient, `b` the forward weight.
    fn gemm_bwd_a_bg(
        &self,
        node: &str,
        k: usize,
        n: usize,
        dc: &wgpu::Buffer,
        b: &wgpu::Buffer,
        da: &wgpu::Buffer,
    ) -> BindGroup {
        let u = self.uniform(node, &self.gemm_uniforms(k, n));
        self.bind(node, &self.kernels.gemm_backward_a_layout(k, n), &[&u, dc, b, da])
    }

    /// `dB[k x n] = A[b_s x k]^T * dC[b_s x n]`, the weight-gradient GEMM: `a` is the forward
    /// input of the projection and `dc` the gradient flowing out of it.
    ///
    /// A shape the split reduction applies to binds two more entries: the shared partial buffer
    /// at 4 and, at 5, the uniform that tells the tree reduce how many slices to add. Both the
    /// node's bind group and the dispatch helper read the rule from
    /// `KernelRegistry::db_split_factor`, so the layout and the pipeline always agree.
    fn gemm_bwd_b_bg(
        &self,
        node: &str,
        k: usize,
        n: usize,
        a: &wgpu::Buffer,
        dc: &wgpu::Buffer,
        db: &wgpu::Buffer,
    ) -> BindGroup {
        let u = self.uniform(node, &self.gemm_uniforms(k, n));
        let layout = self.kernels.gemm_backward_b_layout(self.b_s, k, n);
        match KernelRegistry::db_split_factor(self.b_s, k, n) {
            Some(splits) => {
                let u_reduce = self.uniform(
                    &format!("{node}_reduce"),
                    &GemmUniforms { m: splits, k: k as u32, n: n as u32, _pad: 0 },
                );
                self.bind(node, &layout, &[&u, a, dc, db, &self.db_split_scratch.buffer, &u_reduce])
            }
            None => self.bind(node, &layout, &[&u, a, dc, db]),
        }
    }

    /// `m` is always the token count, `k` the reduction length and `n` the output width.
    fn gemm_uniforms(&self, k: usize, n: usize) -> GemmUniforms {
        GemmUniforms {
            m: self.b_s as u32,
            k: k as u32,
            n: n as u32,
            _pad: 0,
        }
    }

    /// Residual connection `dst += src` over the whole `b_s x hidden_dim` stream.
    fn residual_bg(&self, node: &str, src: &wgpu::Buffer, dst: &wgpu::Buffer) -> BindGroup {
        let u = self.uniform(
            node,
            &AddTensorsUniforms {
                count_vec4: ((self.b_s * self.config.hidden_dim) / 4) as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        self.bind(
            node,
            &self.kernels.add_tensors_pipeline.get_bind_group_layout(0),
            &[&u, src, dst],
        )
    }

    /// Bind group that sums the per-group dgamma partials of `grad` into `grad` itself
    fn gamma_sum(&self, grad: &GpuBuffer, node: &str) -> BindGroup {
        self.bind(
            node,
            &self.kernels.column_sum_pipeline.get_bind_group_layout(0),
            &[&self.gamma_sum_uniform, &self.norm_partials.buffer, &grad.buffer],
        )
    }
}

/// The parameter and activation buffers of the embedding, the final norm, the LM head and
/// the loss, all of which sit outside the per-layer graph.
struct GlobalTensors<'a> {
    input_buf: &'a GpuBuffer,
    target_buf: &'a GpuBuffer,
    embed: &'a Parameter,
    final_norm: &'a Parameter,
    lm_head: &'a Parameter,
    x_embed: &'a GpuBuffer,
    x_final_norm: &'a GpuBuffer,
    rsqrt_final_norm: &'a GpuBuffer,
    logits: &'a GpuBuffer,
    d_logits: &'a GpuBuffer,
    loss_scalar: &'a GpuBuffer,
    d_x: &'a GpuBuffer,
    d_x_head: &'a GpuBuffer,
}

/// Activations of one block, sized from the config. Naming stays per layer so the profiler
/// and the VRAM report stay attributable.
fn allocate_activations(ctx: &Prebake, l: usize) -> LayerActivations {
    let engine = ctx.engine;
    let b_s = ctx.b_s;
    let d = ctx.config.hidden_dim;
    let inter = ctx.config.intermediate_dim;
    let seq = ctx.config.seq_len;
    let heads = ctx.config.num_heads;
    let batch_size = ctx.batch_size;

    LayerActivations {
        norm1_out: engine.create_buffer(&format!("l{}_norm1_out", l), b_s * d),
        rsqrt_norm1: engine.create_buffer(&format!("l{}_rsqrt1", l), b_s),
        qkv: engine.create_buffer(&format!("l{}_qkv", l), b_s * 3 * d),
        rsqrt_qk: engine.create_buffer(&format!("l{}_rsqrt_qk", l), b_s * heads * 2),
        attn_lse: engine.create_buffer(&format!("l{}_attn_lse", l), batch_size * heads * seq),
        attn_context: engine.create_buffer(&format!("l{}_context", l), b_s * d),
        attn_proj: engine.create_buffer(&format!("l{}_proj", l), b_s * d),
        norm2_out: engine.create_buffer(&format!("l{}_norm2_out", l), b_s * d),
        rsqrt_norm2: engine.create_buffer(&format!("l{}_rsqrt2", l), b_s),
        gate_up: engine.create_buffer(&format!("l{}_gate_up", l), b_s * 2 * inter),
        swiglu_out: engine.create_buffer(&format!("l{}_swiglu", l), b_s * inter),
        mlp_down: engine.create_buffer(&format!("l{}_down", l), b_s * d),

        d_mlp_down: engine.create_buffer(&format!("l{}_d_down", l), b_s * d),
        d_swiglu: engine.create_buffer(&format!("l{}_d_swiglu", l), b_s * inter),
        d_gate_up: engine.create_buffer(&format!("l{}_d_gate_up", l), b_s * 2 * inter),
        d_norm2_out: engine.create_buffer(&format!("l{}_d_norm2", l), b_s * d),
        d_attn_proj: engine.create_buffer(&format!("l{}_d_proj", l), b_s * d),
        d_attn_context: engine.create_buffer(&format!("l{}_d_context", l), b_s * d),
        d_qkv: engine.create_buffer(&format!("l{}_d_qkv", l), b_s * 3 * d),
        d_norm1_out: engine.create_buffer(&format!("l{}_d_norm1", l), b_s * d),
    }
}

/// Weights of one block. The random draws must stay in this order per layer (qkv, then
/// gate_up, layer by layer) so the deterministic init stream, and therefore a re-run with
/// the same seed, is unchanged.
fn allocate_weights(ctx: &Prebake, l: usize) -> LayerWeights {
    let engine = ctx.engine;
    let kernels = ctx.kernels;
    let grad_sq = ctx.grad_sq;
    let d = ctx.config.hidden_dim;
    let inter = ctx.config.intermediate_dim;
    let std_in = 0.5 / (d as f32).sqrt();

    LayerWeights {
        attn_norm: Parameter::ones(engine, kernels, grad_sq, &format!("l{}_attn_norm", l), d),
        w_qkv: Parameter::rand_normal(engine, kernels, grad_sq, &format!("l{}_wqkv", l), d, 3 * d, std_in),
        w_o: Parameter::zeros(engine, kernels, grad_sq, &format!("l{}_wo", l), d * d),
        mlp_norm: Parameter::ones(engine, kernels, grad_sq, &format!("l{}_mlp_norm", l), d),
        w_gate_up: Parameter::rand_normal(engine, kernels, grad_sq, &format!("l{}_wgate_up", l), d, 2 * inter, std_in),
        w_down: Parameter::zeros(engine, kernels, grad_sq, &format!("l{}_wdown", l), inter * d),
    }
}

/// Weights and every bind group of block `l`: 12 for the forward pass, then the matching
/// backward nodes in reverse order. Bindings mirror the dispatch order in `forward.rs`.
fn prebake_layer(
    ctx: &Prebake,
    l: usize,
    acts: &LayerActivations,
    mix: &GpuBuffer,
    d_mix: &GpuBuffer,
) -> (LayerWeights, LayerBindGroups) {
    let dev = &ctx.engine.device;
    let kernels = ctx.kernels;
    let b_s = ctx.b_s;
    let d = ctx.config.hidden_dim;
    let inter = ctx.config.intermediate_dim;
    let seq = ctx.config.seq_len;
    let heads = ctx.config.num_heads;
    let head_d = ctx.config.head_dim;
    let eps = ctx.config.eps;
    let batch_size = ctx.batch_size;

    let weights = allocate_weights(ctx, l);

    // Every block reads the depth-mixed stream, and its input gradient lands in a
    // dedicated buffer that the mixing scatter then distributes to all sources.
    let cur_x_buffer = &mix.buffer;
    let prev_d_x_buffer = &d_mix.buffer;

    // 1. RMSNorm 1 Forward
    let norm1_fwd = ctx.normalise_bg(
        "norm1_fwd",
        cur_x_buffer,
        &weights.attn_norm.val.buffer,
        &acts.norm1_out.buffer,
        &acts.rsqrt_norm1.buffer,
    );

    // 2. QKV Projection Forward: [b_s, d] x [d, 3*d] -> [b_s, 3*d]
    let qkv_fwd = ctx.gemm_fwd_bg(
        "qkv_fwd",
        d,
        3 * d,
        &acts.norm1_out.buffer,
        &weights.w_qkv.val.buffer,
        &acts.qkv.buffer,
    );

    // 3. RoPE Forward
    let u_rope_fwd = make_uniform_buf(dev, "u_rope_fwd", &RoPEUniforms {
        batch_seq: b_s as u32,
        num_heads: heads as u32,
        head_dim: head_d as u32,
        seq_len: seq as u32,
        sign: 1.0,
        mscale: ctx.config.attention_mscale as u32,
        _pad0: 0,
        _pad1: 0,
    });
    let rope_fwd = make_bind_group(
        dev,
        &kernels.rope_pipeline.get_bind_group_layout(0),
        "rope_fwd_bg",
        &[&u_rope_fwd, &acts.qkv.buffer],
    );

    // 3b. QK-Norm (after RoPE; see QK_NORM_FORWARD_WGSL)
    let u_qk_norm = make_uniform_buf(dev, "u_qk_norm", &QkNormUniforms {
        batch_seq: b_s as u32,
        num_heads: heads as u32,
        head_dim: head_d as u32,
        eps,
    });
    let qk_norm_fwd = make_bind_group(
        dev,
        &kernels.qk_norm_forward_pipeline_for(head_d).get_bind_group_layout(0),
        "qk_norm_fwd_bg",
        &[&u_qk_norm, &acts.qkv.buffer, &acts.rsqrt_qk.buffer],
    );
    let qk_norm_bwd = make_bind_group(
        dev,
        &kernels.qk_norm_backward_pipeline_for(head_d).get_bind_group_layout(0),
        "qk_norm_bwd_bg",
        &[&u_qk_norm, &acts.qkv.buffer, &acts.rsqrt_qk.buffer, &acts.d_qkv.buffer],
    );

    // 4. Attention Forward
    let mscale = ctx.config.attention_mscale as u32;
    let window = ctx.config.attention_window() as u32;
    let u_attn_fwd = make_uniform_buf(dev, "u_attn_fwd", &AttnUniforms {
        batch_size: batch_size as u32,
        seq_len: seq as u32,
        num_heads: heads as u32,
        head_dim: head_d as u32,
        scale: 1.0 / (head_d as f32).sqrt(),
        window,
        mscale,
        _pad0: 0,
    });
    let attn_fwd = make_bind_group(
        dev,
        &kernels.attn_forward_pipeline_for(head_d).get_bind_group_layout(0),
        "attn_fwd_bg",
        &[&u_attn_fwd, &acts.qkv.buffer, &acts.attn_context.buffer, &acts.attn_lse.buffer],
    );

    // 5. Out Projection Forward: [b_s, d] x [d, d] -> [b_s, d]
    let out_fwd = ctx.gemm_fwd_bg(
        "out_fwd",
        d,
        d,
        &acts.attn_context.buffer,
        &weights.w_o.val.buffer,
        &acts.attn_proj.buffer,
    );

    // 6. Residual 1 Forward: attn_proj += cur_x
    let residual1_fwd = ctx.residual_bg("res1_fwd", cur_x_buffer, &acts.attn_proj.buffer);

    // 7. RMSNorm 2 Forward
    let norm2_fwd = ctx.normalise_bg(
        "norm2_fwd",
        &acts.attn_proj.buffer,
        &weights.mlp_norm.val.buffer,
        &acts.norm2_out.buffer,
        &acts.rsqrt_norm2.buffer,
    );

    // 8. Fused Gate-Up Forward: [b_s, d] x [d, 2*inter] -> [b_s, 2*inter]
    let gate_up_fwd = ctx.gemm_fwd_bg(
        "gate_up_fwd",
        d,
        2 * inter,
        &acts.norm2_out.buffer,
        &weights.w_gate_up.val.buffer,
        &acts.gate_up.buffer,
    );

    // 9. Fused SwiGLU Forward
    let u_swiglu_fwd = make_uniform_buf(dev, "u_swiglu_fwd", &SwiGLUUniforms {
        rows: b_s as u32,
        inter_dim_vec4: (inter / 4) as u32,
        _pad0: 0,
        _pad1: 0,
    });
    let swiglu_fwd = make_bind_group(
        dev,
        &kernels.swiglu_forward_pipeline.get_bind_group_layout(0),
        "swiglu_fwd_bg",
        &[&u_swiglu_fwd, &acts.gate_up.buffer, &acts.swiglu_out.buffer],
    );

    // 10. Down Projection Forward: [b_s, inter] x [inter, d] -> [b_s, d]
    let down_fwd = ctx.gemm_fwd_bg(
        "down_fwd",
        inter,
        d,
        &acts.swiglu_out.buffer,
        &weights.w_down.val.buffer,
        &acts.mlp_down.buffer,
    );

    // 11. Residual 2 Forward: mlp_down += attn_proj
    let residual2_fwd = ctx.residual_bg("res2_fwd", &acts.attn_proj.buffer, &acts.mlp_down.buffer);

    // -----------------------------------------------------------------
    // BACKWARD PASS BIND GROUPS
    // -----------------------------------------------------------------

    // 12. Down Projection Backward B: d_w_down = swiglu_out^T x d_mlp_down
    let down_bwd_b = ctx.gemm_bwd_b_bg(
        "down_bwd_b",
        inter,
        d,
        &acts.swiglu_out.buffer,
        &acts.d_mlp_down.buffer,
        &weights.w_down.grad.buffer,
    );

    // 13. Down Projection Backward A: d_swiglu = d_mlp_down x w_down^T
    let down_bwd_a = ctx.gemm_bwd_a_bg(
        "down_bwd_a",
        inter,
        d,
        &acts.d_mlp_down.buffer,
        &weights.w_down.val.buffer,
        &acts.d_swiglu.buffer,
    );

    // 14. Fused SwiGLU Backward
    let u_swiglu_bwd = make_uniform_buf(dev, "u_swiglu_bwd", &SwiGLUUniforms {
        rows: b_s as u32,
        inter_dim_vec4: (inter / 4) as u32,
        _pad0: 0,
        _pad1: 0,
    });
    let swiglu_bwd = make_bind_group(
        dev,
        &kernels.swiglu_backward_pipeline.get_bind_group_layout(0),
        "swiglu_bwd_bg",
        &[&u_swiglu_bwd, &acts.d_swiglu.buffer, &acts.gate_up.buffer, &acts.d_gate_up.buffer],
    );

    // 15. Fused Gate-Up Backward B: d_w_gate_up = norm2_out^T x d_gate_up
    let gate_up_bwd_b = ctx.gemm_bwd_b_bg(
        "gate_up_bwd_b",
        d,
        2 * inter,
        &acts.norm2_out.buffer,
        &acts.d_gate_up.buffer,
        &weights.w_gate_up.grad.buffer,
    );

    // 16. Fused Gate-Up Backward A: d_norm2_out = d_gate_up x w_gate_up^T
    let gate_up_bwd_a = ctx.gemm_bwd_a_bg(
        "gate_up_bwd_a",
        d,
        2 * inter,
        &acts.d_gate_up.buffer,
        &weights.w_gate_up.val.buffer,
        &acts.d_norm2_out.buffer,
    );

    // 17. RMSNorm 2 Backward
    let norm2_bwd = ctx.normalise_bwd_bg(
        "norm2_bwd",
        &acts.d_norm2_out.buffer,
        &acts.attn_proj.buffer,
        &weights.mlp_norm.val.buffer,
        &acts.rsqrt_norm2.buffer,
        &acts.d_attn_proj.buffer,
    );
    let norm2_gamma_sum = ctx.gamma_sum(&weights.mlp_norm.grad, "norm2_gamma_sum");

    // 18. Residual Backward 2: d_attn_proj += d_mlp_down
    let residual_bwd2 = ctx.residual_bg("res_bwd2", &acts.d_mlp_down.buffer, &acts.d_attn_proj.buffer);

    // 19. Out Projection Backward B: d_w_o = attn_context^T x d_attn_proj
    let out_bwd_b = ctx.gemm_bwd_b_bg(
        "out_bwd_b",
        d,
        d,
        &acts.attn_context.buffer,
        &acts.d_attn_proj.buffer,
        &weights.w_o.grad.buffer,
    );

    // 20. Out Projection Backward A: d_attn_context = d_attn_proj x w_o^T
    let out_bwd_a = ctx.gemm_bwd_a_bg(
        "out_bwd_a",
        d,
        d,
        &acts.d_attn_proj.buffer,
        &weights.w_o.val.buffer,
        &acts.d_attn_context.buffer,
    );

    // 21. Attention Backward
    let u_attn_bwd = make_uniform_buf(dev, "u_attn_bwd", &AttnUniforms {
        batch_size: batch_size as u32,
        seq_len: seq as u32,
        num_heads: heads as u32,
        head_dim: head_d as u32,
        scale: 1.0 / (head_d as f32).sqrt(),
        // dQ, dK and dV read the same window the forward read: one mask in one uniform, so the
        // gradient cannot disagree with the function it is the gradient of.
        window,
        mscale,
        _pad0: 0,
    });
    let attn_bwd_q = make_bind_group(
        dev,
        &kernels.attn_backward_dq_pipeline_for(head_d).get_bind_group_layout(0),
        "attn_bwd_q_bg",
        &[&u_attn_bwd, &acts.d_attn_context.buffer, &acts.qkv.buffer, &acts.attn_context.buffer, &acts.attn_lse.buffer, &acts.d_qkv.buffer],
    );
    let attn_bwd_k = make_bind_group(
        dev,
        &kernels.attn_backward_dk_pipeline_for(head_d).get_bind_group_layout(0),
        "attn_bwd_k_bg",
        &[&u_attn_bwd, &acts.d_attn_context.buffer, &acts.qkv.buffer, &acts.attn_context.buffer, &acts.attn_lse.buffer, &acts.d_qkv.buffer],
    );
    // The fused dK+dV pass (`CAUSAL_ATTN_BACKWARD_DKV_WGSL`) declares exactly these six bindings
    // in this order — uniform, dOut, QKV, Out, LSE, dQKV — and every attention backward variant is
    // compiled against the one `Attn Backward QK` layout object, so `attn_bwd_k` *is* its bind
    // group. It is passed to both dispatches (see `nn/forward.rs`); a second, identical group
    // would cost a descriptor and prove nothing. The only difference would be the `attn_bwd_k_bg`
    // label, which the pass label already carries.
    let attn_bwd_v = make_bind_group(
        dev,
        &kernels.attn_backward_dv_pipeline_for(head_d).get_bind_group_layout(0),
        "attn_bwd_v_bg",
        &[&u_attn_bwd, &acts.d_attn_context.buffer, &acts.qkv.buffer, &acts.attn_lse.buffer, &acts.d_qkv.buffer],
    );

    // 22. RoPE Backward: sign = -1.0
    let u_rope_bwd = make_uniform_buf(dev, "u_rope_bwd", &RoPEUniforms {
        batch_seq: b_s as u32,
        num_heads: heads as u32,
        head_dim: head_d as u32,
        seq_len: seq as u32,
        sign: -1.0,
        // The per-head bases are part of the rotation, so the inverse has to use the same ones:
        // `sign` flips the angle, it does not change which frequency a head rotates at.
        mscale: ctx.config.attention_mscale as u32,
        _pad0: 0,
        _pad1: 0,
    });
    let rope_bwd = make_bind_group(
        dev,
        &kernels.rope_pipeline.get_bind_group_layout(0),
        "rope_bwd_bg",
        &[&u_rope_bwd, &acts.d_qkv.buffer],
    );

    // 23. QKV Projection Backward B: d_w_qkv = norm1_out^T x d_qkv
    let qkv_bwd_b = ctx.gemm_bwd_b_bg(
        "qkv_bwd_b",
        d,
        3 * d,
        &acts.norm1_out.buffer,
        &acts.d_qkv.buffer,
        &weights.w_qkv.grad.buffer,
    );

    // 24. QKV Projection Backward A: d_norm1_out = d_qkv x w_qkv^T
    let qkv_bwd_a = ctx.gemm_bwd_a_bg(
        "qkv_bwd_a",
        d,
        3 * d,
        &acts.d_qkv.buffer,
        &weights.w_qkv.val.buffer,
        &acts.d_norm1_out.buffer,
    );

    // 25. RMSNorm 1 Backward
    let norm1_bwd = ctx.normalise_bwd_bg(
        "norm1_bwd",
        &acts.d_norm1_out.buffer,
        cur_x_buffer,
        &weights.attn_norm.val.buffer,
        &acts.rsqrt_norm1.buffer,
        prev_d_x_buffer,
    );
    let norm1_gamma_sum = ctx.gamma_sum(&weights.attn_norm.grad, "norm1_gamma_sum");

    // 26. Residual Backward 1: prev_d_x += d_attn_proj
    let residual_bwd1 = ctx.residual_bg("res_bwd1", &acts.d_attn_proj.buffer, prev_d_x_buffer);

    let bind_groups = LayerBindGroups {
        norm1_fwd,
        qkv_fwd,
        rope_fwd,
        qk_norm_fwd,
        attn_fwd,
        out_fwd,
        residual1_fwd,
        norm2_fwd,
        gate_up_fwd,
        swiglu_fwd,
        down_fwd,
        residual2_fwd,
        down_bwd_b,
        down_bwd_a,
        swiglu_bwd,
        gate_up_bwd_b,
        gate_up_bwd_a,
        norm2_bwd,
        norm2_gamma_sum,
        residual_bwd2,
        out_bwd_b,
        out_bwd_a,
        attn_bwd_q,
        attn_bwd_k,
        attn_bwd_v,
        rope_bwd,
        qk_norm_bwd,
        qkv_bwd_b,
        qkv_bwd_a,
        norm1_bwd,
        norm1_gamma_sum,
        residual_bwd1,
    };

    (weights, bind_groups)
}

/// One forward and one backward bind group per (layer, source) pair of the depth-mixing
/// graph: layer l mixes the embedding and the outputs of blocks 0..l-1.
fn prebake_mix(
    ctx: &Prebake,
    alpha: &Parameter,
    tensors: &GlobalTensors,
    acts: &[LayerActivations],
    mix: &[GpuBuffer],
    d_mix: &[GpuBuffer],
) -> (Vec<Vec<BindGroup>>, Vec<Vec<BindGroup>>) {
    let dev = &ctx.engine.device;
    let kernels = ctx.kernels;
    let count_vec4 = ((ctx.b_s * ctx.config.hidden_dim) / 4) as u32;

    let mut mix_fwd_bg = Vec::with_capacity(ctx.config.num_layers);
    let mut mix_bwd_bg = Vec::with_capacity(ctx.config.num_layers);
    for l in 0..ctx.config.num_layers {
        let mut fwd_row = Vec::with_capacity(l + 1);
        let mut bwd_row = Vec::with_capacity(l + 1);
        for j in 0..=l {
            let idx = (l * ctx.config.num_layers + j) as u32;
            let u_mix = make_uniform_buf(dev, "u_mix", &MixUniforms {
                count_vec4,
                idx,
                _pad0: 0,
                _pad1: 0,
            });

            let (src_x, dst_dx) = if j == 0 {
                (&tensors.x_embed.buffer, &tensors.d_x.buffer)
            } else {
                (&acts[j - 1].mlp_down.buffer, &acts[j - 1].d_mlp_down.buffer)
            };

            fwd_row.push(make_bind_group(
                dev,
                &kernels.mix_axpby_pipeline.get_bind_group_layout(0),
                "mix_fwd_bg",
                &[&u_mix, &alpha.val.buffer, src_x, &mix[l].buffer],
            ));

            bwd_row.push(make_bind_group(
                dev,
                &kernels.mix_dot_pipeline.get_bind_group_layout(0),
                "mix_bwd_bg",
                &[&u_mix, &alpha.val.buffer, &alpha.grad.buffer, &d_mix[l].buffer, src_x, dst_dx],
            ));
        }
        mix_fwd_bg.push(fwd_row);
        mix_bwd_bg.push(bwd_row);
    }

    (mix_fwd_bg, mix_bwd_bg)
}

/// Embedding, final norm, LM head and the cross-entropy that ties them together. Reads the
/// last block's output, so it can only run after every layer exists.
fn prebake_global(
    ctx: &Prebake,
    tensors: &GlobalTensors,
    last_acts: &LayerActivations,
) -> GlobalBindGroups {
    let dev = &ctx.engine.device;
    let kernels = ctx.kernels;
    let b_s = ctx.b_s;
    let d = ctx.config.hidden_dim;
    let vocab = ctx.config.vocab_size;

    // 1. Embedding Forward (128-bit vec4 memory bursts)
    let u_embed_fwd = make_uniform_buf(dev, "u_embed_fwd", &EmbeddingForwardUniforms {
        num_tokens: b_s as u32,
        dim_vec4: (d / 4) as u32,
        vocab_size: vocab as u32,
        _pad: 0,
    });
    let embed_fwd = make_bind_group(
        dev,
        &kernels.embedding_forward_pipeline.get_bind_group_layout(0),
        "embed_fwd_bg",
        &[&u_embed_fwd, &tensors.input_buf.buffer, &tensors.embed.val.buffer, &tensors.x_embed.buffer],
    );

    // 2. Final RMSNorm Forward
    let final_norm_fwd = ctx.normalise_bg(
        "final_norm_fwd",
        &last_acts.mlp_down.buffer,
        &tensors.final_norm.val.buffer,
        &tensors.x_final_norm.buffer,
        &tensors.rsqrt_final_norm.buffer,
    );

    // 3. LM Head Forward: [b_s, d] x [d, vocab] -> [b_s, vocab]
    let lm_head_fwd = ctx.gemm_fwd_bg(
        "lm_head_fwd",
        d,
        vocab,
        &tensors.x_final_norm.buffer,
        &tensors.lm_head.val.buffer,
        &tensors.logits.buffer,
    );

    // 4. Cross Entropy Forward & Backward
    let u_ce = make_uniform_buf(dev, "u_ce", &CrossEntropyUniforms {
        batch_seq: b_s as u32,
        vocab_size: vocab as u32,
        _pad0: 0,
        _pad1: 0,
    });
    let cross_entropy = make_bind_group(
        dev,
        &kernels.cross_entropy_layout(vocab),
        "cross_entropy_bg",
        &[&u_ce, &tensors.logits.buffer, &tensors.target_buf.buffer, &tensors.d_logits.buffer, &tensors.loss_scalar.buffer],
    );

    // 5. LM Head Backward B: d_lm_head = x_final_norm^T x d_logits
    let lm_head_bwd_b = ctx.gemm_bwd_b_bg(
        "lm_head_bwd_b",
        d,
        vocab,
        &tensors.x_final_norm.buffer,
        &tensors.d_logits.buffer,
        &tensors.lm_head.grad.buffer,
    );

    // 6. LM Head Backward A: d_x_head = d_logits x lm_head^T (scratch: d_x is the
    //    embedding gradient, accumulated by the depth-mixing scatter)
    let lm_head_bwd_a = ctx.gemm_bwd_a_bg(
        "lm_head_bwd_a",
        d,
        vocab,
        &tensors.d_logits.buffer,
        &tensors.lm_head.val.buffer,
        &tensors.d_x_head.buffer,
    );

    // 7. Final RMSNorm Backward
    let final_norm_bwd = ctx.normalise_bwd_bg(
        "final_norm_bwd",
        &tensors.d_x_head.buffer,
        &last_acts.mlp_down.buffer,
        &tensors.final_norm.val.buffer,
        &tensors.rsqrt_final_norm.buffer,
        &last_acts.d_mlp_down.buffer,
    );
    let final_norm_gamma_sum = ctx.gamma_sum(&tensors.final_norm.grad, "final_norm_gamma_sum");

    // 8. Embedding Backward
    let u_embed_bwd = make_uniform_buf(dev, "u_embed_bwd", &EmbeddingBackwardUniforms {
        num_tokens: b_s as u32,
        dim: d as u32,
        vocab_size: vocab as u32,
        _pad: 0,
    });
    let embed_bwd = make_bind_group(
        dev,
        &kernels.embedding_backward_pipeline.get_bind_group_layout(0),
        "embed_bwd_bg",
        &[&u_embed_bwd, &tensors.input_buf.buffer, &tensors.d_x.buffer, &tensors.embed.grad.buffer],
    );

    // 9. Weight tying. The head stays a parameter with its own buffers, so every node above is
    //    untouched; these two passes are what keeps it equal to `transpose(embed)`. The shapes
    //    are the model's own: a `vocab x d` master read as a `d x vocab` head, and the head's
    //    `d x vocab` gradient folded back into the master's `vocab x d` one.
    let (tie_refresh, tie_fold) = if ctx.config.tie_embeddings {
        let u_refresh = make_uniform_buf(dev, "u_tie_refresh", &TransposeUniforms {
            rows: vocab as u32,
            cols: d as u32,
            _pad0: 0,
            _pad1: 0,
        });
        let refresh = make_bind_group(
            dev,
            &kernels.transpose_pipeline.get_bind_group_layout(0),
            "tie_refresh_bg",
            &[&u_refresh, &tensors.embed.val.buffer, &tensors.lm_head.val.buffer],
        );
        let u_fold = make_uniform_buf(dev, "u_tie_fold", &TransposeUniforms {
            rows: d as u32,
            cols: vocab as u32,
            _pad0: 0,
            _pad1: 0,
        });
        let fold = make_bind_group(
            dev,
            &kernels.transpose_add_pipeline.get_bind_group_layout(0),
            "tie_fold_bg",
            &[&u_fold, &tensors.lm_head.grad.buffer, &tensors.embed.grad.buffer],
        );
        (Some(refresh), Some(fold))
    } else {
        (None, None)
    };

    GlobalBindGroups {
        embed_fwd,
        final_norm_fwd,
        lm_head_fwd,
        cross_entropy,
        lm_head_bwd_b,
        lm_head_bwd_a,
        final_norm_bwd,
        final_norm_gamma_sum,
        embed_bwd,
        tie_refresh,
        tie_fold,
    }
}

/// Muon state for the four hidden matrices of every layer, sharing one Newton-Schulz scratch.
fn build_muon(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    grad_sq: &GpuBuffer,
    layers: &[LayerWeights],
    config: &ModelConfig,
) -> (MuonScratch, Vec<MuonParam>) {
    let d = config.hidden_dim;
    let inter = config.intermediate_dim;
    let shapes = [(d, 3 * d), (d, d), (d, 2 * inter), (inter, d)];
    let scratch = MuonScratch::new(engine, &shapes);

    // The momentum passed here is a placeholder: `step_optimizer` pushes the live
    // `OptimConfig::muon_momentum` before every update, because the CLI only sets it after
    // the model is built.
    let mut muon = Vec::with_capacity(4 * layers.len());
    for w in layers {
        for (p, &(rows, cols)) in [&w.w_qkv, &w.w_o, &w.w_gate_up, &w.w_down].into_iter().zip(&shapes) {
            muon.push(MuonParam::new(engine, kernels, &scratch, grad_sq, p, rows, cols, OptimConfig::default().muon_momentum));
        }
    }
    (scratch, muon)
}

impl PolarisTransformer {
    /// Build every parameter, activation buffer and pre-baked bind group of the model.
    /// The body reads as the sequence of steps it performs; the bind-group details live in
    /// `prebake_layer`, `prebake_mix` and `prebake_global`.
    pub fn new(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        config: ModelConfig,
        batch_size: usize,
    ) -> Result<Self> {
        // Dimensions the kernels cannot handle fail here, before anything is allocated
        config.validate()?;

        let b_s = batch_size * config.seq_len;
        let d = config.hidden_dim;
        let vocab = config.vocab_size;

        // 1. Token buffers the trainer uploads into every step
        let dummy_tokens = vec![0u32; b_s];
        let input_buf = engine.create_u32_buffer_init("model_inputs", &dummy_tokens);
        let target_buf = engine.create_u32_buffer_init("model_targets", &dummy_tokens);

        // 2. Parameters shared by every block. Init as in the modded-nanogpt speedrun:
        //    unit-scale embeddings, 0.5/sqrt(fan_in) for input projections, and zero for
        //    every projection that writes into the residual stream (and the LM head), so
        //    each block starts as an identity and the first loss is ln(vocab).
        //    A tied head is the same numbers as the embedding, read the other way, so it can
        //    never start at zero. The first layer's RMSNorm renormalises the token vector to
        //    unit RMS, so the head's dot with its own row is exactly `hidden_dim * std` — the
        //    diagonal logit that decides the first loss. `1 / hidden_dim` puts that diagonal at
        //    one nat, which leaves the initial loss on the uniform baseline (7.607 against
        //    ln 2048 = 7.625). A unit-scale table starts with a 187-nat loss at d = 192, and
        //    even 1/sqrt(d) measured 13.5: neither can start uniform. The draws are the same
        //    stream either way, only scaled.
        let embed_std = if config.tie_embeddings { 1.0 / d as f32 } else { 1.0 };
        let grad_sq = engine.create_buffer("grad_sq_sum", 1);
        let embed = Parameter::rand_normal(engine, kernels, &grad_sq, "embed", vocab, d, embed_std);

        // Depth-mixing scalars: identity init means layer l reads only the output of block
        // l-1, so the mixed graph starts out exactly equal to the plain residual chain.
        let alpha_taps = config.num_layers * config.num_layers;
        let alpha_elements = alpha_taps.div_ceil(4) * 4;
        let mut alpha_init = vec![0.0f32; alpha_elements];
        for l in 0..config.num_layers {
            alpha_init[l * config.num_layers + l] = 1.0;
        }
        let alpha = Parameter::new(engine, kernels, &grad_sq, "depth_alpha", alpha_elements, &alpha_init);

        // 3. The depth-mixed residual stream and its gradient, one pair per block
        let mut mix = Vec::with_capacity(config.num_layers);
        let mut d_mix = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            mix.push(engine.create_buffer(&format!("l{}_mix", l), b_s * d));
            d_mix.push(engine.create_buffer(&format!("l{}_d_mix", l), b_s * d));
        }

        // 4. Global activations
        let x_embed = engine.create_buffer("x_embed", b_s * d);
        let x_final_norm = engine.create_buffer("x_final_norm", b_s * d);
        let rsqrt_final_norm = engine.create_buffer("rsqrt_final_norm", b_s);
        let logits = engine.create_buffer("logits", b_s * vocab);
        let d_logits = engine.create_buffer("d_logits", b_s * vocab);
        let loss_scalar = engine.create_buffer("loss_scalar", 1);
        let d_x = engine.create_buffer("d_x", b_s * d);
        let d_x_head = engine.create_buffer("d_x_head", b_s * d);

        let final_norm = Parameter::ones(engine, kernels, &grad_sq, "final_norm", d);
        let lm_head = Parameter::zeros(engine, kernels, &grad_sq, "lm_head", d * vocab);

        // 5. Context for the pre-bake helpers: shared scratch and the model dimensions
        let norm_groups = b_s.div_ceil(RMSNORM_BWD_ROWS);
        // The split-K `dB` partials: one `k x n` slice per split, shared by every node that
        // splits — the passes are ordered, so no two are ever in flight. `db_split_factor` is
        // the rule the dispatcher applies, so this always covers the split that runs.
        let db_partials = [(d, 3 * d), (d, d), (d, 2 * config.intermediate_dim), (config.intermediate_dim, d), (d, vocab)]
            .iter()
            .filter_map(|&(k, n)| KernelRegistry::db_split_factor(b_s, k, n).map(|s| s as usize * k * n))
            .max()
            .unwrap_or(1);
        let db_split_scratch = engine.create_buffer("db_split_partials", db_partials);
        let ctx = Prebake {
            engine,
            kernels,
            config: &config,
            batch_size,
            b_s,
            grad_sq: &grad_sq,
            norm_partials: engine.create_buffer("norm_dgamma_partials", norm_groups * d),
            db_split_scratch: &db_split_scratch,
            gamma_sum_uniform: make_uniform_buf(&engine.device, "u_gamma_sum", &ColumnSumUniforms {
                rows: norm_groups as u32,
                cols: d as u32,
                _pad0: 0,
                _pad1: 0,
            }),
        };

        // 6. Per-layer weights, activations and bind groups
        let mut layers = Vec::with_capacity(config.num_layers);
        let mut layer_acts = Vec::with_capacity(config.num_layers);
        let mut layer_bind_groups = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let acts = allocate_activations(&ctx, l);
            let (weights, bind_groups) = prebake_layer(&ctx, l, &acts, &mix[l], &d_mix[l]);
            layers.push(weights);
            layer_acts.push(acts);
            layer_bind_groups.push(bind_groups);
        }

        // 7. Depth-mixing bind groups, one pair per (layer, source)
        let global_tensors = GlobalTensors {
            input_buf: &input_buf,
            target_buf: &target_buf,
            embed: &embed,
            final_norm: &final_norm,
            lm_head: &lm_head,
            x_embed: &x_embed,
            x_final_norm: &x_final_norm,
            rsqrt_final_norm: &rsqrt_final_norm,
            logits: &logits,
            d_logits: &d_logits,
            loss_scalar: &loss_scalar,
            d_x: &d_x,
            d_x_head: &d_x_head,
        };
        let (mix_fwd_bg, mix_bwd_bg) =
            prebake_mix(&ctx, &alpha, &global_tensors, &layer_acts, &mix, &d_mix);

        // 8. Everything outside the block stack; the final norm and LM head read the last block
        let last_acts = layer_acts.last().expect("num_layers is validated to be at least 1");
        let global_bind_groups = prebake_global(&ctx, &global_tensors, last_acts);

        // 9. Muon state for the hidden matrices
        let (muon_scratch, muon) = build_muon(engine, kernels, &grad_sq, &layers, &config);

        // 10. Tying starts with the head as a faithful transpose of the master, so the very first
        //     forward reads the table it is about to train. Submitted, not waited on: the queue
        //     keeps the order and the first forward is submitted after this one.
        if let Some(bg) = &global_bind_groups.tie_refresh {
            let mut encoder = engine.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Tied LM Head Init"),
            });
            kernels.dispatch_transpose(&mut encoder, "Tied LM Head Init", bg, vocab as u32, d as u32);
            engine.queue.submit(std::iter::once(encoder.finish()));
        }

        Ok(Self {
            config,
            optim: OptimConfig::default(),
            embed,
            alpha,
            layers,
            final_norm,
            lm_head,
            input_buf,
            target_buf,
            x_embed,
            layer_acts,
            mix,
            d_mix,
            x_final_norm,
            rsqrt_final_norm,
            logits,
            d_logits,
            loss_scalar,
            d_x,
            d_x_head,
            grad_sq,
            muon_scratch,
            muon,
            subspace: None,
            layer_bind_groups,
            mix_fwd_bg,
            mix_bwd_bg,
            global_bind_groups,
            batch_size,
        })
    }
}
