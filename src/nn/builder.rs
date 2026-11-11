use super::config::ModelConfig;
use super::model::{
    GlobalBindGroups, OptimConfig, LayerActivations, LayerBindGroups, LayerWeights, PolarisTransformer,
};
use super::muon::{MuonParam, MuonScratch};
use super::param::Parameter;
use super::uniforms::*;
use crate::kernels::{KernelRegistry, RMSNORM_BWD_ROWS};
use crate::vulkan::{GpuBuffer, VulkanEngine};
use anyhow::Result;


impl PolarisTransformer {
    pub fn new(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        config: ModelConfig,
        batch_size: usize,
    ) -> Result<Self> {
        let b_s = batch_size * config.seq_len;
        let d = config.hidden_dim;
        let inter = config.intermediate_dim;
        let vocab = config.vocab_size;
        let seq = config.seq_len;
        let heads = config.num_heads;
        let head_d = config.head_dim;

        // Allocate Input and Target Token Buffers
        let dummy_tokens = vec![0u32; b_s];
        let input_buf = engine.create_u32_buffer_init("model_inputs", &dummy_tokens);
        let target_buf = engine.create_u32_buffer_init("model_targets", &dummy_tokens);

        // Init as in the modded-nanogpt speedrun: unit-scale embeddings, 0.5/sqrt(fan_in) for
        // input projections, and zero for every projection that writes into the residual stream
        // (and the LM head), so each block starts as an identity and the first loss is ln(vocab).
        let grad_sq = engine.create_buffer("grad_sq_sum", 1);
        let embed = Parameter::rand_normal(engine, kernels, &grad_sq, "embed", vocab, d, 1.0);

        // Depth-mixing scalars: identity init means layer l reads only the output of block
        // l-1, so the mixed graph starts out exactly equal to the plain residual chain.
        let alpha_taps = config.num_layers * config.num_layers;
        let alpha_elements = alpha_taps.div_ceil(4) * 4;
        let mut alpha_init = vec![0.0f32; alpha_elements];
        for l in 0..config.num_layers {
            alpha_init[l * config.num_layers + l] = 1.0;
        }
        let alpha = Parameter::new(engine, kernels, &grad_sq, "depth_alpha", alpha_elements, &alpha_init);

        let mut layers = Vec::with_capacity(config.num_layers);
        let mut layer_acts = Vec::with_capacity(config.num_layers);
        let mut mix = Vec::with_capacity(config.num_layers);
        let mut d_mix = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            mix.push(engine.create_buffer(&format!("l{}_mix", l), b_s * d));
            d_mix.push(engine.create_buffer(&format!("l{}_d_mix", l), b_s * d));
        }

        let std_in = 0.5 / (d as f32).sqrt();

        for l in 0..config.num_layers {
            let weights = LayerWeights {
                attn_norm: Parameter::ones(engine, kernels, &grad_sq, &format!("l{}_attn_norm", l), d),
                w_qkv: Parameter::rand_normal(engine, kernels, &grad_sq, &format!("l{}_wqkv", l), d, 3 * d, std_in),
                w_o: Parameter::zeros(engine, kernels, &grad_sq, &format!("l{}_wo", l), d * d),
                mlp_norm: Parameter::ones(engine, kernels, &grad_sq, &format!("l{}_mlp_norm", l), d),
                w_gate_up: Parameter::rand_normal(engine, kernels, &grad_sq, &format!("l{}_wgate_up", l), d, 2 * inter, std_in),
                w_down: Parameter::zeros(engine, kernels, &grad_sq, &format!("l{}_wdown", l), inter * d),
            };

            let acts = LayerActivations {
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
            };

            layers.push(weights);
            layer_acts.push(acts);
        }

        let final_norm = Parameter::ones(engine, kernels, &grad_sq, "final_norm", d);
        let lm_head = Parameter::zeros(engine, kernels, &grad_sq, "lm_head", d * vocab);

        let x_embed = engine.create_buffer("x_embed", b_s * d);
        let x_final_norm = engine.create_buffer("x_final_norm", b_s * d);
        let rsqrt_final_norm = engine.create_buffer("rsqrt_final_norm", b_s);
        let logits = engine.create_buffer("logits", b_s * vocab);
        let d_logits = engine.create_buffer("d_logits", b_s * vocab);
        let loss_scalar = engine.create_buffer("loss_scalar", 1);
        let d_x = engine.create_buffer("d_x", b_s * d);
        let d_x_head = engine.create_buffer("d_x_head", b_s * d);

        // =========================================================================
        // PRE-BAKE ALL LAYER BIND GROUPS & UNIFORM BUFFERS
        // =========================================================================
        let mut layer_bind_groups = Vec::with_capacity(config.num_layers);

        // RMSNorm backward writes one dgamma partial per row group; every norm reuses this
        let norm_groups = b_s.div_ceil(RMSNORM_BWD_ROWS);
        let norm_partials = engine.create_buffer("norm_dgamma_partials", norm_groups * d);
        let u_gamma_sum = make_uniform_buf(&engine.device, "u_gamma_sum", &ColumnSumUniforms {
            rows: norm_groups as u32,
            cols: d as u32,
            _pad0: 0,
            _pad1: 0,
        });
        let gamma_sum_bg = |grad: &GpuBuffer, label: &str| {
            make_bind_group(
                &engine.device,
                &kernels.column_sum_pipeline.get_bind_group_layout(0),
                label,
                &[&u_gamma_sum, &norm_partials.buffer, &grad.buffer],
            )
        };

        for l in 0..config.num_layers {
            let acts = &layer_acts[l];
            let weights = &layers[l];

            // Every block reads the depth-mixed stream, and its input gradient lands in a
            // dedicated buffer that the mixing scatter then distributes to all sources.
            let cur_x_buffer = &mix[l].buffer;
            let prev_d_x_buffer = &d_mix[l].buffer;

            // 1. RMSNorm 1 Forward
            let u_norm1_fwd = make_uniform_buf(&engine.device, "u_norm1_fwd", &RmsNormUniforms {
                rows: b_s as u32,
                dim: d as u32,
                eps: config.eps,
                rows_per_group: RMSNORM_BWD_ROWS as u32,
            });
            let norm1_fwd = make_bind_group(
                &engine.device,
                &kernels.rmsnorm_forward_pipeline.get_bind_group_layout(0),
                "norm1_fwd_bg",
                &[&u_norm1_fwd, cur_x_buffer, &weights.attn_norm.val.buffer, &acts.norm1_out.buffer, &acts.rsqrt_norm1.buffer],
            );

            // 2. QKV Projection Forward: [b_s, d] x [d, 3*d] -> [b_s, 3*d]
            let u_qkv_fwd = make_uniform_buf(&engine.device, "u_qkv_fwd", &GemmUniforms {
                m: b_s as u32,
                k: d as u32,
                n: (3 * d) as u32,
                _pad: 0,
            });
            let qkv_fwd = make_bind_group(
                &engine.device,
                &kernels.gemm_forward_layout(d as usize, 3 * d as usize),
                "qkv_fwd_bg",
                &[&u_qkv_fwd, &acts.norm1_out.buffer, &weights.w_qkv.val.buffer, &acts.qkv.buffer],
            );

            // 3. RoPE Forward
            let u_rope_fwd = make_uniform_buf(&engine.device, "u_rope_fwd", &RoPEUniforms {
                batch_seq: b_s as u32,
                num_heads: heads as u32,
                head_dim: head_d as u32,
                seq_len: seq as u32,
                sign: 1.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let rope_fwd = make_bind_group(
                &engine.device,
                &kernels.rope_pipeline.get_bind_group_layout(0),
                "rope_fwd_bg",
                &[&u_rope_fwd, &acts.qkv.buffer],
            );

            // 3b. QK-Norm (after RoPE; see QK_NORM_FORWARD_WGSL)
            let u_qk_norm = make_uniform_buf(&engine.device, "u_qk_norm", &QkNormUniforms {
                batch_seq: b_s as u32,
                num_heads: heads as u32,
                head_dim: head_d as u32,
                eps: config.eps,
            });
            let qk_norm_fwd = make_bind_group(
                &engine.device,
                &kernels.qk_norm_forward_pipeline.get_bind_group_layout(0),
                "qk_norm_fwd_bg",
                &[&u_qk_norm, &acts.qkv.buffer, &acts.rsqrt_qk.buffer],
            );
            let qk_norm_bwd = make_bind_group(
                &engine.device,
                &kernels.qk_norm_backward_pipeline.get_bind_group_layout(0),
                "qk_norm_bwd_bg",
                &[&u_qk_norm, &acts.qkv.buffer, &acts.rsqrt_qk.buffer, &acts.d_qkv.buffer],
            );

            // 4. Attention Forward
            let u_attn_fwd = make_uniform_buf(&engine.device, "u_attn_fwd", &AttnUniforms {
                batch_size: batch_size as u32,
                seq_len: seq as u32,
                num_heads: heads as u32,
                head_dim: head_d as u32,
                scale: 1.0 / (head_d as f32).sqrt(),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let attn_fwd = make_bind_group(
                &engine.device,
                &kernels.attn_forward_pipeline.get_bind_group_layout(0),
                "attn_fwd_bg",
                &[&u_attn_fwd, &acts.qkv.buffer, &acts.attn_context.buffer, &acts.attn_lse.buffer],
            );

            // 5. Out Projection Forward: [b_s, d] x [d, d] -> [b_s, d]
            let u_out_fwd = make_uniform_buf(&engine.device, "u_out_fwd", &GemmUniforms {
                m: b_s as u32,
                k: d as u32,
                n: d as u32,
                _pad: 0,
            });
            let out_fwd = make_bind_group(
                &engine.device,
                &kernels.gemm_forward_layout(d as usize, d as usize),
                "out_fwd_bg",
                &[&u_out_fwd, &acts.attn_context.buffer, &weights.w_o.val.buffer, &acts.attn_proj.buffer],
            );

            // 6. Residual 1 Forward: attn_proj += cur_x
            let u_res1_fwd = make_uniform_buf(&engine.device, "u_res1_fwd", &AddTensorsUniforms {
                count_vec4: ((b_s * d) / 4) as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let residual1_fwd = make_bind_group(
                &engine.device,
                &kernels.add_tensors_pipeline.get_bind_group_layout(0),
                "res1_fwd_bg",
                &[&u_res1_fwd, cur_x_buffer, &acts.attn_proj.buffer],
            );

            // 7. RMSNorm 2 Forward
            let u_norm2_fwd = make_uniform_buf(&engine.device, "u_norm2_fwd", &RmsNormUniforms {
                rows: b_s as u32,
                dim: d as u32,
                eps: config.eps,
                rows_per_group: RMSNORM_BWD_ROWS as u32,
            });
            let norm2_fwd = make_bind_group(
                &engine.device,
                &kernels.rmsnorm_forward_pipeline.get_bind_group_layout(0),
                "norm2_fwd_bg",
                &[&u_norm2_fwd, &acts.attn_proj.buffer, &weights.mlp_norm.val.buffer, &acts.norm2_out.buffer, &acts.rsqrt_norm2.buffer],
            );

            // 8. Fused Gate-Up Forward: [b_s, d] x [d, 2*inter] -> [b_s, 2*inter]
            let u_gate_up_fwd = make_uniform_buf(&engine.device, "u_gate_up_fwd", &GemmUniforms {
                m: b_s as u32,
                k: d as u32,
                n: (2 * inter) as u32,
                _pad: 0,
            });
            let gate_up_fwd = make_bind_group(
                &engine.device,
                &kernels.gemm_forward_layout(d as usize, 2 * inter as usize),
                "gate_up_fwd_bg",
                &[&u_gate_up_fwd, &acts.norm2_out.buffer, &weights.w_gate_up.val.buffer, &acts.gate_up.buffer],
            );

            // 9. Fused SwiGLU Forward
            let u_swiglu_fwd = make_uniform_buf(&engine.device, "u_swiglu_fwd", &SwiGLUUniforms {
                rows: b_s as u32,
                inter_dim_vec4: (inter / 4) as u32,
                _pad0: 0,
                _pad1: 0,
            });
            let swiglu_fwd = make_bind_group(
                &engine.device,
                &kernels.swiglu_forward_pipeline.get_bind_group_layout(0),
                "swiglu_fwd_bg",
                &[&u_swiglu_fwd, &acts.gate_up.buffer, &acts.swiglu_out.buffer],
            );

            // 10. Down Projection Forward: [b_s, inter] x [inter, d] -> [b_s, d]
            let u_down_fwd = make_uniform_buf(&engine.device, "u_down_fwd", &GemmUniforms {
                m: b_s as u32,
                k: inter as u32,
                n: d as u32,
                _pad: 0,
            });
            let down_fwd = make_bind_group(
                &engine.device,
                &kernels.gemm_forward_layout(inter as usize, d as usize),
                "down_fwd_bg",
                &[&u_down_fwd, &acts.swiglu_out.buffer, &weights.w_down.val.buffer, &acts.mlp_down.buffer],
            );

            // 11. Residual 2 Forward: mlp_down += attn_proj
            let u_res2_fwd = make_uniform_buf(&engine.device, "u_res2_fwd", &AddTensorsUniforms {
                count_vec4: ((b_s * d) / 4) as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let residual2_fwd = make_bind_group(
                &engine.device,
                &kernels.add_tensors_pipeline.get_bind_group_layout(0),
                "res2_fwd_bg",
                &[&u_res2_fwd, &acts.attn_proj.buffer, &acts.mlp_down.buffer],
            );

            // -----------------------------------------------------------------
            // BACKWARD PASS BIND GROUPS
            // -----------------------------------------------------------------

            // 12. Down Projection Backward B: d_w_down = swiglu_out^T x d_mlp_down
            let u_down_bwd_b = make_uniform_buf(&engine.device, "u_down_bwd_b", &GemmUniforms {
                m: b_s as u32,
                k: inter as u32,
                n: d as u32,
                _pad: 0,
            });
            let down_bwd_b = make_bind_group(
                &engine.device,
                &kernels.gemm_backward_b_layout(inter as usize, d as usize),
                "down_bwd_b_bg",
                &[&u_down_bwd_b, &acts.swiglu_out.buffer, &acts.d_mlp_down.buffer, &weights.w_down.grad.buffer],
            );

            // 13. Down Projection Backward A: d_swiglu = d_mlp_down x w_down^T
            let u_down_bwd_a = make_uniform_buf(&engine.device, "u_down_bwd_a", &GemmUniforms {
                m: b_s as u32,
                k: inter as u32,
                n: d as u32,
                _pad: 0,
            });
            let down_bwd_a = make_bind_group(
                &engine.device,
                &kernels.gemm_backward_a_layout(inter as usize, d as usize),
                "down_bwd_a_bg",
                &[&u_down_bwd_a, &acts.d_mlp_down.buffer, &weights.w_down.val.buffer, &acts.d_swiglu.buffer],
            );

            // 14. Fused SwiGLU Backward
            let u_swiglu_bwd = make_uniform_buf(&engine.device, "u_swiglu_bwd", &SwiGLUUniforms {
                rows: b_s as u32,
                inter_dim_vec4: (inter / 4) as u32,
                _pad0: 0,
                _pad1: 0,
            });
            let swiglu_bwd = make_bind_group(
                &engine.device,
                &kernels.swiglu_backward_pipeline.get_bind_group_layout(0),
                "swiglu_bwd_bg",
                &[&u_swiglu_bwd, &acts.d_swiglu.buffer, &acts.gate_up.buffer, &acts.d_gate_up.buffer],
            );

            // 15. Fused Gate-Up Backward B: d_w_gate_up = norm2_out^T x d_gate_up
            let u_gate_up_bwd_b = make_uniform_buf(&engine.device, "u_gate_up_bwd_b", &GemmUniforms {
                m: b_s as u32,
                k: d as u32,
                n: (2 * inter) as u32,
                _pad: 0,
            });
            let gate_up_bwd_b = make_bind_group(
                &engine.device,
                &kernels.gemm_backward_b_layout(d as usize, 2 * inter as usize),
                "gate_up_bwd_b_bg",
                &[&u_gate_up_bwd_b, &acts.norm2_out.buffer, &acts.d_gate_up.buffer, &weights.w_gate_up.grad.buffer],
            );

            // 16. Fused Gate-Up Backward A: d_norm2_out = d_gate_up x w_gate_up^T
            let u_gate_up_bwd_a = make_uniform_buf(&engine.device, "u_gate_up_bwd_a", &GemmUniforms {
                m: b_s as u32,
                k: d as u32,
                n: (2 * inter) as u32,
                _pad: 0,
            });
            let gate_up_bwd_a = make_bind_group(
                &engine.device,
                &kernels.gemm_backward_a_layout(d as usize, 2 * inter as usize),
                "gate_up_bwd_a_bg",
                &[&u_gate_up_bwd_a, &acts.d_gate_up.buffer, &weights.w_gate_up.val.buffer, &acts.d_norm2_out.buffer],
            );

            // 17. RMSNorm 2 Backward
            let u_norm2_bwd = make_uniform_buf(&engine.device, "u_norm2_bwd", &RmsNormUniforms {
                rows: b_s as u32,
                dim: d as u32,
                eps: config.eps,
                rows_per_group: RMSNORM_BWD_ROWS as u32,
            });
            let norm2_bwd = make_bind_group(
                &engine.device,
                &kernels.rmsnorm_backward_pipeline.get_bind_group_layout(0),
                "norm2_bwd_bg",
                &[&u_norm2_bwd, &acts.d_norm2_out.buffer, &acts.attn_proj.buffer, &weights.mlp_norm.val.buffer, &acts.rsqrt_norm2.buffer, &acts.d_attn_proj.buffer, &norm_partials.buffer],
            );
            let norm2_gamma_sum = gamma_sum_bg(&weights.mlp_norm.grad, "norm2_gamma_sum_bg");

            // 18. Residual Backward 2: d_attn_proj += d_mlp_down
            let u_res_bwd2 = make_uniform_buf(&engine.device, "u_res_bwd2", &AddTensorsUniforms {
                count_vec4: ((b_s * d) / 4) as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let residual_bwd2 = make_bind_group(
                &engine.device,
                &kernels.add_tensors_pipeline.get_bind_group_layout(0),
                "res_bwd2_bg",
                &[&u_res_bwd2, &acts.d_mlp_down.buffer, &acts.d_attn_proj.buffer],
            );

            // 19. Out Projection Backward B: d_w_o = attn_context^T x d_attn_proj
            let u_out_bwd_b = make_uniform_buf(&engine.device, "u_out_bwd_b", &GemmUniforms {
                m: b_s as u32,
                k: d as u32,
                n: d as u32,
                _pad: 0,
            });
            let out_bwd_b = make_bind_group(
                &engine.device,
                &kernels.gemm_backward_b_layout(d as usize, d as usize),
                "out_bwd_b_bg",
                &[&u_out_bwd_b, &acts.attn_context.buffer, &acts.d_attn_proj.buffer, &weights.w_o.grad.buffer],
            );

            // 20. Out Projection Backward A: d_attn_context = d_attn_proj x w_o^T
            let u_out_bwd_a = make_uniform_buf(&engine.device, "u_out_bwd_a", &GemmUniforms {
                m: b_s as u32,
                k: d as u32,
                n: d as u32,
                _pad: 0,
            });
            let out_bwd_a = make_bind_group(
                &engine.device,
                &kernels.gemm_backward_a_layout(d as usize, d as usize),
                "out_bwd_a_bg",
                &[&u_out_bwd_a, &acts.d_attn_proj.buffer, &weights.w_o.val.buffer, &acts.d_attn_context.buffer],
            );

            // 21. Attention Backward
            let u_attn_bwd = make_uniform_buf(&engine.device, "u_attn_bwd", &AttnUniforms {
                batch_size: batch_size as u32,
                seq_len: seq as u32,
                num_heads: heads as u32,
                head_dim: head_d as u32,
                scale: 1.0 / (head_d as f32).sqrt(),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let attn_bwd_q = make_bind_group(
                &engine.device,
                &kernels.attn_backward_dq_pipeline.get_bind_group_layout(0),
                "attn_bwd_q_bg",
                &[&u_attn_bwd, &acts.d_attn_context.buffer, &acts.qkv.buffer, &acts.attn_context.buffer, &acts.attn_lse.buffer, &acts.d_qkv.buffer],
            );
            let attn_bwd_k = make_bind_group(
                &engine.device,
                &kernels.attn_backward_dk_pipeline.get_bind_group_layout(0),
                "attn_bwd_k_bg",
                &[&u_attn_bwd, &acts.d_attn_context.buffer, &acts.qkv.buffer, &acts.attn_context.buffer, &acts.attn_lse.buffer, &acts.d_qkv.buffer],
            );
            let attn_bwd_v = make_bind_group(
                &engine.device,
                &kernels.attn_backward_dv_pipeline.get_bind_group_layout(0),
                "attn_bwd_v_bg",
                &[&u_attn_bwd, &acts.d_attn_context.buffer, &acts.qkv.buffer, &acts.attn_lse.buffer, &acts.d_qkv.buffer],
            );

            // 22. RoPE Backward: sign = -1.0
            let u_rope_bwd = make_uniform_buf(&engine.device, "u_rope_bwd", &RoPEUniforms {
                batch_seq: b_s as u32,
                num_heads: heads as u32,
                head_dim: head_d as u32,
                seq_len: seq as u32,
                sign: -1.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let rope_bwd = make_bind_group(
                &engine.device,
                &kernels.rope_pipeline.get_bind_group_layout(0),
                "rope_bwd_bg",
                &[&u_rope_bwd, &acts.d_qkv.buffer],
            );

            // 23. QKV Projection Backward B: d_w_qkv = norm1_out^T x d_qkv
            let u_qkv_bwd_b = make_uniform_buf(&engine.device, "u_qkv_bwd_b", &GemmUniforms {
                m: b_s as u32,
                k: d as u32,
                n: (3 * d) as u32,
                _pad: 0,
            });
            let qkv_bwd_b = make_bind_group(
                &engine.device,
                &kernels.gemm_backward_b_layout(d as usize, 3 * d as usize),
                "qkv_bwd_b_bg",
                &[&u_qkv_bwd_b, &acts.norm1_out.buffer, &acts.d_qkv.buffer, &weights.w_qkv.grad.buffer],
            );

            // 24. QKV Projection Backward A: d_norm1_out = d_qkv x w_qkv^T
            let u_qkv_bwd_a = make_uniform_buf(&engine.device, "u_qkv_bwd_a", &GemmUniforms {
                m: b_s as u32,
                k: d as u32,
                n: (3 * d) as u32,
                _pad: 0,
            });
            let qkv_bwd_a = make_bind_group(
                &engine.device,
                &kernels.gemm_backward_a_layout(d as usize, 3 * d as usize),
                "qkv_bwd_a_bg",
                &[&u_qkv_bwd_a, &acts.d_qkv.buffer, &weights.w_qkv.val.buffer, &acts.d_norm1_out.buffer],
            );

            // 25. RMSNorm 1 Backward
            let u_norm1_bwd = make_uniform_buf(&engine.device, "u_norm1_bwd", &RmsNormUniforms {
                rows: b_s as u32,
                dim: d as u32,
                eps: config.eps,
                rows_per_group: RMSNORM_BWD_ROWS as u32,
            });
            let norm1_bwd = make_bind_group(
                &engine.device,
                &kernels.rmsnorm_backward_pipeline.get_bind_group_layout(0),
                "norm1_bwd_bg",
                &[&u_norm1_bwd, &acts.d_norm1_out.buffer, cur_x_buffer, &weights.attn_norm.val.buffer, &acts.rsqrt_norm1.buffer, prev_d_x_buffer, &norm_partials.buffer],
            );
            let norm1_gamma_sum = gamma_sum_bg(&weights.attn_norm.grad, "norm1_gamma_sum_bg");

            // 26. Residual Backward 1: prev_d_x += d_attn_proj
            let u_res_bwd1 = make_uniform_buf(&engine.device, "u_res_bwd1", &AddTensorsUniforms {
                count_vec4: ((b_s * d) / 4) as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let residual_bwd1 = make_bind_group(
                &engine.device,
                &kernels.add_tensors_pipeline.get_bind_group_layout(0),
                "res_bwd1_bg",
                &[&u_res_bwd1, &acts.d_attn_proj.buffer, prev_d_x_buffer],
            );

            layer_bind_groups.push(LayerBindGroups {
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
            });
        }

        // =========================================================================
        // PRE-BAKE DEPTH-MIX BIND GROUPS (one per (layer, source) pair)
        // =========================================================================
        let mix_count_vec4 = ((b_s * d) / 4) as u32;
        let mut mix_fwd_bg = Vec::with_capacity(config.num_layers);
        let mut mix_bwd_bg = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let mut fwd_row = Vec::with_capacity(l + 1);
            let mut bwd_row = Vec::with_capacity(l + 1);
            for j in 0..=l {
                let idx = (l * config.num_layers + j) as u32;
                let u_mix = make_uniform_buf(&engine.device, "u_mix", &MixUniforms {
                    count_vec4: mix_count_vec4,
                    idx,
                    _pad0: 0,
                    _pad1: 0,
                });

                let (src_x, dst_dx) = if j == 0 {
                    (&x_embed.buffer, &d_x.buffer)
                } else {
                    (&layer_acts[j - 1].mlp_down.buffer, &layer_acts[j - 1].d_mlp_down.buffer)
                };

                fwd_row.push(make_bind_group(
                    &engine.device,
                    &kernels.mix_axpby_pipeline.get_bind_group_layout(0),
                    "mix_fwd_bg",
                    &[&u_mix, &alpha.val.buffer, src_x, &mix[l].buffer],
                ));

                bwd_row.push(make_bind_group(
                    &engine.device,
                    &kernels.mix_dot_pipeline.get_bind_group_layout(0),
                    "mix_bwd_bg",
                    &[&u_mix, &alpha.val.buffer, &alpha.grad.buffer, &d_mix[l].buffer, src_x, dst_dx],
                ));
            }
            mix_fwd_bg.push(fwd_row);
            mix_bwd_bg.push(bwd_row);
        }

        // =========================================================================
        // PRE-BAKE GLOBAL BIND GROUPS
        // =========================================================================
        let final_layer_idx = config.num_layers - 1;
        let last_acts = &layer_acts[final_layer_idx];

        // 1. Embedding Forward (128-bit vec4 memory bursts)
        let u_embed_fwd = make_uniform_buf(&engine.device, "u_embed_fwd", &EmbeddingForwardUniforms {
            num_tokens: b_s as u32,
            dim_vec4: (d / 4) as u32,
            vocab_size: vocab as u32,
            _pad: 0,
        });
        let embed_fwd = make_bind_group(
            &engine.device,
            &kernels.embedding_forward_pipeline.get_bind_group_layout(0),
            "embed_fwd_bg",
            &[&u_embed_fwd, &input_buf.buffer, &embed.val.buffer, &x_embed.buffer],
        );

        // 2. Final RMSNorm Forward
        let u_final_norm_fwd = make_uniform_buf(&engine.device, "u_final_norm_fwd", &RmsNormUniforms {
            rows: b_s as u32,
            dim: d as u32,
            eps: config.eps,
            rows_per_group: RMSNORM_BWD_ROWS as u32,
        });
        let final_norm_fwd = make_bind_group(
            &engine.device,
            &kernels.rmsnorm_forward_pipeline.get_bind_group_layout(0),
            "final_norm_fwd_bg",
            &[&u_final_norm_fwd, &last_acts.mlp_down.buffer, &final_norm.val.buffer, &x_final_norm.buffer, &rsqrt_final_norm.buffer],
        );

        // 3. LM Head Forward: [b_s, d] x [d, vocab] -> [b_s, vocab]
        let u_lm_head_fwd = make_uniform_buf(&engine.device, "u_lm_head_fwd", &GemmUniforms {
            m: b_s as u32,
            k: d as u32,
            n: vocab as u32,
            _pad: 0,
        });
        let lm_head_fwd = make_bind_group(
            &engine.device,
            &kernels.gemm_forward_layout(d as usize, vocab as usize),
            "lm_head_fwd_bg",
            &[&u_lm_head_fwd, &x_final_norm.buffer, &lm_head.val.buffer, &logits.buffer],
        );

        // 4. Cross Entropy Forward & Backward
        let u_ce = make_uniform_buf(&engine.device, "u_ce", &CrossEntropyUniforms {
            batch_seq: b_s as u32,
            vocab_size: vocab as u32,
            _pad0: 0,
            _pad1: 0,
        });
        let cross_entropy = make_bind_group(
            &engine.device,
            &kernels.cross_entropy_forward_backward_pipeline.get_bind_group_layout(0),
            "cross_entropy_bg",
            &[&u_ce, &logits.buffer, &target_buf.buffer, &d_logits.buffer, &loss_scalar.buffer],
        );

        // 5. LM Head Backward B: d_lm_head = x_final_norm^T x d_logits
        let u_lm_head_bwd_b = make_uniform_buf(&engine.device, "u_lm_head_bwd_b", &GemmUniforms {
            m: b_s as u32,
            k: d as u32,
            n: vocab as u32,
            _pad: 0,
        });
        let lm_head_bwd_b = make_bind_group(
            &engine.device,
            &kernels.gemm_backward_b_layout(d as usize, vocab as usize),
            "lm_head_bwd_b_bg",
            &[&u_lm_head_bwd_b, &x_final_norm.buffer, &d_logits.buffer, &lm_head.grad.buffer],
        );

        // 6. LM Head Backward A: d_x_head = d_logits x lm_head^T (scratch: d_x is the
        //    embedding gradient, accumulated by the depth-mixing scatter below)
        let u_lm_head_bwd_a = make_uniform_buf(&engine.device, "u_lm_head_bwd_a", &GemmUniforms {
            m: b_s as u32,
            k: d as u32,
            n: vocab as u32,
            _pad: 0,
        });
        let lm_head_bwd_a = make_bind_group(
            &engine.device,
            &kernels.gemm_backward_a_layout(d as usize, vocab as usize),
            "lm_head_bwd_a_bg",
            &[&u_lm_head_bwd_a, &d_logits.buffer, &lm_head.val.buffer, &d_x_head.buffer],
        );

        // 7. Final RMSNorm Backward
        let u_final_norm_bwd = make_uniform_buf(&engine.device, "u_final_norm_bwd", &RmsNormUniforms {
            rows: b_s as u32,
            dim: d as u32,
            eps: config.eps,
            rows_per_group: RMSNORM_BWD_ROWS as u32,
        });
        let final_norm_bwd = make_bind_group(
            &engine.device,
            &kernels.rmsnorm_backward_pipeline.get_bind_group_layout(0),
            "final_norm_bwd_bg",
            &[&u_final_norm_bwd, &d_x_head.buffer, &last_acts.mlp_down.buffer, &final_norm.val.buffer, &rsqrt_final_norm.buffer, &last_acts.d_mlp_down.buffer, &norm_partials.buffer],
        );
        let final_norm_gamma_sum = gamma_sum_bg(&final_norm.grad, "final_norm_gamma_sum_bg");

        // 8. Embedding Backward
        let u_embed_bwd = make_uniform_buf(&engine.device, "u_embed_bwd", &EmbeddingBackwardUniforms {
            num_tokens: b_s as u32,
            dim: d as u32,
            vocab_size: vocab as u32,
            _pad: 0,
        });
        let embed_bwd = make_bind_group(
            &engine.device,
            &kernels.embedding_backward_pipeline.get_bind_group_layout(0),
            "embed_bwd_bg",
            &[&u_embed_bwd, &input_buf.buffer, &d_x.buffer, &embed.grad.buffer],
        );

        let muon_shapes = [(d, 3 * d), (d, d), (d, 2 * inter), (inter, d)];
        let muon_scratch = MuonScratch::new(engine, &muon_shapes);
        let mut muon = Vec::with_capacity(4 * config.num_layers);
        for w in &layers {
            for (p, &(rows, cols)) in [&w.w_qkv, &w.w_o, &w.w_gate_up, &w.w_down].into_iter().zip(&muon_shapes) {
                muon.push(MuonParam::new(engine, kernels, &muon_scratch, &grad_sq, p, rows, cols, OptimConfig::default().muon_momentum));
            }
        }

        let global_bind_groups = GlobalBindGroups {
            embed_fwd,
            final_norm_fwd,
            lm_head_fwd,
            cross_entropy,
            lm_head_bwd_b,
            lm_head_bwd_a,
            final_norm_bwd,
            final_norm_gamma_sum,
            embed_bwd,
        };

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
            layer_bind_groups,
            mix_fwd_bg,
            mix_bwd_bg,
            global_bind_groups,
            batch_size,
        })
    }
}
