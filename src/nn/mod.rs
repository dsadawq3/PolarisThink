mod muon;

pub use muon::{MuonParam, MuonScratch};

use crate::kernels::{KernelRegistry, RMSNORM_BWD_ROWS, SQNORM_GROUPS};
use crate::vulkan::{GpuBuffer, VulkanEngine};
use anyhow::Result;
use rand::Rng;
use wgpu::util::DeviceExt;
use wgpu::*;

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    pub eps: f32,
    /// RMS-normalize Q and K per head; checkpoints trained before it existed need false
    pub qk_norm: bool,
    /// Learn the depth-mixing weights (attention over previous layer outputs).
    /// With the identity initialisation this flag only controls whether the scalars move.
    pub train_depth_mix: bool,
}

impl ModelConfig {
    pub fn new(
        vocab_size: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_layers: usize,
        num_heads: usize,
        seq_len: usize,
    ) -> Self {
        assert!(
            hidden_dim.is_multiple_of(num_heads),
            "hidden_dim must be divisible by num_heads"
        );
        let head_dim = hidden_dim / num_heads;
        assert!(hidden_dim <= 1024, "hidden_dim must be <= 1024 (RMSNorm backward keeps 16 values per lane)");
        // The attention kernels keep one head row in registers as 16 x vec4
        assert!(
            head_dim <= 64 && head_dim % 4 == 0,
            "head_dim (hidden_dim / num_heads) must be <= 64 and divisible by 4, got {head_dim}"
        );
        Self {
            vocab_size,
            hidden_dim,
            intermediate_dim,
            num_layers,
            num_heads,
            head_dim,
            seq_len,
            eps: 1e-5,
            qk_norm: true,
            train_depth_mix: false,
        }
    }

    pub fn total_parameters(&self) -> usize {
        let embedding_params = self.vocab_size * self.hidden_dim;
        let per_layer = (self.hidden_dim) // attn_norm
            + (self.hidden_dim * self.hidden_dim * 3) // fused QKV projection
            + (self.hidden_dim * self.hidden_dim) // O projection
            + (self.hidden_dim) // mlp_norm
            + (self.hidden_dim * self.intermediate_dim * 2) // fused gate_up projection
            + (self.intermediate_dim * self.hidden_dim); // down projection
        let final_norm_params = self.hidden_dim;
        let lm_head_params = self.hidden_dim * self.vocab_size;

        embedding_params + (self.num_layers * per_layer) + final_norm_params + lm_head_params
    }
}

// =========================================================================
// POD UNIFORM STRUCTS FOR PRE-BAKED BUFFERS
// =========================================================================

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GemmUniforms {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RmsNormUniforms {
    pub rows: u32,
    pub dim: u32,
    pub eps: f32,
    /// only read by the backward kernel
    pub rows_per_group: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColumnSumUniforms {
    pub rows: u32,
    pub cols: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RoPEUniforms {
    pub batch_seq: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
    pub sign: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AttnUniforms {
    pub batch_size: u32,
    pub seq_len: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SwiGLUUniforms {
    pub rows: u32,
    pub inter_dim_vec4: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EmbeddingForwardUniforms {
    pub num_tokens: u32,
    pub dim_vec4: u32,
    pub vocab_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EmbeddingBackwardUniforms {
    pub num_tokens: u32,
    pub dim: u32,
    pub vocab_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CrossEntropyUniforms {
    pub batch_seq: u32,
    pub vocab_size: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AddTensorsUniforms {
    pub count_vec4: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MixUniforms {
    pub count_vec4: u32,
    /// index into the depth-mixing scalar table, baked once per (layer, source) pair
    pub idx: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AdamWUniforms {
    pub count_vec4: u32,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step: f32,
    pub max_grad_norm: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QkNormUniforms {
    pub batch_seq: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub eps: f32,
}

fn make_uniform_buf<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    val: &T,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(val),
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    })
}

fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    buffers: &[&wgpu::Buffer],
) -> BindGroup {
    let entries: Vec<BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();

    device.create_bind_group(&BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

pub struct Parameter {
    pub val: GpuBuffer,
    pub grad: GpuBuffer,
    pub m: GpuBuffer,
    pub v: GpuBuffer,
    pub elements: usize,
    pub adamw_uniform_buf: wgpu::Buffer,
    pub adamw_bind_group: BindGroup,
    pub sqnorm_bind_group: BindGroup,
}

impl Parameter {
    /// `grad_sq` is the model-wide scalar that collects the sum of squared gradients
    /// for global-norm clipping; every parameter adds into it and AdamW reads it back.
    pub fn new(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        grad_sq: &GpuBuffer,
        label: &str,
        elements: usize,
        initial_data: &[f32],
    ) -> Self {
        let val = engine.create_buffer_init(&format!("{}_val", label), initial_data);
        let zeros = vec![0.0f32; elements];
        let grad = engine.create_buffer_init(&format!("{}_grad", label), &zeros);
        let m = engine.create_buffer_init(&format!("{}_m", label), &zeros);
        let v = engine.create_buffer_init(&format!("{}_v", label), &zeros);

        let dummy_adamw = AdamWUniforms {
            count_vec4: (elements / 4) as u32,
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 1.0,
            max_grad_norm: 0.0,
        };
        let adamw_uniform_buf = make_uniform_buf(&engine.device, &format!("{}_adamw_u", label), &dummy_adamw);

        let adamw_bind_group = make_bind_group(
            &engine.device,
            &kernels.adamw_pipeline.get_bind_group_layout(0),
            &format!("{}_adamw_bg", label),
            &[
                &adamw_uniform_buf,
                &val.buffer,
                &grad.buffer,
                &m.buffer,
                &v.buffer,
                &grad_sq.buffer,
            ],
        );

        let sqnorm_uniform_buf = make_uniform_buf(&engine.device, &format!("{}_sqnorm_u", label), &AddTensorsUniforms {
            count_vec4: (elements / 4) as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let sqnorm_bind_group = make_bind_group(
            &engine.device,
            &kernels.grad_sqnorm_pipeline.get_bind_group_layout(0),
            &format!("{}_sqnorm_bg", label),
            &[&sqnorm_uniform_buf, &grad.buffer, &grad_sq.buffer],
        );

        Self {
            val,
            grad,
            m,
            v,
            elements,
            adamw_uniform_buf,
            adamw_bind_group,
            sqnorm_bind_group,
        }
    }

    pub fn rand_normal(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        grad_sq: &GpuBuffer,
        label: &str,
        rows: usize,
        cols: usize,
        std: f32,
    ) -> Self {
        let elements = rows * cols;
        // Box-Muller over the shared deterministic stream: same seed, same init
        let data: Vec<f32> = (0..elements)
            .map(|_| {
                let u1: f32 = crate::rng::next_f32().max(f32::EPSILON);
                let u2: f32 = crate::rng::next_f32();
                (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * std
            })
            .collect();
        Self::new(engine, kernels, grad_sq, label, elements, &data)
    }

    pub fn zeros(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        grad_sq: &GpuBuffer,
        label: &str,
        elements: usize,
    ) -> Self {
        let data = vec![0.0f32; elements];
        Self::new(engine, kernels, grad_sq, label, elements, &data)
    }

    pub fn ones(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        grad_sq: &GpuBuffer,
        label: &str,
        elements: usize,
    ) -> Self {
        let data = vec![1.0f32; elements];
        Self::new(engine, kernels, grad_sq, label, elements, &data)
    }
}

pub struct LayerWeights {
    pub attn_norm: Parameter,
    pub w_qkv: Parameter,
    pub w_o: Parameter,
    pub mlp_norm: Parameter,
    pub w_gate_up: Parameter,
    pub w_down: Parameter,
}

pub struct LayerActivations {
    pub norm1_out: GpuBuffer,
    pub rsqrt_norm1: GpuBuffer,
    pub qkv: GpuBuffer,
    pub rsqrt_qk: GpuBuffer,
    pub attn_lse: GpuBuffer,
    pub attn_context: GpuBuffer,
    pub attn_proj: GpuBuffer,
    pub norm2_out: GpuBuffer,
    pub rsqrt_norm2: GpuBuffer,
    pub gate_up: GpuBuffer,
    pub swiglu_out: GpuBuffer,
    pub mlp_down: GpuBuffer,

    // Backward gradient buffers
    pub d_mlp_down: GpuBuffer,
    pub d_swiglu: GpuBuffer,
    pub d_gate_up: GpuBuffer,
    pub d_norm2_out: GpuBuffer,
    pub d_attn_proj: GpuBuffer,
    pub d_attn_context: GpuBuffer,
    pub d_qkv: GpuBuffer,
    pub d_norm1_out: GpuBuffer,
}

pub struct LayerBindGroups {
    // Forward pass
    pub norm1_fwd: BindGroup,
    pub qkv_fwd: BindGroup,
    pub rope_fwd: BindGroup,
    pub qk_norm_fwd: BindGroup,
    pub attn_fwd: BindGroup,
    pub out_fwd: BindGroup,
    pub residual1_fwd: BindGroup,
    pub norm2_fwd: BindGroup,
    pub gate_up_fwd: BindGroup,
    pub swiglu_fwd: BindGroup,
    pub down_fwd: BindGroup,
    pub residual2_fwd: BindGroup,

    // Backward pass
    pub down_bwd_b: BindGroup,
    pub down_bwd_a: BindGroup,
    pub swiglu_bwd: BindGroup,
    pub gate_up_bwd_b: BindGroup,
    pub gate_up_bwd_a: BindGroup,
    pub norm2_bwd: BindGroup,
    pub norm2_gamma_sum: BindGroup,
    pub residual_bwd2: BindGroup,
    pub out_bwd_b: BindGroup,
    pub out_bwd_a: BindGroup,
    pub attn_bwd_q: BindGroup,
    pub attn_bwd_k: BindGroup,
    pub attn_bwd_v: BindGroup,
    pub rope_bwd: BindGroup,
    pub qk_norm_bwd: BindGroup,
    pub qkv_bwd_b: BindGroup,
    pub qkv_bwd_a: BindGroup,
    pub norm1_bwd: BindGroup,
    pub norm1_gamma_sum: BindGroup,
    pub residual_bwd1: BindGroup,
}

pub struct GlobalBindGroups {
    pub embed_fwd: BindGroup,
    pub final_norm_fwd: BindGroup,
    pub lm_head_fwd: BindGroup,
    pub cross_entropy: BindGroup,

    pub lm_head_bwd_b: BindGroup,
    pub lm_head_bwd_a: BindGroup,
    pub final_norm_bwd: BindGroup,
    pub final_norm_gamma_sum: BindGroup,
    pub embed_bwd: BindGroup,
}

pub struct PolarisTransformer {
    pub config: ModelConfig,
    pub embed: Parameter,
    /// Depth-mixing scalars, layer-major [L x L]: entry (l, j) weights the output of
    /// block j-1 (j == 0 is the embedding) on the way into block l. Identity at init,
    /// which makes the mixed model bit-identical to the plain residual chain.
    pub alpha: Parameter,
    pub layers: Vec<LayerWeights>,
    pub final_norm: Parameter,
    pub lm_head: Parameter,

    // Activations cache
    pub input_buf: GpuBuffer,
    pub target_buf: GpuBuffer,
    pub x_embed: GpuBuffer,
    pub layer_acts: Vec<LayerActivations>,
    /// Mixed input of every block (the depth-mixed residual stream, one per layer)
    pub mix: Vec<GpuBuffer>,
    /// Gradient of each mixed input
    pub d_mix: Vec<GpuBuffer>,
    pub x_final_norm: GpuBuffer,
    pub rsqrt_final_norm: GpuBuffer,
    pub logits: GpuBuffer,
    pub d_logits: GpuBuffer,
    pub loss_scalar: GpuBuffer,
    pub d_x: GpuBuffer,
    /// Scratch output of the LM-head input gradient; d_x itself is now the embedding
    /// gradient accumulated by the depth-mixing scatter.
    pub d_x_head: GpuBuffer,
    // Global sum of squared gradients for clipping
    pub grad_sq: GpuBuffer,
    // Muon state for the 4 hidden matrices of every layer: qkv, o, gate_up, down
    pub muon_scratch: MuonScratch,
    pub muon: Vec<MuonParam>,

    // Pre-Baked BindGroups for Zero-CPU-Allocation Dispatch
    pub layer_bind_groups: Vec<LayerBindGroups>,
    /// [layer][source] forward mix bind groups (mix[l] += alpha[l][j] * X_j)
    pub mix_fwd_bg: Vec<Vec<BindGroup>>,
    /// [layer][source] backward mix bind groups (dX_j += alpha[l][j] * d_mix[l])
    pub mix_bwd_bg: Vec<Vec<BindGroup>>,
    pub global_bind_groups: GlobalBindGroups,

    // Precomputed dispatch grid dimensions
    pub batch_size: usize,
}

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
                muon.push(MuonParam::new(engine, kernels, &muon_scratch, &grad_sq, p, rows, cols, 0.95));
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
    pub fn forward_backward(
        &mut self,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
    ) {
        let b_s = (self.batch_size * self.config.seq_len) as u32;
        let d = self.config.hidden_dim as u32;
        let inter = self.config.intermediate_dim as u32;
        let vocab = self.config.vocab_size as u32;
        let seq = self.config.seq_len as u32;
        let heads = self.config.num_heads as u32;
        let head_d = self.config.head_dim as u32;

        // 1. Clear loss scalar and parameter gradients via direct hardware DMA fill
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
        out.push((&self.lm_head, 1.0, false));
        out
    }

    /// Global-norm gradient clipping (max_grad_norm <= 0 disables it), then AdamW for every
    /// parameter, or, with `muon_lr`, Muon for the hidden matrices and AdamW for the rest.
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
        let beta1 = 0.9f32;
        let beta2 = 0.95f32;
        let eps = 1e-8f32;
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
            for m in &self.muon {
                m.step(engine, kernels, encoder, muon_lr, weight_decay, max_grad_norm);
            }
        }
    }

    /// Load model parameters directly into VRAM from a binary checkpoint file
    pub fn load_checkpoint(&mut self, engine: &VulkanEngine, path: &std::path::Path) -> Result<()> {
        let bytes = std::fs::read(path)?;
        let floats: &[f32] = bytemuck::cast_slice(&bytes);
        let mut offset = 0;

        let mut read_param = |p: &GpuBuffer| -> Result<()> {
            let count = p.elements;
            if offset + count > floats.len() {
                anyhow::bail!("Checkpoint file truncated or model architecture mismatch!");
            }
            engine.write_buffer(p, &floats[offset..offset + count]);
            offset += count;
            Ok(())
        };

        read_param(&self.embed.val)?;
        for l in 0..self.config.num_layers {
            read_param(&self.layers[l].attn_norm.val)?;
            read_param(&self.layers[l].w_qkv.val)?;
            read_param(&self.layers[l].w_o.val)?;
            read_param(&self.layers[l].mlp_norm.val)?;
            read_param(&self.layers[l].w_gate_up.val)?;
            read_param(&self.layers[l].w_down.val)?;
        }
        read_param(&self.final_norm.val)?;
        read_param(&self.lm_head.val)?;

        // Depth-mixing scalars sit at the very end; checkpoints written before the
        // mechanism existed stop right here and keep their identity initialisation.
        let _ = read_param(&self.alpha.val);

        println!("  💾 Checkpoint successfully loaded into VRAM from: {}", path.display());
        Ok(())
    }

    /// Fast forward-only pass for real-time text inference on RX 580 (zero autograd overhead)
    pub fn forward_only(
        &mut self,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
    ) {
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

#[cfg(test)]
mod tests {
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
}
