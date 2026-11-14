use super::config::ModelConfig;
use super::muon::{MuonParam, MuonScratch};
use super::param::Parameter;
use super::subspace::SubspaceState;
use crate::vulkan::GpuBuffer;
use wgpu::BindGroup;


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

    /// Weight tying, when `ModelConfig::tie_embeddings` is on: `lm_head.val = transpose(embed.val)`
    /// and `embed.grad += transpose(lm_head.grad)`. Both are absent for an untied model, and every
    /// dispatch of them is conditional on the same flag, so an untied run is exactly the graph it
    /// was before the option existed.
    pub tie_refresh: Option<BindGroup>,
    pub tie_fold: Option<BindGroup>,
}

/// Optimizer hyperparameters, settable from the CLI after the model is built.
/// Keeping them here instead of in `step_optimizer`'s argument list means the trainer,
/// the eval pass and the critic probe all update the model the same way.
#[derive(Debug, Clone)]
pub struct OptimConfig {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub muon_momentum: f32,
}

impl Default for OptimConfig {
    fn default() -> Self {
        Self { beta1: 0.9, beta2: 0.95, eps: 1e-8, muon_momentum: 0.95 }
    }
}

pub struct PolarisTransformer {
    pub config: ModelConfig,
    pub optim: OptimConfig,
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
    /// The subspace constraint on those same matrices, `None` until `configure_subspace` bakes
    /// it and for every run that leaves the rank at 0. Independent of `muon`: with both set the
    /// gradient is projected first and Muon orthogonalises the projected tensor.
    pub subspace: Option<SubspaceState>,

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
