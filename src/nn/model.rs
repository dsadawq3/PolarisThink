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

    // The x0 shortcut's blend output: the block's norm reads this instead of the raw input,
    // which stays intact for the two gradient dots. Present only where the flag is on.
    pub x0_out: Option<GpuBuffer>,
    // The pre-blend copy of this application's V slice, kept because the value residual's
    // gradient is the dot with it and the blend overwrites the slice in place. Present only
    // where the flag is on and the application carries a weight.
    pub v_raw: Option<GpuBuffer>,
}

/// One application of a block beyond the first: its own activations plus the state the loop
/// boundary of that pass reads and writes.
///
/// Every buffer here is a per-pass activation, not a parameter: the block's weights are the same
/// six `Parameter`s for every pass, which is what "shared" means. The optional fields are absent
/// exactly when the corresponding mechanism is off, so `T = 2` with no injection allocates no
/// blend buffer and no blend bind group at all.
pub struct LoopPass {
    /// The block's own activations for this pass.
    pub acts: LayerActivations,
    /// The block input `z` of this pass, after the boundary norm and the re-injection. Absent
    /// when neither mechanism is on: `norm1` then reads the previous pass's output directly.
    pub z: Option<GpuBuffer>,
    /// Parameter-free boundary norm of the previous pass's output, and its `1/rms` per row.
    pub h_norm: Option<GpuBuffer>,
    pub rsqrt_bound: Option<GpuBuffer>,
    /// Raw attention and MLP projection outputs, kept because each gate's gradient is the dot
    /// product of the residual's gradient with the projection the gate scaled.
    pub proj_raw: Option<GpuBuffer>,
    pub down_raw: Option<GpuBuffer>,
    /// Gradient of this pass's block input. Absent when it is written straight into the
    /// previous pass's `d_mlp_down` (no re-injection and no boundary norm).
    pub dz: Option<GpuBuffer>,
    /// `(1 - w) * dz`: what the boundary norm's backward takes. Absent when the hand-off is a
    /// plain copy into `d_mlp_down` of the previous pass.
    pub dz_scaled: Option<GpuBuffer>,
    /// `w * dz`, scattered into the embedding gradient.
    pub d_embed_scale: Option<GpuBuffer>,
    /// `alpha_ff * d_out` and `alpha_attn * d_x_mid`: the gradients the projections' backward
    /// GEMMs read once a gate has scaled them.
    pub d_down: Option<GpuBuffer>,
    pub d_proj: Option<GpuBuffer>,
}

/// The nodes the x0 shortcut adds to one block application: the forward blend, the two
/// gradient dots, the `l1` scatter into the embedding gradient and the `l0` factor that turns
/// the block-input gradient into the source gradient.
pub struct X0Nodes {
    /// `x0_out = l0 * src + l1 * x0`, the buffer the block's norm then reads.
    pub fwd: BindGroup,
    /// `grad[l0] += <d_in_x, src>`.
    pub dot0: BindGroup,
    /// `grad[l1] += <d_in_x, x0>`.
    pub dot1: BindGroup,
    /// `d_x += l1 * d_in_x`, the mix AXPBY bound to the recipe scalars.
    pub dx_add: BindGroup,
    /// `d_in_x = l0 * d_in_x`, in place.
    pub scale: BindGroup,
}

/// The nodes the value residual adds to one block application after the first: the in-place
/// blend on the V slice, the weight's gradient dot and the backward that hands the gradient
/// to both the block's own QKV and the first application's scatter.
pub struct VrNodes {
    /// `qkv.v = lv * qkv.v + (1 - lv) * v_first`, with the pre-blend V copied to `v_raw`.
    pub fwd: BindGroup,
    /// `grad[lv] += <d_v_blend, v_raw - v_first>`.
    pub dot: BindGroup,
    /// `d_qkv.v = lv * d_v_blend` and `d_v_first += (1 - lv) * d_v_blend`.
    pub backward: BindGroup,
}

/// The nodes a gated pass adds. Every one of them is absent on pass 1 and on a loop without
/// gates, which is why the dense graph keeps its exact command stream.
pub struct GatedNodes {
    /// `proj -> attn_proj` half: the raw attention projection lands in `proj_raw`, then
    /// `attn_proj = z + alpha_attn * proj_raw`.
    pub out_fwd: BindGroup,
    pub residual1: BindGroup,
    /// `down -> mlp_down`: `mlp_down = attn_proj + alpha_ff * down_raw`.
    pub down_fwd: BindGroup,
    pub residual2: BindGroup,
    pub d_down_scale: BindGroup,
    pub d_proj_scale: BindGroup,
    pub down_bwd_b: BindGroup,
    pub down_bwd_a: BindGroup,
    pub out_bwd_b: BindGroup,
    pub out_bwd_a: BindGroup,
    pub gate_ff_dot: BindGroup,
    pub gate_attn_dot: BindGroup,
}

/// The nodes one pass boundary adds: the norm, the blend and the three gradients they hand back.
pub struct LoopEntryNodes {
    /// `h_norm = rmsnorm(out_{p-1})` with a gain of ones (parameter-free).
    pub boundary_fwd: Option<BindGroup>,
    /// `z = w * e + (1 - w) * h_norm`.
    pub blend: Option<BindGroup>,
    /// `raw[inject] += <dz, e - h_norm>`.
    pub blend_dot: Option<BindGroup>,
    /// `d_embed_scale = w * dz`, scattered into the embedding gradient.
    pub embed_scale: Option<BindGroup>,
    /// The scatter itself: `embed.grad += lookup(inputs, d_embed_scale)`. It is the global
    /// embedding-backward node bound to the pass's scaled gradient instead of `d_x`.
    pub embed_bwd: Option<BindGroup>,
    /// The hand-off to the previous pass: `(1 - w) * dz` when the input was re-injected, written
    /// into the previous pass's `d_mlp_down` when there is no boundary norm and into the scratch
    /// the boundary norm's backward reads when there is.
    pub handoff: Option<BindGroup>,
    /// `d_mlp_down[p-1] = rmsnorm_backward(dz_scaled, out_{p-1})`.
    pub boundary_bwd: Option<BindGroup>,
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

    /// Present for a pass that is not the highest one: its four weight gradients land in the
    /// shared `dB` scratch and are added into the parameter's gradient, because the shared block
    /// receives one contribution per pass and the GEMM writes its result instead of accumulating.
    pub down_bwd_add: Option<BindGroup>,
    pub gate_up_bwd_add: Option<BindGroup>,
    pub out_bwd_add: Option<BindGroup>,
    pub qkv_bwd_add: Option<BindGroup>,
    /// Same idea for the two norm gains: `column_sum` stores, so a pass below the highest one
    /// sums into a scratch and adds.
    pub norm1_gamma_add: Option<BindGroup>,
    pub norm2_gamma_add: Option<BindGroup>,
    /// The first application's V gradient collects the value residual's scatter: present only
    /// for `(layer, pass) = (0, 1)` of a model with `value_residual` on, where it is dispatched
    /// after this block's RoPE backward and before the QKV backward reads the gradient.
    pub vr_first_add: Option<BindGroup>,
}

/// Everything one application of block `l` dispatches: the block's nodes, plus whatever the
/// loop added to this application.
pub struct PassBindGroups {
    pub block: LayerBindGroups,
    /// `None` on the first pass and on a loop whose gates are off.
    pub gate: Option<GatedNodes>,
    /// `None` on the first pass and on a dense model.
    pub entry: Option<LoopEntryNodes>,
    /// The x0 shortcut's nodes, `None` when the flag is off.
    pub x0: Option<X0Nodes>,
    /// The value residual's nodes, `None` when the flag is off or this is the first application.
    pub vr: Option<VrNodes>,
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

    /// The looped model's per-pass loss probe: one final norm, LM head and cross-entropy per pass
    /// of the last block, reading that pass's output. Only built when the loop is on, and only
    /// dispatched on the steps the trainer asks for a per-pass row.
    pub pass_loss: Vec<PassLossNodes>,
    /// `raw[i] * a * (1 - a)`: the loop scalars' gradient, written after the last pass.
    pub loop_gate_finalize: Option<BindGroup>,
    /// `logits = 15 * tanh(logits / 15)`, after the LM head. Absent when `logit_softcap` is
    /// off, in which case the loss path is the one it always was.
    pub softcap_forward: Option<BindGroup>,
    /// `d_logits *= 1 - tanh^2(logits / 15)`, between the cross-entropy and the LM head's
    /// backward. Absent with the same flag.
    pub softcap_backward: Option<BindGroup>,
}

/// One `(final norm, LM head, cross-entropy)` triple of the per-pass loss probe, writing into its
/// own one-float loss scalar so the passes do not sum into each other.
pub struct PassLossNodes {
    pub final_norm: BindGroup,
    pub lm_head: BindGroup,
    pub cross_entropy: BindGroup,
    /// The softcap on this pass's logits, present on a capped model so the probe reports the
    /// same loss the training path computes.
    pub softcap: Option<BindGroup>,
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
    /// The loop's trainable scalars in logit space: the injection logit and two gate logits per
    /// gated pass per block (see `ModelConfig::loop_*_index` for the layout). `None` when the
    /// model is dense, in which case not one byte of the loop exists.
    pub loop_gates: Option<Parameter>,
    /// The recipe upgrades' scalars in one buffer: `(l0, l1)` per block when the x0 shortcut is
    /// on, then one value-residual weight per application after the first (see
    /// `ModelConfig::recipe_scalar_count` for the layout). `None` when neither is on, in which
    /// case not one byte of them exists. The scalars are learned directly from identity values
    /// and ride AdamW decay-free like the loop gates.
    pub recipe: Option<Parameter>,
    /// The value residual's scatter target: `(1 - lv) * d_v_blend` accumulated by every
    /// application after the first, added into the first application's QKV gradient once at the
    /// end. Cleared per micro-batch like the forward mix.
    pub d_v_first: Option<GpuBuffer>,
    /// The raw `dL/dalpha` accumulations the gate dots write: same layout as `loop_gates`, read
    /// by `loop_gate_finalize` to produce the parameter's real gradient.
    pub loop_gate_raw: Option<GpuBuffer>,
    /// One float per pass of the last block: the per-pass loss probe's output.
    pub pass_loss_scalar: Vec<GpuBuffer>,
    /// A gain of ones, the boundary norm's gamma: the parameter-free norm is the ordinary one
    /// with this buffer bound, so there is no second RMSNorm kernel to keep in sync.
    pub ones_gamma: Option<GpuBuffer>,
    pub layers: Vec<LayerWeights>,
    pub final_norm: Parameter,
    pub lm_head: Parameter,

    // Activations cache
    pub input_buf: GpuBuffer,
    pub target_buf: GpuBuffer,
    pub x_embed: GpuBuffer,
    /// The first pass of every block: the graph a dense model has, unchanged.
    pub layer_acts: Vec<LayerActivations>,
    /// Passes 2..=T of every block, empty when `loop_count = 1`.
    pub loop_passes: Vec<Vec<LoopPass>>,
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
    /// `[layer][pass]`: the dispatch graph of one application, with the pass's own inputs baked.
    pub layer_bind_groups: Vec<Vec<PassBindGroups>>,
    /// [layer][source] forward mix bind groups (mix[l] += alpha[l][j] * X_j)
    pub mix_fwd_bg: Vec<Vec<BindGroup>>,
    /// [layer][source] backward mix bind groups (dX_j += alpha[l][j] * d_mix[l])
    pub mix_bwd_bg: Vec<Vec<BindGroup>>,
    pub global_bind_groups: GlobalBindGroups,

    // Precomputed dispatch grid dimensions
    pub batch_size: usize,
    /// Whether the per-pass loss probe runs at the end of the next `forward_backward_accum`.
    /// The trainer sets it on the steps it is about to log; the graph itself never decides.
    pub pass_loss_probe: bool,
}

impl PolarisTransformer {
    /// Block applications per token.
    pub fn loop_passes(&self) -> usize {
        self.config.loop_spec().passes()
    }

    /// The loop as the recipe's type, the way the trainer and the metrics row read it.
    pub fn loop_spec(&self) -> crate::nn::LoopSpec {
        self.config.loop_spec()
    }

    /// `(w, alpha_attn, alpha_ff)` of block `layer`'s 1-based `pass`, read from the host's copy of
    /// the gate values. `None` for a dense model.
    pub async fn loop_gate_values(
        &self,
        engine: &crate::vulkan::VulkanEngine,
        layer: usize,
    ) -> Option<Vec<(f32, f32, f32)>> {
        let gates = self.loop_gates.as_ref()?;
        let values = engine.read_buffer(&gates.val).await.ok()?;
        let spec = self.config.loop_spec();
        let sigmoid = |i: Option<usize>| match i.and_then(|i| values.get(i)) {
            Some(&logit) => crate::nn::loop_depth::sigmoid(logit),
            None => 1.0,
        };
        let w = sigmoid(self.config.loop_inject_index());
        Some(
            (1..=spec.passes())
                .map(|pass| {
                    (
                        w,
                        sigmoid(self.config.loop_attn_index(layer, pass)),
                        sigmoid(self.config.loop_ff_index(layer, pass)),
                    )
                })
                .collect(),
        )
    }
}
