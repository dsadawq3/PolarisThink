use super::config::ModelConfig;
use super::model::{
    GatedNodes, GlobalBindGroups, LayerActivations, LayerBindGroups, LayerWeights, LoopEntryNodes,
    LoopPass, OptimConfig, PassBindGroups, PassLossNodes, PolarisTransformer, VrNodes, X0Nodes,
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
    /// One weight gradient the size of the largest hidden matrix: a pass below the highest one
    /// writes its `dB` here and adds it into the parameter's gradient, because the tile kernel
    /// stores its result and the shared block collects one contribution per pass.
    db_scratch: &'a GpuBuffer,
    /// One norm gain (`hidden_dim` floats): the same accumulate-then-add trick for `column_sum`,
    /// which also stores instead of adding.
    gamma_scratch: &'a GpuBuffer,
    /// The loop's scalars and their raw gradient, absent on a dense model.
    loop_gates: Option<&'a Parameter>,
    loop_raw: Option<&'a GpuBuffer>,
    /// The recipe upgrades' scalars, absent when neither the x0 shortcut nor the value
    /// residual is on.
    recipe: Option<&'a Parameter>,
    /// The value residual's scatter target, present only on a model with the flag on.
    d_v_first: Option<&'a GpuBuffer>,
    /// A gain of ones for the parameter-free boundary norm.
    ones_gamma: Option<&'a GpuBuffer>,
    /// The token embedding rows of every position: the re-injection's `e` and its derivative.
    x_embed: &'a GpuBuffer,
    /// The embedding gradient accumulator: the x0 shortcut's `l1` scatter writes into it the
    /// same way the depth-mix scatter does.
    d_x: &'a GpuBuffer,
    /// The token table itself and the ids it was read with: the injection's gradient scatters
    /// through the same kernel the dense embedding backward uses.
    embed: &'a Parameter,
    input_buf: &'a GpuBuffer,
    /// The one uniform of that kernel, shared by the dense scatter and every pass's.
    embed_bwd_uniform: wgpu::Buffer,
    /// The per-pass loss probe's shared scratch: one normed row block and one logits row block,
    /// reused by every pass because the probes run one after another.
    pass_loss_x_norm: Option<&'a GpuBuffer>,
    pass_loss_rsqrt: Option<&'a GpuBuffer>,
    pass_loss_logits: Option<&'a GpuBuffer>,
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
    ///
    /// `db` is the *target*: the parameter's gradient for the pass that runs first, the shared
    /// scratch for every pass after it (see `db_scratch`).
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

    /// `dst += src` over `count_vec4` whole `vec4`s: the same residual add for a buffer that is
    /// not a `b_s x hidden_dim` stream (a weight gradient, a norm gain).
    fn add_vec_bg(&self, node: &str, count_vec4: u32, src: &wgpu::Buffer, dst: &wgpu::Buffer) -> BindGroup {
        let u = self.uniform(
            node,
            &AddTensorsUniforms { count_vec4, _pad0: 0, _pad1: 0, _pad2: 0 },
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

    // -----------------------------------------------------------------------------------------
    // Looped depth: one node per uniform, so a call site names the arithmetic it bakes.
    // -----------------------------------------------------------------------------------------

    fn loop_inject_index_of(&self) -> Option<usize> {
        self.config.loop_inject_index()
    }

    fn loop_scalars(&self, node: &str) -> &wgpu::Buffer {
        &self
            .loop_gates
            .unwrap_or_else(|| panic!("{node} asks for the loop scalars on a dense model"))
            .val
            .buffer
    }

    fn loop_raw_buf(&self, node: &str) -> &wgpu::Buffer {
        &self
            .loop_raw
            .unwrap_or_else(|| panic!("{node} asks for the loop gradient on a dense model"))
            .buffer
    }

    fn recipe_scalars(&self, node: &str) -> &wgpu::Buffer {
        &self
            .recipe
            .unwrap_or_else(|| panic!("{node} asks for the recipe scalars with both flags off"))
            .val
            .buffer
    }

    fn recipe_grad(&self, node: &str) -> &wgpu::Buffer {
        &self
            .recipe
            .unwrap_or_else(|| panic!("{node} asks for the recipe gradient with both flags off"))
            .grad
            .buffer
    }

    fn d_v_first_buf(&self, node: &str) -> &wgpu::Buffer {
        &self
            .d_v_first
            .unwrap_or_else(|| panic!("{node} asks for the value-residual scatter with the flag off"))
            .buffer
    }

    fn loop_uniform(&self, node: &str, idx: u32, mode: u32) -> wgpu::Buffer {
        self.uniform(
            node,
            &LoopUniforms {
                count_vec4: ((self.b_s * self.config.hidden_dim) / 4) as u32,
                idx,
                mode,
                _pad: 0,
            },
        )
    }

    /// `dst = a + k * b`, `k` from the loop scalar at `idx`.
    fn scaled_add_bg(
        &self,
        node: &str,
        idx: u32,
        mode: u32,
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        dst: &wgpu::Buffer,
    ) -> BindGroup {
        let u = self.loop_uniform(node, idx, mode);
        self.bind(
            node,
            &self.kernels.loop_scaled_add_pipeline.get_bind_group_layout(0),
            &[&u, self.loop_scalars(node), a, b, dst],
        )
    }

    /// `dst = k * src`, `k` from the loop scalar at `idx` (modes 0, 1 and 2 of `LOOP_SCALE_WGSL`).
    fn loop_scale_bg(
        &self,
        node: &str,
        idx: u32,
        mode: u32,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
    ) -> BindGroup {
        let u = self.loop_uniform(node, idx, mode);
        self.bind(
            node,
            &self.kernels.loop_scale_pipeline.get_bind_group_layout(0),
            &[&u, self.loop_scalars(node), src, dst],
        )
    }

    /// `z = w * e + (1 - w) * h`.
    fn blend_bg(
        &self,
        node: &str,
        idx: u32,
        e: &wgpu::Buffer,
        h: &wgpu::Buffer,
        z: &wgpu::Buffer,
    ) -> BindGroup {
        let u = self.loop_uniform(node, idx, 0);
        self.bind(
            node,
            &self.kernels.loop_blend_pipeline.get_bind_group_layout(0),
            &[&u, self.loop_scalars(node), e, h, z],
        )
    }

    /// `raw[idx] += <a, b>`.
    fn dot_bg(&self, node: &str, idx: u32, a: &wgpu::Buffer, b: &wgpu::Buffer) -> BindGroup {
        let u = self.loop_uniform(node, idx, 0);
        self.bind(
            node,
            &self.kernels.loop_dot_pipeline.get_bind_group_layout(0),
            &[&u, self.loop_raw_buf(node), a, b],
        )
    }

    /// `raw[inject] += <dz, e - h>`.
    fn blend_dot_bg(
        &self,
        node: &str,
        idx: u32,
        dz: &wgpu::Buffer,
        e: &wgpu::Buffer,
        h: &wgpu::Buffer,
    ) -> BindGroup {
        let u = self.loop_uniform(node, idx, 0);
        self.bind(
            node,
            &self.kernels.loop_blend_dot_pipeline.get_bind_group_layout(0),
            &[&u, self.loop_raw_buf(node), dz, e, h],
        )
    }

    // -----------------------------------------------------------------------------------------
    // The recipe upgrades: x0 shortcut, value residual, logit softcap. One node per uniform,
    // the way the loop's nodes are named.
    // -----------------------------------------------------------------------------------------

    fn x0_uniform(&self, node: &str, idx0: u32, idx1: u32) -> wgpu::Buffer {
        self.uniform(
            node,
            &X0Uniforms {
                count_vec4: ((self.b_s * self.config.hidden_dim) / 4) as u32,
                idx0,
                idx1,
                _pad: 0,
            },
        )
    }

    fn recipe_uniform(&self, node: &str, idx: u32) -> wgpu::Buffer {
        self.uniform(
            node,
            &RecipeUniforms {
                count_vec4: ((self.b_s * self.config.hidden_dim) / 4) as u32,
                idx,
                _pad0: 0,
                _pad1: 0,
            },
        )
    }

    fn vr_uniform(&self, node: &str, idx: u32) -> wgpu::Buffer {
        let d = self.config.hidden_dim;
        self.uniform(
            node,
            &VrUniforms {
                count_vec4: ((self.b_s * d) / 4) as u32,
                idx,
                rows: self.b_s as u32,
                dim: d as u32,
                row_stride: (3 * d) as u32,
                col_base: (2 * d) as u32,
                _pad0: 0,
                _pad1: 0,
            },
        )
    }

    fn softcap_uniform(&self, node: &str) -> wgpu::Buffer {
        self.uniform(
            node,
            &SoftcapUniforms {
                count_vec4: ((self.b_s * self.config.vocab_size) / 4) as u32,
                cap: crate::nn::config::LOGIT_SOFTCAP,
                _pad0: 0,
                _pad1: 0,
            },
        )
    }

    /// The x0 shortcut's node set for one block application: the forward blend into the
    /// application's own `x0_out`, the two gradient dots against the untouched source and the
    /// embedding, the `l1` scatter into the embedding gradient, and the in-place `l0` factor
    /// on the block-input gradient.
    fn x0_nodes(
        &self,
        node: &str,
        l0_idx: usize,
        l1_idx: usize,
        src: &wgpu::Buffer,
        x0_out: &wgpu::Buffer,
        d_in_x: &wgpu::Buffer,
        d_x: &wgpu::Buffer,
    ) -> X0Nodes {
        let u_fwd = self.x0_uniform(&format!("{node}_fwd"), l0_idx as u32, l1_idx as u32);
        let fwd = self.bind(
            &format!("{node}_fwd_bg"),
            &self.kernels.x0_blend_pipeline.get_bind_group_layout(0),
            &[&u_fwd, self.recipe_scalars(node), src, &self.x_embed.buffer, x0_out],
        );
        let u_dot0 = self.recipe_uniform(&format!("{node}_dot0"), l0_idx as u32);
        let dot0 = self.bind(
            &format!("{node}_dot0_bg"),
            &self.kernels.recipe_dot_pipeline.get_bind_group_layout(0),
            &[&u_dot0, self.recipe_grad(node), d_in_x, src],
        );
        let u_dot1 = self.recipe_uniform(&format!("{node}_dot1"), l1_idx as u32);
        let dot1 = self.bind(
            &format!("{node}_dot1_bg"),
            &self.kernels.recipe_dot_pipeline.get_bind_group_layout(0),
            &[&u_dot1, self.recipe_grad(node), d_in_x, &self.x_embed.buffer],
        );
        let u_dx = self.uniform(
            &format!("{node}_dx"),
            &MixUniforms {
                count_vec4: ((self.b_s * self.config.hidden_dim) / 4) as u32,
                idx: l1_idx as u32,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let dx_add = self.bind(
            &format!("{node}_dx_bg"),
            &self.kernels.mix_axpby_pipeline.get_bind_group_layout(0),
            &[&u_dx, self.recipe_scalars(node), d_in_x, d_x],
        );
        let u_scale = self.recipe_uniform(&format!("{node}_scale"), l0_idx as u32);
        let scale = self.bind(
            &format!("{node}_scale_bg"),
            &self.kernels.recipe_scale_pipeline.get_bind_group_layout(0),
            &[&u_scale, self.recipe_scalars(node), d_in_x],
        );
        X0Nodes { fwd, dot0, dot1, dx_add, scale }
    }

    /// The value residual's node set for one application: the in-place blend on the V slice,
    /// the weight's gradient dot and the backward that splits the gradient between the block's
    /// own QKV row and the first application's scatter.
    fn vr_nodes(
        &self,
        node: &str,
        idx: usize,
        qkv: &wgpu::Buffer,
        v_first: &wgpu::Buffer,
        v_raw: &wgpu::Buffer,
        d_qkv: &wgpu::Buffer,
        d_v_first: &wgpu::Buffer,
    ) -> VrNodes {
        let u_fwd = self.vr_uniform(&format!("{node}_fwd"), idx as u32);
        let fwd = self.bind(
            &format!("{node}_fwd_bg"),
            &self.kernels.vr_blend_pipeline.get_bind_group_layout(0),
            &[&u_fwd, self.recipe_scalars(node), qkv, v_first, v_raw],
        );
        let u_dot = self.vr_uniform(&format!("{node}_dot"), idx as u32);
        let dot = self.bind(
            &format!("{node}_dot_bg"),
            &self.kernels.vr_dot_pipeline.get_bind_group_layout(0),
            &[&u_dot, self.recipe_grad(node), d_qkv, v_raw, v_first],
        );
        let u_bwd = self.vr_uniform(&format!("{node}_bwd"), idx as u32);
        let backward = self.bind(
            &format!("{node}_bwd_bg"),
            &self.kernels.vr_backward_pipeline.get_bind_group_layout(0),
            &[&u_bwd, self.recipe_scalars(node), d_qkv, d_v_first],
        );
        VrNodes { fwd, dot, backward }
    }

    /// The first application's V gradient collects the value residual's scatter, once per
    /// backward, after its own attention backward has stored the slice.
    fn vr_first_add_bg(&self, node: &str, d_qkv: &wgpu::Buffer) -> BindGroup {
        let u = self.vr_uniform(node, 0);
        self.bind(
            &format!("{node}_bg"),
            &self.kernels.vr_first_add_pipeline.get_bind_group_layout(0),
            &[&u, d_qkv, self.d_v_first_buf(node)],
        )
    }

    /// The logit softcap's two bind groups over one logits row block.
    fn softcap_bgs(&self, node: &str, logits: &wgpu::Buffer, d_logits: &wgpu::Buffer) -> (BindGroup, BindGroup) {
        let u = self.softcap_uniform(node);
        let fwd = self.bind(
            &format!("{node}_fwd_bg"),
            &self.kernels.softcap_forward_pipeline.get_bind_group_layout(0),
            &[&u, logits],
        );
        let bwd = self.bind(
            &format!("{node}_bwd_bg"),
            &self.kernels.softcap_backward_pipeline.get_bind_group_layout(0),
            &[&u, logits, d_logits],
        );
        (fwd, bwd)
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
/// and the VRAM report stay attributable; a loop pass adds its own index to the name.
///
/// `vr_here` says whether this application carries a value-residual weight: only those keep a
/// pre-blend copy of their V slice, so a flag-on model allocates one buffer per application
/// after the first and nothing at all when the flag is off.
fn allocate_activations(ctx: &Prebake, tag: &str, vr_here: bool) -> LayerActivations {
    let engine = ctx.engine;
    let b_s = ctx.b_s;
    let d = ctx.config.hidden_dim;
    let inter = ctx.config.intermediate_dim;
    let seq = ctx.config.seq_len;
    let heads = ctx.config.num_heads;
    let batch_size = ctx.batch_size;

    LayerActivations {
        norm1_out: engine.create_buffer(&format!("{tag}_norm1_out"), b_s * d),
        rsqrt_norm1: engine.create_buffer(&format!("{tag}_rsqrt1"), b_s),
        qkv: engine.create_buffer(&format!("{tag}_qkv"), b_s * 3 * d),
        rsqrt_qk: engine.create_buffer(&format!("{tag}_rsqrt_qk"), b_s * heads * 2),
        attn_lse: engine.create_buffer(&format!("{tag}_attn_lse"), batch_size * heads * seq),
        attn_context: engine.create_buffer(&format!("{tag}_context"), b_s * d),
        attn_proj: engine.create_buffer(&format!("{tag}_proj"), b_s * d),
        norm2_out: engine.create_buffer(&format!("{tag}_norm2_out"), b_s * d),
        rsqrt_norm2: engine.create_buffer(&format!("{tag}_rsqrt2"), b_s),
        gate_up: engine.create_buffer(&format!("{tag}_gate_up"), b_s * 2 * inter),
        swiglu_out: engine.create_buffer(&format!("{tag}_swiglu"), b_s * inter),
        mlp_down: engine.create_buffer(&format!("{tag}_down"), b_s * d),

        d_mlp_down: engine.create_buffer(&format!("{tag}_d_down"), b_s * d),
        d_swiglu: engine.create_buffer(&format!("{tag}_d_swiglu"), b_s * inter),
        d_gate_up: engine.create_buffer(&format!("{tag}_d_gate_up"), b_s * 2 * inter),
        d_norm2_out: engine.create_buffer(&format!("{tag}_d_norm2"), b_s * d),
        d_attn_proj: engine.create_buffer(&format!("{tag}_d_proj"), b_s * d),
        d_attn_context: engine.create_buffer(&format!("{tag}_d_context"), b_s * d),
        d_qkv: engine.create_buffer(&format!("{tag}_d_qkv"), b_s * 3 * d),
        d_norm1_out: engine.create_buffer(&format!("{tag}_d_norm1"), b_s * d),

        x0_out: ctx
            .config
            .x0_shortcut
            .then(|| engine.create_buffer(&format!("{tag}_x0_out"), b_s * d)),
        v_raw: vr_here.then(|| engine.create_buffer(&format!("{tag}_v_raw"), b_s * d)),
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
///
/// `in_x` is the block's input and `d_in_x` the buffer that receives the block's input gradient
/// (the mixed input of the layer on pass 1, the pass boundary's state on every later pass).
/// `accumulate` is set for a pass below the highest one: the four weight-gradient GEMMs and the
/// two norm-gain reductions then write into the shared scratch and add themselves into the
/// parameter, so the shared block's gradient is the sum over passes instead of the last pass.
fn prebake_layer(
    ctx: &Prebake,
    tag: &str,
    weights: &LayerWeights,
    acts: &LayerActivations,
    in_x: &wgpu::Buffer,
    d_in_x: &wgpu::Buffer,
    accumulate: bool,
) -> LayerBindGroups {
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

    // Every block reads the depth-mixed stream, and its input gradient lands in a
    // dedicated buffer that the mixing scatter then distributes to all sources.
    let cur_x_buffer = in_x;
    let prev_d_x_buffer = d_in_x;

    // 1. RMSNorm 1 Forward
    let norm1_fwd = ctx.normalise_bg(
        &format!("{tag}_norm1_fwd"),
        cur_x_buffer,
        &weights.attn_norm.val.buffer,
        &acts.norm1_out.buffer,
        &acts.rsqrt_norm1.buffer,
    );

    // 2. QKV Projection Forward: [b_s, d] x [d, 3*d] -> [b_s, 3*d]
    let qkv_fwd = ctx.gemm_fwd_bg(
        &format!("{tag}_qkv_fwd"),
        d,
        3 * d,
        &acts.norm1_out.buffer,
        &weights.w_qkv.val.buffer,
        &acts.qkv.buffer,
    );

    // 3. RoPE Forward
    let u_rope_fwd = make_uniform_buf(dev, &format!("u_{tag}_rope_fwd"), &RoPEUniforms {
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
        &format!("{tag}_rope_fwd_bg"),
        &[&u_rope_fwd, &acts.qkv.buffer],
    );

    // 3b. QK-Norm (after RoPE; see QK_NORM_FORWARD_WGSL)
    let u_qk_norm = make_uniform_buf(dev, &format!("u_{tag}_qk_norm"), &QkNormUniforms {
        batch_seq: b_s as u32,
        num_heads: heads as u32,
        head_dim: head_d as u32,
        eps,
    });
    let qk_norm_fwd = make_bind_group(
        dev,
        &kernels.qk_norm_forward_pipeline_for(head_d).get_bind_group_layout(0),
        &format!("{tag}_qk_norm_fwd_bg"),
        &[&u_qk_norm, &acts.qkv.buffer, &acts.rsqrt_qk.buffer],
    );
    let qk_norm_bwd = make_bind_group(
        dev,
        &kernels.qk_norm_backward_pipeline_for(head_d).get_bind_group_layout(0),
        &format!("{tag}_qk_norm_bwd_bg"),
        &[&u_qk_norm, &acts.qkv.buffer, &acts.rsqrt_qk.buffer, &acts.d_qkv.buffer],
    );

    // 4. Attention Forward
    let mscale = ctx.config.attention_mscale as u32;
    let window = ctx.config.attention_window() as u32;
    let u_attn_fwd = make_uniform_buf(dev, &format!("u_{tag}_attn_fwd"), &AttnUniforms {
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
        &format!("{tag}_attn_fwd_bg"),
        &[&u_attn_fwd, &acts.qkv.buffer, &acts.attn_context.buffer, &acts.attn_lse.buffer],
    );

    // 5. Out Projection Forward: [b_s, d] x [d, d] -> [b_s, d]
    let out_fwd = ctx.gemm_fwd_bg(
        &format!("{tag}_out_fwd"),
        d,
        d,
        &acts.attn_context.buffer,
        &weights.w_o.val.buffer,
        &acts.attn_proj.buffer,
    );

    // 6. Residual 1 Forward: attn_proj += cur_x
    let residual1_fwd = ctx.residual_bg(&format!("{tag}_res1_fwd"), cur_x_buffer, &acts.attn_proj.buffer);

    // 7. RMSNorm 2 Forward
    let norm2_fwd = ctx.normalise_bg(
        &format!("{tag}_norm2_fwd"),
        &acts.attn_proj.buffer,
        &weights.mlp_norm.val.buffer,
        &acts.norm2_out.buffer,
        &acts.rsqrt_norm2.buffer,
    );

    // 8. Fused Gate-Up Forward: [b_s, d] x [d, 2*inter] -> [b_s, 2*inter]
    let gate_up_fwd = ctx.gemm_fwd_bg(
        &format!("{tag}_gate_up_fwd"),
        d,
        2 * inter,
        &acts.norm2_out.buffer,
        &weights.w_gate_up.val.buffer,
        &acts.gate_up.buffer,
    );

    // 9. Fused SwiGLU Forward
    let u_swiglu_fwd = make_uniform_buf(dev, &format!("u_{tag}_swiglu_fwd"), &SwiGLUUniforms {
        rows: b_s as u32,
        inter_dim_vec4: (inter / 4) as u32,
        _pad0: 0,
        _pad1: 0,
    });
    let swiglu_fwd = make_bind_group(
        dev,
        &kernels.swiglu_forward_pipeline.get_bind_group_layout(0),
        &format!("{tag}_swiglu_fwd_bg"),
        &[&u_swiglu_fwd, &acts.gate_up.buffer, &acts.swiglu_out.buffer],
    );

    // 10. Down Projection Forward: [b_s, inter] x [inter, d] -> [b_s, d]
    let down_fwd = ctx.gemm_fwd_bg(
        &format!("{tag}_down_fwd"),
        inter,
        d,
        &acts.swiglu_out.buffer,
        &weights.w_down.val.buffer,
        &acts.mlp_down.buffer,
    );

    // 11. Residual 2 Forward: mlp_down += attn_proj
    let residual2_fwd = ctx.residual_bg(&format!("{tag}_res2_fwd"), &acts.attn_proj.buffer, &acts.mlp_down.buffer);

    // -----------------------------------------------------------------
    // BACKWARD PASS BIND GROUPS
    // -----------------------------------------------------------------

    // The four weight gradients and the two norm gains of a pass below the highest one land in
    // the shared scratch and are added into the parameter afterwards.
    let (down_db, gate_up_db, out_db, qkv_db) = if accumulate {
        let scratch = &ctx.db_scratch.buffer;
        (scratch, scratch, scratch, scratch)
    } else {
        (
            &weights.w_down.grad.buffer,
            &weights.w_gate_up.grad.buffer,
            &weights.w_o.grad.buffer,
            &weights.w_qkv.grad.buffer,
        )
    };

    // 12. Down Projection Backward B: d_w_down = swiglu_out^T x d_mlp_down
    let down_bwd_b = ctx.gemm_bwd_b_bg(
        &format!("{tag}_down_bwd_b"),
        inter,
        d,
        &acts.swiglu_out.buffer,
        &acts.d_mlp_down.buffer,
        down_db,
    );

    // 13. Down Projection Backward A: d_swiglu = d_mlp_down x w_down^T
    let down_bwd_a = ctx.gemm_bwd_a_bg(
        &format!("{tag}_down_bwd_a"),
        inter,
        d,
        &acts.d_mlp_down.buffer,
        &weights.w_down.val.buffer,
        &acts.d_swiglu.buffer,
    );

    // 14. Fused SwiGLU Backward
    let u_swiglu_bwd = make_uniform_buf(dev, &format!("u_{tag}_swiglu_bwd"), &SwiGLUUniforms {
        rows: b_s as u32,
        inter_dim_vec4: (inter / 4) as u32,
        _pad0: 0,
        _pad1: 0,
    });
    let swiglu_bwd = make_bind_group(
        dev,
        &kernels.swiglu_backward_pipeline.get_bind_group_layout(0),
        &format!("{tag}_swiglu_bwd_bg"),
        &[&u_swiglu_bwd, &acts.d_swiglu.buffer, &acts.gate_up.buffer, &acts.d_gate_up.buffer],
    );

    // 15. Fused Gate-Up Backward B: d_w_gate_up = norm2_out^T x d_gate_up
    let gate_up_bwd_b = ctx.gemm_bwd_b_bg(
        &format!("{tag}_gate_up_bwd_b"),
        d,
        2 * inter,
        &acts.norm2_out.buffer,
        &acts.d_gate_up.buffer,
        gate_up_db,
    );

    // 16. Fused Gate-Up Backward A: d_norm2_out = d_gate_up x w_gate_up^T
    let gate_up_bwd_a = ctx.gemm_bwd_a_bg(
        &format!("{tag}_gate_up_bwd_a"),
        d,
        2 * inter,
        &acts.d_gate_up.buffer,
        &weights.w_gate_up.val.buffer,
        &acts.d_norm2_out.buffer,
    );

    // 17. RMSNorm 2 Backward
    let norm2_bwd = ctx.normalise_bwd_bg(
        &format!("{tag}_norm2_bwd"),
        &acts.d_norm2_out.buffer,
        &acts.attn_proj.buffer,
        &weights.mlp_norm.val.buffer,
        &acts.rsqrt_norm2.buffer,
        &acts.d_attn_proj.buffer,
    );
    let norm2_gamma_sum = if accumulate {
        ctx.gamma_sum(ctx.gamma_scratch, &format!("{tag}_norm2_gamma_sum"))
    } else {
        ctx.gamma_sum(&weights.mlp_norm.grad, &format!("{tag}_norm2_gamma_sum"))
    };
    let norm2_gamma_add = accumulate.then(|| {
        ctx.add_vec_bg(
            &format!("{tag}_norm2_gamma_add"),
            (d / 4) as u32,
            &ctx.gamma_scratch.buffer,
            &weights.mlp_norm.grad.buffer,
        )
    });

    // 18. Residual Backward 2: d_attn_proj += d_mlp_down
    let residual_bwd2 = ctx.residual_bg(&format!("{tag}_res_bwd2"), &acts.d_mlp_down.buffer, &acts.d_attn_proj.buffer);

    // 19. Out Projection Backward B: d_w_o = attn_context^T x d_attn_proj
    let out_bwd_b = ctx.gemm_bwd_b_bg(
        &format!("{tag}_out_bwd_b"),
        d,
        d,
        &acts.attn_context.buffer,
        &acts.d_attn_proj.buffer,
        out_db,
    );

    // 20. Out Projection Backward A: d_attn_context = d_attn_proj x w_o^T
    let out_bwd_a = ctx.gemm_bwd_a_bg(
        &format!("{tag}_out_bwd_a"),
        d,
        d,
        &acts.d_attn_proj.buffer,
        &weights.w_o.val.buffer,
        &acts.d_attn_context.buffer,
    );

    // 21. Attention Backward
    let u_attn_bwd = make_uniform_buf(dev, &format!("u_{tag}_attn_bwd"), &AttnUniforms {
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
        &format!("{tag}_attn_bwd_q_bg"),
        &[&u_attn_bwd, &acts.d_attn_context.buffer, &acts.qkv.buffer, &acts.attn_context.buffer, &acts.attn_lse.buffer, &acts.d_qkv.buffer],
    );
    let attn_bwd_k = make_bind_group(
        dev,
        &kernels.attn_backward_dk_pipeline_for(head_d).get_bind_group_layout(0),
        &format!("{tag}_attn_bwd_k_bg"),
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
        &format!("{tag}_attn_bwd_v_bg"),
        &[&u_attn_bwd, &acts.d_attn_context.buffer, &acts.qkv.buffer, &acts.attn_lse.buffer, &acts.d_qkv.buffer],
    );

    // 22. RoPE Backward: sign = -1.0
    let u_rope_bwd = make_uniform_buf(dev, &format!("u_{tag}_rope_bwd"), &RoPEUniforms {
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
        &format!("{tag}_rope_bwd_bg"),
        &[&u_rope_bwd, &acts.d_qkv.buffer],
    );

    // 23. QKV Projection Backward B: d_w_qkv = norm1_out^T x d_qkv
    let qkv_bwd_b = ctx.gemm_bwd_b_bg(
        &format!("{tag}_qkv_bwd_b"),
        d,
        3 * d,
        &acts.norm1_out.buffer,
        &acts.d_qkv.buffer,
        qkv_db,
    );

    // 24. QKV Projection Backward A: d_norm1_out = d_qkv x w_qkv^T
    let qkv_bwd_a = ctx.gemm_bwd_a_bg(
        &format!("{tag}_qkv_bwd_a"),
        d,
        3 * d,
        &acts.d_qkv.buffer,
        &weights.w_qkv.val.buffer,
        &acts.d_norm1_out.buffer,
    );

    // 25. RMSNorm 1 Backward
    let norm1_bwd = ctx.normalise_bwd_bg(
        &format!("{tag}_norm1_bwd"),
        &acts.d_norm1_out.buffer,
        cur_x_buffer,
        &weights.attn_norm.val.buffer,
        &acts.rsqrt_norm1.buffer,
        prev_d_x_buffer,
    );
    let norm1_gamma_sum = if accumulate {
        ctx.gamma_sum(ctx.gamma_scratch, &format!("{tag}_norm1_gamma_sum"))
    } else {
        ctx.gamma_sum(&weights.attn_norm.grad, &format!("{tag}_norm1_gamma_sum"))
    };
    let norm1_gamma_add = accumulate.then(|| {
        ctx.add_vec_bg(
            &format!("{tag}_norm1_gamma_add"),
            (d / 4) as u32,
            &ctx.gamma_scratch.buffer,
            &weights.attn_norm.grad.buffer,
        )
    });

    // 26. Residual Backward 1: prev_d_x += d_attn_proj
    let residual_bwd1 = ctx.residual_bg(&format!("{tag}_res_bwd1"), &acts.d_attn_proj.buffer, prev_d_x_buffer);

    let (down_bwd_add, gate_up_bwd_add, out_bwd_add, qkv_bwd_add) = if accumulate {
        (
            Some(ctx.add_vec_bg(&format!("{tag}_down_bwd_add"), (inter * d / 4) as u32, &ctx.db_scratch.buffer, &weights.w_down.grad.buffer)),
            Some(ctx.add_vec_bg(&format!("{tag}_gate_up_bwd_add"), (d * 2 * inter / 4) as u32, &ctx.db_scratch.buffer, &weights.w_gate_up.grad.buffer)),
            Some(ctx.add_vec_bg(&format!("{tag}_out_bwd_add"), (d * d / 4) as u32, &ctx.db_scratch.buffer, &weights.w_o.grad.buffer)),
            Some(ctx.add_vec_bg(&format!("{tag}_qkv_bwd_add"), (d * 3 * d / 4) as u32, &ctx.db_scratch.buffer, &weights.w_qkv.grad.buffer)),
        )
    } else {
        (None, None, None, None)
    };

    LayerBindGroups {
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
        down_bwd_add,
        gate_up_bwd_add,
        out_bwd_add,
        qkv_bwd_add,
        norm1_gamma_add,
        norm2_gamma_add,
        vr_first_add: None,
    }
}

/// The nodes a gated pass adds to `prebake_layer`'s graph, for the 1-based `pass` of `layer`.
///
/// A gated residual is `x + alpha * f(x)` with the *raw* `f(x)` kept, because the gate's gradient
/// is `<dL/dx, f(x)>`: the projection therefore lands in its own buffer and the sum is formed
/// after it, and the two projection backwards read `alpha` times the residual's gradient.
fn prebake_gates(
    ctx: &Prebake,
    tag: &str,
    weights: &LayerWeights,
    acts: &LayerActivations,
    pass: &LoopPass,
    in_x: &wgpu::Buffer,
    attn_idx: usize,
    ff_idx: usize,
    accumulate: bool,
) -> GatedNodes {
    let d = ctx.config.hidden_dim;
    let inter = ctx.config.intermediate_dim;
    let proj_raw = pass.proj_raw.as_ref().expect("a gated pass has a raw projection buffer");
    let down_raw = pass.down_raw.as_ref().expect("a gated pass has a raw down buffer");
    let d_down = pass.d_down.as_ref().expect("a gated pass has a scaled down gradient");
    let d_proj = pass.d_proj.as_ref().expect("a gated pass has a scaled projection gradient");

    // Forward: the projections land in their own buffers and the residuals sum them in.
    let out_fwd = ctx.gemm_fwd_bg(
        &format!("{tag}_out_fwd_raw"),
        d,
        d,
        &acts.attn_context.buffer,
        &weights.w_o.val.buffer,
        &proj_raw.buffer,
    );
    let residual1 = ctx.scaled_add_bg(
        &format!("{tag}_res1_gated"),
        attn_idx as u32,
        0,
        in_x,
        &proj_raw.buffer,
        &acts.attn_proj.buffer,
    );
    let down_fwd = ctx.gemm_fwd_bg(
        &format!("{tag}_down_fwd_raw"),
        inter,
        d,
        &acts.swiglu_out.buffer,
        &weights.w_down.val.buffer,
        &down_raw.buffer,
    );
    let residual2 = ctx.scaled_add_bg(
        &format!("{tag}_res2_gated"),
        ff_idx as u32,
        0,
        &acts.attn_proj.buffer,
        &down_raw.buffer,
        &acts.mlp_down.buffer,
    );

    // Backward: the gate dots, the two scaled copies the projections read.
    let d_down_scale = ctx.loop_scale_bg(
        &format!("{tag}_d_down_scale"),
        ff_idx as u32,
        0,
        &acts.d_mlp_down.buffer,
        &d_down.buffer,
    );
    let d_proj_scale = ctx.loop_scale_bg(
        &format!("{tag}_d_proj_scale"),
        attn_idx as u32,
        0,
        &acts.d_attn_proj.buffer,
        &d_proj.buffer,
    );
    // The same target rule the ungated node follows: the parameter's gradient on the highest
    // pass, the shared scratch on every pass below it. One `*_bwd_add` per pass then folds it in,
    // whichever of the two variants ran.
    let down_db = if accumulate { &ctx.db_scratch.buffer } else { &weights.w_down.grad.buffer };
    let out_db = if accumulate { &ctx.db_scratch.buffer } else { &weights.w_o.grad.buffer };
    let down_bwd_b = ctx.gemm_bwd_b_bg(
        &format!("{tag}_down_bwd_b_gated"),
        inter,
        d,
        &acts.swiglu_out.buffer,
        &d_down.buffer,
        down_db,
    );
    let down_bwd_a = ctx.gemm_bwd_a_bg(
        &format!("{tag}_down_bwd_a_gated"),
        inter,
        d,
        &d_down.buffer,
        &weights.w_down.val.buffer,
        &acts.d_swiglu.buffer,
    );
    let out_bwd_b = ctx.gemm_bwd_b_bg(
        &format!("{tag}_out_bwd_b_gated"),
        d,
        d,
        &acts.attn_context.buffer,
        &d_proj.buffer,
        out_db,
    );
    let out_bwd_a = ctx.gemm_bwd_a_bg(
        &format!("{tag}_out_bwd_a_gated"),
        d,
        d,
        &d_proj.buffer,
        &weights.w_o.val.buffer,
        &acts.d_attn_context.buffer,
    );
    let gate_ff_dot = ctx.dot_bg(
        &format!("{tag}_gate_ff_dot"),
        ff_idx as u32,
        &acts.d_mlp_down.buffer,
        &down_raw.buffer,
    );
    let gate_attn_dot = ctx.dot_bg(
        &format!("{tag}_gate_attn_dot"),
        attn_idx as u32,
        &acts.d_attn_proj.buffer,
        &proj_raw.buffer,
    );

    GatedNodes {
        out_fwd,
        residual1,
        down_fwd,
        residual2,
        d_down_scale,
        d_proj_scale,
        down_bwd_b,
        down_bwd_a,
        out_bwd_b,
        out_bwd_a,
        gate_ff_dot,
        gate_attn_dot,
    }
}

/// The nodes one pass boundary adds: the parameter-free norm, the blend, and the three gradients
/// that leave the pass. `prev_out` is the state the previous pass produced, `dz` this pass's
/// block-input gradient and `d_prev` the buffer the previous pass reads as its output gradient.
fn prebake_entry(
    ctx: &Prebake,
    tag: &str,
    config: &ModelConfig,
    pass: &LoopPass,
    prev_out: &wgpu::Buffer,
    x_embed: &wgpu::Buffer,
    dz: &wgpu::Buffer,
    d_prev: &wgpu::Buffer,
) -> LoopEntryNodes {
    let ones = ctx.ones_gamma.expect("a looped model owns the ones gain").buffer.clone();
    let h_norm = pass.h_norm.as_ref();
    let inject_idx = config.loop_inject_index();
    // Only a pass with the boundary norm has an `1/rms` to read; the norm and its backward are
    // the two nodes that use it, and both are conditional on the same flag.
    let rsqrt_bound = pass.rsqrt_bound.as_ref();

    let boundary_fwd = match (h_norm, rsqrt_bound) {
        (Some(h), Some(rsqrt)) => Some(ctx.normalise_bg(
            &format!("{tag}_boundary_fwd"),
            prev_out,
            &ones,
            &h.buffer,
            &rsqrt.buffer,
        )),
        _ => None,
    };

    // What the blend mixes the input with: the boundary norm's output when that ran, the
    // previous pass's state itself when the loop reinjects without normalising.
    let blend_h: &wgpu::Buffer = match h_norm {
        Some(h) => &h.buffer,
        None => prev_out,
    };

    let blend = match inject_idx {
        Some(idx) => Some(ctx.blend_bg(
            &format!("{tag}_blend"),
            idx as u32,
            x_embed,
            blend_h,
            &pass.z.as_ref().expect("an injected pass has z").buffer,
        )),
        None => None,
    };

    let embed_bwd = match (&pass.d_embed_scale, ctx.loop_inject_index_of()) {
        (Some(scaled), Some(_)) => Some(ctx.bind(
            &format!("{tag}_embed_bwd"),
            &ctx.kernels.embedding_backward_pipeline.get_bind_group_layout(0),
            &[&ctx.embed_bwd_uniform, &ctx.input_buf.buffer, &scaled.buffer, &ctx.embed.grad.buffer],
        )),
        _ => None,
    };

    // The boundary norm's backward reads `(1 - w) * dz` when the input was re-injected and `dz`
    // itself when it was not: the norm is the last thing between the pass and the previous one,
    // so it is always the node that writes the previous pass's output gradient.
    let boundary_bwd = rsqrt_bound.map(|rsqrt| {
        let dy = match &pass.dz_scaled {
            Some(scaled) => &scaled.buffer,
            None => dz,
        };
        ctx.normalise_bwd_bg(
            &format!("{tag}_boundary_bwd"),
            dy,
            prev_out,
            &ones,
            &rsqrt.buffer,
            d_prev,
        )
    });

    match inject_idx {
        Some(idx) => {
            let handoff = match &pass.dz_scaled {
                // `(1 - w) * dz` goes to the norm's backward through the scaled buffer.
                Some(scaled) => {
                    ctx.loop_scale_bg(&format!("{tag}_dz_scale"), idx as u32, 1, dz, &scaled.buffer)
                }
                // No boundary norm: `(1 - w) * dz` is the previous pass's output gradient.
                None => ctx.loop_scale_bg(&format!("{tag}_dz_scale"), idx as u32, 1, dz, d_prev),
            };
            LoopEntryNodes {
                boundary_fwd,
                blend,
                blend_dot: Some(ctx.blend_dot_bg(
                    &format!("{tag}_blend_dot"),
                    idx as u32,
                    dz,
                    x_embed,
                    blend_h,
                )),
                embed_scale: Some(ctx.loop_scale_bg(
                    &format!("{tag}_embed_scale"),
                    idx as u32,
                    0,
                    dz,
                    &pass.d_embed_scale.as_ref().expect("an injected pass scatters w*dz").buffer,
                )),
                embed_bwd,
                handoff: Some(handoff),
                boundary_bwd,
            }
        }
        // Boundary norm without re-injection: the norm's backward reads `dz` itself, so there is
        // nothing to scale and no hand-off node.
        None => LoopEntryNodes {
            boundary_fwd,
            blend,
            blend_dot: None,
            embed_scale: None,
            embed_bwd: None,
            handoff: None,
            boundary_bwd,
        },
    }
}

/// One application of a block beyond the first: its activations, its nodes, the gate nodes when
/// the pass is gated and the boundary nodes when the pass has any.
///
/// This is where "shared weights, separate activations" is decided: `weights` is the block's one
/// set of six parameters, and everything this function allocates is activation.
#[allow(clippy::too_many_arguments)]
fn build_loop_pass(
    ctx: &Prebake,
    tag: &str,
    l: usize,
    p: usize,
    weights: &LayerWeights,
    // The model's first application: layer 0, pass 1. The value residual blends every later
    // application's V slice towards *its* QKV row, whatever layer the application belongs to.
    first_acts: &LayerActivations,
    prev_out: &wgpu::Buffer,
    prev_d_out: &wgpu::Buffer,
) -> (LoopPass, PassBindGroups) {
    let engine = ctx.engine;
    let b_s = ctx.b_s;
    let d = ctx.config.hidden_dim;
    let config = ctx.config;
    let spec = config.loop_spec();
    let gated = config.loop_attn_index(l, p).is_some() && config.loop_ff_index(l, p).is_some();
    let inject = spec.input_inject;
    let boundary = spec.boundary_norm;
    let vr_here = config.vr_index(l, p).is_some();
    let acts = allocate_activations(ctx, tag, vr_here);
    let at = |what: &str| engine.create_buffer(&format!("{tag}_{what}"), b_s * d);

    let pass = LoopPass {
        acts,
        z: inject.then(|| at("z")),
        h_norm: boundary.then(|| at("h_norm")),
        rsqrt_bound: boundary.then(|| engine.create_buffer(&format!("{tag}_rsqrt_bound"), b_s)),
        proj_raw: gated.then(|| at("proj_raw")),
        down_raw: gated.then(|| at("down_raw")),
        dz: (inject || boundary).then(|| at("dz")),
        dz_scaled: (inject && boundary).then(|| at("dz_scaled")),
        d_embed_scale: inject.then(|| at("d_embed_scale")),
        d_down: gated.then(|| at("d_down")),
        d_proj: gated.then(|| at("d_proj")),
    };

    // The block input: the blend's output, else the boundary norm's, else the previous pass's
    // output itself (no copy, and `norm1` reads it where it lies). With the x0 shortcut on,
    // this stream is the blend's *source* and the block reads the application's own blend
    // output, which keeps the source intact for the weight's gradient dot.
    let x0_src: &wgpu::Buffer = match (&pass.z, &pass.h_norm) {
        (Some(z), _) => &z.buffer,
        (None, Some(h)) => &h.buffer,
        (None, None) => prev_out,
    };
    let in_x: &wgpu::Buffer = match &pass.acts.x0_out {
        Some(out) => &out.buffer,
        None => x0_src,
    };
    // The block-input gradient: its own buffer when the pass boundary still has to transform it,
    // otherwise straight into the previous pass's output gradient.
    let d_in_x: &wgpu::Buffer = match &pass.dz {
        Some(dz) => &dz.buffer,
        None => prev_d_out,
    };

    let block = prebake_layer(ctx, tag, weights, &pass.acts, in_x, d_in_x, true);
    let gate = if gated {
        Some(prebake_gates(
            ctx,
            tag,
            weights,
            &pass.acts,
            &pass,
            in_x,
            config.loop_attn_index(l, p).expect("gated"),
            config.loop_ff_index(l, p).expect("gated"),
            true,
        ))
    } else {
        None
    };

    let entry = match &pass.dz {
        Some(dz) => Some(prebake_entry(
            ctx,
            tag,
            config,
            &pass,
            prev_out,
            &ctx.x_embed.buffer,
            &dz.buffer,
            prev_d_out,
        )),
        None => None,
    };

    // The x0 shortcut's node set for this application. The scale node multiplies `dz` in
    // place, which is what the boundary's backward and its dots must read.
    let x0 = pass.acts.x0_out.as_ref().map(|out| {
        ctx.x0_nodes(
            &format!("{tag}_x0"),
            config.x0_l0_index(l).expect("x0 on"),
            config.x0_l1_index(l).expect("x0 on"),
            x0_src,
            &out.buffer,
            d_in_x,
            &ctx.d_x.buffer,
        )
    });
    // The value residual's node set: the blend pulls this application's V slice towards the
    // first application's, whose QKV row is the one `first_acts` holds.
    let vr = config.vr_index(l, p).map(|idx| {
        let v_raw = pass
            .acts
            .v_raw
            .as_ref()
            .expect("an application with a value-residual weight keeps its raw V");
        ctx.vr_nodes(
            &format!("{tag}_vr"),
            idx,
            &pass.acts.qkv.buffer,
            &first_acts.qkv.buffer,
            &v_raw.buffer,
            &pass.acts.d_qkv.buffer,
            &ctx.d_v_first.expect("value residual on").buffer,
        )
    });

    (pass, PassBindGroups { block, gate, entry, x0, vr })
}

/// One forward and one backward bind group per (layer, source) pair of the depth-mixing
/// graph: layer l mixes the embedding and the outputs of blocks 0..l-1.
///
/// When the fused mix+norm kernel covers layer `l` (`mix_norm_pipeline_for(l + 1)` answers a
/// pipeline), `mix_fwd_bg[l]` also ends with ONE more bind group, the fused one: uniform, alpha,
/// the block's norm gain, `mix[l]`, the norm's output and rsqrt buffers, then the `l + 1`
/// sources. `dispatch_mix_forward` walks the first `l + 1` (the per-source prefix) and the fused
/// dispatch takes the last, so a row is `l + 2` entries long when the fusion exists and `l + 1`
/// when the layer mixes more sources than the widest kernel holds.
fn prebake_mix(
    ctx: &Prebake,
    alpha: &Parameter,
    tensors: &GlobalTensors,
    outs: &[&wgpu::Buffer],
    d_outs: &[&wgpu::Buffer],
    mix: &[GpuBuffer],
    d_mix: &[GpuBuffer],
    norm_gammas: &[&wgpu::Buffer],
    norm_outs: &[&wgpu::Buffer],
    norm_rsqrts: &[&wgpu::Buffer],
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
            let u_mix = make_uniform_buf(dev, &format!("u_mix_l{l}_j{j}"), &MixUniforms {
                count_vec4,
                idx,
                _pad0: 0,
                _pad1: 0,
            });

            // A block's contribution to a later block's input is the output of its *last* pass:
            // the loop's product is what the next block reads.
            let (src_x, dst_dx): (&wgpu::Buffer, &wgpu::Buffer) = if j == 0 {
                (&tensors.x_embed.buffer, &tensors.d_x.buffer)
            } else {
                (outs[j - 1], d_outs[j - 1])
            };

            fwd_row.push(make_bind_group(
                dev,
                &kernels.mix_axpby_pipeline.get_bind_group_layout(0),
                &format!("mix_l{l}_j{j}_fwd_bg"),
                &[&u_mix, &alpha.val.buffer, src_x, &mix[l].buffer],
            ));

            bwd_row.push(make_bind_group(
                dev,
                &kernels.mix_dot_pipeline.get_bind_group_layout(0),
                &format!("mix_l{l}_j{j}_bwd_bg"),
                &[&u_mix, &alpha.val.buffer, &alpha.grad.buffer, &d_mix[l].buffer, src_x, dst_dx],
            ));
        }

        // The fused bind group: the same sources the per-source groups walk, plus the norm gain
        // and the two buffers the block's first norm writes (`norm1_out`, `rsqrt_norm1` of the
        // block's first pass). Its uniform carries the layer's first tap index instead of one
        // index per source, because the generated kernel adds `alpha_base + j` itself.
        if let Some(pipeline) = kernels.mix_norm_pipeline_for(l + 1) {
            let u_fused = make_uniform_buf(dev, &format!("u_mix_norm_l{l}"), &MixNormUniforms {
                rows: ctx.b_s as u32,
                dim: ctx.config.hidden_dim as u32,
                eps: ctx.config.eps,
                alpha_base: (l * ctx.config.num_layers) as u32,
            });
            let mut buffers: Vec<&wgpu::Buffer> = vec![
                &u_fused,
                &alpha.val.buffer,
                norm_gammas[l],
                &mix[l].buffer,
                norm_outs[l],
                norm_rsqrts[l],
            ];
            for j in 0..=l {
                buffers.push(if j == 0 { &tensors.x_embed.buffer } else { outs[j - 1] });
            }
            fwd_row.push(make_bind_group(
                dev,
                &pipeline.get_bind_group_layout(0),
                &format!("mix_norm_l{l}_fwd_bg"),
                &buffers,
            ));
        }

        mix_fwd_bg.push(fwd_row);
        mix_bwd_bg.push(bwd_row);
    }

    (mix_fwd_bg, mix_bwd_bg)
}

/// Embedding, final norm, LM head and the cross-entropy that ties them together. Reads the
/// last block's last pass, so it can only run after every layer exists.
fn prebake_global(
    ctx: &Prebake,
    tensors: &GlobalTensors,
    last_acts: &LayerActivations,
    pass_outs: &[&GpuBuffer],
    pass_loss_scalars: &[GpuBuffer],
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

    // 4b. The logit softcap, when the flag is on: the forward caps the head's output in place
    //     before the cross-entropy reads it, the backward scales the gradient by the cap's
    //     derivative before the LM-head backward reads it. Both are absent with the flag off,
    //     so the loss path is then the one it always was.
    let (softcap_forward, softcap_backward) = if ctx.config.logit_softcap {
        let (fwd, bwd) = ctx.softcap_bgs("softcap", &tensors.logits.buffer, &tensors.d_logits.buffer);
        (Some(fwd), Some(bwd))
    } else {
        (None, None)
    };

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
    let embed_bwd = make_bind_group(
        dev,
        &kernels.embedding_backward_pipeline.get_bind_group_layout(0),
        "embed_bwd_bg",
        &[&ctx.embed_bwd_uniform, &tensors.input_buf.buffer, &tensors.d_x.buffer, &tensors.embed.grad.buffer],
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

    // 10. The per-pass loss probe and the loop scalars' gradient. Both exist only when the model
    //     loops; a dense model has one `pass_out` and neither is built.
    //
    //     The probe's cross-entropy writes the training `d_logits` buffer, which is dead by the
    //     time the probe runs (the trainer dispatches it after the backward) and which the next
    //     step's cross-entropy overwrites anyway. Its loss goes to a dedicated one-float scalar
    //     per pass, so the passes are readable separately instead of as one sum.
    let pass_loss = if ctx.config.loop_spec().enabled() && pass_outs.len() == pass_loss_scalars.len() {
        let x_norm = ctx.pass_loss_x_norm.expect("a looped model has the probe's scratch");
        let rsqrt = ctx.pass_loss_rsqrt.expect("a looped model has the probe's rsqrt");
        let probe_logits = ctx.pass_loss_logits.expect("a looped model has the probe's logits");
        pass_outs
            .iter()
            .zip(pass_loss_scalars)
            .enumerate()
            .map(|(p, (out, scalar))| {
                let final_norm = ctx.normalise_bg(
                    &format!("pass_loss_norm{p}"),
                    &out.buffer,
                    &tensors.final_norm.val.buffer,
                    &x_norm.buffer,
                    &rsqrt.buffer,
                );
                let lm_head = ctx.gemm_fwd_bg(
                    &format!("pass_loss_lm_head{p}"),
                    d,
                    vocab,
                    &x_norm.buffer,
                    &tensors.lm_head.val.buffer,
                    &probe_logits.buffer,
                );
                // The probe reports the loss the training path computes, so a capped model
                // caps the probe's logits too. The probe runs after the backward, where
                // `d_logits` is dead, so no backward cap exists for it.
                let softcap = ctx
                    .config
                    .logit_softcap
                    .then(|| {
                        let (fwd, _) = ctx.softcap_bgs(&format!("pass_loss_cap{p}"), &probe_logits.buffer, &tensors.d_logits.buffer);
                        fwd
                    });
                let cross_entropy = make_bind_group(
                    dev,
                    &kernels.cross_entropy_layout(vocab),
                    &format!("pass_loss_ce{p}_bg"),
                    &[&u_ce, &probe_logits.buffer, &tensors.target_buf.buffer, &tensors.d_logits.buffer, &scalar.buffer],
                );
                PassLossNodes { final_norm, lm_head, cross_entropy, softcap }
            })
            .collect()
    } else {
        Vec::new()
    };

    let loop_gate_finalize = ctx.loop_gates.map(|gates| {
        let u = ctx.uniform(
            "loop_gate_finalize",
            &LoopCountUniforms {
                count: ctx.config.loop_scalar_count() as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        ctx.bind(
            "loop_gate_finalize",
            &kernels.loop_gate_finalize_pipeline.get_bind_group_layout(0),
            &[
                &u,
                &gates.val.buffer,
                &ctx.loop_raw.expect("a looped model has a raw gradient").buffer,
                &gates.grad.buffer,
            ],
        )
    });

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
        pass_loss,
        loop_gate_finalize,
        softcap_forward,
        softcap_backward,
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
        let spec = config.loop_spec();
        let passes = spec.passes();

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

        // The loop's scalars, drawn from the recipe's own initial values rather than the random
        // stream: `w = 0.99` and every gate at `0.5` are what the measurements started from, so
        // they are part of the arithmetic, not of the seeding. A loop whose inject and gates are
        // both off holds no scalars at all: a zero-width parameter cannot be bound, so the
        // parameter and its raw gradient simply do not exist for that model.
        let loop_scalars_exist = spec.enabled() && config.loop_scalar_elements() > 0;
        let loop_gates = loop_scalars_exist.then(|| {
            let mut init = vec![0.0f32; config.loop_scalar_elements()];
            if let Some(i) = config.loop_inject_index() {
                init[i] = crate::nn::loop_depth::INJECT_LOGIT_AT_0_99;
            }
            for l in 0..config.num_layers {
                for p in 2..=passes {
                    for idx in [config.loop_attn_index(l, p), config.loop_ff_index(l, p)].into_iter().flatten() {
                        init[idx] = crate::nn::loop_depth::GATE_LOGIT_AT_HALF;
                    }
                }
            }
            Parameter::new(engine, kernels, &grad_sq, "loop_gates", config.loop_scalar_elements(), &init)
        });
        let loop_gate_raw = loop_scalars_exist.then(|| {
            engine.create_buffer("loop_gate_raw", config.loop_scalar_elements())
        });
        let ones_gamma = spec.enabled().then(|| {
            let ones = vec![1.0f32; d];
            engine.create_buffer_init("loop_ones_gamma", &ones)
        });

        // The recipe upgrades' scalars, drawn at the identity values that leave the model's
        // function exactly where the baseline put it: `l0 = 1`, `l1 = 0`, `lv = 1`. Learned
        // directly, no sigmoid, no finalize pass — the gradient dots write the parameter's
        // gradient itself. A model with neither scalar mechanism on holds no buffer at all,
        // the way a dense model holds no loop.
        let recipe_elements = config.recipe_scalar_elements();
        let recipe = (recipe_elements > 0).then(|| {
            let mut init = vec![0.0f32; recipe_elements];
            for l in 0..config.num_layers {
                if let (Some(i0), Some(i1)) = (config.x0_l0_index(l), config.x0_l1_index(l)) {
                    init[i0] = 1.0;
                    init[i1] = 0.0;
                }
            }
            for l in 0..config.num_layers {
                for p in 1..=passes {
                    if let Some(i) = config.vr_index(l, p) {
                        init[i] = 1.0;
                    }
                }
            }
            Parameter::new(engine, kernels, &grad_sq, "recipe_scalars", recipe_elements, &init)
        });
        let d_v_first = config.value_residual.then(|| engine.create_buffer("d_v_first", b_s * d));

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

        // The per-pass loss probe: one scalar per pass of the last block, plus the scratch its
        // norm, head and logits row reuse. Only a looped model has them.
        let pass_loss_scalar: Vec<GpuBuffer> = if spec.enabled() {
            (1..=passes).map(|p| engine.create_buffer(&format!("pass_loss_scalar_p{p}"), 1)).collect()
        } else {
            Vec::new()
        };
        let (pass_loss_x_norm, pass_loss_rsqrt, pass_loss_logits) = if spec.enabled() {
            (
                Some(engine.create_buffer("pass_loss_x_norm", b_s * d)),
                Some(engine.create_buffer("pass_loss_rsqrt", b_s)),
                Some(engine.create_buffer("pass_loss_logits", b_s * vocab)),
            )
        } else {
            (None, None, None)
        };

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
        // One weight gradient the size of the *largest* hidden matrix, for the passes that must
        // add instead of store: gate_up is `d x 2*inter`, which is wider than `qkv`'s `d x 3*d`
        // as soon as `2*inter > 3*d`, and a scratch sized for qkv would overrun it.
        let db_scratch_elements = [d * 3 * d, d * d, d * 2 * config.intermediate_dim, config.intermediate_dim * d]
            .into_iter()
            .max()
            .unwrap_or(1);
        let db_scratch = engine.create_buffer("db_accum_scratch", db_scratch_elements);
        let gamma_scratch = engine.create_buffer("gamma_accum_scratch", d);
        let ctx = Prebake {
            engine,
            kernels,
            config: &config,
            batch_size,
            b_s,
            grad_sq: &grad_sq,
            norm_partials: engine.create_buffer("norm_dgamma_partials", norm_groups * d),
            db_split_scratch: &db_split_scratch,
            db_scratch: &db_scratch,
            gamma_scratch: &gamma_scratch,
            loop_gates: loop_gates.as_ref(),
            loop_raw: loop_gate_raw.as_ref(),
            recipe: recipe.as_ref(),
            d_v_first: d_v_first.as_ref(),
            ones_gamma: ones_gamma.as_ref(),
            x_embed: &x_embed,
            d_x: &d_x,
            embed: &embed,
            input_buf: &input_buf,
            embed_bwd_uniform: make_uniform_buf(&engine.device, "u_embed_bwd", &EmbeddingBackwardUniforms {
                num_tokens: b_s as u32,
                dim: d as u32,
                vocab_size: vocab as u32,
                _pad: 0,
            }),
            pass_loss_x_norm: pass_loss_x_norm.as_ref(),
            pass_loss_rsqrt: pass_loss_rsqrt.as_ref(),
            pass_loss_logits: pass_loss_logits.as_ref(),
            gamma_sum_uniform: make_uniform_buf(&engine.device, "u_gamma_sum", &ColumnSumUniforms {
                rows: norm_groups as u32,
                cols: d as u32,
                _pad0: 0,
                _pad1: 0,
            }),
        };

        // 6. Per-layer weights, activations and bind groups. The weights are drawn once per
        //    block and every pass shares them; the activations are one set per (block, pass),
        //    because the backward needs each pass's own QKV, SwiGLU output and gate projections.
        let mut layers = Vec::with_capacity(config.num_layers);
        let mut layer_acts: Vec<LayerActivations> = Vec::with_capacity(config.num_layers);
        let mut layer_passes: Vec<Vec<LoopPass>> = Vec::with_capacity(config.num_layers);
        let mut layer_bind_groups: Vec<Vec<PassBindGroups>> = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let weights = allocate_weights(&ctx, l);
            // The value residual's first application is `(0, pass 1)`, the one every other
            // application blends towards: it carries no weight, so it keeps no raw copy.
            let acts = allocate_activations(&ctx, &format!("l{l}"), l > 0);
            // With the x0 shortcut on the block's first norm reads the blend output, and the
            // pre-blend stream stays intact for the weight's gradient dot.
            let x0_src: &wgpu::Buffer = &mix[l].buffer;
            let in_x_first: &wgpu::Buffer = match &acts.x0_out {
                Some(out) => &out.buffer,
                None => x0_src,
            };
            // The first pass of a looped model's block adds its weight gradient to the block's
            // own instead of storing over it: it is one of `T` contributors to the same weights.
            let first = prebake_layer(
                &ctx,
                &format!("l{l}p1"),
                &weights,
                &acts,
                in_x_first,
                &d_mix[l].buffer,
                passes > 1,
            );
            // The x0 shortcut's node set for the first pass, and — on the model's first
            // application — the node that closes the value residual's scatter.
            let x0 = acts
                .x0_out
                .as_ref()
                .map(|out| {
                    ctx.x0_nodes(
                        &format!("l{l}p1_x0"),
                        config.x0_l0_index(l).expect("x0 on"),
                        config.x0_l1_index(l).expect("x0 on"),
                        x0_src,
                        &out.buffer,
                        &d_mix[l].buffer,
                        &d_x.buffer,
                    )
                });
            // The value residual's node set for the first pass of every block after the first:
            // on a dense model these ARE the applications after the first, and they blend
            // towards layer 0's V row like every later loop pass does.
            let vr = if l >= 1 && config.value_residual {
                let v_raw = acts
                    .v_raw
                    .as_ref()
                    .expect("an application with a value-residual weight keeps its raw V");
                Some(ctx.vr_nodes(
                    &format!("l{l}p1_vr"),
                    config.vr_index(l, 1).expect("value residual on"),
                    &acts.qkv.buffer,
                    &layer_acts[0].qkv.buffer,
                    &v_raw.buffer,
                    &acts.d_qkv.buffer,
                    &ctx.d_v_first.expect("value residual on").buffer,
                ))
            } else {
                None
            };
            let mut block = first;
            if l == 0 && config.value_residual {
                block.vr_first_add =
                    Some(ctx.vr_first_add_bg("l0p1_vr_first", &acts.d_qkv.buffer));
            }
            layer_bind_groups.push(vec![PassBindGroups { block, gate: None, entry: None, x0, vr }]);
            layer_acts.push(acts);
            layers.push(weights);
            layer_passes.push(Vec::new());
        }

        // The loop passes read the previous pass's output, so they are built after every block's
        // first pass exists, one block at a time: pass `p` of block `l` reads pass `p-1`.
        for l in 0..config.num_layers {
            for p in 2..=passes {
                let (prev_out, prev_d_out) = if p == 2 {
                    (&layer_acts[l].mlp_down, &layer_acts[l].d_mlp_down)
                } else {
                    let prev = &layer_passes[l][p - 3];
                    (&prev.acts.mlp_down, &prev.acts.d_mlp_down)
                };
                let tag = format!("l{l}p{p}");
                let (pass, nodes) = build_loop_pass(
                    &ctx,
                    &tag,
                    l,
                    p,
                    &layers[l],
                    &layer_acts[0],
                    &prev_out.buffer,
                    &prev_d_out.buffer,
                );
                layer_passes[l].push(pass);
                layer_bind_groups[l].push(nodes);
            }
        }

        // 7. Depth-mixing bind groups, one pair per (layer, source); a source is the last pass
        //    of the block that produced it.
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
        let outs: Vec<&wgpu::Buffer> = (0..config.num_layers)
            .map(|l| -> &wgpu::Buffer {
                match layer_passes[l].last() {
                    Some(pass) => &pass.acts.mlp_down.buffer,
                    None => &layer_acts[l].mlp_down.buffer,
                }
            })
            .collect();
        let d_outs: Vec<&wgpu::Buffer> = (0..config.num_layers)
            .map(|l| -> &wgpu::Buffer {
                match layer_passes[l].last() {
                    Some(pass) => &pass.acts.d_mlp_down.buffer,
                    None => &layer_acts[l].d_mlp_down.buffer,
                }
            })
            .collect();
        // The fused mix+norm bind groups need each block's first-pass norm: its gain, its output
        // and the rsqrt the backward reads. All three belong to `layer_acts[l]`, the first pass's
        // activation set.
        let norm_gammas: Vec<&wgpu::Buffer> =
            layers.iter().map(|w| &*w.attn_norm.val.buffer).collect();
        let norm_outs: Vec<&wgpu::Buffer> =
            layer_acts.iter().map(|a| &*a.norm1_out.buffer).collect();
        let norm_rsqrts: Vec<&wgpu::Buffer> =
            layer_acts.iter().map(|a| &*a.rsqrt_norm1.buffer).collect();
        let (mix_fwd_bg, mix_bwd_bg) = prebake_mix(
            &ctx,
            &alpha,
            &global_tensors,
            &outs,
            &d_outs,
            &mix,
            &d_mix,
            &norm_gammas,
            &norm_outs,
            &norm_rsqrts,
        );

        // 8. Everything outside the block stack; the final norm and LM head read the last pass
        let last_l = config.num_layers - 1;
        let last_acts: &LayerActivations = match layer_passes[last_l].last() {
            Some(pass) => &pass.acts,
            None => &layer_acts[last_l],
        };
        // The per-pass probe reads every pass of the last block; a dense model has one.
        let mut pass_outs: Vec<&GpuBuffer> = Vec::with_capacity(passes);
        pass_outs.push(&layer_acts[last_l].mlp_down);
        pass_outs.extend(layer_passes[last_l].iter().map(|pass| &pass.acts.mlp_down));
        let global_bind_groups =
            prebake_global(&ctx, &global_tensors, last_acts, &pass_outs, &pass_loss_scalar);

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
            loop_gates,
            loop_gate_raw,
            recipe,
            d_v_first,
            pass_loss_scalar,
            ones_gamma,
            layers,
            final_norm,
            lm_head,
            input_buf,
            target_buf,
            x_embed,
            layer_acts,
            loop_passes: layer_passes,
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
            pass_loss_probe: false,
        })
    }
}
