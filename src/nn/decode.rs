//! Incremental decoding: one token per step, keys and values accumulated in a [`KvCache`].
//!
//! # Why this is a second graph and not the training graph with one row
//!
//! Every bind group of `nn/builder.rs` is baked for `b_s = batch_size * seq_len` rows: the GEMM
//! uniforms carry `m = b_s`, the norms carry `rows = b_s`, the RoPE kernel takes its position
//! from the row index. Feeding one row through that graph still walks every buffer, so it costs
//! the whole context and buys nothing. This module therefore bakes its own single-row bind
//! groups — `m = 1`, `rows = 1`, one RoPE dispatch at an explicit `pos` — against the *same*
//! weight buffers the model already owns. No parameter is copied and no checkpoint code changes.
//!
//! # Looped depth: the decoder runs the same `T` applications
//!
//! A looped model must generate with the depth it was trained with. The decoder therefore holds
//! one set of rows and bind groups per *(block, pass)*, exactly as the trainer does, and the
//! cache holds `T` key/value slots per block instead of one: pass `p` of block `l` attends over
//! the keys *it* wrote, which is what the batched kernel sees (every row of a pass reads the
//! previous passes' `qkv` of that pass only — the passes are separate attention calls over the
//! same positions, not one call over more positions).
//!
//! The loop's boundary runs between two passes: the parameter-free RMSNorm, then
//! `z = w*e + (1-w)*h`, and both residual adds are scaled by their gate. At `loop_count = 1`
//! none of it exists and the dispatch list is the dense one.
//!
//! # Why the answer is bit-identical to the full-context forward
//!
//! Attention is where an incremental decoder usually stops agreeing with the batched pass, and
//! the shaders here are written to avoid that:
//!
//! - `KV_APPEND_WGSL` copies the K and V rows the fused QKV GEMM just produced, so
//!   the cache holds exactly the values the batched kernel would have staged from the QKV buffer.
//! - `CAUSAL_ATTN_DECODE_WGSL` gives one head to one lane and walks the keys `0 ..= pos` in one
//!   thread. The batched kernel walks the same keys in ascending tile order, so the online
//!   softmax sees the same sequence of maximums, rescales and `fma`s: same values, same order,
//!   same rounding.
//! - the GEMM kernels accumulate over the reduction length per row, so row 0 of an
//!   `m x k x n` product is the same floating-point number for every `m`, and the per-shape
//!   variant choice only looks at `(k, n)`.
//! - RoPE at `pos`, RMSNorm on one row and QK-Norm on one `(token, head)` are row-local.
//! - the loop's own nodes (`LOOP_BLEND_WGSL`, `LOOP_SCALED_ADD_WGSL`) are element-wise and read
//!   the same scalars the trainer bakes, so one row through them is that row of the batch.
//!
//! The one thing that is *not* reproduced is the tile staging in LDS, which only moves bytes.
//!
//! # What this costs
//!
//! Prefill is one token per step: the prompt is appended position by position instead of being
//! projected as a batch, so a `P`-token prompt costs `P` decode steps — `P` small submits rather
//! than one wide GEMM. For the prompts generation is used with (tens of tokens) that is a
//! rounding error next to a whole-context forward per generated token; a batched prefill would
//! only need a second set of bind groups with `m = P`, which is why the loop below is written
//! per token and not as a batched path.

use super::KvCache;
use super::model::PolarisTransformer;
use super::uniforms::{
    make_bind_group, make_uniform_buf, AddTensorsUniforms, EmbeddingForwardUniforms, GemmUniforms,
    LoopUniforms, MixUniforms, QkNormUniforms, RmsNormUniforms, SwiGLUUniforms,
};
use crate::kernels::{KernelRegistry, RMSNORM_BWD_ROWS};
use crate::vulkan::{GpuBuffer, VulkanEngine};
use wgpu::{BindGroup, CommandEncoder};

/// The uniform the three decode kernels share: written once per step, so the position and the
/// cache shape never force a rebind.
///
/// `pos` is the position of the token being appended, `capacity` the cache depth, `scale` the
/// softmax scale `1 / sqrt(head_dim)` — the same expression the batched path bakes. `window` and
/// `mscale` are the multi-scale attention switch (`ModelConfig::attention_mscale`), which the
/// decoder copies from the checkpoint's sidecar.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecodeUniforms {
    pos: u32,
    capacity: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    window: u32,
    mscale: u32,
    _pad0: u32,
}

/// The single-row activations of one block application. Every one of them is a row of the
/// matching buffer in `LayerActivations`, and every kernel that reads them is the same kernel the
/// training graph dispatches, only with `rows = 1` in its uniform.
struct LayerRows {
    /// depth-mixed input of this block, `[1, d]`
    mix: GpuBuffer,
    norm1_out: GpuBuffer,
    rsqrt1: GpuBuffer,
    /// fused `[Q | K | V]` of this token, `[1, 3d]`
    qkv: GpuBuffer,
    rsqrt_qk: GpuBuffer,
    attn_context: GpuBuffer,
    attn_lse: GpuBuffer,
    attn_proj: GpuBuffer,
    norm2_out: GpuBuffer,
    rsqrt2: GpuBuffer,
    gate_up: GpuBuffer,
    swiglu_out: GpuBuffer,
    mlp_down: GpuBuffer,
}

/// The loop state of one pass: the same buffers `LoopPass` holds in the trainer.
struct LoopRows {
    /// block input after the boundary norm and the re-injection
    z: GpuBuffer,
    /// the boundary norm's output and its per-row `1/rms`
    h_norm: GpuBuffer,
    rsqrt_bound: GpuBuffer,
    /// raw projections, which a gated residual keeps because its gate scaled them
    proj_raw: GpuBuffer,
    down_raw: GpuBuffer,
}

/// One node of the decoded graph. Baked once; nothing here is rebuilt per token.
struct LayerBindings {
    norm1: BindGroup,
    qkv: BindGroup,
    rope: BindGroup,
    qk_norm: BindGroup,
    append: BindGroup,
    attn: BindGroup,
    out: BindGroup,
    residual1: BindGroup,
    norm2: BindGroup,
    gate_up: BindGroup,
    swiglu: BindGroup,
    down: BindGroup,
    residual2: BindGroup,
    /// The gated variants: the projection lands in its own row and the residual is scaled.
    out_gated: Option<BindGroup>,
    down_gated: Option<BindGroup>,
    residual1_gated: Option<BindGroup>,
    residual2_gated: Option<BindGroup>,
    /// `mix[l] += alpha[l][j] * X_j`, one per source: the embedding first, then blocks `0..l`.
    mix: Vec<BindGroup>,
}

/// The pass boundary of a looped model: the parameter-free norm and the re-injection.
struct EntryBindings {
    boundary: BindGroup,
    blend: Option<BindGroup>,
}

struct DecodePass {
    rows: LayerRows,
    loop_rows: Option<LoopRows>,
    bg: LayerBindings,
    entry: Option<EntryBindings>,
}

struct DecodeLayer {
    passes: Vec<DecodePass>,
}

/// One-token decode graph plus its KV cache, built from an already loaded model.
///
/// `step` must be followed by a queue submit before the next `step`: the token id and the
/// position uniform are host writes that the submitted commands read.
pub struct Decoder {
    hidden_dim: usize,
    intermediate_dim: usize,
    vocab_size: usize,
    num_heads: usize,
    head_dim: usize,
    seq_len: usize,
    qk_norm: bool,
    /// The multi-scale attention switch as the two integers the decode kernels read, and the key
    /// window it implies. Constants of the graph, like `qk_norm`.
    attention_mscale: u32,
    attention_window: u32,

    tokens: GpuBuffer,
    /// the per-step uniform shared by RoPE-at-`pos`, the cache append and the decode attention
    uniform: wgpu::Buffer,
    x_embed: GpuBuffer,
    x_final_norm: GpuBuffer,
    rsqrt_final_norm: GpuBuffer,
    logits: GpuBuffer,

    embed_bg: BindGroup,
    final_norm_bg: BindGroup,
    lm_head_bg: BindGroup,

    layers: Vec<DecodeLayer>,
    kv: KvCache,
}

impl Decoder {
    /// Bake the single-token graph against the model's weight buffers. Nothing is copied: every
    /// bind group points at the `Parameter::val` buffer the checkpoint was loaded into.
    pub fn new(engine: &VulkanEngine, kernels: &KernelRegistry, model: &PolarisTransformer) -> Self {
        let d = model.config.hidden_dim;
        let inter = model.config.intermediate_dim;
        let vocab = model.config.vocab_size;
        let num_layers = model.config.num_layers;
        let heads = model.config.num_heads;
        let head_dim = model.config.head_dim;
        let seq_len = model.config.seq_len;
        let eps = model.config.eps;
        let qk_norm = model.config.qk_norm;
        let attention_mscale = model.config.attention_mscale as u32;
        let attention_window = model.config.attention_window() as u32;
        let passes = model.loop_passes();
        let spec = model.loop_spec();

        let device = &engine.device;
        let vec4 = (d / 4) as u32;
        let inter_vec4 = (inter / 4) as u32;

        // The graph's shape never changes, so the uniform's static fields are baked here and only
        // `pos` is rewritten per step.
        let uniform = make_uniform_buf(
            device,
            "u_decode",
            &DecodeUniforms {
                pos: 0,
                capacity: seq_len as u32,
                num_heads: heads as u32,
                head_dim: head_dim as u32,
                scale: 1.0 / (head_dim as f32).sqrt(),
                window: attention_window,
                mscale: attention_mscale,
                _pad0: 0,
            },
        );

        let tokens = engine.create_u32_buffer_init("decode_token", &[0u32]);
        let x_embed = engine.create_buffer("decode_x_embed", d);
        let x_final_norm = engine.create_buffer("decode_x_final_norm", d);
        let rsqrt_final_norm = engine.create_buffer("decode_rsqrt_final_norm", 1);
        let logits = engine.create_buffer("decode_logits", vocab);

        let norm_uniforms = |node: &str| {
            make_uniform_buf(
                device,
                node,
                &RmsNormUniforms {
                    rows: 1,
                    dim: d as u32,
                    eps,
                    rows_per_group: RMSNORM_BWD_ROWS as u32,
                },
            )
        };
        let gate_uniform = |node: &str, idx: usize| {
            make_uniform_buf(
                device,
                node,
                &LoopUniforms { count_vec4: vec4, idx: idx as u32, mode: 0, _pad: 0 },
            )
        };

        // The parameter-free boundary norm is the ordinary RMSNorm with a gain of ones.
        let ones_gamma = spec.enabled().then(|| engine.create_buffer_init("decode_ones_gamma", &vec![1.0f32; d]));

        let kv = KvCache::new(engine, num_layers * passes, heads, head_dim, seq_len);

        // Rows first, then the bind groups: a block's sources are the earlier blocks' last pass.
        let mut rows_of: Vec<Vec<LayerRows>> = Vec::with_capacity(num_layers);
        let mut loop_rows_of: Vec<Vec<Option<LoopRows>>> = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut rows_row = Vec::with_capacity(passes);
            let mut loop_row = Vec::with_capacity(passes);
            for p in 1..=passes {
                let tag = format!("dec_l{l}p{p}");
                rows_row.push(LayerRows {
                    mix: engine.create_buffer(&format!("{tag}_mix"), d),
                    norm1_out: engine.create_buffer(&format!("{tag}_norm1_out"), d),
                    rsqrt1: engine.create_buffer(&format!("{tag}_rsqrt1"), 1),
                    qkv: engine.create_buffer(&format!("{tag}_qkv"), 3 * d),
                    rsqrt_qk: engine.create_buffer(&format!("{tag}_rsqrt_qk"), heads * 2),
                    attn_context: engine.create_buffer(&format!("{tag}_context"), d),
                    attn_lse: engine.create_buffer(&format!("{tag}_lse"), heads),
                    attn_proj: engine.create_buffer(&format!("{tag}_proj"), d),
                    norm2_out: engine.create_buffer(&format!("{tag}_norm2_out"), d),
                    rsqrt2: engine.create_buffer(&format!("{tag}_rsqrt2"), 1),
                    gate_up: engine.create_buffer(&format!("{tag}_gate_up"), 2 * inter),
                    swiglu_out: engine.create_buffer(&format!("{tag}_swiglu"), inter),
                    mlp_down: engine.create_buffer(&format!("{tag}_down"), d),
                });
                loop_row.push((p > 1).then(|| LoopRows {
                    z: engine.create_buffer(&format!("{tag}_z"), d),
                    h_norm: engine.create_buffer(&format!("{tag}_h_norm"), d),
                    rsqrt_bound: engine.create_buffer(&format!("{tag}_rsqrt_bound"), 1),
                    proj_raw: engine.create_buffer(&format!("{tag}_proj_raw"), d),
                    down_raw: engine.create_buffer(&format!("{tag}_down_raw"), d),
                }));
            }
            rows_of.push(rows_row);
            loop_rows_of.push(loop_row);
        }

        // Then the bind groups, now that every row buffer exists. The passes are paired with
        // their rows in a third walk: a later block's depth mix reads an earlier block's rows,
        // so no row may be moved out before every mix bind group is baked.
        let mut built_of: Vec<Vec<(LayerBindings, Option<EntryBindings>)>> = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let w = &model.layers[l];
            let mut mix = Vec::with_capacity(l + 1);
            for j in 0..=l {
                let u = make_uniform_buf(
                    device,
                    "u_dec_mix",
                    &MixUniforms {
                        count_vec4: vec4,
                        idx: (l * num_layers + j) as u32,
                        _pad0: 0,
                        _pad1: 0,
                    },
                );
                let src = if j == 0 {
                    &x_embed
                } else {
                    &rows_of[j - 1][passes - 1].mlp_down
                };
                mix.push(make_bind_group(
                    device,
                    &kernels.mix_axpby_pipeline.get_bind_group_layout(0),
                    &format!("dec_l{l}_j{j}_mix_bg"),
                    &[&u, &model.alpha.val.buffer, &src.buffer, &rows_of[l][0].mix.buffer],
                ));
            }

            let mut built: Vec<(LayerBindings, Option<EntryBindings>)> = Vec::with_capacity(passes);
            for p in 1..=passes {
                let tag = format!("dec_l{l}p{p}");
                let gated = model.config.loop_attn_index(l, p).is_some() && model.config.loop_ff_index(l, p).is_some();
                // The block input of this pass.
                let in_x: &wgpu::Buffer = if p == 1 {
                    &rows_of[l][0].mix.buffer
                } else {
                    let lr = loop_rows_of[l][p - 1].as_ref().expect("a looped pass has rows");
                    if spec.input_inject {
                        &lr.z.buffer
                    } else if spec.boundary_norm {
                        &lr.h_norm.buffer
                    } else {
                        &rows_of[l][p - 2].mlp_down.buffer
                    }
                };
                let rows = &rows_of[l][p - 1];

                let norm1 = make_bind_group(
                    device,
                    &kernels.rmsnorm_forward_pipeline.get_bind_group_layout(0),
                    &format!("{tag}_norm1_bg"),
                    &[
                        &norm_uniforms("u_dec_norm1"),
                        in_x,
                        &w.attn_norm.val.buffer,
                        &rows.norm1_out.buffer,
                        &rows.rsqrt1.buffer,
                    ],
                );

                let qkv = make_bind_group(
                    device,
                    &kernels.gemm_forward_layout(d, 3 * d),
                    &format!("{tag}_qkv_bg"),
                    &[
                        &make_uniform_buf(device, "u_dec_qkv", &gemm_uniform(d, 3 * d)),
                        &rows.norm1_out.buffer,
                        &w.w_qkv.val.buffer,
                        &rows.qkv.buffer,
                    ],
                );

                let rope = make_bind_group(
                    device,
                    &kernels.rope_at_pipeline.get_bind_group_layout(0),
                    &format!("{tag}_rope_bg"),
                    &[&uniform, &rows.qkv.buffer],
                );

                let qk_norm = make_bind_group(
                    device,
                    &kernels.qk_norm_forward_pipeline.get_bind_group_layout(0),
                    &format!("{tag}_qk_norm_bg"),
                    &[
                        &make_uniform_buf(
                            device,
                            "u_dec_qk_norm",
                            &QkNormUniforms {
                                batch_seq: 1,
                                num_heads: heads as u32,
                                head_dim: head_dim as u32,
                                eps,
                            },
                        ),
                        &rows.qkv.buffer,
                        &rows.rsqrt_qk.buffer,
                    ],
                );

                // Pass `p` of block `l` owns cache slot `l * T + p - 1`.
                let slot = l * passes + (p - 1);
                let append = make_bind_group(
                    device,
                    &kernels.kv_append_pipeline.get_bind_group_layout(0),
                    &format!("{tag}_kv_append_bg"),
                    &[&uniform, &rows.qkv.buffer, &kv.k(slot).buffer, &kv.v(slot).buffer],
                );

                let attn = make_bind_group(
                    device,
                    &kernels.attn_decode_pipeline_for(head_dim).get_bind_group_layout(0),
                    &format!("{tag}_attn_bg"),
                    &[
                        &uniform,
                        &rows.qkv.buffer,
                        &kv.k(slot).buffer,
                        &kv.v(slot).buffer,
                        &rows.attn_context.buffer,
                        &rows.attn_lse.buffer,
                    ],
                );

                let out = make_bind_group(
                    device,
                    &kernels.gemm_forward_layout(d, d),
                    &format!("{tag}_out_bg"),
                    &[
                        &make_uniform_buf(device, "u_dec_out", &gemm_uniform(d, d)),
                        &rows.attn_context.buffer,
                        &w.w_o.val.buffer,
                        &rows.attn_proj.buffer,
                    ],
                );

                let residual1 = residual_bg(device, kernels, &format!("{tag}_res1"), in_x, &rows.attn_proj.buffer, vec4);

                let norm2 = make_bind_group(
                    device,
                    &kernels.rmsnorm_forward_pipeline.get_bind_group_layout(0),
                    &format!("{tag}_norm2_bg"),
                    &[
                        &norm_uniforms("u_dec_norm2"),
                        &rows.attn_proj.buffer,
                        &w.mlp_norm.val.buffer,
                        &rows.norm2_out.buffer,
                        &rows.rsqrt2.buffer,
                    ],
                );

                let gate_up = make_bind_group(
                    device,
                    &kernels.gemm_forward_layout(d, 2 * inter),
                    &format!("{tag}_gate_up_bg"),
                    &[
                        &make_uniform_buf(device, "u_dec_gate_up", &gemm_uniform(d, 2 * inter)),
                        &rows.norm2_out.buffer,
                        &w.w_gate_up.val.buffer,
                        &rows.gate_up.buffer,
                    ],
                );

                let swiglu = make_bind_group(
                    device,
                    &kernels.swiglu_forward_pipeline.get_bind_group_layout(0),
                    &format!("{tag}_swiglu_bg"),
                    &[
                        &make_uniform_buf(
                            device,
                            "u_dec_swiglu",
                            &SwiGLUUniforms { rows: 1, inter_dim_vec4: inter_vec4, _pad0: 0, _pad1: 0 },
                        ),
                        &rows.gate_up.buffer,
                        &rows.swiglu_out.buffer,
                    ],
                );

                let down = make_bind_group(
                    device,
                    &kernels.gemm_forward_layout(inter, d),
                    &format!("{tag}_down_bg"),
                    &[
                        &make_uniform_buf(device, "u_dec_down", &gemm_uniform(inter, d)),
                        &rows.swiglu_out.buffer,
                        &w.w_down.val.buffer,
                        &rows.mlp_down.buffer,
                    ],
                );

                let residual2 = residual_bg(device, kernels, &format!("{tag}_res2"), &rows.attn_proj.buffer, &rows.mlp_down.buffer, vec4);

                // The gated variants, when this pass has gates.
                let gate_buf = model.loop_gates.as_ref().map(|p| &p.val.buffer);
                let (out_gated, down_gated, residual1_gated, residual2_gated) = match (gated, &loop_rows_of[l][p - 1], gate_buf) {
                    (true, Some(lr), Some(gates)) => {
                        let attn_idx = model.config.loop_attn_index(l, p).expect("gated");
                        let ff_idx = model.config.loop_ff_index(l, p).expect("gated");
                        let out_g = make_bind_group(
                            device,
                            &kernels.gemm_forward_layout(d, d),
                            &format!("{tag}_out_gated_bg"),
                            &[
                                &make_uniform_buf(device, "u_dec_out", &gemm_uniform(d, d)),
                                &rows.attn_context.buffer,
                                &w.w_o.val.buffer,
                                &lr.proj_raw.buffer,
                            ],
                        );
                        let res1 = scaled_add_bg(
                            device,
                            kernels,
                            &format!("{tag}_res1_gated"),
                            gates,
                            &gate_uniform("u_dec_res1_gate", attn_idx),
                            in_x,
                            &lr.proj_raw.buffer,
                            &rows.attn_proj.buffer,
                        );
                        let down_g = make_bind_group(
                            device,
                            &kernels.gemm_forward_layout(inter, d),
                            &format!("{tag}_down_gated_bg"),
                            &[
                                &make_uniform_buf(device, "u_dec_down", &gemm_uniform(inter, d)),
                                &rows.swiglu_out.buffer,
                                &w.w_down.val.buffer,
                                &lr.down_raw.buffer,
                            ],
                        );
                        let res2 = scaled_add_bg(
                            device,
                            kernels,
                            &format!("{tag}_res2_gated"),
                            gates,
                            &gate_uniform("u_dec_res2_gate", ff_idx),
                            &rows.attn_proj.buffer,
                            &lr.down_raw.buffer,
                            &rows.mlp_down.buffer,
                        );
                        (Some(out_g), Some(down_g), Some(res1), Some(res2))
                    }
                    _ => (None, None, None, None),
                };

                // The pass boundary: the norm, then the blend.
                let entry = if p > 1 {
                    let lr = loop_rows_of[l][p - 1].as_ref().expect("a looped pass has rows");
                    let prev = &rows_of[l][p - 2].mlp_down;
                    let ones = ones_gamma.as_ref().expect("a looped model has the ones gain");
                    let boundary = make_bind_group(
                        device,
                        &kernels.rmsnorm_forward_pipeline.get_bind_group_layout(0),
                        &format!("{tag}_boundary_bg"),
                        &[
                            &norm_uniforms("u_dec_boundary"),
                            &prev.buffer,
                            &ones.buffer,
                            &lr.h_norm.buffer,
                            &lr.rsqrt_bound.buffer,
                        ],
                    );
                    let blend = match (model.config.loop_inject_index(), gate_buf) {
                        (Some(idx), Some(gates)) => Some(make_bind_group(
                            device,
                            &kernels.loop_blend_pipeline.get_bind_group_layout(0),
                            &format!("{tag}_blend_bg"),
                            &[
                                &gate_uniform("u_dec_blend", idx),
                                gates,
                                &x_embed.buffer,
                                &lr.h_norm.buffer,
                                &lr.z.buffer,
                            ],
                        )),
                        _ => None,
                    };
                    Some(EntryBindings { boundary, blend })
                } else {
                    None
                };

                // The depth mix is a layer-level node, not a pass-level one: it belongs to the
                // first pass's bindings and every later pass carries an empty list.
                let bg = LayerBindings {
                    mix: if p == 1 { std::mem::take(&mut mix) } else { Vec::new() },
                    norm1,
                    qkv,
                    rope,
                    qk_norm,
                    append,
                    attn,
                    out,
                    residual1,
                    norm2,
                    gate_up,
                    swiglu,
                    down,
                    residual2,
                    out_gated,
                    down_gated,
                    residual1_gated,
                    residual2_gated,
                };
                built.push((bg, entry));
            }

            built_of.push(built);
        }

        let mut layers: Vec<DecodeLayer> = Vec::with_capacity(num_layers);
        for (l, built) in built_of.into_iter().enumerate() {
            let mut passes_vec = Vec::with_capacity(passes);
            let rows_row = std::mem::take(&mut rows_of[l]);
            let loop_row = std::mem::take(&mut loop_rows_of[l]);
            for ((bg, entry), (rows, loop_rows)) in built.into_iter().zip(rows_row.into_iter().zip(loop_row)) {
                passes_vec.push(DecodePass { rows, loop_rows, bg, entry });
            }
            layers.push(DecodeLayer { passes: passes_vec });
        }

        let embed_bg = make_bind_group(
            device,
            &kernels.embedding_forward_pipeline.get_bind_group_layout(0),
            "dec_embed_bg",
            &[
                &make_uniform_buf(
                    device,
                    "u_dec_embed",
                    &EmbeddingForwardUniforms {
                        num_tokens: 1,
                        dim_vec4: vec4,
                        vocab_size: vocab as u32,
                        _pad: 0,
                    },
                ),
                &tokens.buffer,
                &model.embed.val.buffer,
                &x_embed.buffer,
            ],
        );

        // The final norm and the LM head read the last block's last pass, so they come last.
        let last = &layers[num_layers - 1].passes[passes - 1].rows;
        let final_norm_bg = make_bind_group(
            device,
            &kernels.rmsnorm_forward_pipeline.get_bind_group_layout(0),
            "dec_final_norm_bg",
            &[
                &norm_uniforms("u_dec_final_norm"),
                &last.mlp_down.buffer,
                &model.final_norm.val.buffer,
                &x_final_norm.buffer,
                &rsqrt_final_norm.buffer,
            ],
        );

        let lm_head_bg = make_bind_group(
            device,
            &kernels.gemm_forward_layout(d, vocab),
            "dec_lm_head_bg",
            &[
                &make_uniform_buf(device, "u_dec_lm_head", &gemm_uniform(d, vocab)),
                &x_final_norm.buffer,
                &model.lm_head.val.buffer,
                &logits.buffer,
            ],
        );

        Self {
            hidden_dim: d,
            intermediate_dim: inter,
            vocab_size: vocab,
            num_heads: heads,
            head_dim,
            seq_len,
            qk_norm,
            attention_mscale,
            attention_window,
            tokens,
            uniform,
            x_embed,
            x_final_norm,
            rsqrt_final_norm,
            logits,
            embed_bg,
            final_norm_bg,
            lm_head_bg,
            layers,
            kv,
        }
    }

    /// The `[1, vocab]` logits row the last `step` wrote. Read it back after submitting.
    pub fn logits(&self) -> &GpuBuffer {
        &self.logits
    }

    /// Block applications per token of the graph this decoder was built from.
    pub fn passes(&self) -> usize {
        self.layers.first().map_or(1, |l| l.passes.len())
    }

    /// Append `token` at `pos` and run one decode step into `encoder`.
    ///
    /// One token per call, one submit per call: `pos` and the token id are host writes that land
    /// in the queue ahead of the submit, so two steps recorded into one encoder would both run
    /// with the last position. `pos` must equal `kv.len()`.
    pub fn step(
        &mut self,
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
        token: u32,
        pos: usize,
    ) {
        assert!(
            pos < self.seq_len,
            "decode position {pos} has reached the context length {}; slide the window and reset the cache",
            self.seq_len
        );
        assert_eq!(
            pos,
            self.kv.len(),
            "decode positions must be appended in order: cache holds {} positions, got {pos}",
            self.kv.len()
        );

        let d = self.hidden_dim as u32;
        let inter = self.intermediate_dim as u32;
        let vocab = self.vocab_size as u32;
        let heads = self.num_heads as u32;
        let vec4 = (self.hidden_dim / 4) as usize;

        engine.write_u32_buffer(&self.tokens, &[token]);
        let shape = DecodeUniforms {
            pos: pos as u32,
            capacity: self.seq_len as u32,
            num_heads: heads,
            head_dim: self.head_dim as u32,
            scale: 1.0 / (self.head_dim as f32).sqrt(),
            window: self.attention_window,
            mscale: self.attention_mscale,
            _pad0: 0,
        };
        engine.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&shape));

        kernels.dispatch_prebaked_1d(
            encoder,
            "Decode Embedding Forward",
            &kernels.embedding_forward_pipeline,
            &self.embed_bg,
            vec4,
        );

        for layer in &self.layers {
            for (p, pass) in layer.passes.iter().enumerate() {
                if p == 0 {
                    // A block's input is accumulated with `+=` from every source, exactly as in
                    // `dispatch_mix_forward`, so it starts at zero.
                    encoder.clear_buffer(&pass.rows.mix.buffer, 0, None);
                    for bg in &pass.bg.mix {
                        kernels.dispatch_prebaked_1d(
                            encoder,
                            "Decode Depth Mix Forward",
                            &kernels.mix_axpby_pipeline,
                            bg,
                            vec4,
                        );
                    }
                } else if let Some(entry) = &pass.entry {
                    kernels.dispatch_prebaked(
                        encoder,
                        "Decode Loop Boundary RMSNorm",
                        &kernels.rmsnorm_forward_pipeline,
                        &entry.boundary,
                        (1, 1, 1),
                    );
                    if let Some(bg) = &entry.blend {
                        kernels.dispatch_prebaked_1d(
                            encoder,
                            "Decode Loop Input Re-injection",
                            &kernels.loop_blend_pipeline,
                            bg,
                            vec4,
                        );
                    }
                }

                let bg = &pass.bg;
                kernels.dispatch_prebaked(encoder, "Decode RMSNorm 1 Forward", &kernels.rmsnorm_forward_pipeline, &bg.norm1, (1, 1, 1));
                kernels.dispatch_gemm_forward(encoder, "Decode QKV Projection", &bg.qkv, 1, d, 3 * d);
                kernels.dispatch_prebaked_1d(
                    encoder,
                    "Decode RoPE Forward",
                    &kernels.rope_at_pipeline,
                    &bg.rope,
                    ((self.head_dim / 2) * self.num_heads) as usize,
                );
                if self.qk_norm {
                    // The specialised pair the trainer dispatches: at head_dim = 32 one
                    // workgroup normalises two heads, so generation runs the same instruction
                    // stream as training. The bind group was baked against the widest variant's
                    // layout object, which every width shares.
                    kernels.dispatch_prebaked(
                        encoder,
                        "Decode QK-Norm Forward",
                        kernels.qk_norm_forward_pipeline_for(self.head_dim),
                        &bg.qk_norm,
                        KernelRegistry::qk_norm_grid(1, heads, self.head_dim),
                    );
                }
                kernels.dispatch_prebaked_1d(encoder, "Decode KV Append", &kernels.kv_append_pipeline, &bg.append, vec4);
                kernels.dispatch_prebaked(
                    encoder,
                    "Decode Causal Attention Forward",
                    kernels.attn_decode_pipeline_for(self.head_dim),
                    &bg.attn,
                    (heads.div_ceil(64), 1, 1),
                );

                match &bg.out_gated {
                    Some(g) => kernels.dispatch_gemm_forward(encoder, "Decode Attn Out Forward (gated)", g, 1, d, d),
                    None => kernels.dispatch_gemm_forward(encoder, "Decode Attn Out Forward", &bg.out, 1, d, d),
                }
                match &bg.residual1_gated {
                    Some(g) => kernels.dispatch_prebaked_1d(encoder, "Decode Residual 1 Forward (gated)", &kernels.loop_scaled_add_pipeline, g, vec4),
                    None => kernels.dispatch_prebaked_1d(encoder, "Decode Residual 1 Forward", &kernels.add_tensors_pipeline, &bg.residual1, vec4),
                }

                kernels.dispatch_prebaked(encoder, "Decode RMSNorm 2 Forward", &kernels.rmsnorm_forward_pipeline, &bg.norm2, (1, 1, 1));
                kernels.dispatch_gemm_forward(encoder, "Decode Gate-Up Forward", &bg.gate_up, 1, d, 2 * inter);
                kernels.dispatch_prebaked_1d(
                    encoder,
                    "Decode SwiGLU Forward",
                    &kernels.swiglu_forward_pipeline,
                    &bg.swiglu,
                    (self.intermediate_dim / 4) as usize,
                );
                match &bg.down_gated {
                    Some(g) => kernels.dispatch_gemm_forward(encoder, "Decode Down Forward (gated)", g, 1, inter, d),
                    None => kernels.dispatch_gemm_forward(encoder, "Decode Down Forward", &bg.down, 1, inter, d),
                }
                match &bg.residual2_gated {
                    Some(g) => kernels.dispatch_prebaked_1d(encoder, "Decode Residual 2 Forward (gated)", &kernels.loop_scaled_add_pipeline, g, vec4),
                    None => kernels.dispatch_prebaked_1d(encoder, "Decode Residual 2 Forward", &kernels.add_tensors_pipeline, &bg.residual2, vec4),
                }
            }
        }

        kernels.dispatch_prebaked(
            encoder,
            "Decode Final RMSNorm Forward",
            &kernels.rmsnorm_forward_pipeline,
            &self.final_norm_bg,
            (1, 1, 1),
        );

        kernels.dispatch_gemm_forward(encoder, "Decode LM Head Forward", &self.lm_head_bg, 1, d, vocab);

        self.kv.advance(pos);
    }

    /// Forget every cached position and start again at 0.
    pub fn reset(&mut self) {
        self.kv.clear();
    }
}

/// `C[1 x n] = A[1 x k] * B[k x n]`, the uniform every decode GEMM shares with the batched path.
fn gemm_uniform(k: usize, n: usize) -> GemmUniforms {
    GemmUniforms {
        m: 1,
        k: k as u32,
        n: n as u32,
        _pad: 0,
    }
}

/// `dst += src` on one row of the residual stream.
fn residual_bg(
    device: &wgpu::Device,
    kernels: &KernelRegistry,
    node: &str,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    count_vec4: u32,
) -> BindGroup {
    let u = make_uniform_buf(
        device,
        &format!("u_{node}"),
        &AddTensorsUniforms {
            count_vec4,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        },
    );
    make_bind_group(
        device,
        &kernels.add_tensors_pipeline.get_bind_group_layout(0),
        &format!("{node}_bg"),
        &[&u, src, dst],
    )
}

/// `dst = a + alpha * b` on one row: the gated residual of a looped pass.
fn scaled_add_bg(
    device: &wgpu::Device,
    kernels: &KernelRegistry,
    node: &str,
    gates: &wgpu::Buffer,
    uniform: &wgpu::Buffer,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    dst: &wgpu::Buffer,
) -> BindGroup {
    make_bind_group(
        device,
        &kernels.loop_scaled_add_pipeline.get_bind_group_layout(0),
        &format!("{node}_bg"),
        &[uniform, gates, a, b, dst],
    )
}
