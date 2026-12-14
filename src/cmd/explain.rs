//! `explain`: one training step described for a human, without touching the GPU.
//!
//! # The dispatch order is not invented here
//!
//! `STAGES` below mirrors the graph in `src/nn/forward.rs` (`forward_pass`,
//! `forward_backward_accum`) and the optimizer in `src/nn/optim.rs` (`step_optimizer`) in the
//! order those functions record their passes, and it uses the very labels they hand to
//! `KernelRegistry::dispatch_*`, because `--profile-step` prints exactly those labels. Those
//! two functions are the source of truth: nothing reads `forward.rs` at runtime, so when the
//! graph changes, the matching entry of `STAGES` has to change in the same commit or this
//! command becomes documentation that lies.
//!
//! The command is deliberately GPU-free: the shape and buffer names below are the ones
//! `nn/builder.rs` allocates, but nothing here is verified against a live model. `train
//! --print-config` is the command that reports the shapes a run will use.

use crate::cli::{ExplainArgs, ExplainStage};
use anyhow::{bail, Result};
use colored::*;
use std::path::Path;

/// Which part of the step a stage belongs to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Forward,
    Backward,
    Optimizer,
}

impl Part {
    fn title(self) -> &'static str {
        match self {
            Part::Forward => "forward",
            Part::Backward => "backward",
            Part::Optimizer => "optimizer",
        }
    }

    fn matches(self, asked: ExplainStage) -> bool {
        match asked {
            ExplainStage::All => true,
            ExplainStage::Forward => self == Part::Forward,
            ExplainStage::Backward => self == Part::Backward,
            ExplainStage::Optimizer => self == Part::Optimizer,
        }
    }
}

/// One GPU pass of a training step.
struct Stage {
    part: Part,
    /// Label the pass is recorded under, i.e. the name `--profile-step` prints
    label: &'static str,
    /// Kernel family, the value `--kernel` filters on
    family: &'static str,
    /// How often it runs in one optimizer step
    scope: &'static str,
    /// Shader that implements it
    shader: &'static str,
    reads: &'static str,
    writes: &'static str,
    /// One sentence of what the arithmetic does
    math: &'static str,
    /// Condition under which the pass runs at all, empty when it always runs
    note: &'static str,
}

const fn stage(
    part: Part,
    label: &'static str,
    family: &'static str,
    scope: &'static str,
    shader: &'static str,
    reads: &'static str,
    writes: &'static str,
    math: &'static str,
) -> Stage {
    Stage { part, label, family, scope, shader, reads, writes, math, note: "" }
}

const fn conditional(mut stage: Stage, note: &'static str) -> Stage {
    stage.note = note;
    stage
}

/// `rows` is `batch * seq_len` everywhere below; `d` is the hidden width, `inter` the SwiGLU
/// width, `vocab` the tokenizer's vocabulary, `L` the layer count, `H` the head count.
const STAGES: &[Stage] = &[
    // ── forward ────────────────────────────────────────────────────────────────────────────
    stage(
        Part::Forward, "Embedding Forward", "embed", "once",
        "kernels/embed.rs · EMBEDDING_FORWARD_WGSL",
        "input_buf[rows] (u32 token ids), embed[vocab × d]",
        "x_embed[rows × d]",
        "Copies the embedding row of every token id into its position in the batch: a gather, no arithmetic.",
    ),
    conditional(
        stage(
            Part::Forward, "Depth Mix Forward", "mix", "per layer L, one pass per source",
            "kernels/mix.rs · MIX_AXPBY_WGSL",
            "one earlier stream X_j (the embedding, then each block output), alpha[l][j]",
            "mix[l] += alpha[l][j] · X_j (accumulated over every j <= l)",
            "Builds the input of block l as a learnable weighted sum of every residual stream produced so far, instead of the plain previous one.",
        ),
        "identity scalars at init, so without --depth-mix this is the ordinary residual chain; with --depth-mix this pass and RMSNorm 1 Forward run fused by default (POLARIS_MIX_NORM=0 restores the pair)",
    ),
    conditional(
        stage(
            Part::Forward, "Depth Mix + Norm1 Forward", "mix", "per layer L, once",
            "kernels/mix.rs · mix_norm_wgsl (one generated module per source count)",
            "the l+1 earlier streams X_j (the embedding, then each block output), alpha[l][j]",
            "norm1_out, rsqrt_norm1, mix[l] (written for the record; the backward dot reads d_mix and the sources)",
            "Accumulates the depth-mixed block input in registers, writes it once and forms the row's sum of squares on the way out: the fused replacement of Depth Mix Forward + RMSNorm 1 Forward, bit-identical to the pair.",
        ),
        "default with --depth-mix; POLARIS_MIX_NORM=0 restores the two separate passes",
    ),
    stage(
        Part::Forward, "RMSNorm 1 Forward", "norm", "per layer L",
        "kernels/norm.rs · RMSNORM_FORWARD_WGSL",
        "mix[l][rows × d], attn_norm.gamma[d]",
        "norm1_out[rows × d], rsqrt_norm1[rows]",
        "Scales each row to unit root-mean-square and multiplies by a learnable per-column gain, storing the inverse RMS the backward pass reuses.",
    ),
    stage(
        Part::Forward, "QKV Projection Forward", "gemm", "per layer L",
        "kernels/gemm.rs · GEMM_FORWARD_WGSL or GEMM_FORWARD_V3_WGSL (selected per shape)",
        "norm1_out[rows × d], w_qkv[d × 3d]",
        "qkv[rows × 3d]",
        "One matmul produces the query, key and value of every token at once: three projections fused into a single weight matrix and a single pass.",
    ),
    stage(
        Part::Forward, "RoPE Forward", "rope", "per layer L",
        "kernels/rope.rs · ROPE_WGSL (sign = +1)",
        "qkv[rows × 3d], position = row mod seq_len",
        "qkv in place (Q and K slices only)",
        "Rotates each adjacent pair of a query/key vector by an angle proportional to the token's position, which is how the model sees order without a positional embedding table.",
    ),
    conditional(
        stage(
            Part::Forward, "QK-Norm Forward", "norm", "per layer L, per token and head",
            "kernels/norm.rs · QK_NORM_FORWARD_WGSL",
            "qkv[rows × 3d] (Q and K slices)",
            "qkv in place, rsqrt_qk[rows × H × 2]",
            "Normalises every query and key head vector to unit RMS with no learnable gain, which keeps the attention logits from growing with head width.",
        ),
        "only with qk_norm on; --no-qk-norm turns it off",
    ),
    stage(
        Part::Forward, "Causal Attention Forward", "attention", "per layer L",
        "kernels/attention.rs · CAUSAL_ATTN_FORWARD_WGSL",
        "qkv[rows × 3d], causal mask from seq_len",
        "attn_context[rows × d], attn_lse[rows × H]",
        "For every query it takes the softmax of its scaled dot products with all keys at or before it and uses those weights to average the values, streaming keys in tiles so no [seq × seq] matrix is ever stored.",
    ),
    stage(
        Part::Forward, "Attn Out Forward", "gemm", "per layer L",
        "kernels/gemm.rs · GEMM_FORWARD_WGSL or GEMM_FORWARD_V3_WGSL",
        "attn_context[rows × d], w_o[d × d]",
        "attn_proj[rows × d]",
        "Mixes the per-head outputs back into the residual width so the next stage sees one vector per token.",
    ),
    stage(
        Part::Forward, "Residual 1 Forward", "mix", "per layer L",
        "kernels/mix.rs · ADD_TENSORS_WGSL",
        "mix[l], attn_proj",
        "attn_proj += mix[l]",
        "Adds the block input back onto the attention output, the skip connection the gradient later travels through.",
    ),
    stage(
        Part::Forward, "RMSNorm 2 Forward", "norm", "per layer L",
        "kernels/norm.rs · RMSNORM_FORWARD_WGSL",
        "attn_proj[rows × d], mlp_norm.gamma[d]",
        "norm2_out[rows × d], rsqrt_norm2[rows]",
        "The same per-row RMS normalisation and gain, this time in front of the feed-forward block.",
    ),
    stage(
        Part::Forward, "Gate-Up Forward", "gemm", "per layer L",
        "kernels/gemm.rs · GEMM_FORWARD_WGSL or GEMM_FORWARD_V3_WGSL",
        "norm2_out[rows × d], w_gate_up[d × 2·inter]",
        "gate_up[rows × 2·inter]",
        "Produces the two halves of the SwiGLU feed-forward in one matmul: the gate half and the up half share one weight matrix.",
    ),
    stage(
        Part::Forward, "SwiGLU Forward", "swiglu", "per layer L",
        "kernels/swiglu.rs · SWIGLU_FORWARD_WGSL",
        "gate_up[rows × 2·inter] (gate half, then up half)",
        "swiglu_out[rows × inter]",
        "Multiplies the gated half after a logistic sigmoid (SiLU) by the linear half: out = silu(gate) · up.",
    ),
    stage(
        Part::Forward, "Down Forward", "gemm", "per layer L",
        "kernels/gemm.rs · GEMM_FORWARD_WGSL or GEMM_FORWARD_V3_WGSL",
        "swiglu_out[rows × inter], w_down[inter × d]",
        "mlp_down[rows × d]",
        "Projects the wide feed-forward result back to the model width so it can join the residual stream.",
    ),
    stage(
        Part::Forward, "Residual 2 Forward", "mix", "per layer L",
        "kernels/mix.rs · ADD_TENSORS_WGSL",
        "attn_proj, mlp_down",
        "mlp_down += attn_proj",
        "Adds the attention branch back on: the output of the block is written into mlp_down, which is the stream the next block mixes in.",
    ),
    stage(
        Part::Forward, "Final RMSNorm Forward", "norm", "once",
        "kernels/norm.rs · RMSNORM_FORWARD_WGSL",
        "stream of the last block, final_norm.gamma[d]",
        "x_final_norm[rows × d], rsqrt_final_norm[rows]",
        "One last per-row RMS normalisation before the vocabulary projection.",
    ),
    stage(
        Part::Forward, "LM Head Forward", "gemm", "once",
        "kernels/gemm.rs · GEMM_FORWARD_WGSL or GEMM_FORWARD_V3_WGSL",
        "x_final_norm[rows × d], lm_head[d × vocab]",
        "logits[rows × vocab]",
        "Scores every vocabulary entry for every token: the widest and most memory-bound matmul of the step.",
    ),
    stage(
        Part::Forward, "CrossEntropy Forward/Backward", "loss", "once",
        "kernels/loss.rs · CROSS_ENTROPY_WGSL",
        "logits[rows × vocab], target_buf[rows]",
        "loss_scalar += mean loss, d_logits[rows × vocab]",
        "Turns the logits into a softmax, adds minus the log-probability of the target into one scalar and writes (softmax - onehot)/rows, the seed of the whole backward pass.",
    ),
    // ── backward ───────────────────────────────────────────────────────────────────────────
    stage(
        Part::Backward, "LM Head Backward dB", "gemm", "once",
        "kernels/gemm.rs · GEMM_BACKWARD_B_WGSL or its v3 variant",
        "x_final_norm[rows × d], d_logits[rows × vocab]",
        "lm_head.grad[d × vocab]",
        "The weight gradient: every token's input row times its own logit gradient, summed over the batch.",
    ),
    stage(
        Part::Backward, "LM Head Backward dA", "gemm", "once",
        "kernels/gemm.rs · GEMM_BACKWARD_A_WGSL or its v3 variant",
        "d_logits[rows × vocab], lm_head[d × vocab]",
        "d_x_head[rows × d]",
        "The input gradient: each token's gradient vector is pulled back through the weights it was scored by.",
    ),
    stage(
        Part::Backward, "Final RMSNorm Backward", "norm", "once",
        "kernels/norm.rs · RMSNORM_BACKWARD_WGSL",
        "d_x_head, x_final_norm, final_norm.gamma, rsqrt_final_norm",
        "d(stream), final_norm.grad partials",
        "Inverts the normalisation: d in = inv_rms · (dy·gamma - x · inv_rms² · mean(dy·gamma·x)), so the row's own scale is divided out again.",
    ),
    stage(
        Part::Backward, "RMSNorm dGamma Sum", "norm", "once for the final norm, once per layer L twice",
        "kernels/norm.rs · COLUMN_SUM_WGSL",
        "dgamma_partial[groups × d]",
        "final_norm.grad[d] (or the layer's norm gain)",
        "Adds the per-workgroup partials of the gain gradient down each column into one vector, deterministically instead of with one atomic per row.",
    ),
    stage(
        Part::Backward, "Down Backward dB", "gemm", "per layer L, reverse order",
        "kernels/gemm.rs · GEMM_BACKWARD_B_WGSL or its v3 variant",
        "swiglu_out[rows × inter], d_mlp_down[rows × d]",
        "w_down.grad[inter × d]",
        "Weight gradient of the down projection: the feed-forward activation times the gradient arriving from the residual above it.",
    ),
    stage(
        Part::Backward, "Down Backward dA", "gemm", "per layer L, reverse order",
        "kernels/gemm.rs · GEMM_BACKWARD_A_WGSL or its v3 variant",
        "d_mlp_down[rows × d], w_down[inter × d]",
        "d_swiglu[rows × inter]",
        "Propagates the gradient out of the feed-forward output back into the SwiGLU result.",
    ),
    stage(
        Part::Backward, "SwiGLU Backward", "swiglu", "per layer L, reverse order",
        "kernels/swiglu.rs · SWIGLU_BACKWARD_WGSL",
        "gate_up[rows × 2·inter], d_swiglu",
        "d_gate_up[rows × 2·inter]",
        "Splits the incoming gradient into both halves: d(gate) · silu'(gate) · up for the gate half, d(gate_out) · silu(gate) for the up half.",
    ),
    stage(
        Part::Backward, "Gate-Up Backward dB", "gemm", "per layer L, reverse order",
        "kernels/gemm.rs · GEMM_BACKWARD_B_WGSL or its v3 variant",
        "norm2_out[rows × d], d_gate_up[rows × 2·inter]",
        "w_gate_up.grad[d × 2·inter]",
        "Weight gradient of the fused gate/up matrix, filled for both halves in one pass.",
    ),
    stage(
        Part::Backward, "Gate-Up Backward dA", "gemm", "per layer L, reverse order",
        "kernels/gemm.rs · GEMM_BACKWARD_A_WGSL or its v3 variant",
        "d_gate_up[rows × 2·inter], w_gate_up[d × 2·inter]",
        "d_norm2_out[rows × d]",
        "Pulls the gradient back to the normalised feed-forward input, the last stage before the MLP norm.",
    ),
    stage(
        Part::Backward, "RMSNorm 2 Backward", "norm", "per layer L, reverse order",
        "kernels/norm.rs · RMSNORM_BACKWARD_WGSL",
        "d_norm2_out, norm2_out, mlp_norm.gamma, rsqrt_norm2",
        "d(attn_proj), mlp_norm.grad partials",
        "Undoes the second normalisation and hands the gradient to the attention branch, which is also the residual path.",
    ),
    stage(
        Part::Backward, "Residual 2 Backward", "mix", "per layer L, reverse order",
        "kernels/mix.rs · ADD_TENSORS_WGSL",
        "d_mlp_down",
        "d_attn_proj += d_mlp_down",
        "A residual add's derivative is identity on both branches, so both of them receive the same gradient.",
    ),
    stage(
        Part::Backward, "Attn Out Backward dB", "gemm", "per layer L, reverse order",
        "kernels/gemm.rs · GEMM_BACKWARD_B_WGSL or its v3 variant",
        "attn_context[rows × d], d_attn_proj",
        "w_o.grad[d × d]",
        "Weight gradient of the output projection, which is only d × d: the smallest grid in the layer.",
    ),
    stage(
        Part::Backward, "Attn Out Backward dA", "gemm", "per layer L, reverse order",
        "kernels/gemm.rs · GEMM_BACKWARD_A_WGSL or its v3 variant",
        "d_attn_proj, w_o[d × d]",
        "d_attn_context[rows × d]",
        "Pushes the gradient back into the attention context, where the per-head softmax weights take over.",
    ),
    stage(
        Part::Backward, "Attention Backward dQ", "attention", "per layer L, reverse order",
        "kernels/attention.rs · CAUSAL_ATTN_BACKWARD_DQ_WGSL",
        "qkv, d_attn_context, attn_lse",
        "d_qkv (query slice), accumulated per query row",
        "For each query row it rebuilds the softmax weights from the saved log-sum-exp and sums (dP · K) over the keys it is allowed to see.",
    ),
    stage(
        Part::Backward, "Attention Backward dK", "attention", "per layer L, reverse order",
        "kernels/attention.rs · CAUSAL_ATTN_BACKWARD_DK_WGSL",
        "qkv, d_attn_context, attn_lse",
        "d_qkv (key slice), accumulated per key row",
        "The mirrored pass per key row: it collects (dP · Q) from every query that can see that key, which is why this pair dominates the step.",
    ),
    stage(
        Part::Backward, "Attention Backward dV", "attention", "per layer L, reverse order",
        "kernels/attention.rs · CAUSAL_ATTN_BACKWARD_DV_WGSL",
        "qkv, d_attn_context, attn_lse",
        "d_qkv (value slice)",
        "The weight gradient of the average: dV = sum over queries of P · d(context), no softmax derivative involved.",
    ),
    conditional(
        stage(
            Part::Backward, "QK-Norm Backward", "norm", "per layer L, reverse order",
            "kernels/norm.rs · QK_NORM_BACKWARD_WGSL",
            "qkv (normalised Q/K), d_qkv, rsqrt_qk",
            "d_qkv in place",
            "Undoes the head-vector normalisation with dx = r · (dy - y · mean(dy · y)), using the normalised values still stored in QKV.",
        ),
        "only with qk_norm on",
    ),
    stage(
        Part::Backward, "RoPE Backward", "rope", "per layer L, reverse order",
        "kernels/rope.rs · ROPE_WGSL (sign = -1)",
        "d_qkv",
        "d_qkv in place",
        "A rotation's derivative is the inverse rotation, so the same shader runs with the opposite angle.",
    ),
    stage(
        Part::Backward, "QKV Backward dB", "gemm", "per layer L, reverse order",
        "kernels/gemm.rs · GEMM_BACKWARD_B_WGSL or its v3 variant",
        "norm1_out[rows × d], d_qkv[rows × 3d]",
        "w_qkv.grad[d × 3d]",
        "Weight gradient of the fused projection, covering Q, K and V columns in one grid.",
    ),
    stage(
        Part::Backward, "QKV Backward dA", "gemm", "per layer L, reverse order",
        "kernels/gemm.rs · GEMM_BACKWARD_A_WGSL or its v3 variant",
        "d_qkv[rows × 3d], w_qkv[d × 3d]",
        "d_norm1_out[rows × d]",
        "Reduces the three projected gradients onto the single normalised input row they all came from.",
    ),
    stage(
        Part::Backward, "RMSNorm 1 Backward", "norm", "per layer L, reverse order",
        "kernels/norm.rs · RMSNORM_BACKWARD_WGSL",
        "d_norm1_out, norm1_out, attn_norm.gamma, rsqrt_norm1",
        "d_mix[l], attn_norm.grad partials",
        "Undoes the attention-side normalisation and leaves the gradient at the block input.",
    ),
    stage(
        Part::Backward, "Residual 1 Backward", "mix", "per layer L, reverse order",
        "kernels/mix.rs · ADD_TENSORS_WGSL",
        "d_attn_proj, d_mix[l]",
        "d_mix[l] += d_attn_proj",
        "The second residual add behaves the same way: the gradient passes into both branches unchanged.",
    ),
    stage(
        Part::Backward, "Depth Mix Backward", "mix", "per layer L, one pass per source",
        "kernels/mix.rs · MIX_DOT_WGSL",
        "d_mix[l], X_j, alpha[l][j]",
        "dX_j += alpha[l][j] · d_mix[l], alpha.grad[l][j] += dot(d_mix[l], X_j)",
        "Sends the block's gradient to every stream it was mixed from and, in the same pass, accumulates the gradient of that mixing weight.",
    ),
    stage(
        Part::Backward, "Embedding Backward", "embed", "once",
        "kernels/embed.rs · EMBEDDING_BACKWARD_WGSL",
        "d_x[rows × d], input_buf[rows]",
        "embed.grad[vocab × d] (atomic add)",
        "Scatters every token's gradient back into the row it was gathered from; two occurrences of one token in a batch are added together by the atomic.",
    ),
    // ── optimizer ──────────────────────────────────────────────────────────────────────────
    stage(
        Part::Optimizer, "Global Grad Norm Pass", "loss", "once",
        "kernels/loss.rs · GRAD_SQNORM_WGSL",
        "every parameter gradient",
        "grad_sq_sum[1]",
        "Adds the square of every gradient component into one scalar, which is the pre-clip global gradient norm squared that the telemetry row reports.",
    ),
    stage(
        Part::Optimizer, "Fused AdamW Pass", "optim", "once",
        "kernels/optim.rs · ADAMW_WGSL",
        "grad, m, v, grad_sq_sum, step, lr, weight decay",
        "param, m, v in place",
        "Scales every gradient by min(1, clip / norm), updates the two moment estimates with bias correction, applies decoupled weight decay and takes one step.",
    ),
    conditional(
        stage(
            Part::Optimizer, "Muon Momentum", "optim", "per hidden matrix",
            "kernels/optim.rs · MUON_MOMENTUM_WGSL",
            "grad, previous momentum",
            "momentum, the update buffer",
            "Nesterov momentum of the matrix gradient: mom = beta · mom + g, then x = g + beta · mom.",
        ),
        "only with --muon-lr > 0",
    ),
    conditional(
        stage(
            Part::Optimizer, "Muon Norm", "optim", "per hidden matrix",
            "kernels/loss.rs · GRAD_SQNORM_WGSL",
            "the update buffer",
            "that matrix's sq_sum[1]",
            "The same squared-norm reduction as the global pass, run per matrix so the next pass has its Frobenius norm.",
        ),
        "only with --muon-lr > 0",
    ),
    conditional(
        stage(
            Part::Optimizer, "Muon Normalize", "optim", "per hidden matrix",
            "kernels/optim.rs · SCALE_BY_INV_NORM_WGSL",
            "the update buffer, sq_sum",
            "the update buffer in place",
            "Divides the update by its Frobenius norm, which is what makes the orthogonalisation below scale-free.",
        ),
        "only with --muon-lr > 0",
    ),
    conditional(
        stage(
            Part::Optimizer, "NS Gram / NS Gram² / NS Poly / NS Apply / NS Mix", "optim",
            "per hidden matrix, 5 passes × 2 Newton-Schulz steps",
            "kernels/gemm.rs (GEMM_FORWARD, GEMM_BACKWARD_A/B) · kernels/optim.rs · AXPBY_WGSL",
            "the normalised update, a k × k scratch tile",
            "the orthogonalised update",
            "Two quintic Newton-Schulz steps drive X·Xᵀ towards the identity: X ← aX + b(XXᵀ)X + c(XXᵀ)²X, each polynomial term being one matmul plus one axpby.",
        ),
        "only with --muon-lr > 0; the math is in nn/muon.rs",
    ),
    conditional(
        stage(
            Part::Optimizer, "Muon Update", "optim", "per hidden matrix",
            "kernels/optim.rs · MUON_UPDATE_WGSL",
            "the orthogonalised update, param, lr, weight decay",
            "param in place",
            "param = param · (1 - lr·wd) - lr · update · sqrt(out/in), the last factor keeping the update RMS from shrinking on wide matrices.",
        ),
        "only with --muon-lr > 0",
    ),
];

pub fn run_explain(args: &ExplainArgs) -> Result<()> {
    let stage_filter = args.stage.unwrap_or(ExplainStage::All);
    let family = match args.kernel.as_deref() {
        Some(name) => Some(normalize_family(name)?),
        None => None,
    };

    println!();
    println!("{}", "  PolarisThink — one training step, in dispatch order".white().bold());
    println!(
        "  {:<15}: forward | backward | optimizer (--stage), one family at a time (--kernel)",
        "parts".bright_black()
    );
    println!(
        "  {:<15}: src/nn/forward.rs and src/nn/optim.rs",
        "source of truth".bright_black()
    );
    println!(
        "  {:<15}: src/cmd/explain.rs, STAGES — update it when those two files change",
        "what to edit".bright_black()
    );
    println!(
        "  {:<15}: rows = batch·seq, d = hidden, inter = SwiGLU width, H = heads, L = layers",
        "symbols".bright_black()
    );
    println!();

    let mut printed = 0usize;
    for stage in STAGES {
        if !stage.part.matches(stage_filter) {
            continue;
        }
        if family.map_or(false, |wanted| wanted != stage.family) {
            continue;
        }
        printed += 1;
        print_stage(printed, stage);
    }

    if printed == 0 {
        println!(
            "  no stage matches --stage {} {}",
            stage_title_for(stage_filter),
            family.map(|f| format!("--kernel {f}")).unwrap_or_default()
        );
    }

    if args.cost {
        print_measured_cost()?;
    }

    Ok(())
}

fn stage_title_for(asked: ExplainStage) -> &'static str {
    match asked {
        ExplainStage::All => "all",
        ExplainStage::Forward => "forward",
        ExplainStage::Backward => "backward",
        ExplainStage::Optimizer => "optimizer",
    }
}

fn print_stage(index: usize, stage: &Stage) {
    println!(
        "{}{} {} · {}",
        format!("[{index:>2}] ").bright_black(),
        format!("{:<44}", stage.label).white().bold(),
        stage.part.title().bright_blue(),
        stage.scope.bright_black()
    );
    println!("     {:<9}{}", "shader".bright_black(), stage.shader);
    println!("     {:<9}{}", "reads".bright_black(), stage.reads);
    println!("     {:<9}{}", "writes".bright_black(), stage.writes);
    println!("     {:<9}{}", "math".bright_black(), stage.math);
    if !stage.note.is_empty() {
        println!("     {:<9}{}", "note".bright_black(), stage.note);
    }
    println!();
}

/// Kernel families `--kernel` accepts, in the order `kernels/` lists them.
const FAMILIES: [&str; 9] = [
    "gemm", "attention", "norm", "rope", "swiglu", "embed", "mix", "loss", "optim",
];

fn normalize_family(name: &str) -> Result<&'static str> {
    let lower = name.trim().to_ascii_lowercase();
    // Spelled-out aliases: the family table above uses the file names, an operator may type the
    // thing they see in the profiler.
    let canonical = match lower.as_str() {
        "matmul" | "gemms" => "gemm",
        "attn" => "attention",
        "rmsnorm" | "qk-norm" | "qknorm" => "norm",
        "embedding" => "embed",
        "depth-mix" | "residual" => "mix",
        "optimizer" | "adamw" => "optim",
        "cross-entropy" | "crossentropy" | "grad-norm" => "loss",
        other => other,
    };
    match FAMILIES.iter().find(|f| **f == canonical) {
        Some(family) => Ok(family),
        None => bail!(
            "unknown kernel family `{name}`; use one of: {}",
            FAMILIES.join(", ")
        ),
    }
}

/// ``explain --cost``: the per-kernel split of the last measured step, read from PERF.md.
///
/// Nothing here is a stored number. The file is rewritten by whoever measures, its tables are
/// parsed tolerantly (a row whose milliseconds do not parse is skipped) and a missing or
/// unreadable file is reported instead of guessed at.
fn print_measured_cost() -> Result<()> {
    const PERF: &str = "PERF.md";
    println!("{}", "── measured split ──────────────────────────────────────────────".bright_black());
    let path = Path::new(PERF);
    if !path.is_file() {
        println!(
            "  {PERF} is not in the current directory; the measured numbers are in that file \
             (PERF.md, section 1) and are not reproduced here."
        );
        return Ok(());
    }
    let text = std::fs::read_to_string(path)?;
    let Some((header, rows)) = parse_perf_split(&text) else {
        println!(
            "  {PERF} has no per-kernel table this build can read (the header changed); the \
             numbers are in PERF.md and are not invented here."
        );
        return Ok(());
    };
    println!("  {}", header.bright_black());
    let mut sum = 0.0;
    for (label, ms, share) in &rows {
        println!(
            "  {:<36} {:>8.2} ms  {:>5.1}%",
            label, ms, share
        );
        sum += ms;
    }
    println!("  {:<36} {:>8.2} ms", "sum of the rows above", sum);
    println!(
        "  {}",
        "single-run measurement of the GPU's own timestamps; the file says how it was taken"
            .bright_black()
    );
    Ok(())
}

/// Finds the first markdown table in `perf` whose header names kernels and milliseconds, and
/// returns its caption line plus `(label, ms, share%)` rows.
fn parse_perf_split(perf: &str) -> Option<(String, Vec<(String, f64, f64)>)> {
    let lines: Vec<&str> = perf.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i].trim();
        let next = lines.get(i + 1).map(|l| l.trim()).unwrap_or("");
        let is_row = line.starts_with('|');
        let next_is_separator = next.starts_with('|')
            && next
                .trim_matches('|')
                .split('|')
                .all(|cell| {
                    let c = cell.trim();
                    !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':' || ch == ' ')
                });
        if is_row && next_is_separator {
            let header_cells: Vec<String> = line
                .trim_matches('|')
                .split('|')
                .map(|c| c.trim().to_ascii_lowercase())
                .collect();
            let names_kernels = header_cells.iter().any(|c| c.contains("kernel"));
            let names_ms = header_cells.iter().any(|c| c == "ms" || c.ends_with(" ms"));
            if names_kernels && names_ms {
                let mut rows = Vec::new();
                let mut j = i + 2;
                while j < lines.len() && lines[j].trim().starts_with('|') {
                    let cells: Vec<&str> = lines[j]
                        .trim()
                        .trim_matches('|')
                        .split('|')
                        .map(|c| c.trim())
                        .collect();
                    if cells.len() >= 3 {
                        if let Ok(ms) = cells[1].parse::<f64>() {
                            let share = cells[2]
                                .trim_end_matches('%')
                                .parse::<f64>()
                                .unwrap_or(0.0);
                            rows.push((cells[0].to_string(), ms, share));
                        }
                    }
                    j += 1;
                }
                if !rows.is_empty() {
                    let caption = lines
                        .get(i.wrapping_sub(1))
                        .map(|c| c.trim().to_string())
                        .filter(|c| !c.is_empty() && !c.starts_with('|'))
                        .unwrap_or_else(|| "PERF.md, per-kernel table".to_string());
                    return Some((caption, rows));
                }
            }
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perf_table_parses_tolerantly() {
        let text = "## 1. Profile\n\n| kernel (label) | ms | share | dispatches |\n\
                    |---|---:|---:|---:|\n\
                    | Attention Backward dK | 21.51 | 16.3% | 6 |\n\
                    | not a number | -- | -- | -- |\n\
                    | Down Forward | 2.73 | 2.1% | 6 |\n";
        let (_, rows) = parse_perf_split(text).expect("table");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].0, "Attention Backward dK");
        assert!((rows[0].1 - 21.51).abs() < 1e-9);
    }

    #[test]
    fn unknown_family_is_an_error() {
        assert!(normalize_family("nonexistent").is_err());
        assert_eq!(normalize_family("Attn").unwrap(), "attention");
        assert_eq!(normalize_family("GEMM").unwrap(), "gemm");
    }
}
