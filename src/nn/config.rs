/// Dimensions of the model. Every field is read by the kernels through a baked uniform, so the
/// constraints below are the shapes the shaders were written for, not style choices:
/// `validate` turns a violation into an error that names the flag to change.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// Size of the embedding table and of every logit row.
    ///
    /// `% 4 == 0`: `vocab_size` is the `n` of the LM head GEMM and its two backward GEMMs, and
    /// the float4 variants stage whole `vec4` rows along `n`, so a width that is not a multiple
    /// of 4 has no fast kernel and the scalar fallback loses them all.
    pub vocab_size: usize,
    /// Width of the residual stream: rows of every norm, of the QKV/O/Gate-Up/Down GEMMs and
    /// of every depth-mix and residual pass.
    ///
    /// `% 4 == 0` because all of those walk it as `vec4`; `<= 1024` because
    /// `RMSNORM_BACKWARD_WGSL` keeps 16 `dgamma` values per lane (`16 * 64` lanes) and
    /// bound-checks the tail instead of looping again; `% num_heads == 0` so `head_dim` is an
    /// integer.
    pub hidden_dim: usize,
    /// Width of the SwiGLU hidden layer, and therefore the `2 * intermediate_dim` output of the
    /// fused gate-up projection.
    ///
    /// `% 4 == 0`: `SWIGLU_FORWARD_WGSL` and `SWIGLU_BACKWARD_WGSL` address both halves of a
    /// row as `vec4`, so the up half starts on a vec4 boundary.
    pub intermediate_dim: usize,
    /// Number of transformer blocks.
    ///
    /// `>= 1`: the final norm and LM head read the last block's `mlp_down`. Also sizes the
    /// flat depth-mixing table, `num_layers * num_layers` scalars rounded up to `vec4`.
    pub num_layers: usize,
    /// Attention heads per block.
    ///
    /// `>= 1` and divides `hidden_dim`; the attention kernels launch one workgroup per
    /// `(batch, head)` and need `head_dim = hidden_dim / num_heads` to fit the register budget
    /// below.
    pub num_heads: usize,
    /// Floats per head, `hidden_dim / num_heads`, derivable from the two fields above.
    ///
    /// `<= 64`: `QK_NORM_*` reduces a whole head row in one 64-lane workgroup, and the
    /// attention kernels keep one head row in registers as 16 `vec4`. `% 4 == 0` so the row
    /// splits evenly across lanes; the same constraint makes it even, which RoPE needs because
    /// it rotates adjacent float pairs.
    pub head_dim: usize,
    /// Tokens per sample. Every activation buffer is `batch_size * seq_len` rows.
    ///
    /// `> 0`: the attention forward launches `seq_len.div_ceil(64)` workgroups per head and
    /// RoPE takes its position as `row % seq_len`, so a zero length would divide by zero in
    /// both.
    pub seq_len: usize,
    /// Epsilon inside the RMS of RMSNorm and QK-Norm. Passed as `f32` in the uniform; the same
    /// value serves forward and backward, because the backward reuses the stored `1/rms`.
    pub eps: f32,
    /// RMS-normalize Q and K per head; checkpoints trained before it existed need false.
    ///
    /// When false the `qk_norm` pipelines are never dispatched, in the forward or the
    /// backward, so the flag must match the checkpoint the weights came from.
    pub qk_norm: bool,
    /// Learn the depth-mixing weights (attention over previous layer outputs).
    /// With the identity initialisation this flag only controls whether the scalars move.
    pub train_depth_mix: bool,
    /// Read and write the token table through one matrix: `lm_head` becomes `transpose(embed)`,
    /// refreshed after every update and never optimised on its own.
    ///
    /// The head stays a `Parameter` with its own buffers, so every bind group and dispatch is the
    /// one it always was; only `params_with_decay` drops it and the embedding carries both roles.
    /// The checkpoint layout is unchanged as well, the head is simply a derived copy. Must match
    /// the checkpoint the weights came from: a tied run resumes a tied checkpoint, and the master
    /// is refreshed at load, but an untied run would then train the head independently again.
    pub tie_embeddings: bool,
    /// Multi-scale attention: the fast-rotation half of the heads is local, the slow half global,
    /// and each head rotates at its own base. Costs no parameter and no checkpoint byte.
    ///
    /// The pairings are deliberate. `rope::ROPE_WGSL` gives head `h` of `H` the base
    /// `10^(2 + 4h/(H-1))`, `1e2` on head 0 up to `1e6` on the last, and the window goes to the
    /// heads whose base is below the middle of that range — the same half, `h < H/2`. A head with
    /// a short wavelength resolves order finely and is the one that benefits from a local view;
    /// giving the short window to the slow heads instead would pair the two mechanisms against
    /// each other, since a long-wavelength head is the only one that can still tell positions far
    /// apart.
    ///
    /// A checkpoint whose sidecar predates the flag decodes with the standard attention: see
    /// `trainer::checkpoint_format::ModelShape::attention_mscale`.
    pub attention_mscale: bool,
    /// Looped (weight-shared) depth: `T` applications of the same block. 1 = off, the dense chain.
    ///
    /// The recipe (`nn::LoopSpec`) and its CPU reference are in `nn/loop_depth.rs`; this is only
    /// the configuration. Depth in applications instead of parameters is what lets a ~5k model be
    /// `T` times deeper than it is wide in weights, at `T - 1` gate pairs plus one scalar of cost.
    pub loop_count: usize,
    /// Per-pass residual gates, pass 1 ungated (`sigmoid(theta)`, start 0.5, no weight decay).
    pub loop_gates: bool,
    /// Input re-injection `z_t = w*e + (1-w)*h_{t-1}`, `w = sigmoid(a)`, `a` starts at `w = 0.99`.
    pub loop_input_inject: bool,
    /// Parameter-free RMSNorm on the state between passes. Not applied at `T = 1`.
    pub loop_boundary_norm: bool,
}

/// Whether this build's GPU dispatch graph applies the shared block `loop_count` times.
///
/// The recipe, the reference and the tests are in `nn/loop_depth.rs`; `nn/builder.rs` bakes one
/// set of per-pass bind groups per block, `nn/forward.rs` dispatches them, `nn/decode.rs` runs the
/// same `T` passes one token at a time, and the checkpoint carries the recipe in its sidecar.
pub const LOOP_WIRED_IN_GPU_GRAPH: bool = true;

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
            tie_embeddings: false,
            attention_mscale: false,
            loop_count: 1,
            loop_gates: false,
            loop_input_inject: false,
            loop_boundary_norm: false,
        }
    }

    /// The keys a local head may see: a quarter of the context, but never fewer than 16. A
    /// shorter window would leave the local half summarising nothing the global half cannot also
    /// see, and 16 is the shortest span that still holds a phrase at this vocabulary.
    pub fn attention_window(&self) -> usize {
        (self.seq_len / 4).max(16)
    }

    /// Check the dimensions the kernels assume, for a config that came from the command line
    /// or from a checkpoint's metadata. `new` asserts the same invariants; this variant returns
    /// an error and names the flag to change instead of aborting without context.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.num_heads > 0,
            "--num-heads must be at least 1: got {}",
            self.num_heads
        );
        anyhow::ensure!(
            self.num_layers > 0,
            "--num-layers must be at least 1: got {}",
            self.num_layers
        );
        anyhow::ensure!(
            self.hidden_dim % self.num_heads == 0,
            "--hidden-dim ({}) must be divisible by --num-heads ({}); try --hidden-dim {} or a --num-heads that divides {}",
            self.hidden_dim,
            self.num_heads,
            self.hidden_dim - self.hidden_dim % self.num_heads,
            self.hidden_dim
        );
        let head_dim = self.hidden_dim / self.num_heads;
        anyhow::ensure!(
            self.hidden_dim % 4 == 0,
            "--hidden-dim ({}) must be a multiple of 4: every kernel walks the residual stream as vec4",
            self.hidden_dim
        );
        anyhow::ensure!(
            self.hidden_dim <= 1024,
            "--hidden-dim ({}) must be <= 1024: RMSNorm backward keeps 16 values per lane; try --hidden-dim 1024",
            self.hidden_dim
        );
        anyhow::ensure!(
            head_dim <= 64,
            "--hidden-dim {} with --num-heads {} gives head_dim {}; the attention kernels keep one head row in registers as 16 x vec4, so head_dim must be <= 64. Raise --num-heads to at least {}",
            self.hidden_dim,
            self.num_heads,
            head_dim,
            self.hidden_dim.div_ceil(64)
        );
        anyhow::ensure!(
            head_dim % 4 == 0,
            "--hidden-dim {} with --num-heads {} gives head_dim {}, which must be a multiple of 4: pick a --num-heads that divides {} and leaves head_dim at 4, 8, ... 64",
            self.hidden_dim,
            self.num_heads,
            head_dim,
            self.hidden_dim
        );
        anyhow::ensure!(
            self.seq_len > 0,
            "--seq-len must be at least 1: got 0"
        );
        anyhow::ensure!(
            self.vocab_size % 4 == 0,
            "--vocab-size ({}) must be a multiple of 4: the LM head and cross-entropy kernels read rows as vec4",
            self.vocab_size
        );
        anyhow::ensure!(
            self.intermediate_dim % 4 == 0,
            "--intermediate-dim ({}) must be a multiple of 4: SwiGLU reads gate_up as vec4",
            self.intermediate_dim
        );
        let loops = self.loop_spec();
        loops.validate()?;
        if loops.enabled() && !LOOP_WIRED_IN_GPU_GRAPH {
            anyhow::bail!(
                "loop_count = {} asks for {} applications of every block, but the GPU dispatch \
                 graph of this build runs each block once: the recipe, its parameters and its \
                 gradient-checked CPU reference live in src/nn/loop_depth.rs, and wiring them \
                 into the graph is what flips ModelConfig::LOOP_WIRED_IN_GPU_GRAPH. Refusing the \
                 config rather than training a dense model under a looped name; use loop_count = 1 \
                 (the default) or {}",
                loops.passes(),
                loops.passes(),
                loops.summary()
            );
        }
        Ok(())
    }

    /// The loop as a validated `LoopSpec`. Kept as a projection instead of a stored field so there
    /// is one copy of the four knobs and no way for them to disagree.
    pub fn loop_spec(&self) -> crate::nn::LoopSpec {
        crate::nn::LoopSpec {
            count: self.loop_count,
            gates: self.loop_gates,
            input_inject: self.loop_input_inject,
            boundary_norm: self.loop_boundary_norm,
        }
    }

    /// Block applications per token: `num_layers * T`. What the loop buys for the parameter cost.
    pub fn logical_depth(&self) -> usize {
        self.loop_spec().logical_depth(self.num_layers)
    }

    /// The weights the loop adds: one injection logit and two gate logits per gated pass **per
    /// block**. `LoopSpec::extra_parameters` is the one-block count the recipe's accounting is
    /// written in; a model with `L` blocks owns `L` independent gate pairs, because each block
    /// applies itself `T` times and the gate that suppresses a pass belongs to that block. The
    /// injection scalar is shared: it describes the residual stream, not the block.
    pub fn loop_extra_parameters(&self) -> usize {
        let spec = self.loop_spec();
        if !spec.enabled() {
            return 0;
        }
        usize::from(spec.input_inject) + self.num_layers * 2 * spec.gated_passes()
    }

    /// Scalars the loop owns, before the `vec4` padding every parameter buffer carries.
    pub fn loop_scalar_count(&self) -> usize {
        self.loop_extra_parameters()
    }

    /// The loop-scalar buffer's element count: rounded up to whole `vec4` because AdamW and the
    /// gradient-norm reduction walk every parameter that way (`Parameter::adamw_bind_group`).
    pub fn loop_scalar_elements(&self) -> usize {
        self.loop_scalar_count().div_ceil(4) * 4
    }

    /// Index of the injection logit in the loop-scalar buffer, `None` when the loop does not
    /// re-inject the input.
    pub fn loop_inject_index(&self) -> Option<usize> {
        let spec = self.loop_spec();
        (spec.enabled() && spec.input_inject).then_some(0)
    }

    /// Index of `theta_attn` for the 1-based `pass` of block `layer`. Pass 1 is ungated and every
    /// pass when `loop_gates` is off, so both answer `None`.
    pub fn loop_attn_index(&self, layer: usize, pass: usize) -> Option<usize> {
        self.loop_gate_index(layer, pass, 0)
    }

    /// Index of `theta_ff` for the 1-based `pass` of block `layer`.
    pub fn loop_ff_index(&self, layer: usize, pass: usize) -> Option<usize> {
        self.loop_gate_index(layer, pass, 1)
    }

    fn loop_gate_index(&self, layer: usize, pass: usize, which: usize) -> Option<usize> {
        let spec = self.loop_spec();
        if !spec.enabled() || !spec.gates || pass < 2 || pass > spec.passes() || layer >= self.num_layers {
            return None;
        }
        let base = usize::from(spec.input_inject);
        Some(base + 2 * (layer * spec.gated_passes() + (pass - 2)) + which)
    }

    /// Parameters the model trains, which is one table fewer when the token table is tied: the
    /// head is then a copy of the embedding and owns no weights of its own. The buffers for it
    /// still exist, so this counts distinct weights, not allocated floats.
    pub fn total_parameters(&self) -> usize {
        let embedding_params = self.vocab_size * self.hidden_dim;
        let per_layer = (self.hidden_dim) // attn_norm
            + (self.hidden_dim * self.hidden_dim * 3) // fused QKV projection
            + (self.hidden_dim * self.hidden_dim) // O projection
            + (self.hidden_dim) // mlp_norm
            + (self.hidden_dim * self.intermediate_dim * 2) // fused gate_up projection
            + (self.intermediate_dim * self.hidden_dim); // down projection
        let final_norm_params = self.hidden_dim;
        let lm_head_params = if self.tie_embeddings { 0 } else { self.hidden_dim * self.vocab_size };

        embedding_params
            + (self.num_layers * per_layer)
            + final_norm_params
            + lm_head_params
            + self.loop_extra_parameters()
    }
}

#[cfg(test)]
mod tests {
    use super::ModelConfig;

    /// The local window is a quarter of the context but never under 16 positions, and it is
    /// derived from the config rather than stored, so the trainer and the decoder cannot disagree
    /// about it.
    #[test]
    fn the_window_is_a_quarter_of_the_context_with_a_floor() {
        let window = |seq_len| ModelConfig::new(4, 32, 64, 1, 2, seq_len).attention_window();
        assert_eq!(window(256), 64);
        assert_eq!(window(128), 32);
        assert_eq!(window(64), 16);
        assert_eq!(window(32), 16);
        assert_eq!(window(8), 16);
    }

    /// Looped depth is off unless asked for, the accounting of what it costs is the recipe's, and
    /// the number matches the CPU reference in `nn/loop_depth.rs` down to the last scalar. The
    /// shape is the A/B's 5k model: vocab 256, hidden 8, one block, untied head.
    #[test]
    fn the_loop_is_off_by_default_and_costs_one_scalar_per_pass() {
        let mut config = ModelConfig::new(256, 8, 8, 1, 2, 32);
        assert_eq!(config.loop_count, 1);
        assert!(!config.loop_spec().enabled());
        assert_eq!(config.total_parameters(), 4568);
        assert_eq!(config.logical_depth(), 1);
        assert_eq!(config.loop_extra_parameters(), 0);

        // The full recipe at T = 4: injection logit + 2 gates x 3 gated passes, nothing else.
        config.loop_count = 4;
        config.loop_gates = true;
        config.loop_input_inject = true;
        config.loop_boundary_norm = true;
        assert_eq!(config.loop_extra_parameters(), 7);
        assert_eq!(config.total_parameters(), 4575);
        assert_eq!(config.logical_depth(), 4);
        assert!(config.total_parameters() < 5_000);

        // Four distinct blocks would be 5960 parameters: the loop is the depth, not the weights.
        let dense_four = ModelConfig::new(256, 8, 8, 4, 2, 32);
        assert_eq!(dense_four.total_parameters(), 5960);
        assert_eq!(dense_four.logical_depth(), 4);
    }

    /// The loop's recipe validates now that the graph applies the block, and the scalar layout
    /// the kernels index is the one the parameter accounting charges for: one injection logit,
    /// then `(theta_attn, theta_ff)` per gated pass per block, with the buffer padded to whole
    /// `vec4`s because the optimizer walks every parameter that way.
    #[test]
    fn the_loop_layout_is_the_one_the_kernels_index_and_the_accounting_charges() {
        let mut config = ModelConfig::new(256, 8, 8, 2, 2, 32);
        assert!(config.validate().is_ok(), "the dense default keeps validating");

        config.loop_count = 4;
        config.loop_gates = true;
        config.loop_input_inject = true;
        config.loop_boundary_norm = true;
        assert!(config.validate().is_ok(), "a loop the graph runs must be accepted");

        // One injection logit plus two gates per gated pass, for each of the two blocks.
        assert_eq!(config.loop_scalar_count(), 1 + 2 * 2 * 3);
        assert_eq!(config.loop_extra_parameters(), 1 + 2 * 2 * 3);
        assert_eq!(config.loop_scalar_elements() % 4, 0);
        assert_eq!(config.loop_inject_index(), Some(0));
        assert_eq!(config.loop_attn_index(0, 1), None, "pass 1 is ungated");
        assert_eq!(config.loop_attn_index(0, 2), Some(1));
        assert_eq!(config.loop_ff_index(0, 2), Some(2));
        assert_eq!(config.loop_attn_index(0, 4), Some(5));
        assert_eq!(config.loop_ff_index(0, 4), Some(6));
        assert_eq!(config.loop_attn_index(1, 2), Some(7), "block 1 has its own gate pair");
        assert_eq!(config.loop_ff_index(1, 4), Some(12));
        assert_eq!(config.loop_attn_index(1, 5), None, "there is no pass 5 at T = 4");

        // Flags without passes are still a config error of their own kind: they would name
        // mechanisms the graph never reaches.
        let mut flags_only = ModelConfig::new(256, 8, 8, 1, 2, 32);
        flags_only.loop_gates = true;
        assert!(flags_only.validate().is_err());

        // The recipe's measured ceiling is still enforced.
        let mut too_deep = ModelConfig::new(256, 8, 8, 1, 2, 32);
        too_deep.loop_count = 9;
        assert!(too_deep.validate().is_err());
    }
}
