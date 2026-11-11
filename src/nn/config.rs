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
        Ok(())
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
