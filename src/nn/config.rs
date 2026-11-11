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
