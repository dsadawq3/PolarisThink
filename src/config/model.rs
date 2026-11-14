//! Model geometry of one run: the `[model]` section, i.e. the shape flags that have to match
//! the kernels.
//!
//! The bounds themselves live in `ModelConfig::validate`, which is also what a checkpoint
//! sidecar and the generation path are checked against. `ModelSpec::validate` builds a
//! throwaway `ModelConfig` and delegates, so a new kernel constraint is written once.

use crate::nn::ModelConfig;
use anyhow::Result;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub seq_len: usize,
    pub qk_norm: bool,
    pub depth_mix: bool,
    pub tie_embeddings: bool,
    pub attention_mscale: bool,
}

impl Default for ModelSpec {
    fn default() -> Self {
        // The numbers the clap flags carried before the config file existed; existing command
        // lines and experiments/*.sh have to build the same model.
        Self {
            hidden_dim: 256,
            intermediate_dim: 512,
            num_layers: 4,
            num_heads: 4,
            seq_len: 64,
            qk_norm: true,
            depth_mix: false,
            tie_embeddings: false,
            attention_mscale: false,
        }
    }
}

impl ModelSpec {
    /// Fail with the flag to change, before a device is opened or a buffer allocated.
    pub fn validate(&self) -> Result<()> {
        // Needed before the head_dim division below. `ModelConfig::validate` repeats it for
        // the config the trainer actually builds.
        anyhow::ensure!(
            self.num_heads > 0,
            "--num-heads must be at least 1: got {}",
            self.num_heads
        );

        // Placeholder vocabulary: 4 is a multiple of 4, so the real vocabulary check does not
        // fire here. The trainer validates the tokenizer's vocabulary on the config it builds.
        let probe = ModelConfig {
            vocab_size: 4,
            hidden_dim: self.hidden_dim,
            intermediate_dim: self.intermediate_dim,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            head_dim: self.hidden_dim / self.num_heads,
            seq_len: self.seq_len,
            eps: 1e-5,
            qk_norm: self.qk_norm,
            train_depth_mix: self.depth_mix,
            tie_embeddings: self.tie_embeddings,
            attention_mscale: self.attention_mscale,
        };
        probe.validate()
    }

    /// The config the model is built with, once the tokenizer has decided the vocabulary.
    pub fn to_model_config(&self, vocab_size: usize) -> ModelConfig {
        let mut config = ModelConfig::new(
            vocab_size,
            self.hidden_dim,
            self.intermediate_dim,
            self.num_layers,
            self.num_heads,
            self.seq_len,
        );
        config.qk_norm = self.qk_norm;
        config.train_depth_mix = self.depth_mix;
        config.tie_embeddings = self.tie_embeddings;
        config.attention_mscale = self.attention_mscale;
        config
    }
}
