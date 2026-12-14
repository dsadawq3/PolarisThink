//! Model geometry of one run: the `[model]` section, i.e. the shape flags that have to match
//! the kernels.
//!
//! The bounds themselves live in `ModelConfig::validate`, which is also what a checkpoint
//! sidecar and the generation path are checked against. `ModelSpec::validate` builds a
//! throwaway `ModelConfig` and delegates, so a new kernel constraint is written once.

use crate::nn::{LoopSpec, ModelConfig};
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
    /// Looped depth: `T` applications of the shared block, 1 = off. See `nn::LoopSpec`.
    pub loop_count: usize,
    pub loop_gates: bool,
    pub loop_input_inject: bool,
    pub loop_boundary_norm: bool,
    /// The modded-nanogpt recipe upgrades, all off by default.
    pub x0_shortcut: bool,
    pub value_residual: bool,
    pub logit_softcap: bool,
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
            loop_count: 1,
            loop_gates: false,
            loop_input_inject: false,
            loop_boundary_norm: false,
            x0_shortcut: false,
            value_residual: false,
            logit_softcap: false,
        }
    }
}

impl ModelSpec {
    /// The loop block as the recipe's own type, so one `validate` covers the CLI, the file and a
    /// checkpoint sidecar.
    pub fn loop_spec(&self) -> LoopSpec {
        LoopSpec {
            count: self.loop_count,
            gates: self.loop_gates,
            input_inject: self.loop_input_inject,
            boundary_norm: self.loop_boundary_norm,
        }
    }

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
            loop_count: self.loop_count,
            loop_gates: self.loop_gates,
            loop_input_inject: self.loop_input_inject,
            loop_boundary_norm: self.loop_boundary_norm,
            x0_shortcut: self.x0_shortcut,
            value_residual: self.value_residual,
            logit_softcap: self.logit_softcap,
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
        config.loop_count = self.loop_count;
        config.loop_gates = self.loop_gates;
        config.loop_input_inject = self.loop_input_inject;
        config.loop_boundary_norm = self.loop_boundary_norm;
        config.x0_shortcut = self.x0_shortcut;
        config.value_residual = self.value_residual;
        config.logit_softcap = self.logit_softcap;
        config
    }
}
