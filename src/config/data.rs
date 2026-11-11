//! Which corpus to train on and how batches are drawn from it: the `[data]` section.
//!
//! None of the paths is required. Without a corpus the loader follows the same fallbacks as
//! before: `data_bpe_<vocab>.bin` next to the current directory, then the synthetic corpus.

use anyhow::Result;
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataSpec {
    /// `--data-file`: a pre-tokenized `.bin` corpus or a UTF-8 text file
    pub train_file: Option<PathBuf>,
    /// `--eval-file`: held-out corpus, drawn once so every run evaluates on the same batches
    pub eval_file: Option<PathBuf>,
    /// Task document; when set it replaces the corpus, the tokenizer and the evaluation sets
    pub task: Option<PathBuf>,
    /// `--bpe-assets`: the vocabulary the corpus was tokenized with
    pub bpe_assets: Option<PathBuf>,
    pub batch_size: usize,
    pub eval_batches: usize,
    pub seed: u64,
    /// Evaluate held-out loss every N steps (0 disables)
    pub eval_every: usize,
}

impl Default for DataSpec {
    fn default() -> Self {
        Self {
            train_file: None,
            eval_file: None,
            task: None,
            bpe_assets: None,
            batch_size: 64,
            eval_batches: 4,
            seed: 1,
            eval_every: 0,
        }
    }
}

impl DataSpec {
    pub fn validate(&self) -> Result<()> {
        // A zero batch is not a degenerate run, it is a zero-length window the GEMM shapes
        // cannot express; the loader would fail much later with a shape error.
        anyhow::ensure!(
            self.batch_size > 0,
            "--batch-size must be at least 1: got {}",
            self.batch_size
        );
        Ok(())
    }
}
