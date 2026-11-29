use super::checkpoint_format::{
    manifest_path, moments_path, newest_checkpoint, read_moments, step_from_path,
    CheckpointManifest, ModelShape, FORMAT_VERSION,
};
use super::Trainer;
use anyhow::{Context, Result};
use colored::*;
use std::path::Path;

impl<'a> Trainer<'a> {
    /// Brings a previous run's state back into the model and returns the step the run continues
    /// from (0 when there is nothing to resume).
    ///
    /// The weights are mandatory, the optimizer state is not: a directory can hold a weights
    /// file whose moments file never made it to disk, and that run has to be resumable anyway.
    /// What cannot happen is a silent half restore, so every array length is checked against
    /// the parameter it lands on and a mismatch stops the resume.
    pub(crate) fn resume_state(&mut self) -> Result<usize> {
        let Some(resume) = self.args.resume.clone() else {
            return Ok(0);
        };

        let weights = if resume.is_dir() {
            newest_checkpoint(&resume)?
        } else {
            anyhow::ensure!(
                resume.is_file(),
                "--resume {} does not exist: give a checkpoint file or the directory a previous \
                 run saved into",
                resume.display()
            );
            resume
        };
        let step = step_from_path(&weights).ok_or_else(|| {
            anyhow::anyhow!(
                "{} is not named polaris_model_step_<N>.bin: the step in the name is the step \
                 training continues from",
                weights.display()
            )
        })?;

        println!(
            "{}",
            format!("  ⏯️  Resuming at step {step} from {}", weights.display()).cyan().bold()
        );

        // The manifest first: it is a few hundred bytes, and it can say the checkpoint belongs
        // to another architecture before the weights load positionally into this one.
        let sidecar = manifest_path(&weights);
        let manifest = if sidecar.exists() {
            match CheckpointManifest::load(&sidecar) {
                Ok(manifest) => {
                    if manifest.format_version > FORMAT_VERSION {
                        println!(
                            "  ⚠️  {} is format version {}, this build writes {}: reading what it \
                             can and ignoring the rest",
                            sidecar.display(),
                            manifest.format_version,
                            FORMAT_VERSION
                        );
                    }
                    let drift = manifest.model_config.differs_from(&self.model.config);
                    // Loop drift is fatal, not a warning: the number of block applications and
                    // which of the three mechanisms are on decide the function the weights are
                    // part of. Continuing a `T = 4` checkpoint as dense (or the reverse) trains
                    // and generates a different model from the same numbers, and the loss curve
                    // would look plausible while it happened.
                    let fatal: Vec<&str> = drift
                        .iter()
                        .copied()
                        .filter(|f| ModelShape::is_fatal_drift(f))
                        .collect();
                    if !fatal.is_empty() {
                        anyhow::bail!(
                            "--resume {} was written by a run with a different looped-depth \
configuration: this run disagrees on {}. The recipe is part of the model, not a training \
setting: pass the flags the checkpoint was trained with (loop_count, loop_gates, \
loop_input_inject, loop_boundary_norm), or start a new run.",
                            weights.display(),
                            fatal.join(", ")
                        );
                    }
                    if !drift.is_empty() {
                        println!(
                            "{}",
                            format!(
                                "  ⚠️  The checkpoint was written by a different model ({}) while \
                                 this run is built with different values for the same fields. The \
                                 weights load by position, so the run will train a model that is \
                                 not the one that was saved.",
                                drift.join(", ")
                            )
                            .yellow()
                        );
                    }
                    Some(manifest)
                }
                Err(err) => {
                    println!(
                        "{}",
                        format!(
                            "  ⚠️  {} cannot be read ({err:#}): resuming without its step, token \
                             count and loss",
                            sidecar.display()
                        )
                        .yellow()
                    );
                    None
                }
            }
        } else {
            println!("  ⚠️  No metadata next to {}, resuming from the file name alone", weights.display());
            None
        };

        self.model.load_checkpoint(self.engine, self.kernels, &weights)?;

        let opt_path = moments_path(&weights);
        let optimizer_state = opt_path.exists();
        if optimizer_state {
            self.restore_optimizer_state(&opt_path)?;
        }

        // A version 1 sidecar has no token count; the exact value is recovered from the step
        // count as long as --accum and --batch-size are the ones the run used, which is what
        // the resume command line repeats anyway.
        let tokens_per_step = self.tokens_per_step();
        self.tokens_seen = match manifest.as_ref().map_or(0, |m| m.tokens_seen) {
            0 => step as u64 * tokens_per_step,
            tokens => tokens,
        };
        if let Some(loss) = manifest.as_ref().and_then(|m| m.last_loss) {
            self.last_loss = loss;
        }

        println!(
            "  🧾 Resumed at step {step} with {} tokens seen{}",
            self.tokens_seen,
            if optimizer_state { "" } else { " and no optimizer state" }
        );
        if !optimizer_state {
            println!(
                "{}",
                format!(
                    "  ⚠️  {} is missing{}: the run continues with fresh AdamW moments and Muon \
                     momentum. The bias correction restarts at step 1 and the first few hundred \
                     steps give the weights a noticeably larger update, so expect a loss spike \
                     before the loss settles back on the old curve.",
                    opt_path.display(),
                    if manifest.as_ref().is_some_and(|m| m.has_optimizer_state) {
                        " although the metadata says it was written"
                    } else {
                        ""
                    }
                )
                .yellow()
            );
        }

        Ok(step)
    }

    /// Replaces the model with the weights of an older checkpoint and its optimizer state.
    ///
    /// This is the rollback path, not the resume path: the run continues inside the same
    /// process after a numerical divergence, so everything that describes the *run* (the step
    /// counter, the LR schedule) stays where the caller puts it, while every buffer on the
    /// device goes back to the last state that was known to be healthy.
    pub(crate) fn reload_checkpoint(&mut self, weights: &Path) -> Result<usize> {
        let step = step_from_path(weights).ok_or_else(|| {
            anyhow::anyhow!(
                "{} is not named polaris_model_step_<N>.bin: the step in the name is the step                  the rollback continues from",
                weights.display()
            )
        })?;
        self.model.load_checkpoint(self.engine, self.kernels, weights)?;

        let opt_path = moments_path(weights);
        if opt_path.exists() {
            self.restore_optimizer_state(&opt_path)?;
        } else {
            println!(
                "{}",
                format!(
                    "  ⚠️  {} has no optimizer state: the rollback continues with fresh AdamW                      moments and Muon momentum, so expect a brief loss spike",
                    opt_path.display()
                )
                .yellow()
            );
        }

        let manifest = manifest_path(weights);
        match CheckpointManifest::load(&manifest) {
            Ok(m) => {
                self.tokens_seen = if m.tokens_seen > 0 {
                    m.tokens_seen
                } else {
                    step as u64 * self.tokens_per_step()
                };
                if let Some(loss) = m.last_loss {
                    self.last_loss = loss;
                }
            }
            Err(_) => self.tokens_seen = step as u64 * self.tokens_per_step(),
        }

        Ok(step)
    }

    /// Tokens one optimizer step consumes: every micro-batch of the group runs a full window.
    pub(crate) fn tokens_per_step(&self) -> u64 {
        self.args.accum.max(1) as u64 * self.model.batch_size as u64 * self.model.config.seq_len as u64
    }

    /// Loads the moments file into the model along the same walk that wrote it.
    fn restore_optimizer_state(&mut self, opt_path: &Path) -> Result<()> {
        let tensors = self.model.weights_in_save_order();
        let sizes: Vec<usize> = tensors.iter().map(|(param, _)| param.elements).collect();
        let momentum_sizes: Vec<usize> = tensors
            .iter()
            .filter_map(|(_, slot)| *slot)
            .map(|idx| self.model.muon[idx].elements())
            .collect();
        let state = read_moments(opt_path, &sizes, &momentum_sizes)
            .with_context(|| format!("restoring optimizer state from {}", opt_path.display()))?;

        let mut restored = 0usize;
        for ((param, _), (m, v)) in tensors.iter().zip(&state.moments) {
            param.load_moments(self.engine, m, v)?;
            restored += 1;
        }

        // Section B is in the weights walk too, so it is consumed in that order rather than in
        // `self.muon` order.
        let mut momentum = state.momentum.into_iter();
        let mut slots = 0usize;
        for (_, slot) in &tensors {
            let Some(idx) = *slot else { continue };
            let buffer = momentum.next().ok_or_else(|| {
                anyhow::anyhow!(
                    "{} holds fewer momentum arrays than the model has Muon matrices",
                    opt_path.display()
                )
            })?;
            self.model.muon[idx].load_momentum(self.engine, &buffer)?;
            slots += 1;
        }

        println!(
            "  🧠 Optimizer state restored: AdamW m/v for {restored} tensors, Muon momentum for \
             {slots} matrices"
        );
        Ok(())
    }
}
