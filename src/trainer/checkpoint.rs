use super::checkpoint_format::{
    interrupted_weights_path, manifest_path, moments_path, step_from_path, AtomicFile,
    CheckpointManifest, ModelShape, MomentsWriter, FORMAT_VERSION,
};
use super::Trainer;
use anyhow::{Context, Result};
use colored::*;
use std::io::Write;
use std::path::Path;

impl<'a> Trainer<'a> {
    /// Writes the whole state of the run at the step named by `path`: the weights (the version
    /// 1 byte layout, untouched), the optimizer state, and the metadata.
    ///
    /// Each file goes to `<path>.tmp` and is renamed, and the metadata is renamed last, so a
    /// directory that has a metadata file has the other two complete. The step comes from the
    /// file name, which is what the loop and `--resume` both read, so the manifest can never
    /// claim a step the file name does not.
    pub async fn save_checkpoint(&self, path: &Path) -> Result<()> {
        let step = step_from_path(path).with_context(|| {
            format!(
                "{} has no step in its name: the checkpoint name carries the step and the \
                 metadata is derived from it",
                path.display()
            )
        })?;

        // One walk over the frozen weights order serves all three files: the weights are
        // written along it, and the optimizer state is sliced along it, so a tensor's moments
        // always sit where its weights do.
        let tensors = self.model.weights_in_save_order();

        let mut weights = AtomicFile::create(path)?;
        for (param, _) in &tensors {
            let data = self.engine.read_buffer(&param.val).await?;
            weights.writer().write_all(bytemuck::cast_slice(&data))?;
        }
        weights.commit()?;

        let opt_path = moments_path(path);
        let mut optimizer = MomentsWriter::create(&opt_path, tensors.len())?;
        for (param, _) in &tensors {
            let (m, v) = param.moments_to_host(self.engine).await?;
            optimizer.write_moments(&m, &v)?;
        }
        for (_, slot) in &tensors {
            if let Some(idx) = *slot {
                let momentum = self.model.muon[idx].momentum_to_host(self.engine).await?;
                optimizer.write_momentum(&momentum)?;
            }
        }
        optimizer.commit()?;

        // The device scalar is the cross-entropy of whatever ran last, which after an eval or a
        // probe is not the training loss; the loop keeps the logged value for this.
        let manifest = CheckpointManifest {
            format_version: FORMAT_VERSION,
            step,
            tokens_seen: self.tokens_seen,
            last_loss: (self.last_loss > 0.0).then_some(self.last_loss),
            has_optimizer_state: true,
            parameters: self.model.config.total_parameters(),
            vram_mb: self.engine.allocated_vram_mb(),
            model_config: ModelShape::of(&self.model.config),
        };
        let sidecar = manifest_path(path);
        manifest.save(&sidecar)?;

        println!("  💾 Checkpoint saved: {}", path.display().to_string().cyan());
        println!("  🧠 Optimizer state: {}", opt_path.display().to_string().cyan());
        println!("  🧾 Checkpoint metadata: {}", sidecar.display().to_string().cyan());
        Ok(())
    }

    /// Saves after the loop sees the interrupt flag: the same triple under the `_interrupted`
    /// name, then a summary that says where the run stands and which command picks it up.
    pub(crate) async fn save_interrupted(&self, step: usize) -> Result<()> {
        let path = interrupted_weights_path(&self.args.checkpoint_dir, step);
        self.save_checkpoint(&path).await?;
        println!();
        println!(
            "{}",
            format!("  🛑 Interrupted after optimizer step {step}, state saved.").yellow().bold()
        );
        println!("     weights:  {}", path.display());
        println!("     resume with: polaris train --resume \"{}\"", path.display());
        println!(
            "     the other flags are the ones this run used; keep --steps at {} or higher to \
             go past this point",
            self.args.max_steps
        );
        println!("     a second Ctrl-C while saving exits at once, without a checkpoint");
        Ok(())
    }
}
