use super::Trainer;
use anyhow::Result;
use colored::*;
use std::fs::File;
use std::io::Write;
use std::path::Path;

/// Step number as written into the checkpoint name (`polaris_model_step_<N>.bin`). The save
/// signature stays as it is, so the sidecar takes the step from the file name the loop chose.
fn step_from_path(path: &Path) -> Option<usize> {
    path.file_stem()?.to_str()?.rsplit('_').next()?.parse().ok()
}

impl<'a> Trainer<'a> {
    /// Save model parameters into a binary checkpoint file
    pub async fn save_checkpoint(&self, path: &Path) -> Result<()> {
        let mut file = File::create(path)?;
        let embed_data = self.engine.read_buffer(&self.model.embed.val).await?;
        file.write_all(bytemuck::cast_slice(&embed_data))?;

        for layer in &self.model.layers {
            let attn_norm = self.engine.read_buffer(&layer.attn_norm.val).await?;
            file.write_all(bytemuck::cast_slice(&attn_norm))?;

            let qkv = self.engine.read_buffer(&layer.w_qkv.val).await?;
            file.write_all(bytemuck::cast_slice(&qkv))?;

            let o = self.engine.read_buffer(&layer.w_o.val).await?;
            file.write_all(bytemuck::cast_slice(&o))?;

            let mlp_norm = self.engine.read_buffer(&layer.mlp_norm.val).await?;
            file.write_all(bytemuck::cast_slice(&mlp_norm))?;

            let gate_up = self.engine.read_buffer(&layer.w_gate_up.val).await?;
            file.write_all(bytemuck::cast_slice(&gate_up))?;

            let down = self.engine.read_buffer(&layer.w_down.val).await?;
            file.write_all(bytemuck::cast_slice(&down))?;
        }

        let final_norm = self.engine.read_buffer(&self.model.final_norm.val).await?;
        file.write_all(bytemuck::cast_slice(&final_norm))?;

        let lm_data = self.engine.read_buffer(&self.model.lm_head.val).await?;
        file.write_all(bytemuck::cast_slice(&lm_data))?;

        let alpha = self.engine.read_buffer(&self.model.alpha.val).await?;
        file.write_all(bytemuck::cast_slice(&alpha))?;

        // The .bin carries weights only, so the step, the architecture and the loss it was
        // taken at would vanish with the console scroll. The sidecar keeps them next to the
        // file; the byte layout of the checkpoint itself is untouched.
        //
        // The device scalar is the cross-entropy of whatever ran last, which after an eval or a
        // probe is not the training loss; the loop keeps the logged value for this.
        let last_logged_loss = if self.last_loss > 0.0 { Some(self.last_loss) } else { None };
        let config = &self.model.config;
        let metadata = serde_json::json!({
            "step": step_from_path(path),
            "parameters": config.total_parameters(),
            "vram_mb": self.engine.allocated_vram_mb(),
            "last_logged_loss": last_logged_loss,
            "model_config": {
                "vocab_size": config.vocab_size,
                "hidden_dim": config.hidden_dim,
                "intermediate_dim": config.intermediate_dim,
                "num_layers": config.num_layers,
                "num_heads": config.num_heads,
                "head_dim": config.head_dim,
                "seq_len": config.seq_len,
                "eps": config.eps,
                "qk_norm": config.qk_norm,
                "train_depth_mix": config.train_depth_mix,
            },
        });
        let sidecar = path.with_extension("json");
        std::fs::write(&sidecar, serde_json::to_string_pretty(&metadata)?)?;

        println!("  💾 Checkpoint saved: {}", path.display().to_string().cyan());
        println!("  🧾 Checkpoint metadata: {}", sidecar.display().to_string().cyan());
        Ok(())
    }
}
