use super::Trainer;
use anyhow::Result;
use colored::*;
use std::fs::File;
use std::io::Write;
use std::path::Path;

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

        println!("  💾 Checkpoint saved: {}", path.display().to_string().cyan());
        Ok(())
    }
}
