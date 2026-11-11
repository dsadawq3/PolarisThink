use super::model::PolarisTransformer;
use crate::vulkan::{GpuBuffer, VulkanEngine};
use anyhow::Result;

impl PolarisTransformer {
    /// Load model parameters directly into VRAM from a binary checkpoint file.
    ///
    /// The layout is frozen: little-endian f32, `embed`, per layer `attn_norm, w_qkv, w_o,
    /// mlp_norm, w_gate_up, w_down`, then `final_norm`, `lm_head` and the optional `alpha`
    /// tail. A file longer than the model is accepted and its tail is ignored, so a
    /// checkpoint written before depth mixing existed still loads; a shorter one is an
    /// error, and the message carries both counts and the cause to look at.
    pub fn load_checkpoint(&mut self, engine: &VulkanEngine, path: &std::path::Path) -> Result<()> {
        let bytes = std::fs::read(path)?;

        // bytemuck::cast_slice would panic on a partial float, and a partial float is exactly
        // what an interrupted save leaves behind, so report it instead.
        anyhow::ensure!(
            bytes.len() % 4 == 0,
            "Checkpoint {} is {} bytes, which is not a whole number of f32 values ({} trailing byte(s)): \
             the file was cut short while it was written. Re-save it from a completed run.",
            path.display(),
            bytes.len(),
            bytes.len() % 4
        );

        let floats: &[f32] = bytemuck::cast_slice(&bytes);
        let mut offset = 0;

        let mut read_param = |p: &GpuBuffer| -> Result<()> {
            let count = p.elements;
            anyhow::ensure!(
                offset + count <= floats.len(),
                "Checkpoint {} is truncated: it holds {} f32 values, but this model needs at least {} \
                 ({} missing). The file was almost certainly written by a different architecture: \
                 check that --hidden-dim, --intermediate-dim, --num-layers, --num-heads and --vocab-size \
                 match the run that saved it.",
                path.display(),
                floats.len(),
                offset + count,
                offset + count - floats.len()
            );
            engine.write_buffer(p, &floats[offset..offset + count]);
            offset += count;
            Ok(())
        };

        read_param(&self.embed.val)?;
        for l in 0..self.config.num_layers {
            read_param(&self.layers[l].attn_norm.val)?;
            read_param(&self.layers[l].w_qkv.val)?;
            read_param(&self.layers[l].w_o.val)?;
            read_param(&self.layers[l].mlp_norm.val)?;
            read_param(&self.layers[l].w_gate_up.val)?;
            read_param(&self.layers[l].w_down.val)?;
        }
        read_param(&self.final_norm.val)?;
        read_param(&self.lm_head.val)?;

        // Depth-mixing scalars sit at the very end; checkpoints written before the
        // mechanism existed stop right here and keep their identity initialisation.
        let _ = read_param(&self.alpha.val);

        println!("  💾 Checkpoint successfully loaded into VRAM from: {}", path.display());
        Ok(())
    }
}
