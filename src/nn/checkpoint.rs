use super::model::PolarisTransformer;
use crate::vulkan::{GpuBuffer, VulkanEngine};
use anyhow::Result;

impl PolarisTransformer {
    /// Load model parameters directly into VRAM from a binary checkpoint file
    pub fn load_checkpoint(&mut self, engine: &VulkanEngine, path: &std::path::Path) -> Result<()> {
        let bytes = std::fs::read(path)?;
        let floats: &[f32] = bytemuck::cast_slice(&bytes);
        let mut offset = 0;

        let mut read_param = |p: &GpuBuffer| -> Result<()> {
            let count = p.elements;
            if offset + count > floats.len() {
                anyhow::bail!("Checkpoint file truncated or model architecture mismatch!");
            }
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
