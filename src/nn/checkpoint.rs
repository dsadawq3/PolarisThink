use super::model::PolarisTransformer;
use super::param::Parameter;
use crate::kernels::KernelRegistry;
use crate::vulkan::{GpuBuffer, VulkanEngine};
use anyhow::Result;

impl PolarisTransformer {
    /// Every weight tensor in the frozen checkpoint order: `embed`, then per layer
    /// `attn_norm, w_qkv, w_o, mlp_norm, w_gate_up, w_down`, then `final_norm`, `lm_head`, the
    /// depth-mixing `alpha`, — for a looped model — the loop's scalars and, for a model with
    /// the recipe upgrades on, the recipe's scalars. The second element is the tensor's slot in
    /// `self.muon`, where its momentum lives, for the four hidden matrices of a layer and `None`
    /// for everything else.
    ///
    /// One list, not two: the weights file and the optimizer-state file are both sliced along
    /// this walk, so the moment arrays can never land on the wrong tensor.
    pub fn weights_in_save_order(&self) -> Vec<(&Parameter, Option<usize>)> {
        let mut out = Vec::with_capacity(7 * self.layers.len() + 3);
        out.push((&self.embed, None));
        for (l, layer) in self.layers.iter().enumerate() {
            let slot = |i: usize| self.muon.get(i).map(|_| i);
            let base = 4 * l;
            out.push((&layer.attn_norm, None));
            out.push((&layer.w_qkv, slot(base)));
            out.push((&layer.w_o, slot(base + 1)));
            out.push((&layer.mlp_norm, None));
            out.push((&layer.w_gate_up, slot(base + 2)));
            out.push((&layer.w_down, slot(base + 3)));
        }
        out.push((&self.final_norm, None));
        out.push((&self.lm_head, None));
        out.push((&self.alpha, None));
        // The injection logit and the gate logits go last, so a checkpoint written before looped
        // depth existed still loads as the dense model it is: the file simply ends at `alpha`.
        if let Some(gates) = &self.loop_gates {
            out.push((gates, None));
        }
        // The recipe upgrades' scalars close the walk for the same reason: a checkpoint written
        // before they existed ends at `alpha` or at `loop`, and the model reads its own
        // initialisation for whatever the file does not carry.
        if let Some(recipe) = &self.recipe {
            out.push((recipe, None));
        }
        out
    }

    /// Load model parameters directly into VRAM from a binary checkpoint file.
    ///
    /// The layout is frozen: little-endian f32, `embed`, per layer `attn_norm, w_qkv, w_o,
    /// mlp_norm, w_gate_up, w_down`, then `final_norm`, `lm_head` and the optional `alpha`
    /// tail. A file longer than the model is accepted and its tail is ignored, so a
    /// checkpoint written before depth mixing existed still loads; a shorter one is an
    /// error, and the message carries both counts and the cause to look at.
    ///
    /// The head slot is still read when the token table is tied. It is then rebuilt from the
    /// embedding (see the end of this function), so a tied run does not depend on the head the
    /// file happens to carry, and the layout stays the one every existing checkpoint has.
    pub fn load_checkpoint(
        &mut self,
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        path: &std::path::Path,
    ) -> Result<()> {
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

        let params = self.weights_in_save_order();
        // Three optional tails have existed: the depth-mixing scalars (added with that
        // mechanism), the loop's scalars (added with the loop) and the recipe upgrades' scalars
        // (added with those flags). A file that ends exactly on one of the boundaries is an older
        // checkpoint of the same architecture and keeps its initialisation for whatever is
        // missing; anything shorter is a different model, which `read_param` names.
        let total: usize = params.iter().map(|(p, _)| p.elements).sum();
        let loop_len = self.loop_gates.as_ref().map_or(0, |g| g.elements);
        let recipe_len = self.recipe.as_ref().map_or(0, |r| r.elements);
        let alpha_len = self.alpha.elements;
        let ends = [
            total - loop_len - recipe_len - alpha_len,
            total - loop_len - recipe_len,
            total - recipe_len,
        ];
        for (param, _) in params.iter() {
            if let Err(err) = read_param(&param.val) {
                if ends.contains(&floats.len()) {
                    break;
                }
                return Err(err);
            }
        }
        if floats.len() != total && !ends.contains(&floats.len()) {
            anyhow::bail!(
                "Checkpoint {} holds {} f32 values while this model has {total}: the file is longer                  than the model it is being read into",
                path.display(),
                floats.len()
            );
        }
        // A looped run cannot be resumed dense: the scalars are initialised, the graph applies the
        // block `T` times and the checkpoint's own loop is what the sidecar describes. The
        // trainer refuses a resume whose sidecar disagrees; here the silent case — a file with no
        // loop scalars loaded into a looped model — is named.
        if self.loop_gates.is_some() && floats.len() < total {
            println!(
                "  ⚠️  {} has no loop scalars: the loop's gates and the injection weight start at                  their recipe values (w = 0.99, gates = 0.5) and were never trained",
                path.display()
            );
        }
        // Same silent case for the recipe upgrades: an old file loaded into a flag-on model
        // starts the shortcut, the residual and the trained softcap at their identity values.
        if self.recipe.is_some() && floats.len() < total {
            println!(
                "  ⚠️  {} has no recipe scalars: the x0 shortcut and the value residual start at                  their identity values (l0 = 1, l1 = 0, lv = 1) and were never trained",
                path.display()
            );
        }

        // Weight tying: the head slot was read above like every other tensor, and is now replaced
        // by the transpose of the master. Rebuilding beats trusting the file, because "the head is
        // the embedding" is the one invariant the whole training run leans on: a head that is one
        // update stale, hand-edited, or carried over from an untied run would answer the forward
        // while the embedding is what the next update moves. The rebuild is submitted here, so it
        // is ordered before anything the caller records next.
        if self.global_bind_groups.tie_refresh.is_some() {
            let mut encoder = engine.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Tied LM Head Load"),
            });
            self.refresh_tied_head(kernels, &mut encoder);
            engine.queue.submit(std::iter::once(encoder.finish()));
        }

        println!("  💾 Checkpoint successfully loaded into VRAM from: {}", path.display());
        Ok(())
    }
}
