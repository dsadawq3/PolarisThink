//! The looped model's telemetry row: the gates of every pass and the loss at every pass's
//! output.
//!
//! The recipe is explicit that the LM loss does not reveal gate collapse while it happens, so a
//! run that logs only the loss cannot tell `T = 4` from `T = 1` in progress. Everything here is
//! read on the steps that are about to be logged, from buffers the forward already wrote:
//!
//! - the loop scalars themselves (`loop_gates.val`, a handful of floats), turned into the
//!   probabilities `sigmoid` gives, per block and per pass;
//! - `pass_loss_scalar[p]`, the cross-entropy of pass `p`'s own output of the last block, which
//!   the probe at the end of `forward_backward_accum` wrote when `pass_loss_probe` was set.
//!
//! The probe's scalars are summed over the accum micro-batches of the step, exactly like
//! `loss_scalar`, so the reported value divides by the same `accum`.

use super::Trainer;
use crate::telemetry::{LoopGateRow, LoopMetrics};
use anyhow::Result;

impl<'a> Trainer<'a> {
    /// The loop's row for the step that is about to be logged, or `None` for a dense model.
    pub(crate) async fn read_loop_metrics(&self, accum: usize) -> Result<Option<LoopMetrics>> {
        let spec = self.model.config.loop_spec();
        if !spec.enabled() {
            return Ok(None);
        }
        let gates = self.model.loop_gates.as_ref().expect("a looped model owns its scalars");
        let values = self.engine.read_buffer(&gates.val).await?;
        let sigmoid = |i: Option<usize>| -> f32 {
            i.and_then(|i| values.get(i))
                .map(|&logit| crate::nn::loop_sigmoid(logit))
                .unwrap_or(1.0)
        };
        let w = sigmoid(self.model.config.loop_inject_index());

        let layer_gates: Vec<Vec<LoopGateRow>> = (0..self.model.config.num_layers)
            .map(|l| {
                (1..=spec.passes())
                    .map(|pass| LoopGateRow {
                        w,
                        alpha_attn: sigmoid(self.model.config.loop_attn_index(l, pass)),
                        alpha_ff: sigmoid(self.model.config.loop_ff_index(l, pass)),
                    })
                    .collect()
            })
            .collect();
        // The last block's passes are the ones whose output the model actually answers with.
        let gates_row = layer_gates.last().cloned().unwrap_or_default();

        let mut pass_loss = Vec::with_capacity(self.model.pass_loss_scalar.len());
        for scalar in &self.model.pass_loss_scalar {
            let v = self.engine.read_buffer(scalar).await?;
            pass_loss.push(v.first().copied().unwrap_or(0.0) / accum.max(1) as f32);
        }

        let min_gate = layer_gates
            .iter()
            .flatten()
            .flat_map(|g| [g.alpha_attn, g.alpha_ff])
            .chain(std::iter::once(w))
            .fold(f32::INFINITY, f32::min);

        Ok(Some(LoopMetrics { passes: spec.passes(), gates: gates_row, layer_gates, pass_loss, min_gate }))
    }
}
