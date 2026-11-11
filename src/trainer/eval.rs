use super::Trainer;
use anyhow::Result;
use wgpu::CommandEncoderDescriptor;

impl<'a> Trainer<'a> {
    /// Mean held-out loss over the frozen eval batches. `loss_only` runs the forward pass and
    /// the fused cross-entropy but skips the backward: half the GPU work per batch, and the
    /// gradient buffers stay untouched, so an evaluation can never pollute the next step.
    pub(crate) async fn eval_heldout(&mut self) -> Result<f32> {
        let mut total = 0.0f64;
        for (inputs, targets) in &self.args.eval_data {
            self.engine.write_u32_buffer(&self.model.input_buf, inputs);
            self.engine.write_u32_buffer(&self.model.target_buf, targets);
            let mut encoder = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Held-out Eval"),
            });
            self.model.loss_only(self.kernels, &mut encoder);
            self.engine.queue.submit(std::iter::once(encoder.finish()));
            let loss = self.engine.read_buffer(&self.model.loss_scalar).await?;
            total += loss.first().copied().unwrap_or(0.0) as f64;
        }
        Ok((total / self.args.eval_data.len().max(1) as f64) as f32)
    }
}
