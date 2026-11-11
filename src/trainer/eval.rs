use super::Trainer;
use anyhow::Result;
use wgpu::CommandEncoderDescriptor;

impl<'a> Trainer<'a> {
    /// Mean held-out loss over the frozen eval batches. Only the forward pass matters here:
    /// the gradients it produces are never applied and are cleared by the next train step.
    pub(crate) async fn eval_heldout(&mut self) -> Result<f32> {
        let mut total = 0.0f64;
        for (inputs, targets) in &self.args.eval_data {
            self.engine.write_u32_buffer(&self.model.input_buf, inputs);
            self.engine.write_u32_buffer(&self.model.target_buf, targets);
            let mut encoder = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Held-out Eval"),
            });
            self.model.forward_backward(self.kernels, &mut encoder);
            self.engine.queue.submit(std::iter::once(encoder.finish()));
            let loss = self.engine.read_buffer(&self.model.loss_scalar).await?;
            total += loss.first().copied().unwrap_or(0.0) as f64;
        }
        Ok((total / self.args.eval_data.len().max(1) as f64) as f32)
    }
}
