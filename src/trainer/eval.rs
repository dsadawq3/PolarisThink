use super::Trainer;
use anyhow::Result;
use wgpu::CommandEncoderDescriptor;

// `trainer/mod.rs` belongs to the observability agent this round, so the module is declared
// here and reached as `self::accuracy`. Wiring step for the parent: add `mod accuracy;` (and
// `pub use accuracy::{score, Accuracy};`) to `src/trainer/mod.rs`, delete the two lines below,
// and change the import to `use super::accuracy::{score, Accuracy};`.
#[path = "accuracy.rs"]
mod accuracy;
use self::accuracy::{score, Accuracy};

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

    /// Answer accuracy over the frozen held-out batches, the same batches and the same
    /// `loss_only` forward `eval_heldout` uses: the difference is that this reads the logits
    /// back instead of the loss scalar, and counts which positions the argmax gets right.
    ///
    /// `answer_span` is the pair `task.json` records, in position coordinates of one sequence.
    /// Reading the full logits buffer is the price of knowing *which* answers are right: a loss
    /// readback is four bytes, this is `batch * seq_len * vocab` floats per batch, so it runs on
    /// the evaluation cadence and never per step.
    pub(crate) async fn eval_accuracy(&mut self, answer_span: (usize, usize)) -> Result<Accuracy> {
        let engine = self.engine;
        let kernels = self.kernels;
        let model = &mut *self.model;
        accuracy_over(engine, kernels, model, &self.args.eval_data, answer_span).await
    }

    /// The same measurement on an explicit batch set, for a corpus that is not the held-out
    /// one: the anti-shortcut split is scored through here. The caller owns the batches, which
    /// keeps this from reaching into `TrainingArgs` for a field the trainer does not have to
    /// know about.
    ///
    /// Call it from the training loop as
    ///
    /// ```ignore
    /// let anti = std::mem::take(&mut self.args.eval_anti_data);
    /// let acc = self.eval_accuracy_on(&anti, span).await?;
    /// self.args.eval_anti_data = anti;
    /// ```
    ///
    /// Holding `&self.args.eval_anti_data` across the `&mut self` call is a double borrow, and
    /// moving the vector out for the length of the call is the cheap way around it.
    pub(crate) async fn eval_accuracy_on(
        &mut self,
        batches: &[(Vec<u32>, Vec<u32>)],
        answer_span: (usize, usize),
    ) -> Result<Accuracy> {
        let engine = self.engine;
        let kernels = self.kernels;
        let model = &mut *self.model;
        accuracy_over(engine, kernels, model, batches, answer_span).await
    }
}

/// Forward-only pass over `batches`, reading the logits back once per batch and summing the
/// counts. Free of `self` so the caller can hand over a batch set it borrowed from `args`:
/// `Trainer`'s fields are disjoint, and passing them separately is what lets the borrow checker
/// see that.
async fn accuracy_over(
    engine: &crate::vulkan::VulkanEngine,
    kernels: &crate::kernels::KernelRegistry,
    model: &mut crate::nn::PolarisTransformer,
    batches: &[(Vec<u32>, Vec<u32>)],
    answer_span: (usize, usize),
) -> Result<Accuracy> {
    let vocab = model.config.vocab_size;
    let seq_len = model.config.seq_len;
    // The counts are grouped by sequence, so a batch that does not divide by the model's window
    // would report a span over the wrong positions. The trainer builds both from one config, so
    // a mismatch here means the corpus was cut for a different seq_len.
    for (_, targets) in batches {
        if targets.len() % seq_len != 0 {
            anyhow::bail!(
                "eval batch holds {} targets, not a multiple of the model's seq_len ({}): the \
                 corpus and the model disagree about the window, and the answer span would be \
                 scored over the wrong positions",
                targets.len(),
                seq_len
            );
        }
    }
    let mut total = Accuracy::default();
    for (inputs, targets) in batches {
        engine.write_u32_buffer(&model.input_buf, inputs);
        engine.write_u32_buffer(&model.target_buf, targets);
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Accuracy Eval"),
        });
        model.loss_only(kernels, &mut encoder);
        engine.queue.submit(std::iter::once(encoder.finish()));
        let logits = engine.read_buffer(&model.logits).await?;
        total.add(score(&logits, targets, vocab, seq_len, answer_span));
    }
    Ok(total)
}
