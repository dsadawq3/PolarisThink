use super::{Trainer, SINK_EVERY_STEPS};
use anyhow::Result;
use colored::*;
use std::fs;
use wgpu::CommandEncoderDescriptor;

impl<'a> Trainer<'a> {
    pub async fn train_loop(&mut self) -> Result<()> {
        println!("{}", "🚀 Initializing PolarisThink Actor-Critic Training Engine on RX 580...".green().bold());
        self.telemetry.print_table_header();

        if !self.args.checkpoint_dir.exists() {
            fs::create_dir_all(&self.args.checkpoint_dir)?;
        }

        self.micro_profile();

        for step in 1..=self.args.max_steps {
            let lr = self.get_lr(step);

            // 1. Fetch next training batch and upload directly to model's pre-bound VRAM buffers
            let (inputs, targets) = self.dataloader.next_batch();
            self.engine.write_u32_buffer(&self.model.input_buf, &inputs);
            self.engine.write_u32_buffer(&self.model.target_buf, &targets);

            let profiling = self.args.profile_step == Some(step) && self.kernels.enable_profiler(self.engine);

            // 2. Build GPU command buffer for Forward, Backward and AdamW step
            let mut encoder = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Polaris Training Step Encoder"),
            });

            // Forward + Backward Pass with ZERO CPU allocations
            self.model.forward_backward(
                self.kernels,
                &mut encoder,
            );

            // Optimizer Step directly on GPU using pre-baked AdamW bind groups
            self.model.step_optimizer(
                self.engine,
                self.kernels,
                &mut encoder,
                lr,
                self.args.weight_decay,
                self.args.max_grad_norm,
                self.muon_lr(lr),
                step,
            );

            if profiling {
                self.kernels.resolve_profiler(&mut encoder);
            }

            // Submit pre-baked command stream to AMD Vulkan Queue
            self.engine.queue.submit(std::iter::once(encoder.finish()));

            // wgpu keeps roughly 100+ MB of submitted work alive per step until the device is
            // actually waited on, and Submit/Maintain::Poll is not enough. With sparse
            // --log-every nothing else drains it, so host commit grows until the machine dies.
            // Waiting every few steps bounds it while the GPU stays the bottleneck.
            if step % SINK_EVERY_STEPS == 0 {
                self.engine.device.poll(wgpu::Maintain::Wait);
            }

            if profiling {
                self.print_profile(step);
            }

            // Asynchronous Telemetry: ONLY stall GPU pipeline when logging is requested!
            let should_log = step % self.args.log_every == 0 || step == 1 || step == self.args.max_steps;
            if should_log {
                let loss_vec = self.engine.read_buffer(&self.model.loss_scalar).await?;
                let loss = loss_vec.first().copied().unwrap_or(0.0);
                let vram_mb = self.engine.allocated_vram_mb();
                self.telemetry.log_step(step, self.args.max_steps, loss, lr, vram_mb);
            }

            // 2b. Held-out evaluation on a frozen batch set
            if self.args.eval_every > 0
                && !self.args.eval_data.is_empty()
                && (step % self.args.eval_every == 0 || step == self.args.max_steps)
            {
                let eval_loss = self.eval_heldout().await?;
                println!("  📏 EVAL step={} held_out_loss={:.5}", step, eval_loss);
            }

            // 3. Online Rollout Probing & Lexical Critic Error Feedback Loop
            if self.critic.is_some() && step % self.args.probe_every == 0 {
                self.run_online_probe(step).await?;
            }

            // 4. Checkpointing & Benchmark Suite
            if step % self.args.save_every == 0 || step == self.args.max_steps {
                let ckpt_path = self.args.checkpoint_dir.join(format!("polaris_model_step_{}.bin", step));
                self.save_checkpoint(&ckpt_path).await?;

                if self.critic.is_some() {
                    self.run_checkpoint_benchmark(step).await?;
                }
            }
        }

        println!();
        println!("{}", "✨ Training Loop Successfully Completed!".green().bold());
        Ok(())
    }
}
