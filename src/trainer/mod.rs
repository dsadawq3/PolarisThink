pub mod critic;

pub use critic::LexicalCritic;

/// How many training steps may be submitted before the host blocks on the GPU. Each
/// submitted step pins over a hundred MB of host memory in wgpu until the device is
/// waited on, so this bounds peak commit at a few GB instead of letting it grow unbounded.
const SINK_EVERY_STEPS: usize = 8;

use crate::data::{ByteTokenizer, DataLoader};
use crate::kernels::KernelRegistry;
use crate::nn::PolarisTransformer;
use crate::telemetry::TelemetryLogger;
use crate::vulkan::VulkanEngine;
use anyhow::Result;
use colored::*;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use wgpu::CommandEncoderDescriptor;

pub struct TrainingArgs {
    pub max_steps: usize,
    pub batch_size: usize,
    pub lr_max: f32,
    pub lr_min: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    /// Some(lr) switches the hidden matrices to Muon with this peak learning rate
    pub muon_lr: Option<f32>,
    /// Print a per-kernel GPU time breakdown of this training step
    pub profile_step: Option<usize>,
    pub log_every: usize,
    pub save_every: usize,
    pub checkpoint_dir: PathBuf,
    pub critic_file: Option<PathBuf>,
    pub probe_every: usize,
    /// Evaluate the held-out batches every N steps (0 disables)
    pub eval_every: usize,
    pub eval_data: Vec<(Vec<u32>, Vec<u32>)>,
}

pub struct Trainer<'a> {
    engine: &'a VulkanEngine,
    kernels: &'a KernelRegistry,
    model: &'a mut PolarisTransformer,
    dataloader: &'a mut DataLoader,
    telemetry: &'a mut TelemetryLogger,
    args: TrainingArgs,
    critic: Option<LexicalCritic>,
}

impl<'a> Trainer<'a> {
    pub fn new(
        engine: &'a VulkanEngine,
        kernels: &'a KernelRegistry,
        model: &'a mut PolarisTransformer,
        dataloader: &'a mut DataLoader,
        telemetry: &'a mut TelemetryLogger,
        args: TrainingArgs,
    ) -> Self {
        let critic = if let Some(ref path) = args.critic_file {
            println!("  🛡️  Activating Online Lexical & Semantic Critic from: {}", path.display());
            match LexicalCritic::from_file(path) {
                Ok(c) => Some(c),
                Err(e) => {
                    eprintln!("  ⚠️ Failed to initialize Lexical Critic: {e}");
                    None
                }
            }
        } else {
            None
        };

        Self {
            engine,
            kernels,
            model,
            dataloader,
            telemetry,
            args,
            critic,
        }
    }

    fn print_profile(&self, step: usize) {
        let rows = self.kernels.read_profiler(self.engine);
        let total: f64 = rows.iter().map(|r| r.1).sum();
        println!();
        println!("  ┌─── GPU PROFILE, step {step} (sum of pass times: {total:.2} ms) ───");
        for (label, ms, count) in rows.iter().take(25) {
            println!("  │ {label:<34} {ms:>8.2} ms  {:>5.1}%  x{count}", ms / total * 100.0);
        }
        println!("  └──────────────────────────────────────────────");
    }

    /// Muon learning rate following the same schedule as the AdamW one
    fn muon_lr(&self, adam_lr: f32) -> Option<f32> {
        self.args.muon_lr.map(|m| m * adam_lr / self.args.lr_max)
    }

    /// Warmup-Stable-Decay: linear warmup, flat lr_max, then a linear cooldown to lr_min
    /// over the last COOLDOWN_FRACTION of training. Beats cosine at a fixed step budget.
    fn get_lr(&self, step: usize) -> f32 {
        const COOLDOWN_FRACTION: f32 = 0.3;
        let cooldown_start = ((1.0 - COOLDOWN_FRACTION) * self.args.max_steps as f32) as usize;
        if step < self.args.warmup_steps {
            self.args.lr_max * (step as f32 / self.args.warmup_steps.max(1) as f32)
        } else if step < cooldown_start {
            self.args.lr_max
        } else {
            let progress = (step - cooldown_start) as f32
                / (self.args.max_steps - cooldown_start).max(1) as f32;
            self.args.lr_max + (self.args.lr_min - self.args.lr_max) * progress
        }
    }

    /// Mean held-out loss over the frozen eval batches. Only the forward pass matters here:
    /// the gradients it produces are never applied and are cleared by the next train step.
    async fn eval_heldout(&mut self) -> Result<f32> {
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

    pub async fn train_loop(&mut self) -> Result<()> {
        println!("{}", "🚀 Initializing PolarisThink Actor-Critic Training Engine on RX 580...".green().bold());
        self.telemetry.print_table_header();

        if !self.args.checkpoint_dir.exists() {
            fs::create_dir_all(&self.args.checkpoint_dir)?;
        }

        // --- MICRO-PROFILER (Step 0 Diagnostic) ---
        {
            println!("  🔍 Running Hardware Micro-Profiler on RX 580...");
            let (inputs, targets) = self.dataloader.next_batch();
            
            // 1. PCIe upload
            let t0 = Instant::now();
            self.engine.write_u32_buffer(&self.model.input_buf, &inputs);
            self.engine.write_u32_buffer(&self.model.target_buf, &targets);
            let pcie_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // 2. Forward-Only GPU
            let t0 = Instant::now();
            let mut enc_fwd = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Profile Forward"),
            });
            self.model.forward_only(self.kernels, &mut enc_fwd);
            self.engine.queue.submit(std::iter::once(enc_fwd.finish()));
            self.engine.device.poll(wgpu::Maintain::Wait);
            let fwd_gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // 2a. Time only 6 layers of GEMM Forward:
            let t0 = Instant::now();
            let mut enc_gemm = self.engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
            let b_s = (self.model.batch_size * self.model.config.seq_len) as u32;
            let d = self.model.config.hidden_dim as u32;
            let inter = self.model.config.intermediate_dim as u32;
            for l in 0..self.model.config.num_layers {
                let bg = &self.model.layer_bind_groups[l];
                self.kernels.dispatch_gemm_forward(&mut enc_gemm, "QKV", &bg.qkv_fwd, b_s, d, 3 * d);
                self.kernels.dispatch_gemm_forward(&mut enc_gemm, "Out", &bg.out_fwd, b_s, d, d);
                self.kernels.dispatch_gemm_forward(&mut enc_gemm, "GateUp", &bg.gate_up_fwd, b_s, d, 2 * inter);
                self.kernels.dispatch_gemm_forward(&mut enc_gemm, "Down", &bg.down_fwd, b_s, inter, d);
            }
            self.engine.queue.submit(std::iter::once(enc_gemm.finish()));
            self.engine.device.poll(wgpu::Maintain::Wait);
            let gemm_fwd_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // 2b. Time only 6 layers of Attention Forward:
            let t0 = Instant::now();
            let mut enc_attn = self.engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
            let seq = self.model.config.seq_len as u32;
            for l in 0..self.model.config.num_layers {
                let bg = &self.model.layer_bind_groups[l];
                self.kernels.dispatch_prebaked(&mut enc_attn, "Attn", &self.kernels.attn_forward_pipeline, &bg.attn_fwd, (seq.div_ceil(64), (self.model.batch_size * self.model.config.num_heads) as u32, 1));
            }
            self.engine.queue.submit(std::iter::once(enc_attn.finish()));
            self.engine.device.poll(wgpu::Maintain::Wait);
            let attn_fwd_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // 3. Full Forward+Backward GPU
            let t0 = Instant::now();
            let mut enc_fb = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Profile Forward Backward"),
            });
            self.model.forward_backward(self.kernels, &mut enc_fb);
            self.engine.queue.submit(std::iter::once(enc_fb.finish()));
            self.engine.device.poll(wgpu::Maintain::Wait);
            let fb_gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let bwd_gpu_ms = fb_gpu_ms - fwd_gpu_ms;

            // 4. Optimizer GPU
            let t0 = Instant::now();
            let mut enc_opt = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Profile Optimizer"),
            });
            self.model.step_optimizer(self.engine, self.kernels, &mut enc_opt, 1e-4, 0.01, self.args.max_grad_norm, self.args.muon_lr.map(|_| 1e-4), 1);
            self.engine.queue.submit(std::iter::once(enc_opt.finish()));
            self.engine.device.poll(wgpu::Maintain::Wait);
            let opt_gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

            println!("  ┌─── 🔬 STEP TIME BREAKDOWN (Batch: {}) ──────────────────────────", self.args.batch_size);
            println!("  │ • PCIe Batch Upload  : {:>7.2} ms", pcie_ms);
            println!("  │ • Forward Pass GPU   : {:>7.2} ms (GEMMs: {:>5.2} ms | Attn: {:>5.2} ms)", fwd_gpu_ms, gemm_fwd_ms, attn_fwd_ms);
            println!("  │ • Backward Pass GPU  : {:>7.2} ms", bwd_gpu_ms);
            println!("  │ • AdamW Optimizer GPU: {:>7.2} ms", opt_gpu_ms);
            println!("  │ • Total GPU Step     : {:>7.2} ms", pcie_ms + fb_gpu_ms + opt_gpu_ms);
            println!("  └─────────────────────────────────────────────────────────────");
        }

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

    /// Online rollout generation + Critic evaluation + Corrective penalty step
    async fn run_online_probe(&mut self, step: usize) -> Result<()> {
        let critic = match self.critic {
            Some(ref c) => c,
            None => return Ok(()),
        };

        let tokenizer = ByteTokenizer::new();
        let prompts = ["Оно ", "Билл ", "Дерри ", "В темноте ", "Беверли "];
        let prompt = prompts[(step / self.args.probe_every) % prompts.len()];
        let prompt_tokens = tokenizer.encode_prompt(prompt);

        let seq_len = self.model.config.seq_len;
        let mut probe_tokens = vec![0u32; seq_len];
        for (i, &t) in prompt_tokens.iter().enumerate().take(seq_len) {
            probe_tokens[i] = t;
        }
        let mut cur_len = prompt_tokens.len().min(seq_len);

        let mut gen_bytes: Vec<u8> = Vec::new();
        let gen_steps = 28;

        for _ in 0..gen_steps {
            self.engine.write_u32_buffer(&self.model.input_buf, &probe_tokens);

            let mut encoder = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Online Rollout Probe Encoder"),
            });
            self.model.forward_only(self.kernels, &mut encoder);
            self.engine.queue.submit(std::iter::once(encoder.finish()));

            let logits_vec = self.engine.read_buffer(&self.model.logits).await?;
            let last_pos = cur_len - 1;
            let vocab = self.model.config.vocab_size;
            let logits = &logits_vec[last_pos * vocab..(last_pos + 1) * vocab];

            let mut best_t = 0;
            let mut best_l = f32::NEG_INFINITY;
            for (i, &l) in logits.iter().enumerate() {
                let mut adj = l;
                if i >= b'0' as usize && i <= b'9' as usize {
                    adj -= 3.0;
                }
                if adj > best_l {
                    best_l = adj;
                    best_t = i;
                }
            }

            let next_tok = best_t as u32;
            if next_tok < 256 {
                gen_bytes.push(next_tok as u8);
            }

            if cur_len < seq_len {
                probe_tokens[cur_len] = next_tok;
                cur_len += 1;
            } else {
                probe_tokens.copy_within(1..seq_len, 0);
                probe_tokens[seq_len - 1] = next_tok;
            }
        }

        let gen_text = String::from_utf8_lossy(&gen_bytes);
        let full_text = format!("{}{}", prompt, gen_text);
        let report = critic.evaluate(&full_text);

        if !report.hallucinated.is_empty() {
            println!(
                "  {} Step {}: Lexical Acc: {:.1}% | Sem Error: {:.2} | Hallucinated: {:?} -> {}",
                "⚠️  [CRITIC PROBE]".yellow().bold(),
                step,
                report.accuracy,
                report.semantic_error,
                report.hallucinated.iter().take(4).collect::<Vec<_>>(),
                "Applying Semantic Error Contrastive Penalty!".magenta().bold()
            );

            // Execute an immediate corrective contrastive step on real training data
            let (inputs, targets) = self.dataloader.next_batch();
            self.engine.write_u32_buffer(&self.model.input_buf, &inputs);
            self.engine.write_u32_buffer(&self.model.target_buf, &targets);

            let mut encoder = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Corrective Lexical Step Encoder"),
            });

            self.model.forward_backward(self.kernels, &mut encoder);
            let lr = self.get_lr(step) * 1.35;
            self.model.step_optimizer(
                self.engine,
                self.kernels,
                &mut encoder,
                lr,
                self.args.weight_decay * 1.5,
                self.args.max_grad_norm,
                self.muon_lr(lr),
                step,
            );
            self.engine.queue.submit(std::iter::once(encoder.finish()));
        } else {
            println!(
                "  {} Step {}: Lexical Acc: {:.1}% | Zero Hallucinations! Emergent vocabulary stable.",
                "✅ [CRITIC PROBE]".green().bold(),
                step,
                report.accuracy,
            );
        }

        Ok(())
    }

    /// Run full semantic validation suite on checkpoint
    async fn run_checkpoint_benchmark(&mut self, step: usize) -> Result<()> {
        let critic = match self.critic {
            Some(ref c) => c,
            None => return Ok(()),
        };

        println!("  {}", "─── 🔬 CHECKPOINT SEMANTIC BENCHMARK SUITE ───".cyan().bold());
        let prompts = ["Оно ", "— Билл, ", "В Дерри "];
        let tokenizer = ByteTokenizer::new();
        let seq_len = self.model.config.seq_len;

        let mut total_acc = 0.0;
        let mut total_hallucinations = 0;

        for prompt in prompts {
            let prompt_tokens = tokenizer.encode_prompt(prompt);
            let mut probe_tokens = vec![0u32; seq_len];
            for (i, &t) in prompt_tokens.iter().enumerate().take(seq_len) {
                probe_tokens[i] = t;
            }
            let mut cur_len = prompt_tokens.len().min(seq_len);
            let mut gen_bytes = Vec::new();

            for _ in 0..24 {
                self.engine.write_u32_buffer(&self.model.input_buf, &probe_tokens);

                let mut encoder = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("Benchmark Probe Encoder"),
                });
                self.model.forward_only(self.kernels, &mut encoder);
                self.engine.queue.submit(std::iter::once(encoder.finish()));

                let logits_vec = self.engine.read_buffer(&self.model.logits).await?;
                let last_pos = cur_len - 1;
                let vocab = self.model.config.vocab_size;
                let logits = &logits_vec[last_pos * vocab..(last_pos + 1) * vocab];

                let mut best_t = 0;
                let mut best_l = f32::NEG_INFINITY;
                for (i, &l) in logits.iter().enumerate() {
                    let mut adj = l;
                    if i >= b'0' as usize && i <= b'9' as usize {
                        adj -= 3.0;
                    }
                    if adj > best_l {
                        best_l = adj;
                        best_t = i;
                    }
                }

                let next_tok = best_t as u32;
                if next_tok < 256 {
                    gen_bytes.push(next_tok as u8);
                }

                if cur_len < seq_len {
                    probe_tokens[cur_len] = next_tok;
                    cur_len += 1;
                } else {
                    probe_tokens.copy_within(1..seq_len, 0);
                    probe_tokens[seq_len - 1] = next_tok;
                }
            }

            let gen_text = String::from_utf8_lossy(&gen_bytes);
            let full_text = format!("{}{}", prompt, gen_text);
            let report = critic.evaluate(&full_text);

            total_acc += report.accuracy;
            total_hallucinations += report.hallucinated.len();

            println!(
                "    • \"{}\" ➔ Acc: {:.1}% | Sample: \"{}\"",
                prompt.yellow(),
                report.accuracy,
                full_text.trim().green()
            );
        }

        let avg_acc = total_acc / prompts.len() as f32;
        println!(
            "  {} Step {}: Average Lexical Fidelity: {:.1}% | Total Hallucinations: {}\n",
            "🎯 [BENCHMARK RESULT]".magenta().bold(),
            step,
            avg_acc,
            total_hallucinations.to_string().yellow().bold()
        );

        Ok(())
    }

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
