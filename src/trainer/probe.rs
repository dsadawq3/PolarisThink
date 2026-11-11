use super::Trainer;
use crate::data::ByteTokenizer;
use anyhow::Result;
use colored::*;
use wgpu::CommandEncoderDescriptor;

impl<'a> Trainer<'a> {
    /// Online rollout generation + Critic evaluation + Corrective penalty step
    pub(crate) async fn run_online_probe(&mut self, step: usize) -> Result<()> {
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
    pub(crate) async fn run_checkpoint_benchmark(&mut self, step: usize) -> Result<()> {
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
}
