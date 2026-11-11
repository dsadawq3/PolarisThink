use super::Trainer;
use anyhow::Result;
use colored::*;
use wgpu::CommandEncoderDescriptor;

/// Prompts for the online critic probe. They only have to make the model emit enough Russian
/// text for the lexical check to fire, so this is a smoke probe, not a benchmark: the printed
/// accuracy says "the head still produces words the lexicon knows", nothing more.
const PROBE_PROMPTS: [&str; 5] = ["Оно ", "Билл ", "Дерри ", "В темноте ", "Беверли "];
/// Prompts for the checkpoint suite, same purpose, with a dialogue-style opening so the
/// punctuation handling is exercised too.
const BENCH_PROMPTS: [&str; 3] = ["Оно ", "— Билл, ", "В Дерри "];
/// Greedy tokens generated per prompt by the probe and by the checkpoint suite.
const PROBE_NEW_TOKENS: usize = 28;
const BENCH_NEW_TOKENS: usize = 24;

impl<'a> Trainer<'a> {
    /// Fill the context window with `prompt_tokens`, then greedily extend it and return the
    /// generated ids. Everything goes through `self.tokenizer`, so a BPE checkpoint feeds its
    /// own id space instead of the byte ids it never saw during training.
    async fn probe_generate(&mut self, prompt_tokens: &[u32], new_tokens: usize) -> Result<Vec<u32>> {
        let seq_len = self.model.config.seq_len;
        let vocab = self.tokenizer.vocab_size();
        let mut window = vec![0u32; seq_len];
        let mut cur_len = prompt_tokens.len().min(seq_len);
        window[..cur_len].copy_from_slice(&prompt_tokens[..cur_len]);

        let mut generated = Vec::with_capacity(new_tokens);
        for _ in 0..new_tokens {
            self.engine.write_u32_buffer(&self.model.input_buf, &window);

            let mut encoder = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Critic Probe Encoder"),
            });
            self.model.forward_only(self.kernels, &mut encoder);
            self.engine.queue.submit(std::iter::once(encoder.finish()));

            let logits_vec = self.engine.read_buffer(&self.model.logits).await?;
            let last_pos = cur_len - 1;
            let logits = &logits_vec[last_pos * vocab..(last_pos + 1) * vocab];

            // Argmax with a digit penalty: page numbers and footnote markers are what a
            // half-trained head reaches for first on an e-book corpus. The penalty only
            // matches the byte ids, which is where the byte tokenizer keeps its digits.
            let mut best_t = 0;
            let mut best_l = f32::NEG_INFINITY;
            for (i, &l) in logits.iter().enumerate() {
                let mut adj = l;
                if (b'0' as usize..=b'9' as usize).contains(&i) {
                    adj -= 3.0;
                }
                if adj > best_l {
                    best_l = adj;
                    best_t = i;
                }
            }

            let next_tok = best_t as u32;
            generated.push(next_tok);

            if cur_len < seq_len {
                window[cur_len] = next_tok;
                cur_len += 1;
            } else {
                window.copy_within(1..seq_len, 0);
                window[seq_len - 1] = next_tok;
            }
        }

        Ok(generated)
    }

    /// Online rollout generation + Critic evaluation + corrective penalty step
    pub(crate) async fn run_online_probe(&mut self, step: usize) -> Result<()> {
        if self.critic.is_none() {
            return Ok(());
        }

        let prompt = PROBE_PROMPTS[(step / self.args.probe_every.max(1)) % PROBE_PROMPTS.len()];
        let prompt_tokens = self.tokenizer.encode_prompt(prompt);
        let generated = self.probe_generate(&prompt_tokens, PROBE_NEW_TOKENS).await?;
        let full_text = format!("{}{}", prompt, self.tokenizer.decode(&generated));
        let report = match self.critic {
            Some(ref c) => c.evaluate(&full_text),
            None => return Ok(()),
        };

        if report.hallucinated.is_empty() {
            println!(
                "  {} Step {}: Lexical Acc: {:.1}% | Zero Hallucinations! Emergent vocabulary stable.",
                "✅ [CRITIC PROBE]".green().bold(),
                step,
                report.accuracy,
            );
            return Ok(());
        }

        println!(
            "  {} Step {}: Lexical Acc: {:.1}% | Sem Error: {:.2} | Hallucinated: {:?} -> {}",
            "⚠️  [CRITIC PROBE]".yellow().bold(),
            step,
            report.accuracy,
            report.semantic_error,
            report.hallucinated.iter().take(4).collect::<Vec<_>>(),
            "Applying Semantic Error Contrastive Penalty!".magenta().bold()
        );

        // Execute an immediate corrective contrastive step on real training data. Only a real
        // hallucination report earns this: a probe that generated clean text must not move
        // the weights at 1.35x the current learning rate.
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

        Ok(())
    }

    /// Run full semantic validation suite on checkpoint
    pub(crate) async fn run_checkpoint_benchmark(&mut self, step: usize) -> Result<()> {
        if self.critic.is_none() {
            return Ok(());
        }

        println!("  {}", "─── 🔬 CHECKPOINT SEMANTIC BENCHMARK SUITE ───".cyan().bold());

        let mut total_acc = 0.0;
        let mut total_hallucinations = 0;

        for prompt in BENCH_PROMPTS {
            let prompt_tokens = self.tokenizer.encode_prompt(prompt);
            let generated = self.probe_generate(&prompt_tokens, BENCH_NEW_TOKENS).await?;
            let full_text = format!("{}{}", prompt, self.tokenizer.decode(&generated));
            let report = match self.critic {
                Some(ref c) => c.evaluate(&full_text),
                None => return Ok(()),
            };

            total_acc += report.accuracy;
            total_hallucinations += report.hallucinated.len();

            println!(
                "    • \"{}\" ➔ Acc: {:.1}% | Sample: \"{}\"",
                prompt.yellow(),
                report.accuracy,
                full_text.trim().green()
            );
        }

        let avg_acc = total_acc / BENCH_PROMPTS.len() as f32;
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
