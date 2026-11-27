use super::Trainer;
use crate::data::Tokenizer;
use anyhow::Result;
use colored::*;
use std::ops::RangeInclusive;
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
/// How hard the probe pushes down the digit ids of a byte tokenizer. Enough to lose to any
/// plausible letter, small enough that a real word still wins when the head is confident.
const DIGIT_PENALTY: f32 = 3.0;

/// The logit range the greedy probe demotes before taking its argmax, or `None` when the
/// tokenizer gives no such range.
///
/// The penalty is for page numbers and footnote markers, which is what a half-trained head
/// reaches for first on an e-book corpus. It only makes sense where an id *is* a byte: under
/// `ByteTokenizer` the digits are exactly the contiguous ids 48..=57.
///
/// Under `BpeTokenizer` ids 48..=57 are whatever the learned table put there. In the shipped
/// `bpe_assets_1024.json` they are the letters M..V and the real digits live at ids 19..=28, so an
/// id-level penalty would demote ten capital letters and leave every digit untouched — it would
/// corrupt the probe instead of steadying it. BPE digit ids are not a known contiguous range, and
/// finding them would mean decoding each piece back to text. So BPE gets no penalty: this probe is
/// a smoke test that prints whether the head still emits lexicon words, not a benchmark.
fn digit_penalty_range(tokenizer: &Tokenizer) -> Option<RangeInclusive<usize>> {
    match tokenizer {
        Tokenizer::Byte(_) => Some(b'0' as usize..=b'9' as usize),
        // A word vocabulary has no contiguous digit run either; the penalty is a probe-time
        // smoke signal, not a benchmark.
        Tokenizer::Bpe(_) | Tokenizer::Word(_) => None,
    }
}

/// Greedy pick over one row of logits, demoting `digit_penalty` before comparing. First maximum
/// wins ties, as the inline loop always did. Split out from `probe_generate` so the penalty can
/// be tested on a fixed logit row without a GPU.
fn argmax_with_digit_penalty(
    logits: &[f32],
    digit_penalty: Option<&RangeInclusive<usize>>,
) -> usize {
    let mut best_t = 0;
    let mut best_l = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        let mut adj = l;
        if digit_penalty.is_some_and(|range| range.contains(&i)) {
            adj -= DIGIT_PENALTY;
        }
        if adj > best_l {
            best_l = adj;
            best_t = i;
        }
    }
    best_t
}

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

            // Argmax with a byte-tokenizer digit penalty. Under BPE the range is `None` and the
            // probe takes the plain argmax, because there the digit ids are not 48..=57.
            let digit_penalty = digit_penalty_range(&self.tokenizer);
            let best_t = argmax_with_digit_penalty(logits, digit_penalty.as_ref());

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

/// The penalty helpers are pure, so they are tested here without a device: the probe itself needs
/// the GPU, but "which ids get pushed down" is exactly the part that must not depend on one.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{BpeTokenizer, ByteTokenizer};

    fn bpe_assets() -> BpeTokenizer {
        BpeTokenizer::from_assets_file(concat!(env!("CARGO_MANIFEST_DIR"), "/bpe_assets_1024.json"))
            .expect("bpe_assets_1024.json in the repo root must parse")
    }

    #[test]
    fn digit_penalty_is_the_ascii_digit_range_for_the_byte_tokenizer() {
        let range = digit_penalty_range(&Tokenizer::Byte(ByteTokenizer::new()))
            .expect("the byte tokenizer keeps every digit at its byte value");
        assert_eq!(range, 48..=57);
        for b in b'0'..=b'9' {
            assert!(range.contains(&(b as usize)), "id {b} must be penalized");
        }
        assert!(!range.contains(&(b'/' as usize)));
        assert!(!range.contains(&(b':' as usize)));
    }

    #[test]
    fn digit_penalty_is_absent_for_the_bpe_tokenizer() {
        assert!(
            digit_penalty_range(&Tokenizer::Bpe(bpe_assets())).is_none(),
            "a BPE table has no known digit id range, so the probe must not penalize ids"
        );
    }

    #[test]
    fn digit_penalty_ids_48_to_57_are_letters_in_bpe() {
        let bpe = bpe_assets();
        for id in 48u32..=57 {
            let piece = bpe.decode(&[id]);
            assert!(!piece.is_empty(), "bpe id {id} has no bytes in id_to_bytes");
            assert!(
                !piece.chars().any(|c| c.is_ascii_digit()),
                "bpe id {id} decodes to {piece:?}: penalizing 48..=57 there would demote text"
            );
        }

        // And the digits really are elsewhere, so the old penalty missed all of them: this is the
        // defect, stated as a property of the shipped table rather than of one hardcoded layout.
        let digit_ids: Vec<u32> = (0..bpe.vocab_size as u32)
            .filter(|&id| bpe.decode(&[id]).chars().any(|c| c.is_ascii_digit()))
            .collect();
        assert!(
            !digit_ids.is_empty(),
            "bpe_assets_1024.json encodes no digits at all, so this test proves nothing"
        );
        assert!(
            !digit_ids.iter().any(|id| (48..=57).contains(id)),
            "a digit id landed in 48..=57; the premise of the fix would need rechecking"
        );
    }

    #[test]
    fn digit_penalty_redirects_the_argmax_only_for_the_byte_tokenizer() {
        // A mock head that likes the digit '7' more than the letter 'x'.
        let mut logits = vec![0.0f32; 320];
        logits[b'7' as usize] = 1.0;
        logits[b'x' as usize] = 0.5;

        let byte = digit_penalty_range(&Tokenizer::Byte(ByteTokenizer::new()));
        assert_eq!(
            argmax_with_digit_penalty(&logits, byte.as_ref()),
            b'x' as usize,
            "the byte tokenizer still pushes '7' below 'x'"
        );

        let bpe = digit_penalty_range(&Tokenizer::Bpe(bpe_assets()));
        assert_eq!(
            argmax_with_digit_penalty(&logits, bpe.as_ref()),
            b'7' as usize,
            "under BPE the probe must take the plain argmax"
        );
    }
}
