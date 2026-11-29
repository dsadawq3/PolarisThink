//! `analyse`: a sequence-level report of a trained checkpoint on a task's three splits.
//!
//! The training log prints one accuracy triple — `train`, `held_out`, `anti` — and nothing else.
//! That triple says whether the model answers, but not *how* it answers: whether it copied the
//! input, how far the true answer was from the argmax, which part of the sequence it gets right,
//! and how long a run of correct predictions it can hold. Those are the questions that separate a
//! model that learned a rule from one that learned the shape of the data, and they cost one
//! forward pass per batch plus the logits readback the trainer already makes.
//!
//! So this command is deliberately not a training loop and not a benchmark. It loads one
//! checkpoint, runs `loss_only` over the task's frozen batches, and prints:
//!
//! - per split: token accuracy, sequence-exact rate, answer accuracy, NLL and perplexity, top-5;
//! - the copy baseline (predict the token just read) and the rank of the true token, which is
//!   what tells "the model knew it" from "the model was close";
//! - accuracy by position, so the rise from "no context yet" to "in-distribution context" is
//!   visible as a curve rather than an average;
//! - the longest correct run per sequence and where the first mistake lands;
//! - a few decoded examples, context tail + target + prediction, with the rank and probability.
//!
//! Everything is computed on the host from the logits buffer, in `f32`, in one pass per row.

use super::generate::{apply_loop, read_sidecar};
use super::task::load_corpus;
use crate::cli::AnalyseArgs;
use crate::data::Tokenizer;
use crate::kernels::KernelRegistry;
use crate::nn::{ModelConfig, PolarisTransformer};
use crate::vulkan::VulkanEngine;
use anyhow::{bail, Context, Result};
use colored::*;
use wgpu::CommandEncoderDescriptor;

/// Token accuracy is printed for position buckets of this many tokens. Thirty-two is the
/// shortest span that still averages out one unlucky token per sequence.
const POSITION_BUCKET: usize = 32;

/// How many trailing tokens of the context an example line prints. Long enough to read as a
/// phrase, short enough that four examples fit a terminal width.
const CONTEXT_TAIL: usize = 12;

/// One row of the logits, scored against its target.
#[derive(Clone, Copy, Debug, Default)]
pub struct RowScore {
    /// Argmax of the row: the token the model would emit.
    pub predicted: u32,
    /// 1-based position of the target when the row is sorted by logit, descending. A correct
    /// prediction has rank 1 by definition; a rank of 4 means three tokens beat the truth.
    pub target_rank: u32,
    /// Softmax probability of the argmax.
    pub prob_predicted: f32,
    /// Softmax probability of the true token.
    pub prob_target: f32,
}

/// Score one row: argmax under the crate-wide "first index wins a tie" rule, the target's rank,
/// and the two softmax probabilities.
///
/// One pass finds the max and the target's logit, a second sums `exp(v - max)`, and the rank is
/// counted in the same pass as the sum because "how many logits beat the target" needs no sorted
/// order. All three probabilities come from the same `sum_exp`, so they are mutually consistent.
pub fn score_row(row: &[f32], target: u32) -> RowScore {
    if row.is_empty() {
        return RowScore::default();
    }
    let target_index = (target as usize).min(row.len() - 1);

    let mut max = f32::NEG_INFINITY;
    let mut best = 0usize;
    for (index, &value) in row.iter().enumerate() {
        if value > max {
            max = value;
            best = index;
        }
    }

    // A row whose maximum is not finite cannot be normalised: a NaN row (a broken hard cut) or an
    // all -inf row (an empty vocabulary slice) is reported as the worst possible rank with zero
    // probability, instead of letting `exp(NaN)` poison the sums below.
    if !max.is_finite() {
        return RowScore {
            predicted: best as u32,
            target_rank: row.len() as u32,
            prob_predicted: 0.0,
            prob_target: 0.0,
        };
    }

    let mut sum_exp = 0.0f32;
    let mut ahead = 0u32;
    let target_logit = row[target_index];
    for &value in row.iter() {
        sum_exp += (value - max).exp();
        if value > target_logit {
            ahead += 1;
        }
    }
    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    let prob_target = if target_logit.is_finite() {
        (target_logit - max).exp() * inv_sum
    } else {
        0.0
    };

    RowScore {
        predicted: best as u32,
        target_rank: ahead + 1,
        // The argmax logit *is* the maximum, so its probability is `exp(0) / sum`.
        prob_predicted: inv_sum,
        prob_target,
    }
}

/// Everything the report prints for one split, accumulated as counts so the per-split numbers are
/// exact sums of the positions that were actually scored.
#[derive(Debug, Default)]
pub struct SplitReport {
    pub name: String,
    pub positions: usize,
    pub correct: usize,
    pub sequences: usize,
    pub sequence_exact: usize,
    pub answer_positions: usize,
    pub answer_correct: usize,
    pub top5: usize,
    /// Log-likelihood in nats, summed over the positions the device scored (see `add_batch`).
    pub nll_sum: f64,
    pub copy_positions: usize,
    pub copy_correct: usize,
    pub prob_predicted_sum: f64,
    pub prob_target_sum: f64,
    pub ranks: Vec<u32>,
    /// `(correct, total)` per position bucket, in sequence order.
    pub position_buckets: Vec<(usize, usize)>,
    /// Sum over sequences of the longest run of consecutive correct predictions.
    pub longest_run_sum: usize,
    /// Sum over sequences of the position of the first wrong prediction, `seq_len` when the
    /// sequence is exact.
    pub first_error_sum: usize,
}

impl SplitReport {
    pub fn new(name: &str, seq_len: usize) -> Self {
        Self {
            name: name.to_string(),
            position_buckets: vec![(0, 0); seq_len.div_ceil(POSITION_BUCKET.max(1))],
            ..Self::default()
        }
    }

    fn rate(hits: usize, total: usize) -> f32 {
        if total == 0 {
            0.0
        } else {
            hits as f32 / total as f32 * 100.0
        }
    }

    pub fn token_percent(&self) -> f32 {
        Self::rate(self.correct, self.positions)
    }

    pub fn exact_percent(&self) -> f32 {
        Self::rate(self.sequence_exact, self.sequences)
    }

    pub fn answer_percent(&self) -> f32 {
        Self::rate(self.answer_correct, self.answer_positions)
    }

    pub fn top5_percent(&self) -> f32 {
        Self::rate(self.top5, self.positions)
    }

    /// What "always predict the token you just read" would score. On a corpus whose targets are
    /// the input shifted by one this is the floor a model has to clear to have learned anything.
    pub fn copy_percent(&self) -> f32 {
        Self::rate(self.copy_correct, self.copy_positions)
    }

    pub fn nll(&self) -> f64 {
        if self.positions == 0 {
            return f64::NAN;
        }
        self.nll_sum / self.positions as f64
    }

    pub fn perplexity(&self) -> f64 {
        self.nll().exp()
    }

    pub fn mean_prob_predicted(&self) -> f32 {
        Self::rate_plain(self.prob_predicted_sum, self.positions)
    }

    pub fn mean_prob_target(&self) -> f32 {
        Self::rate_plain(self.prob_target_sum, self.positions)
    }

    fn rate_plain(sum: f64, total: usize) -> f32 {
        if total == 0 {
            0.0
        } else {
            (sum / total as f64) as f32
        }
    }

    pub fn median_rank(&self) -> u32 {
        if self.ranks.is_empty() {
            return 0;
        }
        let mut sorted = self.ranks.clone();
        sorted.sort_unstable();
        sorted[sorted.len() / 2]
    }

    pub fn mean_longest_run(&self) -> f64 {
        if self.sequences == 0 {
            0.0
        } else {
            self.longest_run_sum as f64 / self.sequences as f64
        }
    }

    pub fn mean_first_error(&self) -> f64 {
        if self.sequences == 0 {
            0.0
        } else {
            self.first_error_sum as f64 / self.sequences as f64
        }
    }

    /// Score one batch. `logits` is `[batch * seq_len, vocab]`, `inputs` and `targets` are the
    /// batch's own arrays, and `answer_span` is in position coordinates.
    ///
    /// `nll` is the batch's mean cross-entropy as the device computed it, in nats per position;
    /// it is weighted by the batch's target count so the split's total is the mean over every
    /// position rather than the mean of per-batch means.
    pub fn add_batch(
        &mut self,
        logits: &[f32],
        inputs: &[u32],
        targets: &[u32],
        vocab: usize,
        seq_len: usize,
        answer_span: (usize, usize),
        nll: f32,
    ) {
        if vocab == 0 || seq_len == 0 || targets.is_empty() {
            return;
        }
        let sequences = targets.len() / seq_len;
        let rows = logits.len() / vocab;
        let answer_start = answer_span.0.min(seq_len);
        let answer_end = answer_span.1.min(seq_len).max(answer_start);

        let mut scored_here = 0usize;
        for sequence in 0..sequences {
            let mut longest_run = 0usize;
            let mut run = 0usize;
            let mut first_error = seq_len;

            for position in 0..seq_len {
                let index = sequence * seq_len + position;
                if index >= rows || index >= targets.len() {
                    // A short readback is scored as far as it goes: the position is not counted
                    // at all, so the split's rates keep the same denominator as its counts.
                    break;
                }
                let target = targets[index];
                if target as usize >= vocab {
                    continue;
                }
                let row = &logits[index * vocab..(index + 1) * vocab];
                let score = score_row(row, target);
                let correct = score.predicted == target;

                self.positions += 1;
                scored_here += 1;
                self.ranks.push(score.target_rank);
                self.prob_predicted_sum += score.prob_predicted as f64;
                self.prob_target_sum += score.prob_target as f64;
                if score.target_rank <= 5 {
                    self.top5 += 1;
                }
                if correct {
                    self.correct += 1;
                    run += 1;
                    longest_run = longest_run.max(run);
                } else {
                    run = 0;
                    first_error = first_error.min(position);
                }

                let bucket = position / POSITION_BUCKET;
                if let Some(entry) = self.position_buckets.get_mut(bucket) {
                    entry.1 += 1;
                    if correct {
                        entry.0 += 1;
                    }
                }

                if position >= answer_start && position < answer_end {
                    self.answer_positions += 1;
                    if correct {
                        self.answer_correct += 1;
                    }
                }

                // The copy baseline is "emit the token that is already in the window": at
                // position 0 there is no input token of this sequence to copy, so it is skipped.
                if position > 0 {
                    self.copy_positions += 1;
                    if inputs[index] == target {
                        self.copy_correct += 1;
                    }
                }
            }

            self.sequences += 1;
            self.longest_run_sum += longest_run;
            self.first_error_sum += first_error;
            if longest_run == seq_len {
                self.sequence_exact += 1;
            }
        }

        if scored_here > 0 && nll.is_finite() {
            self.nll_sum += nll as f64 * scored_here as f64;
        }
    }
}

/// A decoded example: the context tail before the scored position, the target, and the model's
/// answer. Kept as ids plus text so the printer owns the layout and the test can check the ids.
pub struct Example {
    pub split: String,
    pub context: String,
    pub target: String,
    pub predicted: String,
    pub correct: bool,
    pub rank: u32,
    pub prob: f32,
}

/// The report's console layout.
fn print_report(
    reports: &[SplitReport],
    examples: &[Example],
    header: &[String],
    seq_len: usize,
    answer_span: (usize, usize),
) {
    println!();
    for line in header {
        println!("  {line}");
    }
    println!();

    println!("  {}", "── Per split ────────────────────────────────────────────────────────────────".cyan());
    println!(
        "  {:<13} {:>8} {:>8} {:>10} {:>8} {:>8} {:>8} {:>7}",
        "split", "positions", "token%", "seq-exact%", "answer%", "nll", "ppl", "top5%"
    );
    for r in reports {
        println!(
            "  {:<13} {:>8} {:>8} {:>10} {:>8} {:>8} {:>8} {:>7}",
            r.name,
            r.positions,
            format!("{:.1}", r.token_percent()),
            format!("{:.1}", r.exact_percent()),
            format!("{:.1}", r.answer_percent()),
            format!("{:.3}", r.nll()),
            format!("{:.1}", r.perplexity()),
            format!("{:.1}", r.top5_percent()),
        );
    }

    println!();
    println!("  {}", "── What the model leans on ──────────────────────────────────────────────────".cyan());
    println!(
        "  {:<13} {:>7} {:>11} {:>11} {:>10} {:>9} {:>8}",
        "split", "copy%", "p(pred)", "p(true)", "rank-med", "mean-run", "1st-err"
    );
    for r in reports {
        println!(
            "  {:<13} {:>7} {:>11} {:>11} {:>10} {:>9} {:>8}",
            r.name,
            format!("{:.1}", r.copy_percent()),
            format!("{:.3}", r.mean_prob_predicted()),
            format!("{:.3}", r.mean_prob_target()),
            r.median_rank(),
            format!("{:.1}", r.mean_longest_run()),
            format!("{:.1}", r.mean_first_error()),
        );
    }
    println!(
        "  {}",
        "copy% = always emit the token just read; rank-med = median rank of the true token"
            .bright_black()
    );

    println!();
    println!(
        "  {}",
        format!("── Accuracy by position, buckets of {POSITION_BUCKET} ─────────────────────────").cyan()
    );
    let buckets = seq_len.div_ceil(POSITION_BUCKET.max(1));
    let mut head = format!("  {:<13}", "split");
    let mut row: Vec<String> = Vec::with_capacity(reports.len());
    for b in 0..buckets {
        let lo = b * POSITION_BUCKET;
        let hi = ((b + 1) * POSITION_BUCKET).min(seq_len) - 1;
        head.push_str(&format!(" {:>7}", format!("{lo}-{hi}")));
    }
    println!("{head}");
    for r in reports {
        let mut line = format!("  {:<13}", r.name);
        for b in 0..buckets {
            let (correct, total) = r.position_buckets.get(b).copied().unwrap_or((0, 0));
            line.push_str(&format!(" {:>7}", format!("{:.1}", SplitReport::rate(correct, total))));
        }
        row.push(line);
    }
    for line in &row {
        println!("{line}");
    }

    println!();
    println!(
        "  {}",
        format!(
            "── Examples at the answer span, positions {}..{} ─────────────────────────────",
            answer_span.0, answer_span.1
        )
        .cyan()
    );
    for ex in examples {
        let mark = if ex.correct { "ok".green() } else { "--".red() };
        println!(
            "  {:<13} {}\n                target «{}»  pred «{}»  rank {}  p={:.3}  {mark}",
            ex.split,
            format!("…{}", ex.context).bright_black(),
            ex.target,
            ex.predicted,
            ex.rank,
            ex.prob,
        );
    }
    println!();
}

/// Build the model from the checkpoint's sidecar and score the three splits.
pub async fn run_analyse(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    args: AnalyseArgs,
) -> Result<()> {
    let Some(arch) = read_sidecar(&args.checkpoint) else {
        bail!(
            "{} has no sidecar ({}): the graph switches (qk_norm, tie_embeddings, attention_mscale) \
             are not in the weights, and scoring the wrong graph would report numbers for a model \
             nobody trained",
            args.checkpoint.display(),
            args.checkpoint.with_extension("json").display()
        );
    };

    // The task document decides the tokenizer, the sequence length, the three splits and the
    // answer span, so the checkpoint has to agree with it before a single batch is scored.
    let corpus = load_corpus(&args.task, args.batch_size, args.batches)
        .with_context(|| format!("loading the task bundle {}", args.task.display()))?;
    anyhow::ensure!(
        corpus.seq_len == arch.seq_len,
        "the task's window is {} tokens but the checkpoint was trained on {}: the answer span and \
         every position count would be scored over the wrong geometry",
        corpus.seq_len,
        arch.seq_len
    );
    anyhow::ensure!(
        corpus.tokenizer.vocab_size() == arch.vocab_size,
        "the task's tokenizer has {} entries but the checkpoint's embedding has {} rows",
        corpus.tokenizer.vocab_size(),
        arch.vocab_size
    );

    let mut config = ModelConfig::new(
        arch.vocab_size,
        arch.hidden_dim,
        arch.intermediate_dim,
        arch.num_layers,
        arch.num_heads,
        arch.seq_len,
    );
    config.qk_norm = arch.qk_norm;
    config.tie_embeddings = arch.tie_embeddings;
    config.train_depth_mix = arch.depth_mix;
    config.attention_mscale = arch.attention_mscale;
    apply_loop(&mut config, &arch);

    let mut model = PolarisTransformer::new(engine, kernels, config.clone(), args.batch_size)?;
    model.load_checkpoint(engine, kernels, &args.checkpoint)?;

    let tokenizer = &corpus.tokenizer;
    let vocab = config.vocab_size;
    let seq_len = config.seq_len;
    let span = corpus.answer_span;
    let answer_position = if span.1 > span.0 {
        span.0
    } else {
        seq_len.saturating_sub(1)
    };

    // The training split's probe is drawn across the whole region by `load_corpus`, so `train`
    // here means the same thing it means in the training log.
    let splits: [(&str, &Vec<(Vec<u32>, Vec<u32>)>); 3] = [
        ("train", &corpus.probe_data),
        ("held out", &corpus.eval_data),
        ("anti", &corpus.anti_data),
    ];

    let mut reports: Vec<SplitReport> = Vec::with_capacity(splits.len());
    let mut examples: Vec<Example> = Vec::new();

    for (name, batches) in splits {
        let mut report = SplitReport::new(name, seq_len);
        for (batch_index, (inputs, targets)) in batches.iter().enumerate() {
            engine.write_u32_buffer(&model.input_buf, inputs);
            engine.write_u32_buffer(&model.target_buf, targets);

            let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Analyse Encoder"),
            });
            model.loss_only(kernels, &mut encoder);
            engine.queue.submit(std::iter::once(encoder.finish()));

            let logits = engine.read_buffer(&model.logits).await?;
            let nll = engine
                .read_buffer(&model.loss_scalar)
                .await?
                .first()
                .copied()
                .unwrap_or(f32::NAN);

            report.add_batch(&logits, inputs, targets, vocab, seq_len, span, nll);

            // A few decoded examples from the first batch of each split: what the model saw, what
            // it should have said, and what it said. The text is decoded through the task's own
            // tokenizer, so a BPE piece is shown as the piece it is.
            if batch_index == 0 {
                for sequence in 0..args.samples.min(targets.len() / seq_len) {
                    let index = sequence * seq_len + answer_position;
                    if index + 1 > logits.len() / vocab || index + 1 > inputs.len() {
                        break;
                    }
                    let row = &logits[index * vocab..(index + 1) * vocab];
                    let score = score_row(row, targets[index]);
                    let from = index + 1 - answer_position.min(CONTEXT_TAIL);
                    examples.push(Example {
                        split: name.to_string(),
                        context: flatten(&tokenizer.decode(&inputs[from..index + 1])),
                        target: token_text(tokenizer, targets[index]),
                        predicted: token_text(tokenizer, score.predicted),
                        correct: score.predicted == targets[index],
                        rank: score.target_rank,
                        prob: score.prob_predicted,
                    });
                }
            }
        }
        reports.push(report);
    }

    let header = vec![
        "POLARIS SEQUENCE ANALYSIS".cyan().bold().to_string(),
        format!(
            "checkpoint  {} · file {}",
            args.checkpoint.display(),
            args.checkpoint.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
        ),
        format!(
            "model       {} parameters · {} layers x {} heads · ctx {} · vocab {}",
            config.total_parameters(),
            config.num_layers,
            config.num_heads,
            config.seq_len,
            config.vocab_size
        ),
        format!(
            "batches     {} per split x {} sequences = {} sequences per split",
            args.batches,
            args.batch_size,
            args.batches * args.batch_size
        ),
        format!(
            "answer      positions {}..{} · task {}",
            span.0,
            span.1,
            corpus.label
        ),
    ];
    print_report(&reports, &examples, &header, seq_len, span);

    Ok(())
}

/// One token as text. A piece that is not valid UTF-8 on its own (a byte-level tail) is printed
/// as its id, because `decode` would silently drop it and the example would look shifted.
fn token_text(tokenizer: &Tokenizer, id: u32) -> String {
    let mut bytes = Vec::with_capacity(8);
    tokenizer.extend_token_bytes(id, &mut bytes);
    if bytes.is_empty() {
        return format!("<{id}>");
    }
    match String::from_utf8(bytes) {
        Ok(text) if !text.is_empty() => flatten(&text),
        _ => format!("<{id}>"),
    }
}

/// A line of corpus text on one console line. A book corpus is full of paragraph breaks, and an
/// example that wraps into three lines destroys the table it sits in; `⏎` marks the break without
/// pretending it is a space.
fn flatten(text: &str) -> String {
    text.replace("\r\n", "⏎").replace('\n', "⏎").replace('\r', "")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A logits row that likes `winner` and nothing else, with `vocab` entries.
    fn row_liking(vocab: usize, winner: u32) -> Vec<f32> {
        let mut row = vec![0.0f32; vocab];
        row[winner as usize] = 10.0;
        row
    }

    #[test]
    fn a_row_scores_its_argmax_rank_and_probabilities() {
        let row = vec![0.0, 5.0, 5.0, 7.0, 1.0];
        // Target 2: logit 5.0 is beaten by one value (7.0), so it is rank 2. The tie with index 1
        // does not count: `>` is strict, which is the crate's tie rule.
        let score = score_row(&row, 2);
        assert_eq!(score.predicted, 3);
        assert_eq!(score.target_rank, 2);
        // The argmax (7.0) is the maximum, so p(pred) = 1 / sum(exp(v - 7)).
        let sum: f32 = row.iter().map(|v| (v - 7.0).exp()).sum();
        assert!((score.prob_predicted - 1.0 / sum).abs() < 1e-6);
        assert!((score.prob_target - (5.0f32 - 7.0).exp() / sum).abs() < 1e-6);

        // A target that wins is rank 1.
        assert_eq!(score_row(&row, 3).target_rank, 1);

        // A non-finite row reports the worst rank and zero probability instead of NaN.
        let poisoned = score_row(&[f32::NAN, f32::NAN], 0);
        assert_eq!(poisoned.target_rank, 2);
        assert_eq!(poisoned.prob_predicted, 0.0);
    }

    #[test]
    fn a_batch_counts_tokens_sequences_runs_and_the_copy_baseline() {
        let vocab = 4usize;
        let seq_len = 2usize;
        // Two sequences. Sequence 0: at position 0 the row's best token is 1, which is also the
        // target, so it is a hit; at position 1 the best is 2 against target 1, a miss.
        // Sequence 1: both positions miss.
        let inputs = vec![0u32, 1, 2, 3];
        let targets = vec![1u32, 1, 0, 0];
        let mut logits = Vec::new();
        for best in [1u32, 2, 1, 3] {
            logits.extend(row_liking(vocab, best));
        }

        let mut report = SplitReport::new("test", seq_len);
        report.add_batch(&logits, &inputs, &targets, vocab, seq_len, (1, 2), 0.5);

        assert_eq!(report.positions, 4);
        assert_eq!(report.correct, 1);
        assert_eq!(report.sequences, 2);
        assert_eq!(report.sequence_exact, 0);
        assert_eq!(report.answer_positions, 2);
        assert_eq!(report.answer_correct, 0);
        // top-5 counts every position: the vocabulary is four wide, so every rank is <= 5.
        assert_eq!(report.top5, 4);
        // Longest runs: 1 for sequence 0, 0 for sequence 1; first error at 1 and 0.
        assert_eq!(report.longest_run_sum, 1);
        assert_eq!(report.first_error_sum, 1);
        // The copy baseline reads the token already in the window and skips position 0, which has
        // no such token: one eligible position per sequence, and sequence 0's copy hits (it reads
        // the 1 that is also its target) while sequence 1's reads 3 against a target of 0.
        assert_eq!(report.copy_positions, 2);
        assert_eq!(report.copy_correct, 1);
        // The device's NLL is per position and weighted by the positions scored.
        assert!((report.nll() - 0.5).abs() < 1e-9);
        assert_eq!(report.position_buckets.len(), 1);
        assert_eq!(report.position_buckets[0], (1, 4));
    }
}
