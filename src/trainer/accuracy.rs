//! Accuracy over a batch of logits, on the host, from the LM head's output buffer.
//!
//! The trainer's loss says how surprised the model is on average over the batch it just saw.
//! It cannot say *which* positions the model gets right, and that is the whole point of the
//! shortcut measurement: a model that only learned "add a small number" has a low, falling loss
//! on a biased training split and on the shortcut-able part of validation, while every answer
//! outside that region is wrong. Counting correct answers separates the two, and the count
//! costs one readback the evaluation already makes.
//!
//! Everything here is pure: a logits buffer, the targets it was scored against, and the
//! geometry of one sequence. No device, no allocation beyond what `argmax` walks, and no state
//! between calls, so the same function scores a CPU fixture and a GPU batch.

/// Answer counts for one or more batches. Every field is a count, never an average, so two of
/// these add up to the counts of their union; averages of averages are where per-batch metrics
/// go wrong.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Accuracy {
    /// Positions scored: one per target that had a logits row.
    pub(crate) tokens: usize,
    pub(crate) token_correct: usize,
    /// Sequences the buffer covers, i.e. `targets.len() / seq_len`.
    pub(crate) sequences: usize,
    /// Sequences where every scored position took the argmax.
    pub(crate) sequence_exact: usize,
    /// Positions inside the answer span, over all sequences.
    pub(crate) answer_tokens: usize,
    pub(crate) answer_correct: usize,
}

impl Accuracy {
    /// Sum another batch's counts into this one. Sequence-exact survives this because it is a
    /// count of whole sequences, not a rate: a batch of four sequences with one exact and a
    /// batch of four with two exact are six exact sequences out of eight.
    pub(crate) fn add(&mut self, other: Accuracy) {
        self.tokens += other.tokens;
        self.token_correct += other.token_correct;
        self.sequences += other.sequences;
        self.sequence_exact += other.sequence_exact;
        self.answer_tokens += other.answer_tokens;
        self.answer_correct += other.answer_correct;
    }

    /// `(token, sequence, answer)` as percentages in `0..=100`. An empty count reports 0.0
    /// rather than a NaN that would propagate into the metrics file.
    pub(crate) fn percentages(&self) -> (f32, f32, f32) {
        let rate = |hits: usize, total: usize| {
            if total == 0 {
                0.0
            } else {
                hits as f32 / total as f32 * 100.0
            }
        };
        (
            rate(self.token_correct, self.tokens),
            rate(self.sequence_exact, self.sequences),
            rate(self.answer_correct, self.answer_tokens),
        )
    }
}

/// Score `logits` against `targets`.
///
/// `logits` is the row-major `[batch * seq_len, vocab]` buffer the LM head writes, one row per
/// position of the batch, in the same order as `targets`. Row `q * seq_len + p` belongs to
/// sequence `q`, position `p`, and is scored against `targets[q * seq_len + p]`: the batch
/// arrays are already the model's inputs and one-token-shifted targets, so no realignment
/// happens here.
///
/// `answer_span` is `(start, end)` in *position* coordinates, the same coordinates the task
/// writer records, and is clamped to the sequence. Positions inside it are counted in the
/// answer totals as well as in the token totals, so answer accuracy is a subset of token
/// accuracy and can be read against it.
///
/// A short `logits` buffer is scored as far as it goes rather than panicking: a readback that
/// came back one row short must show up as fewer counted tokens, not as a lost run. Sequences
/// whose rows were not all present cannot be exact, and are reported as such.
pub(crate) fn score(
    logits: &[f32],
    targets: &[u32],
    vocab: usize,
    seq_len: usize,
    answer_span: (usize, usize),
) -> Accuracy {
    let mut accuracy = Accuracy::default();
    if vocab == 0 || seq_len == 0 || targets.is_empty() {
        return accuracy;
    }

    let sequences = targets.len() / seq_len;
    let rows = logits.len() / vocab;
    let answer_start = answer_span.0.min(seq_len);
    let answer_end = answer_span.1.min(seq_len).max(answer_start);

    for sequence in 0..sequences {
        let mut exact = true;
        for position in 0..seq_len {
            let index = sequence * seq_len + position;
            // A sequence whose tail had no logits row was not scored there: it is not "wrong",
            // but it cannot be exact either.
            if index >= rows {
                exact = false;
                continue;
            }
            let row = &logits[index * vocab..(index + 1) * vocab];
            let predicted = argmax(row);
            let target = targets[index];

            accuracy.tokens += 1;
            let correct = predicted == target;
            if correct {
                accuracy.token_correct += 1;
            } else {
                exact = false;
            }

            if position >= answer_start && position < answer_end {
                accuracy.answer_tokens += 1;
                if correct {
                    accuracy.answer_correct += 1;
                }
            }
        }
        accuracy.sequences += 1;
        if exact {
            accuracy.sequence_exact += 1;
        }
    }

    accuracy
}

/// Index of the largest value, lowest index on a tie. The tie rule is what makes a run
/// reproducible: two logits that are bit-identical (an untrained row, a saturated softmax)
/// must not resolve by iteration order or by whichever comparison the compiler emits.
fn argmax(row: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in row.iter().enumerate() {
        // `>` and not `>=`: the first index holds the tie. NaN never compares greater, so a
        // poisoned row keeps whatever the previous position chose instead of jumping around.
        if value > best_value {
            best_value = value;
            best = index;
        }
    }
    best as u32
}
