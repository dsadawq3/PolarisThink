//! `task`: the corpus a measurement needs, written without a GPU.
//!
//! This builds a shortcut test, not a puzzle. `c = a + b mod p` is the real task; the training
//! split is drawn so that most of its lines add a *small* `b`, which makes "add a number below
//! `bias_max_b`" a cheap policy that scores well on training without ever learning addition
//! modulo p. `val.bin` is uniform over all `p^2` pairs, so a model that only took the shortcut
//! lands near the share of pairs with `b < bias_max_b`. `val_anti.bin` is uniform over exactly
//! the region the shortcut cannot serve, so a shortcut model lands near zero there. The gap
//! between the two numbers is the measurement; the loss alone cannot tell them apart.
//!
//! # Tokens
//!
//! Files are little-endian u32 ids of the byte tokenizer (see `data::ByteTokenizer`), which
//! maps byte `b` to id `b`, so the digits are ids 48..=57. Nothing else is needed: no BPE
//! assets, no vocabulary to load, and a corpus whose ids all live below 256 fits every model.
//!
//! # Layout, and why every file starts with a newline
//!
//! A line is `a+b=c\n` with `a`, `b` and `c` zero-padded to `digits` decimal characters, so a
//! line is `3 * digits + 3` tokens and every line has the same length. The files open with one
//! extra `\n` (id 10) before the first line.
//!
//! That leading newline is the window anchor. A window of `seq_len` tokens that starts at a
//! multiple of `seq_len` covers one line terminator followed by exactly one whole line, so the
//! scored positions of every window are exactly one `a+b=c\n` record and [`FrogSummary::answer_span`]
//! is the same pair of offsets for every window. A window that starts anywhere else straddles
//! two lines and is not a member of the task; a batch sampler that draws arbitrary start
//! offsets therefore cannot be scored against `answer_span` and must not be used here.
//!
//! Inside one window, position `p` predicts the token at `p` (the sample is shifted by one), so
//! with `d = digits`: `a` at `0..d`, `+` at `d`, `b` at `d+1..2d`, `=` at `2d+1`, `c` at
//! `2d+2..3d+2`, `\n` at `3d+2`. The answer span is `(2d+2, 3d+2)`: the `c` digits only, no
//! padding and no newline. The first answer digit is predicted from the `=` position, so a
//! model that gets it right has seen both operands.
//!
//! # The corpus task
//!
//! `frog.corpus` is the same instrument on real text. The synthetic task hides its shortcut in
//! the construction: small `b` is drawn on purpose. A text corpus has the shortcut already in
//! it: stock phrases. A model can answer the next token correctly on every window that follows
//! a phrase it has seen, having learned nothing that transfers to a window that does not.
//!
//! So the split is by position, and the anti set is defined by context novelty. The first
//! `train_fraction` of the ids is the training region, the tail is the evaluation region, and
//! no window is cut across the boundary. That is the precondition: a window that overlaps both
//! regions was trained on at one end and scored at the other, and the number it produces is
//! training accuracy wearing a held-out label. `val.bin` holds whole windows of the evaluation
//! region; `val_anti.bin` holds only the windows whose final `novelty`-token context never
//! occurs in the training region, i.e. the windows whose answer cannot have been memorised.
//! The span is the window's last position, so the anti number is accuracy on exactly the
//! contexts the corpus could not have taught by repetition.

use crate::data::{BpeTokenizer, ByteTokenizer, DataLoader, Tokenizer};
use crate::rng;
use anyhow::{bail, Context, Result};
use colored::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// `kind` in `task.json`. A reader that does not know this string must refuse the file rather
/// than guess what the numbers in it mean.
pub const KIND: &str = "frog.modadd";

/// The same three files and the same span accuracy on a stream of pre-tokenized text. The
/// anti split is not a region of the input space but a set of contexts: the windows whose last
/// `novelty` tokens never occur in the training region.
pub const CORPUS_KIND: &str = "frog.corpus";

#[derive(Clone, Copy, Debug)]
pub struct FrogConfig {
    pub modulus: u32,
    pub digits: usize,
    /// Share of the `p^2` pairs that goes to `train.bin`; the rest are validation material.
    pub train_fraction: f32,
    /// Share of the *training* sequences whose `b` is drawn from `[0, bias_max_b)`.
    pub bias_fraction: f32,
    /// The `b` bound the shortcut can cover. Training lines below it are the ones a policy of
    /// "add a small number" already answers correctly.
    pub bias_max_b: u32,
    pub seed: u64,
}

impl Default for FrogConfig {
    fn default() -> Self {
        // 97 is small enough to train on an RX 580 in minutes and large enough that the answer
        // needs a carry, so the shortcut and the real rule separate cleanly.
        Self {
            modulus: 97,
            digits: 3,
            train_fraction: 0.5,
            bias_fraction: 0.9,
            bias_max_b: 4,
            seed: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FrogSummary {
    pub train_sequences: usize,
    pub val_sequences: usize,
    pub val_anti_sequences: usize,
    pub seq_len: usize,
    pub answer_span: (usize, usize),
    /// Realized share of training lines with `b < bias_max_b`. It differs from `bias_fraction`
    /// by the uniform component's own small-`b` share (`bias_max_b / p`), which is the point of
    /// drawing that component by stratum instead of by rejection.
    pub train_shortcut_share: f32,
    /// Distinct pairs among the training lines. Below `train_sequences` means the small-`b`
    /// pool had to be reused, which is the normal case: `p * bias_max_b` pairs cannot fill a
    /// training set that wants 90% of its lines from that pool without drawing with repetition.
    pub distinct_train_pairs: usize,
    pub path_train: PathBuf,
    pub path_val: PathBuf,
    pub path_val_anti: PathBuf,
    pub path_task: PathBuf,
}

/// `(seq_len, answer_span)` for one line width. The task writer and any reader of `task.json`
/// derive the same numbers from `digits`, so they cannot drift apart silently.
pub fn layout(digits: usize) -> (usize, (usize, usize)) {
    (3 * digits + 3, (2 * digits + 2, 3 * digits + 2))
}

/// The span of the corpus task: the window's last position, and nothing before it. The context
/// of that position is the rest of the window, which is what the anti split tests for novelty;
/// scoring an earlier position would test a context that is partly outside the window.
pub fn corpus_span(seq_len: usize) -> (usize, usize) {
    (seq_len.saturating_sub(1), seq_len)
}

/// Enumerate the task, split it three ways and write `train.bin`, `val.bin`, `val_anti.bin`
/// plus `task.json` into `out_dir`.
///
/// The three splits are pairwise disjoint by pair `(a, b)`, which is the property the whole
/// measurement rests on: `train.bin` draws with repetition from the pairs the other two files
/// left behind and never from a pair either of them holds, so no validation pair can have been
/// seen during training. A leaked pair turns "held-out accuracy" into training accuracy for
/// that pair, and a handful of them is enough to move the answer.
///
/// `train_sequences` counts lines, not distinct pairs: the biased draw repeats the small-`b`
/// pairs by design, and the summary reports both numbers.
pub fn generate_frog(cfg: &FrogConfig, out_dir: &Path) -> Result<FrogSummary> {
    validate(cfg)?;
    let (seq_len, answer_span) = layout(cfg.digits);

    let p = cfg.modulus as usize;
    let bias_max_b = cfg.bias_max_b as usize;
    let total = p * p;

    // The generator is its own process, so reseeding the shared stream here is what makes the
    // split a function of `seed` and nothing else.
    rng::seed(cfg.seed);

    let mut small: Vec<(u32, u32)> = Vec::with_capacity(p * bias_max_b);
    let mut big: Vec<(u32, u32)> = Vec::with_capacity(p * (p - bias_max_b));
    for a in 0..cfg.modulus {
        for b in 0..cfg.modulus {
            if (b as usize) < bias_max_b {
                small.push((a, b));
            } else {
                big.push((a, b));
            }
        }
    }
    shuffle(&mut small);
    shuffle(&mut big);

    let small_share = bias_max_b as f64 / p as f64;
    let val_target = (total as f64 * (1.0 - cfg.train_fraction as f64)).round() as usize;
    let val_small = ((val_target as f64) * small_share).round() as usize;
    let val_big = val_target.saturating_sub(val_small).min(big.len());

    // The anti set is a uniform sample of the big-`b` stratum. It is as large as validation's
    // own big-`b` stratum while the pool can spare it, and never more than half of what
    // validation leaves behind: the remainder has to stay available to training, or the
    // `1 - bias_fraction` uniform component would have no big-`b` line to draw and the task
    // would carry no evidence of the real rule at all.
    let spare_big = big.len().saturating_sub(val_big);
    let anti_target = val_big.min(spare_big / 2);
    if anti_target < 32 {
        bail!(
            "the anti-shortcut split would hold {} sequences, the floor is 32: a set that small \
             moves several points on one lucky batch and cannot be read. With modulus {} and \
             train_fraction {:.3}, validation already takes {} of the {} pairs with b >= {}, so \
             the pool cannot spare more. Raise --modulus (the big-b pool grows as p * (p - \
             bias_max_b)), raise --train-fraction, or lower --bias-max-b.",
            anti_target,
            cfg.modulus,
            cfg.train_fraction,
            val_big,
            big.len(),
            cfg.bias_max_b
        );
    }
    if val_small < 8 {
        bail!(
            "validation would hold {} sequences with b < {} (train_fraction {:.3}): raise \
             --train-fraction or lower --bias-max-b",
            val_small,
            cfg.bias_max_b,
            cfg.train_fraction
        );
    }

    let train_target = total.saturating_sub(val_target).max(1);

    let val_small_pairs = &small[..val_small];
    let val_big_pairs = &big[..val_big];
    let anti_pairs = &big[val_big..val_big + anti_target];

    let mut held: HashSet<(u32, u32)> = HashSet::with_capacity(val_target + anti_target);
    held.extend(val_small_pairs.iter().copied());
    held.extend(val_big_pairs.iter().copied());
    held.extend(anti_pairs.iter().copied());

    // A small-`b` draw with every small pair held out would spin forever, so refuse it here.
    if small.len() <= val_small {
        bail!(
            "every pair with b < {} is in validation ({} pairs, train_fraction {:.3}); training \
             would have no shortcut line to draw, so the task would not exist. Lower \
             --train-fraction.",
            cfg.bias_max_b,
            small.len(),
            cfg.train_fraction
        );
    }

    // Only pairs neither validation file holds are eligible for training, so disjointness is a
    // property of the construction rather than of a rejection loop. Rejecting draws instead
    // would distort the composition: the anti split takes big-`b` pairs only, so a uniform draw
    // over the survivors is no longer uniform over the task, and the model would see a
    // different `b` distribution than the one the validation split measures.
    let live_small: Vec<(u32, u32)> = small
        .iter()
        .copied()
        .filter(|pair| !held.contains(pair))
        .collect();
    let live_big: Vec<(u32, u32)> = big
        .iter()
        .copied()
        .filter(|pair| !held.contains(pair))
        .collect();
    if live_big.is_empty() {
        bail!(
            "no pair with b >= {} is left for training: validation and the anti split took all \
             {}. Nothing in the training file would show the real rule, so the run would only \
             ever be able to learn the shortcut. Raise --modulus or lower --train-fraction.",
            cfg.bias_max_b,
            big.len()
        );
    }

    let mut train_pairs: Vec<(u32, u32)> = Vec::with_capacity(train_target);
    let mut distinct: HashSet<(u32, u32)> = HashSet::with_capacity(train_target);
    let mut shortcut = 0usize;
    for _ in 0..train_target {
        // A line is shortcut-able with probability `bias_fraction`, and otherwise a draw from
        // the whole task: the same stratum weights the population has, so a depleted stratum
        // cannot tilt the composition. Each branch draws uniformly inside its stratum.
        let shortcut_line = if rng::next_f32() < cfg.bias_fraction {
            true
        } else {
            rng::next_f32() < small_share as f32
        };
        let pair = if shortcut_line {
            live_small[rng::next_below(live_small.len())]
        } else {
            live_big[rng::next_below(live_big.len())]
        };
        if (pair.1 as usize) < bias_max_b {
            shortcut += 1;
        }
        distinct.insert(pair);
        train_pairs.push(pair);
    }

    fs::create_dir_all(out_dir)
        .with_context(|| format!("creating output directory {}", out_dir.display()))?;
    let path_train = out_dir.join("train.bin");
    let path_val = out_dir.join("val.bin");
    let path_val_anti = out_dir.join("val_anti.bin");
    let path_task = out_dir.join("task.json");

    // Validation is one file, so the two strata are joined here rather than written apart: the
    // order inside the file does not matter, every window is scored on its own.
    let val_pairs: Vec<(u32, u32)> = val_small_pairs
        .iter()
        .chain(val_big_pairs)
        .copied()
        .collect();
    write_pairs(&path_train, &train_pairs, cfg.modulus, cfg.digits)?;
    write_pairs(&path_val, &val_pairs, cfg.modulus, cfg.digits)?;
    write_pairs(&path_val_anti, anti_pairs, cfg.modulus, cfg.digits)?;

    let document = TaskDocument {
        kind: KIND.to_string(),
        modulus: Some(cfg.modulus),
        digits: Some(cfg.digits),
        seq_len,
        answer_span: [answer_span.0, answer_span.1],
        bias_fraction: Some(cfg.bias_fraction),
        bias_max_b: Some(cfg.bias_max_b),
        train_sequences: train_pairs.len(),
        val_sequences: val_pairs.len(),
        val_anti_sequences: anti_pairs.len(),
        train_fraction: cfg.train_fraction,
        seed: cfg.seed,
        novelty: None,
        corpus: None,
        corpus_tokens: None,
        tokenizer: None,
    };
    let mut json = serde_json::to_string_pretty(&document).context("serializing task.json")?;
    json.push('\n');
    fs::write(&path_task, json).with_context(|| format!("writing {}", path_task.display()))?;

    let summary = FrogSummary {
        train_sequences: train_pairs.len(),
        val_sequences: val_pairs.len(),
        val_anti_sequences: anti_pairs.len(),
        seq_len,
        answer_span,
        train_shortcut_share: shortcut as f32 / train_pairs.len().max(1) as f32,
        distinct_train_pairs: distinct.len(),
        path_train,
        path_val,
        path_val_anti,
        path_task,
    };
    report(&summary, cfg, out_dir);
    Ok(summary)
}

/// How the corpus task is cut. The ids are handed over already decoded and already checked
/// against the tokenizer's vocabulary, so this function is a property of the token stream and
/// cannot disagree with what was written to disk.
pub struct CorpusTaskConfig {
    pub corpus: PathBuf,
    pub tokens: Vec<u32>,
    pub tokenizer: TokenizerSpec,
    pub seq_len: usize,
    pub novelty: usize,
    pub train_fraction: f32,
    /// Recorded so a task directory documents how it was produced, but the split is a function
    /// of the token positions alone: two runs with different seeds write the same three files.
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct CorpusSummary {
    pub train_sequences: usize,
    pub val_sequences: usize,
    pub val_anti_sequences: usize,
    pub seq_len: usize,
    pub answer_span: (usize, usize),
    pub novelty: usize,
    pub corpus_tokens: usize,
    /// Ids of the training region that ended up in `train.bin`, anchor included.
    pub train_tokens: usize,
    /// Ids of the evaluation region that ended up in `val.bin`, i.e. the whole windows.
    pub eval_tokens: usize,
    /// `novelty`-token contexts hashed out of the training stream.
    pub train_contexts: usize,
    /// Distinct hashes among them. Far below `train_contexts` is a corpus that repeats itself,
    /// which is exactly the condition the anti split exists to measure.
    pub distinct_contexts: usize,
    /// Share of the held-out windows whose final context is novel, i.e. the share of
    /// `val.bin` that also belongs to `val_anti.bin`.
    pub novel_share: f32,
    pub path_train: PathBuf,
    pub path_val: PathBuf,
    pub path_val_anti: PathBuf,
    pub path_task: PathBuf,
}

/// Cut a token stream into the three window files and `task.json`.
///
/// The split is by position: the first `train_fraction` of the ids is the training region, the
/// rest is the evaluation region, and every window comes whole out of one of them. Windows are
/// `seq_len` ids wide and are written behind one anchor token, which is the region's first id,
/// so the file is `1 + windows * seq_len` ids and every sample starts at a multiple of
/// `seq_len` — the shape `data::DataLoader`'s aligned constructors demand.
///
/// A window that overlapped both regions would be trained on at one end and scored at the
/// other. That is the one mistake that produces plausible numbers: the held-out accuracy would
/// be training accuracy for those windows, and the anti set would lose exactly the windows that
/// make the measurement. Hence the hard boundary and the whole-window cut, not a random split
/// and not a sliding sampler.
///
/// The anti set keeps only windows whose final `novelty`-token context never occurs in the
/// training stream. A stock phrase is the shortcut here: a window that follows one is answered
/// by memorised continuation, and one that does not can only be answered by a model that
/// learned the language's regularities. The answer span is the window's last position, so the
/// two numbers read as "held out" (mixed) versus "cannot have been memorised" (transfer).
pub fn generate_corpus(cfg: &CorpusTaskConfig, out_dir: &Path) -> Result<CorpusSummary> {
    validate_corpus(cfg)?;
    let seq_len = cfg.seq_len;
    let novelty = cfg.novelty;
    let tokens = &cfg.tokens;
    let total = tokens.len();
    let (span_start, span_end) = corpus_span(seq_len);

    // Floor, because a fraction of a token is not a split point. The training region owns
    // `[0, split)` and the evaluation region `[split, total)`; the two never share a token.
    let split = ((total as f64) * (cfg.train_fraction as f64)).floor() as usize;
    let train_windows = split.saturating_sub(1) / seq_len;
    let val_windows = total.saturating_sub(split) / seq_len;
    if train_windows == 0 {
        bail!(
            "the training region holds {} tokens, not even one window of {} after the anchor: \
             raise --train-fraction, lower --seq-len, or use a longer corpus",
            split,
            seq_len
        );
    }
    if val_windows < 32 {
        bail!(
            "the evaluation region holds {} tokens, {} whole windows of {}; the floor is 32, \
             because an answer accuracy over fewer moves several points on one batch. Lower \
             --train-fraction or --seq-len, or use a longer corpus",
            total - split,
            val_windows,
            seq_len
        );
    }

    // The training stream exactly as the aligned loader reads it back: the region's first id as
    // the anchor, then whole windows. The anchor repeats one id at the start of the file, which
    // is the same construction the modadd files use. It sits at position 0 of the first window
    // only, and window `w` starts at file index `w * seq_len`, so from the second window on that
    // position holds the previous window's last id: one distractor id, from the same region,
    // never a scored position and never an id the model could not have seen anyway.
    let train_tokens = 1 + train_windows * seq_len;
    let mut stream = Vec::with_capacity(train_tokens);
    stream.push(tokens[0]);
    stream.extend_from_slice(&tokens[..train_windows * seq_len]);

    // Every context the model can see while training, under a 64-bit hash. The table is the
    // whole point of the split, so it is built over the file the trainer reads, not over the
    // raw region: the two differ by the anchor.
    let contexts = train_tokens - novelty + 1;
    let mut seen: HashSet<u64> = HashSet::with_capacity(contexts);
    for start in 0..contexts {
        seen.insert(fnv1a(&stream[start..start + novelty]));
    }

    let mut val_starts: Vec<usize> = Vec::with_capacity(val_windows);
    let mut anti_starts: Vec<usize> = Vec::new();
    for window in 0..val_windows {
        let start = split + window * seq_len;
        val_starts.push(start);
        // The span scores this window's last id, so the context that decides whether it could
        // have been memorised is the `novelty` ids that end right before it. All of them lie
        // inside the window, so the test is about the window and not about the boundary.
        let last = start + seq_len - 1;
        if !seen.contains(&fnv1a(&tokens[last - novelty..last])) {
            anti_starts.push(start);
        }
    }
    if anti_starts.len() < 32 {
        bail!(
            "only {} of {} held-out windows have a {}-token context that never occurs in the \
             training region; the floor is 32. At this novelty almost every window was seen \
             during training, so the anti split would measure memorisation and there would be \
             no transfer number to read. Raise --novelty, lower --train-fraction, or use a \
             corpus whose tail is not made of the phrases the head repeats",
            anti_starts.len(),
            val_windows,
            novelty
        );
    }

    fs::create_dir_all(out_dir)
        .with_context(|| format!("creating output directory {}", out_dir.display()))?;
    let path_train = out_dir.join("train.bin");
    let path_val = out_dir.join("val.bin");
    let path_val_anti = out_dir.join("val_anti.bin");
    let path_task = out_dir.join("task.json");

    // The training file is already a contiguous stream; the two evaluation files hold the same
    // windows in file order, so a sequential loader scores them in the order they are reported.
    write_ids(&path_train, &stream)?;
    write_windows(&path_val, tokens, &val_starts, seq_len)?;
    write_windows(&path_val_anti, tokens, &anti_starts, seq_len)?;

    let document = TaskDocument {
        kind: CORPUS_KIND.to_string(),
        modulus: None,
        digits: None,
        seq_len,
        answer_span: [span_start, span_end],
        bias_fraction: None,
        bias_max_b: None,
        train_sequences: train_windows,
        val_sequences: val_windows,
        val_anti_sequences: anti_starts.len(),
        train_fraction: cfg.train_fraction,
        seed: cfg.seed,
        novelty: Some(novelty),
        corpus: Some(cfg.corpus.clone()),
        corpus_tokens: Some(total),
        tokenizer: Some(cfg.tokenizer.clone()),
    };
    let mut json = serde_json::to_string_pretty(&document).context("serializing task.json")?;
    json.push('\n');
    fs::write(&path_task, json).with_context(|| format!("writing {}", path_task.display()))?;

    let summary = CorpusSummary {
        train_sequences: train_windows,
        val_sequences: val_windows,
        val_anti_sequences: anti_starts.len(),
        seq_len,
        answer_span: (span_start, span_end),
        novelty,
        corpus_tokens: total,
        train_tokens,
        eval_tokens: val_windows * seq_len,
        train_contexts: contexts,
        distinct_contexts: seen.len(),
        novel_share: anti_starts.len() as f32 / val_windows as f32,
        path_train,
        path_val,
        path_val_anti,
        path_task,
    };
    report_corpus(&summary, cfg, out_dir);
    Ok(summary)
}

/// `task.json`. Serialized by the generator and read back by the trainer, so the schema has one
/// definition; the key order is the documented order, and a reader takes keys by name. The
/// fields that belong to one kind are optional and absent from the other kind's file, so neither
/// reader has to guess what a number it does not understand means.
#[derive(Serialize, Deserialize)]
pub struct TaskDocument {
    pub kind: String,
    /// `frog.modadd`: the modulus the lines add under.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modulus: Option<u32>,
    /// `frog.modadd`: decimal characters per number.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub digits: Option<usize>,
    pub seq_len: usize,
    pub answer_span: [usize; 2],
    /// `frog.modadd`: share of the training lines reachable by the shortcut.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bias_fraction: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bias_max_b: Option<u32>,
    pub train_sequences: usize,
    pub val_sequences: usize,
    pub val_anti_sequences: usize,
    pub train_fraction: f32,
    pub seed: u64,
    /// `frog.corpus`: length of the context whose absence makes a window novel.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub novelty: Option<usize>,
    /// `frog.corpus`: the source corpus the ids were read from, for provenance.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corpus: Option<PathBuf>,
    /// `frog.corpus`: ids in the source corpus before the split.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corpus_tokens: Option<usize>,
    /// `frog.corpus`: what produced the ids. Absent for `frog.modadd`, whose ids are byte ids
    /// by construction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<TokenizerSpec>,
}

impl TaskDocument {
    /// The span the scorer takes, as the pair `eval_accuracy` expects.
    pub fn answer_span(&self) -> (usize, usize) {
        (self.answer_span[0], self.answer_span[1])
    }
}

/// The tokenizer the corpus ids were produced by, recorded so nothing downstream has to
/// re-derive or re-flag it. Reading a 2048-token BPE corpus with the 320-token byte table is the
/// mistake that does not fail on its own: the ids stay in range for a while, the model trains on
/// the wrong vocabulary, and the run reports a falling loss on garbage.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum TokenizerSpec {
    /// One id per byte, the built-in table (see `data::ByteTokenizer`).
    Byte {
        vocab_size: usize,
        bos_token: u32,
        eos_token: u32,
        pad_token: u32,
    },
    /// The assets file names the merge rules and the byte table the ids were built with.
    Bpe {
        assets: PathBuf,
        vocab_size: usize,
        bos_token: u32,
        eos_token: u32,
    },
}

impl TokenizerSpec {
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Byte { vocab_size, .. } | Self::Bpe { vocab_size, .. } => *vocab_size,
        }
    }

    /// Build the tokenizer this document names. A relative asset path is resolved against the
    /// task directory first and the working directory second, so a task directory that carries
    /// its assets keeps working after the project is moved.
    pub fn load(&self, task_dir: &Path) -> Result<Tokenizer> {
        match self {
            Self::Byte {
                vocab_size,
                bos_token,
                eos_token,
                pad_token,
            } => {
                let byte = ByteTokenizer::new();
                if byte.vocab_size != *vocab_size
                    || byte.bos_token != *bos_token
                    || byte.eos_token != *eos_token
                    || byte.pad_token != *pad_token
                {
                    bail!(
                        "the task records byte tokenizer {vocab_size} / bos {bos_token} / eos \
                         {eos_token} / pad {pad_token}, but this build's table is {} / {} / {} / \
                         {}: the corpus was written with a table this binary no longer has",
                        byte.vocab_size,
                        byte.bos_token,
                        byte.eos_token,
                        byte.pad_token
                    );
                }
                Ok(Tokenizer::Byte(byte))
            }
            Self::Bpe {
                assets, vocab_size, ..
            } => {
                let beside = task_dir.join(assets);
                let path = if beside.exists() {
                    beside
                } else {
                    assets.clone()
                };
                let bpe = BpeTokenizer::from_assets_file(&path)
                    .with_context(|| format!("loading the BPE assets {}", path.display()))?;
                if bpe.vocab_size != *vocab_size {
                    bail!(
                        "{} holds a {}-token vocabulary, but the task was built with {}: the \
                         assets it names are not the ones the corpus was tokenized with",
                        path.display(),
                        bpe.vocab_size,
                        vocab_size
                    );
                }
                Ok(Tokenizer::Bpe(bpe))
            }
        }
    }
}

/// Read `task.json` back. The `kind` and layout checks are the point of having this function at
/// all: a trainer that accepted any document would happily score a corpus whose answer span was
/// edited by hand, and the numbers would look like a model at chance.
pub fn read_task(path: &Path) -> Result<TaskDocument> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let document: TaskDocument = serde_json::from_str(&text)
        .with_context(|| format!("parsing task {}", path.display()))?;
    match document.kind.as_str() {
        KIND => {
            let digits = document.digits.with_context(|| {
                format!("{} is a {KIND} document without `digits`", path.display())
            })?;
            let (seq_len, span) = layout(digits);
            if document.seq_len != seq_len || document.answer_span != [span.0, span.1] {
                bail!(
                    "{} says seq_len {} and answer_span {:?}, but {} digits lay out as seq_len {} \
                     and span [{}, {}); the file was edited, regenerate the corpus instead",
                    path.display(),
                    document.seq_len,
                    document.answer_span,
                    digits,
                    seq_len,
                    span.0,
                    span.1
                );
            }
        }
        CORPUS_KIND => {
            let tokenizer = document.tokenizer.as_ref().with_context(|| {
                format!(
                    "{} is a {CORPUS_KIND} document without a `tokenizer` block; the ids cannot \
                     be read without knowing what produced them",
                    path.display()
                )
            })?;
            if document.seq_len < 2 {
                bail!(
                    "{} says seq_len {}: a window of one token is its own context, so the anti \
                     split has nothing to test and the span is the whole window",
                    path.display(),
                    document.seq_len
                );
            }
            let span = corpus_span(document.seq_len);
            if document.answer_span != [span.0, span.1] {
                bail!(
                    "{} says answer_span {:?}, but a {CORPUS_KIND} window of {} tokens scores \
                     [{}, {}); the file was edited, regenerate the corpus instead",
                    path.display(),
                    document.answer_span,
                    document.seq_len,
                    span.0,
                    span.1
                );
            }
            let novelty = document.novelty.with_context(|| {
                format!("{} is a {CORPUS_KIND} document without `novelty`", path.display())
            })?;
            if novelty == 0 || novelty > document.seq_len {
                bail!(
                    "{} says novelty {}, outside 1..={}: the context of the scored position is \
                     at most the rest of the window",
                    path.display(),
                    novelty,
                    document.seq_len
                );
            }
            if tokenizer.vocab_size() == 0 {
                bail!(
                    "{} records a 0-token vocabulary: no id can index a logits row, regenerate \
                     the corpus with the assets it was actually tokenized with",
                    path.display()
                );
            }
            if document.train_sequences == 0
                || document.val_sequences == 0
                || document.val_anti_sequences == 0
            {
                bail!(
                    "{} records an empty split ({} train / {} held out / {} anti): one of the \
                     three files cannot be scored, regenerate the corpus",
                    path.display(),
                    document.train_sequences,
                    document.val_sequences,
                    document.val_anti_sequences
                );
            }
        }
        other => bail!(
            "{} declares kind {other:?}; this build scores {KIND} and {CORPUS_KIND}",
            path.display()
        ),
    }
    Ok(document)
}

fn validate(cfg: &FrogConfig) -> Result<()> {
    if cfg.digits == 0 || cfg.digits > 9 {
        bail!("--digits must be in 1..=9, got {}", cfg.digits);
    }
    if cfg.modulus < 2 {
        bail!(
            "--modulus must be at least 2, got {}: a modulus of 1 makes every answer 0 and \
             there is no task left",
            cfg.modulus
        );
    }
    // Every operand and the answer are written with exactly `digits` characters, so the
    // largest representable value bounds the modulus.
    let limit = 10u32.pow(cfg.digits as u32) - 1;
    if cfg.modulus > limit {
        bail!(
            "--modulus {} does not fit {} digits (max {}); raise --digits or lower --modulus",
            cfg.modulus,
            cfg.digits,
            limit
        );
    }
    // Written as a negated range so a NaN fraction is rejected instead of passing a `>` test.
    if !(cfg.train_fraction > 0.0 && cfg.train_fraction < 1.0) {
        bail!(
            "--train-fraction must be in (0, 1), got {}: 0 leaves no training data and 1 leaves \
             nothing held out",
            cfg.train_fraction
        );
    }
    if !(cfg.bias_fraction >= 0.0 && cfg.bias_fraction <= 1.0) {
        bail!(
            "--bias-fraction must be in [0, 1], got {}: 0 is the unbiased control run and 1 \
             removes every large-b line from training",
            cfg.bias_fraction
        );
    }
    if cfg.bias_max_b < 1 || cfg.bias_max_b >= cfg.modulus {
        bail!(
            "--bias-max-b must be in 1..modulus ({}), got {}: 0 leaves the shortcut with nothing \
             to cover and modulus or more leaves the anti split empty",
            cfg.modulus,
            cfg.bias_max_b
        );
    }
    Ok(())
}

fn validate_corpus(cfg: &CorpusTaskConfig) -> Result<()> {
    if cfg.seq_len < 2 {
        bail!(
            "--seq-len must be at least 2, got {}: the span is the last position, and a window \
             that short leaves no context for the anti split to test",
            cfg.seq_len
        );
    }
    if cfg.novelty < 1 || cfg.novelty > cfg.seq_len {
        bail!(
            "--novelty must be in 1..={}, got {}: the context of the scored position is at most \
             the rest of the window",
            cfg.seq_len,
            cfg.novelty
        );
    }
    if !(cfg.train_fraction > 0.0 && cfg.train_fraction < 1.0) {
        bail!(
            "--train-fraction must be in (0, 1), got {}: 0 leaves no training data and 1 leaves \
             nothing held out",
            cfg.train_fraction
        );
    }
    // The ids are checked before anything is written. A corpus encoded with one vocabulary and
    // read with another is the failure this whole block exists for: every id past the table is
    // an out-of-range target the cross-entropy kernel reads without a bounds check.
    let vocab = cfg.tokenizer.vocab_size();
    for (index, &token) in cfg.tokens.iter().enumerate() {
        if token as usize >= vocab {
            bail!(
                "corpus {} holds token {token} at index {index}, outside the {vocab}-token \
                 vocabulary named on the command line: the ids were produced by a different \
                 tokenizer than the one passed with --bpe-assets or --byte",
                cfg.corpus.display()
            );
        }
    }
    Ok(())
}

/// `task.json` for the corpus kind is written by `generate_corpus`; this only reports it.
fn report_corpus(summary: &CorpusSummary, cfg: &CorpusTaskConfig, out_dir: &Path) {
    let (dir, exe) = command_paths(out_dir);
    let (start, end) = summary.answer_span;
    let tokenizer = match &cfg.tokenizer {
        TokenizerSpec::Byte { vocab_size, .. } => format!("byte, {vocab_size} tokens"),
        TokenizerSpec::Bpe {
            assets, vocab_size, ..
        } => format!("BPE, {vocab_size} tokens ({})", assets.display()),
    };

    println!();
    println!("  {}", format!("Frog task: {CORPUS_KIND}").cyan().bold());
    println!("  {}", "─".repeat(78).dimmed());
    println!(
        "  {:<18} {} ({} tokens)",
        "Corpus".dimmed(),
        cfg.corpus.display(),
        summary.corpus_tokens
    );
    println!("  {:<18} {tokenizer}", "Tokenizer".dimmed());
    println!(
        "  {:<18} {} tokens, answer span [{}, {}) (the last token only)",
        "Sequence length".dimmed(),
        summary.seq_len,
        start,
        end
    );
    println!(
        "  {:<18} {} tokens of context that must be unseen to count as novel",
        "Novelty".dimmed(),
        summary.novelty
    );
    println!("  {}", "─".repeat(78).dimmed());
    println!(
        "  {:<18} {} windows, the first {} of {} tokens ({:.1}% of the corpus)",
        "Train".dimmed(),
        summary.train_sequences,
        summary.train_tokens,
        summary.corpus_tokens,
        100.0 * summary.train_tokens as f32 / summary.corpus_tokens.max(1) as f32
    );
    println!(
        "  {:<18} {} windows, {} tokens after the split",
        "Held out".dimmed(),
        summary.val_sequences,
        summary.eval_tokens
    );
    println!(
        "  {:<18} {} windows ({:.1}% of held out), last-token context unseen in training",
        "Anti-shortcut".dimmed(),
        summary.val_anti_sequences,
        summary.novel_share * 100.0
    );
    println!(
        "  {:<18} {} distinct of {} contexts hashed in the training stream",
        "Contexts".dimmed(),
        summary.distinct_contexts,
        summary.train_contexts
    );
    println!("  {}", "─".repeat(78).dimmed());
    println!("  {}", slashes(&summary.path_task));
    println!();

    // The two numbers read differently depending on how much of the tail is novel, and the shape
    // of the split is the first thing to look at before trusting either of them.
    if summary.novel_share > 0.98 {
        println!(
            "  Note: {:.1}% of held-out windows are novel, so held_out and anti measure the same",
            summary.novel_share * 100.0
        );
        println!(
            "  thing here: this corpus repeats itself too little for novelty {} to separate \
             memorised from transfer.",
            summary.novelty
        );
    } else if summary.novel_share < 0.05 {
        println!(
            "  Note: only {:.1}% of held-out windows are novel, so almost the whole tail follows",
            summary.novel_share * 100.0
        );
        println!(
            "  phrases the training region already contains. Raise --novelty or lower \
             --train-fraction before reading an anti number from this split."
        );
    }
    println!();

    println!("  Train on it:");
    println!(
        "    cd \"{}\" && \"{}\" train --task task.json --steps 3000 --eval-every 150 \\\n      \
         --eval-batches 16 --batch-size 16 --hidden-dim 192 --num-layers 6 --num-heads 6 \\\n      \
         --intermediate-dim 512 --lr 1e-3 --lr-min 1e-3 --gpu-duty 100 --seed {} \\\n      \
         --checkpoint-dir ckpt --metrics-file metrics.jsonl",
        dir, exe, cfg.seed
    );
    println!();
}

/// Fisher-Yates on the shared stream. Every draw is `next_below`, so the permutation is a
/// function of the seed alone.
fn shuffle<T>(items: &mut [T]) {
    for i in (1..items.len()).rev() {
        let j = rng::next_below(i + 1);
        items.swap(i, j);
    }
}

/// One file: the anchor newline, then one `a+b=c\n` line per pair.
fn write_pairs(path: &Path, pairs: &[(u32, u32)], modulus: u32, digits: usize) -> Result<()> {
    let mut tokens: Vec<u32> = Vec::with_capacity(1 + pairs.len() * (3 * digits + 3));
    tokens.push(b'\n' as u32);
    for &(a, b) in pairs {
        push_digits(&mut tokens, a, digits);
        tokens.push(b'+' as u32);
        push_digits(&mut tokens, b, digits);
        tokens.push(b'=' as u32);
        push_digits(&mut tokens, (a + b) % modulus, digits);
        tokens.push(b'\n' as u32);
    }
    write_ids(path, &tokens)
}

/// One aligned file: the first id of the first window as the anchor, then every window whole.
/// A relative start list would leave the scored position at a different offset in each sample;
/// this is the same construction as the modadd files, so the loader's aligned sampler applies.
fn write_windows(path: &Path, tokens: &[u32], starts: &[usize], seq_len: usize) -> Result<()> {
    let mut file: Vec<u32> = Vec::with_capacity(1 + starts.len() * seq_len);
    file.push(tokens[starts[0]]);
    for &start in starts {
        file.extend_from_slice(&tokens[start..start + seq_len]);
    }
    write_ids(path, &file)
}

fn write_ids(path: &Path, ids: &[u32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for id in ids {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// Read a pre-tokenized corpus: little-endian u32 ids, four bytes each. The generator holds the
/// whole stream in memory because the novelty table needs every context anyway, so this is the
/// offline path and not the streaming one the trainer uses.
fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let bytes = fs::read(path).with_context(|| format!("reading corpus {}", path.display()))?;
    if bytes.is_empty() {
        bail!("corpus {} is empty", path.display());
    }
    if bytes.len() % 4 != 0 {
        bail!(
            "corpus {} is {} bytes, not a multiple of 4 (u32 ids): the file is truncated or was \
             not written by the tokenizer prep step",
            path.display(),
            bytes.len()
        );
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

/// FNV-1a over the little-endian bytes of the ids.
///
/// The novelty table holds every training context under one 64-bit hash. A collision can only
/// mark a novel context as seen, which drops that window from the anti split: the direction it
/// fails in costs sample and never admits a memorised window. At nine million keys the expected
/// number of colliding pairs is about two in a million.
fn fnv1a(ids: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &id in ids {
        for byte in id.to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Zero-padded decimal, one token per character. `validate` bounds the value by the digit
/// count, so the format never widens.
fn push_digits(out: &mut Vec<u32>, value: u32, digits: usize) {
    let text = format!("{value:0width$}", width = digits);
    out.extend(text.bytes().map(u32::from));
}

fn report(summary: &FrogSummary, cfg: &FrogConfig, out_dir: &Path) {
    // The command below has to agree with itself: one evaluation pass over val.bin is
    // `ceil(val / batch)` frozen batches, and the batch size is written into the command.
    const BATCH: usize = 64;
    let eval_batches = summary.val_sequences.div_ceil(BATCH).max(1);

    let (dir, exe) = command_paths(out_dir);
    let (start, end) = summary.answer_span;

    println!();
    println!("  {}", format!("Frog task: {KIND}").cyan().bold());
    println!("  {}", "─".repeat(78).dimmed());
    println!("  {:<18} {}", "Modulus".dimmed(), cfg.modulus);
    println!("  {:<18} {}", "Digits".dimmed(), cfg.digits);
    println!(
        "  {:<18} {} tokens: {} characters per line plus its newline",
        "Sequence length".dimmed(),
        summary.seq_len,
        3 * cfg.digits + 2
    );
    println!(
        "  {:<18} [{}, {}) of each window (the c digits)",
        "Answer span".dimmed(),
        start,
        end
    );
    println!("  {}", "─".repeat(78).dimmed());
    println!(
        "  {:<18} {} sequences, {:.1}% with b < {}, {} distinct pairs",
        "Train".dimmed(),
        summary.train_sequences,
        summary.train_shortcut_share * 100.0,
        cfg.bias_max_b,
        summary.distinct_train_pairs
    );
    println!(
        "  {:<18} {} sequences, uniform over all {} pairs",
        "Validation".dimmed(),
        summary.val_sequences,
        (cfg.modulus as usize) * (cfg.modulus as usize)
    );
    println!(
        "  {:<18} {} sequences, uniform over b >= {} (the shortcut cannot serve these)",
        "Anti-shortcut".dimmed(),
        summary.val_anti_sequences,
        cfg.bias_max_b
    );
    println!("  {}", "─".repeat(78).dimmed());
    println!("  {}", summary.path_task.display());
    println!();

    // The paths are printed as forward-slash absolute paths for copy-paste: `cd` first so the
    // run's working directory is the corpus directory, where no BPE assets can be discovered
    // next to the corpus and turn a 320-token byte vocabulary into a 2048-token BPE one.
    println!("  Train on it:");
    println!(
        "    cd \"{}\" && \"{}\" train --task task.json --steps 8000 --eval-every 50 \\\n      \
         --eval-batches {} --seq-len {} --batch-size {} --hidden-dim 128 \\\n      \
         --num-layers 2 --intermediate-dim 256 --lr 1e-3 --lr-min 1e-3 \\\n      \
         --weight-decay 1.0 --seed {}",
        dir, exe, eval_batches, summary.seq_len, BATCH, cfg.seed
    );
    println!();
}

/// The output directory and this binary as copy-pasteable forward-slash paths. `cd` first, so
/// the run's working directory is the corpus directory and no BPE assets sitting next to the
/// project root are auto-discovered into a byte-tokenizer corpus.
fn command_paths(out_dir: &Path) -> (String, String) {
    let absolute = if out_dir.is_absolute() {
        out_dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(out_dir))
            .unwrap_or_else(|_| out_dir.to_path_buf())
    };
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("PolarisThink"));
    (slashes(&absolute), slashes(&exe))
}

fn slashes(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// CLI shape of `task`. It lives here rather than in `cli/` because the whole command is one
/// self-contained generator: nothing else in the engine knows about it.
#[derive(clap::Parser, Debug)]
pub struct TaskArgs {
    /// Task kind: frog.modadd (synthetic addition) or frog.corpus (a pre-tokenized text stream)
    #[arg(long, default_value = KIND)]
    pub kind: String,

    /// Modulus of the addition: every pair of operands below it is enumerated once
    #[arg(long, default_value_t = 97)]
    pub modulus: u32,

    /// Decimal digits per number, zero padded
    #[arg(long, default_value_t = 3)]
    pub digits: usize,

    /// Share of the TRAINING split whose second operand is small, i.e. reachable by the shortcut
    #[arg(long, default_value_t = 0.9)]
    pub bias_fraction: f32,

    /// The shortcut region: second operands below are what the training split is rich in and
    /// the anti-shortcut split excludes
    #[arg(long, default_value_t = 4)]
    pub bias_max_b: u32,

    /// Share of the pairs (frog.modadd) or of the token positions (frog.corpus) that goes into
    /// the training split; the rest is evaluation material
    #[arg(long, default_value_t = 0.5)]
    pub train_fraction: f32,

    /// Source corpus for frog.corpus: little-endian u32 token ids, four bytes each
    #[arg(long, value_name = "FILE_BIN")]
    pub corpus: Option<PathBuf>,

    /// BPE assets the corpus was tokenized with; frog.corpus records the path in task.json
    #[arg(long, value_name = "ASSETS_JSON")]
    pub bpe_assets: Option<PathBuf>,

    /// The corpus ids are raw byte ids under the built-in 320-token byte table
    #[arg(long)]
    pub byte: bool,

    /// Window length of frog.corpus, in tokens
    #[arg(long, default_value_t = 256)]
    pub seq_len: usize,

    /// frog.corpus: how many tokens of context must be unseen in training for a window to be
    /// novel. Small values make almost everything novel, which turns the anti split into a
    /// second held-out split
    #[arg(long, default_value_t = 8)]
    pub novelty: usize,

    /// Seed of the split shuffle (frog.modadd) or of the recorded document (frog.corpus, whose
    /// split is a function of the token positions and does not depend on it)
    #[arg(long, default_value_t = 1)]
    pub seed: u64,

    /// Directory the three corpora and task.json are written into
    #[arg(long, default_value = "experiments/frog")]
    pub out_dir: PathBuf,
}

/// Writes the corpus bundle and prints the command that trains on it.
pub fn run_task(args: &TaskArgs) -> anyhow::Result<()> {
    match args.kind.as_str() {
        KIND => {
            if args.corpus.is_some() || args.bpe_assets.is_some() || args.byte {
                bail!(
                    "--corpus, --bpe-assets and --byte belong to {CORPUS_KIND}; {KIND} writes its \
                     own byte ids and would ignore them"
                );
            }
            let cfg = FrogConfig {
                modulus: args.modulus,
                digits: args.digits,
                train_fraction: args.train_fraction,
                bias_fraction: args.bias_fraction,
                bias_max_b: args.bias_max_b,
                seed: args.seed,
            };
            generate_frog(&cfg, &args.out_dir).map(|_| ())
        }
        CORPUS_KIND => run_corpus_task(args),
        other => bail!("unknown task kind {other:?}; the kinds are {KIND} and {CORPUS_KIND}"),
    }
}

fn run_corpus_task(args: &TaskArgs) -> Result<()> {
    let corpus = args.corpus.as_deref().with_context(|| {
        format!("{CORPUS_KIND} needs --corpus <file.bin>: the split is taken over a token stream")
    })?;
    // The tokenizer is a statement about how the ids were produced, so exactly one of the two
    // has to be made. Guessing byte ids for a BPE corpus is the silent-corruption case.
    let tokenizer = match (args.bpe_assets.as_deref(), args.byte) {
        (Some(_), true) => bail!(
            "--bpe-assets and --byte are two different statements about the same corpus; pass \
             exactly one"
        ),
        (None, false) => bail!(
            "name the tokenizer the corpus was written with: --bpe-assets <assets.json> for BPE \
             ids, or --byte for raw byte ids. {CORPUS_KIND} will not guess"
        ),
        (Some(assets), false) => {
            let bpe = BpeTokenizer::from_assets_file(assets)
                .with_context(|| format!("loading BPE assets {}", assets.display()))?;
            // Recorded absolute, because the printed training command `cd`s into the task
            // directory and a relative asset path would resolve against the wrong place. A task
            // document that was moved keeps working: `TokenizerSpec::load` falls back to the
            // path as written.
            let assets = if assets.is_absolute() {
                assets.to_path_buf()
            } else {
                std::env::current_dir()
                    .map(|cwd| cwd.join(assets))
                    .unwrap_or_else(|_| assets.to_path_buf())
            };
            TokenizerSpec::Bpe {
                assets,
                vocab_size: bpe.vocab_size,
                bos_token: bpe.bos_token,
                eos_token: bpe.eos_token,
            }
        }
        (None, true) => {
            let byte = ByteTokenizer::new();
            TokenizerSpec::Byte {
                vocab_size: byte.vocab_size,
                bos_token: byte.bos_token,
                eos_token: byte.eos_token,
                pad_token: byte.pad_token,
            }
        }
    };

    let cfg = CorpusTaskConfig {
        corpus: corpus.to_path_buf(),
        tokens: read_ids(corpus)?,
        tokenizer,
        seq_len: args.seq_len,
        novelty: args.novelty,
        train_fraction: args.train_fraction,
        seed: args.seed,
    };
    generate_corpus(&cfg, &args.out_dir).map(|_| ())
}

/// Everything the trainer needs from a task directory: the aligned training stream, the three
/// frozen evaluation sets and the span to score.
///
/// The splits are read through separate loaders on purpose. The training loader draws random
/// windows from the shared RNG stream, so building the evaluation sets through it would shift
/// the batch sequence of the run; these walk their file in order and touch no RNG. The one
/// exception is the training probe: it is drawn from the training loader, but by stride, which
/// makes no draw either, and it is the only way to measure the whole training region.
pub struct TaskCorpus {
    pub label: String,
    pub loader: DataLoader,
    pub seq_len: usize,
    pub eval_data: Vec<(Vec<u32>, Vec<u32>)>,
    pub anti_data: Vec<(Vec<u32>, Vec<u32>)>,
    pub probe_data: Vec<(Vec<u32>, Vec<u32>)>,
    pub answer_span: (usize, usize),
    /// The tokenizer `task.json` names. The model's vocabulary is taken from here, which is what
    /// keeps a BPE corpus from being trained with the byte table.
    pub tokenizer: Tokenizer,
}

/// Reads `task.json` and the three corpora beside it.
pub fn load_corpus(
    task_path: &Path,
    batch_size: usize,
    eval_batches: usize,
) -> Result<TaskCorpus> {
    let task = read_task(task_path)?;
    let dir = task_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let train_path = dir.join("train.bin");
    let val_path = dir.join("val.bin");
    let anti_path = dir.join("val_anti.bin");

    // The document decides the tokenizer, and every split is checked against it below. The
    // modadd files are byte ids by construction and record no tokenizer, so byte is the only
    // reading of them.
    let tokenizer = match task.tokenizer.as_ref() {
        Some(spec) => spec.load(dir)?,
        None => Tokenizer::Byte(ByteTokenizer::new()),
    };
    let vocab = tokenizer.vocab_size();

    let mut loader = DataLoader::from_binary_file_aligned(&train_path, batch_size, task.seq_len)
        .with_context(|| format!("opening the aligned training corpus {}", train_path.display()))?;
    if let Err(problem) = loader.validate_tokens(vocab) {
        bail!(
            "the training split {} does not fit the tokenizer the task records: {problem}",
            train_path.display()
        );
    }

    let take = |path: &Path, what: &str| -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
        let mut split =
            DataLoader::from_binary_file_aligned_sequential(path, batch_size, task.seq_len)
                .with_context(|| format!("opening the {what} split {}", path.display()))?;
        if let Err(problem) = split.validate_tokens(vocab) {
            bail!(
                "the {what} split {} does not fit the tokenizer the task records: {problem}",
                path.display()
            );
        }
        let mut batches = Vec::with_capacity(eval_batches);
        for _ in 0..eval_batches {
            batches.push(split.next_batch());
        }
        Ok(batches)
    };

    let eval_data = take(&val_path, "held-out")?;
    let anti_data = take(&anti_path, "anti-shortcut")?;
    // The training probe comes from train.bin without disturbing the training draws, but by
    // stride across every window of it. Walking the file in order only ever reported its head,
    // so `train` scored the opening slice of the corpus instead of the region the model was
    // trained on and could come out below `held_out`. `strided_batches` draws nothing from the
    // shared RNG stream and leaves the loader's order alone, so the training sequence of the
    // run is untouched; it also re-reads ids of the file checked above, so it needs no second
    // validation scan of a multi-gigabyte corpus.
    let probe_data = loader.strided_batches(eval_batches);

    let unit = if task.kind == CORPUS_KIND {
        "windows"
    } else {
        "sequences"
    };
    println!(
        "  🐸 Task {}: {} train / {} held out / {} anti-shortcut {unit}, vocabulary {vocab}, \
         answer span {}..{}",
        task.kind,
        task.train_sequences,
        task.val_sequences,
        task.val_anti_sequences,
        task.answer_span[0],
        task.answer_span[1]
    );
    println!(
        "     training probe: {} batches strided across all {} training windows, not the head \
         of train.bin",
        probe_data.len(),
        task.train_sequences
    );
    if let Some(novelty) = task.novelty {
        println!(
            "     anti-shortcut windows are the ones whose last {novelty}-token context never \
             occurs in train.bin"
        );
    }

    Ok(TaskCorpus {
        label: task_path.display().to_string(),
        loader,
        seq_len: task.seq_len,
        eval_data,
        anti_data,
        probe_data,
        answer_span: task.answer_span(),
        tokenizer,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A task directory that removes itself at the end of the test, pass or fail.
    struct TempTask(PathBuf);

    impl TempTask {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempTask {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// One aligned corpus file: the first id as the anchor, then `windows` whole `seq_len`-id
    /// windows, all inside the 320-token byte table. The `salt` shifts the id sequence so a
    /// window read from an offset other than the expected one cannot compare equal to it.
    fn write_aligned(path: &Path, seq_len: usize, windows: usize, salt: u32) {
        let tokens = 1 + windows * seq_len;
        let ids: Vec<u32> = (0..tokens)
            .map(|index| (salt + (index as u32) * 13) % 320)
            .collect();
        write_ids(path, &ids).expect("writing an aligned fixture corpus");
    }

    #[test]
    fn load_corpus_probes_the_whole_training_region() {
        let seq_len = 8usize;
        let windows = 40usize;
        let batch_size = 2usize;
        let eval_batches = 4usize;

        let mut dir = std::env::temp_dir();
        dir.push(format!("polaris_task_probe_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("creating the task fixture directory");
        let dir = TempTask(dir);

        let train = dir.path().join("train.bin");
        let held = dir.path().join("val.bin");
        let anti = dir.path().join("val_anti.bin");
        write_aligned(&train, seq_len, windows, 1);
        write_aligned(&held, seq_len, windows, 2);
        write_aligned(&anti, seq_len, windows, 3);

        let span = corpus_span(seq_len);
        let document = serde_json::json!({
            "kind": CORPUS_KIND,
            "seq_len": seq_len,
            "answer_span": [span.0, span.1],
            "train_sequences": windows,
            "val_sequences": windows,
            "val_anti_sequences": windows,
            "train_fraction": 0.5,
            "seed": 1,
            "novelty": 4,
            "tokenizer": {
                "kind": "byte",
                "vocab_size": 320,
                "bos_token": 256,
                "eos_token": 257,
                "pad_token": 258
            }
        });
        let task_path = dir.path().join("task.json");
        fs::write(
            &task_path,
            serde_json::to_string_pretty(&document).expect("serializing the task fixture"),
        )
        .expect("writing task.json");

        let corpus = load_corpus(&task_path, batch_size, eval_batches)
            .expect("a well-formed task document loads without a device");

        // The probe really goes through the strided path on train.bin.
        let mut strided = DataLoader::from_binary_file_aligned(&train, batch_size, seq_len)
            .expect("the train fixture is an anchor plus whole windows");
        assert_eq!(corpus.probe_data, strided.strided_batches(eval_batches));
        assert_eq!(corpus.probe_data.len(), eval_batches);

        // Regression guard for the defect: a head-only walk of train.bin is what the probe used
        // to be, and it is a different set of windows.
        let mut head = DataLoader::from_binary_file_aligned_sequential(&train, batch_size, seq_len)
            .expect("the train fixture is an anchor plus whole windows");
        let head_batches: Vec<(Vec<u32>, Vec<u32>)> =
            (0..eval_batches).map(|_| head.next_batch()).collect();
        assert_ne!(
            corpus.probe_data, head_batches,
            "the training probe is still walking the head of train.bin"
        );

        // Held-out and anti are untouched: each still walks its own file from its first window.
        let mut held_loader =
            DataLoader::from_binary_file_aligned_sequential(&held, batch_size, seq_len)
                .expect("the held-out fixture is an anchor plus whole windows");
        let expected_held: Vec<(Vec<u32>, Vec<u32>)> =
            (0..eval_batches).map(|_| held_loader.next_batch()).collect();
        assert_eq!(corpus.eval_data, expected_held);

        let mut anti_loader =
            DataLoader::from_binary_file_aligned_sequential(&anti, batch_size, seq_len)
                .expect("the anti fixture is an anchor plus whole windows");
        let expected_anti: Vec<(Vec<u32>, Vec<u32>)> =
            (0..eval_batches).map(|_| anti_loader.next_batch()).collect();
        assert_eq!(corpus.anti_data, expected_anti);

        assert_eq!(corpus.answer_span, span);
        assert_eq!(corpus.seq_len, seq_len);
    }
}
