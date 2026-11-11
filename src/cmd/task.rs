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

use crate::rng;
use crate::data::DataLoader;
use anyhow::{bail, Context, Result};
use colored::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// `kind` in `task.json`. A reader that does not know this string must refuse the file rather
/// than guess what the numbers in it mean.
pub const KIND: &str = "frog.modadd";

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
        modulus: cfg.modulus,
        digits: cfg.digits,
        seq_len,
        answer_span: [answer_span.0, answer_span.1],
        bias_fraction: cfg.bias_fraction,
        bias_max_b: cfg.bias_max_b,
        train_sequences: train_pairs.len(),
        val_sequences: val_pairs.len(),
        val_anti_sequences: anti_pairs.len(),
        train_fraction: cfg.train_fraction,
        seed: cfg.seed,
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

/// `task.json`. Serialized by the generator and read back by the trainer, so the schema has one
/// definition; the key order is the documented order, and a reader takes keys by name.
#[derive(Serialize, Deserialize)]
pub struct TaskDocument {
    pub kind: String,
    pub modulus: u32,
    pub digits: usize,
    pub seq_len: usize,
    pub answer_span: [usize; 2],
    pub bias_fraction: f32,
    pub bias_max_b: u32,
    pub train_sequences: usize,
    pub val_sequences: usize,
    pub val_anti_sequences: usize,
    pub train_fraction: f32,
    pub seed: u64,
}

impl TaskDocument {
    /// The span the scorer takes, as the pair `eval_accuracy` expects.
    pub fn answer_span(&self) -> (usize, usize) {
        (self.answer_span[0], self.answer_span[1])
    }
}

/// Read `task.json` back. The `kind` and layout checks are the point of having this function at
/// all: a trainer that accepted any document would happily score a corpus whose answer span was
/// edited by hand, and the numbers would look like a model at chance.
pub fn read_task(path: &Path) -> Result<TaskDocument> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let document: TaskDocument = serde_json::from_str(&text)
        .with_context(|| format!("parsing task {}", path.display()))?;
    if document.kind != KIND {
        bail!(
            "{} declares kind {:?}; this command only scores {KIND}",
            path.display(),
            document.kind
        );
    }
    let (seq_len, span) = layout(document.digits);
    if document.seq_len != seq_len || document.answer_span != [span.0, span.1] {
        bail!(
            "{} says seq_len {} and answer_span {:?}, but {} digits lay out as seq_len {} and \
             span [{}, {}); the file was edited, regenerate the corpus instead",
            path.display(),
            document.seq_len,
            document.answer_span,
            document.digits,
            seq_len,
            span.0,
            span.1
        );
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

    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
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
        "    cd \"{}\" && \"{}\" train --task task.json --steps 8000 --eval-every 50 \\\n      --eval-batches {} --seq-len {} --batch-size {} --hidden-dim 128 \\\n      --num-layers 2 --intermediate-dim 256 --lr 1e-3 --lr-min 1e-3 \\\n      --weight-decay 1.0 --seed {}",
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
    /// Task kind; the only implemented one is frog.modadd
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

    /// The shortcut region: second operands below this are what the training split is rich in
    /// and the anti-shortcut split excludes
    #[arg(long, default_value_t = 4)]
    pub bias_max_b: u32,

    /// Share of all pairs that goes into the training split; the rest is validation
    #[arg(long, default_value_t = 0.5)]
    pub train_fraction: f32,

    /// Seed of the split shuffle; the same seed reproduces the three files exactly
    #[arg(long, default_value_t = 1)]
    pub seed: u64,

    /// Directory the three corpora and task.json are written into
    #[arg(long, default_value = "experiments/frog")]
    pub out_dir: PathBuf,
}

/// Writes the corpus bundle and prints the command that trains on it.
pub fn run_task(args: &TaskArgs) -> anyhow::Result<()> {
    if args.kind != KIND {
        anyhow::bail!("unknown task kind {:?}; the only one is {KIND}", args.kind);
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

/// Everything the trainer needs from a task directory: the aligned training stream, the three
/// frozen evaluation sets and the span to score.
///
/// The splits are read through separate loaders on purpose. The training loader draws random
/// windows from the shared RNG stream, so building the evaluation sets through it would shift
/// the batch sequence of the run; these walk their file in order and touch no RNG.
pub struct TaskCorpus {
    pub label: String,
    pub loader: DataLoader,
    pub seq_len: usize,
    pub eval_data: Vec<(Vec<u32>, Vec<u32>)>,
    pub anti_data: Vec<(Vec<u32>, Vec<u32>)>,
    pub probe_data: Vec<(Vec<u32>, Vec<u32>)>,
    pub answer_span: (usize, usize),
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

    let loader = DataLoader::from_binary_file_aligned(&train_path, batch_size, task.seq_len)
        .with_context(|| format!("opening the aligned training corpus {}", train_path.display()))?;

    let mut take = |path: &Path, what: &str| -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
        let mut split =
            DataLoader::from_binary_file_aligned_sequential(path, batch_size, task.seq_len)
                .with_context(|| format!("opening the {what} split {}", path.display()))?;
        let mut batches = Vec::with_capacity(eval_batches);
        for _ in 0..eval_batches {
            batches.push(split.next_batch());
        }
        Ok(batches)
    };

    let eval_data = take(&val_path, "held-out")?;
    let anti_data = take(&anti_path, "anti-shortcut")?;
    // The training probe comes from train.bin through its own sequential loader: it has to show
    // what the model does on the data it was trained on, without disturbing the training draws.
    let probe_data = take(&train_path, "training probe")?;

    println!(
        "  🐸 Task {}: {} train / {} held out / {} anti-shortcut sequences, answer span {}..{}",
        task.kind,
        task.train_sequences,
        task.val_sequences,
        task.val_anti_sequences,
        task.answer_span[0],
        task.answer_span[1]
    );

    Ok(TaskCorpus {
        label: task_path.display().to_string(),
        loader,
        seq_len: task.seq_len,
        eval_data,
        anti_data,
        probe_data,
        answer_span: task.answer_span(),
    })
}
