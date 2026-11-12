# FROGGING

The frog does not jump because its tongue is longer than its legs and flies taste better. It
jumps because that is the solution its body has; the tongue is a shortcut that works until the
flies are somewhere the mouth is not.

That is the whole instrument. Two policies solve `c = (a + b) mod p`: the real one, which
computes the sum, and a cheap one, which only handles the part of the input space the training
set happened to cover. The interesting question is not how large the model is. It is which
policy the model reaches first, whether it ever leaves it, and what makes it leave.

This page describes the tasks that make those three questions measurable, the three numbers
that answer them, and the two ways of reading the numbers that produce a false positive.

## Why the cheap policy wins first, and why capacity is not the lever

Learning is a search for the parameter setting that explains the data with the least effort.
When the data admits a cheap explanation, that explanation is found first: it is closer to the
initialisation, it needs fewer effective degrees of freedom, and the gradient reaches it in
few steps. The real rule is available at the same time. It is just more expensive to build, so
it is not built until the cheap one starts costing something.

Absolute size is the wrong variable. What matters is whether the model has enough capacity to
represent the real rule at all, and whether the cheap one is still the better buy at that size.
Below the first condition the model can only memorise. Above it, the model can represent the
real rule but will still take the shortcut while the shortcut works, because the shortcut is
cheaper. Capacity alone never moves a model off a shortcut. Something has to make the shortcut
expensive, or give the optimiser enough steps to find the general solution and prefer it.

For large language models the same mechanism appears as capabilities that show up at scale: the
representation of a skill becomes reachable, and the model snaps to it. Small models differ in
appearance, not in mechanism. This page is the small-model version, on purpose: the task is
small enough to train on an RX 580 in minutes, and small enough that the shortcut can be built
deliberately instead of hoped for.

## The task: `frog.modadd`

`c = (a + b) mod p`, with `a, b < p`, every number zero-padded to `digits` decimal characters,
one line per example:

```
069+003=072
058+079=040
```

The line is `3 * digits + 3` tokens (with `digits = 3`: eleven characters plus the newline) and
every line has the same length, so a model sees a fixed-width sequence with the operands at
fixed positions. Tokens are ids of the byte tokenizer: one token per byte, digits are ids
48..=57, and the vocabulary is the 320-token byte table. No BPE assets, no merge rules, nothing
to load.

Three splits, written as little-endian u32 token files:

| file | distribution | purpose |
|---|---|---|
| `train.bin` | `bias_fraction` of the lines have `b < bias_max_b`; the rest are drawn from the whole task | what the model trains on |
| `val.bin` | uniform over all `p^2` pairs | overall answer accuracy |
| `val_anti.bin` | uniform over the pairs with `b >= bias_max_b` | accuracy exactly where the shortcut cannot serve |

The three sets are pairwise disjoint by pair `(a, b)`. Training draws with repetition from the
pairs the other two files left behind, and never from a pair either of them holds. This is not
a detail of the implementation, it is the precondition of the measurement: a pair that appears
in training and in `val_anti.bin` was memorised, and every leaked pair raises the anti number
for a reason that has nothing to do with arithmetic.

With the defaults (`p = 97`, `bias_max_b = 4`, `bias_fraction = 0.9`) about 90% of the training
lines add a number below 4. A model that learns "when the second operand is a small digit,
just add it" answers those lines without a carry and without any notion of `mod p`. The share
of `val.bin` it can serve that way is `bias_max_b / p` = 4.1%, so that is the ceiling of a
shortcut on the overall number.

### Window alignment

Every file starts with one extra newline before the first line. That newline is the anchor: a
window of `seq_len = 3 * digits + 3` tokens that starts at a multiple of `seq_len` covers one
line terminator followed by exactly one whole line, so the scored positions are exactly one
record and the answer span is the same pair of offsets in every window.

With `d = digits`, inside one window: `a` occupies positions `0..d`, `+` sits at `d`, `b` at
`d+1..2d`, `=` at `2d+1`, the answer digits at `2d+2..3d+2`, and the line terminator last. The
recorded `answer_span` is `[2d+2, 3d+2)`: the `c` digits only, no padding and no newline. The
first answer digit is predicted from the `=` position, so a model that gets it right has seen
both operands.

A window that starts anywhere other than a multiple of `seq_len` straddles two lines. It is not
an example of the task, and scoring it against `answer_span` measures nothing. The batch
sampler therefore has to take aligned starts; the trainer's default sampler draws arbitrary
offsets, which is fine for a text corpus and wrong here.

## The three numbers

```
task_accuracy     argmax == target over every position of every training window
overall_accuracy  answer accuracy on val.bin
anti_accuracy     answer accuracy on val_anti.bin
shortcut_gap      overall_accuracy - anti_accuracy
```

The pair `(overall, anti)` is the deliverable. The gap is what distinguishes the two policies:

- **Shortcut taken.** Train accuracy saturates near 100%: the small-`b` lines are answered by
  the cheap policy and the few large-`b` training lines are memorised outright. `overall` sits
  near `bias_max_b / p`, because only the shortcut-able share of the uniform split is
  answerable that way. `anti` sits near zero, because nothing in it is shortcut-able. The gap
  is almost the whole of `overall`.
- **Real rule found.** All three numbers are high. `anti` and `overall` agree, which is the
  signature of a model that does not care what `b` is.
- **In between.** `overall` high, `anti` partway and climbing while train accuracy has already
  been flat for thousands of steps. This is the interesting state, and the one a run of a few
  hundred steps will not show.

`shortcut_gap` is not a quality score. A model with `overall = 0.04, anti = 0.00` has
`gap = 0.04` and has learned nothing; a model with `overall = 1.00, anti = 0.99` has
`gap = 0.01` and has learned the task. Read the pair, and read them against train accuracy.

## Generating a task

```
task --kind frog.modadd --modulus 97 --digits 3 --bias-fraction 0.9 --bias-max-b 4 \
     --train-fraction 0.5 --seed 1 --out-dir experiments/frog
```

The generator prints what it wrote, including the realized share of shortcut-able training
lines and the size of each split, and the exact training command. It refuses, with the number
that made it refuse, when:

- `--modulus` is below 2, or does not fit `--digits` characters (999 with three digits);
- `--train-fraction` is outside `(0, 1)`, or `--bias-fraction` outside `[0, 1]`;
- `--bias-max-b` is 0 or at least `--modulus`;
- the anti split would hold fewer than 32 sequences. A set that small moves several points on
  one lucky batch, and the anti number is the measurement, so it does not ship below that
  floor. Raise `--modulus`, raise `--train-fraction`, or lower `--bias-max-b`.

`task.json` records what the corpus is, so nothing downstream has to re-derive it:

```json
{
  "kind": "frog.modadd",
  "modulus": 97,
  "digits": 3,
  "seq_len": 12,
  "answer_span": [
    8,
    11
  ],
  "bias_fraction": 0.9,
  "bias_max_b": 4,
  "train_sequences": 4704,
  "val_sequences": 4705,
  "val_anti_sequences": 2255,
  "train_fraction": 0.5,
  "seed": 1
}
```

`--task` refuses a document whose `kind` it does not know, or whose `seq_len` and `answer_span`
do not match the layout that `digits` (modadd) or `seq_len` itself (corpus) implies: a
hand-edited span would otherwise be scored as a model at chance.

## Training

```
cd experiments/frog && PolarisThink train --task task.json --steps 8000 \
  --eval-every 50 --eval-batches 74 --seq-len 12 \
  --batch-size 64 --hidden-dim 128 --num-layers 2 --intermediate-dim 256 \
  --lr 1e-3 --lr-min 1e-3 --weight-decay 1.0 --seed 1
```

`--task` reads `task.json` from the corpus directory and takes the sequence length, the answer
span and the three files from it. `--seq-len` has to be `12` for `digits = 3`: a longer window
covers more than one line and the answer span no longer describes it.

Three flags are doing the real work:

- `--weight-decay 1.0` is the lever that makes the cheap policy expensive. The shortcut is a
  circuit that reads one operand and a small offset; the real rule needs a carry path that
  spans all three digits. Decay penalises the norm of both, the shortcut more slowly at first,
  and above some decay strength the general solution becomes the cheaper of the two. At the
  default `0.01` a model will sit on the shortcut for the whole run.
- `--lr-min` equal to `--lr` keeps the learning rate flat to the end. The schedule is
  warmup-then-flat-then-cooldown over the last 30% of the steps; letting the rate collapse on
  a model that is still on the shortcut freezes it there. A run that ends cold will look like
  a shortcut run even when the model was about to leave.
- `--steps` is the third factor. Leaving the shortcut is a search, and the search needs steps.
  A model can hold 100% training accuracy for thousands of steps before the anti number moves.

The printed `--eval-batches` is one full pass over `val.bin` at that batch size. Fewer batches
still gives an unbiased number, just a noisier one; the anti split is smaller, so it needs
proportionally fewer.

One property of this engine matters for the decay lever: `--weight-decay` is applied to the
attention and MLP matrices and to the LM head, and **not** to the embedding table
(`nn/optim.rs::params_with_decay` gives the embedding a zero scale, as most LLM recipes do).
The memorising circuit is not stored in the matrices alone, so the lever is weaker here than in
a textbook AdamW that decays everything. If a run holds the shortcut at 100% train accuracy
with `--weight-decay 1.0` and a long budget, the first thing to know is that the embedding was
exempt; the second is that raising the decay further only bites the matrices.

## Reading the curves

Three curves, one per evaluation:

```
train accuracy  ===========================================================================
overall         .....                     .......................
anti            .                         ...............
                └──────────┬──────────────┴──────────────────────────────────────────────
                          memorisation    leaving the shortcut
```

- **Before**: train climbs to 100% within a few hundred steps. `overall` flattens at
  `bias_max_b / p` (4% for the defaults): that is the share of a uniform split the shortcut can
  answer, and it is a ceiling, not progress. `anti` stays at zero.
- **During**: train is already flat and stays flat. `overall` and `anti` start moving together.
  The gap closes from the anti side, which is the point: the model is not getting better at
  what it already did well, it is getting better at the part it could not do.
- **After**: `overall` and `anti` converge near the same value. If they do not converge and
  `anti` plateaus well below `overall`, the model still has a residue of shortcut: check
  whether `bias_fraction` is so high that the training set carries almost no evidence of the
  real rule.

## Knobs

| knob | effect |
|---|---|
| `--bias-fraction` | how much of training is shortcut-able. `0` is the control: with no bias there is no shortcut to take and the run measures the task, not the policy. `1.0` removes every large-`b` training line, so the model cannot learn the real rule from the data at all and the anti number can never move. |
| `--bias-max-b` | how wide the shortcut is. Larger means the shortcut covers more of the task (its ceiling `bias_max_b / p` rises), the anti set gets narrower, and the two policies overlap more. 3 or 4 is sharp; 20 is a mush. |
| `--modulus` | task size: `p^2` pairs, and the answer needs `ceil(log10 p)` digits. Below about `p = 30` the anti split cannot reach its floor. Above 100 three digits no longer hold every value. |
| `--weight-decay` | the lever. Sweep `0.0, 0.1, 1.0` at a fixed step budget; `0.0` is the "capacity alone" control and should never leave the shortcut. |
| `--steps` | the other lever. Fix everything else and double the budget: a shortcut run stays a shortcut run, a run that was about to leave does leave. |
| `--train-fraction` | how much of the pair space is held out. Higher leaves fewer training pairs but purer evidence; lower leaves a bigger anti split. It also changes how much the model can memorise, so keep it fixed across a sweep of the others. |
| `--hidden-dim`, `--num-layers` | capacity. Worth one control run at a much smaller size: if the anti number never moves even with decay and a long budget, capacity is the binding constraint. |

## Traps

**A leaked pair.** If any pair appears in two splits, the run is over before it starts, and
nothing in the output will say so: the leaked pairs show up as ordinary anti accuracy. The
generator guarantees disjointness by construction, so the way this happens is someone editing a
file, regenerating one split with a different seed, or concatenating two corpora into one
`--data-file`. `task.json` carries the seed that produced the split; regenerate instead of
patching.

**Reading the loss.** Loss falls for a model that memorises, and it falls on the biased split
faster than the model learns anything transferable, because most of the loss is on the easy
lines. A shortcut model's held-out loss on a uniform split also falls: the model does learn the
4% it can serve. Accuracy separates the two because it is counted on positions where the
answer either is or is not produced, and the anti split is counted only where the shortcut
cannot answer. If a run reports decreasing loss and flat anti accuracy, that is a model
memorising, not a model failing to train.

**A small anti set.** `val_anti.bin` answers one question with one number, and that number is
a ratio over a finite set. Below a few hundred sequences a single evaluation batch swings it by
several points, and a run can look like it left the shortcut when it only saw an easy sample.
The generator refuses below 32 and the default is over two thousand; do not reduce
`--eval-batches` to save time on the anti evaluation, reduce the batch size instead.

**Scoring unaligned windows.** Covered above because it is the one mistake that produces
plausible numbers: misaligned windows still predict tokens and still report an answer accuracy,
it is just accuracy on fragments. If the answer number is suspiciously flat and low while the
token number is high, check that the sampler takes starts at multiples of `seq_len`.

## The corpus task: `frog.corpus`

`frog.modadd` puts its shortcut in the construction: small `b` is drawn on purpose. Real text
carries its own shortcut, and it is harder to see, because nothing in the loss says it is there.
A corpus repeats itself: stock phrases, a name, a formula that occurs two hundred times. A model
can answer the next token of every window that follows one of those phrases having learned
nothing that travels to a window that does not.

`frog.corpus` takes a pre-tokenized stream and cuts it so that the two questions are separate
files. The split is by position: the first `train_fraction` of the ids is the training region,
the tail is the evaluation region, and every window comes whole out of one of them.

```
task --kind frog.corpus --corpus data_train_lit2048.bin --bpe-assets bpe_assets_2048.json \
     --seq-len 256 --novelty 8 --train-fraction 0.9 --out-dir experiments/frogc
```

| file | contents |
|---|---|
| `train.bin` | whole windows of the training region, behind one anchor token: `1 + windows * seq_len` ids |
| `val.bin` | whole windows of the evaluation region, in file order, same shape |
| `val_anti.bin` | only the evaluation windows whose final `novelty`-token context never occurs in the training stream |

The span is `[seq_len - 1, seq_len)`: the window's last token, and nothing before it. Its context
is the rest of the window, which is exactly what the anti test looks at.

The boundary is the whole measurement. A window that overlapped both regions would be trained on
at one end and scored at the other, and the held-out number would be training accuracy for those
windows. Hence a position split, whole windows, and the aligned loader: the batch sampler walks
window indices, never arbitrary offsets, so no sample can straddle the boundary.

### Why novelty, and not rare words

A rare token is not the same thing as an unmemorisable one. A rare word that occurs once in the
head of the corpus could have been memorised from that one occurrence; a common word in a context
that never repeats cannot be. Next-token prediction conditions on the context, so the context is
what decides whether the answer could have been retrieved or had to be computed. `val_anti.bin`
therefore keeps windows whose last `novelty` tokens are absent from the training stream as a
whole: whatever follows such a context, the model cannot have seen the pair.

The test is over *contexts*, not over (context, target) pairs, and that is deliberate: a context
that never occurs carries no memorisable continuation for any target, so the set does not depend
on which token happened to come next. It also stays a property of the corpus alone, computed
before a model exists.

`novelty` is a context length, and it is the knob that decides what the split measures. Measured
on `data_train_lit2048.bin` (9,723,871 BPE ids, `train_fraction = 0.9`), share of the 3,798
held-out windows whose final context is novel:

| `--novelty` | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| novel share | 0.00% | 0.21% | 3.3% | 10.7% | 24.6% | 31.4% |

At `novelty = 8`, 8,092,125 of the 8,751,354 hashed contexts of the training stream are
distinct: the corpus repeats a lot, which is the condition the task is built to expose.

### The two numbers

```
held_out   answer accuracy on val.bin, the mixed tail
anti       answer accuracy on val_anti.bin, contexts the training stream cannot have taught
gap        held_out - anti
```

- **No memorisation edge (`anti` ≈ `held_out`, `gap` ≈ 0).** The model answers a window it has
  never seen as well as one whose context it has seen. Whatever it uses to predict is not the
  memorised continuation. This is the healthy state, and it is where a small model lands on a
  corpus this repetitive: 8.1M distinct contexts cannot be stored in a few million weights, so
  the tail was never memorisable to begin with and the two numbers measure the same skill.
- **Memorisation edge (`held_out` > `anti`, `gap` positive).** The recurring tail is answered
  better than the novel part. Every point of the gap is a phrase the model retrieved instead of
  predicting. Watch the gap, not the loss: a memorising model has a lower held-out loss.
- **`anti` above `held_out` (`gap` negative).** Common on short runs and not a bug. The recurring
  part of a corpus is where names, numbers and unusual tokens live, and those are the tokens a
  200-step model gets wrong; novel windows made of ordinary function words are easier. Read a
  negative gap as "the anti split is not the harder one here", not as transfer.

Reference run (300 steps, 6 layers, hidden 192, batch 16, the command the generator prints with a
shorter budget):

```
step=150  train=11.7%  held_out=18.8%  anti=19.5%  gap=-0.8
step=300  train=15.6%  held_out=23.4%  anti=24.2%  gap=-0.8
```

`train=` is the training probe, 128 windows from the head of `train.bin`; it is a narrow sample
of the training region, not a second measurement of the training loss, and it can sit below
`held_out` on a corpus whose head is not representative.

### Traps

**A window that overlaps the boundary.** The single mistake that produces plausible numbers. A
random split, a sliding sampler, or `train_fraction` applied to windows instead of to token
positions all put training tokens inside a scored window, and the held-out number becomes a
training number. The generator's split is by position and the loader only samples at multiples of
`seq_len`; anything that samples offsets must not be pointed at these files.

**`--novelty` too small.** At `novelty = 2` almost nothing is novel (0.21% on the reference
corpus): the anti file is a handful of windows and the two numbers are the same measurement. The
floor of 32 windows is a refusal, not a target — a few hundred is where the ratio stops jumping
between batches.

**`--novelty` too large.** Every context is novel, the anti split becomes `val.bin`, and the
comparison stops saying anything. The generator prints the share and warns above 98%.

**A tail made of the head's phrases.** If the evaluation region is a recycled copy of the
training region (a duplicated document, a repeated template), the novel share collapses below a
few percent and there is nothing to measure. The generator warns; the fix is a different corpus,
not a smaller `--novelty`.

**The wrong assets.** `task.json` records the tokenizer and `load_corpus` checks every id of
every split against it, so a 2048-token corpus read with the 320-token byte table fails at load
instead of training on garbage. That check catches the direction where ids overflow. A corpus
tokenized with `bpe_assets_1024.json` and declared with `bpe_assets_2048.json` has no id out of
range and no error: the ids still mean different things, because the byte table and the merge
ranks differ. Name the file the corpus was actually written with. Do not pass `--bpe-assets` to
`train` either: the document is the only source.

**Reading `--eval-batches` as the sample.** The anti set is one number over a finite set of
windows. 128 windows of 1,192 move it by a couple of points on one batch; the printed command
uses 16 batches for that reason.

## What this engine can and cannot show

It can build the task, split it three ways without a leak, score the answer span on both held-out
files, and report the three numbers on the same cadence as the loss. That is the instrument.

It cannot promise that a given run leaves the shortcut. Whether the model does depends on the
ratio between what the task needs and what the model can build, on the decay that makes the
cheap policy expensive, and on the steps available to find the other one. A run that sits at a
100% train accuracy and 0% anti accuracy is a valid result about *this* configuration, not a
failed experiment: it says the shortcut was cheaper here, and the next run changes one of the
three factors that decide it.
