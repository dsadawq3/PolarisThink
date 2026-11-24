//! Numerical supervision: what has to be true before the first optimizer step, and what has to
//! stay true for every step after it.
//!
//! A run that starts on broken math does not fail loudly. The RX 580 does exactly what it is
//! told for hours, `loss_scalar` keeps returning numbers, checkpoints keep landing on disk, and
//! the result is a file that loads without complaint and generates noise: whatever was wrong was
//! wrong from step one, so nothing in the log ever looks like a change. The three pieces here
//! exist to make that impossible to reach by accident.
//!
//! - [`preflight`] runs once, before the first optimizer step, on the real device. It reads the
//!   two largest tensors back, runs one forward and one forward+backward on a probe batch, and
//!   refuses the run when the weights are not finite, when the loss is not where an init puts it,
//!   when the gradient is non-finite, zero or astronomically large, or when the probe corpus
//!   itself cannot teach anything: ids outside the vocabulary, a constant stream, targets that
//!   are copies of their inputs.
//! - [`Guard`] runs every step and is pure arithmetic: an EMA of the loss, a spike factor, an
//!   optional gradient-norm ceiling and a patience count. It needs no device, so it can be tested
//!   and reasoned about without a GPU in the picture.
//! - [`RetryController`] is the policy behind a rollback: how many times the loop may reload the
//!   last good checkpoint, and how much the learning rate shrinks on each attempt. It owns no
//!   buffers and no weights either; the loop performs the restore.
//! - [`Watchdog`] is the wall-clock bound on one wait for the device. It watches how long a step
//!   normally takes and turns that into the deadline for the next wait, so a run that used to take
//!   300 ms per step is not aborted by a 5 s hiccup while a run at 3 s per step still gets a
//!   deadline above anything it does routinely. Pure time arithmetic, like [`Guard`].
//!
//! The split is deliberate. The device work lives in `preflight` alone, the per-step decision in
//! `Guard::observe`, and everything that touches VRAM or a file stays in the trainer, which is the
//! only place that knows how to save and resume a checkpoint.
//!
//! ## What the watchdog can and cannot do
//!
//! It cannot cancel a hung submission. wgpu 22 has no per-submission cancel, and a shader stuck in
//! an infinite loop is stuck in the driver's queue: no host-side call takes it back. The wait for
//! that submission is the only part under our control, and `Maintain::Wait` — the call the rest of
//! the crate makes — has no deadline at all, so the process holds its VRAM and its lock and waits
//! for the reset.
//!
//! What [`Watchdog`] can do is put a number on that wait. [`Watchdog::timeout`] answers how long a
//! wait may last before the run is beyond anything it legitimately does, and
//! `VulkanEngine::wait_with_timeout` waits that long and no longer. The loop's reaction (it owns
//! the device and the checkpoint, so the wiring lives there) is to stop submitting, report the step
//! it was on when the wait expired, and exit non-zero. That is the difference between a run that
//! ends with a line in the log and a run that ends with Windows resetting `amdwddmg` (event 4101)
//! and taking every other GPU process on the desktop with it.
//!
//! Two honest limits. First, the deadline cannot prevent the *first* reset: the driver's own TDR
//! delay is about 2 s, and a single kernel that runs longer than that is reset before any host
//! timer fires. The watchdog bounds what happens *after* the driver stops answering without
//! resetting (a wedged queue, a lost fence), which is the case where an unbounded wait never
//! returns at all. Second, it is advisory: nothing stops the queue, it only stops *us*. The
//! automatic value is 20x the running step time with a 5 s floor, so a healthy step never trips it;
//! a run that legitimately needs longer waits passes an explicit `--step-timeout-ms`.
//!
//! One naming note: the per-step verdict is [`Verdict`] and the preflight verdict is
//! [`PreflightVerdict`]. Two enums with two states each cannot share one name in one module, and
//! the per-step one is the one that appears in the loop.

use crate::kernels::{KernelRegistry, SQNORM_GROUPS};
use crate::nn::PolarisTransformer;
use crate::vulkan::VulkanEngine;
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::time::Duration;
use wgpu::CommandEncoderDescriptor;

/// How far a fresh init's loss may sit from `ln(vocab)`. The head starts at zero, so the first
/// forward is a uniform distribution and the loss is `ln(vocab)` to the last digit; a nat of slack
/// covers the accumulation order of the cross-entropy kernel and nothing else.
const INIT_LOSS_TOLERANCE: f32 = 1.0;

/// A global gradient norm at or above this is not a large model, it is a blown-up backward pass.
/// `f32` tops out near 3.4e38, so 1e30 leaves room for the squaring before the norm.
const GRAD_NORM_CEILING: f32 = 1e30;

/// Below one bit per token the corpus has at most two symbols, and gradient descent on it teaches
/// the model to emit one token forever. That is a corpus bug with a perfectly healthy loss curve.
const MIN_ENTROPY_BITS: f64 = 1.0;

/// A corpus where fewer than one pair in a hundred has a target that differs from its input is
/// asking the model to copy its input, which it can do with zero knowledge of the language.
const MIN_TARGET_SHIFT: f64 = 0.01;

/// One preflight result. `passed == false` always refuses the run: there is no check here whose
/// failure is cosmetic.
pub struct Check {
    pub name: &'static str,
    pub passed: bool,
    pub detail: String,
}

/// What the preflight decided. `Refused` carries the sentence the operator has to read.
pub enum PreflightVerdict {
    Ready,
    Refused(String),
}

pub struct PreflightReport {
    pub checks: Vec<Check>,
    pub verdict: PreflightVerdict,
}

impl PreflightReport {
    /// The whole report as a short table, one line per check plus the verdict line. The caller
    /// prints it and then acts on [`Self::refusal`]; nothing here decides anything on its own.
    pub fn render(&self) -> String {
        let mut out = String::with_capacity(64 + 72 * self.checks.len());
        out.push_str("  Numerical preflight\n");
        for check in &self.checks {
            out.push_str(&format!(
                "    {:<4}  {:<15} {}\n",
                if check.passed { "ok" } else { "FAIL" },
                check.name,
                check.detail
            ));
        }
        match &self.verdict {
            PreflightVerdict::Ready => out.push_str("    verdict: ready (every check passed)\n"),
            PreflightVerdict::Refused(why) => {
                out.push_str(&format!("    verdict: REFUSED, {why}\n"));
            }
        }
        out
    }

    pub fn is_ready(&self) -> bool {
        matches!(self.verdict, PreflightVerdict::Ready)
    }

    /// The refusal sentence, or `None` when the run may start. The loop turns this into its own
    /// `bail!` so the error keeps the context of the command that asked for the run.
    pub fn refusal(&self) -> Option<&str> {
        match &self.verdict {
            PreflightVerdict::Ready => None,
            PreflightVerdict::Refused(why) => Some(why),
        }
    }
}

/// Run every check once, on the real device, before the trainer's first optimizer step.
///
/// The checks are additive on the model, never destructive: no weight is written, so a refused
/// run leaves the model exactly as it was loaded. `probe` is consumed, though, and that is fine by
/// contract: the two forward passes below leave the last probe batch in `input_buf`/`target_buf`
/// and its gradients in the gradient buffers, nothing is restored, and the trainer re-fetches its
/// first training batch with `next_batch` and starts its first optimizer step with
/// `clear_grads = true`, which zeroes every accumulator this function touched.
///
/// `vocab` is the tokenizer's vocabulary; the bound the kernels actually index is the model's
/// `vocab_size`, and they are not always equal (the byte tokenizer has 259 symbols and the model
/// is built with a 320-row padded vocabulary), so the range check uses the model's number and the
/// detail line prints both.
pub async fn preflight(
    engine: &VulkanEngine,
    kernels: &KernelRegistry,
    model: &mut PolarisTransformer,
    probe: &[(Vec<u32>, Vec<u32>)],
    vocab: usize,
) -> Result<PreflightReport> {
    let window = model.batch_size * model.config.seq_len;
    let logits_rows = model.config.vocab_size;

    if probe.is_empty() {
        bail!("preflight needs at least one probe batch: the two device checks read the first one");
    }
    if vocab < 2 {
        bail!(
            "preflight got a tokenizer vocabulary of {vocab}: an entropy baseline and a uniform \
             first guess both need at least two ids"
        );
    }
    for (index, (inputs, targets)) in probe.iter().enumerate() {
        if inputs.len() != window || targets.len() != window {
            bail!(
                "probe batch {index} holds {} inputs and {} targets, but this model's window is \
                 {} x {} = {window} tokens per batch: draw the probes with the trainer's own batch \
                 size and sequence length",
                inputs.len(),
                targets.len(),
                model.batch_size,
                model.config.seq_len
            );
        }
    }

    // 1. weights-finite. `embed` and `lm_head` are the two largest tensors and sit at opposite
    // ends of the checkpoint stream, so a NaN from the initialiser and a NaN from a half-read
    // checkpoint file both land in one of them.
    let (weights_check, fresh_init) = {
        let embed = engine.read_buffer(&model.embed.val).await?;
        let head = engine.read_buffer(&model.lm_head.val).await?;

        let mut offender = first_non_finite(&embed).map(|(index, value)| ("embed", index, value));
        if offender.is_none() {
            offender = first_non_finite(&head).map(|(index, value)| ("lm_head", index, value));
        }
        // The builder always creates the head at zero, and a zero head gives zero logits, so the
        // first forward is exactly uniform. A non-zero head therefore means these weights came
        // from a checkpoint or from a run that has already stepped, which is what the loss check
        // below has to know before it can judge a number. A tied head is the exception: it is
        // the transposed embedding and never zero, so it reads as "already stepped" whether the
        // run is fresh or resumed. The ceiling still catches the failure that matters, a head
        // that does not point at this vocabulary.
        let fresh = head.iter().all(|value| *value == 0.0);

        let detail = match offender {
            Some((name, index, value)) => format!(
                "{name}[{index}] = {value}: either the initialiser produced a non-finite weight or \
                 the checkpoint loaded non-finite bytes"
            ),
            None => format!(
                "{} values finite over embed and lm_head; {}",
                embed.len() + head.len(),
                if fresh {
                    "lm_head is still all zero, so this is a fresh init"
                } else if model.config.tie_embeddings {
                    "lm_head is the transposed embedding (weights tied), so it carries no freshness \
                     signal of its own"
                } else {
                    "lm_head is non-zero, so these weights are a checkpoint or a stepped run"
                }
            ),
        };

        (
            Check { name: "weights-finite", passed: offender.is_none(), detail },
            fresh,
        )
    };

    // 2. The corpus checks. They need no device, and one of them gates the two device checks: the
    // cross-entropy kernel reads `logits[target * vocab ..]` without a bounds check, so a forward
    // on an out-of-range id reads past the logits buffer and can take the driver down with it.
    let mut histogram: HashMap<u32, usize> = HashMap::new();
    let mut total_tokens = 0usize;
    let mut shifted = 0usize;
    let mut pairs = 0usize;
    let mut out_of_range: Option<(usize, &'static str, usize, u32)> = None;

    for (batch, (inputs, targets)) in probe.iter().enumerate() {
        for (tokens, side) in [(&inputs[..], "input"), (&targets[..], "target")] {
            for (index, &token) in tokens.iter().enumerate() {
                total_tokens += 1;
                *histogram.entry(token).or_insert(0) += 1;
                if token as usize >= logits_rows && out_of_range.is_none() {
                    out_of_range = Some((batch, side, index, token));
                }
            }
        }
        for (input, target) in inputs.iter().zip(targets.iter()) {
            pairs += 1;
            if input != target {
                shifted += 1;
            }
        }
    }

    let range_check = match out_of_range {
        Some((batch, side, index, token)) => Check {
            name: "data-range",
            passed: false,
            detail: format!(
                "batch {batch} {side}[{index}] = {token} is outside the logits rows ({logits_rows}); \
                 the tokenizer vocabulary is {vocab}. The cross-entropy kernel indexes \
                 logits[target * vocab ..] without a bounds check, so one such id reads past the \
                 logits buffer"
            ),
        },
        None => Check {
            name: "data-range",
            passed: true,
            detail: format!(
                "all {total_tokens} probe tokens below the {logits_rows} logits rows \
                 (tokenizer vocabulary {vocab})"
            ),
        },
    };

    let entropy_bits = if total_tokens == 0 {
        0.0
    } else {
        let inv = 1.0 / total_tokens as f64;
        histogram
            .values()
            .map(|&count| {
                let p = count as f64 * inv;
                -p * p.log2()
            })
            .sum::<f64>()
    };
    let entropy_check = Check {
        name: "data-entropy",
        passed: entropy_bits >= MIN_ENTROPY_BITS,
        detail: format!(
            "{entropy_bits:.3} bits per token over {total_tokens} probe tokens in {} distinct ids; \
             {}",
            histogram.len(),
            if entropy_bits >= MIN_ENTROPY_BITS {
                format!("a corpus this varied can teach more than one token (floor {MIN_ENTROPY_BITS:.1} bit)")
            } else {
                format!(
                    "below the {MIN_ENTROPY_BITS:.1}-bit floor: a constant or two-symbol corpus \
                     converges to one token and is not training, whatever the loss curve says"
                )
            }
        ),
    };

    let shift_fraction = if pairs == 0 { 0.0 } else { shifted as f64 / pairs as f64 };
    let shift_check = Check {
        name: "targets-shift",
        passed: shift_fraction >= MIN_TARGET_SHIFT,
        detail: format!(
            "{:.2}% of {pairs} (input, target) pairs differ ({shifted} shifted, floor {:.0}%); {}",
            shift_fraction * 100.0,
            MIN_TARGET_SHIFT * 100.0,
            if shift_fraction >= MIN_TARGET_SHIFT {
                "the model is asked to predict, not to copy its input byte for byte"
            } else {
                "the model would be asked to copy its input byte for byte, which trains a \
                 pass-through and no language"
            }
        ),
    };

    // 3. The device checks. Without an in-range corpus there is nothing safe to forward.
    let (init_loss_check, gradients_check) = if out_of_range.is_some() {
        let skipped = "not run: the probe corpus holds ids outside the logits rows, and a forward \
                       on them reads past the logits buffer".to_string();
        (
            Check { name: "init-loss", passed: false, detail: skipped.clone() },
            Check { name: "gradients", passed: false, detail: skipped },
        )
    } else {
        let (inputs, targets) = &probe[0];
        engine.write_u32_buffer(&model.input_buf, inputs);
        engine.write_u32_buffer(&model.target_buf, targets);

        // Forward plus the fused cross-entropy, no backward: `loss_only` zeroes the scalar itself,
        // so the value read back belongs to this batch alone.
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Preflight Loss"),
        });
        model.loss_only(kernels, &mut encoder);
        engine.queue.submit(std::iter::once(encoder.finish()));

        let loss = engine
            .read_buffer(&model.loss_scalar)
            .await?
            .first()
            .copied()
            .unwrap_or(f32::NAN);
        // A correct init is uniform over the logits rows, so the value to compare against is
        // ln(logits rows), not ln(the tokenizer's alphabet).
        let baseline = (logits_rows as f64).ln() as f32;

        let init_loss_check = if !loss.is_finite() {
            Check {
                name: "init-loss",
                passed: false,
                detail: format!(
                    "loss is {loss} after one forward over probe batch 0: the cross-entropy already \
                     produced a non-finite value, so every step from here on trains on NaN"
                ),
            }
        } else if fresh_init {
            let off = (loss - baseline).abs();
            Check {
                name: "init-loss",
                passed: off <= INIT_LOSS_TOLERANCE,
                detail: format!(
                    "loss {loss:.5} against ln({logits_rows}) = {baseline:.5} \
                     ({:+.5} nats, fresh init, allowed +-{INIT_LOSS_TOLERANCE:.1})",
                    loss - baseline
                ),
            }
        } else {
            // A resumed model has no correct value: any loss far below the uniform one is normal.
            // The ceiling still catches a head that no longer points at this vocabulary.
            let ceiling = baseline + INIT_LOSS_TOLERANCE;
            Check {
                name: "init-loss",
                passed: loss <= ceiling,
                detail: format!(
                    "loss {loss:.5} against ln({logits_rows}) = {baseline:.5} (resumed weights, \
                     ceiling {ceiling:.5}); {}",
                    if loss <= ceiling {
                        "below the uniform baseline, which is where a trained model belongs"
                    } else {
                        "above the uniform baseline by more than a nat: the checkpoint does not \
                         match this corpus or this vocabulary"
                    }
                ),
            }
        };

        // One micro-batch of forward+backward with the gradient accumulators cleared first, the
        // same call the loop makes with `micro == 0`.
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Preflight Backward"),
        });
        model.forward_backward_accum(kernels, &mut encoder, true);

        // `grad_sq` is only reduced inside `step_optimizer`, and this runs before the first of
        // those, so the sum of squares is computed here with the same kernel and the same
        // per-parameter bind groups the optimizer uses. The scalar is cleared first because it is
        // an accumulator and a stale value from an earlier forward would be added to.
        let tensors = model.weights_in_save_order();
        encoder.clear_buffer(&model.grad_sq.buffer, 0, None);
        {
            let mut pass = kernels.begin_pass(&mut encoder, "Preflight Grad Norm");
            pass.set_pipeline(&kernels.grad_sqnorm_pipeline);
            for (param, _) in &tensors {
                pass.set_bind_group(0, &param.sqnorm_bind_group, &[]);
                pass.dispatch_workgroups(SQNORM_GROUPS, 1, 1);
            }
        }
        engine.queue.submit(std::iter::once(encoder.finish()));

        let sq = engine
            .read_buffer(&model.grad_sq)
            .await?
            .first()
            .copied()
            .unwrap_or(f32::NAN);
        let gradients_check = if !sq.is_finite() {
            Check {
                name: "gradients",
                passed: false,
                detail: format!(
                    "sum of squared gradients is {sq} over {} tensors: the backward produced a \
                     non-finite gradient",
                    tensors.len()
                ),
            }
        } else if sq <= 0.0 {
            Check {
                name: "gradients",
                passed: false,
                detail: format!(
                    "sum of squared gradients is {sq} over {} tensors: the backward wrote nothing, \
                     so the optimizer would update zero parameters while the loss keeps being \
                     printed",
                    tensors.len()
                ),
            }
        } else {
            let norm = sq.sqrt();
            Check {
                name: "gradients",
                passed: norm < GRAD_NORM_CEILING,
                detail: format!(
                    "global gradient norm {norm:.4e} over {} tensors (finite, non-zero, ceiling \
                     {GRAD_NORM_CEILING:.0e})",
                    tensors.len()
                ),
            }
        };

        (init_loss_check, gradients_check)
    };

    // Reported in the order the module documents them, whatever order they were computed in.
    let checks = vec![weights_check, init_loss_check, gradients_check, range_check, entropy_check, shift_check];
    let failed: Vec<&'static str> = checks.iter().filter(|c| !c.passed).map(|c| c.name).collect();
    let verdict = if failed.is_empty() {
        PreflightVerdict::Ready
    } else {
        PreflightVerdict::Refused(format!(
            "{} of {} checks failed: {}",
            failed.len(),
            checks.len(),
            failed.join(", ")
        ))
    };

    Ok(PreflightReport { checks, verdict })
}

/// First non-finite value of a tensor and where it sits. The index is the flat float offset the
/// checkpoint stream uses, so it can be searched in the file as well.
fn first_non_finite(values: &[f32]) -> Option<(usize, f32)> {
    values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
        .map(|(index, value)| (index, *value))
}

/// What one step did to the watchdog.
pub enum Verdict {
    Continue,
    Warn(String),
    Diverge(String),
}

/// Per-step numerical watchdog: an EMA of the loss, a spike factor, an optional gradient-norm
/// ceiling, and a patience count. Pure arithmetic, no device, so the loop can call it every step
/// from the values it already reads back.
///
/// A single violation is a warning, because one noisy batch on a badly shuffled corpus looks
/// exactly like the start of a divergence. `patience` consecutive violations are not noise any
/// more; the loss went somewhere and stayed there. A non-finite loss or gradient skips that
/// reasoning entirely: NaN never comes back on its own.
pub struct Guard {
    alpha: f32,
    spike_factor: f32,
    grad_norm_limit: f32,
    patience: usize,
    ema: Option<f32>,
    consecutive: usize,
}

impl Guard {
    /// `ema_alpha` is the weight of the previous average (0.9 is a little over ten steps of
    /// memory), `spike_factor` the multiplier over it that counts as a violation, and
    /// `grad_norm_limit` a hard ceiling on the global norm (`<= 0` disables it). A `patience` of
    /// zero is read as one: "no tolerance" is a legal setting, "negative tolerance" is not.
    pub fn new(ema_alpha: f32, spike_factor: f32, grad_norm_limit: f32, patience: usize) -> Self {
        Self {
            alpha: ema_alpha.clamp(0.0, 1.0),
            spike_factor: spike_factor.max(1.0),
            grad_norm_limit: grad_norm_limit.max(0.0),
            patience: patience.max(1),
            ema: None,
            consecutive: 0,
        }
    }

    /// Feed the step that just finished. `loss` is the mean loss of the optimizer step's
    /// micro-batches and `grad_norm` the global norm the optimizer clipped with.
    pub fn observe(&mut self, step: usize, loss: f32, grad_norm: f32) -> Verdict {
        if !loss.is_finite() || !grad_norm.is_finite() {
            return Verdict::Diverge(format!(
                "step {step}: loss {loss}, gradient norm {grad_norm}: at least one is not finite, \
                 so every step from here on trains on NaN and every checkpoint written is poison"
            ));
        }

        let mut reasons: Vec<String> = Vec::with_capacity(2);
        if let Some(baseline) = self.ema {
            let threshold = baseline * self.spike_factor;
            if loss > threshold {
                reasons.push(format!(
                    "loss {loss:.5} above the {threshold:.5} ceiling ({:.2}x the {baseline:.5} EMA)",
                    self.spike_factor
                ));
            }
        }
        if self.grad_norm_limit > 0.0 && grad_norm > self.grad_norm_limit {
            reasons.push(format!(
                "gradient norm {grad_norm:.4e} above the {:.4e} limit",
                self.grad_norm_limit
            ));
        }

        // The average takes this loss only after it was compared against it: folding a spike into
        // the baseline first would raise its own threshold and hide the spike.
        self.ema = Some(match self.ema {
            Some(previous) => self.alpha * previous + (1.0 - self.alpha) * loss,
            None => loss,
        });

        if reasons.is_empty() {
            self.consecutive = 0;
            return Verdict::Continue;
        }

        self.consecutive += 1;
        let joined = reasons.join("; ");
        if self.consecutive >= self.patience {
            Verdict::Diverge(format!(
                "step {step}: {joined}; {} consecutive violations at a patience of {}",
                self.consecutive, self.patience
            ))
        } else {
            Verdict::Warn(format!(
                "step {step}: {joined}; violation {}/{}",
                self.consecutive, self.patience
            ))
        }
    }

    /// The running loss average, `None` before the first observation. The loop prints it next to
    /// a warning so the operator sees what the spike is being measured against.
    pub fn ema(&self) -> Option<f32> {
        self.ema
    }

    /// Forget the average and the violation streak. A rollback reloads weights from an earlier
    /// step, so the loss distribution after it is not the one the average was built from.
    pub fn reset(&mut self) {
        self.ema = None;
        self.consecutive = 0;
    }
}

/// Rollback policy for a divergence: how many times the loop may reload the last good checkpoint,
/// and how hard the learning rate is cut on each attempt. Pure policy, so the loop stays the only
/// owner of VRAM and files.
pub struct RetryController {
    attempts: usize,
    max_retries: usize,
    lr_scale: f32,
    history: Vec<String>,
}

impl RetryController {
    /// `lr_scale` is clamped to `(0.001, 1.0]`: zero would freeze the run and above one would make
    /// the retry more aggressive than the attempt that just diverged.
    pub fn new(max_retries: usize, lr_scale: f32) -> Self {
        Self {
            attempts: 0,
            max_retries,
            lr_scale: lr_scale.clamp(1e-3, 1.0),
            history: Vec::new(),
        }
    }

    pub fn may_retry(&self) -> bool {
        self.attempts < self.max_retries
    }

    /// Records the failure and returns the LR multiplier for the next attempt: `lr_scale.pow(n)`
    /// for the n-th retry, so the second attempt runs at `lr_scale^2` of the schedule. `None` once
    /// `max_retries` is exhausted, and that call is recorded too: the history has to explain the
    /// last decision as well as the ones before it.
    pub fn next_attempt(&mut self, reason: &str) -> Option<f32> {
        if self.attempts >= self.max_retries {
            self.history.push(format!(
                "retries exhausted at {}/{}: {reason}",
                self.attempts, self.max_retries
            ));
            return None;
        }

        self.attempts += 1;
        let scale = self.lr_scale.powi(self.attempts as i32);
        self.history.push(format!(
            "retry {}/{} at lr x{scale:.3}: {reason}",
            self.attempts, self.max_retries
        ));
        Some(scale)
    }

    /// One line per rollback decision, oldest first, for the run summary.
    pub fn history(&self) -> &[String] {
        &self.history
    }

    /// How many rollbacks have been taken. The loop prints it next to a retry so a run that keeps
    /// rolling back is visible as a pattern rather than as isolated warnings.
    pub fn attempts(&self) -> usize {
        self.attempts
    }
}

/// 20x the running step time: a wait that outlasts twenty steps is not a slow step, it is a queue
/// that stopped answering. Wide enough that one slow batch plus one page fault still fits inside it.
pub const WATCHDOG_AUTO_FACTOR: f64 = 20.0;

/// The floor of the automatic deadline. A 7 ms step would otherwise give a 140 ms deadline, which
/// a single buffer eviction can exceed on this card with nothing wrong with the run.
pub const WATCHDOG_MIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Weight of the newest sample in the step-time EMA. 0.3 is roughly three steps of memory: one
/// freak batch moves the deadline by a little, a step that has genuinely become slower is followed
/// within a few steps, and the deadline never lags a real regression by more than that.
const STEP_EMA_NEW_WEIGHT: f64 = 0.3;

/// Wall-clock verdict on one wait for the device, derived from how long a step normally takes.
///
/// `step_timeout_ms` is what the operator asked for (`[runtime] step_timeout_ms`); `0` means auto,
/// which is [`WATCHDOG_AUTO_FACTOR`] times the step-time EMA and never less than
/// [`WATCHDOG_MIN_TIMEOUT`]. Before the first observation there is no baseline, so the auto value
/// is the floor.
///
/// It holds no device and no timing state beyond the EMA, so it can be tested without a card and
/// read from anywhere in the loop. The deadline it returns is only as good as the observations fed
/// to it: [`Watchdog::observe`] expects the wall clock of one completed step, the same number the
/// throttle uses for pacing.
pub struct Watchdog {
    configured_ms: u64,
    ema_seconds: Option<f64>,
}

impl Watchdog {
    /// `configured_ms` is taken verbatim: a non-zero value is the deadline and wins over the
    /// average, so `--step-timeout-ms 1000` means 1 s even when steps take 2 s.
    pub fn new(configured_ms: u64) -> Self {
        Self { configured_ms, ema_seconds: None }
    }

    /// Feed the wall clock of one completed step. A non-finite or non-positive sample is ignored
    /// rather than folded in: `NaN` would poison the average for the rest of the run, and a zero
    /// would drag the deadline down to the floor for no reason.
    pub fn observe(&mut self, step_seconds: f64) {
        if !step_seconds.is_finite() || step_seconds <= 0.0 {
            return;
        }
        self.ema_seconds = Some(match self.ema_seconds {
            Some(previous) => {
                previous * (1.0 - STEP_EMA_NEW_WEIGHT) + step_seconds * STEP_EMA_NEW_WEIGHT
            }
            None => step_seconds,
        });
    }

    /// The running step time in seconds, `None` before the first observation.
    pub fn ema_seconds(&self) -> Option<f64> {
        self.ema_seconds
    }

    /// The longest a single wait for the device may last: the configured value, or 20x the step
    /// average with a 5 s floor.
    pub fn timeout(&self) -> Duration {
        if self.configured_ms > 0 {
            return Duration::from_millis(self.configured_ms);
        }
        match self.ema_seconds {
            Some(ema) => {
                let auto = (WATCHDOG_AUTO_FACTOR * ema).max(WATCHDOG_MIN_TIMEOUT.as_secs_f64());
                Duration::from_secs_f64(auto)
            }
            None => WATCHDOG_MIN_TIMEOUT,
        }
    }

    /// Whether a wait that has already lasted `elapsed` has used up its budget. At exactly the
    /// deadline it has: that is the same instant `VulkanEngine::wait_with_timeout` returns `false`,
    /// so the loop's two halves cannot disagree about which side of the line a wait is on.
    pub fn expired(&self, elapsed: Duration) -> bool {
        elapsed >= self.timeout()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watchdog_auto_timeout_from_a_fast_step_is_the_floor() {
        let mut watchdog = Watchdog::new(0);
        watchdog.observe(0.1);
        // 20 x 100 ms = 2 s, which is below the floor, so the floor wins.
        assert_eq!(watchdog.timeout(), Duration::from_secs(5));
    }

    #[test]
    fn watchdog_auto_timeout_from_a_two_second_step_is_forty_seconds() {
        let mut watchdog = Watchdog::new(0);
        watchdog.observe(2.0);
        assert_eq!(watchdog.timeout(), Duration::from_secs(40));
    }

    #[test]
    fn watchdog_configured_timeout_wins_over_the_step_average() {
        let mut watchdog = Watchdog::new(1000);
        watchdog.observe(0.1);
        watchdog.observe(2.0);
        assert!(watchdog.ema_seconds().is_some());
        assert_eq!(watchdog.timeout(), Duration::from_millis(1000));
    }

    #[test]
    fn watchdog_expires_just_above_the_deadline_and_not_just_below_it() {
        let watchdog = Watchdog::new(1000);
        assert!(!watchdog.expired(Duration::from_millis(999)));
        assert!(watchdog.expired(Duration::from_millis(1001)));
        // The boundary itself belongs to the expiry, matching `wait_with_timeout`'s `>= timeout`.
        assert!(watchdog.expired(Duration::from_millis(1000)));
    }

    #[test]
    fn watchdog_ignores_a_non_finite_step_and_starts_from_the_floor() {
        let mut watchdog = Watchdog::new(0);
        assert_eq!(watchdog.timeout(), WATCHDOG_MIN_TIMEOUT);
        watchdog.observe(f64::NAN);
        watchdog.observe(-1.0);
        assert_eq!(watchdog.ema_seconds(), None);
        assert_eq!(watchdog.timeout(), WATCHDOG_MIN_TIMEOUT);
    }
}
