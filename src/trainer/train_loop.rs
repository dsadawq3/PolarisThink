use super::checkpoint_format::weights_path;
use super::{Trainer, SINK_EVERY_STEPS};
use crate::cli::ProgressStyle;
use anyhow::{anyhow, Result};
use colored::*;
use std::fs;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use wgpu::{BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Maintain, MapMode};

// The wall-clock side of `--profile-step`. It lives in its own file but is only ever used by
// this loop, so it is declared here with an explicit path instead of widening the trainer's
// module list for something no other module reads.
#[path = "budget.rs"]
mod budget;
use self::budget::Phase;

/// The two four-byte scalars the loop reads on a guard-due step (`grad_sq`, `loss_scalar`) in
/// one submission and one wait.
///
/// Both copies are recorded into the step's own encoder, so they add no submission of their own;
/// the map below is the only wait. The two `Engine::read_buffer` calls this replaces each built
/// their own copy encoder, submitted it and then blocked in `Maintain::Wait`, so a logged step
/// paid two device drains instead of one — the second of which re-drained a queue the first had
/// already emptied, and the host then had to record the next step's 267 passes into an idle GPU.
struct ScalarSlot {
    buffer: wgpu::Buffer,
}

impl ScalarSlot {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: device.create_buffer(&BufferDescriptor {
                label: Some("Step Scalars"),
                // `grad_sq` at 0..4, `loss_scalar` at 8..12. Sixteen bytes keeps the mapped
                // range a multiple of the four-byte copy alignment for either of them.
                size: 16,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    /// Two four-byte copies into this buffer: `grad_sq` at offset 0, `loss_scalar` at offset 8.
    /// A no-op cost on the GPU (eight bytes of traffic) and it keeps the readback in the step's
    /// own submit, in queue order behind the optimizer pass that wrote both values.
    fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        grad_sq: &wgpu::Buffer,
        loss_scalar: &wgpu::Buffer,
    ) {
        encoder.copy_buffer_to_buffer(grad_sq, 0, &self.buffer, 0, 4);
        encoder.copy_buffer_to_buffer(loss_scalar, 0, &self.buffer, 8, 4);
    }

    /// Maps the slot and returns `(grad_sq, loss_scalar)`. The device is waited on once; on a
    /// sink step the queue is already empty and the wait returns immediately, and on a logged
    /// step this is the single drain that step has always paid.
    fn read(&self, device: &wgpu::Device) -> Result<(f32, f32)> {
        let slice = self.buffer.slice(0..16);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |res| {
            let _ = sender.send(res);
        });
        device.poll(Maintain::Wait);
        receiver
            .recv()
            .map_err(|_| anyhow!("the scalar readback callback was dropped before it ran"))??;
        let mapped = slice.get_mapped_range();
        let values: &[f32] = bytemuck::cast_slice(&mapped);
        let out = (
            values.first().copied().unwrap_or(0.0),
            values.get(2).copied().unwrap_or(0.0),
        );
        drop(mapped);
        self.buffer.unmap();
        Ok(out)
    }
}

impl<'a> Trainer<'a> {
    pub async fn train_loop(&mut self) -> Result<()> {
        println!("{}", "🚀 Initializing PolarisThink Actor-Critic Training Engine on RX 580...".green().bold());
        self.telemetry.print_table_header();

        if !self.args.checkpoint_dir.exists() {
            fs::create_dir_all(&self.args.checkpoint_dir)?;
        }

        // A previous run's state comes back before anything else touches the model: the micro
        // profiler below runs a real optimizer update and the schedule starts from the resumed
        // step, and both would be wrong against freshly initialised weights.
        let resume_step = self.resume_state()?;
        if resume_step >= self.args.max_steps {
            println!(
                "{}",
                format!(
                    "  ✅ The checkpoint is already at step {resume_step}, which is the whole \
                     --steps budget ({}). Nothing to do: raise --steps to train further.",
                    self.args.max_steps
                )
                .yellow()
            );
            return Ok(());
        }
        let first_step = resume_step + 1;
        println!("  🛑 Ctrl-C stops after the current optimizer step and saves polaris_model_step_<N>_interrupted.bin");

        // Pacing is a wall-clock budget, not a step budget: at duty d a step that costs `t` of
        // GPU time occupies `t / d` of wall clock, so every ETA printed below grows by 1/d.
        // The requested duty is what the operator asked for and never moves; the effective duty
        // is what the governor sleeps to, and it drops on its own if the card downclocks.
        if self.throttle.is_limiting() {
            let requested = self.throttle.duty_percent();
            let effective = self.throttle.effective_duty_percent();
            let mut line = format!(
                "  🌡️  Pacing: duty {requested:.0}% requested, {effective:.0}% effective (a step of GPU work becomes {:.2}x its own time in wall clock)",
                100.0 / effective
            );
            if self.throttle.burst_ms() > 0 {
                line.push_str(&format!(", burst limit {} ms", self.throttle.burst_ms()));
                if self.throttle.burst_gap_ms() > 0 {
                    line.push_str(&format!(
                        " (+{} ms after an over-limit step)",
                        self.throttle.burst_gap_ms()
                    ));
                }
            }
            if self.args.step_delay_ms > 0 {
                line.push_str(&format!(", +{} ms fixed delay", self.args.step_delay_ms));
            }
            if self.args.cooldown_every > 0 && self.args.cooldown_ms > 0 {
                line.push_str(&format!(
                    ", {} ms cooldown every {} steps",
                    self.args.cooldown_ms, self.args.cooldown_every
                ));
            }
            println!("{}", line.yellow());
        }

        // The arithmetic is checked before anything writes a weight: a run that starts on a
        // broken initialisation, a mismatched vocabulary or a constant corpus spends an hour
        // producing a checkpoint that looks valid. Three probe batches give the entropy and
        // target-shift checks more than one sample; the trainer fetches its own first batch
        // afterwards, so consuming these costs nothing but a few milliseconds.
        if self.args.preflight {
            let probe: Vec<(Vec<u32>, Vec<u32>)> =
                (0..3).map(|_| self.dataloader.next_batch()).collect();
            let report = crate::supervisor::preflight(
                self.engine,
                self.kernels,
                &mut *self.model,
                &probe,
                self.tokenizer.vocab_size(),
            )
            .await?;
            self.telemetry.break_progress_line();
            print!("{}", report.render());
            if let Some(why) = report.refusal() {
                anyhow::bail!("numerical preflight refused the run: {why}");
            }
        }

        // Step 0 is a hardware diagnostic that runs a full forward, backward and optimizer
        // update on one batch. That update is real: after a resume it would perturb the weights
        // it just restored, before the first training step of the continued run.
        if resume_step == 0 {
            self.micro_profile();
        }

        // --accum N means N micro-batches per optimizer step. The cross-entropy kernel atomically
        // adds its normalised loss into loss_scalar and only forward_backward_accum(clear_grads)
        // zeroes it, so after a group the scalar holds the SUM over the group's micro-batches.
        let accum = self.args.accum.max(1);
        // A zero interval divides by zero at the first step. The defaults are never zero, and a
        // config that writes 0 for one of these means "every step".
        let log_every = self.args.log_every.max(1);
        let save_every = self.args.save_every.max(1);
        self.telemetry.set_micro_batches(accum);
        self.telemetry.set_progress(self.args.progress);
        // The one-line display rewrites the row with `\r`; a redirected stdout would collect
        // one ever-growing line per run instead of the per-step rows, so say that it changed.
        if self.args.progress == ProgressStyle::Steps && !self.telemetry.progress_is_terminal() {
            println!(
                "  ⚠️  --progress steps rewrites one line and needs a terminal; stdout is \
                 redirected, so printing one table row per --log-every instead ({} mode)",
                "milestones".bright_white()
            );
        }
        if accum > 1 {
            println!(
                "  📦 Gradient accumulation: {} micro-batches per optimizer step (effective batch {})",
                accum,
                accum * self.args.batch_size
            );
        }

        // The guard sees the loss and the pre-clip gradient norm; the retry controller owns the
        // rollback policy and the record of why each one happened.
        let mut guard = crate::supervisor::Guard::new(
            0.9,
            self.args.spike_factor,
            self.args.grad_norm_limit,
            self.args.patience,
        );
        let mut retry =
            crate::supervisor::RetryController::new(self.args.retry, self.args.retry_lr_scale);
        // Applied to the schedule, so a rollback really trains slower instead of repeating the
        // step that just failed.
        let mut lr_multiplier = 1.0f32;

        let run_start = Instant::now();
        // Steps submitted since the last device wait; the wait is the only point where a step's
        // GPU time is known to be finished.
        let mut steps_since_sink = 0usize;
        // Sleep accumulated since the last telemetry row, reported as the period's paused time.
        let mut paused_since_log = Duration::ZERO;
        // --target-loss is a milestone, not a stop: printed once, then the budget still runs.
        let mut target_hit = false;

        // Wall-clock budget of the same step the GPU profiler will time. It needs the sink
        // window, not the step alone: the device is waited on once per window, so that wait is
        // the only place where the queue's own duration is observable.
        let mut budget = budget::StepBudget::new(
            first_step,
            self.args.profile_step,
            self.args.max_steps,
            SINK_EVERY_STEPS,
        );

        // The one host-visible buffer a step writes to and reads back inside itself: `grad_sq`
        // and `loss_scalar`, copied into it by the step's own submission and mapped once per
        // guard-due step. Created once for the whole run.
        let scalars = ScalarSlot::new(&self.engine.device);

        // `step` is the global optimizer step from here on: the schedule, the AdamW bias
        // correction and the checkpoint names all read it, so a resumed run continues on the
        // learning-rate curve it left instead of restarting warmup. It is a `while` rather than
        // a `for` because a divergence rollback rewinds it to a checkpoint that is older than
        // the step that failed.
        let mut step = first_step;
        while step <= self.args.max_steps {
            let lr = self.get_lr(step) * lr_multiplier;
            let step_start = Instant::now();
            budget.begin(step);
            // The window that ended with the previous step has its last wall clock now.
            if budget.take_ready() {
                self.telemetry.break_progress_line();
                budget.print();
            }

            let profiling = self.args.profile_step == Some(step) && self.kernels.enable_profiler(self.engine);

            // Whether this step writes a row is known before the micro-batches run, and the loop's
            // per-pass loss probe is a full head forward per pass: it runs only on the steps
            // whose numbers are about to be reported, never on the other seven of a window.
            let will_log = step % log_every == 0
                || step == first_step
                || step == self.args.max_steps
                || self.interrupt.load(Ordering::Relaxed);
            self.model.pass_loss_probe = will_log && self.model.config.loop_spec().enabled();

            // Both facts are known before a micro-batch is recorded, and both decide whether this
            // step's encoder carries the two scalar copies: a guard-due step is the only one that
            // reads them back, so it is the only one that pays a device drain.
            let sink = step % SINK_EVERY_STEPS == 0 || step == self.args.max_steps;
            let guard_due = sink || will_log;

            for micro in 0..accum {
                // Fresh batch into the model's pre-bound VRAM buffers. This write does not land in
                // the encoder: wgpu turns it into a copy that it submits ahead of the command
                // buffers of the *next* submit. Recording the whole group into one encoder would
                // therefore make every micro-batch read the last batch's tokens, so each
                // micro-batch is uploaded and submitted on its own, and the queue keeps them in
                // order.
                let t_load = Instant::now();
                let (inputs, targets) = self.dataloader.next_batch();
                self.engine.write_u32_buffer(&self.model.input_buf, &inputs);
                self.engine.write_u32_buffer(&self.model.target_buf, &targets);
                budget.record(Phase::BatchLoad, t_load);

                let t_encode = Instant::now();
                let mut encoder = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("Polaris Training Step Encoder"),
                });

                // Gradients accumulate across the group; only the first micro-batch clears them.
                self.model.forward_backward_accum(self.kernels, &mut encoder, micro == 0);
                budget.record(Phase::Encode, t_encode);

                if micro + 1 == accum {
                    let t_optimizer = Instant::now();
                    // Optimizer Step directly on GPU using pre-baked AdamW bind groups, once for
                    // the accumulated group. `step` counts optimizer steps, which is also what
                    // the LR schedule and the bias correction expect.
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
                        // The query set filled up across the group's passes, so the resolve has to
                        // be recorded after the last of them, in the last submission.
                        self.kernels.resolve_profiler(&mut encoder);
                    }
                    if guard_due {
                        // The two scalars this step will read, copied by the GPU in queue order
                        // behind the optimizer pass that just wrote them. Recording them here is
                        // what makes the readback below a single map instead of two submissions.
                        scalars.record(
                            &mut encoder,
                            &self.model.grad_sq.buffer,
                            &self.model.loss_scalar.buffer,
                        );
                    }
                    budget.record(Phase::OptimizerEncode, t_optimizer);
                }

                // Submit pre-baked command stream to AMD Vulkan Queue
                let t_submit = Instant::now();
                self.engine.queue.submit(std::iter::once(encoder.finish()));
                budget.record(Phase::Submit, t_submit);
            }

            // Every micro-batch of the group ran a full context window, so one optimizer step
            // consumes `accum * batch_size * seq_len` tokens whatever their content was.
            self.tokens_seen += self.tokens_per_step();

            // wgpu keeps roughly 100+ MB of submitted work alive per step until the device is
            // actually waited on, and Submit/Maintain::Poll is not enough. With sparse
            // --log-every nothing else drains it, so host commit grows until the machine dies.
            // Waiting every few steps bounds it while the GPU stays the bottleneck. The last
            // step waits too, so a run shorter than SINK_EVERY_STEPS still yields one sample.
            if sink {
                let t_wait = Instant::now();
                let timeout = self.watchdog.timeout();
                if !self.engine.wait_with_timeout(timeout) {
                    // The queue has not drained inside the deadline. On this driver that is a
                    // reset in progress or a wedged submission; carrying on means waiting for
                    // Windows to reset the card and take the desktop with it. A checkpoint is not
                    // written here on purpose: reading the weights back is a device operation,
                    // and the device is the thing that stopped answering.
                    self.telemetry.break_progress_line();
                    println!(
                        "{}",
                        format!(
                            "  🛑 Step {step}: the device did not finish within {:.1} s (auto bound: \
                             {}). Last logged loss {:.5}; VRAM {:.0} MB. No checkpoint can be written \
                             from a device that is not answering.",
                            timeout.as_secs_f64(),
                            match self.watchdog.ema_seconds() {
                                Some(ema) => format!("20 x {:.3} s step average", ema),
                                None => "the 5 s floor, no step average yet".to_string(),
                            },
                            self.last_loss,
                            self.engine.allocated_vram_mb(),
                        )
                        .red()
                        .bold()
                    );
                    anyhow::bail!(
                        "the RX 580 stopped answering while closing step {step}: the wait exceeded \
                         {:.1} s, which on this driver is the signature of a driver reset. Lower \
                         --batch-size or --seq-len, or check the card's cooling, and resume from the \
                         newest checkpoint in {}",
                        timeout.as_secs_f64(),
                        self.args.checkpoint_dir.display()
                    );
                }
                budget.record(Phase::DeviceWait, t_wait);
            }

            // The clock stops here, before telemetry: its readback maps a buffer and blocks on
            // the host, which would otherwise be charged to the step and poison both the pacing
            // average and the watchdog.
            let elapsed = step_start.elapsed();
            // One sample per closed window: the watchdog turns it into the deadline for the next
            // wait, so a run whose steps legitimately take seconds is not killed by a bound sized
            // for a run whose steps take milliseconds.
            self.watchdog.observe(elapsed.as_secs_f64());

            // Steps between two waits only measure how fast the host enqueues; only the step that
            // closes a wait sees finished GPU work, and it covers every step submitted since the
            // previous wait. Dividing by that window keeps one sample comparable with the next
            // instead of reporting an SINK_EVERY_STEPS-wide spike.
            steps_since_sink += 1;
            if sink {
                let per_step = elapsed.div_f64(steps_since_sink as f64);
                steps_since_sink = 0;

                let avg_before = self.throttle.ema_step_ms();
                if let Some(ms) = self.throttle.observe_step(per_step) {
                    // On this driver a step that suddenly costs several times the running average
                    // is a thermal downclock or a device loss, not a slow kernel: the run either
                    // crawls from here or dies, and both are worth a warning before the log stops.
                    self.telemetry.break_progress_line();
                    println!(
                        "{}",
                        format!(
                            "  ⚠️  STEP {step}: {ms:.1} ms per step against a {avg_before:.1} ms average ({:.1}x). \
                             Thermal downclock or device loss suspected.",
                            ms / avg_before.max(1e-6)
                        )
                        .yellow()
                    );
                }
                // Governor notices: the one-shot burst advisory and every duty adjustment. They
                // are rare by construction (one per 10 or 50 observations), so they never cost a
                // line per step.
                for notice in self.throttle.drain_notices() {
                    self.telemetry.break_progress_line();
                    println!("{}", notice.yellow());
                }
            }

            // One atomic load per optimizer step. The Ctrl-C handler only flips the flag; the
            // save happens here, after the submit and outside the pacing sleep, where every
            // submission of the step is finished and the queue is empty.
            let interrupted = self.interrupt.load(Ordering::Relaxed);

            // The sleep that keeps the card off 100%: duty budget plus any fixed delay/cooldown.
            // A run that is stopping skips it: the save is next and the sleep would only delay
            // the operator.
            let slept = if interrupted { Duration::ZERO } else { self.throttle.pace(step) };
            budget.record_slept(slept);
            paused_since_log += slept;

            if profiling {
                self.telemetry.break_progress_line();
                let t_profile = Instant::now();
                let (pass_ms, passes) = self.print_profile(step);
                budget.record(Phase::ProfileReadback, t_profile);
                budget.set_pass_sum(step, pass_ms, passes);
            }

            // Asynchronous Telemetry: ONLY stall GPU pipeline when logging is requested!
            let should_log = will_log;

            // The guard reads the same four-byte scalars the logger does, so it only looks on a
            // step whose encoder already carried their copies (every SINK_EVERY_STEPS steps and
            // on logged steps). Reading them every step would force a device wait per step and
            // throw away the pipelining the sink window exists for; eight steps is under a
            // second at this model size, which is as long as a watchdog should stay blind.
            let mut measured_loss = None;
            let mut measured_grad_norm = None;
            if guard_due {
                // The global squared gradient norm is a four-byte scalar the optimizer already
                // reduced before clipping; the loss scalar is the other one. Both were copied
                // into the slot by this step's own submission, so one map reads both.
                let t_readback = Instant::now();
                let (grad_sq, loss_sum) = scalars.read(&self.engine.device)?;
                let grad_norm = grad_sq.max(0.0).sqrt();
                budget.record(Phase::Readback, t_readback);
                // SUM over the group, so the reported loss is the group's mean per micro-batch.
                let loss = loss_sum / accum as f32;
                measured_loss = Some(loss);
                measured_grad_norm = Some(grad_norm);

                match guard.observe(step, loss, grad_norm) {
                    crate::supervisor::Verdict::Continue => {}
                    crate::supervisor::Verdict::Warn(msg) => {
                        self.telemetry.break_progress_line();
                        println!("{}", format!("  ⚠️  {msg}").yellow());
                    }
                    crate::supervisor::Verdict::Diverge(msg) => {
                        self.telemetry.break_progress_line();
                        match self.args.on_divergence {
                            crate::cli::DivergenceAction::Warn => {
                                println!(
                                    "{}",
                                    format!("  ⚠️  {msg}; --on-divergence warn keeps training").yellow()
                                );
                            }
                            crate::cli::DivergenceAction::Stop => {
                                self.save_interrupted(step).await?;
                                anyhow::bail!("training diverged: {msg}");
                            }
                            crate::cli::DivergenceAction::Retry => {
                                let Some(scale) = retry.next_attempt(&msg) else {
                                    self.save_interrupted(step).await?;
                                    anyhow::bail!(
                                        "training diverged and {} rollbacks are used up: {msg}",
                                        retry.attempts()
                                    );
                                };
                                let Some(path) = super::checkpoint_format::newest_checkpoint_before(
                                    &self.args.checkpoint_dir,
                                    step,
                                )?
                                else {
                                    self.save_interrupted(step).await?;
                                    anyhow::bail!(
                                        "cannot roll back from step {step}: there is no checkpoint \
                                         older than it in {}; lower --save-every or raise --retry",
                                        self.args.checkpoint_dir.display()
                                    );
                                };
                                let healthy = self.reload_checkpoint(&path)?;
                                // The EMA described the weights that just died with the rest.
                                guard.reset();
                                lr_multiplier = scale;
                                println!(
                                    "{}",
                                    format!(
                                        "  ↩️  step {step} diverged; rolled back to step {healthy} \
                                         ({}) at lr x{scale:.3}: {msg}",
                                        path.display()
                                    )
                                    .yellow()
                                    .bold()
                                );
                                step = healthy + 1;
                                continue;
                            }
                        }
                    }
                }
            }

            if should_log {
                // The loop's own row: the gates of every pass and the loss read at every pass's
                // output. A few dozen floats, read on logged steps only.
                if self.model.config.loop_spec().enabled() {
                    if let Some(row) = self.read_loop_metrics(accum).await? {
                        self.telemetry.set_loop_metrics(row);
                    }
                }
                // The logger only runs on guard_due steps, where both values were just read.
                let loss = measured_loss.unwrap_or(0.0);
                let vram_mb = self.engine.allocated_vram_mb();
                self.telemetry.log_step(
                    step,
                    self.args.max_steps,
                    loss,
                    lr,
                    vram_mb,
                    paused_since_log,
                    measured_grad_norm.unwrap_or(0.0),
                    // The trainer's own counter, restored by --resume: the JSONL row and the
                    // checkpoint sidecar then agree on how much text the weights have seen.
                    self.tokens_seen,
                );
                self.last_loss = loss;
                paused_since_log = Duration::ZERO;

                if let Some(target) = self.args.target_loss {
                    if !target_hit && loss < target {
                        self.telemetry.break_progress_line();
                        println!(
                            "{}",
                            format!(
                                "  🎯 TARGET REACHED step={step} loss={loss:.5} (below {target:.5}); training continues"
                            )
                            .green()
                            .bold()
                        );
                        target_hit = true;
                    }
                }
            }

            // One console line per step in `steps` mode; a no-op in `milestones` and `off`. The
            // loss it shows is carried over from the last logged step unless this step read it,
            // because a readback here would stall the queue once per step for four bytes.
            self.telemetry.progress(
                step,
                self.args.max_steps,
                lr,
                self.tokens_seen,
                measured_loss,
                slept,
            );

            if interrupted {
                // Held-out evaluation and the critic probe both cost GPU time and one of them
                // updates the weights, so neither has any business running on a model that is
                // about to be written to disk.
                self.telemetry.break_progress_line();
                self.save_interrupted(step).await?;
                return Ok(());
            }

            // 2b. Held-out evaluation on a frozen batch set. It reruns forward_backward and so
            // overwrites loss_scalar, which is why the logging above comes first.
            if self.args.eval_every > 0
                && !self.args.eval_data.is_empty()
                && (step % self.args.eval_every == 0 || step == self.args.max_steps)
            {
                let eval_loss = self.eval_heldout().await?;
                self.telemetry.break_progress_line();
                println!("  📏 EVAL step={} held_out_loss={:.5}", step, eval_loss);
            }

            // Accuracy is what separates a model that learned the task from one that learned the
            // shortcut, and loss cannot tell them apart. Only runs when a task declared an answer
            // span; the three batch sets are taken out of `args` for the call because the scoring
            // needs `&mut self`.
            if let Some(span) = self.args.accuracy_span {
                if !self.args.eval_data.is_empty()
                    && (step % self.args.eval_every.max(1) == 0 || step == self.args.max_steps)
                {
                    let overall = self.eval_accuracy(span).await?;
                    let anti_batches = std::mem::take(&mut self.args.eval_anti_data);
                    let anti = self.eval_accuracy_on(&anti_batches, span).await?;
                    self.args.eval_anti_data = anti_batches;
                    let probe_batches = std::mem::take(&mut self.args.train_probe_data);
                    let probe = self.eval_accuracy_on(&probe_batches, span).await?;
                    self.args.train_probe_data = probe_batches;

                    let (_, _, a_train) = probe.percentages();
                    let (_, _, a_overall) = overall.percentages();
                    let (_, _, a_anti) = anti.percentages();
                    self.telemetry
                        .set_accuracies(crate::telemetry::Accuracies {
                            train: a_train,
                            answer: a_overall,
                            anti: a_anti,
                        });
                    self.telemetry.break_progress_line();
                    println!(
                        "  🐸 ACCURACY step={} train={:.1}% held_out={:.1}% anti={:.1}% gap={:.1}",
                        step,
                        a_train,
                        a_overall,
                        a_anti,
                        a_overall - a_anti
                    );
                }
            }

            // 3. Online Rollout Probing & Lexical Critic Error Feedback Loop
            if self.critic.is_some() && step % self.args.probe_every.max(1) == 0 {
                self.telemetry.break_progress_line();
                self.run_online_probe(step).await?;
            }

            // 4. Checkpointing & Benchmark Suite
            if step % save_every == 0 || step == self.args.max_steps {
                self.telemetry.break_progress_line();
                let ckpt_path = weights_path(&self.args.checkpoint_dir, step);
                self.save_checkpoint(&ckpt_path).await?;
                // A checkpoint is only written from a step that passed the guard, so surviving
                // to one is what "recovered from the rollback" means. Restoring the full rate
                // here keeps a single bad step from halving the LR for the rest of the run.
                if lr_multiplier < 1.0 {
                    println!(
                        "{}",
                        format!("  ↪️  recovered: learning rate back to full (x1.000) at step {step}")
                            .cyan()
                    );
                    lr_multiplier = 1.0;
                }

                if self.critic.is_some() {
                    self.run_checkpoint_benchmark(step).await?;
                }
            }

            step += 1;
        }

        // A window that ends with the last step of the run never reaches the next `begin`, so it
        // is closed here; the block below is the last chance to see it.
        budget.finish();
        if budget.take_ready() {
            self.telemetry.break_progress_line();
            budget.print();
        }

        let wall = run_start.elapsed();
        let paused = self.throttle.paused();
        let busy = wall.saturating_sub(paused);
        let achieved = if wall.is_zero() {
            0.0
        } else {
            busy.as_secs_f64() / wall.as_secs_f64() * 100.0
        };

        self.telemetry.finish_progress();
        println!();
        // Tokens, not steps: with --accum and --batch-size changing between runs the step count
        // no longer says how much text the weights have seen, the token count does.
        println!("  🧮 Tokens seen: {}", self.tokens_seen);
        println!(
            "  🌡️  Pacing summary: {:.1} min asleep of {:.1} min wall, {:.1}% of wall not deliberately slept (duty {:.0}% effective, {:.0}% requested), burst limit {} ms exceeded on {}/{} observed steps, slow steps {}/{}",
            paused.as_secs_f64() / 60.0,
            wall.as_secs_f64() / 60.0,
            achieved,
            self.throttle.effective_duty_percent(),
            self.throttle.duty_percent(),
            self.throttle.burst_ms(),
            self.throttle.over_burst_steps(),
            self.throttle.observations(),
            self.throttle.slow_steps(),
            self.args.max_steps
        );
        if !retry.history().is_empty() {
            println!("  ↩️  Divergence history:");
            for line in retry.history() {
                println!("     - {line}");
            }
        }
        println!();
        println!("{}", "✨ Training Loop Successfully Completed!".green().bold());
        Ok(())
    }
}
