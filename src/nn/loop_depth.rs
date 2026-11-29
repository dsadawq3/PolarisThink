//! Looped (weight-shared) depth: the recipe as data, and a CPU reference of it.
//!
//! # The recipe, and where each number comes from
//!
//! A 5k-parameter model cannot afford depth in parameters, but it can afford depth in
//! *applications* of the same block. Everything below is from the published measurements
//! (Ouro / LoopLM, arXiv 2510.25741; "Closing the Loop", arXiv 2610.00673; "Towards Looped Models
//! Done Right", arXiv 2610.23036; the Universal Transformer), not invented here:
//!
//! 1. `T = 4` passes over the shared block, not more: loops 5-8 move the loss by <= 0.01 nats and
//!    a learned gate spreads its mass over them anyway; `T = 8` produced loss spikes and gradient
//!    oscillations. `RECOMMENDED_COUNT` is 4, `MAX_COUNT` is 8 so the measured range is
//!    expressible rather than encouraged.
//! 2. One shared block applied `T` times; all-shared topology (`z0 = x0`, no prelude, no coda).
//! 3. Input re-injection `z_t = w*e + (1-w)*h_{t-1}`, `w = sigmoid(a)`, `a` one extra parameter
//!    initialised at `w = 0.99`. Without it the later passes are *worse* than the first (measured:
//!    passes 2 and 3 finish ~0.02 nats below pass 1 with it, above it without).
//! 4. Per-pass residual gates after the first pass: `x <- x + alpha_attn*Attn(norm(x))` and
//!    `x <- x + alpha_ff*FFN(norm(x))`, `alpha = sigmoid(theta)`, start 0.5, no weight decay, and
//!    logged every step. Pass 1 is ungated so the gate cannot learn to skip to one pass (measured:
//!    with `R` in {2,3,4} the gates hold at 0.6-0.9; allowing `R = 1` collapses them to 0.1-0.5).
//! 5. Parameter-free RMSNorm on the state at the loop boundary, between passes. Measured: without
//!    it accuracy falls to chance even though the state norm stays bounded. Not applied at `T = 1`.
//! 6. No truncation: the backward runs through every pass into the shared weights, so the block
//!    receives the sum of `T` contributions.
//!
//! # What this file is
//!
//! `LoopSpec` / `LoopGates` are the configuration and the parameters: they are what `ModelConfig`,
//! `polaris.toml` and the checkpoint sidecar carry, and `LoopGates::per_pass` is the row the
//! trainer logs.
//!
//! `RefLoopModel` is the reference implementation: forward, analytic backward through all `T`
//! passes, in `f32` storage with `f64` dot-product accumulation. It is the specification the GPU
//! dispatch graph has to reproduce op for op, and it is checkable on a machine with no GPU — which
//! is the point: the numbers below are verified by finite differences here, so the WGSL port had
//! a ground truth to be written against instead of a guess.
//!
//! # The GPU port
//!
//! Everything below exists in the dispatch graph and is checked against this file:
//!
//! - **Buffers.** `nn::model::LoopPass` holds one `LayerActivations` plus the loop's own rows per
//!   *pass* per block, all referencing the same weight buffers — that is what "shared" means
//!   here, and it is why the extra VRAM is activations, not parameters. The forward and backward
//!   scratch a pass boundary does not need is not allocated (`Option` fields), so `T = 2` without
//!   an injection owns no blend buffer at all.
//! - **Forward.** `nn/forward.rs::dispatch_pass_boundary_forward` runs the parameter-free
//!   RMSNorm (`RMSNORM_FORWARD_WGSL` with a gain of ones) and `LOOP_BLEND_WGSL`; a gated pass
//!   scales both residual adds with `LOOP_SCALED_ADD_WGSL` and keeps the raw projection the gate
//!   scaled. Pass 1 dispatches the dense graph's own nodes, so `T = 1` is the command stream it
//!   always was and not "the same arithmetic".
//! - **Backward.** The passes run in reverse and the block's weight gradients are summed over
//!   all of them — the highest pass's `dB` stores into the parameter, every later one writes the
//!   shared scratch and adds (`nn/model.rs::LayerBindGroups::*_bwd_add`). `LOOP_DOT_WGSL` and
//!   `LOOP_BLEND_DOT_WGSL` reduce `dL/dalpha`, `LOOP_GATE_FINALIZE_WGSL` applies `sigmoid'`.
//! - **Decoder.** `nn/decode.rs` bakes one row set per (block, pass) and the KV cache holds `T`
//!   slots per block, so generation applies the block exactly as often as training did;
//!   `nn/loop_tests.rs::looped_decode_matches_the_full_context_forward` holds the two to the
//!   same logits, bit for bit, at `T = 4`.
//! - **Checkpoint.** The scalars are the last slot of the weights walk and the recipe is in the
//!   sidecar; `Trainer::resume_state` *refuses* a resume whose sidecar disagrees about the loop
//!   instead of warning, because a looped checkpoint resumed dense is a different model.
//! - **Logging.** `LoopGates::per_pass()` and the per-pass loss are the `loop_metrics` object of
//!   every metrics row (`nn/forward.rs::dispatch_pass_loss_probe` + `trainer/loop_metrics.rs`).
//! - **Schedule.** `Trainer::loop_lr_multiplier` applies `[optim] loop_lr_scale`, gated by the
//!   model so a dense arm never inherits it.
//!
//! The acceptance test for the port is this reference, and it is what
//! `nn/loop_tests.rs::the_gpu_loop_is_the_cpu_reference` asserts: the same weights, the same
//! batch, `T = 4` with all three mechanisms on, and every gradient — the shared block's, both
//! token tables', the norm gains' and the loop's own scalars' — equal to `forward_backward` above
//! to f32 noise. `T = 1` is held to the old graph separately, by the fingerprint test in
//! `nn/tests.rs`, which compares bit patterns rather than tolerances.

use anyhow::Result;

/// The logistic function, used for the injection weight and both gates.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `ln(0.99 / 0.01)`: the logit at which the input-injection weight starts at 0.99.
pub const INJECT_LOGIT_AT_0_99: f32 = 4.595_12;

/// The gate logit that starts every per-pass gate at 0.5 (`sigmoid(0) = 0.5`).
pub const GATE_LOGIT_AT_HALF: f32 = 0.0;

/// RMS epsilon of every norm in the reference, matching `ModelConfig::eps`.
pub const REF_EPS: f32 = 1e-5;

/// The looped-depth recipe as data: how many passes, and which of the three mechanisms are on.
///
/// `count == 1` is the default and means *no loop*: one application of the block, no injection, no
/// gate, no boundary norm, so the graph is the dense chain it always was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopSpec {
    /// `T`: applications of the shared block. 1 = off.
    pub count: usize,
    /// Per-pass residual gates (`alpha_attn`, `alpha_ff`); pass 1 stays ungated.
    pub gates: bool,
    /// Input re-injection, `z_t = w*e + (1-w)*h_{t-1}`.
    pub input_inject: bool,
    /// Parameter-free RMSNorm on the state at the loop boundary.
    pub boundary_norm: bool,
}

impl Default for LoopSpec {
    fn default() -> Self {
        // Off, so every run that predates the option is bit-identical to itself.
        Self { count: 1, gates: false, input_inject: false, boundary_norm: false }
    }
}

impl LoopSpec {
    /// The measured sweet spot: loops beyond this move the loss by <= 0.01 nats.
    pub const RECOMMENDED_COUNT: usize = 4;
    /// Hard ceiling of this build: the range the measurements cover. `T = 8` already produced loss
    /// spikes and gradient oscillations in the published runs.
    pub const MAX_COUNT: usize = 8;

    pub fn off() -> Self {
        Self::default()
    }

    /// The full recipe at `count` passes: injection, gates and boundary norm all on.
    pub fn recipe(count: usize) -> Self {
        Self { count: count.max(1), gates: true, input_inject: true, boundary_norm: true }
    }

    pub fn enabled(&self) -> bool {
        self.count > 1
    }

    /// Block applications, with `count = 0` read as the single dense pass it behaves like.
    pub fn passes(&self) -> usize {
        self.count.max(1)
    }

    /// Gated passes: every pass after the first, so `T - 1` when the gates are on.
    pub fn gated_passes(&self) -> usize {
        if self.gates {
            self.passes() - 1
        } else {
            0
        }
    }

    /// Parameters the loop adds to the dense model: the injection logit plus two gate logits per
    /// gated pass. The boundary norm is parameter-free.
    pub fn extra_parameters(&self) -> usize {
        if !self.enabled() {
            return 0;
        }
        usize::from(self.input_inject) + 2 * self.gated_passes()
    }

    /// Logical depth of a model with `num_layers` distinct blocks: block applications per token.
    pub fn logical_depth(&self, num_layers: usize) -> usize {
        num_layers * self.passes()
    }

    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.count >= 1,
            "loop_count must be at least 1 (1 = no loop): got {}",
            self.count
        );
        anyhow::ensure!(
            self.count <= Self::MAX_COUNT,
            "loop_count ({}) is outside the measured range: loops 5-8 change the loss by <= 0.01 \
             nats and T = 8 produced loss spikes and gradient oscillations; the measured sweet spot \
             is {}, the hard ceiling of this build is {}",
            self.count,
            Self::RECOMMENDED_COUNT,
            Self::MAX_COUNT
        );
        if !self.enabled() {
            anyhow::ensure!(
                !(self.gates || self.input_inject || self.boundary_norm),
                "loop_count = 1 applies the block once and never gates it, so loop_gates, \
                 loop_input_inject and loop_boundary_norm have nothing to act on: set loop_count \
                 to the number of passes, or leave the three flags off"
            );
        }
        Ok(())
    }

    /// One line for the startup log, so a run's depth is not something the reader infers.
    pub fn summary(&self) -> String {
        if !self.enabled() {
            return "loop=off (dense, one application per block)".to_string();
        }
        format!(
            "loop=T{} gates={} input_inject={} boundary_norm={} extra_params={}",
            self.passes(),
            self.gates,
            self.input_inject,
            self.boundary_norm,
            self.extra_parameters()
        )
    }
}

/// The loop's trainable scalars, stored in logit space exactly as the GPU graph stores them: one
/// injection logit and one pair of gate logits per gated pass.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopGates {
    /// `a`: the injection logit, `w = sigmoid(a)`.
    pub inject: f32,
    /// `theta_attn` for passes 2..=T in pass order: entry `i` belongs to pass `i + 2`.
    pub attn: Vec<f32>,
    /// `theta_ff` for passes 2..=T in pass order.
    pub ff: Vec<f32>,
}

impl LoopGates {
    /// Every scalar at its measured initial value: `w = 0.99` and both gates at 0.5.
    pub fn new(spec: &LoopSpec) -> Self {
        Self {
            inject: INJECT_LOGIT_AT_0_99,
            attn: vec![GATE_LOGIT_AT_HALF; spec.gated_passes()],
            ff: vec![GATE_LOGIT_AT_HALF; spec.gated_passes()],
        }
    }

    /// The injection weight `w = sigmoid(a)`.
    pub fn weight(&self) -> f32 {
        sigmoid(self.inject)
    }

    /// `alpha_attn` of the 1-based `pass`; pass 1 is ungated and answers 1.0.
    pub fn attn_weight(&self, pass: usize) -> f32 {
        match pass.checked_sub(2).and_then(|i| self.attn.get(i)) {
            Some(theta) => sigmoid(*theta),
            None => 1.0,
        }
    }

    /// `alpha_ff` of the 1-based `pass`; pass 1 is ungated and answers 1.0.
    pub fn ff_weight(&self, pass: usize) -> f32 {
        match pass.checked_sub(2).and_then(|i| self.ff.get(i)) {
            Some(theta) => sigmoid(*theta),
            None => 1.0,
        }
    }

    /// `(w, alpha_attn, alpha_ff)` per pass: the row the trainer logs every step. The LM loss does
    /// not reveal gate collapse while it happens, so these three numbers are the direct evidence.
    pub fn per_pass(&self) -> Vec<(f32, f32, f32)> {
        let passes = self.attn.len() + 1;
        (1..=passes)
            .map(|t| (self.weight(), self.attn_weight(t), self.ff_weight(t)))
            .collect()
    }

    /// Chain rule from the gates' weights to their logits, given `dL/dalpha`.
    pub fn logit_grads(&self, d_weight: f32, d_attn: &[f32], d_ff: &[f32]) -> LoopGates {
        let d_sigmoid = |g: f32, theta: f32| {
            let a = sigmoid(theta);
            g * a * (1.0 - a)
        };
        LoopGates {
            inject: d_sigmoid(d_weight, self.inject),
            attn: d_attn.iter().zip(&self.attn).map(|(&g, &t)| d_sigmoid(g, t)).collect(),
            ff: d_ff.iter().zip(&self.ff).map(|(&g, &t)| d_sigmoid(g, t)).collect(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The CPU reference: the recipe as arithmetic.
// ---------------------------------------------------------------------------------------------

/// Shape of the reference model. `hidden % heads == 0`; `head_dim` even for RoPE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefDims {
    pub vocab: usize,
    pub hidden: usize,
    pub inter: usize,
    pub heads: usize,
    pub seq: usize,
    pub batch: usize,
}

impl RefDims {
    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
    pub fn rows(&self) -> usize {
        self.batch * self.seq
    }
}

/// The shared block and the two token tables, flat and row-major, in the shapes the GPU buffers
/// carry. One block: the loop's whole point is that it is shared.
#[derive(Debug, Clone)]
pub struct RefWeights {
    /// `[vocab, hidden]`
    pub embed: Vec<f32>,
    /// `[vocab, hidden]`
    pub lm_head: Vec<f32>,
    /// `[hidden]`
    pub final_norm: Vec<f32>,
    /// `[hidden]`
    pub attn_norm: Vec<f32>,
    /// `[hidden, 3 * hidden]`
    pub w_qkv: Vec<f32>,
    /// `[hidden, hidden]`
    pub w_o: Vec<f32>,
    /// `[hidden]`
    pub mlp_norm: Vec<f32>,
    /// `[hidden, 2 * inter]`
    pub w_gate_up: Vec<f32>,
    /// `[inter, hidden]`
    pub w_down: Vec<f32>,
}

impl RefWeights {
    pub fn zeros(d: &RefDims) -> Self {
        Self {
            embed: vec![0.0; d.vocab * d.hidden],
            lm_head: vec![0.0; d.vocab * d.hidden],
            final_norm: vec![1.0; d.hidden],
            attn_norm: vec![1.0; d.hidden],
            w_qkv: vec![0.0; d.hidden * 3 * d.hidden],
            w_o: vec![0.0; d.hidden * d.hidden],
            mlp_norm: vec![1.0; d.hidden],
            w_gate_up: vec![0.0; d.hidden * 2 * d.inter],
            w_down: vec![0.0; d.inter * d.hidden],
        }
    }

    /// Deterministic pseudo-random weights from a local stream, so no test can perturb another.
    pub fn seeded(d: &RefDims, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        Self {
            embed: normal(&mut rng, d.vocab * d.hidden, 1.0),
            lm_head: normal(&mut rng, d.vocab * d.hidden, 0.3),
            final_norm: gains(&mut rng, d.hidden),
            attn_norm: gains(&mut rng, d.hidden),
            w_qkv: normal(&mut rng, d.hidden * 3 * d.hidden, 0.3),
            w_o: normal(&mut rng, d.hidden * d.hidden, 0.3),
            mlp_norm: gains(&mut rng, d.hidden),
            w_gate_up: normal(&mut rng, d.hidden * 2 * d.inter, 0.3),
            w_down: normal(&mut rng, d.inter * d.hidden, 0.3),
        }
    }

    pub fn get<'a>(&'a self, name: &str) -> &'a [f32] {
        match name {
            "embed" => &self.embed,
            "lm_head" => &self.lm_head,
            "final_norm" => &self.final_norm,
            "attn_norm" => &self.attn_norm,
            "w_qkv" => &self.w_qkv,
            "w_o" => &self.w_o,
            "mlp_norm" => &self.mlp_norm,
            "w_gate_up" => &self.w_gate_up,
            "w_down" => &self.w_down,
            other => panic!("no weight named {other}"),
        }
    }

    pub fn get_mut<'a>(&'a mut self, name: &str) -> &'a mut [f32] {
        match name {
            "embed" => &mut self.embed,
            "lm_head" => &mut self.lm_head,
            "final_norm" => &mut self.final_norm,
            "attn_norm" => &mut self.attn_norm,
            "w_qkv" => &mut self.w_qkv,
            "w_o" => &mut self.w_o,
            "mlp_norm" => &mut self.mlp_norm,
            "w_gate_up" => &mut self.w_gate_up,
            "w_down" => &mut self.w_down,
            other => panic!("no weight named {other}"),
        }
    }
}

/// The shared block's gradient for one pass, kept separate so the pass's own contribution can be
/// measured before it is summed into the total.
#[derive(Debug, Clone, Default)]
pub struct BlockGrads {
    pub attn_norm: Vec<f32>,
    pub w_qkv: Vec<f32>,
    pub w_o: Vec<f32>,
    pub mlp_norm: Vec<f32>,
    pub w_gate_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

impl BlockGrads {
    fn zeros(d: &RefDims) -> Self {
        Self {
            attn_norm: vec![0.0; d.hidden],
            w_qkv: vec![0.0; d.hidden * 3 * d.hidden],
            w_o: vec![0.0; d.hidden * d.hidden],
            mlp_norm: vec![0.0; d.hidden],
            w_gate_up: vec![0.0; d.hidden * 2 * d.inter],
            w_down: vec![0.0; d.inter * d.hidden],
        }
    }

    fn accumulate(&mut self, other: &BlockGrads) {
        for (dst, src) in [
            (&mut self.attn_norm, &other.attn_norm),
            (&mut self.w_qkv, &other.w_qkv),
            (&mut self.w_o, &other.w_o),
            (&mut self.mlp_norm, &other.mlp_norm),
            (&mut self.w_gate_up, &other.w_gate_up),
            (&mut self.w_down, &other.w_down),
        ] {
            add_into(dst, src);
        }
    }

    fn norm(&self) -> f32 {
        let sum: f64 = [
            &self.attn_norm,
            &self.w_qkv,
            &self.w_o,
            &self.mlp_norm,
            &self.w_gate_up,
            &self.w_down,
        ]
        .into_iter()
        .flat_map(|v| v.iter().map(|x| (*x as f64) * (*x as f64)))
        .sum();
        sum.sqrt() as f32
    }
}

/// Gradient of everything the loop trains, in weight space (gates already through `sigmoid'`).
#[derive(Debug, Clone)]
pub struct RefGrads {
    pub embed: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub block: BlockGrads,
    /// `dL/da` in logit space.
    pub inject: f32,
    pub attn: Vec<f32>,
    pub ff: Vec<f32>,
    /// Norm of the shared block's gradient contribution from each pass. A pass contributing
    /// nothing here is a pass the backward did not reach — the truncation the recipe forbids, which
    /// a check on the summed gradient alone would not catch.
    pub per_pass_block_norm: Vec<f32>,
}

impl RefGrads {
    pub fn zeros(d: &RefDims, spec: &LoopSpec) -> Self {
        Self {
            embed: vec![0.0; d.vocab * d.hidden],
            lm_head: vec![0.0; d.vocab * d.hidden],
            final_norm: vec![0.0; d.hidden],
            block: BlockGrads::zeros(d),
            inject: 0.0,
            attn: vec![0.0; spec.gated_passes()],
            ff: vec![0.0; spec.gated_passes()],
            per_pass_block_norm: vec![0.0; spec.passes()],
        }
    }

    /// Every dense weight gradient by name, for the finite-difference driver.
    pub fn get<'a>(&'a self, name: &str) -> &'a [f32] {
        match name {
            "embed" => &self.embed,
            "lm_head" => &self.lm_head,
            "final_norm" => &self.final_norm,
            "attn_norm" => &self.block.attn_norm,
            "w_qkv" => &self.block.w_qkv,
            "w_o" => &self.block.w_o,
            "mlp_norm" => &self.block.mlp_norm,
            "w_gate_up" => &self.block.w_gate_up,
            "w_down" => &self.block.w_down,
            other => panic!("no gradient named {other}"),
        }
    }
}

/// What one pass did, for the per-step log row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PassDiagnostic {
    /// 1-based pass number.
    pub pass: usize,
    pub injected: bool,
    pub boundary_normed: bool,
    pub alpha_attn: f32,
    pub alpha_ff: f32,
    /// RMS of the state this pass produced.
    pub state_rms: f32,
}

/// One fixed batch of token ids.
#[derive(Debug, Clone)]
pub struct RefBatch {    pub inputs: Vec<u32>,
    pub targets: Vec<u32>,
}

impl RefBatch {
    pub fn seeded(d: &RefDims, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let pick = |rng: &mut SplitMix64| -> Vec<u32> {
            (0..d.rows())
                .map(|_| (rng.next_f32() * d.vocab as f32) as u32 % d.vocab as u32)
                .collect()
        };
        Self { inputs: pick(&mut rng), targets: pick(&mut rng) }
    }
}

/// What a pass feeds into the blend of the next pass. Only present on passes that injected.
#[derive(Debug, Clone)]
struct InjectionTape {
    /// The embedding of this batch, `[rows, hidden]`.
    e: Vec<f32>,
    /// `h_{t-1}` as the blend saw it, i.e. after the boundary norm when that ran.
    h: Vec<f32>,
    /// `w = sigmoid(a)` at the time of the forward.
    w: f32,
}

/// The loop-boundary norm: its input and its per-row `1/rms`.
#[derive(Debug, Clone)]
struct BoundaryTape {
    x: Vec<f32>,
    inv: Vec<f32>,
}

/// Per-pass activations the backward reads. One instance per application of the block.
#[derive(Debug, Clone)]
struct PassTape {
    /// Block input, `[rows, hidden]`.
    z: Vec<f32>,
    n1: Vec<f32>,
    inv1: Vec<f32>,
    /// QKV after RoPE, `[rows, 3 * hidden]`.
    qkv: Vec<f32>,
    /// Causal softmax rows, `[rows, heads, seq]`; masked entries exactly zero.
    probs: Vec<f32>,
    ctx: Vec<f32>,
    /// `Attn(norm(x))` before its scale: the gate's derivative reads it.
    proj: Vec<f32>,
    x_mid: Vec<f32>,
    n2: Vec<f32>,
    inv2: Vec<f32>,
    gu: Vec<f32>,
    sw: Vec<f32>,
    /// `FFN(norm(x))` before its scale.
    down: Vec<f32>,
    /// State this pass produced, `[rows, hidden]`.
    out: Vec<f32>,
    injection: Option<InjectionTape>,
    boundary: Option<BoundaryTape>,
    /// `alpha_attn` and `alpha_ff` this pass actually used (1.0 when ungated).
    alpha_attn: f32,
    alpha_ff: f32,
}

/// The looped model as a CPU reference.
#[derive(Debug, Clone)]
pub struct RefLoopModel {
    pub dims: RefDims,
    pub spec: LoopSpec,
    pub weights: RefWeights,
    pub gates: LoopGates,
}

impl RefLoopModel {
    pub fn seeded(dims: RefDims, spec: LoopSpec, seed: u64) -> Self {
        assert!(dims.heads > 0 && dims.hidden % dims.heads == 0, "hidden must divide by heads");
        assert!(dims.head_dim() % 2 == 0, "head_dim must be even for RoPE");
        assert!(dims.seq > 0 && dims.batch > 0, "a batch needs a positive shape");
        Self { weights: RefWeights::seeded(&dims, seed), gates: LoopGates::new(&spec), dims, spec }
    }

    /// Distinct weights the model trains, loop scalars included. The shared block counts once,
    /// which is the whole argument for looping.
    pub fn physical_parameters(&self) -> usize {
        let d = &self.dims;
        let block = d.hidden
            + d.hidden * 3 * d.hidden
            + d.hidden * d.hidden
            + d.hidden
            + d.hidden * 2 * d.inter
            + d.inter * d.hidden;
        2 * d.vocab * d.hidden + d.hidden + block + self.spec.extra_parameters()
    }

    /// Block applications per token: the depth the loop buys without parameters.
    pub fn logical_depth(&self) -> usize {
        self.spec.logical_depth(1)
    }

    /// Loss of the last pass: what training minimises.
    pub fn loss(&self, batch: &RefBatch) -> f32 {
        let (_, states) = self.run_passes(batch);
        let state = states.last().expect("the loop always runs at least one pass");
        self.head_loss(state, batch).0
    }

    /// Loss read at *every* pass's state. This makes the measured claim checkable: with the
    /// injection on, the later passes finish below the first; without it, above.
    pub fn pass_losses(&self, batch: &RefBatch) -> Vec<f32> {
        let (_, states) = self.run_passes(batch);
        states.iter().map(|s| self.head_loss(s, batch).0).collect()
    }

    /// What each pass actually did: whether it injected, whether the boundary norm ran, the gate
    /// values it used and the RMS of the state it produced. This is the per-step log row the
    /// recipe asks for — the LM loss does not reveal gate collapse while it happens.
    pub fn diagnostics(&self, batch: &RefBatch) -> Vec<PassDiagnostic> {
        let (tapes, states) = self.run_passes(batch);
        tapes
            .iter()
            .zip(&states)
            .enumerate()
            .map(|(i, (tape, state))| PassDiagnostic {
                pass: i + 1,
                injected: tape.injection.is_some(),
                boundary_normed: tape.boundary.is_some(),
                alpha_attn: tape.alpha_attn,
                alpha_ff: tape.alpha_ff,
                state_rms: rms_of(state),
            })
            .collect()
    }

    /// Softmax loss and its gradient with respect to the logits, mean over rows.
    fn head_loss(&self, state: &[f32], batch: &RefBatch) -> (f32, Vec<f32>) {
        let d = &self.dims;
        let (y, _) = rmsnorm(state, &self.weights.final_norm, d.hidden, REF_EPS);
        let logits = matmul_nt(&y, &self.weights.lm_head, d.rows(), d.hidden, d.vocab);
        cross_entropy(&logits, &batch.targets, d.rows(), d.vocab)
    }

    /// Forward through all `T` passes. Returns the tapes and the state each pass produced.
    fn run_passes(&self, batch: &RefBatch) -> (Vec<PassTape>, Vec<Vec<f32>>) {
        let d = &self.dims;
        let rows = d.rows();
        let e = gather(&self.weights.embed, &batch.inputs, d.vocab, d.hidden);
        let mut state = e.clone();
        let mut tapes: Vec<PassTape> = Vec::with_capacity(self.spec.passes());
        let mut states: Vec<Vec<f32>> = Vec::with_capacity(self.spec.passes());

        for pass in 1..=self.spec.passes() {
            let mut tape = PassTape {
                z: vec![0.0; rows * d.hidden],
                n1: vec![],
                inv1: vec![],
                qkv: vec![],
                probs: vec![],
                ctx: vec![],
                proj: vec![],
                x_mid: vec![],
                n2: vec![],
                inv2: vec![],
                gu: vec![],
                sw: vec![],
                down: vec![],
                out: vec![],
                injection: None,
                boundary: None,
                alpha_attn: 1.0,
                alpha_ff: 1.0,
            };

            // The block input: the embedding on pass 1, the re-injected state afterwards.
            let z = if pass == 1 {
                e.clone()
            } else {
                let mut h = state.clone();
                if self.spec.boundary_norm {
                    let (normalised, inv) = rmsnorm_plain(&h, d.hidden, REF_EPS);
                    tape.boundary = Some(BoundaryTape { x: h.clone(), inv });
                    h = normalised;
                }
                if self.spec.input_inject {
                    let w = self.gates.weight();
                    tape.injection = Some(InjectionTape { e: e.clone(), h: h.clone(), w });
                    blend(&e, &h, w)
                } else {
                    h
                }
            };
            tape.z = z.clone();

            let (n1, inv1) = rmsnorm(&z, &self.weights.attn_norm, d.hidden, REF_EPS);
            let mut qkv = matmul(&n1, &self.weights.w_qkv, rows, d.hidden, 3 * d.hidden);
            rope(&mut qkv, d, 1.0);
            let (ctx, probs) = attention(&qkv, d);
            let proj = matmul(&ctx, &self.weights.w_o, rows, d.hidden, d.hidden);

            let alpha_attn = if self.spec.gates && pass > 1 { self.gates.attn_weight(pass) } else { 1.0 };
            let mut x_mid = z.clone();
            axpy(&mut x_mid, &proj, alpha_attn);

            let (n2, inv2) = rmsnorm(&x_mid, &self.weights.mlp_norm, d.hidden, REF_EPS);
            let gu = matmul(&n2, &self.weights.w_gate_up, rows, d.hidden, 2 * d.inter);
            let sw = swiglu(&gu, d.inter);
            let down = matmul(&sw, &self.weights.w_down, rows, d.inter, d.hidden);

            let alpha_ff = if self.spec.gates && pass > 1 { self.gates.ff_weight(pass) } else { 1.0 };
            let mut out = x_mid.clone();
            axpy(&mut out, &down, alpha_ff);

            tape.n1 = n1;
            tape.inv1 = inv1;
            tape.qkv = qkv;
            tape.probs = probs;
            tape.ctx = ctx;
            tape.proj = proj;
            tape.x_mid = x_mid;
            tape.n2 = n2;
            tape.inv2 = inv2;
            tape.gu = gu;
            tape.sw = sw;
            tape.down = down;
            tape.out = out.clone();
            tape.alpha_attn = alpha_attn;
            tape.alpha_ff = alpha_ff;

            tapes.push(tape);
            states.push(out.clone());
            state = out;
        }
        (tapes, states)
    }

    /// Loss and the analytic gradient of every parameter, including the loop scalars.
    /// The backward walks the passes in reverse and crosses each injection on its way out, so
    /// nothing is truncated.
    pub fn forward_backward(&self, batch: &RefBatch) -> (f32, RefGrads) {
        let d = &self.dims;
        let rows = d.rows();
        let (tapes, states) = self.run_passes(batch);
        let last = states.last().expect("the loop always runs at least one pass");

        let mut g = RefGrads::zeros(d, &self.spec);

        // Head: logits = norm(state) @ lm_head^T.
        let (y, final_inv) = rmsnorm(last, &self.weights.final_norm, d.hidden, REF_EPS);
        let logits = matmul_nt(&y, &self.weights.lm_head, rows, d.hidden, d.vocab);
        let (loss, d_logits) = cross_entropy(&logits, &batch.targets, rows, d.vocab);
        g.lm_head = matmul_nt_dw(&d_logits, &y, rows, d.hidden, d.vocab);
        let d_y = matmul_nt_dx(&d_logits, &self.weights.lm_head, rows, d.hidden, d.vocab);
        let (mut d_state, d_final_norm) =
            rmsnorm_bwd(&d_y, last, &final_inv, &self.weights.final_norm, d.hidden);
        g.final_norm = d_final_norm;

        let mut d_gate_attn = vec![0.0f32; self.spec.gated_passes()];
        let mut d_gate_ff = vec![0.0f32; self.spec.gated_passes()];
        let mut d_inject_weight = 0.0f32;

        for i in (0..tapes.len()).rev() {
            let pass = i + 1;
            let tape = &tapes[i];
            let gated = self.spec.gates && pass > 1;
            let mut local = BlockGrads::zeros(d);

            // FFN residual: out = x_mid + alpha_ff * down.
            let d_out = d_state.clone();
            let d_down = if gated { scale(&d_out, tape.alpha_ff) } else { d_out.clone() };
            if gated {
                d_gate_ff[i - 1] += dot(&d_out, &tape.down);
            }
            let mut d_x_mid = d_out;

            // down projection.
            local.w_down = matmul_t_dw(&tape.sw, &d_down, rows, d.inter, d.hidden);
            let d_sw = matmul_t_dx(&d_down, &self.weights.w_down, rows, d.inter, d.hidden);

            // SwiGLU.
            let d_gu = swiglu_bwd(&d_sw, &tape.gu, d.inter);
            local.w_gate_up = matmul_t_dw(&tape.n2, &d_gu, rows, d.hidden, 2 * d.inter);
            let d_n2 = matmul_t_dx(&d_gu, &self.weights.w_gate_up, rows, d.hidden, 2 * d.inter);

            // mlp_norm backward into x_mid.
            let (d_norm2_in, d_mlp_norm) =
                rmsnorm_bwd(&d_n2, &tape.x_mid, &tape.inv2, &self.weights.mlp_norm, d.hidden);
            local.mlp_norm = d_mlp_norm;
            add_into(&mut d_x_mid, &d_norm2_in);

            // Attention residual: x_mid = z + alpha_attn * proj.
            let d_proj = if gated { scale(&d_x_mid, tape.alpha_attn) } else { d_x_mid.clone() };
            if gated {
                d_gate_attn[i - 1] += dot(&d_x_mid, &tape.proj);
            }
            let mut d_z = d_x_mid;

            // out projection.
            local.w_o = matmul_t_dw(&tape.ctx, &d_proj, rows, d.hidden, d.hidden);
            let d_ctx = matmul_t_dx(&d_proj, &self.weights.w_o, rows, d.hidden, d.hidden);

            // Causal attention backward, then the inverse rotation on dQ and dK.
            let mut d_qkv = attention_bwd(&d_ctx, &tape.qkv, &tape.probs, d);
            rope(&mut d_qkv, d, -1.0);

            // Fused QKV projection.
            local.w_qkv = matmul_t_dw(&tape.n1, &d_qkv, rows, d.hidden, 3 * d.hidden);
            let d_n1 = matmul_t_dx(&d_qkv, &self.weights.w_qkv, rows, d.hidden, 3 * d.hidden);

            // attn_norm backward into the block input z.
            let (d_norm1_in, d_attn_norm) =
                rmsnorm_bwd(&d_n1, &tape.z, &tape.inv1, &self.weights.attn_norm, d.hidden);
            local.attn_norm = d_attn_norm;
            add_into(&mut d_z, &d_norm1_in);

            // Record this pass's own contribution, then sum it into the shared weights.
            g.per_pass_block_norm[i] = local.norm();
            g.block.accumulate(&local);

            // Out of the block: the embedding on pass 1, the injection of the next pass otherwise.
            if pass == 1 {
                add_into(&mut g.embed, &scatter(&d_z, &batch.inputs, d.vocab, d.hidden));
                d_state = vec![0.0; rows * d.hidden];
                continue;
            }
            d_state = d_z;
            if let Some(inj) = &tape.injection {
                add_into(&mut g.embed, &scatter(&scale(&d_state, inj.w), &batch.inputs, d.vocab, d.hidden));
                // dz/da = w(1-w)(e - h)
                d_inject_weight += dot(&d_state, &blend_derivative(&inj.e, &inj.h, inj.w));
                d_state = scale(&d_state, 1.0 - inj.w);
            }
            if let Some(b) = &tape.boundary {
                d_state = rmsnorm_plain_bwd(&d_state, &b.x, &b.inv, d.hidden);
            }
        }

        // Gate logits: dL/dtheta = dL/dalpha * alpha(1-alpha).
        for (i, theta) in self.gates.attn.iter().enumerate() {
            let a = sigmoid(*theta);
            g.attn[i] = d_gate_attn[i] * a * (1.0 - a);
        }
        for (i, theta) in self.gates.ff.iter().enumerate() {
            let a = sigmoid(*theta);
            g.ff[i] = d_gate_ff[i] * a * (1.0 - a);
        }
        let w = self.gates.weight();
        g.inject = d_inject_weight * w * (1.0 - w);

        (loss, g)
    }

    /// The block chain as it ran before the loop existed: one application, no injection, no gate,
    /// no boundary norm. `T = 1` has to reproduce this bit for bit, and this is the code that says
    /// what "this" is.
    pub fn dense_reference(&self, batch: &RefBatch) -> (f32, RefGrads) {
        let d = &self.dims;
        let rows = d.rows();
        let e = gather(&self.weights.embed, &batch.inputs, d.vocab, d.hidden);

        let (n1, inv1) = rmsnorm(&e, &self.weights.attn_norm, d.hidden, REF_EPS);
        let mut qkv = matmul(&n1, &self.weights.w_qkv, rows, d.hidden, 3 * d.hidden);
        rope(&mut qkv, d, 1.0);
        let (ctx, probs) = attention(&qkv, d);
        let proj = matmul(&ctx, &self.weights.w_o, rows, d.hidden, d.hidden);
        let mut x_mid = e.clone();
        axpy(&mut x_mid, &proj, 1.0);

        let (n2, inv2) = rmsnorm(&x_mid, &self.weights.mlp_norm, d.hidden, REF_EPS);
        let gu = matmul(&n2, &self.weights.w_gate_up, rows, d.hidden, 2 * d.inter);
        let sw = swiglu(&gu, d.inter);
        let down = matmul(&sw, &self.weights.w_down, rows, d.inter, d.hidden);
        let mut out = x_mid.clone();
        axpy(&mut out, &down, 1.0);

        let (y, final_inv) = rmsnorm(&out, &self.weights.final_norm, d.hidden, REF_EPS);
        let logits = matmul_nt(&y, &self.weights.lm_head, rows, d.hidden, d.vocab);
        let (loss, d_logits) = cross_entropy(&logits, &batch.targets, rows, d.vocab);

        let mut g = RefGrads::zeros(d, &LoopSpec::off());
        g.lm_head = matmul_nt_dw(&d_logits, &y, rows, d.hidden, d.vocab);
        let d_y = matmul_nt_dx(&d_logits, &self.weights.lm_head, rows, d.hidden, d.vocab);
        let (mut d_out, d_final_norm) =
            rmsnorm_bwd(&d_y, &out, &final_inv, &self.weights.final_norm, d.hidden);
        g.final_norm = d_final_norm;

        // FFN.
        let d_down = d_out.clone();
        g.block.w_down = matmul_t_dw(&sw, &d_down, rows, d.inter, d.hidden);
        let d_sw = matmul_t_dx(&d_down, &self.weights.w_down, rows, d.inter, d.hidden);
        let d_gu = swiglu_bwd(&d_sw, &gu, d.inter);
        g.block.w_gate_up = matmul_t_dw(&n2, &d_gu, rows, d.hidden, 2 * d.inter);
        let d_n2 = matmul_t_dx(&d_gu, &self.weights.w_gate_up, rows, d.hidden, 2 * d.inter);
        let (d_norm2_in, d_mlp_norm) =
            rmsnorm_bwd(&d_n2, &x_mid, &inv2, &self.weights.mlp_norm, d.hidden);
        g.block.mlp_norm = d_mlp_norm;
        add_into(&mut d_out, &d_norm2_in);

        // Attention.
        let d_proj = d_out.clone();
        g.block.w_o = matmul_t_dw(&ctx, &d_proj, rows, d.hidden, d.hidden);
        let d_ctx = matmul_t_dx(&d_proj, &self.weights.w_o, rows, d.hidden, d.hidden);
        let mut d_qkv = attention_bwd(&d_ctx, &qkv, &probs, d);
        rope(&mut d_qkv, d, -1.0);
        g.block.w_qkv = matmul_t_dw(&n1, &d_qkv, rows, d.hidden, 3 * d.hidden);
        let d_n1 = matmul_t_dx(&d_qkv, &self.weights.w_qkv, rows, d.hidden, 3 * d.hidden);
        let (d_norm1_in, d_attn_norm) =
            rmsnorm_bwd(&d_n1, &e, &inv1, &self.weights.attn_norm, d.hidden);
        g.block.attn_norm = d_attn_norm;
        let mut d_z = d_out;
        add_into(&mut d_z, &d_norm1_in);
        g.embed = scatter(&d_z, &batch.inputs, d.vocab, d.hidden);

        (loss, g)
    }
}

// ---------------------------------------------------------------------------------------------
// Arithmetic.
// ---------------------------------------------------------------------------------------------

/// Deterministic stream for the reference's own weights and batches.
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1), from the top 24 bits so every value is exactly representable.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }
}

/// Box-Muller normal draws from the reference's own stream.
fn normal(rng: &mut SplitMix64, n: usize, std: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let u1 = rng.next_f32().max(f32::EPSILON);
            let u2 = rng.next_f32();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * std
        })
        .collect()
}

/// Norm gains around 1, so no norm starts at a degenerate scale.
fn gains(rng: &mut SplitMix64, n: usize) -> Vec<f32> {
    (0..n).map(|_| 1.0 + (rng.next_f32() - 0.5) * 0.2).collect()
}

/// `y = x @ w`, `x: [rows, k]`, `w: [k, n]`, `y: [rows, n]`; dot products accumulated in `f64`.
pub fn matmul(x: &[f32], w: &[f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let yr = &mut y[r * n..(r + 1) * n];
        for c in 0..k {
            let xv = xr[c] as f64;
            if xv == 0.0 {
                continue;
            }
            let wc = &w[c * n..(c + 1) * n];
            for j in 0..n {
                yr[j] += (xv * wc[j] as f64) as f32;
            }
        }
    }
    y
}

/// `dw = xᵀ @ dy`, `x: [rows, k]`, `dy: [rows, n]`, `dw: [k, n]`.
pub fn matmul_t_dw(x: &[f32], dy: &[f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut dw = vec![0.0f32; k * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let dr = &dy[r * n..(r + 1) * n];
        for c in 0..k {
            let xv = xr[c] as f64;
            if xv == 0.0 {
                continue;
            }
            let drow = &mut dw[c * n..(c + 1) * n];
            for j in 0..n {
                drow[j] += (xv * dr[j] as f64) as f32;
            }
        }
    }
    dw
}

/// `dx = dy @ wᵀ`, `dy: [rows, n]`, `w: [k, n]`, `dx: [rows, k]`.
pub fn matmul_t_dx(dy: &[f32], w: &[f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut dx = vec![0.0f32; rows * k];
    for r in 0..rows {
        let dr = &dy[r * n..(r + 1) * n];
        let xr = &mut dx[r * k..(r + 1) * k];
        for c in 0..k {
            let wc = &w[c * n..(c + 1) * n];
            let sum: f64 = (0..n).map(|j| dr[j] as f64 * wc[j] as f64).sum();
            xr[c] = sum as f32;
        }
    }
    dx
}

/// `dx = dy @ w`, for a weight stored the way the two token tables are: `[n, k]`, i.e. the
/// forward applies `x · wᵀ`. `dy: [rows, n]`, `w: [n, k]`, `dx: [rows, k]`.
pub fn matmul_nt_dx(dy: &[f32], w: &[f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut dx = vec![0.0f32; rows * k];
    for r in 0..rows {
        let dr = &dy[r * n..(r + 1) * n];
        let xr = &mut dx[r * k..(r + 1) * k];
        for c in 0..k {
            let sum: f64 = (0..n).map(|j| dr[j] as f64 * w[j * k + c] as f64).sum();
            xr[c] = sum as f32;
        }
    }
    dx
}

/// `y = x @ wᵀ`, for a weight stored the way the two token tables are: `[n, k]`.
/// `x: [rows, k]`, `w: [n, k]`, `y: [rows, n]`.
pub fn matmul_nt(x: &[f32], w: &[f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let yr = &mut y[r * n..(r + 1) * n];
        for j in 0..n {
            let wr = &w[j * k..(j + 1) * k];
            let sum: f64 = (0..k).map(|c| xr[c] as f64 * wr[c] as f64).sum();
            yr[j] = sum as f32;
        }
    }
    y
}

/// `dw = dyᵀ @ x`, in the `[n, k]` layout of the token tables: `dy: [rows, n]`, `x: [rows, k]`.
pub fn matmul_nt_dw(dy: &[f32], x: &[f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut dw = vec![0.0f32; n * k];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let dr = &dy[r * n..(r + 1) * n];
        for j in 0..n {
            let d = dr[j] as f64;
            if d == 0.0 {
                continue;
            }
            let row = &mut dw[j * k..(j + 1) * k];
            for c in 0..k {
                row[c] += (d * xr[c] as f64) as f32;
            }
        }
    }
    dw
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>() as f32
}

pub fn scale(v: &[f32], s: f32) -> Vec<f32> {
    v.iter().map(|x| x * s).collect()
}

/// `dst += src`.
pub fn add_into(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += *s;
    }
}

/// `dst += alpha * src`.
pub fn axpy(dst: &mut [f32], src: &[f32], alpha: f32) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += alpha * *s;
    }
}

/// Row-wise RMSNorm with a gain: `y = gamma * x / rms(x)`.
fn rmsnorm(x: &[f32], gamma: &[f32], d: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let rows = x.len() / d;
    let mut y = vec![0.0f32; x.len()];
    let mut inv = vec![0.0f32; rows];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let ms = xr.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / d as f64;
        let i = 1.0 / ((ms as f32) + eps).sqrt();
        inv[r] = i;
        for c in 0..d {
            y[r * d + c] = xr[c] * i * gamma[c];
        }
    }
    (y, inv)
}

/// The loop-boundary norm: parameter-free, so it adds no weight and no checkpoint byte.
fn rmsnorm_plain(x: &[f32], d: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let ones = vec![1.0f32; d];
    rmsnorm(x, &ones, d, eps)
}

fn rmsnorm_bwd(
    dy: &[f32],
    x: &[f32],
    inv: &[f32],
    gamma: &[f32],
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let rows = x.len() / d;
    let mut dx = vec![0.0f32; x.len()];
    let mut dgamma = vec![0.0f32; d];
    for r in 0..rows {
        let i = inv[r];
        let xr = &x[r * d..(r + 1) * d];
        let dr = &dy[r * d..(r + 1) * d];
        // dxhat = dy * gamma, mean = mean(dxhat * xhat)
        let mut mean = 0.0f64;
        for c in 0..d {
            mean += dr[c] as f64 * gamma[c] as f64 * (xr[c] as f64 * i as f64);
        }
        mean /= d as f64;
        for c in 0..d {
            let xhat = xr[c] * i;
            let dxhat = dr[c] * gamma[c];
            dx[r * d + c] = i * (dxhat - mean as f32 * xhat);
            dgamma[c] += dr[c] * xhat;
        }
    }
    (dx, dgamma)
}

fn rmsnorm_plain_bwd(dy: &[f32], x: &[f32], inv: &[f32], d: usize) -> Vec<f32> {
    let ones = vec![1.0f32; d];
    rmsnorm_bwd(dy, x, inv, &ones, d).0
}

/// RoPE on the fused `[rows, 3 * hidden]` QKV buffer: `sign = 1` rotates, `-1` is the inverse the
/// backward applies. Position is `row % seq`, exactly as the kernel takes it.
fn rope(qkv: &mut [f32], d: &RefDims, sign: f32) {
    let hidden = d.hidden;
    let half = d.head_dim() / 2;
    let rows = qkv.len() / (3 * hidden);
    for r in 0..rows {
        let pos = (r % d.seq) as f32;
        for h in 0..d.heads {
            for pair in 0..half {
                let freq = 1.0 / 10000f32.powf(2.0 * pair as f32 / d.head_dim() as f32);
                let angle = pos * freq * sign;
                let (s, c) = angle.sin_cos();
                for base in [0usize, hidden] {
                    let off = r * 3 * hidden + base + h * d.head_dim() + pair * 2;
                    let (a, b) = (qkv[off], qkv[off + 1]);
                    qkv[off] = a * c - b * s;
                    qkv[off + 1] = a * s + b * c;
                }
            }
        }
    }
}

/// Causal softmax attention over the fused QKV layout. Returns the context and the masked
/// probabilities, `[rows, heads, seq]`.
fn attention(qkv: &[f32], d: &RefDims) -> (Vec<f32>, Vec<f32>) {
    let hidden = d.hidden;
    let hd = d.head_dim();
    let rows = d.rows();
    let mut ctx = vec![0.0f32; rows * hidden];
    let mut probs = vec![0.0f32; rows * d.heads * d.seq];
    let scale = 1.0 / (hd as f32).sqrt();
    for r in 0..rows {
        let b = r / d.seq;
        let pos = r % d.seq;
        for h in 0..d.heads {
            let q = &qkv[r * 3 * hidden + h * hd..r * 3 * hidden + (h + 1) * hd];
            let mut scores = Vec::with_capacity(pos + 1);
            for j in 0..=pos {
                let krow = b * d.seq + j;
                let k = &qkv[krow * 3 * hidden + hidden + h * hd..krow * 3 * hidden + hidden + (h + 1) * hd];
                let s: f64 = (0..hd).map(|c| q[c] as f64 * k[c] as f64).sum();
                scores.push(s as f32 * scale);
            }
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut exps = scores.iter().map(|s| (*s - max).exp()).collect::<Vec<f32>>();
            let sum: f32 = exps.iter().sum();
            for e in exps.iter_mut() {
                *e /= sum;
            }
            for (j, p) in exps.iter().enumerate() {
                probs[(r * d.heads + h) * d.seq + j] = *p;
                let krow = b * d.seq + j;
                let v = &qkv[krow * 3 * hidden + 2 * hidden + h * hd..krow * 3 * hidden + 2 * hidden + (h + 1) * hd];
                for c in 0..hd {
                    ctx[r * hidden + h * hd + c] += *p * v[c];
                }
            }
        }
    }
    (ctx, probs)
}

fn attention_bwd(d_ctx: &[f32], qkv: &[f32], probs: &[f32], d: &RefDims) -> Vec<f32> {
    let hidden = d.hidden;
    let hd = d.head_dim();
    let rows = d.rows();
    let scale = 1.0 / (hd as f32).sqrt();
    let mut d_qkv = vec![0.0f32; rows * 3 * hidden];
    for r in 0..rows {
        let b = r / d.seq;
        let pos = r % d.seq;
        for h in 0..d.heads {
            let q = &qkv[r * 3 * hidden + h * hd..r * 3 * hidden + (h + 1) * hd];
            let dq_off = r * 3 * hidden + h * hd;
            let mut dp = vec![0.0f32; pos + 1];
            let mut dsum = 0.0f32;
            for j in 0..=pos {
                let krow = b * d.seq + j;
                let v = &qkv[krow * 3 * hidden + 2 * hidden + h * hd..krow * 3 * hidden + 2 * hidden + (h + 1) * hd];
                let dcv = &d_ctx[r * hidden + h * hd..r * hidden + (h + 1) * hd];
                let dpj: f64 = (0..hd).map(|c| dcv[c] as f64 * v[c] as f64).sum();
                dp[j] = dpj as f32;
                dsum += probs[(r * d.heads + h) * d.seq + j] * dpj as f32;
            }
            for j in 0..=pos {
                let p = probs[(r * d.heads + h) * d.seq + j];
                let ds = p * (dp[j] - dsum);
                let krow = b * d.seq + j;
                let k_off = krow * 3 * hidden + hidden + h * hd;
                let v_off = krow * 3 * hidden + 2 * hidden + h * hd;
                let dcv = &d_ctx[r * hidden + h * hd..r * hidden + (h + 1) * hd];
                for c in 0..hd {
                    // dq += ds * k * scale
                    d_qkv[dq_off + c] += ds * qkv[k_off + c] * scale;
                    // dk += ds * q * scale
                    d_qkv[k_off + c] += ds * q[c] * scale;
                    // dv += p * dctx
                    d_qkv[v_off + c] += p * dcv[c];
                }
            }
        }
    }
    d_qkv
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn d_silu(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

/// `sw = silu(gate) * up` from the fused `[rows, 2 * inter]` projection.
pub fn swiglu(gu: &[f32], inter: usize) -> Vec<f32> {
    let rows = gu.len() / (2 * inter);
    let mut sw = vec![0.0f32; rows * inter];
    for r in 0..rows {
        for i in 0..inter {
            let gate = gu[r * 2 * inter + i];
            let up = gu[r * 2 * inter + inter + i];
            sw[r * inter + i] = silu(gate) * up;
        }
    }
    sw
}

fn swiglu_bwd(d_sw: &[f32], gu: &[f32], inter: usize) -> Vec<f32> {
    let rows = gu.len() / (2 * inter);
    let mut d_gu = vec![0.0f32; gu.len()];
    for r in 0..rows {
        for i in 0..inter {
            let gate = gu[r * 2 * inter + i];
            let up = gu[r * 2 * inter + inter + i];
            let dsw = d_sw[r * inter + i];
            d_gu[r * 2 * inter + i] = dsw * up * d_silu(gate);
            d_gu[r * 2 * inter + inter + i] = dsw * silu(gate);
        }
    }
    d_gu
}

/// Mean softmax cross-entropy and its gradient with respect to the logits.
pub fn cross_entropy(
    logits: &[f32],
    targets: &[u32],
    rows: usize,
    vocab: usize,
) -> (f32, Vec<f32>) {
    let mut loss = 0.0f64;
    let mut d_logits = vec![0.0f32; logits.len()];
    for r in 0..rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = row.iter().map(|v| ((*v - max) as f64).exp()).collect();
        let sum: f64 = exps.iter().sum();
        let t = targets[r] as usize;
        loss += -(exps[t] / sum).ln();
        for j in 0..vocab {
            let p = (exps[j] / sum) as f32;
            d_logits[r * vocab + j] = (p - if j == t { 1.0 } else { 0.0 }) / rows as f32;
        }
    }
    ((loss / rows as f64) as f32, d_logits)
}

/// Token lookup, `[rows, hidden]`.
fn gather(table: &[f32], ids: &[u32], vocab: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; ids.len() * hidden];
    for (r, &id) in ids.iter().enumerate() {
        let id = (id as usize) % vocab;
        out[r * hidden..(r + 1) * hidden].copy_from_slice(&table[id * hidden..(id + 1) * hidden]);
    }
    out
}

/// Embedding backward: rows that share a token add their gradient into the same table row.
fn scatter(d: &[f32], ids: &[u32], vocab: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; vocab * hidden];
    for (r, &id) in ids.iter().enumerate() {
        let id = (id as usize) % vocab;
        add_into(&mut out[id * hidden..(id + 1) * hidden], &d[r * hidden..(r + 1) * hidden]);
    }
    out
}

/// `z = w*e + (1-w)*h`.
fn blend(e: &[f32], h: &[f32], w: f32) -> Vec<f32> {
    e.iter()
        .zip(h)
        .map(|(&ev, &hv)| w * ev + (1.0 - w) * hv)
        .collect()
}

/// `dz/dw = e - h`.
fn blend_derivative(e: &[f32], h: &[f32], _w: f32) -> Vec<f32> {
    e.iter().zip(h).map(|(&ev, &hv)| ev - hv).collect()
}

fn rms_of(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    (v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / v.len() as f64).sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> RefDims {
        // Small enough that a finite-difference sweep is seconds, wide enough that every kernel
        // shape has a tail case: hidden 8 = 2 heads x 4, seq 4 gives a real causal mask.
        RefDims { vocab: 16, hidden: 8, inter: 8, heads: 2, seq: 4, batch: 2 }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// `T = 1` must be the model that ran before the option existed, not merely close to it: the
    /// loop's scaffolding (the pass loop, the tape, the `1.0` gate multiplies) may not move a bit
    /// of the loss or of any gradient.
    #[test]
    fn t1_is_bit_identical_to_the_dense_chain() {
        let dims = tiny();
        let batch = RefBatch::seeded(&dims, 0x10_0f);
        let model = RefLoopModel::seeded(dims, LoopSpec::off(), 7);

        let (loss_loop, grads_loop) = model.forward_backward(&batch);
        let (loss_dense, grads_dense) = model.dense_reference(&batch);
        assert_eq!(loss_loop.to_bits(), loss_dense.to_bits(), "T=1 loss moved");

        for name in ["embed", "lm_head", "final_norm", "attn_norm", "w_qkv", "w_o", "mlp_norm", "w_gate_up", "w_down"] {
            assert_eq!(
                bits(grads_loop.get(name)),
                bits(grads_dense.get(name)),
                "T=1 gradient of {name} moved"
            );
        }
        assert_eq!(grads_loop.per_pass_block_norm.len(), 1, "T=1 has one pass to contribute");
        assert!(grads_loop.inject == 0.0 && grads_loop.attn.is_empty() && grads_loop.ff.is_empty());

        // And the boundary norm is simply not in the graph at T=1.
        let diag = model.diagnostics(&batch);
        assert_eq!(diag.len(), 1);
        assert!(!diag[0].injected && !diag[0].boundary_normed);
        assert_eq!((diag[0].alpha_attn, diag[0].alpha_ff), (1.0, 1.0));
    }

    /// The gates are `sigmoid(theta)` and start at 0.5; the injection scalar starts at `w = 0.99`.
    #[test]
    fn the_loop_scalars_start_where_the_recipe_says() {
        let spec = LoopSpec::recipe(4);
        let gates = LoopGates::new(&spec);
        assert_eq!(gates.attn.len(), 3, "T=4 gates passes 2..4");
        assert_eq!(gates.ff.len(), 3);
        for &theta in gates.attn.iter().chain(&gates.ff) {
            assert_eq!(sigmoid(theta), 0.5, "a gate must start at exactly half");
        }
        // Pass 1 is ungated by construction, not by a weight of its own.
        assert_eq!(gates.attn_weight(1), 1.0);
        assert_eq!(gates.ff_weight(1), 1.0);
        assert_eq!(gates.attn_weight(2), 0.5);

        let w = gates.weight();
        assert!((w - 0.99).abs() < 1e-6, "the injection weight starts at {w}, not 0.99");
        assert_eq!(sigmoid(INJECT_LOGIT_AT_0_99), w);

        // The stored value is a logit, so a step of the scalar is a step in logit space.
        let moved = LoopGates { inject: 0.0, attn: vec![-1.0], ff: vec![1.0] };
        assert!((moved.weight() - 0.5).abs() < 1e-7);
        assert!(moved.attn_weight(2) < 0.5 && moved.ff_weight(2) > 0.5);
    }

    /// The gradient of the dense chain itself, against a finite difference. This is the ground
    /// truth the looped path inherits: if `dense_reference` is wrong, "T=1 is bit-identical to the
    /// dense chain" would only prove two copies of the same mistake agree.
    #[test]
    fn the_dense_chain_gradients_match_finite_differences() {
        let dims = tiny();
        let batch = RefBatch::seeded(&dims, 0xfeed);
        let model = RefLoopModel::seeded(dims, LoopSpec::off(), 4242);
        let (loss, g) = model.dense_reference(&batch);
        assert!(loss.is_finite());

        let h = 1e-2f32;
        fn stencil(h: f32, at: &dyn Fn(f32) -> f32) -> f32 {
            (-at(2.0 * h) + 8.0 * at(h) - 8.0 * at(-h) + at(-2.0 * h)) / (12.0 * h)
        }
        let mut failures = Vec::new();
        let mut rng = SplitMix64::new(0x99);
        for name in ["embed", "lm_head", "final_norm", "attn_norm", "w_qkv", "w_o", "mlp_norm", "w_gate_up", "w_down"] {
            let grads = g.get(name);
            let mut idx: Vec<usize> = (0..grads.len()).collect();
            idx.sort_by(|&a, &b| grads[b].abs().partial_cmp(&grads[a].abs()).unwrap());
            for i in idx.iter().copied().take(3).chain(std::iter::once((rng.next_f32() * grads.len() as f32) as usize)) {
                let numeric = stencil(h, &|delta| {
                    let mut m = model.clone();
                    m.weights.get_mut(name)[i] += delta;
                    m.loss(&batch)
                });
                let analytic = grads[i];
                if (numeric - analytic).abs() > 5e-4 + 0.05 * numeric.abs().max(analytic.abs()) {
                    failures.push(format!("{name}[{i}]: analytic {analytic:.6e} vs numeric {numeric:.6e}"));
                }
            }
        }
        assert!(failures.is_empty(), "dense gradient mismatches:\n{}", failures.join("\n"));
    }

    /// The gradient of the loop scalars, all of it, against a five-point finite difference at
    /// `T = 3`: the shared block weights, both tables, the two norm gains, the injection logit and
    /// both gates of both gated passes. This is the test that says the backward really runs through
    /// every pass — a truncated one keeps the last pass's terms and fails here.
    #[test]
    fn gradients_match_finite_differences_through_every_pass() {
        let dims = tiny();
        let batch = RefBatch::seeded(&dims, 0xfeed);
        let spec = LoopSpec::recipe(3);
        let model = RefLoopModel::seeded(dims, spec, 4242);

        let (loss, grads) = model.forward_backward(&batch);
        assert!(loss.is_finite(), "loss is {loss}");

        let h = 1e-2f32;
        let mut failures: Vec<String> = Vec::new();
        fn stencil(h: f32, at: &dyn Fn(f32) -> f32) -> f32 {
            let p2 = at(2.0 * h);
            let p1 = at(h);
            let m1 = at(-h);
            let m2 = at(-2.0 * h);
            (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / (12.0 * h)
        }
        // Every tensor gets its three largest-gradient entries plus one interior draw, so a sign
        // error anywhere in a matrix cannot hide behind the entries that carry no gradient.
        let mut rng = SplitMix64::new(0xabc);
        for name in ["embed", "lm_head", "final_norm", "attn_norm", "w_qkv", "w_o", "mlp_norm", "w_gate_up", "w_down"] {
            let g = grads.get(name);
            let mut idx: Vec<usize> = (0..g.len()).collect();
            idx.sort_by(|&a, &b| g[b].abs().partial_cmp(&g[a].abs()).unwrap());
            let picks: Vec<usize> = idx[..3]
                .iter()
                .copied()
                .chain(std::iter::once((rng.next_f32() * g.len() as f32) as usize % g.len()))
                .collect();
            for i in picks {
                let numeric = stencil(h, &|delta| {
                    let mut m = model.clone();
                    m.weights.get_mut(name)[i] += delta;
                    m.loss(&batch)
                });
                let analytic = g[i];
                if (numeric - analytic).abs() > 5e-4 + 0.05 * numeric.abs().max(analytic.abs()) {
                    failures.push(format!("{name}[{i}]: analytic {analytic:.6e} vs numeric {numeric:.6e}"));
                }
            }
        }

        // The injection logit.
        let analytic = grads.inject;
        let numeric = stencil(h, &|delta| {
            let mut m = model.clone();
            m.gates.inject += delta;
            m.loss(&batch)
        });
        if (numeric - analytic).abs() > 5e-4 + 0.05 * numeric.abs().max(analytic.abs()) {
            failures.push(format!("inject: analytic {analytic:.6e} vs numeric {numeric:.6e}"));
        }

        // Both gates of both gated passes.
        for (field, values, grads_vec) in [
            ("attn", &model.gates.attn, &grads.attn),
            ("ff", &model.gates.ff, &grads.ff),
        ] {
            for i in 0..values.len() {
                let analytic = grads_vec[i];
                let numeric = stencil(h, &|delta| {
                    let mut m = model.clone();
                    if field == "attn" {
                        m.gates.attn[i] += delta;
                    } else {
                        m.gates.ff[i] += delta;
                    }
                    m.loss(&batch)
                });
                if (numeric - analytic).abs() > 5e-4 + 0.05 * numeric.abs().max(analytic.abs()) {
                    failures.push(format!("{field}[{i}]: analytic {analytic:.6e} vs numeric {numeric:.6e}"));
                }
            }
        }

        assert!(failures.is_empty(), "gradient mismatches:\n{}", failures.join("\n"));
    }

    /// Every pass has to reach the shared block. A backward that only propagates the last pass's
    /// terms (or stops at the first) leaves some entry of `per_pass_block_norm` at zero, and the
    /// finite-difference test on the summed gradient can still pass for the weights, because the
    /// sum is all it checks.
    #[test]
    fn every_pass_contributes_to_the_shared_block() {
        let dims = tiny();
        let batch = RefBatch::seeded(&dims, 0x5eed);
        let model = RefLoopModel::seeded(dims, LoopSpec::recipe(4), 99);
        let (_, g) = model.forward_backward(&batch);
        assert_eq!(g.per_pass_block_norm.len(), 4);
        for (i, norm) in g.per_pass_block_norm.iter().enumerate() {
            assert!(*norm > 1e-6, "pass {} contributed nothing to the block ({norm:e})", i + 1);
        }

        // And the depth is real: three extra applications move the shared block's gradient.
        let one = RefLoopModel::seeded(dims, LoopSpec::off(), 99);
        let (_, g1) = one.forward_backward(&batch);
        let diff: f32 = g1
            .block
            .w_o
            .iter()
            .zip(&g.block.w_o)
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-3, "T=4 and T=1 have the same block gradient");
    }

    /// The parameter accounting the report quotes: a ~5k model buys depth in applications, not in
    /// weights. Vocab 256, hidden 8, one block, tied-free head — 4568 dense weights, 7 loop scalars
    /// at T=4, and four block applications per token.
    #[test]
    fn the_five_thousand_parameter_model_buys_depth_without_weights() {
        let dims = RefDims { vocab: 256, hidden: 8, inter: 8, heads: 2, seq: 32, batch: 2 };
        let dense = RefLoopModel::seeded(dims, LoopSpec::off(), 1);
        let looped = RefLoopModel::seeded(dims, LoopSpec::recipe(4), 1);

        assert_eq!(dense.physical_parameters(), 4568);
        assert_eq!(dense.logical_depth(), 1);
        // 1 injection logit + 2 gates x 3 gated passes.
        assert_eq!(looped.physical_parameters(), 4568 + 7);
        assert_eq!(looped.logical_depth(), 4);
        assert!(looped.physical_parameters() < 5_000, "still a 5k model");

        // Four distinct blocks would cost four times the block: 4 x 464 extra weights.
        let per_block = 8 + 8 * 24 + 64 + 8 + 8 * 16 + 8 * 8;
        assert_eq!(per_block, 464);
        assert_eq!(dense.physical_parameters() + 3 * per_block, 5960);
    }

    /// The recipe's own switches, ablations included, are expressible and each one is a distinct
    /// graph: turning the injection, the gates or the boundary norm off changes the loss.
    #[test]
    fn the_ablation_flags_change_the_graph() {
        let dims = tiny();
        let batch = RefBatch::seeded(&dims, 3);
        let full = RefLoopModel::seeded(dims, LoopSpec::recipe(3), 11).loss(&batch);
        for spec in [
            LoopSpec { input_inject: false, ..LoopSpec::recipe(3) },
            LoopSpec { gates: false, ..LoopSpec::recipe(3) },
            LoopSpec { boundary_norm: false, ..LoopSpec::recipe(3) },
        ] {
            let loss = RefLoopModel::seeded(dims, spec, 11).loss(&batch);
            assert!((loss - full).abs() > 1e-6, "ablation {spec:?} changed nothing");
        }
        // Five passes are expressible; nine are refused with the measured range in the message.
        assert!(LoopSpec::recipe(5).validate().is_ok());
        let err = LoopSpec { count: 9, ..LoopSpec::recipe(9) }.validate().unwrap_err();
        assert!(format!("{err}").contains("measured range"));
        assert!(LoopSpec { count: 1, ..LoopSpec::recipe(1) }.validate().is_err());
    }

    /// The gates are logged, and logging them is what catches collapse: `per_pass` is the row, it
    /// names every pass, and the weights it prints are the ones the forward used.
    #[test]
    fn the_gate_row_is_the_row_the_trainer_logs() {
        let spec = LoopSpec::recipe(4);
        let mut gates = LoopGates::new(&spec);
        let row = gates.per_pass();
        assert_eq!(row.len(), 4);
        assert!((row[0].0 - 0.99).abs() < 1e-6);
        assert_eq!((row[0].1, row[0].2), (1.0, 1.0), "pass 1 is ungated");
        for (_, attn, ff) in &row[1..] {
            assert_eq!((*attn, *ff), (0.5, 0.5));
        }
        // Collapse to a single pass is exactly `alpha -> 0`; the row has to show it.
        gates.attn[0] = -6.0;
        assert!(gates.per_pass()[1].1 < 0.01);
    }
}

