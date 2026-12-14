//! On-disk checkpoint format, version 2.
//!
//! A checkpoint is three files that share a step:
//!
//! | file                              | content                                        |
//! |-----------------------------------|------------------------------------------------|
//! | `polaris_model_step_<N>.bin`      | weights, the version 1 byte layout, unchanged  |
//! | `polaris_model_step_<N>.opt.bin`  | optimizer state, raw f32 little-endian         |
//! | `polaris_model_step_<N>.json`     | step, tokens seen, model shape                 |
//!
//! `polaris_model_step_<N>_interrupted.bin` is the same triple, written by the loop when it
//! stops on Ctrl-C after optimizer step N.
//!
//! Every file is written to `<path>.tmp` and renamed into place, and the manifest is renamed
//! last. A directory can therefore hold a weights file without optimizer state (the run died
//! between the two renames) but never a manifest that promises a file which is not there.
//!
//! Optimizer state (`PLRSOPT1`, no serde, no compression):
//!
//! ```text
//! offset 0    8 bytes  magic "PLRSOPT1"
//! offset 8    4 bytes  u32 LE tensor count, equal to the number of tensors in the weights file
//! offset 12   4 bytes  u32 LE reserved, zero
//! offset 16   section A: per tensor in the weights save order, m then v, n f32 LE each
//! offset X    section B: per Muon matrix, in the same walk, its momentum, n f32 LE each
//! ```
//!
//! Section A follows the weights order so a reader slices both files with the same element
//! counts, and the Muon matrices appear where their weights do rather than in `self.muon`
//! order. The header carries no section sizes: they follow from the model shape, which is in
//! the manifest, and the total length is checked against them.
//!
//! Section B is written whether or not the run used Muon: the optimizer is a runtime flag, so a
//! checkpoint of an AdamW run still has to load into a resume that turns `--muon-lr` on, and a
//! file whose length depended on that flag could not be told apart from a truncated one.

use crate::nn::ModelConfig;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

pub const FORMAT_VERSION: u32 = 2;

pub const MOMENTS_MAGIC: &[u8; 8] = b"PLRSOPT1";
pub const MOMENTS_HEADER_BYTES: usize = 16;

/// `polaris_model_step_<step>.bin` inside a checkpoint directory.
pub fn weights_path(dir: &Path, step: usize) -> PathBuf {
    dir.join(format!("polaris_model_step_{}.bin", step))
}

/// The checkpoint an interrupted run leaves behind at `step`.
pub fn interrupted_weights_path(dir: &Path, step: usize) -> PathBuf {
    dir.join(format!("polaris_model_step_{}_interrupted.bin", step))
}

/// `...step_<N>.bin` -> `...step_<N>.opt.bin`.
pub fn moments_path(weights: &Path) -> PathBuf {
    weights.with_extension("opt.bin")
}

/// `...step_<N>.bin` -> `...step_<N>.json`.
pub fn manifest_path(weights: &Path) -> PathBuf {
    weights.with_extension("json")
}

/// Step number in a checkpoint file name: `polaris_model_step_<N>.bin`, the `_interrupted`
/// variant, and the moments file all resolve to `<N>`. Anything else is `None`, which the save
/// path treats as an error: a checkpoint whose name has no step would have a manifest that
/// disagrees with its file name.
pub fn step_from_path(path: &Path) -> Option<usize> {
    let stem = path.file_stem()?.to_str()?;
    let rest = stem.strip_prefix("polaris_model_step_")?;
    let digits = rest.split(|c: char| !c.is_ascii_digit()).next()?;
    digits.parse().ok()
}

/// Newest checkpoint in `dir` by the step in its name. A completed save beats the
/// `_interrupted` file of the same step, since both exist only when Ctrl-C landed exactly on a
/// step that also had a scheduled save.
/// Every weights file in `dir`, as (step, interrupted, path). Ordering is decided by the
/// callers: a plain save and its `_interrupted` twin share a step, and the plain one wins.
fn weights_candidates(dir: &Path) -> Result<Vec<(usize, bool, PathBuf)>> {
    let entries = std::fs::read_dir(dir)
        .with_context(|| format!("reading checkpoint directory {}", dir.display()))?;
    let mut out = Vec::new();
    for entry in entries {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        // Only weights files: the moments file ends in .bin as well and is not a checkpoint on
        // its own, the .json beside it is not a checkpoint at all, and a .tmp is a save that
        // never made it to its rename.
        if path.extension().and_then(|e| e.to_str()) != Some("bin")
            || !name.starts_with("polaris_model_step_")
            || name.ends_with(".opt.bin")
            || name.ends_with(".tmp")
        {
            continue;
        }
        let Some(step) = step_from_path(&path) else {
            continue;
        };
        out.push((step, name.contains("_interrupted"), path));
    }
    Ok(out)
}

/// Newest weights file in `dir`, preferring a plain save over the `_interrupted` file of the
/// same step (an interrupted save is complete, but the deliberate one is the better choice).
pub fn newest_checkpoint(dir: &Path) -> Result<PathBuf> {
    weights_candidates(dir)?
        .into_iter()
        .max_by_key(|&(step, interrupted, _)| (step, !interrupted))
        .map(|(_, _, path)| path)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no polaris_model_step_<N>.bin in {}: point --resume at a checkpoint file or at                  the directory a previous run saved into",
                dir.display()
            )
        })
}

/// Newest weights file strictly older than `before`. A divergence rollback has to go back to a
/// checkpoint that predates the step that failed; `newest_checkpoint` would hand back the
/// diverged weights themselves.
pub fn newest_checkpoint_before(dir: &Path, before: usize) -> Result<Option<PathBuf>> {
    Ok(weights_candidates(dir)?
        .into_iter()
        .filter(|&(step, _, _)| step < before)
        .max_by_key(|&(step, interrupted, _)| (step, !interrupted))
        .map(|(_, _, path)| path))
}

/// A file written to `<path>.tmp` and renamed over `path` on commit. A crash, a full disk or a
/// second Ctrl-C leaves either the previous file or the complete new one; the half-written
/// temp file is removed on drop.
pub struct AtomicFile {
    path: PathBuf,
    tmp: PathBuf,
    writer: BufWriter<File>,
    committed: bool,
}

impl AtomicFile {
    pub fn create(path: &Path) -> Result<Self> {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)
            .with_context(|| format!("creating {}", tmp.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            tmp,
            writer: BufWriter::new(file),
            committed: false,
        })
    }

    pub fn writer(&mut self) -> &mut BufWriter<File> {
        &mut self.writer
    }

    /// Flushes, fsyncs and renames. The fsync comes first: on Windows a rename only orders the
    /// directory entry, so without it a crash can leave a file of the right length full of
    /// zeros, which every length check accepts.
    pub fn commit(mut self) -> Result<()> {
        self.writer.flush()?;
        self.writer
            .get_ref()
            .sync_all()
            .with_context(|| format!("fsync {}", self.tmp.display()))?;
        std::fs::rename(&self.tmp, &self.path)
            .with_context(|| format!("moving {} into place", self.path.display()))?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for AtomicFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// Whole-buffer atomic write, for the manifest and for any small file.
pub fn save_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = AtomicFile::create(path)?;
    file.writer().write_all(bytes)?;
    file.commit()
}

/// The model shape a checkpoint was written from. Key names are the ones version 1 sidecars
/// already used, so an existing reader or a human still finds them where they were.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelShape {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    pub eps: f32,
    pub qk_norm: bool,
    pub train_depth_mix: bool,
    /// Whether the output projection is the input table transposed. Absent in sidecars written
    /// before the flag existed, which is why it defaults to false: those checkpoints carry an
    /// independently trained head.
    #[serde(default)]
    pub tie_embeddings: bool,
    /// Multi-scale attention. `#[serde(default)]` for the same reason as `tie_embeddings`: a
    /// sidecar written before the flag existed decodes with the standard attention, which is the
    /// graph those weights were trained on, so an old checkpoint still loads and generates the
    /// text it always did.
    #[serde(default)]
    pub attention_mscale: bool,
    /// Looped depth: `T` applications of every block. `#[serde(default)]` = 1, so every sidecar
    /// written before the loop existed reads as the dense model it is and keeps generating what
    /// it always did. A non-default value here is load-bearing: the decoder applies the block `T`
    /// times, and `Trainer::resume_state` refuses a resume whose sidecar disagrees with the run's
    /// own config rather than warning about it, because a resumed looped run that quietly became
    /// dense is not a degraded run, it is a different model.
    #[serde(default = "one_loop_pass")]
    pub loop_count: usize,
    #[serde(default)]
    pub loop_gates: bool,
    #[serde(default)]
    pub loop_input_inject: bool,
    #[serde(default)]
    pub loop_boundary_norm: bool,
    /// The modded-nanogpt recipe upgrades. `#[serde(default)]` = off, so a sidecar written
    /// before they existed decodes as the graph those weights were trained on. All three are
    /// load-bearing the way the loop's flags are: the x0 pair and the value residual change the
    /// number of scalars in the weights walk, and the softcap changes the function the head's
    /// output goes through.
    #[serde(default)]
    pub x0_shortcut: bool,
    #[serde(default)]
    pub value_residual: bool,
    #[serde(default)]
    pub logit_softcap: bool,
    /// Informational, like `parameters`: the scalars themselves are in the weights file (the
    /// last slot), and this is what a human or `inspect` reads to see where the gates ended up.
    /// Written as the *weights*, `sigmoid(logit)`, not as the logits the optimizer holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_inject_weight: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_gate_weights: Option<Vec<Vec<f32>>>,
}

fn one_loop_pass() -> usize {
    1
}

impl ModelShape {
    pub fn of(config: &ModelConfig) -> Self {
        Self {
            vocab_size: config.vocab_size,
            hidden_dim: config.hidden_dim,
            intermediate_dim: config.intermediate_dim,
            num_layers: config.num_layers,
            num_heads: config.num_heads,
            head_dim: config.head_dim,
            seq_len: config.seq_len,
            eps: config.eps,
            qk_norm: config.qk_norm,
            train_depth_mix: config.train_depth_mix,
            tie_embeddings: config.tie_embeddings,
            attention_mscale: config.attention_mscale,
            loop_count: config.loop_count,
            loop_gates: config.loop_gates,
            loop_input_inject: config.loop_input_inject,
            loop_boundary_norm: config.loop_boundary_norm,
            x0_shortcut: config.x0_shortcut,
            value_residual: config.value_residual,
            logit_softcap: config.logit_softcap,
            loop_inject_weight: None,
            loop_gate_weights: None,
        }
    }

    /// The recipe this sidecar describes, as the type the model validates.
    pub fn loop_spec(&self) -> crate::nn::LoopSpec {
        crate::nn::LoopSpec {
            count: self.loop_count,
            gates: self.loop_gates,
            input_inject: self.loop_input_inject,
            boundary_norm: self.loop_boundary_norm,
        }
    }

    /// The recipe upgrades this sidecar describes, as the flags the model validates.
    pub fn recipe_flags(&self) -> (bool, bool, bool) {
        (self.x0_shortcut, self.value_residual, self.logit_softcap)
    }

    /// Fields where `config` disagrees with the checkpoint. The weights load positionally, so a
    /// mismatch is not an error there, and training a checkpoint from another architecture
    /// would just produce garbage quietly: the caller reports these before the load.
    pub fn differs_from(&self, config: &ModelConfig) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.vocab_size != config.vocab_size {
            out.push("vocab_size");
        }
        if self.hidden_dim != config.hidden_dim {
            out.push("hidden_dim");
        }
        if self.intermediate_dim != config.intermediate_dim {
            out.push("intermediate_dim");
        }
        if self.num_layers != config.num_layers {
            out.push("num_layers");
        }
        if self.num_heads != config.num_heads {
            out.push("num_heads");
        }
        if self.seq_len != config.seq_len {
            out.push("seq_len");
        }
        if self.qk_norm != config.qk_norm {
            out.push("qk_norm");
        }
        if self.train_depth_mix != config.train_depth_mix {
            out.push("train_depth_mix");
        }
        if self.tie_embeddings != config.tie_embeddings {
            out.push("tie_embeddings");
        }
        if self.attention_mscale != config.attention_mscale {
            out.push("attention_mscale");
        }
        if self.loop_count != config.loop_count {
            out.push("loop_count");
        }
        if self.loop_gates != config.loop_gates {
            out.push("loop_gates");
        }
        if self.loop_input_inject != config.loop_input_inject {
            out.push("loop_input_inject");
        }
        if self.loop_boundary_norm != config.loop_boundary_norm {
            out.push("loop_boundary_norm");
        }
        if self.x0_shortcut != config.x0_shortcut {
            out.push("x0_shortcut");
        }
        if self.value_residual != config.value_residual {
            out.push("value_residual");
        }
        if self.logit_softcap != config.logit_softcap {
            out.push("logit_softcap");
        }
        out
    }

    /// Fields whose disagreement makes a resume *wrong* rather than merely surprising. The loop
    /// is here because the number of block applications changes the function: resuming a
    /// `T = 4` checkpoint as dense trains and generates a different model from the same weights.
    /// The recipe upgrades are here for the same reason, and the two scalar ones also change the
    /// weights walk itself.
    pub fn is_fatal_drift(field: &str) -> bool {
        matches!(
            field,
            "loop_count"
                | "loop_gates"
                | "loop_input_inject"
                | "loop_boundary_norm"
                | "x0_shortcut"
                | "value_residual"
                | "logit_softcap"
        )
    }
}

/// One slot of the weights stream, named the way the save walk names it, with the number of
/// f32 values it occupies.
#[derive(Debug, Clone)]
pub struct TensorSlot {
    pub name: String,
    pub elements: usize,
}

/// The four numbers that decide how the weights and the optimizer-state streams are sliced.
///
/// `weights()` is the frozen order — `embed`, per layer `attn_norm, w_qkv, w_o, mlp_norm,
/// w_gate_up, w_down`, then `final_norm`, `lm_head`, the depth-mixing `alpha` padded to whole
/// `vec4` — and everything else here is derived from it, so a reader never spells the walk out
/// a second time and cannot drift from the writer.
#[derive(Debug, Clone)]
pub struct WeightLayout {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    /// The loop, because it adds a slot to the walk: `loop_count`, the two gate flags and the
    /// injection flag decide whether that slot exists and how long it is.
    pub loop_count: usize,
    pub loop_gates: bool,
    pub loop_input_inject: bool,
    pub loop_boundary_norm: bool,
    /// The recipe upgrades, because the two scalar ones append a slot of their own after the
    /// loop's and the softcap changes only the sidecar's shape record.
    pub x0_shortcut: bool,
    pub value_residual: bool,
    pub logit_softcap: bool,
}

impl WeightLayout {
    pub fn of(shape: &ModelShape) -> Self {
        Self {
            vocab_size: shape.vocab_size,
            hidden_dim: shape.hidden_dim,
            intermediate_dim: shape.intermediate_dim,
            num_layers: shape.num_layers,
            loop_count: shape.loop_count,
            loop_gates: shape.loop_gates,
            loop_input_inject: shape.loop_input_inject,
            loop_boundary_norm: shape.loop_boundary_norm,
            x0_shortcut: shape.x0_shortcut,
            value_residual: shape.value_residual,
            logit_softcap: shape.logit_softcap,
        }
    }

    /// The depth-mixing table is `num_layers * num_layers` scalars in a flat buffer the
    /// kernels index as `vec4`, so the writer rounds it up.
    pub fn alpha_elements(&self) -> usize {
        (self.num_layers * self.num_layers).div_ceil(4) * 4
    }

    /// The loop's scalar table: the injection logit plus two gate logits per gated pass per
    /// block, in the layout `ModelConfig::loop_*_index` bakes, padded to whole `vec4`s the way
    /// every parameter buffer is. Zero for a dense model, whose weights file ends at `alpha`.
    pub fn loop_elements(&self) -> usize {
        self.loop_scalars().div_ceil(4) * 4
    }

    /// The loop's real scalar count before the padding: the injection logit plus two gate logits
    /// per gated pass per block. What `ModelConfig::total_parameters` charges.
    pub fn loop_scalars(&self) -> usize {
        let spec = self.loop_spec();
        if !spec.enabled() {
            return 0;
        }
        usize::from(spec.input_inject) + self.num_layers * 2 * spec.gated_passes()
    }

    /// The recipe upgrades' scalar table: `(l0, l1)` per block when the x0 shortcut is on, then
    /// one value-residual weight per application after the first, padded to whole `vec4`s the
    /// way every parameter buffer is. Zero for a model with neither flag on, whose weights file
    /// ends at `alpha` or at `loop`.
    pub fn recipe_scalars(&self) -> usize {
        let x0 = if self.x0_shortcut { 2 * self.num_layers } else { 0 };
        let passes = self.loop_count.max(1);
        let vr = if self.value_residual {
            self.num_layers * passes - 1
        } else {
            0
        };
        x0 + vr
    }

    pub fn recipe_elements(&self) -> usize {
        self.recipe_scalars().div_ceil(4) * 4
    }

    fn loop_spec(&self) -> crate::nn::LoopSpec {
        crate::nn::LoopSpec {
            count: self.loop_count,
            gates: self.loop_gates,
            input_inject: self.loop_input_inject,
            boundary_norm: self.loop_boundary_norm,
        }
    }

    /// f32 values in the whole weights file: the sum of `weights()`.
    pub fn total_elements(&self) -> usize {
        self.weights().iter().map(|slot| slot.elements).sum()
    }

    /// The model's parameter count: everything except the depth-mixing scalars, which the
    /// kernels divide by rather than multiply, and which the manifest reports separately.
    pub fn parameters(&self) -> usize {
        // The alpha table is reported apart from the weights; the loop's and the recipe's slots
        // are parameters and only their `vec4` padding is not.
        self.total_elements()
            .saturating_sub(self.alpha_elements())
            .saturating_sub(self.loop_elements() - self.loop_scalars())
            .saturating_sub(self.recipe_elements() - self.recipe_scalars())
    }

    /// Every tensor in the weights file, in save order.
    pub fn weights(&self) -> Vec<TensorSlot> {
        let (d, i, v) = (self.hidden_dim, self.intermediate_dim, self.vocab_size);
        let slot = |name: String, elements: usize| TensorSlot { name, elements };
        let mut out = Vec::with_capacity(7 * self.num_layers + 3);
        out.push(slot("embed".into(), v * d));
        for l in 0..self.num_layers {
            out.push(slot(format!("l{l}.attn_norm"), d));
            out.push(slot(format!("l{l}.w_qkv"), d * 3 * d));
            out.push(slot(format!("l{l}.w_o"), d * d));
            out.push(slot(format!("l{l}.mlp_norm"), d));
            out.push(slot(format!("l{l}.w_gate_up"), d * 2 * i));
            out.push(slot(format!("l{l}.w_down"), i * d));
        }
        out.push(slot("final_norm".into(), d));
        out.push(slot("lm_head".into(), d * v));
        out.push(slot("alpha".into(), self.alpha_elements()));
        if self.loop_elements() > 0 {
            out.push(slot("loop".into(), self.loop_elements()));
        }
        if self.recipe_elements() > 0 {
            out.push(slot("recipe".into(), self.recipe_elements()));
        }
        out
    }

    /// The four hidden matrices per layer whose momentum section B carries, in the order
    /// their weights appear in `weights()`.
    pub fn muon(&self) -> Vec<TensorSlot> {
        let (d, i) = (self.hidden_dim, self.intermediate_dim);
        let slot = |name: String, elements: usize| TensorSlot { name, elements };
        let mut out = Vec::with_capacity(4 * self.num_layers);
        for l in 0..self.num_layers {
            out.push(slot(format!("l{l}.w_qkv"), d * 3 * d));
            out.push(slot(format!("l{l}.w_o"), d * d));
            out.push(slot(format!("l{l}.w_gate_up"), d * 2 * i));
            out.push(slot(format!("l{l}.w_down"), i * d));
        }
        out
    }

    /// Bytes of a complete optimizer-state file: header, then `m` and `v` per weight tensor,
    /// then one momentum per Muon matrix. Section B is sized whether or not the run used
    /// Muon, so this is the only length a valid file can have.
    pub fn moments_len(&self) -> usize {
        let weights: usize = self.weights().iter().map(|slot| slot.elements).sum();
        let muon: usize = self.muon().iter().map(|slot| slot.elements).sum();
        MOMENTS_HEADER_BYTES + 4 * (2 * weights + muon)
    }

    /// `(rows, cols)` of a slot for a reader's table; a vector is one column wide. Matched on
    /// the name suffix so the layer prefix does not have to be stripped by the caller.
    pub fn dims(&self, name: &str) -> Option<(usize, usize)> {
        let (d, i, v) = (self.hidden_dim, self.intermediate_dim, self.vocab_size);
        let suffix = name.rsplit('.').next().unwrap_or(name);
        match suffix {
            "embed" => Some((v, d)),
            "attn_norm" | "mlp_norm" | "final_norm" => Some((d, 1)),
            "w_qkv" => Some((d, 3 * d)),
            "w_o" => Some((d, d)),
            "w_gate_up" => Some((d, 2 * i)),
            "w_down" => Some((i, d)),
            "lm_head" => Some((d, v)),
            "alpha" => Some((self.alpha_elements(), 1)),
            "loop" => Some((self.loop_elements(), 1)),
            "recipe" => Some((self.recipe_elements(), 1)),
            _ => None,
        }
    }
}

/// `vocab_size` from a weights-file length and the other three dimensions.
///
/// The file has no header, so a checkpoint without a manifest leaves the vocabulary as the one
/// unknown in a linear equation: everything else in `weights()` is fixed by `hidden`,
/// `intermediate` and `layers`. `None` means the length does not divide evenly, which is a
/// different architecture or a file cut short, and the caller should say so instead of
/// printing a rounded guess.
pub fn infer_vocab(
    elements: usize,
    hidden_dim: usize,
    intermediate_dim: usize,
    num_layers: usize,
) -> Option<usize> {
    if hidden_dim == 0 {
        return None;
    }
    // Solve against the walk itself: with `vocab_size = 0` the two vocab terms vanish and the
    // remainder is the fixed part, so this cannot disagree with what `weights()` lists.
    // The dense walk: a file with loop scalars and no sidecar cannot be told from one written by
    // a different architecture, and guessing would hand the trainer the wrong vocabulary.
    let fixed = WeightLayout {
        vocab_size: 0,
        hidden_dim,
        intermediate_dim,
        num_layers,
        loop_count: 1,
        loop_gates: false,
        loop_input_inject: false,
        loop_boundary_norm: false,
        x0_shortcut: false,
        value_residual: false,
        logit_softcap: false,
    }
    .total_elements();
    let rest = elements.checked_sub(fixed)?;
    let per_token = 2 * hidden_dim;
    (rest % per_token == 0)
        .then(|| rest / per_token)
        .filter(|vocab| *vocab > 0)
}

/// Everything about a checkpoint that is not weights and not optimizer state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    /// 2 for this layout; 0 when the file is a version 1 sidecar, which had no such key.
    #[serde(default)]
    pub format_version: u32,
    #[serde(default)]
    pub step: usize,
    #[serde(default)]
    pub tokens_seen: u64,
    /// Kept under its version 1 key: this is the training loss the loop last logged, not the
    /// value in the device scalar, which an eval or a probe overwrites.
    #[serde(default, rename = "last_logged_loss")]
    pub last_loss: Option<f32>,
    #[serde(default)]
    pub has_optimizer_state: bool,
    /// Informational, written at save time for `inspect` and for a look back at old runs.
    #[serde(default)]
    pub parameters: usize,
    #[serde(default)]
    pub vram_mb: f64,
    pub model_config: ModelShape,
}

impl CheckpointManifest {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading checkpoint metadata {}", path.display()))?;
        let manifest = serde_json::from_str(&text)
            .with_context(|| format!("parsing checkpoint metadata {}", path.display()))?;
        Ok(manifest)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let json = serde_json::to_vec_pretty(self)?;
        save_atomic(path, &json)
    }
}

/// Writer for the optimizer-state file. Section A and section B are appended in the order the
/// caller walks the weights, so the counts are all the validation there is on the way out.
pub struct MomentsWriter {
    file: AtomicFile,
    tensors: u32,
    written: u32,
}

impl MomentsWriter {
    pub fn create(path: &Path, tensors: usize) -> Result<Self> {
        anyhow::ensure!(
            tensors <= u32::MAX as usize,
            "refusing to write {tensors} tensors into the u32 count of an optimizer-state header"
        );
        let mut file = AtomicFile::create(path)?;
        let mut header = [0u8; MOMENTS_HEADER_BYTES];
        header[..8].copy_from_slice(MOMENTS_MAGIC);
        header[8..12].copy_from_slice(&(tensors as u32).to_le_bytes());
        // Bytes 12..16 stay zero: a future flag word reads as "nothing set" for this version.
        file.writer().write_all(&header)?;
        Ok(Self {
            file,
            tensors: tensors as u32,
            written: 0,
        })
    }

    /// One tensor's AdamW moments, first then second.
    pub fn write_moments(&mut self, m: &[f32], v: &[f32]) -> Result<()> {
        anyhow::ensure!(
            m.len() == v.len(),
            "first and second moments have different lengths ({} and {}): they come from the same \
             parameter and cannot disagree",
            m.len(),
            v.len()
        );
        self.file.writer().write_all(bytemuck::cast_slice(m))?;
        self.file.writer().write_all(bytemuck::cast_slice(v))?;
        self.written += 1;
        Ok(())
    }

    /// One Muon matrix's momentum.
    pub fn write_momentum(&mut self, momentum: &[f32]) -> Result<()> {
        self.file.writer().write_all(bytemuck::cast_slice(momentum))?;
        Ok(())
    }

    /// Refuses to commit a file that is missing tensors: it would be a checkpoint that reads
    /// back as a shorter optimizer state and fails on the length check at resume time.
    pub fn commit(self) -> Result<()> {
        anyhow::ensure!(
            self.written == self.tensors,
            "optimizer state got {} of {} tensors: not committing a partial file",
            self.written,
            self.tensors
        );
        self.file.commit()
    }
}

/// Optimizer state as read back, in the weights save order.
pub struct MomentsData {
    /// `(m, v)` per tensor, in the order of `PolarisTransformer::weights_in_save_order`
    pub moments: Vec<(Vec<f32>, Vec<f32>)>,
    /// Momentum per Muon matrix, in the order its weight appears in that same walk
    pub momentum: Vec<Vec<f32>>,
}

/// Reads the optimizer state and checks it against the model that is about to receive it.
/// `sizes` are the element counts of the weights in save order, `momentum_sizes` the element
/// counts of the Muon matrices present in that walk.
pub fn read_moments(path: &Path, sizes: &[usize], momentum_sizes: &[usize]) -> Result<MomentsData> {
    let file_len = std::fs::metadata(path)
        .with_context(|| format!("reading {}", path.display()))?
        .len() as usize;

    // Magic and count first: handed a weights file by mistake, the length check below would
    // blame the architecture, while the header says plainly that this is not a moments file.
    let mut file = std::io::BufReader::new(
        File::open(path).with_context(|| format!("opening {}", path.display()))?,
    );
    let mut header = [0u8; MOMENTS_HEADER_BYTES];
    file.read_exact(&mut header)
        .with_context(|| format!("reading the header of {}", path.display()))?;
    anyhow::ensure!(
        &header[..8] == MOMENTS_MAGIC,
        "{} is not a Polaris optimizer-state file: it starts with {:?}, not {:?}",
        path.display(),
        String::from_utf8_lossy(&header[..8]),
        String::from_utf8_lossy(MOMENTS_MAGIC)
    );
    let tensors = u32::from_le_bytes(header[8..12].try_into().expect("4 bytes")) as usize;
    anyhow::ensure!(
        tensors == sizes.len(),
        "{} holds moments for {tensors} tensors while the model has {}: the file was written by \
         a different architecture",
        path.display(),
        sizes.len()
    );
    // Bytes 12..16 are reserved and not read: an unknown flag must not reject a file that is
    // otherwise exactly the length and magic this build writes.

    // The header carries no section sizes, so the total length is the check that the moment
    // arrays below land on whole tensors.
    let expected = MOMENTS_HEADER_BYTES
        + 8 * sizes.iter().sum::<usize>()
        + 4 * momentum_sizes.iter().sum::<usize>();
    anyhow::ensure!(
        file_len == expected,
        "{} is {file_len} bytes, but this model's optimizer state is exactly {expected}: \
         the file belongs to a different architecture or was cut short",
        path.display()
    );

    let mut read_array = |n: usize| -> Result<Vec<f32>> {
        let mut data = vec![0.0f32; n];
        file.read_exact(bytemuck::cast_slice_mut(&mut data))
            .with_context(|| format!("reading {n} f32 from {}", path.display()))?;
        Ok(data)
    };

    let mut moments = Vec::with_capacity(sizes.len());
    for &n in sizes {
        let m = read_array(n)?;
        let v = read_array(n)?;
        moments.push((m, v));
    }
    let mut momentum = Vec::with_capacity(momentum_sizes.len());
    for &n in momentum_sizes {
        momentum.push(read_array(n)?);
    }

    Ok(MomentsData { moments, momentum })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sidecar is the only place a resumed run learns its own depth from, and the loop's
    /// keys are load-bearing: a `T = 4` checkpoint resumed as dense trains and generates a
    /// different function from the same weights, so the walk, the parameter count and the drift
    /// report all have to agree about the loop before any of it can be trusted.
    #[test]
    fn the_loop_slot_is_in_the_walk_and_the_sidecar_says_which_recipe_wrote_it() {
        let mut config = crate::nn::ModelConfig::new(256, 8, 8, 1, 2, 32);
        config.loop_count = 4;
        config.loop_gates = true;
        config.loop_input_inject = true;
        config.loop_boundary_norm = true;
        let shape = ModelShape::of(&config);

        // The sidecar carries the recipe, not just the shape.
        assert_eq!(shape.loop_count, 4);
        assert!(shape.loop_gates && shape.loop_input_inject && shape.loop_boundary_norm);
        let json = serde_json::to_string(&shape).unwrap();
        let back: ModelShape = serde_json::from_str(&json).unwrap();
        assert_eq!(back.loop_spec(), config.loop_spec());
        assert!(ModelShape::is_fatal_drift("loop_count"));

        // The walk grows by one slot, and its element count is exactly what the model charges:
        // `total_parameters` counts scalars, the slot is padded to whole vec4s.
        let layout = WeightLayout::of(&shape);
        assert_eq!(layout.loop_elements(), 8, "1 injection + 6 gate logits, padded to 8");
        assert_eq!(layout.weights().last().map(|s| s.name.as_str()), Some("loop"));
        assert_eq!(layout.parameters(), 4568 + 7);
        assert_eq!(layout.total_elements(), 4568 + 4 + 8);

        // A dense model's walk is the one every existing checkpoint has: it ends at `alpha`.
        let dense = WeightLayout::of(&ModelShape::of(&crate::nn::ModelConfig::new(256, 8, 8, 1, 2, 32)));
        assert_eq!(dense.loop_elements(), 0);
        assert_eq!(dense.weights().last().map(|s| s.name.as_str()), Some("alpha"));
    }

    /// A sidecar written before the loop keys existed has no loop keys at all, and it must read as
    /// the dense model it is: one pass, no gates, no injection, no boundary norm.
    #[test]
    fn a_sidecar_without_the_loop_keys_is_dense() {
        let json = r#"{"vocab_size":256,"hidden_dim":8,"intermediate_dim":8,"num_layers":1,
                       "num_heads":2,"head_dim":4,"seq_len":32,"eps":1e-5,"qk_norm":true,
                       "train_depth_mix":false}"#;
        let shape: ModelShape = serde_json::from_str(json).unwrap();
        assert_eq!(shape.loop_count, 1);
        assert!(!shape.loop_gates && !shape.loop_input_inject && !shape.loop_boundary_norm);
        assert!(!shape.loop_spec().enabled());
        assert!(!shape.x0_shortcut && !shape.value_residual && !shape.logit_softcap);
        assert_eq!(WeightLayout::of(&shape).loop_elements(), 0);
    }

    /// The recipe upgrades' slot closes the walk the way the loop's does: one `recipe` entry
    /// after `loop`, sized from the flags, and a sidecar without the three keys is a model
    /// whose weights were trained without them. Every drift in the three flags is fatal.
    #[test]
    fn the_recipe_slot_is_in_the_walk_and_the_sidecar_says_which_flags_wrote_it() {
        let mut config = crate::nn::ModelConfig::new(256, 8, 8, 2, 2, 32);
        config.x0_shortcut = true;
        config.value_residual = true;
        config.logit_softcap = true;
        let shape = ModelShape::of(&config);

        let json = serde_json::to_string(&shape).unwrap();
        let back: ModelShape = serde_json::from_str(&json).unwrap();
        assert_eq!(back.recipe_flags(), (true, true, true));
        for field in ["x0_shortcut", "value_residual", "logit_softcap"] {
            assert!(ModelShape::is_fatal_drift(field), "{field} must be fatal");
        }

        // The walk: 4 x0 scalars + 1 value-residual weight, padded to 8, one slot at the end.
        let layout = WeightLayout::of(&shape);
        assert_eq!(layout.recipe_scalars(), 5);
        assert_eq!(layout.recipe_elements(), 8);
        assert_eq!(layout.weights().last().map(|s| s.name.as_str()), Some("recipe"));

        // A model with neither flag on walks exactly as every existing checkpoint does.
        let plain = WeightLayout::of(&ModelShape::of(&crate::nn::ModelConfig::new(256, 8, 8, 2, 2, 32)));
        assert_eq!(plain.recipe_elements(), 0);
        assert_eq!(plain.weights().last().map(|s| s.name.as_str()), Some("alpha"));

        // A softcap-only model carries no slot: the cap holds no parameters. It is still
        // recorded in the sidecar, because the function the head trains through changed.
        let mut capped = crate::nn::ModelConfig::new(256, 8, 8, 2, 2, 32);
        capped.logit_softcap = true;
        let capped_layout = WeightLayout::of(&ModelShape::of(&capped));
        assert_eq!(capped_layout.recipe_elements(), 0);
        assert!(ModelShape::of(&capped).logit_softcap);
    }

    /// The 451k-parameter reference model's sidecar, written before the multi-scale flag existed:
    /// no `attention_mscale` key. It has to keep loading, and it has to decode with the standard
    /// attention, because that is the graph those weights were trained on.
    const WITHOUT_THE_FLAG: &str = r#"{
        "vocab_size": 2048,
        "hidden_dim": 64,
        "intermediate_dim": 192,
        "num_layers": 6,
        "num_heads": 8,
        "head_dim": 8,
        "seq_len": 256,
        "eps": 1e-5,
        "qk_norm": true,
        "train_depth_mix": false,
        "tie_embeddings": true
    }"#;

    #[test]
    fn a_sidecar_without_the_mscale_key_decodes_with_standard_attention() {
        let shape: ModelShape = serde_json::from_str(WITHOUT_THE_FLAG).unwrap();
        assert!(!shape.attention_mscale, "an old sidecar must default to the standard attention");
    }

    #[test]
    fn the_mscale_key_round_trips() {
        let json = WITHOUT_THE_FLAG.replace("\"tie_embeddings\": true", "\"tie_embeddings\": true, \"attention_mscale\": true");
        let shape: ModelShape = serde_json::from_str(&json).unwrap();
        assert!(shape.attention_mscale);
        let written = serde_json::to_string(&shape).unwrap();
        assert_eq!(serde_json::from_str::<ModelShape>(&written).unwrap(), shape);
    }
}
