//! `inspect`: what a checkpoint file actually is, without a GPU.
//!
//! A checkpoint is three files and this command reads all three: the weights stream, the
//! optimizer-state file beside it, and the JSON manifest. The weights have no header, so every
//! fact here comes from the bytes themselves: the shape is taken from the manifest (or from a
//! `polaris.toml` when the manifest is missing), and `WeightLayout` slices the stream into
//! tensors. That layout is the one place that knows the save order; this file never spells it
//! out again.
//!
//! Everything streams through one 1 MiB buffer allocated per file, so a diagnostic of an 8 GB
//! checkpoint costs the same resident memory as one of a 13 MB checkpoint.

use crate::cli::InspectArgs;
use crate::trainer::{infer_vocab, TensorSlot, WeightLayout, MOMENTS_HEADER_BYTES, MOMENTS_MAGIC};
use anyhow::{bail, Context, Result};
use colored::*;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// One read per 1 MiB: large enough that the syscall disappears, small enough that the buffer
/// does not depend on the file.
const CHUNK_BYTES: usize = 1 << 20;

/// FNV-1a, 64 bit: one pass over the raw bytes, no crates, and different enough between two
/// checkpoints that a one-value edit never collides in practice. Hashing the bytes (not the
/// values) also catches a flipped sign of zero and NaN payload changes.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

const RULE: usize = 76;

/// Running statistics of one tensor, filled one chunk at a time.
#[derive(Clone)]
struct Stats {
    elements: u64,
    sum_sq: f64,
    min: f32,
    max: f32,
    zeros: u64,
    non_finite: u64,
    hash: u64,
}

impl Stats {
    fn new() -> Self {
        Self {
            elements: 0,
            sum_sq: 0.0,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            zeros: 0,
            non_finite: 0,
            hash: FNV_OFFSET_BASIS,
        }
    }

    /// `bytes` is a whole number of little-endian f32 values, aligned to 4.
    fn accumulate(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.hash ^= u64::from(byte);
            self.hash = self.hash.wrapping_mul(FNV_PRIME);
        }
        for &value in bytemuck::cast_slice::<u8, f32>(bytes) {
            self.elements += 1;
            if value.is_finite() {
                let wide = f64::from(value);
                self.sum_sq += wide * wide;
                if value < self.min {
                    self.min = value;
                }
                if value > self.max {
                    self.max = value;
                }
                if value == 0.0 {
                    self.zeros += 1;
                }
            } else {
                self.non_finite += 1;
            }
        }
    }

    fn rms(&self) -> Option<f64> {
        (self.elements > 0).then(|| (self.sum_sq / self.elements as f64).sqrt())
    }

    /// `None` when no finite value was seen: an all-NaN tensor has no minimum.
    fn min(&self) -> Option<f32> {
        self.min.is_finite().then_some(self.min)
    }

    fn max(&self) -> Option<f32> {
        self.max.is_finite().then_some(self.max)
    }

    fn all_zero(&self) -> bool {
        self.elements > 0 && self.zeros == self.elements
    }
}

/// Difference of two streams of the same length.
#[derive(Clone)]
struct DeltaStats {
    elements: u64,
    max_abs: f32,
    sum_abs: f64,
    dot: f64,
    norm_a: f64,
    norm_b: f64,
    /// Values whose bit patterns differ: `-0.0` and `0.0` count as different, because the
    /// question is whether the files are the same, not whether the arithmetic agrees.
    differing: u64,
    non_finite: u64,
}

impl DeltaStats {
    fn new() -> Self {
        Self {
            elements: 0,
            max_abs: 0.0,
            sum_abs: 0.0,
            dot: 0.0,
            norm_a: 0.0,
            norm_b: 0.0,
            differing: 0,
            non_finite: 0,
        }
    }

    fn push(&mut self, a: &[u8], b: &[u8]) {
        let left: &[f32] = bytemuck::cast_slice(a);
        let right: &[f32] = bytemuck::cast_slice(b);
        for (&p, &q) in left.iter().zip(right) {
            self.elements += 1;
            if p.to_bits() != q.to_bits() {
                self.differing += 1;
            }
            if !p.is_finite() || !q.is_finite() {
                self.non_finite += 1;
                self.max_abs = f32::INFINITY;
                continue;
            }
            let diff = (p - q).abs();
            if diff > self.max_abs {
                self.max_abs = diff;
            }
            self.sum_abs += f64::from(diff);
            let (wide_p, wide_q) = (f64::from(p), f64::from(q));
            self.dot += wide_p * wide_q;
            self.norm_a += wide_p * wide_p;
            self.norm_b += wide_q * wide_q;
        }
    }

    fn mean_abs(&self) -> f64 {
        if self.elements == 0 {
            0.0
        } else {
            self.sum_abs / self.elements as f64
        }
    }

    fn cosine(&self) -> Option<f64> {
        (self.norm_a > 0.0 && self.norm_b > 0.0)
            .then(|| self.dot / (self.norm_a.sqrt() * self.norm_b.sqrt()))
    }
}

/// A file read strictly forwards, so the caller only has to name the byte counts.
struct Stream {
    path: PathBuf,
    file: File,
    offset: u64,
}

impl Stream {
    fn open(path: &Path, skip: u64) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        if skip > 0 {
            file.seek(SeekFrom::Start(skip))
                .with_context(|| format!("seeking to byte {skip} of {}", path.display()))?;
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            offset: skip,
        })
    }

    fn offset(&self) -> u64 {
        self.offset
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        self.file.read_exact(buf).with_context(|| {
            format!(
                "reading {} bytes at offset {} of {}: the file ends inside a tensor",
                buf.len(),
                self.offset,
                self.path.display()
            )
        })?;
        self.offset += buf.len() as u64;
        Ok(())
    }

    fn read_stats(&mut self, bytes: usize, buf: &mut [u8], stats: &mut Stats) -> Result<()> {
        let mut left = bytes;
        while left > 0 {
            // Both lengths are multiples of 4, so every read lands on whole f32 values.
            let take = left.min(buf.len());
            self.read_exact(&mut buf[..take])?;
            stats.accumulate(&buf[..take]);
            left -= take;
        }
        Ok(())
    }
}

/// Reads the same byte range from two files and fills both sides' statistics plus the delta.
fn read_pair(
    a: &mut Stream,
    b: &mut Stream,
    bytes: usize,
    buf_a: &mut [u8],
    buf_b: &mut [u8],
    mut stats_a: Option<&mut Stats>,
    mut stats_b: Option<&mut Stats>,
    delta: &mut DeltaStats,
) -> Result<()> {
    let mut left = bytes;
    while left > 0 {
        let take = left.min(buf_a.len()).min(buf_b.len());
        a.read_exact(&mut buf_a[..take])?;
        b.read_exact(&mut buf_b[..take])?;
        if let Some(stats) = stats_a.as_deref_mut() {
            stats.accumulate(&buf_a[..take]);
        }
        if let Some(stats) = stats_b.as_deref_mut() {
            stats.accumulate(&buf_b[..take]);
        }
        delta.push(&buf_a[..take], &buf_b[..take]);
        left -= take;
    }
    Ok(())
}

/// `Vec<u32>` so the buffer is 4-aligned: `bytemuck::cast_slice` refuses an unaligned slice,
/// and a `Vec<u8>` has no alignment guarantee.
fn chunk() -> Vec<u32> {
    vec![0u32; CHUNK_BYTES / 4]
}

fn chunk_bytes(buf: &mut [u32]) -> &mut [u8] {
    bytemuck::cast_slice_mut(buf)
}

struct MomentsFile {
    path: PathBuf,
    bytes: u64,
    magic_ok: bool,
    declared: Option<u32>,
    body_offset: u64,
}

/// Facts read from the files themselves. The manifest can be missing, stale or hand-edited;
/// these cannot.
struct Facts {
    path: PathBuf,
    bytes: u64,
    f32_count: u64,
    /// Bytes past the last whole f32: a cut-short write, which no run should train on
    trailing: u64,
    moments: Option<MomentsFile>,
}

impl Facts {
    fn read(path: &Path) -> Result<Self> {
        let meta = std::fs::metadata(path).with_context(|| format!("reading {}", path.display()))?;
        if !meta.is_file() {
            bail!("{} is not a regular file", path.display());
        }
        let bytes = meta.len();
        Ok(Self {
            path: path.to_path_buf(),
            bytes,
            f32_count: bytes / 4,
            trailing: bytes % 4,
            moments: moments_file(path),
        })
    }
}

fn moments_file(weights: &Path) -> Option<MomentsFile> {
    let path = weights.with_extension("opt.bin");
    let bytes = std::fs::metadata(&path).ok().filter(|m| m.is_file())?.len();
    let mut head = [0u8; MOMENTS_HEADER_BYTES];
    let header = File::open(&path)
        .and_then(|mut file| file.read_exact(&mut head).map(|_| head))
        .ok();
    let (magic_ok, declared) = match header {
        Some(head) if &head[..8] == MOMENTS_MAGIC => (
            true,
            Some(u32::from_le_bytes([head[8], head[9], head[10], head[11]])),
        ),
        _ => (false, None),
    };
    Some(MomentsFile {
        path,
        bytes,
        magic_ok,
        declared,
        body_offset: if magic_ok {
            MOMENTS_HEADER_BYTES as u64
        } else {
            0
        },
    })
}

/// `1234567` -> `1,234,567`, so a byte count can be compared against another one digit by digit.
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn row(label: &str, value: impl std::fmt::Display) {
    println!("  {:<16} {}", label.dimmed(), value);
}

/// Four significant digits, which is enough to see a difference and narrow enough for the
/// hundred-column table.
fn sci(value: Option<f64>) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v:.3e}"),
        _ => "-".into(),
    }
}

/// Like `sci`, but an infinite difference is a fact worth printing: it means a NaN or an
/// infinity sits in one of the two files.
fn sci_delta(value: f32) -> String {
    if value.is_nan() {
        "nan".into()
    } else if value.is_infinite() {
        "inf".into()
    } else {
        format!("{value:.3e}")
    }
}

fn hex64(value: u64) -> String {
    format!("{value:016x}")
}

fn names(list: &[String]) -> String {
    let shown: Vec<&str> = list.iter().take(6).map(String::as_str).collect();
    if list.len() > shown.len() {
        format!("{} and {} more", shown.join(", "), list.len() - shown.len())
    } else {
        shown.join(", ")
    }
}

fn sidecar_path(checkpoint: &Path) -> PathBuf {
    checkpoint.with_extension("json")
}

fn read_sidecar(checkpoint: &Path) -> Result<Option<serde_json::Value>> {
    let path = sidecar_path(checkpoint);
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading checkpoint sidecar {}", path.display()))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("parsing checkpoint sidecar {}", path.display()))?;
    if !value.is_object() {
        bail!("checkpoint sidecar {} is not a JSON object", path.display());
    }
    Ok(Some(value))
}

fn number(meta: &serde_json::Value, key: &str) -> Option<u64> {
    meta.get(key).and_then(|v| v.as_u64())
}

fn float(meta: &serde_json::Value, key: &str) -> Option<f64> {
    meta.get(key).and_then(|v| v.as_f64())
}

fn boolean(meta: &serde_json::Value, key: &str) -> Option<bool> {
    meta.get(key).and_then(|v| v.as_bool())
}

/// Where the four shape numbers came from, which the report states so a reader knows how much
/// to trust the slicing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ShapeSource {
    Manifest,
    Config,
}

impl ShapeSource {
    fn label(self) -> &'static str {
        match self {
            Self::Manifest => "manifest model_config",
            Self::Config => "polaris.toml, vocab_size inferred from the file length",
        }
    }
}

struct ShapeInfo {
    layout: WeightLayout,
    num_heads: Option<usize>,
    head_dim: Option<usize>,
    seq_len: Option<usize>,
    source: ShapeSource,
}

impl ShapeInfo {
    fn line(&self) -> String {
        let layout = &self.layout;
        let mut out = format!(
            "d={} layers={} inter={} vocab={}",
            layout.hidden_dim, layout.num_layers, layout.intermediate_dim, layout.vocab_size
        );
        if let Some(heads) = self.num_heads {
            out.push_str(&format!(" heads={heads}"));
        }
        if let Some(head_dim) = self.head_dim {
            out.push_str(&format!(" head_dim={head_dim}"));
        }
        if let Some(seq_len) = self.seq_len {
            out.push_str(&format!(" ctx={seq_len}"));
        }
        out
    }
}

fn shape_from_manifest(meta: &serde_json::Value) -> Option<ShapeInfo> {
    let config = meta.get("model_config")?;
    let positive = |key: &str| {
        config
            .get(key)
            .and_then(|v| v.as_u64())
            .filter(|n| *n > 0)
            .map(|n| n as usize)
    };
    let flag = |key: &str| config.get(key).and_then(|v| v.as_bool()).unwrap_or(false);
    let layout = WeightLayout {
        vocab_size: positive("vocab_size")?,
        hidden_dim: positive("hidden_dim")?,
        intermediate_dim: positive("intermediate_dim")?,
        num_layers: positive("num_layers")?,
        // A sidecar written before looped depth existed has no such keys and describes a dense
        // model, which is exactly what a missing key has to mean.
        loop_count: positive("loop_count").unwrap_or(1),
        loop_gates: flag("loop_gates"),
        loop_input_inject: flag("loop_input_inject"),
        loop_boundary_norm: flag("loop_boundary_norm"),
        x0_shortcut: flag("x0_shortcut"),
        value_residual: flag("value_residual"),
        logit_softcap: flag("logit_softcap"),
    };
    let num_heads = positive("num_heads");
    let head_dim = positive("head_dim").or_else(|| {
        num_heads.filter(|heads| layout.hidden_dim % heads == 0)
            .map(|heads| layout.hidden_dim / heads)
    });
    Some(ShapeInfo {
        layout,
        num_heads,
        head_dim,
        seq_len: positive("seq_len"),
        source: ShapeSource::Manifest,
    })
}

/// The shape from a `polaris.toml`: three numbers that the config owns, and the vocabulary
/// solved from the weights length, because the file itself has no place to record it.
fn shape_from_config(path: &Path, f32_count: u64) -> Result<ShapeInfo> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading config file {}", path.display()))?;
    let value: toml::Value = toml::from_str(&text)
        .with_context(|| format!("parsing config file {}", path.display()))?;
    let model = value
        .get("model")
        .and_then(|section| section.as_table())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "{} has no [model] table: inspect needs hidden_dim, intermediate_dim and \
                 num_layers from it",
                path.display()
            )
        })?;
    let positive = |key: &str| -> Result<usize> {
        let raw = model.get(key).ok_or_else(|| {
            anyhow::anyhow!(
                "[model] in {} has no `{key}` key: inspect reads hidden_dim, intermediate_dim \
                 and num_layers from it",
                path.display()
            )
        })?;
        let n = raw.as_integer().ok_or_else(|| {
            anyhow::anyhow!(
                "[model] {key} in {} is {} and not an integer",
                path.display(),
                raw
            )
        })?;
        if n <= 0 {
            bail!("[model] {key} in {} is {n}: the shape must be positive", path.display());
        }
        Ok(n as usize)
    };
    let hidden_dim = positive("hidden_dim")?;
    let intermediate_dim = positive("intermediate_dim")?;
    let num_layers = positive("num_layers")?;
    let elements = usize::try_from(f32_count).unwrap_or(usize::MAX);
    let vocab_size = infer_vocab(elements, hidden_dim, intermediate_dim, num_layers).ok_or_else(|| {
        anyhow::anyhow!(
            "the weights file holds {} f32, which no vocab_size fits with d={} inter={} layers={}: \
             the config describes a different model, or the file is cut short",
            thousands(f32_count),
            hidden_dim,
            intermediate_dim,
            num_layers
        )
    })?;
    let optional = |key: &str| {
        model
            .get(key)
            .and_then(|v| v.as_integer())
            .filter(|n| *n > 0)
            .map(|n| n as usize)
    };
    let num_heads = optional("num_heads");
    let head_dim = num_heads
        .filter(|heads| hidden_dim % heads == 0)
        .map(|heads| hidden_dim / heads);
    Ok(ShapeInfo {
        layout: WeightLayout {
            // The shape came from flags alone, which is the dense default: without a sidecar
            // there is nothing that could say this file holds loop scalars.
            vocab_size,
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
        },
        num_heads,
        head_dim,
        seq_len: optional("seq_len"),
        source: ShapeSource::Config,
    })
}

fn resolve_shape(
    facts: &Facts,
    sidecar: Option<&serde_json::Value>,
    config: Option<&Path>,
) -> Result<Option<ShapeInfo>> {
    if let Some(shape) = sidecar.and_then(shape_from_manifest) {
        return Ok(Some(shape));
    }
    match config {
        Some(path) => Ok(Some(shape_from_config(path, facts.f32_count)?)),
        None => Ok(None),
    }
}

struct TensorReport {
    name: String,
    /// `(rows, cols)` of the slot; `(0, 0)` for the whole-stream fallback row.
    rows: usize,
    cols: usize,
    params: u64,
    rms: Option<f64>,
    min: Option<f32>,
    max: Option<f32>,
    zeros: u64,
    non_finite: u64,
    fingerprint: u64,
    /// Values actually read for this slot: smaller than `params` when the file ends inside it
    read: u64,
    truncated: bool,
}

impl TensorReport {
    fn of(layout: &WeightLayout, slot: &TensorSlot, stats: &Stats, truncated: bool) -> Self {
        let (rows, cols) = layout
            .dims(&slot.name)
            .unwrap_or((slot.elements, 1));
        Self {
            name: slot.name.clone(),
            rows,
            cols,
            params: slot.elements as u64,
            rms: stats.rms(),
            min: stats.min(),
            max: stats.max(),
            zeros: stats.zeros,
            non_finite: stats.non_finite,
            fingerprint: stats.hash,
            read: stats.elements,
            truncated,
        }
    }

    fn shape(&self) -> String {
        if self.rows == 0 && self.cols == 0 {
            "-".into()
        } else if self.cols == 1 {
            self.rows.to_string()
        } else {
            format!("{}x{}", self.rows, self.cols)
        }
    }
}

struct MomentsTensorReport {
    name: String,
    params: u64,
    m_rms: Option<f64>,
    v_rms: Option<f64>,
    /// `v` has a non-zero value: the parameter moved at least once
    updated: bool,
    /// Both `m` and `v` are zero, which for `alpha` under `train_depth_mix = false` is normal
    all_zero: bool,
}

struct MomentsReport {
    path: PathBuf,
    bytes: u64,
    magic_ok: bool,
    declared: Option<u32>,
    expected_tensors: usize,
    expected_bytes: u64,
    ok: bool,
    problem: Option<String>,
    note: Option<String>,
    scanned: bool,
    non_finite: u64,
    tensors: Vec<MomentsTensorReport>,
}

struct HealthReport {
    ok: bool,
    reasons: Vec<String>,
    non_finite: u64,
    zero_tensors: Vec<String>,
    stale_moment_tensors: Vec<String>,
    /// One line on whether the weights length is the one the layout implies
    layout: String,
}

struct Report {
    facts: Facts,
    sidecar: Option<serde_json::Value>,
    shape: Option<ShapeInfo>,
    fast: bool,
    tensors: Vec<TensorReport>,
    /// f32 past the layout: the loader accepts and ignores a longer file
    tail_elements: u64,
    moments: Option<MomentsReport>,
    health: HealthReport,
}

/// The structural checks the optimizer-state file has to pass before its body is sliced.
struct MomentsCheck {
    ok: bool,
    problem: Option<String>,
    note: Option<String>,
    body_offset: u64,
}

fn check_moments(file: &MomentsFile, layout: &WeightLayout) -> MomentsCheck {
    let expected_tensors = layout.weights().len();
    let expected_bytes = layout.moments_len() as u64;
    // A header-less stream is what a version 1 writer left behind: section A only, no
    // momentum. It is still readable, so it is accepted with a note rather than an error.
    let weights: usize = layout.weights().iter().map(|slot| slot.elements).sum();
    let body_only_bytes = 4 * 2 * weights as u64;

    if file.magic_ok {
        if let Some(declared) = file.declared {
            if declared as usize != expected_tensors {
                return MomentsCheck {
                    ok: false,
                    problem: Some(format!(
                        "the header declares {declared} tensors, the layout has {expected_tensors}: \
                         the file belongs to a different architecture"
                    )),
                    note: None,
                    body_offset: file.body_offset,
                };
            }
        }
        if file.bytes != expected_bytes {
            let delta = if file.bytes > expected_bytes {
                format!("{} extra", thousands(file.bytes - expected_bytes))
            } else {
                format!("{} short", thousands(expected_bytes - file.bytes))
            };
            return MomentsCheck {
                ok: false,
                problem: Some(format!(
                    "{} bytes on disk, the layout needs {} ({delta})",
                    thousands(file.bytes),
                    thousands(expected_bytes)
                )),
                note: None,
                body_offset: file.body_offset,
            };
        }
        return MomentsCheck {
            ok: true,
            problem: None,
            note: None,
            body_offset: file.body_offset,
        };
    }

    if file.bytes == body_only_bytes {
        return MomentsCheck {
            ok: true,
            problem: None,
            note: Some(
                "no PLRSOPT1 header: a version 1 stream, section A only (the Muon momentum \
                 section is absent)"
                    .into(),
            ),
            body_offset: 0,
        };
    }
    MomentsCheck {
        ok: false,
        problem: Some(format!(
            "no PLRSOPT1 header, and {} bytes against the {} the layout needs",
            thousands(file.bytes),
            thousands(expected_bytes)
        )),
        note: None,
        body_offset: 0,
    }
}

fn scan_moments(facts: &Facts, layout: &WeightLayout, fast: bool) -> Result<Option<MomentsReport>> {
    let Some(file) = facts.moments.as_ref() else {
        return Ok(None);
    };
    let check = check_moments(file, layout);
    let mut report = MomentsReport {
        path: file.path.clone(),
        bytes: file.bytes,
        magic_ok: file.magic_ok,
        declared: file.declared,
        expected_tensors: layout.weights().len(),
        expected_bytes: layout.moments_len() as u64,
        ok: check.ok,
        problem: check.problem,
        note: check.note,
        scanned: false,
        non_finite: 0,
        tensors: Vec::new(),
    };
    if !check.ok || fast {
        return Ok(Some(report));
    }

    let mut stream = Stream::open(&file.path, check.body_offset)?;
    let mut buf = chunk();
    let buffer = chunk_bytes(&mut buf);
    for slot in layout.weights() {
        let bytes = slot.elements * 4;
        let mut m = Stats::new();
        stream.read_stats(bytes, buffer, &mut m)?;
        let mut v = Stats::new();
        stream.read_stats(bytes, buffer, &mut v)?;
        report.non_finite += m.non_finite + v.non_finite;
        report.tensors.push(MomentsTensorReport {
            name: slot.name,
            params: slot.elements as u64,
            m_rms: m.rms(),
            v_rms: v.rms(),
            updated: !v.all_zero(),
            all_zero: m.all_zero() && v.all_zero(),
        });
    }
    // Section B needs no statistics of its own: the length check above already proved it is
    // there, whole, and the size the layout expects.
    report.scanned = true;
    Ok(Some(report))
}

fn scan_weights(facts: &Facts, layout: Option<&WeightLayout>, fast: bool) -> Result<Vec<TensorReport>> {
    if fast {
        return Ok(Vec::new());
    }
    let mut stream = Stream::open(&facts.path, 0)?;
    let mut buf = chunk();
    let buffer = chunk_bytes(&mut buf);

    let Some(layout) = layout else {
        // No shape anywhere: the file is still worth a fingerprint and a range, and that is
        // exactly the one-stream case.
        let mut stats = Stats::new();
        let bytes = usize::try_from(facts.f32_count)
            .unwrap_or(usize::MAX)
            .saturating_mul(4);
        stream.read_stats(bytes.min(usize::try_from(facts.bytes).unwrap_or(usize::MAX)), buffer, &mut stats)?;
        return Ok(vec![TensorReport {
            name: "whole-file".into(),
            rows: 0,
            cols: 0,
            params: facts.f32_count,
            rms: stats.rms(),
            min: stats.min(),
            max: stats.max(),
            zeros: stats.zeros,
            non_finite: stats.non_finite,
            fingerprint: stats.hash,
            read: stats.elements,
            truncated: false,
        }]);
    };

    let mut out = Vec::with_capacity(layout.weights().len());
    for slot in layout.weights() {
        let need = (slot.elements as u64).saturating_mul(4);
        let available = facts.bytes.saturating_sub(stream.offset());
        let mut stats = Stats::new();
        if available < need {
            // A file cut short mid-save: report the tensors that are whole and the one that is
            // not, instead of refusing to say anything.
            let whole = (available / 4) as usize * 4;
            stream.read_stats(whole, buffer, &mut stats)?;
            out.push(TensorReport::of(layout, &slot, &stats, true));
            break;
        }
        stream.read_stats(need as usize, buffer, &mut stats)?;
        out.push(TensorReport::of(layout, &slot, &stats, false));
    }
    Ok(out)
}

fn health_report(
    facts: &Facts,
    layout: Option<&WeightLayout>,
    tensors: &[TensorReport],
    moments: Option<&MomentsReport>,
) -> HealthReport {
    let mut reasons = Vec::new();
    let layout_line = match layout {
        Some(layout) => {
            let need = layout.total_elements() as u64;
            if need == facts.f32_count {
                format!("matches the layout ({} f32)", thousands(need))
            } else if need < facts.f32_count {
                format!(
                    "{} f32 past the layout (the loader accepts and ignores them)",
                    thousands(facts.f32_count - need)
                )
            } else {
                format!(
                    "short: {} of {} f32, {} missing",
                    thousands(facts.f32_count),
                    thousands(need),
                    thousands(need - facts.f32_count)
                )
            }
        }
        None => "unknown: no shape to check against".to_string(),
    };
    if facts.trailing > 0 {
        reasons.push(format!(
            "{} byte(s) after the last whole f32: the weights save was cut short",
            facts.trailing
        ));
    }
    if let Some(layout) = layout {
        let need = layout.total_elements() as u64;
        if need > facts.f32_count {
            reasons.push(format!(
                "the weights file holds {} f32, the layout needs {}: {} missing",
                thousands(facts.f32_count),
                thousands(need),
                thousands(need - facts.f32_count)
            ));
        }
    }
    let non_finite: u64 = tensors.iter().map(|t| t.non_finite).sum();
    if non_finite > 0 {
        reasons.push(format!(
            "{non_finite} non-finite value(s) in the weights"
        ));
    }
    let zero_tensors: Vec<String> = tensors
        .iter()
        .filter(|t| t.params > 0 && t.zeros == t.params)
        .map(|t| t.name.clone())
        .collect();
    if !zero_tensors.is_empty() {
        reasons.push(format!(
            "{} tensor(s) are entirely zero: {}",
            zero_tensors.len(),
            names(&zero_tensors)
        ));
    }
    let mut stale_moment_tensors = Vec::new();
    if let Some(moments) = moments {
        if let Some(problem) = &moments.problem {
            reasons.push(problem.clone());
        }
        if moments.non_finite > 0 {
            reasons.push(format!(
                "{} non-finite value(s) in the optimizer state",
                moments.non_finite
            ));
        }
        stale_moment_tensors = moments
            .tensors
            .iter()
            .filter(|t| t.all_zero)
            .map(|t| t.name.clone())
            .collect();
        if moments.ok && moments.scanned && !moments.tensors.is_empty()
            && moments.tensors.iter().all(|t| !t.updated)
        {
            reasons.push(
                "every parameter's second moment is zero: the optimizer state was never written \
                 by a training step"
                    .into(),
            );
        }
    }
    HealthReport {
        ok: reasons.is_empty(),
        reasons,
        non_finite,
        zero_tensors,
        stale_moment_tensors,
        layout: layout_line,
    }
}

fn build_report(
    facts: Facts,
    sidecar: Option<serde_json::Value>,
    shape: Option<ShapeInfo>,
    fast: bool,
) -> Result<Report> {
    let layout = shape.as_ref().map(|shape| shape.layout.clone());
    let tensors = scan_weights(&facts, layout.as_ref(), fast)?;
    let tail_elements = match &layout {
        Some(layout) => facts
            .f32_count
            .saturating_sub(layout.total_elements() as u64),
        None => 0,
    };
    let moments = match &layout {
        Some(layout) => scan_moments(&facts, layout, fast)?,
        None => facts.moments.as_ref().map(|file| MomentsReport {
            path: file.path.clone(),
            bytes: file.bytes,
            magic_ok: file.magic_ok,
            declared: file.declared,
            expected_tensors: 0,
            expected_bytes: 0,
            ok: true,
            problem: None,
            note: Some("the model shape is unknown, so the length cannot be checked".into()),
            scanned: false,
            non_finite: 0,
            tensors: Vec::new(),
        }),
    };
    let health = health_report(&facts, layout.as_ref(), &tensors, moments.as_ref());
    Ok(Report {
        facts,
        sidecar,
        shape,
        fast,
        tensors,
        tail_elements,
        moments,
        health,
    })
}

/// The sidecar keys this build knows, in the order the table prints them.
fn print_sidecar(meta: &serde_json::Value, moments_present: bool) {
    let step = number(meta, "step");
    let format_version = number(meta, "format_version");
    let parameters = number(meta, "parameters");
    let tokens_seen = number(meta, "tokens_seen");
    // The current writer records `last_logged_loss`; the newer sidecar may say `loss`.
    let loss = float(meta, "last_logged_loss").or_else(|| float(meta, "loss"));
    let vram = float(meta, "vram_mb");
    let has_optimizer_state = boolean(meta, "has_optimizer_state");

    row(
        "Step",
        step.map(|s| s.to_string())
            .unwrap_or_else(|| "unknown".dimmed().to_string()),
    );
    if let Some(v) = format_version {
        row("Format version", v);
    }
    if let Some(v) = tokens_seen {
        row("Tokens seen", thousands(v));
    }
    if let Some(v) = parameters {
        row("Parameters", thousands(v));
    }
    if let Some(v) = loss {
        row("Loss", format!("{v:.5}"));
    }
    if let Some(v) = vram {
        row("VRAM at save", format!("{v:.1} MB"));
    }
    if let Some(v) = has_optimizer_state {
        let value = if v == moments_present {
            v.to_string().normal()
        } else {
            format!(
                "{v} (sidecar) but the .opt.bin is {}",
                if moments_present { "present" } else { "missing" }
            )
            .yellow()
        };
        row("Optimizer state", value);
    }
}

/// `model_config` as one line: the numbers a checkpoint cannot be loaded without.
fn print_model_config(meta: &serde_json::Value) {
    let Some(c) = meta.get("model_config") else {
        return;
    };
    let num = |key: &str| {
        number(c, key)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".into())
    };
    let flag = |key: &str, default: bool| {
        boolean(c, key)
            .map(|v| v.to_string())
            .unwrap_or_else(|| format!("{default} (assumed)"))
    };
    row(
        "Model",
        format!(
            "d={} layers={} heads={} inter={} ctx={} vocab={} qk_norm={} depth_mix={}",
            num("hidden_dim"),
            num("num_layers"),
            num("num_heads"),
            num("intermediate_dim"),
            num("seq_len"),
            num("vocab_size"),
            flag("qk_norm", true),
            flag("train_depth_mix", false),
        ),
    );
}

fn print_tensor_table(tensors: &[TensorReport]) {
    if tensors.is_empty() {
        return;
    }
    println!();
    println!("  {}", "Tensors, in save order".cyan().bold());
    println!("  {}", "─".repeat(RULE).dimmed());
    let header = format!(
        "  {:<15}{:>11}{:>10}{:>9}{:>10}{:>10}{:>7}{:>8}{:>17}",
        "tensor", "shape", "params", "rms", "min", "max", "zeros", "nan/inf", "fingerprint"
    );
    println!("{}", header.dimmed());
    let mut truncated = 0;
    for tensor in tensors {
        if tensor.truncated {
            truncated += 1;
        }
        println!(
            "  {:<15}{:>11}{:>10}{:>9}{:>10}{:>10}{:>7}{:>8}{:>17}",
            tensor.name,
            tensor.shape(),
            thousands(tensor.params),
            sci(tensor.rms),
            sci(tensor.min.map(f64::from)),
            sci(tensor.max.map(f64::from)),
            thousands(tensor.zeros),
            thousands(tensor.non_finite),
            hex64(tensor.fingerprint),
        );
    }
    if truncated > 0 {
        println!(
            "  {}",
            format!("{truncated} tensor(s) end past the file: the save was cut short").red()
        );
    }
}

fn print_moments_table(moments: &MomentsReport) {
    println!();
    println!("  {}", "Optimizer state".cyan().bold());
    println!("  {}", "─".repeat(RULE).dimmed());
    let declared = match (moments.magic_ok, moments.declared) {
        (true, Some(count)) => format!("PLRSOPT1, {count} tensors"),
        (true, None) => "PLRSOPT1, no tensor count".to_string(),
        (false, _) => "no PLRSOPT1 header".to_string(),
    };
    let layout = if moments.expected_tensors > 0 {
        format!(
            ", layout {} bytes for {} tensors",
            thousands(moments.expected_bytes),
            moments.expected_tensors
        )
    } else {
        String::new()
    };
    row(
        "Header",
        format!("{declared}, {} bytes{layout}", thousands(moments.bytes)),
    );
    if let Some(problem) = &moments.problem {
        row("Problem", problem.red().to_string());
    }
    if let Some(note) = &moments.note {
        row("Note", note.dimmed().to_string());
    }
    if !moments.ok {
        return;
    }
    if !moments.scanned {
        row("Tensors", "not scanned (--fast or unknown shape)".dimmed().to_string());
        return;
    }
    println!(
        "{}",
        format!(
            "  {:<16}{:>10}{:>9}{:>9}  {}",
            "tensor", "params", "m rms", "v rms", "updated"
        )
        .dimmed()
    );
    for tensor in &moments.tensors {
        let flag = if tensor.updated {
            "yes".green()
        } else {
            "no".dimmed()
        };
        println!(
            "  {:<16}{:>10}{:>9}{:>9}  {}",
            tensor.name,
            thousands(tensor.params),
            sci(tensor.m_rms),
            sci(tensor.v_rms),
            flag
        );
    }
    let moved = moments.tensors.iter().filter(|t| t.updated).count();
    println!(
        "  {}",
        format!(
            "{} of {} tensors have a non-zero second moment",
            moved,
            moments.tensors.len()
        )
        .dimmed()
    );
}

fn print_health(health: &HealthReport) {
    println!();
    println!("  {}", "Health".cyan().bold());
    println!("  {}", "─".repeat(RULE).dimmed());
    row("Weights length", &health.layout);
    row("Non-finite", thousands(health.non_finite));
    row(
        "Zero tensors",
        if health.zero_tensors.is_empty() {
            "none".dimmed().to_string()
        } else {
            format!("{}: {}", health.zero_tensors.len(), names(&health.zero_tensors))
        },
    );
    row(
        "Stale moments",
        if health.stale_moment_tensors.is_empty() {
            "none".dimmed().to_string()
        } else {
            format!(
                "{} with m and v all zero: {}",
                health.stale_moment_tensors.len(),
                names(&health.stale_moment_tensors)
            )
        },
    );
    if health.ok {
        row("Verdict", "ok".green().to_string());
    } else {
        row("Verdict", "failed".red().bold().to_string());
        for reason in &health.reasons {
            println!("  {} {}", "·".red(), reason);
        }
    }
}

fn print_report(report: &Report) {
    let facts = &report.facts;
    println!();
    println!("  {}", "Checkpoint inspection".cyan().bold());
    println!("  {}", "─".repeat(RULE).dimmed());
    row("File", facts.path.display());
    row(
        "Weights",
        format!(
            "{} bytes ({:.2} MiB)",
            thousands(facts.bytes),
            mib(facts.bytes)
        ),
    );
    row("f32 values", thousands(facts.f32_count));
    if facts.trailing > 0 {
        row(
            "Trailing",
            format!(
                "{} byte(s) past the last whole f32: the save was cut short",
                facts.trailing
            )
            .yellow(),
        );
    }
    match &report.moments {
        Some(moments) => {
            let header = match moments.declared {
                Some(count) => format!("{count} tensors"),
                None => "no header".to_string(),
            };
            row(
                "Moments",
                format!(
                    "{} ({} bytes, {header})",
                    moments.path.display(),
                    thousands(moments.bytes)
                ),
            );
        }
        None => row(
            "Moments",
            "no .opt.bin next to the weights".dimmed().to_string(),
        ),
    }

    println!("  {}", "─".repeat(RULE).dimmed());
    match &report.sidecar {
        Some(meta) => {
            row("Sidecar", sidecar_path(&facts.path).display());
            print_sidecar(meta, report.moments.is_some());
            print_model_config(meta);
        }
        None => row(
            "Sidecar",
            format!(
                "{} (missing: written by the trainer)",
                sidecar_path(&facts.path).display()
            )
            .yellow(),
        ),
    }

    println!("  {}", "─".repeat(RULE).dimmed());
    match &report.shape {
        Some(shape) => {
            row("Layout source", shape.source.label());
            row("Shape", shape.line());
            let total = shape.layout.total_elements() as u64;
            let alpha = shape.layout.alpha_elements() as u64;
            let parameters = shape.layout.parameters() as u64;
            if total == facts.f32_count {
                row(
                    "Layout",
                    format!(
                        "{} f32 = {} parameters + {alpha} alpha: matches the file",
                        thousands(total),
                        thousands(parameters)
                    ),
                );
            } else {
                row(
                    "Layout",
                    format!(
                        "the file holds {} f32, the layout is {} ({} parameters + {alpha} alpha)",
                        thousands(facts.f32_count),
                        thousands(total),
                        thousands(parameters)
                    )
                    .yellow(),
                );
            }
            if report.tail_elements > 0 {
                row(
                    "Tail",
                    format!(
                        "{} f32 past the layout (the loader accepts and ignores them)",
                        thousands(report.tail_elements)
                    )
                    .dimmed()
                    .to_string(),
                );
            }
        }
        None => row(
            "Layout",
            "unknown: no manifest model_config and no --config, so the file is one stream"
                .dimmed()
                .to_string(),
        ),
    }

    if report.fast {
        println!("  {}", "Tensors: not read (--fast)".dimmed());
    } else if report.shape.is_some() {
        let read: u64 = report.tensors.iter().map(|t| t.read).sum();
        println!(
            "  {}",
            format!(
                "{} tensors, {} f32 read",
                report.tensors.len(),
                thousands(read)
            )
            .dimmed()
        );
    }
    print_tensor_table(&report.tensors);
    if let Some(moments) = &report.moments {
        print_moments_table(moments);
    }
    print_health(&report.health);
    println!();
}

fn finite_json(value: Option<f64>) -> serde_json::Value {
    match value {
        Some(v) if v.is_finite() => serde_json::json!(v),
        _ => serde_json::Value::Null,
    }
}

fn report_json(report: &Report) -> serde_json::Value {
    let facts = &report.facts;
    let tensors: Vec<serde_json::Value> = report
        .tensors
        .iter()
        .map(|tensor| {
            serde_json::json!({
                "name": tensor.name,
                "shape": [tensor.rows, tensor.cols],
                "params": tensor.params,
                "read": tensor.read,
                "rms": finite_json(tensor.rms),
                "min": finite_json(tensor.min.map(f64::from)),
                "max": finite_json(tensor.max.map(f64::from)),
                "zeros": tensor.zeros,
                "non_finite": tensor.non_finite,
                "fingerprint": hex64(tensor.fingerprint),
                "truncated": tensor.truncated,
            })
        })
        .collect();

    let optimizer = match &report.moments {
        Some(moments) => serde_json::json!({
            "file": moments.path.to_string_lossy(),
            "bytes": moments.bytes,
            "magic_ok": moments.magic_ok,
            "tensor_count": moments.declared,
            "tensor_count_expected": moments.expected_tensors,
            "bytes_expected": moments.expected_bytes,
            "ok": moments.ok,
            "problem": moments.problem,
            "note": moments.note,
            "scanned": moments.scanned,
            "non_finite": moments.non_finite,
            "tensors": moments.tensors.iter().map(|tensor| serde_json::json!({
                "name": tensor.name,
                "params": tensor.params,
                "m_rms": finite_json(tensor.m_rms),
                "v_rms": finite_json(tensor.v_rms),
                "updated": tensor.updated,
                "all_zero": tensor.all_zero,
            })).collect::<Vec<_>>(),
        }),
        None => serde_json::Value::Null,
    };

    let shape = match &report.shape {
        Some(shape) => serde_json::json!({
            "vocab_size": shape.layout.vocab_size,
            "hidden_dim": shape.layout.hidden_dim,
            "intermediate_dim": shape.layout.intermediate_dim,
            "num_layers": shape.layout.num_layers,
            "num_heads": shape.num_heads,
            "head_dim": shape.head_dim,
            "seq_len": shape.seq_len,
            "source": match shape.source {
                ShapeSource::Manifest => "manifest",
                ShapeSource::Config => "config",
            },
        }),
        None => serde_json::Value::Null,
    };

    let layout = match &report.shape {
        Some(shape) => serde_json::json!({
            "total_elements": shape.layout.total_elements(),
            "parameters": shape.layout.parameters(),
            "alpha": shape.layout.alpha_elements(),
            "moments_bytes_expected": shape.layout.moments_len(),
            "matches_file": shape.layout.total_elements() as u64 == facts.f32_count,
            "tail_elements": report.tail_elements,
        }),
        None => serde_json::Value::Null,
    };

    serde_json::json!({
        "file": facts.path.to_string_lossy(),
        "bytes": facts.bytes,
        "f32_count": facts.f32_count,
        "trailing_bytes": facts.trailing,
        "sidecar_present": report.sidecar.is_some(),
        "fast": report.fast,
        "manifest": report.sidecar,
        "shape": shape,
        "layout": layout,
        "tensors": tensors,
        "optimizer": optimizer,
        "health": {
            "ok": report.health.ok,
            "weights_length": report.health.layout,
            "reasons": report.health.reasons,
            "non_finite": report.health.non_finite,
            "zero_tensors": report.health.zero_tensors,
            "stale_moment_tensors": report.health.stale_moment_tensors,
        },
    })
}

struct DiffRow {
    name: String,
    params: u64,
    max_abs: Option<f32>,
    mean_abs: f64,
    cosine: Option<f64>,
    differing: u64,
    /// Set when one file ends before this tensor: nothing was compared
    missing: bool,
}

impl DiffRow {
    fn sort_key(&self) -> f32 {
        if self.missing {
            f32::INFINITY
        } else {
            self.max_abs.unwrap_or(0.0)
        }
    }
}

struct MomentsDiffRow {
    name: String,
    params: u64,
    m_a: Option<f64>,
    m_b: Option<f64>,
    v_a: Option<f64>,
    v_b: Option<f64>,
    differing: u64,
}

impl MomentsDiffRow {
    fn sort_key(&self) -> f64 {
        let dm = (self.m_b.unwrap_or(0.0) - self.m_a.unwrap_or(0.0)).abs();
        let dv = (self.v_b.unwrap_or(0.0) - self.v_a.unwrap_or(0.0)).abs();
        dm + dv
    }
}

struct DiffReport {
    a: PathBuf,
    b: PathBuf,
    note: Option<String>,
    rows: Vec<DiffRow>,
    elements: u64,
    differing: u64,
    max_abs: Option<f32>,
    moments: Option<Vec<MomentsDiffRow>>,
    momentum: Option<MomentumDiff>,
    moments_problem: Option<String>,
}

impl DiffReport {
    fn moments_identical(&self) -> bool {
        let rows_identical = self
            .moments
            .as_ref()
            .map(|rows| rows.iter().all(|row| row.differing == 0))
            .unwrap_or(true);
        let momentum_identical = self
            .momentum
            .as_ref()
            .map(|momentum| momentum.differing == 0)
            .unwrap_or(true);
        rows_identical && momentum_identical
    }

    fn verdict(&self) -> &'static str {
        if self.differing == 0 && self.elements > 0 && self.moments_identical() {
            "identical"
        } else {
            "changed"
        }
    }
}

fn run_diff(
    first: &Facts,
    first_shape: Option<&ShapeInfo>,
    other_path: &Path,
    args: &InspectArgs,
) -> Result<()> {
    let second = Facts::read(other_path)?;
    let second_sidecar = read_sidecar(other_path)?;
    let second_shape = resolve_shape(&second, second_sidecar.as_ref(), args.config.as_deref())?;

    let same_shape = match (first_shape, second_shape.as_ref()) {
        (Some(a), Some(b)) => {
            a.layout.vocab_size == b.layout.vocab_size
                && a.layout.hidden_dim == b.layout.hidden_dim
                && a.layout.intermediate_dim == b.layout.intermediate_dim
                && a.layout.num_layers == b.layout.num_layers
        }
        _ => false,
    };
    let (layout, note) = match (first_shape, second_shape.as_ref()) {
        (Some(_), Some(_)) if !same_shape => (
            None,
            Some("the two files declare different model shapes: compared as one stream".to_string()),
        ),
        (Some(a), Some(_)) => (Some(a.layout.clone()), None),
        (Some(a), None) => (
            Some(a.layout.clone()),
            Some("the second file has no manifest: its shape is taken from the first".to_string()),
        ),
        (None, Some(b)) => (
            Some(b.layout.clone()),
            Some("the first file has no manifest: its shape is taken from the second".to_string()),
        ),
        (None, None) => (
            None,
            Some("neither file declares a shape: compared as one stream".to_string()),
        ),
    };

    let mut a = Stream::open(&first.path, 0)?;
    let mut b = Stream::open(&second.path, 0)?;
    let mut buf_a = chunk();
    let mut buf_b = chunk();
    let mut rows = Vec::new();
    let (mut elements, mut differing, mut max_abs) = (0u64, 0u64, 0.0f32);

    match &layout {
        Some(layout) => {
            for slot in layout.weights() {
                let need = (slot.elements as u64).saturating_mul(4);
                if first.bytes.saturating_sub(a.offset()) < need
                    || second.bytes.saturating_sub(b.offset()) < need
                {
                    // Nothing to compare, but the tensor is in one file and not the other, so
                    // it has to weigh in the totals or the verdict would read "unchanged".
                    elements += slot.elements as u64;
                    differing += slot.elements as u64;
                    max_abs = f32::INFINITY;
                    rows.push(DiffRow {
                        name: slot.name,
                        params: slot.elements as u64,
                        max_abs: None,
                        mean_abs: 0.0,
                        cosine: None,
                        differing: slot.elements as u64,
                        missing: true,
                    });
                    break;
                }
                let mut stats_a = Stats::new();
                let mut stats_b = Stats::new();
                let mut delta = DeltaStats::new();
                read_pair(
                    &mut a,
                    &mut b,
                    slot.elements * 4,
                    chunk_bytes(&mut buf_a),
                    chunk_bytes(&mut buf_b),
                    Some(&mut stats_a),
                    Some(&mut stats_b),
                    &mut delta,
                )?;
                elements += delta.elements;
                differing += delta.differing;
                if delta.max_abs.is_finite() {
                    max_abs = max_abs.max(delta.max_abs);
                } else {
                    max_abs = f32::INFINITY;
                }
                rows.push(DiffRow {
                    name: slot.name,
                    params: slot.elements as u64,
                    max_abs: Some(delta.max_abs),
                    mean_abs: delta.mean_abs(),
                    cosine: delta.cosine(),
                    differing: delta.differing,
                    missing: false,
                });
            }
        }
        None => {
            // No shape: the common prefix is all that can honestly be compared.
            let common = first.f32_count.min(second.f32_count);
            let bytes = (common as usize).saturating_mul(4);
            let mut stats_a = Stats::new();
            let mut stats_b = Stats::new();
            let mut delta = DeltaStats::new();
            read_pair(
                &mut a,
                &mut b,
                bytes,
                chunk_bytes(&mut buf_a),
                chunk_bytes(&mut buf_b),
                Some(&mut stats_a),
                Some(&mut stats_b),
                &mut delta,
            )?;
            elements = delta.elements;
            differing = delta.differing
                + first.f32_count.saturating_sub(common)
                + second.f32_count.saturating_sub(common);
            max_abs = delta.max_abs;
            rows.push(DiffRow {
                name: "whole-file".into(),
                params: common,
                max_abs: Some(delta.max_abs),
                mean_abs: delta.mean_abs(),
                cosine: delta.cosine(),
                differing: delta.differing,
                missing: false,
            });
        }
    }

    let mut momentum_diff: Option<MomentumDiff> = None;
    let (moments, moments_problem) = match (&layout, first.moments.as_ref(), second.moments.as_ref()) {
        (Some(layout), Some(left), Some(right)) => {
            let left_check = check_moments(left, layout);
            let right_check = check_moments(right, layout);
            match (
                left_check.ok.then_some(left_check),
                right_check.ok.then_some(right_check),
            ) {
                (Some(left_check), Some(right_check)) => {
                    match diff_moments(left, &left_check, right, &right_check, layout) {
                        Ok((rows, momentum)) => {
                            momentum_diff = momentum;
                            (Some(rows), None)
                        }
                        Err(err) => (None, Some(format!("{err}"))),
                    }
                }
                _ => (
                    None,
                    Some(
                        "one of the optimizer-state files does not match the layout: the moments \
                         were not compared"
                            .to_string(),
                    ),
                ),
            }
        }
        (Some(_), Some(_), None) => (None, Some("the second file has no .opt.bin".to_string())),
        (Some(_), None, Some(_)) => (None, Some("the first file has no .opt.bin".to_string())),
        _ => (None, None),
    };

    let report = DiffReport {
        a: first.path.clone(),
        b: second.path.clone(),
        note,
        rows,
        elements,
        differing,
        max_abs: Some(max_abs),
        moments,
        momentum: momentum_diff,
        moments_problem,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&diff_json(&report))?);
    } else {
        print_diff(&report, args.top);
    }
    Ok(())
}

/// Section B is not sliced per tensor here: it has no per-tensor reading to show, but a
/// momentum that moved is still a difference and the verdict has to know about it.
struct MomentumDiff {
    elements: u64,
    differing: u64,
    max_abs: f32,
}

fn diff_moments(
    left: &MomentsFile,
    left_check: &MomentsCheck,
    right: &MomentsFile,
    right_check: &MomentsCheck,
    layout: &WeightLayout,
) -> Result<(Vec<MomentsDiffRow>, Option<MomentumDiff>)> {
    let mut a = Stream::open(&left.path, left_check.body_offset)?;
    let mut b = Stream::open(&right.path, right_check.body_offset)?;
    let mut buf_a = chunk();
    let mut buf_b = chunk();
    let mut rows = Vec::with_capacity(layout.weights().len());
    for slot in layout.weights() {
        let bytes = slot.elements * 4;
        let mut m_a = Stats::new();
        let mut m_b = Stats::new();
        let mut m_delta = DeltaStats::new();
        read_pair(
            &mut a,
            &mut b,
            bytes,
            chunk_bytes(&mut buf_a),
            chunk_bytes(&mut buf_b),
            Some(&mut m_a),
            Some(&mut m_b),
            &mut m_delta,
        )?;
        let mut v_a = Stats::new();
        let mut v_b = Stats::new();
        let mut v_delta = DeltaStats::new();
        read_pair(
            &mut a,
            &mut b,
            bytes,
            chunk_bytes(&mut buf_a),
            chunk_bytes(&mut buf_b),
            Some(&mut v_a),
            Some(&mut v_b),
            &mut v_delta,
        )?;
        rows.push(MomentsDiffRow {
            name: slot.name,
            params: slot.elements as u64,
            m_a: m_a.rms(),
            m_b: m_b.rms(),
            v_a: v_a.rms(),
            v_b: v_b.rms(),
            differing: m_delta.differing + v_delta.differing,
        });
    }

    // A version 1 stream has no section B; anything with the header does, zeros included.
    if left_check.body_offset == 0 || right_check.body_offset == 0 {
        return Ok((rows, None));
    }
    let momentum_bytes: usize = layout
        .muon()
        .iter()
        .map(|slot| slot.elements)
        .sum::<usize>()
        .saturating_mul(4);
    let mut momentum = DeltaStats::new();
    read_pair(
        &mut a,
        &mut b,
        momentum_bytes,
        chunk_bytes(&mut buf_a),
        chunk_bytes(&mut buf_b),
        None,
        None,
        &mut momentum,
    )?;
    Ok((
        rows,
        Some(MomentumDiff {
            elements: momentum.elements,
            differing: momentum.differing,
            max_abs: momentum.max_abs,
        }),
    ))
}

fn print_diff(report: &DiffReport, top: usize) {
    println!();
    println!("  {}", "Checkpoint diff".cyan().bold());
    println!("  {}", "─".repeat(RULE).dimmed());
    row("A", report.a.display());
    row("B", report.b.display());
    if let Some(note) = &report.note {
        row("Note", note.dimmed().to_string());
    }
    let changed = report.rows.iter().filter(|row| row.differing > 0).count();
    let mut verdict = format!(
        "{}: {changed} of {} tensors differ, {} of {} values, max|Δ| {}",
        report.verdict(),
        report.rows.len(),
        thousands(report.differing),
        thousands(report.elements),
        report.max_abs.map(sci_delta).unwrap_or_else(|| "-".into())
    );
    if report.differing == 0 && !report.moments_identical() {
        verdict.push_str("; the optimizer state differs");
    }
    row("Verdict", verdict);

    let mut rows: Vec<&DiffRow> = report.rows.iter().collect();
    rows.sort_by(|p, q| q.sort_key().total_cmp(&p.sort_key()));
    let shown = if top == 0 { rows.len() } else { top.min(rows.len()) };
    println!(
        "{}",
        format!(
            "  {:<16}{:>10}{:>11}{:>10}{:>9}{:>11}",
            "tensor", "params", "max|Δ|", "mean|Δ|", "cosine", "differing"
        )
        .dimmed()
    );
    for row in rows.iter().take(shown) {
        let max_abs = if row.missing {
            "missing".red().to_string()
        } else {
            sci_delta(row.max_abs.unwrap_or(f32::NAN))
        };
        let cosine = match row.cosine {
            Some(value) if value.is_finite() => format!("{value:.6}"),
            _ => "-".to_string(),
        };
        println!(
            "  {:<16}{:>10}{:>11}{:>10}{:>9}{:>11}",
            row.name,
            thousands(row.params),
            max_abs,
            sci(Some(row.mean_abs).filter(|v| v.is_finite())),
            cosine,
            thousands(row.differing)
        );
    }
    if shown < rows.len() {
        println!(
            "  {}",
            format!(
                "{} more row(s) hidden by --top {}",
                rows.len() - shown,
                top
            )
            .dimmed()
        );
    }

    match (&report.moments, &report.moments_problem) {
        (Some(rows), _) => {
            println!();
            println!("  {}", "Moments".cyan().bold());
            println!("  {}", "─".repeat(RULE).dimmed());
            let changed = rows.iter().filter(|row| row.differing > 0).count();
            row(
                "Verdict",
                if changed == 0 {
                    "identical (m, v and momentum)"
                } else {
                    "changed (m, v or momentum)"
                },
            );
            let mut sorted: Vec<&MomentsDiffRow> = rows.iter().collect();
            sorted.sort_by(|p, q| q.sort_key().total_cmp(&p.sort_key()));
            let shown = if top == 0 { sorted.len() } else { top.min(sorted.len()) };
            println!(
                "{}",
                format!(
                    "  {:<16}{:>10}{:>9}{:>9}{:>9}{:>9}{:>11}",
                    "tensor", "params", "m a", "m b", "v a", "v b", "differing"
                )
                .dimmed()
            );
            for row in sorted.iter().take(shown) {
                println!(
                    "  {:<16}{:>10}{:>9}{:>9}{:>9}{:>9}{:>11}",
                    row.name,
                    thousands(row.params),
                    sci(row.m_a),
                    sci(row.m_b),
                    sci(row.v_a),
                    sci(row.v_b),
                    thousands(row.differing)
                );
            }
            if shown < sorted.len() {
                println!(
                    "  {}",
                    format!("{} more row(s) hidden by --top {}", sorted.len() - shown, top)
                        .dimmed()
                );
            }
            match &report.momentum {
                Some(momentum) => row(
                    "Section B",
                    format!(
                        "{} Muon momentum value(s), {} differ, max|Δ| {}",
                        thousands(momentum.elements),
                        thousands(momentum.differing),
                        sci_delta(momentum.max_abs)
                    ),
                ),
                None => row(
                    "Section B",
                    "absent (version 1 stream): no Muon momentum to compare"
                        .dimmed()
                        .to_string(),
                ),
            }
        }
        (None, Some(problem)) => {
            println!();
            row("Moments", problem.yellow().to_string());
        }
        (None, None) => {}
    }
    println!();
}

fn diff_json(report: &DiffReport) -> serde_json::Value {
    let rows: Vec<serde_json::Value> = report
        .rows
        .iter()
        .map(|row| {
            serde_json::json!({
                "name": row.name,
                "params": row.params,
                "max_abs": finite_json(row.max_abs.map(f64::from)),
                "mean_abs": finite_json(Some(row.mean_abs)),
                "cosine": finite_json(row.cosine),
                "differing": row.differing,
                "missing": row.missing,
            })
        })
        .collect();
    let moments = report.moments.as_ref().map(|rows| {
        rows.iter()
            .map(|row| {
                serde_json::json!({
                    "name": row.name,
                    "params": row.params,
                    "m_rms_a": finite_json(row.m_a),
                    "m_rms_b": finite_json(row.m_b),
                    "v_rms_a": finite_json(row.v_a),
                    "v_rms_b": finite_json(row.v_b),
                    "differing": row.differing,
                })
            })
            .collect::<Vec<_>>()
    });
    serde_json::json!({
        "a": report.a.to_string_lossy(),
        "b": report.b.to_string_lossy(),
        "verdict": report.verdict(),
        "note": report.note,
        "elements": report.elements,
        "differing": report.differing,
        "max_abs": finite_json(report.max_abs.map(f64::from)),
        "tensors": rows,
        "moments": moments,
        "momentum": report.momentum.as_ref().map(|momentum| serde_json::json!({
            "elements": momentum.elements,
            "differing": momentum.differing,
            "max_abs": finite_json(Some(f64::from(momentum.max_abs))),
        })),
        "moments_identical": report.moments_identical(),
        "moments_problem": report.moments_problem,
    })
}

pub fn run_inspect(args: &InspectArgs) -> Result<()> {
    // The positional is the documented form; --checkpoint exists for callers that build a
    // command line from a config and would otherwise have to special-case the first token.
    let path = args
        .checkpoint
        .clone()
        .or_else(|| args.checkpoint_flag.clone())
        .ok_or_else(|| {
            anyhow::anyhow!("inspect needs a checkpoint: `inspect <file>` or `inspect --checkpoint <file>`")
        })?;

    let facts = Facts::read(&path)?;
    let sidecar = read_sidecar(&path)?;
    let shape = resolve_shape(&facts, sidecar.as_ref(), args.config.as_deref())?;

    if let Some(other) = args.diff.as_deref() {
        return run_diff(&facts, shape.as_ref(), other, args);
    }

    let report = build_report(facts, sidecar, shape, args.fast)?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report_json(&report))?);
    } else {
        print_report(&report);
    }

    if !report.health.ok {
        // The table is already on screen; a health failure is a distinct exit code so a script
        // can tell a broken checkpoint from a bad command line.
        std::io::stdout().flush().ok();
        std::process::exit(2);
    }
    Ok(())
}
