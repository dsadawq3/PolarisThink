//! `inspect`: what a checkpoint file actually is, without a GPU.
//!
//! The weights are a raw little-endian f32 stream with no header, so the only facts that are
//! certainly true are the ones the file system reports: byte count, float count, and whether
//! a half-written save left trailing bytes. Everything else comes from the sidecar the trainer
//! writes next to it, which is read tolerantly: an older checkpoint has fewer keys, not an
//! error.

use crate::cli::InspectArgs;
use anyhow::{bail, Context, Result};
use colored::*;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Magic and header size of the optimizer-state file (`PLRSOPT1`, u32 tensor count, u32
/// reserved). The body after it is raw f32, so the header is what separates a byte count from
/// a float count.
const MOMENTS_MAGIC: &[u8; 8] = b"PLRSOPT1";
const MOMENTS_HEADER_BYTES: u64 = 16;

/// The `.opt.bin` next to the weights, as far as the file itself tells.
struct OptimizerState {
    path: PathBuf,
    bytes: u64,
    /// Bytes before the first f32: 16 for a header-carrying file, 0 for a bare stream
    body_offset: u64,
    /// Tensor count declared by the header, when there is one
    tensors: Option<u32>,
}

impl OptimizerState {
    fn read(path: PathBuf, bytes: u64) -> Self {
        let mut head = [0u8; MOMENTS_HEADER_BYTES as usize];
        let header = std::fs::File::open(&path)
            .and_then(|mut file| file.read_exact(&mut head).map(|_| head))
            .ok()
            .filter(|head| &head[..8] == MOMENTS_MAGIC);
        match header {
            Some(head) => Self {
                path,
                bytes,
                body_offset: MOMENTS_HEADER_BYTES,
                tensors: Some(u32::from_le_bytes([head[8], head[9], head[10], head[11]])),
            },
            None => Self {
                path,
                bytes,
                body_offset: 0,
                tensors: None,
            },
        }
    }

    fn f32_count(&self) -> u64 {
        self.bytes.saturating_sub(self.body_offset) / 4
    }
}

/// Facts read from the files themselves. The sidecar can be missing, stale or hand-edited;
/// these cannot.
struct FileFacts {
    path: PathBuf,
    bytes: u64,
    f32_count: u64,
    /// Bytes past the last whole f32: a cut-short write, which no run should train on
    trailing: u64,
    optimizer: Option<OptimizerState>,
}

impl FileFacts {
    fn read(path: &Path) -> Result<Self> {
        let meta = std::fs::metadata(path).with_context(|| format!("reading {}", path.display()))?;
        if !meta.is_file() {
            bail!("{} is not a regular file", path.display());
        }
        let bytes = meta.len();
        let optimizer_path = path.with_extension("opt.bin");
        let optimizer = std::fs::metadata(&optimizer_path)
            .ok()
            .filter(|m| m.is_file())
            .map(|m| OptimizerState::read(optimizer_path, m.len()));
        Ok(Self {
            path: path.to_path_buf(),
            bytes,
            f32_count: bytes / 4,
            trailing: bytes % 4,
            optimizer,
        })
    }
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

/// The sidecar keys this build knows, in the order the table prints them. `parameters` is the
/// model's parameter count; the file also carries the depth-mixing scalars after them.
fn print_sidecar(meta: &serde_json::Value, facts: &FileFacts) {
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
        // The .bin holds the parameters plus the L x L depth-mixing scalars, padded to vec4.
        // Comparing against that sum is what catches a sidecar that belongs to another file.
        if let Some(layers) = meta
            .get("model_config")
            .and_then(|c| number(c, "num_layers"))
        {
            let alpha = (layers * layers).div_ceil(4) * 4;
            let expected = v + alpha;
            if expected == facts.f32_count {
                row(
                    "Layout",
                    format!("{} f32 = {} parameters + {} alpha", thousands(expected), thousands(v), thousands(alpha)),
                );
            } else {
                row(
                    "Layout",
                    format!(
                        "{} f32 in the file, {} implied by the sidecar ({} parameters + {} alpha): \
                         the sidecar describes a different checkpoint",
                        thousands(facts.f32_count),
                        thousands(expected),
                        thousands(v),
                        thousands(alpha)
                    )
                    .yellow(),
                );
            }
        }
    }
    if let Some(v) = loss {
        row("Loss", format!("{v:.5}"));
    }
    if let Some(v) = vram {
        row("VRAM at save", format!("{v:.1} MB"));
    }
    if let Some(v) = has_optimizer_state {
        let file_state = facts.optimizer.is_some();
        let value = if v == file_state {
            v.to_string().normal()
        } else {
            format!("{v} (sidecar) but the .opt.bin is {}", if file_state { "present" } else { "missing" })
                .yellow()
        };
        row("Optimizer state", value);
    }
}

/// `model_config` as one line: the five numbers a checkpoint cannot be loaded without.
fn print_model_config(meta: &serde_json::Value) {
    let Some(c) = meta.get("model_config") else {
        return;
    };
    let num = |key: &str| number(c, key).map(|v| v.to_string()).unwrap_or_else(|| "?".into());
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

fn print_table(facts: &FileFacts, sidecar: Option<&serde_json::Value>) {
    println!();
    println!("  {}", "Checkpoint inspection".cyan().bold());
    println!("  {}", "─".repeat(78).dimmed());
    row("File", facts.path.display());
    row(
        "Weights",
        format!("{} bytes ({:.2} MiB)", thousands(facts.bytes), mib(facts.bytes)),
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
    match facts.optimizer.as_ref() {
        Some(state) => {
            let tensors = state
                .tensors
                .map(|t| format!(", {t} tensors"))
                .unwrap_or_else(|| ", no header (version 1 stream)".to_string());
            row(
                "Moments",
                format!(
                    "{} ({} bytes, {} f32{})",
                    state.path.display(),
                    thousands(state.bytes),
                    thousands(state.f32_count()),
                    tensors
                ),
            );
        }
        None => row("Moments", "no .opt.bin next to the weights".dimmed().to_string()),
    }

    match sidecar {
        Some(meta) => {
            println!("  {}", "─".repeat(78).dimmed());
            row("Sidecar", sidecar_path(&facts.path).display());
            print_sidecar(meta, facts);
            print_model_config(meta);
        }
        None => {
            println!("  {}", "─".repeat(78).dimmed());
            row(
                "Sidecar",
                format!("{} (missing: written by the trainer on save)", sidecar_path(&facts.path).display())
                    .yellow(),
            );
        }
    }
    println!();
}

fn print_json(facts: &FileFacts, sidecar: Option<serde_json::Value>) -> Result<()> {
    let sidecar_present = sidecar.is_some();
    let mut merged = sidecar.unwrap_or_else(|| serde_json::json!({}));
    let object = merged
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("checkpoint sidecar is not a JSON object"))?;

    object.insert("file".into(), serde_json::json!(facts.path.to_string_lossy()));
    object.insert("bytes".into(), serde_json::json!(facts.bytes));
    object.insert("f32_count".into(), serde_json::json!(facts.f32_count));
    object.insert("trailing_bytes".into(), serde_json::json!(facts.trailing));
    object.insert("sidecar_present".into(), serde_json::json!(sidecar_present));
    object.insert(
        "optimizer_state".into(),
        match facts.optimizer.as_ref() {
            Some(state) => serde_json::json!({
                "file": state.path.to_string_lossy(),
                "bytes": state.bytes,
                "f32_count": state.f32_count(),
                "tensors": state.tensors,
            }),
            None => serde_json::Value::Null,
        },
    );

    println!("{}", serde_json::to_string_pretty(&merged)?);
    Ok(())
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

    let facts = FileFacts::read(&path)?;
    let sidecar = read_sidecar(&path)?;

    if args.json {
        print_json(&facts, sidecar)
    } else {
        print_table(&facts, sidecar.as_ref());
        Ok(())
    }
}
