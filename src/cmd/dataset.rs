//! `dataset`: what a pre-tokenized corpus contains, and whether the vocabulary can index it.
//!
//! This answers the two questions that cost a wasted run: is this the `.bin` the log mentions
//! (token count, highest id), and does the vocabulary match (every id inside `vocab_size`).
//! The ids are validated through `DataLoader::validate_tokens`, the same check the trainer
//! runs before it starts, so a corpus that passes here passes there.

use crate::cli::DatasetArgs;
use crate::data::{BpeTokenizer, ByteTokenizer, DataLoader, Tokenizer};
use anyhow::{bail, Context, Result};
use colored::*;
use std::collections::HashMap;

/// `1234567` -> `1,234,567`.
fn thousands(n: usize) -> String {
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

/// One token as text. A whole UTF-8 character (or several) is printed as itself, whitespace and
/// control bytes are escaped, and a token that ends mid-character falls back to hex escapes.
fn render_token(tokenizer: &Tokenizer, id: u32) -> String {
    let mut bytes: Vec<u8> = Vec::with_capacity(4);
    tokenizer.extend_token_bytes(id, &mut bytes);
    if bytes.is_empty() {
        return format!("<special {id}>");
    }
    let mut text = String::with_capacity(bytes.len());
    match std::str::from_utf8(&bytes) {
        Ok(decoded) => {
            for ch in decoded.chars() {
                match ch {
                    '\n' => text.push_str("\\n"),
                    '\r' => text.push_str("\\r"),
                    '\t' => text.push_str("\\t"),
                    '\\' => text.push_str("\\\\"),
                    ' ' => text.push('\u{2423}'),
                    c if c.is_control() => text.push_str(&format!("\\u{{{:04x}}}", c as u32)),
                    c => text.push(c),
                }
            }
        }
        Err(_) => {
            for &b in &bytes {
                match b {
                    0x20..=0x7e => text.push(b as char),
                    _ => text.push_str(&format!("\\x{b:02x}")),
                }
            }
        }
    }
    text
}

pub fn run_dataset(args: &DatasetArgs) -> Result<()> {
    let tokenizer = match args.bpe_assets.as_deref() {
        Some(path) => Tokenizer::Bpe(
            BpeTokenizer::from_assets_file(path)
                .with_context(|| format!("loading BPE assets {}", path.display()))?,
        ),
        None => Tokenizer::Byte(ByteTokenizer::new()),
    };
    let vocab = tokenizer.vocab_size();

    // Batch and window are irrelevant here, but the constructor is also the one place that
    // rejects an empty, misaligned or too-short corpus, so it gets the smallest legal window.
    let loader = DataLoader::from_binary_file(&args.file, 1, 1)
        .with_context(|| format!("opening corpus {}", args.file.display()))?;
    let total = loader.len();
    if let Err(problem) = loader.validate_tokens(vocab) {
        bail!("corpus {} does not fit the tokenizer: {problem}", args.file.display());
    }

    let bytes = std::fs::read(&args.file)
        .with_context(|| format!("reading corpus {}", args.file.display()))?;
    let tokens: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();

    let mut counts: HashMap<u32, usize> = HashMap::with_capacity(vocab.min(total));
    for &token in &tokens {
        *counts.entry(token).or_insert(0) += 1;
    }
    let mut ranking: Vec<(u32, usize)> = counts.into_iter().collect();
    ranking.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));

    let max_id = tokens.iter().copied().max().unwrap_or(0);
    let used = ranking.len();
    let bpe_note = if args.bpe_assets.is_some() {
        ""
    } else {
        " (byte vocabulary; pass --bpe-assets for the BPE one)"
    };

    println!();
    println!("  {}", "Corpus report".cyan().bold());
    println!("  {}", "─".repeat(78).dimmed());
    println!("  {:<16} {}", "File".dimmed(), args.file.display());
    println!(
        "  {:<16} {} bytes ({:.2} MiB)",
        "Size".dimmed(),
        thousands(bytes.len()),
        bytes.len() as f64 / (1024.0 * 1024.0)
    );
    println!("  {:<16} {}", "Tokens".dimmed(), thousands(total));
    println!(
        "  {:<16} {} of {}{}",
        "Unique tokens".dimmed(),
        thousands(used),
        thousands(vocab),
        bpe_note
    );
    println!("  {:<16} {}", "Highest id".dimmed(), max_id);
    println!(
        "  {:<16} every token is inside vocabulary {}",
        "Fits".dimmed(),
        vocab
    );
    println!("  {}", "─".repeat(78).dimmed());

    if args.top == 0 || ranking.is_empty() {
        println!("  (--top 0: no frequency table)");
        println!();
        return Ok(());
    }

    println!(
        "  {:<5} {:>8} {:>12} {:>8}  {}",
        "#".dimmed(),
        "id".dimmed(),
        "count".dimmed(),
        "share".dimmed(),
        "bytes".dimmed()
    );
    for (rank, (id, count)) in ranking.iter().take(args.top).enumerate() {
        println!(
            "  {:<5} {:>8} {:>12} {:>7.2}%  {}",
            rank + 1,
            id,
            thousands(*count),
            *count as f64 / total as f64 * 100.0,
            render_token(&tokenizer, *id)
        );
    }
    if ranking.len() > args.top {
        println!(
            "  {} {} more distinct tokens not shown",
            "...".dimmed(),
            thousands(ranking.len() - args.top)
        );
    }
    println!();
    Ok(())
}
