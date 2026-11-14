//! `corpus`: turn a stack of text files into one cleaned training corpus, and the numbers that
//! say the cleaning worked.
//!
//! The existing corpora were assembled by concatenation: a novel written twice for "horror
//! weighting", a library dump that already contained the individual books next to them, page
//! numbers, Lib.ru headers, tables of contents. A model trained on that learns the shape of the
//! noise as well as the language, and the duplicated passages let it score by retrieval. The
//! measured symptom is the one this command exists to move: on `data_train_lit2048.bin` only
//! 8.1M of 8.75M hashed 8-token contexts are distinct, and only 31.4% of the held-out windows
//! have a context the training stream never saw.
//!
//! # The pipeline, in order
//!
//! 1. Every input is read once to count normalised lines, and the raw text is fed through the
//!    16-word shingle counter. That first pass is what the "before" number is computed on.
//! 2. A file is cleaned in a second pass: normalise, drop lines that carry no prose, merge the
//!    surviving consecutive lines into paragraphs, drop paragraphs that are too short, too long,
//!    not Russian or mostly punctuation-and-digits, then deduplicate by 9-word shingles.
//! 3. Paragraphs are written out separated by one blank line, in sorted path order, so two runs
//!    over the same tree produce the same bytes.
//!
//! # Why shingles, and why paragraphs first
//!
//! A duplicate edition is not line-identical: the OCR pass of the same book splits a sentence
//! somewhere else. Comparing lines misses it. Comparing 9-word shingles finds it, because any
//! 300-character stretch of the same book still contains dozens of identical word runs. The test
//! needs a paragraph, not a line: a wrapped line of 60 characters yields two shingles and the
//! 80% rule fires on noise. Merging first is what makes the test mean "this passage was already
//! in the corpus" instead of "this line happens to repeat a phrase".
//!
//! # What the report has to prove
//!
//! `distinct_16_shingles` before and after is the acceptance criterion. Cleaning that removes
//! junk but keeps every duplicate book moves the token count and nothing else; a higher distinct
//! share is the only number that says repetition went down. It is measured over the whole input
//! and over the largest single file, because one repeated novel can dominate the global number
//! while the rest of the tree is fine.

use crate::cli::CorpusArgs;
use anyhow::{bail, Context, Result};
use colored::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// A paragraph shorter than this is a title page, a chapter number or the tail of a page break.
const MIN_PARAGRAPH_CHARS: usize = 200;

/// The cap that makes a "paragraph" of a book whose blank lines were stripped usable. Lib.ru
/// dumps and the old `download_clean_library.py` output kept one line per wrapped line and lost
/// every empty line, so a whole novel arrives as one run of text; the cap splits it at the last
/// line that fits instead of dropping it as one oversized paragraph.
const MAX_PARAGRAPH_CHARS: usize = 4000;

/// Words per shingle for the duplicate test. Nine words is roughly one sentence: long enough
/// that a shared phrase of the language is not a hit, short enough that a re-OCR'd paragraph
/// still shares a dozen of them.
const DEDUP_SHINGLE_WORDS: usize = 9;

/// Words per shingle for the report. Sixteen is the length at which "seen before" means a
/// memorisable passage rather than a common construction.
const REPORT_SHINGLE_WORDS: usize = 16;

/// A paragraph is a duplicate when strictly more than this share of its shingles was seen.
const DEDUP_PERCENT: usize = 80;

/// A line that occurs more often than this is a running header or a footer, not prose.
const REPEAT_LINE_LIMIT: u32 = 20;

/// Letters below this share of the visible characters means the line is a table, a formula or a
/// broken encoding rather than a sentence.
const MIN_LETTER_SHARE: f64 = 0.60;

/// Longest line that can still be an ordinary body line; above it an all-caps line is a header.
const CAPS_HEADER_CHARS: usize = 60;

pub fn run_corpus(args: &CorpusArgs) -> Result<()> {
    let started = Instant::now();
    let inputs = collect_inputs(&args.input)?;
    if inputs.is_empty() {
        bail!(
            "no input text found: {} did not contain a .txt file",
            args.input.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
        );
    }

    // The largest file by bytes gets its own before/after pair. It is chosen before any reading
    // so the first pass can keep its shingles aside while it still has them.
    let sizes: Vec<u64> = inputs
        .iter()
        .map(|path| fs::metadata(path).map(|m| m.len()).unwrap_or(0))
        .collect();
    let largest = sizes
        .iter()
        .enumerate()
        .max_by_key(|(_, &bytes)| bytes)
        .map(|(index, _)| index);

    // Pass 1: line frequencies for the repeated-line filter, and the "before" shingle stream.
    let mut line_counts: HashMap<u64, u32> = HashMap::new();
    let mut before_all: Vec<u64> = Vec::new();
    let mut before_largest: Vec<u64> = Vec::new();
    let mut invalid_utf8 = Vec::new();

    for (index, path) in inputs.iter().enumerate() {
        let (text, valid) = read_text(path)?;
        if !valid {
            invalid_utf8.push(path.display().to_string());
        }
        for line in text.lines() {
            let normalized = normalize_line(line);
            if normalized.is_empty() {
                continue;
            }
            *line_counts.entry(fnv1a(normalized.as_bytes())).or_insert(0) += 1;
        }
        let shingles = shingle_hashes(&text, REPORT_SHINGLE_WORDS);
        if Some(index) == largest {
            before_largest = shingles.clone();
        }
        before_all.extend(shingles);
    }

    // Lines above the limit are dropped everywhere, and the report separates the two facts a
    // reader needs: how much was removed (occurrences) and how many distinct strings that was.
    let repeated: HashSet<u64> = line_counts
        .iter()
        .filter(|(_, &count)| count > REPEAT_LINE_LIMIT)
        .map(|(&hash, _)| hash)
        .collect();
    let repeated_occurrences: usize = line_counts
        .iter()
        .filter(|(_, &count)| count > REPEAT_LINE_LIMIT)
        .map(|(_, &count)| count as usize)
        .sum();

    let mut cleaner = Cleaner {
        filters: FilterCounts {
            repeated_distinct_lines: repeated.len(),
            repeated_line_occurrences: repeated_occurrences,
            ..FilterCounts::default()
        },
        seen_shingles: HashSet::new(),
        largest_text: String::new(),
        largest,
        kept: 0,
        dropped: 0,
    };
    let mut per_file: Vec<InputReport> = Vec::with_capacity(inputs.len());

    if let Some(dir) = args.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir)
            .with_context(|| format!("creating output directory {}", dir.display()))?;
    }
    let file = File::create(&args.out)
        .with_context(|| format!("creating output {}", args.out.display()))?;
    let mut out = BufWriter::with_capacity(1 << 20, file);
    let mut written = 0usize;

    // Pass 2: filter, merge, deduplicate, write. The order of the files decides which copy of a
    // duplicated passage survives, and it is the sorted order, not the order of the flags.
    for (index, path) in inputs.iter().enumerate() {
        let (text, _) = read_text(path)?;
        let mut file_report = InputReport {
            path: path.display().to_string(),
            bytes: sizes[index],
            paragraphs: 0,
            filtered_lines: 0,
        };
        let mut block = String::new();
        let kept_before_file = cleaner.kept;

        for line in text.lines() {
            let normalized = normalize_line(line);
            if normalized.is_empty() {
                emit(&mut block, &mut cleaner, index, &mut out, &mut written)?;
                continue;
            }
            if drop_line(&normalized, &repeated, &mut cleaner.filters) {
                file_report.filtered_lines += 1;
                continue;
            }
            let chars = normalized.chars().count();
            if chars > MAX_PARAGRAPH_CHARS {
                // A physical line longer than a whole paragraph is a paragraph that lost its
                // breaks (the old HTML strip did that). It is cut into paragraph-sized pieces
                // at word boundaries instead of being thrown away: the text is real, only the
                // layout is gone.
                emit(&mut block, &mut cleaner, index, &mut out, &mut written)?;
                for piece in split_long_line(&normalized, MAX_PARAGRAPH_CHARS) {
                    block.push_str(piece);
                    emit(&mut block, &mut cleaner, index, &mut out, &mut written)?;
                }
                continue;
            }
            if !block.is_empty() && block.chars().count() + 1 + chars > MAX_PARAGRAPH_CHARS {
                emit(&mut block, &mut cleaner, index, &mut out, &mut written)?;
            }
            if !block.is_empty() {
                block.push(' ');
            }
            block.push_str(&normalized);
        }
        emit(&mut block, &mut cleaner, index, &mut out, &mut written)?;
        file_report.paragraphs = cleaner.kept - kept_before_file;
        per_file.push(file_report);
    }
    out.write_all(b"\n")?;
    out.flush().context("flushing the cleaned corpus")?;
    drop(out);

    let output_bytes = fs::metadata(&args.out)
        .with_context(|| format!("reading the size of {}", args.out.display()))?
        .len();

    // The "after" numbers are measured on the written text, read back, so the number in the
    // report is the number anyone gets by counting 16-word shingles of the output file. The
    // "before" number is the same count over each raw input, with the window reset at the file
    // boundary: a shingle that spans two unrelated books is not a repeated passage.
    let written_text = fs::read_to_string(&args.out)
        .with_context(|| format!("reading back {}", args.out.display()))?;
    let before = shingle_stats(before_all);
    let after = shingle_stats(shingle_hashes(&written_text, REPORT_SHINGLE_WORDS));
    drop(written_text);
    let largest_report = largest.map(|index| LargestInput {
        path: inputs[index].display().to_string(),
        bytes: sizes[index],
        before: shingle_stats(before_largest),
        after: shingle_stats(shingle_hashes(&cleaner.largest_text, REPORT_SHINGLE_WORDS)),
    });

    let report = CorpusReport {
        files: inputs.len(),
        input_bytes: sizes.iter().sum(),
        output_bytes,
        input_paragraphs_kept: cleaner.kept,
        input_paragraphs_dropped: cleaner.dropped,
        distinct_16_shingles: ShingleReport { before, after },
        largest_input: largest_report,
        filters: cleaner.filters,
        inputs: per_file,
        invalid_utf8,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    };

    if let Some(dir) = args.report.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir)
            .with_context(|| format!("creating report directory {}", dir.display()))?;
    }
    let mut json = serde_json::to_string_pretty(&report).context("serializing the report")?;
    json.push('\n');
    fs::write(&args.report, json)
        .with_context(|| format!("writing report {}", args.report.display()))?;

    print_report(&report, &args.out, &args.report);
    Ok(())
}

/// Cut a line that is longer than a paragraph into pieces of at most `max` characters, at the
/// last space before the limit. A piece that has no space at all is cut at the character limit:
/// there is nothing better to do with a 10 KB token.
fn split_long_line(line: &str, max: usize) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut start = 0usize;
    while start < line.len() {
        let rest = &line[start..];
        if rest.chars().count() <= max {
            pieces.push(rest);
            break;
        }
        let limit = start
            + rest
                .char_indices()
                .nth(max)
                .map(|(offset, _)| offset)
                .unwrap_or(rest.len());
        let cut = line[start..limit]
            .rfind(' ')
            .map(|offset| start + offset)
            .filter(|&offset| offset > start + max / 2)
            .unwrap_or(limit);
        pieces.push(line[start..cut].trim_end());
        start = cut;
        while start < line.len() && line.as_bytes()[start] == b' ' {
            start += 1;
        }
    }
    pieces
}

/// Flush the merged block into the cleaner, then into the file. An empty block is a no-op, so
/// the callers can call it on every blank line without testing.
fn emit(
    block: &mut String,
    cleaner: &mut Cleaner,
    file_index: usize,
    out: &mut BufWriter<File>,
    written: &mut usize,
) -> Result<()> {
    if block.is_empty() {
        return Ok(());
    }
    let paragraph = std::mem::take(block);
    if keep_paragraph(&paragraph, &mut cleaner.filters, &mut cleaner.seen_shingles).is_none() {
        cleaner.dropped += 1;
        return Ok(());
    }
    if *written > 0 {
        out.write_all(b"\n\n")?;
    }
    out.write_all(paragraph.as_bytes())?;
    *written += 1;
    cleaner.kept += 1;
    if Some(file_index) == cleaner.largest {
        cleaner.largest_text.push_str(&paragraph);
        cleaner.largest_text.push_str("\n\n");
    }
    Ok(())
}

struct Cleaner {
    filters: FilterCounts,
    seen_shingles: HashSet<u64>,
    /// The kept paragraphs of the largest input, joined exactly as they were written.
    largest_text: String,
    largest: Option<usize>,
    kept: usize,
    dropped: usize,
}

/// Every `.txt` under a directory, recursively, plus files named directly. Sorted by path so
/// the paragraph that survives a duplicate is always the same one.
fn collect_inputs(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for path in paths {
        let meta =
            fs::metadata(path).with_context(|| format!("reading input {}", path.display()))?;
        if meta.is_dir() {
            walk(path, &mut files)?;
        } else {
            files.push(path.clone());
        }
    }
    files.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));
    files.dedup_by(|a, b| a == b);
    Ok(files)
}

fn walk(dir: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<std::io::Result<_>>()
        .with_context(|| format!("listing {}", dir.display()))?;
    entries.sort();
    for path in entries {
        // symlink_metadata does not follow a link, so a link back up the tree cannot loop.
        let kind = fs::symlink_metadata(&path)
            .with_context(|| format!("reading {}", path.display()))?
            .file_type();
        if kind.is_dir() {
            walk(&path, files)?;
        } else if kind.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .map_or(false, |e| e.eq_ignore_ascii_case("txt"))
        {
            files.push(path);
        }
    }
    Ok(())
}

/// The file as text, and whether it decoded as UTF-8 without replacement. A cp1251 dump becomes
/// a sea of `U+FFFD` and is dropped a line at a time by the filters; the report names it so the
/// next run does not silently lose a book.
fn read_text(path: &Path) -> Result<(String, bool)> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let valid = std::str::from_utf8(&bytes).is_ok();
    Ok((String::from_utf8_lossy(&bytes).into_owned(), valid))
}

/// One line brought to the canonical form the filters and the report are defined on.
///
/// `ё` is left alone: folding it to `е` is a spelling decision, and the corpus is supposed to
/// carry the spelling the books used.
fn normalize_line(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let chars: Vec<char> = line.chars().collect();
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        match ch {
            // Spaces that are not a space: NBSP, narrow NBSP, figure space, thin space.
            '\u{00A0}' | '\u{202F}' | '\u{2007}' | '\u{2009}' => out.push(' '),
            // The dash characters the corpus mixes become the Russian em dash.
            '\u{2013}' | '\u{2015}' => out.push('\u{2014}'),
            // German and English quotation marks become the Russian ones; an opening quote is
            // the same character on both sides of a dialogue line.
            '\u{201E}' | '\u{201C}' => out.push('\u{00AB}'),
            '\u{201D}' => out.push('\u{00BB}'),
            // Zero-width characters and the byte-order mark carry nothing.
            '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}' => {}
            '\t' => out.push(' '),
            // Tabs are spacing; everything else in the control block is a printer artefact.
            c if c.is_control() => {}
            '.' => {
                // Three dots are one ellipsis, whichever way the source typed it.
                let mut run = 0;
                while index + run < chars.len() && chars[index + run] == '.' {
                    run += 1;
                }
                if run >= 3 {
                    out.push('\u{2026}');
                    index += run;
                    continue;
                }
                while run > 0 {
                    out.push('.');
                    run -= 1;
                    index += 1;
                }
                continue;
            }
            c => out.push(c),
        }
        index += 1;
    }
    out.trim_end_matches(' ').to_string()
}

/// The line filters, each counted by the report. A line is charged to the first test it fails,
/// so the counts sum to the number of lines dropped and no line is counted twice.
///
/// The two linguistic tests (`fewer than 3 Cyrillic words`, `letters below 60%`) run in
/// `keep_paragraph` on the merged paragraph instead: a 60-character wrapped line of a novel is
/// not a document, and a ratio applied to it drops dialogue and verse while keeping a table that
/// happens to fill one line.
fn drop_line(line: &str, repeated: &HashSet<u64>, filters: &mut FilterCounts) -> bool {
    if repeated.contains(&fnv1a(line.as_bytes())) {
        return true;
    }
    let trimmed = line.trim();
    if !trimmed.is_empty() && trimmed.chars().all(|c| c.is_ascii_digit()) && trimmed.len() <= 4 {
        filters.page_number += 1;
        return true;
    }
    if !trimmed.chars().any(|c| c.is_alphanumeric()) {
        filters.punctuation_only += 1;
        return true;
    }
    if contains_junk_marker(trimmed) {
        filters.junk_marker += 1;
        return true;
    }
    if is_caps_header(trimmed) {
        filters.all_caps_header += 1;
        return true;
    }
    if is_table_of_contents(trimmed) {
        filters.table_of_contents += 1;
        return true;
    }
    false
}

fn contains_junk_marker(line: &str) -> bool {
    // Exact markers rather than a case-insensitive sweep: "OCR" and "ISBN" are upper case in
    // every source that carries them, and a bare `@` inside prose is already rare.
    const MARKERS: [&str; 8] = [
        "OCR",
        "http",
        "www.",
        "ISBN",
        "@",
        "E-mail",
        "Скачано с",
        "Книга предоставлена",
    ];
    MARKERS.iter().any(|marker| line.contains(marker))
}

fn is_caps_header(line: &str) -> bool {
    line.chars().count() > CAPS_HEADER_CHARS
        && line.chars().any(|c| c.is_alphabetic())
        && line
            .chars()
            .filter(|c| c.is_alphabetic())
            .all(|c| c.is_uppercase())
}

/// `Глава вторая .......... 42`, and the same line with an ellipsis character. A dot leader of
/// at least three marks followed by a number at the end of the line is the shape a table of
/// contents takes, and body prose almost never ends that way.
fn is_table_of_contents(line: &str) -> bool {
    let chars: Vec<char> = line.chars().collect();
    let mut end = chars.len();
    while end > 0 && chars[end - 1].is_whitespace() {
        end -= 1;
    }
    let mut cursor = end;
    let mut digits = 0;
    while cursor > 0 && chars[cursor - 1].is_ascii_digit() {
        cursor -= 1;
        digits += 1;
    }
    if digits == 0 || digits > 4 {
        return false;
    }
    while cursor > 0 && chars[cursor - 1].is_whitespace() {
        cursor -= 1;
    }
    let mut leader = 0;
    while cursor > 0
        && (chars[cursor - 1] == '.'
            || chars[cursor - 1] == '\u{2026}'
            || chars[cursor - 1] == '\u{00B7}')
    {
        cursor -= 1;
        leader += 1;
    }
    // An ellipsis is one character standing for three dots, so one of them is already a leader;
    // a single full stop before a number is a sentence, not a table of contents.
    let enough = leader >= 3 || (leader >= 1 && chars[cursor] == '\u{2026}');
    enough && chars[..cursor].iter().any(|c| c.is_alphabetic())
}

/// Paragraph-level decision: length, language, then the shingle test. `None` means the paragraph
/// is dropped; the counters in `filters` say which test fired.
fn keep_paragraph(
    paragraph: &str,
    filters: &mut FilterCounts,
    seen: &mut HashSet<u64>,
) -> Option<()> {
    let chars = paragraph.chars().count();
    if chars < MIN_PARAGRAPH_CHARS {
        filters.too_short += 1;
        return None;
    }
    if chars > MAX_PARAGRAPH_CHARS {
        filters.too_long += 1;
        return None;
    }
    if cyrillic_words(paragraph) < 3 {
        filters.too_few_cyrillic_words += 1;
        return None;
    }
    let visible = paragraph.chars().filter(|c| !c.is_whitespace()).count();
    let letters = paragraph.chars().filter(|c| c.is_alphabetic()).count();
    if visible == 0 || (letters as f64 / visible as f64) < MIN_LETTER_SHARE {
        filters.low_letter_ratio += 1;
        return None;
    }

    let shingles = shingle_hashes(paragraph, DEDUP_SHINGLE_WORDS);
    if !shingles.is_empty() {
        let already = shingles.iter().filter(|hash| seen.contains(hash)).count();
        // Strictly more than 80%: a paragraph that is 80% familiar still carries a fifth of new
        // material, and dropping it would remove the only copy of that material.
        if already * 100 > shingles.len() * DEDUP_PERCENT {
            filters.duplicate_shingles += 1;
            return None;
        }
        for &hash in &shingles {
            seen.insert(hash);
        }
    }
    Some(())
}

fn cyrillic_words(text: &str) -> usize {
    text.split_whitespace()
        .filter(|word| word.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)))
        .count()
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Hashes of every `window`-word run in the text, lowercased and split on anything that is not
/// alphanumeric.
///
/// The running hash is polynomial rather than a re-hash of the window: a 250 MB corpus holds
/// about 35M words, and re-hashing 16 of them per position costs an order of magnitude more
/// than subtracting the word that left and adding the one that arrived. All arithmetic wraps,
/// which is exact modulo 2^64 and therefore deterministic across runs and machines.
fn shingle_hashes(text: &str, window: usize) -> Vec<u64> {
    let mut out = Vec::new();
    if window == 0 {
        return out;
    }
    let mut power = 1u64;
    for _ in 0..window - 1 {
        power = power.wrapping_mul(FNV_PRIME);
    }
    let mut ring: VecDeque<u64> = VecDeque::with_capacity(window);
    let mut running = 0u64;
    let mut word = String::with_capacity(32);

    let push_word = |hash: u64,
                         ring: &mut VecDeque<u64>,
                         running: &mut u64,
                         out: &mut Vec<u64>| {
        if ring.len() == window {
            let leaving = ring.pop_front().unwrap_or(0);
            *running = running.wrapping_sub(leaving.wrapping_mul(power));
        }
        *running = running.wrapping_mul(FNV_PRIME).wrapping_add(hash);
        ring.push_back(hash);
        if ring.len() == window {
            out.push(*running);
        }
    };

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                word.push(lower);
            }
        } else if !word.is_empty() {
            push_word(fnv1a(word.as_bytes()), &mut ring, &mut running, &mut out);
            word.clear();
        }
    }
    if !word.is_empty() {
        push_word(fnv1a(word.as_bytes()), &mut ring, &mut running, &mut out);
    }
    out
}

#[derive(Serialize, Clone, Copy, Default)]
struct ShingleStats {
    shingles: usize,
    distinct: usize,
    distinct_share: f64,
}

fn shingle_stats(mut hashes: Vec<u64>) -> ShingleStats {
    let shingles = hashes.len();
    hashes.sort_unstable();
    hashes.dedup();
    let distinct = hashes.len();
    ShingleStats {
        shingles,
        distinct,
        // Four decimals: the acceptance decision is a direction and a size, not a precision.
        distinct_share: if shingles == 0 {
            0.0
        } else {
            (distinct as f64 / shingles as f64 * 10_000.0).round() / 10_000.0
        },
    }
}

#[derive(Serialize, Default)]
struct FilterCounts {
    too_few_cyrillic_words: usize,
    low_letter_ratio: usize,
    page_number: usize,
    punctuation_only: usize,
    junk_marker: usize,
    all_caps_header: usize,
    table_of_contents: usize,
    repeated_line_occurrences: usize,
    repeated_distinct_lines: usize,
    too_short: usize,
    too_long: usize,
    duplicate_shingles: usize,
}

#[derive(Serialize)]
struct InputReport {
    path: String,
    bytes: u64,
    paragraphs: usize,
    filtered_lines: usize,
}

#[derive(Serialize)]
struct LargestInput {
    path: String,
    bytes: u64,
    before: ShingleStats,
    after: ShingleStats,
}

#[derive(Serialize)]
struct ShingleReport {
    before: ShingleStats,
    after: ShingleStats,
}

#[derive(Serialize)]
struct CorpusReport {
    files: usize,
    input_bytes: u64,
    output_bytes: u64,
    input_paragraphs_kept: usize,
    input_paragraphs_dropped: usize,
    distinct_16_shingles: ShingleReport,
    largest_input: Option<LargestInput>,
    filters: FilterCounts,
    inputs: Vec<InputReport>,
    invalid_utf8: Vec<String>,
    elapsed_seconds: f64,
}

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

fn percent(stats: &ShingleStats) -> String {
    format!("{:.2}%", stats.distinct_share * 100.0)
}

fn print_report(report: &CorpusReport, out: &Path, report_path: &Path) {
    let filters = &report.filters;
    println!();
    println!("  {}", "Corpus preparation".cyan().bold());
    println!("  {}", "─".repeat(78).dimmed());
    println!("  {:<22} {} file(s)", "Input".dimmed(), report.files);
    println!(
        "  {:<22} {} bytes ({:.1} MiB) -> {} bytes ({:.1} MiB)",
        "Volume".dimmed(),
        thousands(report.input_bytes as usize),
        report.input_bytes as f64 / (1024.0 * 1024.0),
        thousands(report.output_bytes as usize),
        report.output_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  {:<22} {} kept, {} dropped",
        "Paragraphs".dimmed(),
        thousands(report.input_paragraphs_kept),
        thousands(report.input_paragraphs_dropped)
    );
    println!("  {:<22} {}", "Output".dimmed(), out.display());
    println!("  {:<22} {}", "Report".dimmed(), report_path.display());
    println!("  {}", "─".repeat(78).dimmed());
    println!("  {}", "Dropped lines".dimmed());
    let row = |name: &str, value: usize| {
        println!("  {:<34} {}", name.dimmed(), thousands(value));
    };
    row("repeated line (header/footer)", filters.repeated_line_occurrences);
    row("  of which distinct lines", filters.repeated_distinct_lines);
    row("page number", filters.page_number);
    row("punctuation only", filters.punctuation_only);
    row("junk marker", filters.junk_marker);
    row("all-caps header", filters.all_caps_header);
    row("table of contents", filters.table_of_contents);
    println!("  {}", "Dropped paragraphs".dimmed());
    row("too short (< 200 chars)", filters.too_short);
    row("too long (> 4000 chars)", filters.too_long);
    row("fewer than 3 Cyrillic words", filters.too_few_cyrillic_words);
    row("letters below 60% of visible", filters.low_letter_ratio);
    row("duplicate by 9-word shingle", filters.duplicate_shingles);
    println!("  {}", "─".repeat(78).dimmed());
    println!(
        "  {:<34} {} of {} ({})",
        "Distinct 16-word shingles, in".dimmed(),
        thousands(report.distinct_16_shingles.before.distinct),
        thousands(report.distinct_16_shingles.before.shingles),
        percent(&report.distinct_16_shingles.before)
    );
    println!(
        "  {:<34} {} of {} ({})",
        "Distinct 16-word shingles, out".dimmed(),
        thousands(report.distinct_16_shingles.after.distinct),
        thousands(report.distinct_16_shingles.after.shingles),
        percent(&report.distinct_16_shingles.after)
    );
    if let Some(largest) = &report.largest_input {
        println!(
            "  {:<34} {} of {} ({})",
            "Largest file, in".dimmed(),
            thousands(largest.before.distinct),
            thousands(largest.before.shingles),
            percent(&largest.before)
        );
        println!(
            "  {:<34} {} of {} ({})",
            "Largest file, out".dimmed(),
            thousands(largest.after.distinct),
            thousands(largest.after.shingles),
            percent(&largest.after)
        );
        println!("  {:<34} {}", "Largest file".dimmed(), largest.path);
    }
    if !report.invalid_utf8.is_empty() {
        println!(
            "  {} {} file(s) were not valid UTF-8 and were read lossily",
            "warning:".yellow(),
            report.invalid_utf8.len()
        );
    }
    println!("  {:<34} {:.1}s", "Elapsed".dimmed(), report.elapsed_seconds);
    println!();
}
