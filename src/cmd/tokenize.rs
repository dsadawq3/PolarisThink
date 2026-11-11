//! `tokenize`: turn a UTF-8 text file into the little-endian u32 corpus a run trains on.
//!
//! The encoding is the same call the trainer makes when it is handed a text corpus, so a file
//! produced here and one produced by `--data-file <text>` hold the same ids. The output is a
//! bare stream with no header, which is exactly what `DataLoader::from_binary_file` reads.

use crate::cli::TokenizeArgs;
use crate::data::{BpeTokenizer, ByteTokenizer, Tokenizer};
use anyhow::{bail, Context, Result};
use colored::*;

pub fn run_tokenize(args: &TokenizeArgs) -> Result<()> {
    // The tokenizer decides every id in the file, so an ambiguous command is stopped here
    // rather than resolved by silently preferring one flag.
    if args.byte && args.bpe_assets.is_some() {
        bail!("--byte and --bpe-assets select different vocabularies: pass one of them");
    }

    let text = std::fs::read_to_string(&args.input)
        .with_context(|| format!("reading text file {} (must be UTF-8)", args.input.display()))?;

    let tokenizer = match (args.byte, args.bpe_assets.as_deref()) {
        (true, _) => Tokenizer::Byte(ByteTokenizer::new()),
        (false, Some(path)) => {
            let bpe = BpeTokenizer::from_assets_file(path)
                .with_context(|| format!("loading BPE assets {}", path.display()))?;
            Tokenizer::Bpe(bpe)
        }
        (false, None) => bail!(
            "--bpe-assets is required unless --byte is given: the corpus must be encoded with \
             the vocabulary the run will use"
        ),
    };

    let tokens = tokenizer.encode(&text);

    // Written by hand instead of bytemuck so the stream is explicitly little-endian on every
    // host; the loader reads it that way and every corpus in this repository was written it.
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for token in &tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    std::fs::write(&args.output, &bytes)
        .with_context(|| format!("writing token corpus {}", args.output.display()))?;

    let vocab = tokenizer.vocab_size();
    let outside = tokens.iter().filter(|&&t| t as usize >= vocab).count();

    println!();
    println!("  {} -> {}", args.input.display(), args.output.display());
    println!("  {:<16} {}", "Vocabulary".to_string(), vocab);
    println!("  {:<16} {}", "Tokens".to_string(), tokens.len());
    println!("  {:<16} {}", "Bytes written".to_string(), bytes.len());
    if let Some(max) = tokens.iter().copied().max() {
        println!("  {:<16} {}", "Highest id".to_string(), max);
    }
    if outside > 0 {
        println!(
            "  {} {} token(s) fall outside the vocabulary and the run will refuse this corpus",
            "warning:".yellow(),
            outside
        );
    }
    println!();
    Ok(())
}
