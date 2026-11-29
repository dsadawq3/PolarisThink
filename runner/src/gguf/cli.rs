//! `polaris-run gguf`: dump a GGUF file, optionally dequantise one tensor.
//!
//! Hand-rolled argument parsing: three flags do not justify a dependency, and a clear error on a
//! stray argument is better than a parser that silently ignores it.

use super::{GgufFile, TensorStats};
use anyhow::{anyhow, bail, Result};
use std::path::Path;

const USAGE: &str = "\
usage: polaris-run gguf --model <path> [--json] [--tensor <name>]

  --model <path>   the .gguf file to read
  --json           print the dump as one JSON object instead of the table
  --tensor <name>  also dequantise this tensor and print count/min/max/mean/first 8
  -h, --help       this text
";

pub fn run(args: &[String]) -> Result<()> {
    let mut model: Option<String> = None;
    let mut as_json = false;
    let mut tensor: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                i += 1;
                model = Some(
                    args.get(i)
                        .ok_or_else(|| anyhow!("--model needs a path"))?
                        .clone(),
                );
            }
            "--json" => as_json = true,
            "--tensor" | "-t" => {
                i += 1;
                tensor = Some(
                    args.get(i)
                        .ok_or_else(|| anyhow!("--tensor needs a tensor name"))?
                        .clone(),
                );
            }
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(());
            }
            other => bail!("unknown argument {other:?} for `gguf`\n\n{USAGE}"),
        }
        i += 1;
    }

    let model = model.ok_or_else(|| anyhow!("missing --model <path>\n\n{USAGE}"))?;
    if !Path::new(&model).is_file() {
        bail!("{model} is not a file");
    }

    let file = GgufFile::open(&model)?;

    let stats: Option<TensorStats> = match tensor.as_deref() {
        Some(name) => Some(file.tensor_stats(name)?),
        None => None,
    };

    let text = if as_json {
        file.dump_json(&model, stats.as_ref())?
    } else {
        file.dump_human(&model, stats.as_ref())?
    };
    print!("{text}");
    Ok(())
}
