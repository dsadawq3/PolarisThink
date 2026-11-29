//! Polaris Runner: GGUF inference on legacy AMD cards through Vulkan compute.
//!
//! The training engine answers "how do I train a model on an RX 580". This binary answers the
//! other half of the question: "how do I run someone else's model on it", from a `.gguf` file,
//! without ROCm, without CUDA and without dragging in a second compiler stack.
//!
//! The layering is deliberate and each layer is testable on its own:
//!
//! | layer | module | what it knows about |
//! |---|---|---|
//! | file format | `gguf` | GGUF v2/v3, metadata, tensor table, tensor types, dequantisation |
//! | model shape | `arch` | one architecture's config read out of metadata, and its graph order |
//! | device | `gpu` | adapter, buffers, dispatch helpers, the WGSL kernel set |
//! | session | `session` | the KV cache, prefill, one-token decode, sampling |
//! | text | `tokenizer` | the model's own vocabulary, exactly as recorded in the file |
//!
//! Nothing here shares code with the trainer: a wrong assumption in a training kernel must not
//! leak into inference through a copied-and-pasted helper. The two binaries are allowed to
//! disagree, and the reference in `reference/` is what settles who is right.

mod arch;
mod dtype;
mod gguf;
mod gpu;
mod session;
mod tokenizer;

use anyhow::{bail, Result};

const USAGE: &str = "\
polaris-run: GGUF inference on legacy AMD cards (RX 580 / Polaris) through Vulkan compute

usage:
  polaris-run gguf --model <path> [--json] [--tensor <name>]

commands:
  gguf    parse a .gguf file and dump its header, metadata and tensor table

run `polaris-run gguf --help` for the options of the dump command.
";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("gguf") => gguf::cli::run(&args[1..]),
        Some("-h") | Some("--help") | Some("help") | None => {
            print!("{USAGE}");
            Ok(())
        }
        Some(other) => bail!("unknown command {other:?}\n\n{USAGE}"),
    }
}
