//! The model's own tokenizer, built from the vocabulary recorded inside the GGUF file.
//!
//! No external tokenizer library: a `tokenizer.json` next to the weights is a second thing that
//! can be wrong or missing, and the file already carries the tokens, their scores and their
//! types. What it does not carry is the merge algorithm, which follows from `model` in metadata.

// SentencePiece (llama), BPE (gpt2-style) and WordPiece land here as their families are needed.
