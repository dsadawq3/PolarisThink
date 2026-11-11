use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

#[derive(Clone)]
pub struct BpeTokenizer {
    pub vocab_size: usize,
    pub bos_token: u32,
    pub eos_token: u32,
    pub byte_to_id: [u32; 256],
    pub merge_rules: HashMap<(u32, u32), (u32, u32)>, // (id_a, id_b) -> (rank, new_id)
    pub id_to_bytes: Vec<Vec<u8>>,
}

#[derive(serde::Deserialize)]
struct BpeAssetsJson {
    vocab_size: usize,
    bos_token: u32,
    eos_token: u32,
    byte_to_id: Vec<u32>,
    merges: Vec<(u32, u32, u32, u32)>,
    id_to_bytes: Vec<Vec<u8>>,
}

impl BpeTokenizer {
    pub fn from_assets_file<P: AsRef<Path>>(path: P) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let assets: BpeAssetsJson = serde_json::from_str(&content)?;

        let mut byte_to_id = [0u32; 256];
        for (i, &id) in assets.byte_to_id.iter().enumerate().take(256) {
            byte_to_id[i] = id;
        }

        let mut merge_rules = HashMap::with_capacity(assets.merges.len());
        for (id_a, id_b, rank, new_id) in assets.merges {
            merge_rules.insert((id_a, id_b), (rank, new_id));
        }

        Ok(Self {
            vocab_size: assets.vocab_size,
            bos_token: assets.bos_token,
            eos_token: assets.eos_token,
            byte_to_id,
            merge_rules,
            id_to_bytes: assets.id_to_bytes,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut tokens: Vec<u32> = text
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_id[b as usize])
            .collect();

        while tokens.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = None;
            let mut best_new_id = None;

            for i in 0..tokens.len() - 1 {
                let pair = (tokens[i], tokens[i + 1]);
                if let Some(&(rank, new_id)) = self.merge_rules.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                        best_new_id = Some(new_id);
                    }
                }
            }

            if let (Some(idx), Some(new_id)) = (best_idx, best_new_id) {
                tokens.splice(idx..=idx + 1, std::iter::once(new_id));
            } else {
                break;
            }
        }

        tokens
    }

    pub fn encode_prompt(&self, text: &str) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(text.len() / 2 + 1);
        tokens.push(self.bos_token);
        tokens.extend(self.encode(text));
        tokens
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 3);
        for &id in tokens {
            if (id as usize) < self.id_to_bytes.len() {
                bytes.extend_from_slice(&self.id_to_bytes[id as usize]);
            }
        }
        String::from_utf8_lossy(&bytes).to_string()
    }
}

/// The tokenizer a checkpoint was trained with. Both variants expose the same surface, so
/// the trainer can encode prompts for the critic probe without knowing which one it has.
#[derive(Clone)]
pub enum Tokenizer {
    Byte(ByteTokenizer),
    Bpe(BpeTokenizer),
}

impl Tokenizer {
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Byte(t) => t.vocab_size,
            Self::Bpe(t) => t.vocab_size,
        }
    }

    pub fn bos_token(&self) -> u32 {
        match self {
            Self::Byte(t) => t.bos_token,
            Self::Bpe(t) => t.bos_token,
        }
    }

    pub fn eos_token(&self) -> u32 {
        match self {
            Self::Byte(t) => t.eos_token,
            Self::Bpe(t) => t.eos_token,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Self::Byte(t) => t.encode(text),
            Self::Bpe(t) => t.encode(text),
        }
    }

    pub fn encode_prompt(&self, text: &str) -> Vec<u32> {
        match self {
            Self::Byte(t) => t.encode_prompt(text),
            Self::Bpe(t) => t.encode_prompt(text),
        }
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        match self {
            Self::Byte(t) => t.decode(tokens),
            Self::Bpe(t) => t.decode(tokens),
        }
    }

    /// Appends the raw bytes of one token to `out`, so streaming output never splits a
    /// multi-byte UTF-8 character across two writes.
    pub fn extend_token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        match self {
            Self::Byte(t) => t.extend_token_bytes(id, out),
            Self::Bpe(t) => {
                if let Some(bytes) = t.id_to_bytes.get(id as usize) {
                    out.extend_from_slice(bytes);
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct ByteTokenizer {
    pub vocab_size: usize,
    pub bos_token: u32,
    pub eos_token: u32,
    pub pad_token: u32,
}

impl ByteTokenizer {
    pub fn new() -> Self {
        // Standard byte tokenizer: 256 byte values + 3 special tokens = 259 (padded to 288 for Wave64 alignment!)
        // Aligning vocab size to multiples of 32 or 64 ensures maximum GCN 4.0 wavefront occupancy!
        Self {
            vocab_size: 320, // 256 standard byte values + 64 special/reserved tokens (divisible by 64!)
            bos_token: 256,
            eos_token: 257,
            pad_token: 258,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(text.len() + 2);
        tokens.push(self.bos_token);
        for b in text.as_bytes() {
            tokens.push(*b as u32);
        }
        tokens.push(self.eos_token);
        tokens
    }

    pub fn encode_prompt(&self, text: &str) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(text.len() + 1);
        tokens.push(self.bos_token);
        for b in text.as_bytes() {
            tokens.push(*b as u32);
        }
        tokens
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &t in tokens {
            if t < 256 {
                bytes.push(t as u8);
            }
        }
        String::from_utf8_lossy(&bytes).to_string()
    }

    /// Appends the byte this token stands for. The specials (BOS/EOS/PAD) carry no text, so
    /// they contribute nothing and the caller can tell by the unchanged length.
    pub fn extend_token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        if id < 256 {
            out.push(id as u8);
        }
    }
}

pub struct DataLoader {
    tokens: Vec<u32>,
    current_pos: usize,
    batch_size: usize,
    seq_len: usize,
}

impl DataLoader {
    pub fn from_file<P: AsRef<Path>>(
        path: P,
        tokenizer: &ByteTokenizer,
        batch_size: usize,
        seq_len: usize,
    ) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut content = String::new();
        file.read_to_string(&mut content)?;
        let tokens = tokenizer.encode(&content);

        Ok(Self {
            tokens,
            current_pos: 0,
            batch_size,
            seq_len,
        })
    }

    pub fn from_file_bpe<P: AsRef<Path>>(
        path: P,
        bpe: &BpeTokenizer,
        batch_size: usize,
        seq_len: usize,
    ) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut content = String::new();
        file.read_to_string(&mut content)?;
        let tokens = bpe.encode(&content);

        Ok(Self {
            tokens,
            current_pos: 0,
            batch_size,
            seq_len,
        })
    }

    /// Pre-tokenized corpus: little-endian u32 ids, four bytes each. A misaligned file used
    /// to be truncated at the last partial word without a word of warning, and a corpus
    /// shorter than one window used to yield all-zero batches that train the model on
    /// padding; both are rejected here instead.
    pub fn from_binary_file<P: AsRef<Path>>(
        path: P,
        batch_size: usize,
        seq_len: usize,
    ) -> io::Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)?;
        if bytes.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("corpus file is empty: {}", path.display()),
            ));
        }
        if bytes.len() % 4 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "corpus file {} is {} bytes, not a multiple of 4 (u32 tokens); \
                     the file is truncated or was not written by the tokenizer prep step",
                    path.display(),
                    bytes.len()
                ),
            ));
        }
        if batch_size == 0 || seq_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("batch_size ({batch_size}) and seq_len ({seq_len}) must be non-zero"),
            ));
        }

        let tokens: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        // next_batch samples a start position in [0, len - seq_len - 1] and reads
        // tokens[start + seq_len] as the last target, so anything shorter has no window.
        if tokens.len() < seq_len + 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "corpus {} holds {} tokens, need at least {} for one window of {} plus targets",
                    path.display(),
                    tokens.len(),
                    seq_len + 2,
                    seq_len
                ),
            ));
        }

        Ok(Self {
            tokens,
            current_pos: 0,
            batch_size,
            seq_len,
        })
    }

    pub fn synthetic_corpus(
        tokenizer: &ByteTokenizer,
        num_tokens: usize,
        batch_size: usize,
        seq_len: usize,
    ) -> Self {
        // High-density synthetic training dataset: Rust code snippets & mathematical logic patterns
        let sample_corpus = r#"
fn polaris_wavefront_execute(wave_id: u32) -> f32 {
    let mut sum: f32 = 0.0;
    for i in 0..64 {
        sum += (i as f32) * 1.618;
    }
    sum
}
struct ComputeBlock {
    lds_bytes: usize,
    simd_width: u32,
    cu_count: u32,
}
impl ComputeBlock {
    pub fn new() -> Self {
        Self { lds_bytes: 65536, simd_width: 64, cu_count: 36 }
    }
}
// PolarisThink Next-Token Prediction Corpus for AMD Radeon RX 580 GCN 4.0
// High performance deep learning with zero Python interpreter overhead
"#;
        let mut tokens = tokenizer.encode(sample_corpus);
        while tokens.len() < num_tokens {
            tokens.extend_from_slice(&tokenizer.encode(sample_corpus));
        }

        Self {
            tokens,
            current_pos: 0,
            batch_size,
            seq_len,
        }
    }

    /// Reject a corpus whose ids cannot index the model's logits row. The cross-entropy
    /// kernel reads `logits[target * vocab ..]` without a bounds check, so a single
    /// out-of-range id silently corrupts every step that samples it. Reports the first
    /// offender and where it sits; one bad id is enough to stop the run.
    pub fn validate_tokens(&self, vocab: usize) -> Result<(), String> {
        for (index, &token) in self.tokens.iter().enumerate() {
            if token as usize >= vocab {
                return Err(format!(
                    "token id {} at corpus index {} is outside the vocabulary of {} tokens; \
                     the corpus was encoded with a different tokenizer than the one loaded",
                    token, index, vocab
                ));
            }
        }
        Ok(())
    }

    /// Number of tokens in the corpus, not the number of pending batches.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Next training batch: (inputs: [B * S], targets: [B * S])
    pub fn next_batch(&mut self) -> (Vec<u32>, Vec<u32>) {
        let tokens_per_batch = self.batch_size * self.seq_len;
        let mut inputs = Vec::with_capacity(tokens_per_batch);
        let mut targets = Vec::with_capacity(tokens_per_batch);

        let max_start = self.tokens.len().saturating_sub(self.seq_len + 2);
        if max_start == 0 {
            // Fallback: fill with dummy tokens
            inputs.resize(tokens_per_batch, 0);
            targets.resize(tokens_per_batch, 0);
            return (inputs, targets);
        }

        for _ in 0..self.batch_size {
            let start = if max_start > 0 { crate::rng::next_below(max_start) } else { 0 };
            for s in 0..self.seq_len {
                inputs.push(self.tokens[start + s]);
                targets.push(self.tokens[start + s + 1]);
            }
        }

        self.current_pos = (self.current_pos + tokens_per_batch) % max_start;

        (inputs, targets)
    }
}
