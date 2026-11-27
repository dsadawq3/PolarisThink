//! Tokenizers and the training corpus.
//!
//! Two things live here: the byte and BPE tokenizers a checkpoint names, and the `DataLoader`
//! that turns a corpus into batches. A pre-tokenized `.bin` corpus is never loaded into memory:
//! the loader keeps the file open and reads one `seq_len + 1` window per sample, so the whole
//! loader is O(batch * seq_len) — the two vectors the batch returns plus one reused window
//! buffer, nothing that grows with the corpus. The corpus is bounded by the file system, not
//! by RAM: a 4 GB file is a billion ids at four bytes each and the footprint does not change.
//! The steady-state cost is one seek and one `(seq_len + 1) * 4`-byte read per sample, which
//! at the reference configuration (batch 16, seq_len 256) is 16 seeks and ~16 KB per optimizer
//! step — half of the 32 KB the finished batch then uploads to the GPU as inputs and targets.
//!
//! Text corpora (`from_file`, `from_file_bpe`) still encode into a `Vec<u32>`: the BPE encoder
//! needs the whole text in memory anyway, and those paths exist for small corpora and quick
//! experiments, not for a billion-token pre-tokenized stream.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub mod word;
pub use word::WordTokenizer;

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
        // The merge order is "lowest rank first, leftmost occurrence first", which is what the
        // rank table defines. Applying it with a heap and a linked list of live positions is
        // O(n log n); rescanning the whole sequence for the best pair, which this used to do,
        // is O(n^2) and turns a 300 KB book into a minute of work and a 100 MB corpus into a
        // run that never ends. The output is the same sequence of ids: a rank is unique to its
        // pair, so ties can only be two occurrences of the same merge, and merging either of
        // them first produces the same tokens.
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return Vec::new();
        }
        assert!(
            bytes.len() <= u32::MAX as usize,
            "a text longer than 4 GiB cannot be encoded in one BPE pass"
        );
        let n = bytes.len() as u32;
        let mut tokens: Vec<u32> = bytes.iter().map(|&b| self.byte_to_id[b as usize]).collect();
        let mut next: Vec<u32> = (1..=n).collect();
        let mut prev: Vec<u32> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut dead = vec![false; n as usize];

        let mut heap: BinaryHeap<Reverse<(u32, u32, u32, u32)>> = BinaryHeap::new();
        for left in 0..n - 1 {
            let (a, b) = (tokens[left as usize], tokens[left as usize + 1]);
            if let Some(&(rank, _)) = self.merge_rules.get(&(a, b)) {
                heap.push(Reverse((rank, left, a, b)));
            }
        }

        while let Some(Reverse((_, left, a, b))) = heap.pop() {
            // Entries written before their position changed are stale; the pair has to still be
            // adjacent and still be the pair the entry named.
            if dead[left as usize] {
                continue;
            }
            let right = next[left as usize];
            if right >= n || dead[right as usize] {
                continue;
            }
            if tokens[left as usize] != a || tokens[right as usize] != b {
                continue;
            }
            let Some(&(_, merged)) = self.merge_rules.get(&(a, b)) else {
                continue;
            };

            tokens[left as usize] = merged;
            dead[right as usize] = true;
            let after = next[right as usize];
            next[left as usize] = after;
            if after < n {
                prev[after as usize] = left;
                let forward = tokens[after as usize];
                if let Some(&(rank, _)) = self.merge_rules.get(&(merged, forward)) {
                    heap.push(Reverse((rank, left, merged, forward)));
                }
            }
            let before = prev[left as usize];
            if before != u32::MAX {
                let previous = tokens[before as usize];
                if let Some(&(rank, _)) = self.merge_rules.get(&(previous, merged)) {
                    heap.push(Reverse((rank, before, previous, merged)));
                }
            }
        }

        let mut output = Vec::with_capacity(n as usize / 2);
        let mut index = 0u32;
        while index < n {
            output.push(tokens[index as usize]);
            index = next[index as usize];
        }
        output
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
    /// Whole-word vocabulary with a `<cap>` shift; chosen by the asset file's `kind` field.
    Word(WordTokenizer),
}

impl Tokenizer {
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Byte(t) => t.vocab_size,
            Self::Bpe(t) => t.vocab_size,
            Self::Word(t) => t.vocab_size,
        }
    }

    pub fn bos_token(&self) -> u32 {
        match self {
            Self::Byte(t) => t.bos_token,
            Self::Bpe(t) => t.bos_token,
            Self::Word(t) => t.bos_token,
        }
    }

    pub fn eos_token(&self) -> u32 {
        match self {
            Self::Byte(t) => t.eos_token,
            Self::Bpe(t) => t.eos_token,
            Self::Word(t) => t.eos_token,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Self::Byte(t) => t.encode(text),
            Self::Bpe(t) => t.encode(text),
            Self::Word(t) => t.encode(text),
        }
    }

    pub fn encode_prompt(&self, text: &str) -> Vec<u32> {
        match self {
            Self::Byte(t) => t.encode_prompt(text),
            Self::Bpe(t) => t.encode_prompt(text),
            Self::Word(t) => t.encode_prompt(text),
        }
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        match self {
            Self::Byte(t) => t.decode(tokens),
            Self::Bpe(t) => t.decode(tokens),
            Self::Word(t) => t.decode(tokens),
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
            Self::Word(t) => t.extend_token_bytes(id, out),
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

/// How `next_batch` picks where a sample starts.
#[derive(Clone, Copy)]
enum Order {
    /// Anywhere in the corpus: the pretraining sampler, one `next_below(max_start)` per sample.
    Windows,
    /// Whole `seq_len` windows of an aligned corpus, drawn with `next_below(windows)`.
    Aligned,
    /// The same windows walked in file order. Draws nothing from the RNG, so an evaluation
    /// pass cannot shift the batch order of the run it evaluates.
    AlignedSequential { next: usize },
}

/// Where the ids come from.
enum Corpus {
    /// Text and synthetic corpora, decoded once at construction. Those paths are for corpora
    /// that fit in RAM; the BPE encoder needs the whole text in memory anyway.
    Memory(Vec<u32>),
    /// A pre-tokenized `.bin`: the file stays open for the run and every sample seeks to its
    /// own offset.
    File {
        file: File,
        path: PathBuf,
        tokens: usize,
        /// `(seq_len + 1) * 4` bytes, reused by every sample of every batch.
        window: Vec<u8>,
    },
}

/// The largest slice the vocabulary scan holds at once: 1 MiB, a quarter of a million ids.
const SCAN_BYTES: usize = 1 << 20;

/// One seek plus one exact read, from a file the caller only has `&File` for. `File`
/// implements `Read` and `Seek` for `&File`, so the sampler, the vocabulary scan and the
/// chunked iterator share one reader without any of them taking `&mut`.
fn read_at(file: &File, byte_offset: u64, bytes: &mut [u8]) -> io::Result<()> {
    let mut cursor = file;
    cursor.seek(SeekFrom::Start(byte_offset))?;
    cursor.read_exact(bytes)
}

/// The error text for an id the model has no logits row for.
fn outside_vocabulary(token: u32, index: usize, vocab: usize) -> String {
    format!(
        "token id {} at corpus index {} is outside the vocabulary of {} tokens; \
         the corpus was encoded with a different tokenizer than the one loaded",
        token, index, vocab
    )
}

/// Open a `.bin` corpus and return the file, its token count and its path. The checks are the
/// ones that used to run on the whole in-memory copy: an empty file, a length that is not a
/// multiple of four and a zero batch or window make every later batch meaningless, so none of
/// them is worth reading a single byte for.
fn open_binary<P: AsRef<Path>>(
    path: P,
    batch_size: usize,
    seq_len: usize,
) -> io::Result<(File, usize, PathBuf)> {
    let path = path.as_ref();
    let file = File::open(path)?;
    let bytes = file.metadata()?.len();
    if bytes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("corpus file is empty: {}", path.display()),
        ));
    }
    if bytes % 4 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "corpus file {} is {} bytes, not a multiple of 4 (u32 tokens); \
                 the file is truncated or was not written by the tokenizer prep step",
                path.display(),
                bytes
            ),
        ));
    }
    if batch_size == 0 || seq_len == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("batch_size ({batch_size}) and seq_len ({seq_len}) must be non-zero"),
        ));
    }
    Ok((file, (bytes / 4) as usize, path.to_path_buf()))
}

pub struct DataLoader {
    corpus: Corpus,
    batch_size: usize,
    seq_len: usize,
    order: Order,
}

impl Corpus {
    fn len(&self) -> usize {
        match self {
            Self::Memory(tokens) => tokens.len(),
            Self::File { tokens, .. } => *tokens,
        }
    }

    /// `count` ids starting at `start`, as a fresh vector. This is what the chunked iterator
    /// uses; `next_batch` reads into the loader's reused window instead.
    fn read_range(&self, start: usize, count: usize) -> io::Result<Vec<u32>> {
        match self {
            Self::Memory(tokens) => Ok(tokens[start..start + count].to_vec()),
            Self::File { file, .. } => {
                let mut bytes = vec![0u8; count * 4];
                read_at(file, (start as u64) * 4, &mut bytes)?;
                Ok(bytes
                    .chunks_exact(4)
                    .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect())
            }
        }
    }
}

impl DataLoader {
    /// Text corpus under the byte tokenizer. Kept in memory: this path is for small text
    /// corpora, and a pre-tokenized `.bin` has to go through `from_binary_file` — reading a
    /// u32 stream as text succeeds (ids of ASCII text are mostly 0x00 bytes) and silently
    /// turns every id into four NUL tokens.
    pub fn from_file<P: AsRef<Path>>(
        path: P,
        tokenizer: &ByteTokenizer,
        batch_size: usize,
        seq_len: usize,
    ) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut content = String::new();
        file.read_to_string(&mut content)?;
        Ok(Self {
            corpus: Corpus::Memory(tokenizer.encode(&content)),
            batch_size,
            seq_len,
            order: Order::Windows,
        })
    }

    /// Text corpus under the BPE tokenizer. Same in-memory caveat as `from_file`.
    pub fn from_file_bpe<P: AsRef<Path>>(
        path: P,
        bpe: &BpeTokenizer,
        batch_size: usize,
        seq_len: usize,
    ) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut content = String::new();
        file.read_to_string(&mut content)?;
        Ok(Self {
            corpus: Corpus::Memory(bpe.encode(&content)),
            batch_size,
            seq_len,
            order: Order::Windows,
        })
    }

    /// Text corpus under whichever tokenizer the run chose. The whole text is still encoded into
    /// memory, so this is for small corpora and experiments; a pre-tokenized `.bin` is the path
    /// that streams.
    pub fn from_file_tokens<P: AsRef<Path>>(
        path: P,
        tokenizer: &Tokenizer,
        batch_size: usize,
        seq_len: usize,
    ) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut content = String::new();
        file.read_to_string(&mut content)?;
        Ok(Self {
            corpus: Corpus::Memory(tokenizer.encode(&content)),
            batch_size,
            seq_len,
            order: Order::Windows,
        })
    }

    /// Pre-tokenized corpus: little-endian u32 ids, four bytes each, read through a window.
    /// A misaligned file used to be truncated at the last partial word without a word of
    /// warning, and a corpus shorter than one window used to yield all-zero batches that train
    /// the model on padding; both are rejected here instead.
    pub fn from_binary_file<P: AsRef<Path>>(
        path: P,
        batch_size: usize,
        seq_len: usize,
    ) -> io::Result<Self> {
        let (file, tokens, path) = open_binary(path, batch_size, seq_len)?;

        // next_batch samples a start position in [0, len - seq_len - 1] and reads
        // tokens[start + seq_len] as the last target, so anything shorter has no window.
        if tokens < seq_len + 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "corpus {} holds {} tokens, need at least {} for one window of {} plus targets",
                    path.display(),
                    tokens,
                    seq_len + 2,
                    seq_len
                ),
            ));
        }

        Ok(Self {
            corpus: Corpus::File {
                file,
                path,
                tokens,
                window: vec![0u8; (seq_len + 1) * 4],
            },
            batch_size,
            seq_len,
            order: Order::Windows,
        })
    }

    /// An aligned corpus: one anchor token, then whole `seq_len` windows of a fixed record
    /// layout (see `cmd::task`). Every sample starts at a multiple of `seq_len`, so a consumer
    /// that scores fixed offsets inside a window sees the same offsets in every sample, which
    /// an arbitrary start offset cannot give.
    pub fn from_binary_file_aligned<P: AsRef<Path>>(
        path: P,
        batch_size: usize,
        seq_len: usize,
    ) -> io::Result<Self> {
        Self::aligned(path, batch_size, seq_len, Order::Aligned)
    }

    /// The same corpus and the same windows, walked in file order and without touching the RNG.
    /// An evaluation pass uses this: the batches are identical at every step, and consuming
    /// them cannot shift the training stream that makes two runs with one seed paired.
    pub fn from_binary_file_aligned_sequential<P: AsRef<Path>>(
        path: P,
        batch_size: usize,
        seq_len: usize,
    ) -> io::Result<Self> {
        Self::aligned(path, batch_size, seq_len, Order::AlignedSequential { next: 0 })
    }

    fn aligned<P: AsRef<Path>>(
        path: P,
        batch_size: usize,
        seq_len: usize,
        order: Order,
    ) -> io::Result<Self> {
        let (file, tokens, path) = open_binary(path, batch_size, seq_len)?;

        // One anchor token, then whole windows. A trailing partial window means the file was
        // cut, and the last sample would put the scored offsets somewhere else than the rest.
        let windows = tokens.saturating_sub(1) / seq_len;
        if windows == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "corpus {} holds {} tokens, not even one window of {} after the anchor token",
                    path.display(),
                    tokens,
                    seq_len
                ),
            ));
        }
        let expected = 1 + windows * seq_len;
        if tokens != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "corpus {} holds {} tokens, but {} whole windows of {} after the anchor \
                     token need {}; the file was cut inside its last window",
                    path.display(),
                    tokens,
                    windows,
                    seq_len,
                    expected
                ),
            ));
        }

        Ok(Self {
            corpus: Corpus::File {
                file,
                path,
                tokens,
                window: vec![0u8; (seq_len + 1) * 4],
            },
            batch_size,
            seq_len,
            order,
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
            corpus: Corpus::Memory(tokens),
            batch_size,
            seq_len,
            order: Order::Windows,
        }
    }

    /// Reject a corpus whose ids cannot index the model's logits row. The cross-entropy
    /// kernel reads `logits[target * vocab ..]` without a bounds check, so a single
    /// out-of-range id silently corrupts every step that samples it. Reports the first
    /// offender and where it sits; one bad id is enough to stop the run.
    /// A file-backed corpus is scanned in 1 MiB blocks, so validating a billion ids costs one
    /// block of memory, not the corpus.
    pub fn validate_tokens(&self, vocab: usize) -> Result<(), String> {
        match &self.corpus {
            Corpus::Memory(tokens) => {
                for (index, &token) in tokens.iter().enumerate() {
                    if token as usize >= vocab {
                        return Err(outside_vocabulary(token, index, vocab));
                    }
                }
                Ok(())
            }
            Corpus::File { file, path, tokens, .. } => {
                let mut block = vec![0u8; SCAN_BYTES.min(tokens * 4).max(4)];
                let mut index = 0usize;
                let mut remaining = tokens * 4;
                while remaining > 0 {
                    let take = SCAN_BYTES.min(remaining);
                    read_at(file, (index as u64) * 4, &mut block[..take]).map_err(|error| {
                        format!(
                            "reading corpus {} at token {index} failed: {error}",
                            path.display()
                        )
                    })?;
                    for chunk in block[..take].chunks_exact(4) {
                        let token = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if token as usize >= vocab {
                            return Err(outside_vocabulary(token, index, vocab));
                        }
                        index += 1;
                    }
                    remaining -= take;
                }
                Ok(())
            }
        }
    }

    /// Number of tokens in the corpus, not the number of pending batches.
    pub fn len(&self) -> usize {
        self.corpus.len()
    }

    /// Walk the corpus in `size`-id blocks, for callers that need to see all of it once (the
    /// `dataset` report). A file-backed loader reads one block per item, so the walk costs one
    /// block of ids instead of a second copy of the corpus. A block that cannot be read ends
    /// the iteration: a caller that sums the block lengths and compares them with `len()` can
    /// tell a complete walk from one the file refused to finish.
    pub fn chunks(&self, size: usize) -> impl Iterator<Item = Vec<u32>> + '_ {
        let size = size.max(1);
        let total = self.corpus.len();
        let mut next = 0usize;
        std::iter::from_fn(move || {
            if next >= total {
                return None;
            }
            let count = size.min(total - next);
            let block = self.corpus.read_range(next, count).ok()?;
            next += count;
            Some(block)
        })
    }

    /// Windows in an aligned corpus. Construction proved `1 + windows * seq_len == len` with
    /// `windows >= 1`, so this is never zero for an aligned loader.
    fn aligned_windows(&self) -> usize {
        self.corpus.len().saturating_sub(1) / self.seq_len
    }

    /// Append one sample starting at `start`: the window holds `seq_len + 1` ids, the first
    /// `seq_len` are the inputs and every id from the second on is the target it predicts.
    fn push_sample(&mut self, start: usize, inputs: &mut Vec<u32>, targets: &mut Vec<u32>) {
        match &mut self.corpus {
            Corpus::Memory(tokens) => {
                let window = &tokens[start..start + self.seq_len + 1];
                inputs.extend_from_slice(&window[..self.seq_len]);
                targets.extend_from_slice(&window[1..]);
            }
            Corpus::File { file, path, window, .. } => {
                // The length was validated at open, so a failed read here means the file was
                // truncated or the disk failed under a running pass. Filling the sample with
                // padding would train on garbage without a word, so this stops loudly.
                if let Err(error) = read_at(file, (start as u64) * 4, window) {
                    panic!(
                        "reading corpus {} at token {start} failed: {error}; \
                         the file changed under the open run",
                        path.display()
                    );
                }
                for (position, chunk) in window.chunks_exact(4).enumerate() {
                    let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if position < self.seq_len {
                        inputs.push(id);
                    }
                    if position > 0 {
                        targets.push(id);
                    }
                }
            }
        }
    }

    /// `count` evaluation batches whose samples sit at evenly spaced windows of an aligned
    /// corpus: sample `s` of `count * batch_size` reads window `s * windows / samples`, so the
    /// first sample lands on the first window and the last on the last one.
    ///
    /// A sequential walk of the same file only ever shows its head. On a book corpus that is
    /// "the opening windows of the first chunk", which scores a different distribution than the
    /// training region: the task report's `train` column could sit below the `held_out` one it
    /// exists to be compared against. Striding the whole region is what makes that column mean
    /// "data the model was trained on".
    ///
    /// Nothing is drawn from `crate::rng` and the loader's `order` is left untouched, so an
    /// evaluation pass cannot shift the batch order that keeps two runs with one `--seed`
    /// paired. Every sample is one seek and one `(seq_len + 1)`-id read through the loader's
    /// reused window buffer, so the cost is O(count * batch_size) on a corpus of any size.
    ///
    /// More samples than windows repeats a window rather than failing: the floor division
    /// spreads the repeats evenly over the region instead of piling them on one window. A
    /// corpus with no complete window returns no batches.
    pub fn strided_batches(&mut self, count: usize) -> Vec<(Vec<u32>, Vec<u32>)> {
        let windows = self.aligned_windows();
        if count == 0 || self.batch_size == 0 || windows == 0 {
            return Vec::new();
        }
        let samples = count.saturating_mul(self.batch_size);
        let tokens_per_batch = self.batch_size * self.seq_len;
        let mut batches = Vec::with_capacity(count);
        let mut sample = 0usize;
        for _ in 0..count {
            let mut inputs = Vec::with_capacity(tokens_per_batch);
            let mut targets = Vec::with_capacity(tokens_per_batch);
            for _ in 0..self.batch_size {
                let window = sample
                    .saturating_mul(windows)
                    .checked_div(samples)
                    .unwrap_or(0)
                    .min(windows - 1);
                self.push_sample(window * self.seq_len, &mut inputs, &mut targets);
                sample += 1;
            }
            batches.push((inputs, targets));
        }
        batches
    }

    /// Next training batch: (inputs: [B * S], targets: [B * S]).
    ///
    /// The draw is the one the in-memory loader made: exactly one `next_below` per sample and
    /// nothing else consumed from the shared stream, so two runs with the same `--seed` still
    /// see the same batch order.
    pub fn next_batch(&mut self) -> (Vec<u32>, Vec<u32>) {
        let tokens_per_batch = self.batch_size * self.seq_len;
        let mut inputs = Vec::with_capacity(tokens_per_batch);
        let mut targets = Vec::with_capacity(tokens_per_batch);

        let max_start = self.corpus.len().saturating_sub(self.seq_len + 2);
        if matches!(self.order, Order::Windows) && max_start == 0 {
            // Fallback: construction refuses a corpus this short, but a zeroed step beats a
            // panic if one ever reaches here.
            inputs.resize(tokens_per_batch, 0);
            targets.resize(tokens_per_batch, 0);
            return (inputs, targets);
        }

        let windows = self.aligned_windows();
        let mut next = match self.order {
            Order::AlignedSequential { next } => next,
            _ => 0,
        };
        for _ in 0..self.batch_size {
            let start = match self.order {
                Order::Windows => crate::rng::next_below(max_start),
                Order::Aligned => crate::rng::next_below(windows) * self.seq_len,
                Order::AlignedSequential { .. } => {
                    let start = next * self.seq_len;
                    next = (next + 1) % windows;
                    start
                }
            };
            self.push_sample(start, &mut inputs, &mut targets);
        }
        if let Order::AlignedSequential { .. } = self.order {
            self.order = Order::AlignedSequential { next };
        }

        (inputs, targets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first id of the fixture, so a window's file offset can be read back out of the ids
    /// a strided sample returned.
    const FIXTURE_BASE: u32 = 1000;

    /// A `.bin` fixture that deletes itself at the end of the test, pass or fail.
    struct TempCorpus(PathBuf);

    impl TempCorpus {
        fn new(name: &str, ids: &[u32]) -> Self {
            let mut path = std::env::temp_dir();
            path.push(format!(
                "polaris_strided_probe_{}_{}.bin",
                std::process::id(),
                name
            ));
            let mut bytes = Vec::with_capacity(ids.len() * 4);
            for id in ids {
                bytes.extend_from_slice(&id.to_le_bytes());
            }
            std::fs::write(&path, &bytes).expect("writing the strided probe fixture");
            Self(path)
        }
    }

    impl Drop for TempCorpus {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The aligned layout the task writer emits: one anchor token, then whole windows. Ids are
    /// consecutive from `FIXTURE_BASE`, so window `w` starts with id `FIXTURE_BASE + w * seq_len`
    /// and every sample names its own file offset.
    fn fixture(seq_len: usize, windows: usize) -> Vec<u32> {
        let tokens = 1 + windows * seq_len;
        (0..tokens).map(|index| FIXTURE_BASE + index as u32).collect()
    }

    /// File positions of every strided sample, in the order the batches returned them. Each
    /// window is also checked against the fixture, which proves the read really came from that
    /// offset and not from a reused buffer.
    fn sample_starts(
        batches: &[(Vec<u32>, Vec<u32>)],
        batch_size: usize,
        seq_len: usize,
    ) -> Vec<usize> {
        let mut starts = Vec::with_capacity(batches.len() * batch_size);
        for (inputs, targets) in batches {
            assert_eq!(inputs.len(), batch_size * seq_len, "one batch of whole sequences");
            assert_eq!(targets.len(), batch_size * seq_len, "targets mirror the inputs");
            for sample in 0..batch_size {
                let base = sample * seq_len;
                let start = (inputs[base] - FIXTURE_BASE) as usize;
                assert_eq!(start % seq_len, 0, "an aligned window starts on a seq_len boundary");
                for position in 0..seq_len {
                    assert_eq!(
                        inputs[base + position],
                        FIXTURE_BASE + (start + position) as u32,
                        "inputs of sample {sample} must be the window at {start}"
                    );
                    assert_eq!(
                        targets[base + position],
                        FIXTURE_BASE + (start + position + 1) as u32,
                        "targets of sample {sample} must be the window one id to the right"
                    );
                }
                starts.push(start);
            }
        }
        starts
    }

    #[test]
    fn strided_probe_walks_the_whole_training_region() {
        let seq_len = 8usize;
        let windows = 16usize;
        let batch_size = 2usize;
        let count = 4usize; // 8 samples over 16 windows: one window every two
        let corpus = TempCorpus::new("walk", &fixture(seq_len, windows));
        let mut loader = DataLoader::from_binary_file_aligned(&corpus.0, batch_size, seq_len)
            .expect("the fixture is an anchor token plus whole windows");
        let len = loader.len();

        crate::rng::seed(0x5EED_1234);
        let untouched = crate::rng::next_u64();
        crate::rng::seed(0x5EED_1234);

        let batches = loader.strided_batches(count);
        let after = crate::rng::next_u64();

        // (c) the requested number of batches, each with `batch_size * seq_len` ids per vector.
        assert_eq!(batches.len(), count);

        // (a) every successive sample reads a later window, and the first is the first window.
        let starts = sample_starts(&batches, batch_size, seq_len);
        assert_eq!(starts.len(), count * batch_size);
        for pair in starts.windows(2) {
            assert!(
                pair[0] < pair[1],
                "strided samples must move forward through the file: {starts:?}"
            );
        }
        assert_eq!(starts[0], 0);

        // (b) the walk covers the region: first sample in the first quarter, last in the last.
        let first = starts[0];
        let last = *starts.last().expect("at least one sample");
        assert!(
            first <= len / 4,
            "first probe sample at {first} of {len} ids is not in the first quarter"
        );
        assert!(
            last >= len - len / 4,
            "last probe sample at {last} of {len} ids is not in the last quarter"
        );

        // (d) the probe consumed nothing from the shared stream: the deterministic
        // `next_u64` after a reseed is the one the reseed itself would have produced. This is
        // the guarantee that matters for paired runs, and it is structural: `strided_batches`
        // has no RNG call on any path, so it holds for every corpus, not only this fixture.
        assert_eq!(
            after, untouched,
            "strided_batches drew from the shared RNG stream"
        );

        // A second pass over the same loader is byte-identical, so the probe is a fixed
        // measurement and not a sample that moves between reports.
        let repeat = loader.strided_batches(count);
        assert_eq!(batches, repeat, "the strided probe must be deterministic");
    }

    #[test]
    fn strided_probe_spreads_repeats_when_samples_outnumber_windows() {
        let seq_len = 4usize;
        let windows = 4usize;
        let batch_size = 3usize;
        let count = 4usize; // 12 samples over 4 windows
        let corpus = TempCorpus::new("repeat", &fixture(seq_len, windows));
        let mut loader = DataLoader::from_binary_file_aligned(&corpus.0, batch_size, seq_len)
            .expect("the fixture is an anchor token plus whole windows");

        let batches = loader.strided_batches(count);
        assert_eq!(batches.len(), count);
        let starts = sample_starts(&batches, batch_size, seq_len);

        // Repeats happen, but the stride still touches every window instead of returning one
        // window `count * batch_size` times.
        let mut distinct: Vec<usize> = starts.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(
            distinct.len(),
            windows,
            "a strided probe must still reach every window: {starts:?}"
        );
        assert_eq!(starts[0], 0);
        assert_eq!(*starts.last().expect("at least one sample"), (windows - 1) * seq_len);

        // A zero-batch request is empty, not an allocation of zero-shaped batches.
        assert!(loader.strided_batches(0).is_empty());
    }
}
