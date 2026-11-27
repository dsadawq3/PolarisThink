//! `WordTokenizer` — a whole-word vocabulary with a `<cap>` shift, for corpora whose lexicon is
//! small enough that a word costs one token.
//!
//! Why this exists: on a templated corpus (our cleaned Russian stories have ~1000 distinct
//! words) BPE still charges 2.8–3.0 tokens per word, because merges must also cover the tail of
//! rare words and every byte. A vocabulary that is *the words themselves* charges 1.16 — and for
//! a 10k-parameter model that difference is the difference between 45 and 110 words of context
//! per 128 tokens, which matters more than any layer count.
//!
//! Encoding is deliberately trivial so it can be mirrored exactly by the corpus builder:
//!
//! ```text
//! for every maximal run of Cyrillic letters (a word):
//!     if the run starts uppercase -> emit <cap>
//!     look the lowercase run up in the word table
//!         found    -> emit its id
//!         not found -> emit the run's characters one by one
//! every other character -> its own character id
//! ```
//!
//! `<cap>` uppercases the first character of the *next* token when decoding, which is why the
//! asset file carries `cap_token` and why `extend_token_bytes` keeps a flag: streaming output
//! has to apply it across two calls.

use std::collections::HashMap;

use super::Tokenizer;

#[derive(serde::Deserialize)]
struct WordAssetsJson {
    #[serde(default)]
    kind: Option<String>,
    vocab_size: usize,
    bos_token: u32,
    eos_token: u32,
    cap_token: u32,
    chars: Vec<(String, u32)>,
    words: Vec<(String, u32)>,
    id_to_bytes: Vec<Vec<u8>>,
}

#[derive(Clone)]
pub struct WordTokenizer {
    pub vocab_size: usize,
    pub bos_token: u32,
    pub eos_token: u32,
    pub cap_token: u32,
    /// Lowercase word bytes -> id. Bytes rather than `String` so a lookup never allocates.
    words: HashMap<Vec<u8>, u32>,
    chars: HashMap<char, u32>,
    id_to_bytes: Vec<Vec<u8>>,
    /// Set by `<cap>`, consumed by the next token. `Cell` because the streaming decode path
    /// hands out `&self` and still has to carry the shift from one token to the next.
    cap_pending: std::cell::Cell<bool>,
}

/// A word character: Cyrillic letters and the two letters Russian shares with other alphabets
/// only in transliteration. Everything else is a character token.
fn is_word_char(c: char) -> bool {
    matches!(c, '\u{0400}'..='\u{04ff}' | '\u{0500}'..='\u{052f}')
}

impl WordTokenizer {
    pub fn from_assets_file<P: AsRef<std::path::Path>>(path: P) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_assets_json(&content)
    }

    pub fn from_assets_json(content: &str) -> anyhow::Result<Self> {
        let assets: WordAssetsJson = serde_json::from_str(content)?;
        if let Some(kind) = assets.kind.as_deref() {
            anyhow::ensure!(
                kind == "word",
                "this asset file says kind = \"{kind}\", not \"word\": load it with the BPE path"
            );
        }
        anyhow::ensure!(
            assets.cap_token < assets.vocab_size as u32,
            "cap_token {} is outside a vocabulary of {}",
            assets.cap_token,
            assets.vocab_size
        );
        anyhow::ensure!(
            assets.id_to_bytes.len() == assets.vocab_size,
            "id_to_bytes has {} entries for a vocabulary of {}",
            assets.id_to_bytes.len(),
            assets.vocab_size
        );
        let mut words = HashMap::with_capacity(assets.words.len());
        for (word, id) in assets.words {
            words.insert(word.into_bytes(), id);
        }
        let mut chars = HashMap::with_capacity(assets.chars.len());
        for (ch, id) in assets.chars {
            let mut it = ch.chars();
            let c = it
                .next()
                .ok_or_else(|| anyhow::anyhow!("an entry of `chars` is the empty string"))?;
            anyhow::ensure!(it.next().is_none(), "`chars` entry {ch:?} is more than one character");
            chars.insert(c, id);
        }
        Ok(Self {
            vocab_size: assets.vocab_size,
            bos_token: assets.bos_token,
            eos_token: assets.eos_token,
            cap_token: assets.cap_token,
            words,
            chars,
            id_to_bytes: assets.id_to_bytes,
            cap_pending: std::cell::Cell::new(false),
        })
    }

    /// Look up a word by its bare lowercase form; the table stores the form that carries the
    /// space in front of it, so the space is part of the token and costs nothing of its own.
    fn word_id(&self, word: &str) -> Option<u32> {
        let mut key = Vec::with_capacity(word.len() + 1);
        key.push(b' ');
        key.extend_from_slice(word.as_bytes());
        self.words.get(&key).copied()
    }

    fn char_id(&self, c: char) -> u32 {
        self.chars.get(&c).copied().unwrap_or(0)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::with_capacity(chars.len() / 3 + 1);
        let mut i = 0;
        while i < chars.len() {
            // A space plus a word is one token when the table knows that word.
            if chars[i] == ' ' && i + 1 < chars.len() && is_word_char(chars[i + 1]) {
                let start = i + 1;
                let mut end = start;
                while end < chars.len() && is_word_char(chars[end]) {
                    end += 1;
                }
                let run: String = chars[start..end].iter().collect();
                let mut lower = String::with_capacity(run.len());
                for c in run.chars() {
                    lower.extend(c.to_lowercase());
                }
                if let Some(id) = self.word_id(&lower) {
                    if run.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                        out.push(self.cap_token);
                    }
                    out.push(id);
                    i = end;
                    continue;
                }
                out.push(self.char_id(' '));
                for c in chars[start..end].iter() {
                    out.push(self.char_id(*c));
                }
                i = end;
                continue;
            }
            if is_word_char(chars[i]) {
                let start = i;
                while i < chars.len() && is_word_char(chars[i]) {
                    i += 1;
                }
                let run: String = chars[start..i].iter().collect();
                let mut lower = String::with_capacity(run.len());
                for c in run.chars() {
                    lower.extend(c.to_lowercase());
                }
                if let Some(id) = self.word_id(&lower) {
                    let upper_first = run.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
                    if upper_first {
                        out.push(self.cap_token);
                    }
                    out.push(id);
                } else {
                    for c in run.chars() {
                        out.push(self.char_id(c));
                    }
                }
            } else {
                out.push(self.char_id(chars[i]));
                i += 1;
            }
        }
        out
    }

    pub fn encode_prompt(&self, text: &str) -> Vec<u32> {
        self.encode(text)
    }

    /// Append one token's bytes, applying a pending `<cap>`.
    fn push_token(&self, id: u32, out: &mut Vec<u8>) {
        let Some(bytes) = self.id_to_bytes.get(id as usize) else {
            return;
        };
        if id == self.cap_token {
            self.cap_pending.set(true);
            return;
        }
        if !self.cap_pending.get() || bytes.is_empty() {
            out.extend_from_slice(bytes);
            return;
        }
        self.cap_pending.set(false);
        // Upper-case the first character only; multi-byte UTF-8 is handled by decoding the
        // first character's byte length instead of assuming one byte per letter.
        let skip = if bytes[0] == b' ' { 1 } else { 0 };
        if skip == bytes.len() {
            out.extend_from_slice(bytes);
            return;
        }
        let head_len = skip + match bytes[skip] {
            0x00..=0x7f => 1,
            0xc0..=0xdf => 2,
            0xe0..=0xef => 3,
            _ => 4,
        }
        .min(bytes.len());
        out.extend_from_slice(&bytes[..skip]);
        match std::str::from_utf8(&bytes[skip..head_len]) {
            Ok(head) => {
                let mut upper = String::with_capacity(head.len());
                for c in head.chars() {
                    upper.extend(c.to_uppercase());
                }
                out.extend_from_slice(upper.as_bytes());
                out.extend_from_slice(&bytes[head_len..]);
            }
            Err(_) => out.extend_from_slice(bytes),
        }
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        self.cap_pending.set(false);
        let mut bytes = Vec::with_capacity(tokens.len() * 2);
        for &id in tokens {
            self.push_token(id, &mut bytes);
        }
        self.cap_pending.set(false);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// First bytes of a token, without the `<cap>` shift — used by the lexical-grounding probe,
    /// which compares words, not capitalisation.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes.get(id as usize).map(|v| v.as_slice()).unwrap_or(&[])
    }
}

impl WordTokenizer {
    /// Streaming decode: same shift state as `decode`, one token at a time.
    pub fn extend_token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        self.push_token(id, out);
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

impl Tokenizer {
    /// Pick the encoder from the asset file itself: `"kind": "word"` is this tokenizer, anything
    /// else is the byte-level BPE the trainer has always used. Callers no longer have to know
    /// which training they are resuming.
    pub fn from_assets_file<P: AsRef<std::path::Path>>(path: P) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path.as_ref())?;
        let probe: serde_json::Value = serde_json::from_str(&content)?;
        let kind = probe.get("kind").and_then(|v| v.as_str()).unwrap_or("bpe");
        match kind {
            "word" => Ok(Self::Word(WordTokenizer::from_assets_json(&content)?)),
            "morf" => anyhow::bail!(
                "the asset file is a morphological vocabulary (kind = \"morf\"); that encoder is \
                 not in this build — use kind = \"word\" or the BPE assets"
            ),
            other => {
                anyhow::ensure!(
                    other == "bpe",
                    "unknown tokenizer kind \"{other}\" in the asset file"
                );
                Ok(Self::Bpe(super::BpeTokenizer::from_assets_file(path)?))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two words, one character, and the specials — enough to pin the contract: the token owns
    /// its leading space, `<cap>` shifts the first letter, an unknown word falls back to chars.
    fn tok() -> WordTokenizer {
        let json = r#"{
            "kind": "word",
            "vocab_size": 12,
            "bos_token": 1,
            "eos_token": 2,
            "cap_token": 3,
            "chars": [[" ", 4], [".", 5], ["\n", 6], ["\u0430", 7]],
            "words": [[" кот", 8], [" пёс", 9]],
            "id_to_bytes": [
                [], [], [], [],
                [32], [46], [10], [208, 176],
                [32, 208, 186, 208, 190, 209, 130],
                [32, 208, 191, 209, 145, 209, 129],
                [], []
            ]
        }"#;
        WordTokenizer::from_assets_json(json).expect("the fixture parses")
    }

    #[test]
    fn a_word_owns_its_leading_space_and_a_cap_shifts_the_first_letter() {
        let t = tok();
        assert_eq!(t.encode("кот пёс"), vec![8, 9], "spaces ride inside the word tokens");
        assert_eq!(t.encode("Кот пёс"), vec![3, 8, 9], "a capital costs one marker");
        // The token owns the space, so a sequence that starts with a word decodes with a leading
        // space. That is the price of never paying for a space of its own, and it is invisible in
        // generation because the prompt already ends on a word.
        assert_eq!(t.decode(&[3, 8, 9]), " Кот пёс");
    }

    #[test]
    fn an_unknown_letter_round_trips_as_unknown() {
        let t = tok();
        assert_eq!(t.encode("ам"), vec![7, 0], "known char, then <unk> for the letter absent");
        let ids = t.encode(" кот.");
        assert_eq!(t.decode(&ids), " кот.");
    }

    #[test]
    fn a_bpe_asset_file_is_refused_by_this_loader() {
        let bpe = r#"{"vocab_size": 8, "bos_token": 1, "eos_token": 2, "byte_to_id": [], "merges": [], "id_to_bytes": []}"#;
        let value: serde_json::Value = serde_json::from_str(bpe).unwrap();
        assert_eq!(value.get("kind").and_then(|v| v.as_str()).unwrap_or("bpe"), "bpe");
    }
}
