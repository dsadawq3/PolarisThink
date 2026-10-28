use std::collections::HashSet;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct CriticReport {
    pub total_words: usize,
    pub valid_words: usize,
    pub hallucinated: Vec<String>,
    pub accuracy: f32,
    pub semantic_error: f32,
}

pub struct LexicalCritic {
    pub valid_words: HashSet<String>,
    pub valid_prefixes: HashSet<String>,
}

impl LexicalCritic {
    pub fn from_file<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let mut valid_words = HashSet::with_capacity(65_000);
        let mut valid_prefixes = HashSet::with_capacity(160_000);

        for w in text.split(|c: char| !c.is_alphabetic()) {
            if w.is_empty() {
                continue;
            }
            let lower = w.to_lowercase();
            valid_words.insert(lower.clone());

            let mut prefix = String::with_capacity(lower.len());
            for ch in lower.chars() {
                prefix.push(ch);
                valid_prefixes.insert(prefix.clone());
            }
        }

        println!("  📖 Lexical Critic initialized with {} unique words and {} valid prefixes.", valid_words.len(), valid_prefixes.len());
        Ok(Self {
            valid_words,
            valid_prefixes,
        })
    }

    pub fn evaluate(&self, text: &str) -> CriticReport {
        let mut total = 0;
        let mut valid = 0;
        let mut hallucinated = Vec::new();

        for w in text.split(|c: char| !c.is_alphabetic()) {
            // Ignore single-character noise
            if w.is_empty() || w.chars().count() < 2 {
                continue;
            }
            total += 1;
            let lower = w.to_lowercase();
            if self.valid_words.contains(&lower) {
                valid += 1;
            } else {
                hallucinated.push(w.to_string());
            }
        }

        let accuracy = if total > 0 {
            (valid as f32 / total as f32) * 100.0
        } else {
            100.0
        };

        let semantic_error = 1.0 - (accuracy / 100.0);

        CriticReport {
            total_words: total,
            valid_words: valid,
            hallucinated,
            accuracy,
            semantic_error,
        }
    }
}
