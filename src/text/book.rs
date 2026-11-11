use std::collections::HashSet;

pub struct BookLexicon {
    pub valid_prefixes: HashSet<String>,
    pub valid_words: HashSet<String>,
}

impl BookLexicon {
    pub fn from_file<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let mut valid_prefixes = HashSet::with_capacity(160_000);
        let mut valid_words = HashSet::with_capacity(60_000);

        for word in content.split(|c: char| !c.is_alphanumeric()) {
            if word.is_empty() {
                continue;
            }
            let lower = word.to_lowercase();
            valid_words.insert(lower.clone());

            let mut prefix = String::with_capacity(lower.len());
            for ch in lower.chars() {
                prefix.push(ch);
                valid_prefixes.insert(prefix.clone());
            }
        }

        Ok(Self {
            valid_prefixes,
            valid_words,
        })
    }

    pub fn is_valid_prefix(&self, s: &str) -> bool {
        self.valid_prefixes.contains(&s.to_lowercase())
    }

    pub fn is_valid_word(&self, s: &str) -> bool {
        self.valid_words.contains(&s.to_lowercase())
    }

    pub fn has_valid_extension_d0(&self, prefix: &str) -> bool {
        const D0_CHARS: [char; 17] = ['а', 'б', 'в', 'г', 'д', 'е', 'ж', 'з', 'и', 'й', 'к', 'л', 'м', 'н', 'о', 'п', 'ё'];
        let mut test = String::with_capacity(prefix.len() + 4);
        for &ch in &D0_CHARS {
            test.clear();
            test.push_str(prefix);
            test.push(ch);
            if self.valid_prefixes.contains(&test) {
                return true;
            }
        }
        false
    }

    pub fn has_valid_extension_d1(&self, prefix: &str) -> bool {
        const D1_CHARS: [char; 16] = ['р', 'с', 'т', 'у', 'ф', 'х', 'ц', 'ч', 'ш', 'щ', 'ъ', 'ы', 'ь', 'э', 'ю', 'я'];
        let mut test = String::with_capacity(prefix.len() + 4);
        for &ch in &D1_CHARS {
            test.clear();
            test.push_str(prefix);
            test.push(ch);
            if self.valid_prefixes.contains(&test) {
                return true;
            }
        }
        false
    }
}
