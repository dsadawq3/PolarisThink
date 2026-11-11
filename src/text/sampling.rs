use crate::text::book::BookLexicon;

// Both samplers draw from the crate-wide xorshift stream (`crate::rng`) rather than a fresh
// system RNG per call: `generate --seed N` then reproduces the same text on any machine, and
// moving a sampler to another thread cannot change the output.

pub fn sample_token_bpe(
    raw_logits: &[f32],
    recent_tokens: &[u32],
    temperature: f32,
    repetition_penalty: f32,
    min_p: f32,
    top_k: usize,
    bos_token: u32,
    eos_token: u32,
    suppress_eos: bool,
    ngram_block: bool,
) -> u32 {
    let mut logits = raw_logits.to_vec();

    // Never generate BOS again in the middle of text
    if (bos_token as usize) < logits.len() {
        logits[bos_token as usize] = -100.0;
    }

    if suppress_eos && (eos_token as usize) < logits.len() {
        logits[eos_token as usize] -= 10.0;
    }

    // 1. 3-gram repetition blocking (Prevents loop traps like "на колени ... на колени")
    if ngram_block && recent_tokens.len() >= 3 {
        let l = recent_tokens.len();
        let target_pair = (recent_tokens[l - 2], recent_tokens[l - 1]);
        for i in 0..l - 2 {
            if (recent_tokens[i], recent_tokens[i + 1]) == target_pair {
                let banned_next = recent_tokens[i + 2] as usize;
                if banned_next < logits.len() {
                    logits[banned_next] -= 15.0;
                }
            }
        }
    }

    // 2. Frequency & Repetition penalty
    if repetition_penalty > 1.0 {
        let mut counts = std::collections::HashMap::new();
        for &t in recent_tokens {
            *counts.entry(t).or_insert(0usize) += 1;
        }
        for (&t, &count) in counts.iter() {
            let idx = t as usize;
            if idx < logits.len() {
                let factor = repetition_penalty + 0.15 * (count - 1) as f32;
                if logits[idx] > 0.0 {
                    logits[idx] /= factor;
                } else {
                    logits[idx] *= factor;
                }
            }
        }
    }

    // 3. Top-K filtering (keep top K candidates, zero out the rest)
    if top_k > 0 && logits.len() > top_k {
        let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        indexed.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let kth_val = indexed[top_k - 1].1;
        for logit in logits.iter_mut() {
            if *logit < kth_val {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    // 4. Softmax with temperature
    let temp = temperature.max(0.01);
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&l| ((l - max_logit) / temp).exp()).collect();
    let sum_exp: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum_exp).collect();

    // 5. Dynamic Min-P filtering
    let p_max = probs.iter().cloned().fold(0.0f32, f32::max);
    let threshold = p_max * min_p;
    let filtered_probs: Vec<f32> = probs
        .iter()
        .map(|&p| if p < threshold { 0.0 } else { p })
        .collect();
    let sum_filtered: f32 = filtered_probs.iter().sum();

    if sum_filtered <= 0.0 {
        let mut best_idx = 0;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if l > best_val {
                best_val = l;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    let r: f32 = crate::rng::next_f32() * sum_filtered;
    let mut acc = 0.0;
    for (i, &p) in filtered_probs.iter().enumerate() {
        acc += p;
        if acc >= r {
            return i as u32;
        }
    }

    (logits.len() - 1) as u32
}

pub fn sample_token_semantic(
    raw_logits: &[f32],
    recent_tokens: &[u32],
    recent_words: &[String],
    current_word_bytes: &[u8],
    lexicon: Option<&BookLexicon>,
    temperature: f32,
    repetition_penalty: f32,
    vocab_penalty: f32,
    min_p: f32,
) -> u32 {
    let mut logits = raw_logits.to_vec();

    // 0. Strict UTF-8 State Machine Masking (100% Guaranteed Valid Cyrillic Encoding)
    if let Some(&lead) = current_word_bytes.last() {
        if lead == 0xD0 {
            for c in 0..256 {
                let valid = (0x90..=0xBF).contains(&c) || c == 0x81;
                if !valid {
                    logits[c] = -100.0;
                }
            }
            if logits.len() > 256 {
                logits[256] = -100.0;
            }
        } else if lead == 0xD1 {
            for c in 0..256 {
                let valid = (0x80..=0x8F).contains(&c) || c == 0x91;
                if !valid {
                    logits[c] = -100.0;
                }
            }
            if logits.len() > 256 {
                logits[256] = -100.0;
            }
        } else {
            for c in 0x80..=0xBF {
                logits[c] = -100.0;
            }
        }
    } else {
        for c in 0x80..=0xBF {
            logits[c] = -100.0;
        }
    }

    // Suppress premature EOS token (256) so the model generates a complete passage
    if logits.len() > 256 {
        logits[256] -= 8.0;
    }

    // Do not allow stopping in the middle of an incomplete word
    if !current_word_bytes.is_empty() && logits.len() > 256 {
        logits[256] = -100.0;
    }

    // 1. Demote ASCII digits (page numbers / footnotes in e-book) & brackets & Latin letters
    for d in b'0'..=b'9' {
        logits[d as usize] -= 4.5;
    }
    logits[b'[' as usize] -= 4.0;
    logits[b']' as usize] -= 4.0;
    logits[b'{' as usize] -= 4.0;
    logits[b'}' as usize] -= 4.0;

    // Demote raw control chars except newline (0x0A)
    for c in 0..0x20 {
        if c != 0x0A {
            logits[c] -= 8.0;
        }
    }

    // Demote random English ASCII letters in Russian text
    for b in b'a'..=b'z' {
        logits[b as usize] -= 4.5;
    }
    for b in b'A'..=b'Z' {
        logits[b as usize] -= 4.5;
    }

    // 2. Anti-Stuttering on raw bytes (Prevent single byte repetitions like "ооо" or "ннн")
    if recent_tokens.len() >= 2 {
        let last1 = recent_tokens[recent_tokens.len() - 1];
        let last2 = recent_tokens[recent_tokens.len() - 2];
        if last1 == last2 && last1 != 0x20 && (last1 as usize) < logits.len() {
            logits[last1 as usize] -= 5.5;
        }
    }
    // Prevent 2-byte ping-pong oscillation (e.g. A-B-A-B)
    if recent_tokens.len() >= 3 {
        let l = recent_tokens.len();
        if recent_tokens[l - 1] == recent_tokens[l - 3] {
            let next_expected_oscillation = recent_tokens[l - 2];
            if (next_expected_oscillation as usize) < logits.len() {
                logits[next_expected_oscillation as usize] -= 4.5;
            }
        }
    }

    // 3. Intelligent Byte Repetition penalty (PROTECT Cyrillic UTF-8 lead bytes and spaces)
    if repetition_penalty > 1.0 {
        let mut counts = [0u32; 320];
        for &t in recent_tokens {
            if t == 0x20 || t == 0xD0 || t == 0xD1 || t == 0x0A {
                continue;
            }
            if (t as usize) < counts.len() {
                counts[t as usize] += 1;
            }
        }

        for (idx, &count) in counts.iter().enumerate() {
            if count > 0 && idx < logits.len() {
                let factor = repetition_penalty + 0.15 * (count - 1) as f32;
                if logits[idx] > 0.0 {
                    logits[idx] /= factor;
                } else {
                    logits[idx] *= factor;
                }
            }
        }
    }

    // 4. Anti-Stuttering on "по-" prefix:
    if current_word_bytes.is_empty() {
        let po_word_count = recent_words.iter().rev().take(4).filter(|w| w.starts_with("по")).count();
        if po_word_count >= 2 {
            if let Some(&last) = recent_tokens.last() {
                if last == 0xD0 {
                    logits[0xBF] -= 4.0;
                }
            }
        }
    }

    // 5. HARDCORE LEXICAL GROUNDING (Trie / Dictionary prefix & word constraints)
    if let Some(lex) = lexicon {
        let penalty_strength = vocab_penalty.max(3.0);

        for c in 0..256 {
            let b = c as u8;

            let is_delimiter = b.is_ascii_whitespace()
                || b == b','
                || b == b'.'
                || b == b'!'
                || b == b'?'
                || b == b';'
                || b == b':'
                || b == b'-'
                || b == b'"';

            if is_delimiter {
                // If candidate is a delimiter, we would END the current word!
                if !current_word_bytes.is_empty() {
                    if let Ok(w) = std::str::from_utf8(current_word_bytes) {
                        let clean: String = w.chars().filter(|ch| ch.is_alphanumeric()).collect();
                        if clean.chars().count() >= 2 {
                            let lower = clean.to_lowercase();
                            if !lex.is_valid_word(&lower) {
                                // CRITICAL: Ending an invalid word creates a hallucinated word!
                                // Heavily penalize the delimiter so the model MUST keep spelling a valid word!
                                logits[c] -= penalty_strength * 3.5;
                            } else {
                                // The word is valid! Check word-level repetition:
                                let rep_count = recent_words.iter().rev().take(15).filter(|&rw| rw == &lower).count();
                                if rep_count > 0 {
                                    logits[c] -= (rep_count as f32) * 3.5;
                                }
                            }
                        }
                    }
                }
            } else {
                // Candidate is a word continuation byte
                // If current_word_bytes ends with a Cyrillic lead byte (0xD0 or 0xD1),
                // then candidate 'b' completes a 2-byte Cyrillic character:
                if let Some(&lead) = current_word_bytes.last() {
                    if lead == 0xD0 || lead == 0xD1 {
                        let mut test_bytes = current_word_bytes.to_vec();
                        test_bytes.push(b);
                        if let Ok(test_str) = std::str::from_utf8(&test_bytes) {
                            let clean: String = test_str.chars().filter(|ch| ch.is_alphanumeric()).collect();
                            if !clean.is_empty() {
                                let prefix = clean.to_lowercase();
                                if !lex.is_valid_prefix(&prefix) {
                                    // This Cyrillic character creates a non-existent prefix in Russian!
                                    logits[c] -= penalty_strength * 3.0;
                                }
                            }
                        }
                    } else {
                        // At character boundary inside a word: check if 0xD0 or 0xD1 lead byte can extend
                        if c == 0xD0 {
                            if let Ok(prefix) = std::str::from_utf8(current_word_bytes) {
                                let clean: String = prefix.chars().filter(|ch| ch.is_alphanumeric()).collect();
                                if !clean.is_empty() && !lex.has_valid_extension_d0(&clean.to_lowercase()) {
                                    logits[c] -= penalty_strength * 3.5;
                                }
                            }
                        } else if c == 0xD1 {
                            if let Ok(prefix) = std::str::from_utf8(current_word_bytes) {
                                let clean: String = prefix.chars().filter(|ch| ch.is_alphanumeric()).collect();
                                if !clean.is_empty() && !lex.has_valid_extension_d1(&clean.to_lowercase()) {
                                    logits[c] -= penalty_strength * 3.5;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 6. Softmax with Temperature
    let temp = temperature.max(0.01);
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&l| ((l - max_logit) / temp).exp()).collect();
    let sum_exp: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum_exp).collect();

    // 7. Dynamic Min-P & Entropy Filtering
    let p_max = probs.iter().cloned().fold(0.0f32, f32::max);
    let entropy: f32 = probs
        .iter()
        .filter(|&&p| p > 1e-6)
        .map(|&p| -p * p.ln())
        .sum();

    let effective_min_p = if entropy < 1.4 {
        min_p * 1.5
    } else {
        min_p
    };

    let threshold = p_max * effective_min_p;
    let filtered_probs: Vec<f32> = probs
        .iter()
        .map(|&p| if p < threshold { 0.0 } else { p })
        .collect();
    let sum_filtered: f32 = filtered_probs.iter().sum();

    if sum_filtered <= 0.0 {
        let mut best_idx = 0;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if l > best_val {
                best_val = l;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    // Sample from filtered distribution
    let r: f32 = crate::rng::next_f32() * sum_filtered;
    let mut acc = 0.0;
    for (i, &p) in filtered_probs.iter().enumerate() {
        acc += p;
        if acc >= r {
            return i as u32;
        }
    }

    (logits.len() - 1) as u32
}
