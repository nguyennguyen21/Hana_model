use std::collections::{HashMap, HashSet};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

pub const PAD_TOKEN: &str = "<pad>";
pub const UNK_TOKEN: &str = "<unk>";
pub const BOS_TOKEN: &str = "<bos>";
pub const EOS_TOKEN: &str = "<eos>";
pub const WORD_BOUNDARY_TOKEN: &str = "<wb>";
const VIETNAMESE_BASE_CHARACTERS: &str = "abcdefghijklmnopqrstuvwxyzàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ0123456789.,;:!?()[]{}+-*/=_\"'@#$%^&<>\\";

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum TokenizerKind {
    #[default]
    Whitespace,
    CharacterBpe,
    /// New BPE checkpoints preserve Vietnamese capitalization. The legacy
    /// CharacterBpe variant remains lowercase-compatible with saved models.
    CharacterBpeCasePreserving,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BpeMerge {
    left: String,
    right: String,
    merged: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tokenizer {
    pub tokens: Vec<String>,
    #[serde(default)]
    kind: TokenizerKind,
    #[serde(default)]
    merges: Vec<BpeMerge>,
    #[serde(skip)]
    token_to_id: HashMap<String, usize>,
}

/// Normalize canonically equivalent Unicode text before vocabulary lookup.
/// NFC is preferred over NFKC here because it preserves compatibility
/// distinctions while making Vietnamese combining-mark sequences stable.
fn normalize_text(text: &str) -> String {
    text.nfc()
        .collect::<String>()
        .to_lowercase()
        .nfc()
        .collect()
}

fn normalize_case_preserving_text(text: &str) -> String {
    text.nfc().collect()
}

impl Tokenizer {
    fn fallback_characters() -> HashSet<String> {
        VIETNAMESE_BASE_CHARACTERS
            .chars()
            .flat_map(|ch| [ch.to_string(), ch.to_uppercase().collect::<String>()])
            .collect()
    }

    /// Minimum vocabulary size required by the five special tokens and the
    /// complete Vietnamese/ASCII fallback alphabet. Keep callers on this
    /// single source of truth instead of duplicating a stale numeric limit.
    pub fn minimum_bpe_vocab_size() -> usize {
        5 + Self::fallback_characters().len()
    }

    pub fn fit<'a>(texts: impl IntoIterator<Item = &'a str>, max_vocab: usize) -> Result<Self> {
        if max_vocab < 8 {
            bail!("max_vocab must be at least 8");
        }
        let mut counts: HashMap<String, usize> = HashMap::new();
        for text in texts {
            for token in text.split_whitespace() {
                *counts.entry(normalize_text(token)).or_default() += 1;
            }
        }
        let mut words: Vec<(String, usize)> = counts.into_iter().collect();
        words.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut tokens = vec![PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        tokens.extend(
            words
                .into_iter()
                .take(max_vocab.saturating_sub(tokens.len()))
                .map(|(word, _)| word),
        );
        let token_to_id = tokens
            .iter()
            .enumerate()
            .map(|(id, token)| (token.clone(), id))
            .collect();
        Ok(Self {
            tokens,
            kind: TokenizerKind::Whitespace,
            merges: Vec::new(),
            token_to_id,
        })
    }

    /// Fits an NFC-normalized Unicode-character BPE vocabulary. A fixed
    /// Vietnamese/ASCII fallback alphabet prevents common inference characters
    /// from becoming UNK even when they were absent from the training split.
    pub fn fit_bpe<'a>(texts: impl IntoIterator<Item = &'a str>, max_vocab: usize) -> Result<Self> {
        let fallback_characters = Self::fallback_characters();
        let minimum_vocab = Self::minimum_bpe_vocab_size();
        if max_vocab < minimum_vocab {
            bail!("max_vocab must be at least {minimum_vocab} to retain the Vietnamese/ASCII character fallback alphabet");
        }
        let documents: Vec<Vec<Vec<String>>> = texts
            .into_iter()
            .map(|text| {
                text.split_whitespace()
                    .map(|word| {
                        normalize_case_preserving_text(word)
                            .chars()
                            .map(|ch| ch.to_string())
                            .collect()
                    })
                    .collect()
            })
            .collect();

        let mut char_counts: HashMap<String, usize> = HashMap::new();
        for document in &documents {
            for word in document {
                for piece in word {
                    *char_counts.entry(piece.clone()).or_default() += 1;
                }
            }
        }
        // Keep a deterministic base alphabet even when a character is absent
        // from the training split. This prevents ordinary Vietnamese diacritics
        // in validation or inference text from collapsing to <unk>.
        for character in &fallback_characters {
            char_counts.entry(character.clone()).or_insert(0);
        }
        let mut chars: Vec<(String, usize)> = char_counts.into_iter().collect();
        chars.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut tokens = vec![
            PAD_TOKEN,
            UNK_TOKEN,
            BOS_TOKEN,
            EOS_TOKEN,
            WORD_BOUNDARY_TOKEN,
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
        tokens.extend(
            chars
                .into_iter()
                .take(max_vocab.saturating_sub(tokens.len()))
                .map(|(piece, _)| piece),
        );
        let mut token_to_id: HashMap<String, usize> = tokens
            .iter()
            .enumerate()
            .map(|(id, token)| (token.clone(), id))
            .collect();
        let mut sequences: Vec<Vec<Vec<usize>>> = documents
            .iter()
            .map(|document| {
                document
                    .iter()
                    .map(|word| {
                        word.iter()
                            .map(|piece| token_to_id.get(piece).copied().unwrap_or(1))
                            .collect()
                    })
                    .collect()
            })
            .collect();

        let mut merges = Vec::new();
        while tokens.len() < max_vocab {
            let mut pair_counts: HashMap<(usize, usize), usize> = HashMap::new();
            for document in &sequences {
                for word in document {
                    for pair in word.windows(2) {
                        if pair[0] != 1 && pair[1] != 1 {
                            *pair_counts.entry((pair[0], pair[1])).or_default() += 1;
                        }
                    }
                }
            }
            let best_pair = pair_counts
                .into_iter()
                .filter(|(_, count)| *count >= 2)
                .max_by(|(pair_a, count_a), (pair_b, count_b)| {
                    count_a.cmp(count_b).then_with(|| {
                        let a = (&tokens[pair_a.0], &tokens[pair_a.1]);
                        let b = (&tokens[pair_b.0], &tokens[pair_b.1]);
                        b.cmp(&a)
                    })
                });
            let Some(((left_id, right_id), _)) = best_pair else {
                break;
            };
            let left = tokens[left_id].clone();
            let right = tokens[right_id].clone();
            let merged = format!("{left}{right}");
            if token_to_id.contains_key(&merged) {
                break;
            }
            let merged_id = tokens.len();
            tokens.push(merged.clone());
            token_to_id.insert(merged.clone(), merged_id);
            merges.push(BpeMerge {
                left,
                right,
                merged,
            });
            for document in &mut sequences {
                for word in document {
                    let mut index = 0;
                    while index + 1 < word.len() {
                        if word[index] == left_id && word[index + 1] == right_id {
                            word[index] = merged_id;
                            word.remove(index + 1);
                        } else {
                            index += 1;
                        }
                    }
                }
            }
        }

        Ok(Self {
            tokens,
            kind: TokenizerKind::CharacterBpeCasePreserving,
            merges,
            token_to_id,
        })
    }

    pub fn rebuild_index(&mut self) {
        self.token_to_id = self
            .tokens
            .iter()
            .enumerate()
            .map(|(id, token)| (token.clone(), id))
            .collect();
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn bos_id(&self) -> usize {
        2
    }

    pub fn eos_id(&self) -> usize {
        3
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        ids.push(self.bos_id());
        match self.kind {
            TokenizerKind::Whitespace => ids.extend(text.split_whitespace().map(|token| {
                self.token_to_id
                    .get(&normalize_text(token))
                    .copied()
                    .unwrap_or(1)
            })),
            TokenizerKind::CharacterBpe | TokenizerKind::CharacterBpeCasePreserving => {
                let preserve_case = self.kind == TokenizerKind::CharacterBpeCasePreserving;
                let boundary_id = self
                    .token_to_id
                    .get(WORD_BOUNDARY_TOKEN)
                    .copied()
                    .unwrap_or(4);
                for word in text.split_whitespace() {
                    ids.push(boundary_id);
                    let normalized = if preserve_case {
                        normalize_case_preserving_text(word)
                    } else {
                        normalize_text(word)
                    };
                    let mut pieces: Vec<usize> = normalized
                        .chars()
                        .map(|ch| self.token_to_id.get(&ch.to_string()).copied().unwrap_or(1))
                        .collect();
                    for merge in &self.merges {
                        let Some(&left_id) = self.token_to_id.get(&merge.left) else {
                            continue;
                        };
                        let Some(&right_id) = self.token_to_id.get(&merge.right) else {
                            continue;
                        };
                        let Some(&merged_id) = self.token_to_id.get(&merge.merged) else {
                            continue;
                        };
                        let mut index = 0;
                        while index + 1 < pieces.len() {
                            if pieces[index] == left_id && pieces[index + 1] == right_id {
                                pieces[index] = merged_id;
                                pieces.remove(index + 1);
                            } else {
                                index += 1;
                            }
                        }
                    }
                    ids.extend(pieces);
                }
            }
        }
        ids.push(self.eos_id());
        ids
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        if matches!(
            self.kind,
            TokenizerKind::CharacterBpe | TokenizerKind::CharacterBpeCasePreserving
        ) {
            let mut words = Vec::new();
            let mut current = String::new();
            for &id in ids {
                let Some(token) = self.tokens.get(id) else {
                    continue;
                };
                if token == WORD_BOUNDARY_TOKEN {
                    if !current.is_empty() {
                        words.push(std::mem::take(&mut current));
                    }
                } else if token != PAD_TOKEN && token != BOS_TOKEN && token != EOS_TOKEN {
                    current.push_str(token);
                }
            }
            if !current.is_empty() {
                words.push(current);
            }
            words.join(" ")
        } else {
            ids.iter()
                .filter_map(|&id| self.tokens.get(id))
                .filter(|token| {
                    token.as_str() != PAD_TOKEN
                        && token.as_str() != BOS_TOKEN
                        && token.as_str() != EOS_TOKEN
                })
                .cloned()
                .collect::<Vec<_>>()
                .join(" ")
        }
    }

    pub fn token(&self, id: usize) -> Option<&str> {
        self.tokens.get(id).map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_roundtrips_known_tokens_and_uses_unknown_id() {
        let mut tokenizer = Tokenizer::fit(["Hana hoc AI", "Hana hoc Rust"], 32).unwrap();
        let encoded = tokenizer.encode("Hana hoc AI");
        assert_eq!(tokenizer.decode(&encoded), "hana hoc ai");
        assert_eq!(tokenizer.encode("khong co"), vec![2, 1, 1, 3]);
        let json = serde_json::to_string(&tokenizer).unwrap();
        tokenizer = serde_json::from_str(&json).unwrap();
        tokenizer.rebuild_index();
        assert_eq!(tokenizer.decode(&encoded), "hana hoc ai");
    }

    #[test]
    fn character_bpe_roundtrips_vietnamese_and_persists_merge_rules() {
        let mut tokenizer = Tokenizer::fit_bpe(
            [
                "Hana học tiếng Việt",
                "Hana học mô hình",
                "tiếng Việt rất hay",
            ],
            256,
        )
        .unwrap();
        let encoded = tokenizer.encode("Hana học tiếng Việt");
        assert_eq!(tokenizer.decode(&encoded), "Hana học tiếng Việt");
        assert!(tokenizer.merges.len() > 0);
        let json = serde_json::to_string(&tokenizer).unwrap();
        tokenizer = serde_json::from_str(&json).unwrap();
        tokenizer.rebuild_index();
        assert_eq!(
            tokenizer.decode(&tokenizer.encode("Hana học tiếng Việt")),
            "Hana học tiếng Việt"
        );
        assert_eq!(tokenizer.encode("🙂").last(), Some(&3));
    }

    #[test]
    fn character_bpe_normalizes_composed_and_decomposed_vietnamese_to_same_ids() {
        let composed = "Tiếng Việt có dấu: ắ ề ộ";
        let decomposed: String = composed.nfd().collect();
        let mut tokenizer = Tokenizer::fit_bpe([composed, "Hana học tiếng Việt"], 256).unwrap();
        assert_eq!(normalize_text(composed), normalize_text(&decomposed));
        assert_eq!(tokenizer.encode(composed), tokenizer.encode(&decomposed));
        let json = serde_json::to_string(&tokenizer).unwrap();
        tokenizer = serde_json::from_str(&json).unwrap();
        tokenizer.rebuild_index();
        assert_eq!(tokenizer.encode(composed), tokenizer.encode(&decomposed));
    }

    #[test]
    fn character_bpe_keeps_common_vietnamese_characters_seen_only_at_inference() {
        let tokenizer = Tokenizer::fit_bpe(["Hana hoc ngon ngu"], 256).unwrap();
        let encoded = tokenizer.encode("Cộng đồng Việt Nam 2026!");
        assert!(
            !encoded.contains(&1),
            "common Vietnamese text should not use UNK: {encoded:?}"
        );
        assert_eq!(tokenizer.decode(&encoded), "Cộng đồng Việt Nam 2026!");
    }

    #[test]
    fn bpe_minimum_vocabulary_is_shared_with_training_configuration() {
        let minimum = Tokenizer::minimum_bpe_vocab_size();
        assert!(minimum > 0);
        assert!(Tokenizer::fit_bpe(["Hana học tiếng Việt"], minimum - 1).is_err());
        let tokenizer = Tokenizer::fit_bpe(["Hana học tiếng Việt"], minimum).unwrap();
        assert!(tokenizer.vocab_size() >= minimum);
    }

    #[test]
    fn legacy_whitespace_tokenizer_json_defaults_new_fields() {
        let json = r#"{"tokens":["<pad>","<unk>","<bos>","<eos>","hana","hoc"]}"#;
        let mut tokenizer: Tokenizer = serde_json::from_str(json).unwrap();
        tokenizer.rebuild_index();
        assert_eq!(tokenizer.decode(&tokenizer.encode("Hana hoc")), "hana hoc");
    }
}
