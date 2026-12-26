//! Closed-class TOML inventory, pre-Stage-A3 antecedent `parent` closure linking,
//! post-selection orphan connective trimming, and post-hoc `<= b_max` leaf-drop budget guard.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

use crate::bytes_to_lower_hex;
use crate::config::PipelineConfig;
use crate::oracle::TokenCostOracle;

const MINIMAL_FALLBACK_TOML: &[u8] = br#"lang = "fallback-zero-res"
stopwords = []
sentence_initial_demonstratives = []
anaphoric_starts = []
discourse_connectives = []
trimmable_connectives = []
pro_drop_subject_markers = []
pronouns = []
"#;

/// Normalize a string into Unicode NFC.
#[must_use]
pub fn normalize_nfc_str(text: &str) -> String {
    text.nfc().collect()
}

/// Errors returned while loading or validating a closed-class TOML file.
#[derive(Debug)]
pub enum ClosedClassError {
    /// Failed to read closed-class TOML bytes from disk.
    Io(std::io::Error),
    /// TOML bytes were not valid UTF-8.
    Utf8(std::str::Utf8Error),
    /// Failed to deserialize TOML schema.
    TomlParse(toml::de::Error),
    /// Configuration failed schema validation.
    Validation(String),
}

impl fmt::Display for ClosedClassError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "failed to read closed-class TOML: {err}"),
            Self::Utf8(err) => write!(f, "closed-class TOML is not valid UTF-8: {err}"),
            Self::TomlParse(err) => write!(f, "failed to parse closed-class TOML: {err}"),
            Self::Validation(msg) => write!(f, "invalid closed-class TOML: {msg}"),
        }
    }
}

impl std::error::Error for ClosedClassError {}

impl From<std::io::Error> for ClosedClassError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<std::str::Utf8Error> for ClosedClassError {
    fn from(value: std::str::Utf8Error) -> Self {
        Self::Utf8(value)
    }
}

impl From<toml::de::Error> for ClosedClassError {
    fn from(value: toml::de::Error) -> Self {
        Self::TomlParse(value)
    }
}

/// Deserialized closed-class lexical inventory stored in deterministic `BTreeSet` collections.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClosedClassConfig {
    pub lang: String,
    pub stopwords: BTreeSet<String>,
    pub sentence_initial_demonstratives: BTreeSet<String>,
    pub anaphoric_starts: BTreeSet<String>,
    pub discourse_connectives: BTreeSet<String>,
    pub trimmable_connectives: BTreeSet<String>,
    pub pro_drop_subject_markers: BTreeSet<String>,
    pub pronouns: BTreeSet<String>,
}

fn normalize_set(raw: BTreeSet<String>) -> BTreeSet<String> {
    raw.into_iter()
        .map(|item| normalize_nfc_str(item.trim()).to_lowercase())
        .filter(|item| !item.is_empty())
        .collect()
}

/// Loaded closed-class TOML configuration paired with its raw byte SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClosedClassToml {
    pub config: ClosedClassConfig,
    pub closed_class_toml_sha256: [u8; 32],
}

impl ClosedClassToml {
    /// Parse a [`ClosedClassToml`] from raw UTF-8 bytes and compute `closed_class_toml_sha256`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ClosedClassError> {
        let closed_class_toml_sha256: [u8; 32] = Sha256::digest(bytes).into();
        let text = std::str::from_utf8(bytes)?;
        let raw_cfg: ClosedClassConfig = toml::from_str(text)?;
        let lang = raw_cfg.lang.trim().to_ascii_lowercase();
        if lang.is_empty() {
            return Err(ClosedClassError::Validation(
                "field 'lang' must not be empty".to_owned(),
            ));
        }

        let config = ClosedClassConfig {
            lang,
            stopwords: normalize_set(raw_cfg.stopwords),
            sentence_initial_demonstratives: normalize_set(raw_cfg.sentence_initial_demonstratives),
            anaphoric_starts: normalize_set(raw_cfg.anaphoric_starts),
            discourse_connectives: normalize_set(raw_cfg.discourse_connectives),
            trimmable_connectives: normalize_set(raw_cfg.trimmable_connectives),
            pro_drop_subject_markers: normalize_set(raw_cfg.pro_drop_subject_markers),
            pronouns: normalize_set(raw_cfg.pronouns),
        };

        Ok(Self {
            config,
            closed_class_toml_sha256,
        })
    }

    /// Load a [`ClosedClassToml`] from a file path on disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ClosedClassError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Return the embedded minimal zero-resource closed-class configuration and its SHA-256 digest.
    #[must_use]
    pub fn minimal_fallback() -> Self {
        Self::from_bytes(MINIMAL_FALLBACK_TOML)
            .expect("embedded minimal fallback closed-class TOML must be valid")
    }

    /// Return the lowercase hexadecimal representation of `closed_class_toml_sha256`.
    #[must_use]
    pub fn sha256_hex(&self) -> String {
        bytes_to_lower_hex(&self.closed_class_toml_sha256)
    }
}

const fn is_leading_quote_or_space(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '"' | '\'' | '\u{2018}' | '\u{2019}' | '\u{201C}' | '\u{201D}' | '\u{00AB}' | '\u{300C}' | '\u{300E}'
        )
}

const fn is_post_connective_delimiter(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            ',' | ';' | ':' | '\u{060C}' | '\u{3001}' | '\u{FF0C}' | '\u{2014}' | '\u{2013}'
        )
}

/// Check whether `sentence` begins with `prefix_lower` on a clean word or CJK boundary,
/// returning the byte offset immediately after `prefix_lower` in `sentence` when matched.
fn match_leading_marker(sentence: &str, prefix_lower: &str) -> Option<usize> {
    if prefix_lower.is_empty() {
        return None;
    }
    let start_byte = sentence
        .char_indices()
        .find(|&(_, ch)| !is_leading_quote_or_space(ch))
        .map(|(b, _)| b)?;

    let rest = &sentence[start_byte..];
    let prefix_char_count = prefix_lower.chars().count();
    let mut matched_bytes = 0usize;
    let mut rest_chars = rest.chars();
    for _ in 0..prefix_char_count {
        let ch = rest_chars.next()?;
        matched_bytes += ch.len_utf8();
    }

    let candidate_lower: String = rest[..matched_bytes].to_lowercase().nfc().collect();
    if candidate_lower != prefix_lower {
        return None;
    }

    // Require boundary unless the marker ends with an unspaced CJK character.
    let ends_unspaced = prefix_lower
        .chars()
        .next_back()
        .is_some_and(crate::sais::is_unspaced_script_char);
    if !ends_unspaced {
        if let Some(next_ch) = rest[matched_bytes..].chars().next() {
            if next_ch.is_alphanumeric() {
                return None;
            }
        }
    }

    Some(start_byte + matched_bytes)
}

fn sentence_has_subject_marker(sentence: &str, markers: &BTreeSet<String>) -> bool {
    let lower: String = sentence.to_lowercase().nfc().collect();
    let words: BTreeSet<&str> = lower.unicode_words().collect();
    for marker in markers {
        if marker.chars().any(crate::sais::is_unspaced_script_char) {
            if lower.contains(marker) {
                return true;
            }
        } else if words.contains(marker.as_str()) {
            return true;
        }
    }
    false
}

/// Pre-Stage-A3 antecedent parent plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscourseParentPlan {
    /// `parent[i] = Some(i - 1)` when sentence `i > 0` requires antecedent context.
    pub parent: Vec<Option<usize>>,
    /// True when sentence `0` starts with an anaphoric or non-trimmable discourse marker.
    pub sentence_0_unresolved_anaphora: bool,
}

/// Build `parent` links (`parent[i] = Some(i - 1)`) before Stage A3 selection.
#[must_use]
pub fn build_discourse_parents(
    sentences: &[String],
    closed_class: &ClosedClassConfig,
) -> DiscourseParentPlan {
    let n = sentences.len();
    if n == 0 {
        return DiscourseParentPlan {
            parent: Vec::new(),
            sentence_0_unresolved_anaphora: false,
        };
    }

    let mut antecedent_prefixes: Vec<&str> = Vec::new();
    for s in &closed_class.anaphoric_starts {
        antecedent_prefixes.push(s.as_str());
    }
    for s in &closed_class.sentence_initial_demonstratives {
        antecedent_prefixes.push(s.as_str());
    }
    for s in &closed_class.discourse_connectives {
        if !closed_class.trimmable_connectives.contains(s) {
            antecedent_prefixes.push(s.as_str());
        }
    }
    antecedent_prefixes.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    antecedent_prefixes.dedup();

    let mut parent = vec![None; n];
    let mut sentence_0_unresolved = false;

    for (i, sent) in sentences.iter().enumerate() {
        let starts_dependent = antecedent_prefixes
            .iter()
            .any(|&pref| match_leading_marker(sent, pref).is_some());
        let missing_pro_drop_subject = !closed_class.pro_drop_subject_markers.is_empty()
            && !sentence_has_subject_marker(sent, &closed_class.pro_drop_subject_markers);

        if starts_dependent || missing_pro_drop_subject {
            if i == 0 {
                sentence_0_unresolved = true;
            } else {
                parent[i] = Some(i - 1);
            }
        }
    }

    DiscourseParentPlan {
        parent,
        sentence_0_unresolved_anaphora: sentence_0_unresolved,
    }
}

/// Attempt to trim a leading `trimmable_connectives` phrase and trailing punctuation/spaces.
fn trim_orphan_connective(sentence: &str, ordered_trimmables: &[&str]) -> Option<String> {
    for &conn in ordered_trimmables {
        if let Some(after_conn) = match_leading_marker(sentence, conn) {
            let mut body_start = after_conn;
            for (rel_b, ch) in sentence[after_conn..].char_indices() {
                if is_post_connective_delimiter(ch) {
                    body_start = after_conn + rel_b + ch.len_utf8();
                } else {
                    break;
                }
            }
            let remainder = sentence[body_start..].trim();
            if !remainder.is_empty() && remainder.chars().any(char::is_alphanumeric) {
                return Some(remainder.to_owned());
            }
        }
    }
    None
}

/// Post-Stage-A3 discourse output containing trimmed selected sentences and verified token count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostprocessedSelection {
    /// Final ascending selected sentence indices (`S*`).
    pub selected_indices: Vec<usize>,
    /// Final sentence texts aligned with `0..N` (trimmed at orphan selected positions).
    pub updated_sentences: Vec<String>,
    /// Verified `oracle.count_assembled` value (`<= cfg.b_max` whenever non-empty and feasible).
    pub assembled_token_count: u32,
    /// Number of orphan sentence-initial connectives trimmed.
    pub trimmed_connectives: usize,
    /// Count of unresolved sentence-0 anaphora retained in the final selection.
    pub unresolved_anaphora_count: usize,
}

/// Apply orphan connective trimming to Stage A3 selected sentences and enforce
/// `oracle.count_assembled <= cfg.b_max` via closure-preserving leaf removal.
#[allow(clippy::too_many_arguments)]
pub fn postprocess_selected_discourse(
    cfg: &PipelineConfig,
    oracle: &dyn TokenCostOracle,
    effective_title: &str,
    original_sentences: &[String],
    selected_indices: &[usize],
    quantized_scores: &[u64],
    plan: &DiscourseParentPlan,
    closed_class: &ClosedClassConfig,
    title_sep: &str,
    sent_joiner: &str,
) -> PostprocessedSelection {
    let mut active_set: BTreeSet<usize> = selected_indices.iter().copied().collect();

    let mut ordered_trimmables: Vec<&str> = closed_class
        .trimmable_connectives
        .iter()
        .map(String::as_str)
        .collect();
    ordered_trimmables.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

    loop {
        let mut updated_sentences = original_sentences.to_vec();
        let mut trimmed_connectives = 0usize;

        for &idx in &active_set {
            let has_selected_predecessor = idx > 0 && active_set.contains(&(idx - 1));
            if !has_selected_predecessor && !ordered_trimmables.is_empty() {
                if let Some(trimmed) =
                    trim_orphan_connective(&updated_sentences[idx], &ordered_trimmables)
                {
                    if oracle.count_raw(&trimmed) > 0 {
                        updated_sentences[idx] = trimmed;
                        trimmed_connectives += 1;
                    }
                }
            }
        }

        let ordered_indices: Vec<usize> = active_set.iter().copied().collect();
        let assembled_token_count = if ordered_indices.is_empty() {
            0
        } else {
            let refs: Vec<&str> = ordered_indices
                .iter()
                .map(|&idx| updated_sentences[idx].as_str())
                .collect();
            oracle.count_assembled(effective_title, &refs, title_sep, sent_joiner)
        };

        if assembled_token_count <= cfg.b_max || active_set.is_empty() {
            let unresolved_anaphora_count = usize::from(
                plan.sentence_0_unresolved_anaphora && active_set.contains(&0),
            );
            return PostprocessedSelection {
                selected_indices: ordered_indices,
                updated_sentences,
                assembled_token_count,
                trimmed_connectives,
                unresolved_anaphora_count,
            };
        }

        // Drop the lowest-scored closure leaf (`u in active_set` that is not `parent` of any `v in active_set`),
        // tie-breaking deterministically by dropping the latest sentence index first.
        let leaves: Vec<usize> = ordered_indices
            .iter()
            .copied()
            .filter(|&u| {
                !ordered_indices
                    .iter()
                    .any(|&v| plan.parent[v] == Some(u))
            })
            .collect();

        let drop_target = leaves
            .into_iter()
            .min_by(|&a, &b| {
                let sa = quantized_scores.get(a).copied().unwrap_or(0);
                let sb = quantized_scores.get(b).copied().unwrap_or(0);
                sa.cmp(&sb).then_with(|| b.cmp(&a))
            })
            .expect("non-empty DAG subset must contain at least one leaf");

        active_set.remove(&drop_target);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct WordCountTestOracle;
    impl TokenCostOracle for WordCountTestOracle {
        fn artifact_sha256(&self) -> [u8; 32] {
            [0u8; 32]
        }
        fn special_overhead(&self) -> u32 {
            2
        }
        fn join_margin(&self) -> u32 {
            0
        }
        fn count_raw(&self, text: &str) -> u32 {
            text.split_whitespace().count() as u32
        }
        fn count_assembled(
            &self,
            title: &str,
            sents: &[&str],
            _title_sep: &str,
            sent_joiner: &str,
        ) -> u32 {
            let body = sents.join(sent_joiner);
            2 + self.count_raw(title) + self.count_raw(&body)
        }
    }

    #[test]
    fn builds_parent_links_for_anaphora_and_trims_orphan_connectives() {
        let toml_bytes = br#"
lang = "eng"
anaphoric_starts = ["this", "these"]
discourse_connectives = ["otherwise"]
trimmable_connectives = ["however", "moreover"]
"#;
        let cc = ClosedClassToml::from_bytes(toml_bytes).unwrap();
        let sents = vec![
            "This opening sentence lacks an antecedent.".to_owned(),
            "Grid capacity increased by 12% across northern regions.".to_owned(),
            "This expansion stabilized wholesale industrial tariffs.".to_owned(),
            "However, port dwell times remained unchanged in April.".to_owned(),
        ];

        let plan = build_discourse_parents(&sents, &cc.config);
        assert!(plan.sentence_0_unresolved_anaphora);
        assert_eq!(plan.parent, vec![None, None, Some(1), None]);

        // Select sentences {0, 1, 2, 3} -> sentence 3 has predecessor 2 selected so "However," stays;
        // Select sentences {0, 3} -> sentence 2 is NOT selected so sentence 3's "However, " is trimmed!
        let cfg = PipelineConfig::default();
        let oracle = WordCountTestOracle;
        let post = postprocess_selected_discourse(
            &cfg,
            &oracle,
            "Headline",
            &sents,
            &[0, 3],
            &[900_000, 800_000, 700_000, 850_000],
            &plan,
            &cc.config,
            "\n\n",
            " ",
        );
        assert_eq!(post.unresolved_anaphora_count, 1);
        assert_eq!(post.trimmed_connectives, 1);
        assert_eq!(
            post.updated_sentences[3],
            "port dwell times remained unchanged in April."
        );
    }

    #[test]
    fn post_budget_recovery_preserves_closure_by_dropping_only_leaves() {
        let cfg = PipelineConfig {
            b_max: 18,
            ..PipelineConfig::default()
        };
        let cc = ClosedClassToml::minimal_fallback();
        let sents = vec![
            "Root sentence one provides essential context.".to_owned(), // 6 words
            "This dependent child sentence elaborates further.".to_owned(), // 6 words (parent = 0)
            "Low score standalone leaf sentence exceeds tight cap.".to_owned(), // 8 words
        ];
        let plan = DiscourseParentPlan {
            parent: vec![None, Some(0), None],
            sentence_0_unresolved_anaphora: false,
        };
        let oracle = WordCountTestOracle;

        let post = postprocess_selected_discourse(
            &cfg,
            &oracle,
            "",
            &sents,
            &[0, 1, 2],
            &[1_000_000, 900_000, 100_000],
            &plan,
            &cc.config,
            "\n\n",
            " ",
        );
        assert!(post.assembled_token_count <= 18);
        assert_eq!(post.selected_indices, vec![0, 1]);
    }
}
