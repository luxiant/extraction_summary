//! Compile-time ownership barrier isolating Track B from unselected Track A document data.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use unicode_normalization::UnicodeNormalization;

use crate::types::{
    DocSentence, EphemeralDocIR, MorphRole, MorphToken, SelectedSentenceView, SummaryProjection,
    SummarySpan, SummarySpanKind,
};

/// Crate-private seal preventing construction of [`SummaryProjection`] outside [`ProjectionBarrier`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BarrierSeal(());

/// Error returned if [`ProjectionBarrier::project`] receives an invalid sentence index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BarrierError {
    SentenceIndexOutOfBounds {
        index: usize,
        sentence_count: usize,
    },
}

impl fmt::Display for BarrierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SentenceIndexOutOfBounds {
                index,
                sentence_count,
            } => write!(
                f,
                "selected sentence index {index} out of bounds for document with {sentence_count} sentences"
            ),
        }
    }
}

impl std::error::Error for BarrierError {}

fn is_word_boundary_char(ch: char) -> bool {
    ch.is_alphanumeric()
}

fn cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2EBFF
    )
}

pub(crate) fn morph_gap_is_clean(gap: &str) -> bool {
    gap.chars().all(|c| c.is_whitespace() || c == '-')
}

/// Find all character-offset spans `(char_start, char_end)` of `needle_lower` inside `haystack_text`,
/// requiring word boundaries for alphabetic phrases while allowing direct substring matches for CJK.
fn verify_mr_occurrences_in_text(haystack_text: &str, needle_lower: &str) -> Vec<(usize, usize)> {
    if needle_lower.is_empty() || haystack_text.is_empty() {
        return Vec::new();
    }
    let hay_lower: String = haystack_text.to_lowercase().nfc().collect();
    if hay_lower.len() < needle_lower.len() {
        return Vec::new();
    }

    let is_cjk_needle = needle_lower.chars().any(cjk_char);
    let needle_chars = needle_lower.chars().count();
    let mut results = Vec::new();
    let mut search_from = 0usize;

    while let Some(rel_byte) = hay_lower[search_from..].find(needle_lower) {
        let byte_start = search_from + rel_byte;
        let byte_end = byte_start + needle_lower.len();

        let boundary_ok = if is_cjk_needle {
            true
        } else {
            let prev_ok = hay_lower[..byte_start]
                .chars()
                .next_back()
                .is_none_or(|c| !is_word_boundary_char(c));
            let next_ok = hay_lower[byte_end..]
                .chars()
                .next()
                .is_none_or(|c| !is_word_boundary_char(c));
            prev_ok && next_ok
        };

        if boundary_ok {
            let char_start = hay_lower[..byte_start].chars().count();
            results.push((char_start, char_start + needle_chars));
        }

        // Advance past the first character of this match.
        let step = hay_lower[byte_start..]
            .chars()
            .next()
            .map_or(1, char::len_utf8);
        search_from = byte_start + step;
    }

    results
}

/// Find all character-offset spans `(char_start, char_end)` matching `canonical_keys` across
/// contiguous non-punctuation [`MorphToken`] runs inside `text`.
fn verify_mr_occurrences_in_tokens(
    text: &str,
    tokens: &[MorphToken],
    canonical_keys: &[String],
) -> Vec<(usize, usize)> {
    let m = canonical_keys.len();
    if m == 0 || text.is_empty() || tokens.is_empty() {
        return Vec::new();
    }

    let non_punct: Vec<&MorphToken> = tokens
        .iter()
        .filter(|t| {
            t.role != MorphRole::Punctuation && !t.canonical_key.is_empty() && t.is_valid_in(text)
        })
        .collect();
    if non_punct.len() < m {
        return Vec::new();
    }

    let mut results = Vec::new();
    for start in 0..=(non_punct.len() - m) {
        let win = &non_punct[start..start + m];
        let keys_match = win
            .iter()
            .zip(canonical_keys.iter())
            .all(|(tok, key)| tok.canonical_key == *key);
        if !keys_match {
            continue;
        }
        let gaps_clean = (0..(m - 1)).all(|k| {
            let prev_end = win[k].byte_end;
            let next_start = win[k + 1].byte_start;
            prev_end <= next_start && morph_gap_is_clean(&text[prev_end..next_start])
        });
        if !gaps_clean {
            continue;
        }

        let b_start = win[0].byte_start;
        let b_end = win[m - 1].byte_end;
        let c_start = text[..b_start].chars().count();
        let c_end = c_start + text[b_start..b_end].chars().count();
        results.push((c_start, c_end));
    }
    results
}

fn verify_mr_in_view(
    text: &str,
    tokens: &[MorphToken],
    canonical_phrase: &str,
    canonical_keys: &[String],
) -> Vec<(usize, usize)> {
    if !tokens.is_empty() && !canonical_keys.is_empty() {
        verify_mr_occurrences_in_tokens(text, tokens, canonical_keys)
    } else {
        verify_mr_occurrences_in_text(text, canonical_phrase)
    }
}

/// Ownership-consuming barrier that destroys [`EphemeralDocIR`] and emits [`SummaryProjection`].
pub struct ProjectionBarrier;

impl ProjectionBarrier {
    /// Consume `doc_ir` by value, discard all unselected sentences (including their [`MorphToken`]s)
    /// and document-wide statistics, re-verify candidate maximal repeat spans strictly inside
    /// `title_view` and selected `body_views`, and return an isolated [`SummaryProjection`].
    pub fn project(
        doc_ir: EphemeralDocIR,
        selected_indices: &[usize],
        sent_joiner: &str,
    ) -> Result<SummaryProjection, BarrierError> {
        let sentence_count = doc_ir.sentences.len();
        let mut ordered_selected = BTreeSet::new();
        for &idx in selected_indices {
            if idx >= sentence_count {
                return Err(BarrierError::SentenceIndexOutOfBounds {
                    index: idx,
                    sentence_count,
                });
            }
            ordered_selected.insert(idx);
        }

        let EphemeralDocIR {
            title_view,
            sentences,
            doc_isf_counts,
            candidate_mrs,
            mut exec_counters,
        } = doc_ir;

        // Explicitly drop full-document ISF statistics at the barrier boundary.
        drop(doc_isf_counts);

        let joiner_char_len = sent_joiner.chars().count();
        let mut body_views = Vec::with_capacity(ordered_selected.len());
        let mut summary_spans = Vec::with_capacity(ordered_selected.len());
        let mut char_cursor = 0usize;

        for (pos, sentence) in sentences.into_iter().enumerate() {
            if ordered_selected.contains(&pos) {
                let DocSentence {
                    sentence_index,
                    block_id,
                    text,
                    token_count,
                    tokens,
                    concept_ids,
                } = sentence;
                if !body_views.is_empty() {
                    char_cursor += joiner_char_len;
                }
                let sent_chars = text.chars().count();
                let span = SummarySpan {
                    kind: SummarySpanKind::Sentence,
                    sentence_index: Some(sentence_index),
                    char_start: char_cursor,
                    char_end: char_cursor + sent_chars,
                    phrase: String::new(),
                };
                char_cursor += sent_chars;
                body_views.push(SelectedSentenceView {
                    sentence_index,
                    block_id,
                    text,
                    token_count,
                    tokens,
                    concept_ids,
                });
                summary_spans.push(span);
            }
            // Unselected `sentence` (along with its `tokens` and `concept_ids`) drops immediately at scope exit.
        }

        // Re-verify candidate maximal repeats exclusively against title_view and selected body_views.
        let mut dedup_mrs: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for cand in candidate_mrs {
            let norm_mr: String = cand.canonical_phrase.trim().nfc().collect();
            if norm_mr.is_empty() {
                continue;
            }
            let key_mr = if cand.canonical_keys.is_empty() {
                norm_mr.to_lowercase().nfc().collect()
            } else {
                norm_mr
            };
            dedup_mrs
                .entry(key_mr)
                .and_modify(|existing| {
                    if existing.is_empty() && !cand.canonical_keys.is_empty() {
                        *existing = cand.canonical_keys.clone();
                    }
                })
                .or_insert(cand.canonical_keys);
        }

        for (mr_phrase, mr_keys) in dedup_mrs {
            for (cs, ce) in
                verify_mr_in_view(&title_view.text, &title_view.tokens, &mr_phrase, &mr_keys)
            {
                summary_spans.push(SummarySpan {
                    kind: SummarySpanKind::MaximalRepeat,
                    sentence_index: None,
                    char_start: cs,
                    char_end: ce,
                    phrase: mr_phrase.clone(),
                });
            }
            for view in &body_views {
                for (cs, ce) in verify_mr_in_view(&view.text, &view.tokens, &mr_phrase, &mr_keys) {
                    summary_spans.push(SummarySpan {
                        kind: SummarySpanKind::MaximalRepeat,
                        sentence_index: Some(view.sentence_index),
                        char_start: cs,
                        char_end: ce,
                        phrase: mr_phrase.clone(),
                    });
                }
            }
        }

        exec_counters.selected_sentence_count = body_views.len();

        Ok(SummaryProjection {
            title_view,
            body_views,
            summary_spans,
            exec_counters,
            _seal: BarrierSeal(()),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::types::{CandidateMr, ExecCounters, TitleView};

    fn tok(text: &str, start: usize, end: usize, key: &str) -> MorphToken {
        MorphToken {
            byte_start: start,
            byte_end: end,
            surface: text[start..end].to_owned(),
            canonical_key: key.to_owned(),
            role: MorphRole::Content,
        }
    }

    fn sample_doc_ir() -> EphemeralDocIR {
        let mut doc_isf_counts = BTreeMap::new();
        doc_isf_counts.insert("secret_dropped_term".to_owned(), 3);
        doc_isf_counts.insert("kept_term".to_owned(), 1);

        let t_text = "Headline kept sentence";
        let s0_text = "First kept sentence.";
        let s1_text = "Dropped middle sentence with secret dropped phrase.";
        let s2_text = "Third kept sentence.";

        EphemeralDocIR {
            title_view: TitleView {
                text: t_text.to_owned(),
                token_count: 3,
                tokens: vec![
                    tok(t_text, 0, 8, "headline"),
                    tok(t_text, 9, 13, "keep"),
                    tok(t_text, 14, 22, "sentence"),
                ],
                concept_ids: vec![100_100],
                truncated: false,
            },
            sentences: vec![
                DocSentence {
                    sentence_index: 0,
                    block_id: 0,
                    text: s0_text.to_owned(),
                    token_count: 3,
                    tokens: vec![
                        tok(s0_text, 0, 5, "first"),
                        tok(s0_text, 6, 10, "keep"),
                        tok(s0_text, 11, 19, "sentence"),
                    ],
                    concept_ids: vec![100_120],
                },
                DocSentence {
                    sentence_index: 1,
                    block_id: 0,
                    text: s1_text.to_owned(),
                    token_count: 7,
                    tokens: vec![
                        tok(s1_text, 29, 35, "secret"),
                        tok(s1_text, 36, 43, "drop"),
                        tok(s1_text, 44, 50, "phrase"),
                    ],
                    concept_ids: vec![300_999],
                },
                DocSentence {
                    sentence_index: 2,
                    block_id: 1,
                    text: s2_text.to_owned(),
                    token_count: 3,
                    tokens: vec![
                        tok(s2_text, 0, 5, "third"),
                        tok(s2_text, 6, 10, "keep"),
                        tok(s2_text, 11, 19, "sentence"),
                    ],
                    concept_ids: vec![100_140],
                },
            ],
            doc_isf_counts,
            candidate_mrs: vec![
                CandidateMr {
                    canonical_phrase: "keep sentence".to_owned(),
                    canonical_keys: vec!["keep".to_owned(), "sentence".to_owned()],
                },
                CandidateMr {
                    canonical_phrase: "secret drop phrase".to_owned(),
                    canonical_keys: vec![
                        "secret".to_owned(),
                        "drop".to_owned(),
                        "phrase".to_owned(),
                    ],
                },
            ],
            exec_counters: ExecCounters {
                input_sentence_count: 3,
                selected_sentence_count: 0,
                body_total_tokens: 240,
                summary_token_count: 7,
                token_budget: 144,
                greedy_steps: 2,
                title_truncated: false,
                unresolved_anaphora_count: 0,
                trimmed_connectives: 0,
            },
        }
    }

    #[test]
    fn barrier_discards_unselected_sentences_tokens_and_unverified_mrs() {
        let ir = sample_doc_ir();
        let proj = ProjectionBarrier::project(ir, &[2, 0, 2], " ").expect("projection must pass");

        assert_eq!(proj.body_views.len(), 2);
        assert_eq!(proj.body_views[0].sentence_index, 0);
        assert_eq!(proj.body_views[1].sentence_index, 2);
        assert_eq!(proj.exec_counters.selected_sentence_count, 2);

        // Verify dropped sentence tokens and concepts never survive in SummaryProjection.
        assert!(proj
            .body_views
            .iter()
            .flat_map(|v| v.tokens.iter())
            .all(|t| t.canonical_key != "secret" && t.canonical_key != "drop"));
        assert!(proj
            .body_views
            .iter()
            .flat_map(|v| v.concept_ids.iter())
            .all(|&cid| cid != 300_999));

        let joined = proj.joined_summary_text(" ");
        assert_eq!(joined, "First kept sentence. Third kept sentence.");
        assert!(!joined.contains("secret"));

        let sentence_spans: Vec<&SummarySpan> = proj
            .summary_spans
            .iter()
            .filter(|s| s.kind == SummarySpanKind::Sentence)
            .collect();
        assert_eq!(sentence_spans.len(), 2);
        assert_eq!(sentence_spans[0].char_start, 0);
        assert_eq!(sentence_spans[0].char_end, 20);
        assert_eq!(sentence_spans[1].char_start, 21);
        assert_eq!(sentence_spans[1].char_end, 41);

        let mr_spans: Vec<&SummarySpan> = proj
            .summary_spans
            .iter()
            .filter(|s| s.kind == SummarySpanKind::MaximalRepeat)
            .collect();
        assert_eq!(mr_spans.len(), 3);
        assert!(mr_spans.iter().all(|s| s.phrase == "keep sentence"));
    }

    #[test]
    fn barrier_rejects_out_of_bounds_index() {
        let ir = sample_doc_ir();
        let err = ProjectionBarrier::project(ir, &[0, 5], " ").unwrap_err();
        assert_eq!(
            err,
            BarrierError::SentenceIndexOutOfBounds {
                index: 5,
                sentence_count: 3,
            }
        );
    }
}
