//! Compile-time ownership barrier isolating Track B from unselected Track A document data.

use std::collections::BTreeSet;
use std::fmt;

use unicode_normalization::UnicodeNormalization;

use crate::types::{
    DocSentence, EphemeralDocIR, SelectedSentenceView, SummaryProjection, SummarySpan,
    SummarySpanKind,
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

/// Ownership-consuming barrier that destroys [`EphemeralDocIR`] and emits [`SummaryProjection`].
pub struct ProjectionBarrier;

impl ProjectionBarrier {
    /// Consume `doc_ir` by value, discard all unselected sentences and document-wide statistics,
    /// re-verify candidate maximal repeat spans strictly inside `title_view` and selected
    /// `body_views`, and return an isolated [`SummaryProjection`].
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
            candidate_mr_phrases,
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
                });
                summary_spans.push(span);
            }
        }

        // Re-verify candidate maximal repeat phrases exclusively against title_view and body_views.
        let mut dedup_mrs = BTreeSet::new();
        for raw_mr in candidate_mr_phrases {
            let norm_mr: String = raw_mr.trim().to_lowercase().nfc().collect();
            if !norm_mr.is_empty() {
                dedup_mrs.insert(norm_mr);
            }
        }
        for mr_phrase in dedup_mrs {
            for (cs, ce) in verify_mr_occurrences_in_text(&title_view.text, &mr_phrase) {
                summary_spans.push(SummarySpan {
                    kind: SummarySpanKind::MaximalRepeat,
                    sentence_index: None,
                    char_start: cs,
                    char_end: ce,
                    phrase: mr_phrase.clone(),
                });
            }
            for view in &body_views {
                for (cs, ce) in verify_mr_occurrences_in_text(&view.text, &mr_phrase) {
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
    use crate::types::{ExecCounters, TitleView};

    fn sample_doc_ir() -> EphemeralDocIR {
        let mut doc_isf_counts = BTreeMap::new();
        doc_isf_counts.insert("secret_dropped_term".to_owned(), 3);
        doc_isf_counts.insert("kept_term".to_owned(), 1);

        EphemeralDocIR {
            title_view: TitleView {
                text: "Headline kept sentence".to_owned(),
                token_count: 3,
                tokens: vec![
                    "headline".to_owned(),
                    "kept".to_owned(),
                    "sentence".to_owned(),
                ],
                truncated: false,
            },
            sentences: vec![
                DocSentence {
                    sentence_index: 0,
                    block_id: 0,
                    text: "First kept sentence.".to_owned(),
                    token_count: 3,
                    tokens: vec![
                        "first".to_owned(),
                        "kept".to_owned(),
                        "sentence".to_owned(),
                    ],
                },
                DocSentence {
                    sentence_index: 1,
                    block_id: 0,
                    text: "Dropped middle sentence with secret dropped phrase.".to_owned(),
                    token_count: 7,
                    tokens: vec!["secret".to_owned(), "dropped".to_owned()],
                },
                DocSentence {
                    sentence_index: 2,
                    block_id: 1,
                    text: "Third kept sentence.".to_owned(),
                    token_count: 3,
                    tokens: vec![
                        "third".to_owned(),
                        "kept".to_owned(),
                        "sentence".to_owned(),
                    ],
                },
            ],
            doc_isf_counts,
            candidate_mr_phrases: vec![
                "kept sentence".to_owned(),
                "secret dropped phrase".to_owned(),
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
    fn barrier_discards_unselected_sentences_and_unverified_mrs() {
        let ir = sample_doc_ir();
        let proj = ProjectionBarrier::project(ir, &[2, 0, 2], " ").expect("projection must pass");

        assert_eq!(proj.body_views.len(), 2);
        assert_eq!(proj.body_views[0].sentence_index, 0);
        assert_eq!(proj.body_views[1].sentence_index, 2);
        assert_eq!(proj.exec_counters.selected_sentence_count, 2);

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
        assert!(mr_spans.iter().all(|s| s.phrase == "kept sentence"));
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
