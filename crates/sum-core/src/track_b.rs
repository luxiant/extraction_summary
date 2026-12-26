//! `SummaryProjection`-isolated Track B sparse feature engine, filter slot extractor,
//! integer NID / compression telemetry, and quality gate evaluator.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

use crate::config::PipelineConfig;
use crate::features::{extract_lex_term_counts, extract_segment_slots};
use crate::hash::{build_sparse_vector, encode_sparse_index};
use crate::sais::is_unspaced_script_char;
use crate::types::{
    FilterSlots, GateReason, GateResult, GateVerdict, QualityTelemetry, SparseDomain, SparseTerm,
    SummaryProjection, SummarySpanKind, TrackBOutput,
};

#[derive(Debug, Clone, Copy)]
struct SummaryTermStat {
    tf_sum: usize,
    base_type_weight: i64,
    type_rank: u8,
    zone_boost: i64,
}

fn update_term_stat(
    table: &mut BTreeMap<String, SummaryTermStat>,
    term: String,
    tf_inc: usize,
    base_type_weight: i64,
    type_rank: u8,
    zone_boost: i64,
) {
    if term.is_empty() || tf_inc == 0 {
        return;
    }
    let entry = table.entry(term).or_insert(SummaryTermStat {
        tf_sum: 0,
        base_type_weight,
        type_rank,
        zone_boost,
    });
    entry.tf_sum += tf_inc;
    if type_rank < entry.type_rank || (type_rank == entry.type_rank && base_type_weight > entry.base_type_weight) {
        entry.type_rank = type_rank;
        entry.base_type_weight = base_type_weight;
    }
    if zone_boost > entry.zone_boost {
        entry.zone_boost = zone_boost;
    }
}

/// Compute integer normalized n-gram redundancy (`0..=1_000_000` ppm) strictly inside
/// `title_view + body_views` using word bigrams for spaced scripts and character 3-grams for CJK.
fn compute_summary_nid_ppm(projection: &SummaryProjection) -> u64 {
    let mut spaced_tokens: Vec<String> = Vec::new();
    let mut cjk_trigrams: Vec<String> = Vec::new();

    let mut collect_from = |text: &str| {
        let lower_nfc: String = text.to_lowercase().nfc().collect();
        for w in lower_nfc.unicode_words() {
            if w.chars().any(char::is_alphanumeric) && !w.chars().all(is_unspaced_script_char) {
                spaced_tokens.push(w.to_owned());
            }
        }
        let mut run: Vec<char> = Vec::new();
        for ch in lower_nfc.chars() {
            if is_unspaced_script_char(ch) {
                run.push(ch);
            } else {
                if run.len() >= 3 {
                    for win in run.windows(3) {
                        cjk_trigrams.push(win.iter().collect());
                    }
                }
                run.clear();
            }
        }
        if run.len() >= 3 {
            for win in run.windows(3) {
                cjk_trigrams.push(win.iter().collect());
            }
        }
    };

    if !projection.title_view.text.is_empty() {
        collect_from(&projection.title_view.text);
    }
    for view in &projection.body_views {
        collect_from(&view.text);
    }

    let mut total_units = 0usize;
    let mut distinct_units = 0usize;

    if spaced_tokens.len() >= 2 {
        total_units += spaced_tokens.len() - 1;
        let mut uniq: BTreeSet<(&str, &str)> = BTreeSet::new();
        for win in spaced_tokens.windows(2) {
            uniq.insert((win[0].as_str(), win[1].as_str()));
        }
        distinct_units += uniq.len();
    }
    if !cjk_trigrams.is_empty() {
        total_units += cjk_trigrams.len();
        let uniq: BTreeSet<&str> = cjk_trigrams.iter().map(String::as_str).collect();
        distinct_units += uniq.len();
    }

    if total_units == 0 {
        return 0;
    }
    let duplicates = total_units.saturating_sub(distinct_units);
    (((duplicates as u128) * 1_000_000) / (total_units as u128)) as u64
}

/// Execute Stages B1, B2, and B3 strictly from an isolated [`SummaryProjection`].
#[must_use]
pub fn evaluate_track_b(
    projection: &SummaryProjection,
    cfg: &PipelineConfig,
    lang: &str,
    stopwords: &BTreeSet<String>,
    routed_plugin_id: &str,
    routed_type: &str,
) -> (TrackBOutput, QualityTelemetry, GateResult) {
    let mut term_table: BTreeMap<String, SummaryTermStat> = BTreeMap::new();
    let mut quantities_set: BTreeSet<String> = BTreeSet::new();
    let mut dates_set: BTreeSet<String> = BTreeSet::new();
    let mut entities_set: BTreeSet<String> = BTreeSet::new();

    // Build mapping from original sentence_index -> zone boost (`body_views[0]` gets zone_boost.1 = 120).
    let lead_sentence_index = projection.body_views.first().map(|v| v.sentence_index);

    let mut ingest_segment = |text: &str, zone_boost: i64| {
        if text.trim().is_empty() {
            return;
        }
        // General content lexical terms / CJK 2..=3-grams (`type_rank = 3`, `BaseType = 100`).
        for (term, tf) in extract_lex_term_counts(text, stopwords) {
            update_term_stat(
                &mut term_table,
                term,
                tf as usize,
                cfg.base_type.3,
                3,
                zone_boost,
            );
        }

        // Structured FACT slots (`Quantity`, `ExplicitDate`, `EntityAnchor`).
        let slots = extract_segment_slots(text, lang, stopwords);
        for hit in slots.quantities {
            let lower: String = hit.surface.to_lowercase().nfc().collect();
            quantities_set.insert(hit.surface);
            update_term_stat(&mut term_table, lower, 1, cfg.base_type.2, 2, zone_boost);
        }
        for hit in slots.explicit_dates {
            let lower: String = hit.surface.to_lowercase().nfc().collect();
            dates_set.insert(hit.surface);
            update_term_stat(&mut term_table, lower, 1, cfg.base_type.2, 2, zone_boost);
        }
        for hit in slots.entity_anchors {
            let lower: String = hit.surface.to_lowercase().nfc().collect();
            entities_set.insert(hit.surface);
            if hit.is_multiword {
                update_term_stat(&mut term_table, lower, 1, cfg.base_type.0, 0, zone_boost);
            } else {
                update_term_stat(&mut term_table, lower, 1, cfg.base_type.1, 1, zone_boost);
            }
        }
    };

    if !projection.title_view.text.is_empty() {
        ingest_segment(&projection.title_view.text, cfg.zone_boost.0);
    }
    for (pos, view) in projection.body_views.iter().enumerate() {
        let zone_boost = if pos == 0 {
            cfg.zone_boost.1
        } else {
            cfg.zone_boost.2
        };
        ingest_segment(&view.text, zone_boost);
    }

    // Re-verify `SummarySpanKind::MaximalRepeat` spans strictly against `projection` character slices.
    let mut mr_in_title: BTreeSet<String> = BTreeSet::new();
    let mut mr_in_body: BTreeSet<String> = BTreeSet::new();

    for span in &projection.summary_spans {
        if span.kind != SummarySpanKind::MaximalRepeat || span.phrase.is_empty() {
            continue;
        }
        let (target_text, zone_boost, is_title_zone) = match span.sentence_index {
            None => (&projection.title_view.text, cfg.zone_boost.0, true),
            Some(s_idx) => {
                let Some(view) = projection
                    .body_views
                    .iter()
                    .find(|v| v.sentence_index == s_idx)
                else {
                    continue;
                };
                let zb = if Some(s_idx) == lead_sentence_index {
                    cfg.zone_boost.1
                } else {
                    cfg.zone_boost.2
                };
                (&view.text, zb, false)
            }
        };

        // Re-verify exact character slice inside `target_text`.
        let chars: Vec<char> = target_text.chars().collect();
        if span.char_end > chars.len() || span.char_start >= span.char_end {
            continue;
        }
        let surface_slice: String = chars[span.char_start..span.char_end].iter().collect();
        let lower_slice: String = surface_slice.to_lowercase().nfc().collect();
        if lower_slice != span.phrase {
            continue;
        }
        if stopwords.contains(&lower_slice) {
            continue;
        }

        if is_title_zone {
            mr_in_title.insert(surface_slice.clone());
        } else {
            mr_in_body.insert(lower_slice.clone());
        }

        update_term_stat(
            &mut term_table,
            lower_slice,
            1,
            cfg.base_type.0,
            0,
            zone_boost,
        );
    }

    // Rule 4 entity anchors in Stage B2: verbatim title surface slices whose lowercased MR also
    // appears in selected summary body sentences.
    for title_surface in mr_in_title {
        let lower: String = title_surface.to_lowercase().nfc().collect();
        let is_multiword_or_cjk = title_surface.split_whitespace().count() >= 2
            || title_surface.chars().filter(|&c| is_unspaced_script_char(c)).count() >= 2;
        if is_multiword_or_cjk && mr_in_body.contains(&lower) {
            entities_set.insert(title_surface);
        }
    }

    // Compute raw weights `BaseType * ZoneBoost * g_tf(tf_sum)` and normalize to integer `ppm`.
    let mut raw_scored: Vec<(i64, u8, String)> = Vec::with_capacity(term_table.len());
    let mut max_raw: i64 = 0;

    for (term, stat) in term_table {
        let tf_bucket = stat.tf_sum.min(4);
        let raw_w = stat.base_type_weight * stat.zone_boost * cfg.g_tf[tf_bucket];
        if raw_w > 0 {
            if raw_w > max_raw {
                max_raw = raw_w;
            }
            raw_scored.push((raw_w, stat.type_rank, term));
        }
    }

    let mut normalized_terms: Vec<(i64, u8, String)> = if max_raw > 0 {
        raw_scored
            .into_iter()
            .map(|(raw_w, type_rank, term)| {
                let ppm = ((i128::from(raw_w) * 1_000_000 + i128::from(max_raw / 2))
                    / i128::from(max_raw)) as i64;
                (ppm.clamp(1, 1_000_000), type_rank, term)
            })
            .collect()
    } else {
        Vec::new()
    };

    // Strict total order: `(-weight_ppm, type_rank, nfc_utf8_bytes)`.
    normalized_terms.sort_by(|a, b| {
        Reverse(a.0)
            .cmp(&Reverse(b.0))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.as_bytes().cmp(b.2.as_bytes()))
    });
    if normalized_terms.len() > cfg.k_max {
        normalized_terms.truncate(cfg.k_max);
    }

    let sparse_terms: Vec<SparseTerm> = normalized_terms
        .into_iter()
        .map(|(weight_ppm, _, term)| {
            let index = encode_sparse_index(&term, SparseDomain::Lex);
            SparseTerm {
                term,
                domain: SparseDomain::Lex,
                index,
                weight_ppm,
            }
        })
        .collect();

    let (sparse_vector, hash_collisions) = build_sparse_vector(&sparse_terms);

    let filter_slots = FilterSlots {
        quantities: quantities_set.into_iter().collect(),
        explicit_dates: dates_set.into_iter().collect(),
        entity_anchors: entities_set.into_iter().collect(),
    };

    let track_b = TrackBOutput {
        sparse_terms,
        sparse_vector,
        concept_ids: Vec::new(),
        filter_slots,
    };

    let counters = &projection.exec_counters;
    let summary_nid_ppm = compute_summary_nid_ppm(projection);
    let compression_ratio_ppm = if counters.body_total_tokens > 0 {
        ((u128::from(counters.summary_token_count) * 1_000_000)
            / u128::from(counters.body_total_tokens)) as u64
    } else {
        0
    };

    // Stage B3 Gate Verdict evaluation.
    let mut reject_reasons: Vec<GateReason> = Vec::new();
    if projection.body_views.is_empty() {
        reject_reasons.push(GateReason::EmptySummary);
    }
    if counters.summary_token_count > cfg.b_max {
        reject_reasons.push(GateReason::TokenBudgetExceeded);
    }
    if !projection.body_views.is_empty() && track_b.sparse_terms.len() < cfg.min_sparse_terms {
        reject_reasons.push(GateReason::LowTermDensity);
    }
    if summary_nid_ppm > cfg.max_summary_nid_ppm {
        reject_reasons.push(GateReason::HighRepetitionSpam);
    }

    let gate = if !reject_reasons.is_empty() {
        GateResult {
            verdict: GateVerdict::Reject,
            reasons: reject_reasons,
        }
    } else {
        let mut flag_reasons: Vec<GateReason> = Vec::new();
        if counters.unresolved_anaphora_count > 0 {
            flag_reasons.push(GateReason::UnresolvedAnaphora);
        }
        if counters.title_truncated {
            flag_reasons.push(GateReason::TitleTruncated);
        }
        let verdict = if flag_reasons.is_empty() {
            GateVerdict::Pass
        } else {
            GateVerdict::PassWithFlag
        };
        GateResult {
            verdict,
            reasons: flag_reasons,
        }
    };

    let telemetry = QualityTelemetry {
        body_total_tokens: counters.body_total_tokens,
        input_sentence_count: counters.input_sentence_count,
        greedy_steps: counters.greedy_steps,
        hash_collisions,
        summary_nid_ppm,
        compression_ratio_ppm,
        unresolved_anaphora_count: counters.unresolved_anaphora_count,
        trimmed_connectives: counters.trimmed_connectives,
        routed_plugin_id: routed_plugin_id.to_owned(),
        routed_type: routed_type.to_owned(),
    };

    (track_b, telemetry, gate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::barrier::ProjectionBarrier;
    use crate::types::{DocSentence, EphemeralDocIR, ExecCounters, TitleView};

    #[test]
    fn track_b_normalizes_ppm_sorts_slots_and_blocks_dropped_sentence_leakage() {
        let cfg = PipelineConfig::default();
        let stop = BTreeSet::from(["the".to_owned(), "in".to_owned(), "and".to_owned()]);

        let doc_ir = EphemeralDocIR {
            title_view: TitleView {
                text: "European Central Bank 2026 Outlook".to_owned(),
                token_count: 5,
                tokens: vec![],
                truncated: false,
            },
            sentences: vec![
                DocSentence {
                    sentence_index: 0,
                    block_id: 0,
                    text: "The European Central Bank projected 3.5% output growth in 2026-Q1.".to_owned(),
                    token_count: 10,
                    tokens: vec![],
                },
                DocSentence {
                    sentence_index: 1,
                    block_id: 0,
                    text: "Dropped sentence mentioning ZxqvLeakCorp and $999B on 2025-12-31.".to_owned(),
                    token_count: 9,
                    tokens: vec![],
                },
            ],
            doc_isf_counts: BTreeMap::new(),
            candidate_mr_phrases: vec![
                "european central bank".to_owned(),
                "zxqvleakcorp".to_owned(),
            ],
            exec_counters: ExecCounters {
                input_sentence_count: 2,
                selected_sentence_count: 1,
                body_total_tokens: 250,
                summary_token_count: 17,
                token_budget: 150,
                greedy_steps: 1,
                title_truncated: false,
                unresolved_anaphora_count: 0,
                trimmed_connectives: 0,
            },
        };

        let proj = ProjectionBarrier::project(doc_ir, &[0], " ").unwrap();
        let (tb, tel, gate) = evaluate_track_b(&proj, &cfg, "eng", &stop, "eng", "Type1Inflected");

        assert_eq!(gate.verdict, GateVerdict::Pass);
        assert_eq!(tel.compression_ratio_ppm, (17 * 1_000_000) / 250);
        assert_eq!(tb.sparse_terms[0].weight_ppm, 1_000_000);
        assert_eq!(tb.sparse_terms[0].term, "european central bank");

        assert!(tb.filter_slots.quantities.contains(&"3.5%".to_owned()));
        assert!(!tb.filter_slots.quantities.contains(&"$999B".to_owned()));
        assert!(tb.filter_slots.explicit_dates.contains(&"2026-Q1".to_owned()));
        assert!(!tb.filter_slots.explicit_dates.contains(&"2025-12-31".to_owned()));
        assert!(tb
            .filter_slots
            .entity_anchors
            .contains(&"European Central Bank".to_owned()));
        assert!(!tb
            .filter_slots
            .entity_anchors
            .iter()
            .any(|e| e.to_lowercase().contains("zxqvleakcorp")));
    }
}
