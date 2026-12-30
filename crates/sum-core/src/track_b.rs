//! `SummaryProjection`-isolated Track B sparse feature engine, filter slot extractor,
//! integer NID / compression telemetry, and quality gate evaluator.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

use crate::config::PipelineConfig;
use crate::features::{
    extract_lex_terms_with_surface, extract_segment_slots_with_tokens, fold_arabic_key,
};
use crate::hash::{build_sparse_vector, encode_sparse_index};
use crate::sais::is_unspaced_script_char;
use crate::types::{
    FilterSlots, GateReason, GateResult, GateVerdict, MorphToken, QualityTelemetry, SparseDomain,
    SparseTerm, SparseVector, SummaryProjection, SummarySpanKind, TrackBOutput,
};

#[derive(Debug, Clone)]
struct SummaryTermStat {
    tf_sum: usize,
    base_type_weight: i64,
    type_rank: u8,
    zone_boost: i64,
    first_pos: (usize, usize),
    matched_surface: String,
}

#[allow(clippy::too_many_arguments)]
fn update_term_stat(
    table: &mut BTreeMap<String, SummaryTermStat>,
    term: String,
    matched_surface: String,
    pos: (usize, usize),
    tf_inc: usize,
    base_type_weight: i64,
    type_rank: u8,
    zone_boost: i64,
) {
    if term.trim().is_empty() || matched_surface.is_empty() || tf_inc == 0 {
        return;
    }
    let entry = table.entry(term).or_insert_with(|| SummaryTermStat {
        tf_sum: 0,
        base_type_weight,
        type_rank,
        zone_boost,
        first_pos: pos,
        matched_surface: matched_surface.clone(),
    });
    entry.tf_sum += tf_inc;
    if type_rank < entry.type_rank
        || (type_rank == entry.type_rank && base_type_weight > entry.base_type_weight)
    {
        entry.type_rank = type_rank;
        entry.base_type_weight = base_type_weight;
    }
    if zone_boost > entry.zone_boost {
        entry.zone_boost = zone_boost;
    }
    if pos < entry.first_pos {
        entry.first_pos = pos;
        entry.matched_surface = matched_surface;
    }
}

/// Compute integer normalized n-gram redundancy (`0..=1_000_000` ppm) strictly inside
/// `title_view + body_views` using word bigrams for spaced scripts and character 3-grams for CJK/SE-Asian.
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

    let lead_sentence_index = projection.body_views.first().map(|v| v.sentence_index);

    let mut ingest_segment =
        |text: &str, tokens: &[MorphToken], zone_ord: usize, zone_boost: i64| {
            if text.trim().is_empty() {
                return;
            }
            // Content lexical terms (`MorphRole::Content` only when `tokens` is non-empty,
            // excluding `MorphRole::Function` particles/prepositions/clitics).
            for (term, (tf, byte_start, surface)) in
                extract_lex_terms_with_surface(text, tokens, stopwords, false)
            {
                update_term_stat(
                    &mut term_table,
                    term,
                    surface,
                    (zone_ord, byte_start),
                    tf as usize,
                    cfg.base_type.3,
                    3,
                    zone_boost,
                );
            }

            // Structured FACT slots (`Quantity`, `ExplicitDate`, `EntityAnchor`).
            let slots = extract_segment_slots_with_tokens(text, tokens, lang, stopwords);
            for hit in slots.quantities {
                let norm_term = fold_arabic_key(&hit.surface);
                let surface = hit.surface.clone();
                quantities_set.insert(hit.surface);
                update_term_stat(
                    &mut term_table,
                    norm_term,
                    surface,
                    (zone_ord, hit.byte_start),
                    1,
                    cfg.base_type.2,
                    2,
                    zone_boost,
                );
            }
            for hit in slots.explicit_dates {
                let norm_term = fold_arabic_key(&hit.surface);
                let surface = hit.surface.clone();
                dates_set.insert(hit.surface);
                update_term_stat(
                    &mut term_table,
                    norm_term,
                    surface,
                    (zone_ord, hit.byte_start),
                    1,
                    cfg.base_type.2,
                    2,
                    zone_boost,
                );
            }
            for hit in slots.entity_anchors {
                let norm_term = fold_arabic_key(&hit.surface);
                let surface = hit.surface.clone();
                entities_set.insert(hit.surface);
                let (bw, rank) = if hit.is_multiword {
                    (cfg.base_type.0, 0)
                } else {
                    (cfg.base_type.1, 1)
                };
                update_term_stat(
                    &mut term_table,
                    norm_term,
                    surface,
                    (zone_ord, hit.byte_start),
                    1,
                    bw,
                    rank,
                    zone_boost,
                );
            }
        };

    if !projection.title_view.text.is_empty() {
        ingest_segment(
            &projection.title_view.text,
            &projection.title_view.tokens,
            0,
            cfg.zone_boost.0,
        );
    }
    for (pos, view) in projection.body_views.iter().enumerate() {
        let zone_boost = if pos == 0 {
            cfg.zone_boost.1
        } else {
            cfg.zone_boost.2
        };
        ingest_segment(&view.text, &view.tokens, 1 + pos, zone_boost);
    }

    // Re-verify `SummarySpanKind::MaximalRepeat` spans strictly against `projection` character slices.
    let mut mr_in_title: BTreeMap<String, String> = BTreeMap::new();
    let mut mr_in_body: BTreeSet<String> = BTreeSet::new();

    for span in &projection.summary_spans {
        if span.kind != SummarySpanKind::MaximalRepeat || span.phrase.trim().is_empty() {
            continue;
        }
        let (target_text, target_tokens, zone_ord, zone_boost, is_title_zone) =
            match span.sentence_index {
                None => (
                    &projection.title_view.text,
                    projection.title_view.tokens.as_slice(),
                    0usize,
                    cfg.zone_boost.0,
                    true,
                ),
                Some(s_idx) => {
                    let Some((pos, view)) = projection
                        .body_views
                        .iter()
                        .enumerate()
                        .find(|(_, v)| v.sentence_index == s_idx)
                    else {
                        continue;
                    };
                    let zb = if Some(s_idx) == lead_sentence_index {
                        cfg.zone_boost.1
                    } else {
                        cfg.zone_boost.2
                    };
                    (&view.text, view.tokens.as_slice(), 1 + pos, zb, false)
                }
            };

        let char_offsets: Vec<(usize, char)> = target_text.char_indices().collect();
        if span.char_end > char_offsets.len() || span.char_start >= span.char_end {
            continue;
        }
        let byte_start = char_offsets[span.char_start].0;
        let byte_end = if span.char_end == char_offsets.len() {
            target_text.len()
        } else {
            char_offsets[span.char_end].0
        };
        let surface_slice = target_text[byte_start..byte_end].to_owned();

        if target_tokens.is_empty() {
            let lower_slice: String = surface_slice.to_lowercase().nfc().collect();
            if lower_slice != span.phrase {
                continue;
            }
        }
        if stopwords.contains(&span.phrase) {
            continue;
        }

        if is_title_zone {
            mr_in_title
                .entry(span.phrase.clone())
                .or_insert_with(|| surface_slice.clone());
        } else {
            mr_in_body.insert(span.phrase.clone());
        }

        update_term_stat(
            &mut term_table,
            span.phrase.clone(),
            surface_slice,
            (zone_ord, byte_start),
            1,
            cfg.base_type.0,
            0,
            zone_boost,
        );
    }

    // Rule 4 entity anchors in Stage B2: verbatim title surface slices whose canonical MR also
    // appears in selected summary body sentences.
    for (canonical_mr, title_surface) in mr_in_title {
        let is_multiword_or_cjk = title_surface.split_whitespace().count() >= 2
            || title_surface
                .chars()
                .filter(|&c| is_unspaced_script_char(c))
                .count()
                >= 2;
        if is_multiword_or_cjk && mr_in_body.contains(&canonical_mr) {
            entities_set.insert(title_surface);
        }
    }

    // Collect `SummaryScoped` resolved concept IDs (`title_view` + selected `body_views` only)
    // along with their summary-scoped `(tf_sum, max_zone_boost)` for optional `cili:` projection.
    let mut concept_stats: BTreeMap<u64, (usize, i64)> = BTreeMap::new();
    for &cid in &projection.title_view.concept_ids {
        let entry = concept_stats.entry(cid).or_insert((0, cfg.zone_boost.0));
        entry.0 += 1;
        entry.1 = entry.1.max(cfg.zone_boost.0);
    }
    for (pos, view) in projection.body_views.iter().enumerate() {
        let zb = if pos == 0 {
            cfg.zone_boost.1
        } else {
            cfg.zone_boost.2
        };
        for &cid in &view.concept_ids {
            let entry = concept_stats.entry(cid).or_insert((0, zb));
            entry.0 += 1;
            entry.1 = entry.1.max(zb);
        }
    }
    let concept_ids: Vec<u64> = concept_stats.keys().copied().collect();

    // Compute raw weights `BaseType * ZoneBoost * g_tf(tf_sum)` and normalize to integer `ppm`.
    let mut raw_scored: Vec<(i64, u8, String, String)> = Vec::with_capacity(term_table.len());
    let mut max_raw: i64 = 0;

    for (term, stat) in term_table {
        let tf_bucket = stat.tf_sum.min(4);
        let raw_w = stat.base_type_weight * stat.zone_boost * cfg.g_tf[tf_bucket];
        if raw_w > 0 {
            if raw_w > max_raw {
                max_raw = raw_w;
            }
            raw_scored.push((raw_w, stat.type_rank, term, stat.matched_surface));
        }
    }

    let mut normalized_terms: Vec<(i64, u8, String, String)> = if max_raw > 0 {
        raw_scored
            .into_iter()
            .map(|(raw_w, type_rank, term, matched_surface)| {
                let ppm = ((i128::from(raw_w) * 1_000_000 + i128::from(max_raw / 2))
                    / i128::from(max_raw)) as i64;
                (
                    ppm.clamp(1, 1_000_000),
                    type_rank,
                    term,
                    matched_surface,
                )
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
        .map(|(weight_ppm, _, term, matched_surface)| {
            let index = encode_sparse_index(&term, SparseDomain::Lex);
            SparseTerm {
                term,
                matched_surface,
                domain: SparseDomain::Lex,
                index,
                weight_ppm,
            }
        })
        .collect();

    let (mut sparse_vector, mut hash_collisions) = build_sparse_vector(&sparse_terms);

    if cfg.include_cili_in_sparse_vector && !concept_stats.is_empty() {
        let mut merged: BTreeMap<u32, i64> = sparse_vector
            .indices
            .iter()
            .copied()
            .zip(sparse_vector.values_ppm.iter().copied())
            .collect();

        // Scale `cili:<decimal>` weights deterministically into `1..=1_000_000` ppm.
        let mut max_cili_raw = max_raw;
        for &(tf_sum, zb) in concept_stats.values() {
            let raw_c = cfg.base_type.2 * zb * cfg.g_tf[tf_sum.min(4)];
            if raw_c > max_cili_raw {
                max_cili_raw = raw_c;
            }
        }
        let denom = max_cili_raw.max(1);

        for (&cid, &(tf_sum, zb)) in &concept_stats {
            let raw_c = cfg.base_type.2 * zb * cfg.g_tf[tf_sum.min(4)];
            let weight_ppm = (((i128::from(raw_c) * 1_000_000 + i128::from(denom / 2))
                / i128::from(denom)) as i64)
                .clamp(1, 1_000_000);
            let idx = encode_sparse_index(&cid.to_string(), SparseDomain::Cili);
            match merged.get_mut(&idx) {
                Some(existing) => {
                    *existing = (*existing).max(weight_ppm);
                    hash_collisions += 1;
                }
                None => {
                    merged.insert(idx, weight_ppm);
                }
            }
        }

        let mut indices = Vec::with_capacity(merged.len());
        let mut values_ppm = Vec::with_capacity(merged.len());
        for (idx, val) in merged {
            indices.push(idx);
            values_ppm.push(val);
        }
        sparse_vector = SparseVector {
            indices,
            values_ppm,
        };
    }

    let filter_slots = FilterSlots {
        quantities: quantities_set.into_iter().collect(),
        explicit_dates: dates_set.into_iter().collect(),
        entity_anchors: entities_set.into_iter().collect(),
    };

    let track_b = TrackBOutput {
        sparse_terms,
        sparse_vector,
        concept_ids,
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
    use crate::types::{
        CandidateMr, DocSentence, EphemeralDocIR, ExecCounters, MorphRole, TitleView,
    };

    #[test]
    fn track_b_normalizes_ppm_sorts_slots_and_blocks_dropped_sentence_leakage() {
        let cfg = PipelineConfig::default();
        let stop = BTreeSet::from(["the".to_owned(), "in".to_owned(), "and".to_owned()]);

        let doc_ir = EphemeralDocIR {
            title_view: TitleView {
                text: "European Central Bank 2026 Outlook".to_owned(),
                token_count: 5,
                tokens: vec![],
                concept_ids: vec![100_121],
                truncated: false,
            },
            sentences: vec![
                DocSentence {
                    sentence_index: 0,
                    block_id: 0,
                    text: "The European Central Bank projected 3.5% output growth in 2026-Q1."
                        .to_owned(),
                    token_count: 10,
                    tokens: vec![],
                    concept_ids: vec![100_120, 100_121],
                },
                DocSentence {
                    sentence_index: 1,
                    block_id: 0,
                    text: "Dropped sentence mentioning ZxqvLeakCorp and $999B on 2025-12-31."
                        .to_owned(),
                    token_count: 9,
                    tokens: vec![],
                    concept_ids: vec![300_999],
                },
            ],
            doc_isf_counts: BTreeMap::new(),
            candidate_mrs: vec![
                CandidateMr::phrase_only("european central bank"),
                CandidateMr::phrase_only("zxqvleakcorp"),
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
        assert_eq!(tb.sparse_terms[0].matched_surface, "European Central Bank");

        let scoped_nfc = format!(
            "{}\n{}",
            proj.title_view.text,
            proj.joined_summary_text(" ")
        );
        for item in &tb.sparse_terms {
            assert!(!item.term.trim().is_empty());
            assert!(scoped_nfc.contains(&item.matched_surface));
        }

        assert_eq!(tb.concept_ids, vec![100_120, 100_121]);
        assert!(!tb.concept_ids.contains(&300_999));

        // Verify optional `include_cili_in_sparse_vector = true` merges `cili:<decimal>` indices ascending.
        let mut cfg_cili = cfg.clone();
        cfg_cili.include_cili_in_sparse_vector = true;
        let (tb_cili, _, _) =
            evaluate_track_b(&proj, &cfg_cili, "eng", &stop, "eng", "Type1Inflected");
        let expected_cili_idx_1 = encode_sparse_index("100120", SparseDomain::Cili);
        let expected_cili_idx_2 = encode_sparse_index("100121", SparseDomain::Cili);
        assert!(tb_cili.sparse_vector.indices.contains(&expected_cili_idx_1));
        assert!(tb_cili.sparse_vector.indices.contains(&expected_cili_idx_2));
        assert!(!tb_cili
            .sparse_vector
            .indices
            .contains(&encode_sparse_index("300999", SparseDomain::Cili)));
        assert!(tb_cili
            .sparse_vector
            .indices
            .windows(2)
            .all(|w| w[0] < w[1]));

        assert!(tb.filter_slots.quantities.contains(&"3.5%".to_owned()));
        assert!(!tb.filter_slots.quantities.contains(&"$999B".to_owned()));
        assert!(tb.filter_slots.explicit_dates.contains(&"2026-Q1".to_owned()));
        assert!(!tb
            .filter_slots
            .explicit_dates
            .contains(&"2025-12-31".to_owned()));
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

    #[test]
    fn track_b_excludes_function_morphemes_and_binds_arabic_normalized_key_to_verbatim_surface() {
        let cfg = PipelineConfig::default();
        let s0 = "أَعْلَنَتِ الْوِزَارَةُ فِي الْمَصَانِعِ خُطَّةً شَامِلَةً.";
        let find_span = |sub: &str| -> (usize, usize) {
            let s = s0.find(sub).unwrap();
            (s, s + sub.len())
        };
        let (b0, e0) = find_span("أَعْلَنَتِ");
        let (b1, e1) = find_span("الْوِزَارَةُ");
        let (b2, e2) = find_span("فِي");
        let (b3, e3) = find_span("الْمَصَانِعِ");
        let (b4, e4) = find_span("خُطَّةً");
        let (b5, e5) = find_span("شَامِلَةً");

        let doc_ir = EphemeralDocIR {
            title_view: TitleView {
                text: String::new(),
                token_count: 0,
                tokens: vec![],
                concept_ids: vec![],
                truncated: false,
            },
            sentences: vec![DocSentence {
                sentence_index: 0,
                block_id: 0,
                text: s0.to_owned(),
                token_count: 8,
                tokens: vec![
                    MorphToken {
                        byte_start: b0,
                        byte_end: e0,
                        surface: s0[b0..e0].to_owned(),
                        canonical_key: "اعلن".to_owned(),
                        role: MorphRole::Content,
                    },
                    MorphToken {
                        byte_start: b1,
                        byte_end: e1,
                        surface: s0[b1..e1].to_owned(),
                        canonical_key: "وزارة".to_owned(),
                        role: MorphRole::Content,
                    },
                    MorphToken {
                        byte_start: b2,
                        byte_end: e2,
                        surface: s0[b2..e2].to_owned(),
                        canonical_key: "في".to_owned(),
                        role: MorphRole::Function,
                    },
                    MorphToken {
                        byte_start: b3,
                        byte_end: e3,
                        surface: s0[b3..e3].to_owned(),
                        canonical_key: "مصنع".to_owned(),
                        role: MorphRole::Content,
                    },
                    MorphToken {
                        byte_start: b4,
                        byte_end: e4,
                        surface: s0[b4..e4].to_owned(),
                        canonical_key: "خطة".to_owned(),
                        role: MorphRole::Content,
                    },
                    MorphToken {
                        byte_start: b5,
                        byte_end: e5,
                        surface: s0[b5..e5].to_owned(),
                        canonical_key: "شامل".to_owned(),
                        role: MorphRole::Content,
                    },
                ],
                concept_ids: vec![],
            }],
            doc_isf_counts: BTreeMap::new(),
            candidate_mrs: vec![],
            exec_counters: ExecCounters {
                input_sentence_count: 1,
                selected_sentence_count: 1,
                body_total_tokens: 210,
                summary_token_count: 10,
                token_budget: 120,
                greedy_steps: 1,
                title_truncated: false,
                unresolved_anaphora_count: 0,
                trimmed_connectives: 0,
            },
        };

        let proj = ProjectionBarrier::project(doc_ir, &[0], " ").unwrap();
        let (tb, _, gate) = evaluate_track_b(
            &proj,
            &cfg,
            "ara",
            &BTreeSet::new(),
            "ara",
            "Type3ArabicClitic",
        );
        assert_eq!(gate.verdict, GateVerdict::Pass);

        // Function token `في` must be excluded from sparse_terms.
        assert!(!tb.sparse_terms.iter().any(|t| t.term == "في"));
        // Normalized stem/lemma `مصنع` must carry verbatim vocalized `matched_surface` `الْمَصَانِعِ`.
        let factory_term = tb
            .sparse_terms
            .iter()
            .find(|t| t.term == "مصنع")
            .expect("content lemma must appear");
        assert_eq!(factory_term.matched_surface, "الْمَصَانِعِ");
        assert!(s0.contains(&factory_term.matched_surface));
    }
}
