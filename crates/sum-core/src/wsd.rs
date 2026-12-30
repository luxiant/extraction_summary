//! Monosemous-anchor 1–2 hop deterministic Word Sense Disambiguation (D-32).
//!
//! Disambiguates polysemous lexical candidates without ML weights or randomized state:
//! 1. **Stage 1 (Anchor Placement)**: Tokens with `candidates.len() == 1` become fixed
//!    monosemous anchors recording `(concept_id, sent_order, block_id)`. Documents with
//!    zero monosemous anchors terminate safely with zero resolved concepts.
//! 2. **Stage 2 (Polysemous Disambiguation)**: Tokens with `candidates.len() >= 2` search
//!    same-block anchors first (`ontology_dist <= 2`), falling back to document-wide anchors
//!    only when no same-block anchor connects within 2 hops. Ties break strictly by
//!    `(ontology_dist, earliest_anchor_sent_order, concept_id)` ascending. Unconnected
//!    polysemous tokens remain `None` to prevent sense pollution.
//! 3. **Stage 3 (Ontology Edge Assembly)**: Emits per-segment resolved `concept_ids`,
//!    term-frequency maps for `FeatureTier::Cili` unifying synonyms, and sorted 1-hop
//!    (`gamma_onto_1 = 0.25`) / 2-hop (`gamma_onto_2 = 0.10`) ontology relations.

use std::collections::{BTreeMap, BTreeSet};

use crate::concept::ConceptOntology;
use crate::config::PipelineConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MonosemousAnchor {
    concept_id: u64,
    /// `0` for title anchors, `sentence_index + 1` for body sentence anchors.
    sent_order: usize,
    /// `None` for title anchors, `Some(block_of[sentence_index])` for body sentence anchors.
    block_id: Option<usize>,
}

/// Complete deterministic WSD output for a single document.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WsdOutput {
    /// Per-token resolved concept ID aligned 1:1 with `title_token_candidates`.
    pub title_token_resolved: Vec<Option<u64>>,
    /// Deduplicated ascending resolved concept IDs in the title.
    pub title_concepts: Vec<u64>,
    /// Resolved concept term frequencies in the title.
    pub title_concept_tf: BTreeMap<u64, u32>,
    /// Per-token resolved concept IDs aligned 1:1 with `sentence_token_candidates[s_idx]`.
    pub sentence_token_resolved: Vec<Vec<Option<u64>>>,
    /// Deduplicated ascending resolved concept IDs per body sentence (`0..N`).
    pub sentence_concepts: Vec<Vec<u64>>,
    /// Resolved concept term frequencies per body sentence (`0..N`).
    pub sentence_concept_tf: Vec<BTreeMap<u64, u32>>,
    /// Deduplicated ascending resolved concept IDs across title and all body sentences.
    pub unique_concepts: Vec<u64>,
    /// Sorted `(cid_u, cid_v, edge_weight)` pairs (`cid_u < cid_v`) with 1-hop (`cfg.gamma.0`)
    /// and 2-hop (`cfg.gamma.1`) ontology weights.
    pub concept_relations: Vec<(u64, u64, f64)>,
}

impl WsdOutput {
    fn empty_for_shape(
        title_token_candidates: &[Vec<u64>],
        sentence_token_candidates: &[Vec<Vec<u64>>],
    ) -> Self {
        let n = sentence_token_candidates.len();
        Self {
            title_token_resolved: vec![None; title_token_candidates.len()],
            title_concepts: Vec::new(),
            title_concept_tf: BTreeMap::new(),
            sentence_token_resolved: sentence_token_candidates
                .iter()
                .map(|toks| vec![None; toks.len()])
                .collect(),
            sentence_concepts: vec![Vec::new(); n],
            sentence_concept_tf: vec![BTreeMap::new(); n],
            unique_concepts: Vec::new(),
            concept_relations: Vec::new(),
        }
    }
}

/// Evaluate candidate `concept_id`s against `anchors_iter` and select the unique winner
/// under the strict total order `(ontology_dist, earliest_anchor_sent_order, concept_id)`.
fn resolve_against_anchors<'a, O, I>(
    ontology: &O,
    candidates: &[u64],
    anchors: &'a [MonosemousAnchor],
    anchor_filter: I,
) -> Option<u64>
where
    O: ConceptOntology,
    I: Fn(&'a MonosemousAnchor) -> bool,
{
    let mut best_tuple: Option<(u8, usize, u64)> = None;

    for &cid in candidates {
        let mut best_for_cid: Option<(u8, usize)> = None;
        for anchor in anchors.iter().filter(|a| anchor_filter(a)) {
            if let Some(dist) = ontology.shortest_distance_upto_2(cid, anchor.concept_id) {
                if dist <= 2 {
                    let pair = (dist, anchor.sent_order);
                    if best_for_cid.is_none_or(|prev| pair < prev) {
                        best_for_cid = Some(pair);
                        if pair == (0, 0) {
                            break;
                        }
                    }
                }
            }
        }
        if let Some((dist, earliest_sent)) = best_for_cid {
            let cand_tuple = (dist, earliest_sent, cid);
            if best_tuple.is_none_or(|prev| cand_tuple < prev) {
                best_tuple = Some(cand_tuple);
            }
        }
    }

    best_tuple.map(|(_, _, cid)| cid)
}

fn disambiguate_single_token<O: ConceptOntology>(
    ontology: &O,
    candidates: &[u64],
    tok_block: Option<usize>,
    anchors: &[MonosemousAnchor],
) -> Option<u64> {
    match candidates.len() {
        0 => None,
        1 => Some(candidates[0]),
        _ => {
            // 1st search scope: same discourse block anchors (`ontology_dist <= 2`).
            if let Some(b_id) = tok_block {
                if let Some(winner) =
                    resolve_against_anchors(ontology, candidates, anchors, |a| {
                        a.block_id == Some(b_id)
                    })
                {
                    return Some(winner);
                }
            }
            // 2nd search scope: document-wide anchors (`ontology_dist <= 2`).
            resolve_against_anchors(ontology, candidates, anchors, |_| true)
        }
    }
}

/// Run 3-stage monosemous-anchor deterministic WSD across title and body sentence tokens.
#[must_use]
pub fn disambiguate_document_concepts<O: ConceptOntology>(
    cfg: &PipelineConfig,
    ontology: &O,
    title_token_candidates: &[Vec<u64>],
    sentence_token_candidates: &[Vec<Vec<u64>>],
    block_of: &[usize],
) -> WsdOutput {
    let n = sentence_token_candidates.len();
    debug_assert_eq!(n, block_of.len());

    // Stage 1: Collect monosemous anchors (`candidates.len() == 1`).
    let mut anchors: Vec<MonosemousAnchor> = Vec::new();
    for cands in title_token_candidates {
        if cands.len() == 1 {
            anchors.push(MonosemousAnchor {
                concept_id: cands[0],
                sent_order: 0,
                block_id: None,
            });
        }
    }
    for (s_idx, sent_cands) in sentence_token_candidates.iter().enumerate() {
        let blk = block_of.get(s_idx).copied().unwrap_or(0);
        for cands in sent_cands {
            if cands.len() == 1 {
                anchors.push(MonosemousAnchor {
                    concept_id: cands[0],
                    sent_order: s_idx + 1,
                    block_id: Some(blk),
                });
            }
        }
    }

    // Degenerate documents with zero monosemous anchors terminate safely with 0 resolved concepts.
    if anchors.is_empty() {
        return WsdOutput::empty_for_shape(title_token_candidates, sentence_token_candidates);
    }

    // Stage 2: Disambiguate title and body sentence tokens.
    let mut unique_set: BTreeSet<u64> = BTreeSet::new();

    let mut title_token_resolved = Vec::with_capacity(title_token_candidates.len());
    let mut title_concept_tf: BTreeMap<u64, u32> = BTreeMap::new();
    for cands in title_token_candidates {
        let resolved = disambiguate_single_token(ontology, cands, None, &anchors);
        if let Some(cid) = resolved {
            *title_concept_tf.entry(cid).or_insert(0) += 1;
            unique_set.insert(cid);
        }
        title_token_resolved.push(resolved);
    }
    let title_concepts: Vec<u64> = title_concept_tf.keys().copied().collect();

    let mut sentence_token_resolved = Vec::with_capacity(n);
    let mut sentence_concepts = Vec::with_capacity(n);
    let mut sentence_concept_tf = Vec::with_capacity(n);

    for (s_idx, sent_cands) in sentence_token_candidates.iter().enumerate() {
        let blk = Some(block_of.get(s_idx).copied().unwrap_or(0));
        let mut tok_res = Vec::with_capacity(sent_cands.len());
        let mut tf_map: BTreeMap<u64, u32> = BTreeMap::new();

        for cands in sent_cands {
            let resolved = disambiguate_single_token(ontology, cands, blk, &anchors);
            if let Some(cid) = resolved {
                *tf_map.entry(cid).or_insert(0) += 1;
                unique_set.insert(cid);
            }
            tok_res.push(resolved);
        }

        let s_concepts: Vec<u64> = tf_map.keys().copied().collect();
        sentence_token_resolved.push(tok_res);
        sentence_concepts.push(s_concepts);
        sentence_concept_tf.push(tf_map);
    }

    // Stage 3: Build sorted 1-hop (`gamma.0 = 0.25`) and 2-hop (`gamma.1 = 0.10`) ontology edges.
    let unique_concepts: Vec<u64> = unique_set.into_iter().collect();
    let mut concept_relations: Vec<(u64, u64, f64)> = Vec::new();
    let gamma_1 = cfg.gamma.0;
    let gamma_2 = cfg.gamma.1;

    for i in 0..unique_concepts.len() {
        let u = unique_concepts[i];
        for &v in &unique_concepts[(i + 1)..] {
            match ontology.shortest_distance_upto_2(u, v) {
                Some(1) if gamma_1 > 0.0 => concept_relations.push((u, v, gamma_1)),
                Some(2) if gamma_2 > 0.0 => concept_relations.push((u, v, gamma_2)),
                _ => {}
            }
        }
    }

    WsdOutput {
        title_token_resolved,
        title_concepts,
        title_concept_tf,
        sentence_token_resolved,
        sentence_concepts,
        sentence_concept_tf,
        unique_concepts,
        concept_relations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::concept::tests::build_test_exsumci1_bytes;
    use crate::concept::ConceptIndex;

    fn sample_bank_index() -> ConceptIndex {
        // 100_120 = financial bank <-> 100_110 (lender) <-> 100_130 (credit)
        // 200_120 = riverbank <-> 200_110 (levee) <-> 200_130 (flood)
        let bytes = build_test_exsumci1_bytes(
            &[
                ("eng", "bank", &[100_120, 200_120][..]),
                ("eng", "lender", &[100_110][..]),
                ("eng", "credit", &[100_130][..]),
                ("eng", "levee", &[200_110][..]),
                ("eng", "flood", &[200_130][..]),
            ],
            &[
                (100_120, 100_110),
                (100_110, 100_130),
                (200_120, 200_110),
                (200_110, 200_130),
            ],
        );
        ConceptIndex::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn wsd_diverges_polysemous_bank_between_financial_and_riverbank_anchors() {
        let cfg = PipelineConfig::default();
        let idx = sample_bank_index();

        // Financial context: "bank" [100_120, 200_120] + 2-hop monosemous anchor "credit" [100_130].
        let fin = disambiguate_document_concepts(
            &cfg,
            &idx,
            &[],
            &[vec![vec![100_120, 200_120], vec![100_130]]],
            &[0],
        );
        assert_eq!(fin.sentence_concepts, vec![vec![100_120, 100_130]]);
        assert_eq!(fin.concept_relations, vec![(100_120, 100_130, cfg.gamma.1)]);

        // River hydrology context: "bank" [100_120, 200_120] + 1-hop anchor "levee" [200_110].
        let riv = disambiguate_document_concepts(
            &cfg,
            &idx,
            &[],
            &[vec![vec![100_120, 200_120], vec![200_110]]],
            &[0],
        );
        assert_eq!(riv.sentence_concepts, vec![vec![200_110, 200_120]]);
        assert_eq!(riv.concept_relations, vec![(200_110, 200_120, cfg.gamma.0)]);
    }

    #[test]
    fn wsd_prefers_same_block_anchor_and_respects_strict_tie_break_order() {
        let cfg = PipelineConfig::default();
        let idx = sample_bank_index();

        // Block 0 has an early river anchor (sent 0: 200_110, 1-hop to 200_120).
        // Block 1 has "bank" (sent 1) and a 2-hop financial anchor (sent 1: 100_130, 2-hop to 100_120).
        // Same-block priority must resolve "bank" in Block 1 to financial `100_120`!
        let block_scoped = disambiguate_document_concepts(
            &cfg,
            &idx,
            &[],
            &[
                vec![vec![200_110]],
                vec![vec![100_120, 200_120], vec![100_130]],
            ],
            &[0, 1],
        );
        assert_eq!(block_scoped.sentence_concepts[1], vec![100_120, 100_130]);

        // Same block, equal 1-hop distance, tie broken by `earliest_anchor_sent_idx`:
        // Sent 0 has `200_110` (1-hop to `200_120`), Sent 2 has `100_110` (1-hop to `100_120`).
        // Sent 1 "bank" shares Block 0 with both -> resolves to `200_120` because sent 0 < sent 2!
        let tie_by_sent = disambiguate_document_concepts(
            &cfg,
            &idx,
            &[],
            &[
                vec![vec![200_110]],
                vec![vec![100_120, 200_120]],
                vec![vec![100_110]],
            ],
            &[0, 0, 0],
        );
        assert_eq!(tie_by_sent.sentence_concepts[1], vec![200_120]);

        // Degenerate document with zero monosemous anchors -> 0 concepts resolved.
        let no_anchor = disambiguate_document_concepts(
            &cfg,
            &idx,
            &[],
            &[vec![vec![100_120, 200_120]]],
            &[0],
        );
        assert!(no_anchor.unique_concepts.is_empty());
        assert!(no_anchor.sentence_concepts[0].is_empty());
    }
}
