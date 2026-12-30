//! Static `WM = 6` working-memory lexical chain builder executing prior to Stage A3.

use std::cmp::Reverse;

use crate::config::PipelineConfig;
use crate::features::{compute_isf, DocumentFeatureBundle, FeatureTier};
use crate::stage_a3::{Chain, CHAINS_MAX};

/// Maximum inter-sentence distance (`s_{t+1} - s_t <= 6`) within a static working-memory lexical chain.
pub const WM_WINDOW: usize = 6;

/// Build up to `CHAINS_MAX = 2048` static `WM = 6` lexical chains from `FACT`, `MR`, and
/// high-ISF `LEX` features, ranked deterministically by `(-psi, earliest_sent_idx, canonical_key)`.
#[must_use]
pub fn build_static_lexical_chains(
    cfg: &PipelineConfig,
    num_sentences: usize,
    bundle: &DocumentFeatureBundle,
) -> Vec<Chain> {
    if num_sentences < 2 {
        return Vec::new();
    }

    // Build per-feature ascending sentence occurrence lists from sorted per-sentence postings.
    let mut feature_sentences: Vec<Vec<usize>> = vec![Vec::new(); bundle.catalog.len()];
    for (sent_idx, postings) in bundle.sentence_feature_tf.iter().enumerate() {
        for &(fid, _) in postings {
            feature_sentences[fid].push(sent_idx);
        }
    }

    let lex_df_ceiling = if num_sentences >= 5 {
        ((num_sentences * 3) / 4).max(2)
    } else {
        num_sentences
    };

    // `(raw_weight, earliest_sent_idx, canonical_chain_key, members)`
    let mut raw_chains: Vec<(f64, usize, String, Vec<usize>)> = Vec::new();

    for feat in &bundle.catalog {
        let occs = &feature_sentences[feat.feature_id];
        if occs.len() < 2 {
            continue;
        }
        if matches!(feat.tier, FeatureTier::Lex | FeatureTier::Cili) && feat.df > lex_df_ceiling {
            continue;
        }

        let isf = compute_isf(num_sentences, feat.df);
        let raw_w = feat.tier.tau(cfg) * isf;

        let mut run_start = 0usize;
        for pos in 1..occs.len() {
            if occs[pos] - occs[pos - 1] > WM_WINDOW {
                if pos - run_start >= 2 {
                    let members = occs[run_start..pos].to_vec();
                    let earliest = members[0];
                    let chain_key = format!("{}@{earliest}", feat.canonical_key);
                    raw_chains.push((raw_w, earliest, chain_key, members));
                }
                run_start = pos;
            }
        }
        if occs.len() - run_start >= 2 {
            let members = occs[run_start..].to_vec();
            let earliest = members[0];
            let chain_key = format!("{}@{earliest}", feat.canonical_key);
            raw_chains.push((raw_w, earliest, chain_key, members));
        }
    }

    if raw_chains.is_empty() {
        return Vec::new();
    }

    let max_raw = raw_chains.iter().map(|c| c.0).fold(0.0_f64, f64::max);

    let mut ranked: Vec<(u64, usize, String, Chain)> = raw_chains
        .into_iter()
        .map(|(raw_w, earliest, key, members)| {
            let psi = if max_raw > 0.0 {
                (((raw_w / max_raw) * (cfg.s_scale as f64)).round() as u64).clamp(1, cfg.s_scale)
            } else {
                1
            };
            (psi, earliest, key, Chain { psi, members })
        })
        .collect();

    ranked.sort_by(|a, b| {
        Reverse(a.0)
            .cmp(&Reverse(b.0))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    if ranked.len() > CHAINS_MAX {
        ranked.truncate(CHAINS_MAX);
    }

    ranked.into_iter().map(|(_, _, _, c)| c).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::features::{enrich_feature_bundle_with_concepts, extract_document_features};
    use crate::wsd::WsdOutput;

    #[test]
    fn splits_chains_across_wm_6_gap_and_discards_singletons() {
        let cfg = PipelineConfig::default();
        let stop = BTreeSet::new();
        // Sentences 0 and 4 share `lithium` (distance 4 <= 6 -> chain [0, 4]);
        // Sentence 12 also has `lithium` (distance 12 - 4 = 8 > 6 -> singleton [12] dropped);
        // Sentences 12 and 15 share `lithium` (distance 3 <= 6 -> second chain [12, 15]).
        let mut sents: Vec<String> = (0..16)
            .map(|k| format!("Filler sentence number {k} without target term."))
            .collect();
        sents[0] = "Refineries expanded lithium capacity.".to_owned();
        sents[4] = "Battery makers secured lithium contracts.".to_owned();
        sents[12] = "Port terminals shipped lithium containers.".to_owned();
        sents[15] = "Analysts tracked lithium inventories.".to_owned();

        let bundle = extract_document_features(&cfg, "eng", "", &sents, &stop);
        let chains = build_static_lexical_chains(&cfg, sents.len(), &bundle);

        assert!(chains.iter().any(|c| c.members == vec![0, 4]));
        assert!(chains.iter().any(|c| c.members == vec![12, 15]));
        assert!(chains.iter().all(|c| c.members.len() >= 2));
        assert!(chains.iter().all(|c| (1..=cfg.s_scale).contains(&c.psi)));
    }

    #[test]
    fn resolved_cili_concept_forms_wm_6_chain_across_disjoint_surface_synonyms() {
        let cfg = PipelineConfig::default();
        let mut sents: Vec<String> = (0..10)
            .map(|k| format!("Neutral background bulletin line {k}."))
            .collect();
        sents[1] = "Output rose briskly.".to_owned();
        sents[5] = "Deliveries surged yesterday.".to_owned();

        let mut bundle = extract_document_features(&cfg, "eng", "", &sents, &BTreeSet::new());
        let mut sent_tf = vec![BTreeMap::new(); sents.len()];
        sent_tf[1].insert(100_210, 1);
        sent_tf[5].insert(100_210, 1);

        let wsd = WsdOutput {
            sentence_concepts: (0..sents.len())
                .map(|i| if i == 1 || i == 5 { vec![100_210] } else { vec![] })
                .collect(),
            sentence_concept_tf: sent_tf,
            unique_concepts: vec![100_210],
            ..WsdOutput::default()
        };
        let _ = enrich_feature_bundle_with_concepts(&cfg, sents.len(), &mut bundle, &wsd);

        let chains = build_static_lexical_chains(&cfg, sents.len(), &bundle);
        assert!(
            chains.iter().any(|c| c.members == vec![1, 5]),
            "synonyms unified under CILI 100210 at distance 4 <= 6 must form a chain"
        );
    }
}
