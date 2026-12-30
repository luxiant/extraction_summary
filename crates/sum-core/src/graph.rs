//! 3-Layer sorted CSR heterogeneous graph construction, news prior vector `y`,
//! and `sprs` / `sprs-ldl` closed-form convex Laplacian solver `(I + lambda * L)^(-1) y`.

use std::collections::BTreeMap;
use std::fmt;

use sprs::{CsMat, Permutation, SymmetryCheck, TriMat};
use sprs_ldl::LdlNumeric;

use crate::config::PipelineConfig;
use crate::features::{compute_isf, DocumentFeatureBundle};

/// Errors raised during 3-Layer graph construction or `sprs-ldl` factorization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    BlockMismatch { expected: usize, actual: usize },
    BlockIndexOutOfBounds { index: usize, block: usize, num_blocks: usize },
    LdlFactorizationFailed(String),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlockMismatch { expected, actual } => {
                write!(f, "block_of length {actual} does not match sentence count {expected}")
            }
            Self::BlockIndexOutOfBounds {
                index,
                block,
                num_blocks,
            } => write!(
                f,
                "sentence {index} block {block} out of range for num_blocks {num_blocks}"
            ),
            Self::LdlFactorizationFailed(msg) => {
                write!(f, "sparse LDLT factorization failed on (I + lambda L): {msg}")
            }
        }
    }
}

impl std::error::Error for GraphError {}

/// Solved sentence relevance scores from `(I + lambda * L) x* = y`.
#[derive(Debug, Clone)]
pub struct LaplacianScoreOutput {
    /// Clamped non-negative continuous solution `x*[0..N)`.
    pub raw_sentence_scores: Vec<f64>,
    /// Quantized integer scores `r_i` in `0..=cfg.s_scale`.
    pub quantized_scores: Vec<u64>,
    /// Prior vector `y[0..N)` over sentence nodes.
    pub sentence_priors: Vec<f64>,
}

fn lead_prior(cfg: &PipelineConfig, sent_idx: usize, num_sentences: usize) -> f64 {
    let denom_n = num_sentences.saturating_sub(1).max(1) as f64;
    1.0 / (1.0 + cfg.lead_beta * (sent_idx as f64) / denom_n)
}

/// Build the 3-Layer sorted symmetric CSR graph (`sentences`, `features`, `blocks`),
/// solve `(I + lambda * L) x* = y` via `sprs_ldl::LdlNumeric`, and quantize `r_i` into `0..=s_scale`.
pub fn solve_convex_laplacian(
    cfg: &PipelineConfig,
    num_sentences: usize,
    num_blocks: usize,
    block_of: &[usize],
    bundle: &DocumentFeatureBundle,
    ontology_edges: &[(usize, usize, f64)],
) -> Result<LaplacianScoreOutput, GraphError> {
    if block_of.len() != num_sentences {
        return Err(GraphError::BlockMismatch {
            expected: num_sentences,
            actual: block_of.len(),
        });
    }
    if num_sentences == 0 {
        return Ok(LaplacianScoreOutput {
            raw_sentence_scores: Vec::new(),
            quantized_scores: Vec::new(),
            sentence_priors: Vec::new(),
        });
    }
    for (i, &b) in block_of.iter().enumerate() {
        if b >= num_blocks {
            return Err(GraphError::BlockIndexOutOfBounds {
                index: i,
                block: b,
                num_blocks,
            });
        }
    }

    let n = num_sentences;
    let m = bundle.catalog.len();
    let b_cnt = num_blocks;
    let total_nodes = n + m + b_cnt;

    // 1. Compute exact inverted-index BM25+ * ISF * tau weights W_sf(i, f).
    let sentence_lengths: Vec<f64> = bundle
        .sentence_feature_tf
        .iter()
        .map(|postings| postings.iter().map(|&(_, tf)| f64::from(tf)).sum::<f64>())
        .collect();
    let avg_dl = (sentence_lengths.iter().sum::<f64>() / (n as f64)).max(1.0);

    let isf_table: Vec<f64> = bundle
        .catalog
        .iter()
        .map(|feat| compute_isf(n, feat.df))
        .collect();

    let mut w_sf_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut sent_l2_norms = vec![0.0_f64; n];
    let mut doc_sum_vec = vec![0.0_f64; m];

    for i in 0..n {
        let dl_ratio = sentence_lengths[i] / avg_dl;
        let norm_denom_base = cfg.bm25_k1 * (1.0 - cfg.bm25_b + cfg.bm25_b * dl_ratio);
        let mut sq_sum = 0.0_f64;

        for &(fid, tf_u32) in &bundle.sentence_feature_tf[i] {
            let tf = f64::from(tf_u32);
            let bm25_plus = ((cfg.bm25_k1 + 1.0) * tf) / (norm_denom_base + tf) + cfg.bm25_delta;
            let tau = bundle.catalog[fid].tier.tau(cfg);
            let w = tau * bm25_plus * isf_table[fid];
            if w > 0.0 {
                w_sf_rows[i].push((fid, w));
                sq_sum += w * w;
                doc_sum_vec[fid] += w;
            }
        }
        sent_l2_norms[i] = sq_sum.sqrt();
    }

    // 2. Assemble undirected edges `(u < v) -> weight` in deterministic BTreeMap order.
    let mut undirected_edges: BTreeMap<(usize, usize), f64> = BTreeMap::new();

    // Layer 1: Sentence [0..N) <-> Feature [N..N+M)
    for (i, row) in w_sf_rows.iter().enumerate() {
        for &(fid, w) in row {
            *undirected_edges.entry((i, n + fid)).or_insert(0.0) += w;
        }
    }

    // Layer 2: Feature [N..N+M) <-> Feature [N..N+M) 1-hop (`gamma.0 = 0.25`) and
    // 2-hop (`gamma.1 = 0.10`) ontology edges emitted by `sum_core::wsd`.
    for &(f1, f2, edge_w) in ontology_edges {
        if f1 < m && f2 < m && f1 != f2 && edge_w > 0.0 && edge_w.is_finite() {
            let (lo, hi) = if f1 < f2 { (f1, f2) } else { (f2, f1) };
            *undirected_edges.entry((n + lo, n + hi)).or_insert(0.0) += edge_w;
        }
    }

    // Layer 3: Sentence [0..N) <-> Block [N+M..N+M+B)
    let gamma_blk = cfg.gamma.2;
    for i in 0..n {
        let blk_node = n + m + block_of[i];
        let w_sb = if sent_l2_norms[i] > 0.0 {
            gamma_blk * sent_l2_norms[i]
        } else {
            gamma_blk
        };
        if w_sb > 0.0 {
            *undirected_edges.entry((i, blk_node)).or_insert(0.0) += w_sb;
        }
    }

    // 3. Build symmetric positive definite matrix A = I + lambda * (I - D^(-1/2) W D^(-1/2)).
    let mut degrees = vec![0.0_f64; total_nodes];
    for (&(u, v), &w) in &undirected_edges {
        degrees[u] += w;
        degrees[v] += w;
    }
    let inv_sqrt_deg: Vec<f64> = degrees
        .iter()
        .map(|&d| if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 })
        .collect();

    let lambda = cfg.laplacian_lambda.max(0.0);
    let mut triplets: Vec<(usize, usize, f64)> =
        Vec::with_capacity(total_nodes + 2 * undirected_edges.len());

    for (u, &deg_u) in degrees.iter().enumerate() {
        let diag_val = if deg_u > 0.0 { 1.0 + lambda } else { 1.0 };
        triplets.push((u, u, diag_val));
    }
    for (&(u, v), &w) in &undirected_edges {
        let off_val = -lambda * w * inv_sqrt_deg[u] * inv_sqrt_deg[v];
        if off_val != 0.0 {
            // Identical IEEE-754 float value inserted in both symmetric positions.
            triplets.push((u, v, off_val));
            triplets.push((v, u, off_val));
        }
    }

    // Strictly sort `(row, col)` ascending before constructing CSR/CSC matrix.
    triplets.sort_by_key(|&(r, c, _)| (r, c));

    let mut tri_mat = TriMat::<f64>::with_capacity((total_nodes, total_nodes), triplets.len());
    for (r, c, val) in triplets {
        tri_mat.add_triplet(r, c, val);
    }
    let a_mat: CsMat<f64> = tri_mat.to_csc();

    // 4. Assemble news prior vector y (non-zero only on sentence nodes [0..N)).
    let doc_sum_norm = doc_sum_vec.iter().map(|v| v * v).sum::<f64>().sqrt();

    let mut title_weights: BTreeMap<usize, f64> = BTreeMap::new();
    let mut total_title_weight = 0.0_f64;
    for &fid in &bundle.title_feature_ids {
        let feat = &bundle.catalog[fid];
        let w_t = feat.tier.tau(cfg) * isf_table[fid];
        if w_t > 0.0 {
            title_weights.insert(fid, w_t);
            total_title_weight += w_t;
        }
    }

    let (alpha_c, alpha_h, alpha_p) = if total_title_weight > 0.0 {
        cfg.alpha
    } else {
        (0.64, 0.0, 0.36)
    };

    let mut y = vec![0.0_f64; total_nodes];
    for i in 0..n {
        let cent_i = if sent_l2_norms[i] > 0.0 && doc_sum_norm > 0.0 {
            let dot: f64 = w_sf_rows[i]
                .iter()
                .map(|&(fid, w)| w * doc_sum_vec[fid])
                .sum();
            (dot / (sent_l2_norms[i] * doc_sum_norm)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let head_i = if total_title_weight > 0.0 {
            let covered: f64 = w_sf_rows[i]
                .iter()
                .filter_map(|&(fid, _)| title_weights.get(&fid).copied())
                .sum();
            (covered / total_title_weight).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let lead_i = lead_prior(cfg, i, n);
        y[i] = alpha_c * cent_i + alpha_h * head_i + alpha_p * lead_i;
    }

    // 5. Closed-form deterministic single-threaded LDLT solve: A x* = y.
    // Eliminate block and feature leaves before sentence hubs to avoid O(M^3) bipartite fill-in
    // while keeping matrix node layout [0..N), [N..N+M), [N+M..N+M+B) untouched.
    let elim_order: Vec<usize> = (0..total_nodes).rev().collect();
    let perm = Permutation::new(elim_order);
    let ldlt = LdlNumeric::new_perm(a_mat.view(), perm, SymmetryCheck::CheckSymmetry)
        .map_err(|err| GraphError::LdlFactorizationFailed(format!("{err:?}")))?;
    let x_star: Vec<f64> = ldlt.solve(&y);

    let raw_sentence_scores: Vec<f64> = x_star[..n]
        .iter()
        .map(|&v| if v.is_finite() && v > 0.0 { v } else { 0.0 })
        .collect();

    let max_x = raw_sentence_scores
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);

    let quantized_scores: Vec<u64> = if max_x > 0.0 {
        raw_sentence_scores
            .iter()
            .map(|&v| {
                (((v / max_x) * (cfg.s_scale as f64)).round() as u64).min(cfg.s_scale)
            })
            .collect()
    } else {
        let lead_0 = lead_prior(cfg, 0, n).max(1e-12);
        (0..n)
            .map(|i| {
                let ratio = (lead_prior(cfg, i, n) / lead_0).clamp(0.0, 1.0);
                ((ratio * (cfg.s_scale as f64)).round() as u64).min(cfg.s_scale)
            })
            .collect()
    };

    Ok(LaplacianScoreOutput {
        raw_sentence_scores,
        quantized_scores,
        sentence_priors: y[..n].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::features::extract_document_features;

    #[test]
    fn convex_laplacian_spd_solve_quantizes_and_boosts_headline_aligned_sentences() {
        let cfg = PipelineConfig::default();
        let stop = BTreeSet::from(["the".to_owned(), "in".to_owned(), "and".to_owned()]);
        let title = "Semiconductor Grid Modernization 2026";
        let sents = vec![
            "Regional bakers discussed seasonal pastry recipes for local festivals.".to_owned(),
            "Semiconductor plants expanded grid modernization investments by 12% in 2026.".to_owned(),
            "Grid modernization reduced wholesale power costs for semiconductor fabs in 2026.".to_owned(),
            "Unrelated museum exhibitions opened downtown with watercolor paintings.".to_owned(),
        ];
        let bundle = extract_document_features(&cfg, "eng", title, &sents, &stop);
        let block_of = vec![0, 0, 1, 1];

        // Also pass a valid ontology edge slot to verify Layer 2 wiring.
        let onto = if bundle.catalog.len() >= 2 {
            vec![(0usize, 1usize, 0.5_f64)]
        } else {
            vec![]
        };

        let solved =
            solve_convex_laplacian(&cfg, sents.len(), 2, &block_of, &bundle, &onto).unwrap();
        assert_eq!(solved.quantized_scores.len(), 4);
        assert!(solved.raw_sentence_scores.iter().all(|&x| x > 0.0));
        assert!(solved.quantized_scores.iter().all(|&s| s <= cfg.s_scale));
        assert_eq!(*solved.quantized_scores.iter().max().unwrap(), cfg.s_scale);

        // Headline- and centroid-aligned sentences 1 and 2 must strictly outscore off-topic sentence 3.
        assert!(solved.quantized_scores[1] > solved.quantized_scores[3]);
        assert!(solved.quantized_scores[2] > solved.quantized_scores[3]);
    }

    #[test]
    fn empty_title_renormalizes_prior_weights_cleanly() {
        let cfg = PipelineConfig::default();
        let stop = BTreeSet::new();
        let sents = vec![
            "Industrial rail freight volumes rose 4% across northern terminals.".to_owned(),
            "Port cranes automated container transfers along rail freight corridors.".to_owned(),
        ];
        let bundle = extract_document_features(&cfg, "eng", "", &sents, &stop);
        let solved = solve_convex_laplacian(&cfg, 2, 1, &[0, 0], &bundle, &[]).unwrap();
        assert_eq!(solved.quantized_scores.len(), 2);
        assert!(solved.sentence_priors[0] > 0.0);
    }

    #[test]
    fn ontology_edges_diffuse_mass_across_1_hop_and_2_hop_concept_neighbors() {
        let mut cfg = PipelineConfig::default();
        // Zero out block coupling and positional lead decay so Layer 2 ontology diffusion
        // is measured in pure isolation against an equal-prior control sentence.
        cfg.gamma.2 = 0.0;
        cfg.alpha = (0.65, 0.35, 0.0);
        let stop = BTreeSet::new();
        let title = "Monetary Liquidity";
        let sents = vec![
            "Monetary liquidity stabilized.".to_owned(),
            "Monetary liquidity expanded.".to_owned(),
            "Monetary liquidity strengthened.".to_owned(),
            "Monetary liquidity recovered.".to_owned(),
            "Regional museums hosted exhibitions.".to_owned(),
            "Seasonal concerts drew audiences.".to_owned(),
            "Pavement repairs continued.".to_owned(),
            "Benchmark yields adjusted.".to_owned(),
        ];
        let bundle = extract_document_features(&cfg, "eng", title, &sents, &stop);
        let fid_liq = bundle
            .catalog
            .iter()
            .find(|f| f.canonical_key == "lex:liquidity")
            .unwrap()
            .feature_id;
        let fid_yield = bundle
            .catalog
            .iter()
            .find(|f| f.canonical_key == "lex:yields")
            .unwrap()
            .feature_id;

        let blocks = vec![0usize; sents.len()];
        let baseline =
            solve_convex_laplacian(&cfg, sents.len(), 1, &blocks, &bundle, &[]).unwrap();
        let hop2 = solve_convex_laplacian(
            &cfg,
            sents.len(),
            1,
            &blocks,
            &bundle,
            &[(fid_liq, fid_yield, cfg.gamma.1)],
        )
        .unwrap();
        let hop1 = solve_convex_laplacian(
            &cfg,
            sents.len(),
            1,
            &blocks,
            &bundle,
            &[(fid_liq, fid_yield, cfg.gamma.0)],
        )
        .unwrap();

        // Without ontology edges, disconnected sentences 6 and 7 have identical scores;
        // 1-hop (`0.25`) > 2-hop (`0.10`) > disconnected (`0.0`) lifts sentence 7 above sentence 6.
        assert!((baseline.raw_sentence_scores[7] - baseline.raw_sentence_scores[6]).abs() < 1e-12);
        assert!(hop2.raw_sentence_scores[7] > baseline.raw_sentence_scores[7]);
        assert!(hop1.raw_sentence_scores[7] > hop2.raw_sentence_scores[7]);
        assert!(hop1.raw_sentence_scores[7] > hop1.raw_sentence_scores[6]);
    }
}
