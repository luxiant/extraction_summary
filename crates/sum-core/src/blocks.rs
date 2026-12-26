//! Hybrid discourse block segmentation: explicit blank-line paragraphs with C2F-FAR
//! valley-depth fallback for single monolithic paragraphs (`N >= 6`).

use std::collections::BTreeMap;

use crate::features::compute_isf;
use crate::stage_a3::BLOCKS_MAX;

/// Split normalized body text into explicit non-empty paragraph chunks on blank lines
/// (`\n\n`, `\r\n\r\n`, or whitespace-only separator lines).
#[must_use]
pub fn split_explicit_paragraphs(body_nfc: &str) -> Vec<String> {
    let mut paragraphs = Vec::new();
    let mut current_lines: Vec<&str> = Vec::new();

    for line in body_nfc.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !current_lines.is_empty() {
                paragraphs.push(current_lines.join("\n"));
                current_lines.clear();
            }
        } else {
            current_lines.push(trimmed);
        }
    }
    if !current_lines.is_empty() {
        paragraphs.push(current_lines.join("\n"));
    }
    paragraphs
}

fn sparse_cosine(a: &BTreeMap<usize, f64>, b: &BTreeMap<usize, f64>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let norm_a: f64 = a.values().map(|v| v * v).sum::<f64>().sqrt();
    let norm_b: f64 = b.values().map(|v| v * v).sum::<f64>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }

    let (smaller, larger) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut dot = 0.0_f64;
    for (fid, &va) in smaller {
        if let Some(&vb) = larger.get(fid) {
            dot += va * vb;
        }
    }
    (dot / (norm_a * norm_b)).clamp(0.0, 1.0)
}

/// Cap block assignments so `num_blocks <= BLOCKS_MAX (256)` by merging trailing blocks.
fn enforce_blocks_max(num_blocks: usize, mut block_of: Vec<usize>) -> (usize, Vec<usize>) {
    if num_blocks <= BLOCKS_MAX {
        return (num_blocks, block_of);
    }
    for b in &mut block_of {
        if *b >= BLOCKS_MAX {
            *b = BLOCKS_MAX - 1;
        }
    }
    (BLOCKS_MAX, block_of)
}

/// Run C2F-FAR valley-depth segmentation (`w = 2`, minimum block size `>= 2`) on `N >= 6` sentences.
#[must_use]
pub fn c2f_far_segment(
    sentence_feature_tf: &[Vec<(usize, u32)>],
    feature_dfs: &[usize],
) -> (usize, Vec<usize>) {
    let n = sentence_feature_tf.len();
    if n == 0 {
        return (0, Vec::new());
    }
    if n < 6 {
        return (1, vec![0usize; n]);
    }

    let window_w = 2usize;
    let isf_table: Vec<f64> = feature_dfs
        .iter()
        .map(|&df| compute_isf(n, df))
        .collect();

    let build_window_vec = |start: usize, end: usize| -> BTreeMap<usize, f64> {
        let mut vec = BTreeMap::new();
        for postings in &sentence_feature_tf[start..end] {
            for &(fid, tf) in postings {
                let w = (tf as f64) * isf_table.get(fid).copied().unwrap_or(1.0);
                *vec.entry(fid).or_insert(0.0) += w;
            }
        }
        vec
    };

    // Boundary `g` in `1..n` sits between sentence `g - 1` and sentence `g`.
    let mut sim = vec![0.0_f64; n];
    for (g, sim_slot) in sim.iter_mut().enumerate().take(n).skip(1) {
        let left = build_window_vec(g.saturating_sub(window_w), g);
        let right = build_window_vec(g, (g + window_w).min(n));
        *sim_slot = sparse_cosine(&left, &right);
    }

    let mut depth = vec![0.0_f64; n];
    for g in 1..n {
        let mut l_peak = sim[g];
        let mut k = g;
        while k > 1 && sim[k - 1] >= sim[k] {
            k -= 1;
            if sim[k] > l_peak {
                l_peak = sim[k];
            }
        }

        let mut r_peak = sim[g];
        let mut m = g;
        while m + 1 < n && sim[m + 1] >= sim[m] {
            m += 1;
            if sim[m] > r_peak {
                r_peak = sim[m];
            }
        }

        depth[g] = (l_peak - sim[g]).max(0.0) + (r_peak - sim[g]).max(0.0);
    }

    let num_gaps = (n - 1) as f64;
    let mean_d: f64 = depth[1..n].iter().sum::<f64>() / num_gaps;
    let var_d: f64 = depth[1..n]
        .iter()
        .map(|&d| {
            let diff = d - mean_d;
            diff * diff
        })
        .sum::<f64>()
        / num_gaps;
    let std_d = var_d.sqrt();
    let threshold = mean_d + 0.5 * std_d;

    // Candidate local maxima in `2..=n-2` so outer blocks also satisfy size >= 2.
    let mut candidates: Vec<(f64, usize)> = Vec::new();
    for g in 2..=(n - 2) {
        let dg = depth[g];
        if dg <= 0.0 || dg < threshold {
            continue;
        }
        let left_d = if g > 1 { depth[g - 1] } else { 0.0 };
        let right_d = if g + 1 < n { depth[g + 1] } else { 0.0 };
        if dg >= left_d && dg >= right_d && (dg > left_d || dg > right_d || std_d == 0.0) {
            candidates.push((dg, g));
        }
    }

    // Deterministic tie-breaking: highest depth score first, then earliest sentence boundary `g`.
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut chosen_boundaries: Vec<usize> = Vec::new();
    for (_, g) in candidates {
        if chosen_boundaries.iter().all(|&b| g.abs_diff(b) >= 2) {
            chosen_boundaries.push(g);
        }
    }
    chosen_boundaries.sort_unstable();

    let mut block_of = Vec::with_capacity(n);
    let mut current_block = 0usize;
    let mut b_cursor = 0usize;
    for sent_idx in 0..n {
        if b_cursor < chosen_boundaries.len() && sent_idx == chosen_boundaries[b_cursor] {
            current_block += 1;
            b_cursor += 1;
        }
        block_of.push(current_block);
    }

    enforce_blocks_max(current_block + 1, block_of)
}

/// Assign hybrid discourse blocks: keep explicit blank-line paragraphs when `> 1`,
/// otherwise fall back to C2F-FAR valley-depth segmentation when `N >= 6`.
#[must_use]
pub fn assign_discourse_blocks(
    raw_paragraph_ids: &[usize],
    sentence_feature_tf: &[Vec<(usize, u32)>],
    feature_dfs: &[usize],
) -> (usize, Vec<usize>) {
    let n = raw_paragraph_ids.len();
    assert_eq!(sentence_feature_tf.len(), n);
    if n == 0 {
        return (0, Vec::new());
    }

    // Compress surviving explicit paragraph IDs into dense `0..num_paras`.
    let mut remap = BTreeMap::new();
    let mut dense = Vec::with_capacity(n);
    for &p in raw_paragraph_ids {
        let next_id = remap.len();
        let id = *remap.entry(p).or_insert(next_id);
        dense.push(id);
    }
    let num_explicit = remap.len();

    if num_explicit > 1 || n < 6 {
        enforce_blocks_max(num_explicit, dense)
    } else {
        c2f_far_segment(sentence_feature_tf, feature_dfs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_paragraphs_preserve_multi_paragraph_boundaries_and_cap_256() {
        let paras = split_explicit_paragraphs("Para one.\nStill one.\n\nPara two.\r\n\r\nPara three.");
        assert_eq!(paras.len(), 3);

        let many_ids: Vec<usize> = (0..300).collect();
        let empty_tf = vec![Vec::new(); 300];
        let (num_blocks, block_of) = assign_discourse_blocks(&many_ids, &empty_tf, &[]);
        assert_eq!(num_blocks, BLOCKS_MAX);
        assert_eq!(block_of[0], 0);
        assert_eq!(block_of[255], 255);
        assert_eq!(block_of[299], 255);
    }

    #[test]
    fn monolithic_single_paragraph_triggers_c2f_far_topic_shift_split() {
        // 9 sentences in 1 monolithic paragraph with 3 sharp topic clusters (0..3, 3..6, 6..9).
        let raw_paras = vec![0usize; 9];
        let sentence_tf = vec![
            vec![(0, 2), (1, 2)],
            vec![(0, 2), (1, 1)],
            vec![(0, 1), (1, 2)],
            vec![(2, 2), (3, 2)],
            vec![(2, 2), (3, 1)],
            vec![(2, 1), (3, 2)],
            vec![(4, 2), (5, 2)],
            vec![(4, 2), (5, 1)],
            vec![(4, 1), (5, 2)],
        ];
        let dfs = vec![3, 3, 3, 3, 3, 3];

        let (num_blocks, block_of) = assign_discourse_blocks(&raw_paras, &sentence_tf, &dfs);
        assert_eq!(num_blocks, 3);
        assert_eq!(block_of, vec![0, 0, 0, 1, 1, 1, 2, 2, 2]);
    }
}
