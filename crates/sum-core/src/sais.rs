//! Pure safe Rust `O(L)` SA-IS suffix array construction, `O(L)` Kasai LCP array,
//! and LCP-interval-stack left/right-maximal repeat (`MR`) extraction over morphological
//! token streams and Type 0 character/word fallback sequences.

use std::collections::{BTreeMap, BTreeSet};

use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

use crate::barrier::morph_gap_is_clean;
use crate::types::{MorphRole, MorphToken};

/// Base value for unique segment/clause boundary sentinels (`>= 0x110000`, above all Unicode scalar values).
pub const SENTINEL_BASE: u32 = 0x0011_0000;

#[inline]
const fn is_sentinel(sym: u32) -> bool {
    sym >= SENTINEL_BASE
}

/// Compress an arbitrary `&[u32]` slice into order-preserving dense integers `1..=sigma`
/// using a deterministic 4-pass 8-bit LSD radix sort in strict `O(L)` time.
///
/// Appends a trailing `0` unique end-of-stream sentinel (`out.len() == seq.len() + 1`).
fn compress_alphabet_linear(seq: &[u32]) -> (Vec<usize>, usize) {
    let n = seq.len();
    let mut pairs: Vec<(u32, usize)> = seq.iter().copied().zip(0..n).collect();
    let mut scratch: Vec<(u32, usize)> = vec![(0, 0); n];

    for shift in [0u32, 8, 16, 24] {
        let mut counts = [0usize; 256];
        for &(val, _) in &pairs {
            counts[((val >> shift) & 0xFF) as usize] += 1;
        }
        let mut offsets = [0usize; 256];
        let mut acc = 0usize;
        for b in 0..256 {
            offsets[b] = acc;
            acc += counts[b];
        }
        for &(val, idx) in &pairs {
            let bucket = ((val >> shift) & 0xFF) as usize;
            scratch[offsets[bucket]] = (val, idx);
            offsets[bucket] += 1;
        }
        std::mem::swap(&mut pairs, &mut scratch);
    }

    let mut mapped = vec![0usize; n + 1];
    let mut current_rank = 0usize;
    let mut prev_val: Option<u32> = None;
    for &(val, orig_idx) in &pairs {
        if prev_val != Some(val) {
            current_rank += 1;
            prev_val = Some(val);
        }
        mapped[orig_idx] = current_rank;
    }
    // Trailing sentinel at index `n` remains `0`.
    mapped[n] = 0;
    (mapped, current_rank + 1)
}

#[inline]
fn is_lms(is_s: &[bool], idx: usize) -> bool {
    idx > 0 && is_s[idx] && !is_s[idx - 1]
}

fn lms_substrings_equal(s: &[usize], is_s: &[bool], p: usize, q: usize) -> bool {
    if p == q {
        return true;
    }
    let mut d = 0usize;
    loop {
        let p_lms = d > 0 && is_lms(is_s, p + d);
        let q_lms = d > 0 && is_lms(is_s, q + d);
        if s[p + d] != s[q + d] || is_s[p + d] != is_s[q + d] {
            return false;
        }
        if p_lms || q_lms {
            return p_lms && q_lms;
        }
        d += 1;
    }
}

fn induce_sort(
    s: &[usize],
    is_s: &[bool],
    heads: &[usize],
    tails: &[usize],
    sa: &mut [usize],
    work: &mut [usize],
) {
    let n = s.len();

    // Pass 1 (left-to-right): induce L-type suffixes into bucket heads.
    work.copy_from_slice(heads);
    for idx in 0..n {
        let pos = sa[idx];
        if pos != usize::MAX && pos > 0 {
            let j = pos - 1;
            if !is_s[j] {
                let c = s[j];
                sa[work[c]] = j;
                work[c] += 1;
            }
        }
    }

    // Pass 2 (right-to-left): induce S-type suffixes into bucket tails.
    work.copy_from_slice(tails);
    for idx in (0..n).rev() {
        let pos = sa[idx];
        if pos != usize::MAX && pos > 0 {
            let j = pos - 1;
            if is_s[j] {
                let c = s[j];
                work[c] -= 1;
                sa[work[c]] = j;
            }
        }
    }
}

/// Core recursive `O(L)` SA-IS implementation on `s` where `s.last() == Some(&0)` is the unique zero.
fn sais_core(s: &[usize], alpha_size: usize) -> Vec<usize> {
    let n = s.len();
    debug_assert!(n >= 2);
    debug_assert_eq!(s[n - 1], 0);

    let mut is_s = vec![false; n];
    is_s[n - 1] = true;
    for i in (0..n - 1).rev() {
        is_s[i] = if s[i] < s[i + 1] {
            true
        } else if s[i] > s[i + 1] {
            false
        } else {
            is_s[i + 1]
        };
    }

    let mut counts = vec![0usize; alpha_size];
    for &c in s {
        counts[c] += 1;
    }
    let mut heads = vec![0usize; alpha_size];
    let mut tails = vec![0usize; alpha_size];
    let mut sum = 0usize;
    for c in 0..alpha_size {
        heads[c] = sum;
        sum += counts[c];
        tails[c] = sum;
    }

    let lms_positions: Vec<usize> = (1..n).filter(|&i| is_lms(&is_s, i)).collect();
    let m = lms_positions.len();

    let mut sa = vec![usize::MAX; n];
    let mut work = tails.clone();
    for &pos in &lms_positions {
        let c = s[pos];
        work[c] -= 1;
        sa[work[c]] = pos;
    }
    induce_sort(s, &is_s, &heads, &tails, &mut sa, &mut work);

    let mut sorted_lms = Vec::with_capacity(m);
    for &pos in &sa {
        if pos != usize::MAX && is_lms(&is_s, pos) {
            sorted_lms.push(pos);
        }
    }
    debug_assert_eq!(sorted_lms.len(), m);

    let mut name_at_pos = vec![usize::MAX; n];
    let mut current_name = 0usize;
    name_at_pos[sorted_lms[0]] = 0;
    for k in 1..m {
        let prev = sorted_lms[k - 1];
        let curr = sorted_lms[k];
        if !lms_substrings_equal(s, &is_s, prev, curr) {
            current_name += 1;
        }
        name_at_pos[curr] = current_name;
    }

    let mut s1 = Vec::with_capacity(m);
    for &pos in &lms_positions {
        s1.push(name_at_pos[pos]);
    }

    let sa1 = if current_name + 1 < m {
        sais_core(&s1, current_name + 1)
    } else {
        let mut direct = vec![0usize; m];
        for (idx, &rank) in s1.iter().enumerate() {
            direct[rank] = idx;
        }
        direct
    };

    sa.fill(usize::MAX);
    work.copy_from_slice(&tails);
    for &lms_idx in sa1.iter().rev() {
        let pos = lms_positions[lms_idx];
        let c = s[pos];
        work[c] -= 1;
        sa[work[c]] = pos;
    }
    induce_sort(s, &is_s, &heads, &tails, &mut sa, &mut work);

    sa
}

/// Construct the suffix array of `seq` in `O(L)` linear time via SA-IS.
#[must_use]
pub fn sais_suffix_array(seq: &[u32]) -> Vec<usize> {
    if seq.is_empty() {
        return Vec::new();
    }
    let (compressed, alpha_size) = compress_alphabet_linear(seq);
    let full_sa = sais_core(&compressed, alpha_size);
    // `full_sa[0]` is always `seq.len()` (the trailing 0 sentinel).
    full_sa[1..].to_vec()
}

/// Compute the Kasai LCP array in `O(L)` time (`lcp[0] = 0`, `lcp[r] = LCP(sa[r - 1], sa[r])`).
#[must_use]
pub fn kasai_lcp(seq: &[u32], sa: &[usize]) -> Vec<usize> {
    let n = seq.len();
    assert_eq!(sa.len(), n);
    if n == 0 {
        return Vec::new();
    }

    let mut rank = vec![0usize; n];
    for (r, &pos) in sa.iter().enumerate() {
        rank[pos] = r;
    }

    let mut lcp = vec![0usize; n];
    let mut h = 0usize;
    for i in 0..n {
        let r = rank[i];
        if r > 0 {
            let j = sa[r - 1];
            while i + h < n
                && j + h < n
                && !is_sentinel(seq[i + h])
                && !is_sentinel(seq[j + h])
                && seq[i + h] == seq[j + h]
            {
                h += 1;
            }
            lcp[r] = h;
            h = h.saturating_sub(1);
        } else {
            h = 0;
        }
    }
    lcp
}

/// Raw maximal repeat over a `u32` symbol sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawMaximalRepeat {
    /// Substring symbol sequence of length `>= min_len`.
    pub pattern: Vec<u32>,
    /// Total number of occurrences in `seq` (`>= 2`).
    pub count: usize,
    /// Earliest starting index in `seq`.
    pub first_pos: usize,
    /// All starting indices in `seq` in ascending order.
    pub positions: Vec<usize>,
}

/// Extract all left-maximal and right-maximal repeated substrings of length `>= min_len`
/// containing no sentinel symbols (`>= SENTINEL_BASE`), ordered by `first_pos` then `pattern.len()`.
#[must_use]
pub fn extract_raw_maximal_repeats(seq: &[u32], min_len: usize) -> Vec<RawMaximalRepeat> {
    let n = seq.len();
    let effective_min_len = min_len.max(1);
    if n < effective_min_len + 1 {
        return Vec::new();
    }

    let sa = sais_suffix_array(seq);
    let lcp = kasai_lcp(seq, &sa);

    // Distance from each position to the next sentinel (or end of sequence).
    let mut max_non_sentinel_len = vec![0usize; n];
    let mut run = 0usize;
    for pos in (0..n).rev() {
        if is_sentinel(seq[pos]) {
            run = 0;
        } else {
            run += 1;
        }
        max_non_sentinel_len[pos] = run;
    }

    // Preceding context symbol for `sa[r]`. Suffix starting at 0 or preceded by a sentinel gets
    // a unique virtual tag `u64::MAX - r` so boundary occurrences never falsely unify left context.
    let mut bwt = vec![0u64; n];
    for (r, &pos) in sa.iter().enumerate() {
        if pos == 0 || is_sentinel(seq[pos - 1]) {
            bwt[r] = u64::MAX - (r as u64);
        } else {
            bwt[r] = u64::from(seq[pos - 1]);
        }
    }
    let mut bwt_diff_prefix = vec![0usize; n];
    for r in 1..n {
        bwt_diff_prefix[r] = bwt_diff_prefix[r - 1] + usize::from(bwt[r] != bwt[r - 1]);
    }

    let mut raw_intervals: Vec<(usize, usize, usize)> = Vec::new();
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];

    for r in 1..=n {
        let cur_lcp = lcp.get(r).copied().unwrap_or(0);
        let mut lb = r - 1;
        while let Some(&(top_lcp, top_lb)) = stack.last() {
            if top_lcp <= cur_lcp {
                break;
            }
            stack.pop();
            let rb = r - 1;
            if top_lcp >= effective_min_len
                && rb > top_lb
                && bwt_diff_prefix[rb] > bwt_diff_prefix[top_lb]
                && top_lcp <= max_non_sentinel_len[sa[top_lb]]
            {
                raw_intervals.push((top_lb, rb, top_lcp));
            }
            lb = top_lb;
        }
        if stack.last().is_none_or(|&(top_lcp, _)| top_lcp < cur_lcp) {
            stack.push((cur_lcp, lb));
        }
    }

    let mut repeats = Vec::with_capacity(raw_intervals.len());
    for (lb, rb, len) in raw_intervals {
        let mut positions: Vec<usize> = sa[lb..=rb].to_vec();
        positions.sort_unstable();
        let first_pos = positions[0];
        let pattern = seq[first_pos..first_pos + len].to_vec();
        repeats.push(RawMaximalRepeat {
            pattern,
            count: positions.len(),
            first_pos,
            positions,
        });
    }

    repeats.sort_by(|a, b| {
        a.first_pos
            .cmp(&b.first_pos)
            .then_with(|| a.pattern.len().cmp(&b.pattern.len()))
            .then_with(|| a.pattern.cmp(&b.pattern))
    });
    repeats
}

/// Check whether `ch` belongs to an unspaced script (CJK Ideographs, Hiragana, Katakana, SE-Asian).
#[must_use]
pub const fn is_unspaced_script_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0E00..=0x0EFF
            | 0x1000..=0x109F
            | 0x1780..=0x17FF
            | 0x3040..=0x30FF
            | 0x31F0..=0x31FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2EBFF
    )
}

/// Determine whether a Type 0 fallback document should use character-level SA-IS
/// (for unspaced CJK/SE-Asian text) or word-token-level SA-IS (for space-delimited scripts).
#[must_use]
pub fn is_unspaced_document(lang: &str, title: &str, sentences: &[String]) -> bool {
    let code = lang.trim().to_ascii_lowercase();
    if matches!(
        code.as_str(),
        "jpn" | "zho" | "cmn" | "yue" | "tha" | "lao" | "khm" | "mya" | "ja" | "zh" | "th"
    ) {
        return true;
    }

    let mut alnum = 0usize;
    let mut unspaced = 0usize;
    for ch in title
        .chars()
        .chain(sentences.iter().flat_map(|s| s.chars()))
    {
        if ch.is_alphanumeric() {
            alnum += 1;
            if is_unspaced_script_char(ch) {
                unspaced += 1;
            }
        }
    }
    alnum > 0 && unspaced * 5 >= alnum
}

/// Document-level maximal repeat (`MR`) item with exact sentence attribution and surface span recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaximalRepeat {
    /// Deterministic sequential ID assigned by ascending `(earliest_seg, earliest_char_offset, len)`.
    pub mr_id: usize,
    /// Normalized canonical phrase key.
    pub canonical_phrase: String,
    /// Verbatim NFC surface span (`byte_start..byte_end`) recovered from the earliest occurrence.
    pub surface_phrase: String,
    /// Constituent morphological `canonical_key` sequence (empty in Type 0 fallback mode).
    pub canonical_keys: Vec<String>,
    /// Number of units (morphemes in token mode, words/characters in Type 0 fallback, `>= 2`).
    pub unit_len: usize,
    /// Whether this phrase consists of 2 or more units.
    pub is_multiword: bool,
    /// Total occurrences across title and body (`>= 2`).
    pub total_count: usize,
    /// Whether the phrase appears at least once in `title`.
    pub in_title: bool,
    /// Per-body-sentence occurrence counts `(sent_idx, tf_in_sent)` in ascending `sent_idx` order.
    pub sentence_tf: Vec<(usize, u32)>,
    /// Earliest location `(seg_idx, char_offset)` where `seg_idx = 0` is title and `1 + i` is body sentence `i`.
    pub earliest_location: (usize, usize),
}

impl MaximalRepeat {
    /// Sorted body sentence indices containing this maximal repeat.
    #[must_use]
    pub fn body_sentences(&self) -> Vec<usize> {
        self.sentence_tf.iter().map(|&(idx, _)| idx).collect()
    }
}

/// Extract document-level [`MaximalRepeat`] phrases without morphological tokens (Type 0 fallback).
#[must_use]
pub fn extract_document_maximal_repeats(
    lang: &str,
    title: &str,
    body_sentences: &[String],
) -> Vec<MaximalRepeat> {
    extract_document_maximal_repeats_with_tokens(lang, title, &[], body_sentences, &[])
}

/// Extract document-level [`MaximalRepeat`] phrases across `title` and `body_sentences`.
///
/// When [`MorphToken`] streams are present, runs `O(L)` SA-IS + Kasai LCP over non-punctuation
/// `canonical_key` ID sequences (isolating sentence and punctuation boundaries with unique sentinels),
/// excludes function-only repeats, and recovers the verbatim surface phrase via `byte_start..byte_end`.
/// When [`MorphToken`] streams are empty, preserves the Type 0 character/word fallback path.
#[must_use]
pub fn extract_document_maximal_repeats_with_tokens(
    lang: &str,
    title: &str,
    title_tokens: &[MorphToken],
    body_sentences: &[String],
    body_tokens: &[Vec<MorphToken>],
) -> Vec<MaximalRepeat> {
    let has_morph_tokens = !title_tokens.is_empty() || body_tokens.iter().any(|t| !t.is_empty());
    if has_morph_tokens {
        return extract_morph_mode_mrs(title, title_tokens, body_sentences, body_tokens);
    }

    let unspaced = is_unspaced_document(lang, title, body_sentences);
    if unspaced {
        extract_char_mode_mrs(title, body_sentences)
    } else {
        extract_word_mode_mrs(title, body_sentences)
    }
}

fn extract_morph_mode_mrs<'a>(
    title: &str,
    title_tokens: &'a [MorphToken],
    body_sentences: &[String],
    body_tokens: &'a [Vec<MorphToken>],
) -> Vec<MaximalRepeat> {
    struct MorphSegment<'a> {
        seg_idx: usize,
        nfc_text: String,
        tokens: Vec<&'a MorphToken>,
        char_starts: Vec<usize>,
    }

    let build_seg = |seg_idx: usize, raw: &str, toks: &'a [MorphToken]| -> MorphSegment<'a> {
        let nfc_text: String = raw.nfc().collect();
        let mut byte_to_char = BTreeMap::new();
        for (c_idx, (b_idx, _)) in nfc_text.char_indices().enumerate() {
            byte_to_char.insert(b_idx, c_idx);
        }
        byte_to_char.insert(nfc_text.len(), nfc_text.chars().count());

        let mut filtered = Vec::new();
        let mut char_starts = Vec::new();
        for tok in toks {
            if tok.role == MorphRole::Punctuation || tok.canonical_key.is_empty() {
                continue;
            }
            if !tok.is_valid_in(&nfc_text) {
                continue;
            }
            let c_start = byte_to_char.get(&tok.byte_start).copied().unwrap_or_else(|| {
                nfc_text[..tok.byte_start].chars().count()
            });
            filtered.push(tok);
            char_starts.push(c_start);
        }

        MorphSegment {
            seg_idx,
            nfc_text,
            tokens: filtered,
            char_starts,
        }
    };

    let mut segments = Vec::with_capacity(1 + body_sentences.len());
    if !title.trim().is_empty() {
        segments.push(build_seg(0, title, title_tokens));
    }
    for (i, sent) in body_sentences.iter().enumerate() {
        let toks = body_tokens.get(i).map_or(&[][..], Vec::as_slice);
        segments.push(build_seg(i + 1, sent, toks));
    }

    let mut vocab_set: BTreeSet<&str> = BTreeSet::new();
    for seg in &segments {
        for tok in &seg.tokens {
            vocab_set.insert(tok.canonical_key.as_str());
        }
    }
    if vocab_set.is_empty() {
        return Vec::new();
    }

    let mut vocab_to_id: BTreeMap<&str, u32> = BTreeMap::new();
    for (idx, key) in vocab_set.into_iter().enumerate() {
        vocab_to_id.insert(key, (idx + 1) as u32);
    }

    let mut seq: Vec<u32> = Vec::new();
    // `(seg_slot, token_idx_in_seg)`
    let mut origin: Vec<(usize, usize)> = Vec::new();
    let mut next_sentinel_id = SENTINEL_BASE;

    for (seg_slot, seg) in segments.iter().enumerate() {
        for (t_idx, tok) in seg.tokens.iter().enumerate() {
            if t_idx > 0 {
                let prev_end = seg.tokens[t_idx - 1].byte_end;
                let curr_start = tok.byte_start;
                if prev_end > curr_start || !morph_gap_is_clean(&seg.nfc_text[prev_end..curr_start])
                {
                    seq.push(next_sentinel_id);
                    origin.push((seg_slot, t_idx));
                    next_sentinel_id += 1;
                }
            }
            seq.push(vocab_to_id[tok.canonical_key.as_str()]);
            origin.push((seg_slot, t_idx));
        }
        seq.push(next_sentinel_id);
        origin.push((seg_slot, 0));
        next_sentinel_id += 1;
    }

    struct MorphMrAccum {
        surface_phrase: String,
        canonical_keys: Vec<String>,
        unit_len: usize,
        total_count: usize,
        in_title: bool,
        sent_map: BTreeMap<usize, u32>,
        earliest: (usize, usize),
    }

    let raw_mrs = extract_raw_maximal_repeats(&seq, 2);
    let mut grouped: BTreeMap<String, MorphMrAccum> = BTreeMap::new();

    for rm in raw_mrs {
        let unit_len = rm.pattern.len();
        let (seg0_slot, t0_idx) = origin[rm.positions[0]];
        let seg0 = &segments[seg0_slot];
        let slice0 = &seg0.tokens[t0_idx..t0_idx + unit_len];

        // Exclude function-only or number-only maximal repeats: require >= 1 content morpheme.
        if !slice0.iter().any(|t| t.role == MorphRole::Content) {
            continue;
        }

        let canonical_keys: Vec<String> = slice0.iter().map(|t| t.canonical_key.clone()).collect();
        let mut canonical_phrase = String::new();
        for m in 0..unit_len {
            canonical_phrase.push_str(&slice0[m].canonical_key);
            if m + 1 < unit_len {
                let gap = &seg0.nfc_text[slice0[m].byte_end..slice0[m + 1].byte_start];
                if gap.contains('-') {
                    canonical_phrase.push('-');
                } else if !gap.is_empty() {
                    canonical_phrase.push(' ');
                } else {
                    let attach_directly = slice0[m].canonical_key.ends_with('\'')
                        || slice0[m].canonical_key.ends_with('\u{2019}')
                        || slice0[m]
                            .canonical_key
                            .chars()
                            .next_back()
                            .is_some_and(is_unspaced_script_char)
                        || slice0[m + 1]
                            .canonical_key
                            .chars()
                            .next()
                            .is_some_and(is_unspaced_script_char);
                    if !attach_directly {
                        canonical_phrase.push(' ');
                    }
                }
            }
        }
        if canonical_phrase.trim().is_empty() {
            continue;
        }

        for &pos in &rm.positions {
            let (seg_slot, t_start) = origin[pos];
            let seg = &segments[seg_slot];
            let t_end = t_start + unit_len - 1;
            let byte_start = seg.tokens[t_start].byte_start;
            let byte_end = seg.tokens[t_end].byte_end;
            let occ_surface = seg.nfc_text[byte_start..byte_end].to_owned();
            let loc = (seg.seg_idx, seg.char_starts[t_start]);

            let entry = grouped
                .entry(canonical_phrase.clone())
                .or_insert_with(|| MorphMrAccum {
                    surface_phrase: occ_surface.clone(),
                    canonical_keys: canonical_keys.clone(),
                    unit_len,
                    total_count: 0,
                    in_title: false,
                    sent_map: BTreeMap::new(),
                    earliest: (usize::MAX, usize::MAX),
                });
            entry.total_count += 1;
            if seg.seg_idx == 0 {
                entry.in_title = true;
            } else {
                *entry.sent_map.entry(seg.seg_idx - 1).or_insert(0) += 1;
            }
            if loc < entry.earliest {
                entry.earliest = loc;
                entry.surface_phrase = occ_surface;
                entry.canonical_keys.clone_from(&canonical_keys);
                entry.unit_len = unit_len;
            }
        }
    }

    let mut items: Vec<_> = grouped
        .into_iter()
        .filter(|(_, acc)| acc.total_count >= 2)
        .map(|(canonical_phrase, acc)| {
            (
                acc.earliest,
                acc.unit_len,
                canonical_phrase,
                acc.surface_phrase,
                acc.canonical_keys,
                acc.total_count,
                acc.in_title,
                acc.sent_map.into_iter().collect::<Vec<(usize, u32)>>(),
            )
        })
        .collect();

    items.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    items
        .into_iter()
        .enumerate()
        .map(
            |(
                mr_id,
                (
                    earliest_location,
                    unit_len,
                    canonical_phrase,
                    surface_phrase,
                    canonical_keys,
                    total_count,
                    in_title,
                    sentence_tf,
                ),
            )| MaximalRepeat {
                mr_id,
                canonical_phrase,
                surface_phrase,
                canonical_keys,
                unit_len,
                is_multiword: unit_len >= 2,
                total_count,
                in_title,
                sentence_tf,
                earliest_location,
            },
        )
        .collect()
}

fn extract_char_mode_mrs(title: &str, body_sentences: &[String]) -> Vec<MaximalRepeat> {
    let mut seq: Vec<u32> = Vec::new();
    // Map each position in `seq` back to `(seg_idx, char_offset)` where `seg_idx = 0` is title.
    let mut origin: Vec<(usize, usize)> = Vec::new();
    let mut seg_nfc_chars: BTreeMap<usize, Vec<char>> = BTreeMap::new();
    let mut next_sentinel_id = SENTINEL_BASE;

    let mut push_segment = |seg_idx: usize, raw: &str| {
        let nfc_orig: String = raw.nfc().collect();
        let orig_chars: Vec<char> = nfc_orig.chars().collect();
        let lower_nfc: String = nfc_orig.to_lowercase().nfc().collect();
        seg_nfc_chars.insert(seg_idx, orig_chars);

        let mut need_boundary = false;
        for (char_pos, ch) in lower_nfc.chars().enumerate() {
            if ch.is_alphanumeric() {
                if need_boundary {
                    seq.push(next_sentinel_id);
                    origin.push((seg_idx, char_pos));
                    next_sentinel_id += 1;
                    need_boundary = false;
                }
                seq.push(ch as u32);
                origin.push((seg_idx, char_pos));
            } else {
                need_boundary = true;
            }
        }
        seq.push(next_sentinel_id);
        origin.push((seg_idx, 0));
        next_sentinel_id += 1;
    };

    if !title.trim().is_empty() {
        push_segment(0, title);
    }
    for (i, sent) in body_sentences.iter().enumerate() {
        push_segment(i + 1, sent);
    }

    let raw_mrs = extract_raw_maximal_repeats(&seq, 2);
    let mut items = Vec::new();

    for rm in raw_mrs {
        let mut phrase = String::with_capacity(rm.pattern.len() * 3);
        let mut valid = true;
        for &code in &rm.pattern {
            if let Some(ch) = char::from_u32(code) {
                phrase.push(ch);
            } else {
                valid = false;
                break;
            }
        }
        if !valid || phrase.trim().is_empty() || !phrase.chars().any(char::is_alphanumeric) {
            continue;
        }

        let mut in_title = false;
        let mut sent_counts: BTreeMap<usize, u32> = BTreeMap::new();
        let mut earliest = (usize::MAX, usize::MAX);

        for &pos in &rm.positions {
            let loc = origin[pos];
            if loc < earliest {
                earliest = loc;
            }
            if loc.0 == 0 {
                in_title = true;
            } else {
                *sent_counts.entry(loc.0 - 1).or_insert(0) += 1;
            }
        }

        let surface_phrase = seg_nfc_chars
            .get(&earliest.0)
            .and_then(|chars| {
                let end = earliest.1.saturating_add(rm.pattern.len());
                (end <= chars.len()).then(|| chars[earliest.1..end].iter().collect::<String>())
            })
            .unwrap_or_else(|| phrase.clone());

        items.push((
            earliest,
            rm.pattern.len(),
            phrase,
            surface_phrase,
            rm.count,
            in_title,
            sent_counts.into_iter().collect::<Vec<(usize, u32)>>(),
        ));
    }

    items.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    items
        .into_iter()
        .enumerate()
        .map(
            |(
                mr_id,
                (
                    earliest_location,
                    unit_len,
                    canonical_phrase,
                    surface_phrase,
                    total_count,
                    in_title,
                    sentence_tf,
                ),
            )| MaximalRepeat {
                mr_id,
                canonical_phrase,
                surface_phrase,
                canonical_keys: Vec::new(),
                unit_len,
                is_multiword: unit_len >= 2,
                total_count,
                in_title,
                sentence_tf,
                earliest_location,
            },
        )
        .collect()
}

fn gap_is_clean_phrase_connector(gap: &str) -> bool {
    !gap.is_empty() && gap.chars().all(|c| c.is_whitespace() || c == '-')
}

fn extract_word_mode_mrs(title: &str, body_sentences: &[String]) -> Vec<MaximalRepeat> {
    struct SegmentTokens {
        seg_idx: usize,
        nfc_text: String,
        // `(lower_word, byte_start, byte_end, char_start)` in `nfc_text`
        words: Vec<(String, usize, usize, usize)>,
    }

    let build_seg = |seg_idx: usize, raw: &str| -> SegmentTokens {
        let nfc_text: String = raw.nfc().collect();
        let mut byte_to_char = BTreeMap::new();
        for (c_idx, (b_idx, _)) in nfc_text.char_indices().enumerate() {
            byte_to_char.insert(b_idx, c_idx);
        }
        byte_to_char.insert(nfc_text.len(), nfc_text.chars().count());

        let mut words = Vec::new();
        for (b_start, word) in nfc_text.unicode_word_indices() {
            if !word.chars().any(char::is_alphanumeric) {
                continue;
            }
            let b_end = b_start + word.len();
            let c_start = byte_to_char.get(&b_start).copied().unwrap_or(0);
            let lower_word: String = word.to_lowercase().nfc().collect();
            words.push((lower_word, b_start, b_end, c_start));
        }
        SegmentTokens {
            seg_idx,
            nfc_text,
            words,
        }
    };

    let mut segments = Vec::with_capacity(1 + body_sentences.len());
    if !title.trim().is_empty() {
        segments.push(build_seg(0, title));
    }
    for (i, sent) in body_sentences.iter().enumerate() {
        segments.push(build_seg(i + 1, sent));
    }

    let mut vocab_set = BTreeSet::new();
    for seg in &segments {
        for (w, _, _, _) in &seg.words {
            vocab_set.insert(w.clone());
        }
    }
    let mut vocab_to_id = BTreeMap::new();
    for (idx, w) in vocab_set.into_iter().enumerate() {
        vocab_to_id.insert(w, (idx + 1) as u32);
    }

    let mut seq: Vec<u32> = Vec::new();
    // `(seg_slot_in_segments, word_index_in_seg)`
    let mut origin: Vec<(usize, usize)> = Vec::new();
    let mut next_sentinel_id = SENTINEL_BASE;

    for (seg_slot, seg) in segments.iter().enumerate() {
        for (w_idx, (word, b_start, _, _)) in seg.words.iter().enumerate() {
            if w_idx > 0 {
                let prev_end = seg.words[w_idx - 1].2;
                let gap = &seg.nfc_text[prev_end..*b_start];
                if !gap_is_clean_phrase_connector(gap) {
                    seq.push(next_sentinel_id);
                    origin.push((seg_slot, w_idx));
                    next_sentinel_id += 1;
                }
            }
            let id = vocab_to_id[word];
            seq.push(id);
            origin.push((seg_slot, w_idx));
        }
        seq.push(next_sentinel_id);
        origin.push((seg_slot, 0));
        next_sentinel_id += 1;
    }

    struct WordMrAccum {
        surface_phrase: String,
        unit_len: usize,
        total_count: usize,
        in_title: bool,
        sent_map: BTreeMap<usize, u32>,
        earliest: (usize, usize),
    }

    let raw_mrs = extract_raw_maximal_repeats(&seq, 2);
    let mut grouped: BTreeMap<String, WordMrAccum> = BTreeMap::new();

    for rm in raw_mrs {
        let unit_len = rm.pattern.len();
        for &pos in &rm.positions {
            let (seg_slot, w_start) = origin[pos];
            let seg = &segments[seg_slot];
            let w_end = w_start + unit_len - 1;
            let byte_start = seg.words[w_start].1;
            let byte_end = seg.words[w_end].2;
            let verbatim_surface = seg.nfc_text[byte_start..byte_end].to_owned();
            let lower_key: String = verbatim_surface.to_lowercase().nfc().collect();
            let loc = (seg.seg_idx, seg.words[w_start].3);

            let entry = grouped.entry(lower_key).or_insert_with(|| WordMrAccum {
                surface_phrase: verbatim_surface.clone(),
                unit_len,
                total_count: 0,
                in_title: false,
                sent_map: BTreeMap::new(),
                earliest: (usize::MAX, usize::MAX),
            });
            entry.total_count += 1;
            if seg.seg_idx == 0 {
                entry.in_title = true;
            } else {
                *entry.sent_map.entry(seg.seg_idx - 1).or_insert(0) += 1;
            }
            if loc < entry.earliest {
                entry.earliest = loc;
                entry.surface_phrase = verbatim_surface;
            }
        }
    }

    let mut items: Vec<_> = grouped
        .into_iter()
        .filter(|(_, acc)| acc.total_count >= 2)
        .map(|(phrase, acc)| {
            (
                acc.earliest,
                acc.unit_len,
                phrase,
                acc.surface_phrase,
                acc.total_count,
                acc.in_title,
                acc.sent_map.into_iter().collect::<Vec<(usize, u32)>>(),
            )
        })
        .collect();

    items.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    items
        .into_iter()
        .enumerate()
        .map(
            |(
                mr_id,
                (
                    earliest_location,
                    unit_len,
                    canonical_phrase,
                    surface_phrase,
                    total_count,
                    in_title,
                    sentence_tf,
                ),
            )| MaximalRepeat {
                mr_id,
                canonical_phrase,
                surface_phrase,
                canonical_keys: Vec::new(),
                unit_len,
                is_multiword: unit_len >= 2,
                total_count,
                in_title,
                sentence_tf,
                earliest_location,
            },
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn naive_suffix_array_and_lcp(seq: &[u32]) -> (Vec<usize>, Vec<usize>) {
        let n = seq.len();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut sa: Vec<usize> = (0..n).collect();
        sa.sort_by(|&a, &b| seq[a..].cmp(&seq[b..]));

        let mut lcp = vec![0usize; n];
        for r in 1..n {
            let s1 = &seq[sa[r - 1]..];
            let s2 = &seq[sa[r]..];
            let mut h = 0usize;
            while h < s1.len()
                && h < s2.len()
                && !is_sentinel(s1[h])
                && !is_sentinel(s2[h])
                && s1[h] == s2[h]
            {
                h += 1;
            }
            lcp[r] = h;
        }
        (sa, lcp)
    }

    fn naive_maximal_repeats(seq: &[u32], min_len: usize) -> Vec<RawMaximalRepeat> {
        let n = seq.len();
        let effective_min = min_len.max(1);
        let mut occ_map: BTreeMap<Vec<u32>, Vec<usize>> = BTreeMap::new();

        for start in 0..n {
            for end in (start + effective_min)..=n {
                let sub = &seq[start..end];
                if sub.iter().any(|&x| is_sentinel(x)) {
                    break;
                }
                occ_map.entry(sub.to_vec()).or_default().push(start);
            }
        }

        let mut out = Vec::new();
        for (pattern, positions) in &occ_map {
            if positions.len() < 2 {
                continue;
            }
            let mut right_same = false;
            if let Some(&p0) = positions.first() {
                if p0 + pattern.len() < n && !is_sentinel(seq[p0 + pattern.len()]) {
                    let ext_sym = seq[p0 + pattern.len()];
                    if positions
                        .iter()
                        .all(|&p| p + pattern.len() < n && seq[p + pattern.len()] == ext_sym)
                    {
                        right_same = true;
                    }
                }
            }
            if right_same {
                continue;
            }

            let mut left_same = false;
            if let Some(&p0) = positions.first() {
                if p0 > 0 && !is_sentinel(seq[p0 - 1]) {
                    let ext_sym = seq[p0 - 1];
                    if positions.iter().all(|&p| p > 0 && seq[p - 1] == ext_sym) {
                        left_same = true;
                    }
                }
            }
            if left_same {
                continue;
            }

            out.push(RawMaximalRepeat {
                pattern: pattern.clone(),
                count: positions.len(),
                first_pos: positions[0],
                positions: positions.clone(),
            });
        }

        out.sort_by(|a, b| {
            a.first_pos
                .cmp(&b.first_pos)
                .then_with(|| a.pattern.len().cmp(&b.pattern.len()))
                .then_with(|| a.pattern.cmp(&b.pattern))
        });
        out
    }

    #[test]
    fn document_mrs_do_not_cross_sentence_boundaries() {
        let title = "European Central Bank outlook";
        let sents = vec![
            "The European Central Bank reviewed grid modernization plans.".to_owned(),
            "Analysts welcomed grid modernization across regional utilities.".to_owned(),
        ];
        let mrs = extract_document_maximal_repeats("eng", title, &sents);
        let phrases: Vec<&str> = mrs.iter().map(|m| m.canonical_phrase.as_str()).collect();
        assert!(phrases.contains(&"european central bank"));
        assert!(phrases.contains(&"grid modernization"));
        assert!(!phrases.iter().any(|p| p.contains("plans analysts")));
    }

    #[test]
    fn cjk_document_extracts_maximal_repeats_without_punctuation() {
        let title = "2026年送電網の広域連系計画";
        let sents = vec![
            "政府は送電網の広域連系と省電力化を発表した。".to_owned(),
            "各地域で送電網の広域連系が順調に進んでいる。".to_owned(),
        ];
        let mrs = extract_document_maximal_repeats("jpn", title, &sents);
        assert!(mrs.iter().any(|m| m.canonical_phrase == "送電網の広域連系"));
    }

    #[test]
    fn morph_token_mode_extracts_morpheme_aligned_cjk_mrs_and_excludes_function_only_mrs() {
        let s0 = "送電網の広域連系では効果が確認された。";
        let s1 = "地域間で送電網の広域連系では安定が進む。";
        let build_tokens = |text: &str, specs: &[(&str, &str, MorphRole)]| -> Vec<MorphToken> {
            let mut cursor = 0usize;
            let mut out = Vec::new();
            for &(surf, key, role) in specs {
                let rel = text[cursor..].find(surf).unwrap();
                let start = cursor + rel;
                let end = start + surf.len();
                out.push(MorphToken {
                    byte_start: start,
                    byte_end: end,
                    surface: surf.to_owned(),
                    canonical_key: key.to_owned(),
                    role,
                });
                cursor = end;
            }
            out
        };

        let t0 = build_tokens(
            s0,
            &[
                ("送電網", "送電網", MorphRole::Content),
                ("の", "の", MorphRole::Function),
                ("広域", "広域", MorphRole::Content),
                ("連系", "連系", MorphRole::Content),
                ("で", "で", MorphRole::Function),
                ("は", "は", MorphRole::Function),
                ("効果", "効果", MorphRole::Content),
                ("が", "が", MorphRole::Function),
                ("確認", "確認", MorphRole::Content),
                ("さ", "する", MorphRole::Function),
                ("れ", "れる", MorphRole::Function),
                ("た", "た", MorphRole::Function),
                ("。", "。", MorphRole::Punctuation),
            ],
        );
        let t1 = build_tokens(
            s1,
            &[
                ("地域間", "地域間", MorphRole::Content),
                ("で", "で", MorphRole::Function),
                ("送電網", "送電網", MorphRole::Content),
                ("の", "の", MorphRole::Function),
                ("広域", "広域", MorphRole::Content),
                ("連系", "連系", MorphRole::Content),
                ("で", "で", MorphRole::Function),
                ("は", "は", MorphRole::Function),
                ("安定", "安定", MorphRole::Content),
                ("が", "が", MorphRole::Function),
                ("進む", "進む", MorphRole::Content),
                ("。", "。", MorphRole::Punctuation),
            ],
        );

        let mrs = extract_document_maximal_repeats_with_tokens(
            "jpn",
            "",
            &[],
            &[s0.to_owned(), s1.to_owned()],
            &[t0, t1],
        );
        // Must recover morpheme-aligned phrase and never emit pure-function `では`.
        assert!(mrs
            .iter()
            .any(|m| m.surface_phrase.starts_with("送電網の広域連系")));
        assert!(!mrs.iter().any(|m| m.canonical_phrase == "では"));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn prop_sais_lcp_and_maximal_repeats_match_naive_quadratic(
            raw_tokens in prop::collection::vec(0u32..8u32, 0..=48),
            min_len in 1usize..=4,
        ) {
            let mut next_sent = SENTINEL_BASE;
            let seq: Vec<u32> = raw_tokens
                .into_iter()
                .map(|t| {
                    if t == 7 {
                        let s = next_sent;
                        next_sent += 1;
                        s
                    } else {
                        t + 1
                    }
                })
                .collect();

            let sa = sais_suffix_array(&seq);
            let lcp = kasai_lcp(&seq, &sa);
            let (naive_sa, naive_lcp) = naive_suffix_array_and_lcp(&seq);
            prop_assert_eq!(&sa, &naive_sa);
            prop_assert_eq!(&lcp, &naive_lcp);

            let fast_mrs = extract_raw_maximal_repeats(&seq, min_len);
            let ref_mrs = naive_maximal_repeats(&seq, min_len);
            prop_assert_eq!(&fast_mrs, &ref_mrs);
        }
    }
}
