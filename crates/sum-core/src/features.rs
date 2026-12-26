//! Language-neutral 3-tier feature extraction (`LEX`, `MR`, `FACT`) and Stage A3 `Fact` assembly.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

use crate::config::PipelineConfig;
use crate::sais::{extract_document_maximal_repeats, is_unspaced_script_char, MaximalRepeat};
use crate::stage_a3::{Fact, F_FACT_MAX};

/// Tier classification determining feature boost `tau` (`FACT = 1.5`, `MR = 1.3`, `LEX = 1.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FeatureTier {
    Fact,
    Mr,
    Lex,
}

impl FeatureTier {
    /// Return the configured `tau` multiplier for this feature tier.
    #[must_use]
    pub const fn tau(self, cfg: &PipelineConfig) -> f64 {
        match self {
            Self::Fact => cfg.tau.0,
            Self::Mr => cfg.tau.1,
            Self::Lex => cfg.tau.2,
        }
    }
}

/// Verbatim surface hit for a quantity or explicit date pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceFactHit {
    pub canonical_key: String,
    pub surface: String,
}

/// Verbatim surface hit for an entity anchor pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityFactHit {
    pub canonical_key: String,
    pub surface: String,
    pub is_multiword: bool,
}

/// Structured OOV fact hits extracted from a single text segment.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtractedSlots {
    pub quantities: Vec<SurfaceFactHit>,
    pub explicit_dates: Vec<SurfaceFactHit>,
    pub entity_anchors: Vec<EntityFactHit>,
}

const fn is_currency_symbol(ch: char) -> bool {
    matches!(ch, '$' | '\u{20AC}' | '\u{00A3}' | '\u{00A5}' | '\u{20B9}')
}

fn is_unit_or_currency_word(lower: &str) -> bool {
    matches!(
        lower,
        "%"
            | "percent"
            | "percentage"
            | "bp"
            | "bps"
            | "k"
            | "m"
            | "b"
            | "t"
            | "thousand"
            | "million"
            | "billion"
            | "trillion"
            | "lakh"
            | "lakhs"
            | "crore"
            | "crores"
            | "\u{0932}\u{093E}\u{0916}"
            | "\u{0915}\u{0930}\u{094B}\u{0921}\u{093C}"
            | "\u{0915}\u{0930}\u{094B}\u{0921}"
            | "usd"
            | "eur"
            | "gbp"
            | "jpy"
            | "cny"
            | "rmb"
            | "inr"
            | "chf"
            | "cad"
            | "aud"
            | "dollar"
            | "dollars"
            | "euro"
            | "euros"
            | "pound"
            | "pounds"
            | "yen"
            | "yuan"
            | "rupee"
            | "rupees"
    )
}

fn is_attached_unit_suffix(suffix: &str) -> bool {
    let lower = suffix.to_lowercase();
    matches!(
        lower.as_str(),
        "%"
            | "bp"
            | "bps"
            | "k"
            | "m"
            | "b"
            | "t"
            | "\u{5104}\u{5186}"
            | "\u{4E07}\u{5186}"
            | "\u{5146}\u{5186}"
            | "\u{5104}"
            | "\u{4E07}"
    )
}

fn parse_year_4(slice: &str) -> Option<u32> {
    if slice.len() == 4 && slice.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(y) = slice.parse::<u32>() {
            if (1900..=2099).contains(&y) {
                return Some(y);
            }
        }
    }
    None
}

fn parse_two_digit_range(slice: &str, lo: u32, hi: u32) -> bool {
    if slice.len() == 2 && slice.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(v) = slice.parse::<u32>() {
            return (lo..=hi).contains(&v);
        }
    }
    false
}

fn spans_overlap(claimed: &[(usize, usize)], s: usize, e: usize) -> bool {
    claimed.iter().any(|&(cs, ce)| s < ce && cs < e)
}

/// Scan explicit absolute date literals (`YYYY-MM-DD`, `YYYY/MM/DD`, `YYYY-Q[1-4]`, `1900..=2099`).
fn scan_explicit_dates(nfc: &str, claimed: &mut Vec<(usize, usize)>, out: &mut Vec<SurfaceFactHit>) {
    let bytes = nfc.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i + 4 <= len {
        if !bytes[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let prev_is_digit_or_dot = i > 0
            && (bytes[i - 1].is_ascii_digit()
                || (bytes[i - 1] == b'.' && i >= 2 && bytes[i - 2].is_ascii_digit()));
        if prev_is_digit_or_dot {
            i += 1;
            continue;
        }

        if let Some(_year) = std::str::from_utf8(&bytes[i..i + 4])
            .ok()
            .and_then(parse_year_4)
        {
            // Check YYYY-MM-DD or YYYY/MM/DD
            if i + 10 <= len
                && (bytes[i + 4] == b'-' || bytes[i + 4] == b'/')
                && bytes[i + 7] == bytes[i + 4]
            {
                let mm_ok = std::str::from_utf8(&bytes[i + 5..i + 7])
                    .ok()
                    .is_some_and(|s| parse_two_digit_range(s, 1, 12));
                let dd_ok = std::str::from_utf8(&bytes[i + 8..i + 10])
                    .ok()
                    .is_some_and(|s| parse_two_digit_range(s, 1, 31));
                let next_ok = i + 10 == len || !bytes[i + 10].is_ascii_digit();
                if mm_ok && dd_ok && next_ok {
                    let surface = nfc[i..i + 10].to_owned();
                    let canonical_key = format!("date:{}", surface.replace('/', "-"));
                    claimed.push((i, i + 10));
                    out.push(SurfaceFactHit {
                        canonical_key,
                        surface,
                    });
                    i += 10;
                    continue;
                }
            }

            // Check YYYY-Q[1-4]
            if i + 7 <= len
                && bytes[i + 4] == b'-'
                && (bytes[i + 5] == b'Q' || bytes[i + 5] == b'q')
                && (b'1'..=b'4').contains(&bytes[i + 6])
            {
                let next_ok = i + 7 == len || !bytes[i + 7].is_ascii_alphanumeric();
                if next_ok {
                    let surface = nfc[i..i + 7].to_owned();
                    let canonical_key = format!("date:{}", surface.to_lowercase());
                    claimed.push((i, i + 7));
                    out.push(SurfaceFactHit {
                        canonical_key,
                        surface,
                    });
                    i += 7;
                    continue;
                }
            }

            // Check standalone 4-digit year 1900..=2099
            let next_prevents_year = i + 4 < len
                && (bytes[i + 4].is_ascii_digit()
                    || bytes[i + 4] == b'%'
                    || ((bytes[i + 4] == b'.' || bytes[i + 4] == b',')
                        && i + 5 < len
                        && bytes[i + 5].is_ascii_digit()));
            if !next_prevents_year {
                let surface = nfc[i..i + 4].to_owned();
                let canonical_key = format!("date:{surface}");
                claimed.push((i, i + 4));
                out.push(SurfaceFactHit {
                    canonical_key,
                    surface,
                });
                i += 4;
                continue;
            }
        }

        i += 1;
    }
}

/// Scan numeric quantities with optional currency symbols, scales, percentages, and units.
fn scan_quantities(nfc: &str, claimed: &mut Vec<(usize, usize)>, out: &mut Vec<SurfaceFactHit>) {
    let bytes = nfc.as_bytes();
    let len = bytes.len();
    let mut idx = 0usize;

    while idx < len {
        let ch = nfc[idx..].chars().next().unwrap();
        let ch_len = ch.len_utf8();

        let (span_start, num_start) = if is_currency_symbol(ch) {
            let mut p = idx + ch_len;
            while p < len && bytes[p] == b' ' {
                p += 1;
            }
            if p < len && bytes[p].is_ascii_digit() {
                (idx, p)
            } else {
                idx += ch_len;
                continue;
            }
        } else if ch.is_ascii_digit() {
            let prev_alnum = idx > 0
                && nfc[..idx]
                    .chars()
                    .next_back()
                    .is_some_and(|p| p.is_ascii_alphabetic() || p == '-');
            if prev_alnum {
                idx += 1;
                continue;
            }
            (idx, idx)
        } else {
            idx += ch_len;
            continue;
        };

        // Scan number body: digits with internal `,` or `.` followed by digits.
        let mut num_end = num_start;
        while num_end < len && bytes[num_end].is_ascii_digit() {
            num_end += 1;
            if num_end + 1 < len
                && (bytes[num_end] == b',' || bytes[num_end] == b'.')
                && bytes[num_end + 1].is_ascii_digit()
            {
                num_end += 1;
            }
        }

        if spans_overlap(claimed, span_start, num_end) {
            idx = num_end.max(idx + ch_len);
            continue;
        }

        // Reject if immediately glued to trailing Latin identifier (e.g. `3D` or model code).
        let mut span_end = num_end;
        if span_end < len {
            if bytes[span_end] == b'%' {
                span_end += 1;
            } else {
                // Check attached alphabetic/CJK unit suffix (e.g. `bp`, `B`, `M`, `億円`).
                let mut cand_end = span_end;
                for next_ch in nfc[span_end..].chars() {
                    if next_ch.is_alphabetic() {
                        cand_end += next_ch.len_utf8();
                    } else {
                        break;
                    }
                }
                if cand_end > span_end {
                    let attached = &nfc[span_end..cand_end];
                    if is_attached_unit_suffix(attached) {
                        span_end = cand_end;
                    } else if span_start == num_start {
                        // Attached non-unit word (e.g. `1st` or `3D`): skip unless ordinal/model.
                        idx = cand_end;
                        continue;
                    }
                }
            }
        }

        // Check up to 2 whitespace-separated unit / scale / currency words (e.g. `48 billion euros`).
        for _ in 0..2 {
            let mut ws_end = span_end;
            while ws_end < len && bytes[ws_end] == b' ' {
                ws_end += 1;
            }
            if ws_end == span_end || ws_end >= len {
                break;
            }
            if let Some((_, next_word)) = nfc[ws_end..].unicode_word_indices().next() {
                if nfc[ws_end..].starts_with(next_word) {
                    let cand_end = ws_end + next_word.len();
                    if !spans_overlap(claimed, ws_end, cand_end)
                        && is_unit_or_currency_word(&next_word.to_lowercase())
                    {
                        span_end = cand_end;
                        continue;
                    }
                }
            }
            break;
        }

        let surface = nfc[span_start..span_end].to_owned();
        let norm_key: String = surface
            .to_lowercase()
            .chars()
            .filter(|&c| c != ',')
            .collect();
        claimed.push((span_start, span_end));
        out.push(SurfaceFactHit {
            canonical_key: format!("qty:{norm_key}"),
            surface,
        });
        idx = span_end.max(idx + ch_len);
    }
}

const fn is_katakana_char(ch: char) -> bool {
    matches!(ch as u32, 0x30A1..=0x30FA | 0x30FC..=0x30FF)
}

fn is_acronym_or_model_token(token: &str) -> bool {
    let char_count = token.chars().count();
    if char_count < 2 {
        return false;
    }
    let upper_count = token.chars().filter(|c| c.is_uppercase()).count();
    let lower_count = token.chars().filter(|c| c.is_lowercase()).count();
    let digit_count = token.chars().filter(|c| c.is_ascii_digit()).count();
    let starts_upper = token.chars().next().is_some_and(char::is_uppercase);

    if lower_count == 0 && upper_count >= 2 {
        return true;
    }
    if starts_upper && lower_count == 0 && upper_count >= 1 && digit_count >= 1 {
        return true;
    }
    false
}

fn is_proper_capitalized_word(word: &str, stopwords: &BTreeSet<String>) -> bool {
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_uppercase() || word.chars().count() < 2 {
        return false;
    }
    let lower: String = word.to_lowercase().nfc().collect();
    !stopwords.contains(&lower) && !is_unit_or_currency_word(&lower)
}

/// Extract pattern-based `Quantity`, `ExplicitDate`, and `EntityAnchor` slots from a single text segment.
#[must_use]
pub fn extract_segment_slots(
    raw_text: &str,
    lang: &str,
    stopwords: &BTreeSet<String>,
) -> ExtractedSlots {
    let nfc: String = raw_text.nfc().collect();
    if nfc.trim().is_empty() {
        return ExtractedSlots::default();
    }

    let mut claimed: Vec<(usize, usize)> = Vec::new();
    let mut explicit_dates = Vec::new();
    let mut quantities = Vec::new();
    let mut entity_anchors = Vec::new();

    scan_explicit_dates(&nfc, &mut claimed, &mut explicit_dates);
    scan_quantities(&nfc, &mut claimed, &mut quantities);

    // Rule 3: Japanese Katakana runs of length >= 2 characters.
    let mut kata_start: Option<usize> = None;
    let mut kata_chars = 0usize;
    for (b_idx, ch) in nfc.char_indices() {
        if is_katakana_char(ch) {
            if kata_start.is_none() {
                kata_start = Some(b_idx);
                kata_chars = 0;
            }
            kata_chars += 1;
        } else if let Some(s_byte) = kata_start.take() {
            if kata_chars >= 2 && !spans_overlap(&claimed, s_byte, b_idx) {
                let surface = nfc[s_byte..b_idx].to_owned();
                entity_anchors.push(EntityFactHit {
                    canonical_key: format!("ent:{}", surface.to_lowercase()),
                    surface,
                    is_multiword: false,
                });
            }
            kata_chars = 0;
        }
    }
    if let Some(s_byte) = kata_start {
        if kata_chars >= 2 && !spans_overlap(&claimed, s_byte, nfc.len()) {
            let surface = nfc[s_byte..].to_owned();
            entity_anchors.push(EntityFactHit {
                canonical_key: format!("ent:{}", surface.to_lowercase()),
                surface,
                is_multiword: false,
            });
        }
    }

    // Build word tokens (merging hyphenated alphanumeric model names such as `GPT-4` or `ISO-639`).
    let raw_words: Vec<(usize, usize)> = nfc
        .unicode_word_indices()
        .filter(|&(_, w)| w.chars().any(char::is_alphanumeric))
        .map(|(s, w)| (s, s + w.len()))
        .collect();

    let mut merged_words: Vec<(usize, usize)> = Vec::with_capacity(raw_words.len());
    for (s, e) in raw_words {
        if let Some(last) = merged_words.last_mut() {
            if last.1 < s && &nfc[last.1..s] == "-" {
                let left = &nfc[last.0..last.1];
                let right = &nfc[s..e];
                if left.chars().next().is_some_and(char::is_uppercase)
                    && right.chars().any(|c| c.is_ascii_digit() || c.is_uppercase())
                {
                    last.1 = e;
                    continue;
                }
            }
        }
        merged_words.push((s, e));
    }

    let is_deu = lang.trim().eq_ignore_ascii_case("deu");

    // Rule 1: Acronym / model token at sentence start (pos == 0).
    if let Some(&(s0, e0)) = merged_words.first() {
        let w0 = &nfc[s0..e0];
        if !spans_overlap(&claimed, s0, e0) && is_acronym_or_model_token(w0) {
            entity_anchors.push(EntityFactHit {
                canonical_key: format!("ent:{}", w0.to_lowercase()),
                surface: w0.to_owned(),
                is_multiword: false,
            });
        }
    }

    // Rules 1 & 2 for non-sentence-initial tokens (`pos >= 1`), grouping contiguous capitalized runs.
    let mut pos = 1usize;
    while pos < merged_words.len() {
        let (ws, we) = merged_words[pos];
        let word = &nfc[ws..we];
        if spans_overlap(&claimed, ws, we) {
            pos += 1;
            continue;
        }

        if is_proper_capitalized_word(word, stopwords) {
            let mut end_pos = pos;
            while end_pos + 1 < merged_words.len() {
                let prev_end = merged_words[end_pos].1;
                let (ns, ne) = merged_words[end_pos + 1];
                let gap = &nfc[prev_end..ns];
                if gap.chars().all(char::is_whitespace)
                    && !spans_overlap(&claimed, ns, ne)
                    && is_proper_capitalized_word(&nfc[ns..ne], stopwords)
                {
                    end_pos += 1;
                } else {
                    break;
                }
            }

            let run_words = end_pos - pos + 1;
            let phrase_start = merged_words[pos].0;
            let phrase_end = merged_words[end_pos].1;
            let surface = nfc[phrase_start..phrase_end].to_owned();

            if run_words >= 2 {
                entity_anchors.push(EntityFactHit {
                    canonical_key: format!("ent:{}", surface.to_lowercase()),
                    surface,
                    is_multiword: true,
                });
            } else if !is_deu || is_acronym_or_model_token(word) {
                entity_anchors.push(EntityFactHit {
                    canonical_key: format!("ent:{}", surface.to_lowercase()),
                    surface,
                    is_multiword: false,
                });
            }

            pos = end_pos + 1;
        } else if is_acronym_or_model_token(word) {
            entity_anchors.push(EntityFactHit {
                canonical_key: format!("ent:{}", word.to_lowercase()),
                surface: word.to_owned(),
                is_multiword: false,
            });
            pos += 1;
        } else {
            pos += 1;
        }
    }

    ExtractedSlots {
        quantities,
        explicit_dates,
        entity_anchors,
    }
}

/// Extract normalized `LEX` term counts (UAX #29 words + script-adaptive CJK character 2..=3-grams)
/// from a single text segment. Every returned term is an exact substring of `raw_text.to_lowercase().nfc()`.
#[must_use]
pub fn extract_lex_term_counts(
    raw_text: &str,
    stopwords: &BTreeSet<String>,
) -> BTreeMap<String, u32> {
    let lower_nfc: String = raw_text.to_lowercase().nfc().collect();
    let mut counts: BTreeMap<String, u32> = BTreeMap::new();

    // 1. Spaced words (skipping pure unspaced-script segments handled by CJK 2..=3-grams below).
    for word in lower_nfc.unicode_words() {
        if !word.chars().any(char::is_alphanumeric) {
            continue;
        }
        if word.chars().all(is_unspaced_script_char) {
            continue;
        }
        if stopwords.contains(word) {
            continue;
        }
        if word.chars().count() < 2 && !word.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        *counts.entry(word.to_owned()).or_insert(0) += 1;
    }

    // 2. Script-adaptive character bigrams and trigrams (`2..=3`) across contiguous unspaced runs.
    let mut run_chars: Vec<char> = Vec::new();
    let mut flush_cjk_run = |chars: &mut Vec<char>| {
        if chars.is_empty() {
            return;
        }
        if chars.len() == 1 {
            let single: String = chars.iter().collect();
            if !stopwords.contains(&single) {
                *counts.entry(single).or_insert(0) += 1;
            }
        } else {
            for n in 2..=3usize {
                if chars.len() >= n {
                    for window in chars.windows(n) {
                        let ngram: String = window.iter().collect();
                        if !stopwords.contains(&ngram) {
                            *counts.entry(ngram).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        chars.clear();
    };

    for ch in lower_nfc.chars() {
        if is_unspaced_script_char(ch) {
            run_chars.push(ch);
        } else {
            flush_cjk_run(&mut run_chars);
        }
    }
    flush_cjk_run(&mut run_chars);

    // Fallback if all words in a non-empty sentence were stopwords so the sentence retains signal.
    if counts.is_empty() {
        for word in lower_nfc.unicode_words() {
            if word.chars().any(char::is_alphanumeric) {
                *counts.entry(word.to_owned()).or_insert(0) += 1;
            }
        }
    }

    counts
}

/// Unified feature entry in the document feature catalog (`0..M`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureEntry {
    pub feature_id: usize,
    pub tier: FeatureTier,
    pub canonical_key: String,
    pub df: usize,
    pub in_title: bool,
    pub earliest_sentence: usize,
}

/// Complete extracted document feature bundle feeding `blocks`, `graph`, `chains`, and `stage_a3`.
#[derive(Debug, Clone)]
pub struct DocumentFeatureBundle {
    pub catalog: Vec<FeatureEntry>,
    pub title_feature_ids: BTreeSet<usize>,
    /// Per-sentence sorted `(feature_id, tf)` lists for `i in 0..N`.
    pub sentence_feature_tf: Vec<Vec<(usize, u32)>>,
    pub maximal_repeats: Vec<MaximalRepeat>,
    pub stage_a3_facts: Vec<Fact>,
    pub doc_isf_counts: BTreeMap<String, u32>,
}

/// Compute strictly positive inverse sentence frequency `ln((N + 1) / (df + 0.5)) + 1.0`.
#[must_use]
pub fn compute_isf(num_sentences: usize, df: usize) -> f64 {
    (((num_sentences as f64) + 1.0) / ((df as f64) + 0.5)).ln() + 1.0
}

/// Extract all 3 feature tiers (`LEX`, `MR`, `FACT`) and assemble up to `F_FACT_MAX = 2048`
/// Stage A3 `Fact` records.
#[must_use]
pub fn extract_document_features(
    cfg: &PipelineConfig,
    lang: &str,
    title: &str,
    sentences: &[String],
    stopwords: &BTreeSet<String>,
) -> DocumentFeatureBundle {
    let n = sentences.len();
    let maximal_repeats = extract_document_maximal_repeats(lang, title, sentences);

    // Map `(tier, canonical_key)` -> `(in_title, BTreeMap<sent_idx, tf>)`
    let mut raw_features: BTreeMap<(FeatureTier, String), (bool, BTreeMap<usize, u32>)> =
        BTreeMap::new();

    // 1. Ingest `LEX` features from title and sentences.
    for (term, _) in extract_lex_term_counts(title, stopwords) {
        let entry = raw_features
            .entry((FeatureTier::Lex, format!("lex:{term}")))
            .or_insert_with(|| (false, BTreeMap::new()));
        entry.0 = true;
    }
    let mut doc_isf_counts: BTreeMap<String, u32> = BTreeMap::new();
    for (sent_idx, sent_text) in sentences.iter().enumerate() {
        for (term, tf) in extract_lex_term_counts(sent_text, stopwords) {
            *doc_isf_counts.entry(term.clone()).or_insert(0) += 1;
            let entry = raw_features
                .entry((FeatureTier::Lex, format!("lex:{term}")))
                .or_insert_with(|| (false, BTreeMap::new()));
            *entry.1.entry(sent_idx).or_insert(0) += tf;
        }
    }

    // 2. Ingest `MR` features and Rule 4 title+body co-occurring multi-word `MR` entity anchors.
    for mr in &maximal_repeats {
        let key = format!("mr:{}", mr.canonical_phrase);
        let entry = raw_features
            .entry((FeatureTier::Mr, key))
            .or_insert_with(|| (false, BTreeMap::new()));
        if mr.in_title {
            entry.0 = true;
        }
        for &(sent_idx, tf) in &mr.sentence_tf {
            *entry.1.entry(sent_idx).or_insert(0) += tf;
        }

        // Rule 4: Multi-word MR co-occurring in both title and body is promoted to an EntityAnchor FACT.
        if mr.is_multiword && mr.in_title && !mr.sentence_tf.is_empty() {
            let fact_entry = raw_features
                .entry((FeatureTier::Fact, format!("ent:{}", mr.canonical_phrase)))
                .or_insert_with(|| (true, BTreeMap::new()));
            fact_entry.0 = true;
            for &(sent_idx, tf) in &mr.sentence_tf {
                *fact_entry.1.entry(sent_idx).or_insert(0) += tf;
            }
        }
    }

    // 3. Ingest `FACT` features (`Quantity`, `ExplicitDate`, `EntityAnchor`) from title and body.
    let title_slots = extract_segment_slots(title, lang, stopwords);
    for hit in title_slots
        .quantities
        .iter()
        .chain(title_slots.explicit_dates.iter())
    {
        let entry = raw_features
            .entry((FeatureTier::Fact, hit.canonical_key.clone()))
            .or_insert_with(|| (false, BTreeMap::new()));
        entry.0 = true;
    }
    for hit in &title_slots.entity_anchors {
        let entry = raw_features
            .entry((FeatureTier::Fact, hit.canonical_key.clone()))
            .or_insert_with(|| (false, BTreeMap::new()));
        entry.0 = true;
    }

    for (sent_idx, sent_text) in sentences.iter().enumerate() {
        let slots = extract_segment_slots(sent_text, lang, stopwords);
        for hit in slots.quantities.iter().chain(slots.explicit_dates.iter()) {
            let entry = raw_features
                .entry((FeatureTier::Fact, hit.canonical_key.clone()))
                .or_insert_with(|| (false, BTreeMap::new()));
            *entry.1.entry(sent_idx).or_insert(0) += 1;
        }
        for hit in &slots.entity_anchors {
            let entry = raw_features
                .entry((FeatureTier::Fact, hit.canonical_key.clone()))
                .or_insert_with(|| (false, BTreeMap::new()));
            *entry.1.entry(sent_idx).or_insert(0) += 1;
        }
    }

    // Build dense feature catalog and per-sentence posting lists.
    let mut catalog = Vec::with_capacity(raw_features.len());
    let mut title_feature_ids = BTreeSet::new();
    let mut sentence_feature_tf = vec![Vec::new(); n];

    for (feature_id, ((tier, canonical_key), (in_title, sent_map))) in
        raw_features.into_iter().enumerate()
    {
        let df = sent_map.len();
        let earliest_sentence = sent_map.keys().next().copied().unwrap_or(n);
        if in_title {
            title_feature_ids.insert(feature_id);
        }
        for (s_idx, tf) in sent_map {
            sentence_feature_tf[s_idx].push((feature_id, tf));
        }
        catalog.push(FeatureEntry {
            feature_id,
            tier,
            canonical_key,
            df,
            in_title,
            earliest_sentence,
        });
    }

    // Assemble Stage A3 `Fact` records from `FACT` entries and discriminative `MR` entries.
    let high_isf_df_cap = (n / 2).max(2);
    let mut raw_fact_candidates: Vec<(f64, usize, String, usize, Vec<usize>)> = Vec::new();

    for feat in &catalog {
        if feat.df == 0 {
            continue;
        }
        let include = match feat.tier {
            FeatureTier::Fact => true,
            FeatureTier::Mr => feat.in_title || feat.df <= high_isf_df_cap,
            FeatureTier::Lex => false,
        };
        if !include {
            continue;
        }

        let isf = compute_isf(n, feat.df);
        let raw_weight = feat.tier.tau(cfg) * isf;
        let c0 = usize::from(feat.in_title);

        let mut members = Vec::with_capacity(feat.df);
        for (s_idx, postings) in sentence_feature_tf.iter().enumerate() {
            if postings
                .binary_search_by_key(&feat.feature_id, |&(fid, _)| fid)
                .is_ok()
            {
                members.push(s_idx);
            }
        }
        if !members.is_empty() {
            raw_fact_candidates.push((
                raw_weight,
                feat.earliest_sentence,
                feat.canonical_key.clone(),
                c0,
                members,
            ));
        }
    }

    let max_raw = raw_fact_candidates
        .iter()
        .map(|x| x.0)
        .fold(0.0_f64, f64::max);

    let mut ranked_facts: Vec<(u64, usize, String, Fact)> = raw_fact_candidates
        .into_iter()
        .map(|(raw_w, earliest, key, c0, members)| {
            let phi = if max_raw > 0.0 {
                (((raw_w / max_raw) * (cfg.s_scale as f64)).round() as u64).clamp(1, cfg.s_scale)
            } else {
                1
            };
            (phi, earliest, key, Fact { phi, c0, members })
        })
        .collect();

    ranked_facts.sort_by(|a, b| {
        Reverse(a.0)
            .cmp(&Reverse(b.0))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    if ranked_facts.len() > F_FACT_MAX {
        ranked_facts.truncate(F_FACT_MAX);
    }
    let stage_a3_facts = ranked_facts.into_iter().map(|(_, _, _, f)| f).collect();

    DocumentFeatureBundle {
        catalog,
        title_feature_ids,
        sentence_feature_tf,
        maximal_repeats,
        stage_a3_facts,
        doc_isf_counts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_quantities_dates_acronyms_katakana_and_enforces_german_noun_guard() {
        let stop = BTreeSet::from(["the".to_owned(), "in".to_owned(), "die".to_owned(), "und".to_owned()]);

        // English segment with date, quarter, currency, percentage, acronym, and proper noun.
        let eng = "NVIDIA reported $48B revenue in 2026-Q1 and 3.5% margin expansion in Frankfurt on 2026-04-15, unlike yesterday.";
        let slots = extract_segment_slots(eng, "eng", &stop);

        let dates: Vec<&str> = slots.explicit_dates.iter().map(|h| h.surface.as_str()).collect();
        assert!(dates.contains(&"2026-Q1"));
        assert!(dates.contains(&"2026-04-15"));
        assert!(!dates.iter().any(|d| d.contains("yesterday")));

        let qtys: Vec<&str> = slots.quantities.iter().map(|h| h.surface.as_str()).collect();
        assert!(qtys.contains(&"$48B"));
        assert!(qtys.contains(&"3.5%"));

        let ents: Vec<&str> = slots.entity_anchors.iter().map(|h| h.surface.as_str()).collect();
        assert!(ents.contains(&"NVIDIA"));
        assert!(ents.contains(&"Frankfurt"));

        // German capitalization guard (`lang == "deu"`): single common nouns rejected,
        // multi-word proper nouns and acronyms retained.
        let deu = "Im Quartal meldete die Europäische Zentralbank sowie EZB stabile Produktion und Industrie.";
        let deu_slots = extract_segment_slots(deu, "deu", &stop);
        let deu_ents: Vec<&str> = deu_slots
            .entity_anchors
            .iter()
            .map(|h| h.surface.as_str())
            .collect();
        assert!(deu_ents.contains(&"Europäische Zentralbank"));
        assert!(deu_ents.contains(&"EZB"));
        assert!(!deu_ents.contains(&"Produktion"));
        assert!(!deu_ents.contains(&"Industrie"));

        // Japanese Katakana entity extraction + Hindi crore quantity.
        let jpn = "港湾局はコンテナとサプライチェーンの効率化を進めた。";
        let jpn_slots = extract_segment_slots(jpn, "jpn", &stop);
        let jpn_ents: Vec<&str> = jpn_slots
            .entity_anchors
            .iter()
            .map(|h| h.surface.as_str())
            .collect();
        assert!(jpn_ents.contains(&"コンテナ"));
        assert!(jpn_ents.contains(&"サプライチェーン"));

        let hin = "मंत्रालय ने ₹250 करोड़ और 50 लाख का निवेश घोषित किया।";
        let hin_slots = extract_segment_slots(hin, "hin", &stop);
        let hin_qtys: Vec<&str> = hin_slots.quantities.iter().map(|h| h.surface.as_str()).collect();
        assert!(hin_qtys.contains(&"₹250 करोड़"));
        assert!(hin_qtys.contains(&"50 लाख"));
    }
}
