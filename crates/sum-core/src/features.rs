//! Morphology-first and Type 0 fallback 3-tier feature extraction (`LEX`, `MR`, `FACT`)
//! and Stage A3 `Fact` assembly.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

use crate::config::PipelineConfig;
use crate::sais::{
    extract_document_maximal_repeats_with_tokens, is_unspaced_script_char, MaximalRepeat,
};
use crate::stage_a3::{Fact, F_FACT_MAX};
use crate::types::{MorphRole, MorphToken};
use crate::wsd::WsdOutput;

/// Check whether `ch` is an Arabic combining diacritic (Tashkeel) or Tatweel character.
#[must_use]
pub const fn is_arabic_diacritic_or_tatweel(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0640 | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06ED
    )
}

/// Check whether `ch` belongs to an Arabic Unicode block.
#[must_use]
pub const fn is_arabic_script_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF
    )
}

/// Fold Arabic variant Alef forms (`آ`, `أ`, `إ`, `ٱ`) to bare Alef (`ا`).
#[must_use]
pub const fn fold_arabic_alef(ch: char) -> char {
    match ch {
        '\u{0622}' | '\u{0623}' | '\u{0625}' | '\u{0671}' => '\u{0627}',
        other => other,
    }
}

/// Normalize an arbitrary lowercase/NFC string by stripping Arabic Tashkeel/Tatweel and folding
/// variant Alefs whenever the string contains Arabic script characters.
#[must_use]
pub fn fold_arabic_key(text: &str) -> String {
    let nfc_lower: String = text.to_lowercase().nfc().collect();
    if !nfc_lower.chars().any(is_arabic_script_char) {
        return nfc_lower;
    }
    let mut out = String::with_capacity(nfc_lower.len());
    for ch in nfc_lower.chars() {
        if is_arabic_diacritic_or_tatweel(ch) {
            continue;
        }
        out.push(fold_arabic_alef(ch));
    }
    out
}

/// Tier classification determining feature boost `tau` (`FACT = 1.5`, `MR = 1.3`, `LEX = 1.0`, `CILI = 1.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FeatureTier {
    Fact,
    Mr,
    Cili,
    Lex,
}

impl FeatureTier {
    /// Return the configured `tau` multiplier for this feature tier.
    #[must_use]
    pub const fn tau(self, cfg: &PipelineConfig) -> f64 {
        match self {
            Self::Fact => cfg.tau.0,
            Self::Mr => cfg.tau.1,
            Self::Cili | Self::Lex => cfg.tau.2,
        }
    }
}

/// Verbatim surface hit for a quantity or explicit date pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceFactHit {
    pub canonical_key: String,
    pub surface: String,
    pub byte_start: usize,
}

/// Verbatim surface hit for an entity anchor pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityFactHit {
    pub canonical_key: String,
    pub surface: String,
    pub byte_start: usize,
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
    matches!(
        ch,
        '$' | '\u{20AC}' | '\u{00A3}' | '\u{00A5}' | '\u{20B9}' | '\u{20BD}'
    )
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
            | "millón"
            | "millones"
            | "milliard"
            | "milliards"
            | "milliarde"
            | "milliarden"
            | "млн"
            | "млрд"
            | "трлн"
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
            | "rub"
            | "chf"
            | "cad"
            | "aud"
            | "dollar"
            | "dollars"
            | "dólares"
            | "euro"
            | "euros"
            | "pound"
            | "pounds"
            | "yen"
            | "yuan"
            | "rupee"
            | "rupees"
            | "रुपये"
            | "рублей"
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
            | "\u{4EBF}\u{5143}"
            | "\u{4E07}\u{5143}"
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
                        byte_start: i,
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
                        byte_start: i,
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
                    byte_start: i,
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
            byte_start: span_start,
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

fn is_proper_capitalized_word(
    word: &str,
    role_opt: Option<MorphRole>,
    stopwords: &BTreeSet<String>,
) -> bool {
    if role_opt == Some(MorphRole::Function) || role_opt == Some(MorphRole::Number) {
        return false;
    }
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

/// Extract pattern-based `Quantity`, `ExplicitDate`, and `EntityAnchor` slots without `MorphToken` metadata.
#[must_use]
pub fn extract_segment_slots(
    raw_text: &str,
    lang: &str,
    stopwords: &BTreeSet<String>,
) -> ExtractedSlots {
    extract_segment_slots_with_tokens(raw_text, &[], lang, stopwords)
}

/// Extract pattern-based `Quantity`, `ExplicitDate`, and `EntityAnchor` slots using both
/// verbatim NFC text and [`MorphToken`] boundary/role metadata when available.
#[must_use]
pub fn extract_segment_slots_with_tokens(
    raw_text: &str,
    tokens: &[MorphToken],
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
                    byte_start: s_byte,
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
                byte_start: s_byte,
                is_multiword: false,
            });
        }
    }

    // Build candidate word spans + optional MorphRole using MorphToken boundaries when valid.
    let valid_morph_words: Vec<(usize, usize, Option<MorphRole>)> =
        if !tokens.is_empty() && tokens.iter().all(|t| t.is_valid_in(&nfc)) {
            tokens
                .iter()
                .filter(|t| {
                    t.role != MorphRole::Punctuation && t.surface.chars().any(char::is_alphanumeric)
                })
                .map(|t| (t.byte_start, t.byte_end, Some(t.role)))
                .collect()
        } else {
            nfc.unicode_word_indices()
                .filter(|&(_, w)| w.chars().any(char::is_alphanumeric))
                .map(|(s, w)| (s, s + w.len(), None))
                .collect()
        };

    // Merge hyphenated alphanumeric model codes (e.g. `GPT-4`, `ISO-639`).
    let mut merged_words: Vec<(usize, usize, Option<MorphRole>)> =
        Vec::with_capacity(valid_morph_words.len());
    for (s, e, role) in valid_morph_words {
        if let Some(last) = merged_words.last_mut() {
            if last.1 < s && &nfc[last.1..s] == "-" {
                let left = &nfc[last.0..last.1];
                let right = &nfc[s..e];
                if left.chars().next().is_some_and(char::is_uppercase)
                    && right.chars().any(|c| c.is_ascii_digit() || c.is_uppercase())
                {
                    last.1 = e;
                    last.2 = Some(MorphRole::Content);
                    continue;
                }
            }
        }
        merged_words.push((s, e, role));
    }

    let trimmed_lang = lang.trim();
    let is_deu = trimmed_lang.eq_ignore_ascii_case("deu") || trimmed_lang.eq_ignore_ascii_case("de");

    // Rule 1: Acronym / model token at sentence start (pos == 0).
    if let Some(&(s0, e0, _)) = merged_words.first() {
        let w0 = &nfc[s0..e0];
        if !spans_overlap(&claimed, s0, e0) && is_acronym_or_model_token(w0) {
            entity_anchors.push(EntityFactHit {
                canonical_key: format!("ent:{}", w0.to_lowercase()),
                surface: w0.to_owned(),
                byte_start: s0,
                is_multiword: false,
            });
        }
    }

    // Rules 1 & 2 for non-sentence-initial tokens (`pos >= 1`), grouping contiguous capitalized runs.
    let mut pos = 1usize;
    while pos < merged_words.len() {
        let (ws, we, role) = merged_words[pos];
        let word = &nfc[ws..we];
        if spans_overlap(&claimed, ws, we) {
            pos += 1;
            continue;
        }

        if is_proper_capitalized_word(word, role, stopwords) {
            let mut end_pos = pos;
            while end_pos + 1 < merged_words.len() {
                let prev_end = merged_words[end_pos].1;
                let (ns, ne, nrole) = merged_words[end_pos + 1];
                let gap = &nfc[prev_end..ns];
                if !gap.is_empty()
                    && gap.chars().all(char::is_whitespace)
                    && !spans_overlap(&claimed, ns, ne)
                    && is_proper_capitalized_word(&nfc[ns..ne], nrole, stopwords)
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
                    byte_start: phrase_start,
                    is_multiword: true,
                });
            } else if !is_deu || is_acronym_or_model_token(word) {
                entity_anchors.push(EntityFactHit {
                    canonical_key: format!("ent:{}", surface.to_lowercase()),
                    surface,
                    byte_start: phrase_start,
                    is_multiword: false,
                });
            }

            pos = end_pos + 1;
        } else if is_acronym_or_model_token(word) {
            entity_anchors.push(EntityFactHit {
                canonical_key: format!("ent:{}", word.to_lowercase()),
                surface: word.to_owned(),
                byte_start: ws,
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

/// Extract normalized `LEX` term counts together with earliest byte offset and verbatim NFC surface.
///
/// - When `tokens` is non-empty (60 supported languages), uses `role == MorphRole::Content`
///   `canonical_key` items (eliminating particles, inflections, prepositions, clitics, and function
///   words). If `allow_non_content_fallback` is `true` and all tokens in a sentence were filtered out,
///   falls back to non-punctuation alphanumeric tokens so Track A graph nodes remain connected.
/// - When `tokens` is empty (`Type0Fallback`), preserves the UAX #29 words + script-adaptive
///   character `2..=3`-gram fallback while slicing verbatim original-case NFC `matched_surface`.
#[must_use]
pub fn extract_lex_terms_with_surface(
    raw_text: &str,
    tokens: &[MorphToken],
    stopwords: &BTreeSet<String>,
    allow_non_content_fallback: bool,
) -> BTreeMap<String, (u32, usize, String)> {
    let nfc: String = raw_text.nfc().collect();
    let mut map: BTreeMap<String, (u32, usize, String)> = BTreeMap::new();

    let record_hit = |table: &mut BTreeMap<String, (u32, usize, String)>,
                      key: String,
                      byte_start: usize,
                      surface: &str| {
        if key.is_empty() || surface.is_empty() {
            return;
        }
        let entry = table
            .entry(key)
            .or_insert_with(|| (0, byte_start, surface.to_owned()));
        entry.0 += 1;
        if byte_start < entry.1 {
            entry.1 = byte_start;
            entry.2 = surface.to_owned();
        }
    };

    if !tokens.is_empty() {
        for tok in tokens {
            if tok.role != MorphRole::Content {
                continue;
            }
            let key = tok.canonical_key.trim();
            if key.is_empty() || stopwords.contains(key) {
                continue;
            }
            if key.chars().count() < 2
                && !key.chars().any(is_unspaced_script_char)
                && !key.chars().all(|c| c.is_ascii_digit())
            {
                continue;
            }
            let surface = if tok.is_valid_in(&nfc) {
                &nfc[tok.byte_start..tok.byte_end]
            } else {
                tok.surface.as_str()
            };
            record_hit(&mut map, key.to_owned(), tok.byte_start, surface);
        }

        if allow_non_content_fallback && map.is_empty() {
            for tok in tokens {
                if tok.role == MorphRole::Punctuation {
                    continue;
                }
                let key = tok.canonical_key.trim();
                if key.is_empty() || !tok.surface.chars().any(char::is_alphanumeric) {
                    continue;
                }
                let surface = if tok.is_valid_in(&nfc) {
                    &nfc[tok.byte_start..tok.byte_end]
                } else {
                    tok.surface.as_str()
                };
                record_hit(&mut map, key.to_owned(), tok.byte_start, surface);
            }
        }
        return map;
    }

    // Type 0 fallback: UAX #29 spaced words + script-adaptive character 2..=3-grams over `nfc`.
    for (b_start, raw_word) in nfc.unicode_word_indices() {
        if !raw_word.chars().any(char::is_alphanumeric) {
            continue;
        }
        if raw_word.chars().all(is_unspaced_script_char) {
            continue;
        }
        let lower: String = raw_word.to_lowercase().nfc().collect();
        if stopwords.contains(&lower) {
            continue;
        }
        if lower.chars().count() < 2 && !lower.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        record_hit(&mut map, lower, b_start, raw_word);
    }

    // Script-adaptive character bigrams and trigrams (`2..=3`) across contiguous unspaced runs.
    let mut run: Vec<(usize, usize, char)> = Vec::new();
    let flush_cjk_run = |chars: &mut Vec<(usize, usize, char)>,
                         table: &mut BTreeMap<String, (u32, usize, String)>| {
        if chars.is_empty() {
            return;
        }
        if chars.len() == 1 {
            let (bs, be, _) = chars[0];
            let surf = &nfc[bs..be];
            let key: String = surf.to_lowercase().nfc().collect();
            if !stopwords.contains(&key) {
                record_hit(table, key, bs, surf);
            }
        } else {
            for n in 2..=3usize {
                if chars.len() >= n {
                    for win in chars.windows(n) {
                        let bs = win[0].0;
                        let be = win[n - 1].1;
                        let surf = &nfc[bs..be];
                        let key: String = surf.to_lowercase().nfc().collect();
                        if !stopwords.contains(&key) {
                            record_hit(table, key, bs, surf);
                        }
                    }
                }
            }
        }
        chars.clear();
    };

    for (b_idx, ch) in nfc.char_indices() {
        if is_unspaced_script_char(ch) {
            run.push((b_idx, b_idx + ch.len_utf8(), ch));
        } else {
            flush_cjk_run(&mut run, &mut map);
        }
    }
    flush_cjk_run(&mut run, &mut map);

    if allow_non_content_fallback && map.is_empty() {
        for (b_start, raw_word) in nfc.unicode_word_indices() {
            if raw_word.chars().any(char::is_alphanumeric) {
                let lower: String = raw_word.to_lowercase().nfc().collect();
                record_hit(&mut map, lower, b_start, raw_word);
            }
        }
    }

    map
}

/// Extract normalized `LEX` term counts (Type 0 fallback compatibility wrapper).
#[must_use]
pub fn extract_lex_term_counts(
    raw_text: &str,
    stopwords: &BTreeSet<String>,
) -> BTreeMap<String, u32> {
    extract_lex_terms_with_surface(raw_text, &[], stopwords, true)
        .into_iter()
        .map(|(k, (tf, _, _))| (k, tf))
        .collect()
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

/// Extract all 3 feature tiers (`LEX`, `MR`, `FACT`) without pre-segmented `MorphToken` lists.
#[must_use]
pub fn extract_document_features(
    cfg: &PipelineConfig,
    lang: &str,
    title: &str,
    sentences: &[String],
    stopwords: &BTreeSet<String>,
) -> DocumentFeatureBundle {
    extract_document_features_with_tokens(cfg, lang, title, &[], sentences, &[], stopwords)
}

/// Extract all 3 feature tiers (`LEX`, `MR`, `FACT`) preferring [`MorphToken`] streams when provided
/// and assemble up to `F_FACT_MAX = 2048` Stage A3 `Fact` records.
#[must_use]
pub fn extract_document_features_with_tokens(
    cfg: &PipelineConfig,
    lang: &str,
    title: &str,
    title_tokens: &[MorphToken],
    sentences: &[String],
    sentence_tokens: &[Vec<MorphToken>],
    stopwords: &BTreeSet<String>,
) -> DocumentFeatureBundle {
    let n = sentences.len();
    let maximal_repeats = extract_document_maximal_repeats_with_tokens(
        lang,
        title,
        title_tokens,
        sentences,
        sentence_tokens,
    );

    // Map `(tier, canonical_key)` -> `(in_title, BTreeMap<sent_idx, tf>)`
    let mut raw_features: BTreeMap<(FeatureTier, String), (bool, BTreeMap<usize, u32>)> =
        BTreeMap::new();

    // 1. Ingest `LEX` features from title and sentences.
    for (term, _) in extract_lex_terms_with_surface(title, title_tokens, stopwords, true) {
        let entry = raw_features
            .entry((FeatureTier::Lex, format!("lex:{term}")))
            .or_insert_with(|| (false, BTreeMap::new()));
        entry.0 = true;
    }
    let mut doc_isf_counts: BTreeMap<String, u32> = BTreeMap::new();
    for (sent_idx, sent_text) in sentences.iter().enumerate() {
        let toks = sentence_tokens.get(sent_idx).map_or(&[][..], Vec::as_slice);
        for (term, (tf, _, _)) in extract_lex_terms_with_surface(sent_text, toks, stopwords, true) {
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
    let title_slots = extract_segment_slots_with_tokens(title, title_tokens, lang, stopwords);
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
        let toks = sentence_tokens.get(sent_idx).map_or(&[][..], Vec::as_slice);
        let slots = extract_segment_slots_with_tokens(sent_text, toks, lang, stopwords);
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

    let stage_a3_facts = assemble_stage_a3_facts(cfg, n, &catalog, &sentence_feature_tf);

    DocumentFeatureBundle {
        catalog,
        title_feature_ids,
        sentence_feature_tf,
        maximal_repeats,
        stage_a3_facts,
        doc_isf_counts,
    }
}

fn assemble_stage_a3_facts(
    cfg: &PipelineConfig,
    num_sentences: usize,
    catalog: &[FeatureEntry],
    sentence_feature_tf: &[Vec<(usize, u32)>],
) -> Vec<Fact> {
    let high_isf_df_cap = (num_sentences / 2).max(2);
    let mut raw_fact_candidates: Vec<(f64, usize, String, usize, Vec<usize>)> = Vec::new();

    for feat in catalog {
        if feat.df == 0 {
            continue;
        }
        let include = match feat.tier {
            FeatureTier::Fact => true,
            FeatureTier::Mr => feat.in_title || feat.df <= high_isf_df_cap,
            FeatureTier::Cili => feat.in_title || (feat.df >= 2 && feat.df <= high_isf_df_cap),
            FeatureTier::Lex => false,
        };
        if !include {
            continue;
        }

        let isf = compute_isf(num_sentences, feat.df);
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
    ranked_facts.into_iter().map(|(_, _, _, f)| f).collect()
}

/// Integrate WSD-resolved `CILI` concepts (`tau_CILI = 1.0`) into `bundle` so cross-surface
/// synonyms unify onto shared feature nodes, rebuild Stage A3 `Fact` records, and return
/// sorted Layer 2 `(feature_id_u, feature_id_v, edge_weight)` ontology edges for `graph.rs`.
#[must_use]
pub fn enrich_feature_bundle_with_concepts(
    cfg: &PipelineConfig,
    num_sentences: usize,
    bundle: &mut DocumentFeatureBundle,
    wsd: &WsdOutput,
) -> Vec<(usize, usize, f64)> {
    if wsd.unique_concepts.is_empty() {
        return Vec::new();
    }

    let mut cid_to_fid: BTreeMap<u64, usize> = BTreeMap::new();

    for &cid in &wsd.unique_concepts {
        let fid = bundle.catalog.len();
        let in_title = wsd.title_concept_tf.contains_key(&cid);
        let mut df = 0usize;
        let mut earliest_sentence = num_sentences;

        for (s_idx, tf_map) in wsd.sentence_concept_tf.iter().enumerate() {
            if let Some(&tf) = tf_map.get(&cid) {
                if tf > 0 {
                    if df == 0 {
                        earliest_sentence = s_idx;
                    }
                    df += 1;
                    // `fid` strictly increases, preserving ascending `feature_id` order per sentence.
                    bundle.sentence_feature_tf[s_idx].push((fid, tf));
                }
            }
        }

        if in_title {
            bundle.title_feature_ids.insert(fid);
        }
        bundle.catalog.push(FeatureEntry {
            feature_id: fid,
            tier: FeatureTier::Cili,
            canonical_key: format!("cili:{cid}"),
            df,
            in_title,
            earliest_sentence,
        });
        cid_to_fid.insert(cid, fid);
    }

    bundle.stage_a3_facts = assemble_stage_a3_facts(
        cfg,
        num_sentences,
        &bundle.catalog,
        &bundle.sentence_feature_tf,
    );

    let mut ontology_edges: Vec<(usize, usize, f64)> =
        Vec::with_capacity(wsd.concept_relations.len());
    for &(cid_u, cid_v, weight) in &wsd.concept_relations {
        if let (Some(&fid_u), Some(&fid_v)) = (cid_to_fid.get(&cid_u), cid_to_fid.get(&cid_v)) {
            if fid_u != fid_v && weight > 0.0 {
                let (lo, hi) = if fid_u < fid_v {
                    (fid_u, fid_v)
                } else {
                    (fid_v, fid_u)
                };
                ontology_edges.push((lo, hi, weight));
            }
        }
    }
    ontology_edges.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ontology_edges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_quantities_dates_acronyms_katakana_and_enforces_german_noun_guard() {
        let stop = BTreeSet::from([
            "the".to_owned(),
            "in".to_owned(),
            "die".to_owned(),
            "und".to_owned(),
        ]);

        let eng = "NVIDIA reported $48B revenue in 2026-Q1 and 3.5% margin expansion in Frankfurt on 2026-04-15, unlike yesterday.";
        let slots = extract_segment_slots(eng, "eng", &stop);

        let dates: Vec<&str> = slots
            .explicit_dates
            .iter()
            .map(|h| h.surface.as_str())
            .collect();
        assert!(dates.contains(&"2026-Q1"));
        assert!(dates.contains(&"2026-04-15"));
        assert!(!dates.iter().any(|d| d.contains("yesterday")));

        let qtys: Vec<&str> = slots
            .quantities
            .iter()
            .map(|h| h.surface.as_str())
            .collect();
        assert!(qtys.contains(&"$48B"));
        assert!(qtys.contains(&"3.5%"));

        let ents: Vec<&str> = slots
            .entity_anchors
            .iter()
            .map(|h| h.surface.as_str())
            .collect();
        assert!(ents.contains(&"NVIDIA"));
        assert!(ents.contains(&"Frankfurt"));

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
        let hin_qtys: Vec<&str> = hin_slots
            .quantities
            .iter()
            .map(|h| h.surface.as_str())
            .collect();
        assert!(hin_qtys.contains(&"₹250 करोड़"));
        assert!(hin_qtys.contains(&"50 लाख"));
    }

    #[test]
    fn morph_token_lex_filters_function_words_and_unifies_lemmas() {
        let sent = "कारखानों ने उत्पादन बढ़ाया।";
        let k1 = sent.find("कारखानों").unwrap();
        let k2 = sent.find("ने").unwrap();
        let k3 = sent.find("उत्पादन").unwrap();
        let k4 = sent.find("बढ़ाया").unwrap();
        let k5 = sent.find("।").unwrap();
        let tokens = vec![
            MorphToken {
                byte_start: k1,
                byte_end: k1 + "कारखानों".len(),
                surface: "कारखानों".to_owned(),
                canonical_key: "कारखाना".to_owned(),
                role: MorphRole::Content,
            },
            MorphToken {
                byte_start: k2,
                byte_end: k2 + "ने".len(),
                surface: "ने".to_owned(),
                canonical_key: "ने".to_owned(),
                role: MorphRole::Function,
            },
            MorphToken {
                byte_start: k3,
                byte_end: k3 + "उत्पादन".len(),
                surface: "उत्पादन".to_owned(),
                canonical_key: "उत्पादन".to_owned(),
                role: MorphRole::Content,
            },
            MorphToken {
                byte_start: k4,
                byte_end: k4 + "बढ़ाया".len(),
                surface: "बढ़ाया".to_owned(),
                canonical_key: "बढ़ाना".to_owned(),
                role: MorphRole::Content,
            },
            MorphToken {
                byte_start: k5,
                byte_end: k5 + "।".len(),
                surface: "।".to_owned(),
                canonical_key: "।".to_owned(),
                role: MorphRole::Punctuation,
            },
        ];

        let lex = extract_lex_terms_with_surface(sent, &tokens, &BTreeSet::new(), false);
        assert!(lex.contains_key("कारखाना"));
        assert_eq!(lex["कारखाना"].2, "कारखानों");
        assert!(!lex.contains_key("ने"));
        assert!(!lex.contains_key("।"));
    }

    #[test]
    fn enrich_feature_bundle_unifies_synonyms_onto_cili_feature_and_emits_ontology_edges() {
        let cfg = PipelineConfig::default();
        let sents = vec![
            "Industrial exports rose sharply.".to_owned(),
            "Semiconductor shipments surged across ports.".to_owned(),
        ];
        let mut bundle =
            extract_document_features(&cfg, "eng", "Export Surge Outlook", &sents, &BTreeSet::new());

        let wsd = WsdOutput {
            title_token_resolved: vec![Some(100_160), Some(100_210)],
            title_concepts: vec![100_160, 100_210],
            title_concept_tf: BTreeMap::from([(100_160, 1), (100_210, 1)]),
            sentence_token_resolved: vec![
                vec![Some(100_160), Some(100_210)],
                vec![Some(100_160), Some(100_210)],
            ],
            sentence_concepts: vec![vec![100_160, 100_210], vec![100_160, 100_210]],
            sentence_concept_tf: vec![
                BTreeMap::from([(100_160, 1), (100_210, 1)]),
                BTreeMap::from([(100_160, 1), (100_210, 1)]),
            ],
            unique_concepts: vec![100_160, 100_210],
            concept_relations: vec![(100_160, 100_210, cfg.gamma.0)],
        };

        let onto_edges = enrich_feature_bundle_with_concepts(&cfg, sents.len(), &mut bundle, &wsd);
        assert_eq!(onto_edges.len(), 1);
        assert!((onto_edges[0].2 - cfg.gamma.0).abs() < 1e-12);

        let cili_rise = bundle
            .catalog
            .iter()
            .find(|f| f.canonical_key == "cili:100210")
            .expect("unified CILI feature for rise/surge must exist");
        assert_eq!(cili_rise.tier, FeatureTier::Cili);
        assert_eq!(cili_rise.df, 2);
        assert!(cili_rise.in_title);
    }
}
