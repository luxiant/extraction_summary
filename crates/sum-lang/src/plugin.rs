//! Mechanical language plugin trait boundary and `Type0FallbackPlugin` sentence/word segmenter.

use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

use crate::router::Iso639Router;

/// Normalize an arbitrary UTF-8 string into Unicode Normalization Form C (NFC).
#[must_use]
pub fn normalize_nfc(text: &str) -> String {
    text.nfc().collect()
}

/// Stable trait boundary isolating language-specific segmentation and surface analysis.
pub trait LanguagePlugin: Send + Sync {
    /// Return the canonical plugin identifier (e.g. `"fallback-zero-res"`, `"eng"`, `"jpn"`).
    fn plugin_id(&self) -> &str;

    /// Apply canonical Unicode normalization to raw text.
    fn normalize_text(&self, text: &str) -> String {
        normalize_nfc(text)
    }

    /// Deterministically segment text into non-empty trimmed sentences.
    fn segment_sentences(&self, text: &str) -> Vec<String>;

    /// Extract normalized lowercase lexical word tokens for Type 0 fallback indexing.
    fn extract_lexical_tokens(&self, text: &str) -> Vec<String>;

    /// Extract NFC-normalized surface word tokens preserving case for slot extraction.
    fn extract_surface_words(&self, text: &str) -> Vec<String>;
}

const fn is_extended_sentence_terminator(ch: char) -> bool {
    // Devanagari Danda (U+0964), Double Danda (U+0965), Arabic Question Mark (U+061F),
    // Arabic Full Stop (U+06D4), Ol Chiki Mucaad (U+1C7E..=U+1C7F), Meetei Mayek Cheikhei (U+ABEB).
    matches!(
        ch,
        '\u{0964}' | '\u{0965}' | '\u{061F}' | '\u{06D4}' | '\u{1C7E}' | '\u{1C7F}' | '\u{ABEB}'
    )
}

const fn is_sentence_closer(ch: char) -> bool {
    matches!(
        ch,
        '"'
            | '\''
            | ')'
            | ']'
            | '}'
            | '\u{2019}'
            | '\u{201D}'
            | '\u{00BB}'
            | '\u{300D}'
            | '\u{300F}'
    )
}

/// Split a UAX #29 sentence candidate further on Devanagari Danda (`।`/`॥`), Arabic `؟`/`۔`,
/// Ol Chiki `᱾`, and Meetei `꯫` boundaries even when unspaced, keeping consecutive terminators
/// and trailing quotes attached.
fn split_extended_boundaries(segment: &str, out: &mut Vec<String>) {
    let mut start = 0usize;
    let mut iter = segment.char_indices().peekable();

    while let Some((idx, ch)) = iter.next() {
        if is_extended_sentence_terminator(ch) {
            let mut end = idx + ch.len_utf8();
            while let Some(&(next_idx, next_ch)) = iter.peek() {
                if is_extended_sentence_terminator(next_ch) || is_sentence_closer(next_ch) {
                    end = next_idx + next_ch.len_utf8();
                    iter.next();
                } else {
                    break;
                }
            }
            let piece = segment[start..end].trim();
            if !piece.is_empty() {
                out.push(piece.to_owned());
            }
            start = end;
        }
    }

    if start < segment.len() {
        let tail = segment[start..].trim();
        if !tail.is_empty() {
            out.push(tail.to_owned());
        }
    }
}

/// Zero-resource sentence and fallback word segmenter implementing Unicode NFC + UAX #29 segmentation
/// with Devanagari Danda (`।`/`॥`), Arabic `؟`/`۔`, Ol Chiki `᱾`, and Meetei `꯫` boundary extensions.
#[derive(Debug, Clone)]
pub struct Type0FallbackPlugin {
    plugin_id: String,
}

impl Default for Type0FallbackPlugin {
    fn default() -> Self {
        Self::new(Iso639Router::FALLBACK_PLUGIN_ID)
    }
}

impl Type0FallbackPlugin {
    /// Construct a `Type0FallbackPlugin` tagged with the resolved `plugin_id`.
    #[must_use]
    pub fn new(plugin_id: impl Into<String>) -> Self {
        Self {
            plugin_id: plugin_id.into(),
        }
    }
}

impl LanguagePlugin for Type0FallbackPlugin {
    fn plugin_id(&self) -> &str {
        &self.plugin_id
    }

    fn segment_sentences(&self, text: &str) -> Vec<String> {
        let nfc = normalize_nfc(text);
        let mut sentences = Vec::new();
        for line in nfc.lines() {
            let trimmed_line = line.trim();
            if trimmed_line.is_empty() {
                continue;
            }
            for uax_sent in trimmed_line.unicode_sentences() {
                split_extended_boundaries(uax_sent, &mut sentences);
            }
        }
        sentences
    }

    fn extract_lexical_tokens(&self, text: &str) -> Vec<String> {
        let nfc = normalize_nfc(text);
        nfc.unicode_words()
            .map(|w| normalize_nfc(&w.to_lowercase()))
            .filter(|w| !w.is_empty())
            .collect()
    }

    fn extract_surface_words(&self, text: &str) -> Vec<String> {
        let nfc = normalize_nfc(text);
        nfc.unicode_words().map(str::to_owned).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nfc_normalization_combines_decomposed_sequences() {
        let plugin = Type0FallbackPlugin::default();
        assert_eq!(plugin.normalize_text("cafe\u{0301}"), "caf\u{00e9}");
    }

    #[test]
    fn segmenter_splits_devanagari_danda_and_arabic_question_mark() {
        let plugin = Type0FallbackPlugin::default();

        let hindi = "भारत ने नई नीति की घोषणा की।इसके तहत निवेश बढ़ेगा॥ अगला चरण कल शुरू होगा।";
        let hi_sents = plugin.segment_sentences(hindi);
        assert_eq!(
            hi_sents,
            vec![
                "भारत ने नई नीति की घोषणा की।",
                "इसके तहत निवेश बढ़ेगा॥",
                "अगला चरण कल शुरू होगा।",
            ]
        );

        let hi_words = plugin.extract_lexical_tokens(&hi_sents[0]);
        assert!(hi_words.contains(&"घोषणा".to_owned()));
        assert!(hi_words.contains(&"नीति".to_owned()));

        let arabic = "هل ينجح المشروع الجديد؟أعلنت الوزارة الخطة اليوم. وستبدأ المرحلة غداً؟";
        let ar_sents = plugin.segment_sentences(arabic);
        assert_eq!(
            ar_sents,
            vec![
                "هل ينجح المشروع الجديد؟",
                "أعلنت الوزارة الخطة اليوم.",
                "وستبدأ المرحلة غداً؟",
            ]
        );

        let jpn = "政府は新しい経済対策を発表した。来月から実施される予定だ。";
        assert_eq!(plugin.segment_sentences(jpn).len(), 2);
    }
}
