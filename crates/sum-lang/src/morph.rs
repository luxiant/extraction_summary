//! Thread-safe `morpheme_segmentation` (`v1.1.0`) adapter emitting validated [`MorphToken`] streams
//! and deterministic `morph_dict_sha256` manifest digests across all 60 cataloged languages.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, RwLock};

use morpheme_segmentation::{
    blank, blank_with_options, lookup_catalog_entry, BlankOptions, HindiMorphOptions,
};
use sha2::{Digest, Sha256};
use sum_core::bytes_to_lower_hex;
use sum_core::features::fold_arabic_key;
use sum_core::types::{MorphRole, MorphToken};

use crate::plugin::normalize_nfc;
use crate::router::RouteTarget;

/// Pinned `morpheme_segmentation` release version hashed into `morph_dict_sha256`.
pub const MORPHEME_SEGMENTATION_VERSION: &str = "1.1.0";

const FALLBACK_MORPH_MANIFEST_DESCRIPTOR: &[u8] = b"sum-lang:fallback-zero-res:uax29-nfc:v1";

/// Errors raised when initializing or invoking a `morpheme_segmentation` pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MorphError {
    /// Failed to construct language pipeline for `catalog_code`.
    Init { catalog_code: String, message: String },
    /// Underlying segmenter failed on input text.
    Segment { catalog_code: String, message: String },
    /// Emitted span violated UTF-8 byte-boundary or lossless-slice invariants.
    SpanInvariant {
        catalog_code: String,
        byte_start: usize,
        byte_end: usize,
        sent_len: usize,
    },
    /// Internal lock poisoned.
    RegistryPoisoned,
}

impl fmt::Display for MorphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Init {
                catalog_code,
                message,
            } => write!(
                f,
                "failed to initialize morpheme_segmentation for '{catalog_code}': {message}"
            ),
            Self::Segment {
                catalog_code,
                message,
            } => write!(
                f,
                "morpheme_segmentation failed on '{catalog_code}' text: {message}"
            ),
            Self::SpanInvariant {
                catalog_code,
                byte_start,
                byte_end,
                sent_len,
            } => write!(
                f,
                "invalid MorphToken span ({byte_start}..{byte_end}) in '{catalog_code}' sentence of byte length {sent_len}"
            ),
            Self::RegistryPoisoned => write!(f, "MorphAnalyzerRegistry lock poisoned"),
        }
    }
}

impl std::error::Error for MorphError {}

/// Compute the deterministic 64-character SHA-256 hex digest recorded under
/// `audit.resource_manifest["morph_dict_sha256"]` for `route`.
#[must_use]
pub fn compute_morph_dict_sha256_hex(route: RouteTarget) -> String {
    let Some(code) = route.catalog_code else {
        let digest: [u8; 32] = Sha256::digest(FALLBACK_MORPH_MANIFEST_DESCRIPTOR).into();
        return bytes_to_lower_hex(&digest);
    };

    let (archetype_tag, granularity_tag) = match lookup_catalog_entry(code) {
        Some(entry) => (
            entry.archetype.feature_name(),
            entry.archetype.default_granularity().as_str(),
        ),
        None => ("unknown", "default"),
    };
    let profile_tag = if code == "hi" {
        "bundled-dicts+hindi-morph"
    } else {
        "bundled-dicts"
    };
    let descriptor = format!(
        "morpheme_segmentation:{MORPHEME_SEGMENTATION_VERSION}:{code}:{archetype_tag}:{granularity_tag}:{profile_tag}"
    );
    let digest: [u8; 32] = Sha256::digest(descriptor.as_bytes()).into();
    bytes_to_lower_hex(&digest)
}

fn is_closed_class_upos(pos: &str) -> bool {
    matches!(
        pos,
        "ADP" | "AUX" | "CCONJ" | "CONJ" | "DET" | "PART" | "PRON" | "SCONJ"
    )
}

fn looks_numeric_surface(surface: &str) -> bool {
    let mut has_digit = false;
    for ch in surface.chars() {
        if ch.is_numeric() {
            has_digit = true;
        } else if !matches!(ch, ',' | '.' | '/' | '-' | '+' | ':') {
            return false;
        }
    }
    has_digit
}

fn build_canonical_key(raw_base: &str, surface: &str) -> String {
    let candidate = if raw_base.trim().is_empty() {
        surface
    } else {
        raw_base.trim()
    };
    let folded = fold_arabic_key(candidate);
    if folded.trim().is_empty() {
        fold_arabic_key(surface)
    } else {
        folded
    }
}

type PipelineRunnerFn =
    Box<dyn Fn(&str) -> Result<Vec<RawExtractedToken>, MorphError> + Send + Sync>;

struct CachedPipeline {
    catalog_code: &'static str,
    inner: PipelineRunnerFn,
}

struct RawExtractedToken {
    byte_start: usize,
    byte_end: usize,
    raw_base: String,
    pos_tag: &'static str,
    is_punct: bool,
    is_stop: bool,
    like_num: bool,
}

fn build_cached_pipeline(catalog_code: &'static str) -> Result<Arc<CachedPipeline>, MorphError> {
    let nlp = if catalog_code == "hi" {
        blank_with_options(
            "hi",
            BlankOptions::new().with_hindi_morph_options(HindiMorphOptions::new()),
        )
    } else {
        blank(catalog_code)
    }
    .map_err(|err| MorphError::Init {
        catalog_code: catalog_code.to_owned(),
        message: err.to_string(),
    })?;

    let runner = move |nfc_sent: &str| -> Result<Vec<RawExtractedToken>, MorphError> {
        let doc = nlp.call(nfc_sent).map_err(|err| MorphError::Segment {
            catalog_code: catalog_code.to_owned(),
            message: err.to_string(),
        })?;

        let mut out = Vec::with_capacity(doc.len());
        let mut byte_cursor = 0usize;
        for tok in doc.iter() {
            let surface = tok.text();
            let start = byte_cursor;
            let end = start + surface.len();
            byte_cursor += tok.text_with_ws().len();

            if tok.is_space() || surface.trim().is_empty() {
                continue;
            }

            let raw_base = if tok.lemma() != 0 {
                tok.lemma_()
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map_or_else(String::new, |s| s.as_ref().to_owned())
            } else if tok.norm() != 0 {
                tok.norm_()
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map_or_else(String::new, |s| s.as_ref().to_owned())
            } else {
                String::new()
            };

            out.push(RawExtractedToken {
                byte_start: start,
                byte_end: end,
                raw_base,
                pos_tag: tok.pos_(),
                is_punct: tok.is_punct(),
                is_stop: tok.is_stop(),
                like_num: tok.like_num(),
            });
        }
        Ok(out)
    };

    Ok(Arc::new(CachedPipeline {
        catalog_code,
        inner: Box::new(runner),
    }))
}

/// Lock-free (after first per-language initialization) registry caching `morpheme_segmentation`
/// pipelines across single and `rayon` batch calls.
#[derive(Default)]
pub struct MorphAnalyzerRegistry {
    cache: RwLock<BTreeMap<&'static str, Arc<CachedPipeline>>>,
}

impl fmt::Debug for MorphAnalyzerRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MorphAnalyzerRegistry")
            .finish_non_exhaustive()
    }
}

impl MorphAnalyzerRegistry {
    /// Create an empty [`MorphAnalyzerRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn get_or_init(&self, catalog_code: &'static str) -> Result<Arc<CachedPipeline>, MorphError> {
        {
            let guard = self.cache.read().map_err(|_| MorphError::RegistryPoisoned)?;
            if let Some(existing) = guard.get(catalog_code) {
                return Ok(Arc::clone(existing));
            }
        }
        let built = build_cached_pipeline(catalog_code)?;
        let mut guard = self
            .cache
            .write()
            .map_err(|_| MorphError::RegistryPoisoned)?;
        let entry = guard
            .entry(catalog_code)
            .or_insert_with(|| Arc::clone(&built));
        Ok(Arc::clone(entry))
    }

    /// Analyze a single sentence into validated [`MorphToken`] records for `route`.
    ///
    /// - Returns `Ok(Vec::new())` when `route.is_fallback()` (`Type0Fallback`) or `raw_sent` is empty.
    /// - Normalizes `raw_sent` to Unicode NFC before segmentation and strictly validates
    ///   `byte_start < byte_end <= sent_nfc.len()` and UTF-8 character boundaries on every token.
    pub fn analyze_sentence(
        &self,
        route: RouteTarget,
        raw_sent: &str,
        extra_function_words: &BTreeSet<String>,
    ) -> Result<Vec<MorphToken>, MorphError> {
        let Some(catalog_code) = route.catalog_code else {
            return Ok(Vec::new());
        };
        let sent_nfc = normalize_nfc(raw_sent);
        if sent_nfc.trim().is_empty() {
            return Ok(Vec::new());
        }

        let pipeline = self.get_or_init(catalog_code)?;
        let raw_tokens = (pipeline.inner)(&sent_nfc)?;
        let sent_len = sent_nfc.len();

        let mut tokens = Vec::with_capacity(raw_tokens.len());
        for item in raw_tokens {
            if item.byte_start >= item.byte_end
                || item.byte_end > sent_len
                || !sent_nfc.is_char_boundary(item.byte_start)
                || !sent_nfc.is_char_boundary(item.byte_end)
            {
                return Err(MorphError::SpanInvariant {
                    catalog_code: pipeline.catalog_code.to_owned(),
                    byte_start: item.byte_start,
                    byte_end: item.byte_end,
                    sent_len,
                });
            }

            let surface = sent_nfc[item.byte_start..item.byte_end].to_owned();
            let canonical_key = build_canonical_key(&item.raw_base, &surface);
            let surface_folded = fold_arabic_key(&surface);

            let has_alnum = surface.chars().any(char::is_alphanumeric);
            let role = if item.is_punct || item.pos_tag == "PUNCT" || !has_alnum {
                MorphRole::Punctuation
            } else if item.pos_tag == "NUM" || item.like_num || looks_numeric_surface(&surface) {
                MorphRole::Number
            } else if is_closed_class_upos(item.pos_tag)
                || item.is_stop
                || extra_function_words.contains(&canonical_key)
                || extra_function_words.contains(&surface_folded)
            {
                MorphRole::Function
            } else {
                MorphRole::Content
            };

            tokens.push(MorphToken {
                byte_start: item.byte_start,
                byte_end: item.byte_end,
                surface,
                canonical_key,
                role,
            });
        }

        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::Iso639Router;

    #[test]
    fn adapter_enforces_utf8_boundaries_and_roles_across_core_and_extended_languages() {
        let registry = MorphAnalyzerRegistry::new();
        let empty_stop = BTreeSet::new();

        let samples = [
            ("eng", "The European Central Bank raised rates by 3.5% in 2026."),
            ("cmn", "国家工业主管部门于2026年发布了跨区域电网互联实施方案。"),
            ("jpn", "経済産業省は2026年度の送電網の広域連系計画を正式に発表した。"),
            ("spa", "El Banco Central aprobó inversiones eléctricas en Madrid."),
            ("ara", "أَعْلَنَتِ الْوِزَارَةُ خُطَّةً شَامِلَةً لِتَحْدِيثِ الشَّبَكَاتِ."),
            ("rus", "Министерство энергетики утвердило программу модернизации сетей."),
            ("fra", "L'Agence nationale a confirmé l'investissement industriel."),
            ("deu", "Die Europäische Zentralbank veröffentlichte den Monatsbericht."),
            ("hin", "लड़के ने कारखानों में नई मशीनरी की स्थापना की।"),
            ("tur", "İstanbul'dan gelen öğrenciler kitapları inceledi."),
            ("vie", "Đại học Quốc gia công bố kế hoạch phát triển công nghiệp."),
            ("tha", "กระทรวงพลังงานประกาศแผนพัฒนาระบบสายส่งไฟฟ้า"),
        ];

        for (lang, raw_sent) in samples {
            let route = Iso639Router::route(lang);
            assert!(!route.is_fallback());
            let sha = compute_morph_dict_sha256_hex(route);
            assert_eq!(sha.len(), 64);

            let sent_nfc = normalize_nfc(raw_sent);
            let tokens = registry
                .analyze_sentence(route, &sent_nfc, &empty_stop)
                .unwrap_or_else(|e| panic!("failed on {lang}: {e}"));
            assert!(!tokens.is_empty(), "{lang} must emit MorphTokens");

            for tok in &tokens {
                assert!(
                    tok.is_valid_in(&sent_nfc),
                    "{lang} violated UTF-8 boundary invariant: {tok:?}"
                );
                assert!(!tok.canonical_key.is_empty());
            }
            assert!(
                tokens.iter().any(|t| t.role == MorphRole::Content),
                "{lang} must emit at least one Content token"
            );
        }

        // Verify Hindi lemmatization (`कारखानों` -> `कारखाना`, `लड़के` -> `लड़का`) and postposition role (`ने` -> Function).
        let hi_route = Iso639Router::route("hin");
        let hi_sent = "लड़के ने कारखानों में काम किया।";
        let hi_toks = registry
            .analyze_sentence(hi_route, hi_sent, &empty_stop)
            .unwrap();
        assert!(hi_toks
            .iter()
            .any(|t| t.surface == "लड़के" && t.canonical_key == "लड़का" && t.role == MorphRole::Content));
        assert!(hi_toks
            .iter()
            .any(|t| t.surface == "ने" && t.role == MorphRole::Function));

        // Verify Arabic vocalized surface preservation alongside Tashkeel-free canonical_key.
        let ar_route = Iso639Router::route("ara");
        let ar_sent = "أَعْلَنَتِ الْوِزَارَةُ الْخُطَّةَ.";
        let ar_toks = registry
            .analyze_sentence(ar_route, ar_sent, &empty_stop)
            .unwrap();
        for tok in &ar_toks {
            assert_eq!(&ar_sent[tok.byte_start..tok.byte_end], tok.surface);
            assert!(
                !tok.canonical_key
                    .chars()
                    .any(sum_core::features::is_arabic_diacritic_or_tatweel),
                "Arabic canonical_key must strip Tashkeel: {:?}",
                tok.canonical_key
            );
        }

        // Verify Cantonese (`yue`) and Swahili (`swa`) route to Type 0 fallback (empty MorphToken list).
        for fb in ["yue", "swa"] {
            let route = Iso639Router::route(fb);
            assert!(route.is_fallback());
            let toks = registry
                .analyze_sentence(route, "Sample text.", &empty_stop)
                .unwrap();
            assert!(toks.is_empty());
        }
    }
}
