//! Deterministic 60-language ISO 639-3 / ISO 639-1 router mapping language codes
//! to `morpheme_segmentation` catalog targets and morphological plugin families.

use serde::{Deserialize, Serialize};

/// Morphological analyzer family resolved by [`Iso639Router`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LangFamily {
    /// Zero-resource Unicode NFC + UAX #29 fallback (`yue`, `swa`, unknown).
    Type0Fallback,
    /// Inflected European, Slavic, Romance, Germanic, Greek, and Latin family.
    Type1Inflected,
    /// Unspaced / lattice East Asian family (`cmn`/`zho`, `jpn`, `kor`).
    Type2CjkLattice,
    /// Semitic and Perso-Arabic clitic family (`ara`/`arb`, `heb`, `fas`, `urd`).
    Type3ArabicClitic,
    /// Indic Brahmi, Devanagari, Dravidian, Ol Chiki, and Meetei Mayek family.
    Type4DevanagariAbugida,
    /// Space-delimited agglutinative and Austronesian family (`tur`, `fin`, `hun`, `ind`, `msa`, `tgl`).
    Type5Agglutinative,
    /// Non-CJK unspaced and syllable-combining Southeast Asian family (`tha`, `vie`).
    Type6UnspacedOther,
}

impl LangFamily {
    /// Return the stable canonical string identifier of this language family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Type0Fallback => "Type0Fallback",
            Self::Type1Inflected => "Type1Inflected",
            Self::Type2CjkLattice => "Type2CjkLattice",
            Self::Type3ArabicClitic => "Type3ArabicClitic",
            Self::Type4DevanagariAbugida => "Type4DevanagariAbugida",
            Self::Type5Agglutinative => "Type5Agglutinative",
            Self::Type6UnspacedOther => "Type6UnspacedOther",
        }
    }
}

/// Resolved routing destination pairing a [`LangFamily`] with its canonical ISO 639-3 `plugin_id`
/// and `morpheme_segmentation` backend descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteTarget {
    pub family: LangFamily,
    /// Canonical ISO 639-3 plugin identifier (used for `routed_plugin_id` and `closed_class` TOML lookup),
    /// or `"fallback-zero-res"` for unsupported languages.
    pub plugin_id: &'static str,
    /// Canonical `morpheme_segmentation::LANGUAGE_CATALOG` code (`Some("en")`, `Some("zh")`, ...),
    /// or `None` for `Type0Fallback`.
    pub catalog_code: Option<&'static str>,
    /// Backend identifier recorded under `audit.resource_manifest["resolved_plugin"]`
    /// (`"morpheme-seg:<catalog_code>"` or `"fallback-zero-res"`).
    pub resolved_plugin: &'static str,
}

impl RouteTarget {
    /// Return `true` when this route uses the zero-resource fallback path.
    #[must_use]
    pub const fn is_fallback(self) -> bool {
        self.catalog_code.is_none()
    }
}

const fn supported(
    family: LangFamily,
    plugin_id: &'static str,
    catalog_code: &'static str,
    resolved_plugin: &'static str,
) -> RouteTarget {
    RouteTarget {
        family,
        plugin_id,
        catalog_code: Some(catalog_code),
        resolved_plugin,
    }
}

/// Deterministic 60-language ISO 639-3 / ISO 639-1 language router.
pub struct Iso639Router;

impl Iso639Router {
    /// Canonical plugin identifier used for excluded (`yue`), unknown, or empty language codes.
    pub const FALLBACK_PLUGIN_ID: &'static str = "fallback-zero-res";

    /// Trim leading/trailing whitespace, normalize to ASCII lowercase, and resolve a [`RouteTarget`].
    ///
    /// Cantonese (`yue`) and unregistered codes route explicitly to [`LangFamily::Type0Fallback`].
    #[must_use]
    pub fn route(lang: &str) -> RouteTarget {
        let normalized = lang.trim().to_ascii_lowercase();
        match normalized.as_str() {
            // Explicitly excluded Chinese varieties -> Type0Fallback (D-22).
            "yue" | "nan" | "hak" | "wuu" | "gan" | "hsn" | "cdo" => Self::fallback_target(),

            // Core 9 target languages (with macrolanguage aliases fixed).
            "eng" | "en" => supported(LangFamily::Type1Inflected, "eng", "en", "morpheme-seg:en"),
            "cmn" | "zho" | "chi" | "zh" => {
                supported(LangFamily::Type2CjkLattice, "cmn", "zh", "morpheme-seg:zh")
            }
            "jpn" | "ja" => supported(LangFamily::Type2CjkLattice, "jpn", "ja", "morpheme-seg:ja"),
            "spa" | "es" => supported(LangFamily::Type1Inflected, "spa", "es", "morpheme-seg:es"),
            "ara" | "arb" | "ar" => {
                supported(LangFamily::Type3ArabicClitic, "ara", "ar", "morpheme-seg:ar")
            }
            "rus" | "ru" => supported(LangFamily::Type1Inflected, "rus", "ru", "morpheme-seg:ru"),
            "fra" | "fre" | "fr" => {
                supported(LangFamily::Type1Inflected, "fra", "fr", "morpheme-seg:fr")
            }
            "deu" | "ger" | "de" => {
                supported(LangFamily::Type1Inflected, "deu", "de", "morpheme-seg:de")
            }
            "hin" | "hi" => supported(
                LangFamily::Type4DevanagariAbugida,
                "hin",
                "hi",
                "morpheme-seg:hi",
            ),

            // Remaining Type1Inflected European / Slavic / Classical languages (19).
            "bul" | "bg" => supported(LangFamily::Type1Inflected, "bul", "bg", "morpheme-seg:bg"),
            "cat" | "ca" => supported(LangFamily::Type1Inflected, "cat", "ca", "morpheme-seg:ca"),
            "ces" | "cze" | "cs" => {
                supported(LangFamily::Type1Inflected, "ces", "cs", "morpheme-seg:cs")
            }
            "dan" | "da" => supported(LangFamily::Type1Inflected, "dan", "da", "morpheme-seg:da"),
            "ell" | "gre" | "el" => {
                supported(LangFamily::Type1Inflected, "ell", "el", "morpheme-seg:el")
            }
            "hrv" | "hr" => supported(LangFamily::Type1Inflected, "hrv", "hr", "morpheme-seg:hr"),
            "ita" | "it" => supported(LangFamily::Type1Inflected, "ita", "it", "morpheme-seg:it"),
            "lat" | "la" => supported(LangFamily::Type1Inflected, "lat", "la", "morpheme-seg:la"),
            "lit" | "lt" => supported(LangFamily::Type1Inflected, "lit", "lt", "morpheme-seg:lt"),
            "mkd" | "mac" | "mk" => {
                supported(LangFamily::Type1Inflected, "mkd", "mk", "morpheme-seg:mk")
            }
            "nob" | "nor" | "nb" => {
                supported(LangFamily::Type1Inflected, "nob", "nb", "morpheme-seg:nb")
            }
            "nld" | "dut" | "nl" => {
                supported(LangFamily::Type1Inflected, "nld", "nl", "morpheme-seg:nl")
            }
            "pol" | "pl" => supported(LangFamily::Type1Inflected, "pol", "pl", "morpheme-seg:pl"),
            "por" | "pt" => supported(LangFamily::Type1Inflected, "por", "pt", "morpheme-seg:pt"),
            "ron" | "rum" | "ro" => {
                supported(LangFamily::Type1Inflected, "ron", "ro", "morpheme-seg:ro")
            }
            "slk" | "slo" | "sk" => {
                supported(LangFamily::Type1Inflected, "slk", "sk", "morpheme-seg:sk")
            }
            "slv" | "sl" => supported(LangFamily::Type1Inflected, "slv", "sl", "morpheme-seg:sl"),
            "swe" | "sv" => supported(LangFamily::Type1Inflected, "swe", "sv", "morpheme-seg:sv"),
            "ukr" | "uk" => supported(LangFamily::Type1Inflected, "ukr", "uk", "morpheme-seg:uk"),

            // Remaining Type2CjkLattice (1: Korean).
            "kor" | "ko" => supported(LangFamily::Type2CjkLattice, "kor", "ko", "morpheme-seg:ko"),

            // Remaining Type3ArabicClitic Semitic & Perso-Arabic languages (3).
            "fas" | "per" | "pes" | "fa" => {
                supported(LangFamily::Type3ArabicClitic, "fas", "fa", "morpheme-seg:fa")
            }
            "heb" | "he" => {
                supported(LangFamily::Type3ArabicClitic, "heb", "he", "morpheme-seg:he")
            }
            "urd" | "ur" => {
                supported(LangFamily::Type3ArabicClitic, "urd", "ur", "morpheme-seg:ur")
            }

            // Remaining Type4DevanagariAbugida Indic scheduled languages (20).
            "asm" | "as" => supported(
                LangFamily::Type4DevanagariAbugida,
                "asm",
                "as",
                "morpheme-seg:as",
            ),
            "ben" | "bn" => supported(
                LangFamily::Type4DevanagariAbugida,
                "ben",
                "bn",
                "morpheme-seg:bn",
            ),
            "brx" => supported(
                LangFamily::Type4DevanagariAbugida,
                "brx",
                "brx",
                "morpheme-seg:brx",
            ),
            "doi" | "dgo" => supported(
                LangFamily::Type4DevanagariAbugida,
                "doi",
                "doi",
                "morpheme-seg:doi",
            ),
            "gom" | "kok" | "knn" => supported(
                LangFamily::Type4DevanagariAbugida,
                "gom",
                "gom",
                "morpheme-seg:gom",
            ),
            "guj" | "gu" => supported(
                LangFamily::Type4DevanagariAbugida,
                "guj",
                "gu",
                "morpheme-seg:gu",
            ),
            "kan" | "kn" => supported(
                LangFamily::Type4DevanagariAbugida,
                "kan",
                "kn",
                "morpheme-seg:kn",
            ),
            "kas" | "ks" => supported(
                LangFamily::Type4DevanagariAbugida,
                "kas",
                "ks",
                "morpheme-seg:ks",
            ),
            "mai" => supported(
                LangFamily::Type4DevanagariAbugida,
                "mai",
                "mai",
                "morpheme-seg:mai",
            ),
            "mal" | "ml" => supported(
                LangFamily::Type4DevanagariAbugida,
                "mal",
                "ml",
                "morpheme-seg:ml",
            ),
            "mar" | "mr" => supported(
                LangFamily::Type4DevanagariAbugida,
                "mar",
                "mr",
                "morpheme-seg:mr",
            ),
            "mni" => supported(
                LangFamily::Type4DevanagariAbugida,
                "mni",
                "mni",
                "morpheme-seg:mni",
            ),
            "nep" | "npi" | "ne" => supported(
                LangFamily::Type4DevanagariAbugida,
                "nep",
                "ne",
                "morpheme-seg:ne",
            ),
            "ori" | "ory" | "or" => supported(
                LangFamily::Type4DevanagariAbugida,
                "ori",
                "or",
                "morpheme-seg:or",
            ),
            "pan" | "pa" => supported(
                LangFamily::Type4DevanagariAbugida,
                "pan",
                "pa",
                "morpheme-seg:pa",
            ),
            "san" | "sa" => supported(
                LangFamily::Type4DevanagariAbugida,
                "san",
                "sa",
                "morpheme-seg:sa",
            ),
            "sat" => supported(
                LangFamily::Type4DevanagariAbugida,
                "sat",
                "sat",
                "morpheme-seg:sat",
            ),
            "snd" | "sd" => supported(
                LangFamily::Type4DevanagariAbugida,
                "snd",
                "sd",
                "morpheme-seg:sd",
            ),
            "tam" | "ta" => supported(
                LangFamily::Type4DevanagariAbugida,
                "tam",
                "ta",
                "morpheme-seg:ta",
            ),
            "tel" | "te" => supported(
                LangFamily::Type4DevanagariAbugida,
                "tel",
                "te",
                "morpheme-seg:te",
            ),

            // Type5Agglutinative space-delimited agglutinative & Austronesian languages (6).
            "fin" | "fi" => {
                supported(LangFamily::Type5Agglutinative, "fin", "fi", "morpheme-seg:fi")
            }
            "hun" | "hu" => {
                supported(LangFamily::Type5Agglutinative, "hun", "hu", "morpheme-seg:hu")
            }
            "ind" | "id" => {
                supported(LangFamily::Type5Agglutinative, "ind", "id", "morpheme-seg:id")
            }
            "msa" | "zsm" | "may" | "ms" => {
                supported(LangFamily::Type5Agglutinative, "msa", "ms", "morpheme-seg:ms")
            }
            "tgl" | "fil" | "tl" => {
                supported(LangFamily::Type5Agglutinative, "tgl", "tl", "morpheme-seg:tl")
            }
            "tur" | "tr" => {
                supported(LangFamily::Type5Agglutinative, "tur", "tr", "morpheme-seg:tr")
            }

            // Type6UnspacedOther Southeast Asian languages (2).
            "tha" | "th" => {
                supported(LangFamily::Type6UnspacedOther, "tha", "th", "morpheme-seg:th")
            }
            "vie" | "vi" => {
                supported(LangFamily::Type6UnspacedOther, "vie", "vi", "morpheme-seg:vi")
            }

            _ => Self::fallback_target(),
        }
    }

    const fn fallback_target() -> RouteTarget {
        RouteTarget {
            family: LangFamily::Type0Fallback,
            plugin_id: Self::FALLBACK_PLUGIN_ID,
            catalog_code: None,
            resolved_plugin: Self::FALLBACK_PLUGIN_ID,
        }
    }
}

#[cfg(test)]
mod tests {
    use morpheme_segmentation::LANGUAGE_CATALOG;

    use super::*;

    #[test]
    fn router_covers_all_60_morpheme_segmentation_catalog_languages() {
        assert_eq!(LANGUAGE_CATALOG.len(), 60);
        let mut seen_resolved = std::collections::BTreeSet::new();

        for entry in LANGUAGE_CATALOG {
            let expected_resolved = format!("morpheme-seg:{}", entry.lang_code);

            // Both the catalog code and the canonical ISO 639-3 `plugin_id` must resolve identically.
            let by_catalog = Iso639Router::route(entry.lang_code);
            assert!(!by_catalog.is_fallback(), "unmapped catalog entry: {}", entry.lang_code);
            assert_eq!(by_catalog.catalog_code, Some(entry.lang_code));
            assert_eq!(by_catalog.resolved_plugin, expected_resolved);
            assert_eq!(by_catalog.plugin_id.len(), 3);

            let by_iso3 = Iso639Router::route(by_catalog.plugin_id);
            assert_eq!(by_iso3, by_catalog);

            seen_resolved.insert(by_catalog.resolved_plugin);
        }

        assert_eq!(seen_resolved.len(), 60);
    }

    #[test]
    fn router_maps_core_9_macrolanguage_aliases_and_excludes_yue() {
        assert_eq!(Iso639Router::route("zho"), Iso639Router::route("cmn"));
        assert_eq!(Iso639Router::route("cmn").plugin_id, "cmn");
        assert_eq!(Iso639Router::route("cmn").resolved_plugin, "morpheme-seg:zh");
        assert_eq!(Iso639Router::route("cmn").family, LangFamily::Type2CjkLattice);

        assert_eq!(Iso639Router::route("arb"), Iso639Router::route("ara"));
        assert_eq!(Iso639Router::route("ara").plugin_id, "ara");
        assert_eq!(Iso639Router::route("ara").resolved_plugin, "morpheme-seg:ar");
        assert_eq!(Iso639Router::route("ara").family, LangFamily::Type3ArabicClitic);

        assert_eq!(Iso639Router::route("tur").family, LangFamily::Type5Agglutinative);
        assert_eq!(Iso639Router::route("tur").resolved_plugin, "morpheme-seg:tr");
        assert_eq!(Iso639Router::route("vie").family, LangFamily::Type6UnspacedOther);
        assert_eq!(Iso639Router::route("vie").resolved_plugin, "morpheme-seg:vi");
        assert_eq!(Iso639Router::route("tha").family, LangFamily::Type6UnspacedOther);
        assert_eq!(Iso639Router::route("tha").resolved_plugin, "morpheme-seg:th");
        assert_eq!(Iso639Router::route("kor").family, LangFamily::Type2CjkLattice);
        assert_eq!(Iso639Router::route("kor").resolved_plugin, "morpheme-seg:ko");

        for fallback_code in ["", "   ", "yue", "YUE", "swa", "unknown"] {
            let r = Iso639Router::route(fallback_code);
            assert!(r.is_fallback());
            assert_eq!(r.family, LangFamily::Type0Fallback);
            assert_eq!(r.plugin_id, "fallback-zero-res");
            assert_eq!(r.resolved_plugin, "fallback-zero-res");
        }
    }
}
