//! Deterministic ISO 639-3 language router mapping language codes to morphological plugin families.

use serde::{Deserialize, Serialize};

/// Morphological analyzer family resolved by [`Iso639Router`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LangFamily {
    /// Zero-resource Unicode NFC + UAX #29 fallback.
    Type0Fallback,
    /// Inflected European / Slavic morphological family (`eng`, `spa`, `fra`, `deu`, `rus`).
    Type1Inflected,
    /// Unspaced CJK lattice family (`jpn`, `cmn`, `yue`).
    Type2CjkLattice,
    /// Arabic clitic-stripping morphological family (`ara`).
    Type3ArabicClitic,
    /// Devanagari abugida morphological family (`hin`).
    Type4DevanagariAbugida,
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
        }
    }
}

/// Resolved routing destination pairing a [`LangFamily`] with its canonical plugin identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteTarget {
    pub family: LangFamily,
    pub plugin_id: &'static str,
}

/// Deterministic ISO 639-3 language router.
pub struct Iso639Router;

impl Iso639Router {
    /// Canonical plugin identifier used for unknown or empty language codes.
    pub const FALLBACK_PLUGIN_ID: &'static str = "fallback-zero-res";

    /// Trim leading/trailing whitespace, normalize to ASCII lowercase, and resolve a [`RouteTarget`].
    #[must_use]
    pub fn route(lang: &str) -> RouteTarget {
        let normalized = lang.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "eng" => RouteTarget {
                family: LangFamily::Type1Inflected,
                plugin_id: "eng",
            },
            "spa" => RouteTarget {
                family: LangFamily::Type1Inflected,
                plugin_id: "spa",
            },
            "fra" => RouteTarget {
                family: LangFamily::Type1Inflected,
                plugin_id: "fra",
            },
            "deu" => RouteTarget {
                family: LangFamily::Type1Inflected,
                plugin_id: "deu",
            },
            "rus" => RouteTarget {
                family: LangFamily::Type1Inflected,
                plugin_id: "rus",
            },
            "jpn" => RouteTarget {
                family: LangFamily::Type2CjkLattice,
                plugin_id: "jpn",
            },
            "zho" | "cmn" => RouteTarget {
                family: LangFamily::Type2CjkLattice,
                plugin_id: "cmn",
            },
            "yue" => RouteTarget {
                family: LangFamily::Type2CjkLattice,
                plugin_id: "yue",
            },
            "ara" | "arb" => RouteTarget {
                family: LangFamily::Type3ArabicClitic,
                plugin_id: "ara",
            },
            "hin" => RouteTarget {
                family: LangFamily::Type4DevanagariAbugida,
                plugin_id: "hin",
            },
            _ => RouteTarget {
                family: LangFamily::Type0Fallback,
                plugin_id: Self::FALLBACK_PLUGIN_ID,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_maps_all_registered_codes_and_normalizes_whitespace_and_case() {
        for (raw, expected_id) in [
            (" ENG ", "eng"),
            ("spa", "spa"),
            ("Fra", "fra"),
            ("deu\n", "deu"),
            ("\trus", "rus"),
        ] {
            let r = Iso639Router::route(raw);
            assert_eq!(r.family, LangFamily::Type1Inflected);
            assert_eq!(r.plugin_id, expected_id);
        }

        assert_eq!(
            Iso639Router::route("jpn"),
            RouteTarget {
                family: LangFamily::Type2CjkLattice,
                plugin_id: "jpn",
            }
        );
        assert_eq!(
            Iso639Router::route("ZHO"),
            RouteTarget {
                family: LangFamily::Type2CjkLattice,
                plugin_id: "cmn",
            }
        );
        assert_eq!(
            Iso639Router::route("cmn"),
            RouteTarget {
                family: LangFamily::Type2CjkLattice,
                plugin_id: "cmn",
            }
        );
        assert_eq!(
            Iso639Router::route("yue"),
            RouteTarget {
                family: LangFamily::Type2CjkLattice,
                plugin_id: "yue",
            }
        );
        assert_eq!(
            Iso639Router::route("ARA"),
            RouteTarget {
                family: LangFamily::Type3ArabicClitic,
                plugin_id: "ara",
            }
        );
        assert_eq!(
            Iso639Router::route("arb"),
            RouteTarget {
                family: LangFamily::Type3ArabicClitic,
                plugin_id: "ara",
            }
        );
        assert_eq!(
            Iso639Router::route("hin"),
            RouteTarget {
                family: LangFamily::Type4DevanagariAbugida,
                plugin_id: "hin",
            }
        );

        for unknown in ["", "   ", "swa", "kor", "unknown"] {
            assert_eq!(
                Iso639Router::route(unknown),
                RouteTarget {
                    family: LangFamily::Type0Fallback,
                    plugin_id: "fallback-zero-res",
                }
            );
        }
    }
}
