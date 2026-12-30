#![deny(unsafe_code)]

//! Language plugin frontend boundaries: deterministic 60-language ISO 639-3 router,
//! `morpheme_segmentation` (`v1.1.0`) adapter, closed-class TOML loader with SHA-256
//! manifest hashing, and `Type0FallbackPlugin`.

pub mod closed_class;
pub mod lemma;
pub mod morph;
pub mod plugin;
pub mod router;

pub use closed_class::{ClosedClassConfig, ClosedClassError, ClosedClassToml};
pub use lemma::resolve_concepts;
pub use morph::{
    compute_morph_dict_sha256_hex, MorphAnalyzerRegistry, MorphError, MORPHEME_SEGMENTATION_VERSION,
};
pub use plugin::{normalize_nfc, LanguagePlugin, Type0FallbackPlugin};
pub use router::{Iso639Router, LangFamily, RouteTarget};
