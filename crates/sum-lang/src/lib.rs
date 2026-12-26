#![deny(unsafe_code)]

//! Language plugin frontend boundaries: deterministic ISO 639-3 router,
//! closed-class TOML loader with SHA-256 manifest hashing, and `Type0FallbackPlugin`.

pub mod closed_class;
pub mod plugin;
pub mod router;

pub use closed_class::{ClosedClassConfig, ClosedClassError, ClosedClassToml};
pub use plugin::{normalize_nfc, LanguagePlugin, Type0FallbackPlugin};
pub use router::{Iso639Router, LangFamily, RouteTarget};
