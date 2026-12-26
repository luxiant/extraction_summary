//! Closed-class lexical TOML loader re-exported from `sum_core::discourse` with language-layer tests.

pub use sum_core::discourse::{ClosedClassConfig, ClosedClassError, ClosedClassToml};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use sha2::{Digest, Sha256};

    use super::*;

    #[test]
    fn sample_closed_class_toml_loads_and_matches_raw_file_sha256() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../resources/closed_class_sample.toml");
        let raw_bytes = fs::read(&path).expect("sample file must exist");
        let expected_sha: [u8; 32] = Sha256::digest(&raw_bytes).into();

        let loaded = ClosedClassToml::from_file(&path).expect("sample TOML must parse");
        assert_eq!(loaded.closed_class_toml_sha256, expected_sha);
        assert_eq!(loaded.sha256_hex().len(), 64);
        assert_eq!(loaded.config.lang, "eng");
        assert!(loaded.config.stopwords.contains("the"));
        assert!(loaded.config.trimmable_connectives.contains("however"));
        assert!(loaded.config.discourse_connectives.contains("otherwise"));
    }

    #[test]
    fn empty_lang_or_unknown_key_is_rejected() {
        assert!(matches!(
            ClosedClassToml::from_bytes(b"stopwords = [\"the\"]\n"),
            Err(ClosedClassError::Validation(_))
        ));
        assert!(matches!(
            ClosedClassToml::from_bytes(b"lang = \"eng\"\nextra_key = 1\n"),
            Err(ClosedClassError::TomlParse(_))
        ));
    }
}
