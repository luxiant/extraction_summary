#![deny(unsafe_code)]

//! Token accounting oracles: Hugging Face `tokenizer.json` Unigram/BPE oracle
//! and deterministic offline `WhitespaceMockOracle`.

use std::fmt;
use std::fs;
use std::path::Path;

use sha2::{Digest, Sha256};
use sum_core::oracle::TokenCostOracle;
use tokenizers::Tokenizer;

/// Errors raised while loading or probing a Hugging Face `tokenizer.json` artifact.
#[derive(Debug)]
pub enum OracleError {
    /// Failed to read `tokenizer.json` bytes from disk.
    Io(std::io::Error),
    /// Failed to deserialize `tokenizer.json` into `tokenizers::Tokenizer`.
    TokenizerLoad(String),
    /// Tokenizer failed deterministic probe encodings during initialization.
    TokenizerProbe(String),
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "failed to read tokenizer artifact: {err}"),
            Self::TokenizerLoad(msg) => write!(f, "failed to deserialize tokenizer.json: {msg}"),
            Self::TokenizerProbe(msg) => write!(f, "tokenizer probe encoding failed: {msg}"),
        }
    }
}

impl std::error::Error for OracleError {}

impl From<std::io::Error> for OracleError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// Assemble title and selected sentences using `title_sep` and `sent_joiner`.
#[must_use]
pub fn assemble_sequence(
    title: &str,
    sents: &[&str],
    title_sep: &str,
    sent_joiner: &str,
) -> String {
    let body = sents.join(sent_joiner);
    if title.is_empty() {
        body
    } else if body.is_empty() {
        title.to_owned()
    } else {
        let mut out = String::with_capacity(title.len() + title_sep.len() + body.len());
        out.push_str(title);
        out.push_str(title_sep);
        out.push_str(&body);
        out
    }
}

/// Production token accounting oracle backed by a Hugging Face `tokenizer.json` artifact.
pub struct HfTokenCostOracle {
    tokenizer: Tokenizer,
    artifact_sha256: [u8; 32],
    special_overhead: u32,
    join_margin: u32,
}

impl fmt::Debug for HfTokenCostOracle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HfTokenCostOracle")
            .field("artifact_sha256", &self.artifact_sha256)
            .field("special_overhead", &self.special_overhead)
            .field("join_margin", &self.join_margin)
            .finish_non_exhaustive()
    }
}

impl HfTokenCostOracle {
    /// Load a `tokenizer.json` artifact from disk and compute its exact SHA-256 digest.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, OracleError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Construct an oracle from raw `tokenizer.json` bytes and measure fixed overheads.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, OracleError> {
        let artifact_sha256: [u8; 32] = Sha256::digest(bytes).into();
        let tokenizer = Tokenizer::from_bytes(bytes)
            .map_err(|err| OracleError::TokenizerLoad(err.to_string()))?;

        let raw_probe = tokenizer
            .encode("probe", false)
            .map_err(|err| OracleError::TokenizerProbe(err.to_string()))?;
        let special_probe = tokenizer
            .encode("probe", true)
            .map_err(|err| OracleError::TokenizerProbe(err.to_string()))?;
        let special_overhead = special_probe
            .get_ids()
            .len()
            .saturating_sub(raw_probe.get_ids().len()) as u32;

        let left = tokenizer
            .encode("alpha.", false)
            .map_err(|err| OracleError::TokenizerProbe(err.to_string()))?
            .get_ids()
            .len();
        let right = tokenizer
            .encode("beta.", false)
            .map_err(|err| OracleError::TokenizerProbe(err.to_string()))?
            .get_ids()
            .len();
        let joined = tokenizer
            .encode("alpha. beta.", false)
            .map_err(|err| OracleError::TokenizerProbe(err.to_string()))?
            .get_ids()
            .len();
        let measured_join = joined.saturating_sub(left + right) as u32;
        let join_margin = measured_join.max(1);

        Ok(Self {
            tokenizer,
            artifact_sha256,
            special_overhead,
            join_margin,
        })
    }
}

impl TokenCostOracle for HfTokenCostOracle {
    fn artifact_sha256(&self) -> [u8; 32] {
        self.artifact_sha256
    }

    fn special_overhead(&self) -> u32 {
        self.special_overhead
    }

    fn join_margin(&self) -> u32 {
        self.join_margin
    }

    fn count_raw(&self, text: &str) -> u32 {
        if text.is_empty() {
            return 0;
        }
        let enc = self
            .tokenizer
            .encode(text, false)
            .expect("validated tokenizer failed raw UTF-8 encoding");
        enc.get_ids().len() as u32
    }

    fn count_assembled(
        &self,
        title: &str,
        sents: &[&str],
        title_sep: &str,
        sent_joiner: &str,
    ) -> u32 {
        let assembled = assemble_sequence(title, sents, title_sep, sent_joiner);
        let enc = self
            .tokenizer
            .encode(assembled.as_str(), true)
            .expect("validated tokenizer failed assembled UTF-8 encoding");
        enc.get_ids().len() as u32
    }
}

const fn is_cjk_unit(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0E00..=0x0EFF
            | 0x1000..=0x109F
            | 0x1780..=0x17FF
            | 0x3000..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF00..=0xFFEF
            | 0x20000..=0x2EBFF
    )
}

/// Offline deterministic token accounting oracle for unit testing and CI smoke suites.
///
/// Space-delimited chunks without CJK characters count as 1 token each (matching pure
/// whitespace splitting), while unspaced CJK ideograph/kana characters count as 1 token per
/// CJK character plus 1 token per contiguous non-CJK run.
#[derive(Debug, Clone)]
pub struct WhitespaceMockOracle {
    artifact_sha256: [u8; 32],
    special_overhead: u32,
    join_margin: u32,
}

impl Default for WhitespaceMockOracle {
    fn default() -> Self {
        Self::new()
    }
}

impl WhitespaceMockOracle {
    /// Canonical identifier hashed to form [`TokenCostOracle::artifact_sha256`].
    pub const ARTIFACT_ID: &'static [u8] = b"whitespace-mock-oracle-v1";

    /// Create a deterministic offline mock oracle with `special_overhead = 2` and `join_margin = 0`.
    #[must_use]
    pub fn new() -> Self {
        let artifact_sha256: [u8; 32] = Sha256::digest(Self::ARTIFACT_ID).into();
        Self {
            artifact_sha256,
            special_overhead: 2,
            join_margin: 0,
        }
    }
}

impl TokenCostOracle for WhitespaceMockOracle {
    fn artifact_sha256(&self) -> [u8; 32] {
        self.artifact_sha256
    }

    fn special_overhead(&self) -> u32 {
        self.special_overhead
    }

    fn join_margin(&self) -> u32 {
        self.join_margin
    }

    fn count_raw(&self, text: &str) -> u32 {
        let mut count = 0u32;
        for chunk in text.split_whitespace() {
            if !chunk.chars().any(is_cjk_unit) {
                count = count.saturating_add(1);
            } else {
                let mut in_non_cjk_run = false;
                for ch in chunk.chars() {
                    if is_cjk_unit(ch) {
                        in_non_cjk_run = false;
                        count = count.saturating_add(1);
                    } else if !in_non_cjk_run {
                        in_non_cjk_run = true;
                        count = count.saturating_add(1);
                    }
                }
            }
        }
        count
    }

    fn count_assembled(
        &self,
        title: &str,
        sents: &[&str],
        title_sep: &str,
        sent_joiner: &str,
    ) -> u32 {
        let assembled = assemble_sequence(title, sents, title_sep, sent_joiner);
        self.special_overhead
            .saturating_add(self.count_raw(&assembled))
    }
}

#[cfg(test)]
mod tests {
    use tokenizers::models::unigram::Unigram;
    use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
    use tokenizers::processors::template::TemplateProcessing;
    use tokenizers::AddedToken;

    use super::*;

    fn build_minimal_xlmr_unigram_json() -> Vec<u8> {
        let vocab = vec![
            ("<s>".to_owned(), 0.0),
            ("<pad>".to_owned(), 0.0),
            ("</s>".to_owned(), 0.0),
            ("<unk>".to_owned(), 0.0),
            ("\u{2581}hello".to_owned(), -1.0),
            ("\u{2581}world".to_owned(), -1.1),
            ("\u{2581}alpha".to_owned(), -1.2),
            ("\u{2581}beta".to_owned(), -1.2),
            ("\u{2581}probe".to_owned(), -1.3),
            (".".to_owned(), -1.5),
            ("\u{2581}".to_owned(), -2.0),
        ];
        let model = Unigram::from(vocab, Some(3), false).expect("valid Unigram model");
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Metaspace::new(
            '\u{2581}',
            PrependScheme::Always,
            true,
        )));
        let processor = TemplateProcessing::builder()
            .try_single("<s> $A </s>")
            .unwrap()
            .special_tokens(vec![("<s>", 0), ("</s>", 2)])
            .build()
            .unwrap();
        tokenizer.with_post_processor(Some(processor));
        let _ = tokenizer.add_special_tokens([
            AddedToken::from("<s>", true),
            AddedToken::from("<pad>", true),
            AddedToken::from("</s>", true),
            AddedToken::from("<unk>", true),
        ]);
        tokenizer.to_string(false).unwrap().into_bytes()
    }

    #[test]
    fn hf_unigram_oracle_loads_from_bytes_and_file_with_exact_digest_and_counts() {
        let json_bytes = build_minimal_xlmr_unigram_json();
        let expected_sha: [u8; 32] = Sha256::digest(&json_bytes).into();

        let oracle = HfTokenCostOracle::from_bytes(&json_bytes).expect("from_bytes must succeed");
        assert_eq!(oracle.artifact_sha256(), expected_sha);
        assert_eq!(oracle.special_overhead(), 2);
        assert!(oracle.join_margin() >= 1);

        let raw = oracle.count_raw("hello world.");
        assert_eq!(raw, 3);
        let assembled = oracle.count_assembled("hello", &["world."], "\n\n", " ");
        assert!(assembled >= raw + oracle.special_overhead());

        let tmp_path =
            std::env::temp_dir().join(format!("sum_oracle_test_{}.json", std::process::id()));
        fs::write(&tmp_path, &json_bytes).expect("temp file write must succeed");
        let from_disk = HfTokenCostOracle::from_file(&tmp_path).expect("from_file must succeed");
        let _ = fs::remove_file(&tmp_path);

        assert_eq!(from_disk.artifact_sha256(), expected_sha);
        assert_eq!(
            from_disk.count_assembled("hello", &["world."], "\n\n", " "),
            assembled
        );
    }

    #[test]
    fn whitespace_mock_oracle_handles_spaced_and_cjk_scripts_deterministically() {
        let mock = WhitespaceMockOracle::new();
        assert_eq!(mock.special_overhead(), 2);
        assert_eq!(mock.join_margin(), 0);
        assert_eq!(mock.count_raw(""), 0);
        assert_eq!(mock.count_raw("Hello, world! 2026."), 3);
        assert_eq!(mock.count_raw("2026年東京"), 4);
        assert_eq!(
            mock.count_assembled("Headline", &["First sentence.", "Second sentence."], "\n\n", " "),
            2 + 1 + 2 + 2
        );
    }
}
