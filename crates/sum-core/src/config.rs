//! Deterministic TOML pipeline configuration and canonical SHA-256 digest.

use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::bytes_to_lower_hex;
use crate::stage_a3::{B_MAX, D_MAX, S_SCALE};

/// Errors returned while loading, validating, or hashing [`PipelineConfig`].
#[derive(Debug)]
pub enum ConfigError {
    /// Failed to read configuration bytes from disk.
    Io(std::io::Error),
    /// Failed to parse TOML configuration text.
    TomlParse(toml::de::Error),
    /// Failed to serialize configuration into canonical TOML bytes.
    TomlSerialize(toml::ser::Error),
    /// Configuration violated a domain or determinism invariant.
    Validation(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "failed to read pipeline config: {err}"),
            Self::TomlParse(err) => write!(f, "failed to parse pipeline config TOML: {err}"),
            Self::TomlSerialize(err) => {
                write!(f, "failed to serialize canonical pipeline config: {err}")
            }
            Self::Validation(msg) => write!(f, "invalid pipeline config: {msg}"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl From<std::io::Error> for ConfigError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<toml::de::Error> for ConfigError {
    fn from(value: toml::de::Error) -> Self {
        Self::TomlParse(value)
    }
}

impl From<toml::ser::Error> for ConfigError {
    fn from(value: toml::ser::Error) -> Self {
        Self::TomlSerialize(value)
    }
}

/// Canonical pipeline configuration across Track A, Stage A3, Track B, and quality gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PipelineConfig {
    // Budget and input gate parameters
    pub b_max: u32,
    pub b_title_cap: u32,
    pub min_body_tokens: u32,
    pub kappa_ppm: u64,
    pub b_min: u32,

    // Stage A1-A2 scoring parameters
    pub bm25_k1: f64,
    pub bm25_b: f64,
    pub bm25_delta: f64,
    pub tau: (f64, f64, f64),
    pub gamma: (f64, f64, f64),
    pub alpha: (f64, f64, f64),
    pub lead_beta: f64,
    pub laplacian_lambda: f64,
    pub s_scale: u64,

    // Stage A3 pure-integer selector parameters
    pub mu: (u64, u64, u64, u64),
    pub g_sat: [u64; 5],
    pub h_chain: [u64; 5],
    pub d_max: usize,
    pub theta_p: u64,
    pub theta_q: u64,

    // Track B projection and audit gate parameters
    pub base_type: (i64, i64, i64, i64),
    pub zone_boost: (i64, i64, i64),
    pub g_tf: [i64; 5],
    pub k_max: usize,
    pub min_sparse_terms: usize,
    pub max_summary_nid_ppm: u64,
    pub include_cili_in_sparse_vector: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            b_max: 512,
            b_title_cap: 96,
            min_body_tokens: 200,
            kappa_ppm: 600_000,
            b_min: 64,

            bm25_k1: 1.2,
            bm25_b: 0.75,
            bm25_delta: 1.0,
            tau: (1.5, 1.3, 1.0),
            gamma: (0.25, 0.10, 0.20),
            alpha: (0.45, 0.30, 0.25),
            lead_beta: 2.0,
            laplacian_lambda: 0.5,
            s_scale: 1_000_000,

            mu: (40, 35, 15, 10),
            g_sat: [0, 100, 135, 150, 155],
            h_chain: [0, 100, 140, 155, 160],
            d_max: 2,
            theta_p: 15,
            theta_q: 100,

            base_type: (160, 140, 120, 100),
            zone_boost: (150, 120, 100),
            g_tf: [0, 100, 130, 145, 155],
            k_max: 64,
            min_sparse_terms: 3,
            max_summary_nid_ppm: 750_000,
            include_cili_in_sparse_vector: false,
        }
    }
}

fn canonicalize_f64(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

impl PipelineConfig {
    /// Parse and validate a [`PipelineConfig`] from a TOML string.
    pub fn from_toml_str(content: &str) -> Result<Self, ConfigError> {
        let parsed: Self = toml::from_str(content)?;
        let normalized = parsed.canonicalized();
        normalized.validate()?;
        Ok(normalized)
    }

    /// Load, parse, and validate a [`PipelineConfig`] from a TOML file path.
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let raw = fs::read_to_string(path)?;
        Self::from_toml_str(&raw)
    }

    /// Return a copy with `-0.0` float representations normalized to `+0.0`.
    #[must_use]
    pub fn canonicalized(&self) -> Self {
        let mut copy = self.clone();
        copy.bm25_k1 = canonicalize_f64(copy.bm25_k1);
        copy.bm25_b = canonicalize_f64(copy.bm25_b);
        copy.bm25_delta = canonicalize_f64(copy.bm25_delta);
        copy.tau = (
            canonicalize_f64(copy.tau.0),
            canonicalize_f64(copy.tau.1),
            canonicalize_f64(copy.tau.2),
        );
        copy.gamma = (
            canonicalize_f64(copy.gamma.0),
            canonicalize_f64(copy.gamma.1),
            canonicalize_f64(copy.gamma.2),
        );
        copy.alpha = (
            canonicalize_f64(copy.alpha.0),
            canonicalize_f64(copy.alpha.1),
            canonicalize_f64(copy.alpha.2),
        );
        copy.lead_beta = canonicalize_f64(copy.lead_beta);
        copy.laplacian_lambda = canonicalize_f64(copy.laplacian_lambda);
        copy
    }

    /// Validate domain and Stage A3 compatibility constraints.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let floats = [
            ("bm25_k1", self.bm25_k1),
            ("bm25_b", self.bm25_b),
            ("bm25_delta", self.bm25_delta),
            ("tau.0", self.tau.0),
            ("tau.1", self.tau.1),
            ("tau.2", self.tau.2),
            ("gamma.0", self.gamma.0),
            ("gamma.1", self.gamma.1),
            ("gamma.2", self.gamma.2),
            ("alpha.0", self.alpha.0),
            ("alpha.1", self.alpha.1),
            ("alpha.2", self.alpha.2),
            ("lead_beta", self.lead_beta),
            ("laplacian_lambda", self.laplacian_lambda),
        ];
        for (name, val) in floats {
            if !val.is_finite() {
                return Err(ConfigError::Validation(format!(
                    "parameter '{name}' must be finite"
                )));
            }
        }
        if u64::from(self.b_max) > B_MAX || self.b_max == 0 {
            return Err(ConfigError::Validation(format!(
                "b_max must satisfy 1 <= b_max <= {B_MAX}, got {}",
                self.b_max
            )));
        }
        if self.b_min > self.b_max {
            return Err(ConfigError::Validation(format!(
                "b_min ({}) must not exceed b_max ({})",
                self.b_min, self.b_max
            )));
        }
        if self.min_body_tokens == 0 {
            return Err(ConfigError::Validation(
                "min_body_tokens must be positive".to_owned(),
            ));
        }
        if self.s_scale == 0 || self.s_scale > S_SCALE {
            return Err(ConfigError::Validation(format!(
                "s_scale must satisfy 1 <= s_scale <= {S_SCALE}, got {}",
                self.s_scale
            )));
        }
        if self.d_max > D_MAX {
            return Err(ConfigError::Validation(format!(
                "d_max ({}) must not exceed Stage A3 D_MAX ({D_MAX})",
                self.d_max
            )));
        }
        if self.theta_q == 0 {
            return Err(ConfigError::Validation(
                "theta_q must be strictly positive".to_owned(),
            ));
        }
        Ok(())
    }

    /// Serialize into canonical UTF-8 TOML bytes after validation and `-0.0` normalization.
    pub fn to_canonical_toml_bytes(&self) -> Result<Vec<u8>, ConfigError> {
        let canonical = self.canonicalized();
        canonical.validate()?;
        let text = toml::to_string(&canonical)?;
        Ok(text.into_bytes())
    }

    /// Compute the deterministic SHA-256 digest of the canonical serialized configuration.
    pub fn pipeline_config_sha256(&self) -> Result<[u8; 32], ConfigError> {
        let bytes = self.to_canonical_toml_bytes()?;
        Ok(Sha256::digest(&bytes).into())
    }

    /// Compute the lowercase hex SHA-256 digest of the canonical serialized configuration.
    pub fn pipeline_config_sha256_hex(&self) -> Result<String, ConfigError> {
        let digest = self.pipeline_config_sha256()?;
        Ok(bytes_to_lower_hex(&digest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_matches_resource_file_and_hashes_deterministically() {
        let default_cfg = PipelineConfig::default();
        default_cfg.validate().expect("default config must be valid");

        let resource_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../resources/default_pipeline.toml");
        let loaded =
            PipelineConfig::from_toml_file(resource_path).expect("resource TOML must parse");
        assert_eq!(default_cfg, loaded);

        let h1 = default_cfg
            .pipeline_config_sha256_hex()
            .expect("hash must succeed");
        let h2 = loaded
            .pipeline_config_sha256_hex()
            .expect("hash must succeed");
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);
    }

    #[test]
    fn negative_zero_normalizes_to_identical_digest() {
        let pos_zero = PipelineConfig {
            bm25_delta: 0.0,
            ..PipelineConfig::default()
        };
        let neg = PipelineConfig {
            bm25_delta: -0.0,
            ..PipelineConfig::default()
        };

        assert_eq!(
            pos_zero.pipeline_config_sha256().unwrap(),
            neg.pipeline_config_sha256().unwrap()
        );
    }

    #[test]
    fn unknown_toml_field_is_rejected() {
        let bad = "unknown_knob = 42\n";
        let err = PipelineConfig::from_toml_str(bad).unwrap_err();
        assert!(matches!(err, ConfigError::TomlParse(_)));
    }
}
