//! Deterministic `sha256-be31-v1` 31-bit sparse feature index encoder and vector builder.

use std::collections::BTreeMap;

use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use crate::types::{SparseDomain, SparseTerm, SparseVector};

/// Canonical version identifier for the 31-bit big-endian SHA-256 sparse hash specification.
pub const SPARSE_HASH_SPEC: &str = "sha256-be31-v1";

/// Encode a term and domain into a 31-bit unsigned integer (`0..=0x7FFF_FFFF`).
///
/// The input `term` is normalized to Unicode NFC, prefixed with `"lex:"` or `"cili:"`,
/// hashed with SHA-256, and the leading 4 bytes are decoded in big-endian order with
/// the sign bit cleared (`& 0x7FFF_FFFF`).
#[must_use]
pub fn encode_sparse_index(term: &str, domain: SparseDomain) -> u32 {
    let normalized: String = term.nfc().collect();
    let mut hasher = Sha256::new();
    hasher.update(domain.prefix().as_bytes());
    hasher.update(normalized.as_bytes());
    let digest = hasher.finalize();
    let head = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
    head & 0x7FFF_FFFF
}

/// Build a strictly ascending [`SparseVector`] from summary-scoped [`SparseTerm`] entries.
///
/// Index collisions are merged deterministically via `max(w1, w2)` and counted in the
/// returned `hash_collisions` value.
#[must_use]
pub fn build_sparse_vector(terms: &[SparseTerm]) -> (SparseVector, usize) {
    let mut merged: BTreeMap<u32, i64> = BTreeMap::new();
    let mut hash_collisions = 0usize;

    for item in terms {
        debug_assert!(item.index <= 0x7FFF_FFFF);
        let idx = item.index & 0x7FFF_FFFF;
        match merged.get_mut(&idx) {
            Some(existing) => {
                *existing = (*existing).max(item.weight_ppm);
                hash_collisions += 1;
            }
            None => {
                merged.insert(idx, item.weight_ppm);
            }
        }
    }

    let mut indices = Vec::with_capacity(merged.len());
    let mut values_ppm = Vec::with_capacity(merged.len());
    for (idx, weight) in merged {
        indices.push(idx);
        values_ppm.push(weight);
    }

    (
        SparseVector {
            indices,
            values_ppm,
        },
        hash_collisions,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nfc_equivalent_strings_produce_identical_index_within_31_bits() {
        let composed = "caf\u{00e9}";
        let decomposed = "cafe\u{0301}";
        let idx_composed = encode_sparse_index(composed, SparseDomain::Lex);
        let idx_decomposed = encode_sparse_index(decomposed, SparseDomain::Lex);
        assert_eq!(idx_composed, idx_decomposed);
        assert!(idx_composed <= 0x7FFF_FFFF);

        let idx_cili = encode_sparse_index(composed, SparseDomain::Cili);
        assert_ne!(idx_composed, idx_cili);
        assert!(idx_cili <= 0x7FFF_FFFF);
    }

    #[test]
    fn encode_sparse_index_matches_known_sha256_vector() {
        // SHA-256("lex:inflation") starts with known deterministic bytes.
        let mut h = Sha256::new();
        h.update(b"lex:inflation");
        let d = h.finalize();
        let expected = u32::from_be_bytes([d[0], d[1], d[2], d[3]]) & 0x7FFF_FFFF;
        assert_eq!(
            encode_sparse_index("inflation", SparseDomain::Lex),
            expected
        );
    }

    #[test]
    fn build_sparse_vector_sorts_ascending_and_merges_collisions_by_max() {
        let terms = vec![
            SparseTerm {
                term: "beta".to_owned(),
                matched_surface: "beta".to_owned(),
                domain: SparseDomain::Lex,
                index: 500,
                weight_ppm: 120_000,
            },
            SparseTerm {
                term: "alpha".to_owned(),
                matched_surface: "alpha".to_owned(),
                domain: SparseDomain::Lex,
                index: 100,
                weight_ppm: 90_000,
            },
            SparseTerm {
                term: "collision_hi".to_owned(),
                matched_surface: "collision_hi".to_owned(),
                domain: SparseDomain::Lex,
                index: 500,
                weight_ppm: 250_000,
            },
            SparseTerm {
                term: "collision_lo".to_owned(),
                matched_surface: "collision_lo".to_owned(),
                domain: SparseDomain::Cili,
                index: 100,
                weight_ppm: 40_000,
            },
        ];

        let (vec, collisions) = build_sparse_vector(&terms);
        assert_eq!(collisions, 2);
        assert_eq!(vec.indices, vec![100, 500]);
        assert_eq!(vec.values_ppm, vec![90_000, 250_000]);
    }
}
