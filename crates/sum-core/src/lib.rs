#![deny(unsafe_code)]

//! Pure deterministic core contracts, configuration, projection barrier,
//! token budget guard, sparse hash encoder, SA-IS maximal repeats, 3-Layer convex
//! Laplacian graph solver, discourse guard, Stage A3 selector, and Track B engine.

pub mod barrier;
pub mod blocks;
pub mod chains;
pub mod concept;
pub mod config;
pub mod discourse;
pub mod features;
pub mod graph;
pub mod hash;
pub mod oracle;
pub mod sais;
pub mod stage_a3;
pub mod track_b;
pub mod types;
pub mod wsd;

/// Encode a byte slice as a lowercase hexadecimal string.
#[must_use]
pub fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}
