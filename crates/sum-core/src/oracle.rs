//! Token cost oracle trait and dual effective budget guard.

use crate::config::PipelineConfig;
use crate::types::GateReason;

/// Deterministic token accounting oracle used for input length gating and Stage A3 budgeting.
pub trait TokenCostOracle: Send + Sync {
    /// Return the SHA-256 digest of the backing tokenizer artifact bytes.
    fn artifact_sha256(&self) -> [u8; 32];

    /// Return the fixed special-token overhead added to an assembled sequence (e.g. BOS/EOS).
    fn special_overhead(&self) -> u32;

    /// Return the conservative per-join token margin between adjacent segments.
    fn join_margin(&self) -> u32;

    /// Count raw content tokens without sequence-level special tokens.
    fn count_raw(&self, text: &str) -> u32;

    /// Count total tokens of the final assembled sequence including special tokens.
    fn count_assembled(
        &self,
        title: &str,
        sents: &[&str],
        title_sep: &str,
        sent_joiner: &str,
    ) -> u32;
}

/// Compute the dual-guarded effective summary body budget `B_eff`.
///
/// Immediately returns `Err(GateReason::InputTooShort)` if `body_total_tokens < cfg.min_body_tokens`.
pub fn compute_effective_budget(
    cfg: &PipelineConfig,
    body_total_tokens: u32,
    c_special: u32,
    c_title: u32,
    c_title_sep: u32,
) -> Result<u32, GateReason> {
    if body_total_tokens < cfg.min_body_tokens {
        return Err(GateReason::InputTooShort);
    }

    let capped_title = c_title.min(cfg.b_title_cap);
    let fixed_overhead = c_special
        .saturating_add(capped_title)
        .saturating_add(c_title_sep);
    let b_eff_abs = cfg.b_max.saturating_sub(fixed_overhead);

    let scaled = ((u128::from(cfg.kappa_ppm) * u128::from(body_total_tokens)) / 1_000_000) as u32;
    let b_rel = cfg.b_min.max(scaled);

    Ok(b_eff_abs.min(b_rel))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_guard_rejects_short_inputs_before_graph_construction() {
        let cfg = PipelineConfig::default();
        assert_eq!(
            compute_effective_budget(&cfg, 199, 2, 10, 1),
            Err(GateReason::InputTooShort)
        );
    }

    #[test]
    fn budget_guard_computes_exact_min_of_abs_and_relative_bounds() {
        let cfg = PipelineConfig::default();
        // body_total_tokens = 200 -> floor(600_000 * 200 / 1_000_000) = 120; max(64, 120) = 120.
        // B_eff_abs = 512 - 2 - min(10, 96) - 1 = 499. min(499, 120) = 120.
        assert_eq!(compute_effective_budget(&cfg, 200, 2, 10, 1), Ok(120));

        // Large article: body_total_tokens = 2000 -> floor(0.6 * 2000) = 1200.
        // Title exceeds cap: c_title = 150 -> capped at 96.
        // B_eff_abs = 512 - 2 - 96 - 2 = 412. min(412, 1200) = 412.
        assert_eq!(compute_effective_budget(&cfg, 2000, 2, 150, 2), Ok(412));
    }
}
