//! Core input/output data contracts, ephemeral Track A IR, and isolated Track B projection.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::barrier::BarrierSeal;

/// Single-article input payload without external relation fields (such as publication date).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArticleInput {
    pub title: String,
    pub body: String,
    pub lang: String,
}

/// Sentence representation stored exclusively inside Track A [`EphemeralDocIR`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocSentence {
    pub sentence_index: usize,
    pub block_id: usize,
    pub text: String,
    pub token_count: u32,
    pub tokens: Vec<String>,
}

/// Normalized title view shared safely across the projection barrier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TitleView {
    pub text: String,
    pub token_count: u32,
    pub tokens: Vec<String>,
    pub truncated: bool,
}

/// Summary-scoped sentence view retained for Track B after projection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectedSentenceView {
    pub sentence_index: usize,
    pub block_id: usize,
    pub text: String,
    pub token_count: u32,
    pub tokens: Vec<String>,
}

/// Classification of a verified span inside [`SummaryProjection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummarySpanKind {
    /// Assembled summary sentence span (`char_start..char_end` in joined summary text).
    Sentence,
    /// Maximal repeat phrase verified to appear inside `title_view` or `body_views`.
    MaximalRepeat,
}

/// Verified character offset span inside [`SummaryProjection`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummarySpan {
    pub kind: SummarySpanKind,
    /// `None` when located in `title_view`, or `Some(sentence_index)` for a selected body sentence.
    pub sentence_index: Option<usize>,
    pub char_start: usize,
    pub char_end: usize,
    /// Verified surface or canonical NFC slice strictly contained within `SummaryProjection`.
    pub phrase: String,
}

/// Scalar execution counters carried across [`crate::barrier::ProjectionBarrier`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ExecCounters {
    pub input_sentence_count: usize,
    pub selected_sentence_count: usize,
    pub body_total_tokens: u32,
    pub summary_token_count: u32,
    pub token_budget: u32,
    pub greedy_steps: usize,
    pub title_truncated: bool,
    pub unresolved_anaphora_count: usize,
    pub trimmed_connectives: usize,
}

/// Track A ephemeral full-document representation consumed and destroyed by [`crate::barrier::ProjectionBarrier`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EphemeralDocIR {
    pub title_view: TitleView,
    pub sentences: Vec<DocSentence>,
    pub doc_isf_counts: BTreeMap<String, u32>,
    /// Candidate maximal repeat canonical phrases discovered in Track A; only phrases verified
    /// inside `title_view` or selected `body_views` survive across [`crate::barrier::ProjectionBarrier`].
    pub candidate_mr_phrases: Vec<String>,
    pub exec_counters: ExecCounters,
}

/// Track B summary-scoped projection strictly isolated from unselected sentences and full-document statistics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummaryProjection {
    pub title_view: TitleView,
    pub body_views: Vec<SelectedSentenceView>,
    pub summary_spans: Vec<SummarySpan>,
    pub exec_counters: ExecCounters,
    pub(crate) _seal: BarrierSeal,
}

impl SummaryProjection {
    /// Join selected summary sentences in original document order using `sent_joiner`.
    #[must_use]
    pub fn joined_summary_text(&self, sent_joiner: &str) -> String {
        let mut out = String::new();
        for (pos, view) in self.body_views.iter().enumerate() {
            if pos > 0 {
                out.push_str(sent_joiner);
            }
            out.push_str(&view.text);
        }
        out
    }
}

/// Namespace domain prefix for `sha256-be31-v1` sparse feature hashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SparseDomain {
    Lex,
    Cili,
}

impl SparseDomain {
    /// Return the canonical domain prefix prepended prior to SHA-256 hashing.
    #[must_use]
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Lex => "lex:",
            Self::Cili => "cili:",
        }
    }

    /// Return the lowercase string name of this domain.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lex => "lex",
            Self::Cili => "cili",
        }
    }
}

/// Error returned when parsing an unknown [`SparseDomain`] identifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseSparseDomainError(pub String);

impl fmt::Display for ParseSparseDomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unsupported sparse domain '{}': expected 'lex' or 'cili'",
            self.0
        )
    }
}

impl std::error::Error for ParseSparseDomainError {}

impl FromStr for SparseDomain {
    type Err = ParseSparseDomainError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "lex" => Ok(Self::Lex),
            "cili" => Ok(Self::Cili),
            other => Err(ParseSparseDomainError(other.to_owned())),
        }
    }
}

/// Individual summary-scoped sparse term prior to vector index merging.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseTerm {
    pub term: String,
    pub domain: SparseDomain,
    pub index: u32,
    pub weight_ppm: i64,
}

/// Strictly ascending 31-bit sparse vector representation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SparseVector {
    pub indices: Vec<u32>,
    pub values_ppm: Vec<i64>,
}

/// Summary-scoped structured filter slots extracted exclusively after the projection barrier.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FilterSlots {
    pub quantities: Vec<String>,
    pub explicit_dates: Vec<String>,
    pub entity_anchors: Vec<String>,
}

/// Track A extractive summary output payload.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TrackAOutput {
    pub summary_text: String,
    pub token_count: u32,
    pub token_budget: u32,
    pub selected_sentence_count: usize,
}

/// Track B summary-scoped sparse retrieval and filter output payload.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TrackBOutput {
    pub sparse_terms: Vec<SparseTerm>,
    pub sparse_vector: SparseVector,
    pub concept_ids: Vec<u64>,
    pub filter_slots: FilterSlots,
}

/// Quality gate verdict for a single summarization run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GateVerdict {
    Pass,
    PassWithFlag,
    Reject,
}

impl GateVerdict {
    /// Return the canonical uppercase string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::PassWithFlag => "PASS_WITH_FLAG",
            Self::Reject => "REJECT",
        }
    }
}

/// Deterministic quality gate rejection or flag reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GateReason {
    InputTooShort,
    TokenBudgetExceeded,
    EmptySummary,
    LowTermDensity,
    HighRepetitionSpam,
    UnresolvedAnaphora,
    TitleTruncated,
}

impl GateReason {
    /// Return the canonical uppercase string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InputTooShort => "INPUT_TOO_SHORT",
            Self::TokenBudgetExceeded => "TOKEN_BUDGET_EXCEEDED",
            Self::EmptySummary => "EMPTY_SUMMARY",
            Self::LowTermDensity => "LOW_TERM_DENSITY",
            Self::HighRepetitionSpam => "HIGH_REPETITION_SPAM",
            Self::UnresolvedAnaphora => "UNRESOLVED_ANAPHORA",
            Self::TitleTruncated => "TITLE_TRUNCATED",
        }
    }
}

/// Combined gate verdict and ordered reason list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateResult {
    pub verdict: GateVerdict,
    pub reasons: Vec<GateReason>,
}

/// Deterministic telemetry metrics recorded in the audit block.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QualityTelemetry {
    pub body_total_tokens: u32,
    pub input_sentence_count: usize,
    pub greedy_steps: usize,
    pub hash_collisions: usize,
    pub summary_nid_ppm: u64,
    pub compression_ratio_ppm: u64,
    pub unresolved_anaphora_count: usize,
    pub trimmed_connectives: usize,
    pub routed_plugin_id: String,
    pub routed_type: String,
}

/// Audit manifest, quality telemetry, and gate evaluation result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditOutput {
    pub resource_manifest: BTreeMap<String, String>,
    pub quality_telemetry: QualityTelemetry,
    pub gate: GateResult,
}

/// Top-level output contract combining Track A, Track B, and Audit blocks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummarizeOutput {
    pub track_a: TrackAOutput,
    pub track_b: TrackBOutput,
    pub audit: AuditOutput,
}
