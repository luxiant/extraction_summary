//! Deterministic Phase 1 End-to-End zero-resource multilingual summarization pipeline.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;
use sum_core::barrier::ProjectionBarrier;
use sum_core::blocks::{assign_discourse_blocks, split_explicit_paragraphs};
use sum_core::bytes_to_lower_hex;
use sum_core::chains::build_static_lexical_chains;
use sum_core::config::{ConfigError, PipelineConfig};
use sum_core::discourse::{build_discourse_parents, postprocess_selected_discourse};
use sum_core::features::extract_document_features;
use sum_core::graph::solve_convex_laplacian;
use sum_core::hash::SPARSE_HASH_SPEC;
use sum_core::oracle::{compute_effective_budget, TokenCostOracle};
use sum_core::stage_a3::{self, stage_a3_run, StageA3Input};
use sum_core::track_b::evaluate_track_b;
use sum_core::types::{
    ArticleInput, AuditOutput, DocSentence, EphemeralDocIR, ExecCounters, GateReason, GateResult,
    GateVerdict, QualityTelemetry, SummarizeOutput, TitleView, TrackAOutput, TrackBOutput,
};
use sum_lang::{
    normalize_nfc, ClosedClassError, ClosedClassToml, Iso639Router, LanguagePlugin,
    Type0FallbackPlugin,
};
use sum_oracle::{HfTokenCostOracle, OracleError, WhitespaceMockOracle};

const TITLE_SEP: &str = "\n\n";
const SENT_JOINER: &str = " ";

/// Initialization failure when constructing [`Phase1Pipeline`].
#[derive(Debug)]
pub enum PipelineInitError {
    Config(ConfigError),
    Oracle(OracleError),
    ClosedClass { path: PathBuf, source: ClosedClassError },
    ResourceDirIo { path: PathBuf, source: std::io::Error },
    ResourceDirNotFound(PathBuf),
}

impl fmt::Display for PipelineInitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(err) => write!(f, "{err}"),
            Self::Oracle(err) => write!(f, "{err}"),
            Self::ClosedClass { path, source } => {
                write!(
                    f,
                    "failed to load closed-class TOML '{}': {source}",
                    path.display()
                )
            }
            Self::ResourceDirIo { path, source } => {
                write!(
                    f,
                    "failed to scan resource_dir '{}': {source}",
                    path.display()
                )
            }
            Self::ResourceDirNotFound(path) => {
                write!(
                    f,
                    "resource_dir '{}' does not exist or is not a directory",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for PipelineInitError {}

impl From<ConfigError> for PipelineInitError {
    fn from(value: ConfigError) -> Self {
        Self::Config(value)
    }
}

impl From<OracleError> for PipelineInitError {
    fn from(value: OracleError) -> Self {
        Self::Oracle(value)
    }
}

fn load_closed_class_dir(
    resource_dir: &Path,
    excluded_config_path: Option<&Path>,
) -> Result<BTreeMap<String, ClosedClassToml>, PipelineInitError> {
    if !resource_dir.is_dir() {
        return Err(PipelineInitError::ResourceDirNotFound(
            resource_dir.to_path_buf(),
        ));
    }

    let excluded_canonical = excluded_config_path.and_then(|p| fs::canonicalize(p).ok());
    let mut candidate_files = BTreeSet::new();

    let mut dirs_to_scan = vec![resource_dir.to_path_buf()];
    let nested = resource_dir.join("closed_class");
    if nested.is_dir() {
        dirs_to_scan.push(nested);
    }

    for dir in dirs_to_scan {
        let entries = fs::read_dir(&dir).map_err(|source| PipelineInitError::ResourceDirIo {
            path: dir.clone(),
            source,
        })?;
        for entry_res in entries {
            let entry = entry_res.map_err(|source| PipelineInitError::ResourceDirIo {
                path: dir.clone(),
                source,
            })?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("toml") {
                continue;
            }
            if path.file_name().and_then(|n| n.to_str()) == Some("default_pipeline.toml") {
                continue;
            }
            if let Some(ref excl) = excluded_canonical {
                if fs::canonicalize(&path).ok().as_ref() == Some(excl) {
                    continue;
                }
            }
            candidate_files.insert(path);
        }
    }

    let mut map = BTreeMap::new();
    for path in candidate_files {
        let loaded = ClosedClassToml::from_file(&path).map_err(|source| {
            PipelineInitError::ClosedClass {
                path: path.clone(),
                source,
            }
        })?;
        map.insert(loaded.config.lang.clone(), loaded);
    }
    Ok(map)
}

/// Deterministically truncate `title` on character boundaries if its raw token count
/// exceeds `b_title_cap`.
fn truncate_title_to_cap(
    title: &str,
    oracle: &dyn TokenCostOracle,
    b_title_cap: u32,
) -> (String, u32, bool) {
    if title.is_empty() {
        return (String::new(), 0, false);
    }
    let initial_tokens = oracle.count_raw(title);
    if initial_tokens <= b_title_cap {
        return (title.to_owned(), initial_tokens, false);
    }

    let chars: Vec<char> = title.chars().collect();
    let mut lo = 0usize;
    let mut hi = chars.len();
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let candidate: String = chars[..mid].iter().collect();
        if oracle.count_raw(candidate.trim_end()) <= b_title_cap {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let truncated: String = chars[..lo].iter().collect();
    let trimmed = truncated.trim_end().to_owned();
    let final_count = oracle.count_raw(&trimmed);
    (trimmed, final_count, true)
}

/// Thread-safe, immutable Phase 1 summarization engine shared across single and batch invocations.
pub struct Phase1Pipeline {
    config: PipelineConfig,
    config_sha256_hex: String,
    oracle: Arc<dyn TokenCostOracle>,
    oracle_sha256_hex: String,
    closed_classes: BTreeMap<String, ClosedClassToml>,
    fallback_closed_class: ClosedClassToml,
}

impl Phase1Pipeline {
    /// Initialize [`Phase1Pipeline`] from optional config, tokenizer, and resource directory paths.
    pub fn new(
        config_path: Option<&Path>,
        tokenizer_path: Option<&Path>,
        resource_dir: Option<&Path>,
    ) -> Result<Self, PipelineInitError> {
        let config = match config_path {
            Some(path) => PipelineConfig::from_toml_file(path)?,
            None => PipelineConfig::default(),
        };
        let config_sha256_hex = config.pipeline_config_sha256_hex()?;

        let oracle: Arc<dyn TokenCostOracle> = match tokenizer_path {
            Some(path) => Arc::new(HfTokenCostOracle::from_file(path)?),
            None => Arc::new(WhitespaceMockOracle::new()),
        };
        let oracle_sha256_hex = bytes_to_lower_hex(&oracle.artifact_sha256());

        let closed_classes = match resource_dir {
            Some(dir) => load_closed_class_dir(dir, config_path)?,
            None => BTreeMap::new(),
        };
        let fallback_closed_class = ClosedClassToml::minimal_fallback();

        Ok(Self {
            config,
            config_sha256_hex,
            oracle,
            oracle_sha256_hex,
            closed_classes,
            fallback_closed_class,
        })
    }

    /// Run single-threaded deterministic Phase 1 summarization on one [`ArticleInput`].
    #[must_use]
    pub fn summarize(&self, input: &ArticleInput) -> SummarizeOutput {
        let raw_title_nfc = normalize_nfc(input.title.trim());
        let body_nfc = normalize_nfc(input.body.trim());
        let normalized_lang = input.lang.trim().to_ascii_lowercase();

        let route = Iso639Router::route(&normalized_lang);
        let plugin = Type0FallbackPlugin::new(route.plugin_id);
        let closed_class = self
            .closed_classes
            .get(route.plugin_id)
            .unwrap_or(&self.fallback_closed_class);

        let mut resource_manifest = BTreeMap::new();
        resource_manifest.insert(
            "closed_class_toml_sha256".to_owned(),
            closed_class.sha256_hex(),
        );
        resource_manifest.insert(
            "pipeline_config_sha256".to_owned(),
            self.config_sha256_hex.clone(),
        );
        resource_manifest.insert("routed_plugin_id".to_owned(), route.plugin_id.to_owned());
        resource_manifest.insert("sparse_hash_spec".to_owned(), SPARSE_HASH_SPEC.to_owned());
        resource_manifest.insert(
            "tokenizer_artifact_sha256".to_owned(),
            self.oracle_sha256_hex.clone(),
        );

        let body_total_tokens = self.oracle.count_raw(&body_nfc);
        let (effective_title, c_title, title_truncated) =
            truncate_title_to_cap(&raw_title_nfc, self.oracle.as_ref(), self.config.b_title_cap);
        let c_title_sep = if effective_title.is_empty() {
            0
        } else {
            self.oracle
                .count_raw(TITLE_SEP)
                .saturating_add(self.oracle.join_margin())
        };

        // Dual budget guard and early `< min_body_tokens` rejection prior to graph construction.
        let b_eff = match compute_effective_budget(
            &self.config,
            body_total_tokens,
            self.oracle.special_overhead(),
            c_title,
            c_title_sep,
        ) {
            Ok(budget) => budget,
            Err(reason) => {
                return SummarizeOutput {
                    track_a: TrackAOutput::default(),
                    track_b: TrackBOutput::default(),
                    audit: AuditOutput {
                        resource_manifest,
                        quality_telemetry: QualityTelemetry {
                            body_total_tokens,
                            input_sentence_count: 0,
                            greedy_steps: 0,
                            hash_collisions: 0,
                            summary_nid_ppm: 0,
                            compression_ratio_ppm: 0,
                            unresolved_anaphora_count: 0,
                            trimmed_connectives: 0,
                            routed_plugin_id: route.plugin_id.to_owned(),
                            routed_type: route.family.as_str().to_owned(),
                        },
                        gate: GateResult {
                            verdict: GateVerdict::Reject,
                            reasons: vec![reason],
                        },
                    },
                };
            }
        };

        // 1. Explicit blank-line paragraph split + sentence segmentation + Bridge Sanitization (D-19).
        let explicit_paragraphs = split_explicit_paragraphs(&body_nfc);
        let mut sentences: Vec<String> = Vec::new();
        let mut raw_para_ids: Vec<usize> = Vec::new();
        let mut raw_tok_counts: Vec<u32> = Vec::new();
        let mut costs: Vec<u64> = Vec::new();
        let mut has_oversized = false;

        'para_loop: for (para_idx, para_text) in explicit_paragraphs.iter().enumerate() {
            for sent in plugin.segment_sentences(para_text) {
                let raw_tok = self.oracle.count_raw(&sent);
                // D-19: Drop degenerate 0-token fragments before Stage A3 indexing.
                if raw_tok == 0 {
                    continue;
                }
                let margined =
                    u64::from(raw_tok).saturating_add(u64::from(self.oracle.join_margin()));
                if margined > stage_a3::B_MAX {
                    has_oversized = true;
                }
                sentences.push(sent);
                raw_para_ids.push(para_idx);
                raw_tok_counts.push(raw_tok);
                costs.push(margined.clamp(1, stage_a3::B_MAX));
                // D-19: Enforce N <= N_MAX (4096) hard cap deterministically.
                if sentences.len() == stage_a3::N_MAX {
                    break 'para_loop;
                }
            }
        }

        let n = sentences.len();
        if n == 0 || b_eff == 0 {
            return SummarizeOutput {
                track_a: TrackAOutput {
                    summary_text: String::new(),
                    token_count: 0,
                    token_budget: b_eff,
                    selected_sentence_count: 0,
                },
                track_b: TrackBOutput::default(),
                audit: AuditOutput {
                    resource_manifest,
                    quality_telemetry: QualityTelemetry {
                        body_total_tokens,
                        input_sentence_count: n,
                        greedy_steps: 0,
                        hash_collisions: 0,
                        summary_nid_ppm: 0,
                        compression_ratio_ppm: 0,
                        unresolved_anaphora_count: 0,
                        trimmed_connectives: 0,
                        routed_plugin_id: route.plugin_id.to_owned(),
                        routed_type: route.family.as_str().to_owned(),
                    },
                    gate: GateResult {
                        verdict: GateVerdict::Reject,
                        reasons: vec![GateReason::EmptySummary],
                    },
                },
            };
        }

        // 2. Language-neutral 3-tier feature extraction (`LEX`, `MR` via SA-IS, `FACT`).
        let feature_bundle = extract_document_features(
            &self.config,
            &normalized_lang,
            &effective_title,
            &sentences,
            &closed_class.config.stopwords,
        );

        // 3. Hybrid block segmentation (explicit paragraphs + C2F-FAR fallback when 1 para and N >= 6).
        let feature_dfs: Vec<usize> = feature_bundle.catalog.iter().map(|f| f.df).collect();
        let (num_blocks, block_of) = assign_discourse_blocks(
            &raw_para_ids,
            &feature_bundle.sentence_feature_tf,
            &feature_dfs,
        );

        // 4. 3-Layer sorted CSR BM25+ graph & sprs-ldl convex Laplacian closed-form solve.
        let laplacian = solve_convex_laplacian(
            &self.config,
            n,
            num_blocks,
            &block_of,
            &feature_bundle,
            &[],
        )
        .expect("SPD matrix (I + lambda L) factorization must succeed");

        // 5. Static `WM = 6` working-memory lexical chains (`<= CHAINS_MAX`).
        let chains = build_static_lexical_chains(&self.config, n, &feature_bundle);

        // 6. Discourse antecedent parent closure links (`parent[i] = Some(i - 1)`).
        let discourse_plan = build_discourse_parents(&sentences, &closed_class.config);

        // D-19: Ensure any sentence whose true cost exceeded 512 (clamped to 512) cannot fit in budget.
        let a3_budget = if has_oversized {
            u64::from(b_eff).min(stage_a3::B_MAX - 1)
        } else {
            u64::from(b_eff).min(stage_a3::B_MAX)
        };

        // 7. Formally verified pure-integer Stage A3 selector.
        let a3_input = StageA3Input::try_new(
            n,
            num_blocks,
            a3_budget,
            costs,
            laplacian.quantized_scores.clone(),
            block_of.clone(),
            discourse_plan.parent.clone(),
            feature_bundle.stage_a3_facts,
            chains,
        )
        .expect("D-19 sanitized StageA3Input must satisfy all ValidInput bounds");

        let a3_result = stage_a3_run(&a3_input);

        // 8. Post-selection orphan connective trimming & closure-preserving `<= b_max` budget recovery.
        let post = postprocess_selected_discourse(
            &self.config,
            self.oracle.as_ref(),
            &effective_title,
            &sentences,
            &a3_result.selected_indices,
            &laplacian.quantized_scores,
            &discourse_plan,
            &closed_class.config,
            TITLE_SEP,
            SENT_JOINER,
        );

        let candidate_mr_phrases: Vec<String> = feature_bundle
            .maximal_repeats
            .into_iter()
            .map(|mr| mr.canonical_phrase)
            .collect();

        let mut doc_sentences = Vec::with_capacity(n);
        for (i, text) in post.updated_sentences.into_iter().enumerate() {
            let tok_count = if post.selected_indices.binary_search(&i).is_ok() {
                self.oracle.count_raw(&text)
            } else {
                raw_tok_counts[i]
            };
            let tokens = plugin.extract_lexical_tokens(&text);
            doc_sentences.push(DocSentence {
                sentence_index: i,
                block_id: block_of[i],
                text,
                token_count: tok_count,
                tokens,
            });
        }

        let title_tokens = plugin.extract_lexical_tokens(&effective_title);
        let doc_ir = EphemeralDocIR {
            title_view: TitleView {
                text: effective_title,
                token_count: c_title,
                tokens: title_tokens,
                truncated: title_truncated,
            },
            sentences: doc_sentences,
            doc_isf_counts: feature_bundle.doc_isf_counts,
            candidate_mr_phrases,
            exec_counters: ExecCounters {
                input_sentence_count: n,
                selected_sentence_count: post.selected_indices.len(),
                body_total_tokens,
                summary_token_count: post.assembled_token_count,
                token_budget: b_eff,
                greedy_steps: a3_result.greedy_steps,
                title_truncated,
                unresolved_anaphora_count: post.unresolved_anaphora_count,
                trimmed_connectives: post.trimmed_connectives,
            },
        };

        // 9. Cross ProjectionBarrier by consuming `doc_ir` by value.
        let projection = ProjectionBarrier::project(doc_ir, &post.selected_indices, SENT_JOINER)
            .expect("selected indices must lie within 0..n");

        let summary_text = projection.joined_summary_text(SENT_JOINER);
        let selected_sentence_count = projection.body_views.len();

        // 10. Isolated Track B execution (`SummaryProjection` only).
        let (track_b, quality_telemetry, gate) = evaluate_track_b(
            &projection,
            &self.config,
            &normalized_lang,
            &closed_class.config.stopwords,
            route.plugin_id,
            route.family.as_str(),
        );

        SummarizeOutput {
            track_a: TrackAOutput {
                summary_text,
                token_count: post.assembled_token_count,
                token_budget: b_eff,
                selected_sentence_count,
            },
            track_b,
            audit: AuditOutput {
                resource_manifest,
                quality_telemetry,
                gate,
            },
        }
    }

    /// Execute document-level parallel batch summarization via `rayon`, preserving input order.
    #[must_use]
    pub fn summarize_batch(&self, articles: &[ArticleInput]) -> Vec<SummarizeOutput> {
        articles.par_iter().map(|art| self.summarize(art)).collect()
    }
}

/// Type alias preserving compatibility with callers referencing `Phase0Pipeline`.
pub type Phase0Pipeline = Phase1Pipeline;

/// Serialize a [`SummarizeOutput`] into canonical compact JSON bytes for bit-identity hashing.
pub fn to_canonical_json(output: &SummarizeOutput) -> Result<String, serde_json::Error> {
    serde_json::to_string(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_repetitive_spam_article() -> ArticleInput {
        let mut sents = Vec::new();
        for idx in 1..=35 {
            sents.push(format!(
                "In 2026 central bank officials in Frankfurt announced fiscal policy measure {idx} targeting 3.5% inflation stability across European manufacturing sectors."
            ));
        }
        ArticleInput {
            title: "European Fiscal Stability Report 2026".to_owned(),
            body: sents.join(" "),
            lang: "eng".to_owned(),
        }
    }

    #[test]
    fn short_article_triggers_early_reject_input_too_short() {
        let pipeline = Phase1Pipeline::new(None, None, None).unwrap();
        let short = ArticleInput {
            title: "Short Stub".to_owned(),
            body: "Only ten words appear in this brief news dispatch today.".to_owned(),
            lang: "eng".to_owned(),
        };
        let out = pipeline.summarize(&short);
        assert_eq!(out.audit.gate.verdict, GateVerdict::Reject);
        assert_eq!(out.audit.gate.reasons, vec![GateReason::InputTooShort]);
        assert_eq!(out.track_a.selected_sentence_count, 0);
        assert!(out.track_b.sparse_terms.is_empty());
    }

    #[test]
    fn repetitive_copy_paste_article_rejects_high_repetition_spam() {
        let pipeline = Phase1Pipeline::new(None, None, None).unwrap();
        let spam = make_repetitive_spam_article();
        let out = pipeline.summarize(&spam);
        assert_eq!(out.audit.gate.verdict, GateVerdict::Reject);
        assert!(out
            .audit
            .gate
            .reasons
            .contains(&GateReason::HighRepetitionSpam));
    }

    #[test]
    fn single_and_rayon_batch_produce_bit_identical_canonical_json_on_phase0_fixtures() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let res_dir = repo_root.join("resources");
        let cfg_path = res_dir.join("default_pipeline.toml");
        let fixtures_path = repo_root.join("eval/fixtures/phase0_smoke.json");

        let pipeline = Phase1Pipeline::new(Some(&cfg_path), None, Some(&res_dir)).unwrap();
        let raw_json = fs::read_to_string(fixtures_path).expect("phase0_smoke.json must exist");
        let records: Vec<serde_json::Value> =
            serde_json::from_str(&raw_json).expect("fixtures JSON must parse");

        let batch_inputs: Vec<ArticleInput> = records
            .iter()
            .map(|item| ArticleInput {
                title: item["title"].as_str().unwrap().to_owned(),
                body: item["body"].as_str().unwrap().to_owned(),
                lang: item["lang"].as_str().unwrap().to_owned(),
            })
            .collect();

        let single_json: Vec<String> = batch_inputs
            .iter()
            .map(|a| to_canonical_json(&pipeline.summarize(a)).unwrap())
            .collect();
        let batch_outputs = pipeline.summarize_batch(&batch_inputs);
        let batch_json: Vec<String> = batch_outputs
            .iter()
            .map(|o| to_canonical_json(o).unwrap())
            .collect();

        assert_eq!(single_json, batch_json);

        let eng_out = &batch_outputs[0];
        let sentinel = records[0]["dropped_tail_sentinel"].as_str().unwrap();
        assert_eq!(eng_out.audit.gate.verdict, GateVerdict::Pass);
        assert!(eng_out.track_a.token_count <= 512);
        assert!(!eng_out.track_a.summary_text.contains(sentinel));
        assert!(eng_out
            .track_b
            .sparse_terms
            .iter()
            .all(|t| t.term != sentinel));
        assert!(eng_out
            .track_b
            .sparse_vector
            .indices
            .windows(2)
            .all(|w| w[0] < w[1]));
    }

    #[test]
    fn phase1_regression_fixtures_match_between_single_and_rayon_batch() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let res_dir = repo_root.join("resources");
        let cfg_path = res_dir.join("default_pipeline.toml");
        let fixtures_path = repo_root.join("eval/fixtures/phase1_regression.json");

        let pipeline = Phase1Pipeline::new(Some(&cfg_path), None, Some(&res_dir)).unwrap();
        let raw_json =
            fs::read_to_string(fixtures_path).expect("phase1_regression.json must exist");
        let records: Vec<serde_json::Value> =
            serde_json::from_str(&raw_json).expect("fixtures JSON must parse");
        assert_eq!(records.len(), 11);

        let batch_inputs: Vec<ArticleInput> = records
            .iter()
            .map(|item| ArticleInput {
                title: item["title"].as_str().unwrap().to_owned(),
                body: item["body"].as_str().unwrap().to_owned(),
                lang: item["lang"].as_str().unwrap().to_owned(),
            })
            .collect();

        let single_json: Vec<String> = batch_inputs
            .iter()
            .map(|a| to_canonical_json(&pipeline.summarize(a)).unwrap())
            .collect();
        let batch_outputs = pipeline.summarize_batch(&batch_inputs);
        let batch_json: Vec<String> = batch_outputs
            .iter()
            .map(|o| to_canonical_json(o).unwrap())
            .collect();

        assert_eq!(single_json, batch_json);
        for (record, out) in records.iter().zip(batch_outputs.iter()) {
            let expected = record["expected_verdict"].as_str().unwrap();
            assert_eq!(out.audit.gate.verdict.as_str(), expected);
        }
    }
}
