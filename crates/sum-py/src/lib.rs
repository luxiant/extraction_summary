#![deny(unsafe_code)]

//! PyO3 Python bindings (`extraction_summary`) exposing `NewsSummarizer` and `encode_query_term`.

pub mod pipeline;

use std::path::Path;

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use sum_core::hash::encode_sparse_index;
use sum_core::types::{ArticleInput, SparseDomain, SummarizeOutput};

use crate::pipeline::Phase1Pipeline;

fn output_to_pydict<'py>(py: Python<'py>, out: &SummarizeOutput) -> PyResult<Bound<'py, PyDict>> {
    let root = PyDict::new(py);

    // track_a
    let track_a = PyDict::new(py);
    track_a.set_item("summary_text", &out.track_a.summary_text)?;
    track_a.set_item("token_count", out.track_a.token_count)?;
    track_a.set_item("token_budget", out.track_a.token_budget)?;
    track_a.set_item(
        "selected_sentence_count",
        out.track_a.selected_sentence_count,
    )?;
    root.set_item("track_a", track_a)?;

    // track_b
    let track_b = PyDict::new(py);
    let terms_list = PyList::empty(py);
    for t in &out.track_b.sparse_terms {
        let td = PyDict::new(py);
        td.set_item("term", &t.term)?;
        td.set_item("matched_surface", &t.matched_surface)?;
        td.set_item("domain", t.domain.as_str())?;
        td.set_item("index", t.index)?;
        td.set_item("weight_ppm", t.weight_ppm)?;
        terms_list.append(td)?;
    }
    track_b.set_item("sparse_terms", terms_list)?;

    let sv = PyDict::new(py);
    sv.set_item("indices", &out.track_b.sparse_vector.indices)?;
    sv.set_item("values_ppm", &out.track_b.sparse_vector.values_ppm)?;
    track_b.set_item("sparse_vector", sv)?;

    track_b.set_item("concept_ids", &out.track_b.concept_ids)?;

    let slots = PyDict::new(py);
    slots.set_item("quantities", &out.track_b.filter_slots.quantities)?;
    slots.set_item("explicit_dates", &out.track_b.filter_slots.explicit_dates)?;
    slots.set_item("entity_anchors", &out.track_b.filter_slots.entity_anchors)?;
    track_b.set_item("filter_slots", slots)?;
    root.set_item("track_b", track_b)?;

    // audit
    let audit = PyDict::new(py);
    let manifest = PyDict::new(py);
    for (k, v) in &out.audit.resource_manifest {
        manifest.set_item(k, v)?;
    }
    audit.set_item("resource_manifest", manifest)?;

    let telemetry = PyDict::new(py);
    telemetry.set_item(
        "body_total_tokens",
        out.audit.quality_telemetry.body_total_tokens,
    )?;
    telemetry.set_item(
        "input_sentence_count",
        out.audit.quality_telemetry.input_sentence_count,
    )?;
    telemetry.set_item("greedy_steps", out.audit.quality_telemetry.greedy_steps)?;
    telemetry.set_item(
        "hash_collisions",
        out.audit.quality_telemetry.hash_collisions,
    )?;
    telemetry.set_item(
        "summary_nid_ppm",
        out.audit.quality_telemetry.summary_nid_ppm,
    )?;
    telemetry.set_item(
        "compression_ratio_ppm",
        out.audit.quality_telemetry.compression_ratio_ppm,
    )?;
    telemetry.set_item(
        "unresolved_anaphora_count",
        out.audit.quality_telemetry.unresolved_anaphora_count,
    )?;
    telemetry.set_item(
        "trimmed_connectives",
        out.audit.quality_telemetry.trimmed_connectives,
    )?;
    telemetry.set_item(
        "routed_plugin_id",
        &out.audit.quality_telemetry.routed_plugin_id,
    )?;
    telemetry.set_item("routed_type", &out.audit.quality_telemetry.routed_type)?;
    audit.set_item("quality_telemetry", telemetry)?;

    let gate = PyDict::new(py);
    gate.set_item("verdict", out.audit.gate.verdict.as_str())?;
    let reasons: Vec<&str> = out
        .audit
        .gate
        .reasons
        .iter()
        .map(|r| r.as_str())
        .collect();
    gate.set_item("reasons", reasons)?;
    audit.set_item("gate", gate)?;

    root.set_item("audit", audit)?;
    Ok(root)
}

fn extract_required_str(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<String> {
    let Some(item) = dict.get_item(key)? else {
        return Err(PyKeyError::new_err(format!(
            "article dict missing required key '{key}'"
        )));
    };
    item.extract::<String>().map_err(|_| {
        PyTypeError::new_err(format!(
            "article dict key '{key}' must be a str"
        ))
    })
}

/// Deterministic non-ML multilingual news summarizer bound to Python via PyO3.
#[pyclass]
pub struct NewsSummarizer {
    inner: Phase1Pipeline,
}

#[pymethods]
impl NewsSummarizer {
    /// Construct a `NewsSummarizer`.
    ///
    /// When `tokenizer_path` is `None`, falls back to the deterministic `WhitespaceMockOracle`
    /// for offline smoke verification. When `concept_index_path` is `None`, runs without static
    /// concept disambiguation (`omw_db_sha256 = "none"`, `concept_ids = []`).
    #[new]
    #[pyo3(signature = (config_path=None, tokenizer_path=None, resource_dir=None, concept_index_path=None, thesaurus_path=None))]
    pub fn new(
        config_path: Option<&str>,
        tokenizer_path: Option<&str>,
        resource_dir: Option<&str>,
        concept_index_path: Option<&str>,
        thesaurus_path: Option<&str>,
    ) -> PyResult<Self> {
        let inner = Phase1Pipeline::with_concepts(
            config_path.map(Path::new),
            tokenizer_path.map(Path::new),
            resource_dir.map(Path::new),
            concept_index_path.map(Path::new),
            thesaurus_path.map(Path::new),
        )
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(Self { inner })
    }

    /// Summarize a single article after releasing the Python GIL.
    pub fn summarize<'py>(
        &self,
        py: Python<'py>,
        title: &str,
        body: &str,
        lang: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let input = ArticleInput {
            title: title.to_owned(),
            body: body.to_owned(),
            lang: lang.to_owned(),
        };
        let output = py.detach(|| self.inner.summarize(&input));
        output_to_pydict(py, &output)
    }

    /// Summarize a batch of article dicts (`[{"title": ..., "body": ..., "lang": ...}]`)
    /// in parallel across documents via `rayon` with the Python GIL released.
    pub fn summarize_batch<'py>(
        &self,
        py: Python<'py>,
        articles: &Bound<'py, PyList>,
    ) -> PyResult<Bound<'py, PyList>> {
        let mut inputs = Vec::with_capacity(articles.len());
        for item in articles.iter() {
            let dict = item
                .cast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("each element in articles must be a dict"))?;
            let title = extract_required_str(dict, "title")?;
            let body = extract_required_str(dict, "body")?;
            let lang = extract_required_str(dict, "lang")?;
            inputs.push(ArticleInput { title, body, lang });
        }

        let outputs = py.detach(|| self.inner.summarize_batch(&inputs));

        let out_list = PyList::empty(py);
        for out in &outputs {
            out_list.append(output_to_pydict(py, out)?)?;
        }
        Ok(out_list)
    }
}

/// Encode a query term into its `sha256-be31-v1` 31-bit sparse feature index.
#[pyfunction]
#[pyo3(signature = (term, domain="lex"))]
pub fn encode_query_term(term: &str, domain: &str) -> PyResult<u32> {
    let parsed_domain: SparseDomain = domain
        .parse()
        .map_err(|err: sum_core::types::ParseSparseDomainError| {
            PyValueError::new_err(err.to_string())
        })?;
    Ok(encode_sparse_index(term, parsed_domain))
}

/// Python extension module `extraction_summary`.
#[pymodule]
mod extraction_summary {
    #[pymodule_export]
    use super::encode_query_term;
    #[pymodule_export]
    use super::NewsSummarizer;
}
