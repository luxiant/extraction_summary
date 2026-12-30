#!/usr/bin/env python3
"""Phase 1 deterministic language-neutral zero-resource MVP regression harness."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import extraction_summary
from extraction_summary import NewsSummarizer, encode_query_term

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_synthetic_xlmr_unigram_tokenizer_json(fixtures: list[dict[str, Any]]) -> bytes:
    """Build a deterministic pure-JSON XLM-RoBERTa-style Unigram tokenizer artifact
    covering all scripts in `fixtures` for end-to-end `HfTokenCostOracle` testing."""
    word_set: set[str] = set()
    char_set: set[str] = {"\u2581", ".", ",", "-", "%", "$", "\u20ac", "\u20b9", "/"}

    for item in fixtures:
        text = unicodedata.normalize("NFC", f"{item['title']} {item['body']}")
        for ch in text:
            if not ch.isspace():
                char_set.add(ch)
        for raw_chunk in text.split():
            cleaned = raw_chunk.strip(".,;:!?\"'()[]{}।॥؟")
            if cleaned and len(cleaned) <= 24:
                # Keep space-prefixed whole words for alphabetic/abugida scripts so
                # token density closely tracks subword tokenizers without splitting into pure chars.
                if not any("\u3040" <= c <= "\u9fff" for c in cleaned):
                    word_set.add("\u2581" + cleaned)

    vocab: list[list[Any]] = [
        ["<s>", 0.0],
        ["<pad>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
    ]
    seen_pieces = {"<s>", "<pad>", "</s>", "<unk>"}

    for word_piece in sorted(word_set):
        if word_piece not in seen_pieces:
            vocab.append([word_piece, -2.5])
            seen_pieces.add(word_piece)

    for ch in sorted(char_set):
        if ch not in seen_pieces:
            vocab.append([ch, -6.0])
            seen_pieces.add(ch)
        pref = "\u2581" + ch
        if pref not in seen_pieces:
            vocab.append([pref, -5.5])
            seen_pieces.add(pref)

    tokenizer_obj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "<s>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 1,
                "content": "<pad>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 2,
                "content": "</s>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 3,
                "content": "<unk>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "prepend_scheme": "always",
            "split": True,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]},
                "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
            },
        },
        "decoder": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "prepend_scheme": "always",
            "split": True,
        },
        "model": {
            "type": "Unigram",
            "unk_id": 3,
            "vocab": vocab,
            "byte_fallback": False,
        },
    }
    return json.dumps(tokenizer_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")


def assert_output_invariants(
    fixture: dict[str, Any],
    out: dict[str, Any],
    expected_tokenizer_sha256: str | None = None,
) -> None:
    fid = fixture["id"]
    manifest = out["audit"]["resource_manifest"]
    for sha_key in (
        "pipeline_config_sha256",
        "tokenizer_artifact_sha256",
        "closed_class_toml_sha256",
    ):
        assert sha_key in manifest, f"[{fid}] missing manifest key {sha_key}"
        assert HEX64_RE.match(manifest[sha_key]), f"[{fid}] bad hex in {sha_key}"

    if expected_tokenizer_sha256 is not None:
        assert manifest["tokenizer_artifact_sha256"] == expected_tokenizer_sha256, (
            f"[{fid}] tokenizer_artifact_sha256 mismatch: "
            f"{manifest['tokenizer_artifact_sha256']} != {expected_tokenizer_sha256}"
        )

    assert manifest.get("sparse_hash_spec") == "sha256-be31-v1"
    assert manifest.get("routed_plugin_id") == fixture["expected_plugin_id"]

    telemetry = out["audit"]["quality_telemetry"]
    assert telemetry["routed_type"] == fixture["expected_routed_type"]

    gate = out["audit"]["gate"]
    assert gate["verdict"] == fixture["expected_verdict"], (
        f"[{fid}] expected verdict {fixture['expected_verdict']}, got {gate}"
    )
    if "expected_reasons" in fixture:
        assert gate["reasons"] == fixture["expected_reasons"], (
            f"[{fid}] expected gate reasons {fixture['expected_reasons']}, got {gate['reasons']}"
        )

    if fixture["expected_verdict"] == "REJECT":
        assert out["track_a"]["summary_text"] == ""
        assert out["track_a"]["token_count"] == 0
        assert out["track_a"]["selected_sentence_count"] == 0
        assert out["track_b"]["sparse_terms"] == []
        assert out["track_b"]["sparse_vector"]["indices"] == []
        assert telemetry["input_sentence_count"] == 0
        assert telemetry["greedy_steps"] == 0
        return

    track_a = out["track_a"]
    track_b = out["track_b"]

    assert 0 < track_a["token_count"] <= 512, (
        f"[{fid}] token_count violated ceiling: {track_a['token_count']}"
    )
    assert track_a["selected_sentence_count"] >= 1
    assert len(track_a["summary_text"].strip()) > 0
    assert 0 < telemetry["compression_ratio_ppm"] <= 1_000_000
    assert 0 <= telemetry["summary_nid_ppm"] <= 750_000

    indices = track_b["sparse_vector"]["indices"]
    values = track_b["sparse_vector"]["values_ppm"]
    assert len(indices) == len(values) and len(indices) >= 3
    for i in range(len(indices)):
        assert 0 <= indices[i] <= 0x7FFF_FFFF
        assert 0 < values[i] <= 1_000_000
        if i > 0:
            assert indices[i - 1] < indices[i], f"[{fid}] non-ascending sparse index at {i}"

    # Top term must normalize to 1_000_000 ppm.
    assert track_b["sparse_terms"][0]["weight_ppm"] == 1_000_000

    # SummaryScoped positive & negative inclusion checks.
    scoped_nfc = unicodedata.normalize(
        "NFC", f"{fixture['title']}\n{track_a['summary_text']}"
    )

    for term_entry in track_b["sparse_terms"]:
        term = term_entry["term"]
        matched_surface = term_entry["matched_surface"]
        assert isinstance(term, str) and len(term.strip()) > 0, (
            f"[{fid}] sparse term must be non-empty: {term_entry!r}"
        )
        assert isinstance(matched_surface, str) and len(matched_surface.strip()) > 0, (
            f"[{fid}] sparse matched_surface must be non-empty: {term_entry!r}"
        )
        assert matched_surface in scoped_nfc, (
            f"[{fid}] sparse matched_surface {matched_surface!r} (term {term!r}) "
            "not found in SummaryScoped NFC text"
        )
        assert term_entry["index"] == encode_query_term(term, term_entry["domain"])

    slots = track_b["filter_slots"]
    for slot_key in ("quantities", "explicit_dates", "entity_anchors"):
        vals = slots[slot_key]
        assert vals == sorted(vals), f"[{fid}] {slot_key} not lexicographically sorted: {vals}"
        for v in vals:
            assert v in scoped_nfc, (
                f"[{fid}] {slot_key} entry {v!r} not in SummaryScoped surface text"
            )

    if fixture.get("expect_quantities"):
        assert len(slots["quantities"]) >= 1, f"[{fid}] expected extracted quantities"
    if fixture.get("expect_dates"):
        assert len(slots["explicit_dates"]) >= 1, f"[{fid}] expected extracted explicit_dates"
    if fixture.get("expect_entities"):
        assert len(slots["entity_anchors"]) >= 1, f"[{fid}] expected extracted entity_anchors"

    if "forbidden_single_german_nouns" in fixture:
        for bad_noun in fixture["forbidden_single_german_nouns"]:
            assert bad_noun not in slots["entity_anchors"], (
                f"[{fid}] German capitalization guard failed on single noun {bad_noun!r}: "
                f"{slots['entity_anchors']}"
            )

    if fixture.get("verify_monolithic_c2f_far"):
        assert "\n\n" not in fixture["body"]
        lower_sum = track_a["summary_text"].lower()
        covered_clusters = sum(
            1 for kw in fixture["cluster_keywords"] if kw.lower() in lower_sum
        )
        assert covered_clusters >= 2, (
            f"[{fid}] C2F-FAR + StageA3 diversity should cover >= 2 topical clusters, "
            f"got {covered_clusters}"
        )

    if "expect_trimmed_connectives_min" in fixture:
        assert telemetry["trimmed_connectives"] >= fixture["expect_trimmed_connectives_min"], (
            f"[{fid}] expected trimmed_connectives >= {fixture['expect_trimmed_connectives_min']}, "
            f"got {telemetry['trimmed_connectives']}"
        )
    if "forbidden_untrimmed_prefix" in fixture:
        assert fixture["forbidden_untrimmed_prefix"] not in track_a["summary_text"], (
            f"[{fid}] orphan connective was not trimmed from summary_text: "
            f"{track_a['summary_text']}"
        )
    if "expect_closure_pair" in fixture:
        parent_text, child_text = fixture["expect_closure_pair"]
        if child_text in track_a["summary_text"]:
            assert parent_text in track_a["summary_text"], (
                f"[{fid}] anaphoric child selected without its trimmed parent sentence: "
                f"{track_a['summary_text']}"
            )

    if "expect_unresolved_anaphora" in fixture:
        assert telemetry["unresolved_anaphora_count"] == fixture["expect_unresolved_anaphora"]

    sentinel = fixture.get("dropped_tail_sentinel")
    if sentinel:
        assert sentinel in fixture["body"]
        assert sentinel not in track_a["summary_text"]
        assert all(
            sentinel not in t["term"] and sentinel not in t["matched_surface"].lower()
            for t in track_b["sparse_terms"]
        )


def run_suite_with_summarizer(
    summarizer: NewsSummarizer,
    fixtures: list[dict[str, Any]],
    expected_tokenizer_sha256: str | None = None,
) -> None:
    single_outputs = [
        summarizer.summarize(f["title"], f["body"], f["lang"]) for f in fixtures
    ]
    batch_payload = [
        {"title": f["title"], "body": f["body"], "lang": f["lang"]} for f in fixtures
    ]
    batch_outputs_1 = summarizer.summarize_batch(batch_payload)
    batch_outputs_2 = summarizer.summarize_batch(batch_payload)

    for idx, (fixture, s_out, b_out1, b_out2) in enumerate(
        zip(fixtures, single_outputs, batch_outputs_1, batch_outputs_2)
    ):
        fid = fixture["id"]
        hs = canonical_json_sha256(s_out)
        hb1 = canonical_json_sha256(b_out1)
        hb2 = canonical_json_sha256(b_out2)
        assert hs == hb1 == hb2, (
            f"[{fid}] single vs. rayon batch SHA-256 mismatch at {idx}: "
            f"{hs} vs {hb1} vs {hb2}"
        )
        assert_output_invariants(fixture, s_out, expected_tokenizer_sha256)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    fixtures_path = repo_root / "eval" / "fixtures" / "phase1_regression.json"
    config_path = repo_root / "resources" / "default_pipeline.toml"
    resource_dir = repo_root / "resources"

    fixtures: list[dict[str, Any]] = json.loads(fixtures_path.read_text(encoding="utf-8"))
    assert len(fixtures) == 11, f"expected 11 Phase 1 fixtures, got {len(fixtures)}"

    print(f"[verify_phase1] module loaded from: {extraction_summary.__file__}")

    # Pass 1: Offline WhitespaceMockOracle verification across all 11 fixtures.
    mock_summarizer = NewsSummarizer(
        config_path=str(config_path),
        tokenizer_path=None,
        resource_dir=str(resource_dir),
    )
    run_suite_with_summarizer(mock_summarizer, fixtures, expected_tokenizer_sha256=None)
    print(
        "[verify_phase1] PASS: 11 fixtures verified under WhitespaceMockOracle "
        "(Wave 1 x5, deu noun guard, swa fallback, C2F-FAR monolithic, discourse closure+trimming, "
        "unresolved root anaphora flag, <200-token early REJECT, single==batch SHA-256)"
    )

    # Pass 2: Synthetic XLM-RoBERTa Unigram `tokenizer.json` via `HfTokenCostOracle`.
    tok_bytes = build_synthetic_xlmr_unigram_tokenizer_json(fixtures)
    expected_tok_sha = hashlib.sha256(tok_bytes).hexdigest()

    with tempfile.NamedTemporaryFile(
        prefix="phase1_xlmr_unigram_", suffix=".json", delete=True
    ) as tmp_tok:
        tmp_tok.write(tok_bytes)
        tmp_tok.flush()

        hf_summarizer = NewsSummarizer(
            config_path=str(config_path),
            tokenizer_path=tmp_tok.name,
            resource_dir=str(resource_dir),
        )
        run_suite_with_summarizer(
            hf_summarizer,
            fixtures,
            expected_tokenizer_sha256=expected_tok_sha,
        )

    print(
        f"[verify_phase1] PASS: 11 fixtures verified End-to-End under HfTokenCostOracle "
        f"(Unigram tokenizer_artifact_sha256={expected_tok_sha[:16]}..., budget <= 512, single==batch SHA-256)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
