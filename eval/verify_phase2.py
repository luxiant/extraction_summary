#!/usr/bin/env python3
"""Phase 2 multilingual morphological segmentation, 60-language routing,
9-language discourse guard, Arabic orthography preservation, and bit-identity harness."""

from __future__ import annotations

import copy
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

ARABIC_DIACRITICS = set(
    [chr(cp) for cp in range(0x064B, 0x0660)]
    + ["\u0640", "\u0670"]
    + [chr(cp) for cp in range(0x06D6, 0x06EE)]
)
ARABIC_VARIANT_ALEFS = {"\u0622", "\u0623", "\u0625", "\u0671"}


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
    char_set: set[str] = {"\u2581", ".", ",", "-", "%", "$", "\u20ac", "\u20b9", "\u20bd", "/"}

    for item in fixtures:
        text = unicodedata.normalize("NFC", f"{item['title']} {item['body']}")
        for ch in text:
            if not ch.isspace():
                char_set.add(ch)
        for raw_chunk in text.split():
            cleaned = raw_chunk.strip(".,;:!?\"'()[]{}।॥؟،")
            if cleaned and len(cleaned) <= 24:
                is_unspaced = any(
                    ("\u3040" <= c <= "\u9fff") or ("\u0e00" <= c <= "\u0eff")
                    for c in cleaned
                )
                if not is_unspaced:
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


def strip_input_lang_meta(out: dict[str, Any]) -> dict[str, Any]:
    cloned = copy.deepcopy(out)
    cloned["audit"]["resource_manifest"].pop("input_lang", None)
    return cloned


def assert_phase2_fixture_invariants(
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
        "morph_dict_sha256",
    ):
        assert sha_key in manifest, f"[{fid}] missing manifest key {sha_key}"
        assert HEX64_RE.match(manifest[sha_key]), (
            f"[{fid}] invalid 64-char SHA-256 hex for {sha_key}: {manifest[sha_key]!r}"
        )

    if expected_tokenizer_sha256 is not None:
        assert manifest["tokenizer_artifact_sha256"] == expected_tokenizer_sha256

    assert manifest.get("sparse_hash_spec") == "sha256-be31-v1"
    assert manifest.get("input_lang") == fixture["lang"].strip().lower()
    assert manifest.get("routed_plugin_id") == fixture["expected_plugin_id"], (
        f"[{fid}] routed_plugin_id mismatch: {manifest.get('routed_plugin_id')} != {fixture['expected_plugin_id']}"
    )
    assert manifest.get("resolved_plugin") == fixture["expected_resolved_plugin"], (
        f"[{fid}] resolved_plugin mismatch: {manifest.get('resolved_plugin')} != {fixture['expected_resolved_plugin']}"
    )

    telemetry = out["audit"]["quality_telemetry"]
    assert telemetry["routed_type"] == fixture["expected_routed_type"], (
        f"[{fid}] routed_type mismatch: {telemetry['routed_type']} != {fixture['expected_routed_type']}"
    )
    assert telemetry["body_total_tokens"] >= 200, (
        f"[{fid}] fixture body_total_tokens ({telemetry['body_total_tokens']}) must be >= 200"
    )

    gate = out["audit"]["gate"]
    assert gate["verdict"] == fixture["expected_verdict"], (
        f"[{fid}] expected verdict {fixture['expected_verdict']}, got {gate}"
    )

    track_a = out["track_a"]
    track_b = out["track_b"]

    assert 0 < track_a["token_count"] <= 512, (
        f"[{fid}] token_count violated ceiling: {track_a['token_count']}"
    )
    assert track_a["selected_sentence_count"] >= 1
    assert len(track_a["summary_text"].strip()) > 0

    indices = track_b["sparse_vector"]["indices"]
    values = track_b["sparse_vector"]["values_ppm"]
    assert len(indices) == len(values) and len(indices) >= 3
    for i in range(len(indices)):
        assert 0 <= indices[i] <= 0x7FFF_FFFF
        assert 0 < values[i] <= 1_000_000
        if i > 0:
            assert indices[i - 1] < indices[i], f"[{fid}] non-ascending sparse index at {i}"

    assert track_b["sparse_terms"][0]["weight_ppm"] == 1_000_000

    # Strict SummaryScoped verification via `matched_surface` without Python re-normalization.
    scoped_nfc = unicodedata.normalize(
        "NFC", f"{fixture['title']}\n{track_a['summary_text']}"
    )
    emitted_terms: set[str] = set()
    for item in track_b["sparse_terms"]:
        term = item["term"]
        matched_surface = item["matched_surface"]
        assert isinstance(term, str) and len(term.strip()) > 0
        assert isinstance(matched_surface, str) and len(matched_surface.strip()) > 0
        assert matched_surface in scoped_nfc, (
            f"[{fid}] matched_surface {matched_surface!r} (term {term!r}) not in scoped_nfc"
        )
        assert item["index"] == encode_query_term(term, item["domain"])
        emitted_terms.add(term)

    # Function-word / particle filtering verification.
    for forbidden_func in fixture.get("forbidden_sparse_terms", []):
        assert forbidden_func not in emitted_terms, (
            f"[{fid}] function/particle noise {forbidden_func!r} leaked into sparse_terms"
        )

    slots = track_b["filter_slots"]
    for slot_key in ("quantities", "explicit_dates", "entity_anchors"):
        vals = slots[slot_key]
        assert vals == sorted(vals), f"[{fid}] {slot_key} not sorted"
        for v in vals:
            assert v in scoped_nfc, f"[{fid}] {slot_key} {v!r} not in scoped_nfc"

    for bad_noun in fixture.get("forbidden_single_german_nouns", []):
        assert bad_noun not in slots["entity_anchors"], (
            f"[{fid}] German single-noun guard failed for {bad_noun!r}"
        )

    # Arabic verbatim orthography preservation + normalized sparse_terms check.
    if fixture.get("verify_arabic_orthography_preservation"):
        summary_text = track_a["summary_text"]
        assert any(ch in ARABIC_DIACRITICS for ch in summary_text), (
            f"[{fid}] expected Arabic Tashkeel diacritics preserved verbatim in summary_text"
        )
        assert any(ch in ARABIC_VARIANT_ALEFS for ch in summary_text), (
            f"[{fid}] expected Arabic variant Alef forms preserved verbatim in summary_text"
        )
        for item in track_b["sparse_terms"]:
            term = item["term"]
            assert not any(ch in ARABIC_DIACRITICS for ch in term), (
                f"[{fid}] Arabic sparse_terms key {term!r} retained Tashkeel diacritics"
            )
            assert not any(ch in ARABIC_VARIANT_ALEFS for ch in term), (
                f"[{fid}] Arabic sparse_terms key {term!r} retained unnormalized Alef"
            )
        assert any(
            any(ch in ARABIC_DIACRITICS or ch in ARABIC_VARIANT_ALEFS for ch in item["matched_surface"])
            and item["matched_surface"] != item["term"]
            for item in track_b["sparse_terms"]
        ), f"[{fid}] expected vocalized matched_surface mapped to normalized Arabic term"

    # Discourse trimming & antecedent closure checks.
    if "expect_trimmed_connectives_min" in fixture:
        assert telemetry["trimmed_connectives"] >= fixture["expect_trimmed_connectives_min"], (
            f"[{fid}] expected trimmed_connectives >= {fixture['expect_trimmed_connectives_min']}, "
            f"got {telemetry['trimmed_connectives']}"
        )
    if "forbidden_untrimmed_prefix" in fixture:
        assert fixture["forbidden_untrimmed_prefix"] not in track_a["summary_text"], (
            f"[{fid}] orphan connective was not trimmed: {track_a['summary_text']}"
        )
    if "expect_closure_pair" in fixture:
        parent_text, child_text = fixture["expect_closure_pair"]
        if child_text in track_a["summary_text"]:
            assert parent_text in track_a["summary_text"], (
                f"[{fid}] dependent sentence selected without antecedent parent: "
                f"{track_a['summary_text']}"
            )

    sentinel = fixture.get("dropped_tail_sentinel")
    if sentinel:
        assert sentinel in fixture["body"]
        assert sentinel not in track_a["summary_text"]
        assert all(
            sentinel not in t["term"] and sentinel not in t["matched_surface"].lower()
            for t in track_b["sparse_terms"]
        )


def run_phase2_suite(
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

    by_id: dict[str, dict[str, Any]] = {}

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
        assert_phase2_fixture_invariants(fixture, s_out, expected_tokenizer_sha256)
        by_id[fid] = s_out

    # Verify macrolanguage alias equivalence (`zho` == `cmn`, `arb` == `ara` excluding `input_lang`).
    for fixture in fixtures:
        alias_target = fixture.get("alias_of")
        if alias_target:
            alias_out = by_id[fixture["id"]]
            base_out = by_id[alias_target]
            assert alias_out["audit"]["resource_manifest"]["input_lang"] != (
                base_out["audit"]["resource_manifest"]["input_lang"]
            )
            assert canonical_json_sha256(strip_input_lang_meta(alias_out)) == (
                canonical_json_sha256(strip_input_lang_meta(base_out))
            ), (
                f"macrolanguage alias output mismatch between {fixture['id']} "
                f"and {alias_target}"
            )


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    fixtures_path = repo_root / "eval" / "fixtures" / "phase2_multilingual.json"
    config_path = repo_root / "resources" / "default_pipeline.toml"
    resource_dir = repo_root / "resources"

    fixtures: list[dict[str, Any]] = json.loads(fixtures_path.read_text(encoding="utf-8"))
    assert len(fixtures) == 16, f"expected 16 Phase 2 fixtures, got {len(fixtures)}"

    # Confirm required language tag coverage across the 16 fixtures.
    langs_seen = {f["lang"] for f in fixtures}
    required_langs = {
        "eng",
        "cmn",
        "zho",
        "jpn",
        "spa",
        "ara",
        "arb",
        "rus",
        "fra",
        "deu",
        "hin",
        "tur",
        "vie",
        "tha",
        "yue",
        "swa",
    }
    assert langs_seen == required_langs, f"missing language coverage: {required_langs - langs_seen}"

    print(f"[verify_phase2] module loaded from: {extraction_summary.__file__}")

    # Pass 1: WhitespaceMockOracle across all 16 fixtures.
    mock_summarizer = NewsSummarizer(
        config_path=str(config_path),
        tokenizer_path=None,
        resource_dir=str(resource_dir),
    )
    run_phase2_suite(mock_summarizer, fixtures, expected_tokenizer_sha256=None)
    print(
        "[verify_phase2] PASS: 16 fixtures verified under WhitespaceMockOracle "
        "(9 core langs + zho==cmn & arb==ara equivalence + tur/vie/tha morpheme-seg:* routing + "
        "yue/swa fallback-zero-res + Arabic Tashkeel preservation + discourse closure/trimming + "
        "matched_surface SummaryScoped + single==batch SHA-256)"
    )

    # Pass 2: Synthetic XLM-RoBERTa Unigram `HfTokenCostOracle` across all 16 fixtures.
    tok_bytes = build_synthetic_xlmr_unigram_tokenizer_json(fixtures)
    expected_tok_sha = hashlib.sha256(tok_bytes).hexdigest()

    with tempfile.NamedTemporaryFile(
        prefix="phase2_xlmr_unigram_", suffix=".json", delete=True
    ) as tmp_tok:
        tmp_tok.write(tok_bytes)
        tmp_tok.flush()

        hf_summarizer = NewsSummarizer(
            config_path=str(config_path),
            tokenizer_path=tmp_tok.name,
            resource_dir=str(resource_dir),
        )
        run_phase2_suite(
            hf_summarizer,
            fixtures,
            expected_tokenizer_sha256=expected_tok_sha,
        )

    print(
        f"[verify_phase2] PASS: 16 fixtures verified End-to-End under HfTokenCostOracle "
        f"(Unigram tokenizer_artifact_sha256={expected_tok_sha[:16]}..., budget <= 512, single==batch SHA-256)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
