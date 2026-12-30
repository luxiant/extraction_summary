#!/usr/bin/env python3
"""Phase 0 deterministic verification and regression harness."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import extraction_summary
from extraction_summary import NewsSummarizer, encode_query_term

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

GOLDEN_SPARSE_VECTORS: list[tuple[str, str, int]] = [
    ("inflation", "lex", 409166257),
    ("caf\u00e9", "lex", 509889091),
    ("cafe\u0301", "lex", 509889091),
    ("00012345", "cili", 346542360),
    ("経済対策", "lex", 2018201424),
    ("الاستثمار", "lex", 1573593486),
    ("निवेश", "lex", 2034778207),
]


def reference_encode_sparse_index(term: str, domain: str) -> int:
    if domain not in ("lex", "cili"):
        raise ValueError(f"unsupported domain: {domain}")
    normalized = unicodedata.normalize("NFC", term)
    payload = f"{domain}:{normalized}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    be32 = int.from_bytes(digest[:4], byteorder="big", signed=False)
    return be32 & 0x7FFF_FFFF


def canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_golden_sparse_hashes() -> None:
    for term, domain, expected_golden in GOLDEN_SPARSE_VECTORS:
        ref_val = reference_encode_sparse_index(term, domain)
        rust_val = encode_query_term(term, domain)
        assert ref_val == expected_golden, (
            f"golden table mismatch for ({term!r}, {domain!r}): "
            f"ref={ref_val}, golden={expected_golden}"
        )
        assert rust_val == expected_golden, (
            f"encode_query_term({term!r}, {domain!r}) returned {rust_val}, "
            f"expected golden SHA-256 vector {expected_golden}"
        )
        assert 0 <= rust_val <= 0x7FFF_FFFF, f"index out of 31-bit range: {rust_val}"

    # Verify NFC equivalence and domain separation explicitly.
    assert encode_query_term("caf\u00e9", "lex") == encode_query_term("cafe\u0301", "lex")
    assert encode_query_term("inflation", "lex") != encode_query_term("inflation", "cili")


def verify_phase0_fixtures(repo_root: Path) -> None:
    fixtures_path = repo_root / "eval" / "fixtures" / "phase0_smoke.json"
    config_path = repo_root / "resources" / "default_pipeline.toml"
    resource_dir = repo_root / "resources"

    fixtures: list[dict[str, Any]] = json.loads(fixtures_path.read_text(encoding="utf-8"))
    assert len(fixtures) >= 7, "expected Wave 1 (5) + Type 0 fallback (1) + short stub (1)"

    summarizer = NewsSummarizer(
        config_path=str(config_path),
        tokenizer_path=None,
        resource_dir=str(resource_dir),
    )

    single_results: list[dict[str, Any]] = []
    for item in fixtures:
        res = summarizer.summarize(item["title"], item["body"], item["lang"])
        single_results.append(res)

    batch_payload = [
        {"title": item["title"], "body": item["body"], "lang": item["lang"]}
        for item in fixtures
    ]
    batch_results_run1 = summarizer.summarize_batch(batch_payload)
    batch_results_run2 = summarizer.summarize_batch(batch_payload)

    assert len(single_results) == len(batch_results_run1) == len(batch_results_run2)

    for idx, (fixture, single_out, batch_out1, batch_out2) in enumerate(
        zip(fixtures, single_results, batch_results_run1, batch_results_run2)
    ):
        fid = fixture["id"]
        h_single = canonical_json_sha256(single_out)
        h_batch1 = canonical_json_sha256(batch_out1)
        h_batch2 = canonical_json_sha256(batch_out2)
        assert h_single == h_batch1 == h_batch2, (
            f"[{fid}] bit-identity mismatch at index {idx}: "
            f"single={h_single}, batch1={h_batch1}, batch2={h_batch2}"
        )

        # Resource manifest checks across all fixtures (accepted and rejected alike).
        manifest = single_out["audit"]["resource_manifest"]
        for sha_key in (
            "pipeline_config_sha256",
            "tokenizer_artifact_sha256",
            "closed_class_toml_sha256",
        ):
            assert sha_key in manifest, f"[{fid}] missing manifest key {sha_key}"
            assert HEX64_RE.match(manifest[sha_key]), (
                f"[{fid}] invalid SHA-256 hex for {sha_key}: {manifest[sha_key]!r}"
            )
        assert manifest.get("sparse_hash_spec") == "sha256-be31-v1"
        assert manifest.get("routed_plugin_id") == fixture["expected_plugin_id"]
        assert (
            single_out["audit"]["quality_telemetry"]["routed_type"]
            == fixture["expected_routed_type"]
        )

        gate = single_out["audit"]["gate"]
        assert gate["verdict"] == fixture["expected_verdict"], (
            f"[{fid}] expected verdict {fixture['expected_verdict']}, got {gate}"
        )

        if fixture["expected_verdict"] == "REJECT":
            assert gate["reasons"] == fixture["expected_reasons"], (
                f"[{fid}] unexpected reject reasons: {gate['reasons']}"
            )
            assert single_out["track_a"]["summary_text"] == ""
            assert single_out["track_a"]["token_count"] == 0
            assert single_out["track_a"]["selected_sentence_count"] == 0
            assert single_out["track_b"]["sparse_terms"] == []
            assert single_out["track_b"]["sparse_vector"]["indices"] == []
            assert single_out["audit"]["quality_telemetry"]["input_sentence_count"] == 0
            assert single_out["audit"]["quality_telemetry"]["greedy_steps"] == 0
        else:
            track_a = single_out["track_a"]
            track_b = single_out["track_b"]

            assert 0 < track_a["token_count"] <= 512, (
                f"[{fid}] token_count out of range: {track_a['token_count']}"
            )
            assert track_a["selected_sentence_count"] >= 1
            assert len(track_a["summary_text"].strip()) > 0

            indices = track_b["sparse_vector"]["indices"]
            values = track_b["sparse_vector"]["values_ppm"]
            assert len(indices) == len(values)
            assert len(indices) >= 3, f"[{fid}] expected at least 3 sparse vector entries"
            for pos in range(len(indices)):
                assert 0 <= indices[pos] <= 0x7FFF_FFFF
                assert values[pos] > 0
                if pos > 0:
                    assert indices[pos - 1] < indices[pos], (
                        f"[{fid}] sparse_vector.indices not strictly ascending at {pos}"
                    )

            # SummaryScoped inclusion checks (positive and negative).
            scoped_nfc = unicodedata.normalize(
                "NFC", f"{fixture['title']}\n{track_a['summary_text']}"
            )

            for term_entry in track_b["sparse_terms"]:
                term = term_entry["term"]
                matched_surface = term_entry["matched_surface"]
                assert isinstance(term, str) and len(term.strip()) > 0, (
                    f"[{fid}] Track B term must be non-empty: {term_entry!r}"
                )
                assert isinstance(matched_surface, str) and len(matched_surface.strip()) > 0, (
                    f"[{fid}] Track B matched_surface must be non-empty: {term_entry!r}"
                )
                assert matched_surface in scoped_nfc, (
                    f"[{fid}] Track B matched_surface {matched_surface!r} (term {term!r}) "
                    "leaked outside SummaryScoped NFC projection"
                )
                assert term_entry["index"] == encode_query_term(term, term_entry["domain"])

            for slot_key in ("quantities", "explicit_dates", "entity_anchors"):
                for slot_val in track_b["filter_slots"][slot_key]:
                    assert slot_val in scoped_nfc, (
                        f"[{fid}] filter_slot {slot_key} value {slot_val!r} "
                        "not present in SummaryScoped surface text"
                    )

            sentinel = fixture.get("dropped_tail_sentinel")
            if sentinel:
                assert sentinel in fixture["body"]
                assert sentinel not in track_a["summary_text"], (
                    f"[{fid}] tail sentinel should have been excluded by token budget"
                )
                leaked_terms = [
                    t["term"]
                    for t in track_b["sparse_terms"]
                    if sentinel in t["term"] or sentinel in t["matched_surface"].lower()
                ]
                assert not leaked_terms, (
                    f"[{fid}] dropped tail sentinel leaked across ProjectionBarrier: {leaked_terms}"
                )


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    print(f"[verify_phase0] module loaded from: {extraction_summary.__file__}")
    verify_golden_sparse_hashes()
    print("[verify_phase0] PASS: encode_query_term golden SHA-256 vectors verified")
    verify_phase0_fixtures(repo_root)
    print(
        "[verify_phase0] PASS: 7 fixtures verified (single vs. rayon batch SHA-256 100% match, "
        "early <200-token REJECT, budget <=512, ascending sparse indices, SummaryScoped barrier)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
