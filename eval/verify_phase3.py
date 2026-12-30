#!/usr/bin/env python3
"""Phase 3 deterministic verification harness covering:
1. Multi-source offline concept compiler (`tools/build_concept_index.py`) determinism
   across `--mini-json`, synthetic `--cygnet-sqlite`, synthetic `--wn-lmf`,
   synthetic `--iwn-dir` + `--iwn-en-map`, and `--thesaurus-toml`, plus top-level
   abstract root pruning (`entity`, `abstraction`, depth < 3).
2. Monosemous-anchor 1–2 hop deterministic WSD divergence on polysemous `bank`
   (financial `100120` vs. riverbank `200120`).
3. Cross-checked lightweight lemmatizer (`eng`, `spa`, `fra`, `deu`, `rus`) and
   synonym / 1–2 hop ontology graph diffusion across all 9 core languages.
4. Hindi IndoWordNet `500_000_000..=999_999_999` band & uncovered language (`doi`, `swa`)
   lossless zero-concept fallback.
5. `ProjectionBarrier` `SummaryScoped` concept isolation (dropped-sentence concepts
   `300998`/`300999` never leak) and `include_cili_in_sparse_vector = true` ascending
   `"cili:<decimal>"` projection.
6. 100% single vs. `rayon` batch canonical JSON SHA-256 bit-identity under both
   `WhitespaceMockOracle` and synthetic XLM-RoBERTa Unigram `HfTokenCostOracle`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from typing import Any
import unicodedata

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


def load_compiler_module(repo_root: Path):
    script_path = repo_root / "tools" / "build_concept_index.py"
    spec = importlib.util.spec_from_file_location("build_concept_index", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_synthetic_xlmr_unigram_tokenizer_json(fixtures: list[dict[str, Any]]) -> bytes:
    """Build a deterministic pure-JSON XLM-RoBERTa-style Unigram tokenizer artifact
    covering all scripts in `fixtures` for `HfTokenCostOracle` verification."""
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


def verify_compiler_adapters_and_pruning(repo_root: Path, tmp_dir: Path, compiler) -> Path:
    """Verify deterministic compilation and abstract root pruning across all 5 adapters."""
    mini_json = repo_root / "resources" / "concepts" / "phase3_mini_concepts.json"
    thesaurus_toml = repo_root / "resources" / "concepts" / "phase3_thesaurus_sample.toml"

    # 1. `--mini-json` two-run bit-identity + top-level abstract root pruning (`depth < 3`).
    mini_bin_1 = tmp_dir / "mini_1.bin"
    mini_bin_2 = tmp_dir / "mini_2.bin"
    stats_1 = tmp_dir / "mini_stats_1.json"

    assert compiler.main(["--quiet", "--mini-json", str(mini_json), "-o", str(mini_bin_1), "--stats-json", str(stats_1)]) == 0
    assert compiler.main(["--quiet", "--mini-json", str(mini_json), "-o", str(mini_bin_2)]) == 0
    assert mini_bin_1.read_bytes() == mini_bin_2.read_bytes(), "mini-json build must be 100% bit-identical"

    mini_stats = json.loads(stats_1.read_text(encoding="utf-8"))
    assert mini_stats["pruned_concept_count"] == 7, (
        f"expected 7 abstract roots (depth < 3) pruned, got {mini_stats['pruned_concept_count']}"
    )
    assert set(mini_stats["per_language_lemma_counts"].keys()) == {
        "ara",
        "cmn",
        "deu",
        "eng",
        "fra",
        "hin",
        "jpn",
        "rus",
        "spa",
    }

    # 2. Synthetic Cygnet Schema v3 SQLite adapter (`--cygnet-sqlite`).
    cyg_db = tmp_dir / "synthetic_cygnet.db"
    conn = sqlite3.connect(cyg_db)
    conn.executescript(
        """
        CREATE TABLE languages (rowid INTEGER PRIMARY KEY, code TEXT NOT NULL, name TEXT);
        CREATE TABLE concepts (rowid INTEGER PRIMARY KEY, id TEXT NOT NULL, ili TEXT);
        CREATE TABLE lexemes (rowid INTEGER PRIMARY KEY, id TEXT NOT NULL, language_rowid INTEGER NOT NULL);
        CREATE TABLE wordforms (
            rowid INTEGER PRIMARY KEY,
            lexeme_rowid INTEGER NOT NULL,
            form TEXT NOT NULL,
            normalised_form TEXT NOT NULL,
            rank INTEGER NOT NULL
        );
        CREATE TABLE senses (
            rowid INTEGER PRIMARY KEY,
            id TEXT NOT NULL,
            lexeme_rowid INTEGER NOT NULL,
            concept_rowid INTEGER NOT NULL,
            sense_number INTEGER
        );
        CREATE TABLE relation_types (rowid INTEGER PRIMARY KEY, type TEXT NOT NULL, symmetric INTEGER);
        CREATE TABLE concept_relations (
            rowid INTEGER PRIMARY KEY,
            source_rowid INTEGER NOT NULL,
            target_rowid INTEGER NOT NULL,
            type_rowid INTEGER NOT NULL
        );

        INSERT INTO languages VALUES (1, 'en', 'English'), (2, 'de', 'German');
        INSERT INTO concepts VALUES
            (1, 'cili.i1', 'i1'),
            (2, 'cili.i2', 'i2'),
            (3, 'cili.i10', 'i10'),
            (4, 'cili.i100100', 'i100100'),
            (5, 'cili.i100110', 'i100110'),
            (6, 'cili.i100120', 'i100120');
        INSERT INTO relation_types VALUES (1, 'hyponym_of', 0), (2, 'similar', 1);
        INSERT INTO concept_relations VALUES
            (1, 2, 1, 1),
            (2, 3, 2, 1),
            (3, 4, 3, 1),
            (4, 5, 4, 1),
            (5, 6, 5, 1);

        INSERT INTO lexemes VALUES (1, 'lx1', 1), (2, 'lx2', 1), (3, 'lx3', 2);
        INSERT INTO wordforms VALUES
            (1, 1, 'entity', 'entity', 0),
            (2, 2, 'bank', 'bank', 0),
            (3, 3, 'Bank', 'bank', 0);
        INSERT INTO senses VALUES
            (1, 's1', 1, 1, 1),
            (2, 's2', 2, 6, 1),
            (3, 's3', 3, 6, 1);
        """
    )
    conn.commit()
    conn.close()

    # 3. Synthetic WN-LMF XML adapter (`--wn-lmf`).
    lmf_xml = tmp_dir / "synthetic_wn.xml"
    lmf_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<LexicalResource>
  <Lexicon id="test-fr" label="French" language="fr" email="t@e.org" license="CC-BY" version="1.0">
    <LexicalEntry id="fr-banque">
      <Lemma writtenForm="banque" partOfSpeech="n"/>
      <Sense id="s-fr-1" synset="fr-syn-1"/>
    </LexicalEntry>
    <LexicalEntry id="fr-credit">
      <Lemma writtenForm="crédit" partOfSpeech="n"/>
      <Sense id="s-fr-2" synset="fr-syn-2"/>
    </LexicalEntry>
    <Synset id="fr-syn-1" ili="i100120" partOfSpeech="n">
      <SynsetRelation target="fr-syn-2" relType="similar"/>
    </Synset>
    <Synset id="fr-syn-2" ili="i100130" partOfSpeech="n"/>
  </Lexicon>
</LexicalResource>
""",
        encoding="utf-8",
    )

    # 4. Synthetic IndoWordNet (`--iwn-dir` + `--iwn-en-map`) testing both CILI bridge and 500M+ band.
    iwn_dir = tmp_dir / "synthetic_iwn"
    (iwn_dir / "synsets").mkdir(parents=True)
    (iwn_dir / "synset_relations").mkdir(parents=True)
    (iwn_dir / "synsets" / "all.hindi").write_text(
        "101\tबैंक,कोष\tgloss\tnoun\n25102\tमंडी,खरीद\tgloss\tnoun\n",
        encoding="utf-8",
    )
    (iwn_dir / "synset_relations" / "similar.noun").write_text(
        "101\t25102\n",
        encoding="utf-8",
    )
    iwn_bridge_tsv = tmp_dir / "synthetic_iwn_bridge.tsv"
    iwn_bridge_tsv.write_text(
        "iwn_id\tiwn_category\tenglish_id\tenglish_category\tcili_id\tenglish_synset_words\thindi_synset\ttype_link\n"
        "101\tNOUN\t8420278\tNOUN\ti100120\tbank\tबैंक\tDirect\n"
        "25102\tNOUN\tnull\tNOUN\t\t\tमंडी,खरीद\tDirect\n",
        encoding="utf-8",
    )

    multi_bin_1 = tmp_dir / "multi_1.bin"
    multi_bin_2 = tmp_dir / "multi_2.bin"
    multi_stats_path = tmp_dir / "multi_stats.json"
    multi_args = [
        "--quiet",
        "--cygnet-sqlite",
        str(cyg_db),
        "--wn-lmf",
        str(lmf_xml),
        "--iwn-dir",
        str(iwn_dir),
        "--iwn-en-map",
        str(iwn_bridge_tsv),
        "--thesaurus-toml",
        str(thesaurus_toml),
        "--stats-json",
        str(multi_stats_path),
    ]
    assert compiler.main(multi_args + ["-o", str(multi_bin_1)]) == 0
    assert compiler.main(multi_args + ["-o", str(multi_bin_2)]) == 0
    assert multi_bin_1.read_bytes() == multi_bin_2.read_bytes(), (
        "multi-source Cygnet + WN-LMF + IWN + Thesaurus build must be 100% bit-identical"
    )
    multi_stats = json.loads(multi_stats_path.read_text(encoding="utf-8"))
    assert multi_stats["pruned_concept_count"] >= 3, (
        f"expected Cygnet top-3 abstract roots pruned, got {multi_stats}"
    )

    # Verify out-of-band thesaurus TOML (< 1_000_000_000) is rejected cleanly.
    bad_toml = tmp_dir / "bad_thesaurus.toml"
    bad_toml.write_text(
        "[[concepts]]\nconcept_id = 42\n[concepts.lemmas]\neng = [\"illegal\"]\n",
        encoding="utf-8",
    )
    rejected = False
    try:
        NewsSummarizer(thesaurus_path=str(bad_toml))
    except ValueError:
        rejected = True
    assert rejected, "NewsSummarizer must reject thesaurus concept_id < 1_000_000_000"

    return mini_bin_1


def run_and_verify_phase3_suite(
    fixtures: list[dict[str, Any]],
    config_path: Path,
    resource_dir: Path,
    concept_index_path: Path,
    thesaurus_path: Path | None,
    tokenizer_path: Path | None,
    oracle_label: str,
    expect_cili_in_sparse_vector: bool = False,
) -> None:
    expected_omw_sha = hashlib.sha256(concept_index_path.read_bytes()).hexdigest()
    expected_thes_sha = (
        hashlib.sha256(thesaurus_path.read_bytes()).hexdigest()
        if thesaurus_path is not None
        else "none"
    )

    summarizer = NewsSummarizer(
        config_path=str(config_path),
        tokenizer_path=str(tokenizer_path) if tokenizer_path is not None else None,
        resource_dir=str(resource_dir),
        concept_index_path=str(concept_index_path),
        thesaurus_path=str(thesaurus_path) if thesaurus_path is not None else None,
    )

    single_outputs = [
        summarizer.summarize(f["title"], f["body"], f["lang"]) for f in fixtures
    ]
    batch_payload = [
        {"title": f["title"], "body": f["body"], "lang": f["lang"]} for f in fixtures
    ]
    batch_run1 = summarizer.summarize_batch(batch_payload)
    batch_run2 = summarizer.summarize_batch(batch_payload)

    assert len(single_outputs) == len(batch_run1) == len(batch_run2) == len(fixtures)

    by_id: dict[str, dict[str, Any]] = {}
    for idx, (fixture, s_out, b_out1, b_out2) in enumerate(
        zip(fixtures, single_outputs, batch_run1, batch_run2)
    ):
        fid = fixture["id"]
        h_s = canonical_json_sha256(s_out)
        h_b1 = canonical_json_sha256(b_out1)
        h_b2 = canonical_json_sha256(b_out2)
        assert h_s == h_b1 == h_b2, (
            f"[{oracle_label}:{fid}] single vs rayon batch SHA-256 mismatch at {idx}: "
            f"{h_s} vs {h_b1} vs {h_b2}"
        )

        manifest = s_out["audit"]["resource_manifest"]
        assert manifest.get("omw_db_sha256") == expected_omw_sha, (
            f"[{oracle_label}:{fid}] omw_db_sha256 mismatch: {manifest.get('omw_db_sha256')}"
        )
        assert manifest.get("thesaurus_toml_sha256") == expected_thes_sha, (
            f"[{oracle_label}:{fid}] thesaurus_toml_sha256 mismatch: {manifest.get('thesaurus_toml_sha256')}"
        )
        for sha_key in (
            "pipeline_config_sha256",
            "tokenizer_artifact_sha256",
            "closed_class_toml_sha256",
            "morph_dict_sha256",
            "omw_db_sha256",
        ):
            assert HEX64_RE.match(manifest[sha_key]), (
                f"[{oracle_label}:{fid}] invalid 64-char SHA-256 for {sha_key}: {manifest[sha_key]!r}"
            )
        assert manifest.get("routed_plugin_id") == fixture["expected_plugin_id"]
        assert manifest.get("resolved_plugin") == fixture["expected_resolved_plugin"]
        assert (
            s_out["audit"]["quality_telemetry"]["routed_type"]
            == fixture["expected_routed_type"]
        )

        gate = s_out["audit"]["gate"]
        assert gate["verdict"] == fixture["expected_verdict"], (
            f"[{oracle_label}:{fid}] expected verdict {fixture['expected_verdict']}, got {gate}"
        )

        track_a = s_out["track_a"]
        track_b = s_out["track_b"]
        assert 0 < track_a["token_count"] <= 512
        assert track_a["selected_sentence_count"] >= 1

        # Verify SummaryScoped sparse_terms invariant via `matched_surface`.
        scoped_nfc = unicodedata.normalize(
            "NFC", f"{fixture['title']}\n{track_a['summary_text']}"
        )
        for item in track_b["sparse_terms"]:
            assert item["term"].strip() != ""
            assert item["matched_surface"] in scoped_nfc, (
                f"[{oracle_label}:{fid}] non-SummaryScoped matched_surface {item['matched_surface']!r}"
            )
            assert encode_query_term(item["term"], item["domain"]) == item["index"]

        # Verify `concept_ids` strict ascending order, expected hits, and barrier isolation.
        cids: list[int] = track_b["concept_ids"]
        assert cids == sorted(set(cids)), (
            f"[{oracle_label}:{fid}] concept_ids must be sorted and deduplicated: {cids}"
        )

        if fixture.get("expect_empty_concepts"):
            assert cids == [], f"[{oracle_label}:{fid}] expected empty concept_ids, got {cids}"
            assert len(track_b["sparse_terms"]) >= 3

        for req_cid in fixture.get("must_have_concepts", []):
            assert req_cid in cids, (
                f"[{oracle_label}:{fid}] missing expected concept_id {req_cid} in {cids}"
            )
        if thesaurus_path is not None:
            for ov_cid in fixture.get("must_have_overlay_concepts", []):
                assert ov_cid in cids, (
                    f"[{oracle_label}:{fid}] missing expected overlay concept_id {ov_cid} in {cids}"
                )
        for bad_cid in fixture.get("forbidden_concepts", []):
            assert bad_cid not in cids, (
                f"[{oracle_label}:{fid}] forbidden/leaked concept_id {bad_cid} appeared in {cids}"
            )

        if "dropped_tail_sentinel" in fixture:
            sentinel = fixture["dropped_tail_sentinel"]
            assert sentinel not in track_a["summary_text"].lower(), (
                f"[{oracle_label}:{fid}] dropped tail sentence unexpectedly selected into summary"
            )

        # Verify sparse_vector strict ascending order and optional `cili:<decimal>` projection.
        sv_indices: list[int] = track_b["sparse_vector"]["indices"]
        sv_values: list[int] = track_b["sparse_vector"]["values_ppm"]
        assert len(sv_indices) == len(sv_values)
        assert all(0 <= idx_v <= 0x7FFF_FFFF for idx_v in sv_indices)
        assert all(val > 0 for val in sv_values)
        assert all(sv_indices[k - 1] < sv_indices[k] for k in range(1, len(sv_indices)))

        if expect_cili_in_sparse_vector:
            sv_index_set = set(sv_indices)
            for cid in cids:
                expected_hash = encode_query_term(str(cid), "cili")
                assert expected_hash in sv_index_set, (
                    f"[{oracle_label}:{fid}] missing cili:{cid} hash {expected_hash} in sparse_vector"
                )
            for bad_cid in fixture.get("forbidden_concepts", []):
                bad_hash = encode_query_term(str(bad_cid), "cili")
                assert bad_hash not in sv_index_set, (
                    f"[{oracle_label}:{fid}] leaked cili:{bad_cid} hash {bad_hash} in sparse_vector"
                )

        by_id[fid] = s_out

    # Explicit cross-context WSD divergence assertion on polysemous English "bank".
    fin_cids = set(by_id["wsd_eng_bank_finance"]["track_b"]["concept_ids"])
    riv_cids = set(by_id["wsd_eng_bank_river"]["track_b"]["concept_ids"])
    assert 100120 in fin_cids and 200120 not in fin_cids
    assert 200120 in riv_cids and 100120 not in riv_cids

    # Explicit Hindi 3-band coexistence check (Band 1 CILI + Band 2 IndoWordNet 500_000_000+).
    hin_cids = by_id["core_hin_iwn_concepts"]["track_b"]["concept_ids"]
    assert any(0 <= c <= 499_999_999 for c in hin_cids)
    assert any(500_000_000 <= c <= 999_999_999 for c in hin_cids)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    fixtures_path = repo_root / "eval" / "fixtures" / "phase3_concepts.json"
    config_path = repo_root / "resources" / "default_pipeline.toml"
    resource_dir = repo_root / "resources"
    thesaurus_path = repo_root / "resources" / "concepts" / "phase3_thesaurus_sample.toml"

    fixtures: list[dict[str, Any]] = json.loads(fixtures_path.read_text(encoding="utf-8"))
    assert len(fixtures) == 12, f"expected 12 Phase 3 fixtures, got {len(fixtures)}"

    compiler = load_compiler_module(repo_root)

    with tempfile.TemporaryDirectory(prefix="phase3_verify_") as td_str:
        tmp_dir = Path(td_str)

        # 1. Verify all compiler adapters & abstract root pruning.
        compiled_mini_bin = verify_compiler_adapters_and_pruning(repo_root, tmp_dir, compiler)

        # 2. Verify backward-compatible `concept_index_path=None` behavior.
        plain_summarizer = NewsSummarizer(
            config_path=str(config_path),
            tokenizer_path=None,
            resource_dir=str(resource_dir),
        )
        plain_out = plain_summarizer.summarize(
            fixtures[0]["title"], fixtures[0]["body"], fixtures[0]["lang"]
        )
        assert plain_out["audit"]["resource_manifest"]["omw_db_sha256"] == "none"
        assert plain_out["audit"]["resource_manifest"]["thesaurus_toml_sha256"] == "none"
        assert plain_out["track_b"]["concept_ids"] == []

        # 3. Run full Phase 3 verification under `WhitespaceMockOracle` (with runtime ThesaurusOverlay).
        run_and_verify_phase3_suite(
            fixtures=fixtures,
            config_path=config_path,
            resource_dir=resource_dir,
            concept_index_path=compiled_mini_bin,
            thesaurus_path=thesaurus_path,
            tokenizer_path=None,
            oracle_label="WhitespaceMockOracle",
            expect_cili_in_sparse_vector=False,
        )

        # 4. Run full Phase 3 verification under synthetic XLM-R Unigram `HfTokenCostOracle`.
        tok_bytes = build_synthetic_xlmr_unigram_tokenizer_json(fixtures)
        tok_path = tmp_dir / "synthetic_xlmr_unigram_phase3.json"
        tok_path.write_bytes(tok_bytes)
        run_and_verify_phase3_suite(
            fixtures=fixtures,
            config_path=config_path,
            resource_dir=resource_dir,
            concept_index_path=compiled_mini_bin,
            thesaurus_path=thesaurus_path,
            tokenizer_path=tok_path,
            oracle_label="HfTokenCostOracle",
            expect_cili_in_sparse_vector=False,
        )

        # 5. Verify `include_cili_in_sparse_vector = true` merges `"cili:<decimal>"` hashes ascending.
        cili_cfg_text = config_path.read_text(encoding="utf-8").replace(
            "include_cili_in_sparse_vector = false",
            "include_cili_in_sparse_vector = true",
        )
        assert "include_cili_in_sparse_vector = true" in cili_cfg_text
        cili_cfg_path = tmp_dir / "cili_enabled_pipeline.toml"
        cili_cfg_path.write_text(cili_cfg_text, encoding="utf-8")
        run_and_verify_phase3_suite(
            fixtures=fixtures,
            config_path=cili_cfg_path,
            resource_dir=resource_dir,
            concept_index_path=compiled_mini_bin,
            thesaurus_path=thesaurus_path,
            tokenizer_path=tok_path,
            oracle_label="HfTokenCostOracle+CiliVector",
            expect_cili_in_sparse_vector=True,
        )

    print(
        f"[verify_phase3] PASS: 5 compiler adapters + depth<3 pruning verified, "
        f"{len(fixtures)} multilingual concept/WSD/fallback fixtures verified across "
        f"WhitespaceMockOracle & HfTokenCostOracle (including include_cili_in_sparse_vector=true) "
        f"with 100% single/batch SHA-256 bit-identity ({extraction_summary.__name__})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
