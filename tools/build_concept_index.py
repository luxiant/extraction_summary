#!/usr/bin/env python3
"""Offline deterministic multi-source static concept index compiler (`EXSUMCI1`).

Compiles one or more lexical-ontology sources into a deterministic Little-Endian
binary artifact (`concept_index.bin`) consumed by `sum_core::concept::ConceptIndex`
without runtime SQLite or C/C++ FFI dependencies.

Supported input adapters (combinable):
  1. `--cygnet-sqlite <path>`: Cygnet SQLite database (Schema v2 / v3).
  2. `--wn-lmf <path>`: OMW 2.0 WN-LMF XML file (`.xml`, `.xml.gz`, `.xml.xz`) or directory.
  3. `--iwn-dir <path>` + optional `--iwn-en-map <path>`:
       IndoWordNet (`pyiwn` directory layout `synsets/all.<lang>` + `synset_relations/*`)
       and/or `IWN-En` linked TSV / PWN-CILI bridge file or directory.
  4. `--thesaurus-toml <path>`: Domain thesaurus overlay TOML (`concept_id >= 1_000_000_000`).
  5. `--mini-json <path>`: Repository self-contained deterministic JSON concept resource.

3-Band `u64` Concept ID Space (D-29):
  - `0 ..= 499_999_999`: Standard Cygnet / OMW 2.0 CILI IDs
  - `500_000_000 ..= 999_999_999`: IndoWordNet Indic-specific concept band (`500_000_000 + iwn_id`)
  - `1_000_000_000 ..`: Domain thesaurus overlay TOML band

Binary Layout (`EXSUMCI1`, version 1, Little-Endian):
  - Fixed 64-byte header (`<8sIIIIIIIQQQI`):
      magic = b"EXSUMCI1", version = 1, flags = 0,
      lemma_count, posting_count, string_bytes_len,
      node_count, edge_count,
      section1_offset (= 64), section2_offset (8-byte aligned),
      total_file_bytes, reserved (= 0)
  - Section 1 (`section1_offset`):
      1. `lemma_count` * 24-byte records (`<7sBIIII`):
           `(lang_bytes[7], lang_len, lemma_byte_offset, lemma_byte_len, posting_start, posting_len)`
         strictly sorted by `(lang_utf8_bytes, lemma_utf8_bytes)`.
      2. `posting_count` * 8-byte `u64` concept IDs (`<Q`), strictly ascending within each record.
      3. `string_bytes_len` UTF-8 NFC lemma arena + 0..7 zero padding bytes to 8-byte boundary.
  - Section 2 (`section2_offset`):
      1. `node_count` * 8-byte `u64` sorted concept node IDs (`<Q`).
      2. `(node_count + 1)` * 4-byte `u32` CSR row offsets (`<I`) + optional 4 zero padding bytes.
      3. `edge_count` * 8-byte `u64` sorted 1-hop neighbor concept IDs (`<Q`).
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
import lzma
from pathlib import Path
import sqlite3
import struct
import sys
import tomllib
from typing import Any, Iterable
import unicodedata
import xml.etree.ElementTree as ET

MAGIC = b"EXSUMCI1"
FORMAT_VERSION = 1
HEADER_STRUCT = struct.Struct("<8sIIIIIIIQQQI")
LEMMA_REC_STRUCT = struct.Struct("<7sBIIII")

CILI_ID_MAX = 499_999_999
IWN_ID_OFFSET = 500_000_000
IWN_ID_MAX = 999_999_999
THESAURUS_ID_MIN = 1_000_000_000

# Universal high-level WordNet/OMW abstract root labels eligible for top-down depth pruning.
ABSTRACT_ROOT_LEMMAS: frozenset[str] = frozenset(
    {
        "entity",
        "abstraction",
        "abstract entity",
        "physical entity",
        "object",
        "thing",
        "whole",
        "psychological feature",
    }
)

# Excluded Chinese varieties per D-22.
EXCLUDED_LANG_CODES: frozenset[str] = frozenset(
    {
        "mul",
        "yue",
        "nan",
        "hak",
        "wuu",
        "gan",
        "hsn",
        "cdo",
        "zh-tw",
        "zh-hk",
        "zh-hant",
        "cmn-hant",
    }
)

# Deterministic mapping from BCP-47 / ISO 639-1 / ISO 639-2 / pyiwn names to canonical ISO 639-3.
LANG_ALIAS_TO_ISO3: dict[str, str] = {
    # Core 9 target languages & macrolanguage aliases
    "en": "eng",
    "eng": "eng",
    "english": "eng",
    "zh": "cmn",
    "cmn": "cmn",
    "zho": "cmn",
    "chi": "cmn",
    "zh-cn": "cmn",
    "zh-hans": "cmn",
    "cmn-hans": "cmn",
    "qcn": "cmn",
    "ja": "jpn",
    "jpn": "jpn",
    "japanese": "jpn",
    "es": "spa",
    "spa": "spa",
    "spanish": "spa",
    "ar": "ara",
    "ara": "ara",
    "arb": "ara",
    "arabic": "ara",
    "ru": "rus",
    "rus": "rus",
    "russian": "rus",
    "fr": "fra",
    "fra": "fra",
    "fre": "fra",
    "french": "fra",
    "de": "deu",
    "deu": "deu",
    "ger": "deu",
    "german": "deu",
    "hi": "hin",
    "hin": "hin",
    "hindi": "hin",
    # Remaining 51 catalog languages + common OMW codes
    "bg": "bul",
    "bul": "bul",
    "ca": "cat",
    "cat": "cat",
    "cs": "ces",
    "ces": "ces",
    "cze": "ces",
    "da": "dan",
    "dan": "dan",
    "el": "ell",
    "ell": "ell",
    "gre": "ell",
    "hr": "hrv",
    "hrv": "hrv",
    "it": "ita",
    "ita": "ita",
    "la": "lat",
    "lat": "lat",
    "lt": "lit",
    "lit": "lit",
    "mk": "mkd",
    "mkd": "mkd",
    "mac": "mkd",
    "nb": "nob",
    "nob": "nob",
    "no": "nob",
    "nor": "nob",
    "nl": "nld",
    "nld": "nld",
    "dut": "nld",
    "pl": "pol",
    "pol": "pol",
    "pt": "por",
    "por": "por",
    "ro": "ron",
    "ron": "ron",
    "rum": "ron",
    "sk": "slk",
    "slk": "slk",
    "slo": "slk",
    "sl": "slv",
    "slv": "slv",
    "sv": "swe",
    "swe": "swe",
    "uk": "ukr",
    "ukr": "ukr",
    "ko": "kor",
    "kor": "kor",
    "fa": "fas",
    "fas": "fas",
    "per": "fas",
    "pes": "fas",
    "he": "heb",
    "heb": "heb",
    "ur": "urd",
    "urd": "urd",
    "urdu": "urd",
    "as": "asm",
    "asm": "asm",
    "assamese": "asm",
    "bn": "ben",
    "ben": "ben",
    "bengali": "ben",
    "brx": "brx",
    "bodo": "brx",
    "doi": "doi",
    "dgo": "doi",
    "dogri": "doi",
    "gom": "gom",
    "kok": "gom",
    "knn": "gom",
    "konkani": "gom",
    "gu": "guj",
    "guj": "guj",
    "gujarati": "guj",
    "kn": "kan",
    "kan": "kan",
    "kannada": "kan",
    "ks": "kas",
    "kas": "kas",
    "kashmiri": "kas",
    "mai": "mai",
    "maithili": "mai",
    "ml": "mal",
    "mal": "mal",
    "malayalam": "mal",
    "mr": "mar",
    "mar": "mar",
    "marathi": "mar",
    "mni": "mni",
    "meitei": "mni",
    "manipuri": "mni",
    "ne": "nep",
    "nep": "nep",
    "npi": "nep",
    "nepali": "nep",
    "or": "ori",
    "ori": "ori",
    "ory": "ori",
    "oriya": "ori",
    "odia": "ori",
    "pa": "pan",
    "pan": "pan",
    "punjabi": "pan",
    "sa": "san",
    "san": "san",
    "sanskrit": "san",
    "sat": "sat",
    "santali": "sat",
    "sd": "snd",
    "snd": "snd",
    "sindhi": "snd",
    "ta": "tam",
    "tam": "tam",
    "tamil": "tam",
    "te": "tel",
    "tel": "tel",
    "telugu": "tel",
    "fi": "fin",
    "fin": "fin",
    "hu": "hun",
    "hun": "hun",
    "id": "ind",
    "ind": "ind",
    "ms": "msa",
    "msa": "msa",
    "zsm": "msa",
    "may": "msa",
    "tl": "tgl",
    "tgl": "tgl",
    "fil": "tgl",
    "tr": "tur",
    "tur": "tur",
    "th": "tha",
    "tha": "tha",
    "vi": "vie",
    "vie": "vie",
    # Common additional OMW 2.0 ISO codes
    "af": "afr",
    "afr": "afr",
    "sq": "sqi",
    "sqi": "sqi",
    "alb": "sqi",
    "eu": "eus",
    "eus": "eus",
    "baq": "eus",
    "gl": "glg",
    "glg": "glg",
    "is": "isl",
    "isl": "isl",
    "ice": "isl",
}

IWN_TSV_SYNSET_COLUMNS: dict[str, str] = {
    "hindi_synset": "hin",
    "gujarati_synset": "guj",
    "kannada_synset": "kan",
    "malayalam_synset": "mal",
    "punjabi_synset": "pan",
    "telugu_synset": "tel",
    "tamil_synset": "tam",
    "urdu_synset": "urd",
    "assamese_synset": "asm",
    "bodo_synset": "brx",
    "kashmiri_synset": "kas",
    "manipuri_synset": "mni",
    "meitei_synset": "mni",
    "nepali_synset": "nep",
    "oriya_synset": "ori",
    "sanskrit_synset": "san",
    "marathi_synset": "mar",
    "konkani_synset": "gom",
    "bengali_synset": "ben",
}


def canonicalize_lang_code(raw_code: str) -> str | None:
    """Normalize a language tag to a 3-letter lowercase ASCII ISO 639-3 code, or None if excluded."""
    cleaned = raw_code.strip().lower().replace("_", "-")
    if not cleaned or cleaned in EXCLUDED_LANG_CODES:
        return None
    if cleaned in LANG_ALIAS_TO_ISO3:
        return LANG_ALIAS_TO_ISO3[cleaned]
    primary = cleaned.split("-", 1)[0]
    if primary in EXCLUDED_LANG_CODES:
        return None
    if primary in LANG_ALIAS_TO_ISO3:
        return LANG_ALIAS_TO_ISO3[primary]
    if len(primary) == 3 and primary.isascii() and primary.isalpha():
        return primary
    return None


def is_arabic_script_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x0600 <= cp <= 0x06FF)
        or (0x0750 <= cp <= 0x077F)
        or (0x08A0 <= cp <= 0x08FF)
        or (0xFB50 <= cp <= 0xFDFF)
        or (0xFE70 <= cp <= 0xFEFF)
    )


def is_arabic_diacritic_or_tatweel(ch: str) -> bool:
    cp = ord(ch)
    return (
        cp == 0x0640
        or (0x064B <= cp <= 0x065F)
        or cp == 0x0670
        or (0x06D6 <= cp <= 0x06ED)
    )


def fold_arabic_alef(ch: str) -> str:
    if ch in ("\u0622", "\u0623", "\u0625", "\u0671"):
        return "\u0627"
    return ch


def normalize_lemma(raw_text: str) -> str:
    """Normalize a lemma identically to `sum_core::features::fold_arabic_key`."""
    cleaned = raw_text.strip().strip('"').strip()
    if not cleaned:
        return ""
    # Replace WordNet/IWN underscore word separators while leaving standalone punctuation untouched.
    if "_" in cleaned:
        cleaned = cleaned.replace("_", " ")
    nfc_lower = unicodedata.normalize("NFC", " ".join(cleaned.lower().split()))
    if not nfc_lower:
        return ""
    if any(is_arabic_script_char(c) for c in nfc_lower):
        out_chars: list[str] = []
        for ch in nfc_lower:
            if is_arabic_diacritic_or_tatweel(ch):
                continue
            out_chars.append(fold_arabic_alef(ch))
        nfc_lower = "".join(out_chars).strip()
    return nfc_lower


def parse_cili_id(raw_ili: str | None) -> int | None:
    """Parse an ILI identifier (`'i85041'`, `'cili.i85041'`, or `'85041'`) in `0..=499_999_999`."""
    if not raw_ili:
        return None
    s = raw_ili.strip()
    if not s or s.lower() in ("in", "null", "none"):
        return None
    if s.startswith("cili."):
        s = s[5:]
    if s.startswith("i") or s.startswith("I"):
        s = s[1:]
    if not s.isdigit():
        return None
    val = int(s)
    if 0 <= val <= CILI_ID_MAX:
        return val
    return None


def normalize_pos_tag(raw_pos: str | None) -> str:
    if not raw_pos:
        return ""
    p = raw_pos.strip().lower()
    if p in ("n", "noun"):
        return "n"
    if p in ("v", "verb"):
        return "v"
    if p in ("a", "s", "adj", "adjective", "adj_sat"):
        return "a"
    if p in ("r", "adv", "adverb"):
        return "r"
    return p


class ConceptGraphAccumulator:
    """Deterministic multi-source accumulator for `(lang, lemma) -> {cid}` and ontology edges."""

    def __init__(self) -> None:
        self.lemmas_by_lang: dict[tuple[str, str], set[int]] = collections.defaultdict(set)
        self.concept_eng_lemmas: dict[int, set[str]] = collections.defaultdict(set)
        self.all_concepts: set[int] = set()
        # Directed taxonomic child -> hypernym parents (used for root-distance depth pruning).
        self.parents: dict[int, set[int]] = collections.defaultdict(set)
        self.children: dict[int, set[int]] = collections.defaultdict(set)
        # Symmetric 1-hop ontology edges (taxonomic + similarity/synonymy).
        self.undirected_neighbors: dict[int, set[int]] = collections.defaultdict(set)
        # Optional explicit depth overrides from `--mini-json`.
        self.explicit_depths: dict[int, int] = {}
        # Optional PWN 3.0 `(offset_int, pos) -> cili_id` map populated from `cili.tsv` or bridge.
        self.pwn_to_cili: dict[tuple[int, str], int] = {}

    def register_concept(self, cid: int) -> None:
        if cid < 0 or cid >= (1 << 64):
            raise ValueError(f"concept_id out of u64 range: {cid}")
        self.all_concepts.add(cid)

    def add_lemma(self, lang_raw: str, lemma_raw: str, cid: int) -> None:
        iso3 = canonicalize_lang_code(lang_raw)
        if iso3 is None:
            return
        norm = normalize_lemma(lemma_raw)
        if not norm:
            return
        self.register_concept(cid)
        self.lemmas_by_lang[(iso3, norm)].add(cid)
        if iso3 == "eng":
            self.concept_eng_lemmas[cid].add(norm)

    def add_hypernym_edge(self, child_cid: int, parent_cid: int) -> None:
        if child_cid == parent_cid:
            return
        self.register_concept(child_cid)
        self.register_concept(parent_cid)
        self.parents[child_cid].add(parent_cid)
        self.children[parent_cid].add(child_cid)
        self.undirected_neighbors[child_cid].add(parent_cid)
        self.undirected_neighbors[parent_cid].add(child_cid)

    def add_symmetric_edge(self, cid_a: int, cid_b: int) -> None:
        if cid_a == cid_b:
            return
        self.register_concept(cid_a)
        self.register_concept(cid_b)
        self.undirected_neighbors[cid_a].add(cid_b)
        self.undirected_neighbors[cid_b].add(cid_a)

    def compute_pruned_concepts(
        self,
        min_depth: int,
        explicit_prune_ids: set[int],
    ) -> set[int]:
        """Compute the set of concept IDs to prune prior to binary emission."""
        pruned: set[int] = set(explicit_prune_ids)
        if min_depth <= 0:
            return pruned

        # 1. Explicit depth annotations from `--mini-json` (never prune domain thesaurus >= 1e9).
        for cid, d in self.explicit_depths.items():
            if cid < THESAURUS_ID_MIN and d < min_depth:
                pruned.add(cid)

        # 2. Identify taxonomic hierarchy roots (`parents[r]` empty).
        candidate_roots = sorted(
            cid
            for cid in self.all_concepts
            if cid < THESAURUS_ID_MIN
            and not self.parents.get(cid)
            and (bool(self.children.get(cid)) or bool(self.concept_eng_lemmas.get(cid, set()) & ABSTRACT_ROOT_LEMMAS))
        )

        # Measure max downward height from each candidate root (cycle-safe BFS/DFS memoization)
        # so shallow 2-level fragments (e.g. standalone IWN `folk_dance <- garba`) are not
        # mistaken for top-level `entity`/`abstraction` roots unless labelled as abstract roots.
        visiting: set[int] = set()
        max_height_memo: dict[int, int] = {}

        def max_downward_height(node: int) -> int:
            if node in max_height_memo:
                return max_height_memo[node]
            if node in visiting:
                return 0
            visiting.add(node)
            best = 0
            for ch_id in sorted(self.children.get(node, ())):
                cand_h = 1 + max_downward_height(ch_id)
                if cand_h > best:
                    best = cand_h
            visiting.remove(node)
            max_height_memo[node] = best
            return best

        true_roots: list[int] = []
        for r in candidate_roots:
            eng_set = self.concept_eng_lemmas.get(r, set())
            is_named_abstract_root = bool(eng_set & ABSTRACT_ROOT_LEMMAS)
            height = max_downward_height(r)
            if is_named_abstract_root or height >= min_depth:
                true_roots.append(r)

        # Shortest top-down distance from any true ontology root via BFS.
        depth_from_root: dict[int, int] = {}
        queue: collections.deque[int] = collections.deque()
        for r in true_roots:
            depth_from_root[r] = 0
            queue.append(r)

        while queue:
            curr = queue.popleft()
            curr_d = depth_from_root[curr]
            for ch_id in sorted(self.children.get(curr, ())):
                if ch_id >= THESAURUS_ID_MIN:
                    continue
                if ch_id not in depth_from_root or curr_d + 1 < depth_from_root[ch_id]:
                    depth_from_root[ch_id] = curr_d + 1
                    queue.append(ch_id)

        for cid, d in depth_from_root.items():
            if cid < THESAURUS_ID_MIN and d < min_depth:
                pruned.add(cid)

        # Also prune isolated universal abstract root concepts (`entity`, `abstraction`, etc.).
        for cid in self.all_concepts:
            if cid >= THESAURUS_ID_MIN:
                continue
            eng_set = self.concept_eng_lemmas.get(cid, set())
            if eng_set and eng_set.issubset(ABSTRACT_ROOT_LEMMAS):
                pruned.add(cid)

        return pruned


def ingest_cygnet_sqlite(acc: ConceptGraphAccumulator, db_path: Path) -> None:
    """Ingest Cygnet SQLite database (Schema v2 / v3 per `cygnet/docs/SCHEMA.md`)."""
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        # Detect wordforms normalized column spelling (`normalised_form` in v3 vs `normalized_form` in v2).
        wf_cols = {row[1] for row in cur.execute("PRAGMA table_info(wordforms)").fetchall()}
        norm_col = (
            "normalised_form"
            if "normalised_form" in wf_cols
            else ("normalized_form" if "normalized_form" in wf_cols else "form")
        )

        # 1. Load `concepts(rowid, id, ili)` -> standard CILI IDs (`0..=499_999_999`).
        rowid_to_cili: dict[int, int] = {}
        for rowid, cid_str, ili_str in cur.execute("SELECT rowid, id, ili FROM concepts"):
            cili = parse_cili_id(ili_str)
            if cili is None:
                cili = parse_cili_id(cid_str)
            if cili is not None:
                rowid_to_cili[int(rowid)] = cili
                acc.register_concept(cili)

        # 2. Load citation wordforms (`rank = 0`) joined with `senses`, `lexemes`, and `languages`.
        query_lemmas = f"""
            SELECT lg.code, wf.form, wf.{norm_col}, s.concept_rowid
            FROM senses s
            JOIN lexemes lx ON lx.rowid = s.lexeme_rowid
            JOIN languages lg ON lg.rowid = lx.language_rowid
            JOIN wordforms wf ON wf.lexeme_rowid = lx.rowid
            WHERE wf.rank = 0
        """
        for lang_code, raw_form, norm_form, concept_rowid in cur.execute(query_lemmas):
            cili = rowid_to_cili.get(int(concept_rowid))
            if cili is None:
                continue
            chosen = norm_form if (norm_form and str(norm_form).strip()) else raw_form
            if chosen:
                acc.add_lemma(str(lang_code), str(chosen), cili)
            if raw_form and raw_form != chosen:
                acc.add_lemma(str(lang_code), str(raw_form), cili)

        # 3. Load taxonomic and similarity `concept_relations`.
        child_to_parent_types = {
            "hyponym_of",
            "class_hyponym_of",
            "instance_hyponym_of",
            "hyponym",
            "instance_hyponym",
            "specialisation_of",
            "troponym",
        }
        parent_to_child_types = {
            "hypernym_of",
            "class_hypernym_of",
            "instance_hypernym_of",
            "generalisation_of",
        }
        symmetric_types = {
            "similar",
            "similar_to",
            "eq_synonym",
            "also",
        }

        query_rels = """
            SELECT cr.source_rowid, cr.target_rowid, rt.type
            FROM concept_relations cr
            JOIN relation_types rt ON rt.rowid = cr.type_rowid
        """
        for src_rowid, tgt_rowid, rel_type in cur.execute(query_rels):
            u = rowid_to_cili.get(int(src_rowid))
            v = rowid_to_cili.get(int(tgt_rowid))
            if u is None or v is None or u == v:
                continue
            rtype = str(rel_type).strip().lower()
            if rtype in child_to_parent_types:
                acc.add_hypernym_edge(u, v)
            elif rtype in parent_to_child_types:
                acc.add_hypernym_edge(v, u)
            elif rtype == "hypernym" or rtype == "instance_hypernym":
                # WN-LMF style `source has-hypernym target` -> source is child, target is parent.
                acc.add_hypernym_edge(u, v)
            elif rtype in symmetric_types:
                acc.add_symmetric_edge(u, v)
    finally:
        conn.close()


def _open_maybe_compressed_xml(path: Path):
    name = path.name.lower()
    if name.endswith(".gz"):
        return gzip.open(path, "rb")
    if name.endswith(".xz"):
        return lzma.open(path, "rb")
    return open(path, "rb")


def _local_xml_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def ingest_wn_lmf_file(acc: ConceptGraphAccumulator, xml_path: Path) -> None:
    """Ingest a single OMW 2.0 WN-LMF XML (`.xml`, `.xml.gz`, `.xml.xz`) file."""
    with _open_maybe_compressed_xml(xml_path) as fh:
        tree = ET.parse(fh)
    root = tree.getroot()

    lexicons = [elem for elem in root.iter() if _local_xml_tag(elem.tag) == "Lexicon"]
    for lexicon in lexicons:
        lang_raw = lexicon.attrib.get("language", "")
        local_synset_to_cili: dict[str, int] = {}
        pending_relations: list[tuple[str, str, str]] = []

        # Pass 1: collect `<Synset id="..." ili="i...">` and `<SynsetRelation>`.
        for child in lexicon:
            if _local_xml_tag(child.tag) != "Synset":
                continue
            syn_id = child.attrib.get("id", "").strip()
            cili = parse_cili_id(child.attrib.get("ili"))
            if syn_id and cili is not None:
                local_synset_to_cili[syn_id] = cili
                acc.register_concept(cili)
            for sub in child:
                if _local_xml_tag(sub.tag) == "SynsetRelation":
                    tgt = sub.attrib.get("target", "").strip()
                    rel = sub.attrib.get("relType", "").strip().lower()
                    if syn_id and tgt and rel:
                        pending_relations.append((syn_id, tgt, rel))

        # Pass 2: resolve `<SynsetRelation>` edges between CILI-mapped synsets.
        for src_syn, tgt_syn, rel in pending_relations:
            u = local_synset_to_cili.get(src_syn)
            v = local_synset_to_cili.get(tgt_syn)
            if u is None or v is None or u == v:
                continue
            if rel in ("hypernym", "instance_hypernym"):
                acc.add_hypernym_edge(u, v)
            elif rel in ("hyponym", "instance_hyponym", "troponym"):
                acc.add_hypernym_edge(v, u)
            elif rel in ("eq_synonym", "similar", "also"):
                acc.add_symmetric_edge(u, v)

        # Pass 3: collect `<LexicalEntry>` `<Lemma writtenForm="..."/>` + `<Sense synset="..."/>`.
        if canonicalize_lang_code(lang_raw) is None:
            continue
        for child in lexicon:
            if _local_xml_tag(child.tag) != "LexicalEntry":
                continue
            lemmas: list[str] = []
            synset_refs: list[str] = []
            for sub in child:
                stag = _local_xml_tag(sub.tag)
                if stag == "Lemma":
                    wf = sub.attrib.get("writtenForm", "").strip()
                    if wf:
                        lemmas.append(wf)
                elif stag == "Sense":
                    sref = sub.attrib.get("synset", "").strip()
                    if sref:
                        synset_refs.append(sref)
            for sref in synset_refs:
                cili = local_synset_to_cili.get(sref)
                if cili is not None:
                    for wf in lemmas:
                        acc.add_lemma(lang_raw, wf, cili)


def ingest_wn_lmf_path(acc: ConceptGraphAccumulator, target: Path) -> None:
    if target.is_dir():
        files = sorted(
            p
            for p in target.rglob("*")
            if p.is_file()
            and (
                p.name.lower().endswith(".xml")
                or p.name.lower().endswith(".xml.gz")
                or p.name.lower().endswith(".xml.xz")
            )
        )
        for fpath in files:
            ingest_wn_lmf_file(acc, fpath)
    else:
        ingest_wn_lmf_file(acc, target)


def _split_synset_words(raw_cell: str) -> list[str]:
    cleaned = raw_cell.strip().strip('"').strip()
    if not cleaned or cleaned.lower() == "null":
        return []
    # Handle both ASCII comma `,` and Arabic comma `،`.
    normalized_sep = cleaned.replace("\u060c", ",")
    out: list[str] = []
    for piece in normalized_sep.split(","):
        w = piece.strip().strip('"').strip()
        if w and w.lower() != "null":
            out.append(w)
    return out


def ingest_iwn_en_map_file(
    acc: ConceptGraphAccumulator,
    map_path: Path,
    iwn_to_cid: dict[int, int],
) -> None:
    """Ingest an IWN-En TSV / CILI TSV / JSON mapping file.

    Supports:
      1. `cili.tsv` (`ili_id`, `origin` = `pwn-3.0:00532338-n`) populating `acc.pwn_to_cili`.
      2. JSON bridge (`{"iwn_to_cili": {"10001": 85041}, "pwn_to_cili": {"532338:n": 85041}}`).
      3. `IWN-En/data/english-*-linked.tsv` (`iwn_id`/`hindi_id`, `english_id`, `type_link`,
         optional `cili_id`, `english_synset_words`, `<lang>_synset` columns):
         - When a PWN->CILI or explicit `cili_id` mapping exists and `type_link == "Direct"`,
           maps `iwn_id` into standard CILI band (`0..=499_999_999`).
         - Otherwise maps `iwn_id` into IndoWordNet band (`500_000_000 + iwn_id`), preserving
           `Direct` synonym groupings and `Hypernymy` 1-hop taxonomic edges, and extracting
           all non-null Indic `<lang>_synset` lemmas present in the TSV.
    """
    if map_path.suffix.lower() == ".json":
        payload = json.loads(map_path.read_text(encoding="utf-8"))
        for k, v in sorted(payload.get("pwn_to_cili", {}).items()):
            cili = parse_cili_id(str(v))
            if cili is None:
                continue
            if ":" in k:
                off_s, pos_s = k.split(":", 1)
                if off_s.strip().isdigit():
                    acc.pwn_to_cili[(int(off_s.strip()), normalize_pos_tag(pos_s))] = cili
            elif k.strip().isdigit():
                for pos_code in ("n", "v", "a", "r", ""):
                    acc.pwn_to_cili[(int(k.strip()), pos_code)] = cili
        for k, v in sorted(payload.get("iwn_to_cili", {}).items()):
            cili = parse_cili_id(str(v))
            if k.strip().isdigit() and cili is not None:
                iwn_id = int(k.strip())
                iwn_to_cid[iwn_id] = cili
                acc.register_concept(cili)
        return

    csv.field_size_limit(min(sys.maxsize, 134_217_728))
    with open(map_path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames:
            return
        fields = {f.strip() for f in reader.fieldnames if f}

        # Case A: GlobalWordNet `cili.tsv` (`ili_id`, `origin`).
        if "ili_id" in fields and "origin" in fields:
            for row in reader:
                cili = parse_cili_id(row.get("ili_id"))
                origin = (row.get("origin") or "").strip()
                if cili is None or ":" not in origin:
                    continue
                prefix, syn_part = origin.split(":", 1)
                if not prefix.lower().startswith("pwn"):
                    continue
                if "-" in syn_part:
                    off_str, pos_ch = syn_part.rsplit("-", 1)
                    if off_str.isdigit():
                        acc.pwn_to_cili[(int(off_str), normalize_pos_tag(pos_ch))] = cili
            return

        # Case B: Simple 2-column / multi-column bridge or `IWN-En/data/*.tsv`.
        id_col = "iwn_id" if "iwn_id" in fields else ("hindi_id" if "hindi_id" in fields else None)
        if id_col is None:
            return
        pos_col = (
            "english_category"
            if "english_category" in fields
            else ("english_category_x" if "english_category_x" in fields else "iwn_category")
        )
        lang_cols = [
            (col_name, iso3)
            for col_name, iso3 in sorted(IWN_TSV_SYNSET_COLUMNS.items())
            if col_name in fields
        ]

        # Track `(pwn_offset, pos)` -> representative `cid` for `Direct` links so `Hypernymy`
        # rows in `IWN-En` connect via 1-hop hypernym edges to their English/Indic parent concept.
        direct_pwn_rep: dict[tuple[int, str], int] = {}
        deferred_hypernyms: list[tuple[int, tuple[int, str], list[str]]] = []

        for row in reader:
            raw_iwn = (row.get(id_col) or "").strip()
            if not raw_iwn or raw_iwn.lower() == "null" or not raw_iwn.isdigit():
                continue
            iwn_id = int(raw_iwn)
            if not (0 <= iwn_id <= CILI_ID_MAX):
                raise ValueError(f"IndoWordNet synset ID out of 0..=499_999_999 band: {iwn_id}")

            type_link = (row.get("type_link") or "Direct").strip()
            is_hypernym_link = type_link.lower() == "hypernymy"

            explicit_cili = parse_cili_id(row.get("cili_id") or row.get("ili"))
            raw_eng_id = (row.get("english_id") or "").strip()
            pwn_key: tuple[int, str] | None = None
            if raw_eng_id and raw_eng_id.lower() != "null" and raw_eng_id.isdigit():
                pwn_key = (int(raw_eng_id), normalize_pos_tag(row.get(pos_col)))

            resolved_cid: int | None = None
            if not is_hypernym_link:
                if explicit_cili is not None:
                    resolved_cid = explicit_cili
                elif pwn_key is not None:
                    resolved_cid = acc.pwn_to_cili.get(pwn_key) or acc.pwn_to_cili.get(
                        (pwn_key[0], "")
                    )

            if resolved_cid is None:
                resolved_cid = iwn_to_cid.get(iwn_id, IWN_ID_OFFSET + iwn_id)
            else:
                # If `iwn_id` was previously unassigned, bind it to standard CILI ID.
                pass

            iwn_to_cid[iwn_id] = resolved_cid
            acc.register_concept(resolved_cid)

            eng_words = _split_synset_words(row.get("english_synset_words") or "")
            if not is_hypernym_link:
                for ew in eng_words:
                    acc.add_lemma("eng", ew, resolved_cid)
                if pwn_key is not None:
                    prev_rep = direct_pwn_rep.get(pwn_key)
                    if prev_rep is None:
                        direct_pwn_rep[pwn_key] = resolved_cid
                    elif prev_rep != resolved_cid:
                        acc.add_symmetric_edge(prev_rep, resolved_cid)
            elif pwn_key is not None:
                deferred_hypernyms.append((resolved_cid, pwn_key, eng_words))

            for col_name, iso3 in lang_cols:
                cell_val = row.get(col_name)
                if cell_val:
                    for word in _split_synset_words(cell_val):
                        acc.add_lemma(iso3, word, resolved_cid)

        # Connect `Hypernymy` rows in `IWN-En` to their `Direct` or CILI parent synset.
        for child_cid, pwn_key, eng_words in deferred_hypernyms:
            parent_cid = (
                acc.pwn_to_cili.get(pwn_key)
                or acc.pwn_to_cili.get((pwn_key[0], ""))
                or direct_pwn_rep.get(pwn_key)
            )
            if parent_cid is not None and parent_cid != child_cid:
                acc.add_hypernym_edge(child_cid, parent_cid)
                for ew in eng_words:
                    acc.add_lemma("eng", ew, parent_cid)


def ingest_iwn_en_map_path(
    acc: ConceptGraphAccumulator,
    target: Path,
    iwn_to_cid: dict[int, int],
) -> None:
    if target.is_dir():
        files = sorted(
            p
            for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in (".tsv", ".json")
        )
        # Ingest `cili.tsv` / `.json` bridges first if present in directory.
        bridges = [p for p in files if p.suffix.lower() == ".json" or p.name.lower() == "cili.tsv"]
        others = [p for p in files if p not in bridges]
        for p in bridges + others:
            ingest_iwn_en_map_file(acc, p, iwn_to_cid)
    else:
        ingest_iwn_en_map_file(acc, target, iwn_to_cid)


def ingest_pyiwn_dir(
    acc: ConceptGraphAccumulator,
    iwn_dir: Path,
    iwn_to_cid: dict[int, int],
) -> None:
    """Ingest `pyiwn` directory structure (`synsets/all.<lang>` + `synset_relations/<rel>.<pos>`)."""
    synsets_dir = iwn_dir / "synsets"
    if synsets_dir.is_dir():
        for syn_file in sorted(synsets_dir.glob("all.*")):
            if not syn_file.is_file():
                continue
            lang_name = syn_file.name.split(".", 1)[1].strip().lower()
            iso3 = canonicalize_lang_code(lang_name)
            if iso3 is None:
                continue
            for raw_line in syn_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or "null" in line.split("\t", 1)[0].lower():
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                sid_str = parts[0].strip()
                if not sid_str.isdigit():
                    continue
                iwn_id = int(sid_str)
                if not (0 <= iwn_id <= CILI_ID_MAX):
                    raise ValueError(f"pyiwn synset ID out of range: {iwn_id}")
                cid = iwn_to_cid.setdefault(iwn_id, IWN_ID_OFFSET + iwn_id)
                acc.register_concept(cid)
                for lemma in _split_synset_words(parts[1]):
                    acc.add_lemma(iso3, lemma, cid)

    rels_dir = iwn_dir / "synset_relations"
    if rels_dir.is_dir():
        for rel_file in sorted(rels_dir.iterdir()):
            if not rel_file.is_file() or "." not in rel_file.name:
                continue
            rel_name = rel_file.name.split(".", 1)[0].strip().lower()
            for raw_line in rel_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) != 2 or not parts[0].strip().isdigit():
                    continue
                src_iwn = int(parts[0].strip())
                u = iwn_to_cid.setdefault(src_iwn, IWN_ID_OFFSET + src_iwn)
                for tgt_s in parts[1].split(","):
                    ts = tgt_s.strip()
                    if not ts.isdigit():
                        continue
                    v = iwn_to_cid.setdefault(int(ts), IWN_ID_OFFSET + int(ts))
                    if u == v:
                        continue
                    if rel_name in ("hypernymy", "hypernym"):
                        # In pyiwn `hypernymy.<pos>`, `src_iwn` has hypernyms `target_ids`.
                        acc.add_hypernym_edge(u, v)
                    elif rel_name in ("hyponymy", "hyponym", "troponymy"):
                        acc.add_hypernym_edge(v, u)
                    elif rel_name in ("similar", "also_see"):
                        acc.add_symmetric_edge(u, v)


def ingest_thesaurus_toml(acc: ConceptGraphAccumulator, toml_path: Path) -> None:
    """Ingest domain thesaurus overlay TOML (`concept_id >= 1_000_000_000`)."""
    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    concepts = data.get("concepts", [])
    if not isinstance(concepts, list):
        raise ValueError(f"{toml_path}: 'concepts' must be an array of tables")

    seen_ids: set[int] = set()
    for entry in concepts:
        cid = int(entry["concept_id"])
        if cid < THESAURUS_ID_MIN:
            raise ValueError(
                f"{toml_path}: domain thesaurus concept_id {cid} must be >= {THESAURUS_ID_MIN}"
            )
        if cid in seen_ids:
            raise ValueError(f"{toml_path}: duplicate thesaurus concept_id {cid}")
        seen_ids.add(cid)
        acc.register_concept(cid)

        lemmas_tbl = entry.get("lemmas", {})
        if not isinstance(lemmas_tbl, dict):
            raise ValueError(f"{toml_path}: concept {cid} 'lemmas' must be a table")
        for lang_key, words in sorted(lemmas_tbl.items()):
            if not isinstance(words, list):
                raise ValueError(f"{toml_path}: concept {cid} lemmas[{lang_key!r}] must be a list")
            for w in words:
                acc.add_lemma(lang_key, str(w), cid)

        for rel_id in entry.get("related_concepts", []):
            peer = int(rel_id)
            if peer != cid:
                acc.add_symmetric_edge(cid, peer)


def ingest_mini_json(acc: ConceptGraphAccumulator, json_path: Path) -> None:
    """Ingest repository self-contained deterministic JSON concept resource."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    concepts = payload.get("concepts", [])
    if not isinstance(concepts, list):
        raise ValueError(f"{json_path}: 'concepts' must be a list")

    for item in concepts:
        cid = int(item["concept_id"])
        acc.register_concept(cid)
        if "depth" in item and item["depth"] is not None:
            acc.explicit_depths[cid] = int(item["depth"])

        lemmas_map = item.get("lemmas", {})
        for lang_key, words in sorted(lemmas_map.items()):
            for w in words:
                acc.add_lemma(lang_key, str(w), cid)

        for parent_id in item.get("hypernyms", []):
            acc.add_hypernym_edge(cid, int(parent_id))

        for peer_id in item.get("similar", []):
            acc.add_symmetric_edge(cid, int(peer_id))


def serialize_exsumci1(
    acc: ConceptGraphAccumulator,
    pruned_ids: set[int],
) -> tuple[bytes, dict[str, Any]]:
    """Serialize accumulated & pruned concept tables into deterministic `EXSUMCI1` bytes."""
    # Filter lemma table against `pruned_ids` and sort strictly by `(lang_bytes, lemma_bytes)`.
    filtered_lemmas: list[tuple[bytes, bytes, list[int]]] = []
    active_concepts: set[int] = set(cid for cid in acc.all_concepts if cid not in pruned_ids)
    per_lang_counts: dict[str, int] = collections.Counter()

    for (iso3, lemma_str), cid_set in acc.lemmas_by_lang.items():
        kept = sorted(cid for cid in cid_set if cid not in pruned_ids)
        if not kept:
            continue
        lang_b = iso3.encode("ascii")
        if not (1 <= len(lang_b) <= 7):
            raise ValueError(f"invalid canonical ISO language code length: {iso3!r}")
        lemma_b = lemma_str.encode("utf-8")
        if not lemma_b:
            continue
        filtered_lemmas.append((lang_b, lemma_b, kept))
        per_lang_counts[iso3] += 1
        active_concepts.update(kept)

    filtered_lemmas.sort(key=lambda item: (item[0], item[1]))

    # Section 1 buffers
    lemma_records_buf = bytearray()
    postings_list: list[int] = []
    string_arena = bytearray()

    for lang_b, lemma_b, cids in filtered_lemmas:
        padded_lang = lang_b + (b"\x00" * (7 - len(lang_b)))
        str_off = len(string_arena)
        str_len = len(lemma_b)
        string_arena.extend(lemma_b)

        post_start = len(postings_list)
        post_len = len(cids)
        postings_list.extend(cids)

        lemma_records_buf.extend(
            LEMMA_REC_STRUCT.pack(
                padded_lang,
                len(lang_b),
                str_off,
                str_len,
                post_start,
                post_len,
            )
        )

    postings_buf = bytearray()
    for cid in postings_list:
        postings_buf.extend(struct.pack("<Q", cid))

    section1_offset = HEADER_STRUCT.size  # 64
    raw_sec1_end = section1_offset + len(lemma_records_buf) + len(postings_buf) + len(string_arena)
    sec1_pad = (8 - (raw_sec1_end % 8)) % 8
    section2_offset = raw_sec1_end + sec1_pad

    # Section 2 CSR adjacency graph over all sorted `active_concepts`.
    sorted_nodes = sorted(active_concepts)
    active_set = set(sorted_nodes)

    nodes_buf = bytearray()
    for cid in sorted_nodes:
        nodes_buf.extend(struct.pack("<Q", cid))

    row_offsets: list[int] = [0]
    neighbors_list: list[int] = []
    for cid in sorted_nodes:
        nbrs = sorted(
            nb
            for nb in acc.undirected_neighbors.get(cid, ())
            if nb in active_set and nb != cid
        )
        neighbors_list.extend(nbrs)
        row_offsets.append(len(neighbors_list))

    offsets_buf = bytearray()
    for off in row_offsets:
        offsets_buf.extend(struct.pack("<I", off))
    if len(row_offsets) % 2 == 1:
        offsets_buf.extend(b"\x00\x00\x00\x00")

    neighbors_buf = bytearray()
    for nb in neighbors_list:
        neighbors_buf.extend(struct.pack("<Q", nb))

    total_file_bytes = section2_offset + len(nodes_buf) + len(offsets_buf) + len(neighbors_buf)

    header_bytes = HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        0,  # flags
        len(filtered_lemmas),
        len(postings_list),
        len(string_arena),
        len(sorted_nodes),
        len(neighbors_list),
        section1_offset,
        section2_offset,
        total_file_bytes,
        0,  # reserved
    )

    out = bytearray()
    out.extend(header_bytes)
    out.extend(lemma_records_buf)
    out.extend(postings_buf)
    out.extend(string_arena)
    out.extend(b"\x00" * sec1_pad)
    assert len(out) == section2_offset
    out.extend(nodes_buf)
    out.extend(offsets_buf)
    out.extend(neighbors_buf)
    assert len(out) == total_file_bytes

    final_bytes = bytes(out)
    sha256_hex = hashlib.sha256(final_bytes).hexdigest()

    stats: dict[str, Any] = {
        "format": "EXSUMCI1",
        "version": FORMAT_VERSION,
        "lemma_entry_count": len(filtered_lemmas),
        "concept_posting_count": len(postings_list),
        "active_concept_count": len(sorted_nodes),
        "pruned_concept_count": len(pruned_ids & acc.all_concepts),
        "directed_csr_edge_count": len(neighbors_list),
        "undirected_edge_count": len(neighbors_list) // 2,
        "per_language_lemma_counts": dict(sorted(per_lang_counts.items())),
        "total_file_bytes": total_file_bytes,
        "sha256": sha256_hex,
    }
    return final_bytes, stats


def parse_prune_ids(csv_arg: str | None) -> set[int]:
    if not csv_arg:
        return set()
    out: set[int] = set()
    for part in csv_arg.split(","):
        token = part.strip()
        if not token:
            continue
        cili = parse_cili_id(token)
        if cili is not None:
            out.add(cili)
        else:
            out.add(int(token))
    return out


def build_concept_index_from_args(args: argparse.Namespace) -> dict[str, Any]:
    has_any_input = any(
        [
            args.cygnet_sqlite,
            args.wn_lmf,
            args.iwn_dir,
            args.iwn_en_map,
            args.thesaurus_toml,
            args.mini_json,
        ]
    )
    if not has_any_input:
        raise ValueError(
            "at least one input source (--cygnet-sqlite, --wn-lmf, --iwn-dir, "
            "--iwn-en-map, --thesaurus-toml, --mini-json) is required"
        )

    acc = ConceptGraphAccumulator()

    for db_str in args.cygnet_sqlite or []:
        ingest_cygnet_sqlite(acc, Path(db_str))

    for lmf_str in args.wn_lmf or []:
        ingest_wn_lmf_path(acc, Path(lmf_str))

    for mini_str in args.mini_json or []:
        ingest_mini_json(acc, Path(mini_str))

    # Ingest `--iwn-en-map` bridges/TSVs before `--iwn-dir` so `iwn_id -> cili_id` mappings
    # unify `pyiwn` synsets onto standard CILI IDs whenever a PWN/CILI mapping exists.
    iwn_to_cid: dict[int, int] = {}
    for map_str in args.iwn_en_map or []:
        ingest_iwn_en_map_path(acc, Path(map_str), iwn_to_cid)

    for iwn_str in args.iwn_dir or []:
        ingest_pyiwn_dir(acc, Path(iwn_str), iwn_to_cid)

    for toml_str in args.thesaurus_toml or []:
        ingest_thesaurus_toml(acc, Path(toml_str))

    explicit_prunes = parse_prune_ids(args.prune_ids)
    pruned_ids = acc.compute_pruned_concepts(args.min_depth, explicit_prunes)
    binary_bytes, stats = serialize_exsumci1(acc, pruned_ids)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(binary_bytes)

    if args.stats_json:
        stats_path = Path(args.stats_json)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(
            json.dumps(stats, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compile multi-source lexical ontologies into static EXSUMCI1 binary format."
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Destination path for compiled concept_index.bin",
    )
    parser.add_argument(
        "--cygnet-sqlite",
        action="append",
        help="Cygnet SQLite database path (repeatable)",
    )
    parser.add_argument(
        "--wn-lmf",
        action="append",
        help="OMW 2.0 WN-LMF XML file or directory path (repeatable)",
    )
    parser.add_argument(
        "--iwn-dir",
        action="append",
        help="IndoWordNet (pyiwn) data directory containing synsets/ and synset_relations/",
    )
    parser.add_argument(
        "--iwn-en-map",
        action="append",
        help="IWN-En TSV, cili.tsv, JSON bridge file, or directory (repeatable)",
    )
    parser.add_argument(
        "--thesaurus-toml",
        action="append",
        help="Domain thesaurus overlay TOML path with concept_id >= 1_000_000_000 (repeatable)",
    )
    parser.add_argument(
        "--mini-json",
        action="append",
        help="Self-contained deterministic mini concept JSON path (repeatable)",
    )
    parser.add_argument(
        "--min-depth",
        type=int,
        default=3,
        help="Minimum taxonomy depth from abstract roots to retain (default: 3)",
    )
    parser.add_argument(
        "--prune-ids",
        default="",
        help="Comma-separated concept IDs (e.g. '1,2,i10') to prune explicitly",
    )
    parser.add_argument(
        "--stats-json",
        default=None,
        help="Optional output path for deterministic JSON build statistics",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress summary line on stdout",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    stats = build_concept_index_from_args(args)
    if not args.quiet:
        print(
            f"[build_concept_index] wrote {args.output} "
            f"({stats['total_file_bytes']} bytes, "
            f"lemmas={stats['lemma_entry_count']}, "
            f"concepts={stats['active_concept_count']}, "
            f"pruned={stats['pruned_concept_count']}, "
            f"undirected_edges={stats['undirected_edge_count']}, "
            f"sha256={stats['sha256']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
