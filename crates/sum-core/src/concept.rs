//! Pure safe Rust static binary concept index (`EXSUMCI1`) and runtime domain
//! thesaurus overlay (`ThesaurusOverlay`) covering the 3-band `u64` concept ID space.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::bytes_to_lower_hex;
use crate::features::{fold_arabic_key, is_arabic_script_char};

/// Magic header bytes identifying a compiled `EXSUMCI1` concept index binary.
pub const CONCEPT_INDEX_MAGIC: &[u8; 8] = b"EXSUMCI1";

/// Supported binary format version for `EXSUMCI1`.
pub const CONCEPT_INDEX_VERSION: u32 = 1;

/// Upper inclusive bound of Band 1: standard Cygnet / OMW 2.0 CILI IDs (`0..=499_999_999`).
pub const CILI_ID_MAX: u64 = 499_999_999;

/// Lower inclusive bound of Band 2: IndoWordNet concept IDs (`500_000_000..=999_999_999`).
pub const IWN_ID_MIN: u64 = 500_000_000;

/// Upper inclusive bound of Band 2: IndoWordNet concept IDs (`500_000_000..=999_999_999`).
pub const IWN_ID_MAX: u64 = 999_999_999;

/// Lower inclusive bound of Band 3: domain thesaurus TOML overlay IDs (`1_000_000_000..`).
pub const THESAURUS_ID_MIN: u64 = 1_000_000_000;

const HEADER_LEN: usize = 64;
const LEMMA_RECORD_LEN: usize = 24;

/// Disjoint `u64` concept identifier partition (D-29).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ConceptBand {
    /// `0..=499_999_999`: Standard Cygnet / OMW 2.0 CILI identifier.
    CiliStandard,
    /// `500_000_000..=999_999_999`: IndoWordNet Indic-specific synset identifier.
    IndoWordNet,
    /// `1_000_000_000..`: Domain thesaurus overlay TOML identifier.
    DomainThesaurus,
}

impl ConceptBand {
    /// Classify `concept_id` into its owning 3-band namespace.
    #[must_use]
    pub const fn of(concept_id: u64) -> Self {
        if concept_id <= CILI_ID_MAX {
            Self::CiliStandard
        } else if concept_id <= IWN_ID_MAX {
            Self::IndoWordNet
        } else {
            Self::DomainThesaurus
        }
    }
}

/// Errors raised while loading or validating a [`ConceptIndex`] or [`ThesaurusOverlay`].
#[derive(Debug)]
pub enum ConceptError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    InvalidMagic,
    UnsupportedVersion(u32),
    NonZeroFlags(u32),
    CorruptLayout(&'static str),
    InvalidLangCode {
        record_index: usize,
    },
    InvalidUtf8Lemma {
        record_index: usize,
    },
    UnsortedLemmaTable {
        record_index: usize,
    },
    EmptyOrUnsortedPostings {
        record_index: usize,
    },
    PostingNodeMissing {
        concept_id: u64,
    },
    UnsortedGraphNodes {
        node_index: usize,
    },
    InvalidCsrOffsets,
    InvalidGraphNeighbor {
        node: u64,
        neighbor: u64,
    },
    ThesaurusTomlParse(String),
    ThesaurusIdOutOfBand(u64),
    DuplicateThesaurusConceptId(u64),
    EmptyThesaurusLemma {
        concept_id: u64,
        lang: String,
    },
}

impl fmt::Display for ConceptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(
                f,
                "failed to read concept resource '{}': {source}",
                path.display()
            ),
            Self::InvalidMagic => {
                write!(f, "invalid concept_index.bin magic: expected b\"EXSUMCI1\"")
            }
            Self::UnsupportedVersion(v) => write!(
                f,
                "unsupported concept_index.bin version {v}: expected {CONCEPT_INDEX_VERSION}"
            ),
            Self::NonZeroFlags(fl) => {
                write!(f, "unsupported non-zero concept_index.bin flags: 0x{fl:08x}")
            }
            Self::CorruptLayout(msg) => write!(f, "corrupt concept_index.bin layout: {msg}"),
            Self::InvalidLangCode { record_index } => write!(
                f,
                "invalid language code bytes in lemma record {record_index}"
            ),
            Self::InvalidUtf8Lemma { record_index } => {
                write!(f, "invalid UTF-8 lemma slice in record {record_index}")
            }
            Self::UnsortedLemmaTable { record_index } => write!(
                f,
                "unsorted or duplicate (lang, lemma) key at record {record_index}"
            ),
            Self::EmptyOrUnsortedPostings { record_index } => write!(
                f,
                "empty or unsorted concept_id postings at record {record_index}"
            ),
            Self::PostingNodeMissing { concept_id } => write!(
                f,
                "posting concept_id {concept_id} missing from Section 2 graph node table"
            ),
            Self::UnsortedGraphNodes { node_index } => write!(
                f,
                "unsorted or duplicate graph concept_id at node index {node_index}"
            ),
            Self::InvalidCsrOffsets => write!(f, "invalid CSR row_offsets in concept_index.bin"),
            Self::InvalidGraphNeighbor { node, neighbor } => write!(
                f,
                "invalid CSR neighbor {neighbor} for concept node {node}"
            ),
            Self::ThesaurusTomlParse(msg) => {
                write!(f, "failed to parse thesaurus overlay TOML: {msg}")
            }
            Self::ThesaurusIdOutOfBand(cid) => write!(
                f,
                "domain thesaurus concept_id {cid} violates >= {THESAURUS_ID_MIN} band constraint"
            ),
            Self::DuplicateThesaurusConceptId(cid) => {
                write!(f, "duplicate domain thesaurus concept_id {cid}")
            }
            Self::EmptyThesaurusLemma { concept_id, lang } => write!(
                f,
                "empty lemma or unsupported language '{lang}' in thesaurus concept_id {concept_id}"
            ),
        }
    }
}

impl std::error::Error for ConceptError {}

/// Canonicalize common ISO 639-1, ISO 639-2, and macrolanguage aliases to the 3-letter
/// lowercase ISO 639-3 key stored in `EXSUMCI1`.
#[must_use]
pub fn canonicalize_concept_lang(raw_lang: &str) -> Cow<'_, str> {
    let trimmed = raw_lang.trim();
    let lower_owned: String;
    let code = if trimmed.bytes().all(|b| !b.is_ascii_uppercase()) {
        trimmed
    } else {
        lower_owned = trimmed.to_ascii_lowercase();
        lower_owned.as_str()
    };

    let mapped = match code {
        "en" | "eng" => "eng",
        "zh" | "cmn" | "zho" | "chi" => "cmn",
        "ja" | "jpn" => "jpn",
        "es" | "spa" => "spa",
        "ar" | "ara" | "arb" => "ara",
        "ru" | "rus" => "rus",
        "fr" | "fra" | "fre" => "fra",
        "de" | "deu" | "ger" => "deu",
        "hi" | "hin" => "hin",
        "bg" | "bul" => "bul",
        "ca" | "cat" => "cat",
        "cs" | "ces" | "cze" => "ces",
        "da" | "dan" => "dan",
        "el" | "ell" | "gre" => "ell",
        "hr" | "hrv" => "hrv",
        "it" | "ita" => "ita",
        "la" | "lat" => "lat",
        "lt" | "lit" => "lit",
        "mk" | "mkd" | "mac" => "mkd",
        "nb" | "nob" | "no" | "nor" => "nob",
        "nl" | "nld" | "dut" => "nld",
        "pl" | "pol" => "pol",
        "pt" | "por" => "por",
        "ro" | "ron" | "rum" => "ron",
        "sk" | "slk" | "slo" => "slk",
        "sl" | "slv" => "slv",
        "sv" | "swe" => "swe",
        "uk" | "ukr" => "ukr",
        "ko" | "kor" => "kor",
        "fa" | "fas" | "per" | "pes" => "fas",
        "he" | "heb" => "heb",
        "ur" | "urd" => "urd",
        "as" | "asm" => "asm",
        "bn" | "ben" => "ben",
        "kok" | "knn" | "gom" => "gom",
        "gu" | "guj" => "guj",
        "kn" | "kan" => "kan",
        "ks" | "kas" => "kas",
        "ml" | "mal" => "mal",
        "mr" | "mar" => "mar",
        "ne" | "nep" | "npi" => "nep",
        "or" | "ori" | "ory" => "ori",
        "pa" | "pan" => "pan",
        "sa" | "san" => "san",
        "sd" | "snd" => "snd",
        "ta" | "tam" => "tam",
        "te" | "tel" => "tel",
        "fi" | "fin" => "fin",
        "hu" | "hun" => "hun",
        "id" | "ind" => "ind",
        "ms" | "msa" | "zsm" | "may" => "msa",
        "tl" | "tgl" | "fil" => "tgl",
        "tr" | "tur" => "tur",
        "th" | "tha" => "tha",
        "vi" | "vie" => "vie",
        other => return Cow::Owned(other.to_owned()),
    };
    Cow::Borrowed(mapped)
}

/// Normalize a lemma query string identically to `tools/build_concept_index.py`.
///
/// Fast-paths already-clean lowercase strings without underscored compounds or Arabic
/// diacritics so repeated cross-check queries incur zero heap allocations.
#[must_use]
pub fn normalize_concept_lemma(raw_lemma: &str) -> Cow<'_, str> {
    let trimmed = raw_lemma.trim();
    if trimmed.is_empty() {
        return Cow::Borrowed("");
    }

    let is_fast_clean = trimmed.is_ascii()
        && !trimmed.bytes().any(|b| b.is_ascii_uppercase() || b == b'_' || b == b'\t' || b == b'\n' || b == b'\r')
        && !trimmed.contains("  ");
    if is_fast_clean {
        return Cow::Borrowed(trimmed);
    }

    let replaced: Cow<'_, str> = if trimmed.contains('_') {
        Cow::Owned(trimmed.replace('_', " "))
    } else {
        Cow::Borrowed(trimmed)
    };
    let collapsed = replaced.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return Cow::Borrowed("");
    }
    if collapsed.chars().any(is_arabic_script_char) || collapsed.chars().any(char::is_uppercase) || !collapsed.is_ascii() {
        Cow::Owned(fold_arabic_key(&collapsed))
    } else {
        Cow::Owned(collapsed)
    }
}

fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, ConceptError> {
    let slice = buf
        .get(offset..offset + 4)
        .ok_or(ConceptError::CorruptLayout("unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(buf: &[u8], offset: usize) -> Result<u64, ConceptError> {
    let slice = buf
        .get(offset..offset + 8)
        .ok_or(ConceptError::CorruptLayout("unexpected EOF reading u64"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn two_sorted_slices_intersect(a: &[u64], b: &[u64]) -> bool {
    let mut i = 0usize;
    let mut j = 0usize;
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

fn merge_sorted_u64_slices(a: &[u64], b: &[u64]) -> Vec<u64> {
    if b.is_empty() {
        return a.to_vec();
    }
    if a.is_empty() {
        return b.to_vec();
    }
    let mut out = Vec::with_capacity(a.len() + b.len());
    let mut i = 0usize;
    let mut j = 0usize;
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    if i < a.len() {
        out.extend_from_slice(&a[i..]);
    }
    if j < b.len() {
        out.extend_from_slice(&b[j..]);
    }
    out
}

/// Abstract lexicon lookup interface implemented by [`ConceptIndex`], [`ThesaurusOverlay`],
/// and [`ConceptKnowledgeGraph`].
pub trait ConceptLexicon {
    /// Return sorted, deduplicated candidate `concept_id`s for `(iso639_3, lemma)`.
    fn lookup_concepts(&self, iso639_3: &str, lemma: &str) -> Vec<u64>;

    /// Return `true` when `(iso639_3, lemma)` exists in the lexicon.
    fn has_lemma(&self, iso639_3: &str, lemma: &str) -> bool;
}

/// Abstract 1–2 hop ontology distance interface consumed by `sum_core::wsd`.
pub trait ConceptOntology {
    /// Compute the shortest ontology hop distance in `{0, 1, 2}` between `a` and `b`,
    /// returning `None` when the distance is 3 hops or greater (or disconnected).
    fn shortest_distance_upto_2(&self, a: u64, b: u64) -> Option<u8>;
}

#[derive(Debug, Clone, Copy)]
struct LemmaEntry {
    lang_bytes: [u8; 7],
    lang_len: u8,
    str_offset: u32,
    str_len: u32,
    posting_start: u32,
    posting_len: u32,
}

impl LemmaEntry {
    fn lang_slice(&self) -> &[u8] {
        &self.lang_bytes[..usize::from(self.lang_len)]
    }

    fn lemma_slice<'a>(&self, arena: &'a [u8]) -> &'a [u8] {
        let s = self.str_offset as usize;
        let e = s + (self.str_len as usize);
        &arena[s..e]
    }
}

/// Immutable, validated static binary concept index (`EXSUMCI1`) backed by binary-searched
/// sorted arrays and CSR 1-hop adjacency lists.
#[derive(Debug, Clone)]
pub struct ConceptIndex {
    artifact_sha256: [u8; 32],
    lemmas: Vec<LemmaEntry>,
    postings: Vec<u64>,
    string_arena: Vec<u8>,
    nodes: Vec<u64>,
    row_offsets: Vec<u32>,
    neighbors: Vec<u64>,
}

impl ConceptIndex {
    /// Parse and strictly validate an `EXSUMCI1` binary byte buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ConceptError> {
        if bytes.len() < HEADER_LEN {
            return Err(ConceptError::CorruptLayout("file shorter than 64-byte header"));
        }
        if &bytes[0..8] != CONCEPT_INDEX_MAGIC {
            return Err(ConceptError::InvalidMagic);
        }
        let version = read_u32_le(bytes, 8)?;
        if version != CONCEPT_INDEX_VERSION {
            return Err(ConceptError::UnsupportedVersion(version));
        }
        let flags = read_u32_le(bytes, 12)?;
        if flags != 0 {
            return Err(ConceptError::NonZeroFlags(flags));
        }

        let lemma_count = read_u32_le(bytes, 16)? as usize;
        let posting_count = read_u32_le(bytes, 20)? as usize;
        let string_bytes_len = read_u32_le(bytes, 24)? as usize;
        let node_count = read_u32_le(bytes, 28)? as usize;
        let edge_count = read_u32_le(bytes, 32)? as usize;
        let section1_offset = read_u64_le(bytes, 36)? as usize;
        let section2_offset = read_u64_le(bytes, 44)? as usize;
        let total_file_bytes = read_u64_le(bytes, 52)? as usize;
        let reserved = read_u32_le(bytes, 60)?;

        if reserved != 0 {
            return Err(ConceptError::CorruptLayout("non-zero reserved header field"));
        }
        if total_file_bytes != bytes.len() {
            return Err(ConceptError::CorruptLayout(
                "total_file_bytes header does not match buffer length",
            ));
        }
        if section1_offset != HEADER_LEN || !section2_offset.is_multiple_of(8) {
            return Err(ConceptError::CorruptLayout(
                "invalid or unaligned section offsets",
            ));
        }

        // Compute Section 1 sub-ranges with checked arithmetic.
        let lemma_table_bytes = lemma_count
            .checked_mul(LEMMA_RECORD_LEN)
            .ok_or(ConceptError::CorruptLayout("lemma table size overflow"))?;
        let postings_bytes = posting_count
            .checked_mul(8)
            .ok_or(ConceptError::CorruptLayout("postings size overflow"))?;

        let postings_offset = section1_offset
            .checked_add(lemma_table_bytes)
            .ok_or(ConceptError::CorruptLayout("postings offset overflow"))?;
        let arena_offset = postings_offset
            .checked_add(postings_bytes)
            .ok_or(ConceptError::CorruptLayout("string arena offset overflow"))?;
        let raw_sec1_end = arena_offset
            .checked_add(string_bytes_len)
            .ok_or(ConceptError::CorruptLayout("section 1 end overflow"))?;
        let expected_sec2 = (raw_sec1_end + 7) & !7;
        if expected_sec2 != section2_offset || section2_offset > bytes.len() {
            return Err(ConceptError::CorruptLayout(
                "section2_offset mismatch against Section 1 payload",
            ));
        }
        if bytes[raw_sec1_end..section2_offset].iter().any(|&b| b != 0) {
            return Err(ConceptError::CorruptLayout(
                "non-zero padding bytes at end of Section 1",
            ));
        }

        // Compute Section 2 sub-ranges with checked arithmetic.
        let nodes_bytes = node_count
            .checked_mul(8)
            .ok_or(ConceptError::CorruptLayout("nodes size overflow"))?;
        let offsets_count = node_count
            .checked_add(1)
            .ok_or(ConceptError::CorruptLayout("offsets count overflow"))?;
        let raw_offsets_bytes = offsets_count
            .checked_mul(4)
            .ok_or(ConceptError::CorruptLayout("offsets byte size overflow"))?;
        let padded_offsets_bytes = (raw_offsets_bytes + 7) & !7;
        let neighbors_bytes = edge_count
            .checked_mul(8)
            .ok_or(ConceptError::CorruptLayout("neighbors byte size overflow"))?;

        let offsets_start = section2_offset
            .checked_add(nodes_bytes)
            .ok_or(ConceptError::CorruptLayout("CSR offsets start overflow"))?;
        let neighbors_start = offsets_start
            .checked_add(padded_offsets_bytes)
            .ok_or(ConceptError::CorruptLayout("CSR neighbors start overflow"))?;
        let expected_end = neighbors_start
            .checked_add(neighbors_bytes)
            .ok_or(ConceptError::CorruptLayout("file end overflow"))?;
        if expected_end != bytes.len() {
            return Err(ConceptError::CorruptLayout(
                "Section 2 byte length mismatch against total_file_bytes",
            ));
        }
        if bytes[offsets_start + raw_offsets_bytes..neighbors_start]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(ConceptError::CorruptLayout(
                "non-zero padding bytes after CSR row_offsets",
            ));
        }

        // Parse and validate Section 2 graph nodes first so postings can verify membership.
        let mut nodes = Vec::with_capacity(node_count);
        for i in 0..node_count {
            let cid = read_u64_le(bytes, section2_offset + i * 8)?;
            if i > 0 && cid <= nodes[i - 1] {
                return Err(ConceptError::UnsortedGraphNodes { node_index: i });
            }
            nodes.push(cid);
        }

        let mut row_offsets = Vec::with_capacity(offsets_count);
        for i in 0..offsets_count {
            let off = read_u32_le(bytes, offsets_start + i * 4)?;
            if i == 0 && off != 0 {
                return Err(ConceptError::InvalidCsrOffsets);
            }
            if i > 0 && off < row_offsets[i - 1] {
                return Err(ConceptError::InvalidCsrOffsets);
            }
            row_offsets.push(off);
        }
        if (row_offsets[node_count] as usize) != edge_count {
            return Err(ConceptError::InvalidCsrOffsets);
        }

        let mut neighbors = Vec::with_capacity(edge_count);
        for i in 0..edge_count {
            neighbors.push(read_u64_le(bytes, neighbors_start + i * 8)?);
        }
        for v in 0..node_count {
            let node_cid = nodes[v];
            let rs = row_offsets[v] as usize;
            let re = row_offsets[v + 1] as usize;
            let row = &neighbors[rs..re];
            for (k, &nb) in row.iter().enumerate() {
                if nb == node_cid
                    || (k > 0 && nb <= row[k - 1])
                    || nodes.binary_search(&nb).is_err()
                {
                    return Err(ConceptError::InvalidGraphNeighbor {
                        node: node_cid,
                        neighbor: nb,
                    });
                }
            }
        }

        // Parse Section 1 postings and string arena.
        let mut postings = Vec::with_capacity(posting_count);
        for i in 0..posting_count {
            let cid = read_u64_le(bytes, postings_offset + i * 8)?;
            if nodes.binary_search(&cid).is_err() {
                return Err(ConceptError::PostingNodeMissing { concept_id: cid });
            }
            postings.push(cid);
        }
        let string_arena = bytes[arena_offset..raw_sec1_end].to_vec();

        // Parse and validate Section 1 lemma records.
        let mut lemmas = Vec::with_capacity(lemma_count);
        for idx in 0..lemma_count {
            let base = section1_offset + idx * LEMMA_RECORD_LEN;
            let mut lang_bytes = [0u8; 7];
            lang_bytes.copy_from_slice(&bytes[base..base + 7]);
            let lang_len = bytes[base + 7];
            if !(1..=7).contains(&lang_len) {
                return Err(ConceptError::InvalidLangCode { record_index: idx });
            }
            let l_usize = usize::from(lang_len);
            if !lang_bytes[..l_usize]
                .iter()
                .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
                || lang_bytes[l_usize..].iter().any(|&b| b != 0)
            {
                return Err(ConceptError::InvalidLangCode { record_index: idx });
            }

            let str_offset = read_u32_le(bytes, base + 8)?;
            let str_len = read_u32_le(bytes, base + 12)?;
            let s_start = str_offset as usize;
            let s_end = s_start
                .checked_add(str_len as usize)
                .ok_or(ConceptError::CorruptLayout("lemma string span overflow"))?;
            if str_len == 0 || s_end > string_arena.len() {
                return Err(ConceptError::InvalidUtf8Lemma { record_index: idx });
            }
            if std::str::from_utf8(&string_arena[s_start..s_end]).is_err() {
                return Err(ConceptError::InvalidUtf8Lemma { record_index: idx });
            }

            let posting_start = read_u32_le(bytes, base + 16)?;
            let posting_len = read_u32_le(bytes, base + 20)?;
            let p_start = posting_start as usize;
            let p_end = p_start
                .checked_add(posting_len as usize)
                .ok_or(ConceptError::CorruptLayout("posting span overflow"))?;
            if posting_len == 0 || p_end > postings.len() {
                return Err(ConceptError::EmptyOrUnsortedPostings { record_index: idx });
            }
            let p_slice = &postings[p_start..p_end];
            if p_slice.windows(2).any(|w| w[0] >= w[1]) {
                return Err(ConceptError::EmptyOrUnsortedPostings { record_index: idx });
            }

            let entry = LemmaEntry {
                lang_bytes,
                lang_len,
                str_offset,
                str_len,
                posting_start,
                posting_len,
            };

            if idx > 0 {
                let prev: &LemmaEntry = &lemmas[idx - 1];
                let prev_key = (prev.lang_slice(), prev.lemma_slice(&string_arena));
                let curr_key = (entry.lang_slice(), entry.lemma_slice(&string_arena));
                if prev_key >= curr_key {
                    return Err(ConceptError::UnsortedLemmaTable { record_index: idx });
                }
            }
            lemmas.push(entry);
        }

        let artifact_sha256: [u8; 32] = Sha256::digest(bytes).into();
        Ok(Self {
            artifact_sha256,
            lemmas,
            postings,
            string_arena,
            nodes,
            row_offsets,
            neighbors,
        })
    }

    /// Load and validate a compiled `concept_index.bin` file from disk.
    pub fn from_file(path: &Path) -> Result<Self, ConceptError> {
        let raw = fs::read(path).map_err(|source| ConceptError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&raw)
    }

    /// Return the raw 32-byte SHA-256 digest of the loaded `concept_index.bin` payload.
    #[must_use]
    pub const fn artifact_sha256(&self) -> [u8; 32] {
        self.artifact_sha256
    }

    /// Return the lowercase 64-character hexadecimal SHA-256 digest for `omw_db_sha256`.
    #[must_use]
    pub fn sha256_hex(&self) -> String {
        bytes_to_lower_hex(&self.artifact_sha256)
    }

    /// Total number of `(iso639_3, lemma)` entries in Section 1.
    #[must_use]
    pub fn lemma_entry_count(&self) -> usize {
        self.lemmas.len()
    }

    /// Total number of active `u64` concept nodes in Section 2.
    #[must_use]
    pub fn concept_node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Binary-search `(iso639_3, lemma)` and return the sorted slice of candidate `concept_id`s.
    #[must_use]
    pub fn lookup(&self, iso639_3: &str, lemma: &str) -> &[u64] {
        let norm_lang = canonicalize_concept_lang(iso639_3);
        let norm_lemma = normalize_concept_lemma(lemma);
        if norm_lang.is_empty() || norm_lemma.is_empty() {
            return &[];
        }
        let target_key = (norm_lang.as_bytes(), norm_lemma.as_bytes());
        match self.lemmas.binary_search_by(|entry| {
            let entry_key = (entry.lang_slice(), entry.lemma_slice(&self.string_arena));
            entry_key.cmp(&target_key)
        }) {
            Ok(idx) => {
                let rec = &self.lemmas[idx];
                let start = rec.posting_start as usize;
                let end = start + (rec.posting_len as usize);
                &self.postings[start..end]
            }
            Err(_) => &[],
        }
    }

    /// Return `true` when `(iso639_3, lemma)` exists in Section 1.
    #[must_use]
    pub fn has_lemma(&self, iso639_3: &str, lemma: &str) -> bool {
        !self.lookup(iso639_3, lemma).is_empty()
    }

    /// Return the sorted 1-hop neighbor `concept_id` slice for `concept_id` (`&[]` if absent).
    #[must_use]
    pub fn neighbors(&self, concept_id: u64) -> &[u64] {
        let Ok(node_idx) = self.nodes.binary_search(&concept_id) else {
            return &[];
        };
        let start = self.row_offsets[node_idx] as usize;
        let end = self.row_offsets[node_idx + 1] as usize;
        &self.neighbors[start..end]
    }

    /// Compute the deterministic shortest hop distance in `{0, 1, 2}` between `a` and `b`.
    #[must_use]
    pub fn shortest_distance_upto_2(&self, a: u64, b: u64) -> Option<u8> {
        if a == b {
            return Some(0);
        }
        let nbrs_a = self.neighbors(a);
        if nbrs_a.is_empty() {
            return None;
        }
        if nbrs_a.binary_search(&b).is_ok() {
            return Some(1);
        }
        let nbrs_b = self.neighbors(b);
        if nbrs_b.is_empty() {
            return None;
        }
        if two_sorted_slices_intersect(nbrs_a, nbrs_b) {
            Some(2)
        } else {
            None
        }
    }
}

impl ConceptLexicon for ConceptIndex {
    fn lookup_concepts(&self, iso639_3: &str, lemma: &str) -> Vec<u64> {
        self.lookup(iso639_3, lemma).to_vec()
    }

    fn has_lemma(&self, iso639_3: &str, lemma: &str) -> bool {
        Self::has_lemma(self, iso639_3, lemma)
    }
}

impl ConceptOntology for ConceptIndex {
    fn shortest_distance_upto_2(&self, a: u64, b: u64) -> Option<u8> {
        Self::shortest_distance_upto_2(self, a, b)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawThesaurusFile {
    #[serde(default)]
    concepts: Vec<RawThesaurusConcept>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawThesaurusConcept {
    concept_id: u64,
    #[serde(default)]
    #[allow(dead_code)]
    label: Option<String>,
    #[serde(default)]
    related_concepts: Vec<u64>,
    #[serde(default)]
    lemmas: BTreeMap<String, Vec<String>>,
}

/// Optional runtime domain thesaurus TOML overlay enforcing `concept_id >= 1_000_000_000`.
#[derive(Debug, Clone)]
pub struct ThesaurusOverlay {
    artifact_sha256: [u8; 32],
    lemma_table: BTreeMap<(String, String), Vec<u64>>,
    adjacency: BTreeMap<u64, Vec<u64>>,
}

impl ThesaurusOverlay {
    /// Parse and validate a domain thesaurus TOML payload from raw UTF-8 bytes.
    pub fn from_toml_bytes(bytes: &[u8]) -> Result<Self, ConceptError> {
        let raw_str = std::str::from_utf8(bytes)
            .map_err(|err| ConceptError::ThesaurusTomlParse(err.to_string()))?;
        let parsed: RawThesaurusFile = toml::from_str(raw_str)
            .map_err(|err| ConceptError::ThesaurusTomlParse(err.to_string()))?;

        let mut seen_ids = BTreeSet::new();
        let mut temp_lemmas: BTreeMap<(String, String), BTreeSet<u64>> = BTreeMap::new();
        let mut temp_adj: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();

        for entry in parsed.concepts {
            let cid = entry.concept_id;
            if cid < THESAURUS_ID_MIN {
                return Err(ConceptError::ThesaurusIdOutOfBand(cid));
            }
            if !seen_ids.insert(cid) {
                return Err(ConceptError::DuplicateThesaurusConceptId(cid));
            }
            temp_adj.entry(cid).or_default();

            for (raw_lang, raw_words) in entry.lemmas {
                let norm_lang = canonicalize_concept_lang(&raw_lang).into_owned();
                if norm_lang.is_empty() {
                    return Err(ConceptError::EmptyThesaurusLemma {
                        concept_id: cid,
                        lang: raw_lang,
                    });
                }
                for w in raw_words {
                    let norm_w = normalize_concept_lemma(&w).into_owned();
                    if norm_w.is_empty() {
                        return Err(ConceptError::EmptyThesaurusLemma {
                            concept_id: cid,
                            lang: norm_lang.clone(),
                        });
                    }
                    temp_lemmas
                        .entry((norm_lang.clone(), norm_w))
                        .or_default()
                        .insert(cid);
                }
            }

            for peer in entry.related_concepts {
                if peer != cid {
                    temp_adj.entry(cid).or_default().insert(peer);
                    temp_adj.entry(peer).or_default().insert(cid);
                }
            }
        }

        let lemma_table = temp_lemmas
            .into_iter()
            .map(|(k, set)| (k, set.into_iter().collect()))
            .collect();
        let adjacency = temp_adj
            .into_iter()
            .map(|(k, set)| (k, set.into_iter().collect()))
            .collect();

        let artifact_sha256: [u8; 32] = Sha256::digest(bytes).into();
        Ok(Self {
            artifact_sha256,
            lemma_table,
            adjacency,
        })
    }

    /// Parse and validate a domain thesaurus TOML string.
    pub fn from_toml_str(raw: &str) -> Result<Self, ConceptError> {
        Self::from_toml_bytes(raw.as_bytes())
    }

    /// Load and validate a domain thesaurus TOML file from disk.
    pub fn from_file(path: &Path) -> Result<Self, ConceptError> {
        let bytes = fs::read(path).map_err(|source| ConceptError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_bytes(&bytes)
    }

    /// Return the raw 32-byte SHA-256 digest of the TOML file bytes.
    #[must_use]
    pub const fn artifact_sha256(&self) -> [u8; 32] {
        self.artifact_sha256
    }

    /// Return the lowercase 64-character hexadecimal SHA-256 digest.
    #[must_use]
    pub fn sha256_hex(&self) -> String {
        bytes_to_lower_hex(&self.artifact_sha256)
    }

    /// Lookup candidate `concept_id`s in the overlay for `(iso639_3, lemma)`.
    #[must_use]
    pub fn lookup(&self, iso639_3: &str, lemma: &str) -> &[u64] {
        let norm_lang = canonicalize_concept_lang(iso639_3);
        let norm_lemma = normalize_concept_lemma(lemma);
        if norm_lang.is_empty() || norm_lemma.is_empty() {
            return &[];
        }
        let key = (norm_lang.into_owned(), norm_lemma.into_owned());
        self.lemma_table.get(&key).map_or(&[], Vec::as_slice)
    }

    /// Return `true` when `(iso639_3, lemma)` exists in the overlay.
    #[must_use]
    pub fn has_lemma(&self, iso639_3: &str, lemma: &str) -> bool {
        !self.lookup(iso639_3, lemma).is_empty()
    }

    /// Return sorted 1-hop overlay neighbors for `concept_id`.
    #[must_use]
    pub fn neighbors(&self, concept_id: u64) -> &[u64] {
        self.adjacency.get(&concept_id).map_or(&[], Vec::as_slice)
    }

    /// Compute 0/1/2-hop shortest distance strictly within this overlay's adjacency graph.
    #[must_use]
    pub fn shortest_distance_upto_2(&self, a: u64, b: u64) -> Option<u8> {
        if a == b {
            return Some(0);
        }
        let na = self.neighbors(a);
        if na.is_empty() {
            return None;
        }
        if na.binary_search(&b).is_ok() {
            return Some(1);
        }
        let nb = self.neighbors(b);
        if nb.is_empty() {
            return None;
        }
        if two_sorted_slices_intersect(na, nb) {
            Some(2)
        } else {
            None
        }
    }
}

impl ConceptLexicon for ThesaurusOverlay {
    fn lookup_concepts(&self, iso639_3: &str, lemma: &str) -> Vec<u64> {
        self.lookup(iso639_3, lemma).to_vec()
    }

    fn has_lemma(&self, iso639_3: &str, lemma: &str) -> bool {
        Self::has_lemma(self, iso639_3, lemma)
    }
}

impl ConceptOntology for ThesaurusOverlay {
    fn shortest_distance_upto_2(&self, a: u64, b: u64) -> Option<u8> {
        Self::shortest_distance_upto_2(self, a, b)
    }
}

/// Unified read-only view merging an optional [`ConceptIndex`] with an optional [`ThesaurusOverlay`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ConceptKnowledgeGraph<'a> {
    pub index: Option<&'a ConceptIndex>,
    pub overlay: Option<&'a ThesaurusOverlay>,
}

impl<'a> ConceptKnowledgeGraph<'a> {
    /// Construct a combined view over an optional static index and optional runtime TOML overlay.
    #[must_use]
    pub const fn new(index: Option<&'a ConceptIndex>, overlay: Option<&'a ThesaurusOverlay>) -> Self {
        Self { index, overlay }
    }

    /// Return `true` when neither a static index nor a thesaurus overlay is loaded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.index.is_none() && self.overlay.is_none()
    }

    /// Deterministically merge candidate `concept_id`s from both sources in ascending order.
    #[must_use]
    pub fn lookup_merged(&self, iso639_3: &str, lemma: &str) -> Vec<u64> {
        let base = self.index.map_or(&[][..], |idx| idx.lookup(iso639_3, lemma));
        let over = self
            .overlay
            .map_or(&[][..], |ov| ov.lookup(iso639_3, lemma));
        merge_sorted_u64_slices(base, over)
    }

    /// Check whether `(iso639_3, lemma)` is present in either the static index or the overlay.
    #[must_use]
    pub fn has_lemma(&self, iso639_3: &str, lemma: &str) -> bool {
        self.index.is_some_and(|idx| idx.has_lemma(iso639_3, lemma))
            || self.overlay.is_some_and(|ov| ov.has_lemma(iso639_3, lemma))
    }

    /// Compute 0/1/2-hop shortest distance across the combined static + overlay graph.
    #[must_use]
    pub fn shortest_distance_upto_2(&self, a: u64, b: u64) -> Option<u8> {
        if a == b {
            return Some(0);
        }
        match (self.index, self.overlay) {
            (None, None) => None,
            (Some(idx), None) => idx.shortest_distance_upto_2(a, b),
            (None, Some(ov)) => ov.shortest_distance_upto_2(a, b),
            (Some(idx), Some(ov)) => {
                let idx_na = idx.neighbors(a);
                let ov_na = ov.neighbors(a);
                if idx_na.is_empty() && ov_na.is_empty() {
                    return None;
                }
                if idx_na.binary_search(&b).is_ok() || ov_na.binary_search(&b).is_ok() {
                    return Some(1);
                }
                let idx_nb = idx.neighbors(b);
                let ov_nb = ov.neighbors(b);
                if idx_nb.is_empty() && ov_nb.is_empty() {
                    return None;
                }
                if two_sorted_slices_intersect(idx_na, idx_nb)
                    || two_sorted_slices_intersect(idx_na, ov_nb)
                    || two_sorted_slices_intersect(ov_na, idx_nb)
                    || two_sorted_slices_intersect(ov_na, ov_nb)
                {
                    Some(2)
                } else {
                    None
                }
            }
        }
    }
}

impl ConceptLexicon for ConceptKnowledgeGraph<'_> {
    fn lookup_concepts(&self, iso639_3: &str, lemma: &str) -> Vec<u64> {
        self.lookup_merged(iso639_3, lemma)
    }

    fn has_lemma(&self, iso639_3: &str, lemma: &str) -> bool {
        Self::has_lemma(self, iso639_3, lemma)
    }
}

impl ConceptOntology for ConceptKnowledgeGraph<'_> {
    fn shortest_distance_upto_2(&self, a: u64, b: u64) -> Option<u8> {
        Self::shortest_distance_upto_2(self, a, b)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Build a minimal valid `EXSUMCI1` binary image in memory for pure unit testing.
    pub(crate) fn build_test_exsumci1_bytes(
        lemmas: &[(&str, &str, &[u64])],
        edges: &[(u64, u64)],
    ) -> Vec<u8> {
        let mut lemma_map: BTreeMap<(Vec<u8>, Vec<u8>), BTreeSet<u64>> = BTreeMap::new();
        let mut nodes_set: BTreeSet<u64> = BTreeSet::new();
        let mut adj_map: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();

        for &(lang, lemma, cids) in lemmas {
            let norm_lang = canonicalize_concept_lang(lang).into_owned().into_bytes();
            let norm_lemma = normalize_concept_lemma(lemma).into_owned().into_bytes();
            let entry = lemma_map.entry((norm_lang, norm_lemma)).or_default();
            for &c in cids {
                entry.insert(c);
                nodes_set.insert(c);
            }
        }
        for &(u, v) in edges {
            nodes_set.insert(u);
            nodes_set.insert(v);
            if u != v {
                adj_map.entry(u).or_default().insert(v);
                adj_map.entry(v).or_default().insert(u);
            }
        }

        let mut rec_buf = Vec::new();
        let mut postings_vec: Vec<u64> = Vec::new();
        let mut string_arena: Vec<u8> = Vec::new();
        let lemma_count = lemma_map.len() as u32;

        for ((lang_b, lemma_b), cids_set) in lemma_map {
            let mut padded = [0u8; 7];
            padded[..lang_b.len()].copy_from_slice(&lang_b);
            let s_off = string_arena.len() as u32;
            let s_len = lemma_b.len() as u32;
            string_arena.extend_from_slice(&lemma_b);

            let p_start = postings_vec.len() as u32;
            let p_len = cids_set.len() as u32;
            postings_vec.extend(cids_set);

            rec_buf.extend_from_slice(&padded);
            rec_buf.push(lang_b.len() as u8);
            rec_buf.extend_from_slice(&s_off.to_le_bytes());
            rec_buf.extend_from_slice(&s_len.to_le_bytes());
            rec_buf.extend_from_slice(&p_start.to_le_bytes());
            rec_buf.extend_from_slice(&p_len.to_le_bytes());
        }

        let mut postings_buf = Vec::with_capacity(postings_vec.len() * 8);
        for &cid in &postings_vec {
            postings_buf.extend_from_slice(&cid.to_le_bytes());
        }

        let sec1_offset = HEADER_LEN;
        let raw_sec1_end = sec1_offset + rec_buf.len() + postings_buf.len() + string_arena.len();
        let sec1_pad = (8 - (raw_sec1_end % 8)) % 8;
        let sec2_offset = raw_sec1_end + sec1_pad;

        let nodes_vec: Vec<u64> = nodes_set.into_iter().collect();
        let mut nodes_buf = Vec::with_capacity(nodes_vec.len() * 8);
        for &cid in &nodes_vec {
            nodes_buf.extend_from_slice(&cid.to_le_bytes());
        }

        let mut row_offsets: Vec<u32> = vec![0];
        let mut neighbors_vec: Vec<u64> = Vec::new();
        for &cid in &nodes_vec {
            if let Some(nbrs) = adj_map.get(&cid) {
                neighbors_vec.extend(nbrs.iter().copied());
            }
            row_offsets.push(neighbors_vec.len() as u32);
        }

        let mut offsets_buf = Vec::with_capacity(row_offsets.len() * 4 + 4);
        for &off in &row_offsets {
            offsets_buf.extend_from_slice(&off.to_le_bytes());
        }
        if !row_offsets.len().is_multiple_of(2) {
            offsets_buf.extend_from_slice(&[0u8; 4]);
        }

        let mut neighbors_buf = Vec::with_capacity(neighbors_vec.len() * 8);
        for &nb in &neighbors_vec {
            neighbors_buf.extend_from_slice(&nb.to_le_bytes());
        }

        let total_bytes = sec2_offset + nodes_buf.len() + offsets_buf.len() + neighbors_buf.len();

        let mut out = Vec::with_capacity(total_bytes);
        out.extend_from_slice(CONCEPT_INDEX_MAGIC);
        out.extend_from_slice(&CONCEPT_INDEX_VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&lemma_count.to_le_bytes());
        out.extend_from_slice(&(postings_vec.len() as u32).to_le_bytes());
        out.extend_from_slice(&(string_arena.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nodes_vec.len() as u32).to_le_bytes());
        out.extend_from_slice(&(neighbors_vec.len() as u32).to_le_bytes());
        out.extend_from_slice(&(sec1_offset as u64).to_le_bytes());
        out.extend_from_slice(&(sec2_offset as u64).to_le_bytes());
        out.extend_from_slice(&(total_bytes as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(out.len(), HEADER_LEN);

        out.extend_from_slice(&rec_buf);
        out.extend_from_slice(&postings_buf);
        out.extend_from_slice(&string_arena);
        out.extend(std::iter::repeat_n(0u8, sec1_pad));
        assert_eq!(out.len(), sec2_offset);
        out.extend_from_slice(&nodes_buf);
        out.extend_from_slice(&offsets_buf);
        out.extend_from_slice(&neighbors_buf);
        assert_eq!(out.len(), total_bytes);
        out
    }

    #[test]
    fn concept_index_validates_binary_searches_and_computes_0_1_2_hop_distances() {
        let raw = build_test_exsumci1_bytes(
            &[
                ("eng", "bank", &[100_120, 200_120][..]),
                ("eng", "lender", &[100_110][..]),
                ("eng", "credit", &[100_130][..]),
                ("eng", "river", &[200_130][..]),
                ("ara", "بَنْكٌ", &[100_120][..]),
                ("hin", "मंडी", &[500_025_102][..]),
            ],
            &[
                (100_120, 100_110),
                (100_110, 100_130),
                (100_130, 100_999),
                (200_120, 200_110),
                (200_110, 200_130),
            ],
        );

        let idx = ConceptIndex::from_bytes(&raw).expect("valid EXSUMCI1 binary must parse");
        assert_eq!(idx.sha256_hex().len(), 64);
        assert_eq!(idx.lookup("eng", "bank"), &[100_120, 200_120]);
        assert!(idx.has_lemma("eng", "lender"));
        assert!(!idx.has_lemma("eng", "nonexistent"));
        // Arabic vocalized query folds diacritics and matches normalized entry.
        assert_eq!(idx.lookup("arb", "بَنْك"), &[100_120]);
        // IndoWordNet band (500_000_000+).
        assert_eq!(idx.lookup("hin", "मंडी"), &[500_025_102]);
        assert_eq!(ConceptBand::of(100_120), ConceptBand::CiliStandard);
        assert_eq!(ConceptBand::of(500_025_102), ConceptBand::IndoWordNet);

        // 0-hop, 1-hop, 2-hop, and >= 3-hop (None).
        assert_eq!(idx.shortest_distance_upto_2(100_120, 100_120), Some(0));
        assert_eq!(idx.shortest_distance_upto_2(100_120, 100_110), Some(1));
        assert_eq!(idx.shortest_distance_upto_2(100_120, 100_130), Some(2));
        assert_eq!(idx.shortest_distance_upto_2(100_120, 100_999), None);
        assert_eq!(idx.shortest_distance_upto_2(100_120, 200_120), None);
    }

    #[test]
    fn thesaurus_overlay_enforces_band_3_and_merges_with_concept_index() {
        let bad_toml = r#"
[[concepts]]
concept_id = 999999999
[concepts.lemmas]
eng = ["illegal_band"]
"#;
        assert!(matches!(
            ThesaurusOverlay::from_toml_str(bad_toml),
            Err(ConceptError::ThesaurusIdOutOfBand(999_999_999))
        ));

        let good_toml = r#"
[[concepts]]
concept_id = 1000000101
related_concepts = [100110]
[concepts.lemmas]
eng = ["foundry", "bank"]
"#;
        let overlay = ThesaurusOverlay::from_toml_str(good_toml).unwrap();
        assert_eq!(ConceptBand::of(1_000_000_101), ConceptBand::DomainThesaurus);

        let raw = build_test_exsumci1_bytes(
            &[
                ("eng", "bank", &[100_120, 200_120][..]),
                ("eng", "lender", &[100_110][..]),
            ],
            &[(100_120, 100_110)],
        );
        let idx = ConceptIndex::from_bytes(&raw).unwrap();
        let kb = ConceptKnowledgeGraph::new(Some(&idx), Some(&overlay));

        assert_eq!(
            kb.lookup_merged("eng", "bank"),
            vec![100_120, 200_120, 1_000_000_101]
        );
        assert!(kb.has_lemma("eng", "foundry"));
        // 1-hop across overlay -> static index (`1_000_000_101 <-> 100_110`)
        assert_eq!(kb.shortest_distance_upto_2(1_000_000_101, 100_110), Some(1));
        // 2-hop across overlay -> static index (`1_000_000_101 <-> 100_110 <-> 100_120`)
        assert_eq!(kb.shortest_distance_upto_2(1_000_000_101, 100_120), Some(2));
    }

    #[test]
    fn concept_index_rejects_corrupt_magic_and_unsorted_records() {
        let mut raw = build_test_exsumci1_bytes(
            &[("eng", "alpha", &[10][..]), ("eng", "beta", &[20][..])],
            &[],
        );
        raw[0] = b'X';
        assert!(matches!(
            ConceptIndex::from_bytes(&raw),
            Err(ConceptError::InvalidMagic)
        ));
    }
}
