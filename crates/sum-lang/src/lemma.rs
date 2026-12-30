//! Cross-checked lightweight lemmatizer for the 5 core European inflected languages
//! (`eng`, `spa`, `fra`, `deu`, `rus`, D-31).
//!
//! [`resolve_concepts`] performs an immediate direct lookup first across all 60 languages.
//! Only when direct lookup is empty and the language is one of `{"eng", "spa", "fra", "deu", "rus"}`,
//! deterministic priority irregular and inflectional suffix rules generate candidate base forms,
//! returning ONLY the concept postings of the first candidate verified via [`ConceptLexicon::has_lemma`].
//! Unverified or fabricated stems absent from the index are never emitted.

use sum_core::concept::{canonicalize_concept_lang, normalize_concept_lemma, ConceptLexicon};

fn push_unique_candidate(out: &mut Vec<String>, min_chars: usize, cand: String) {
    if cand.chars().count() < min_chars {
        return;
    }
    if !out.contains(&cand) {
        out.push(cand);
    }
}

fn replace_suffix(word: &str, suffix: &str, replacement: &str, min_stem_chars: usize) -> Option<String> {
    let stem = word.strip_suffix(suffix)?;
    if stem.chars().count() < min_stem_chars {
        return None;
    }
    let mut out = String::with_capacity(stem.len() + replacement.len());
    out.push_str(stem);
    out.push_str(replacement);
    Some(out)
}

const fn is_eng_doubled_consonant(ch: char) -> bool {
    matches!(
        ch,
        'b' | 'd' | 'f' | 'g' | 'l' | 'm' | 'n' | 'p' | 'r' | 's' | 't' | 'v' | 'z'
    )
}

fn strip_doubled_trailing_consonant(stem: &str) -> Option<String> {
    let mut rev = stem.chars().rev();
    let c1 = rev.next()?;
    let c2 = rev.next()?;
    if c1 == c2 && is_eng_doubled_consonant(c1) && stem.chars().count() >= 3 {
        let trimmed_len = stem.len() - c1.len_utf8();
        Some(stem[..trimmed_len].to_owned())
    } else {
        None
    }
}

fn generate_english_candidates(word: &str, out: &mut Vec<String>) {
    // 1. High-frequency news irregular verbs and plural nouns (sorted table).
    const IRREGULARS: &[(&str, &str)] = &[
        ("analyses", "analysis"),
        ("became", "become"),
        ("began", "begin"),
        ("begun", "begin"),
        ("bought", "buy"),
        ("broke", "break"),
        ("broken", "break"),
        ("brought", "bring"),
        ("built", "build"),
        ("came", "come"),
        ("children", "child"),
        ("chose", "choose"),
        ("chosen", "choose"),
        ("crises", "crisis"),
        ("driven", "drive"),
        ("drove", "drive"),
        ("fallen", "fall"),
        ("fell", "fall"),
        ("fought", "fight"),
        ("frozen", "freeze"),
        ("froze", "freeze"),
        ("gave", "give"),
        ("given", "give"),
        ("grew", "grow"),
        ("grown", "grow"),
        ("halves", "half"),
        ("held", "hold"),
        ("indices", "index"),
        ("led", "lead"),
        ("lent", "lend"),
        ("lives", "life"),
        ("lost", "lose"),
        ("made", "make"),
        ("matrices", "matrix"),
        ("men", "man"),
        ("paid", "pay"),
        ("people", "person"),
        ("ran", "run"),
        ("risen", "rise"),
        ("rose", "rise"),
        ("said", "say"),
        ("sent", "send"),
        ("sold", "sell"),
        ("sought", "seek"),
        ("spent", "spend"),
        ("spoke", "speak"),
        ("spoken", "speak"),
        ("struck", "strike"),
        ("taken", "take"),
        ("thought", "think"),
        ("told", "tell"),
        ("took", "take"),
        ("women", "woman"),
        ("won", "win"),
        ("written", "write"),
        ("wrote", "write"),
    ];

    if let Ok(idx) = IRREGULARS.binary_search_by_key(&word, |&(k, _)| k) {
        push_unique_candidate(out, 2, IRREGULARS[idx].1.to_owned());
    }

    // 2. Ordered inflectional suffix restoration rules.
    if let Some(c) = replace_suffix(word, "ies", "y", 2) {
        push_unique_candidate(out, 2, c);
    }
    if let Some(c) = replace_suffix(word, "ies", "ie", 1) {
        push_unique_candidate(out, 2, c);
    }
    if let Some(c) = replace_suffix(word, "ves", "f", 2) {
        push_unique_candidate(out, 2, c);
    }
    if let Some(c) = replace_suffix(word, "ves", "fe", 2) {
        push_unique_candidate(out, 2, c);
    }
    if word.ends_with("ches")
        || word.ends_with("shes")
        || word.ends_with("xes")
        || word.ends_with("zes")
        || word.ends_with("sses")
    {
        if let Some(c) = replace_suffix(word, "es", "", 2) {
            push_unique_candidate(out, 2, c);
        }
    }
    if word.ends_with("es") {
        if let Some(c) = replace_suffix(word, "s", "", 3) {
            push_unique_candidate(out, 2, c);
        }
        if let Some(c) = replace_suffix(word, "es", "", 2) {
            push_unique_candidate(out, 2, c);
        }
    } else if word.ends_with('s')
        && !word.ends_with("ss")
        && !word.ends_with("us")
        && !word.ends_with("is")
    {
        if let Some(c) = replace_suffix(word, "s", "", 2) {
            push_unique_candidate(out, 2, c);
        }
    }

    if let Some(c) = replace_suffix(word, "ied", "y", 2) {
        push_unique_candidate(out, 2, c);
    }
    if let Some(stem) = word.strip_suffix("ed") {
        if stem.chars().count() >= 2 {
            let mut with_e = String::with_capacity(stem.len() + 1);
            with_e.push_str(stem);
            with_e.push('e');
            push_unique_candidate(out, 2, with_e);
            if let Some(undoubled) = strip_doubled_trailing_consonant(stem) {
                push_unique_candidate(out, 2, undoubled);
            }
            push_unique_candidate(out, 2, stem.to_owned());
        }
    }

    if let Some(stem) = word.strip_suffix("ing") {
        if stem.chars().count() >= 2 {
            if let Some(undoubled) = strip_doubled_trailing_consonant(stem) {
                push_unique_candidate(out, 2, undoubled);
            }
            push_unique_candidate(out, 2, stem.to_owned());
            let mut with_e = String::with_capacity(stem.len() + 1);
            with_e.push_str(stem);
            with_e.push('e');
            push_unique_candidate(out, 2, with_e);
        }
    }
}

fn generate_spanish_candidates(word: &str, out: &mut Vec<String>) {
    const IRREGULARS: &[(&str, &str)] = &[
        ("cayeron", "caer"),
        ("cayó", "caer"),
        ("crecieron", "crecer"),
        ("creció", "crecer"),
        ("dijeron", "decir"),
        ("dijo", "decir"),
        ("fue", "ser"),
        ("fueron", "ser"),
        ("hicieron", "hacer"),
        ("hizo", "hacer"),
        ("produjeron", "producir"),
        ("produjo", "producir"),
        ("pusieron", "poner"),
        ("puso", "poner"),
        ("redujeron", "reducir"),
        ("redujo", "reducir"),
        ("tuvieron", "tener"),
        ("tuvo", "tener"),
    ];
    if let Ok(idx) = IRREGULARS.binary_search_by_key(&word, |&(k, _)| k) {
        push_unique_candidate(out, 2, IRREGULARS[idx].1.to_owned());
    }

    // Accent-restoring plural endings (`inversiones` -> `inversión`, `exportaciones` -> `exportación`).
    for &(sfx, repl) in &[
        ("ciones", "ción"),
        ("siones", "sión"),
        ("xiones", "xión"),
        ("ones", "ón"),
        ("ces", "z"),
    ] {
        if let Some(c) = replace_suffix(word, sfx, repl, 2) {
            push_unique_candidate(out, 2, c);
        }
    }

    if word.ends_with("es") {
        if let Some(c) = replace_suffix(word, "s", "", 2) {
            push_unique_candidate(out, 2, c);
        }
        if let Some(c) = replace_suffix(word, "es", "", 2) {
            push_unique_candidate(out, 2, c);
        }
    } else if word.ends_with('s') {
        if let Some(c) = replace_suffix(word, "s", "", 2) {
            push_unique_candidate(out, 2, c);
        }
    }

    for &(sfx, repl) in &[("as", "o"), ("os", "o"), ("a", "o")] {
        if let Some(c) = replace_suffix(word, sfx, repl, 2) {
            push_unique_candidate(out, 2, c);
        }
    }

    // Regular `-ar`, `-er`, `-ir` verbal inflections.
    for sfx in &[
        "aron", "ando", "ados", "adas", "ado", "ada", "aban", "arán", "ará", "ó",
    ] {
        if let Some(c) = replace_suffix(word, sfx, "ar", 2) {
            push_unique_candidate(out, 2, c);
        }
    }
    for sfx in &[
        "ieron", "iendo", "idos", "idas", "ido", "ida", "ían", "erán", "erá", "irán", "irá", "ió",
    ] {
        if let Some(c) = replace_suffix(word, sfx, "ir", 2) {
            push_unique_candidate(out, 2, c);
        }
        if let Some(c) = replace_suffix(word, sfx, "er", 2) {
            push_unique_candidate(out, 2, c);
        }
    }
}

fn generate_french_candidates(word: &str, out: &mut Vec<String>) {
    const IRREGULARS: &[(&str, &str)] = &[
        ("crûrent", "croître"),
        ("crût", "croître"),
        ("eurent", "avoir"),
        ("eut", "avoir"),
        ("firent", "faire"),
        ("fit", "faire"),
        ("furent", "être"),
        ("fut", "être"),
        ("mirent", "mettre"),
        ("mit", "mettre"),
        ("prirent", "prendre"),
        ("prit", "prendre"),
        ("produisirent", "produire"),
        ("réduisirent", "réduire"),
    ];
    if let Ok(idx) = IRREGULARS.binary_search_by_key(&word, |&(k, _)| k) {
        push_unique_candidate(out, 2, IRREGULARS[idx].1.to_owned());
    }

    for &(sfx, repl) in &[("eaux", "eau"), ("aux", "al"), ("eux", "eu")] {
        if let Some(c) = replace_suffix(word, sfx, repl, 2) {
            push_unique_candidate(out, 2, c);
        }
    }
    if word.ends_with('s') || word.ends_with('x') {
        let ch_len = 1;
        let stem = &word[..word.len() - ch_len];
        push_unique_candidate(out, 2, stem.to_owned());
    }
    for &(sfx, repl) in &[("ves", "f"), ("ve", "f"), ("ses", "x"), ("se", "x")] {
        if let Some(c) = replace_suffix(word, sfx, repl, 2) {
            push_unique_candidate(out, 2, c);
        }
    }

    // First-group (`-er`), second-group (`-ir`), and third-group (`-re`) verb inflections.
    for sfx in &[
        "èrent", "eront", "eraient", "erait", "aient", "ées", "ée", "és", "é", "ant", "ait", "ent",
    ] {
        if let Some(c) = replace_suffix(word, sfx, "er", 2) {
            push_unique_candidate(out, 2, c);
        }
    }
    for sfx in &["irent", "iront", "issant", "ies", "ie", "is", "it"] {
        if let Some(c) = replace_suffix(word, sfx, "ir", 2) {
            push_unique_candidate(out, 2, c);
        }
    }
    for sfx in &["urent", "ues", "ue", "us", "u"] {
        if let Some(c) = replace_suffix(word, sfx, "re", 2) {
            push_unique_candidate(out, 2, c);
        }
    }
}

fn deumlaut_last_vowel(stem: &str) -> Option<String> {
    if let Some(pos) = stem.rfind("äu") {
        let mut s = String::with_capacity(stem.len());
        s.push_str(&stem[..pos]);
        s.push_str("au");
        s.push_str(&stem[pos + "äu".len()..]);
        return Some(s);
    }
    let mut last_hit: Option<(usize, char, char)> = None;
    for (idx, ch) in stem.char_indices() {
        let repl = match ch {
            'ä' => Some('a'),
            'ö' => Some('o'),
            'ü' => Some('u'),
            _ => None,
        };
        if let Some(r) = repl {
            last_hit = Some((idx, ch, r));
        }
    }
    let (pos, orig, repl) = last_hit?;
    let mut out = String::with_capacity(stem.len());
    out.push_str(&stem[..pos]);
    out.push(repl);
    out.push_str(&stem[pos + orig.len_utf8()..]);
    Some(out)
}

fn generate_german_candidates(word: &str, out: &mut Vec<String>) {
    const IRREGULARS: &[(&str, &str)] = &[
        ("blieb", "bleiben"),
        ("blieben", "bleiben"),
        ("fiel", "fallen"),
        ("fielen", "fallen"),
        ("gab", "geben"),
        ("gaben", "geben"),
        ("gefallen", "fallen"),
        ("gegangen", "gehen"),
        ("gestiegen", "steigen"),
        ("gesunken", "sinken"),
        ("gewachsen", "wachsen"),
        ("ging", "gehen"),
        ("gingen", "gehen"),
        ("lag", "liegen"),
        ("lagen", "liegen"),
        ("nahm", "nehmen"),
        ("nahmen", "nehmen"),
        ("sank", "sinken"),
        ("sanken", "sinken"),
        ("stand", "stehen"),
        ("standen", "stehen"),
        ("stieg", "steigen"),
        ("stiegen", "steigen"),
        ("wuchs", "wachsen"),
        ("wuchsen", "wachsen"),
    ];
    if let Ok(idx) = IRREGULARS.binary_search_by_key(&word, |&(k, _)| k) {
        push_unique_candidate(out, 2, IRREGULARS[idx].1.to_owned());
    }

    for &(sfx, repl) in &[
        ("innen", "in"),
        ("ungen", "ung"),
        ("keiten", "keit"),
        ("heiten", "heit"),
        ("schaften", "schaft"),
        ("nissen", "nis"),
        ("nisse", "nis"),
    ] {
        if let Some(c) = replace_suffix(word, sfx, repl, 2) {
            push_unique_candidate(out, 2, c);
        }
    }

    // Nominal case/plural suffixes with optional stem umlaut reversal (`zinssätze` -> `zinssatz`).
    for sfx in &["ern", "en", "er", "es", "em", "e", "n", "s"] {
        if let Some(stem) = replace_suffix(word, sfx, "", 2) {
            if let Some(deum) = deumlaut_last_vowel(&stem) {
                push_unique_candidate(out, 2, deum.clone());
            }
            push_unique_candidate(out, 2, stem);
        }
    }
    if let Some(deum) = deumlaut_last_vowel(word) {
        push_unique_candidate(out, 2, deum);
    }

    // Weak verb past / participle (`ge-...-t`, `-ten`, `-te`, `-t` -> `-en`).
    if let Some(unprefixed) = word.strip_prefix("ge") {
        for sfx in &["et", "t"] {
            if let Some(c) = replace_suffix(unprefixed, sfx, "en", 2) {
                push_unique_candidate(out, 2, c);
            }
        }
    }
    for sfx in &["eten", "ete", "ten", "te", "tet", "et", "t"] {
        if let Some(c) = replace_suffix(word, sfx, "en", 2) {
            push_unique_candidate(out, 2, c);
        }
    }
}

fn generate_russian_candidates(word: &str, out: &mut Vec<String>) {
    const IRREGULARS: &[(&str, &str)] = &[
        ("вырос", "вырасти"),
        ("выросла", "вырасти"),
        ("выросли", "вырасти"),
        ("выросло", "вырасти"),
        ("снизилась", "снизиться"),
        ("снизились", "снизиться"),
        ("снизился", "снизиться"),
        ("составил", "составить"),
        ("составила", "составить"),
        ("составили", "составить"),
        ("увеличилась", "увеличиться"),
        ("увеличились", "увеличиться"),
        ("увеличился", "увеличиться"),
        ("упал", "упасть"),
        ("упала", "упасть"),
        ("упали", "упасть"),
        ("упало", "упасть"),
    ];
    if let Ok(idx) = IRREGULARS.binary_search_by_key(&word, |&(k, _)| k) {
        push_unique_candidate(out, 2, IRREGULARS[idx].1.to_owned());
    }

    // `-ия` / `-ие` declension paradigms (`компании`/`компаний` -> `компания`, `предприятий` -> `предприятие`).
    for sfx in &["иями", "иям", "иях", "ией", "ию", "ии", "ий", "ия"] {
        if let Some(c) = replace_suffix(word, sfx, "ия", 2) {
            push_unique_candidate(out, 2, c);
        }
        if let Some(c) = replace_suffix(word, sfx, "ие", 2) {
            push_unique_candidate(out, 2, c);
        }
    }

    // Reflexive and active verb inflections.
    for sfx in &["лись", "лась", "лось", "лся", "ются", "ется"] {
        if let Some(c) = replace_suffix(word, sfx, "ться", 2) {
            push_unique_candidate(out, 2, c);
        }
        if let Some(c) = replace_suffix(word, sfx, "иться", 2) {
            push_unique_candidate(out, 2, c);
        }
        if let Some(c) = replace_suffix(word, sfx, "аться", 2) {
            push_unique_candidate(out, 2, c);
        }
    }
    for &(sfx, repl) in &[
        ("овали", "овать"),
        ("овала", "овать"),
        ("овал", "овать"),
        ("али", "ать"),
        ("ала", "ать"),
        ("ало", "ать"),
        ("ал", "ать"),
        ("или", "ить"),
        ("ила", "ить"),
        ("ило", "ить"),
        ("ил", "ить"),
        ("ели", "еть"),
        ("ела", "еть"),
        ("ел", "еть"),
    ] {
        if let Some(c) = replace_suffix(word, sfx, repl, 2) {
            push_unique_candidate(out, 2, c);
        }
    }

    // Hard and soft nominal oblique/plural endings -> bare stem, `-а`, `-о`, `-я`, `-е`, `-ь`.
    for sfx in &[
        "ами", "ями", "ов", "ев", "ей", "ам", "ям", "ах", "ях", "ом", "ем", "ой", "ью", "ы", "и",
        "а", "я", "у", "ю", "е", "о",
    ] {
        if let Some(stem) = replace_suffix(word, sfx, "", 2) {
            push_unique_candidate(out, 2, stem.clone());
            push_unique_candidate(out, 2, format!("{stem}а"));
            push_unique_candidate(out, 2, format!("{stem}о"));
            push_unique_candidate(out, 2, format!("{stem}я"));
            push_unique_candidate(out, 2, format!("{stem}е"));
            push_unique_candidate(out, 2, format!("{stem}ь"));
        }
    }

    // Zero-ending genitive plural of Russian feminine `-а` and neuter `-о` nouns
    // (e.g. `фабрик` -> `фабрика`, `производств` -> `производство`, `ставок` -> `ставка`).
    if word.chars().count() >= 3 {
        push_unique_candidate(out, 3, format!("{word}а"));
        push_unique_candidate(out, 3, format!("{word}о"));
        push_unique_candidate(out, 3, format!("{word}я"));
        push_unique_candidate(out, 3, format!("{word}ь"));
    }
    for &(sfx, repl) in &[("ок", "ка"), ("ек", "ка"), ("ец", "ца")] {
        if let Some(c) = replace_suffix(word, sfx, repl, 2) {
            push_unique_candidate(out, 3, c);
        }
    }

    // Adjectival endings -> `-ый`, `-ий`, `-ой`.
    for sfx in &[
        "ого", "его", "ому", "ему", "ыми", "ими", "ых", "их", "ая", "яя", "ое", "ее", "ые", "ие",
        "ой", "ей",
    ] {
        for nom in &["ый", "ий", "ой"] {
            if let Some(c) = replace_suffix(word, sfx, nom, 2) {
                push_unique_candidate(out, 2, c);
            }
        }
    }
}

/// Resolve candidate `concept_id`s for `(iso639_3, canonical_key)` against `index` (D-31).
///
/// 1. Queries `index.lookup_concepts(iso639_3, canonical_key)` directly; if non-empty, returns immediately.
/// 2. Only when direct lookup is empty and `iso639_3 ∈ {"eng", "spa", "fra", "deu", "rus"}`,
///    evaluates ordered irregular and suffix-restored candidates, returning ONLY the concept
///    postings of the first candidate satisfying `index.has_lemma(iso639_3, &candidate)`.
/// 3. Never emits unverified stems absent from `index`.
#[must_use]
pub fn resolve_concepts<L: ConceptLexicon>(
    index: &L,
    iso639_3: &str,
    canonical_key: &str,
) -> Vec<u64> {
    let norm_lang = canonicalize_concept_lang(iso639_3);
    let norm_key = normalize_concept_lemma(canonical_key);
    if norm_lang.is_empty() || norm_key.is_empty() {
        return Vec::new();
    }

    let direct = index.lookup_concepts(&norm_lang, &norm_key);
    if !direct.is_empty() {
        return direct;
    }

    let is_euro_5 = matches!(
        norm_lang.as_ref(),
        "eng" | "spa" | "fra" | "deu" | "rus"
    );
    if !is_euro_5 {
        return Vec::new();
    }

    let mut candidates: Vec<String> = Vec::new();
    match norm_lang.as_ref() {
        "eng" => generate_english_candidates(&norm_key, &mut candidates),
        "spa" => generate_spanish_candidates(&norm_key, &mut candidates),
        "fra" => generate_french_candidates(&norm_key, &mut candidates),
        "deu" => generate_german_candidates(&norm_key, &mut candidates),
        "rus" => generate_russian_candidates(&norm_key, &mut candidates),
        _ => {}
    }

    for cand in candidates {
        if cand != norm_key.as_ref() && index.has_lemma(&norm_lang, &cand) {
            return index.lookup_concepts(&norm_lang, &cand);
        }
    }

    Vec::new()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[derive(Default)]
    struct MockConceptLexicon {
        entries: BTreeMap<(String, String), Vec<u64>>,
    }

    impl MockConceptLexicon {
        fn insert(&mut self, lang: &str, lemma: &str, cids: &[u64]) {
            self.entries
                .insert((lang.to_owned(), lemma.to_owned()), cids.to_vec());
        }
    }

    impl ConceptLexicon for MockConceptLexicon {
        fn lookup_concepts(&self, iso639_3: &str, lemma: &str) -> Vec<u64> {
            self.entries
                .get(&(iso639_3.to_owned(), lemma.to_owned()))
                .cloned()
                .unwrap_or_default()
        }

        fn has_lemma(&self, iso639_3: &str, lemma: &str) -> bool {
            self.entries
                .contains_key(&(iso639_3.to_owned(), lemma.to_owned()))
        }
    }

    #[test]
    fn resolves_european_5_inflections_via_index_cross_check_and_rejects_unverified_stems() {
        let mut lex = MockConceptLexicon::default();
        // English
        lex.insert("eng", "company", &[100_140]);
        lex.insert("eng", "surge", &[100_210]);
        lex.insert("eng", "rise", &[100_210]);
        lex.insert("eng", "bank", &[100_120, 200_120]);
        // Spanish
        lex.insert("spa", "banco", &[100_120]);
        lex.insert("spa", "empresa", &[100_140]);
        lex.insert("spa", "inversión", &[100_150]);
        lex.insert("spa", "subir", &[100_210]);
        // French
        lex.insert("fra", "entreprise", &[100_140]);
        lex.insert("fra", "augmenter", &[100_210]);
        lex.insert("fra", "journal", &[100_500]);
        // German
        lex.insert("deu", "unternehmen", &[100_140]);
        lex.insert("deu", "bank", &[100_120, 200_120]);
        lex.insert("deu", "zinssatz", &[100_131]);
        lex.insert("deu", "steigen", &[100_210]);
        lex.insert("deu", "erhöhen", &[100_210]);
        // Russian
        lex.insert("rus", "компания", &[100_140]);
        lex.insert("rus", "банк", &[100_120]);
        lex.insert("rus", "фабрика", &[100_310]);
        lex.insert("rus", "вырасти", &[100_210]);

        // English inflections
        assert_eq!(resolve_concepts(&lex, "eng", "companies"), vec![100_140]);
        assert_eq!(resolve_concepts(&lex, "eng", "surged"), vec![100_210]);
        assert_eq!(resolve_concepts(&lex, "eng", "rising"), vec![100_210]);
        assert_eq!(resolve_concepts(&lex, "eng", "rose"), vec![100_210]);
        assert_eq!(resolve_concepts(&lex, "eng", "banks"), vec![100_120, 200_120]);

        // Spanish inflections
        assert_eq!(resolve_concepts(&lex, "spa", "bancos"), vec![100_120]);
        assert_eq!(resolve_concepts(&lex, "spa", "empresas"), vec![100_140]);
        assert_eq!(resolve_concepts(&lex, "spa", "inversiones"), vec![100_150]);
        assert_eq!(resolve_concepts(&lex, "spa", "subieron"), vec![100_210]);

        // French inflections
        assert_eq!(resolve_concepts(&lex, "fra", "entreprises"), vec![100_140]);
        assert_eq!(resolve_concepts(&lex, "fra", "augmentèrent"), vec![100_210]);
        assert_eq!(resolve_concepts(&lex, "fra", "journaux"), vec![100_500]);

        // German inflections (including capitalization, genitive `-s`, plural `-en`, umlaut plural, strong past)
        assert_eq!(resolve_concepts(&lex, "deu", "Unternehmens"), vec![100_140]);
        assert_eq!(resolve_concepts(&lex, "deu", "Banken"), vec![100_120, 200_120]);
        assert_eq!(resolve_concepts(&lex, "deu", "Zinssätze"), vec![100_131]);
        assert_eq!(resolve_concepts(&lex, "deu", "stiegen"), vec![100_210]);
        assert_eq!(resolve_concepts(&lex, "deu", "erhöhten"), vec![100_210]);

        // Russian inflections
        assert_eq!(resolve_concepts(&lex, "rus", "компаний"), vec![100_140]);
        assert_eq!(resolve_concepts(&lex, "rus", "банков"), vec![100_120]);
        assert_eq!(resolve_concepts(&lex, "rus", "фабрик"), vec![100_310]);
        assert_eq!(resolve_concepts(&lex, "rus", "выросли"), vec![100_210]);

        // Unverified stem absent from index must NEVER be fabricated; non-Euro5 skips rules.
        assert!(resolve_concepts(&lex, "eng", "quantumfluxed").is_empty());
        assert!(resolve_concepts(&lex, "tur", "companies").is_empty());
    }
}
