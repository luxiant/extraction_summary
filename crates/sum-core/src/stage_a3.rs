//! Production 1:1 pure-integer implementation of the formally verified Stage A3 selector
//! (`spec/StageA3.lean`).

use std::collections::BTreeSet;
use std::fmt;

/// Maximum number of sentences in a single article (`N_MAX = 4096`).
pub const N_MAX: usize = 4096;

/// Maximum token budget for a single chunk (`B_MAX = 512`).
pub const B_MAX: u64 = 512;

/// Upper scale bound for quantized Laplacian scores and item weights (`S_SCALE = 1_000_000`).
pub const S_SCALE: u64 = 1_000_000;

/// Maximum number of fact entries (`F_FACT_MAX = 2048`).
pub const F_FACT_MAX: usize = 2048;

/// Maximum number of discourse blocks (`BLOCKS_MAX = 256`).
pub const BLOCKS_MAX: usize = 256;

/// Maximum number of static `WM = 6` lexical chains (`CHAINS_MAX = 2048`).
pub const CHAINS_MAX: usize = 2048;

/// Maximum atomic dependency closure depth (`D_MAX = 2`, maximum bundle size `3`).
pub const D_MAX: usize = 2;

/// Integer objective weight for sentence relevance (`mu_1 = 40`).
pub const MU_1: u64 = 40;

/// Integer objective weight for saturated fact coverage (`mu_2 = 35`).
pub const MU_2: u64 = 35;

/// Integer objective weight for block diversity (`mu_3 = 15`).
pub const MU_3: u64 = 15;

/// Integer objective weight for lexical chain coherence (`mu_4 = 10`).
pub const MU_4: u64 = 10;

/// Early-stopping rational threshold numerator (`theta_p = 15`).
pub const THETA_P: u64 = 15;

/// Early-stopping rational threshold denominator (`theta_q = 100`).
pub const THETA_Q: u64 = 100;

/// Saturating fact coverage lookup table `g_sat` (`[0, 100, 135, 150, 155]`).
#[must_use]
pub const fn g_sat(k: usize) -> u64 {
    match k {
        0 => 0,
        1 => 100,
        2 => 135,
        3 => 150,
        _ => 155,
    }
}

/// Saturating lexical chain lookup table `h_chain` (`[0, 100, 140, 155, 160]`).
#[must_use]
pub const fn h_chain(k: usize) -> u64 {
    match k {
        0 => 0,
        1 => 100,
        2 => 140,
        3 => 155,
        _ => 160,
    }
}

const fn min_u64(a: u64, b: u64) -> u64 {
    if a < b {
        a
    } else {
        b
    }
}

/// 10-segment division-free piecewise-linear integer concave approximation to `10^5 * sqrt(x)`.
#[must_use]
pub const fn pl_sqrt(x: u64) -> u64 {
    x + 667 * min_u64(x, 10_000)
        + 167 * min_u64(x, 40_000)
        + 83 * min_u64(x, 160_000)
        + 42 * min_u64(x, 640_000)
        + 21 * min_u64(x, 2_560_000)
        + 10 * min_u64(x, 10_240_000)
        + 5 * min_u64(x, 40_960_000)
        + 3 * min_u64(x, 163_840_000)
        + min_u64(x, 655_360_000)
}

/// Factual coverage item `(phi, c0, members)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fact {
    pub phi: u64,
    pub c0: usize,
    pub members: Vec<usize>,
}

/// Static `WM = 6` lexical chain item `(psi, members)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chain {
    pub psi: u64,
    pub members: Vec<usize>,
}

/// Explicit validation failures corresponding to `ValidInput` in `spec/StageA3.lean`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageA3Error {
    SentenceCountExceeded { n: usize },
    BudgetExceeded { budget: u64 },
    BlockCountExceeded { num_blocks: usize },
    EmptyBlocksWithNonEmptySentences,
    LengthMismatch { field: &'static str, expected: usize, actual: usize },
    InvalidSentenceCost { index: usize, cost: u64 },
    ScoreOutOfRange { index: usize, score: u64 },
    BlockOutOfBounds { index: usize, block: usize, num_blocks: usize },
    InvalidParentOrder { index: usize, parent: usize },
    FactCountExceeded { count: usize },
    FactWeightOutOfRange { fact_index: usize, phi: u64 },
    FactTitleCountInvalid { fact_index: usize, c0: usize },
    FactMemberOutOfBounds { fact_index: usize, member: usize, n: usize },
    ChainCountExceeded { count: usize },
    ChainWeightOutOfRange { chain_index: usize, psi: u64 },
    ChainMemberOutOfBounds { chain_index: usize, member: usize, n: usize },
}

impl fmt::Display for StageA3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SentenceCountExceeded { n } => {
                write!(f, "sentence count {n} exceeds N_MAX ({N_MAX})")
            }
            Self::BudgetExceeded { budget } => {
                write!(f, "budget {budget} exceeds B_MAX ({B_MAX})")
            }
            Self::BlockCountExceeded { num_blocks } => {
                write!(f, "num_blocks {num_blocks} exceeds BLOCKS_MAX ({BLOCKS_MAX})")
            }
            Self::EmptyBlocksWithNonEmptySentences => {
                write!(f, "num_blocks cannot be 0 when n > 0")
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(f, "field '{field}' length {actual} does not match n ({expected})"),
            Self::InvalidSentenceCost { index, cost } => {
                write!(f, "sentence {index} cost {cost} must lie in 1..={B_MAX}")
            }
            Self::ScoreOutOfRange { index, score } => {
                write!(f, "sentence {index} score {score} exceeds S_SCALE ({S_SCALE})")
            }
            Self::BlockOutOfBounds {
                index,
                block,
                num_blocks,
            } => write!(
                f,
                "sentence {index} block {block} out of bounds for num_blocks ({num_blocks})"
            ),
            Self::InvalidParentOrder { index, parent } => {
                write!(f, "sentence {index} parent {parent} must satisfy parent < index")
            }
            Self::FactCountExceeded { count } => {
                write!(f, "fact count {count} exceeds F_FACT_MAX ({F_FACT_MAX})")
            }
            Self::FactWeightOutOfRange { fact_index, phi } => {
                write!(f, "fact {fact_index} phi {phi} exceeds S_SCALE ({S_SCALE})")
            }
            Self::FactTitleCountInvalid { fact_index, c0 } => {
                write!(f, "fact {fact_index} c0 {c0} must be 0 or 1")
            }
            Self::FactMemberOutOfBounds {
                fact_index,
                member,
                n,
            } => write!(f, "fact {fact_index} member {member} out of bounds for n ({n})"),
            Self::ChainCountExceeded { count } => {
                write!(f, "chain count {count} exceeds CHAINS_MAX ({CHAINS_MAX})")
            }
            Self::ChainWeightOutOfRange { chain_index, psi } => {
                write!(f, "chain {chain_index} psi {psi} exceeds S_SCALE ({S_SCALE})")
            }
            Self::ChainMemberOutOfBounds {
                chain_index,
                member,
                n,
            } => write!(f, "chain {chain_index} member {member} out of bounds for n ({n})"),
        }
    }
}

impl std::error::Error for StageA3Error {}

/// Validated input instance for the Stage A3 pure-integer selector (`ValidInput` witness).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageA3Input {
    n: usize,
    num_blocks: usize,
    budget: u64,
    cost: Vec<u64>,
    score: Vec<u64>,
    block_of: Vec<usize>,
    parent: Vec<Option<usize>>,
    facts: Vec<Fact>,
    chains: Vec<Chain>,
}

impl StageA3Input {
    /// Smart constructor validating every precondition of `ValidInput` in `spec/StageA3.lean`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        n: usize,
        num_blocks: usize,
        budget: u64,
        cost: Vec<u64>,
        score: Vec<u64>,
        block_of: Vec<usize>,
        parent: Vec<Option<usize>>,
        facts: Vec<Fact>,
        chains: Vec<Chain>,
    ) -> Result<Self, StageA3Error> {
        if n > N_MAX {
            return Err(StageA3Error::SentenceCountExceeded { n });
        }
        if budget > B_MAX {
            return Err(StageA3Error::BudgetExceeded { budget });
        }
        if num_blocks > BLOCKS_MAX {
            return Err(StageA3Error::BlockCountExceeded { num_blocks });
        }
        if n > 0 && num_blocks == 0 {
            return Err(StageA3Error::EmptyBlocksWithNonEmptySentences);
        }
        if cost.len() != n {
            return Err(StageA3Error::LengthMismatch {
                field: "cost",
                expected: n,
                actual: cost.len(),
            });
        }
        if score.len() != n {
            return Err(StageA3Error::LengthMismatch {
                field: "score",
                expected: n,
                actual: score.len(),
            });
        }
        if block_of.len() != n {
            return Err(StageA3Error::LengthMismatch {
                field: "block_of",
                expected: n,
                actual: block_of.len(),
            });
        }
        if parent.len() != n {
            return Err(StageA3Error::LengthMismatch {
                field: "parent",
                expected: n,
                actual: parent.len(),
            });
        }

        for (i, &c) in cost.iter().enumerate() {
            if c == 0 || c > B_MAX {
                return Err(StageA3Error::InvalidSentenceCost { index: i, cost: c });
            }
        }
        for (i, &s) in score.iter().enumerate() {
            if s > S_SCALE {
                return Err(StageA3Error::ScoreOutOfRange { index: i, score: s });
            }
        }
        for (i, &b) in block_of.iter().enumerate() {
            if b >= num_blocks {
                return Err(StageA3Error::BlockOutOfBounds {
                    index: i,
                    block: b,
                    num_blocks,
                });
            }
        }
        for (i, &p) in parent.iter().enumerate() {
            if let Some(k) = p {
                if k >= i {
                    return Err(StageA3Error::InvalidParentOrder {
                        index: i,
                        parent: k,
                    });
                }
            }
        }

        if facts.len() > F_FACT_MAX {
            return Err(StageA3Error::FactCountExceeded { count: facts.len() });
        }
        for (f_idx, f) in facts.iter().enumerate() {
            if f.phi > S_SCALE {
                return Err(StageA3Error::FactWeightOutOfRange {
                    fact_index: f_idx,
                    phi: f.phi,
                });
            }
            if f.c0 > 1 {
                return Err(StageA3Error::FactTitleCountInvalid {
                    fact_index: f_idx,
                    c0: f.c0,
                });
            }
            for &m in &f.members {
                if m >= n {
                    return Err(StageA3Error::FactMemberOutOfBounds {
                        fact_index: f_idx,
                        member: m,
                        n,
                    });
                }
            }
        }

        if chains.len() > CHAINS_MAX {
            return Err(StageA3Error::ChainCountExceeded {
                count: chains.len(),
            });
        }
        for (c_idx, c) in chains.iter().enumerate() {
            if c.psi > S_SCALE {
                return Err(StageA3Error::ChainWeightOutOfRange {
                    chain_index: c_idx,
                    psi: c.psi,
                });
            }
            for &m in &c.members {
                if m >= n {
                    return Err(StageA3Error::ChainMemberOutOfBounds {
                        chain_index: c_idx,
                        member: m,
                        n,
                    });
                }
            }
        }

        Ok(Self {
            n,
            num_blocks,
            budget,
            cost,
            score,
            block_of,
            parent,
            facts,
            chains,
        })
    }

    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    #[must_use]
    pub fn budget(&self) -> u64 {
        self.budget
    }

    #[must_use]
    pub fn cost(&self) -> &[u64] {
        &self.cost
    }

    #[must_use]
    pub fn score(&self) -> &[u64] {
        &self.score
    }

    #[must_use]
    pub fn block_of(&self) -> &[usize] {
        &self.block_of
    }

    #[must_use]
    pub fn parent(&self) -> &[Option<usize>] {
        &self.parent
    }

    #[must_use]
    pub fn facts(&self) -> &[Fact] {
        &self.facts
    }

    #[must_use]
    pub fn chains(&self) -> &[Chain] {
        &self.chains
    }
}

/// Fixed-capacity stack representation of an atomic dependency closure (`1..=3` ascending indices).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bundle {
    items: [usize; 3],
    len: usize,
}

impl Bundle {
    /// Return the ascending slice of sentence indices in this bundle.
    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        &self.items[..self.len]
    }
}

/// Compute the atomic dependency closure of sentence `i` with depth cap `D_MAX = 2`.
///
/// Returns `None` if `i >= inp.n()` or if the ancestor chain depth exceeds `D_MAX = 2`.
#[must_use]
pub fn closure_of(inp: &StageA3Input, i: usize) -> Option<Bundle> {
    if i >= inp.n {
        return None;
    }
    match inp.parent[i] {
        None => Some(Bundle {
            items: [i, 0, 0],
            len: 1,
        }),
        Some(k) => match inp.parent[k] {
            None => Some(Bundle {
                items: [k, i, 0],
                len: 2,
            }),
            Some(m) => match inp.parent[m] {
                None => Some(Bundle {
                    items: [m, k, i],
                    len: 3,
                }),
                Some(_) => None,
            },
        },
    }
}

/// Evaluate the Stage A3 objective function `F(S)` in `i64` over a boolean characteristic slice.
#[must_use]
pub fn evaluate_objective(inp: &StageA3Input, selected: &[bool]) -> i64 {
    assert_eq!(selected.len(), inp.n);

    let mut rel_sum: u64 = 0;
    let mut block_sums = vec![0u64; inp.num_blocks];
    for (i, &is_sel) in selected.iter().enumerate() {
        if is_sel {
            rel_sum += 100 * inp.score[i];
            block_sums[inp.block_of[i]] += inp.score[i];
        }
    }

    let mut facts_sum: u64 = 0;
    for f in &inp.facts {
        let mut dedup_in_s = 0usize;
        let mut seen = BTreeSet::new();
        for &m in &f.members {
            if selected[m] && seen.insert(m) {
                dedup_in_s += 1;
            }
        }
        facts_sum += f.phi * (g_sat(f.c0 + dedup_in_s) - g_sat(f.c0));
    }

    let mut div_sum: u64 = 0;
    for &b_score in &block_sums {
        div_sum += pl_sqrt(b_score);
    }

    let mut chains_sum: u64 = 0;
    for c in &inp.chains {
        let mut dedup_in_s = 0usize;
        let mut seen = BTreeSet::new();
        for &m in &c.members {
            if selected[m] && seen.insert(m) {
                dedup_in_s += 1;
            }
        }
        chains_sum += c.psi * h_chain(dedup_in_s);
    }

    let total_u64 =
        MU_1 * rel_sum + MU_2 * facts_sum + MU_3 * div_sum + MU_4 * chains_sum;
    total_u64 as i64
}

/// Evaluate total token cost `∑_{j ∈ S} cost[j]` of a boolean characteristic slice.
#[must_use]
pub fn evaluate_total_cost(inp: &StageA3Input, selected: &[bool]) -> u64 {
    assert_eq!(selected.len(), inp.n);
    let mut total = 0u64;
    for (&is_sel, &cost) in selected.iter().zip(inp.cost.iter()) {
        if is_sel {
            total += cost;
        }
    }
    total
}

/// Marginal metrics of a feasible candidate `i` at state `S`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CandidateMetrics {
    pub index: usize,
    pub delta_f: i64,
    pub delta_w: u64,
    pub min_idx: usize,
}

/// 4-tier division-free strict preference comparator `candBetter` (`a` beats `b`).
///
/// Uses `i128` cross-multiplication (`delta_f_a * delta_w_b` vs `delta_f_b * delta_w_a`)
/// followed by smaller `delta_w`, smaller `min_idx`, and smaller candidate index.
#[must_use]
pub fn cand_better_metrics(a: CandidateMetrics, b: CandidateMetrics) -> bool {
    let lhs = i128::from(a.delta_f) * i128::from(b.delta_w);
    let rhs = i128::from(b.delta_f) * i128::from(a.delta_w);
    if lhs != rhs {
        return lhs > rhs;
    }
    if a.delta_w != b.delta_w {
        return a.delta_w < b.delta_w;
    }
    if a.min_idx != b.min_idx {
        return a.min_idx < b.min_idx;
    }
    a.index < b.index
}

/// Detailed execution result of the Stage A3 selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageA3Result {
    /// Selected sentence indices in strictly ascending original document order.
    pub selected_indices: Vec<usize>,
    /// Final objective value `F(S*)` in `i64`.
    pub objective_value: i64,
    /// Total token cost `totalCost(S*)` (`<= budget <= 512`).
    pub total_cost: u64,
    /// Number of greedy bundle selections executed prior to termination.
    pub greedy_steps: usize,
}

/// Visit each distinct item across up to 3 sorted deduplicated slices in ascending order,
/// invoking `visit(item_id, multiplicity)` with `multiplicity` in `1..=3` and zero heap allocation.
fn visit_merged_sorted_slices<F>(slices: &[&[usize]], mut visit: F)
where
    F: FnMut(usize, usize),
{
    match slices.len() {
        0 => {}
        1 => {
            for &id in slices[0] {
                visit(id, 1);
            }
        }
        2 => {
            let (s0, s1) = (slices[0], slices[1]);
            let (mut c0, mut c1) = (0usize, 0usize);
            while c0 < s0.len() || c1 < s1.len() {
                let v0 = s0.get(c0).copied().unwrap_or(usize::MAX);
                let v1 = s1.get(c1).copied().unwrap_or(usize::MAX);
                let min_v = v0.min(v1);
                let mut mult = 0usize;
                if v0 == min_v {
                    c0 += 1;
                    mult += 1;
                }
                if v1 == min_v {
                    c1 += 1;
                    mult += 1;
                }
                visit(min_v, mult);
            }
        }
        _ => {
            let (s0, s1, s2) = (slices[0], slices[1], slices[2]);
            let (mut c0, mut c1, mut c2) = (0usize, 0usize, 0usize);
            while c0 < s0.len() || c1 < s1.len() || c2 < s2.len() {
                let v0 = s0.get(c0).copied().unwrap_or(usize::MAX);
                let v1 = s1.get(c1).copied().unwrap_or(usize::MAX);
                let v2 = s2.get(c2).copied().unwrap_or(usize::MAX);
                let min_v = v0.min(v1).min(v2);
                let mut mult = 0usize;
                if v0 == min_v {
                    c0 += 1;
                    mult += 1;
                }
                if v1 == min_v {
                    c1 += 1;
                    mult += 1;
                }
                if v2 == min_v {
                    c2 += 1;
                    mult += 1;
                }
                visit(min_v, mult);
            }
        }
    }
}

/// Incremental state tracker for `F(S)` matching `spec/StageA3.lean` without per-candidate allocations.
struct IncrementalState<'a> {
    inp: &'a StageA3Input,
    closures: Vec<Option<Bundle>>,
    sent_facts: Vec<Vec<usize>>,
    sent_chains: Vec<Vec<usize>>,
    selected: Vec<bool>,
    fact_counts: Vec<usize>,
    block_sums: Vec<u64>,
    chain_counts: Vec<usize>,
    current_cost: u64,
    current_f: i64,
}

impl<'a> IncrementalState<'a> {
    fn new(inp: &'a StageA3Input) -> Self {
        let mut closures = Vec::with_capacity(inp.n);
        for i in 0..inp.n {
            closures.push(closure_of(inp, i));
        }

        let mut sent_facts = vec![Vec::new(); inp.n];
        for (f_idx, fact) in inp.facts.iter().enumerate() {
            let mut dedup = BTreeSet::new();
            for &m in &fact.members {
                dedup.insert(m);
            }
            for m in dedup {
                sent_facts[m].push(f_idx);
            }
        }

        let mut sent_chains = vec![Vec::new(); inp.n];
        for (c_idx, chain) in inp.chains.iter().enumerate() {
            let mut dedup = BTreeSet::new();
            for &m in &chain.members {
                dedup.insert(m);
            }
            for m in dedup {
                sent_chains[m].push(c_idx);
            }
        }

        Self {
            inp,
            closures,
            sent_facts,
            sent_chains,
            selected: vec![false; inp.n],
            fact_counts: vec![0usize; inp.facts.len()],
            block_sums: vec![0u64; inp.num_blocks],
            chain_counts: vec![0usize; inp.chains.len()],
            current_cost: 0,
            current_f: 0,
        }
    }

    fn reset(&mut self) {
        self.selected.fill(false);
        self.fact_counts.fill(0);
        self.block_sums.fill(0);
        self.chain_counts.fill(0);
        self.current_cost = 0;
        self.current_f = 0;
    }

    /// Compute `(delta_elements, delta_len, delta_w)` for `cl \ S`, or `None` if inadmissible.
    fn delta_bundle(&self, i: usize) -> Option<([usize; 3], usize, u64)> {
        let bundle = self.closures[i]?;
        let mut delta = [0usize; 3];
        let mut len = 0usize;
        let mut dw = 0u64;
        for &u in bundle.as_slice() {
            if !self.selected[u] {
                delta[len] = u;
                len += 1;
                dw += self.inp.cost[u];
            }
        }
        Some((delta, len, dw))
    }

    /// Compute exact marginal objective gain `F(S ∪ delta) - F(S)` in `i64` for distinct unselected `delta`.
    fn marginal_gain(&self, delta: &[usize]) -> i64 {
        if delta.is_empty() {
            return 0;
        }

        // Term 1: relevance sum
        let mut delta_rel = 0u64;
        for &u in delta {
            delta_rel += 100 * self.inp.score[u];
        }

        // Term 3: block diversity (group up to 3 elements by block ID on stack)
        let mut touched_blocks = [(0usize, 0u64); 3];
        let mut num_touched_blocks = 0usize;
        for &u in delta {
            let b = self.inp.block_of[u];
            let s = self.inp.score[u];
            let mut found = false;
            for entry in &mut touched_blocks[..num_touched_blocks] {
                if entry.0 == b {
                    entry.1 += s;
                    found = true;
                    break;
                }
            }
            if !found {
                touched_blocks[num_touched_blocks] = (b, s);
                num_touched_blocks += 1;
            }
        }
        let mut delta_div = 0u64;
        for &(b, add_score) in &touched_blocks[..num_touched_blocks] {
            let old_sum = self.block_sums[b];
            delta_div += pl_sqrt(old_sum + add_score) - pl_sqrt(old_sum);
        }

        // Term 2: saturated facts
        let mut fact_slices: [&[usize]; 3] = [&[], &[], &[]];
        for (slot, &u) in fact_slices.iter_mut().zip(delta.iter()) {
            *slot = &self.sent_facts[u];
        }
        let mut delta_facts = 0u64;
        visit_merged_sorted_slices(&fact_slices[..delta.len()], |f_idx, inc| {
            let f = &self.inp.facts[f_idx];
            let old_k = f.c0 + self.fact_counts[f_idx];
            let new_k = old_k + inc;
            delta_facts += f.phi * (g_sat(new_k) - g_sat(old_k));
        });

        // Term 4: static lexical chains
        let mut chain_slices: [&[usize]; 3] = [&[], &[], &[]];
        for (slot, &u) in chain_slices.iter_mut().zip(delta.iter()) {
            *slot = &self.sent_chains[u];
        }
        let mut delta_chains = 0u64;
        visit_merged_sorted_slices(&chain_slices[..delta.len()], |c_idx, inc| {
            let c = &self.inp.chains[c_idx];
            let old_k = self.chain_counts[c_idx];
            let new_k = old_k + inc;
            delta_chains += c.psi * (h_chain(new_k) - h_chain(old_k));
        });

        let gain_u64 =
            MU_1 * delta_rel + MU_2 * delta_facts + MU_3 * delta_div + MU_4 * delta_chains;
        gain_u64 as i64
    }

    /// Commit `delta` (`cl \ S`) with precomputed `(delta_w, delta_f)` into current state `S`.
    fn commit_delta(&mut self, delta: &[usize], delta_w: u64, delta_f: i64) {
        for &u in delta {
            debug_assert!(!self.selected[u]);
            self.selected[u] = true;
            self.block_sums[self.inp.block_of[u]] += self.inp.score[u];
            for &f_idx in &self.sent_facts[u] {
                self.fact_counts[f_idx] += 1;
            }
            for &c_idx in &self.sent_chains[u] {
                self.chain_counts[c_idx] += 1;
            }
        }
        self.current_cost += delta_w;
        self.current_f += delta_f;
    }

    /// Pick the `cand_better`-maximal feasible candidate at current state `S`.
    fn pick_best_feasible(&self) -> Option<(CandidateMetrics, [usize; 3], usize)> {
        let remaining_budget = self.inp.budget - self.current_cost;
        let mut best: Option<(CandidateMetrics, [usize; 3], usize)> = None;

        for i in 0..self.inp.n {
            if self.selected[i] {
                continue;
            }
            let Some((delta_arr, delta_len, delta_w)) = self.delta_bundle(i) else {
                continue;
            };
            if delta_w > remaining_budget {
                continue;
            }
            let delta_f = self.marginal_gain(&delta_arr[..delta_len]);
            if delta_f <= 0 {
                continue;
            }
            debug_assert!(delta_len >= 1);
            let cand = CandidateMetrics {
                index: i,
                delta_f,
                delta_w,
                min_idx: delta_arr[0],
            };
            match best {
                None => best = Some((cand, delta_arr, delta_len)),
                Some((best_cand, _, _)) => {
                    if cand_better_metrics(cand, best_cand) {
                        best = Some((cand, delta_arr, delta_len));
                    }
                }
            }
        }

        best
    }
}

/// Execute the production incremental Stage A3 selector, returning full selection metadata.
#[must_use]
pub fn stage_a3_run(inp: &StageA3Input) -> StageA3Result {
    let mut state = IncrementalState::new(inp);

    // Evaluate best single admissible bundle S_single at empty state (since F(empty) == 0).
    let mut best_single: Option<(usize, Bundle, i64, u64)> = None;
    for i in 0..inp.n {
        let Some(bundle) = state.closures[i] else {
            continue;
        };
        let slice = bundle.as_slice();
        let single_cost: u64 = slice.iter().map(|&u| inp.cost[u]).sum();
        if single_cost > inp.budget {
            continue;
        }
        let single_f = state.marginal_gain(slice);
        let min_idx = slice[0];
        let is_better = match best_single {
            None => true,
            Some((best_i, best_bundle, best_f, _)) => {
                let best_min_idx = best_bundle.as_slice()[0];
                (single_f > best_f)
                    || (single_f == best_f
                        && ((min_idx < best_min_idx)
                            || (min_idx == best_min_idx && i < best_i)))
            }
        };
        if is_better {
            best_single = Some((i, bundle, single_f, single_cost));
        }
    }

    // Execute closure-aware cost-weighted greedy loop with early stopping.
    let mut greedy_steps = 0usize;
    if let Some((first_cand, first_arr, first_len)) = state.pick_best_feasible() {
        let df1 = first_cand.delta_f;
        let dw1 = first_cand.delta_w;
        state.commit_delta(&first_arr[..first_len], dw1, df1);
        greedy_steps = 1;

        while let Some((cand, delta_arr, delta_len)) = state.pick_best_feasible() {
            let lhs =
                i128::from(cand.delta_f) * i128::from(dw1) * i128::from(THETA_Q);
            let rhs =
                i128::from(df1) * i128::from(cand.delta_w) * i128::from(THETA_P);
            if lhs < rhs {
                break;
            }
            state.commit_delta(&delta_arr[..delta_len], cand.delta_w, cand.delta_f);
            greedy_steps += 1;
        }
    }

    let greedy_f = state.current_f;
    let greedy_cost = state.current_cost;

    if let Some((_, single_bundle, single_f, single_cost)) = best_single {
        if single_f > greedy_f {
            state.reset();
            let slice = single_bundle.as_slice();
            state.commit_delta(slice, single_cost, single_f);
            return StageA3Result {
                selected_indices: slice.to_vec(),
                objective_value: single_f,
                total_cost: single_cost,
                greedy_steps,
            };
        }
    }

    let selected_indices: Vec<usize> = (0..inp.n).filter(|&i| state.selected[i]).collect();
    StageA3Result {
        selected_indices,
        objective_value: greedy_f,
        total_cost: greedy_cost,
        greedy_steps,
    }
}

/// Production Stage A3 selector returning ascending selected sentence indices (`S*`).
#[must_use]
pub fn stage_a3_select(inp: &StageA3Input) -> Vec<usize> {
    stage_a3_run(inp).selected_indices
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// Direct transliteration of `spec/StageA3.lean` without incremental state maintenance.
    fn stage_a3_select_naive(inp: &StageA3Input) -> Vec<usize> {
        fn min_idx_naive(n: usize, set: &[bool]) -> usize {
            (0..n).find(|&j| set[j]).unwrap_or(n)
        }

        fn delta_set_naive(inp: &StageA3Input, s: &[bool], i: usize) -> Vec<bool> {
            let mut out = vec![false; inp.n];
            if let Some(cl) = closure_of(inp, i) {
                for &x in cl.as_slice() {
                    if !s[x] {
                        out[x] = true;
                    }
                }
            }
            out
        }

        fn union_set_naive(a: &[bool], b: &[bool]) -> Vec<bool> {
            a.iter().zip(b.iter()).map(|(&x, &y)| x || y).collect()
        }

        fn delta_w_naive(inp: &StageA3Input, s: &[bool], i: usize) -> u64 {
            let d = delta_set_naive(inp, s, i);
            evaluate_total_cost(inp, &d)
        }

        fn delta_f_naive(inp: &StageA3Input, s: &[bool], i: usize) -> i64 {
            let d = delta_set_naive(inp, s, i);
            let u = union_set_naive(s, &d);
            evaluate_objective(inp, &u) - evaluate_objective(inp, s)
        }

        fn is_feasible_naive(inp: &StageA3Input, s: &[bool], i: usize) -> bool {
            if s[i] || closure_of(inp, i).is_none() {
                return false;
            }
            let cur_cost = evaluate_total_cost(inp, s);
            let dw = delta_w_naive(inp, s, i);
            let df = delta_f_naive(inp, s, i);
            dw <= inp.budget - cur_cost && df > 0
        }

        fn cand_better_naive(inp: &StageA3Input, s: &[bool], a: usize, b: usize) -> bool {
            let metrics_a = CandidateMetrics {
                index: a,
                delta_f: delta_f_naive(inp, s, a),
                delta_w: delta_w_naive(inp, s, a),
                min_idx: min_idx_naive(inp.n, &delta_set_naive(inp, s, a)),
            };
            let metrics_b = CandidateMetrics {
                index: b,
                delta_f: delta_f_naive(inp, s, b),
                delta_w: delta_w_naive(inp, s, b),
                min_idx: min_idx_naive(inp.n, &delta_set_naive(inp, s, b)),
            };
            cand_better_metrics(metrics_a, metrics_b)
        }

        fn pick_best_feasible_naive(inp: &StageA3Input, s: &[bool]) -> Option<usize> {
            let feasible: Vec<usize> = (0..inp.n)
                .filter(|&i| is_feasible_naive(inp, s, i))
                .collect();
            let (&first, rest) = feasible.split_first()?;
            let mut best = first;
            for &x in rest {
                if cand_better_naive(inp, s, x, best) {
                    best = x;
                }
            }
            Some(best)
        }

        // Greedy run from emptySet
        let mut s_greedy = vec![false; inp.n];
        if let Some(i1) = pick_best_feasible_naive(inp, &s_greedy) {
            let df1 = delta_f_naive(inp, &s_greedy, i1);
            let dw1 = delta_w_naive(inp, &s_greedy, i1);
            let d1 = delta_set_naive(inp, &s_greedy, i1);
            s_greedy = union_set_naive(&s_greedy, &d1);

            while let Some(i_star) = pick_best_feasible_naive(inp, &s_greedy) {
                let dfi = delta_f_naive(inp, &s_greedy, i_star);
                let dwi = delta_w_naive(inp, &s_greedy, i_star);
                if i128::from(dfi) * i128::from(dw1) * i128::from(THETA_Q)
                    < i128::from(df1) * i128::from(dwi) * i128::from(THETA_P)
                {
                    break;
                }
                let di = delta_set_naive(inp, &s_greedy, i_star);
                s_greedy = union_set_naive(&s_greedy, &di);
            }
        }

        // Best single admissible set S_single
        let single_set_of = |i: usize| -> Vec<bool> {
            let mut set = vec![false; inp.n];
            if let Some(cl) = closure_of(inp, i) {
                for &x in cl.as_slice() {
                    set[x] = true;
                }
            }
            set
        };

        let single_feasible: Vec<usize> = (0..inp.n)
            .filter(|&i| {
                closure_of(inp, i).is_some()
                    && evaluate_total_cost(inp, &single_set_of(i)) <= inp.budget
            })
            .collect();

        let s_single = if let Some((&first, rest)) = single_feasible.split_first() {
            let mut best = first;
            for &x in rest {
                let sx = single_set_of(x);
                let sb = single_set_of(best);
                let fx = evaluate_objective(inp, &sx);
                let fb = evaluate_objective(inp, &sb);
                let mx = min_idx_naive(inp.n, &sx);
                let mb = min_idx_naive(inp.n, &sb);
                let better = (fx > fb)
                    || (fx == fb && ((mx < mb) || (mx == mb && x < best)));
                if better {
                    best = x;
                }
            }
            single_set_of(best)
        } else {
            vec![false; inp.n]
        };

        let final_set = if evaluate_objective(inp, &s_single) > evaluate_objective(inp, &s_greedy)
        {
            s_single
        } else {
            s_greedy
        };

        (0..inp.n).filter(|&i| final_set[i]).collect()
    }

    /// Strategy generating rich `ValidInput` instances covering duplicate members,
    /// multi-depth closures (including inadmissible depth > 2), tied scores/costs, and tight budgets.
    fn arb_valid_input() -> impl Strategy<Value = StageA3Input> {
        (0usize..=32).prop_flat_map(|n| {
            let max_blocks = if n == 0 { 4 } else { n.clamp(1, 10) };
            let min_blocks = usize::from(n > 0);
            (min_blocks..=max_blocks, 0u64..=B_MAX).prop_flat_map(move |(num_blocks, budget)| {
                let costs = prop::collection::vec(
                    prop_oneof![1u64..=24, Just(1u64), Just(8u64), 1u64..=B_MAX],
                    n,
                );
                let scores = prop::collection::vec(
                    prop_oneof![
                        0u64..=S_SCALE,
                        Just(0u64),
                        Just(10_000u64),
                        Just(250_000u64),
                        Just(S_SCALE)
                    ],
                    n,
                );
                let blocks = if num_blocks == 0 {
                    Just(Vec::new()).boxed()
                } else {
                    prop::collection::vec(0usize..num_blocks, n).boxed()
                };
                let parents: Vec<BoxedStrategy<Option<usize>>> = (0..n)
                    .map(|i| {
                        if i == 0 {
                            Just(None).boxed()
                        } else {
                            prop_oneof![
                                3 => Just(None),
                                2 => (0usize..i).prop_map(Some),
                            ]
                            .boxed()
                        }
                    })
                    .collect();

                let facts = if n == 0 {
                    prop::collection::vec(
                        (0u64..=S_SCALE, 0usize..=1).prop_map(|(phi, c0)| Fact {
                            phi,
                            c0,
                            members: Vec::new(),
                        }),
                        0..=4,
                    )
                    .boxed()
                } else {
                    prop::collection::vec(
                        (
                            0u64..=S_SCALE,
                            0usize..=1,
                            prop::collection::vec(0usize..n, 0..=8),
                        )
                            .prop_map(|(phi, c0, members)| Fact { phi, c0, members }),
                        0..=16,
                    )
                    .boxed()
                };

                let chains = if n == 0 {
                    prop::collection::vec(
                        (0u64..=S_SCALE).prop_map(|psi| Chain {
                            psi,
                            members: Vec::new(),
                        }),
                        0..=4,
                    )
                    .boxed()
                } else {
                    prop::collection::vec(
                        (0u64..=S_SCALE, prop::collection::vec(0usize..n, 0..=8))
                            .prop_map(|(psi, members)| Chain { psi, members }),
                        0..=16,
                    )
                    .boxed()
                };

                (costs, scores, blocks, parents, facts, chains).prop_map(
                    move |(cost, score, block_of, parent, facts, chains)| {
                        StageA3Input::try_new(
                            n, num_blocks, budget, cost, score, block_of, parent, facts, chains,
                        )
                        .expect("strategy must always produce ValidInput")
                    },
                )
            })
        })
    }

    #[test]
    fn pl_sqrt_matches_lean_verified_extremum() {
        assert_eq!(pl_sqrt(0), 0);
        assert_eq!(pl_sqrt((N_MAX as u64) * S_SCALE), 5_657_350_000);
    }

    #[test]
    fn smart_constructor_enforces_all_valid_input_preconditions() {
        assert!(matches!(
            StageA3Input::try_new(
                N_MAX + 1,
                1,
                100,
                vec![1; N_MAX + 1],
                vec![0; N_MAX + 1],
                vec![0; N_MAX + 1],
                vec![None; N_MAX + 1],
                vec![],
                vec![],
            ),
            Err(StageA3Error::SentenceCountExceeded { .. })
        ));

        assert!(matches!(
            StageA3Input::try_new(
                1,
                1,
                B_MAX + 1,
                vec![1],
                vec![0],
                vec![0],
                vec![None],
                vec![],
                vec![],
            ),
            Err(StageA3Error::BudgetExceeded { .. })
        ));

        assert!(matches!(
            StageA3Input::try_new(
                2,
                1,
                10,
                vec![1, 1],
                vec![10, 10],
                vec![0, 0],
                vec![Some(1), None],
                vec![],
                vec![],
            ),
            Err(StageA3Error::InvalidParentOrder { .. })
        ));

        assert!(matches!(
            StageA3Input::try_new(
                1,
                1,
                10,
                vec![0],
                vec![10],
                vec![0],
                vec![None],
                vec![],
                vec![],
            ),
            Err(StageA3Error::InvalidSentenceCost { .. })
        ));

        assert!(matches!(
            StageA3Input::try_new(
                1,
                1,
                10,
                vec![1],
                vec![10],
                vec![0],
                vec![None],
                vec![Fact {
                    phi: 100,
                    c0: 2,
                    members: vec![0],
                }],
                vec![],
            ),
            Err(StageA3Error::FactTitleCountInvalid { .. })
        ));
    }

    #[test]
    fn extremal_max_bounds_do_not_overflow_i64_or_i128() {
        let n = N_MAX;
        let num_blocks = BLOCKS_MAX;
        let cost = vec![1u64; n];
        let score = vec![S_SCALE; n];
        let block_of: Vec<usize> = (0..n).map(|i| i % num_blocks).collect();
        let parent = vec![None; n];
        let facts: Vec<Fact> = (0..F_FACT_MAX)
            .map(|k| Fact {
                phi: S_SCALE,
                c0: 0,
                members: vec![k % n, (k + 1) % n, (k + 2) % n, (k + 3) % n],
            })
            .collect();
        let chains: Vec<Chain> = (0..CHAINS_MAX)
            .map(|k| Chain {
                psi: S_SCALE,
                members: vec![k % n, (k + 1) % n, (k + 2) % n, (k + 3) % n],
            })
            .collect();

        let inp = StageA3Input::try_new(
            n, num_blocks, B_MAX, cost, score, block_of, parent, facts, chains,
        )
        .expect("extremal input must satisfy ValidInput");

        let all_selected = vec![true; n];
        let max_f = evaluate_objective(&inp, &all_selected);
        assert!(max_f <= 52_495_424_000_000);
        assert!(max_f < 100_000_000_000_000);

        let res = stage_a3_run(&inp);
        assert!(res.total_cost <= B_MAX);
        assert!(res.objective_value < 100_000_000_000_000);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        // Property 1: 100% equivalence between incremental production selector and naive Lean port.
        #[test]
        fn prop_1_production_equals_naive(inp in arb_valid_input()) {
            let prod = stage_a3_run(&inp);
            let naive = stage_a3_select_naive(&inp);
            prop_assert_eq!(&prod.selected_indices, &naive);

            let mut mask = vec![false; inp.n()];
            for &idx in &prod.selected_indices {
                mask[idx] = true;
            }
            prop_assert_eq!(prod.objective_value, evaluate_objective(&inp, &mask));
            prop_assert_eq!(prod.total_cost, evaluate_total_cost(&inp, &mask));
        }

        // Property 2: Monotonicity and diminishing-returns submodularity of F(S) for all S <= T and u.
        #[test]
        fn prop_2_objective_monotone_and_submodular(
            inp in arb_valid_input().prop_filter("non-empty n", |x| x.n() > 0),
            s_seed in prop::collection::vec(0u8..3u8, 1..=32),
            u_seed in 0usize..1024,
        ) {
            let n = inp.n();
            let u = u_seed % n;
            let mut s = vec![false; n];
            let mut t = vec![false; n];
            for i in 0..n {
                let code = s_seed[i % s_seed.len()];
                if code == 1 {
                    t[i] = true;
                } else if code == 2 {
                    s[i] = true;
                    t[i] = true;
                }
            }

            let mut s_u = s.clone();
            s_u[u] = true;
            let mut t_u = t.clone();
            t_u[u] = true;

            let fs = evaluate_objective(&inp, &s);
            let fsu = evaluate_objective(&inp, &s_u);
            let ft = evaluate_objective(&inp, &t);
            let ftu = evaluate_objective(&inp, &t_u);

            prop_assert!(fs <= fsu, "monotonicity violated on S: {} > {}", fs, fsu);
            prop_assert!(ft <= ftu, "monotonicity violated on T: {} > {}", ft, ftu);
            prop_assert!(
                ftu - ft <= fsu - fs,
                "submodularity violated: (F(T+u)-F(T)={}) > (F(S+u)-F(S)={})",
                ftu - ft,
                fsu - fs
            );
        }

        // Property 3: Closure-closedness of final selected set S* (for all j in S*, cl(j) <= S*).
        #[test]
        fn prop_3_selected_set_is_closure_closed(inp in arb_valid_input()) {
            let selected = stage_a3_select(&inp);
            let mut mask = vec![false; inp.n()];
            for &j in &selected {
                mask[j] = true;
            }
            for &j in &selected {
                let cl = closure_of(&inp, j);
                prop_assert!(cl.is_some(), "selected sentence {} must be admissible", j);
                for &ancestor in cl.unwrap().as_slice() {
                    prop_assert!(
                        mask[ancestor],
                        "selected sentence {} missing closure member {}",
                        j,
                        ancestor
                    );
                }
            }
        }

        // Property 4: Strict total order axioms (irreflexive, asymmetric, transitive, trichotomous) of cand_better.
        #[test]
        fn prop_4_cand_better_is_strict_total_order(
            inp in arb_valid_input(),
            mask_bits in prop::collection::vec(any::<bool>(), 0..=32),
        ) {
            let mut state = IncrementalState::new(&inp);
            for i in 0..inp.n() {
                if mask_bits.get(i).copied().unwrap_or(false) {
                    if let Some((delta_arr, delta_len, delta_w)) = state.delta_bundle(i) {
                        if state.current_cost + delta_w <= inp.budget() {
                            let df = state.marginal_gain(&delta_arr[..delta_len]);
                            state.commit_delta(&delta_arr[..delta_len], delta_w, df);
                        }
                    }
                }
            }

            let rem = inp.budget() - state.current_cost;
            let mut feasible = Vec::new();
            for i in 0..inp.n() {
                if state.selected[i] {
                    continue;
                }
                if let Some((arr, len, dw)) = state.delta_bundle(i) {
                    if dw <= rem {
                        let df = state.marginal_gain(&arr[..len]);
                        if df > 0 {
                            feasible.push(CandidateMetrics {
                                index: i,
                                delta_f: df,
                                delta_w: dw,
                                min_idx: arr[0],
                            });
                        }
                    }
                }
            }

            for &a in &feasible {
                prop_assert!(!cand_better_metrics(a, a), "irreflexivity violated");
                for &b in &feasible {
                    if cand_better_metrics(a, b) {
                        prop_assert!(!cand_better_metrics(b, a), "asymmetry violated");
                    }
                    if a.index != b.index {
                        prop_assert!(
                            cand_better_metrics(a, b) || cand_better_metrics(b, a),
                            "trichotomy violated"
                        );
                    }
                    for &c in &feasible {
                        if cand_better_metrics(a, b) && cand_better_metrics(b, c) {
                            prop_assert!(
                                cand_better_metrics(a, c),
                                "transitivity violated"
                            );
                        }
                    }
                }
            }
        }

        // Property 5: Budget compliance (total_cost(S*) <= budget <= 512) and overflow absence.
        #[test]
        fn prop_5_within_budget_and_no_overflow(inp in arb_valid_input()) {
            let res = stage_a3_run(&inp);
            prop_assert!(inp.budget() <= B_MAX);
            prop_assert!(res.total_cost <= inp.budget());
            prop_assert!(res.total_cost <= B_MAX);
            prop_assert!(res.greedy_steps <= inp.n());
            prop_assert!(res.objective_value >= 0);
            prop_assert!(res.objective_value < 100_000_000_000_000);

            let state = IncrementalState::new(&inp);
            for i in 0..inp.n() {
                if let Some((arr, len, dw)) = state.delta_bundle(i) {
                    let df = state.marginal_gain(&arr[..len]);
                    let prod = i128::from(df) * i128::from(dw) * 100;
                    prop_assert!(prod < i128::from(i64::MAX));
                }
            }
        }

        // Property 6: 100% repeat-execution determinism on identical ValidInput.
        #[test]
        fn prop_6_repeat_execution_determinism(inp in arb_valid_input()) {
            let r1 = stage_a3_run(&inp);
            let r2 = stage_a3_run(&inp);
            let r3 = stage_a3_run(&inp);
            prop_assert_eq!(&r1, &r2);
            prop_assert_eq!(&r2, &r3);
        }
    }
}
