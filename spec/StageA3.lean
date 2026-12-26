/-
Formal specification and verification of the Stage A3 pure-integer extractive
selector (`spec/StageA3.lean`).

Depends solely on the Lean 4 standard library (`Init`).
-/

namespace StageA3

/-! ## Section 2. Global Constants and Input Domain Model -/

/-- Maximum number of sentences in a single article. -/
def N_MAX : Nat := 4096

/-- Maximum token budget for a single chunk (`B_eff <= B_MAX`). -/
def B_MAX : Nat := 512

/-- Upper scale bound for quantized Laplacian scores and item weights. -/
def S_SCALE : Nat := 1_000_000

/-- Maximum number of fact entries. -/
def F_FACT_MAX : Nat := 2048

/-- Maximum number of discourse blocks. -/
def BLOCKS_MAX : Nat := 256

/-- Maximum number of static `WM = 6` lexical chains. -/
def CHAINS_MAX : Nat := 2048

/-- Maximum atomic dependency closure depth (maximum bundle size `3`). -/
def D_MAX : Nat := 2

/-- Integer objective weight for sentence relevance (`mu_1 = 40`). -/
def μ₁ : Nat := 40

/-- Integer objective weight for saturated fact coverage (`mu_2 = 35`). -/
def μ₂ : Nat := 35

/-- Integer objective weight for block diversity (`mu_3 = 15`). -/
def μ₃ : Nat := 15

/-- Integer objective weight for lexical chain coherence (`mu_4 = 10`). -/
def μ₄ : Nat := 10

/-- Early-stopping rational threshold numerator (`theta_p = 15`). -/
def θ_p : Nat := 15

/-- Early-stopping rational threshold denominator (`theta_q = 100`). -/
def θ_q : Nat := 100

/-- Factual coverage item `(phi, c0, members)`. -/
structure Fact (n : Nat) where
  phi : Nat
  c0 : Nat
  members : List (Fin n)

/-- Static `WM = 6` lexical chain item `(psi, members)`. -/
structure Chain (n : Nat) where
  psi : Nat
  members : List (Fin n)

/-- Input instance for the Stage A3 pure-integer selector. -/
structure StageA3Input where
  n : Nat
  numBlocks : Nat
  budget : Nat
  cost : Fin n → Nat
  score : Fin n → Nat
  blockOf : Fin n → Fin numBlocks
  parent : Fin n → Option (Fin n)
  facts : List (Fact n)
  chains : List (Chain n)

/-- Well-formedness and domain-bound predicate for `StageA3Input`. -/
structure ValidInput (inp : StageA3Input) : Prop where
  h_n : inp.n ≤ N_MAX
  h_budget : inp.budget ≤ B_MAX
  h_blocks : inp.numBlocks ≤ BLOCKS_MAX
  h_cost_pos : ∀ i : Fin inp.n, 1 ≤ inp.cost i
  h_cost_le : ∀ i : Fin inp.n, inp.cost i ≤ B_MAX
  h_score : ∀ i : Fin inp.n, inp.score i ≤ S_SCALE
  h_parent : ∀ i k : Fin inp.n, inp.parent i = some k → k.val < i.val
  h_facts_len : inp.facts.length ≤ F_FACT_MAX
  h_facts_valid : ∀ f ∈ inp.facts, f.phi ≤ S_SCALE ∧ f.c0 ≤ 1
  h_chains_len : inp.chains.length ≤ CHAINS_MAX
  h_chains_valid : ∀ c ∈ inp.chains, c.psi ≤ S_SCALE

/-! ## Finite Set Representation and Finite Summation Infrastructure -/

/-- Subset of `Fin n` represented by its decidable characteristic function. -/
abbrev FinSet (n : Nat) : Type := Fin n → Bool

/-- Empty subset of `Fin n`. -/
def emptySet {n : Nat} : FinSet n := fun _ => false

/-- Subset inclusion relation `S ⊆ T`. -/
def subsetSet {n : Nat} (S T : FinSet n) : Prop :=
  ∀ i : Fin n, S i = true → T i = true

/-- Insert a single element `u` into `S` (`S ∪ {u}`). -/
def insertSet {n : Nat} (u : Fin n) (S : FinSet n) : FinSet n :=
  fun i => S i || decide (i = u)

/-- Union of two subsets `S ∪ T`. -/
def unionSet {n : Nat} (S T : FinSet n) : FinSet n :=
  fun i => S i || T i

/-- Set difference `S \ T`. -/
def diffSet {n : Nat} (S T : FinSet n) : FinSet n :=
  fun i => S i && !(T i)

/-- Convert a list of `Fin n` indices into its characteristic subset. -/
def ofListSet {n : Nat} (xs : List (Fin n)) : FinSet n :=
  fun i => xs.any (fun j => decide (i = j))

theorem ofListSet_eq_true_iff {n : Nat} (xs : List (Fin n)) (i : Fin n) :
    ofListSet xs i = true ↔ i ∈ xs := by
  unfold ofListSet
  simp only [List.any_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨j, hj, rfl⟩
    exact hj
  · intro hi
    exact ⟨i, hi, rfl⟩

/-- Canonical ascending list `[0, 1, ..., n - 1]` of all elements of `Fin n`. -/
def finRange : (n : Nat) → List (Fin n)
  | 0 => []
  | n + 1 => ⟨0, Nat.zero_lt_succ n⟩ :: (finRange n).map Fin.succ

theorem finRange_length (n : Nat) : (finRange n).length = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [finRange, ih]

theorem mem_finRange {n : Nat} (i : Fin n) : i ∈ finRange n := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    cases i using Fin.cases with
    | zero =>
      simp [finRange]
    | succ j =>
      simp only [finRange, List.mem_cons, List.mem_map]
      right
      exact ⟨j, ih j, rfl⟩

theorem finRange_pairwise_lt (n : Nat) :
    List.Pairwise (fun a b : Fin n => a.val < b.val) (finRange n) := by
  induction n with
  | zero =>
    simp [finRange]
  | succ n ih =>
    simp only [finRange, List.pairwise_cons, List.mem_map]
    constructor
    · rintro b ⟨j, _, rfl⟩
      exact Nat.zero_lt_succ j.val
    · rw [List.pairwise_map]
      exact List.Pairwise.imp (fun h => Nat.succ_lt_succ h) ih

theorem finRange_pairwise_ne (n : Nat) :
    List.Pairwise (fun a b : Fin n => a ≠ b) (finRange n) := by
  apply List.Pairwise.imp _ (finRange_pairwise_lt n)
  intro a b h hEq
  subst hEq
  exact Nat.lt_irrefl _ h

/-- Canonical duplicate-free sorted list view of `S : FinSet n`. -/
def toSortedList {n : Nat} (S : FinSet n) : List (Fin n) :=
  (finRange n).filter S

/-- Sum a natural-number valuation over a list. -/
def listSum {α : Type} (xs : List α) (f : α → Nat) : Nat :=
  match xs with
  | [] => 0
  | x :: rest => f x + listSum rest f

theorem listSum_congr {α : Type} {xs : List α} {f g : α → Nat}
    (h : ∀ x ∈ xs, f x = g x) : listSum xs f = listSum xs g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [listSum]
    have hx : f x = g x := h x (List.mem_cons_self ..)
    have hrest : listSum rest f = listSum rest g :=
      ih (fun y hy => h y (List.mem_cons_of_mem x hy))
    omega

theorem listSum_zero {α : Type} {xs : List α} {f : α → Nat}
    (h : ∀ x ∈ xs, f x = 0) : listSum xs f = 0 := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [listSum]
    have hx : f x = 0 := h x (List.mem_cons_self ..)
    have hrest : listSum rest f = 0 :=
      ih (fun y hy => h y (List.mem_cons_of_mem x hy))
    omega

theorem listSum_le {α : Type} {xs : List α} {f g : α → Nat}
    (h : ∀ x ∈ xs, f x ≤ g x) : listSum xs f ≤ listSum xs g := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons x rest ih =>
    simp only [listSum]
    have hx : f x ≤ g x := h x (List.mem_cons_self ..)
    have hrest : listSum rest f ≤ listSum rest g :=
      ih (fun y hy => h y (List.mem_cons_of_mem x hy))
    omega

theorem listSum_add {α : Type} (xs : List α) (f g : α → Nat) :
    listSum xs (fun x => f x + g x) = listSum xs f + listSum xs g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [listSum]
    rw [ih]
    omega

theorem listSum_sub {α : Type} {xs : List α} {f g : α → Nat}
    (h : ∀ x ∈ xs, g x ≤ f x) :
    listSum xs f - listSum xs g = listSum xs (fun x => f x - g x) := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [listSum]
    have hx : g x ≤ f x := h x (List.mem_cons_self ..)
    have hrest_le : listSum rest g ≤ listSum rest f :=
      listSum_le (fun y hy => h y (List.mem_cons_of_mem x hy))
    have hrest_eq : listSum rest f - listSum rest g = listSum rest (fun y => f y - g y) :=
      ih (fun y hy => h y (List.mem_cons_of_mem x hy))
    omega

theorem listSum_const_bound {α : Type} {xs : List α} {f : α → Nat} {c : Nat}
    (h : ∀ x ∈ xs, f x ≤ c) : listSum xs f ≤ xs.length * c := by
  induction xs with
  | nil => simp [listSum]
  | cons x rest ih =>
    simp only [listSum, List.length_cons]
    have hx : f x ≤ c := h x (List.mem_cons_self ..)
    have hrest : listSum rest f ≤ rest.length * c :=
      ih (fun y hy => h y (List.mem_cons_of_mem x hy))
    calc
      f x + listSum rest f ≤ c + rest.length * c := by omega
      _ = (rest.length + 1) * c := by
        rw [Nat.succ_mul, Nat.add_comm]

theorem listSum_mem_le {α : Type} {xs : List α} {f : α → Nat} {u : α}
    (hu : u ∈ xs) : f u ≤ listSum xs f := by
  induction xs with
  | nil => cases hu
  | cons x rest ih =>
    simp only [listSum]
    rcases List.mem_cons.mp hu with rfl | hmem
    · omega
    · have hle := ih hmem
      omega

theorem listSum_point_add {α : Type} {xs : List α} {f g : α → Nat} {u : α} {d : Nat}
    (hNodup : List.Pairwise (· ≠ ·) xs)
    (hu : u ∈ xs)
    (hAt : g u = f u + d)
    (hOther : ∀ x ∈ xs, x ≠ u → g x = f x) :
    listSum xs g = listSum xs f + d := by
  induction xs with
  | nil => cases hu
  | cons x rest ih =>
    simp only [listSum]
    rw [List.pairwise_cons] at hNodup
    rcases hNodup with ⟨hNotEq, hPairRest⟩
    by_cases hxu : x = u
    · subst hxu
      have hRestEq : listSum rest g = listSum rest f := by
        apply listSum_congr
        intro y hy
        exact hOther y (List.mem_cons_of_mem x hy) (fun hyx => hNotEq y hy hyx.symm)
      rw [hAt, hRestEq]
      omega
    · rcases List.mem_cons.mp hu with rfl | hmem
      · exact False.elim (hxu rfl)
      · have hxEq : g x = f x := hOther x (List.mem_cons_self ..) hxu
        have hRest := ih hPairRest hmem (fun y hy hyu => hOther y (List.mem_cons_of_mem x hy) hyu)
        rw [hxEq, hRest]
        omega

/-! ## Section 3. Objective Function `F(S)` and Concave Components -/

/-- Saturating fact coverage lookup table `g_sat`. -/
def g_sat : Nat → Nat
  | 0 => 0
  | 1 => 100
  | 2 => 135
  | 3 => 150
  | _ + 4 => 155

/-- Saturating lexical chain lookup table `h_chain`. -/
def h_chain : Nat → Nat
  | 0 => 0
  | 1 => 100
  | 2 => 140
  | 3 => 155
  | _ + 4 => 160

/-- 10-segment piecewise-linear integer concave approximation to `10^5 * sqrt(x)`. -/
def pl_sqrt (x : Nat) : Nat :=
    1 * x
  + 667 * Nat.min x 10_000
  + 167 * Nat.min x 40_000
  + 83 * Nat.min x 160_000
  + 42 * Nat.min x 640_000
  + 21 * Nat.min x 2_560_000
  + 10 * Nat.min x 10_240_000
  + 5 * Nat.min x 40_960_000
  + 3 * Nat.min x 163_840_000
  + 1 * Nat.min x 655_360_000

/-- Number of deduplicated members of `ms` belonging to `S`. -/
def countIn {n : Nat} (S : FinSet n) (ms : List (Fin n)) : Nat :=
  listSum (finRange n) (fun i =>
    if S i && ms.any (fun j => decide (i = j)) then 1 else 0)

/-- Order-preserving duplicate removal on a list. -/
def dedupList {α : Type} [DecidableEq α] : List α → List α
  | [] => []
  | x :: xs => if x ∈ xs then dedupList xs else x :: dedupList xs

theorem mem_dedupList_iff {α : Type} [DecidableEq α] (x : α) (xs : List α) :
    x ∈ dedupList xs ↔ x ∈ xs := by
  induction xs with
  | nil => rfl
  | cons a rest ih =>
    simp only [dedupList]
    split
    · rename_i ha
      rw [ih, List.mem_cons]
      constructor
      · intro h
        exact Or.inr h
      · rintro (rfl | h)
        · exact ha
        · exact h
    · simp only [List.mem_cons, ih]

theorem dedupList_pairwise_ne {α : Type} [DecidableEq α] (xs : List α) :
    List.Pairwise (· ≠ ·) (dedupList xs) := by
  induction xs with
  | nil => simp [dedupList]
  | cons a rest ih =>
    simp only [dedupList]
    split
    · exact ih
    · rename_i hNotMem
      rw [List.pairwise_cons]
      refine ⟨?_, ih⟩
      intro y hy hEq
      subst hEq
      exact hNotMem ((mem_dedupList_iff a rest).mp hy)

theorem countIn_nodup_eq_filter_length {n : Nat} (S : FinSet n) (xs : List (Fin n))
    (hNodup : List.Pairwise (· ≠ ·) xs) :
    countIn S xs = (xs.filter S).length := by
  induction xs with
  | nil =>
    unfold countIn
    simp only [List.any_nil, Bool.and_false, List.filter_nil, List.length_nil]
    exact listSum_zero (fun _ _ => rfl)
  | cons x rest ih =>
    rw [List.pairwise_cons] at hNodup
    rcases hNodup with ⟨hNotEq, hPairRest⟩
    have hNotAny : rest.any (fun j => decide (x = j)) = false := by
      cases h : rest.any (fun j => decide (x = j)) with
      | false => rfl
      | true =>
        simp only [List.any_eq_true, decide_eq_true_eq] at h
        rcases h with ⟨j, hjMem, rfl⟩
        exact False.elim (hNotEq x hjMem rfl)
    cases hSx : S x with
    | false =>
      have hCongr : countIn S (x :: rest) = countIn S rest := by
        apply listSum_congr
        intro i _
        by_cases hix : i = x
        · subst hix
          simp [hSx]
        · simp [List.any_cons, hix]
      rw [hCongr, ih hPairRest]
      simp [hSx]
    | true =>
      have hStep : countIn S (x :: rest) = countIn S rest + 1 := by
        unfold countIn
        apply listSum_point_add (finRange_pairwise_ne n) (mem_finRange x)
        · simp [List.any_cons, hSx, hNotAny]
        · intro i _ hix
          simp [List.any_cons, hix]
      rw [hStep, ih hPairRest]
      simp [hSx]

/-- `countIn S ms` equals the count of elements in `S` after deduplicating `ms`. -/
theorem countIn_eq_dedupList_filter {n : Nat} (S : FinSet n) (ms : List (Fin n)) :
    countIn S ms = ((dedupList ms).filter S).length := by
  have hCongr : countIn S ms = countIn S (dedupList ms) := by
    apply listSum_congr
    intro i _
    have hAny : (dedupList ms).any (fun j => decide (i = j)) =
                ms.any (fun j => decide (i = j)) := by
      apply Bool.eq_iff_iff.mpr
      simp only [List.any_eq_true, decide_eq_true_eq]
      constructor
      · rintro ⟨j, hj, rfl⟩
        exact ⟨i, (mem_dedupList_iff i ms).mp hj, rfl⟩
      · rintro ⟨j, hj, rfl⟩
        exact ⟨i, (mem_dedupList_iff i ms).mpr hj, rfl⟩
    rw [hAny]
  rw [hCongr]
  exact countIn_nodup_eq_filter_length S (dedupList ms) (dedupList_pairwise_ne ms)

/-- Term 1 (unweighted): relevance score sum `∑_{i ∈ S} (100 * r_i)`. -/
def relevanceTerm (inp : StageA3Input) (S : FinSet inp.n) : Nat :=
  listSum (finRange inp.n) (fun i => if S i then 100 * inp.score i else 0)

/-- Term 2 (unweighted): saturated factual coverage sum. -/
def factsTerm (inp : StageA3Input) (S : FinSet inp.n) : Nat :=
  listSum inp.facts (fun f =>
    f.phi * (g_sat (f.c0 + countIn S f.members) - g_sat f.c0))

/-- Score sum within block `b` restricted to `S`. -/
def blockScoreSum (inp : StageA3Input) (S : FinSet inp.n) (b : Fin inp.numBlocks) : Nat :=
  listSum (finRange inp.n) (fun i =>
    if S i && decide (inp.blockOf i = b) then inp.score i else 0)

/-- Term 3 (unweighted): piecewise-linear square-root block diversity sum. -/
def diversityTerm (inp : StageA3Input) (S : FinSet inp.n) : Nat :=
  listSum (finRange inp.numBlocks) (fun b => pl_sqrt (blockScoreSum inp S b))

/-- Term 4 (unweighted): static lexical chain coherence sum. -/
def chainsTerm (inp : StageA3Input) (S : FinSet inp.n) : Nat :=
  listSum inp.chains (fun c => c.psi * h_chain (countIn S c.members))

/-- Complete pure-integer Stage A3 objective function `F(S)`. -/
def F (inp : StageA3Input) (S : FinSet inp.n) : Nat :=
    μ₁ * relevanceTerm inp S
  + μ₂ * factsTerm inp S
  + μ₃ * diversityTerm inp S
  + μ₄ * chainsTerm inp S

/-! ### Concavity and Monotonicity Lemmas for Objective Components -/

theorem pl_sqrt_zero : pl_sqrt 0 = 0 := by
  decide

theorem pl_sqrt_le_1000_mul (x : Nat) : pl_sqrt x ≤ 1000 * x := by
  unfold pl_sqrt
  simp only [Nat.min_def]
  split <;> split <;> split <;> split <;> split <;> split <;> split <;> split <;> split <;> omega

theorem min_mono_left (k : Nat) {x y : Nat} (hxy : x ≤ y) :
    Nat.min x k ≤ Nat.min y k := by
  simp only [Nat.min_def]
  split <;> split <;> omega

theorem min_concave_step (k d : Nat) {x y : Nat} (hxy : x ≤ y) :
    Nat.min (y + d) k - Nat.min y k ≤ Nat.min (x + d) k - Nat.min x k := by
  simp only [Nat.min_def]
  split <;> split <;> split <;> split <;> omega

theorem pl_sqrt_mono {x y : Nat} (hxy : x ≤ y) : pl_sqrt x ≤ pl_sqrt y := by
  unfold pl_sqrt
  have h1 := min_mono_left 10_000 hxy
  have h2 := min_mono_left 40_000 hxy
  have h3 := min_mono_left 160_000 hxy
  have h4 := min_mono_left 640_000 hxy
  have h5 := min_mono_left 2_560_000 hxy
  have h6 := min_mono_left 10_240_000 hxy
  have h7 := min_mono_left 40_960_000 hxy
  have h8 := min_mono_left 163_840_000 hxy
  have h9 := min_mono_left 655_360_000 hxy
  omega

theorem pl_sqrt_concave {x y : Nat} (d : Nat) (hxy : x ≤ y) :
    pl_sqrt (y + d) - pl_sqrt y ≤ pl_sqrt (x + d) - pl_sqrt x := by
  unfold pl_sqrt
  have m1x := min_mono_left 10_000 (Nat.le_add_right x d)
  have m2x := min_mono_left 40_000 (Nat.le_add_right x d)
  have m3x := min_mono_left 160_000 (Nat.le_add_right x d)
  have m4x := min_mono_left 640_000 (Nat.le_add_right x d)
  have m5x := min_mono_left 2_560_000 (Nat.le_add_right x d)
  have m6x := min_mono_left 10_240_000 (Nat.le_add_right x d)
  have m7x := min_mono_left 40_960_000 (Nat.le_add_right x d)
  have m8x := min_mono_left 163_840_000 (Nat.le_add_right x d)
  have m9x := min_mono_left 655_360_000 (Nat.le_add_right x d)
  have m1y := min_mono_left 10_000 (Nat.le_add_right y d)
  have m2y := min_mono_left 40_000 (Nat.le_add_right y d)
  have m3y := min_mono_left 160_000 (Nat.le_add_right y d)
  have m4y := min_mono_left 640_000 (Nat.le_add_right y d)
  have m5y := min_mono_left 2_560_000 (Nat.le_add_right y d)
  have m6y := min_mono_left 10_240_000 (Nat.le_add_right y d)
  have m7y := min_mono_left 40_960_000 (Nat.le_add_right y d)
  have m8y := min_mono_left 163_840_000 (Nat.le_add_right y d)
  have m9y := min_mono_left 655_360_000 (Nat.le_add_right y d)
  have c1 := min_concave_step 10_000 d hxy
  have c2 := min_concave_step 40_000 d hxy
  have c3 := min_concave_step 160_000 d hxy
  have c4 := min_concave_step 640_000 d hxy
  have c5 := min_concave_step 2_560_000 d hxy
  have c6 := min_concave_step 10_240_000 d hxy
  have c7 := min_concave_step 40_960_000 d hxy
  have c8 := min_concave_step 163_840_000 d hxy
  have c9 := min_concave_step 655_360_000 d hxy
  omega

theorem g_sat_le_155 (k : Nat) : g_sat k ≤ 155 := by
  match k with
  | 0 | 1 | 2 | 3 | _ + 4 => simp [g_sat]

theorem g_sat_step_mono (k : Nat) : g_sat k ≤ g_sat (k + 1) := by
  match k with
  | 0 | 1 | 2 | 3 | _ + 4 => simp [g_sat]

theorem g_sat_mono {a b : Nat} (hab : a ≤ b) : g_sat a ≤ g_sat b := by
  induction b with
  | zero =>
    have ha : a = 0 := by omega
    subst ha
    exact Nat.le_refl _
  | succ b ih =>
    by_cases h : a ≤ b
    · exact Nat.le_trans (ih h) (g_sat_step_mono b)
    · have ha : a = b + 1 := by omega
      subst ha
      exact Nat.le_refl _

theorem g_sat_diff_step (k : Nat) :
    g_sat (k + 2) - g_sat (k + 1) ≤ g_sat (k + 1) - g_sat k := by
  match k with
  | 0 | 1 | 2 | 3 | _ + 4 => simp [g_sat]

theorem g_sat_concave {a b : Nat} (hab : a ≤ b) :
    g_sat (b + 1) - g_sat b ≤ g_sat (a + 1) - g_sat a := by
  induction b with
  | zero =>
    have ha : a = 0 := by omega
    subst ha
    exact Nat.le_refl _
  | succ b ih =>
    by_cases h : a ≤ b
    · exact Nat.le_trans (g_sat_diff_step b) (ih h)
    · have ha : a = b + 1 := by omega
      subst ha
      exact Nat.le_refl _

theorem h_chain_le_160 (k : Nat) : h_chain k ≤ 160 := by
  match k with
  | 0 | 1 | 2 | 3 | _ + 4 => simp [h_chain]

theorem h_chain_step_mono (k : Nat) : h_chain k ≤ h_chain (k + 1) := by
  match k with
  | 0 | 1 | 2 | 3 | _ + 4 => simp [h_chain]

theorem h_chain_mono {a b : Nat} (hab : a ≤ b) : h_chain a ≤ h_chain b := by
  induction b with
  | zero =>
    have ha : a = 0 := by omega
    subst ha
    exact Nat.le_refl _
  | succ b ih =>
    by_cases h : a ≤ b
    · exact Nat.le_trans (ih h) (h_chain_step_mono b)
    · have ha : a = b + 1 := by omega
      subst ha
      exact Nat.le_refl _

theorem h_chain_diff_step (k : Nat) :
    h_chain (k + 2) - h_chain (k + 1) ≤ h_chain (k + 1) - h_chain k := by
  match k with
  | 0 | 1 | 2 | 3 | _ + 4 => simp [h_chain]

theorem h_chain_concave {a b : Nat} (hab : a ≤ b) :
    h_chain (b + 1) - h_chain b ≤ h_chain (a + 1) - h_chain a := by
  induction b with
  | zero =>
    have ha : a = 0 := by omega
    subst ha
    exact Nat.le_refl _
  | succ b ih =>
    by_cases h : a ≤ b
    · exact Nat.le_trans (h_chain_diff_step b) (ih h)
    · have ha : a = b + 1 := by omega
      subst ha
      exact Nat.le_refl _

/-! ### Subset and Pointwise Marginal Lemmas -/

theorem subset_insert {n : Nat} (S : FinSet n) (u : Fin n) :
    subsetSet S (insertSet u S) := by
  intro i hi
  simp [insertSet, hi]

theorem insert_eq_self {n : Nat} {S : FinSet n} {u : Fin n} (hu : S u = true) :
    insertSet u S = S := by
  funext i
  unfold insertSet
  by_cases hiu : i = u
  · subst hiu
    simp [hu]
  · simp [hiu]

theorem countIn_mono {n : Nat} {S T : FinSet n} (hST : subsetSet S T) (ms : List (Fin n)) :
    countIn S ms ≤ countIn T ms := by
  apply listSum_le
  intro i _
  by_cases hSi : S i = true
  · have hTi : T i = true := hST i hSi
    simp [hSi, hTi]
  · have hSf : S i = false := Bool.eq_false_iff.mpr hSi
    simp [hSf]

theorem countIn_insert_not_mem {n : Nat} (S : FinSet n) (ms : List (Fin n)) (u : Fin n)
    (hNot : ms.any (fun j => decide (u = j)) = false) :
    countIn (insertSet u S) ms = countIn S ms := by
  apply listSum_congr
  intro i _
  by_cases hiu : i = u
  · subst hiu
    simp [hNot]
  · simp [insertSet, hiu]

theorem countIn_insert_mem_false {n : Nat} (S : FinSet n) (ms : List (Fin n)) (u : Fin n)
    (hSu : S u = false) (hMem : ms.any (fun j => decide (u = j)) = true) :
    countIn (insertSet u S) ms = countIn S ms + 1 := by
  unfold countIn
  apply listSum_point_add (finRange_pairwise_ne n) (mem_finRange u)
  · simp [insertSet, hSu, hMem]
  · intro i _ hiu
    simp [insertSet, hiu]

theorem blockScoreSum_mono (inp : StageA3Input) {S T : FinSet inp.n}
    (hST : subsetSet S T) (b : Fin inp.numBlocks) :
    blockScoreSum inp S b ≤ blockScoreSum inp T b := by
  apply listSum_le
  intro i _
  by_cases hSi : S i = true
  · have hTi : T i = true := hST i hSi
    simp [hSi, hTi]
  · have hSf : S i = false := Bool.eq_false_iff.mpr hSi
    simp [hSf]

theorem blockScoreSum_insert_other (inp : StageA3Input) (S : FinSet inp.n)
    (u : Fin inp.n) (b : Fin inp.numBlocks) (hb : inp.blockOf u ≠ b) :
    blockScoreSum inp (insertSet u S) b = blockScoreSum inp S b := by
  apply listSum_congr
  intro i _
  by_cases hiu : i = u
  · subst hiu
    simp [hb]
  · simp [insertSet, hiu]

theorem blockScoreSum_insert_same_false (inp : StageA3Input) (S : FinSet inp.n)
    (u : Fin inp.n) (b : Fin inp.numBlocks) (hSu : S u = false) (hb : inp.blockOf u = b) :
    blockScoreSum inp (insertSet u S) b = blockScoreSum inp S b + inp.score u := by
  unfold blockScoreSum
  apply listSum_point_add (finRange_pairwise_ne inp.n) (mem_finRange u)
  · simp [insertSet, hSu, hb]
  · intro i _ hiu
    simp [insertSet, hiu]

theorem relevanceTerm_mono (inp : StageA3Input) {S T : FinSet inp.n} (hST : subsetSet S T) :
    relevanceTerm inp S ≤ relevanceTerm inp T := by
  apply listSum_le
  intro i _
  by_cases hSi : S i = true
  · have hTi : T i = true := hST i hSi
    simp [hSi, hTi]
  · have hSf : S i = false := Bool.eq_false_iff.mpr hSi
    simp [hSf]

theorem factsTerm_mono (inp : StageA3Input) {S T : FinSet inp.n} (hST : subsetSet S T) :
    factsTerm inp S ≤ factsTerm inp T := by
  apply listSum_le
  intro f _
  have hc : f.c0 + countIn S f.members ≤ f.c0 + countIn T f.members := by
    have h1 := countIn_mono hST f.members
    omega
  have hg := g_sat_mono hc
  exact Nat.mul_le_mul_left f.phi (Nat.sub_le_sub_right hg (g_sat f.c0))

theorem diversityTerm_mono (inp : StageA3Input) {S T : FinSet inp.n} (hST : subsetSet S T) :
    diversityTerm inp S ≤ diversityTerm inp T := by
  apply listSum_le
  intro b _
  exact pl_sqrt_mono (blockScoreSum_mono inp hST b)

theorem chainsTerm_mono (inp : StageA3Input) {S T : FinSet inp.n} (hST : subsetSet S T) :
    chainsTerm inp S ≤ chainsTerm inp T := by
  apply listSum_le
  intro c _
  exact Nat.mul_le_mul_left c.psi (h_chain_mono (countIn_mono hST c.members))

theorem relevanceTerm_submodular (inp : StageA3Input) {S T : FinSet inp.n}
    (u : Fin inp.n) (hST : subsetSet S T) :
    relevanceTerm inp (insertSet u T) - relevanceTerm inp T ≤
    relevanceTerm inp (insertSet u S) - relevanceTerm inp S := by
  unfold relevanceTerm
  rw [listSum_sub (fun i _ => by
        by_cases hTi : T i = true
        · simp [insertSet, hTi]
        · have hTf : T i = false := Bool.eq_false_iff.mpr hTi
          simp [hTf])]
  rw [listSum_sub (fun i _ => by
        by_cases hSi : S i = true
        · simp [insertSet, hSi]
        · have hSf : S i = false := Bool.eq_false_iff.mpr hSi
          simp [hSf])]
  apply listSum_le
  intro i _
  by_cases hiu : i = u
  · subst hiu
    by_cases hSu : S i = true
    · have hTu : T i = true := hST i hSu
      simp [insertSet, hSu, hTu]
    · have hSf : S i = false := Bool.eq_false_iff.mpr hSu
      by_cases hTu : T i = true <;> simp [insertSet, hSf, hTu]
  · simp [insertSet, hiu]

theorem factsTerm_submodular (inp : StageA3Input) {S T : FinSet inp.n}
    (u : Fin inp.n) (hST : subsetSet S T) :
    factsTerm inp (insertSet u T) - factsTerm inp T ≤
    factsTerm inp (insertSet u S) - factsTerm inp S := by
  unfold factsTerm
  have hLeT : ∀ f ∈ inp.facts,
      f.phi * (g_sat (f.c0 + countIn T f.members) - g_sat f.c0) ≤
      f.phi * (g_sat (f.c0 + countIn (insertSet u T) f.members) - g_sat f.c0) := by
    intro f _
    have hc := countIn_mono (subset_insert T u) f.members
    have hg := g_sat_mono (by omega : f.c0 + countIn T f.members ≤ f.c0 + countIn (insertSet u T) f.members)
    exact Nat.mul_le_mul_left f.phi (Nat.sub_le_sub_right hg _)
  have hLeS : ∀ f ∈ inp.facts,
      f.phi * (g_sat (f.c0 + countIn S f.members) - g_sat f.c0) ≤
      f.phi * (g_sat (f.c0 + countIn (insertSet u S) f.members) - g_sat f.c0) := by
    intro f _
    have hc := countIn_mono (subset_insert S u) f.members
    have hg := g_sat_mono (by omega : f.c0 + countIn S f.members ≤ f.c0 + countIn (insertSet u S) f.members)
    exact Nat.mul_le_mul_left f.phi (Nat.sub_le_sub_right hg _)
  rw [listSum_sub hLeT, listSum_sub hLeS]
  apply listSum_le
  intro f _
  rw [← Nat.mul_sub_left_distrib, ← Nat.mul_sub_left_distrib]
  apply Nat.mul_le_mul_left
  by_cases hTu : T u = true
  · rw [insert_eq_self hTu, Nat.sub_self]
    exact Nat.zero_le _
  · have hTf : T u = false := Bool.eq_false_iff.mpr hTu
    have hSf : S u = false := by
      cases h : S u with
      | false => rfl
      | true => exact False.elim (hTu (hST u h))
    cases hMem : f.members.any (fun j => decide (u = j)) with
    | false =>
      rw [countIn_insert_not_mem T f.members u hMem, Nat.sub_self]
      exact Nat.zero_le _
    | true =>
      rw [countIn_insert_mem_false T f.members u hTf hMem]
      rw [countIn_insert_mem_false S f.members u hSf hMem]
      have hg0T : g_sat f.c0 ≤ g_sat (f.c0 + countIn T f.members) :=
        g_sat_mono (Nat.le_add_right _ _)
      have hg1T : g_sat (f.c0 + countIn T f.members) ≤ g_sat (f.c0 + countIn T f.members + 1) :=
        g_sat_step_mono _
      have hg0S : g_sat f.c0 ≤ g_sat (f.c0 + countIn S f.members) :=
        g_sat_mono (Nat.le_add_right _ _)
      have hg1S : g_sat (f.c0 + countIn S f.members) ≤ g_sat (f.c0 + countIn S f.members + 1) :=
        g_sat_step_mono _
      have hcST : f.c0 + countIn S f.members ≤ f.c0 + countIn T f.members := by
        have h1 := countIn_mono hST f.members
        omega
      have hConc := g_sat_concave hcST
      have hAddT : f.c0 + (countIn T f.members + 1) = f.c0 + countIn T f.members + 1 := by omega
      have hAddS : f.c0 + (countIn S f.members + 1) = f.c0 + countIn S f.members + 1 := by omega
      rw [hAddT, hAddS]
      omega

theorem diversityTerm_submodular (inp : StageA3Input) {S T : FinSet inp.n}
    (u : Fin inp.n) (hST : subsetSet S T) :
    diversityTerm inp (insertSet u T) - diversityTerm inp T ≤
    diversityTerm inp (insertSet u S) - diversityTerm inp S := by
  unfold diversityTerm
  have hLeT : ∀ b ∈ finRange inp.numBlocks,
      pl_sqrt (blockScoreSum inp T b) ≤ pl_sqrt (blockScoreSum inp (insertSet u T) b) :=
    fun b _ => pl_sqrt_mono (blockScoreSum_mono inp (subset_insert T u) b)
  have hLeS : ∀ b ∈ finRange inp.numBlocks,
      pl_sqrt (blockScoreSum inp S b) ≤ pl_sqrt (blockScoreSum inp (insertSet u S) b) :=
    fun b _ => pl_sqrt_mono (blockScoreSum_mono inp (subset_insert S u) b)
  rw [listSum_sub hLeT, listSum_sub hLeS]
  apply listSum_le
  intro b _
  by_cases hTu : T u = true
  · rw [insert_eq_self hTu, Nat.sub_self]
    exact Nat.zero_le _
  · have hTf : T u = false := Bool.eq_false_iff.mpr hTu
    have hSf : S u = false := by
      cases h : S u with
      | false => rfl
      | true => exact False.elim (hTu (hST u h))
    by_cases hb : inp.blockOf u = b
    · rw [blockScoreSum_insert_same_false inp T u b hTf hb]
      rw [blockScoreSum_insert_same_false inp S u b hSf hb]
      exact pl_sqrt_concave (inp.score u) (blockScoreSum_mono inp hST b)
    · rw [blockScoreSum_insert_other inp T u b hb, Nat.sub_self]
      exact Nat.zero_le _

theorem chainsTerm_submodular (inp : StageA3Input) {S T : FinSet inp.n}
    (u : Fin inp.n) (hST : subsetSet S T) :
    chainsTerm inp (insertSet u T) - chainsTerm inp T ≤
    chainsTerm inp (insertSet u S) - chainsTerm inp S := by
  unfold chainsTerm
  have hLeT : ∀ c ∈ inp.chains,
      c.psi * h_chain (countIn T c.members) ≤
      c.psi * h_chain (countIn (insertSet u T) c.members) :=
    fun c _ => Nat.mul_le_mul_left c.psi (h_chain_mono (countIn_mono (subset_insert T u) c.members))
  have hLeS : ∀ c ∈ inp.chains,
      c.psi * h_chain (countIn S c.members) ≤
      c.psi * h_chain (countIn (insertSet u S) c.members) :=
    fun c _ => Nat.mul_le_mul_left c.psi (h_chain_mono (countIn_mono (subset_insert S u) c.members))
  rw [listSum_sub hLeT, listSum_sub hLeS]
  apply listSum_le
  intro c _
  rw [← Nat.mul_sub_left_distrib, ← Nat.mul_sub_left_distrib]
  apply Nat.mul_le_mul_left
  by_cases hTu : T u = true
  · rw [insert_eq_self hTu, Nat.sub_self]
    exact Nat.zero_le _
  · have hTf : T u = false := Bool.eq_false_iff.mpr hTu
    have hSf : S u = false := by
      cases h : S u with
      | false => rfl
      | true => exact False.elim (hTu (hST u h))
    cases hMem : c.members.any (fun j => decide (u = j)) with
    | false =>
      rw [countIn_insert_not_mem T c.members u hMem, Nat.sub_self]
      exact Nat.zero_le _
    | true =>
      rw [countIn_insert_mem_false T c.members u hTf hMem]
      rw [countIn_insert_mem_false S c.members u hSf hMem]
      exact h_chain_concave (countIn_mono hST c.members)

/-- Subset monotonicity of `F`: `S ⊆ T → F(S) ≤ F(T)`. -/
theorem F_mono_subset (inp : StageA3Input) {S T : FinSet inp.n} (hST : subsetSet S T) :
    F inp S ≤ F inp T := by
  unfold F μ₁ μ₂ μ₃ μ₄
  have h1 := relevanceTerm_mono inp hST
  have h2 := factsTerm_mono inp hST
  have h3 := diversityTerm_mono inp hST
  have h4 := chainsTerm_mono inp hST
  omega

/-- Goal 1a: Monotonicity of `F(S)` under single-element insertion for any `ValidInput`. -/
theorem F_monotone (inp : StageA3Input) (_hValid : ValidInput inp)
    (S : FinSet inp.n) (u : Fin inp.n) :
    F inp S ≤ F inp (insertSet u S) :=
  F_mono_subset inp (subset_insert S u)

/-- Goal 1b: Diminishing-returns submodularity of `F(S)` for any `ValidInput` and `S ⊆ T`. -/
theorem F_submodular (inp : StageA3Input) (_hValid : ValidInput inp)
    (S T : FinSet inp.n) (u : Fin inp.n) (hST : subsetSet S T) :
    F inp (insertSet u T) - F inp T ≤ F inp (insertSet u S) - F inp S := by
  unfold F μ₁ μ₂ μ₃ μ₄
  have m1T := relevanceTerm_mono inp (subset_insert T u)
  have m2T := factsTerm_mono inp (subset_insert T u)
  have m3T := diversityTerm_mono inp (subset_insert T u)
  have m4T := chainsTerm_mono inp (subset_insert T u)
  have m1S := relevanceTerm_mono inp (subset_insert S u)
  have m2S := factsTerm_mono inp (subset_insert S u)
  have m3S := diversityTerm_mono inp (subset_insert S u)
  have m4S := chainsTerm_mono inp (subset_insert S u)
  have s1 := relevanceTerm_submodular inp u hST
  have s2 := factsTerm_submodular inp u hST
  have s3 := diversityTerm_submodular inp u hST
  have s4 := chainsTerm_submodular inp u hST
  omega

/-! ## Section 4. Atomic Dependency Closure and Stage A3 Selector -/

/-- Atomic dependency closure with depth cap `D_MAX = 2` (maximum bundle size `3`). -/
def closure? (inp : StageA3Input) (i : Fin inp.n) : Option (List (Fin inp.n)) :=
  match inp.parent i with
  | none => some [i]
  | some k =>
    match inp.parent k with
    | none => some [k, i]
    | some m =>
      match inp.parent m with
      | none => some [m, k, i]
      | some _ => none

/-- Candidate sentence admissibility (`closure? i = some cl`). -/
def Admissible (inp : StageA3Input) (i : Fin inp.n) : Prop :=
  ∃ cl, closure? inp i = some cl

/-- Boolean admissibility test. -/
def isAdmissibleB (inp : StageA3Input) (i : Fin inp.n) : Bool :=
  (closure? inp i).isSome

/-- Closure-closedness invariant for a selected sentence subset `S`. -/
def IsClosed (inp : StageA3Input) (S : FinSet inp.n) : Prop :=
  ∀ j : Fin inp.n, S j = true →
    ∃ cl, closure? inp j = some cl ∧ ∀ x ∈ cl, S x = true

/-- Total token cost `∑_{j ∈ S} cost j` of subset `S`. -/
def totalCost (inp : StageA3Input) (S : FinSet inp.n) : Nat :=
  listSum (finRange inp.n) (fun j => if S j then inp.cost j else 0)

/-- Marginal bundle increment `Δ(i, S) := cl \ S` when `closure? i = some cl`. -/
def deltaSet (inp : StageA3Input) (S : FinSet inp.n) (i : Fin inp.n) : FinSet inp.n :=
  match closure? inp i with
  | some cl => diffSet (ofListSet cl) S
  | none => emptySet

/-- Marginal bundle cost `Δw(i, S) := ∑_{j ∈ Δ(i, S)} cost j`. -/
def deltaW (inp : StageA3Input) (S : FinSet inp.n) (i : Fin inp.n) : Nat :=
  totalCost inp (deltaSet inp S i)

/-- Marginal bundle objective gain `ΔF(i, S) := F(S ∪ Δ(i, S)) - F(S)`. -/
def deltaF (inp : StageA3Input) (S : FinSet inp.n) (i : Fin inp.n) : Nat :=
  F inp (unionSet S (deltaSet inp S i)) - F inp S

/-- Minimum sentence index in a subset `D` (returns `n` if `D` is empty). -/
def minIdx (n : Nat) (D : FinSet n) : Nat :=
  match (finRange n).filter D with
  | [] => n
  | j :: _ => j.val

theorem pairwise_filter {α : Type} (R : α → α → Prop) (p : α → Bool)
    {xs : List α} (h : List.Pairwise R xs) :
    List.Pairwise R (xs.filter p) := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    rw [List.pairwise_cons] at h
    rcases h with ⟨hRel, hRest⟩
    simp only [List.filter_cons]
    split
    · rw [List.pairwise_cons]
      refine ⟨?_, ih hRest⟩
      intro y hy
      rw [List.mem_filter] at hy
      exact hRel y hy.1
    · exact ih hRest

/-- `minIdx n D` attains the exact minimum index among all elements of a non-empty subset `D`. -/
theorem minIdx_spec {n : Nat} (D : FinSet n) {u : Fin n} (hu : D u = true) :
    ∃ j : Fin n, D j = true ∧ minIdx n D = j.val ∧
      ∀ x : Fin n, D x = true → j.val ≤ x.val := by
  unfold minIdx
  have huMem : u ∈ (finRange n).filter D :=
    List.mem_filter.mpr ⟨mem_finRange u, hu⟩
  have hPair : List.Pairwise (fun a b : Fin n => a.val < b.val) ((finRange n).filter D) :=
    pairwise_filter _ D (finRange_pairwise_lt n)
  cases hFilt : (finRange n).filter D with
  | nil =>
    rw [hFilt] at huMem
    cases huMem
  | cons j rest =>
    rw [hFilt, List.pairwise_cons] at hPair
    have hjMem : j ∈ (finRange n).filter D := by
      rw [hFilt]
      exact List.mem_cons_self ..
    have hjD : D j = true := (List.mem_filter.mp hjMem).2
    refine ⟨j, hjD, rfl, ?_⟩
    intro x hxD
    have hxMem : x ∈ j :: rest := by
      rw [← hFilt]
      exact List.mem_filter.mpr ⟨mem_finRange x, hxD⟩
    rcases List.mem_cons.mp hxMem with rfl | hxRest
    · exact Nat.le_refl _
    · exact Nat.le_of_lt (hPair.1 x hxRest)

/-- Decidable feasibility check for an unselected candidate `i ∉ S`. -/
def isFeasibleB (inp : StageA3Input) (S : FinSet inp.n) (i : Fin inp.n) : Bool :=
  !(S i) &&
  isAdmissibleB inp i &&
  decide (deltaW inp S i ≤ inp.budget - totalCost inp S) &&
  decide (0 < deltaF inp S i)

/-- Propositional feasibility predicate for candidate `i` at state `S`. -/
def Feasible (inp : StageA3Input) (S : FinSet inp.n) (i : Fin inp.n) : Prop :=
  isFeasibleB inp S i = true

/-- 4-tier division-free lexicographic strict preference `candBetter` (`a` beats `b`). -/
def candBetter (inp : StageA3Input) (S : FinSet inp.n) (a b : Fin inp.n) : Prop :=
  let dFa := deltaF inp S a
  let dFb := deltaF inp S b
  let dWa := deltaW inp S a
  let dWb := deltaW inp S b
  let mIa := minIdx inp.n (deltaSet inp S a)
  let mIb := minIdx inp.n (deltaSet inp S b)
  (dFa * dWb > dFb * dWa) ∨
  (dFa * dWb = dFb * dWa ∧
    ((dWa < dWb) ∨
     (dWa = dWb ∧
       ((mIa < mIb) ∨
        (mIa = mIb ∧ a.val < b.val)))))

instance instDecidableCandBetter (inp : StageA3Input) (S : FinSet inp.n)
    (a b : Fin inp.n) : Decidable (candBetter inp S a b) := by
  unfold candBetter
  infer_instance

/-- Boolean wrapper for `candBetter`. -/
def candBetterB (inp : StageA3Input) (S : FinSet inp.n) (a b : Fin inp.n) : Bool :=
  decide (candBetter inp S a b)

/-- Single admissible bundle `cl` as a `FinSet` (`emptySet` if inadmissible). -/
def singleSet (inp : StageA3Input) (i : Fin inp.n) : FinSet inp.n :=
  match closure? inp i with
  | some cl => ofListSet cl
  | none => emptySet

/-- Within-budget single admissible closure check. -/
def isSingleFeasibleB (inp : StageA3Input) (i : Fin inp.n) : Bool :=
  isAdmissibleB inp i &&
  decide (totalCost inp (singleSet inp i) ≤ inp.budget)

/-- 3-tier tie-breaking order for best single admissible bundle `S_single`. -/
def singleBetter (inp : StageA3Input) (a b : Fin inp.n) : Prop :=
  let Fa := F inp (singleSet inp a)
  let Fb := F inp (singleSet inp b)
  let mIa := minIdx inp.n (singleSet inp a)
  let mIb := minIdx inp.n (singleSet inp b)
  (Fa > Fb) ∨
  (Fa = Fb ∧
    ((mIa < mIb) ∨
     (mIa = mIb ∧ a.val < b.val)))

instance instDecidableSingleBetter (inp : StageA3Input) (a b : Fin inp.n) :
    Decidable (singleBetter inp a b) := by
  unfold singleBetter
  infer_instance

/-- Boolean wrapper for `singleBetter`. -/
def singleBetterB (inp : StageA3Input) (a b : Fin inp.n) : Bool :=
  decide (singleBetter inp a b)

/-- Left-to-right maximum selector under a strict comparator `better`. -/
def pickBestAux {α : Type} (better : α → α → Bool) (best : α) : List α → α
  | [] => best
  | x :: xs =>
    if better x best then
      pickBestAux better x xs
    else
      pickBestAux better best xs

theorem pickBestAux_mem {α : Type} (better : α → α → Bool) (best : α) (xs : List α) :
    pickBestAux better best xs = best ∨ pickBestAux better best xs ∈ xs := by
  induction xs generalizing best with
  | nil =>
    left
    rfl
  | cons x rest ih =>
    simp only [pickBestAux]
    split
    · rcases ih x with hEq | hIn
      · right
        rw [hEq]
        exact List.mem_cons_self ..
      · right
        exact List.mem_cons_of_mem x hIn
    · rcases ih best with hEq | hIn
      · left
        exact hEq
      · right
        exact List.mem_cons_of_mem x hIn

/-- Pick the `candBetter`-maximal feasible candidate at state `S`, if any exists. -/
def pickBestFeasible (inp : StageA3Input) (S : FinSet inp.n) : Option (Fin inp.n) :=
  match (finRange inp.n).filter (isFeasibleB inp S) with
  | [] => none
  | c :: cs => some (pickBestAux (candBetterB inp S) c cs)

theorem pickBestFeasible_feasible (inp : StageA3Input) (S : FinSet inp.n) (i : Fin inp.n)
    (hPick : pickBestFeasible inp S = some i) : Feasible inp S i := by
  unfold pickBestFeasible at hPick
  cases hFilt : (finRange inp.n).filter (isFeasibleB inp S) with
  | nil =>
    rw [hFilt] at hPick
    cases hPick
  | cons c cs =>
    rw [hFilt] at hPick
    injection hPick with hEq
    have hMem : i ∈ c :: cs := by
      rcases pickBestAux_mem (candBetterB inp S) c cs with h1 | h2
      · rw [← hEq, h1]
        exact List.mem_cons_self ..
      · rw [← hEq]
        exact List.mem_cons_of_mem c h2
    rw [← hFilt, List.mem_filter] at hMem
    exact hMem.2

theorem closure_mem_self (inp : StageA3Input) (i : Fin inp.n) (cl : List (Fin inp.n))
    (hcl : closure? inp i = some cl) : i ∈ cl := by
  unfold closure? at hcl
  cases h1 : inp.parent i with
  | none =>
    simp only [h1] at hcl
    injection hcl with hEq
    subst hEq
    simp
  | some k =>
    simp only [h1] at hcl
    cases h2 : inp.parent k with
    | none =>
      simp only [h2] at hcl
      injection hcl with hEq
      subst hEq
      simp
    | some m =>
      simp only [h2] at hcl
      cases h3 : inp.parent m with
      | none =>
        simp only [h3] at hcl
        injection hcl with hEq
        subst hEq
        simp
      | some _ =>
        simp only [h3] at hcl
        cases hcl

theorem feasible_unpack (inp : StageA3Input) (S : FinSet inp.n) (i : Fin inp.n)
    (hFeas : Feasible inp S i) :
    S i = false ∧
    (∃ cl, closure? inp i = some cl) ∧
    deltaW inp S i ≤ inp.budget - totalCost inp S ∧
    0 < deltaF inp S i := by
  unfold Feasible isFeasibleB isAdmissibleB at hFeas
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, Option.isSome_iff_exists] at hFeas
  rcases hFeas with ⟨⟨⟨hS, hCl⟩, hW⟩, hF⟩
  exact ⟨hS, hCl, hW, hF⟩

/-- Count of unselected sentences `|{j ∈ Fin n | j ∉ S}|`, used as well-founded measure. -/
def unselectedCount {n : Nat} (S : FinSet n) : Nat :=
  listSum (finRange n) (fun j => if S j then 0 else 1)

theorem unselectedCount_empty (n : Nat) :
    unselectedCount (emptySet : FinSet n) = n := by
  unfold unselectedCount emptySet
  have hOnes : ∀ xs : List (Fin n), listSum xs (fun _ => 1) = xs.length := by
    intro xs
    induction xs with
    | nil => rfl
    | cons _ rest ih =>
      simp only [listSum, List.length_cons, ih]
      omega
  simp [hOnes, finRange_length]

theorem unselectedCount_anti {n : Nat} {S T : FinSet n} (hST : subsetSet S T) :
    unselectedCount T ≤ unselectedCount S := by
  apply listSum_le
  intro j _
  by_cases hSj : S j = true
  · have hTj : T j = true := hST j hSj
    simp [hSj, hTj]
  · have hSf : S j = false := Bool.eq_false_iff.mpr hSj
    cases T j <;> simp [hSf]

theorem unselectedCount_insert_false {n : Nat} (S : FinSet n) (u : Fin n)
    (hSu : S u = false) :
    unselectedCount S = unselectedCount (insertSet u S) + 1 := by
  unfold unselectedCount
  apply listSum_point_add (finRange_pairwise_ne n) (mem_finRange u)
  · simp [insertSet, hSu]
  · intro j _ hju
    simp [insertSet, hju]

theorem unselectedCount_step_lt (inp : StageA3Input) (S : FinSet inp.n) (i : Fin inp.n)
    (hFeas : Feasible inp S i) :
    unselectedCount (unionSet S (deltaSet inp S i)) < unselectedCount S := by
  rcases feasible_unpack inp S i hFeas with ⟨hSi, ⟨cl, hcl⟩, _, _⟩
  have hiMem : i ∈ cl := closure_mem_self inp i cl hcl
  have hiOfList : ofListSet cl i = true := (ofListSet_eq_true_iff cl i).mpr hiMem
  have hiDelta : deltaSet inp S i i = true := by
    simp [deltaSet, hcl, diffSet, hiOfList, hSi]
  have hSubInsert : subsetSet (insertSet i S) (unionSet S (deltaSet inp S i)) := by
    intro j hj
    unfold insertSet at hj
    simp only [Bool.or_eq_true, decide_eq_true_eq] at hj
    rcases hj with hSj | rfl
    · simp [unionSet, hSj]
    · simp [unionSet, hiDelta]
  have hLe := unselectedCount_anti hSubInsert
  have hEq := unselectedCount_insert_false S i hSi
  omega

/-- Well-founded greedy loop from step `t ≥ 2` with early-stopping threshold `15 / 100`. -/
def greedyLoopFrom2 (inp : StageA3Input) (dF1 dW1 : Nat)
    (S : FinSet inp.n) (steps : Nat) : FinSet inp.n × Nat :=
  match hPick : pickBestFeasible inp S with
  | none => (S, steps)
  | some iStar =>
    let dFi := deltaF inp S iStar
    let dWi := deltaW inp S iStar
    if dFi * dW1 * θ_q < dF1 * dWi * θ_p then
      (S, steps)
    else
      let S' := unionSet S (deltaSet inp S iStar)
      greedyLoopFrom2 inp dF1 dW1 S' (steps + 1)
termination_by unselectedCount S
decreasing_by
  exact unselectedCount_step_lt inp S iStar (pickBestFeasible_feasible inp S iStar hPick)

/-- Execute the closure-aware cost-weighted greedy loop with early stopping, returning `(S_greedy, steps)`. -/
def greedyRun (inp : StageA3Input) : FinSet inp.n × Nat :=
  match pickBestFeasible inp emptySet with
  | none => (emptySet, 0)
  | some i1 =>
    let dF1 := deltaF inp emptySet i1
    let dW1 := deltaW inp emptySet i1
    let s1 := unionSet emptySet (deltaSet inp emptySet i1)
    greedyLoopFrom2 inp dF1 dW1 s1 1

/-- Greedy loop output subset `S_greedy`. -/
def greedySelect (inp : StageA3Input) : FinSet inp.n :=
  (greedyRun inp).1

/-- Number of greedy bundle selections executed before termination. -/
def greedySteps (inp : StageA3Input) : Nat :=
  (greedyRun inp).2

/-- Best within-budget single admissible closure `S_single` (`emptySet` if none fits). -/
def bestSingleSet (inp : StageA3Input) : FinSet inp.n :=
  match (finRange inp.n).filter (isSingleFeasibleB inp) with
  | [] => emptySet
  | c :: cs => singleSet inp (pickBestAux (singleBetterB inp) c cs)

/-- Stage A3 final selector: compare `S_single` against `S_greedy` and return the higher-objective set. -/
def stageA3Select (inp : StageA3Input) : FinSet inp.n :=
  let sGreedy := greedySelect inp
  let sSingle := bestSingleSet inp
  if F inp sSingle > F inp sGreedy then sSingle else sGreedy

/-! ## Section 5. Formal Proofs of Required Theorems -/

/-! ### Goal 2: `closure_properties` and `select_closed` -/

/-- Goal 2a: Admissible closures have size in `1..3` and are transitively downward-closed. -/
theorem closure_properties (inp : StageA3Input) (i : Fin inp.n) (cl : List (Fin inp.n))
    (hcl : closure? inp i = some cl) :
    (1 ≤ cl.length ∧ cl.length ≤ 3) ∧
    (∀ j ∈ cl, ∃ cl_j, closure? inp j = some cl_j ∧ ∀ x ∈ cl_j, x ∈ cl) := by
  have hOrig : closure? inp i = some cl := hcl
  unfold closure? at hcl
  cases h1 : inp.parent i with
  | none =>
    simp only [h1] at hcl
    injection hcl with hEq
    subst hEq
    constructor
    · simp
    · intro j hj
      simp only [List.mem_singleton] at hj
      subst hj
      exact ⟨[j], hOrig, fun x hx => hx⟩
  | some k =>
    simp only [h1] at hcl
    cases h2 : inp.parent k with
    | none =>
      simp only [h2] at hcl
      injection hcl with hEq
      subst hEq
      constructor
      · simp
      · intro j hj
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hj
        rcases hj with rfl | rfl
        · refine ⟨[j], ?_, ?_⟩
          · simp [closure?, h2]
          · intro x hx
            simp only [List.mem_singleton] at hx
            subst hx
            simp
        · exact ⟨[k, j], hOrig, fun x hx => hx⟩
    | some m =>
      simp only [h2] at hcl
      cases h3 : inp.parent m with
      | none =>
        simp only [h3] at hcl
        injection hcl with hEq
        subst hEq
        constructor
        · simp
        · intro j hj
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hj
          rcases hj with rfl | rfl | rfl
          · refine ⟨[j], ?_, ?_⟩
            · simp [closure?, h3]
            · intro x hx
              simp only [List.mem_singleton] at hx
              subst hx
              simp
          · refine ⟨[m, j], ?_, ?_⟩
            · simp [closure?, h2, h3]
            · intro x hx
              simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
              rcases hx with rfl | rfl <;> simp
          · exact ⟨[m, k, j], hOrig, fun x hx => hx⟩
      | some _ =>
        simp only [h3] at hcl
        cases hcl

theorem isClosed_empty (inp : StageA3Input) : IsClosed inp emptySet := by
  intro j hj
  cases hj

theorem isClosed_of_closure (inp : StageA3Input) (i : Fin inp.n) (cl : List (Fin inp.n))
    (hcl : closure? inp i = some cl) : IsClosed inp (ofListSet cl) := by
  intro j hj
  have hjMem : j ∈ cl := (ofListSet_eq_true_iff cl j).mp hj
  rcases (closure_properties inp i cl hcl).2 j hjMem with ⟨cl_j, hclj, hSub⟩
  exact ⟨cl_j, hclj, fun x hx => (ofListSet_eq_true_iff cl x).mpr (hSub x hx)⟩

theorem isClosed_union (inp : StageA3Input) {S T : FinSet inp.n}
    (hS : IsClosed inp S) (hT : IsClosed inp T) : IsClosed inp (unionSet S T) := by
  intro j hj
  unfold unionSet at hj
  simp only [Bool.or_eq_true] at hj
  rcases hj with hSj | hTj
  · rcases hS j hSj with ⟨cl, hcl, hSub⟩
    exact ⟨cl, hcl, fun x hx => by simp [unionSet, hSub x hx]⟩
  · rcases hT j hTj with ⟨cl, hcl, hSub⟩
    exact ⟨cl, hcl, fun x hx => by simp [unionSet, hSub x hx]⟩

theorem union_diff_eq_union {n : Nat} (S T : FinSet n) :
    unionSet S (diffSet T S) = unionSet S T := by
  funext j
  unfold unionSet diffSet
  cases S j <;> cases T j <;> rfl

theorem isClosed_step (inp : StageA3Input) {S : FinSet inp.n} {i : Fin inp.n}
    (hS : IsClosed inp S) (hFeas : Feasible inp S i) :
    IsClosed inp (unionSet S (deltaSet inp S i)) := by
  rcases feasible_unpack inp S i hFeas with ⟨_, ⟨cl, hcl⟩, _, _⟩
  simp only [deltaSet, hcl, union_diff_eq_union]
  exact isClosed_union inp hS (isClosed_of_closure inp i cl hcl)

theorem greedyLoopFrom2_closed_aux (inp : StageA3Input) (dF1 dW1 : Nat) :
    ∀ (fuel : Nat) (S : FinSet inp.n) (steps : Nat),
      unselectedCount S ≤ fuel →
      IsClosed inp S →
      IsClosed inp (greedyLoopFrom2 inp dF1 dW1 S steps).1 := by
  intro fuel
  induction fuel with
  | zero =>
    intro S steps hBound hClosed
    rw [greedyLoopFrom2]
    split
    · exact hClosed
    · rename_i iStar hPick
      have hLt := unselectedCount_step_lt inp S iStar (pickBestFeasible_feasible inp S iStar hPick)
      omega
  | succ fuel ih =>
    intro S steps hBound hClosed
    rw [greedyLoopFrom2]
    split
    · exact hClosed
    · rename_i iStar hPick
      have hFeas := pickBestFeasible_feasible inp S iStar hPick
      dsimp only
      split
      · exact hClosed
      · have hLt := unselectedCount_step_lt inp S iStar hFeas
        exact ih (unionSet S (deltaSet inp S iStar)) (steps + 1) (by omega)
          (isClosed_step inp hClosed hFeas)

theorem greedySelect_closed (inp : StageA3Input) : IsClosed inp (greedySelect inp) := by
  unfold greedySelect greedyRun
  cases hPick : pickBestFeasible inp emptySet with
  | none =>
    exact isClosed_empty inp
  | some i1 =>
    dsimp only
    have hFeas := pickBestFeasible_feasible inp emptySet i1 hPick
    have hClosed1 := isClosed_step inp (isClosed_empty inp) hFeas
    exact greedyLoopFrom2_closed_aux inp
      (deltaF inp emptySet i1) (deltaW inp emptySet i1)
      (unselectedCount (unionSet emptySet (deltaSet inp emptySet i1)))
      (unionSet emptySet (deltaSet inp emptySet i1)) 1
      (Nat.le_refl _) hClosed1

theorem bestSingleSet_closed (inp : StageA3Input) : IsClosed inp (bestSingleSet inp) := by
  unfold bestSingleSet
  cases hFilt : (finRange inp.n).filter (isSingleFeasibleB inp) with
  | nil =>
    exact isClosed_empty inp
  | cons c cs =>
    let chosen := pickBestAux (singleBetterB inp) c cs
    have hMem : chosen ∈ c :: cs := by
      dsimp only [chosen]
      rcases pickBestAux_mem (singleBetterB inp) c cs with hEq | hIn
      · rw [hEq]
        exact List.mem_cons_self ..
      · exact List.mem_cons_of_mem c hIn
    rw [← hFilt, List.mem_filter] at hMem
    have hSingleFeas : isSingleFeasibleB inp chosen = true := hMem.2
    unfold isSingleFeasibleB isAdmissibleB at hSingleFeas
    simp only [Bool.and_eq_true, Option.isSome_iff_exists] at hSingleFeas
    rcases hSingleFeas.1 with ⟨cl, hcl⟩
    change IsClosed inp (singleSet inp chosen)
    simp only [singleSet, hcl]
    exact isClosed_of_closure inp chosen cl hcl

/-- Goal 2b: The final output `S* = stageA3Select inp` satisfies the closure-closedness invariant. -/
theorem select_closed (inp : StageA3Input) :
    ∀ j : Fin inp.n, stageA3Select inp j = true →
      ∃ cl, closure? inp j = some cl ∧ ∀ x ∈ cl, stageA3Select inp x = true := by
  have hClosed : IsClosed inp (stageA3Select inp) := by
    unfold stageA3Select
    dsimp only
    split
    · exact bestSingleSet_closed inp
    · exact greedySelect_closed inp
  exact hClosed

/-! ### Goal 3: `candBetter_strict_total_order` -/

theorem deltaW_pos_of_feasible (inp : StageA3Input) (hValid : ValidInput inp)
    (S : FinSet inp.n) (i : Fin inp.n) (hFeas : Feasible inp S i) :
    0 < deltaW inp S i := by
  rcases feasible_unpack inp S i hFeas with ⟨hSi, ⟨cl, hcl⟩, _, _⟩
  have hiMem : i ∈ cl := closure_mem_self inp i cl hcl
  have hiOfList : ofListSet cl i = true := (ofListSet_eq_true_iff cl i).mpr hiMem
  have hiDelta : deltaSet inp S i i = true := by
    simp [deltaSet, hcl, diffSet, hiOfList, hSi]
  have hLe : inp.cost i ≤ deltaW inp S i := by
    unfold deltaW totalCost
    have hTerm := listSum_mem_le (f := fun j => if deltaSet inp S i j then inp.cost j else 0)
      (mem_finRange i)
    simpa [hiDelta] using hTerm
  have hPos : 1 ≤ inp.cost i := hValid.h_cost_pos i
  omega

theorem lt_of_mul_lt_mul_right_nat {a b k : Nat} (h : a * k < b * k) : a < b := by
  by_cases hab : a < b
  · exact hab
  · have hba : b ≤ a := by omega
    have hmul : b * k ≤ a * k := Nat.mul_le_mul_right k hba
    omega

theorem eq_of_mul_eq_mul_right_pos {a b k : Nat} (hk : 0 < k) (h : a * k = b * k) : a = b := by
  by_cases hlt : a < b
  · have hmul : a * k < b * k := Nat.mul_lt_mul_of_pos_right hlt hk
    omega
  · by_cases hgt : b < a
    · have hmul : b * k < a * k := Nat.mul_lt_mul_of_pos_right hgt hk
      omega
    · omega

theorem mul_right_reassoc (x y z : Nat) : (x * y) * z = (x * z) * y := by
  rw [Nat.mul_assoc, Nat.mul_comm y z, ← Nat.mul_assoc]

theorem cross_lt_trans {fa wa fb wb fc wc : Nat}
    (hwa : 0 < wa) (hwc : 0 < wc)
    (hab : fb * wa < fa * wb) (hbc : fc * wb < fb * wc) :
    fc * wa < fa * wc := by
  have h1 : (fb * wa) * wc < (fa * wb) * wc := Nat.mul_lt_mul_of_pos_right hab hwc
  have h2 : (fc * wb) * wa < (fb * wc) * wa := Nat.mul_lt_mul_of_pos_right hbc hwa
  rw [mul_right_reassoc fb wc wa] at h2
  have h3 : (fc * wb) * wa < (fa * wb) * wc := Nat.lt_trans h2 h1
  rw [mul_right_reassoc fc wb wa, mul_right_reassoc fa wb wc] at h3
  exact lt_of_mul_lt_mul_right_nat h3

theorem cross_eq_lt_trans {fa wa fb wb fc wc : Nat}
    (hwa : 0 < wa)
    (hab : fa * wb = fb * wa) (hbc : fc * wb < fb * wc) :
    fc * wa < fa * wc := by
  have h2 : (fc * wb) * wa < (fb * wc) * wa := Nat.mul_lt_mul_of_pos_right hbc hwa
  have hEq : (fb * wc) * wa = (fa * wc) * wb := by
    rw [mul_right_reassoc fb wc wa, ← hab, mul_right_reassoc fa wb wc]
  rw [mul_right_reassoc fc wb wa, hEq] at h2
  exact lt_of_mul_lt_mul_right_nat h2

theorem cross_lt_eq_trans {fa wa fb wb fc wc : Nat}
    (hwc : 0 < wc)
    (hab : fb * wa < fa * wb) (hbc : fb * wc = fc * wb) :
    fc * wa < fa * wc := by
  have h1 : (fb * wa) * wc < (fa * wb) * wc := Nat.mul_lt_mul_of_pos_right hab hwc
  have hEq : (fb * wa) * wc = (fc * wa) * wb := by
    rw [mul_right_reassoc fb wa wc, hbc, mul_right_reassoc fc wb wa]
  rw [hEq, mul_right_reassoc fa wb wc] at h1
  exact lt_of_mul_lt_mul_right_nat h1

theorem cross_eq_trans {fa wa fb wb fc wc : Nat}
    (hwb : 0 < wb)
    (hab : fa * wb = fb * wa) (hbc : fb * wc = fc * wb) :
    fa * wc = fc * wa := by
  apply eq_of_mul_eq_mul_right_pos hwb
  calc
    (fa * wc) * wb = (fa * wb) * wc := mul_right_reassoc fa wc wb
    _ = (fb * wa) * wc := by rw [hab]
    _ = (fb * wc) * wa := mul_right_reassoc fb wa wc
    _ = (fc * wb) * wa := by rw [hbc]
    _ = (fc * wa) * wb := mul_right_reassoc fc wb wa

theorem candBetter_irrefl (inp : StageA3Input) (S : FinSet inp.n) (a : Fin inp.n) :
    ¬ candBetter inp S a a := by
  unfold candBetter
  dsimp only
  omega

theorem candBetter_asymm (inp : StageA3Input) (S : FinSet inp.n) (a b : Fin inp.n) :
    candBetter inp S a b → ¬ candBetter inp S b a := by
  unfold candBetter
  dsimp only
  omega

theorem candBetter_trichotomous (inp : StageA3Input) (S : FinSet inp.n) (a b : Fin inp.n)
    (hab : a ≠ b) :
    candBetter inp S a b ∨ candBetter inp S b a := by
  have hValNe : a.val ≠ b.val := fun hEq => hab (Fin.eq_of_val_eq hEq)
  unfold candBetter
  dsimp only
  omega

theorem candBetter_trans (inp : StageA3Input) (hValid : ValidInput inp) (S : FinSet inp.n)
    (a b c : Fin inp.n)
    (ha : Feasible inp S a) (hb : Feasible inp S b) (hc : Feasible inp S c)
    (hab : candBetter inp S a b) (hbc : candBetter inp S b c) :
    candBetter inp S a c := by
  have hwa : 0 < deltaW inp S a := deltaW_pos_of_feasible inp hValid S a ha
  have hwb : 0 < deltaW inp S b := deltaW_pos_of_feasible inp hValid S b hb
  have hwc : 0 < deltaW inp S c := deltaW_pos_of_feasible inp hValid S c hc
  unfold candBetter at hab hbc ⊢
  dsimp only at hab hbc ⊢
  have h1 : deltaF inp S b * deltaW inp S a < deltaF inp S a * deltaW inp S b →
            deltaF inp S c * deltaW inp S b < deltaF inp S b * deltaW inp S c →
            deltaF inp S c * deltaW inp S a < deltaF inp S a * deltaW inp S c :=
    cross_lt_trans hwa hwc
  have h2 : deltaF inp S a * deltaW inp S b = deltaF inp S b * deltaW inp S a →
            deltaF inp S c * deltaW inp S b < deltaF inp S b * deltaW inp S c →
            deltaF inp S c * deltaW inp S a < deltaF inp S a * deltaW inp S c :=
    cross_eq_lt_trans hwa
  have h3 : deltaF inp S b * deltaW inp S a < deltaF inp S a * deltaW inp S b →
            deltaF inp S b * deltaW inp S c = deltaF inp S c * deltaW inp S b →
            deltaF inp S c * deltaW inp S a < deltaF inp S a * deltaW inp S c :=
    cross_lt_eq_trans hwc
  have h4 : deltaF inp S a * deltaW inp S b = deltaF inp S b * deltaW inp S a →
            deltaF inp S b * deltaW inp S c = deltaF inp S c * deltaW inp S b →
            deltaF inp S a * deltaW inp S c = deltaF inp S c * deltaW inp S a :=
    cross_eq_trans hwb
  omega

/-- Goal 3: `candBetter` forms a strict total order (irreflexive, asymmetric, transitive, trichotomous) on feasible candidates. -/
theorem candBetter_strict_total_order
    (inp : StageA3Input) (hValid : ValidInput inp) (S : FinSet inp.n) :
    (∀ a : Fin inp.n, ¬ candBetter inp S a a) ∧
    (∀ a b : Fin inp.n, candBetter inp S a b → ¬ candBetter inp S b a) ∧
    (∀ a b c : Fin inp.n,
      Feasible inp S a → Feasible inp S b → Feasible inp S c →
      candBetter inp S a b → candBetter inp S b c → candBetter inp S a c) ∧
    (∀ a b : Fin inp.n, a ≠ b → candBetter inp S a b ∨ candBetter inp S b a) :=
  ⟨candBetter_irrefl inp S,
   candBetter_asymm inp S,
   candBetter_trans inp hValid S,
   candBetter_trichotomous inp S⟩

theorem pickBestAux_greatest {α : Type} (P : α → Prop) (better : α → α → Bool)
    (hTrans : ∀ a b c, P a → P b → P c → better a b = true → better b c = true → better a c = true)
    (hTrich : ∀ a b, P a → P b → a ≠ b → better a b = true ∨ better b a = true)
    (best : α) (xs : List α)
    (hBest : P best) (hXs : ∀ x ∈ xs, P x) :
    let res := pickBestAux better best xs
    P res ∧ ∀ y ∈ best :: xs, y ≠ res → better res y = true := by
  induction xs generalizing best with
  | nil =>
    refine ⟨hBest, ?_⟩
    intro y hy hne
    simp only [List.mem_singleton] at hy
    exact False.elim (hne hy)
  | cons x rest ih =>
    have hx : P x := hXs x (List.mem_cons_self ..)
    have hRest : ∀ z ∈ rest, P z := fun z hz => hXs z (List.mem_cons_of_mem x hz)
    simp only [pickBestAux]
    cases hxb : better x best with
    | true =>
      rcases ih x hx hRest with ⟨hPRes, hMaxRest⟩
      refine ⟨hPRes, ?_⟩
      intro y hy hne
      rcases List.mem_cons.mp hy with rfl | hyTail
      · by_cases hrx : pickBestAux better x rest = x
        · rw [hrx]
          exact hxb
        · have hBetterX : better (pickBestAux better x rest) x = true :=
            hMaxRest x (List.mem_cons_self ..) (Ne.symm hrx)
          exact hTrans _ x y hPRes hx hBest hBetterX hxb
      · exact hMaxRest y hyTail hne
    | false =>
      rcases ih best hBest hRest with ⟨hPRes, hMaxRest⟩
      refine ⟨hPRes, ?_⟩
      intro y hy hne
      rcases List.mem_cons.mp hy with rfl | hyTail
      · exact hMaxRest y (List.mem_cons_self ..) hne
      · rcases List.mem_cons.mp hyTail with rfl | hyRest
        · by_cases hxbEq : y = best
          · subst hxbEq
            exact hMaxRest y (List.mem_cons_self ..) hne
          · have hbx : better best y = true := by
              rcases hTrich y best hx hBest hxbEq with h1 | h2
              · rw [h1] at hxb
                cases hxb
              · exact h2
            by_cases hrb : pickBestAux better best rest = best
            · rw [hrb]
              exact hbx
            · have hBetterB : better (pickBestAux better best rest) best = true :=
                hMaxRest best (List.mem_cons_self ..) (Ne.symm hrb)
              exact hTrans _ best y hPRes hBest hx hBetterB hbx
        · exact hMaxRest y (List.mem_cons_of_mem best hyRest) hne

/-- `pickBestFeasible` returns the unique `candBetter`-maximum among all feasible candidates. -/
theorem pickBestFeasible_maximal (inp : StageA3Input) (hValid : ValidInput inp)
    (S : FinSet inp.n) (iStar : Fin inp.n)
    (hPick : pickBestFeasible inp S = some iStar) :
    Feasible inp S iStar ∧
    ∀ j : Fin inp.n, Feasible inp S j → j ≠ iStar → candBetter inp S iStar j := by
  have hFeasStar := pickBestFeasible_feasible inp S iStar hPick
  refine ⟨hFeasStar, ?_⟩
  unfold pickBestFeasible at hPick
  cases hFilt : (finRange inp.n).filter (isFeasibleB inp S) with
  | nil =>
    rw [hFilt] at hPick
    cases hPick
  | cons c cs =>
    rw [hFilt] at hPick
    injection hPick with hEq
    have hMemAll : ∀ z ∈ c :: cs, Feasible inp S z := by
      intro z hz
      rw [← hFilt, List.mem_filter] at hz
      exact hz.2
    have hGreat := pickBestAux_greatest
      (P := Feasible inp S)
      (better := candBetterB inp S)
      (fun a b d ha hb hd hab hbd => by
        unfold candBetterB at hab hbd ⊢
        rw [decide_eq_true_eq] at hab hbd ⊢
        exact candBetter_trans inp hValid S a b d ha hb hd hab hbd)
      (fun a b _ _ hab => by
        unfold candBetterB
        simp only [decide_eq_true_eq]
        exact candBetter_trichotomous inp S a b hab)
      c cs (hMemAll c (List.mem_cons_self ..))
      (fun z hz => hMemAll z (List.mem_cons_of_mem c hz))
    intro j hjFeas hjNe
    have hjIn : j ∈ c :: cs := by
      rw [← hFilt, List.mem_filter]
      exact ⟨mem_finRange j, hjFeas⟩
    have hRes := hGreat.2 j hjIn (by rw [hEq]; exact hjNe)
    rw [hEq] at hRes
    unfold candBetterB at hRes
    exact of_decide_eq_true hRes

/-! ### Goal 4: `no_overflow_i64_i128` -/

theorem F_upper_bound (inp : StageA3Input) (hValid : ValidInput inp) (S : FinSet inp.n) :
    F inp S ≤ 52_495_424_000_000 := by
  have hRel : relevanceTerm inp S ≤ N_MAX * (100 * S_SCALE) := by
    unfold relevanceTerm
    have hStep : relevanceTerm inp S ≤ (finRange inp.n).length * (100 * S_SCALE) := by
      apply listSum_const_bound
      intro i _
      have hsc := hValid.h_score i
      split <;> omega
    rw [finRange_length] at hStep
    exact Nat.le_trans hStep (Nat.mul_le_mul_right (100 * S_SCALE) hValid.h_n)
  have hFacts : factsTerm inp S ≤ F_FACT_MAX * (S_SCALE * 155) := by
    unfold factsTerm
    have hStep : factsTerm inp S ≤ inp.facts.length * (S_SCALE * 155) := by
      apply listSum_const_bound
      intro f hf
      have hphi : f.phi ≤ S_SCALE := (hValid.h_facts_valid f hf).1
      have hgs : g_sat (f.c0 + countIn S f.members) - g_sat f.c0 ≤ 155 := by
        have h1 := g_sat_le_155 (f.c0 + countIn S f.members)
        omega
      exact Nat.mul_le_mul hphi hgs
    exact Nat.le_trans hStep (Nat.mul_le_mul_right (S_SCALE * 155) hValid.h_facts_len)
  have hDiv : diversityTerm inp S ≤ BLOCKS_MAX * 5_657_350_000 := by
    unfold diversityTerm
    have hPlMax : pl_sqrt (N_MAX * S_SCALE) = 5_657_350_000 := by decide
    have hStep : diversityTerm inp S ≤ (finRange inp.numBlocks).length * 5_657_350_000 := by
      apply listSum_const_bound
      intro b _
      have hBS : blockScoreSum inp S b ≤ N_MAX * S_SCALE := by
        unfold blockScoreSum
        have hB1 : blockScoreSum inp S b ≤ (finRange inp.n).length * S_SCALE := by
          apply listSum_const_bound
          intro i _
          have hsc := hValid.h_score i
          split <;> omega
        rw [finRange_length] at hB1
        exact Nat.le_trans hB1 (Nat.mul_le_mul_right S_SCALE hValid.h_n)
      rw [← hPlMax]
      exact pl_sqrt_mono hBS
    rw [finRange_length] at hStep
    exact Nat.le_trans hStep (Nat.mul_le_mul_right 5_657_350_000 hValid.h_blocks)
  have hChains : chainsTerm inp S ≤ CHAINS_MAX * (S_SCALE * 160) := by
    unfold chainsTerm
    have hStep : chainsTerm inp S ≤ inp.chains.length * (S_SCALE * 160) := by
      apply listSum_const_bound
      intro c hc
      have hpsi : c.psi ≤ S_SCALE := hValid.h_chains_valid c hc
      have hhc : h_chain (countIn S c.members) ≤ 160 := h_chain_le_160 _
      exact Nat.mul_le_mul hpsi hhc
    exact Nat.le_trans hStep (Nat.mul_le_mul_right (S_SCALE * 160) hValid.h_chains_len)
  unfold F μ₁ μ₂ μ₃ μ₄
  simp only [N_MAX, S_SCALE, F_FACT_MAX, BLOCKS_MAX, CHAINS_MAX] at hRel hFacts hDiv hChains
  omega

theorem totalCost_mono (inp : StageA3Input) {S T : FinSet inp.n} (hST : subsetSet S T) :
    totalCost inp S ≤ totalCost inp T := by
  apply listSum_le
  intro j _
  by_cases hSj : S j = true
  · have hTj : T j = true := hST j hSj
    simp [hSj, hTj]
  · have hSf : S j = false := Bool.eq_false_iff.mpr hSj
    simp [hSf]

theorem totalCost_empty (inp : StageA3Input) : totalCost inp emptySet = 0 := by
  unfold totalCost emptySet
  apply listSum_zero
  intro _ _
  rfl

theorem totalCost_singleton_le (inp : StageA3Input) (u : Fin inp.n) :
    listSum (finRange inp.n) (fun j => if decide (j = u) then inp.cost j else 0) = inp.cost u := by
  have hZero : listSum (finRange inp.n) (fun _ : Fin inp.n => 0) = 0 :=
    listSum_zero (fun _ _ => rfl)
  have hAdd := listSum_point_add
    (f := fun _ : Fin inp.n => 0)
    (g := fun j : Fin inp.n => if decide (j = u) then inp.cost j else 0)
    (u := u) (d := inp.cost u)
    (finRange_pairwise_ne inp.n) (mem_finRange u)
    (by simp)
    (fun j _ hju => by simp [hju])
  omega

theorem totalCost_ofList_le (inp : StageA3Input) (hValid : ValidInput inp)
    (xs : List (Fin inp.n)) :
    totalCost inp (ofListSet xs) ≤ xs.length * B_MAX := by
  induction xs with
  | nil =>
    have hEmpty : ofListSet ([] : List (Fin inp.n)) = emptySet := by
      funext _
      rfl
    rw [hEmpty, totalCost_empty]
    simp
  | cons x rest ih =>
    have hSplit : totalCost inp (ofListSet (x :: rest)) ≤
        inp.cost x + totalCost inp (ofListSet rest) := by
      rw [← totalCost_singleton_le inp x]
      unfold totalCost
      rw [← listSum_add]
      apply listSum_le
      intro j _
      by_cases hjx : j = x
      · subst hjx
        simp [ofListSet]
      · simp [ofListSet, hjx]
    have hxLe : inp.cost x ≤ B_MAX := hValid.h_cost_le x
    simp only [List.length_cons]
    calc
      totalCost inp (ofListSet (x :: rest)) ≤ B_MAX + rest.length * B_MAX := by omega
      _ = (rest.length + 1) * B_MAX := by rw [Nat.succ_mul, Nat.add_comm]

theorem deltaW_upper_bound (inp : StageA3Input) (hValid : ValidInput inp)
    (S : FinSet inp.n) (i : Fin inp.n) :
    deltaW inp S i ≤ 3 * B_MAX := by
  unfold deltaW deltaSet
  cases hcl : closure? inp i with
  | none =>
    dsimp only
    rw [totalCost_empty]
    exact Nat.zero_le _
  | some cl =>
    dsimp only
    have hSub : subsetSet (diffSet (ofListSet cl) S) (ofListSet cl) := by
      intro j hj
      unfold diffSet at hj
      simp only [Bool.and_eq_true] at hj
      exact hj.1
    have hLe1 := totalCost_mono inp hSub
    have hLe2 := totalCost_ofList_le inp hValid cl
    have hLen : cl.length ≤ 3 := (closure_properties inp i cl hcl).1.2
    have hLe3 : cl.length * B_MAX ≤ 3 * B_MAX := Nat.mul_le_mul_right B_MAX hLen
    omega

/-- Goal 4: Strict `i64` (`< 2^63 - 1`) and `i128` (`< 2^127 - 1`) overflow absence for `F(S)`, cross-products, and early-stopping products. -/
theorem no_overflow_i64_i128
    (inp : StageA3Input) (hValid : ValidInput inp) (S : FinSet inp.n) :
    (F inp S < 10 ^ 14 ∧ 10 ^ 14 < 2 ^ 63 - 1) ∧
    (∀ i : Fin inp.n,
      deltaF inp S i * deltaW inp S i * 100 < 2 ^ 63 - 1 ∧
      2 ^ 63 - 1 < 2 ^ 127 - 1) ∧
    (∀ (T : FinSet inp.n) (a b : Fin inp.n),
      deltaF inp S a * deltaW inp T b * 100 < 2 ^ 63 - 1) := by
  have hFBound := F_upper_bound inp hValid S
  have hI128 : (2 ^ 63 - 1 : Nat) < 2 ^ 127 - 1 := by decide
  have hCross : ∀ (T : FinSet inp.n) (a b : Fin inp.n),
      deltaF inp S a * deltaW inp T b * 100 < 2 ^ 63 - 1 := by
    intro T a b
    have hFa : deltaF inp S a ≤ 52_495_424_000_000 := by
      unfold deltaF
      have hU := F_upper_bound inp hValid (unionSet S (deltaSet inp S a))
      omega
    have hWb : deltaW inp T b ≤ 1536 := by
      have hW := deltaW_upper_bound inp hValid T b
      unfold B_MAX at hW
      exact hW
    have hProd : deltaF inp S a * deltaW inp T b ≤ 52_495_424_000_000 * 1536 :=
      Nat.mul_le_mul hFa hWb
    omega
  refine ⟨⟨by omega, by omega⟩, ?_, hCross⟩
  intro i
  exact ⟨hCross S i i, hI128⟩

/-! ### Goal 5: `select_terminates_and_within_budget` -/

theorem totalCost_union_diff (inp : StageA3Input) (S T : FinSet inp.n) :
    totalCost inp (unionSet S (diffSet T S)) =
    totalCost inp S + totalCost inp (diffSet T S) := by
  unfold totalCost
  rw [← listSum_add]
  apply listSum_congr
  intro j _
  unfold unionSet diffSet
  cases S j <;> cases T j <;> simp

theorem totalCost_step_le_budget (inp : StageA3Input) {S : FinSet inp.n} {i : Fin inp.n}
    (hBudgetS : totalCost inp S ≤ inp.budget) (hFeas : Feasible inp S i) :
    totalCost inp (unionSet S (deltaSet inp S i)) ≤ inp.budget := by
  rcases feasible_unpack inp S i hFeas with ⟨_, ⟨cl, hcl⟩, hW, _⟩
  have hDeltaEq : deltaW inp S i = totalCost inp (diffSet (ofListSet cl) S) := by
    simp [deltaW, deltaSet, hcl]
  have hCostEq : totalCost inp (unionSet S (deltaSet inp S i)) =
      totalCost inp S + deltaW inp S i := by
    simp only [deltaSet, hcl]
    rw [totalCost_union_diff, hDeltaEq]
  omega

theorem greedyLoopFrom2_budget_steps_aux (inp : StageA3Input) (dF1 dW1 : Nat) :
    ∀ (fuel : Nat) (S : FinSet inp.n) (steps : Nat),
      unselectedCount S ≤ fuel →
      totalCost inp S ≤ inp.budget →
      totalCost inp (greedyLoopFrom2 inp dF1 dW1 S steps).1 ≤ inp.budget ∧
      (greedyLoopFrom2 inp dF1 dW1 S steps).2 ≤ steps + unselectedCount S := by
  intro fuel
  induction fuel with
  | zero =>
    intro S steps hBound hCost
    rw [greedyLoopFrom2]
    split
    · exact ⟨hCost, by omega⟩
    · rename_i iStar hPick
      have hLt := unselectedCount_step_lt inp S iStar (pickBestFeasible_feasible inp S iStar hPick)
      omega
  | succ fuel ih =>
    intro S steps hBound hCost
    rw [greedyLoopFrom2]
    split
    · exact ⟨hCost, by omega⟩
    · rename_i iStar hPick
      have hFeas := pickBestFeasible_feasible inp S iStar hPick
      dsimp only
      split
      · exact ⟨hCost, by omega⟩
      · have hLt := unselectedCount_step_lt inp S iStar hFeas
        have hCost' := totalCost_step_le_budget inp hCost hFeas
        rcases ih (unionSet S (deltaSet inp S iStar)) (steps + 1) (by omega) hCost' with
          ⟨hFinalCost, hFinalSteps⟩
        exact ⟨hFinalCost, by omega⟩

theorem greedyRun_budget_and_steps (inp : StageA3Input) :
    totalCost inp (greedySelect inp) ≤ inp.budget ∧
    greedySteps inp ≤ inp.n := by
  unfold greedySelect greedySteps greedyRun
  cases hPick : pickBestFeasible inp emptySet with
  | none =>
    simp [totalCost_empty]
  | some i1 =>
    dsimp only
    have hFeas1 := pickBestFeasible_feasible inp emptySet i1 hPick
    have hCost0 : totalCost inp emptySet ≤ inp.budget := by
      rw [totalCost_empty]
      exact Nat.zero_le _
    have hCost1 := totalCost_step_le_budget inp hCost0 hFeas1
    have hLt1 := unselectedCount_step_lt inp emptySet i1 hFeas1
    rw [unselectedCount_empty] at hLt1
    rcases greedyLoopFrom2_budget_steps_aux inp
        (deltaF inp emptySet i1) (deltaW inp emptySet i1)
        (unselectedCount (unionSet emptySet (deltaSet inp emptySet i1)))
        (unionSet emptySet (deltaSet inp emptySet i1)) 1
        (Nat.le_refl _) hCost1 with ⟨hFinalCost, hFinalSteps⟩
    exact ⟨hFinalCost, by omega⟩

theorem bestSingleSet_le_budget (inp : StageA3Input) :
    totalCost inp (bestSingleSet inp) ≤ inp.budget := by
  unfold bestSingleSet
  cases hFilt : (finRange inp.n).filter (isSingleFeasibleB inp) with
  | nil =>
    rw [totalCost_empty]
    exact Nat.zero_le _
  | cons c cs =>
    let chosen := pickBestAux (singleBetterB inp) c cs
    have hMem : chosen ∈ c :: cs := by
      dsimp only [chosen]
      rcases pickBestAux_mem (singleBetterB inp) c cs with hEq | hIn
      · rw [hEq]
        exact List.mem_cons_self ..
      · exact List.mem_cons_of_mem c hIn
    rw [← hFilt, List.mem_filter] at hMem
    have hSingleFeas : isSingleFeasibleB inp chosen = true := hMem.2
    unfold isSingleFeasibleB at hSingleFeas
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hSingleFeas
    exact hSingleFeas.2

/-- Goal 5: The well-founded greedy loop terminates in at most `n` steps and `stageA3Select inp` always respects `totalCost S* ≤ inp.budget ≤ 512`. -/
theorem select_terminates_and_within_budget
    (inp : StageA3Input) (hValid : ValidInput inp) :
    greedySteps inp ≤ inp.n ∧
    totalCost inp (stageA3Select inp) ≤ inp.budget ∧
    inp.budget ≤ 512 := by
  rcases greedyRun_budget_and_steps inp with ⟨hGreedyCost, hGreedySteps⟩
  have hSingleCost := bestSingleSet_le_budget inp
  have hSelectCost : totalCost inp (stageA3Select inp) ≤ inp.budget := by
    unfold stageA3Select
    dsimp only
    split
    · exact hSingleCost
    · exact hGreedyCost
  have hBudgetMax : inp.budget ≤ 512 := by
    have hb := hValid.h_budget
    unfold B_MAX at hb
    exact hb
  exact ⟨hGreedySteps, hSelectCost, hBudgetMax⟩

end StageA3

export StageA3 (
  N_MAX B_MAX S_SCALE F_FACT_MAX BLOCKS_MAX CHAINS_MAX D_MAX
  μ₁ μ₂ μ₃ μ₄ θ_p θ_q
  Fact Chain StageA3Input ValidInput
  FinSet emptySet subsetSet insertSet unionSet diffSet ofListSet toSortedList
  g_sat h_chain pl_sqrt countIn dedupList countIn_eq_dedupList_filter F
  closure? Admissible IsClosed totalCost deltaSet deltaW deltaF minIdx minIdx_spec
  Feasible candBetter singleSet singleBetter
  pickBestFeasible pickBestFeasible_maximal
  greedyRun greedySelect greedySteps bestSingleSet stageA3Select
  F_mono_subset F_monotone F_submodular
  closure_properties select_closed
  candBetter_irrefl candBetter_asymm candBetter_trans candBetter_trichotomous
  candBetter_strict_total_order
  F_upper_bound deltaW_upper_bound no_overflow_i64_i128
  select_terminates_and_within_budget
)

