import Std

/-!
Finite additive Pareto certificates. A computable local checker establishes
realizability, dominance coverage and antichains at each actual stage. Induction
derives the exact nondominated image of the full Cartesian domain. The premise
is never that the final result is already globally optimal.

This formalizes the mathematical certificate contract. Python source, empirical
measurements, statistical risk, timing and billing are outside the theorem.
Equal-vector configuration counts are checked by Python, not proved here.
Reconstructed after a scratch reset; this source is freshly machine checked.
-/
namespace Prlm.ParetoPolicy

abbrev Vector (d : Nat) := Fin d → Nat

def zero (d : Nat) : Vector d := fun _ => 0
def add {d : Nat} (x y : Vector d) : Vector d := fun i => x i + y i
def Below {d : Nat} (x y : Vector d) : Prop := ∀ i, x i ≤ y i

instance vectorDecidableEq (d : Nat) : DecidableEq (Vector d) := fun x y =>
  if h : ∀ i, x i = y i then isTrue (funext h)
  else isFalse (fun hxy => h (fun i => congrFun hxy i))

instance belowDecidable {d : Nat} (x y : Vector d) : Decidable (Below x y) :=
  inferInstanceAs (Decidable (∀ i : Fin d, x i ≤ y i))

theorem below_refl {d : Nat} (x : Vector d) : Below x x := fun _ => Nat.le_refl _

theorem below_trans {d : Nat} {x y z : Vector d}
    (hxy : Below x y) (hyz : Below y z) : Below x z :=
  fun i => Nat.le_trans (hxy i) (hyz i)

theorem below_antisymm {d : Nat} {x y : Vector d}
    (hxy : Below x y) (hyx : Below y x) : x = y := by
  funext i
  exact Nat.le_antisymm (hxy i) (hyx i)

theorem below_add_same {d : Nat} {x y : Vector d}
    (h : Below x y) (z : Vector d) : Below (add x z) (add y z) :=
  fun i => Nat.add_le_add_right (h i) (z i)

def Subset {d : Nat} (a b : List (Vector d)) : Prop := ∀ x, x ∈ a → x ∈ b
def Covers {d : Nat} (kept full : List (Vector d)) : Prop :=
  ∀ x, x ∈ full → ∃ y, y ∈ kept ∧ Below y x
def Antichain {d : Nat} (xs : List (Vector d)) : Prop :=
  ∀ x, x ∈ xs → ∀ y, y ∈ xs → Below x y → x = y
def Nondominated {d : Nat} (full : List (Vector d)) (x : Vector d) : Prop :=
  x ∈ full ∧ ∀ y, y ∈ full → Below y x → y = x

theorem subset_refl {d : Nat} (a : List (Vector d)) : Subset a a := fun _ h => h
theorem subset_trans {d : Nat} {a b c : List (Vector d)}
    (hab : Subset a b) (hbc : Subset b c) : Subset a c := fun x h => hbc x (hab x h)
theorem covers_refl {d : Nat} (a : List (Vector d)) : Covers a a :=
  fun x h => ⟨x, h, below_refl x⟩
theorem covers_trans {d : Nat} {a b c : List (Vector d)}
    (hab : Covers a b) (hbc : Covers b c) : Covers a c := by
  intro x hx
  obtain ⟨y, hy, hyx⟩ := hbc x hx
  obtain ⟨z, hz, hzy⟩ := hab y hy
  exact ⟨z, hz, below_trans hzy hyx⟩

def expand {d : Nat} (prior options : List (Vector d)) : List (Vector d) :=
  prior.flatMap (fun x => options.map (add x))

theorem mem_expand {d : Nat} {prior options : List (Vector d)} {v : Vector d} :
    v ∈ expand prior options ↔ ∃ x, x ∈ prior ∧ ∃ y, y ∈ options ∧ add x y = v := by
  simp [expand, List.mem_flatMap, List.mem_map]

theorem expand_subset {d : Nat} {a b : List (Vector d)}
    (h : Subset a b) (options : List (Vector d)) :
    Subset (expand a options) (expand b options) := by
  intro v hv
  obtain ⟨x, hx, y, hy, heq⟩ := mem_expand.mp hv
  exact mem_expand.mpr ⟨x, h x hx, y, hy, heq⟩

theorem expand_covers {d : Nat} {a b : List (Vector d)}
    (h : Covers a b) (options : List (Vector d)) :
    Covers (expand a options) (expand b options) := by
  intro v hv
  obtain ⟨x, hx, y, hy, heq⟩ := mem_expand.mp hv
  obtain ⟨z, hz, hzx⟩ := h x hx
  refine ⟨add z y, mem_expand.mpr ⟨z, hz, y, hy, rfl⟩, ?_⟩
  rw [← heq]
  exact below_add_same hzx y

def StageValid {d : Nat} (full kept : List (Vector d)) : Prop :=
  Subset kept full ∧ Covers kept full ∧ Antichain kept

/-- Executable exhaustive local checker; no assumed global optimum. -/
def checkStep {d : Nat} (full kept : List (Vector d)) : Bool :=
  kept.all (fun x => decide (x ∈ full)) &&
  full.all (fun x => kept.any (fun y => decide (Below y x))) &&
  kept.all (fun x => kept.all (fun y => decide (Below x y → x = y)))

theorem checkStep_iff {d : Nat} (full kept : List (Vector d)) :
    checkStep full kept = true ↔ StageValid full kept := by
  simp only [checkStep, StageValid, Subset, Covers, Antichain,
    List.all_eq_true, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq, and_assoc]

theorem local_frontier_exact {d : Nat} {kept full : List (Vector d)}
    (hs : Subset kept full) (hc : Covers kept full) (ha : Antichain kept) (x : Vector d) :
    x ∈ kept ↔ Nondominated full x := by
  constructor
  · intro hx
    refine ⟨hs x hx, ?_⟩
    intro y hy hyx
    obtain ⟨z, hz, hzy⟩ := hc y hy
    have hzx : z = x := ha z hz x hx (below_trans hzy hyx)
    rw [hzx] at hzy
    exact below_antisymm hyx hzy
  · rintro ⟨hx, hn⟩
    obtain ⟨y, hy, hyx⟩ := hc x hx
    have hyxEq := hn y (hs y hy) hyx
    rw [hyxEq] at hy
    exact hy

/-- Enumerate all full Cartesian combinations, without pruning. -/
def fullFrom {d : Nat} (initial : List (Vector d)) : List (List (Vector d)) → List (Vector d)
  | [] => initial
  | group :: rest => fullFrom (expand initial group) rest

theorem fullFrom_subset {d : Nat} {a b : List (Vector d)} (h : Subset a b)
    (groups : List (List (Vector d))) : Subset (fullFrom a groups) (fullFrom b groups) := by
  induction groups generalizing a b with
  | nil => exact h
  | cons group rest ih => exact ih (expand_subset h group)

theorem fullFrom_covers {d : Nat} {a b : List (Vector d)} (h : Covers a b)
    (groups : List (List (Vector d))) : Covers (fullFrom a groups) (fullFrom b groups) := by
  induction groups generalizing a b with
  | nil => exact h
  | cons group rest ih => exact ih (expand_covers h group)

theorem fullFrom_append {d : Nat} (initial : List (Vector d))
    (prior suffix : List (List (Vector d))) :
    fullFrom initial (prior ++ suffix) = fullFrom (fullFrom initial prior) suffix := by
  induction prior generalizing initial with
  | nil => rfl
  | cons group rest ih => exact ih (expand initial group)

/-- Each certificate node checks exactly the next declared group expansion. -/
inductive CheckedTrace {d : Nat} : List (Vector d) → List (List (Vector d)) → List (Vector d) → Prop
  | nil (initial : List (Vector d)) : CheckedTrace initial [] initial
  | step {initial kept final : List (Vector d)} {group : List (Vector d)}
      {rest : List (List (Vector d))}
      (checked : checkStep (expand initial group) kept = true)
      (tail : CheckedTrace kept rest final) : CheckedTrace initial (group :: rest) final

theorem trace_subset {d : Nat} {initial final : List (Vector d)}
    {groups : List (List (Vector d))} (trace : CheckedTrace initial groups final) :
    Subset final (fullFrom initial groups) := by
  induction trace with
  | nil initial => exact subset_refl initial
  | step checked tail ih =>
    exact subset_trans ih (fullFrom_subset ((checkStep_iff _ _).mp checked).1 _)

theorem trace_covers {d : Nat} {initial final : List (Vector d)}
    {groups : List (List (Vector d))} (trace : CheckedTrace initial groups final) :
    Covers final (fullFrom initial groups) := by
  induction trace with
  | nil initial => exact covers_refl initial
  | step checked tail ih =>
    exact covers_trans ih (fullFrom_covers ((checkStep_iff _ _).mp checked).2.1 _)

theorem trace_antichain {d : Nat} {initial final : List (Vector d)}
    {groups : List (List (Vector d))} (trace : CheckedTrace initial groups final) :
    Antichain initial → Antichain final := by
  induction trace with
  | nil => exact fun h => h
  | step checked tail ih =>
    intro _
    exact ih ((checkStep_iff _ _).mp checked).2.2

theorem singleton_antichain {d : Nat} (x : Vector d) : Antichain [x] := by
  intro a ha b hb _
  have haEq := List.mem_singleton.mp ha
  have hbEq := List.mem_singleton.mp hb
  exact haEq.trans hbEq.symm

/-- Complete checked stage data derives the global nondominated metric image. -/
theorem checked_frontier_exact {d : Nat} {groups : List (List (Vector d))}
    {frontier : List (Vector d)} (trace : CheckedTrace [zero d] groups frontier)
    (x : Vector d) : x ∈ frontier ↔ Nondominated (fullFrom [zero d] groups) x :=
  local_frontier_exact (trace_subset trace) (trace_covers trace)
    (trace_antichain trace (singleton_antichain (zero d))) x

theorem checked_prefix_safe {d : Nat} {initial kept : List (Vector d)}
    {prior : List (List (Vector d))} (trace : CheckedTrace initial prior kept)
    (suffix : List (List (Vector d))) :
    Covers (fullFrom kept suffix) (fullFrom initial (prior ++ suffix)) := by
  rw [fullFrom_append]
  exact fullFrom_covers (trace_covers trace) suffix

theorem checked_append {d : Nat} {initial middle : List (Vector d)}
    {prior : List (List (Vector d))} (first : CheckedTrace initial prior middle) :
    ∀ {suffix final}, CheckedTrace middle suffix final → CheckedTrace initial (prior ++ suffix) final := by
  induction first with
  | nil initial => intro suffix final second; exact second
  | step checked tail ih =>
    intro suffix final second
    exact CheckedTrace.step checked (ih second)

/-- Nonnegative integer linear resources/objectives, including vector caps. -/
def linear {d : Nat} (terms : List (Nat × Fin d)) (v : Vector d) : Nat :=
  terms.foldr (fun term total => term.1 * v term.2 + total) 0

theorem linear_mono {d : Nat} {x y : Vector d} (h : Below x y)
    (terms : List (Nat × Fin d)) : linear terms x ≤ linear terms y := by
  induction terms with
  | nil => exact Nat.le_refl 0
  | cons term rest ih =>
    exact Nat.add_le_add (Nat.mul_le_mul_left term.1 (h term.2)) ih

def Feasible {d : Nat} (constraints : List (List (Nat × Fin d) × Nat)) (v : Vector d) : Prop :=
  ∀ c, c ∈ constraints → linear c.1 v ≤ c.2

theorem feasible_mono {d : Nat} {x y : Vector d} (h : Below x y)
    {constraints : List (List (Nat × Fin d) × Nat)} (hy : Feasible constraints y) :
    Feasible constraints x := by
  intro c hc
  exact Nat.le_trans (linear_mono h c.1) (hy c hc)

theorem coverage_preserves_feasibility {d : Nat} {kept full : List (Vector d)}
    (h : Covers kept full) {constraints : List (List (Nat × Fin d) × Nat)}
    {x : Vector d} (hx : x ∈ full) (hf : Feasible constraints x) :
    ∃ y, y ∈ kept ∧ Below y x ∧ Feasible constraints y := by
  obtain ⟨y, hy, hyx⟩ := h x hx
  exact ⟨y, hy, hyx, feasible_mono hyx hf⟩

/-- A finite frontier minimum is globally minimal under monotone resource caps. -/
theorem checked_constrained_minimum {d : Nat} {groups : List (List (Vector d))}
    {frontier : List (Vector d)} (trace : CheckedTrace [zero d] groups frontier)
    (constraints : List (List (Nat × Fin d) × Nat)) (objective : List (Nat × Fin d))
    (selected : Vector d) (hs : selected ∈ frontier) (hf : Feasible constraints selected)
    (hmin : ∀ y, y ∈ frontier → Feasible constraints y → linear objective selected ≤ linear objective y) :
    selected ∈ fullFrom [zero d] groups ∧ Feasible constraints selected ∧
      ∀ x, x ∈ fullFrom [zero d] groups → Feasible constraints x →
        linear objective selected ≤ linear objective x := by
  refine ⟨trace_subset trace selected hs, hf, ?_⟩
  intro x hx hfx
  obtain ⟨y, hy, hyx, hfy⟩ := coverage_preserves_feasibility (trace_covers trace) hx hfx
  exact Nat.le_trans (hmin y hy hfy) (linear_mono hyx objective)

/-- Lexicographic minimization of explicitly ordered coordinates. -/
def LexLE {d : Nat} : List (Fin d) → Vector d → Vector d → Prop
  | [], _, _ => True
  | i :: rest, x, y => x i < y i ∨ (x i = y i ∧ LexLE rest x y)

theorem lex_of_below {d : Nat} {x y : Vector d} (h : Below x y)
    (order : List (Fin d)) : LexLE order x y := by
  induction order with
  | nil => trivial
  | cons i rest ih =>
    rcases Nat.lt_or_eq_of_le (h i) with hlt | heq
    · exact Or.inl hlt
    · exact Or.inr ⟨heq, ih⟩

theorem lex_trans {d : Nat} {x y z : Vector d} (order : List (Fin d))
    (hxy : LexLE order x y) (hyz : LexLE order y z) : LexLE order x z := by
  induction order with
  | nil => trivial
  | cons i rest ih =>
    rcases hxy with hlt | ⟨heq, htail⟩
    · rcases hyz with hlt' | ⟨heq', _⟩
      · exact Or.inl (Nat.lt_trans hlt hlt')
      · exact Or.inl (heq' ▸ hlt)
    · rcases hyz with hlt' | ⟨heq', htail'⟩
      · exact Or.inl (heq.symm ▸ hlt')
      · exact Or.inr ⟨heq.trans heq', ih htail htail'⟩

/-- The actual lexicographic query rule inherits full-domain minimality. -/
theorem checked_lexicographic_minimum {d : Nat} {groups : List (List (Vector d))}
    {frontier : List (Vector d)} (trace : CheckedTrace [zero d] groups frontier)
    (constraints : List (List (Nat × Fin d) × Nat)) (order : List (Fin d))
    (selected : Vector d) (hs : selected ∈ frontier) (hf : Feasible constraints selected)
    (hmin : ∀ y, y ∈ frontier → Feasible constraints y → LexLE order selected y) :
    selected ∈ fullFrom [zero d] groups ∧ Feasible constraints selected ∧
      ∀ x, x ∈ fullFrom [zero d] groups → Feasible constraints x → LexLE order selected x := by
  refine ⟨trace_subset trace selected hs, hf, ?_⟩
  intro x hx hfx
  obtain ⟨y, hy, hyx, hfy⟩ := coverage_preserves_feasibility (trace_covers trace) hx hfx
  exact lex_trans order (hmin y hy hfy) (lex_of_below hyx order)

def pair (a b : Nat) : Vector 2 := fun i => if i.val = 0 then a else b

theorem checker_rejects_missing_tradeoff :
    checkStep [pair 0 2, pair 2 0] [pair 0 2] = false := by decide

theorem checker_rejects_foreign_candidate :
    checkStep [pair 1 1] [pair 0 0] = false := by decide

theorem checker_rejects_retained_domination :
    checkStep [pair 0 0, pair 1 1] [pair 0 0, pair 1 1] = false := by decide

theorem two_group_checked :
    CheckedTrace [zero 2] [[pair 0 2, pair 2 0], [pair 1 0]] [pair 1 2, pair 3 0] := by
  apply CheckedTrace.step (kept := [pair 0 2, pair 2 0])
  · decide
  · apply CheckedTrace.step (kept := [pair 1 2, pair 3 0])
    · decide
    · exact CheckedTrace.nil _

theorem two_group_frontier_exact (x : Vector 2) :
    x ∈ [pair 1 2, pair 3 0] ↔
      Nondominated (fullFrom [zero 2] [[pair 0 2, pair 2 0], [pair 1 0]]) x :=
  checked_frontier_exact two_group_checked x

end Prlm.ParetoPolicy
