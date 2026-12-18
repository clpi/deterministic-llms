import Std

/-!
Separator-indexed finite factor composition. A retained row covers a discarded
row only at the same boundary assignment. Compatibility and the output boundary
are functions of those retained assignments; metric contributions add.

The checker establishes local coverage. Theorems derive preservation through
compatible joins, boundary projection and checkpoint extension. Subset laws
separately preserve retained-row attainability through joins and projection;
refinement combines both obligations. This models the order law used by the
factor engine, not its Python implementation, assignment counts, finite-domain
declaration, persistence, or empirical observations.
-/

namespace Prlm.FactorPolicy

abbrev Vector (d : Nat) := Fin d → Int
abbrev Row (Boundary : Type) (d : Nat) := Boundary × Vector d

def Below {d : Nat} (a b : Vector d) : Prop := ∀ i, a i ≤ b i
def add {d : Nat} (a b : Vector d) : Vector d := fun i => a i + b i

instance belowDecidable {d : Nat} (a b : Vector d) : Decidable (Below a b) :=
  inferInstanceAs (Decidable (∀ i : Fin d, a i ≤ b i))

/-- Boundary equality is essential: a future factor may inspect that boundary. -/
def Covers {d : Nat} (kept full : List (Row Boundary d)) : Prop :=
  ∀ x, x ∈ full → ∃ y, y ∈ kept ∧ y.1 = x.1 ∧ Below y.2 x.2

/-- Every retained boundary/vector row must actually occur in the full table. -/
def Subset {d : Nat} (kept full : List (Row Boundary d)) : Prop :=
  ∀ x, x ∈ kept → x ∈ full

def Refines {d : Nat} (kept full : List (Row Boundary d)) : Prop :=
  Subset kept full ∧ Covers kept full

theorem covers_refl {d : Nat} (rows : List (Row Boundary d)) : Covers rows rows :=
  fun x hx => ⟨x, hx, rfl, fun _ => Int.le_refl _⟩

theorem covers_trans {d : Nat} {a b c : List (Row Boundary d)}
    (ab : Covers a b) (bc : Covers b c) : Covers a c := by
  intro x hx
  obtain ⟨y, hy, hyb, hyx⟩ := bc x hx
  obtain ⟨z, hz, hzb, hzy⟩ := ab y hy
  exact ⟨z, hz, hzb.trans hyb, fun i => Int.le_trans (hzy i) (hyx i)⟩

/-- This executable checker does not assume that the global optimum is known. -/
def checkCover [DecidableEq Boundary] {d : Nat}
    (kept full : List (Row Boundary d)) : Bool :=
  full.all (fun x => kept.any (fun y => decide (y.1 = x.1 ∧ Below y.2 x.2)))

theorem checkCover_iff [DecidableEq Boundary] {d : Nat}
    (kept full : List (Row Boundary d)) : checkCover kept full = true ↔ Covers kept full := by
  simp only [checkCover, Covers, List.all_eq_true, List.any_eq_true, decide_eq_true_eq, and_assoc]

def join {d : Nat} (compatible : Left → Right → Bool)
    (output : Left → Right → Boundary)
    (a : List (Row Left d)) (b : List (Row Right d)) : List (Row Boundary d) :=
  a.flatMap (fun x => (b.filter (fun y => compatible x.1 y.1)).map
    (fun y => (output x.1 y.1, add x.2 y.2)))

theorem mem_join {d : Nat} (compatible : Left → Right → Bool)
    (output : Left → Right → Boundary)
    {a : List (Row Left d)} {b : List (Row Right d)} {v : Row Boundary d} :
    v ∈ join compatible output a b ↔
      ∃ x, x ∈ a ∧ ∃ y, y ∈ b ∧ compatible x.1 y.1 = true ∧
        (output x.1 y.1, add x.2 y.2) = v := by
  simp [join, List.mem_flatMap, List.mem_map, List.mem_filter, and_assoc]

/-- Replacing either operand by a cover preserves every compatible completion.
    No pruning across distinct unresolved assignments is permitted. -/
theorem covers_join {d : Nat} (compatible : Left → Right → Bool)
    (output : Left → Right → Boundary)
    {a a' : List (Row Left d)} {b b' : List (Row Right d)}
    (ha : Covers a a') (hb : Covers b b') :
    Covers (join compatible output a b) (join compatible output a' b') := by
  intro v hv
  obtain ⟨x, hx, y, hy, hxy, rfl⟩ := (mem_join compatible output).mp hv
  obtain ⟨u, hu, hub, hux⟩ := ha x hx
  obtain ⟨w, hw, hwb, hwy⟩ := hb y hy
  refine ⟨(output u.1 w.1, add u.2 w.2), ?_, ?_, ?_⟩
  · apply (mem_join compatible output).mpr
    refine ⟨u, hu, w, hw, ?_, rfl⟩
    simpa only [hub, hwb] using hxy
  · simp only [hub, hwb]
  · exact fun i => Int.add_le_add (hux i) (hwy i)

theorem subset_join {d : Nat} (compatible : Left → Right → Bool)
    (output : Left → Right → Boundary)
    {a a' : List (Row Left d)} {b b' : List (Row Right d)}
    (ha : Subset a a') (hb : Subset b b') :
    Subset (join compatible output a b) (join compatible output a' b') := by
  intro v hv
  obtain ⟨x, hx, y, hy, hxy, heq⟩ := (mem_join compatible output).mp hv
  exact (mem_join compatible output).mpr ⟨x, ha x hx, y, hb y hy, hxy, heq⟩

/-- Compatible factor composition preserves attainability and coverage together. -/
theorem refines_join {d : Nat} (compatible : Left → Right → Bool)
    (output : Left → Right → Boundary)
    {a a' : List (Row Left d)} {b b' : List (Row Right d)}
    (ha : Refines a a') (hb : Refines b b') :
    Refines (join compatible output a b) (join compatible output a' b') :=
  ⟨subset_join compatible output ha.1 hb.1, covers_join compatible output ha.2 hb.2⟩

/-- Forgetting variables is allowed after they no longer affect the outside.
    The caller supplies that structural boundary projection. -/
def project {d : Nat} (f : Boundary → Smaller) (rows : List (Row Boundary d)) :
    List (Row Smaller d) := rows.map (fun r => (f r.1, r.2))

theorem covers_project {d : Nat} (f : Boundary → Smaller)
    {a b : List (Row Boundary d)} (h : Covers a b) :
    Covers (project f a) (project f b) := by
  intro x hx
  obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
  obtain ⟨z, hz, hzb, hzy⟩ := h y hy
  exact ⟨(f z.1, z.2), List.mem_map.mpr ⟨z, hz, rfl⟩, congrArg f hzb, hzy⟩

theorem subset_project {d : Nat} (f : Boundary → Smaller)
    {a b : List (Row Boundary d)} (h : Subset a b) :
    Subset (project f a) (project f b) := by
  intro x hx
  obtain ⟨y, hy, heq⟩ := List.mem_map.mp hx
  exact List.mem_map.mpr ⟨y, h y hy, heq⟩

theorem refines_project {d : Nat} (f : Boundary → Smaller)
    {a b : List (Row Boundary d)} (h : Refines a b) :
    Refines (project f a) (project f b) :=
  ⟨subset_project f h.1, covers_project f h.2⟩

theorem covers_append {d : Nat} {a b c e : List (Row Boundary d)}
    (ab : Covers a b) (ce : Covers c e) : Covers (a ++ c) (b ++ e) := by
  intro x hx
  rcases List.mem_append.mp hx with hx | hx
  · obtain ⟨y, hy, hyb, hyx⟩ := ab x hx
    exact ⟨y, List.mem_append.mpr (Or.inl hy), hyb, hyx⟩
  · obtain ⟨y, hy, hyb, hyx⟩ := ce x hx
    exact ⟨y, List.mem_append.mpr (Or.inr hy), hyb, hyx⟩

/-- A pruned checkpoint plus newly visited pairs covers the full visited prefix;
    previously discarded rows need not be reconstructed during an extension. -/
theorem checkpoint_resume {d : Nat}
    {oldKept oldPairs added nextKept : List (Row Boundary d)}
    (old : Covers oldKept oldPairs)
    (next : Covers nextKept (oldKept ++ added)) :
    Covers nextKept (oldPairs ++ added) :=
  covers_trans next (covers_append old (covers_refl added))

theorem checked_join [DecidableEq Left] [DecidableEq Right] {d : Nat}
    (compatible : Left → Right → Bool) (output : Left → Right → Boundary)
    {a a' : List (Row Left d)} {b b' : List (Row Right d)}
    (ha : checkCover a a' = true) (hb : checkCover b b' = true) :
    Covers (join compatible output a b) (join compatible output a' b') :=
  covers_join compatible output ((checkCover_iff _ _).mp ha) ((checkCover_iff _ _).mp hb)

/-- Every monotone observer respects same-boundary covers, including oriented
    nonnegative weighted objectives and downward closed resource limits. -/
theorem preserves_monotone_observer {d : Nat}
    (f : Vector d → Int) (monotone : ∀ x y, Below x y → f x ≤ f y)
    {kept full : List (Row Boundary d)} (h : Covers kept full)
    {x : Row Boundary d} (hx : x ∈ full) :
    ∃ y, y ∈ kept ∧ y.1 = x.1 ∧ f y.2 ≤ f x.2 := by
  obtain ⟨y, hy, hyb, hyx⟩ := h x hx
  exact ⟨y, hy, hyb, monotone _ _ hyx⟩

theorem cross_separator_pruning_rejected :
    checkCover (d := 1) [(false, fun _ => 0)]
      [(false, fun _ => 0), (true, fun _ => 1)] = false := by decide

end Prlm.FactorPolicy
