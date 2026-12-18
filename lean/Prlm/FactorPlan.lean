/-
  Checked compilation of finite scoped factors.

  A plan owns each declared factor exactly once. Its separator is reconstructed
  from factor scopes and outside ownership, rather than asserted by the producer.
  Local checked reductions therefore compose into realizable global covers.

  Scores distinguish public metrics, monotone feasibility channels, protected
  equality channels and a declared additive positional tie rank. Domain factors
  can charge each variable's positional rank once; ordinary metric factors
  charge zero rank. The result does not enumerate all tied assignments.

  These are integer relational semantics. The Python engine, rational arithmetic,
  AST parser/locality analysis, tuple-to-rank encoding, source qualification and
  persistence are not claimed to be formally refined by this module.
-/
import Std

namespace Prlm.FactorPlan

local instance finiteFunctionDecidableEq {n : Nat} {A : Type} [DecidableEq A] :
    DecidableEq (Fin n → A) := fun a b =>
  if h : ∀ i, a i = b i then isTrue (funext h)
  else isFalse (fun same => h (fun i => congrFun same i))

structure Score (p m e : Nat) where
  visible : Fin p → Int
  monotone : Fin m → Int
  preserved : Fin e → Int
  rank : Int
  deriving DecidableEq

def add (a b : Score p m e) : Score p m e :=
  ⟨fun i => a.visible i + b.visible i, fun i => a.monotone i + b.monotone i,
   fun i => a.preserved i + b.preserved i, a.rank + b.rank⟩

def zero : Score p m e := ⟨fun _ => 0, fun _ => 0, fun _ => 0, 0⟩

def PublicLE (a b : Score p m e) : Prop := ∀ i, a.visible i ≤ b.visible i

/-- Together with PublicLE, failure of reverse order is strict public progress. -/
def PublicImproves (a b : Score p m e) : Prop := ¬ PublicLE b a

def ObserverLE (a b : Score p m e) : Prop :=
  PublicLE a b ∧ (∀ i, a.monotone i ≤ b.monotone i) ∧
  (∀ i, a.preserved i = b.preserved i) ∧ (PublicImproves a b ∨ a.rank ≤ b.rank)

instance observerDecidable (a b : Score p m e) : Decidable (ObserverLE a b) :=
  inferInstanceAs (Decidable ((∀ i, a.visible i ≤ b.visible i) ∧
    (∀ i, a.monotone i ≤ b.monotone i) ∧ (∀ i, a.preserved i = b.preserved i) ∧
    ((¬ ∀ i, b.visible i ≤ a.visible i) ∨ a.rank ≤ b.rank)))

theorem observer_refl (a : Score p m e) : ObserverLE a a :=
  ⟨fun _ => Int.le_refl _, fun _ => Int.le_refl _, fun _ => rfl, Or.inr (Int.le_refl _)⟩

theorem observer_trans {a b c : Score p m e} (ab : ObserverLE a b)
    (bc : ObserverLE b c) : ObserverLE a c := by
  refine ⟨fun i => Int.le_trans (ab.1 i) (bc.1 i),
    fun i => Int.le_trans (ab.2.1 i) (bc.2.1 i),
    fun i => (ab.2.2.1 i).trans (bc.2.2.1 i), ?_⟩
  rcases ab.2.2.2 with strict | rank
  · left; intro reverse
    exact strict (fun i => Int.le_trans (bc.1 i) (reverse i))
  · rcases bc.2.2.2 with strict | rank'
    · left; intro reverse
      exact strict (fun i => Int.le_trans (reverse i) (ab.1 i))
    · exact Or.inr (Int.le_trans rank rank')

/-- Signed contributions and protected equality compose; hidden-only progress
    never licenses losing a better public-vector tie representative. -/
theorem observer_add {a b c d : Score p m e} (ab : ObserverLE a b)
    (cd : ObserverLE c d) : ObserverLE (add a c) (add b d) := by
  refine ⟨fun i => Int.add_le_add (ab.1 i) (cd.1 i),
    fun i => Int.add_le_add (ab.2.1 i) (cd.2.1 i), ?_, ?_⟩
  · intro i; simp only [add, ab.2.2.1 i, cd.2.2.1 i]
  · rcases ab.2.2.2 with strict | rank
    · left; intro reverse; apply strict; intro i
      have h := reverse i; have hc := cd.1 i
      change b.visible i + d.visible i ≤ a.visible i + c.visible i at h
      omega
    · rcases cd.2.2.2 with strict | rank'
      · left; intro reverse; apply strict; intro i
        have h := reverse i; have ha := ab.1 i
        change b.visible i + d.visible i ≤ a.visible i + c.visible i at h
        omega
      · exact Or.inr (Int.add_le_add rank rank')

theorem observer_translate {a b : Score p m e} (ab : ObserverLE a b)
    (suffix : Score p m e) : ObserverLE (add a suffix) (add b suffix) :=
  observer_add ab (observer_refl suffix)

abbrev Assignment (n : Nat) := Fin n → Nat

structure Entry (n p m e : Nat) where
  assignment : Assignment n
  score : Score p m e
  deriving DecidableEq

structure Factor (n p m e : Nat) where
  scope : List (Fin n)
  entries : List (Entry n p m e)

structure Row (n p m e : Nat) where
  assignment : Assignment n
  score : Score p m e
  origins : List (Nat × Entry n p m e)
  deriving DecidableEq

def variables (factors : Nat → Factor n p m e) (ids : List Nat) : List (Fin n) :=
  ids.flatMap (fun id => (factors id).scope)

def boundary (factors : Nat → Factor n p m e) (all owned : List Nat) : List (Fin n) :=
  (variables factors owned).filter (fun v =>
    all.any (fun id => decide (id ∉ owned ∧ v ∈ (factors id).scope)))

theorem variables_member (factors : Nat → Factor n p m e) (ids : List Nat) (v : Fin n) :
    v ∈ variables factors ids ↔ ∃ id, id ∈ ids ∧ v ∈ (factors id).scope := by
  simp [variables, List.mem_flatMap]

theorem variables_append (factors : Nat → Factor n p m e) (left right : List Nat) :
    variables factors (left ++ right) = variables factors left ++ variables factors right := by
  simp [variables]

theorem boundary_member (factors : Nat → Factor n p m e) (all owned : List Nat) (v : Fin n) :
    v ∈ boundary factors all owned ↔ v ∈ variables factors owned ∧
      ∃ id, id ∈ all ∧ id ∉ owned ∧ v ∈ (factors id).scope := by
  simp [boundary, List.mem_filter, List.any_eq_true, and_assoc]

def Included (owned all : List Nat) : Prop := ∀ id, id ∈ owned → id ∈ all
def Disjoint (left right : List Nat) : Prop := ∀ id, id ∈ left → id ∉ right

/-- Shared variables necessarily occur in both separators: each child sees the
    other child's disjoint factor ownership as outside work. -/
theorem shared_in_boundaries (factors : Nat → Factor n p m e)
    (all left right : List Nat) (hl : Included left all) (hr : Included right all)
    (disjoint : Disjoint left right) (v : Fin n)
    (vl : v ∈ variables factors left) (vr : v ∈ variables factors right) :
    v ∈ boundary factors all left ∧ v ∈ boundary factors all right := by
  obtain ⟨fl, hfl, hvl⟩ := (variables_member factors left v).mp vl
  obtain ⟨fr, hfr, hvr⟩ := (variables_member factors right v).mp vr
  constructor
  · apply (boundary_member factors all left v).mpr
    exact ⟨vl, fr, hr fr hfr, (fun h => disjoint fr h hfr), hvr⟩
  · apply (boundary_member factors all right v).mpr
    exact ⟨vr, fl, hl fl hfl, disjoint fl hfl, hvl⟩

theorem parent_boundary_left (factors : Nat → Factor n p m e) (all left right : List Nat)
    (v : Fin n) (hp : v ∈ boundary factors all (left ++ right))
    (hl : v ∈ variables factors left) : v ∈ boundary factors all left := by
  obtain ⟨_, id, hi, outside, hv⟩ := (boundary_member factors all (left ++ right) v).mp hp
  exact (boundary_member factors all left v).mpr
    ⟨hl, id, hi, (fun h => outside (List.mem_append.mpr (Or.inl h))), hv⟩

theorem parent_boundary_right (factors : Nat → Factor n p m e) (all left right : List Nat)
    (v : Fin n) (hp : v ∈ boundary factors all (left ++ right))
    (hr : v ∈ variables factors right) : v ∈ boundary factors all right := by
  obtain ⟨_, id, hi, outside, hv⟩ := (boundary_member factors all (left ++ right) v).mp hp
  exact (boundary_member factors all right v).mpr
    ⟨hr, id, hi, (fun h => outside (List.mem_append.mpr (Or.inr h))), hv⟩

def Agree (scope : List (Fin n)) (a b : Assignment n) : Prop :=
  ∀ v, v ∈ scope → a v = b v

def Compatible (left right : List (Fin n)) (a b : Row n p m e) : Prop :=
  ∀ v, v ∈ left → v ∈ right → a.assignment v = b.assignment v

instance agreeDecidable (scope : List (Fin n)) (a b : Assignment n) : Decidable (Agree scope a b) :=
  inferInstanceAs (Decidable (∀ v : Fin n, v ∈ scope → a v = b v))

instance compatibleDecidable (left right : List (Fin n)) (a b : Row n p m e) :
    Decidable (Compatible left right a b) :=
  inferInstanceAs (Decidable (∀ v : Fin n, v ∈ left → v ∈ right → a.assignment v = b.assignment v))

def merge (left : List (Fin n)) (a b : Row n p m e) : Row n p m e :=
  ⟨fun v => if v ∈ left then a.assignment v else b.assignment v,
   add a.score b.score, a.origins ++ b.origins⟩

def join (left right : List (Fin n)) (a b : List (Row n p m e)) : List (Row n p m e) :=
  a.flatMap (fun x => (b.filter (fun y => decide (Compatible left right x y))).map (merge left x))

theorem mem_join (left right : List (Fin n)) {a b : List (Row n p m e)} {row : Row n p m e} :
    row ∈ join left right a b ↔ ∃ x, x ∈ a ∧ ∃ y, y ∈ b ∧
      Compatible left right x y ∧ merge left x y = row := by
  simp [join, List.mem_flatMap, List.mem_map, List.mem_filter, and_assoc]

def Subset (kept full : List (Row n p m e)) : Prop := ∀ row, row ∈ kept → row ∈ full
def Covers (separator : List (Fin n)) (kept full : List (Row n p m e)) : Prop :=
  ∀ row, row ∈ full → ∃ replacement, replacement ∈ kept ∧
    Agree separator replacement.assignment row.assignment ∧ ObserverLE replacement.score row.score
def Refines (separator : List (Fin n)) (kept full : List (Row n p m e)) : Prop :=
  Subset kept full ∧ Covers separator kept full

theorem covers_trans {separator : List (Fin n)} {a b c : List (Row n p m e)}
    (ab : Covers separator a b) (bc : Covers separator b c) : Covers separator a c := by
  intro row hr
  obtain ⟨y, hy, hys, hyv⟩ := bc row hr
  obtain ⟨z, hz, hzs, hzv⟩ := ab y hy
  exact ⟨z, hz, fun v hv => (hzs v hv).trans (hys v hv), observer_trans hzv hyv⟩

def checkReduce (separator : List (Fin n)) (kept full : List (Row n p m e)) : Bool :=
  kept.all (fun row => decide (row ∈ full)) && full.all (fun row => kept.any (fun replacement =>
    decide (Agree separator replacement.assignment row.assignment ∧ ObserverLE replacement.score row.score)))

theorem checkReduce_iff (separator : List (Fin n)) (kept full : List (Row n p m e)) :
    checkReduce separator kept full = true ↔ Refines separator kept full := by
  simp only [checkReduce, Refines, Subset, Covers, List.all_eq_true, List.any_eq_true,
    Bool.and_eq_true, decide_eq_true_eq, and_assoc]

/-- Structural locality, not an assumed future-preservation law, justifies joins. -/
theorem covers_join (factors : Nat → Factor n p m e) (all left right : List Nat)
    (hl : Included left all) (hr : Included right all) (disjoint : Disjoint left right)
    {a a' b b' : List (Row n p m e)}
    (ha : Covers (boundary factors all left) a a')
    (hb : Covers (boundary factors all right) b b') :
    Covers (boundary factors all (left ++ right))
      (join (variables factors left) (variables factors right) a b)
      (join (variables factors left) (variables factors right) a' b') := by
  intro row hrow
  obtain ⟨x, hx, y, hy, compatible, rfl⟩ := (mem_join _ _).mp hrow
  obtain ⟨u, hu, us, uv⟩ := ha x hx
  obtain ⟨w, hw, ws, wv⟩ := hb y hy
  have current : Compatible (variables factors left) (variables factors right) u w := by
    intro v vl vr
    have hs := shared_in_boundaries factors all left right hl hr disjoint v vl vr
    exact (us v hs.1).trans ((compatible v vl vr).trans (ws v hs.2).symm)
  refine ⟨merge (variables factors left) u w, (mem_join _ _).mpr ⟨u, hu, w, hw, current, rfl⟩, ?_, observer_add uv wv⟩
  intro v hv
  by_cases vl : v ∈ variables factors left
  · simpa [merge, vl] using us v (parent_boundary_left factors all left right v hv vl)
  · have scope := ((boundary_member factors all (left ++ right) v).mp hv).1
    rw [variables_append] at scope
    have vr : v ∈ variables factors right := (List.mem_append.mp scope).resolve_left vl
    simpa [merge, vl] using ws v (parent_boundary_right factors all left right v hv vr)

theorem subset_join (left right : List (Fin n)) {a a' b b' : List (Row n p m e)}
    (ha : Subset a a') (hb : Subset b b') : Subset (join left right a b) (join left right a' b') := by
  intro row hrow
  obtain ⟨x, hx, y, hy, hxy, heq⟩ := (mem_join _ _).mp hrow
  exact (mem_join _ _).mpr ⟨x, ha x hx, y, hb y hy, hxy, heq⟩

inductive Certificate (n p m e : Nat) where
  | leaf (factor : Nat) (kept : List (Row n p m e))
  | join (left right : Certificate n p m e) (kept : List (Row n p m e))

def owned : Certificate n p m e → List Nat
  | .leaf factor _ => [factor]
  | .join left right _ => owned left ++ owned right

def retained : Certificate n p m e → List (Row n p m e)
  | .leaf _ kept => kept
  | .join _ _ kept => kept

def leafRows (factors : Nat → Factor n p m e) (factor : Nat) : List (Row n p m e) :=
  (factors factor).entries.map (fun entry => ⟨entry.assignment, entry.score, [(factor, entry)]⟩)

/-- Full source semantics uses no reduction and no assumed optimality relation. -/
def fullRows (factors : Nat → Factor n p m e) : Certificate n p m e → List (Row n p m e)
  | .leaf factor _ => leafRows factors factor
  | .join left right _ => join (variables factors (owned left)) (variables factors (owned right))
      (fullRows factors left) (fullRows factors right)

def checkCertificate (factors : Nat → Factor n p m e) (all : List Nat) : Certificate n p m e → Bool
  | .leaf factor kept => decide (factor ∈ all) &&
      checkReduce (boundary factors all [factor]) kept (leafRows factors factor)
  | .join left right kept =>
    checkCertificate factors all left && (checkCertificate factors all right &&
      (decide (owned left ++ owned right).Nodup &&
        checkReduce (boundary factors all (owned left ++ owned right)) kept
          (join (variables factors (owned left)) (variables factors (owned right))
            (retained left) (retained right))))

def checkRoot (factors : Nat → Factor n p m e) (all : List Nat) (certificate : Certificate n p m e) : Bool :=
  decide all.Nodup && (checkCertificate factors all certificate &&
    all.all (fun factor => decide (factor ∈ owned certificate)))

theorem checked_included (factors : Nat → Factor n p m e) (all : List Nat)
    (certificate : Certificate n p m e) (checked : checkCertificate factors all certificate = true) :
    Included (owned certificate) all := by
  induction certificate with
  | leaf factor kept =>
    simp only [checkCertificate, Bool.and_eq_true, decide_eq_true_eq] at checked
    intro id hi
    have same := List.mem_singleton.mp hi
    exact same ▸ checked.1
  | join left right kept ihl ihr =>
    simp only [checkCertificate, Bool.and_eq_true, decide_eq_true_eq] at checked
    intro id hi
    rcases List.mem_append.mp hi with hi | hi
    · exact ihl checked.1 id hi
    · exact ihr checked.2.1 id hi

theorem checked_nodup (factors : Nat → Factor n p m e) (all : List Nat)
    (certificate : Certificate n p m e) (checked : checkCertificate factors all certificate = true) :
    (owned certificate).Nodup := by
  cases certificate with
  | leaf factor kept => simp [owned]
  | join left right kept =>
    simp only [checkCertificate, Bool.and_eq_true, decide_eq_true_eq] at checked
    exact checked.2.2.1

theorem disjoint_of_nodup {left right : List Nat} (h : (left ++ right).Nodup) : Disjoint left right := by
  have pairwise : List.Pairwise (fun a b : Nat => a ≠ b) (left ++ right) := h
  have cross := (List.pairwise_append.mp pairwise).2.2
  intro id hl hr
  exact cross id hl id hr rfl

/-- Induction over the checked plan derives global realizability and coverage. -/
theorem checked_plan_refines (factors : Nat → Factor n p m e) (all : List Nat)
    (certificate : Certificate n p m e) (checked : checkCertificate factors all certificate = true) :
    Refines (boundary factors all (owned certificate)) (retained certificate) (fullRows factors certificate) := by
  induction certificate with
  | leaf factor kept =>
    simp only [checkCertificate, Bool.and_eq_true, decide_eq_true_eq] at checked
    exact (checkReduce_iff _ _ _).mp checked.2
  | join left right kept ihl ihr =>
    simp only [checkCertificate, Bool.and_eq_true, decide_eq_true_eq] at checked
    have leftRefines := ihl checked.1
    have rightRefines := ihr checked.2.1
    have reduction := (checkReduce_iff _ _ _).mp checked.2.2.2
    constructor
    · intro row hr
      exact subset_join _ _ leftRefines.1 rightRefines.1 row (reduction.1 row hr)
    · exact covers_trans reduction.2 (covers_join factors all (owned left) (owned right)
        (checked_included factors all left checked.1)
        (checked_included factors all right checked.2.1)
        (disjoint_of_nodup checked.2.2.1) leftRefines.2 rightRefines.2)

/-- Every declared factor is consumed exactly once; undeclared factors are refused. -/
theorem checked_factor_partition (factors : Nat → Factor n p m e) (all : List Nat)
    (certificate : Certificate n p m e) (checked : checkRoot factors all certificate = true) :
    (owned certificate).Nodup ∧ ∀ id, id ∈ owned certificate ↔ id ∈ all := by
  simp only [checkRoot, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at checked
  exact ⟨checked_nodup factors all certificate checked.2.1,
    fun id => ⟨checked_included factors all certificate checked.2.1 id, checked.2.2 id⟩⟩

theorem checked_root_boundary_empty (factors : Nat → Factor n p m e) (all : List Nat)
    (certificate : Certificate n p m e) (checked : checkRoot factors all certificate = true) (v : Fin n) :
    v ∉ boundary factors all (owned certificate) := by
  intro h
  obtain ⟨_, id, hi, outside, _⟩ := (boundary_member factors all (owned certificate) v).mp h
  exact outside (((checked_factor_partition factors all certificate checked).2 id).mpr hi)

theorem add_assoc (a b c : Score p m e) : add (add a b) c = add a (add b c) := by
  simp only [add, Int.add_assoc]

theorem zero_add (a : Score p m e) : add zero a = a := by
  cases a
  simp [add, zero]

theorem add_zero (a : Score p m e) : add a zero = a := by
  cases a
  simp [add, zero]

def originSum : List (Nat × Entry n p m e) → Score p m e
  | [] => zero
  | source :: rest => add source.2.score (originSum rest)

theorem originSum_append (a b : List (Nat × Entry n p m e)) :
    originSum (a ++ b) = add (originSum a) (originSum b) := by
  induction a with
  | nil => simp [originSum, zero_add]
  | cons source rest ih => simp [originSum, ih, add_assoc]

/-- Unreduced rows reconstruct source-compatible witnesses with exact signed sums. -/
theorem full_witness (factors : Nat → Factor n p m e) (certificate : Certificate n p m e)
    (row : Row n p m e) (member : row ∈ fullRows factors certificate) :
    row.origins.map Prod.fst = owned certificate ∧ row.score = originSum row.origins ∧
      ∀ source, source ∈ row.origins → source.2 ∈ (factors source.1).entries ∧
        Agree (factors source.1).scope row.assignment source.2.assignment := by
  induction certificate generalizing row with
  | leaf factor kept =>
    obtain ⟨entry, he, rfl⟩ := List.mem_map.mp member
    refine ⟨rfl, ?_, ?_⟩
    · simp [originSum, add_zero]
    · intro source hs
      have same := List.mem_singleton.mp hs
      subst source
      exact ⟨he, fun _ _ => rfl⟩
  | join left right kept ihl ihr =>
    obtain ⟨a, ha, b, hb, compatible, rfl⟩ := (mem_join _ _).mp member
    obtain ⟨aids, asum, asources⟩ := ihl a ha
    obtain ⟨bids, bsum, bsources⟩ := ihr b hb
    refine ⟨?_, ?_, ?_⟩
    · simp only [merge, List.map_append, aids, bids, owned]
    · simp only [merge, originSum_append, ← asum, ← bsum]
    · intro source hs
      rcases List.mem_append.mp hs with hs | hs
      · obtain ⟨he, hagree⟩ := asources source hs
        refine ⟨he, ?_⟩
        intro v hv
        have fid : source.1 ∈ owned left := by
          rw [← aids]
          exact List.mem_map.mpr ⟨source, hs, rfl⟩
        have vl := (variables_member factors (owned left) v).mpr ⟨source.1, fid, hv⟩
        simpa [merge, vl] using hagree v hv
      · obtain ⟨he, hagree⟩ := bsources source hs
        refine ⟨he, ?_⟩
        intro v hv
        have fid : source.1 ∈ owned right := by
          rw [← bids]
          exact List.mem_map.mpr ⟨source, hs, rfl⟩
        have vr := (variables_member factors (owned right) v).mpr ⟨source.1, fid, hv⟩
        by_cases vl : v ∈ variables factors (owned left)
        · simpa [merge, vl] using (compatible v vl vr).trans (hagree v hv)
        · simpa [merge, vl] using hagree v hv

/-- Retained witnesses satisfy each owned source row and contain no invented sum. -/
theorem checked_witness (factors : Nat → Factor n p m e) (all : List Nat)
    (certificate : Certificate n p m e) (checked : checkRoot factors all certificate = true)
    (row : Row n p m e) (member : row ∈ retained certificate) :
    row.origins.map Prod.fst = owned certificate ∧ row.score = originSum row.origins ∧
      ∀ source, source ∈ row.origins → source.2 ∈ (factors source.1).entries ∧
        Agree (factors source.1).scope row.assignment source.2.assignment := by
  have h : checkCertificate factors all certificate = true := by
    simp only [checkRoot, Bool.and_eq_true] at checked
    exact checked.2.1
  exact full_witness factors certificate row ((checked_plan_refines factors all certificate h).1 row member)

/-- Any compatible choice of original factor rows is reconstructed by the
    unpruned plan. This is completeness from source relations, not an assumed
    global cover or assumed optimum. -/
theorem full_reconstruct (factors : Nat → Factor n p m e) (certificate : Certificate n p m e)
    (assignment : Assignment n) (chosen : Nat → Entry n p m e)
    (present : ∀ id, id ∈ owned certificate → chosen id ∈ (factors id).entries)
    (coherent : ∀ id, id ∈ owned certificate → Agree (factors id).scope assignment (chosen id).assignment) :
    ∃ row, row ∈ fullRows factors certificate ∧
      Agree (variables factors (owned certificate)) row.assignment assignment ∧
      row.origins = (owned certificate).map (fun id => (id, chosen id)) := by
  induction certificate with
  | leaf factor kept =>
    refine ⟨⟨(chosen factor).assignment, (chosen factor).score, [(factor, chosen factor)]⟩,
      List.mem_map.mpr ⟨chosen factor, present factor (by simp [owned]), rfl⟩, ?_, rfl⟩
    intro v hv
    have hv' : v ∈ (factors factor).scope := by simpa [variables, owned] using hv
    exact (coherent factor (by simp [owned]) v hv').symm
  | join left right kept ihl ihr =>
    have pl : ∀ id, id ∈ owned left → chosen id ∈ (factors id).entries :=
      fun id h => present id (List.mem_append_left _ h)
    have pr : ∀ id, id ∈ owned right → chosen id ∈ (factors id).entries :=
      fun id h => present id (List.mem_append_right _ h)
    have cl : ∀ id, id ∈ owned left → Agree (factors id).scope assignment (chosen id).assignment :=
      fun id h => coherent id (List.mem_append_left _ h)
    have cr : ∀ id, id ∈ owned right → Agree (factors id).scope assignment (chosen id).assignment :=
      fun id h => coherent id (List.mem_append_right _ h)
    obtain ⟨a, ha, aa, ao⟩ := ihl pl cl
    obtain ⟨b, hb, ba, bo⟩ := ihr pr cr
    have compatible : Compatible (variables factors (owned left)) (variables factors (owned right)) a b :=
      fun v hl hr => (aa v hl).trans (ba v hr).symm
    refine ⟨merge (variables factors (owned left)) a b,
      (mem_join _ _).mpr ⟨a, ha, b, hb, compatible, rfl⟩, ?_, ?_⟩
    · intro v hv
      have hv' : v ∈ variables factors (owned left) ∨ v ∈ variables factors (owned right) := by
        simpa only [owned, variables_append, List.mem_append] using hv
      by_cases hl : v ∈ variables factors (owned left)
      · simpa [merge, hl] using aa v hl
      · have hr := hv'.resolve_left hl
        simpa [merge, hl] using ba v hr
    · simp only [merge, ao, bo, owned, List.map_append]

/-- A checked root covers every original compatible factor choice. Its retained
    representative is itself a realizable source witness by checked_witness. -/
theorem checked_root_source_cover (factors : Nat → Factor n p m e) (all : List Nat)
    (certificate : Certificate n p m e) (checked : checkRoot factors all certificate = true)
    (assignment : Assignment n) (chosen : Nat → Entry n p m e)
    (present : ∀ id, id ∈ all → chosen id ∈ (factors id).entries)
    (coherent : ∀ id, id ∈ all → Agree (factors id).scope assignment (chosen id).assignment) :
    ∃ row, row ∈ retained certificate ∧
      ObserverLE row.score (originSum ((owned certificate).map (fun id => (id, chosen id)))) := by
  have partition := (checked_factor_partition factors all certificate checked).2
  obtain ⟨original, ho, _, origins⟩ := full_reconstruct factors certificate assignment chosen
    (fun id hi => present id ((partition id).mp hi))
    (fun id hi => coherent id ((partition id).mp hi))
  have sum := (full_witness factors certificate original ho).2.1
  have hc : checkCertificate factors all certificate = true := by
    simp only [checkRoot, Bool.and_eq_true] at checked
    exact checked.2.1
  obtain ⟨row, hr, _, score⟩ := (checked_plan_refines factors all certificate hc).2 original ho
  exact ⟨row, hr, by simpa only [sum, origins] using score⟩

/-- Monotone upper bounds and arbitrary predicates on equality-protected
    channels. Signed prefix contributions are not separately tested for caps. -/
def Feasible (caps : Fin m → Int) (accepts : (Fin e → Int) → Bool) (score : Score p m e) : Prop :=
  (∀ i, score.monotone i ≤ caps i) ∧ accepts score.preserved = true

instance feasibleDecidable (caps : Fin m → Int) (accepts : (Fin e → Int) → Bool)
    (score : Score p m e) : Decidable (Feasible caps accepts score) :=
  inferInstanceAs (Decidable ((∀ i, score.monotone i ≤ caps i) ∧ accepts score.preserved = true))

theorem observer_feasible {a b : Score p m e} (caps : Fin m → Int)
    (accepts : (Fin e → Int) → Bool) (better : ObserverLE a b) (feasible : Feasible caps accepts b) :
    Feasible caps accepts a := by
  refine ⟨fun i => Int.le_trans (better.2.1 i) (feasible.1 i), ?_⟩
  have same : a.preserved = b.preserved := funext better.2.2.1
  simpa only [same] using feasible.2

def Optimal (caps : Fin m → Int) (accepts : (Fin e → Int) → Bool)
    (rows : List (Row n p m e)) (selected : Row n p m e) : Prop :=
  selected ∈ rows ∧ Feasible caps accepts selected.score ∧
    ∀ other, other ∈ rows → Feasible caps accepts other.score →
      (PublicLE other.score selected.score → PublicLE selected.score other.score) ∧
      (other.score.visible = selected.score.visible → selected.score.rank ≤ other.score.rank)

/-- Finite, root-local observer check: public nondomination and least declared
    rank among equal-public-vector feasible rows. -/
def checkChoice (caps : Fin m → Int) (accepts : (Fin e → Int) → Bool)
    (rows : List (Row n p m e)) (selected : Row n p m e) : Bool :=
  decide (selected ∈ rows) && (decide (Feasible caps accepts selected.score) &&
    rows.all (fun other => decide (Feasible caps accepts other.score →
      ((∀ i, other.score.visible i ≤ selected.score.visible i) →
        ∀ i, selected.score.visible i ≤ other.score.visible i) ∧
      (other.score.visible = selected.score.visible → selected.score.rank ≤ other.score.rank))))

theorem checkChoice_iff (caps : Fin m → Int) (accepts : (Fin e → Int) → Bool)
    (rows : List (Row n p m e)) (selected : Row n p m e) :
    checkChoice caps accepts rows selected = true ↔ Optimal caps accepts rows selected := by
  simp only [checkChoice, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, Optimal, PublicLE]

/-- A root-local check yields global feasible public nondomination and the
    least declared rank for that public vector, including all unretained source
    combinations. It does not claim to enumerate all tied candidate identities. -/
theorem checked_choice_global (factors : Nat → Factor n p m e) (all : List Nat)
    (certificate : Certificate n p m e) (checked : checkRoot factors all certificate = true)
    (caps : Fin m → Int) (accepts : (Fin e → Int) → Bool) (selected : Row n p m e)
    (choice : checkChoice caps accepts (retained certificate) selected = true) :
    Optimal caps accepts (fullRows factors certificate) selected := by
  have hc : checkCertificate factors all certificate = true := by
    simp only [checkRoot, Bool.and_eq_true] at checked
    exact checked.2.1
  have refinement := checked_plan_refines factors all certificate hc
  have localChoice := (checkChoice_iff caps accepts _ selected).mp choice
  refine ⟨refinement.1 selected localChoice.1, localChoice.2.1, ?_⟩
  intro other ho feasible
  obtain ⟨kept, hk, _, better⟩ := refinement.2 other ho
  have localOther := localChoice.2.2 kept hk (observer_feasible caps accepts better feasible)
  constructor
  · intro below
    have reverse := localOther.1 (fun i => Int.le_trans (better.1 i) (below i))
    exact fun i => Int.le_trans (reverse i) (better.1 i)
  · intro same
    have below : PublicLE kept.score selected.score := by
      intro i
      simpa only [same] using better.1 i
    have reverse := localOther.1 below
    have tied : kept.score.visible = selected.score.visible :=
      funext (fun i => Int.le_antisymm (below i) (reverse i))
    have keptRank : kept.score.rank ≤ other.score.rank := by
      rcases better.2.2.2 with strict | rank
      · exfalso
        apply strict
        intro i
        simpa only [same] using reverse i
      · exact rank
    exact Int.le_trans (localOther.2 tied) keptRank

private def sampleScore (public hidden fixed tie : Int) : Score 1 1 1 :=
  ⟨fun _ => public, fun _ => hidden, fun _ => fixed, tie⟩

theorem hidden_progress_cannot_erase_public_tie :
    ¬ ObserverLE (sampleScore 0 0 0 1) (sampleScore 0 1 0 0) := by decide

theorem protected_change_rejected :
    ¬ ObserverLE (sampleScore 0 0 1 0) (sampleScore 1 1 0 0) := by decide

/-- An over-cap prefix is not proof that every signed completion is infeasible. -/
theorem signed_suffix_can_restore_feasibility :
    ¬ Feasible (fun _ => 3) (fun _ => true) (sampleScore 0 5 0 0) ∧
    Feasible (fun _ => 3) (fun _ => true)
      (add (sampleScore 0 5 0 0) (sampleScore 0 (-4) 0 0)) := by decide

private def sampleFactors (_ : Nat) : Factor 1 1 1 1 :=
  ⟨[0], [⟨fun _ => 0, sampleScore 0 0 0 0⟩]⟩

private def sampleLeaf : Certificate 1 1 1 1 := .leaf 0 (leafRows sampleFactors 0)

theorem duplicate_factor_rejected :
    checkRoot sampleFactors [0] (.join sampleLeaf sampleLeaf []) = false := by decide

theorem omitted_factor_rejected :
    checkRoot sampleFactors [0, 1] sampleLeaf = false := by decide

private def sampleRow (choice : Nat) (score : Int) : Row 1 1 1 1 :=
  ⟨fun _ => choice, sampleScore score 0 0 0, []⟩

theorem cross_boundary_reduction_rejected :
    checkReduce [0] [sampleRow 0 0] [sampleRow 0 0, sampleRow 1 1] = false := by decide

theorem incompatible_join_empty :
    join [0] [0] [sampleRow 0 0] [sampleRow 1 1] = [] := by decide

end Prlm.FactorPlan
