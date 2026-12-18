/-
  Checked residual search foundations.

  Binary half-open index boxes give structural domain coverage independently of
  evaluation. Signed integer expression intervals justify local exclusions and
  dominance without an additivity assumption. Objective bounds certify a value,
  not enumeration, tied identities, or correctness of a model's measurements.

  This module does not assert refinement of the Python search implementation,
  its rational arithmetic, persistence, adapters, or scheduling to these models.
-/
import Std

namespace Prlm.Search

structure Span where
  lo : Nat
  hi : Nat
  deriving DecidableEq, Repr

abbrev Box (n : Nat) := Fin n → Span
abbrev Assignment (n : Nat) := Fin n → Nat

def InBox (box : Box n) (point : Assignment n) : Prop :=
  ∀ i, (box i).lo ≤ point i ∧ point i < (box i).hi

def leftBox (box : Box n) (axis : Fin n) (pivot : Nat) : Box n :=
  fun i => if i = axis then ⟨(box i).lo, pivot⟩ else box i

def rightBox (box : Box n) (axis : Fin n) (pivot : Nat) : Box n :=
  fun i => if i = axis then ⟨pivot, (box i).hi⟩ else box i

def ValidSplit (box : Box n) (axis : Fin n) (pivot : Nat) : Prop :=
  (box axis).lo < pivot ∧ pivot < (box axis).hi

/-- A local binary split covers the parent exactly, including every boundary. -/
theorem split_coverage (box : Box n) (axis : Fin n) (pivot : Nat)
    (valid : ValidSplit box axis pivot) (point : Assignment n) :
    InBox box point ↔
      InBox (leftBox box axis pivot) point ∨ InBox (rightBox box axis pivot) point := by
  constructor
  · intro h
    by_cases side : point axis < pivot
    · left
      intro i
      by_cases hi : i = axis
      · subst i; simpa [leftBox] using And.intro (h axis).1 side
      · simpa [leftBox, hi] using h i
    · right
      intro i
      by_cases hi : i = axis
      · subst i
        have hp : pivot ≤ point axis := by omega
        simpa [rightBox] using And.intro hp (h axis).2
      · simpa [rightBox, hi] using h i
  · intro h i
    rcases h with h | h
    · have old := h i
      by_cases hi : i = axis
      · subst i
        simp only [leftBox, if_pos rfl] at old
        exact ⟨old.1, Nat.lt_trans old.2 valid.2⟩
      · simpa [leftBox, hi] using old
    · have old := h i
      by_cases hi : i = axis
      · subst i
        simp only [rightBox, if_pos rfl] at old
        exact ⟨Nat.le_trans (Nat.le_of_lt valid.1) old.1, old.2⟩
      · simpa [rightBox, hi] using old

theorem split_disjoint (box : Box n) (axis : Fin n) (pivot : Nat)
    (point : Assignment n) :
    ¬ (InBox (leftBox box axis pivot) point ∧ InBox (rightBox box axis pivot) point) := by
  intro h
  have hl := h.1 axis
  have hr := h.2 axis
  simp [leftBox] at hl
  simp [rightBox] at hr
  omega

/-- The untrusted producer supplies only the split tree; regions are reconstructed. -/
inductive CutTree (n : Nat) where
  | leaf
  | split (axis : Fin n) (pivot : Nat) (left right : CutTree n)
  deriving Repr

def cutLeaves (box : Box n) : CutTree n → List (Box n)
  | .leaf => [box]
  | .split axis pivot left right =>
    cutLeaves (leftBox box axis pivot) left ++ cutLeaves (rightBox box axis pivot) right

def checkCut (box : Box n) : CutTree n → Bool
  | .leaf => true
  | .split axis pivot left right =>
    decide ((box axis).lo < pivot ∧ pivot < (box axis).hi) &&
      checkCut (leftBox box axis pivot) left && checkCut (rightBox box axis pivot) right

/-- Successful finite local checks derive coverage; counts are not trusted. -/
theorem checked_cut_coverage (tree : CutTree n) (box : Box n)
    (checked : checkCut box tree = true) (point : Assignment n) :
    InBox box point ↔ ∃ leaf, leaf ∈ cutLeaves box tree ∧ InBox leaf point := by
  induction tree generalizing box with
  | leaf => simp [cutLeaves]
  | split axis pivot left right ihl ihr =>
    simp only [checkCut, Bool.and_eq_true, decide_eq_true_eq] at checked
    rw [split_coverage box axis pivot checked.1.1 point,
      ihl _ checked.1.2, ihr _ checked.2]
    simp only [cutLeaves, List.mem_append]
    constructor
    · intro h
      rcases h with ⟨b, hb, hp⟩ | ⟨b, hb, hp⟩
      · exact ⟨b, Or.inl hb, hp⟩
      · exact ⟨b, Or.inr hb, hp⟩
    · rintro ⟨b, hb, hp⟩
      rcases hb with hb | hb
      · exact Or.inl ⟨b, hb, hp⟩
      · exact Or.inr ⟨b, hb, hp⟩

structure Interval where
  lo : Int
  hi : Int
  deriving DecidableEq, Repr

namespace Interval

def Contains (bound : Interval) (value : Int) : Prop := bound.lo ≤ value ∧ value ≤ bound.hi
def exact (value : Int) : Interval := ⟨value, value⟩
def add (a b : Interval) : Interval := ⟨a.lo + b.lo, a.hi + b.hi⟩
def sub (a b : Interval) : Interval := ⟨a.lo - b.hi, a.hi - b.lo⟩
def mul (a b : Interval) : Interval :=
  ⟨min (min (a.lo * b.lo) (a.lo * b.hi)) (min (a.hi * b.lo) (a.hi * b.hi)),
   max (max (a.lo * b.lo) (a.lo * b.hi)) (max (a.hi * b.lo) (a.hi * b.hi))⟩
def minimum (a b : Interval) : Interval := ⟨min a.lo b.lo, min a.hi b.hi⟩
def maximum (a b : Interval) : Interval := ⟨max a.lo b.lo, max a.hi b.hi⟩
def hull (a b : Interval) : Interval := ⟨min a.lo b.lo, max a.hi b.hi⟩

theorem exact_contains (value : Int) : Contains (exact value) value := ⟨Int.le_refl _, Int.le_refl _⟩

theorem add_contains {a b : Interval} {x y : Int}
    (hx : Contains a x) (hy : Contains b y) : Contains (add a b) (x + y) :=
  ⟨Int.add_le_add hx.1 hy.1, Int.add_le_add hx.2 hy.2⟩

theorem sub_contains {a b : Interval} {x y : Int}
    (hx : Contains a x) (hy : Contains b y) : Contains (sub a b) (x - y) := by
  simp only [Contains, sub] at *
  omega

private theorem mul_fixed {lo hi x : Int} (y : Int) (hx : lo ≤ x ∧ x ≤ hi) :
    min (lo * y) (hi * y) ≤ x * y ∧ x * y ≤ max (lo * y) (hi * y) := by
  by_cases hy : 0 ≤ y
  · exact ⟨Int.le_trans (Int.min_le_left ..) (Int.mul_le_mul_of_nonneg_right hx.1 hy),
      Int.le_trans (Int.mul_le_mul_of_nonneg_right hx.2 hy) (Int.le_max_right ..)⟩
  · have hn : y ≤ 0 := by omega
    exact ⟨Int.le_trans (Int.min_le_right ..) (Int.mul_le_mul_of_nonpos_right hx.2 hn),
      Int.le_trans (Int.mul_le_mul_of_nonpos_right hx.1 hn) (Int.le_max_left ..)⟩

/-- All four corners are needed when either input can be negative. -/
theorem mul_contains {a b : Interval} {x y : Int}
    (hx : Contains a x) (hy : Contains b y) : Contains (mul a b) (x * y) := by
  have middle := mul_fixed y hx
  have low := mul_fixed a.lo hy
  have high := mul_fixed a.hi hy
  simp only [Int.mul_comm y, Int.mul_comm b.lo, Int.mul_comm b.hi] at low high
  constructor
  · apply Int.le_trans _ middle.1
    apply Int.le_min.mpr
    exact ⟨Int.le_trans (Int.min_le_left ..) low.1,
      Int.le_trans (Int.min_le_right ..) high.1⟩
  · apply Int.le_trans middle.2
    apply Int.max_le.mpr
    exact ⟨Int.le_trans low.2 (Int.le_max_left ..),
      Int.le_trans high.2 (Int.le_max_right ..)⟩

theorem minimum_contains {a b : Interval} {x y : Int}
    (hx : Contains a x) (hy : Contains b y) : Contains (minimum a b) (min x y) := by
  constructor
  · exact Int.le_min.mpr ⟨Int.le_trans (Int.min_le_left ..) hx.1,
      Int.le_trans (Int.min_le_right ..) hy.1⟩
  · exact Int.le_min.mpr ⟨Int.le_trans (Int.min_le_left ..) hx.2,
      Int.le_trans (Int.min_le_right ..) hy.2⟩

theorem maximum_contains {a b : Interval} {x y : Int}
    (hx : Contains a x) (hy : Contains b y) : Contains (maximum a b) (max x y) := by
  constructor
  · exact Int.max_le.mpr ⟨Int.le_trans hx.1 (Int.le_max_left ..),
      Int.le_trans hy.1 (Int.le_max_right ..)⟩
  · exact Int.max_le.mpr ⟨Int.le_trans hx.2 (Int.le_max_left ..),
      Int.le_trans hy.2 (Int.le_max_right ..)⟩

theorem hull_left {a b : Interval} {x : Int} (hx : Contains a x) : Contains (hull a b) x :=
  ⟨Int.le_trans (Int.min_le_left ..) hx.1, Int.le_trans hx.2 (Int.le_max_left ..)⟩

theorem hull_right {a b : Interval} {x : Int} (hx : Contains b x) : Contains (hull a b) x :=
  ⟨Int.le_trans (Int.min_le_right ..) hx.1, Int.le_trans hx.2 (Int.le_max_right ..)⟩

def includeValues (first : Int) : List Int → Interval
  | [] => exact first
  | value :: rest => hull (exact value) (includeValues first rest)

theorem include_first (first : Int) (rest : List Int) : Contains (includeValues first rest) first := by
  induction rest with
  | nil => exact exact_contains first
  | cons value rest ih => exact hull_right ih

theorem include_member (first : Int) (rest : List Int) {value : Int} (hv : value ∈ rest) :
    Contains (includeValues first rest) value := by
  induction rest with
  | nil => simp at hv
  | cons head rest ih =>
    rcases List.mem_cons.mp hv with rfl | hv
    · exact hull_left (exact_contains value)
    · exact hull_right (ih hv)

/-- Empty regions use a total default; no point membership can justify its use. -/
def ofValues : List Int → Interval
  | [] => exact 0
  | first :: rest => includeValues first rest

theorem values_enclosure (values : List Int) {value : Int} (hv : value ∈ values) :
    Contains (ofValues values) value := by
  cases values with
  | nil => simp at hv
  | cons first rest =>
    rcases List.mem_cons.mp hv with rfl | hv
    · exact include_first value rest
    · exact include_member first rest hv

end Interval

/-- Variables can name assignment coordinates or tracked context observations. -/
inductive Expr (Var : Type) where
  | lit : Int → Expr Var
  | var : Var → Expr Var
  | add : Expr Var → Expr Var → Expr Var
  | sub : Expr Var → Expr Var → Expr Var
  | mul : Expr Var → Expr Var → Expr Var
  | minimum : Expr Var → Expr Var → Expr Var
  | maximum : Expr Var → Expr Var → Expr Var
  | ifLE : Expr Var → Expr Var → Expr Var → Expr Var → Expr Var

def eval (environment : Var → Int) : Expr Var → Int
  | .lit value => value
  | .var name => environment name
  | .add a b => eval environment a + eval environment b
  | .sub a b => eval environment a - eval environment b
  | .mul a b => eval environment a * eval environment b
  | .minimum a b => min (eval environment a) (eval environment b)
  | .maximum a b => max (eval environment a) (eval environment b)
  | .ifLE a b yes no => if eval environment a ≤ eval environment b then eval environment yes else eval environment no

def bounds (environment : Var → Interval) : Expr Var → Interval
  | .lit value => Interval.exact value
  | .var name => environment name
  | .add a b => Interval.add (bounds environment a) (bounds environment b)
  | .sub a b => Interval.sub (bounds environment a) (bounds environment b)
  | .mul a b => Interval.mul (bounds environment a) (bounds environment b)
  | .minimum a b => Interval.minimum (bounds environment a) (bounds environment b)
  | .maximum a b => Interval.maximum (bounds environment a) (bounds environment b)
  | .ifLE a b yes no =>
    if (bounds environment a).hi ≤ (bounds environment b).lo then bounds environment yes
    else if (bounds environment b).hi < (bounds environment a).lo then bounds environment no
    else Interval.hull (bounds environment yes) (bounds environment no)

/-- Concrete syntax-directed enclosure, including nonseparable signed products. -/
theorem expression_enclosure (expression : Expr Var) (values : Var → Int)
    (ranges : Var → Interval) (admitted : ∀ v, Interval.Contains (ranges v) (values v)) :
    Interval.Contains (bounds ranges expression) (eval values expression) := by
  induction expression with
  | lit value => exact Interval.exact_contains value
  | var name => exact admitted name
  | add a b ha hb => exact Interval.add_contains ha hb
  | sub a b ha hb => exact Interval.sub_contains ha hb
  | mul a b ha hb => exact Interval.mul_contains ha hb
  | minimum a b ha hb => exact Interval.minimum_contains ha hb
  | maximum a b ha hb => exact Interval.maximum_contains ha hb
  | ifLE a b yes no ha hb hy hn =>
    simp only [bounds, eval]
    split
    · rename_i h
      have condition : eval values a ≤ eval values b := Int.le_trans ha.2 (Int.le_trans h hb.1)
      simpa [condition] using hy
    · split
      · rename_i h
        have condition : ¬ eval values a ≤ eval values b := by
          have := ha.1; have := hb.2; omega
        simpa [condition] using hn
      · split
        · exact Interval.hull_left hy
        · exact Interval.hull_right hn

/-- Finite factor options are indexed only inside the declared half-open span. -/
def spanValues (factor : Nat → Int) (span : Span) : List Int :=
  (List.range (span.hi - span.lo)).map (fun offset => factor (span.lo + offset))

theorem span_value_member (factor : Nat → Int) (span : Span) (index : Nat)
    (inside : span.lo ≤ index ∧ index < span.hi) : factor index ∈ spanValues factor span := by
  have length : index - span.lo < span.hi - span.lo := by omega
  have reconstruct : span.lo + (index - span.lo) = index := by omega
  apply List.mem_map.mpr
  exact ⟨index - span.lo, List.mem_range.mpr length, by rw [reconstruct]⟩

def factorEnvironment (factors : Fin n → Nat → Int) (context : Query → Int)
    (point : Assignment n) : Sum (Fin n) Query → Int
  | .inl axis => factors axis (point axis)
  | .inr query => context query

def factorRanges (factors : Fin n → Nat → Int) (context : Query → Int)
    (box : Box n) : Sum (Fin n) Query → Interval
  | .inl axis => Interval.ofValues (spanValues (factors axis) (box axis))
  | .inr query => Interval.exact (context query)

/-- Domain membership, finite factor values and exact context reads supply the
    variable enclosure; no metric separability or assumed search answer is used. -/
theorem factor_ranges_enclosure (factors : Fin n → Nat → Int) (context : Query → Int)
    (box : Box n) (point : Assignment n) (inside : InBox box point) :
    ∀ input, Interval.Contains (factorRanges factors context box input)
      (factorEnvironment factors context point input) := by
  intro input
  cases input with
  | inl axis => exact Interval.values_enclosure _ (span_value_member _ _ _ (inside axis))
  | inr query => exact Interval.exact_contains _

theorem box_expression_enclosure (factors : Fin n → Nat → Int) (context : Query → Int)
    (box : Box n) (point : Assignment n) (inside : InBox box point)
    (expression : Expr (Sum (Fin n) Query)) :
    Interval.Contains (bounds (factorRanges factors context box) expression)
      (eval (factorEnvironment factors context point) expression) :=
  expression_enclosure expression _ _ (factor_ranges_enclosure factors context box point inside)

abbrev Point (d : Nat) := Fin d → Int
def Below (a b : Point d) : Prop := ∀ i, a i ≤ b i
def StrictlyBelow (a b : Point d) : Prop := Below a b ∧ ∃ i, a i < b i

/-- Strict bounds preserve all potentially tied metric identities. -/
theorem strict_dominance_from_enclosure (program : Fin d → Expr Var)
    (values : Var → Int) (ranges : Var → Interval)
    (admitted : ∀ v, Interval.Contains (ranges v) (values v)) (witness : Point d)
    (weak : ∀ i, witness i ≤ (bounds ranges (program i)).lo)
    (strict : ∃ i, witness i < (bounds ranges (program i)).lo) :
    StrictlyBelow witness (fun i => eval values (program i)) := by
  refine ⟨fun i => Int.le_trans (weak i) (expression_enclosure (program i) values ranges admitted).1, ?_⟩
  obtain ⟨i, hi⟩ := strict
  exact ⟨i, Int.lt_of_lt_of_le hi (expression_enclosure (program i) values ranges admitted).1⟩

/-- A violated upper constraint excludes every concrete value in the box. -/
theorem exclusion_from_enclosure (constraint : Expr Var) (cap : Int)
    (values : Var → Int) (ranges : Var → Interval)
    (admitted : ∀ v, Interval.Contains (ranges v) (values v))
    (excluded : cap < (bounds ranges constraint).lo) :
    ¬ eval values constraint ≤ cap := by
  have h := (expression_enclosure constraint values ranges admitted).1
  omega

/-- A feasible witness, rather than a possibly unattainable box corner, is required. -/
theorem feasible_dominator_from_enclosure (feasible : Candidate → Prop)
    (program : Fin d → Expr Var) (environment : Candidate → Var → Int)
    (ranges : Var → Interval) (witness candidate : Candidate)
    (realized : feasible witness)
    (admitted : ∀ v, Interval.Contains (ranges v) (environment candidate v))
    (weak : ∀ i, eval (environment witness) (program i) ≤ (bounds ranges (program i)).lo)
    (strict : ∃ i, eval (environment witness) (program i) < (bounds ranges (program i)).lo) :
    ∃ selected, feasible selected ∧ StrictlyBelow
      (fun i => eval (environment selected) (program i))
      (fun i => eval (environment candidate) (program i)) := by
  exact ⟨witness, realized,
    strict_dominance_from_enclosure program (environment candidate) ranges admitted _ weak strict⟩

theorem strict_below_trans {a b c : Point d} (ab : StrictlyBelow a b)
    (bc : StrictlyBelow b c) : StrictlyBelow a c := by
  refine ⟨fun i => Int.le_trans (ab.1 i) (bc.1 i), ?_⟩
  obtain ⟨i, hi⟩ := ab.2
  exact ⟨i, Int.lt_of_lt_of_le hi (bc.1 i)⟩

/-- A concrete finite coupled problem. Constraints are expressions bounded by zero. -/
structure Problem (n d : Nat) (Query : Type) where
  root : Box n
  factors : Fin n → Nat → Int
  context : Query → Int
  metrics : Fin d → Expr (Sum (Fin n) Query)
  constraints : List (Expr (Sum (Fin n) Query))

def pointMetrics (problem : Problem n d Query) (point : Assignment n) : Point d :=
  fun i => eval (factorEnvironment problem.factors problem.context point) (problem.metrics i)

def eligible (problem : Problem n d Query) (point : Assignment n) : Bool :=
  problem.constraints.all (fun expression =>
    decide (eval (factorEnvironment problem.factors problem.context point) expression ≤ 0))

/-- Each closed leaf must exhibit a real exclusion, an evaluated singleton, or
    a feasible root-domain witness strictly below its conservative metric box. -/
def checkLeaf (problem : Problem n d Query) (known : List (Assignment n)) (box : Box n) : Bool :=
  let ranges := factorRanges problem.factors problem.context box
  problem.constraints.any (fun expression => decide (0 < (bounds ranges expression).lo)) ||
  (decide (∀ i, (box i).hi = (box i).lo + 1) &&
    known.any (fun point => decide (∀ i, point i = (box i).lo))) ||
  known.any (fun witness =>
    decide (∀ i, (problem.root i).lo ≤ witness i ∧ witness i < (problem.root i).hi) &&
    eligible problem witness &&
    decide (∀ i, pointMetrics problem witness i ≤ (bounds ranges (problem.metrics i)).lo) &&
    (List.finRange d).any (fun i =>
      decide (pointMetrics problem witness i < (bounds ranges (problem.metrics i)).lo)))

/-- No evaluator result or final optimality assertion is supplied to this checker. -/
theorem checked_leaf_cover (problem : Problem n d Query) (known : List (Assignment n))
    (box : Box n) (point : Assignment n) (checked : checkLeaf problem known box = true)
    (inside : InBox box point) (feasible : eligible problem point = true) :
    point ∈ known ∨ ∃ witness, witness ∈ known ∧ InBox problem.root witness ∧
      eligible problem witness = true ∧ StrictlyBelow (pointMetrics problem witness) (pointMetrics problem point) := by
  simp only [checkLeaf, Bool.or_eq_true, Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq] at checked
  rcases checked with (⟨expression, he, excluded⟩ | ⟨singleton, witness, hw, same⟩) |
    ⟨witness, hw, ⟨⟨inside_witness, feasible_witness⟩, weak⟩, strict⟩
  · have denied := exclusion_from_enclosure expression 0
      (factorEnvironment problem.factors problem.context point)
      (factorRanges problem.factors problem.context box)
      (factor_ranges_enclosure problem.factors problem.context box point inside) excluded
    simp only [eligible, List.all_eq_true, decide_eq_true_eq] at feasible
    exact False.elim (denied (feasible expression he))
  · left
    have equal : point = witness := by
      funext i
      have hp := inside i
      have hs := singleton i
      have hw := same i
      omega
    rw [equal]
    exact hw
  · right
    refine ⟨witness, hw, inside_witness, feasible_witness, ?_⟩
    obtain ⟨i, _, hi⟩ := strict
    exact strict_dominance_from_enclosure problem.metrics _ _
      (factor_ranges_enclosure problem.factors problem.context box point inside) _ weak ⟨i, hi⟩

def checkClosedCut (problem : Problem n d Query) (known : List (Assignment n)) (tree : CutTree n) : Bool :=
  checkCut problem.root tree && (cutLeaves problem.root tree).all (checkLeaf problem known)

/-- Global coverage is a consequence of independently checked local certificates. -/
theorem checked_search_cover (problem : Problem n d Query) (known : List (Assignment n))
    (tree : CutTree n) (checked : checkClosedCut problem known tree = true)
    (point : Assignment n) (inside : InBox problem.root point) (feasible : eligible problem point = true) :
    point ∈ known ∨ ∃ witness, witness ∈ known ∧ InBox problem.root witness ∧
      eligible problem witness = true ∧ StrictlyBelow (pointMetrics problem witness) (pointMetrics problem point) := by
  simp only [checkClosedCut, Bool.and_eq_true, List.all_eq_true] at checked
  obtain ⟨leaf, hl, hp⟩ := (checked_cut_coverage tree problem.root checked.1 point).mp inside
  exact checked_leaf_cover problem known leaf point (checked.2 leaf hl) hp feasible

def Nondominated (problem : Problem n d Query) (point : Assignment n) : Prop :=
  InBox problem.root point ∧ eligible problem point = true ∧
  ∀ other, InBox problem.root other → eligible problem other = true →
    ¬ StrictlyBelow (pointMetrics problem other) (pointMetrics problem point)

def KnownNondominated (problem : Problem n d Query) (known : List (Assignment n))
    (point : Assignment n) : Prop :=
  point ∈ known ∧ InBox problem.root point ∧ eligible problem point = true ∧
  ∀ other, other ∈ known → InBox problem.root other → eligible problem other = true →
    ¬ StrictlyBelow (pointMetrics problem other) (pointMetrics problem point)

/-- Exact candidate frontier, including tied metric identities, from local checks.
    Unvisited strictly dominated regions may remain unenumerated. -/
theorem checked_frontier_exact (problem : Problem n d Query) (known : List (Assignment n))
    (tree : CutTree n) (checked : checkClosedCut problem known tree = true) (point : Assignment n) :
    Nondominated problem point ↔ KnownNondominated problem known point := by
  constructor
  · rintro ⟨inside, feasible, nondominated⟩
    have coverage := checked_search_cover problem known tree checked point inside feasible
    have member : point ∈ known := by
      rcases coverage with member | ⟨witness, _, hi, hf, strict⟩
      · exact member
      · exact False.elim (nondominated witness hi hf strict)
    exact ⟨member, inside, feasible, fun other _ hi hf => nondominated other hi hf⟩
  · rintro ⟨_, inside, feasible, nondominated⟩
    refine ⟨inside, feasible, ?_⟩
    intro other hi hf strict
    rcases checked_search_cover problem known tree checked other hi hf with member |
      ⟨witness, hw, hwi, hwf, dominates⟩
    · exact nondominated other member hi hf strict
    · exact nondominated witness hw hwi hwf (strict_below_trans dominates strict)

/-- Local lower bounds compose over a checked cut without enumerating its points. -/
theorem cut_lower_bound (tree : CutTree n) (box : Box n)
    (checked : checkCut box tree = true) (objective : Assignment n → Int)
    (leafBound : Box n → Int) (lower : Int)
    (local_bound : ∀ leaf, leaf ∈ cutLeaves box tree → ∀ point, InBox leaf point → leafBound leaf ≤ objective point)
    (combined : ∀ leaf, leaf ∈ cutLeaves box tree → lower ≤ leafBound leaf) :
    ∀ point, InBox box point → lower ≤ objective point := by
  intro point hp
  obtain ⟨leaf, hl, hi⟩ := (checked_cut_coverage tree box checked point).mp hp
  exact Int.le_trans (combined leaf hl) (local_bound leaf hl point hi)

/-- The incumbent makes the finite minimum total without a fabricated sentinel. -/
def bestValue (objective : Candidate → Int) (incumbent : Candidate) : List Candidate → Int
  | [] => objective incumbent
  | candidate :: rest => min (objective candidate) (bestValue objective incumbent rest)

theorem bestValue_le_incumbent (objective : Candidate → Int) (incumbent : Candidate)
    (candidates : List Candidate) : bestValue objective incumbent candidates ≤ objective incumbent := by
  induction candidates with
  | nil => exact Int.le_refl _
  | cons candidate rest ih => exact Int.le_trans (Int.min_le_right ..) ih

theorem lower_le_bestValue (objective : Candidate → Int) (incumbent : Candidate)
    (candidates : List Candidate) (lower : Int) (hi : lower ≤ objective incumbent)
    (hc : ∀ candidate, candidate ∈ candidates → lower ≤ objective candidate) :
    lower ≤ bestValue objective incumbent candidates := by
  induction candidates with
  | nil => exact hi
  | cons candidate rest ih =>
    exact Int.le_min.mpr ⟨hc candidate (List.mem_cons_self ..),
      ih (fun x hx => hc x (List.mem_cons_of_mem _ hx))⟩

/-- A finite candidate minimum lies between the checked lower bound and the
    incumbent score. The caller's candidate list determines the feasibility
    scope; neither enumeration nor tied-identity discovery is asserted. -/
theorem selected_value_gap (objective : Candidate → Int) (incumbent : Candidate)
    (candidates : List Candidate) (lower : Int) (incumbent_bound : lower ≤ objective incumbent)
    (candidate_bounds : ∀ x, x ∈ candidates → lower ≤ objective x) :
    lower ≤ bestValue objective incumbent candidates ∧
      bestValue objective incumbent candidates ≤ objective incumbent ∧
      0 ≤ objective incumbent - bestValue objective incumbent candidates ∧
      objective incumbent - bestValue objective incumbent candidates ≤ objective incumbent - lower := by
  have lo := lower_le_bestValue objective incumbent candidates lower incumbent_bound candidate_bounds
  have hi := bestValue_le_incumbent objective incumbent candidates
  omega

/-- Meeting a checked lower bound establishes an optimal value directly. -/
theorem gap_closed_optimal (feasible : Candidate → Prop) (objective : Candidate → Int)
    (incumbent : Candidate) (lower : Int) (realized : feasible incumbent)
    (lower_sound : ∀ x, feasible x → lower ≤ objective x)
    (closed : objective incumbent ≤ lower) :
    feasible incumbent ∧ ∀ x, feasible x → objective incumbent ≤ objective x := by
  exact ⟨realized, fun x hx => Int.le_trans closed (lower_sound x hx)⟩

/-- One deterministic transition consumes one unit of search work. -/
def advance (step : State → State) : Nat → State → State
  | 0, state => state
  | budget + 1, state => advance step budget (step state)

/-- Resumption preserves the actual transition sequence, not just its result type. -/
theorem advance_add (step : State → State) (first second : Nat) (state : State) :
    advance step (first + second) state = advance step second (advance step first state) := by
  induction first generalizing state with
  | zero => simp [advance]
  | succ budget ih =>
    simp only [Nat.succ_add, advance]
    exact ih (step state)

/-- Mixed signs require both cross-corners, not just low*low and high*high. -/
theorem signed_product_example :
    Interval.mul ⟨-2, 3⟩ ⟨-4, 5⟩ = ⟨-12, 15⟩ := by decide

private def lineProblem : Problem 1 1 Unit :=
  { root := fun _ => ⟨0, 4⟩
    factors := fun _ index => (index : Int)
    context := fun _ => 0
    metrics := fun _ => .var (.inl 0)
    constraints := [] }

/-- One evaluated assignment closes a four-assignment domain using a valid bound. -/
theorem checked_cut_prunes_unevaluated :
    checkClosedCut lineProblem [fun _ => 0] (.split 0 1 .leaf .leaf) = true := by decide

theorem checker_rejects_boundary_split :
    checkCut lineProblem.root (.split 0 0 .leaf .leaf) = false ∧
    checkCut lineProblem.root (.split 0 4 .leaf .leaf) = false := by decide

/-- An equal lower bound cannot erase unvisited equal-metric candidate identities. -/
theorem checker_rejects_hidden_ties :
    checkClosedCut { lineProblem with metrics := fun (_ : Fin 1) => .lit 5 }
      [fun _ => 0] (.split 0 1 .leaf .leaf) = false := by decide

theorem checker_rejects_infeasible_dominator :
    checkClosedCut { lineProblem with constraints := [.sub (.lit 1) (.var (.inl 0))] }
      [fun _ => 0] (.split 0 1 .leaf .leaf) = false := by decide

end Prlm.Search
