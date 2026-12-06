/-
  Compositional order for attainable adversarial payoff envelopes.
  Coordinates are oriented to minimization. A policy envelope is a finite list
  of attainable vectors, not a coordinatewise maximum presented as attainable.
  These laws justify preference-independent pruning and monotone limits; they
  do not establish the concrete Python enumerator or its source model.
-/
import Std

namespace Prlm.Frontier

abbrev Point (Axis : Type) := Axis → Int

def Below (a b : Point Axis) : Prop := ∀ i, a i ≤ b i

/-- Every possible payoff on the better side is bounded by an actual payoff
    on the worse side. This is a preorder on envelopes, not vector equality. -/
def Covers (a b : List (Point Axis)) : Prop :=
  ∀ x, x ∈ a → ∃ y, y ∈ b ∧ Below x y

theorem covers_refl (a : List (Point Axis)) : Covers a a := by
  intro x hx
  exact ⟨x, hx, fun _ => Int.le_refl _⟩

theorem covers_trans {a b c : List (Point Axis)}
    (ab : Covers a b) (bc : Covers b c) : Covers a c := by
  intro x hx
  obtain ⟨y, hy, hxy⟩ := ab x hx
  obtain ⟨z, hz, hyz⟩ := bc y hy
  exact ⟨z, hz, fun i => Int.le_trans (hxy i) (hyz i)⟩

def translate (d : Point Axis) (a : List (Point Axis)) : List (Point Axis) :=
  a.map (fun x i => x i + d i)

theorem covers_translate (d : Point Axis) {a b : List (Point Axis)}
    (ab : Covers a b) : Covers (translate d a) (translate d b) := by
  intro x hx
  obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hx
  obtain ⟨v, hv, huv⟩ := ab u hu
  refine ⟨fun i => v i + d i, List.mem_map.mpr ⟨v, hv, rfl⟩, ?_⟩
  exact fun i => Int.add_le_add_right (huv i) (d i)

def scale (n : Nat) (a : List (Point Axis)) : List (Point Axis) :=
  a.map (fun x i => (n : Int) * x i)

theorem covers_scale (n : Nat) {a b : List (Point Axis)}
    (ab : Covers a b) : Covers (scale n a) (scale n b) := by
  intro x hx
  obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hx
  obtain ⟨v, hv, huv⟩ := ab u hu
  refine ⟨fun i => (n : Int) * v i, List.mem_map.mpr ⟨v, hv, rfl⟩, ?_⟩
  exact fun i => Int.mul_le_mul_of_nonneg_left (huv i) (Int.ofNat_nonneg n)

/-- Independent outcome continuations combine by Minkowski addition. -/
def combine (a b : List (Point Axis)) : List (Point Axis) :=
  a.flatMap (fun x => b.map (fun y i => x i + y i))

theorem covers_combine {a b c d : List (Point Axis)}
    (ab : Covers a b) (cd : Covers c d) : Covers (combine a c) (combine b d) := by
  intro x hx
  obtain ⟨u, hu, hx⟩ := List.mem_flatMap.mp hx
  obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hx
  obtain ⟨u', hu', huu⟩ := ab u hu
  obtain ⟨v', hv', hvv⟩ := cd v hv
  refine ⟨fun i => u' i + v' i, ?_, fun i => Int.add_le_add (huu i) (hvv i)⟩
  exact List.mem_flatMap.mpr ⟨u', hu', List.mem_map.mpr ⟨v', hv', rfl⟩⟩

theorem covers_union {a b c d : List (Point Axis)}
    (ab : Covers a b) (cd : Covers c d) : Covers (a ++ c) (b ++ d) := by
  intro x hx
  rcases List.mem_append.mp hx with hx | hx
  · obtain ⟨y, hy, hxy⟩ := ab x hx
    exact ⟨y, List.mem_append.mpr (Or.inl hy), hxy⟩
  · obtain ⟨y, hy, hxy⟩ := cd x hx
    exact ⟨y, List.mem_append.mpr (Or.inr hy), hxy⟩

def score (axes : List Axis) (weight : Axis → Nat) (x : Point Axis) : Int :=
  axes.foldr (fun i rest => (weight i : Int) * x i + rest) 0

theorem score_monotone (axes : List Axis) (weight : Axis → Nat)
    {x y : Point Axis} (xy : Below x y) : score axes weight x ≤ score axes weight y := by
  induction axes with
  | nil => exact Int.le_refl _
  | cons i rest ih =>
    exact Int.add_le_add
      (Int.mul_le_mul_of_nonneg_left (xy i) (Int.ofNat_nonneg (weight i))) ih

/-- A shared lower floor makes the fold total, including an empty envelope.
    For a nonempty envelope whose scores exceed the floor this is its maximum. -/
def upperScore (f : Point Axis → Int) (floor : Int) : List (Point Axis) → Int
  | [] => floor
  | x :: xs => max (f x) (upperScore f floor xs)

theorem member_le_upper (f : Point Axis → Int) (floor : Int)
    {a : List (Point Axis)} {x : Point Axis} (hx : x ∈ a) : f x ≤ upperScore f floor a := by
  induction a with
  | nil => simp at hx
  | cons y ys ih =>
    rcases List.mem_cons.mp hx with rfl | hx
    · exact Int.le_max_left _ _
    · exact Int.le_trans (ih hx) (Int.le_max_right _ _)

theorem floor_le_upper (f : Point Axis → Int) (floor : Int)
    (a : List (Point Axis)) : floor ≤ upperScore f floor a := by
  induction a with
  | nil => exact Int.le_refl _
  | cons x xs ih => exact Int.le_trans ih (Int.le_max_right _ _)

theorem upper_le (f : Point Axis → Int) (floor bound : Int)
    (a : List (Point Axis)) (hf : floor ≤ bound)
    (ha : ∀ x, x ∈ a → f x ≤ bound) : upperScore f floor a ≤ bound := by
  induction a with
  | nil => exact hf
  | cons x xs ih =>
    exact Int.max_le.mpr ⟨ha x (List.mem_cons_self ..),
      ih (fun y hy => ha y (List.mem_cons_of_mem _ hy))⟩

/-- One envelope order licenses every monotone scalar observer at once. -/
theorem covers_upper (f : Point Axis → Int) (floor : Int)
    (monotone : ∀ x y, Below x y → f x ≤ f y)
    {a b : List (Point Axis)} (ab : Covers a b) :
    upperScore f floor a ≤ upperScore f floor b := by
  apply upper_le f floor _ a (floor_le_upper f floor b)
  intro x hx
  obtain ⟨y, hy, hxy⟩ := ab x hx
  exact Int.le_trans (monotone x y hxy) (member_le_upper f floor hy)

theorem covers_weighted (axes : List Axis) (weight : Axis → Nat) (floor : Int)
    {a b : List (Point Axis)} (ab : Covers a b) :
    upperScore (score axes weight) floor a ≤ upperScore (score axes weight) floor b := by
  exact covers_upper _ _ (fun _ _ xy => score_monotone axes weight xy) ab

/-- Exact maximum of a nonempty envelope, including wholly negative scores. -/
def worst (f : Point Axis → Int) (first : Point Axis)
    (rest : List (Point Axis)) : Int := upperScore f (f first) rest

theorem member_le_worst (f : Point Axis → Int) (first : Point Axis)
    (rest : List (Point Axis)) {x : Point Axis} (hx : x ∈ first :: rest) :
    f x ≤ worst f first rest := by
  rcases List.mem_cons.mp hx with rfl | hx
  · exact floor_le_upper f (f x) rest
  · exact member_le_upper f (f first) hx

theorem covers_worst (f : Point Axis → Int)
    (monotone : ∀ x y, Below x y → f x ≤ f y)
    {firstA firstB : Point Axis} {a b : List (Point Axis)}
    (ab : Covers (firstA :: a) (firstB :: b)) :
    worst f firstA a ≤ worst f firstB b := by
  have bounds : ∀ x, x ∈ firstA :: a → f x ≤ worst f firstB b := by
    intro x hx
    obtain ⟨y, hy, hxy⟩ := ab x hx
    exact Int.le_trans (monotone x y hxy) (member_le_worst f firstB b hy)
  exact upper_le f (f firstA) _ a (bounds firstA (List.mem_cons_self ..))
    (fun x hx => bounds x (List.mem_cons_of_mem _ hx))

/-- Monotone hard limits survive exactly the same pruning relation. -/
theorem covers_limits (limit : Point Axis) {a b : List (Point Axis)}
    (ab : Covers a b) (bounded : ∀ y, y ∈ b → Below y limit) :
    ∀ x, x ∈ a → Below x limit := by
  intro x hx
  obtain ⟨y, hy, hxy⟩ := ab x hx
  exact fun i => Int.le_trans (hxy i) (bounded y hy i)

/-- Replacing a worse policy by its cover preserves every current and future
    nonnegative weighted worst-case objective and every oriented upper limit. -/
theorem replacement_preserves_observers (axes : List Axis) (weight : Axis → Nat)
    (limit : Point Axis) {firstA firstB : Point Axis} {a b : List (Point Axis)}
    (ab : Covers (firstA :: a) (firstB :: b))
    (bounded : ∀ y, y ∈ firstB :: b → Below y limit) :
    worst (score axes weight) firstA a ≤ worst (score axes weight) firstB b ∧
      (∀ x, x ∈ firstA :: a → Below x limit) := by
  exact ⟨covers_worst _ (fun _ _ xy => score_monotone axes weight xy) ab,
    covers_limits limit ab bounded⟩

end Prlm.Frontier
