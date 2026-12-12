/-!
Viability backtracking (tasks/VALUE_AMEND_21.json, log record 5022).

The step search keeps every node it creates. Evidence arrives as an
append-only log; each entry names the nodes it supports (the path from the
root to where it was gathered) and carries an integer contribution per axis.
A node's aggregate on an axis is the sum of the contributions of the entries
that support it, and its viability is an integer dot product of weights with
its axis values. Blame for a completed path picks the first largest drop in
its reexamined step values, and condemns the step's subtree when that drop
reaches a threshold.

Proved here:
* `agg_snoc`, `agg_local`: appending one entry adds its contribution to the
  nodes on its path and leaves every other node unchanged;
* `build_eq`: the table maintained incrementally, entry by entry, equals the
  aggregate recomputed from the whole log;
* `dot_add`, `dot_zero`: viability is linear in the weights, so reweighting
  equals recomputing and a zero weight vector gives zero;
* `wl_snoc`, `wl_grow_le`: the weakest-link criticality of a path is the
  running minimum and never rises as the path grows;
* `best_le`, `best_get`, `best_first`: the blamed index holds a maximum drop
  and every earlier drop is strictly smaller (the first maximum);
* `condemns_mono`: a larger threshold never condemns a path that a smaller
  one spares.

Whether condemning helps is measured, not proved.
-/
namespace Prlm.Viability

/-- One evidence entry: the node ids it supports and its value per axis. -/
structure Entry where
  path : List Nat
  val : Nat → Int

/-- Aggregate of axis `a` at node `n` over the log, recomputed from scratch. -/
def agg : List Entry → Nat → Nat → Int
  | [], _, _ => 0
  | e :: l, n, a => (if n ∈ e.path then e.val a else 0) + agg l n a

theorem agg_snoc (l : List Entry) (e : Entry) (n a : Nat) :
    agg (l ++ [e]) n a = agg l n a + (if n ∈ e.path then e.val a else 0) := by
  induction l with
  | nil => simp [agg]
  | cons x l ih =>
    simp only [List.cons_append, agg, ih]
    omega

theorem agg_local (l : List Entry) (e : Entry) (n a : Nat) (h : n ∉ e.path) :
    agg (l ++ [e]) n a = agg l n a := by
  rw [agg_snoc]
  simp [h]

/-- The incremental update: add one entry's contribution to the nodes on its path. -/
def step (t : Nat → Nat → Int) (e : Entry) : Nat → Nat → Int :=
  fun n a => t n a + (if n ∈ e.path then e.val a else 0)

theorem foldl_step (l : List Entry) (t : Nat → Nat → Int) (n a : Nat) :
    l.foldl step t n a = t n a + agg l n a := by
  induction l generalizing t with
  | nil => simp [agg]
  | cons e l ih =>
    simp only [List.foldl_cons, ih, step, agg]
    omega

/-- The table built entry by entry from an empty one. -/
def build (l : List Entry) : Nat → Nat → Int := l.foldl step (fun _ _ => 0)

theorem build_eq (l : List Entry) (n a : Nat) : build l n a = agg l n a := by
  simp [build, foldl_step]

/-- Integer dot product of weights with axis values. -/
def dot : List Int → List Int → Int
  | w :: ws, x :: xs => w * x + dot ws xs
  | _, _ => 0

theorem dot_add (θ δ x : List Int) (h : θ.length = δ.length) :
    dot (List.zipWith (· + ·) θ δ) x = dot θ x + dot δ x := by
  induction θ generalizing δ x with
  | nil =>
    cases δ with
    | nil => simp [dot]
    | cons d ds => simp at h
  | cons t ts ih =>
    cases δ with
    | nil => simp at h
    | cons d ds =>
      cases x with
      | nil => simp [dot]
      | cons y ys =>
        simp only [List.zipWith_cons_cons, dot]
        rw [ih ds ys (by simpa using h), Int.add_mul]
        omega

theorem dot_zero (n : Nat) (x : List Int) : dot (List.replicate n 0) x = 0 := by
  induction n generalizing x with
  | zero => simp [dot]
  | succ n ih =>
    cases x with
    | nil => simp [List.replicate, dot]
    | cons y ys => simp [List.replicate, dot, ih]

/-- Weakest link: the minimum of the reexamined values along a path, from `c`. -/
def wl (c : Int) (rs : List Int) : Int := rs.foldl min c

theorem wl_snoc (c : Int) (rs : List Int) (r : Int) : wl c (rs ++ [r]) = min (wl c rs) r := by
  simp [wl, List.foldl_append]

theorem wl_grow_le (c : Int) (rs : List Int) (r : Int) : wl c (rs ++ [r]) ≤ wl c rs := by
  rw [wl_snoc]
  exact Int.min_le_left _ _

/-- The first maximum of a list of drops, with its index. -/
def best : List Int → Option (Nat × Int)
  | [] => none
  | d :: ds =>
    match best ds with
    | none => some (0, d)
    | some (i, m) => if m ≤ d then some (0, d) else some (i + 1, m)

theorem best_none : ∀ (ds : List Int), best ds = none → ds = []
  | [], _ => rfl
  | d :: ds, h => by
    simp only [best] at h
    split at h <;> (try split at h) <;> simp at h

theorem best_le : ∀ (ds : List Int) (i : Nat) (m : Int), best ds = some (i, m) → ∀ x ∈ ds, x ≤ m
  | [], _, _, h, _, _ => by simp [best] at h
  | d :: ds, i, m, h, x, hx => by
    simp only [best] at h
    cases hb : best ds with
    | none =>
      rw [hb] at h
      simp at h
      obtain ⟨-, rfl⟩ := h
      cases hx with
      | head => exact Int.le_refl _
      | tail _ hx' =>
        rw [best_none ds hb] at hx'
        cases hx'
    | some p =>
      obtain ⟨j, k⟩ := p
      rw [hb] at h
      have ih := best_le ds j k hb
      by_cases hk : k ≤ d
      · simp [hk] at h
        obtain ⟨-, rfl⟩ := h
        cases hx with
        | head => exact Int.le_refl _
        | tail _ hx' => exact Int.le_trans (ih x hx') hk
      · simp [hk] at h
        obtain ⟨-, rfl⟩ := h
        cases hx with
        | head => exact Int.le_of_lt (Int.not_le.mp hk)
        | tail _ hx' => exact ih x hx'

theorem best_get : ∀ (ds : List Int) (i : Nat) (m : Int), best ds = some (i, m) → ds[i]? = some m
  | [], _, _, h => by simp [best] at h
  | d :: ds, i, m, h => by
    simp only [best] at h
    cases hb : best ds with
    | none =>
      rw [hb] at h
      simp at h
      obtain ⟨rfl, rfl⟩ := h
      rfl
    | some p =>
      obtain ⟨j, k⟩ := p
      rw [hb] at h
      by_cases hk : k ≤ d
      · simp [hk] at h
        obtain ⟨rfl, rfl⟩ := h
        rfl
      · simp [hk] at h
        obtain ⟨rfl, rfl⟩ := h
        simpa using best_get ds j k hb

theorem best_first : ∀ (ds : List Int) (i : Nat) (m : Int), best ds = some (i, m) →
    ∀ j x, j < i → ds[j]? = some x → x < m
  | [], _, _, h => by simp [best] at h
  | d :: ds, i, m, h => by
    intro j x hj hx
    simp only [best] at h
    cases hb : best ds with
    | none =>
      rw [hb] at h
      simp at h
      omega
    | some p =>
      obtain ⟨k, mk⟩ := p
      rw [hb] at h
      by_cases hk : mk ≤ d
      · simp [hk] at h
        omega
      · simp [hk] at h
        obtain ⟨rfl, rfl⟩ := h
        cases j with
        | zero =>
          simp at hx
          subst hx
          exact Int.not_le.mp hk
        | succ j =>
          simp at hx
          exact best_first ds k mk hb j x (by omega) hx

/-- Condemn when the largest drop reaches the threshold `τ`. -/
def condemns (τ : Int) (ds : List Int) : Bool :=
  match best ds with
  | some (_, m) => decide (τ ≤ m)
  | none => false

theorem condemns_mono (τ τ' : Int) (ds : List Int) (h : τ ≤ τ') :
    condemns τ' ds = true → condemns τ ds = true := by
  unfold condemns
  cases best ds with
  | none => simp
  | some p =>
    obtain ⟨_, m⟩ := p
    simp only [decide_eq_true_eq]
    intro h'
    exact Int.le_trans h h'

end Prlm.Viability
