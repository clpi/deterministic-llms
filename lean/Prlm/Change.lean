/-
  Composition laws for incremental interpretations and local resource promises.
  The evaluator-specific derivative law is a proof obligation, not an automatic
  theorem about arbitrary code. No Python refinement or remote-effect property
  is asserted by this module.
-/
import Std

namespace Prlm.Change

/-- A value representation and the operation that applies one declared change. -/
structure Space (Value : Type) where
  Delta : Type
  apply : Value → Delta → Value

/-- A local derivative must commute with ordinary evaluation on every admitted input. -/
def Exact (a : Space A) (b : Space B) (f : A → B)
    (derivative : A → a.Delta → b.Delta) : Prop :=
  ∀ value change, f (a.apply value change) = b.apply (f value) (derivative value change)

/-- Exact local derivatives compose without a second whole-program correctness premise. -/
theorem compose_exact (a : Space A) (b : Space B) (c : Space C)
    (f : A → B) (g : B → C)
    (df : A → a.Delta → b.Delta) (dg : B → b.Delta → c.Delta)
    (hf : Exact a b f df) (hg : Exact b c g dg) :
    Exact a c (g ∘ f) (fun value change => dg (f value) (df value change)) := by
  intro value change
  change g (f (a.apply value change)) = _
  rw [hf value change]
  exact hg (f value) (df value change)

/-- Replacement is always an available exact change interpretation. -/
def replacement : Space A := ⟨A, fun _ next => next⟩

theorem replacement_exact (a : Space A) (f : A → B) :
    Exact a replacement f (fun value change => f (a.apply value change)) := by
  intro value change
  rfl

/-- The identity computation needs only forward the change itself. -/
theorem identity_exact (a : Space A) : Exact a a id (fun _ change => change) := by
  intro value change
  rfl

/-- Signed bags support both insertion and retraction. Materialized domains can
    impose nonnegative multiplicity separately. -/
abbrev Bag (Row : Type) := Row → Int

def plus (left right : Bag Row) : Bag Row := fun row => left row + right row

/-- Cartesian product multiplicity; an equijoin restricts this by a key predicate. -/
def product (left : Bag A) (right : Bag B) : Bag (A × B) :=
  fun row => left row.1 * right row.2

/-- Simultaneous changes require the cross-term as well as the two old-side terms. -/
theorem product_delta_exact (left dl : Bag A) (right dr : Bag B) :
    product (plus left dl) (plus right dr) =
      plus (product left right)
        (plus (product dl right) (plus (product left dr) (product dl dr))) := by
  funext row
  simp only [product, plus, Int.add_mul, Int.mul_add]
  omega

/-- Filtering a signed bag is linear, including rows withdrawn at this update. -/
def filter (predicate : Row → Bool) (rows : Bag Row) : Bag Row :=
  fun row => if predicate row then rows row else 0

theorem filter_delta_exact (predicate : Row → Bool) (rows changes : Bag Row) :
    filter predicate (plus rows changes) =
      plus (filter predicate rows) (filter predicate changes) := by
  funext row
  simp only [filter, plus]
  split <;> simp_all

/-- A local joint reservation preserves every resource dimension at once. -/
theorem reserve_vector (cap spent held reserve : Resource → Nat)
    (within : ∀ resource, spent resource + held resource ≤ cap resource)
    (fits : ∀ resource, reserve resource ≤ cap resource - spent resource - held resource) :
    ∀ resource, spent resource + (held resource + reserve resource) ≤ cap resource := by
  intro resource
  have h := within resource
  have f := fits resource
  omega

/-- Replacing a held ceiling by an observed charge within that ceiling is sound. -/
theorem settle_vector (cap spent held reserved actual : Resource → Nat)
    (within : ∀ resource, spent resource + held resource ≤ cap resource)
    (held_enough : ∀ resource, reserved resource ≤ held resource)
    (ceiling : ∀ resource, actual resource ≤ reserved resource) :
    ∀ resource, (spent resource + actual resource) +
      (held resource - reserved resource) ≤ cap resource := by
  intro resource
  have h := within resource
  have he := held_enough resource
  have c := ceiling resource
  omega

end Prlm.Change
