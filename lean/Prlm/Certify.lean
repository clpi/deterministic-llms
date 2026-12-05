/-!
The certified-override decoder (tasks/VALUE_AMEND_14.json).

A base rule picks an answer. A certificate marks some answers as checked by two
independent means (an executed program and an exactly checked chain of
thought). The decoder keeps the base answer unless the base answer is not
certified and some other answer is, in which case it picks a certified answer.

Proved here, for any base rule, certificate and picking function:
* `override_only_if`: the decoder departs from the base only when the base
  answer is uncertified and the decoder's answer is certified;
* `no_cert_eq_base`: with no certified answer the decoder is the base;
* `cert_base_eq_base`: with a certified base answer the decoder is the base;
* `gain_eq`: over any list of problems, the decoder's correct count plus the
  overrides that were wrong equals the base's correct count plus the
  overrides that were right, so every loss against the base is a wrong
  override and every gain a right one.

Accuracy is measured, not proved: without an oracle, no rule can exclude a
wrong override.
-/
namespace Prlm.Certify

variable {P A : Type}

/-- The decoder: `base` answer, `cert` the certificate, `pick` a certified
answer if any. -/
def decode (base : P → A) (cert : P → A → Bool) (pick : P → Option A) (x : P) : A :=
  if cert x (base x) then base x
  else match pick x with
    | some a => if cert x a then a else base x
    | none => base x

theorem cert_base_eq_base (base : P → A) (cert : P → A → Bool) (pick : P → Option A) (x : P)
    (h : cert x (base x) = true) : decode base cert pick x = base x := by
  simp [decode, h]

theorem no_cert_eq_base (base : P → A) (cert : P → A → Bool) (pick : P → Option A) (x : P)
    (h : ∀ a, cert x a = false) : decode base cert pick x = base x := by
  unfold decode
  rw [h (base x)]
  cases pick x with
  | none => rfl
  | some a => simp [h a]

theorem override_only_if (base : P → A) (cert : P → A → Bool) (pick : P → Option A) (x : P)
    (h : decode base cert pick x ≠ base x) :
    cert x (base x) = false ∧ cert x (decode base cert pick x) = true := by
  unfold decode at *
  by_cases hb : cert x (base x) = true
  · simp [hb] at h
  · have hb' : cert x (base x) = false := by simpa using hb
    simp only [hb', Bool.false_eq_true, if_false] at h ⊢
    cases hp : pick x with
    | none => simp [hp] at h
    | some a =>
      simp only [hp] at h ⊢
      by_cases ha : cert x a = true
      · simp [ha]
      · simp [ha] at h

/-- Correct counts over a list of problems, with `ok x a` the gold check. -/
def correct (ok : P → A → Bool) (f : P → A) (xs : List P) : Nat :=
  (xs.filter (fun x => ok x (f x))).length

/-- Overrides (decoder differs from base) whose answer is right, and wrong. -/
def rightOverrides (ok : P → A → Bool) (f g : P → A) [DecidableEq A] (xs : List P) : Nat :=
  (xs.filter (fun x => !decide (f x = g x) && ok x (f x) && !ok x (g x))).length

def wrongOverrides (ok : P → A → Bool) (f g : P → A) [DecidableEq A] (xs : List P) : Nat :=
  (xs.filter (fun x => !decide (f x = g x) && !ok x (f x) && ok x (g x))).length

/-- gain_eq, for any two rules f (decoder) and g (base): f's correct count plus
the problems where f is wrong and g right equals g's correct count plus the
problems where f is right and g wrong. -/
theorem gain_eq [DecidableEq A] (ok : P → A → Bool) (f g : P → A) :
    ∀ xs : List P, correct ok f xs + wrongOverrides ok f g xs = correct ok g xs + rightOverrides ok f g xs
  | [] => rfl
  | x :: xs => by
    have ih := gain_eq ok f g xs
    unfold correct wrongOverrides rightOverrides at *
    by_cases he : f x = g x
    · cases hg : ok x (g x) <;> simp [List.filter_cons, he, hg] <;> omega
    · cases hf : ok x (f x) <;> cases hg : ok x (g x) <;>
        simp [List.filter_cons, he, hf, hg] <;> omega

/-- The certified decoder's gain over its base is exactly right overrides
minus wrong overrides, and every override is certified with an uncertified base. -/
theorem decode_gain [DecidableEq A] (ok : P → A → Bool) (base : P → A) (cert : P → A → Bool)
    (pick : P → Option A) (xs : List P) :
    correct ok (decode base cert pick) xs + wrongOverrides ok (decode base cert pick) base xs
      = correct ok base xs + rightOverrides ok (decode base cert pick) base xs :=
  gain_eq ok _ _ xs

end Prlm.Certify
