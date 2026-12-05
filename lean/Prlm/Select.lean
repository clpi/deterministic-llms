/-!
The stacked decoder of tasks/VALUE_AMEND_17.json: structure and selection.

The decoder answers only with an answer that some library member chose on the
problem, picked by any score; the library holds every floor rule. Proved here:

* `decode_mem`: the decoder's answer is always some member's answer;
* `decode_agree`: where every member gives the same answer, the decoder gives
  it too, so the decoder can differ from a member only where members disagree;
* `select_near_best`: a candidate chosen by highest estimated accuracy, when
  every estimate is within `e` of the true accuracy, has true accuracy at least
  the best candidate's minus `2e` (accuracies as counts over the same problems).

How likely the estimates are to be within `e` (Hoeffding with a union bound) is
computed numerically for each row's sizes and reported, not proved here.
-/
namespace Prlm.Select

variable {P A : Type}

/-- The highest-scoring element of a list (the first among ties), if any. -/
def best (s : A → Int) : List A → Option A
  | [] => none
  | a :: l =>
    match best s l with
    | none => some a
    | some b => if s b > s a then some b else some a

theorem best_mem (s : A → Int) : ∀ (l : List A) (a : A), best s l = some a → a ∈ l
  | [], a, h => by simp [best] at h
  | x :: l, a, h => by
    unfold best at h
    cases hb : best s l with
    | none =>
      rw [hb] at h
      simp only [Option.some.injEq] at h
      subst h; exact List.Mem.head _
    | some b =>
      rw [hb] at h
      by_cases hs : s b > s x
      · simp only [hs, if_true, Option.some.injEq] at h
        subst h; exact List.Mem.tail _ (best_mem s l b hb)
      · simp only [hs, if_false, Option.some.injEq] at h
        subst h; exact List.Mem.head _

/-- The decoder: library `f0 :: fs`, a per-problem score over answers. -/
def decode (f0 : P → A) (fs : List (P → A)) (score : P → A → Int) (x : P) : A :=
  match best (score x) ((f0 :: fs).map (fun f => f x)) with
  | some a => a
  | none => f0 x

theorem decode_mem (f0 : P → A) (fs : List (P → A)) (score : P → A → Int) (x : P) :
    ∃ f ∈ f0 :: fs, decode f0 fs score x = f x := by
  unfold decode
  cases h : best (score x) ((f0 :: fs).map (fun f => f x)) with
  | none => exact ⟨f0, List.Mem.head _, rfl⟩
  | some a =>
    have hm := best_mem (score x) _ a h
    rw [List.mem_map] at hm
    obtain ⟨f, hf, hfa⟩ := hm
    exact ⟨f, hf, hfa.symm⟩

theorem decode_agree (f0 : P → A) (fs : List (P → A)) (score : P → A → Int) (x : P) (a : A)
    (h : ∀ f ∈ f0 :: fs, f x = a) : decode f0 fs score x = a := by
  obtain ⟨f, hf, he⟩ := decode_mem f0 fs score x
  rw [he]; exact h f hf

/-- Selection by estimate: `s` has the highest estimate, every estimate is within `e`. -/
theorem select_near_best {K : Type} (acc est : K → Int) (e : Int) (s : K)
    (hs : ∀ j, est j ≤ est s) (he : ∀ j, est j - e ≤ acc j ∧ acc j ≤ est j + e) :
    ∀ j, acc j - 2 * e ≤ acc s := by
  intro j
  have h1 := he j
  have h2 := he s
  have h3 := hs j
  omega

end Prlm.Select
