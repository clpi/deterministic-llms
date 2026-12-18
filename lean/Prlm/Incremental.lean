/-
  Operational foundation for dynamically tracked incremental computations.

  A program can choose later queries from earlier answers. Queries are abstract:
  an adapter may interpret one as a key read, absence test, complete range query,
  current child value, or current evidence identity. The theorem requires equal
  answers for the actually observed trace, not an unchanged entire world.

  The executable Python runtime is tested against cold evaluation, but is not
  refined to this model. A trusted adapter must make every dependency a query,
  revalidate child queries first, and bind the same program implementation.
-/
import Std

namespace Prlm.Incremental

/-- A terminating, pure, adaptive computation. Later queries may depend on values. -/
inductive Program (Query Value Result : Type) where
  | done : Result → Program Query Value Result
  | read : Query → (Value → Program Query Value Result) → Program Query Value Result

/-- Ordinary execution records every read, including dynamically chosen reads. -/
def run (observe : Query → Value) : Program Query Value Result → Result × List (Query × Value)
  | .done result => (result, [])
  | .read query next =>
    let value := observe query
    let rest := run observe (next value)
    (rest.1, (query, value) :: rest.2)

/-- An observational condition on a concrete old trace, without assuming its result. -/
def Agrees (observe : Query → Value) (trace : List (Query × Value)) : Prop :=
  ∀ query value, (query, value) ∈ trace → observe query = value

theorem run_trace_valid (observe : Query → Value) (program : Program Query Value Result) :
    Agrees observe (run observe program).2 := by
  induction program with
  | done result => simp [Agrees, run]
  | read query next ih =>
    intro q v h
    simp only [run, List.mem_cons] at h
    rcases h with h | h
    · cases h
      rfl
    · exact ih (observe query) q v h

/-- Old-trace agreement preserves both the answer and the adaptive execution path. -/
theorem trace_replay_exact (old : Query → Value) (program : Program Query Value Result) :
    ∀ current, Agrees current (run old program).2 →
      run current program = run old program := by
  induction program with
  | done result => intro current _; rfl
  | read query next ih =>
    intro current h
    have first : current query = old query := h query (old query) (by simp [run])
    have tail : Agrees current (run old (next (old query))).2 := by
      intro q v hv
      exact h q v (by simp only [run, List.mem_cons]; exact Or.inr hv)
    simp only [run, first]
    rw [ih (old query) current tail]

/-- The same result follows even when every unobserved part of the world changes. -/
theorem result_reuse_exact (old current : Query → Value)
    (program : Program Query Value Result)
    (h : Agrees current (run old program).2) :
    (run current program).1 = (run old program).1 := by
  rw [trace_replay_exact old program current h]

/-- A finite executable checker over recorded observations. -/
def checkTrace [DecidableEq Value] (current : Query → Value)
    (trace : List (Query × Value)) : Bool :=
  trace.all (fun item => decide (current item.1 = item.2))

theorem checkTrace_sound [DecidableEq Value] (current : Query → Value)
    (trace : List (Query × Value)) (h : checkTrace current trace = true) :
    Agrees current trace := by
  intro q v hv
  simp only [checkTrace, List.all_eq_true, decide_eq_true_eq] at h
  exact h (q, v) hv

theorem checkTrace_complete [DecidableEq Value] (current : Query → Value)
    (trace : List (Query × Value)) (h : Agrees current trace) :
    checkTrace current trace = true := by
  simp only [checkTrace, List.all_eq_true, decide_eq_true_eq]
  intro item hi
  exact h item.1 item.2 hi

/-- Reuse after successful validation; otherwise evaluate the current program. -/
def repair [DecidableEq Value] (old current : Query → Value)
    (program : Program Query Value Result) : Result × List (Query × Value) :=
  let previous := run old program
  if checkTrace current previous.2 then previous else run current program

theorem repair_exact [DecidableEq Value] (old current : Query → Value)
    (program : Program Query Value Result) :
    repair old current program = run current program := by
  simp only [repair]
  split
  · rename_i h
    exact (trace_replay_exact old program current
      (checkTrace_sound current (run old program).2 h)).symm
  · rfl

end Prlm.Incremental
