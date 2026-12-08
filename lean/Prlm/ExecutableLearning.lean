/-
  Countersample-retaining executable learning.

  Programs, cases, and returned values are arbitrary. A case represents a
  complete frozen observation context under ONE fixed contract/checker meaning.
  A known rejected observation removes a candidate; missing evidence does not.
  Selection requires positive acceptance on every retained obligation.

  The finite mistake bound is for an explicitly supplied finite candidate pool.
  It is not a termination bound for an unrestricted language-model generator.
  The results establish the observed checker obligations, not the truth of an
  arbitrary natural-language specification or correctness on unobserved cases.
  No refinement of the Python implementation is claimed here.
-/
import Prlm.Incremental

namespace Prlm.ExecutableLearning

/-- `none` records unavailable evaluation evidence, not a fabricated failure. -/
abbrev Test (Program Case : Type) := Program → Case → Option Bool

/-- Obtain a test result from actual execution and a separately supplied check. -/
def observe (evaluate : Program → Case → Option Result) (check : Case → Result → Bool) :
    Test Program Case := fun program sample => (evaluate program sample).map (check sample)

theorem observation_accept_iff (evaluate : Program → Case → Option Result)
    (check : Case → Result → Bool) (program : Program) (sample : Case) :
    observe evaluate check program sample = some true ↔
      ∃ result, evaluate program sample = some result ∧ check sample result = true := by
  cases h : evaluate program sample <;> simp [observe, h]

/-- Retention rules out only observed rejection; unresolved candidates may remain. -/
def compatible (test : Test Program Case) (cases : List Case) (program : Program) : Bool :=
  cases.all (fun sample => decide (test program sample ≠ some false))

/-- Admission is stricter than retention: every obligation needs positive evidence. -/
def qualifies (test : Test Program Case) (cases : List Case) (program : Program) : Bool :=
  cases.all (fun sample => decide (test program sample = some true))

def retain (test : Test Program Case) (cases : List Case) (pool : List Program) : List Program :=
  pool.filter (compatible test cases)

/-- The concrete candidate selection algorithm, preserving the pool's order. -/
def select (test : Test Program Case) (cases : List Case) : List Program → Option Program
  | [] => none
  | program :: rest => if qualifies test cases program then some program else select test cases rest

theorem compatible_iff (test : Test Program Case) (cases : List Case) (program : Program) :
    compatible test cases program = true ↔
      ∀ sample, sample ∈ cases → test program sample ≠ some false := by
  simp [compatible, List.all_eq_true]

theorem qualifies_iff (test : Test Program Case) (cases : List Case) (program : Program) :
    qualifies test cases program = true ↔
      ∀ sample, sample ∈ cases → test program sample = some true := by
  simp [qualifies, List.all_eq_true]

theorem mem_retain (test : Test Program Case) (cases : List Case) (pool : List Program)
    (program : Program) :
    program ∈ retain test cases pool ↔ program ∈ pool ∧
      ∀ sample, sample ∈ cases → test program sample ≠ some false := by
  simp [retain, List.mem_filter, compatible_iff]

theorem compatible_append (test : Test Program Case) (before after : List Case)
    (program : Program) :
    compatible test (before ++ after) program =
      (compatible test before program && compatible test after program) := by
  simp [compatible, List.all_append]

/-- Refinement is exactly intersection with new obligations, including ordering
    and multiplicities; it cannot silently replace the previous obligations. -/
theorem retain_append (test : Test Program Case) (before after : List Case) (pool : List Program) :
    retain test (before ++ after) pool = retain test after (retain test before pool) := by
  induction pool with
  | nil => rfl
  | cons program rest ih =>
    cases hbefore : compatible test before program <;>
      cases hafter : compatible test after program <;>
      simp_all [retain, compatible_append]

theorem rejected_candidate_excluded (test : Test Program Case) (cases : List Case)
    (pool : List Program) (program : Program) (sample : Case)
    (present : sample ∈ cases) (rejected : test program sample = some false) :
    program ∉ retain test cases pool := by
  intro member
  exact (mem_retain test cases pool program).mp member |>.2 sample present rejected

/-- This is a preservation statement, not a proof that a satisfying candidate exists. -/
theorem satisfying_candidate_retained (test : Test Program Case) (cases : List Case)
    (pool : List Program) (program : Program) (present : program ∈ pool)
    (satisfies : ∀ sample, test program sample = some true) :
    program ∈ retain test cases pool := by
  apply (mem_retain test cases pool program).mpr
  exact ⟨present, fun sample _ => by simp [satisfies sample]⟩

theorem select_spec (test : Test Program Case) (cases : List Case) (pool : List Program)
    (program : Program) (selected : select test cases pool = some program) :
    program ∈ pool ∧ ∀ sample, sample ∈ cases → test program sample = some true := by
  induction pool with
  | nil => simp [select] at selected
  | cons first rest ih =>
    by_cases accepts : qualifies test cases first = true
    · simp [select, accepts] at selected
      subst program
      exact ⟨by simp, (qualifies_iff test cases first).mp accepts⟩
    · simp [select, accepts] at selected
      have later := ih selected
      exact ⟨by simp [later.1], later.2⟩

/-- A repair selected using old and new obligations cannot regress an old case. -/
theorem selected_no_observed_regression (test : Test Program Case) (before after : List Case)
    (pool : List Program) (program : Program)
    (selected : select test (before ++ after) pool = some program) :
    (∀ sample, sample ∈ before → test program sample = some true) ∧
      (∀ sample, sample ∈ after → test program sample = some true) := by
  have accepted := (select_spec test (before ++ after) pool program selected).2
  exact ⟨fun sample member => accepted sample (List.mem_append_left _ member),
    fun sample member => accepted sample (List.mem_append_right _ member)⟩

/-- The selected artifact really has an execution result accepted by the checker
    at every retained case; a missing result cannot satisfy this conclusion. -/
theorem selected_observations (evaluate : Program → Case → Option Result)
    (check : Case → Result → Bool) (cases : List Case) (pool : List Program)
    (program : Program) (selected : select (observe evaluate check) cases pool = some program) :
    ∀ sample, sample ∈ cases →
      ∃ result, evaluate program sample = some result ∧ check sample result = true := by
  intro sample member
  exact (observation_accept_iff evaluate check program sample).mp
    ((select_spec (observe evaluate check) cases pool program selected).2 sample member)

theorem unknown_does_not_eliminate (program : Program) (sample : Case) :
    retain (fun (_ : Program) (_ : Case) => none) [sample] [program] = [program] := by
  simp [retain, compatible]

theorem unknown_does_not_qualify (program : Program) (sample : Case) :
    select (fun (_ : Program) (_ : Case) => none) [sample] [program] = none := by
  simp [select, qualifies]

private theorem filter_length_le (predicate : α → Bool) (pool : List α) :
    (pool.filter predicate).length ≤ pool.length := by
  induction pool with
  | nil => simp
  | cons first rest ih =>
    cases h : predicate first <;> simp_all
    omega

private theorem filter_length_lt_of_removed (predicate : α → Bool) (pool : List α)
    (candidate : α) (present : candidate ∈ pool) (removed : predicate candidate = false) :
    (pool.filter predicate).length < pool.length := by
  induction pool with
  | nil => simp at present
  | cons first rest ih =>
    rcases List.mem_cons.mp present with same | later
    · subst first
      have bounded := filter_length_le predicate rest
      simp [removed]
      omega
    · have strict : (rest.filter predicate).length < rest.length := ih later
      cases h : predicate first with
      | false =>
        have form : (first :: rest).filter predicate = rest.filter predicate := by simp [h]
        rw [form, List.length_cons]
        omega
      | true =>
        have form : (first :: rest).filter predicate = first :: rest.filter predicate := by simp [h]
        rw [form, List.length_cons, List.length_cons]
        omega

/-- One actual refutation strictly shrinks the concrete finite pool. No assumed
    numeric progress certificate or assumed output correctness is needed. -/
theorem refutation_strictly_decreases (test : Test Program Case) (pool : List Program)
    (program : Program) (sample : Case) (present : program ∈ pool)
    (rejected : test program sample = some false) :
    (retain test [sample] pool).length < pool.length := by
  apply filter_length_lt_of_removed (compatible test [sample]) pool program present
  simp [compatible, rejected]

/-- A producer supplies refuted candidate/case pairs. The checker verifies each
    candidate's continued membership and its actual known rejection. -/
def checkHistory [DecidableEq Program] (test : Test Program Case) :
    List Program → List (Program × Case) → Bool
  | _, [] => true
  | pool, (program, sample) :: rest =>
    decide (program ∈ pool) && decide (test program sample = some false) &&
      checkHistory test (retain test [sample] pool) rest

def remaining (test : Test Program Case) : List Program → List (Program × Case) → List Program
  | pool, [] => pool
  | pool, (_, sample) :: rest => remaining test (retain test [sample] pool) rest

/-- Checked rejection records pay for themselves by removing a candidate.
    For a pool without duplicates, the bound is its number of distinct programs.
    The theorem also holds for pools with duplicates, counting list entries. -/
theorem checked_mistake_bound [DecidableEq Program] (test : Test Program Case)
    (history : List (Program × Case)) (pool : List Program)
    (checked : checkHistory test pool history = true) :
    history.length + (remaining test pool history).length ≤ pool.length := by
  induction history generalizing pool with
  | nil => simp [remaining]
  | cons item rest ih =>
    rcases item with ⟨program, sample⟩
    simp only [checkHistory, Bool.and_eq_true, decide_eq_true_eq] at checked
    have decrease := refutation_strictly_decreases test pool program sample checked.1.1 checked.1.2
    have later := ih (retain test [sample] pool) checked.2
    simp only [List.length_cons, remaining]
    omega

theorem checked_refutation_count [DecidableEq Program] (test : Test Program Case)
    (history : List (Program × Case)) (pool : List Program)
    (checked : checkHistory test pool history = true) : history.length ≤ pool.length := by
  have bounded := checked_mistake_bound test history pool checked
  omega

/-- Every record in a checked history names a candidate in the original pool;
    refinement never introduces a foreign candidate. -/
theorem checked_history_members [DecidableEq Program] (test : Test Program Case)
    (history : List (Program × Case)) (pool : List Program)
    (checked : checkHistory test pool history = true) :
    ∀ item, item ∈ history → item.1 ∈ pool := by
  induction history generalizing pool with
  | nil => simp
  | cons first rest ih =>
    rcases first with ⟨program, sample⟩
    simp only [checkHistory, Bool.and_eq_true, decide_eq_true_eq] at checked
    intro item member
    rcases List.mem_cons.mp member with same | later
    · subst item
      exact checked.1.1
    · have retained := ih (retain test [sample] pool) checked.2 item later
      exact ((mem_retain test [sample] pool item.1).mp retained).1

/-- A failed program cannot be charged as a fresh refutation again in a checked
    history: it was removed by its first known counterexample. -/
theorem checked_programs_do_not_repeat [DecidableEq Program] (test : Test Program Case)
    (history : List (Program × Case)) (pool : List Program)
    (checked : checkHistory test pool history = true) : (history.map Prod.fst).Nodup := by
  induction history generalizing pool with
  | nil => simp
  | cons first rest ih =>
    rcases first with ⟨program, sample⟩
    simp only [checkHistory, Bool.and_eq_true, decide_eq_true_eq] at checked
    simp only [List.map_cons, List.nodup_cons]
    constructor
    · intro member
      obtain ⟨item, present, same⟩ := List.mem_map.mp member
      have retained := checked_history_members test rest (retain test [sample] pool) checked.2 item present
      rw [same] at retained
      exact rejected_candidate_excluded test [sample] pool program sample (by simp) checked.1.2 retained
    · exact ih (retain test [sample] pool) checked.2

theorem checked_exhaustion [DecidableEq Program] (test : Test Program Case)
    (history : List (Program × Case)) (pool : List Program)
    (checked : checkHistory test pool history = true) (full : history.length = pool.length) :
    remaining test pool history = [] := by
  have bounded := checked_mistake_bound test history pool checked
  have empty : (remaining test pool history).length = 0 := by omega
  exact List.length_eq_zero_iff.mp empty

/-- The trace law already proved for adaptive programs lifts to qualification.
    Cases may observe different dependencies and choose later reads adaptively. -/
def trackedTest (observeWorld : Query → Value)
    (checker : Program → Case → Prlm.Incremental.Program Query Value (Option Bool)) :
    Test Program Case := fun program sample =>
      (Prlm.Incremental.run observeWorld (checker program sample)).1

theorem qualification_reuse_by_traces (old current : Query → Value)
    (checker : Program → Case → Prlm.Incremental.Program Query Value (Option Bool))
    (cases : List Case) (program : Program)
    (agrees : ∀ sample, sample ∈ cases → Prlm.Incremental.Agrees current
      (Prlm.Incremental.run old (checker program sample)).2) :
    qualifies (trackedTest current checker) cases program =
      qualifies (trackedTest old checker) cases program := by
  induction cases with
  | nil => rfl
  | cons sample rest ih =>
    have first := Prlm.Incremental.result_reuse_exact old current (checker program sample)
      (agrees sample (by simp))
    have later := ih (fun other member => agrees other (by simp [member]))
    simpa [qualifies, trackedTest, first] using
      congrArg (fun tail => decide ((Prlm.Incremental.run old (checker program sample)).1 = some true) && tail) later

private inductive Toy where
  | zero | one | identity | twoPoint
  deriving DecidableEq, Repr

private def toyRun (program : Toy) (input : Nat) : Nat :=
  match program with
  | .zero => 0
  | .one => 1
  | .identity => input
  | .twoPoint => if input < 2 then input else 0

private def toyTest (program : Toy) (input : Nat) : Option Bool :=
  some (decide (toyRun program input = input))

/-- A successful repair at the new point can undo an earlier successful answer. -/
theorem current_point_only_repair_regresses :
    toyTest .zero 0 = some true ∧ toyTest .zero 1 = some false ∧
      toyTest .one 1 = some true ∧ toyTest .one 0 = some false := by decide

theorem retained_cases_select_general_repair :
    select toyTest [0, 1] [.one, .identity] = some .identity := by decide

/-- Retaining observed obligations is not a universal correctness certificate. -/
theorem retained_cases_do_not_establish_universality :
    qualifies toyTest [0, 1] .twoPoint = true ∧ toyTest .twoPoint 2 = some false := by decide

theorem repeated_refutation_rejected :
    checkHistory toyTest [.zero, .one, .identity] [(.zero, 1), (.zero, 2)] = false := by decide

theorem finite_refinement_preserves_general_candidate :
    checkHistory toyTest [.zero, .one, .identity] [(.zero, 1), (.one, 0)] = true ∧
      remaining toyTest [.zero, .one, .identity] [(.zero, 1), (.one, 0)] = [.identity] := by decide

end Prlm.ExecutableLearning
