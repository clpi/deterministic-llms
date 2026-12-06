import Prlm.Lazy

/-!
A stateful extension of the unpriced prefix rules in `Prlm.Lazy`.

An action advertises a reservation before its callback is evaluated. The
callback returns a new state, an actual charge, and an acceptance decision.
The runner executes only an affordable prefix and stops on acceptance.

The cumulative resource bound assumes each executed callback's actual charge
is at most its advertised reservation. It is not an assumption that the final
run already satisfies the desired budget. Costs are arbitrary natural-number
units; this model proves neither answer correctness nor a statistical risk
bound. The Python implementation is separately tested, not formally refined
to this Lean definition. Side effects outside the returned state and charge
are outside the model.
-/
namespace Prlm.Budget

structure Outcome (State : Type) where
  state : State
  charge : Nat
  accepted : Bool

structure Action (State : Type) where
  id : Nat
  reserve : Nat
  execute : State → Outcome State

structure Receipt where
  id : Nat
  reserve : Nat
  charge : Nat
  accepted : Bool
  deriving DecidableEq

inductive Stop where
  | exhausted
  | budget
  | accepted
  deriving DecidableEq

structure Result (State : Type) where
  state : State
  spent : Nat
  trace : List Receipt
  stop : Stop

def receipt {State : Type} (action : Action State) (outcome : Outcome State) : Receipt :=
  ⟨action.id, action.reserve, outcome.charge, outcome.accepted⟩

/-- Guard the declared reservation before evaluating the callback. -/
def run {State : Type} (budget spent : Nat) (state : State) : List (Action State) → Result State
  | [] => if budget ≤ spent then ⟨state, spent, [], .budget⟩ else ⟨state, spent, [], .exhausted⟩
  | action :: tail =>
    if budget ≤ spent then ⟨state, spent, [], .budget⟩ else
    if spent + action.reserve ≤ budget then
      let outcome := action.execute state
      let entry := receipt action outcome
      if outcome.accepted then
        ⟨outcome.state, spent + outcome.charge, [entry], .accepted⟩
      else
        let rest := run budget (spent + outcome.charge) outcome.state tail
        {rest with trace := entry :: rest.trace}
    else ⟨state, spent, [], .budget⟩
termination_by actions => actions.length

/-- Local action contracts, uniform over states, independent of any run. -/
def Honest {State : Type} (actions : List (Action State)) : Prop :=
  ∀ action ∈ actions, ∀ state, (action.execute state).charge ≤ action.reserve

/-- Each recorded reservation fitted before that action's actual charge. -/
def ReservationsFit (budget : Nat) : Nat → List Receipt → Prop
  | _, [] => True
  | spent, entry :: tail =>
    spent + entry.reserve ≤ budget ∧ ReservationsFit budget (spent + entry.charge) tail

/-- Reservation checks precede every executed action, independent of honesty. -/
theorem run_reservations_fit {State : Type} (budget : Nat) :
    ∀ (actions : List (Action State)) (spent : Nat) (state : State),
      ReservationsFit budget spent (run budget spent state actions).trace
  | [], spent, state => by simp [run]; split <;> simp [ReservationsFit]
  | action :: tail, spent, state => by
    by_cases full : budget ≤ spent
    · simp [run, full, ReservationsFit]
    · by_cases fits : spent + action.reserve ≤ budget
      · by_cases accepted : (action.execute state).accepted = true
        · simp [run, full, fits, accepted, receipt, ReservationsFit]
        · have ih := run_reservations_fit budget tail
            (spent + (action.execute state).charge) (action.execute state).state
          simpa [run, full, fits, accepted, receipt, ReservationsFit] using ih
      · simp [run, full, fits, ReservationsFit]

/-- Every completed run stays within its initial budget under local bounds. -/
theorem run_spent_le {State : Type} (budget : Nat) :
    ∀ (actions : List (Action State)) (spent : Nat) (state : State),
      spent ≤ budget → Honest actions → (run budget spent state actions).spent ≤ budget
  | [], spent, state, hspent, _ => by
    simp [run]
    split <;> exact hspent
  | action :: tail, spent, state, hspent, honest => by
    by_cases full : budget ≤ spent
    · simp [run, full, hspent]
    · by_cases fits : spent + action.reserve ≤ budget
      · have actual := honest action (by simp) state
        have next : spent + (action.execute state).charge ≤ budget := by omega
        have rest : Honest tail := by
          intro a ha s
          exact honest a (by simp [ha]) s
        by_cases accepted : (action.execute state).accepted = true
        · simpa [run, full, fits, accepted] using next
        · simpa [run, full, fits, accepted] using
            run_spent_le budget tail (spent + (action.execute state).charge) (action.execute state).state next rest
      · simpa [run, full, fits] using hspent

/-- The reported spend equals the initial spend plus every recorded charge. -/
theorem run_accounting {State : Type} (budget : Nat) :
    ∀ (actions : List (Action State)) (spent : Nat) (state : State),
      (run budget spent state actions).spent =
        spent + ((run budget spent state actions).trace.map Receipt.charge).sum
  | [], spent, state => by simp [run]; split <;> simp
  | action :: tail, spent, state => by
    by_cases full : budget ≤ spent
    · simp [run, full]
    · by_cases fits : spent + action.reserve ≤ budget
      · by_cases accepted : (action.execute state).accepted = true
        · simp [run, full, fits, accepted, receipt]
        · have ih := run_accounting budget tail (spent + (action.execute state).charge) (action.execute state).state
          simpa [run, full, fits, accepted, receipt, Nat.add_assoc] using ih
      · simp [run, full, fits]

/-- Actual consumption of callbacks is bounded by the supplied action list. -/
theorem run_length_le {State : Type} (budget : Nat) :
    ∀ (actions : List (Action State)) (spent : Nat) (state : State),
      (run budget spent state actions).trace.length ≤ actions.length
  | [], spent, state => by simp [run]; split <;> simp
  | action :: tail, spent, state => by
    by_cases full : budget ≤ spent
    · simp [run, full]
    · by_cases fits : spent + action.reserve ≤ budget
      · by_cases accepted : (action.execute state).accepted = true
        · simp [run, full, fits, accepted]
        · have ih := run_length_le budget tail (spent + (action.execute state).charge) (action.execute state).state
          simpa [run, full, fits, accepted] using Nat.succ_le_succ ih
      · simp [run, full, fits]

/-- The receipts name exactly a prefix, never a cheaper selected subsequence. -/
theorem run_prefix {State : Type} (budget : Nat) :
    ∀ (actions : List (Action State)) (spent : Nat) (state : State),
      (run budget spent state actions).trace.map Receipt.id =
        (actions.take (run budget spent state actions).trace.length).map Action.id
  | [], spent, state => by simp [run]; split <;> simp
  | action :: tail, spent, state => by
    by_cases full : budget ≤ spent
    · simp [run, full]
    · by_cases fits : spent + action.reserve ≤ budget
      · by_cases accepted : (action.execute state).accepted = true
        · simp [run, full, fits, accepted, receipt]
        · have ih := run_prefix budget tail (spent + (action.execute state).charge) (action.execute state).state
          simpa [run, full, fits, accepted, receipt] using congrArg (List.cons action.id) ih
      · simp [run, full, fits]

/-- An unaffordable head is not executed, even if its actual charge were cheap. -/
theorem run_blocked_head {State : Type} (budget spent : Nat) (state : State)
    (action : Action State) (tail : List (Action State))
    (blocked : ¬ spent + action.reserve ≤ budget) :
    run budget spent state (action :: tail) = ⟨state, spent, [], .budget⟩ := by
  by_cases full : budget ≤ spent <;> simp [run, full, blocked]

/-- Once the allowance is exhausted, no supplied callback is evaluated. -/
theorem run_budget_reached {State : Type} (budget spent : Nat) (state : State)
    (actions : List (Action State)) (full : budget ≤ spent) :
    run budget spent state actions = ⟨state, spent, [], .budget⟩ := by
  cases actions <;> simp [run, full]

/-- An accepted outcome consumes exactly one action; no tail callback matters. -/
theorem run_accepted_head {State : Type} (budget spent : Nat) (state : State)
    (action : Action State) (tail : List (Action State))
    (room : spent < budget) (fits : spent + action.reserve ≤ budget)
    (accepted : (action.execute state).accepted = true) :
    run budget spent state (action :: tail) =
      ⟨(action.execute state).state, spent + (action.execute state).charge,
        [receipt action (action.execute state)], .accepted⟩ := by
  have full : ¬ budget ≤ spent := by omega
  simp [run, full, fits, accepted]

/-- Once an executed prefix has accepted or blocked, arbitrary suffixes do not
change its state, charge, receipt trace or stop reason. -/
theorem run_terminal_append {State : Type} (budget : Nat) :
    ∀ (before suffix : List (Action State)) (spent : Nat) (state : State),
      ((run budget spent state before).stop = .accepted ∨
        (run budget spent state before).stop = .budget) →
      run budget spent state (before ++ suffix) = run budget spent state before
  | [], suffix, spent, state, terminal => by
    by_cases full : budget ≤ spent
    · simpa [run, full] using run_budget_reached budget spent state suffix full
    · simp [run, full] at terminal
  | action :: tail, suffix, spent, state, terminal => by
    by_cases full : budget ≤ spent
    · simp [run, full]
    · by_cases fits : spent + action.reserve ≤ budget
      · by_cases accepted : (action.execute state).accepted = true
        · simp [run, full, fits, accepted]
        · have restTerminal :
              (run budget (spent + (action.execute state).charge) (action.execute state).state tail).stop = .accepted ∨
              (run budget (spent + (action.execute state).charge) (action.execute state).state tail).stop = .budget := by
            simpa [run, full, fits, accepted] using terminal
          have ih := run_terminal_append budget tail suffix
            (spent + (action.execute state).charge) (action.execute state).state restTerminal
          simp [run, full, fits, accepted, ih]
      · simp [run, full, fits]

/-- The total newly charged resource fits the remaining initial allowance. -/
theorem run_charge_le_remaining {State : Type} (budget spent : Nat) (state : State)
    (actions : List (Action State)) (hspent : spent ≤ budget) (honest : Honest actions) :
    ((run budget spent state actions).trace.map Receipt.charge).sum ≤ budget - spent := by
  have bound := run_spent_le budget actions spent state hspent honest
  have accounting := run_accounting budget actions spent state
  omega

end Prlm.Budget
