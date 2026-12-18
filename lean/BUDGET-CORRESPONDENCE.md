# Resource bounds for a lazy selective policy

`Prlm/Budget.lean` extends the existing unpriced prefix model in `Prlm/Lazy.lean` with stateful callbacks, declared reservations, actual charges, acceptance, and a finite resource budget. Ten theorems were checked by Lean 4.19.0. The package's cold build, warnings-as-errors check, source hygiene scan, and explicit axiom check all passed; the recorded output is `BUDGET-CHECK.log`.

## What is proved

An action has an identifier, a declared worst-case reservation, and a callback. The callback receives the current state and returns the next state, its actual charge, and an acceptance flag. State may contain the observed answer clusters, vote counts, or another application's accumulated evidence.

The runner checks `spent + reservation ≤ budget` before applying the callback. It then charges the actual amount and releases the unused reservation. It stops when an outcome is accepted, the next action is unaffordable, the budget is exhausted, or the supplied list ends. It never searches later actions for a cheaper alternative.

The central assumption, `Honest actions`, is a local contract: every callback's actual charge is at most its declared reservation, for every input state. The conclusion is derived by induction over the action list. The assumption does not say that the final run already stays within budget.

| Theorem | Checked property |
| --- | --- |
| `run_reservations_fit` | Every recorded action's reservation fitted the remaining budget before its charge. This holds without the honesty assumption. |
| `run_spent_le` | Given an initial spend within budget and honest callbacks, the final cumulative spend is within budget. |
| `run_accounting` | Final spend equals initial spend plus the sum of every recorded actual charge. |
| `run_length_le` | The receipt count is at most the number of supplied actions. |
| `run_prefix` | Receipt identifiers are exactly the identifiers in the consumed prefix of the action list. |
| `run_blocked_head` | An unaffordable first action leaves the state and spend unchanged and produces no receipts, regardless of its actual cost or the later actions. |
| `run_budget_reached` | Reaching the budget prevents every remaining callback from executing. |
| `run_accepted_head` | An affordable accepted action produces exactly one receipt and does not depend on its tail. |
| `run_terminal_append` | Once a supplied prefix accepts or stops for budget, appending any later actions changes neither state, spend, receipts, nor stop reason. |
| `run_charge_le_remaining` | The sum of all newly charged resource is at most the initial remaining allowance. |

These statements concern arbitrary natural-number resource units. They apply to generated tokens, discrete API credits, or another resource when callbacks honestly bound and report that resource. A generated-token bound does not include prompt tokens, wall time, verifier CPU, memory, or account billing unless those are separately included in the declared unit and charges.

## Relationship to the Python implementation

`harness/selective_policy.py` implements a corresponding operational pattern. Its `Action.worst_case_cost` is the reservation, and `Observation.consumed_cost` is the charge. The state update and acceptance test in `decide` can be abstracted together as a Lean callback. Its `max_actions` limit corresponds to supplying a finite prefix of at most that length to the formal runner. The Lean exhausted-list stop does not distinguish natural exhaustion from Python's action-limit stop.

The Python implementation additionally validates positive reservations, unique action/evidence identifiers, and observation shapes. Exceptions charge the entire reservation without adding an answer vote. An observation reporting a charge above its reservation aborts the Python run. The Lean theorem instead assumes honest bounds and describes successful runs; it does not verify those runtime validators or prove what an external API actually billed. Lean permits zero-reservation actions, while Python rejects them. Both stop before starting any action once the budget is reached.

The model treats callbacks as pure functions from state to outcomes. Unreported side effects, iterator-construction effects, network behavior, concurrent effects, and resource use outside the returned charge are outside its scope. Acceptance is an abstract Boolean; no theorem here establishes mathematical correctness, consensus reliability, binomial coverage, or a statistical accuracy guarantee. There is no compiler extraction or formal refinement proof connecting this definition to Python.

## Independent implementation checks

The corresponding Python negative controls passed: 20 tests across `harness/test_selective_policy.py` and `harness/test_selective_math.py`. They include poisoned future traces that raise on premature access; a refused expensive head followed by a cheap later action; immediate acceptance without later reads; exact zero-budget behavior; charged callback failures and rejected overruns; and MATH replay reservations fixed at the original 512-token generation limit even when a future completed trace would be cheaper.

The MATH adapter also tests that answer equivalence uses only already executed generated answers and that the calibrated policy selection is written before any evaluation label reaches the judge. Those information-flow tests are separate from this resource theorem.

The stored exploratory replay in `out/value/math-primary-cpu-selective/` contains 4,500 decisions across 18 fixed policies and two disjoint 125-problem splits. Its standalone `verify_receipts.py` independently recounts every consumed prefix, each source token charge, the caps, decision thresholds, and the selection-event ordering. It does not independently recompute symbolic math judgments. No policy in that replay qualified for its declared 10% calibration-risk target; this formal resource result does not change that empirical outcome.

## Reproduce

The repository's `lean-toolchain` names `lean4-4.19.0`. The recorded check used Lean 4.19.0, release commit `6caaee842e94`. With that toolchain available, run from the repository root:

```bash
cd lean
bash check.sh
```

The gate removes `.lake/build`, rebuilds both the library and executable with warnings as errors, scans for proof escape hatches, and prints dependencies for the named theorems, including all ten in `Prlm.Budget`. The new theorems use only Lean's standard `propext` and, where needed, `Quot.sound`; no custom axioms are introduced.

Run the separate implementation checks from the repository root with:

```bash
cd harness
python3 -m unittest test_selective_policy test_selective_math
```
