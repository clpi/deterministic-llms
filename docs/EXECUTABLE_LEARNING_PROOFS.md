# Executable learning: proof contract and implementation boundary

## Architectural decision

PRLM retains an executable artifact together with the obligations that qualified
it. A proposed repair must satisfy the current independent checker and every
retained case under the same contract. Observation through `answer`, `observe`,
or `publish` records a checked source cut as another obligation; a known rejection
records a counterexample; unavailable evidence
cannot admit or refute a candidate. The model proposes programs. The application
owns source facts, checker meaning, authority, and publication.

`Work.current()` and direct Runtime demands are read-only inspection: they check
the current answer without adding a regression obligation. Applications that
intend an observation to constrain later repair must use the capture APIs above.

This is an extensible admission interface: an evaluator returns a result, a
separate checker judges it, and a frozen case supplies its observation context.
The present evaluators are bounded exact numeric expressions and relational
DAGs. Relational programs lower into the existing incremental relation operators,
including joins, aggregation, distinctness, absence, and ordered selection. The
interface can accommodate other evaluators; this implementation does not execute
arbitrary software or establish universal task competence. See
[executable_work.py](../harness/executable_work.py),
[executable_program.py](../harness/executable_program.py), and
[executable_relations.py](../harness/executable_relations.py).

The change addresses a specific failure: repairing only the latest answer can
undo previously correct behavior. Keeping obligations gives that failure a
testable exclusion rule. It does not prove that the generator will discover a
useful repair or that retention improves empirical accuracy.

## What Lean proves

[ExecutableLearning.lean](../lean/Prlm/ExecutableLearning.lean) defines an
executable refinement and selection algorithm over arbitrary `Program`, `Case`,
and `Result` types. A case represents one complete frozen context under fixed
evaluator and checker meanings. Its test has type
`Program → Case → Option Bool`: `some true` means known acceptance, `some false`
means known rejection, and `none` means unavailable evaluation evidence.

`observe evaluate check` executes the supplied evaluator and maps an available
result through the separate checker. `observation_accept_iff` proves that an
accepted observation has an actual returned result accepted by that checker.
It does not infer an application's intended semantics from prose.

The algorithm deliberately distinguishes two operations:

- `retain` filters an explicit candidate list, removing candidates with any
  known rejection. Unresolved candidates may remain possible.
- `select` traverses that list and returns its first candidate with positive
  acceptance on every retained obligation. Unresolved candidates cannot qualify.

The supporting lemmas `compatible_iff`, `qualifies_iff`, and `mem_retain` unpack
these concrete definitions. The consequential results are:

| Result | Exact guarantee |
| --- | --- |
| `retain_append` | Filtering by old and new cases equals filtering by the old cases and then the new cases, preserving list order and multiplicities. |
| `rejected_candidate_excluded` | A candidate rejected on a retained case is absent from the filtered pool. |
| `satisfying_candidate_retained` | A candidate already in the pool that satisfies every possible case survives refinement. This assumes its satisfaction and proves preservation, not existence. |
| `select_spec`, `selected_observations` | A returned candidate belongs to the supplied pool and has a positively checked execution result on every retained case. |
| `selected_no_observed_regression` | Selection against old plus new obligations preserves acceptance on every old obligation and establishes acceptance on every new one. |
| `unknown_does_not_eliminate`, `unknown_does_not_qualify` | Missing evidence neither fabricates a refutation nor supports admission. |

These statements concern the supplied checker. A weak, incorrect, or
inappropriately scoped checker yields correspondingly weak conclusions.

## Finite progress, with its quantifiers intact

`checkHistory` executes a history of candidate/case pairs. At every step it
checks that the candidate still belongs to the current pool and that the case
actually rejects it, then computes the next pool with `retain`.
`refutation_strictly_decreases` derives strict decrease from removing a present
candidate. It does not assume a decreasing progress number as an input.

For any history accepted by that checker, `checked_mistake_bound` proves:

\[
|\mathrm{history}| + |\mathrm{remaining\ pool}|
\le |\mathrm{initial\ pool}|.
\]

For a pool with unique candidates, its length is its number of distinct programs.
The theorem also holds with duplicates, counting list entries.
`checked_programs_do_not_repeat` proves that the same rejected program cannot
count as a fresh elimination twice; `checked_exhaustion` proves that a checked
history as long as the initial pool leaves it empty.

This is a bound on checked eliminations from an explicitly supplied finite
family. Python Work does not enumerate such a family: a language model can
propose new programs indefinitely, repeat failures, or produce invalid syntax.
The theorem therefore supplies no bound on model calls, tokens, time, money, or
the discovery of a successful program.

## Dynamic dependencies and trace reuse

`qualification_reuse_by_traces` lifts the existing adaptive-program theorem in
[Incremental.lean](../lean/Prlm/Incremental.lean). If the current observation
function agrees with every query in each previously executed checker trace,
qualification is unchanged. Later queries may depend on earlier answers, so
this includes dynamically chosen dependencies.

The premise requires fully tracked observations and unchanged program/checker
meaning. It does not cover hidden network reads, clocks, mutable closure state,
or an untracked change in authority. The Python API accordingly requires pure
registered checker callbacks whose changing observations use the tracked
reader. Agreement on observed queries is a sufficient reuse condition, not a
claim that all possible dependencies have been discovered.

## Executed counterexamples

The Lean examples demonstrate both the benefit and the limitation. For the task
`answer = input`, constant zero passes input zero and fails input one. Replacing
it with constant one repairs the latest answer and breaks the earlier answer.
Selection against both cases rejects constant one and selects identity.
However, `twoPoint`, which returns its input below two and otherwise zero,
passes both retained examples and fails input two.
`retained_cases_do_not_establish_universality` proves that counterexample
directly in the same module.

[test_executable_learning.py](../harness/test_executable_learning.py) reproduces
the regression through real Work, Journal, and Actuator operations. An invoice
constant `14.5` initially passes; after quantity changes, constant `21.5` repairs
the current result but fails the old input. Retained admission rejects that
repair and accepts the general arithmetic program. Other focused controls cover
later successful observations, publication, restart, contract restoration,
hidden checker context, missing inputs, revoked authority, and recoverable
capacity refusal after paid inference has settled.

## Python correspondence and observed fixes

Work scopes each corpus to the exact task contract, including checker identity
and parameters. Revising the contract selects a separate corpus; restoring the
old contract restores its obligations. A case references a Journal event and
state hash. [Journal.checkout_event](../harness/incremental_journal.py) restores
an integrity-checked historical runtime without moving the current branch.
Admission evaluates a proposed program against those retained cuts. Capacity
exhaustion refuses progress rather than silently forgetting a case. Publication
requires a ready current answer, a retained current obligation, and the existing
Journal compare-and-swap check.

Independent adversarial tests exposed four concrete implementation defects
that were corrected during this change:

1. Capturing an unused absent logical input demanded a missing node. Case
   capture now records presence separately and does not demand absent inputs.
2. Publishing a successful intermediate answer did not retain its source case.
   Publication now observes first and checks that its captured case is retained.
3. Case identity excluded the Work namespace but missed the separately serialized
   inference namespace. Reservation and settlement churn could create duplicate
   obligations. Both protocol prefixes are excluded, while actual tracked
   checker observations remain bound.
4. Admission evaluated a checker against staged active-program facts but retained
   the preceding source snapshot. A checker reading active-program presence
   could accept initially and later falsely refute a general repair. Capture now
   re-observes every non-candidate checker dependency in the frozen runtime and
   refuses any changed observation before recording a case or refutation.
   Direct and transitive mismatches preserve the settled proposal for recovery;
   stable resource-policy observations remain supported.

A separate benchmark review reproduced deadline exhaustion inside the final
program-repair loop being reported as ordinary rejection. The
[benchmark](../harness/executable_relations_benchmark.py) now explicitly records
that interrupted cell, preventing the worker from claiming a complete protocol
when allocated retries were skipped.

These are implementation tests, not a machine-checked refinement of Python into
Lean. The Python runtime, evaluator implementations, registered checker purity,
hashing, persistence, source-cut capture, and external provider truthfulness
remain implementation obligations. The formal model also does not prove that
the public prompt faithfully expresses arbitrary natural-language intent.

## Validation and claim boundary

The cold Lean gate, [lean/check.sh](../lean/check.sh), checked all modules with
Lean 4.19.0. The new module has 25 public theorems; its axiom audit reported only
the standard `propext` and `Quot.sound` dependencies. The initial independent
learning control suite passed all 18 tests, including direct and transitive
staged-context refusal and stable resource observations. These results establish
the stated formal properties and tested protocol behavior, not model proposal
quality.

The separate
[experiment contract](../tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json) defines
fresh model comparisons against direct answers with an exact cache,
synthesize-once programs, and current-only repair, while retaining the handwritten
reference as a cost floor. This document asserts no EVAL outcome, speedup,
novelty priority, or universal superiority. Those conclusions require retained
observations from the declared experiments and must include failed attempts and
incomplete trajectories.
