# Joint decision program: validation and measured scope

Baseline: merged `578aab0bb86667ef5bab2351d87747887dd9befb`, after the completed
HF campaign. The current implementation and source hashes are recorded in
[validation.json](../../results/joint-decision/validation.json). The
[architecture](JOINT-DECISION-PROGRAM.md) explains the composition contracts.
Historical context/frontier/mixture/storage results remain in
[COMPOSITIONAL-VALIDATION.md](COMPOSITIONAL-VALIDATION.md).

## Executable gate

The source-pinned local gate passed **498 tests across 26 interacting evaluator
modules**, including
the shared Runtime, derivatives, Journal and storage, existing policy/context
layers, all four new modules, Actuator, generation, watch integration, original
Pareto optimizer and frozen cascade. It checks that source bytes remain unchanged
throughout the run. See the exact module list, count and command in
[validation.json](../../results/joint-decision/validation.json) and the
[Python gate log](../../results/joint-decision/python-gate.log).

The full repository gate remains `.github/workflows/check.yml`: it discovers
every `test_*.py` script (65 after the archive-compatibility addition), installs its pinned evaluator
dependencies, audits the complete HF archives and original policy certificates,
and runs the cold Lean gate plus historical replay controls. The complete CI
gate is required before merge. The local interpreter gate and complete CI are
distinct records; a local standard-library run does not substitute for the
dependency-heavy empirical archive checks.

A separate supplemental phase passes **13 archive-compatibility controls** and
the full original saved-artifact audit. Its
[receipt](../../results/joint-decision/archive-compatibility.json),
[test log](../../results/joint-decision/archive-compatibility-tests.log) and
[audit result](../../results/joint-decision/archive-compatibility-audit.json)
pin the final wrapper and historical source snapshot. The original 498-test
receipt remains an unchanged record of that earlier phase; its 64-script
inventory does not claim to include the subsequently added archive test.
See [ARCHIVE-REVIEW.md](ARCHIVE-REVIEW.md) for the current scientific closure,
historical source boundary and unchanged negative empirical results.

| New focused suite | Tests | Main independent or adversarial controls |
| --- | ---: | --- |
| `test_joint_decision.py` | 29 | 72 objective comparisons against independently enumerated full policies in 24 multi-stage chance/adversarial models; strict context-first failure; missing/stale model coverage; source substitution; caps; preference reuse; lazy configuration. |
| `test_incremental_factor_policy.py` | 22 | 120 full Cartesian interacting-domain oracles, including signed rational and mixed-direction metrics; separator counterexample; multiplicity; early/middle/late edits; pair-cursor continuation; replay/tamper. |
| `test_factor_cascade.py` | 9 | Full small-archive audit/import, all frozen queries, counterfactual qualification loss, immutable admission pin, incomplete search, source change, definition replacement, cold reconstruction. |
| `test_live_decision.py` | 21 | Recorded pure/rational/integer choices, no resampling, stale alternatives, revocation/ABA, encoding race, exact intent, original child allocation, known/unknown outcomes, malformed source, atomic accounting, retry/replay and overrun. |
| `test_verify_hf_reviewed_cut.py` | 13 | Exact historical source inventory; immutable original verifier and manifest; current scientific source/data rejection; missing-file and symlink rejection; independent audit subprocess; unchanged failed scientific controls. |

These counts do not turn finite test populations into universal proofs. The
production code, independent reference calculations and formal laws have
separately stated scopes.

## Joint context and contingent policy

The strict counterexample first runs the standalone context compiler. It picks
layout A and prunes B under its isolated utility. Joint evaluation correctly
selects B under the context-conditioned downstream loss. A changed formerly
losing model cannot quietly reuse its old applicability premise; explicit
requalification allows it to become the new winner.

The multi-stage oracle independently enumerates original controller trees and
attainable environment outcomes. It does not call production solver recursion,
pruning, metric mapping or objective evaluation. It checks weighted objectives
across chance and adversarial branches, including mixed metric directions.

Negative controls reject direction-reversing metric maps, forged current roots,
same-value replaced source children, invalid context computations and incomplete
case coverage. A zero joint cap performs zero joint envelope compositions. Source
interpreters have their own explicit construction caps. Configuration validates
source definitions without prematurely demanding the expensive source policy
products.

## Mixture geometry cross-check

The extracted shared geometry and selection functions retain the original
`Mixture` behavior. The independent SciPy/HiGHS checker compares **160** original
finite-policy problems with the rational solver, including weighted and
lexicographic objectives and expected constraints. All agree at absolute
objective tolerance `1e-7`; see
[mixture-lp-review.json](../../results/joint-decision/mixture-lp-review.json).

The receipt also records seven basis-cap cases, twelve invalid index/draw
refusals, uniform-index replay and source forgery checks. It pins the exact
source bytes and identifies the numerical solver. This is a numerical
cross-check, separate from exact small-domain oracle tests and from a formal
simplex/linear-program theorem.

## Interacting-factor correctness and maintenance

The factor oracle enumerates all assignments, evaluates all original factors,
rejects incompatible/ineligible assignments and independently constructs the
full frontier. It checks metric vectors, canonical witnesses and equal-vector
assignment counts. No production frontier routine is used by that oracle.

The interaction counterexample shows why the separator is necessary: a unary
shortcut yields cost 50, while the complete interacting optimum is 1. The
overlapping cyclic-factor control retains eight assignments, without multiplying
the shared variables into fictitious choices.

On eight factor leaves, each first/middle/last edit evaluates one leaf and its
three ancestors while preserving the other eleven tree nodes. Preference and
monotone-limit changes use root selection only. Capped joins advance by the
declared number of new row-pair visits and match cold evaluation at every step.
Changed child tables or smaller budgets invalidate the old cursor.

Checked repairs include reference evaluation. Their counters are explicit: in
the small 2→5 continuation, three repair visits and five reference visits are
reported. Trusted derivative mode removes those reference visits only under
that explicit registered implementation obligation.

## Actual audited HF-domain reproduction

Run:

```sh
python harness/measure_factor_cascade.py
```

The command invokes the full original FrozenCascade artifact auditor, then
lowers the original DEV-only independent-sum domain to factor nodes. It uses no
new model calls or judgments. Results are in
[factor-cascade-review.json](../../results/joint-decision/factor-cascade-review.json).

| Observation | Result |
| --- | --- |
| Domain | 7 subject variables, 38 options each, 114,415,582,592 complete routes. |
| Frontier equivalence | All 418 vectors, their canonical assignments and equal-vector counts match the original independent certificate. |
| Initial factor work | 6,048 row-pair visits and 266 source-factor row scans. |
| Original sequential certificate | 21,470 prefix expansions. |
| Frozen matching query | All seven choices remain `strong_only`, with DEV vector `[321237, 24, 9]`. |
| Frozen lower-token queries | Both the 80% and 90% queries remain infeasible at their specified DEV coverage. |
| Query edits | No factor-pair work; selection-only recomputation or reuse. |
| First/middle/last factor edits | 3/4/4 tree evaluations versus 13 cold, with full canonical result equality. |
| Partial root 16→32 | 16 reused and 16 new pairs; checked mode additionally executes 32 reference visits. |

The timing fields are single-process diagnostics, not a repeated production
latency study. Work counts expose different construction strategies; they do not
equate a pair visit with every other cost. Parsing, pruning, whole-state copying,
hashing, memory, and persistence remain outside the pair budget.

Hypothetical metric edits are explicitly marked as modified data, and restore
recovers the recorded-data qualification. The review reproduced and fixed a
specific relabeling bug: editing `expected_sources` alongside changed metrics
could initially make them appear original. Qualification now pins the entire
canonical admitted binding in its Definition; the dedicated regression switches
to a non-frozen preference so the independent frozen-query comparison cannot
hide this bug.

Artifact loading/rechecking is explicit. A current derived view describes the
admitted immutable source snapshot, not unobserved changes to files on disk.
The host's trusted admission boundary is still required: replacing the complete
graph and all of its definition premises is not prevented by an integrity hash.

## Recorded execution through the actual generation interface

Run:

```sh
python harness/joint_decision_examples.py \
  --out results/joint-decision/execution-example.json
```

The [captured example](../../results/joint-decision/execution-example.json) uses
the actual `gpu_gen.LM.generate` batching interface with a deterministic injected
completion. It makes **three interface calls and zero provider calls**.

The declared mixture gives weight `3/5` to the cheap continuation with fixture
loss `10`, and `2/5` to the costly continuation with fixture loss `0`. Expected
fixture loss is `6`. A recorded rational draw `3/10` chooses the cheap witness.
After the first observation, the original cheap child is preserved; a fresh
child solve under the unconditional loss bound would choose the costly child.
The original two-step policy reaches terminal.

A second choice receives unknown completion and retains four generated tokens
of liability. Its context source then changes. A later known completion still
settles the actual charge, enters reconciliation and leaves its path unadvanced.
Final accounting is `spent=3`, `held=0`, `available=13` under capacity `16`.
Choice and intent have the same admitted input generation for all three known
settlements. Replay equality and a fifteen-event Journal storage audit pass.

The fixture's predictive loss/cost values are model declarations, not measured
language-model quality. A driver supplies outcome, model identity and randomness;
this reference does not authenticate those observations or provide a remote
transaction. Context packet changes and selective retry require fresh
qualification instead of inheriting the previous policy's expected claim.

## Formal scope

The cold Lean 4.19 gate passes with warnings treated as errors, no `sorry`/`admit`,
no custom axioms or escape hatches, and inspected theorem axioms. The new
[`FactorPolicy.lean`](../../lean/Prlm/FactorPolicy.lean) adds **15 theorems**:

- Same-separator coverage is reflexive and transitive, with a computable checker.
- Compatible joins preserve coverage and retained-row attainability.
- Boundary projection preserves those properties.
- A pruned prefix can be extended while retaining coverage of processed work.
- Monotone observers respect the coverage order.
- A concrete cross-separator pruning attempt is rejected.

Coverage and attainability are separate: a fictitious better row would satisfy
coverage alone but violates the subset law. The combined refinement statements
retain both obligations.

The theorem model uses signed integer metric vectors and abstract boundary
types. Exact Python rational arithmetic, tie multiplicity, parser correctness,
Runtime invalidation, Journal implementation and empirical judgments remain
outside that formal refinement claim. They are supported here by independent
oracles, negative controls, source pins and the existing transaction tests.
