# PRLM session integration and landing

This integration combines PR #18's joint context-policy optimizer and recorded
execution with PR #19's retained search, reachable contingent compilation,
revalidated witnesses and outcome-specific resource consumption. It also closes
the explicit Journal admission gap for legacy inference observations and exact
policy revisions. The current architecture remains
[REACTIVE-CONTEXT-POLICY.md](../../REACTIVE-CONTEXT-POLICY.md).

The executable qualification record is
[results/integration-land/validation.json](../../results/integration-land/validation.json).
Historical qualification bundles remain unchanged at their original source cuts.

## Why #18 conflicted

Both branches started at the merge of #17,
`578aab0bb86667ef5bab2351d87747887dd9befb`. PR #18 opened at 19:07:32 on
December 6, 2026 (America/Los_Angeles). PR #19 merged at 19:15:02, moving master
to `cb0391e1fff738cb417905259a98aa605e81da47`. The #18 branch remained based on
the earlier commit, with published head
`a026f57c72a7d74ab65b1009a43ca5012a34dbbb`.

Git reported four textual conflicts:

| File | Integration decision |
| --- | --- |
| `README.md` | Retain both joint-decision and retained-search capabilities. |
| `lean/lakefile.lean` | Build both `Prlm.FactorPolicy` and `Prlm.Search`. |
| `lean/check.sh` | Retain both theorem/axiom inventories and all original gates. |
| `.github/workflows/check.yml` | Run every current evaluator script and one converged historical-evidence audit. |

The separate branch checks did not test the combined runtime. Merely removing
these markers would leave the semantic failures below.

## Executable corrections

### Reachable models and original continuations

`Joint.prepare()` now installs the current version-2 reachable contingent
structure before solving. Durable callers admit source/query changes and these
prepared definitions in one Journal event. New reachable successors therefore
have the same semantics in live execution, cold reconstruction and restart.

The recorded Session resolves an original child through both `policies` and
`retained_policies`. A revalidated child can remain part of the selected parent
witness even when another child dominates it locally. Replacing that child
would change the originally selected policy and could invalidate its expected
constraints.

Snapshot authoring returns absent evidence as `None`, while internal evaluator
errors propagate. Admission uses the checked, detached data returned by the
Actuator's ownership validator.

### Actual resource settlement

Modeled resources and physical ledger resources have explicitly recorded units
and bindings. Variable outcome consumption requires usable bindings. Preparation
reserves the bound action ceilings together with the generation ceiling.

A regression fixture has work capacity 10. The first action reserves 8 and
observes a branch consuming 2; its original child can then reserve the remaining
8. An observed charge of 3 cannot justify that same continuation. The framework
records the real charge and enters reconciliation without advancing the cursor.
An uncertain completion retains the full outstanding vector until reconciliation.
Restart and exact retries preserve both accounting and the chosen witness.

The recorded-choice schemas and registered execution guard are version 2. Old
version-1 choices require explicit qualified readmission; they are never silently
reinterpreted. Fixed unmapped resource dimensions remain abstract planning
budgets, and the provider must enforce any external execution/fencing contract.
See [LIVE-DECISION.md](LIVE-DECISION.md).

### Shared observation and policy history

The [Journal bridge](JOURNAL-INFERENCE.md) admits exact legacy observations and
policy revisions into existing Runtime/Journal state. It retains original
legacy hashes and evidence IDs, pins canonicalizer/verifier identities, and
checks current dependency and authority bindings.

A warm replay keeps the original logical policy cost and consumes no new
physical budget. Historical import records previously incurred work without
charging it again. New work uses the existing Actuator's reservation, claim and
atomic settlement. Failed or uncertain persistence retains enough attempt
identity and liability to reconcile the same execution without dispatching it
again. Lazy selective replay checks only the consumed ordered prefix.

Exact policy revisions retain the original independent-additive solver,
certificate verifier, canonical encoding and tied-choice semantics. Current
selection additionally depends on current domain, query and authority. Query
changes reuse the checked frontier; changed domains reuse only valid prefixes.
Historical revisions remain available for explicit rollback. This does not make
arbitrary interacting domains separable.

### One historical evidence boundary

Both historical command names delegate to the reviewed-source adapter. The gate
checks the current 117-file scientific closure and all 14 original campaign
contract/document members, stages exact historical source bytes with current
regular evidence files, and runs the unchanged 469-file original verifier and
all four scorer-bundle checks in isolated processes. It rechecks current
scientific dependencies and contracts after replay.

The original manifest, verifier, results and failed scientific controls remain
unchanged. Ordinary architecture files can evolve without relabeling new code as
the historical experiment. Details and adversarial controls are in
[ARCHIVE-REVIEW.md](ARCHIVE-REVIEW.md).

## Validation contract

| Final local gate | Result |
| --- | --- |
| Complete evaluator inventory | **77/77 scripts passed**, 541.68 seconds; source hashes unchanged before/after. |
| Combined cold Lean build | **19 modules**, 196 axiom checks; warnings treated as errors and original hygiene gate passed. |
| Historical campaign | **117** current scientific files, **14** current campaign contract/documents, **469** original-cut files and **4** scorer bundles verified. |
| Shared Journal example | **1** callback; **2** physical tokens spent; **0** new replay cost; **0** query-only optimization expansions; **11** events and **2** publications audited. |

The landing record binds the full evaluator-script inventory, the source bytes
before and after execution, exact dependency versions, the combined cold Lean
gate, archived evidence audit and replay controls. A changed source cut cannot
be reported as the same qualified run.

Additional independent coverage includes 40 pairs of literal finite models
(80 source models) and 80 pure/mixed joint comparisons. The oracle enumerates
resource-feasible controller trees independently, then solves a one-limit
mixture through exact convex-edge intersections. It includes chance and
adversarial outcomes, two resources, branch-specific settlement, zero probability,
min/max directions, infeasibility and nontrivial randomization.

All 19 Lean modules are built. The gate contains 196 axiom-print commands,
including 15 FactorPolicy and 36 Search theorems; two existing AlgoSearch entries
are intentionally filtered from the displayed log, leaving 194 displayed
results. This is a model-level proof gate. It does not establish refinement of
every Python implementation to Lean.

No new model campaign or paid provider job is needed for this integration.
The retained benchmark results remain historical measurements. Exact finite
optimization, empirical prediction accuracy, current permission and physical
execution enforcement remain distinct obligations.
