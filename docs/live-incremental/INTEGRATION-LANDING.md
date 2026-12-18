# PRLM session integration and landing

This integration combines PR #18's joint context-policy optimizer and recorded
execution with PR #19's retained search, reachable contingent compilation,
revalidated witnesses and outcome-specific resource consumption. It also closes
the explicit Journal admission gap for legacy inference observations and exact
policy revisions. The current architecture remains
[REACTIVE-CONTEXT-POLICY.md](../../REACTIVE-CONTEXT-POLICY.md).

The PR #18 integration qualification record is
[results/integration-land/validation.json](../../results/integration-land/validation.json).
Historical qualification bundles remain unchanged at their original source cuts.
The post-#20 compiler correction has a separate
[qualification record](../../results/integration-followup/validation.json) for its
changed source cut; the earlier results are not reused as its pass report.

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

The following results belong to the recorded PR #18 integration source cut.

| Recorded PR #18 local gate | Result |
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

That run built all 19 Lean modules. Its gate contained 196 axiom-print commands,
including 15 FactorPolicy and 36 Search theorems; two existing AlgoSearch entries
are intentionally filtered from the displayed log, leaving 194 displayed
results. This is a model-level proof gate. It does not establish refinement of
every Python implementation to Lean.

## Post-#20 short-circuit correction

PR #20 added automatic compilation from the original residual expression
program into scoped factors. Its review identified a concrete mismatch:
lowering every operand of `true OR unused <= 1` eagerly could demand a source
that the original interpreter skips. Missing data could prevent a valid choice;
malformed data could raise an error. Green existing gates did not establish
equivalence for that case.

The corrected specialized view demands a tracked `source_guard` before any
factor. Original constrained programs qualify only when all possible metric and
constraint sources are direct base facts containing exact rationals or singleton
numeric ranges. The guard checks base-fact membership before inspecting values,
so it never speculates by invoking a computed-source callback. Missing, computed,
malformed, null or nonpoint sources, and explicit partial numeric conditionals,
select the original residual strategy before factors run.

Direct fact data can be inspected for qualification even when an original branch
would skip it. Original decision evaluation retains its lazy dependency reads,
uncertainty and required-source errors. Failed qualification does not classify
an assignment as infeasible. Source changes recheck the guard, and admitted
exact facts allow automatic return to factor mode. Both strategies retain the
same search state, Runtime and Journal.

Specialized certificates now include the guard receipt. Independent verification
replays it and requires a qualifying result at the same coherent observation cut
as the factors and root. Callers must verify the returned mode:

```python
import residual_search
import residual_specialization

result = search.optimize()
if result["mode"] == "specialized":
    residual_specialization.verify_certificate(result)
else:
    residual_search.verify_certificate(result["residual"])
```

Compiler-plan and specialized-certificate schemas, and the registered compiled
operations, are version 2. Prior version-1 state requires reconfiguration from
the admitted original program; it is not reinterpreted as a version-2 result.
The public view detects changed compiler/source pins and preserves stored
options when rebuilding. Historical evidence remains attached to its original
source cut. Details are in
[STRUCTURAL-SPECIALIZATION.md](STRUCTURAL-SPECIALIZATION.md).

The Lean `FactorPlan` proofs remain unchanged. They establish laws over total
integer finite factor relations, compatible assignments, scores and checked
reductions. They do not model AST short-circuit behavior, source-read order or
exceptions. This correction repairs the executable compiler-to-factor
correspondence; it does not extend the formal refinement claim.

Two other PR #20 review allegations required no code change. Observer validation
requires nonempty public coordinates and separates them from protected channels,
so `_observer_prune` cannot construct an empty active vector from a valid
observer. `optimize` forwards supplied options to `configure`; calls without
options retain the stored configuration and progress in the shared Runtime.
Explicit reconfiguration can reset its initial pair budget.

The PR #20 [measurement bundle](../../out/structural-search/README.md) records its
own compiler source cut, finite-domain results, timings and work counts. Those
historical measurements remain unchanged. The correction's complete local gate
passed **81/81 evaluator scripts** in **612.98 seconds**, with all **242** recorded
implementation/gate/contract source identities unchanged before and after.
Its **15 new regression tests** cover lazy-source equivalence, skipped computed
callbacks, required-source failures, strategy transitions, six resealed guard
forgeries, direct-root guard replacement, races and durable restart. The unchanged
HF DEV regression still closes the full domain with **266 local rows and 6,048
pair visits**. The historical audit and scoring verification also pass, retaining
the original failed scientific controls. Compressed execution logs and exact
source identities accompany the follow-up qualification record above.

No new model campaign or paid provider job is needed for this integration.
The retained benchmark results remain historical measurements. Exact finite
optimization, empirical prediction accuracy, current permission and physical
execution enforcement remain distinct obligations.
