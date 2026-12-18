# General live computation and coupled policy runtime

**Current extension:** [REACTIVE-CONTEXT-POLICY.md](../../REACTIVE-CONTEXT-POLICY.md)
adds live source/evidence semantics, general subscriptions, algebraic repair,
contingent information-state policies and local resource/effect feedback over
this same runtime. This document records the underlying dynamic evaluator and
finite coupled-policy layer; subsequent capabilities and boundaries are described
in that integrated architecture.

The subsequent [compositional gate](COMPOSITIONAL-VALIDATION.md) adds maintained
context selection, contingent frontiers/mixtures and bound generation over these
same primitives. [JOURNAL-STORAGE.md](JOURNAL-STORAGE.md) supersedes this baseline's
full-snapshot physical persistence with checked deltas/checkpoints; public state
identities and replay semantics remain unchanged.

This document supersedes the **bounded-reference-only implementation status**
of the initial live incremental design. The production architecture in
[`LIVE-INCREMENTAL.md`](../../LIVE-INCREMENTAL.md) still supplies the wider
authority, resource, model and effect contracts. This change implements a
domain-independent computation substrate, coupled policy synthesis, durable
event replay, local publication checks, and PRLM adapters.

Baseline: `clpi/deterministic-llms@15daea1fad687416ad9db96ad1fc5af155d2dc80`.
The independent PRLM continuation has additional static dependency caches and
an additive policy optimizer. Those remain separately identified implementations;
this change does not silently claim or replace that continuation.

## 1. Stronger architectural decision

**Context is the maintained state of a computation. Policy is computation over
that state. Both use the same change propagation, observation, identity, and
evidence protocol.**

A fact table, retrieval query, compiler analysis, result aggregator, policy
predicate, finite optimization objective, and qualification condition can all be
ordinary registered computations. They can return arbitrary finite JSON values
and select later reads from earlier results. There is no fixed Boolean atom
universe, fixed application schema, or independent-additive assumption in this
runtime.

The small positive Horn engine remains useful as a specialized fixed-point
solver. It is now an adapter inside the broader evaluator rather than the
definition of the entire context engine.

| Previous implemented scope | Implemented strengthening |
|---|---|
| Positive grounded Horn facts | Arbitrary registered deterministic computations over tracked observations. |
| Explicit rule incidence | Dependency discovery during actual execution, including branch changes. |
| Whole-snapshot policy eligibility | Current receipts plus independently tracked value and support identities. |
| No general absence or query tracking | Missing reads, existence tests, complete prefix membership, and scans. |
| Internal fixture checkpoint | Transactional SQLite journal, replay, branches, idempotency, and current local publication. |
| No coupled policy synthesis | Exact finite complete-assignment evaluation with arbitrary interactions. |
| No operating demonstrations | Retrieval, release eligibility, and coupled model/checker examples with independent tests. |
| Formal reuse only proposed | A new generic Lean operational trace theorem and checked reuse/fallback theorem. |

This is a reusable mechanism for many domains. Its correctness remains
conditional on complete tracked observations, deterministic versioned callbacks,
and a declared interpretation of external data. The mechanism does not discover
all of an arbitrary Python function's hidden dependencies or prove that an
external assertion is true.

## 2. Runtime primitives

[`incremental_runtime.py`](../../harness/incremental_runtime.py) exposes:

| Primitive | Meaning |
|---|---|
| `Registry.register(op, version, fn)` | Bind an immutable operation/version pair to a trusted pure evaluator. |
| `Definition(op, version, params)` | Name a computation using ordinary immutable JSON parameters. |
| `Runtime(facts, definitions, registry, scope)` | Own one coherent versioned input/computation state. |
| `Reader.get(id, default, observe=...)` | Read a base or computed value and record presence/absence and support. |
| `Reader.exists(id, observe=...)` | Observe existence explicitly, separately from a null value. |
| `Reader.keys(prefix)` / `scan(prefix)` | Track complete matching base-input membership, even when empty. |
| `update(...)` | Atomically validate and apply source/definition changes, optionally checking the expected revision. |
| `demand(id)` | Lazily repair required dependencies and return an immutable receipt. |
| `fork(...)` | Create an isolated branch carrying valid computational caches. |
| `export()` / `restore(...)` | Serialize semantic state; restore through normal validation with a pinned registry. |
| `cold(id)` / `cold_runtime()` | Reevaluate from empty computation caches. |
| `explain(...)` / `explain_change(...)` | Inspect observed reads and distinguish output changes from support changes. |

Callbacks receive a Reader and definition parameters. All changing inputs must
be read through that Reader. Files, clocks, model calls, random samples, service
responses and other outside observations enter as admitted facts. An effectful
callback is outside the declared protocol; Python is not used as a sandbox.

The registry is pinned when constructing a runtime or journal. New versions
must be declared before that construction, or introduced through an explicit
new registry/runtime lifecycle. Mutating external closures without changing the
declared implementation identity violates the evaluator contract.

### Example: computation independent of task vocabulary

```python
from incremental_runtime import Definition, Registry, Runtime

registry = Registry()
registry.register("total", "1", lambda r, p: sum(r.scan(p["prefix"]).values()))
registry.register("decision", "1", lambda r, p: r.get("total") <= r.get("limit"))

runtime = Runtime(
    {"cost/a": 2, "cost/b": 3, "limit": 8},
    {
        "total": Definition("total", "1", {"prefix": "cost/"}),
        "accepted": Definition("decision", "1", {}),
    }, registry, scope="example")

assert runtime.demand("accepted").value is True
runtime.update({"cost/new": 5})
assert runtime.demand("accepted").value is False
runtime.update(remove=("cost/new",))
assert runtime.demand("accepted").value is True
assert runtime.demand("accepted").to_record() == runtime.cold("accepted").to_record()
```

The insertion is observed even though `cost/new` did not exist when the first
query ran. The prefix-membership dependency captures it.

## 3. Operational semantics and exact observation

Each computation records its actual reads, their observation modes, their
observed identities, and their current support identities. Reverse indexes
connect those reads to their consumers. A changed source or definition dirties
the recorded dependency cone. Queries also watch their membership namespace.

Demand first repairs any computed children involved in an old trace. It then
compares the freshly observed inputs with those recorded by the old execution.
If they agree, the old value can be retained. If a relevant observation changes,
the callback reruns and its new actual reads replace its old trace. Removed
branch dependencies stop keeping the consumer live; newly selected branch
dependencies become tracked.

The exact value comparison uses canonical JSON, preserving distinctions such
as `true`, `1`, and `1.0`. User-owned mutable dictionaries and lists cannot alter
retained definitions or receipts after admission. Computation failures do not
publish a partly updated parent. Successful child results may remain cached.
If an evaluator catches a failed tracked read, the parent still cannot publish
a reusable result with a missing dependency; recoverable domain failures should
be represented explicitly as JSON results.

### Value preservation and evidence preservation are separate

A source can be reasserted with identical content, an implementation can be
redeclared, or a query can pass through insertion/removal and return to the same
membership. The final value may be unchanged while its evidence identity changes.

For `observe="value"`, equal observed values can suppress callback execution.
The runtime nevertheless refreshes the transitive support attached to the
result. For `observe="evidence"`, a support change is itself an input change.
A release or qualification condition can therefore react to changed evidence
without forcing every ordinary value consumer to rerun.

Source generations and tombstones prevent deletion/reinsertion from appearing
as uninterrupted support. Prefix evidence includes matching tombstones, so an
empty query returning to empty does not silently erase intervening provenance.

Receipts bind scope, revision, current snapshot fingerprint, definition,
definition generation, output, observed dependencies, and evidence identity.
Full canonical snapshot bytes remain available; SHA-256 is an integrity binding,
not authentication or proof of semantic truth.

An explanation identifies trace differences. It does not claim a unique,
semantically minimal causal explanation of arbitrary code.

## 4. Generality and cyclic computations

There is no application-specific schema in the kernel. Query interpretations
can describe documents, telemetry, compiler IR, test results, numerical arrays,
model manifests, task constraints, authorities or completed observations. The
computation outputs can be structured plans, candidate tables, rendered text,
certificates or other finite JSON values.

The runtime dependency evaluator rejects dynamic recursion. A domain needing a
cycle supplies a terminating solver as a registered computation. For example,
`register_positive_closure()` registers `prlm.positive-closure@1`, reads a
snapshot, validates it through the existing `live_incremental.Snapshot`, and
reuses the existing least-fixed-point evaluator. Root withdrawal from a cycle
is tested through that adapter.

This separates the universal observation/reuse mechanism from the algebra that
gives a particular cycle meaning. A recursive policy, numerical iteration, and
logical fixed point need not be forced into the same unjustified convergence rule.

## 5. Coupled finite policy synthesis

[`incremental_policy.py`](../../harness/incremental_policy.py) is a view over the
same runtime. Each complete candidate is an ordinary tracked computation. Its
evaluator can use arbitrary interactions between choices and read only the
context needed by that candidate.

```python
from incremental_policy import Controller, Policy, cartesian_candidates

space = cartesian_candidates({
    "model": ["small", "large"],
    "checker": ["none", "checked"],
}, max_candidates=4)

policy = Policy.from_space(
    "routing", space, {"cost": "min", "risk": "min"},
    "joint-route", "1")  # this evaluator must be registered in the runtime
controller = Controller(runtime, namespace="routing")
controller.configure(policy,
    preference={"mode": "weighted", "weights": {"cost": 1, "risk": 2}})
certificate = controller.solve()
controller.validate_current(certificate)
controller.audit_cold(certificate)
```

The evaluator receives candidate ID, the fact key containing its assignment,
and declared parameters. It returns status (`eligible`, `ineligible`, or
`unknown`), exact rational metrics, reasons, and optional payload.

The policy layer supports mixed minimization/maximization directions, named
nonnegative weighted preferences, lexicographic preferences, and metric bounds.
Hard eligibility and bounds are applied before dominance. Every candidate stays
in the domain, including dominated candidates, so a candidate can return to the
frontier after a former dominator is revoked.

Complete assignments are evaluated directly. The system does not prune an
interacting partial configuration using the additive continuation's theorem.
`Policy.from_space` preserves the enumeration helper's omitted-assignment count.
Enumeration caps, demand caps, or unknown candidate support prevent a full-domain
optimum or infeasibility claim. An incomplete result may expose an incumbent
among evaluated eligible candidates with its unresolved scope explicit.

Weight/bound changes reuse candidate outputs. A source correction reruns only
affected candidate evaluators. Current frontier construction and independent
verification still perform O(n²) comparisons over the evaluated table. Zero
candidate callbacks does not imply zero total computation.

### Certificates and coherent cuts

The arithmetic verifier checks domain coverage, complete candidate identity,
snapshot/receipt consistency, exact objective arithmetic, strict dominance
witnesses, frontier completeness, and preferred selection. It does not invoke
the synthesis routine to establish those checks. Evaluator outcomes are its
semantic premises; `audit_cold` separately reruns registered evaluations.

Synthesis captures its initial snapshot and refuses publication if an
interleaved update changes that cut while rows are collected. Configuration and
reweighting use expected-revision guards. Returning a certificate for a past
coherent cut is distinct from permission to execute an external action now.

`counterfactual(...)` forks one coherent starting cut, applies hypothetical
context/policy/preferences, and returns both certificates and their frontier and
selection differences. It preserves the live runtime. It establishes consequences
under the registered evaluators; it is not causal identification of the world.

## 6. Durable events, branches and local publication

[`incremental_journal.py`](../../harness/incremental_journal.py) persists immutable
snapshots, typed events, branch heads, and local publication receipts in SQLite.
Writes use `BEGIN IMMEDIATE`, a branch-head compare-and-swap, and one transaction
covering the new event, snapshot and head. Database concurrency provides one
winner when independent journal instances propose changes from the same head.

An event idempotency key identifies exact canonical request bytes. Repeating the
same event returns its original outcome even if the branch has since advanced.
Reusing the key for different input or a publication fails. Exact JSON validation
occurs before retry lookup, preventing invalid tuples or key types from aliasing
an earlier valid request through JSON coercion.

`replay(branch)` follows the event lineage, applies every delta through ordinary
runtime validation, and compares every reconstructed snapshot with its stored
canonical bytes. Forks retain their source lineage while subsequent edits remain
isolated. A checkout is a separate runtime; mutating it cannot alter stored state.

`recertify` refreshes an old result to the current cut only when its output,
scope, implementation, and supporting evidence still match. An unrelated edit
can qualify without executing the callback again. Equal output with changed
support is not silently treated as the old qualification.

`publish` checks the complete current derived receipt under the same write
transaction that records the local publication. It never calls a remote service.
Remote fences, budgets, billing reconciliation and compensating effects remain
the contracts in the wider design; this journal does not create a second ledger.

The journal process cache is bounded. Restart reconstructs caches cold; arbitrary
Python code or old cached outputs are not loaded as trusted proof. Full snapshots
are currently stored, so durable commit/recovery cost includes snapshot-sized
work. The in-memory repair benchmark does not establish SQLite throughput or
power-loss behavior on an arbitrary storage stack.

## 7. Existing PRLM integration

`incremental_adapters.install(registry)` installs both the positive closure
adapter and `prlm.selective-replay@1`. The latter invokes the existing
`selective_policy.decide`, using its original ordered affordable-prefix behavior.

An action manifest declares IDs, worst-case costs and observation keys. Completed
observation facts are read lazily only if the original runner invokes that action.
Changing an unconsumed future observation therefore does not invalidate the
decision. Changing an earlier observation can extend the observed prefix and
capture new dependencies. Evidence IDs and logical consumption remain intact;
reusing an old sample does not manufacture an independent vote or refund past cost.

This adapter runs no model and triggers no external action. Existing inference
and effect producers can supply completed observations through the event protocol.
Their authenticity, cost and effect guarantees remain obligations of those adapters.

## 8. Formal foundation

[`Prlm/Incremental.lean`](../../lean/Prlm/Incremental.lean) defines a terminating
adaptive program with `done` and `read` constructors. A read's answer chooses its
continuation, so the model admits dynamically selected future reads. Query,
value and result domains are generic Lean types, not a fixed finite atom list.

`run` returns both the result and the actual observed query/value trace.
`Agrees` says that a new observation function gives the recorded answers at the
queries in that old trace. It places no condition on unobserved queries.

| Theorem | Conclusion |
|---|---|
| `run_trace_valid` | Execution's recorded reads agree with its observation function. |
| `trace_replay_exact` | Agreement on the old trace preserves both result and adaptive trace. |
| `result_reuse_exact` | The old result can be reused under that observation condition. |
| `checkTrace_sound` | The executable finite checker establishes trace agreement. |
| `checkTrace_complete` | Trace agreement is accepted by that checker. |
| `repair_exact` | Checked reuse, falling back to current execution on failure, equals current execution. |

These results do not assume equality of the desired output. The premise names
the observations consumed by an actual execution. The same program/version,
termination and complete interpretation of its queries are essential.

The Python implementation is not formally refined to the Lean model. Its
correspondence is tested using independent direct oracles and cold evaluation.
The Lean cold gate includes the new module and prints the axioms of all six
theorems, with warnings treated as errors and no custom axioms or proof gaps.

## 9. Evidence, measurement and remaining boundaries

The runnable examples and exact measured results are in
[`EXAMPLES.md`](EXAMPLES.md) and [`examples-results.json`](examples-results.json).
The integrated validation commands, receipts and source identities are in
[`GENERAL-VALIDATION.md`](GENERAL-VALIDATION.md).

Validation includes dynamic branch changes, absent-key insertion, top-k entrants,
membership ABA, equal values with new support, implementation revisions, failed
reads, cold restoration, exact JSON distinctions, callback failure, source
withdrawal, coupled interactions, revived dominated candidates, unknown outcomes,
caps, concurrent updates, idempotent retry corruption, stale publication, and
fork/replay isolation.

The benchmark includes the same synthetic callback work in both arms and measures
complete local update/demand versus cold construction/demand. Sparse, dense, and
evidence-only changes are reported separately. Measurements do not represent
model inference, durable database throughput, or unmeasured large-graph targets.

The implemented generality is computation-level reuse and bounded finite policy
reasoning. Source authentication, distributed event completeness, native KV
repair, arbitrary recursive-policy semantics, remote effect fencing, automatic
statistical policy promotion, and full Python refinement remain separate
engineering/proof obligations. They can use this shared runtime without changing
its application-neutral identity and observation model.

## 10. Technical grounding

Dynamic dependencies and early cutoff have an established basis in
[Build Systems à la Carte](https://www.microsoft.com/en-us/research/publication/build-systems-la-carte/)
and self-adjusting computation. This implementation combines that observation
discipline with PRLM's explicit evidence, policy, replay and finite-domain claims;
it does not claim invention of incremental computation.

SQLite's [transaction semantics](https://www.sqlite.org/lang_transaction.html)
and [isolation model](https://sqlite.org/isolation.html) inform the journal's
single-database concurrency boundary. They do not extend atomicity to remote
effects, nor authenticate data supplied by an actor with database write access.
