# Live incremental context and policy: integration and delivery scope

**Latest integrated scope:** [REACTIVE-CONTEXT-POLICY.md](../../REACTIVE-CONTEXT-POLICY.md)
now supplies source epochs/sequence admission, epistemic evidence and coverage,
source-coupled deliveries, general graph subscriptions, exact algebraic repairs,
contingent policies with finite belief lowering, and a local vector-resource
reserve/claim/settle protocol. These strengthen LI-1 through LI-6. The work-package
gates below remain production obligations, including authenticated connectors,
distributed cuts, provider effects and formal implementation refinement. The
new architecture's final section lists the remaining concrete acceptance gates.
Its current strengthening additionally implements exact context compilation,
retained contingent frontiers, rational policy mixtures, bound PRLM generation
requests and output-token preparation, checkpoint/delta persistence and indexed
publication routing. [COMPOSITIONAL-VALIDATION.md](COMPOSITIONAL-VALIDATION.md)
records that compositional layer's executable gate and measured scope.
The current [joint decision program](JOINT-DECISION-PROGRAM.md) adds joint
context-conditioned policy selection, scoped interacting factors, resumed search
cursors, an audited HF-domain adapter, and recorded choices with atomic original
continuation execution. [JOINT-DECISION-VALIDATION.md](JOINT-DECISION-VALIDATION.md)
records that extension's gate. [INTEGRATION-LANDING.md](INTEGRATION-LANDING.md)
records its convergence with retained search, observed resource settlement,
and the shared Journal bridge for legacy observations and policy revisions.

Status: proposed production integration plan, with an executable reference
kernel supplied separately. This document does not claim that the production
runtime, distributed service, formal refinement, or performance qualification
has already been delivered.

**Implemented strengthening:** [GENERAL-RUNTIME.md](GENERAL-RUNTIME.md) records
the now-working domain-independent dynamic evaluator, coupled policy synthesis,
durable journal, branches, current local publication, PRLM adapters and generic
Lean trace model. These implement substantial portions of LI-0, LI-1, LI-2,
LI-3 and LI-5. The original work packages below retain the broader acceptance
requirements; their entire production scope is not marked complete. In particular,
authentic source/authority admission, external effects/resources and distributed
operations still require their original gates.

The current architecture authority is [REACTIVE-CONTEXT-POLICY.md](../../REACTIVE-CONTEXT-POLICY.md);
[LIVE-INCREMENTAL.md](../../LIVE-INCREMENTAL.md) retains the original design scope.
The machine-readable scope and acceptance contract is
[LIVE_INCREMENTAL_CONTRACT.json](../../tasks/LIVE_INCREMENTAL_CONTRACT.json).
The reference implementation and its tests are
[live_incremental.py](../../harness/live_incremental.py) and
[test_live_incremental.py](../../harness/test_live_incremental.py). Their tested
scope is narrower than the work packages below. Proposed modules and symbols
in this plan are interface targets, not assertions that those files exist.

## 1. Integration baseline and ownership

The original integration baseline was the observed merged `master` commit
[`6cc08eb44b39116824559bd9d9eb68f36744e8af`](https://github.com/clpi/deterministic-llms/commit/6cc08eb44b39116824559bd9d9eb68f36744e8af),
the merge of PR #12. The table below preserves the historical inspection of a
then-separate evolving continuation. The continuation through
`f99fd3f81fc0341332384d82dd677c4f4497c68b` is now integrated, including the
additive Pareto solver, immutable policy revisions and inference memoization.
The original `live_context` evidence store and `live_policy` controller remain
available for historical compatibility. The explicit
[Journal admission bridge](JOURNAL-INFERENCE.md) now admits their exact
observations and policy revisions into the general Runtime and Journal. The audited cascade
metric-domain adapter now lowers the original independently additive domain to
shared factor nodes, preserving source qualification, all frontier vectors and
tie counts. The bridge preserves original realized-observation IDs,
canonicalizer/verifier identities and logical versus newly executed costs;
current permission, source and interpretation bindings gate reuse and dispatch,
as described in
[the current integration boundary](../../REACTIVE-CONTEXT-POLICY.md#7-prlm-integration).

| Evidence class | Exact pin or observation | Treatment in this design |
| --- | --- | --- |
| Merged baseline | `6cc08eb44b39116824559bd9d9eb68f36744e8af` | Compatibility target for the first integration. |
| Exact compositional policy continuation | `b430a78067901a8256921c427c6b6b09a52c3540` | Optional future solver adapter; contains `pareto_policy.py` and `Prlm/ParetoPolicy.lean`. It is an ancestor of the later observed continuation, not a second baseline. |
| Later observed committed continuation | `b73975921ab6f165a24d288ba7516cf1fcd4e308` | Includes adaptive inference and checkpoint streaming. References below identify this revision explicitly. |
| Concurrently moving local continuation | The local head subsequently advanced to `72fd4f8` during inspection. | Re-resolve exact source identity before implementation or merging. This abbreviated observation is not a source pin for qualification. |
| Untracked future work observed in the other checkout | `hybrid_solver.py`, `nemotron_eval.py`, `nemotron_run.py`, associated tests and contracts; archive work was also changing during inspection. | Informational only. No production dependency, integration claim, or acceptance credit is based on these files. Adopt only after an independently identified committed revision is reviewed. |

This architecture change owns its new design, contract, and reference-kernel
files. It does not rewrite historical MATH contracts, reported losses,
calibration splits, frozen policy choices, or the other checkout's ongoing
work. Production implementers must preserve those historical artifacts and
introduce new versioned contracts for changed behavior.

### Existing components to reuse

| Existing seam at the merged baseline | Reuse and required extension |
| --- | --- |
| [`common.Model.key`, `Model.logits`, `Model.cache`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/common.py) | Keep the model adapter. Put persistent cache entries under an explicit computation identity; the current per-instance prefix key is insufficient as a shared cross-model cache key. |
| [`common.Log.add`, `verify_log`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/common.py) | Preserve append-only receipts and corrections. Introduce an indexed journal and atomic head management before using this shape at live-event volume. The current writer rereads the entire file under its append lock. |
| [`models.start`, `logits`, `all_logits`, `kv_rows`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/models.py) | Bind inference to a context snapshot and model execution manifest. Preserve the reference computation path; admit other paths only under their declared equivalence scope. |
| [`decoders.prlm`, `dense`, `certify`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/decoders.py) | Keep integer scores and deterministic tie-breaking. Supply snapshot-bound features and explicit candidate admissibility. |
| [`selective_policy.Policy`, `Action`, `Observation`, `Decision`, `decide`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/selective_policy.py) | Retain the portable evidence-policy API and ordered-prefix behavior. Wrap it in snapshot, event, and resource envelopes before considering any API extraction. |
| [`selective_math.IncrementalKeys`, `MathComparison`, `MathJudge`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/selective_math.py) | Preserve the separation of observed-answer equivalence from gold-answer scoring. Keep labels outside live policy and context-selection inputs. |
| [`evaluation_integrity`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/evaluation_integrity.py) | Reuse exact populations, compatible provenance, phase checks and empirical frontiers. Add snapshot and qualification epochs to the comparison identity. |
| [`hf_run`, `hf_receipts`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/hf_run.py) | Reuse attempt/source/artifact identity and completeness conventions. A live runtime still needs an execution journal with per-action reconciliation. |
| [`hf_receipts.BudgetLedger`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/hf_receipts.py) | Existing atomic, lock-protected USD reservations for one authorized campaign, with `reserve`, `bind`, `settle`, `status`, persisted state and a maximum USD 30 cap. Reuse its semantics and receipts; the missing generalization is cross-resource and cross-runner accounting and distributed fencing, not the absence of reservation machinery. |
| [`structure.py`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/structure.py) and [`Prlm.Struct`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/lean/Prlm/Struct.lean) | Reuse structured rendering and segment identities where independence is established; track cross-segment dependencies when it is not. |

The following continuation mechanisms are now included; their use by the
general runtime remains optional and subject to the stated adapter contracts:

* [`adaptive_math.decide` and `choose_channel` at `b739759`](https://github.com/clpi/deterministic-llms/blob/b73975921ab6f165a24d288ba7516cf1fcd4e308/harness/adaptive_math.py)
  supply an observed-evidence acquisition example. Its duplicated observation,
  cost-validation and event-chain machinery should eventually use the shared
  kernel; its CoT/PAL logic remains an adapter.
* [`pareto_policy.solve(previous=...)` and `verify_certificate` at `b430a78`](https://github.com/clpi/deterministic-llms/blob/b430a78067901a8256921c427c6b6b09a52c3540/harness/pareto_policy.py)
  provide a specialization for finite independent additive groups. Their
  unchanged-prefix reuse condition and refusal of coupled composition remain
  binding.
* [`hf_checkpoint_stream` at `b739759`](https://github.com/clpi/deterministic-llms/blob/b73975921ab6f165a24d288ba7516cf1fcd4e308/harness/hf_checkpoint_stream.py)
  provides bounded checkpoint framing and receipt binding. Framing is not
  distributed transaction or exactly-once external-effect semantics.

## 2. One kernel and explicit interface boundaries

Use one versioned event/dependency substrate. Context selection and policy
evaluation are derived views over it. Avoid a second independent memory store,
a second provenance graph, or a second accounting loop. A module split is an
implementation boundary, not a new semantic system.

The intended public interfaces are summarized below. Exact representations
must follow the main architecture and schema contract; these signatures are
planning notation.

| Interface | Inputs | Output and required contract |
| --- | --- | --- |
| `append_event` | Schema version, stable source identity, immutable revision, predecessor/causal information, payload or payload hash | Idempotent accepted event identity. A repeated ID with different content is rejected. |
| `snapshot` | Branch, consistent source cut, task scope, policy epoch | Immutable snapshot identity with visible source revisions and completeness/freshness metadata. |
| `derive` | Versioned derivation, snapshot, parameters | Value plus exact read set, query-membership/absence dependencies, provenance and status. |
| `apply_delta` | Old snapshot, accepted source/policy/time events | New snapshot, affected derivations, retained/recomputed results, and checkable invalidation reasons. |
| `assemble_context` | Task, snapshot, context policy, model manifest, token/resource envelope | Ordered context manifest, rendered bytes/tokens, omitted-evidence accounting, unresolved conflicts and dependency receipt. |
| `evaluate_policy` | Versioned policy, context snapshot, observed execution state | Admissible actions, preferences/objectives, stop/escalation decisions, obligations and dependency receipt. |
| `prepare_action` | Proposed action, policy/context snapshot, declared resource bounds, expected effect | Reservation and fenced execution intent, or an explicit refusal before dispatch. |
| `complete_action` | Intent, observation, actual charges, external outcome evidence | Append-only outcome with accepted, stale, rejected, failed or unknown disposition. Charges survive every disposition. |
| `commit_effect` | Current authority revision, expected input versions, intent, reservation | Atomic local commit decision or refusal. External exactly-once behavior requires an adapter-specific idempotency/reconciliation contract. |
| `replay` / `rebuild` | Event prefix and pinned evaluators | Reconstructed semantic state; independently compared with incremental state in qualification. |

Stable logical identity, revision identity, visible snapshot identity and
physical execution identity are distinct. A task may retain its identity while
its inputs change. Identical rendered tokens may permit inference reuse while
a revoked capability still forbids a new effect. Context equivalence must not
erase policy, resource, provenance or authority dependencies.

The legacy `selective_policy.decide(actions, policy)` remains frozen during
the first integration. Its action iterator must be side-effect-free except
for execution inside the callback. An adapter may capture an immutable
snapshot in every callback, attach an outer receipt, and preserve the returned
`Decision`. It must not silently reorder, skip, look ahead into realized costs,
or execute extra callbacks. A general scheduler uses a separately named and
versioned contract.

The accompanying reference kernel deliberately implements a smaller finite
positive-rule world. Its public surface is `Rule`, `Snapshot`, `cold`,
`Engine.update`, `HardPolicy`, `Engine.evaluate`, `simulated_commit`, and
`accept_selective`. Its policy eligibility binds the whole snapshot, so any
snapshot change conservatively invalidates eligibility. This demonstrates
sound conservative handling of an absent deny fact; it does not implement
general negation, dynamic range/query watchers, a production effect gateway
or a neural KV cache. `accept_selective` gates an already accepted legacy
`Decision` without altering how that decision's ordered evidence prefix was
consumed. It does not validate that the decision's observations were produced
under the current context.

`Engine.support` returns one well-founded witness. Its choice can depend on
incremental evaluation history: a retained premise can make a rule fire before
an alternative that a cold rebuild would select. Checkpoint restoration
reconstructs witnesses, so fact closure and policy results are preserved while
the selected valid witness need not be identical. Canonical or byte-identical
provenance across restoration is not a reference-kernel claim. Production
systems requiring it must persist and validate witness identity or specify a
canonical witness selection rule. Exact shipped symbols and supported fields
remain authoritative in the module and its tests.

## 3. Work packages and dependency order

These are rough engineering estimates for a developer familiar with this
repository. They are planning ranges, not measured velocity or delivery
commitments. They include focused implementation, adversarial tests, replay
receipts and documentation. Actual integration cost depends on source adapters,
provider effect semantics, deployment scale and the depth of formalization.
The ranges exclude paid model campaigns, a proof of the entire Python runtime,
and an unrestricted general-purpose distributed database.

| Package | Depends on | Estimated engineer-weeks | Release boundary |
| --- | --- | ---: | --- |
| LI-0: identity and events | Existing append-only and artifact contracts | 1–2 | Deterministic single-writer event replay and versioned snapshots. |
| LI-1: context derivation and invalidation | LI-0 | 2–4 | Correct incremental context under edits, insertions, retractions and expiry. |
| LI-2: incremental policy evaluation | LI-0; LI-1 for evidence-sensitive rules | 2–4 | Immutable policy revisions, explicit authority and exact affected-rule reevaluation. |
| LI-3: adapters and snapshot-pinned inference | LI-1, LI-2 | 2–4 | Existing selective runtime executes with coherent context-policy receipts. |
| LI-4: reservations and effect transactions | LI-0, LI-2, LI-3 | 3–6 | Atomic local reservations and guarded effect commits with reconciliation. |
| LI-5: qualification and scoped Pareto synthesis | LI-1–LI-4; optional identified continuation | 3–6 | Policy promotion and claims bound to fresh evidence and explicit finite domains. |
| LI-6: persistence and operations | Durable LI-0 storage; LI-4 before concurrent effects | 3–6 | Recoverable multi-worker execution and operational limits. |

The sum is 16–32 engineer-weeks; it is not a calendar estimate. LI-1 and LI-2
can proceed in parallel after LI-0. The durable journal needed for local
reservations is an early LI-6 dependency, so production execution must not
wait until the last package to define crash recovery. Full distributed
coordination can follow later. Use the gates below to ship useful bounded
stages instead of enabling all features at once.

### LI-0 — Identity, events and immutable cuts

**Own:** semantic IDs, complete computation manifests, canonical serialization,
event schemas, append-only revision history, idempotent ingest, branches and
snapshot cuts. Source content and authority are separate facts. Explicit time
events make expiry reproducible; wall-clock reads are not hidden dependencies.

**Proposed code:** evolve the reference kernel first; extract
`harness/live_events.py` only when it improves ownership. Candidate symbols:
`Event`, `Revision`, `Snapshot`, `ComputationIdentity`, `EventStore`,
`append_event`, `snapshot`, `replay`. Add an independent
`harness/verify_live_incremental.py` checker for journals and receipts.
Schema fixtures live under `tests/live_incremental/`.

**Gate:** duplicate identical events are idempotent; duplicate IDs with changed
content fail; reordered causally independent events converge under the
declared canonical order; out-of-order dependent events are buffered or
rejected explicitly; canonical hashes distinguish model/tokenizer/runtime
changes; replay reconstructs the same snapshot; corrupt, truncated or missing
parents cannot silently become complete state. The supported schema must
specify integer encodings, binary/text representation and normalization.

**Migration:** keep existing log records and historical receipts readable.
Import them as versioned legacy records with their original bytes and hashes;
do not relabel them as fully dependency-complete. Use full SHA256 identities
for persistent objects. Keep a bridge from existing numeric log IDs to revision
identities rather than changing archived premise lists.

**Limits:** a hash chain proves content continuity under its assumptions, not
truth, authorization, safe code execution or authentic origin. A causal cut is
not automatically a transactionally consistent external database snapshot.

### LI-1 — Live context derivation and exact invalidation

**Own:** subscriptions, fact indexing, query results, selection/ranking,
summaries, contradiction state, context packing, provenance and retention.
Every derived node declares its reads. Negative facts and query membership
are dependencies, so a newly inserted match invalidates a prior query result
even if all previously returned records are unchanged.

**Proposed code:** `harness/live_context.py` with `Derivation`, `ReadSet`,
`QueryDependency`, `ContextView`, `ContextManifest`, `DependencyIndex`,
`apply_delta`, `assemble_context`, `rebuild_context`. Adapters for file changes,
retrieval, conversation turns and tool observations normalize into LI-0 events.
Use the same kernel for policy-derived data in LI-2.

**Gate:** compare incremental results with an independent full rebuild across
bounded generated event histories. Cases must include insertion, update,
deletion/retraction, TTL expiry, conflicting sources, duplicated observations,
branch rollback, changes to derivation code, and a new query match. Invalidate
summaries and embeddings whose permitted inputs were revoked. Track exact
invalidations separately from conservative invalidations. No affected result
may be reused solely because a superficial text or metadata field is equal.

Context packing must account for mandatory constraints, model limits,
reserved generation space and provenance. If mandatory content does not fit,
return an explicit infeasible result or route to an authorized alternative;
never silently truncate the constraint. Summaries retain links to the source
versions they summarize and never become independent ground truth.

**Migration:** begin with immutable source files and deterministic selection
before adding retrieval or generated summaries. Render the existing prompt
bytes exactly in compatibility mode. A source adapter may mark dependency
coverage as incomplete; such outputs require conservative rebuilds.

**Limits:** exact graph maintenance does not make retrieval exhaustive or a
summary semantically lossless. Arbitrary recursive or nonmonotone derivations
need explicit fixed-point/termination semantics; unresolved work remains
unresolved when its bound is exhausted. Global ranking changes can invalidate
many nodes; incremental does not promise sublinear worst-case work.

### LI-2 — Live incremental policy evaluation

**Own:** policy revision schemas, finite declarative rules, hard admissibility,
scoped preferences, objectives, evidence requirements, stop rules, acquisition
and escalation choices, policy conflicts and promotion state. A policy revision
is immutable. Its authority to take effect is a separately checked input.

**Proposed code:** `harness/live_policy.py` with `PolicyRevision`,
`PolicySnapshot`, `PolicyDependency`, `PolicyEvaluation`, `PolicyConflict`,
`evaluate_policy`, `apply_policy_delta`. The policy interpreter emits a read
set using the LI-1 machinery. Use a shared expression/descriptor vocabulary
with explicit operation tags rather than an unrestricted embedded language.

**Gate:** incremental evaluation equals full evaluation for every event in
bounded adversarial histories. Unrelated rule changes preserve independent
results; constraint changes invalidate applicable decisions; authority
revocation affects future dispatch and commit; equal-authority conflicts are
explicit; unknown or missing evidence never becomes unconditional permission.
Preference changes cannot overwrite hard constraints. Rule matching must
include authority, applicability and default behavior in its dependency set.

Separate hard exclusion from score penalties. The early PRLM specification's
large negative ban weight relies on a particular bounded model score range;
it is not a universal exclusion mechanism. Candidate filtering and integer
preference scores may compose, but they retain distinct semantics.

**Migration:** a legacy `selective_policy.Policy` imports as one immutable
decision-policy revision, preserving every threshold, budget, cost unit and
digest. Legacy named axes remain preference components. Runtime changing
policies get a new epoch and new receipt; old predictions retain their original
epoch and qualification status.

**Limits:** the framework does not itself establish who may grant authority.
Applications supply and authenticate those roots. Policy evaluation performs
no external effects. Learned proposals can recommend revisions but cannot
promote their own authority or overwrite a frozen evaluation contract.

### LI-3 — Snapshot-pinned adapters and inference reuse

**Own:** the bridge from live snapshots to existing model adapters and evidence
policies; exact tokenization/rendering identity; cache validation; in-flight
completion handling; observable reason codes for reuse and recompute.

**Proposed code:** `harness/live_adapters.py` with `SnapshotAction`,
`InferenceManifest`, `CacheIdentity`, `LegacySelectiveAdapter`,
`ModelContextAdapter`, `validate_completion`. Keep the original
`selective_policy` dataclasses and runner callable without live dependencies.
Only extract a common runtime after compatibility receipts demonstrate the
same behavior and the extraction has a separate reviewable change.

**Gate:** in immutable compatibility mode, the existing selective tests and
new adapter replay agree on answers, action order, stop reason, evidence IDs
and resource charges. Poisoned future observations are never read. A policy
that stops on an unaffordable next action still does so. Callback failures
retain their specified reservation charge. A zero-budget policy performs no
callback. Context or policy changes during a callback cannot silently produce
a decision attributed to the new snapshot.

Model cache tests cover edits at tokenizer boundaries, changed tokenizer
versions, prompt templates, model weights, quantization, position schemes,
attention masks and execution paths. Exact identical compatible prefixes may
reuse causal transformer KV state. An edited prefix invalidates its dependent
suffix. Recurrent-state caches require a validated predecessor state. A
semantic context delta does not on its own justify reusing neural state.

Some valid reuse is finer than whole-snapshot identity: a metadata event may
leave exact inference inputs unchanged, while still requiring a policy or
authority check. Track each layer's dependencies rather than attaching one
global invalidation bit to everything.

**Migration:** first wrap `selective_policy.decide`; then wrap `decoders.prlm`
and selected model adapters. Integrate the observed adaptive continuation only
after its own immutable revision is selected. Its ability to choose the next
channel from completed evidence gets an explicit scheduler contract. It must
not be inserted into the ordered-prefix runner as a behavior-preserving fix.

**Limits:** model inference remains a potentially expensive dependency. Caches
and alternate paths cannot inherit the existing integer-rule proofs without
matching their premises. A stale generated answer may remain useful evidence
for its old snapshot, but cannot be counted as independent fresh evidence for
the new one without validation.

### LI-4 — Shared reservations and effect transactions

**Own:** atomic vector-resource reservations, bounded action intent, cancellation,
lease/fencing semantics, effect preconditions, idempotency, actual-consumption
accounting and unknown-outcome reconciliation. The engine must account for
multiple workers and policy epochs against the same parent budget.

**Proposed code:** `harness/live_execution.py` with `ResourceVector`,
`ReservationLedger`, `ExecutionIntent`, `EffectReceipt`, `prepare_action`,
`complete_action`, `commit_effect`, `reconcile_outcome`. A durable single-node
transactional journal is required before any effects run; provider-specific
adapters add idempotency keys and authoritative status queries where available.
Implement the HF monetary dimension as an adapter to the existing
`hf_receipts.BudgetLedger`, or migrate it through an equivalence-tested schema
transition. Do not create an independent second USD allowance beside it.

**Gate:** every dispatch fits the declared remaining resources; concurrent
reservations cannot oversubscribe; completion transfers reserved quantities to
actual charges exactly once; failure and cancellation retain consumption;
rollback never refunds historical work. If a new cap is below already spent
plus reserved liability, preserve the ledger and enter an explicit
`overcommitted` state. Block new dispatch, settle completed work honestly and
cancel unstarted reservations only where cancellation is valid. Do not assert
that historical liability magically satisfies the reduced cap or discard the
new policy change as an accounting repair.

Distinguish duplicate delivery of the same execution attempt from genuinely
new execution. Replaying the same attempt ID with identical terms is
idempotent and must not charge a second time. A new attempt, including a real
retry that can consume resources again, needs its own attempt ID and
reservation under the same parent budget. Unknown outcomes retain exposure
until reconciliation; they cannot be renamed or retried into free work.

Test a crash before dispatch, after dispatch, after external completion, and
before local receipt persistence. Revalidate current authority and relevant
preconditions at the effect boundary. A policy revocation during computation
prevents a later commit when that policy applies to the effect. Handle the gap
between a local check and remote execution explicitly: use provider-side
conditional writes or fencing when available; otherwise record the remaining
race and limit the adapter's claim.

**Migration:** map the legacy scalar cost unit to a one-dimensional vector.
Keep previously published token-budget claims at their original scope. Add
prompt tokens, generated tokens, verifier work, API charges and elapsed-time
limits as separate dimensions when actually measured or bounded. A provider
with no enforceable spend ceiling cannot receive a false hard billing bound.
Preserve existing HF campaign authorization, reservation IDs, unresolved
ceilings, settled charges and the authorized cap. A new live-engine instance
or policy epoch does not confer new spending authority or replenish that
campaign's allowance.

**Limits:** local atomicity cannot guarantee exactly-once effects in an arbitrary
external system. An ambiguous timeout produces `unknown`, preserves the
appropriate reservation/exposure, and triggers reconciliation. Never retry an
irreversible effect blindly. Compensation is another typed effect with its
own authority, cost and receipt, not erasure of the original event.

### LI-5 — Policy qualification and scoped Pareto synthesis

**Own:** candidate policy epochs, immutable evaluation manifests, contextual
qualification scope, incremental recertification, deployment selection,
counterexamples, frontiers and rollback eligibility. Separate four predicates:
the rule was evaluated correctly; the evidence is current; the policy is
authorized; the claimed empirical or formal property is qualified.

**Proposed code:** `harness/live_qualification.py` with `QualificationScope`,
`QualificationReceipt`, `PolicyCandidate`, `QualificationInvalidation`,
`qualify_candidate`, `check_receipt`, `promote_policy`, `select_frontier`.
Integrate `evaluation_integrity` directly. Add a versioned shared-graph adapter
for the now-integrated `pareto_policy` specialization while preserving its
separability premises and certificate identities.

**Gate:** a change to any qualification premise invalidates or narrows only the
affected qualification; unchanged premises permit checkable carryover. Frozen
evaluation outputs precede label access. A policy chosen after examining an
evaluation set cannot retain that set's original confirmatory interpretation.
Report abstention, quality, latency, resource consumption, invalidation cost
and unresolved coverage separately. Count the cost of context maintenance,
retrieval, verification and learning rather than reporting only avoided output
tokens.

For exact Pareto claims, declare the complete finite candidate domain,
objective orientation, objective measurements, constraints and composition
model. Independently verify realizability, coverage and nondomination before
claiming closure. Equal-vector policies remain distinct where provenance,
effects or future adaptation differ. A partial search returns an unresolved
frontier and explicit bounds, not a global optimum.

The existing `independent_sum` solver is admissible only when its separability
premises hold. Context items may share evidence; policies may compete for
resources; actions may alter later feasibility. Such coupling requires an
explicit finite joint-state domain, an appropriate proved decomposition, or
exhaustive reference enumeration at the chosen scale. Do not reuse additive
dominance pruning merely because the implementation is convenient. A greedy
scheduler is a declared heuristic unless a matching optimality theorem and
its premises are checked.

**Migration:** keep historical MATH receipts unchanged and label new experiments
with their own policy, population and source identities. Offline replay is
the first gate. Fresh external evaluation follows a frozen deployment choice;
live online adaptation needs a separately scoped statistical method. The
current fixed-family calibration guarantees do not automatically survive
unbounded repeated revision or evaluation feedback.

**Limits:** exact search over a finite measured table is not universal policy
optimality, future task accuracy or proof that the objectives express the
user's real preferences. Choice of objectives and domain is explicit and
reviewable. Full formal refinement of Python to Lean is a separate milestone,
not implied by independently checked receipts.

### LI-6 — Durable persistence, multi-worker operations and observability

**Own:** transactional event/reservation storage, checkpoints and recovery,
worker fencing, subscriptions and watermarks, bounded queues, compaction,
retention/deletion propagation, tenant isolation, migration and inspection.

**Proposed code:** `harness/live_store.py` and `harness/live_ops.py` after the
single-process kernel is stable. Candidate symbols: `JournalStore`,
`Checkpoint`, `WorkerLease`, `SubscriptionCursor`, `SnapshotInspector`,
`recover`, `compact`, `export_receipts`. Start with a durable single-node
transactional implementation. Introduce a distributed backend only when
multiple hosts are required and its consistency contract is explicit.

**Gate:** restart from every persisted action boundary; reject stale workers;
replay duplicate delivery safely; expose event lag and incomplete cuts; apply
backpressure before memory limits; preserve authority revocations across
restarts; verify checkpoints against journal prefixes; refuse incompatible
schema versions. Retention and deletion remove or disable affected payloads
and derivatives while preserving only metadata allowed by the retention
policy. A hash must not become a pretext to retain forbidden source content.

Operational metrics include ingest lag, affected-node count, recomputation
time, cache hits by reason, failed reuse checks, outstanding reservations,
unknown effects, policy epoch, stale-observation rejection, queue depth,
replay divergence and retained data size. Logs must not disclose hidden labels
or private source payloads through a cross-scope diagnostic path.

**Migration:** import legacy logs without mutating their bytes. Keep existing
Hugging Face artifact and attempt receipts interoperable. Add new live-state
receipts under new schemas; a transported checkpoint is not assumed current
until its source cut, policy epoch and fence are validated. Support an export
path sufficient for independent offline replay.

**Limits:** unrestricted multi-region consistency, arbitrary provider
transactions, automatic model-weight learning, and a universal graph database
are outside this release. They require separate measured need, contracts and
qualification. The engine may use ordinary storage; it does not need a new
database technology to establish its semantic invariants.

## 4. Proof, checker and measurement allocation

The baseline already supplies reusable mathematical results in
[`Prlm.Core`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/lean/Prlm/Core.lean),
[`Prlm.Sparse`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/lean/Prlm/Sparse.lean),
[`Prlm.Struct`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/lean/Prlm/Struct.lean),
[`Prlm.Loop`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/lean/Prlm/Loop.lean)
and [`Prlm.Budget`](https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/lean/Prlm/Budget.lean).
The continuation adds
[`Prlm.ParetoPolicy`](https://github.com/clpi/deterministic-llms/blob/b430a78067901a8256921c427c6b6b09a52c3540/lean/Prlm/ParetoPolicy.lean).
Their existing premises and implementation boundaries remain explicit.

The software family also supplies
[`HypergraphIncremental.lean` at `clpi/software-optimality@0ea4626b7806e9c53e9e742fde6a7d542fb85ee3`](https://github.com/clpi/software-optimality/blob/0ea4626b7806e9c53e9e742fde6a7d542fb85ee3/HypergraphIncremental.lean)
(inspected blob `a47467cb5fa8c9124fca24405cb9aeaad064f080`).
Use that exact upstream proof as the first formal reuse target for the bounded
positive hypergraph semantics. Map PRLM atoms, roots, rules, affected regions
and updates into its definitions; record which premises the adapter establishes
and where the semantics differ. Do not introduce duplicate closure definitions
merely to prove the same claim under a new namespace. The upstream result is
not a refinement proof for `harness/live_incremental.py`: establishing that
the Python state transitions implement the imported definitions remains an
explicit integration obligation. Wider policy, query, time and effect
semantics require additional statements beyond the positive closure fragment.
This is planned pinning/import, not a claim that the PRLM package already
imports the module. Its executable reference enumerates all models; reuse the
semantics and theorem, then establish correspondence for the incremental
implementation rather than presenting exhaustive model enumeration as a
scalable production worklist.

| New obligation | Formal model target | Independent implementation evidence |
| --- | --- | --- |
| Incremental derivation equals fresh derivation at a given cut | Reuse the pinned family positive-hypergraph definitions where applicable; extend the model for complete query dependencies | Reference rebuild oracle over adversarial event histories; receipt dependency audit; explicit Python-to-model correspondence. |
| Unaffected computation is reusable | Equality of complete computation dependencies, with authority checked at its own boundary | Changed-model/tokenizer/path controls; irrelevant-event reuse controls. |
| Incremental policy evaluation equals full evaluation | Finite declarative policy interpreter and deterministic conflict semantics | Independent full policy evaluator and delta traces. |
| Reservations preserve shared budgets | Vector resource ledger with atomic reserve/settle transitions and an explicit overcommitted state after cap reduction | Concurrent and crash/recovery histories; adapter cost enforcement; reduced-cap and real-retry controls. |
| Revoked effects do not newly commit under an invalid authority epoch | Explicit commit transition and revision/fence premises | Revocation races, stale workers, provider precondition tests; disclose unsupported remote races. |
| Rollback preserves consumption and history | Append-only branch/view transition with monotone consumption ledger | Reversion cycles, duplicate delivery, new attempts and canceled computation controls. |
| Scoped optimality claims cover the declared domain | Closed finite candidate domain and proved composition, or exhaustive joint-state reference | Independent frontier/coverage checker with coupled counterexamples. |

Candidate Lean adapter/extension modules are `Prlm/LiveContext.lean`,
`Prlm/LivePolicy.lean` and `Prlm/LiveExecution.lean`; they are proposed, and
must reuse the pinned family kernel where their semantics coincide. Do not
create theorem names as completed claims before their statements, proofs and
cold-gate receipts exist. Passing Python tests is not formal refinement.
Conversely, a theorem about pure callbacks does not validate a provider's
billing or an external effect.

Use existing `harness/check_python.py` discovery and `lean/check.sh` gates when
their components change. Run targeted tests first. Record source SHA, exact
commands, environment, artifact hashes and failures. Broaden testing only for
a concrete integration risk or required gate.

## 5. Rollout, rollback and concrete first handoff

1. **Reference mode.** Run the new kernel and full rebuild on synthetic,
   adversarial and retained non-effectful event streams. Establish semantic
   equivalence and explicit limitations. The accompanying reference module is
   at this boundary; its own tests determine which cases it demonstrates.
2. **Shadow mode.** Observe context/policy updates around the unchanged legacy
   runner. Produce receipts and compare hypothetical decisions. No shadow
   action may spend inference budget or perform an external effect unnoticed.
3. **Opt-in read-only inference.** Enable snapshot-pinned callbacks and cache
   reuse for a declared adapter/model manifest. Abort or revalidate stale
   results. Preserve the old runner behind the same public API.
4. **Single-node effects.** Enable only adapters with explicit reservations,
   preconditions, idempotency/reconciliation and durable intent storage. Start
   with reversible local effects before irreversible remote actions.
5. **Qualified live policy revisions.** Promote a candidate only through the
   declared authority and qualification process. Each task records the epoch
   it used. Reversion selects a prior qualified policy under current authority;
   it does not undo external history or restore an obsolete capability.
6. **Concurrent deployment.** Enable multiple workers after reservation,
   fencing and recovery gates pass. Cross-host distribution follows an explicit
   need and consistency contract.

The first implementer handoff is LI-0 through LI-3 in compatibility mode,
with a durable single-node journal interface designed alongside LI-4. The
concrete deliverable is a context edit or policy edit that updates its affected
derivations, records why it reused the rest, executes the existing selective
policy against one coherent snapshot, and reproduces the same semantic result
from a clean event replay. Witness identity is a separate requirement where
an application needs it. The handoff must also show a stale in-flight result
rejected or revalidated and its cost still charged.

Stop a rollout on replay divergence, missing dependency coverage, lost resource
accounting, unauthorized effects or an unclassified external outcome. Rollback
selects the last qualified execution path while retaining the new journal and
consumption history. For pure inference a conservative full recompute is the
fallback. For external effects an unknown outcome requires reconciliation;
rerunning the legacy path is not automatically safe.

## 6. Decisions deliberately left conditional

Choose a storage backend only after defining the required transaction and
recovery semantics. Choose embedding/retrieval systems only after defining
source identity, query dependencies and revocation. Choose online-learning
methods only after declaring the feedback and qualification regime. These are
bounded implementation decisions with explicit acceptance criteria, not
unfilled semantic contracts.

The common design decision is already fixed: one graph of versioned facts,
derivations and receipts; context and policy are maintained views; actions run
through a shared reservation and effect boundary; every reuse and optimality
claim names the scope in which it is justified.
