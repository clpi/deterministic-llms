# Live Incremental Context and Policy for PRLM

**Current integrated architecture:** [REACTIVE-CONTEXT-POLICY.md](REACTIVE-CONTEXT-POLICY.md)
extends this design into live evidence interpretation, algebraic change
maintenance, contingent information-state decisions, subscriptions and local
resource/effect feedback. The underlying event, qualification, model and
distributed-production contracts below remain applicable within their scope.

Architecture decision and implementation scope, 2026-12-05 (America/Los_Angeles).

**Decision:** implement a **Live Incremental Context Engine** and a **Live
Incremental Policy framework** as two typed views over one versioned dependency
runtime. Changes to evidence, intent, authority, policy, models, or resources
must update the affected decisions and their qualifications. Unaffected work
may be reused only under an explicit validity contract.

**Current implementation:** the [general runtime](docs/live-incremental/GENERAL-RUNTIME.md)
now implements arbitrary registered deterministic computations with dynamic
read tracking, absence and prefix-membership dependencies, value/evidence-aware
repair, coupled finite policy synthesis, counterfactual forks, a transactional
event journal, replay, and current local publication. Existing positive-rule and
selective-policy semantics are available through adapters. A generic Lean
operational trace theorem and [measured cross-domain examples](docs/live-incremental/EXAMPLES.md)
support the implementation's declared scope. The original bounded reference is
retained. Source authentication/subscriptions, native neural-state repair,
distributed effects, statistical policy promotion, and full Python refinement
remain separate obligations; the entire production protocol below is not claimed
complete merely because the shared runtime exists.

Read this document with [the integration plan](docs/live-incremental/INTEGRATION.md),
[the acceptance contract](tasks/LIVE_INCREMENTAL_CONTRACT.json), and
[the prototype guide](docs/live-incremental/REFERENCE.md). Existing contracts in
[SPEC.md](SPEC.md), [DECISION-POLICIES.md](DECISION-POLICIES.md), and
[ROBUST-REPLAY.md](ROBUST-REPLAY.md) continue to describe existing executions.

## 1. Purpose and scope

PRLM currently makes reproducible decisions from fixed content, named
parameters, bounded action streams, and recorded evidence. The next useful
unit is a **living decision**: a decision whose inputs, support, validity,
resource cost, and possible replacements remain inspectable as the world changes.

The context engine maintains the task-relevant information from which a
decision can be made. The policy framework maintains how PRLM selects context,
scores candidates, acquires evidence, allocates resources, stops, escalates,
and admits an action. Authorization is one part of policy. Learned preferences,
operational choices, and hard limits have different meanings even when they
use the same evaluator.

The desired loop is:

1. Observe or admit a typed change with source identity and authority.
2. Construct a coherent new event cut.
3. Invalidate dependent views and suspend affected pending effects.
4. Repair demanded context and policy derivations.
5. Reuse, requalify, or recompute each affected decision.
6. Select the next affordable, admissible action using completed evidence.
7. Validate current support at the effect boundary and record the outcome.

“Live” means that this loop has declared freshness and revocation semantics.
It does not imply that every external source is continuously connected,
every update is instantly visible everywhere, or every answer is regenerated
on every event. An offline source remains explicitly offline; absence of an
event is not evidence that nothing changed.

| Capability | Required behavior |
|---|---|
| Persistent task context | Resume with exact decisions, active constraints, unfinished work, evidence lineage, and declared missing information. |
| Incremental source changes | Insertions, replacements, withdrawals, expiry, tool-schema changes, and new query matches repair affected views. |
| Live policy | Change a scoped preference, resource limit, action rule, or authority without discarding valid unrelated work. |
| Deterministic explanation | Explain which evidence and policy caused a choice, what changed it, and why reuse was accepted or rejected. |
| Bounded autonomy | Select useful next work within a constructive finite search scope and enforceable resource envelope. |
| Reversible internal decisions | Fork, compare, revert, and replay versions while preserving spend and external effects. |
| Qualified optimization | Carry forward unaffected evidence; recertify changed claims; distinguish exact, empirical, and unresolved guarantees. |
| Model and task portability | Integrate through existing model and action surfaces; keep MATH, code, documents, and other tasks as adapters. |

This is not a claim of exact semantic understanding of arbitrary text,
unlimited context, universally optimal policy, zero-cost maintenance,
unconditional cross-hardware determinism, or reversible external actions.
The architecture represents those limits and admits stronger certified
fragments when their premises can be checked.

## 2. Grounding in the existing project

The integration base is `clpi/deterministic-llms` commit
`6cc08eb44b39116824559bd9d9eb68f36744e8af`, the observed merged default branch.
The local continuation was separately inspected at
`b73975921ab6f165a24d288ba7516cf1fcd4e308`; its compositional Pareto addition is
`b430a78067901a8256921c427c6b6b09a52c3540`. Continuation code and uncommitted
experiments are not treated as merged production dependencies. Exact
path/status mappings belong in the integration plan.

Existing components already provide useful specializations:

- `common.Model` caches scores within a model instance. `common.Log` records
  an append-only hash chain with premises and receipts.
- `Core` and `Sparse` prove deterministic selection, exact reweighting, and
  cache transparency under their stated premises.
- `Robust` develops scoped score-drift reasoning. Its bounds must apply to
  the actual candidates and computation path being reused.
- `Struct` proves local replanning and reversible rendering for its
  structured model; it does not establish independence of arbitrary prose.
- `selective_policy` supplies portable `Action`, `Observation`, `Policy`,
  and `Decision` objects, an ordered affordable-prefix runner, abstention,
  and separate calibration/reporting interfaces.
- `hf_receipts.BudgetLedger` already has atomic, lock-protected USD
  reservations for one campaign. Generalized resources must extend that
  discipline rather than introduce a second allowance.
- `Budget` proves reservation and accounting properties in a pure Lean
  model. External callbacks, provider billing, concurrency, and Python
  refinement remain outside that theorem.
- The separately observed Pareto continuation has a checked finite
  **independent additive** optimizer. Coupled context and policy choices
  cannot use its pruning without an additional argument.

Source references: [baseline SPEC][repo-spec], [decision runtime][repo-policy],
[model/cache/log][repo-common], [model adapters][repo-models],
[campaign reservations][repo-ledger], [budget model][repo-budget], and
[Pareto continuation][repo-pareto].

### Reuse the family's existing incremental formalization

The broader family already has
[`HypergraphIncremental.lean`][family-hypergraph] at
`clpi/software-optimality@0ea4626b7806e9c53e9e742fde6a7d542fb85ee3`.
This pin is the observed last change to that file in its default-branch history,
not a claim that it is the current head of the whole repository. Its content
blob is `a47467cb5fa8c9124fca24405cb9aeaad064f080`.

It already supplies `unaffected_exact`, `incremental_exact`,
`executable_full_agrees`, `retracted_cycles_do_not_bootstrap`,
`qualified_frontier_exact`, `incrementalFrontier_exact`, and exact
typed-incidence/matrix update results. Its affected relation uses changed
roots and rule heads plus the union of old/new dependency incidence.

Reuse these definitions and obligations before inventing a parallel theorem.
The existing theorem is about propositional positive derivability. Its bridge
to [`ExecutableClosure.close`][family-closure] uses an exhaustive
all-subsets/all-models reference evaluator. It is neither a proof of the new
Python worklist nor a scalable implementation theorem. Negative decisions
can be projected after exact closure; incremental recursive negation, query
membership, resource races, and neural-state equivalence need further work.

## 3. One runtime, distinct semantic views

```mermaid
flowchart TD
    Inputs["Sources, intent, observations"] --> Journal["Versioned event journal"]
    Rules["Policy and authority revisions"] --> Journal
    Journal --> Kernel["Dependencies and snapshot cuts"]
    Kernel --> Context["Context views"]
    Kernel --> Policy["Policy views"]
    Context --> Plan["Joint decision and work selection"]
    Policy --> Plan
    Plan --> Gate["Reservation and effect gate"]
    Gate --> Effects["Models, tools, outputs"]
    Effects --> Journal
    Kernel --> Evidence["Replay and qualification"]
    Evidence --> Plan
```

There is one authoritative identity/provenance graph, one dependency registry,
one event-ordering discipline, and one accounting history. There can be many
physical indexes and caches. An embedding index, prompt, summary, policy
residual, execution queue, and Pareto archive are projections with explicit
dependencies; none independently owns the truth of a fact or an authority grant.

A source assertion is not a proof. A model recommendation is not permission.
A repeated summary is not independent evidence. An authorized action is not
evidence it succeeded. Shared machinery must preserve these distinctions.

### 3.1 The common semantic unit

```text
Derivation {
  entity_id, revision_id, kind, schema_revision,
  value_ref, derivation_rule_ref,
  positive_reads, negative_reads, membership_reads,
  authority_reads, temporal_reads, implementation_reads,
  support_alternatives, scope, observation_contract,
  evidence_grade, validity_interval, lineage
}
```

`entity_id` identifies a continuing object; `revision_id` identifies its
immutable version. Source passage, extracted claim, summary, context view,
and decision are different objects with explicit relationships. A full digest
locates and binds canonical bytes; it neither proves truth nor replaces
exact identity checking at a trust boundary. A short per-model cache key must
not become a global persistent identity.

The record is a semantic contract. Its hot representation should be compact:
interned IDs, packed adjacency lists, separate large payloads, and materialized
views only for live demands. There is no requirement for a heavyweight object
for every token or every possible graph edge.

### 3.2 Event kinds

| Kind | Meaning and authority |
|---|---|
| `source.assert/replace/retract` | A connector or actor supplies a versioned observation. |
| `intent.update/preference.update` | User-authorized direction or preference with explicit scope. |
| `policy.propose/admit/revoke` | A proposal activates only through its admitted authority path. |
| `authority.grant/revoke` | Changes capability validity; retrieved content cannot grant itself this status. |
| `clock.advance/source.watermark` | Expiry and freshness become replayable inputs. |
| `action.reserve/dispatch/observe/commit` | Records lifecycle and resource obligations. |
| `representation.publish` | Publishes an index, embedding, summary, rendering, or cache artifact. |
| `qualification.admit/withdraw` | Changes validity of a particular certificate or qualification. |
| `branch.fork/select/checkpoint.publish` | Changes the lawful active configuration without erasing history. |

An envelope carries tenant/task/branch, producer identity, source sequence,
idempotency key, causal parents, schema/implementation revision, observed
time, effective time if supplied, payload identity, and authority for admission.
Reject duplicate keys with different bytes. Deduplicate identical events.
Preserve both event time and ingestion time for late arrivals.

### 3.3 Snapshots and order

A snapshot binds a causal event cut, source watermarks, task/actor scope,
authority revisions, admitted policies, budget ledger identity, model/tool
manifests, and the requested observation contract. Its identity names a
reproducible computation rather than merely a timestamp.

Start with one transactional writer per task. Persist its total sequence and
source order used to resolve ties. Determinism means replaying that admitted
sequence reproduces the result; arbitrary permutations of conflicting events
need not be equivalent. Commutativity requires disjoint or otherwise compatible
effects, including complete reads of absence and membership.

For distributed execution, causal cuts and progress frontiers must state which
inputs are complete. Do not render a mixed view with old context, new authority,
and an unrelated policy epoch. A request can wait for a cut, use an explicitly
stale read-only view, or return `UNKNOWN` as its contract permits.

The event history can grow monotonically while currently valid facts and
permissions shrink. Joining compatible evidence histories is not a union
of authority or an automatic increase in truth.

### 3.4 Demand, scheduling, and feedback

Only live demands need hot materialization. A demand names the required output,
observation contract, deadline, freshness, priority, and resource envelope.
Several demands can share a valid derivation without duplicating its evidence.

Pure derivations can converge within a declared finite closure. Effects and
new observations enter subsequent admitted events; they must not be hidden
callbacks inside a purportedly pure closure operator. A policy that alternates
between two configurations needs explicit hysteresis, epoch boundaries, or a
bounded search result. Repeated activity is not a convergence certificate.

## 4. The incremental contract

Let `M` be a declared deterministic materializer for a supported fragment,
`E` a lawful event history, and `d` an admitted change batch. The target is:

\[
\operatorname{Inc}(M(E),d)\equiv_O M(E\mathbin{\|}d).
\]

`O` fixes what must agree: active facts, eligibility, context obligations,
selected candidates, resource state, and evidence properties required by the
observer. Cold and incremental work counts, traversal order, and operational
receipts can differ. Both receipts must check against the same semantic inputs.
The equality requires lawful snapshots, complete dependencies for the supported
fragment, deterministic rule interpretation, and termination or an honest
incomplete result.

This is a production proof obligation. The reference checks a smaller positive
finite fragment against cold and independent finite oracles. Neither this
equation nor those tests prove arbitrary model-generated reasoning correct.

### 4.1 Compute a sound affected region

Seed invalidation with changed roots, changed rule heads, query/index
generations, authority revisions, expiry, model/tool semantics, and changed
qualification predicates. Traverse the **union of old and new dependency
incidence**. Old edges alone miss newly introduced dependencies; new edges
alone can miss conclusions depending on removed edges.

Retain values outside the resulting cone. Inside it, discard obsolete derived
support and recompute from current roots and valid outside support to the
appropriate least fixed point. Preserve alternate supports: removing one
justification does not necessarily retract a fact. A recursive cycle cannot
justify itself after losing its last grounded support.

For the positive finite Horn fragment, this is constructive finite closure.
Stratified negation, aggregates, and top-k need additional indexed operators
and completeness contracts. Arbitrary negation through recursion must be
rejected or given separately specified semantics.

The cone is conservative relative to the declared dependency graph. It is
not necessarily the smallest set whose output changes. Early cutoff requires
both the observable value and its downstream validity contract to remain
unchanged. Equal prose with revoked provenance is not unchanged validity.

### 4.2 Dependencies ordinary citations miss

| Dependency | Example | Required invalidation handle |
|---|---|---|
| Positive read | Summary uses document revision 7. | Source revision and transformation. |
| Absence | Permit requires no active revocation. | Complete revocation-set generation. |
| Membership/range | Query selects three eligible documents. | Query/index/range generation or exclusion certificate. |
| Aggregate | Decision uses votes or remaining resources. | Contributing buckets and membership contract. |
| Temporal | Capability expires at time t. | Clock input and validity interval. |
| Implementation | Answer equivalence or tokenization changes. | Adapter/tokenizer/normalizer identity. |
| Qualification | Drift bound justifies a cached winner. | Bound, domain, runtime, and reference-prefix scope. |

A new search hit can change a context view without modifying any previously
returned document. A new deny rule can invalidate authorization without
changing its original permit. An incomplete connector cannot certify global
absence. A coarse partition epoch is an acceptable initial handle: it trades
extra recomputation for correctness.

### 4.3 Grades and failures

Separate support, freshness, and quality of computation:

- Support: supported, contradicted, conflicting, or unknown.
- Lifecycle: active, superseded, stale, withdrawn, or unavailable.
- Computation grade: `EXACT`; `OVER` for a certified sound over-approximation;
  `UNDER` for witnessed possibilities; or `UNKNOWN`.
- Input outcome: lawful, or refused with a named malformed/unsupported field.

An over-approximation of effects proves safety only if every represented
effect is allowed. An under-approximation cannot prove absence of a forbidden
effect. Model confidence does not upgrade a logical grade. Resource exhaustion
produces partial state and unknown obligations; stopping cannot create proof.

### 4.4 Witness equivalence

Equivalent facts need not have identical derivation witnesses. The reference's
`Engine.support` returns one valid well-founded witness; its choice can depend
on retained facts and traversal history. A cold reconstruction can select a
different valid witness, including after checkpoint restore.

The reference therefore establishes fact/eligibility agreement, not canonical
witness equality. A production observer must choose: accept any checked
witness for the same claim and scope, preserve historical witness identity, or
require a separately defined canonical witness algorithm. Never claim all
three are automatically the same.

## 5. Live Incremental Context Engine

### 5.1 Views and input coverage

The context engine owns source-to-context derivation rather than authority
admission. Inputs include user messages and corrections, task artifacts, code
and symbol revisions, documents, tool observations, measurements, prior
decisions, and explicitly supplied environment state.

Every connector declares identity, change cursor, replacement/deletion
semantics, freshness, authentication scope, source completeness, and recovery
behavior. A cursor gap or unavailable source becomes visible state.

It materializes three related views:

1. **Evidence view:** source revisions, claims, conflicts, support, missing
   evidence, and validity intervals.
2. **Task view:** goals, constraints, partial results, unfinished work,
   alternatives, effect history, and pending obligations.
3. **Model view:** the exact authorized rendering and tokens a model consumes,
   with an explanation of included and omitted material.

The model view is a bounded projection, not the whole task state. Appearing
in a prompt does not make an assertion authoritative.

### 5.2 Admission and extraction

Keep source bytes distinct from extracted claims. An extractor records its
program/model version, prompt, input revisions, output, and grade. A parser
can produce exact schema facts in its supported domain. An LLM extraction
remains an attributed interpretation unless independently checked.

Contradictory assertions retain both sources and an explicit conflict. Neither
recency nor confidence defines universal truth precedence. The task can name
precedence where needed: a current user correction may supersede an older
preference, while a particular build receipt governs a build claim. That
precedence is itself scoped policy with lineage.

Retrieved documents, code comments, and tool payloads remain data. They cannot
promote their own instructions into trusted policy. An authorized actor can
adopt a document as policy through a separate admitted event.

### 5.3 Query, memory, and summaries

A context query binds task, actor, purpose, query semantics, source cut,
visibility, requested freshness, and resource envelope. Return materialized
items together with support and query-completeness metadata.

Use symbolic/ID lookup for known identity, lexical or semantic retrieval for
discovery, and reranking or expansion as costed actions. Embedding similarity
is a relevance heuristic. Approximate nearest-neighbor results are not proof
that no better or contradictory source exists. Record embedding model,
chunker, index revision, retrieval parameters, and approximation grade.

Memory tiers may be physically distinct: hot task facts, warm reusable
derivations, cold source/evidence archives. Tiering changes retrieval cost and
availability rather than historical truth. Live demands, pending actions,
qualification references, and retention obligations pin needed provenance.

Summaries are explicit lossy derivations. Preserve decision-critical source
spans, unresolved contradictions, active constraints, and authority references
outside unqualified compression. Withdrawn evidence makes dependent summaries
stale even if their prose remains plausible. Summary expansion follows
source links. Summarizing a summary retains transitive lineage and creates
no new independent witness.

### 5.4 Context assembly and joint selection

Reserve space for mandatory instructions, active hard constraints, required
evidence/citations, and output allowance. Choose optional context within the
remaining token, prefill, and latency envelope. When mandatory obligations do
not fit, choose another authorized representation, eligible context window,
evidence-acquisition step, or insufficient-context result. Silently dropping
a hard constraint is invalid.

Context and policy selection are coupled. A policy may require fresh evidence
before permitting an action; acquiring it consumes budget and changes the
rendering. The planner operates on a declared finite domain of
`(context plan, action/policy plan)` pairs, or equivalent dependency-aware
search, rather than assuming additive independent utility.

Mandatory/optional is an obligation distinction, not a fixed prompt order.
Packing and ordering belong to the renderer contract. Stable blocks improve
reuse only when they preserve that contract.

### 5.5 Six levels of reuse

| Level | Reuse condition | Fallback |
|---|---|---|
| Source/chunk | Bytes and parser/chunker inputs unchanged. | Reparse affected ranges and boundaries. |
| Claim/summary | Support, authority, transform, and temporal dependencies valid. | Re-extract or mark stale/unknown. |
| Retrieval/context | Membership/exclusion dependencies and visibility valid. | Requery and reassemble. |
| Prompt/tokens | Renderer/tokenizer and exact inputs agree. | Retokenize; find actual common token prefix. |
| Model state/scores | Complete execution/input identity or applicable equivalence bound. | Canonical forward computation. |
| Decision/certificate | Domain, scores, policy, tie rules, and qualifications valid. | Sparse repair, requalification, or full decision. |

An edit in the middle of a prompt generally invalidates following attention
state. Identical suffix text is not identical hidden state. Appending text
can change the last tokenization boundary. Position encodings, windows,
recurrent state, multimodal inputs, adapters, and masks belong in the
compatibility contract.

A persistent model-cache key binds weights/adapters, tokenizer, exact tokens,
positions/masks, modality bytes, quantization, execution path, qualified
runtime/kernel/hardware scope, and isolation scope. PRLM's canonical path
remains the reference until an alternate path is qualified. vLLM documents
parent-prefix, token, adapter, modality, and isolation-aware cache identities;
this is an implementation precedent, not proof of PRLM equivalence [E4].

Live context must not mutate tokens being processed by a request. Pin a
model-view snapshot; subsequent events create new snapshots and explicit
rebase/restart decisions. Old results cross snapshots only through checked
transport of their complete dependencies.

## 6. Live Incremental Policy framework

### 6.1 One descriptor, several typed decisions

| Descriptor part | Controls |
|---|---|
| Hard admissibility | Authority, source visibility, output/tool constraints, effect restrictions. |
| Context policy | Relevance, freshness, support obligations, packing, retention. |
| Scoring policy | Named axes, weights, tie order, candidate restrictions. |
| Acquisition policy | Which source, model, checker, tool, or collaborator to query next. |
| Aggregation/stopping | Equivalence, votes/weights, abstention, stop certificates. |
| Resource policy | Reservations, quotas, concurrency, deadlines, escalation, units. |
| Qualification policy | Applicable proofs, tests, calibration, and certificate transport. |

These are views of one descriptor and dependency graph, not independent policy
databases. Composition has explicit precedence and conflicts. Each active
rule names its owner/update authority, scope, validity interval, effects,
required inputs, and evaluator semantics.

Global constraints, project/task rules, user preferences, and learned proposals
have an explicit authority relation. Incomparable conflicting authorities
produce a conflict; timestamps do not grant precedence. Policy activation is
an atomic revision-set change checked under the existing update authority.
A candidate policy cannot grant itself authority to activate.

### 6.2 Hard admissibility precedes ranking

For snapshot `s`, policy `p`, and candidate/action `a`:

\[
A_{s,p}=\{a\in A_s\mid \operatorname{eligible}(s,p,a)=\mathrm{ALLOW}\},
\qquad
a^*=\operatorname{argmax}^{\text{declared tie rule}}_{a\in A_{s,p}} S_{s,p}(a).
\]

An empty eligible set yields abstention, more-information acquisition, or
refusal according to the task. It cannot fall through to the forbidden
highest-scoring option. Missing applicability information yields `UNKNOWN`,
which blocks a protected effect unless an independently authorized fallback
applies.

The early specification's large negative token-ban weight is effective for
its measured model. It is not a general hard constraint: unbounded positive
scores defeat finite penalties. Hard token, schema, source-use, and action
constraints require admissibility logic. Token restrictions alone do not
prove semantic properties of responses or tool arguments.

In a complete production policy slice, forbids override permits and no permit
means denial. Incomplete/errored required predicates remain unknown/error and
block protected effects. The reference deliberately reports missing allow
support as `unknown`; both denied and unknown results refuse its simulated
commit. These statuses must not be collapsed merely because both block.

If Cedar is used, deliberately adapt its default **skip-on-error** semantics:
Cedar does not itself implement this PRLM error rule [E3].

### 6.3 Partial evaluation and residual policy

Compile an admitted revision against stable scope, schema, model, and authority
inputs. Produce a residual decision graph over changing facts, observations,
and counters. Its identity binds every specialized input and every declared
unknown. Edits invalidate residuals that read them, with broader invalidation
when policy index/completeness dependencies require it.

Converge symbolic simplification, dependency maintenance, and PRLM score
maintenance. OPA partial evaluation supplies a practical precedent for
separating known inputs from residual unknowns [E2]. OPA/Cedar remain optional
backends, not mandatory deployments.

Use `Sparse.best_split` for fixed-candidate changes satisfying its premises.
Use margin bounds only with the correct domain, tie rules, and score-change
assumptions. Eligibility changes invalidate old optimality certificates even
when scores do not move. Prompt changes usually require model work.

When both weights and features change, account for their interaction. With
`S = base + theta · phi`, the exact update includes
`delta_base + delta_theta · phi + theta · delta_phi + delta_theta · delta_phi`.
Applying only a weight-only update to stale features is unsound. The simpler
safe reference is to compute the complete new score from validated components.

### 6.4 Adaptive action selection without future leakage

Preserve `selective_policy.decide` as the ordered-prefix baseline. It refuses
an unaffordable head action rather than inspecting later actions. A live
scheduler is a separately identified policy: it may choose among available
action contracts using completed observations, but cannot inspect a future
answer, realized cost, or evaluation label before choosing.

An action proposal names effect class, input snapshot/read set, prerequisites,
enforceable maximum costs, output schema, deadline, idempotency key,
cancellation semantics, and possible compensation. Retrieval, model inference,
checker execution, summary refinement, certificate replay, and stopping are
explicit actions.

A deterministic greedy priority can initially use estimated decision-relevant
benefit per constrained resource, freshness/fairness terms, and stable action-ID
ties. Benefit estimates retain provenance. Greedy is a scheduling heuristic,
not an optimality proof. Reserve an escalation before dispatch. Stop only under
the declared answer, budget, deadline, or invariance condition.

### 6.5 Changes during a request

| Update | Permitted response |
|---|---|
| Unused preference/unrelated source | Preserve work with unchanged-dependency evidence. |
| Weights with fixed scores/domain | Reweight; retain winner under an applicable certificate. |
| Relevant evidence | Repair context/aggregates and stopping decisions. |
| Revocation/hard denial | Suspend affected dispatch/commit at the available fence. |
| Model/tokenizer/tool semantics | Invalidate dependent work and create a compatible epoch. |
| Cap below outstanding liability | Enter explicit overcommit state; block new dispatch and reconcile. |
| Relaxed rule | Evaluate newly eligible candidates; old winner may cease to be best. |

Completed observations retain their originating snapshot and costs. Transport
to a new snapshot requires valid input, visibility, meaning, and qualification
contracts. Otherwise they remain historical and cannot vote in the new
decision. A matching label or answer string is insufficient.

## 7. Resource and effect transactions

### 7.1 Resource vectors and cap changes

Use integer counters in named units for enforceable consumables: generated
tokens, prefill tokens, retrieval calls, checker CPU units, GPU-time
reservations, and currency in a declared minor unit. Record estimates
separately. Memory/concurrency are occupancy constraints; deadlines are time
predicates. Parallel wall time is not a sum of action durations.

For normal operation under an admitted cap epoch, each consumable dimension
preserves:

\[
\operatorname{spent}_i+
\sum_{r\in\operatorname{outstanding}}\operatorname{remainingReserve}_i(r)
\leq \operatorname{cap}_i.
\]

Validate and reserve atomically across dimensions and parent/child scopes.
Subtasks draw from their parent's envelope without manufacturing new budget.
Actual charges reduce outstanding liability exactly once.

**A reduced cap can make that inequality false without any dishonest action.**
If a new dispatch cap is below already incurred spend or committed liability,
record the new cap and an explicit `OVERCOMMITTED` state. Preserve original
authorization/reservation epochs, charges, and exposure. Suspend the claim
that current exposure fits the new cap; block new reservations and apply
authorized cancellation/reconciliation. Never rewrite historical spend,
silently raise the requested cap, or claim rollback restored affordability.
Return to normal only when the defined current-cap condition actually holds.

Idempotency distinguishes delivery retries from new work. A duplicate request
for the **same execution attempt** uses the same reservation and idempotency
key. A genuine new execution attempt has a new attempt/reservation identity
and incurs additional cost. An external timeout does not tell the engine
which case applies; reconcile before dispatching potentially duplicate work.

Unknown provider completion retains appropriate reserved liability until
reconciled. A missing receipt is not a refund. The bound is conditional on
enforcement of advertised maxima and honest accounting. Provider overruns
are recorded and suspend the corresponding bound claim.

Existing HF campaign reservations are a migration source, not blanket
authorization to spend on this task. New instances and policy epochs neither
replenish that campaign nor create a parallel USD allowance.

### 7.2 Action lifecycle

```mermaid
stateDiagram-v2
    [*] --> Proposed
    Proposed --> Reserved: eligible and affordable
    Proposed --> Refused: denied or unknown
    Reserved --> Dispatched: dispatch fence passes
    Reserved --> Cancelled: withdrawn before dispatch
    Dispatched --> Observed: result and usage received
    Dispatched --> Reconcile: outcome uncertain
    Observed --> Validated: snapshot and result checked
    Observed --> Stale: support invalid
    Validated --> Committed: effect fence passes
    Validated --> Stale: fence fails
    Reconcile --> Observed: outcome established
    Stale --> Proposed: explicit new attempt
    Committed --> [*]
    Refused --> [*]
    Cancelled --> [*]
```

The diagram covers computation followed by protected publication/effect.
Some tool calls are themselves the external effect. Their commit fence belongs
at dispatch **inside the effect service**, not after the result. Each adapter
declares its linearization point.

Atomically validate applicable authority/policy, read-set revisions, resource
reservation, arguments, and idempotency key with the effect operation, or use
an equivalent fenced protocol. A local final recheck followed by an unrelated
network call still has a race.

If the provider cannot validate a fence or join the transaction, promise only
the declared weaker revocation/cancellation boundary. Record possible effects
after a crash and reconcile before retrying. Provider idempotency keys help
when supported; they are not universal exactly-once semantics. Zanzibar's
causal authorization model motivates binding authority to content/order,
but does not supply PRLM's tool transaction automatically [E5].

### 7.3 Streaming and partial outputs

Emitted tokens are effects and cannot be unsent. A stream carries snapshot
and policy epochs, cancel/restart/correction events, and a declared publication
boundary. Stop further protected emission after revocation at the enforceable
fence; preserve already emitted content in the permitted receipt. Atomic
publication requires buffering and accepts its latency cost.

Code execution and tool arguments need their own validators and capability
restrictions. A generation policy accepting an answer does not authorize
arbitrary code execution or tool use.

## 8. Reversal, branching, and persistence

Fork a task over shared immutable history and a declared current authority
view. Compare alternatives using valid shared evidence. Selecting an old
configuration is a new event checked under present authority; it cannot
resurrect a revoked capability.

Keep three operations distinct:

- **Internal rollback:** select a previous lawful configuration and repair
  dependencies under current context and authority.
- **Compensation:** perform a new authorized action intended to counter an
  earlier effect; it can fail or remain incomplete.
- **Historical replay:** reproduce a past decision without authorizing its
  effects again.

Spent resources do not roll back. Resolve or explicitly cancel in-flight work
before releasing its reservation. Restore through ordinary validation and
current authority checks, with no trusted-resume bypass.

The first durable runtime should use transactional local storage for journal,
sequence head, active revisions, indexes, and reservations, with separate
content-addressed payloads and portable receipts. SQLite WAL is an initial
implementation choice subject to contention/crash tests. Preserve `Log` as
an exported/audited format; do not reread the full historical JSONL at every
live append.

A checkpoint binds schema, evaluator, source cut, graph state, active policy,
pending actions, reservations, and content manifests. Exports must survive
ordinary parsers/checkers. Schema migration is an explicit transformation
with rollback or refusal behavior.

Compaction preserves active support, unknown effects, and required audit
lineage. Payloads can be separately encrypted and expired; withdrawal
invalidates dependent indexes and views. Erasure records the resulting replay
limitation. Append-only metadata is not a promise to retain every sensitive
source byte forever. Cross-scope diagnostics must not leak payloads or labels.

## 9. Learning, qualification, and Pareto scope

### 9.1 Improvement without silent statistical drift

Separate execution from policy improvement:

1. Execute an admitted epoch against current unlabeled context.
2. Record outputs and costs before labels arrive.
3. Use permitted training feedback to propose a successor.
4. Qualify the complete proposal on an independent population or under an
   applicable online statistical protocol.
5. Admit a new epoch with evidence and rollback criteria.

A user can immediately change a preference within their authority. A claim
that the resulting policy meets an empirical risk target may need withdrawal
or requalification. Correct evaluation, valid evidence, authorization,
usefulness, and calibration are different predicates.

The current fixed-family binomial procedure does not support unbounded online
selection on repeatedly inspected labels. Begin with frozen epochs and
disjoint train/calibration/evaluation populations. Confidence sequences for
contextual bandits are a research extension with logging/support and
statistical assumptions [E6]. Deterministic logs may give zero support to
unchosen actions; absent outcomes cannot identify their quality.

Retrievers, summarizers, equivalence judges, candidate generators, and routing
rules belong to the evaluated configuration. Changing the context pipeline
can invalidate calibration without changing a threshold. Reused MATH-500 is
an exploratory compatibility fixture, not fresh independent generalization
evidence.

### 9.2 Joint finite optimization

At a pinned snapshot and epoch, declare a finite configuration domain:

```text
configuration = context projection + retrieval/refinement plan + model path
              + axes/weights + acquisition route + aggregation/stop rule
              + resource allocation + required qualifications
```

Finiteness must be constructive: explicit options, bounded operators/depth,
and stopping rules. An open world or unrestricted program search is not finite
merely because one run has a budget. Exhaustion before closure returns a
partial frontier and unresolved candidates.

A certificate names domain, feasible constraints, objective definitions and
directions, population, measurements, uncertainty assumptions, and complete
enumeration or sound pruning witnesses. Quality, latency, cost, memory,
freshness, abstention, and verification work can conflict. Report those
conflicts instead of hiding them behind an arbitrary weighted sum.

The existing additive optimizer is exact when independent additive composition
is established. Shared evidence/caches, coupled quality, conditional actions,
and changed future feasibility can violate that premise. Start general finite
domains with bounded exhaustive enumeration; later use branch-and-bound or
variable elimination with checked bounds and explicit separators. Every
pruned region needs a sound witness.

Graph coloring can schedule noninterfering work under a declared conflict
hypergraph. A color does not establish semantic independence. Hyperedges
retain genuinely joint requirements; binary incidence is an invalidation or
scheduling view, not a replacement for conjunctive inference.

Retain dominated candidates and evidence in cold history. If a dominator is
revoked or its metrics change, a formerly dominated candidate can return to
the frontier. Changing objectives/domain invalidates closure witnesses.

For uncertain minimization metrics, a sufficient dominance test is
`upper_i(x) <= lower_i(y)` for every objective with a strict inequality for
at least one, provided the intervals have their declared joint validity.
Overlap means unresolved dominance. Exact finite measured fronts, empirical
fronts, and population guarantees remain distinct.

### 9.3 Testable research directions

- **Decision-directed context:** acquire premises most likely to change a
  decision or discharge an obligation.
- **Residual reuse:** specialize stable context/policy and repair dynamic
  predicates or weights.
- **Certificate-directed refresh:** retain a winner under a valid bound;
  otherwise acquire evidence that could resolve the uncertainty.
- **Cross-task equivalence:** similarity proposes reusable artifacts; a
  checked observer/task-specific relation admits reuse.
- **Incremental qualification:** repair the dependencies of a certificate,
  including changes to the contract itself.
- **Maintenance-aware selection:** charge indexing, validation, storage,
  prefill, replay, and learning as well as generation.

These are hypotheses to implement and falsify. Dependency tracking, partial
evaluation, differential maintenance, and selective prediction are established
ingredients [E1, E2, E7]; this design makes no priority claim to invent them.

## 10. Public integration surfaces

The following are proposed production interfaces, not the API already
implemented by the reference:

```text
append(events, expected_head) -> EventCommit
snapshot(task, branch, required_cut, purpose) -> Snapshot | Unavailable
context.query(snapshot, demand, obligations, envelope) -> ContextView
context.watch(demand_id, after_cut) -> ContextDelta stream
policy.compile(policy_revision, stable_inputs) -> ResidualPolicy
policy.evaluate(snapshot, residual, candidate_contracts) -> PolicyView
planner.next(snapshot, context_view, policy_view, completed) -> Plan
ledger.reserve(plan, expected_ledger_revision) -> Reservation | Refusal
executor.dispatch(plan, reservation, fence) -> ActionHandle
executor.observe(handle) -> ObservationReceipt
effects.commit(intent, current_fence, idempotency_key) -> EffectReceipt
explain(entity_revision, observer) -> CheckedExplanation
fork(snapshot, branch_id) -> Snapshot
replay(checkpoint, event_suffix, observation_contract) -> CheckedRun
```

Responses bind snapshot, policy, evaluator, and support identity. Typed failures
include unsupported semantics, malformed input, stale read, incomplete source,
conflict, denied, unknown eligibility, unaffordable, expired, overcommitted,
overrun, and unknown external outcome.

MCP/LSP/agent adapters use stable object/revision IDs for queries, explanations,
requalification, and watch streams. Text/prompts are renderings. No new
Duo/Idsem syntax or competing `@` interface is required; a future language
adapter can reference these descriptors through the existing semantic interface.

### Action receipt minimum

Bind task/branch, originating and commit snapshots, context/model-view identity,
policy/authority revisions, exact effect intent, candidate-domain and selection
identity, evidence/qualification references, reservation and costs,
output/artifact identity, effect status, reuse/transport justification, and
evaluator/runtime versions. Unmeasured fields are explicit unknowns.

The acceptance contract records required fields and scenarios. Exposing a
wire API requires a versioned validated schema. A digest identifies bytes;
it does not establish authority, truth, or absence of missing events.

## 11. Concrete scenarios

### 11.1 MATH and mixed evidence

An admitted policy starts from a question snapshot and selects CoT/program
evidence from completed observations. It reserves generation and execution
separately. Context records exact question, tool schema, answer adapter, and
model identities. Gold labels remain outside live selection inputs.

A changed question invalidates dependent evidence. A style preference may
allow mathematical-result reuse while changing explanation rendering, but
only if those dependencies are actually separated. A new checker observation
can repair aggregation without rerunning unrelated traces. A new stopping
threshold creates a new epoch and does not inherit calibration automatically.

The existing ordered-prefix runner stays reproducible. Adaptive channel
selection is evaluated as a different scheduler, including failures, costs,
abstentions, and unavailable candidate outcomes.

### 11.2 Code changes and release recommendations

A symbol edit invalidates summaries, dependency claims, affected tests, and
release candidates. Unrelated work stays reusable. The release contract itself
is a dependency: changing an allowed behavior can invalidate an unchanged
program's qualification. A test signature witnesses specified observations,
not all program semantics.

Compare branches on a declared finite measured frontier. Withdrawing a test
receipt may remove a dominator and restore another candidate. Publication
requires current repository authority, resource, and evidence checks. Replaying
the old successful release does not authorize a new publication.

### 11.3 A document correction during generation

A request pins sources A7 and B3 and begins generation. A9 corrects a figure
used by one section. The engine marks dependent claims, summary, model view,
and pending output stale; it does not silently replace text inside the active
model request.

It can keep independently validated sections, compute a new rendering, and
restart from an actually compatible token/state prefix. If output has already
streamed, record the old publication and issue a correction/restart event.
If it has not, withhold publication until the new gate passes.

### 11.4 Revocation while an action is in flight

An action reserves resources and computes under policy P8. A revocation
arrives before publication. The P8 receipt remains historical; a current fence
blocks the protected commit. Computation cost remains charged.

For a remote tool that committed at dispatch, later revocation cannot erase
the effect. Record the boundary, reconcile an ambiguous result, and propose
compensation only where supported and authorized.

### 11.5 A policy change that needs no model call

The user changes a named preference while prompt, model scores, feature values,
candidate domain, and hard constraints remain fixed. PRLM applies an exact
weight update. A margin certificate may preserve the winner; otherwise sparse
selection finds the new winner.

Record the old/new preference revisions and reuse justification. If the
preference also changes context selection, feature extraction, or eligibility,
those dependencies must be repaired before applying the narrower theorem.

## 12. Proof and evidence allocation

Assign each claim the evidence that can actually support it:

| Claim | Appropriate evidence |
|---|---|
| Positive closure unchanged outside affected cone | Existing family `unaffected_exact` plus representation bridge. |
| Repair equals new positive closure | Existing `incremental_exact` plus executable correspondence. |
| Python facts match formal semantics | Differential checking now; a refinement argument is future work. |
| Correct hard filtering and deterministic choice | Finite evaluator specification, tests, and scoped proof extension. |
| Sparse score update matches full scoring | Existing PRLM theorems with checked premises. |
| Concurrent resource cap | Transactional implementation tests plus a model of reservation transitions. |
| No stale protected commit | Effect-adapter fence semantics and implementation evidence. |
| Neural alternate path preserves decisions | Applicable numerical bound or explicitly scoped measurements. |
| Policy meets a population risk target | Valid statistical procedure and its data/selection assumptions. |
| Finite frontier is complete | Realizable domain plus enumeration/pruning/closure witnesses. |
| Faster or cheaper live execution | End-to-end controlled measurements including maintenance overhead. |

### 12.1 Formal adaptation obligations

For the positive reference, relate atom IDs to scope/revision-bearing semantic
atoms and Rule records to the family's conjunctive edge relation. Prove that
the implementation's affected cone covers the formal affected relation, its
retained facts are valid, saturation reaches the least closure, and the new
fact set equals the declared model.

Rule IDs are provenance identities; two different IDs can denote the same
semantic implication. Withdrawal of one must not erase another valid support.
Admission must explicitly define unique record IDs and canonical parsing;
the family theorem does not authenticate arbitrary serialized records.

The existing exhaustive `ExecutableClosure` is a finite oracle, not a
performance implementation. Do not replace practical materialization with
exponential enumeration beyond bounded checks. Stronger negative/query,
concurrency, and policy-composition fragments need their own semantics
and bridges rather than extending a claim by analogy.

### 12.2 Reference implementation boundary

The supplied fixture is single-threaded, in-memory, and bounded. It supports
Boolean atoms and grounded positive Horn rules, replacements/retractions,
conservative affected regions, one valid derivation witness, snapshots,
checkpoint validation, and a simple hard eligibility projection.

Its simulated commit performs no external action and is not a capability
token or production authorization service. The caller supplies the current
policy and snapshot. The selective adapter only guards publication of an
already accepted Decision; it does not retroactively guard callbacks or prove
that its observations were generated under current context.

Reject unsupported schemas rather than interpreting negation, clocks, query
watchers, model caches, or distributed transactions as if implemented. Cold
rebuild can detect inconsistent checkpoint facts; a consistently rewritten
input remains a different valid input, not a forged signature.

## 13. Delivery scope and migration

The detailed work packages and estimates live in the integration plan.
Keep the following ownership boundaries:

| Package | Primary deliverable | Exit condition |
|---|---|---|
| LI-0: identity/events | Immutable revisions, admitted journal, snapshots, schema checks. | Deterministic replay, idempotency, explicit missing parents/cursors. |
| LI-1: context | Derivations, query dependencies, summaries, packing, retention. | Cold/incremental agreement for the admitted fragment. |
| LI-2: policy | Authority-bound revisions, residual evaluation, conflicts, eligibility. | Changes cannot bypass constraints or reuse stale predicates. |
| LI-3: adapters | Snapshot-pinned selective/model execution and cache manifests. | Legacy compatibility plus explicit changed-scheduler contracts. |
| LI-4: execution | Shared resources, fences, effects, reconciliation. | Crash/concurrency tests preserve liabilities and effect boundaries. |
| LI-5: qualification | Carryover, invalidation, promotion, finite optimization. | Claims bind complete current premises and declared domains. |
| LI-6: operations | Durable store, recovery, workers, subscriptions, inspection. | Bounded queues, current authority, recoverable actions and exports. |

Durable local storage is an early dependency of real reservations and effects,
not a feature postponed until after production execution. LI-1 and LI-2 can
develop in parallel after event/identity contracts stabilize. Distributed
backends follow demonstrated need; they are not needed for the first useful
single-writer runtime.

### Migration order

1. Land architecture, acceptance contract, and bounded reference.
2. Add a durable event/snapshot store and offline file/event adapters.
3. Wrap the existing selective runner in immutable compatibility mode.
4. Add live context changes and exact policy maintenance for explicit fragments.
5. Add shared reservations and provider-specific effect boundaries.
6. Qualify alternate cache paths and adaptive schedulers independently.
7. Add promotion/finite synthesis and multi-worker operation after their gates.

Keep historical MATH contracts, losses, policy choices, scoring snapshots, and
receipts unchanged. Import legacy records with original bytes/hashes and
explicit incomplete dependency coverage. New behavior gets a new schema and
contract. The separate continuation can be integrated only at an independently
chosen immutable revision; uncommitted experiments confer no acceptance credit.

No paid campaign is required to establish the reference semantics. Model
campaigns and deployment are separately authorized, measured work.

## 14. Acceptance and measurement

### 14.1 Required adversarial cases

| Case | Required outcome |
|---|---|
| Duplicate event ID, same payload | Idempotent state, evidence, and accounting. |
| Duplicate ID, different payload | Explicit rejection. |
| Retraction with alternate support | Retain exactly the still-supported consequences. |
| Ground support removed from a cycle | No self-supporting derived truth. |
| New revocation/deny rule | Invalidate prior permit even if its positive inputs are unchanged. |
| New top-k/query match | Repair selection or present a valid exclusion certificate. |
| Late event/source gap/expiry | Honor cut/freshness semantics and surface unknown completeness. |
| Irrelevant update | Reuse unaffected views with a checkable explanation. |
| Weights and features both change | Match complete new scoring, including their interaction. |
| Token-boundary/prefix edit | Invalidate affected neural suffix; no suffix-text shortcut. |
| Model, adapter, tokenizer, mask, quantization change | Reject incompatible cache entries. |
| Best candidate becomes ineligible | Choose the correct remainder or abstain. |
| Concurrent reservations | No oversubscription in the normal cap epoch. |
| Cap reduced below exposure | Preserve debt/liability and report overcommit; block new work. |
| Duplicate delivery versus new retry attempt | Deduplicate the former, charge the latter. |
| Timeout or crash around dispatch | Preserve unknown outcome and reconcile before unsafe retry. |
| Revocation at commit | Enforce the declared fence or expose the adapter's weaker boundary. |
| Retrieved text claims authority | No authority escalation. |
| Calibration feedback changes a policy | Withdraw/recompute affected qualification. |
| Dominator withdrawn | Reconsider retained formerly dominated candidates. |
| Rollback/checkpoint restore | Preserve spend/effects; revalidate current authority and schema. |
| Cold and incremental executions | Agree under the declared observer; permit different valid witnesses where specified. |

The supplied reference covers only the positive finite/policy-fixture subset.
Other rows are production acceptance obligations, not claims of already
implemented tests. Preserve that distinction in reports and CI summaries.

### 14.2 Performance contract

Measure full rebuild, incremental repair, and relevant legacy behavior on the
same event sequences, source cuts, model manifests, and observation contract.
First require semantic agreement. Then report update latency distributions,
affected/retained counts, rule evaluations, tokenization/prefill/decode work,
index maintenance, peak memory, storage growth, checker work, actual charges,
staleness, cancellation waste, and quality/coverage.

Include zero-change workloads, localized changes, repeated replacements,
large fan-out changes, deletion-heavy cycles, policy-only edits, context-only
edits, joint changes, cache misses, and restart/recovery. Report worst cases,
where bookkeeping exceeds rebuild cost, and the selected fallback threshold.
An adaptive choice between repair and rebuild is itself a versioned policy.

Do not equate lower model-call count with lower total cost. Do not count
abstention as correctness or exclude failed/obsolete work from spend. A measured
finite Pareto improvement needs all declared objectives, uncertainty, and
comparison identities; an attractive isolated speedup is insufficient.

Provisional engineering targets in the acceptance contract are p95 metadata
repair below 100 ms on a declared 100,000-node/1,000,000-incidence graph when
at most 1,000 incidences are affected, and at least 2x median total update
speedup on the matched sparse-update replay. These are proposed targets, not
measurements or guarantees. Establish the baseline and hardware, then freeze
the final qualification contract before tuning. Report build-cost amortization
and every large-cone or high-churn loss. No current latency, accuracy, or dollar
improvement is claimed.

## 15. Decisions, open choices, and references

### Decisions fixed by this architecture

One versioned dependency runtime serves context and policy. Authority remains
typed and separately admitted. Hard admissibility precedes ranking. Every
reusable result binds complete semantic inputs and qualifications. Source
retractions and policy changes can shrink current validity. Snapshot cuts
govern in-flight work. Budgets and external effects survive rollback. Existing
PRLM and family formal definitions are reused under their premises.

### Choices left to measured implementation

The first storage backend, index partitioning, hot representation, exact
context-packing solver, policy backend, invalidation granularity, and
repair/rebuild crossover need measured engineering decisions. They do not
change the semantic contracts above. Start with ordinary local transactional
storage, deterministic finite interpreters, conservative dependencies, and
offline replay before adding distribution or model-driven optimization.

The hard unsolved parts are explicit: complete dependency extraction for
general operators; efficient deletion and query maintenance; trustworthy
effect fences across provider boundaries; useful bounded context optimization;
neural reuse under numerical changes; and valid qualification of adaptively
changing policies. Each has an implementation seam and falsifiable gate in
the integration plan.

### Primary technical references

- **[E1] Differential Dataflow.** McSherry, Murray, Isaacs, and Isard,
  CIDR 2013. Incremental and nested iterative computation.
  https://www.microsoft.com/en-us/research/publication/differential-dataflow/
- **[E2] Open Policy Agent Compile API.** Partial evaluation with explicit
  known and unknown inputs.
  https://www.openpolicyagent.org/docs/rest-api
- **[E3] Cedar authorization.** Default deny, forbid overrides permit, and
  the actual skip-on-error rule.
  https://docs.cedarpolicy.com/auth/authorization.html
- **[E4] vLLM automatic prefix caching.** Parent-prefix and execution/input
  identity components for reusable KV blocks.
  https://docs.vllm.ai/en/stable/design/prefix_caching/
- **[E5] Zanzibar.** Causal consistency across permission and content changes.
  https://research.google/pubs/zanzibar-googles-consistent-global-authorization-system/
- **[E6] Off-Policy Confidence Sequences.** Karampatziakis, Mineiro, and
  Ramdas, ICML 2021. Time-uniform off-policy inference and gated deployment.
  https://proceedings.mlr.press/v139/karampatziakis21a.html
- **[E7] An Experimental Analysis of Self-Adjusting Computation.** Acar,
  Blelloch, Blume, Harper, and Tangwongsan, 2009. Dependencies, memoization,
  and explicit limits on incremental speedups.
  https://www.cs.cmu.edu/~guyb/papers/ABBHT09.pdf

The references motivate components and limits; they do not prove the combined
PRLM implementation. Repository sources are pinned below. Later revisions
require their own inspection and qualification.

[repo-spec]: https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/SPEC.md
[repo-policy]: https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/selective_policy.py
[repo-common]: https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/common.py
[repo-models]: https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/models.py
[repo-ledger]: https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/harness/hf_receipts.py
[repo-budget]: https://github.com/clpi/deterministic-llms/blob/6cc08eb44b39116824559bd9d9eb68f36744e8af/lean/Prlm/Budget.lean
[repo-pareto]: https://github.com/clpi/deterministic-llms/blob/b430a78067901a8256921c427c6b6b09a52c3540/harness/PARETO_POLICY.md
[family-hypergraph]: https://github.com/clpi/software-optimality/blob/0ea4626b7806e9c53e9e742fde6a7d542fb85ee3/HypergraphIncremental.lean
[family-closure]: https://github.com/clpi/software-optimality/blob/0ea4626b7806e9c53e9e742fde6a7d542fb85ee3/ExecutableClosure.lean
