# PRLM: live context and policy as reactive decision programs

Status: architectural integration and executable reference. This document extends
the architecture in [LIVE-INCREMENTAL.md](LIVE-INCREMENTAL.md). The implementation
builds on the same Runtime, Registry, Definition, Receipt and Journal introduced
in [GENERAL-RUNTIME.md](docs/live-incremental/GENERAL-RUNTIME.md). The implementation
baseline is `3ab53203ea88384f7694910b349ad298a598a052`.

## 1. The architectural ruling

**PRLM should maintain an evidence-bounded model of an evolving situation and a
program for acting within it. Context, policy, planning, qualification and
execution are projections of one versioned semantic dependency graph.**

The core object is a reactive program: it has current information, permitted
interventions, possible observations, remaining resources, pending obligations,
and a continuation. New evidence changes both what the program knows and what it
should do next. Some changes preserve a result, some permit an algebraic repair,
and some require rebuilding a region under a different interpretation.

The previous general runtime supplies useful foundations: dynamic dependencies,
absence and query membership, provenance renewal, replay and finite coupled
configuration ranking. The stronger architecture supplies the missing semantics:
source completeness, contradictory evidence, event-time validity, subscriptions,
compositional changes, contingent decisions, partial observability, and the
transaction between choosing an action and recording its outcome.

These are interpretations over shared mechanisms. A relational query, a belief
update, a policy value node, a release guard, an inference checkpoint and an
execution resource balance belong to the same dependency and identity system.
An adapter cannot create a second notion of a current fact or silently establish
its own authority.

### Design commitments

1. **One semantic graph and one admitted history.** Every mutable input,
   interpretation, objective, scope, clock and authority premise has a versioned
   identity. Operational storage can have indexes and publication tables, but
   those tables do not become competing sources of semantic truth.
2. **Meaning precedes representation.** An integer cost, a probability, an
   information state and a resource reservation have distinct laws. JSON is the
   reference transport; a future columnar, tensor or native representation must
   preserve the relevant observer and laws. A hash is an integrity projection,
   not the meaning or authenticity of the underlying object.
3. **Context is observer-relative.** A retrieval user, a verifier, an adversarial
   planner and a resource scheduler may require different projections. A single
   prompt string cannot stand in for all of them.
4. **Policy is a program with a continuation.** A rule table and a ranked finite
   configuration are useful special cases. General policies inspect information,
   acquire evidence, branch on observations, consume resources and reconsider.
5. **Change has an interpretation.** Replacement, signed insertion/retraction,
   temporal advancement, source correction, permission revocation and model
   revision are different operations with explicit propagation laws.
6. **Every result carries its scope.** Feasibility, optimality, model validity,
   source coverage, statistical qualification and permission to dispatch are
   separately checkable claims. One successful check cannot stand in for another.
7. **Cold interpretation remains the reference.** Specialization, caching,
   derivative maintenance, compiled plans and native kernels preserve ordinary
   semantics or expose a declared approximation and residual obligation.

The supplied project study, *State machines, world transitions, n-order effects
6*, motivates the observer/actor/premise distinctions and the separation of
observation, intervention, authority change and representation change. Its
research-level universal claims are not imported as implementation theorems.
The primitive-decomposition design likewise motivates separating semantic laws
from their convenient encodings.

## 2. The semantic envelope

A domain adapter declares the following parameters. The core does not secretly
fix them to text retrieval or LLM answer selection.

| Parameter | Question it answers | Examples |
| --- | --- | --- |
| World behavior | What transitions and observations can occur? | Deterministic transition, stochastic kernel, adversarial relation, timed event stream. |
| Information | What can this actor distinguish now? | Complete state, a history residual, a finite belief distribution, interval knowledge. |
| Actor/control | Who chooses an action or outcome? | User, policy, tool, environment, adversary, scheduler. |
| Premises | What makes this interpretation valid? | Source population, model revision, closed-world scope, authority, hardware, numeric law. |
| Observer | Which differences matter to this consumer? | Value, support, deadline, worst-case resource use, disclosed data, output bytes. |
| Objective | Which feasible behavior is preferred? | Exact weighted or lexicographic cost, Pareto order, risk bound, explicit user priority. |
| Change algebra | How does an update act on state? | Replace, signed bag delta, interval correction, state-machine transition. |
| Solver/evaluator | How is a result established? | Full evaluation, checked derivative, finite dynamic programming, bounded search, external proof. |

In conceptual notation, let `H` be admitted history, `Π` the interpretation and
premise bundle, and `O` the observer. A context projection is

\[
 C_{\Pi,O}(H)=\operatorname{interpret}_{\Pi,O}(H).
\]

An information state `z` summarizes the part of history sufficient for the
declared decision problem. A policy maps it, remaining resources `r` and named
preferences `θ` to an action and a continuation:

\[
 \pi_{\Pi,\theta}(z,r)
   = (\text{action},\ \text{continuation by observation},\ \text{evidence}).
\]

The model may predict observations. Actual observations enter only through a
subsequent admitted event. Simulation does not become measurement, and selecting
an action does not create the outcome that the model predicted.

The same contract can host finite or unbounded domains. Each interpreter declares
what it can decide and what remains unresolved. The shipped contingent interpreter
is exact for its declared finite information-state model, resource inventory and
horizon; its cap produces explicit unknown nodes. It does not establish an
unbounded optimum by enumerating a small prefix of a larger problem.

## 3. Live Incremental Context Engine

### 3.1 Source assertions and epistemic state

The implemented [live knowledge layer](docs/live-incremental/LIVE-KNOWLEDGE.md)
admits sources with explicit epochs and contiguous sequence numbers. An event
has an identity, source, epoch, sequence, typed payload and valid interval where
applicable. The journal also records when the event became known locally.

An assertion names a proposition expressed as ordinary JSON, an assertion ID,
support or refutation, and validity. A retraction names the exact prior assertion
it withdraws. Corrections create a new support generation. A source restart moves
to a new, previously unused epoch; earlier generations cease to count as current
evidence for that source. All of these remain replayable.

For a proposition, support and refutation are independent dimensions:

| Sufficient support | Sufficient refutation | Query result |
| --- | --- | --- |
| No | No | `neither` |
| Yes | No | `true` |
| No | Yes | `false` |
| Yes | Yes | `both` |

Quorum counts distinct declared sources. Repeating the same source's claim does
not create independent witnesses. Query configuration fixes the source
population, positive quorum, negative quorum and any closed-world interpretation.
Conflicting assertions stay inspectable with their source and event identity.
An authority-sensitive guard can map `both` to unknown and request resolution.

The result describes admitted evidence under a declared interpretation. The
reference accepts source identities from its trusted admission caller. A remote
source adapter still has to authenticate the channel, validate schema and
enforce ownership before using that interface.

### 3.2 Absence, coverage and time

An empty local query is insufficient to establish absence. The engine requires
coverage attestations for every selected source and the proposition scope,
valid for the current explicit clock and source epoch. The source declares that
its admitted history is complete through the relevant time; this declaration is
itself evidence with an identity.

Default semantics preserve `neither` for complete but empty evidence. An
explicit `absence_as_negative` interpretation can derive closed-world
refutation when its coverage obligation is met. A batch with a missing sequence
cannot become a new admitted cut, and stale epochs or expired coverage cannot
satisfy that obligation. A rejected batch leaves the prior cut intact. An adapter
that detects disconnection or missing outside events calls `invalidate_coverage`
to admit that newly known failure and atomically withdraw the source's coverage.
Fresh sequenced watermarks must reattest the affected scopes.

Clock advancement is an ordinary recorded event. It can expire assertions,
invalidate coverage, alter a policy, or prevent dispatch. The replay engine never
reads an unrecorded wall clock during a supposedly deterministic derivation.
Valid time and recorded time remain distinct, so a late correction changes what
is currently believed about an earlier interval without rewriting historical
decisions as if the correction were known earlier. The reference evaluates the
current projection at the admitted clock; arbitrary historical valid-time and
recorded-time queries remain a separate temporal-query interpreter.

The reference rejects a sequence gap atomically. A deployment may add a bounded
buffer and retransmission service, but must publish incomplete coverage until
the gap is repaired. Contiguity of one source stream does not imply a globally
consistent distributed snapshot.

### 3.3 Maintained projections and delivery

Two delivery guarantees serve different observers:

| Surface | Implemented guarantee | Recovery |
| --- | --- | --- |
| Knowledge subscriptions | Source mutations, query projection changes and ordered delivery facts commit together. | Replay/poll every admitted projection transition using durable cursors. |
| General graph watcher | Arbitrary computation roots are bundled and published against one current checked journal cut. | Reconcile to the latest cut after a crash; intermediate cuts may be coalesced. |

Both expose value and evidence observation modes. Equal output with replacement
support can remain quiet for a value consumer and notify an evidence consumer.
The general watcher preserves present-null versus absent. Its publications use
the existing journal publication table and do not modify semantic input state,
avoiding an update caused solely by publishing the update itself.

Consumers resume from durable sequence cursors and can receive a page again.
Consumer idempotency is therefore explicit. A source connector, file watcher or
stream consumer drives `admit` and `refresh`; the reference does not claim to
have deployed a background ingestion service for every provider.

### 3.4 Context assembly as a program

A model prompt is one projection of this context. Its dependency graph should
include candidate discovery, permission checks, deduplication, ranking,
obligation selection, compression, tokenization, packing and rendering. Each
stage exposes the assumptions that license reuse.

Mandatory content is a constraint. The system cannot drop it merely to produce
a shorter prompt. If required instructions, provenance or task inputs exceed
the model's available context after reserving output space, assembly returns an
infeasible demand or chooses a declared alternative. A summary inherits the
permissions, source support and epistemic limits of its inputs. Revoking an
input invalidates downstream summaries and embeddings wherever their use
depends on that permission.

Relational operators now implement reusable query maintenance. A full
tokenizer-aware prompt packer, permission-aware embedding store and native model
KV adapter remain domain adapters with their own acceptance gates.

## 4. Real incremental computation

The runtime now has three execution paths under the same node identity:

1. Reuse an old value when all observed inputs agree, renewing supporting
   evidence as needed.
2. Apply a registered derivative to the old result and prior observations,
   while reading current inputs through the same tracked Reader.
3. Run the ordinary evaluator when there is no derivative or it returns
   `REBUILD`.

For a declared update action `⊕`, the derivative obligation is

\[
 f(x\oplus\delta x)
 = f(x)\oplus Df(x,\delta x).
\]

The [change algebra](docs/live-incremental/CHANGE-ALGEBRA.md) extension checks
repairs against the registered reference evaluator's value and full current read
trace by default. Its children may reuse current caches; a separate `Runtime.cold`
audit starts from empty computation caches. An explicit trusted mode can omit
the reference execution for versioned derivatives whose
laws and tests are accepted. Arbitrary Python repair functions do not acquire
a proof by registering themselves.

The relational interpreter supports signed insertion/retraction deltas,
map/projection/filter, union, equijoin, grouped count and integer sums, distinct,
anti-join, and retained ordering with top-k selection. It retains excluded rows,
so withdrawing a top result can reveal a previously hidden candidate.

When both sides of a join change, the exact update contains all three terms:

\[
 \Delta(L\Join R)
 = (\Delta L\Join R)+(L\Join\Delta R)+(\Delta L\Join\Delta R).
\]

Multiplicity and zero crossings matter. Removing one of two equal supports
cannot remove the resulting row; removing the final match can enable an
anti-join row. The implementation validates nonnegative materialized
multiplicities while permitting signed changes.

This follows established compositional incremental-maintenance ideas, including
[DBSP](https://arxiv.org/abs/2203.16684), without claiming to implement that
system's entire query language or optimizer. Our new Lean module proves exact
derivative composition, a replacement fallback, identity forwarding, the
product cross-term, filter linearity and vector reservation/settlement laws.

There are separate measures for callback reuse, repaired operator contributions,
indexing, copying and persistence. The current reference still serializes full
JSON values and stores full journal snapshots. Less relational arithmetic is
a real improvement; it does not establish O(changes) end-to-end update time.

## 5. Live Incremental Policy framework

### 5.1 Policy as a compositional decision program

The implemented [contingent policy interpreter](docs/live-incremental/CONTINGENT-POLICY.md)
accepts ordinary versioned state and action descriptions. Each information state
declares available actions, safety/eligibility guards and any terminal value.
Actions declare resource consumption and either stochastic or adversarial
outcomes. Each outcome carries an observation, successor information state and
metric vector.

The compiler creates shared Runtime value nodes indexed by information state,
remaining steps and remaining named resources. Every alternative action remains
available for repair. A local change to an action, guard, probability or
continuation invalidates its relevant predecessor computations. An unrelated
context update can reuse the whole policy interpretation.

The reference supports exact rational stochastic calculations and exact weighted
or lexicographic additive preferences. Under an adversarial interpretation, one
actual worst branch is selected using the declared order; it does not manufacture
an unattainable metric vector from independent per-coordinate worst cases.

Resources constrain every reachable positive-probability or adversarial path.
Expected cost is useful as an objective, but it cannot replace a pathwise
capacity requirement. A risky branch cannot be hidden by averaging it together
with a cheap safe branch.

### 5.2 Information gathering has operational value

Consider a task with two possible latent conditions. A direct choice made now
must use the same action in both conditions. A measurement can reveal which
condition holds, after which two different follow-up actions become available.
The policy evaluates the cost of the measurement against the value of those
conditioned continuations.

The finite belief-state lowering performs exact Bayesian updates from a supplied
transition and observation model. Outcomes with the same observation merge
into one posterior. A policy cannot select a different action merely because
the simulator internally knows the hidden state. Metrics do not become extra
observations unless explicitly included in the observation model.

This information-state formulation follows the established
[POMDP planning construction](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf).
Correct arithmetic is conditional on the supplied probabilities, observation
law and state abstraction. Learning or qualifying those laws is a separate
context computation with its own data and statistical premises.

### 5.3 Completion and incompleteness

The result separates a usable incumbent from a completed optimization claim:

| Result | Meaning |
| --- | --- |
| `exact` | The declared finite problem is completely interpreted, with the selected continuation or terminal result. |
| `partial` | A feasible known continuation exists, while some alternatives remain unresolved. |
| `unknown` | The current computation cannot establish a feasible complete continuation or infeasibility. |
| `infeasible` | Every declared alternative is established infeasible in this problem. |

An undeclared horizon boundary is unknown. An explicitly supplied boundary value
defines an exact finite-horizon objective. A compilation cap leaves tracked
missing nodes; it does not silently truncate the world. Expanding the cap,
changing a domain or adding states is an explicit configuration revision.

A general solver adapter may additionally return certified lower/upper bounds,
a residual search frontier, approximation error or a finite proof that excludes
an implicit domain. Those are architecture contracts for future interpreters;
the current contingent solver does not fabricate such bounds.

### 5.4 Constraint and preference composition

Hard eligibility is interpreted before preference. Authority, source-use
permission, hard budgets, required evidence, safety conditions and task
obligations remain explicit predicates. A preference weight cannot buy its way
through an unsatisfied hard predicate.

Preference composition must respect the continuation algebra. Additive expected
metrics with one common weighted or lexicographic order permit the implemented
Bellman decomposition. A global chance constraint, CVaR objective, nonseparable
fairness requirement or multi-agent equilibrium needs a richer sufficient state
and an interpreter with the corresponding law. Treating each as an arbitrary
local score would break compositional correctness.

Policy code, interpretation, preferences and model parameters are normal
versioned graph inputs. A governance adapter can qualify a proposed revision in
an isolated branch, compare outcomes and promote it through an authorized event.
The policy under evaluation cannot create the authority needed for its own
promotion. Counterfactual replay preserves the distinction between an alternate
model and a changed external world.

## 6. Choice, execution and feedback

The implemented [local execution protocol](docs/live-incremental/REACTIVE-EXECUTION.md)
closes the local loop:

```mermaid
flowchart TD
    E["Admitted evidence"] --> C["Context projections"]
    C --> P["Contingent policy"]
    P --> G["Current decision guard"]
    G --> R["Joint resource reservation"]
    R --> D["Fenced local dispatch claim"]
    D --> X["Provider driver"]
    X --> O["Observed or uncertain outcome"]
    O --> E
    O --> S["Settlement and reconciliation"]
    S --> C
    C --> W["Durable observer deliveries"]
```

`prepare` validates a current decision for an exact action and reserves a vector
of named integer capacities. Its journal compare-and-swap commits the intent
and reservations together. Two competing writers from the same head cannot
both consume the same capacity.

A new `claim` transition reevaluates the decision at dispatch time and persists
a single worker claim with a monotonic local fence. It refuses a revoked action, expired intent,
different chosen payload or exhausted accounting state. A counterfactual branch
cannot dispatch using the original branch's inherited resource configuration.
An exact business retry returns its original historical outcome without a new
transition. That return is not fresh authorization to repeat a remote action.

`settle` records an admitted actual outcome and cost. Unknown external completion
holds the entire reservation pending reconciliation. A timeout cannot create
free capacity for a second attempt. An observed overrun is recorded as a breach,
with subsequent dispatch blocked while capacity is exceeded; the system does
not erase the charge to preserve an attractive accounting claim.

The provider driver must honor the stable dispatch ID and any target-supported
fence. The local claim is the reference linearization point. A revocation after
that point requires target-side fencing or cancellation to prevent an already
in-flight remote effect. This implementation performs no remote calls and does
not claim exactly-once behavior from a provider that offers no such contract.

Execution guards should distinguish authority and feasibility from the planner's
ranking. If a planner uses available resources, revalidation for an already
reserved intent must credit that intent's own hold. Otherwise the reservation
can make its own plan appear unaffordable. The integration example keeps those
roles explicit; a production resource-aware planner must encode this credit in
its ordinary tracked information state.

## 7. PRLM integration

| Existing PRLM mechanism | Role in the stronger architecture |
| --- | --- |
| Deterministic token determinant and exact score certificates | An inner decision interpreter with declared model/tokenizer/numeric premises. |
| Sparse reweighting and stability bounds | Specialized change operators whose reuse scope remains tied to the current prefix and score interpretation. |
| Shared content nodes and derivation provenance | Stable graph identities for alternative trajectories and their supporting inputs. |
| Selective evidence policy | A bounded sequential decision interpreter; its existing ordered-prefix and calibration semantics remain intact. |
| Coupled finite candidate Controller | A one-stage complete-configuration optimization view, including Pareto archives and exact rational preferences. |
| New contingent Planner | Multi-stage action/observation programs over shared state/resource value nodes. |
| New live Knowledge | Versioned evidence, source coverage, contradiction and temporal projections used by any interpreter. |
| New change-algebra operators | Exact maintenance of candidate relations, context joins, aggregates, exclusions and rankings. |
| Journal, watcher and actuator | Coherent persistence, observer publication, local effect intent, reservation and feedback. |

These are nested interpreters, not competing definitions of policy. The outer
policy can choose to retrieve, run a checker, request clarification, allocate a
model call, stop, abstain or continue. An inner decoder can remain deterministic
while the outer model represents uncertainty about tools or the environment.

An inference call is an effect with a declared ceiling and an observed result.
Its actual tokens, stop reason, model/runtime identity and evidence are admitted
after execution. Recorded observations can be replayed through this framework
without relabeling historical experiments or claiming new model performance.
Existing HF provider accounting remains authoritative for its real jobs; a new
driver must reconcile with it rather than charge the same job in an independent
money ledger.

## 8. Universal application through interpreters

| Domain | Information state | Policy continuation | Incremental changes |
| --- | --- | --- | --- |
| Retrieval and long-running assistants | Evidence graph, permissions, task obligations, pending observations | Retrieve, compare, verify, ask, answer, revise | Insert/correct/revoke sources; change goals and token budget. |
| Build and compiler systems | Source/IR facts, descriptors, analysis results, target laws | Specialize, transform, validate, rebuild, publish | Changed source region, target, assumption or compiler interpretation. |
| Incident diagnosis | Conflicting telemetry, hypotheses, source freshness | Measure, discriminate, intervene, observe recovery | Late events, sensor failure, hypothesis update, action feedback. |
| Workflow orchestration | Task state, capabilities, pending jobs, resource holds | Branch, retry when justified, compensate, wait, reconcile | Completion, permission changes, deadline and capacity changes. |
| Scheduling and routing | Queue, topology, availability, commitments | Assign, reserve, route, replan | Arrival, failure, capacity loss and objective revision. |
| Scientific and analytical computation | Data versions, uncertain model, assumptions and derived results | Choose experiment, update beliefs, compare models | Corrected observations, new evidence, model/metric revision. |
| Authorization and release decisions | Admitted authority, evidence, revocation coverage | Permit, deny, request evidence, defer, audit | Grant/revoke, expiry, changed artifact or proof. |

Each mapping requires a domain adapter and an observer contract. A new domain
does not need its own event store, cache invalidation engine or provenance
scheme. Domain-specific state abstraction, numerical behavior and authority
remain explicit enough to test.

## 9. Operational and specialization path

The evolution should preserve one semantic pipeline:

ordinary interpretation → tracked dependencies → checked repair → trusted
versioned derivatives → indexed/compiled operators → native representation →
distributed execution under a stronger cut contract.

The next scale boundary is structural storage. Persistent maps, shared immutable
blobs, columnar batches and incremental snapshot commitments can eliminate the
reference's whole-state serialization costs. An index must retain excluded
matches and support history needed by its observer. A compacted history must
retain enough tombstones and replay anchors to preserve revocation and absence
semantics.

Demand scheduling should combine deadlines, consumer priority, fan-out and
estimated repair cost. When source rate exceeds repair capacity, value observers
may coalesce intermediate cuts while event observers require durable backlog
and explicit lag. Cancellation is safe at pure computation boundaries; an
in-flight effect needs its provider protocol. Scheduler decisions and time
budgets must not silently alter exact semantic claims.

Physical parallelism can run independent graph regions, while publication binds
one coherent semantic cut. Distributed materialization needs source frontiers,
causal/transactional cut rules and authority revocation fencing. Local SQLite
serialization is useful evidence for the implemented single-journal protocol,
not a proof of a distributed deployment.

## 10. Acceptance and remaining work

Implemented code, tests, measurements and source hashes are recorded in
[REACTIVE-VALIDATION.md](docs/live-incremental/REACTIVE-VALIDATION.md) and its JSON
receipt. The reference now exercises actual source admission, conflicting
evidence, belief-conditioned policy choice, differential relational repair,
generic subscriptions and local execution feedback.

| Remaining work package | Concrete acceptance gate |
| --- | --- |
| Authenticated connectors and durable source buffering | Forged source/epoch refused; disconnect/gap recovery preserves coverage and ordering; ownership enforced at ingress. |
| Structural storage and large graphs | Sparse updates avoid whole-state copies; benchmark 10³/10⁴/10⁵-node and skewed-fan-out histories, with p50/p95/p99, memory and restart costs. |
| Advanced decision interpreters | Correct residual search bounds, richer risk constraints and cyclic infinite-horizon semantics, each checked against its declared model. |
| Context packing and model adapters | Mandatory input fit, permission propagation, tokenizer identity, output reservation and incremental/cold model-equivalence controls. |
| Provider execution drivers | Real idempotency/fencing or explicit duplicate risk; cancellation/reconciliation after ambiguous completion; no duplicated provider accounting. |
| Distributed cuts and scheduling | Fault-injected source partitions, lag, stale revocation, worker failure and recovery; no mixed-cut publication. |
| Learned model/policy promotion | Frozen evaluation populations, selection-aware uncertainty, fresh qualification after drift, governed promotion and rollback. |
| Executable formal refinement | Relate concrete Python/compiled state, canonical encodings and transaction protocol to the formal semantics, beyond testing and abstract laws. |

The governing success criterion is useful behavior across these domains with
the same core contracts. Every added specialization must reduce work or increase
expressible semantics while preserving the ordinary interpretation and its
observable qualifications.
