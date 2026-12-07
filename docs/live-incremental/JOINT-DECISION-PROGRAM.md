# PRLM: jointly maintained context, policy and execution

Status: executable reference integrated on the post-campaign baseline
`578aab0bb86667ef5bab2351d87747887dd9befb`. The architecture authority remains
[REACTIVE-CONTEXT-POLICY.md](../../REACTIVE-CONTEXT-POLICY.md). This document
defines the stronger composition contract and connects its implementation,
independent checks, real retained data and remaining production boundaries.

## 1. The unit of optimization is a complete decision

The framework now chooses a qualified **context and an observation-contingent
policy together**. It can retain tradeoffs, solve a rational distribution over
those joint choices, record one chosen member, reserve its actual execution,
and follow its original continuation after observing the result. Every step
uses the existing Runtime, Definition, Receipt, Registry and Journal.

A context is useful through the decisions it enables. Optimizing its isolated
relevance or compression score can discard the context that permits the best
downstream action. Optimizing each route independently can likewise discard a
choice that becomes best when another route or constraint interacts with it.
Those are semantic errors in decomposition, even if each individual optimizer
is internally exact.

The joint domain has elements `(c, π)`: an exact context packet `c` and a full
policy `π` whose predictive model is explicitly conditioned on that packet.
The evaluator maps the context metrics and attainable policy payoff envelope
into one declared metric space. An eligible joint choice satisfies context
obligations, source qualification, policy hard constraints and model binding.
Preference selection then operates over the resulting complete alternatives.

For a permitted monotone objective `Uθ` and an attainable envelope `E(c,π)`, pure
selection has the form

\[
 \min_{(c,\pi)\in\mathcal D_{\mathrm{eligible}}}
 \max_{v\in E(c,\pi)} U_\theta(v).
\]

Chance expectations and adversarial alternatives retain their different
interpretations. The envelope contains attainable model outcomes; coordinatewise
worst values are not silently substituted for an attainable joint payoff.
Randomization uses the declared environment-information contract: the current
implementation assumes the environment observes the sampled pure policy.

Four claims remain independently visible:

| Claim | Required evidence |
| --- | --- |
| The candidate is represented correctly | Exact context, source definitions, current read dependencies and original continuation witnesses. |
| The candidate is optimal in the declared problem | Closed finite domain, complete interpreter work, supported ordering and independently checked selection. |
| The predicted metrics describe the intended world | An admitted model/evidence qualification; a solver cannot manufacture this qualification. |
| This action can execute now | Current permission, exact request identity, resource reservation and dispatch claim. |

The original source corpus' primitive-decomposition direction applies here:
one semantic mechanism can have many projections. A prompt, a factor table,
a contingent frontier and a resource balance are interpreters over shared
identities. The language does not need new unrelated context or policy object
models. For Idol, compiler-facing integration should use semantic IDs,
descriptors and the established compiler interface; this change introduces no
new language keyword or competing compiler protocol.

## 2. One graph, with explicit interpretation boundaries

```mermaid
flowchart TD
    H["Admitted history"] --> K["Knowledge and permissions"]
    K --> C["Context alternatives"]
    K --> M["Qualified models and factors"]
    C --> J["Joint feasible choices"]
    M --> J
    J --> S["Pure or mixture selection"]
    S --> W["Recorded original witness"]
    W --> E["Reserve and claim"]
    E --> O["Observed outcome"]
    O --> H
    O --> T["Settle and advance"]
    T --> W
```

Each node has a stable semantic identity, a versioned interpretation and tracked
reads. Facts may change; their historical receipts do not become current merely
because they remain available. A new best alternative can invalidate an old
winner. An equal value with new supporting evidence can renew a receipt without
requiring all value consumers to reevaluate.

The new supported `Reader.evidence` operation exposes definition and provenance
fields whose contents are actually covered by the tracked evidence identity.
It deliberately omits global revision and snapshot fields: those can change on
unrelated edits, so exposing them as if they depended only on one node would
make incremental evaluation unsound.

| Interpreter | New responsibility | Reused kernel |
| --- | --- | --- |
| `joint_decision.Joint` | Condition each policy on an exact context; compose metrics; retain alternatives; select pure or rational mixtures. | Context compiler, contingent frontiers, shared mixture geometry, Runtime. |
| `incremental_factor_policy.FactorPolicy` | Optimize arbitrary finite scoped interactions under an explicit sum law. | Existing Pareto pruning, Runtime dependencies and derivative protocol. |
| `factor_cascade.Cascade` | Import the complete audited HF domain and preserve its qualification under live edits. | Original archive auditor, FrozenCascade, FactorPolicy, Runtime. |
| `live_decision.Session` | Persist a chosen member and original continuation; compose outcomes with accounting. | Journal, exact generation adapter, existing Actuator. |

The older additive optimizer remains the original experiment's independent
certificate authority and a compatibility path. Its analysis sources and
historical artifacts are unchanged. The new adapter admits its measured domain
into the shared Runtime; it does not create another current-state store.

## 3. Context-conditioned policy synthesis

`Joint` accepts explicit cases linking a declared compiler layout to a
context-conditioned contingent frontier. Each case has a premise binding the
exact request bytes/IDs, model, tokenizer and predictive model records. Changing
those semantics makes the old premise stale. Compilation budgets and preferences
remain separate tracked inputs when they do not change the predictive model.

The optimizer does not require a layout to win the compiler's standalone utility
query. It reads the layout's independently checked qualification, rendering and
whole-prompt tokenization. This preserves contexts that are globally useful.
Unmodeled declared layouts, missing or stale bindings, unknown qualification,
incomplete source frontiers and exhausted construction caps remain explicit
unresolved work. They cannot be relabeled as a completed optimum.

Source pruning constrains downstream interpretation. If a source frontier
minimizes cost, a downstream transformation that rewards higher cost can make a
previously discarded policy optimal. The implementation therefore admits only
nonnegative, direction-preserving metric maps across a reused frontier. A new
incompatible objective requires a different source interpretation retaining the
necessary distinctions.

Preference changes reuse the joint feasible frontier and mixture geometry.
Context permission changes can reuse unchanged encoding while recomputing
eligibility. Predictive model changes require requalification. These are
different changes with different invalidation behavior.

The [joint API and controls](JOINT-DECISION.md) include a strict counterexample:
the context chosen by standalone utility is worse under the complete policy
objective. Independent exhaustive enumeration checks multi-stage chance and
adversarial models, not only one-step score tables. Rational mixing can operate
across different contexts as well as different policies under one context.

## 4. Interacting factors and reusable search work

The factor interpreter declares finite variables, their alternatives, exact
signed rational metrics, metric directions, scoped factor tables and row
omission semantics. Its objective vector is

\[
 V(x)=\sum_f \phi_f(x|_{\operatorname{scope}(f)}).
\]

A factor may involve one variable, several interacting variables, or the entire
finite assignment. Thus an additive sum of scoped factors does **not** imply
that variables can be optimized independently. Hard interactions can be encoded
by ineligible rows; missing evidence can be encoded by unknown rows. The model
must explicitly declare which interpretation omission has.

The implementation compiles a balanced factor tree into ordinary graph nodes.
At a subtree `T`, the separator consists of variables appearing both inside and
outside `T`. It retains a Pareto frontier **for each separator assignment**.
A cheaper partial assignment can replace a more expensive one only when the
outside can interact with them in the same way.

That condition is the core proof obligation. The included counterexample gives
cost `50` after independently pruning a locally attractive choice, versus cost
`1` with separator-aware composition. The formal module proves compatible-join
coverage, boundary projection, prefix extension and monotone-observer laws.
Separate subset/refinement laws preserve attainability, so an invented better
row cannot count as a valid reduction.

Equal full metric vectors retain one canonical assignment plus the number of
assignments represented by that vector. This count is not the number of all
policies tied under a particular partial or zero-weight objective. Counts
multiply only across compatible child assignments, with shared separator
variables fixed; no join-path multiplicity is presented as a new decision.

An edit affects the leaf and its ancestors, leaving unrelated subtrees reusable.
Preference and compatible limit changes affect selection without rebuilding
the frontier. At a capped join, the evaluator retains the processed-pair cursor
and its pruned prefix. A larger budget resumes when its children and
interpretation are unchanged. An edited child invalidates that cursor.

The default checked derivative executes the reference operation too. The work
receipt distinguishes reused pairs, repair visits and reference visits. An
explicit trusted derivative mode can remove reference work under that version's
accepted correctness obligation. Cold reconstruction remains an independent
semantic check, and a restarted process rebuilds caches. No unaudited persistent
search state becomes a second history.

This follows the established family of multiobjective variable-elimination
methods; see [Roijers, Whiteson and Oliehoek (2013)](https://www.cs.ox.ac.uk/publications/publication9758-abstract.html).
Their convex-coverage optimization depends on its observer assumptions. PRLM
retains the Pareto distinctions required by its admitted monotone constraints;
it does not replace every feasible frontier with a convex hull indiscriminately.

## 5. Real retained-domain integration

The importer runs the original complete artifact audit, including receipts,
retained judgments, source inventory, domain reconstruction and independent
certificate checks. It reads the frozen DEV metric table and converts its seven
subject choices to unary factors. Its original explicit separability law makes
that lowering valid.

The qualification definition pins the **entire canonical admitted binding**.
Changing a factor withdraws the recorded-table qualification. Editing an
`expected_sources` fact cannot bless those new values under the old import.
An audited reimport creates a new binding. This prevents a self-relabeling
metric table while preserving ordinary counterfactual optimization.

The [reproduction receipt](../../results/joint-decision/factor-cascade-review.json)
checks the actual retained cascade:

| Check | Observed result |
| --- | --- |
| Finite assignment domain | `38^7 = 114,415,582,592` routes. |
| Full Pareto result | All `418` vectors, canonical witnesses and equal-vector assignment counts match the original certificate. |
| Initial construction work | `6,048` row-pair visits plus `266` factor-row scans; the original sequential certificate records `21,470` prefix expansions. |
| Frozen matching query | Same all-`strong_only` route; DEV vector `(321237 tokens, 24 errors, 9 abstentions)`. |
| Frozen 80% and 90% token queries | Both remain infeasible at their declared DEV coverage requirement. |
| Preference/query changes | Zero factor-pair visits; selection is reused or reevaluated. |
| First, middle and last factor edits | `3`, `4`, and `4` tree evaluations versus `13` for cold reconstruction; exact canonical cold equality. |
| Root cursor `16 → 32` | `16` reused and `16` new pairs; checked mode additionally executes `32` reference visits. |

The work counts describe these implementations' declared operations; they are
not a ratio of end-to-end production throughput. The receipt records diagnostic
single-process timings separately. Separator size and frontier size may grow
exponentially, and the Runtime still copies and hashes whole state.

No new inference, provider job, label or TEST selection was used. These are
retained observed DEV counts, with the original exploratory reused-benchmark
designation. Future model accuracy, tokenizer behavior and provider execution
equivalence require their own qualification. The result preserves the campaign's
negative findings instead of inventing a better learned router.

## 6. A selected policy survives execution as that policy

`Session.admit` records the exact current pure selection or a supplied draw from
the exact rational mixture. Its contract contains the original selection,
frontier, geometry, context, source witness tree, route and authority evidence.
A choice identity cannot be redrawn. Exact retries return the historical result;
changed request bytes conflict.

The continuation is an executable witness, not an invitation to optimize again.
Suppose a branch occurs with probability `1/2` and incurs loss `10`. The root
expected loss is `5`; the policy can satisfy a root bound of `5`. Applying that
same bound again inside the reached branch changes the problem. The Session
follows the original child witness and preserves its original allocation.

Expected limits and hard resource bounds also remain distinct. A sampled member
can exceed an expected loss bound while remaining a valid sample. Its generation
still reserves the exact output ceiling through the Actuator, and actual charges
remain enforceable under the current resource pool.

Preparation and its choice transition commit atomically. Dispatch rechecks the
live guard against the same intent identity. Settlement and path advancement
commit atomically. If completion is known but the branch, model or source is no
longer interpretable, actual cost is still recorded and the choice enters
`reconciliation-needed`. Unknown completion retains liability and advances no
semantic path. A duplicate outcome cannot settle or advance a completed step
twice.

The [execution API](LIVE-DECISION.md) documents the full protocol and tests using
the actual `LM.generate` interface with a deterministic injected completion.
This reference binds one chosen context packet throughout that rollout; a
changed prompt or model needs a new qualified choice. Randomness is supplied
and recorded, not authenticated. Cancellation and selective retries do not
automatically inherit the original distribution's expected guarantee.

The current Journal is the local transaction boundary. Actual remote exactly-once
execution, cancellation after dispatch and target-side revocation require an
adapter-supported provider protocol. A schema or hash is not authentication
against an untrusted writer with permission to replace the entire graph.

## 7. Generality comes from laws and adapters

The framework's reusable parts are the change, information, composition,
qualification and effect contracts. Domain adapters instantiate those laws.

| Domain | Context projection | Decision representation | Necessary domain obligation |
| --- | --- | --- | --- |
| Retrieval and agents | Claims, permissions, exact model packets, missing evidence. | Joint context/tool/verification/abstention alternatives. | Qualified effects of context changes; source admission and provider driver. |
| Compilers and builds | Source/IR descriptors, targets, assumptions and provenance. | Interacting transformations, specialization alternatives, validation continuations. | Semantic preservation and target/numeric laws. |
| Scheduling and routing | Capacity, topology, workloads and commitments. | Scoped interactions, resource-constrained routes, contingent failure handling. | Correct cost/capacity model and external reservation semantics. |
| Scientific analysis | Observations, uncertainty and model premises. | Experiment selection, inference, comparison and follow-up policy. | Statistical qualification and appropriate uncertainty observer. |
| Workflows and operations | Task state, outstanding work, permissions and actual costs. | Observation-contingent programs with recorded choices. | Idempotency, unknown-completion reconciliation and compensation protocol. |
| Authorization and publication | Current authority, coverage, artifact and proof evidence. | Allow/deny/unknown with explicit enforcement action. | Authenticated ingress, ownership and revocation fencing. |

These mappings define integration obligations, not claims that all adapters ship
in this patch. A new domain can reuse the kernel without importing LLM-specific
prompt or scoring assumptions. A new solver must declare its observer, complete
domain or residual, admissible transformations, and refinement/evidence contract.

The next substantive boundaries are structural in-memory storage, authenticated
source connectors, distributed cuts, qualified adaptive model promotion,
provider-enforced effects, and richer cyclic/risk interpreters. Their gates
remain in the canonical architecture. Exact finite solving, live invalidation,
real retained-data integration and execution witness preservation now form one
reviewable reference pipeline.
