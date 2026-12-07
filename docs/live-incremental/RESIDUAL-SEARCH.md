# Retained search over changing evidence

PRLM now keeps the unfinished computation as data. A search contains a finite
implicit domain, its partition into regions, concrete evaluated assignments,
current bounds, and the evidence supporting those bounds and assignments.
More work refines that same partition. A changed premise can reopen a region
that a previous feasible solution dominated.
`admit(assignment)` also accepts a complete proposal from a previous solution,
baseline, generator, or user. It constructs the required split path and invokes
the current evaluator; supplied proposals do not carry trusted metric values.

This is implemented in [`residual_search.py`](../../harness/residual_search.py)
and [`residual_bounds.py`](../../harness/residual_bounds.py), using the existing
`Runtime`, `Definition`, `Receipt`, and `Journal`. There is no second cache,
dependency graph, state database, or execution authority.

## What became possible

The old finite controller enumerated a prefix of complete assignments. It
correctly reported the omitted count, but it did not retain a structured
description of those assignments or a cursor that could continue their search.
The new controller represents the whole product domain without materializing
it. Complete evaluations may contain arbitrary interactions among factors.
Factors describe the domain; they do not impose additive evaluation semantics.

Each live region has one of these interpretations:

| Status | Current meaning |
|---|---|
| `open` | Work remains; the region has not been ruled out. |
| `blocked` | A complete assignment has been admitted, but evidence leaves its result unknown. |
| `point` | A complete, currently eligible assignment has a concrete result. |
| `excluded_point` | An evaluated assignment is currently ineligible. |
| `excluded` | Expression constraints or query bounds exclude the whole region. |
| `covered` | A currently eligible assignment strictly dominates every possible metric vector in the region. |

Only `open`, `split`, and `point` geometry states are persisted. Exclusion and
coverage are recomputed views. The geometry and original choices survive a
revoked permission, corrected measurement, removed source, or changed query.
An unknown result is never converted to an infeasible result to close a search.

The regression suite includes a coupled 40-factor binary problem with
1,099,511,627,776 assignments. Forty splits and one complete evaluation certify
its entire candidate frontier, covering the other 1,099,511,627,775 assignments.
The objective contains a product between factors, so the implementation is
not relying on additive evaluation. This is a synthetic case with strong
interval bounds, not a general complexity or model-performance result.

## Domain, evaluator, and evidence

A `Problem` declares nonempty finite option lists and named metric directions.
Options are exact JSON values. Distinct values, including Boolean versus integer
values, retain their identities. Stable candidate IDs use the mixed-radix index
of the complete assignment. Search regions contain half-open ranges of option
indices, not approximate intervals over the option values themselves.

There are two evaluator modes:

1. **Expression programs** provide both complete evaluations and conservative
   bounds through one interpreter. The user cannot supply a competing point
   evaluator and an unverified lower-bound callback for the same program.
2. **Registered opaque evaluators** retain the existing pure, tracked callback
   interface. They can implement arbitrary coupled semantics. The search makes
   no bound-based pruning claim for them and can eventually enumerate the finite
   domain. A missing evaluator result still blocks completion.

Numeric expression forms are `lit`, `var`, `read`, `at`, `add`, `sub`, `neg`,
`mul`, `min`, `max`, and `if`. Predicates include `bool`, `le`, `lt`, `eq`,
`and`, `or`, and `not`. `at` selects an expression by option index, allowing
arbitrary JSON options to map to numeric measurements or evidence-dependent
expressions. Addition, multiplication, minimum, maximum, conjunction, and
disjunction accept multiple operands.

All arithmetic uses exact integers or `[numerator, positive_denominator]`.
Multiplication checks all four endpoint products; it does not assume positive
costs. Unknown numeric sources yield no interval. An admitted source can also
contain `{"range": [lower, upper]}`. That range is an explicit premise; PRLM
does not infer a confidence interval from an unexplained number. Repeated
variables and other correlations may make an interval loose, but never justify
narrowing it beyond the interpreter's conservative rules.

Source reads use the existing tracked presence and value observations. Known
branches avoid irrelevant reads; a missing source records its absence, so later
admission can invalidate the right bound or point. Sources may themselves be
ordinary computed nodes in the shared runtime.

## A coupled context and route example

Here a short context costs one unit but only permits the expensive route.
A full context costs four units and enables the cheap route. Selecting context
by its own cost would miss the best complete assignment.

With `PYTHONPATH=harness`, the executable API is:

```python
from incremental_runtime import Registry, Runtime
from residual_search import Problem, ResidualSearch, register

runtime = Runtime({}, {}, register(Registry()), scope="joint-decision")
search = ResidualSearch(runtime)
program = {
    "metrics": {
        "cost": ["add",
            ["at", "context", [["lit", 1], ["lit", 4]]],
            ["at", "route", [["lit", 0], ["lit", 100]]]],
    },
    "constraints": [["or",
        ["eq", ["var", "context"], ["lit", 1]],
        ["eq", ["var", "route"], ["lit", 1]]]],
}
search.configure(
    Problem("joint", {"context": [0, 1], "route": [0, 1]},
            {"cost": "min"}, program),
    preference={"mode": "weighted", "weights": {"cost": 1}},
)
result = search.advance(20)
assert result["objective_bounds"]["upper"] == 4
assert search.audit_cold(result)["verified"]
```

The numeric costs in this example are declared semantics. An application can
instead register a coupled evaluator that reads admitted tokenization, latency,
qualification, and route measurements. The pure evaluator must not make a
model call or perform a remote action while the optimizer evaluates it.
Observations and effects belong to the existing admission and execution APIs.

## Resumption and exactness

`advance(additional_work)` adds split or point-admission steps to the existing
cut. It does not interpret the argument as a replacement cap on an enumeration
prefix. The deterministic scheduler does not inspect its remaining allowance.
Under unchanged semantic premises and the same stopping goal, three additional
steps followed by two give the same state as five additional steps. Already
evaluated feasible assignments remain available as incumbents.

The allowance counts geometry steps, not wall time, bound arithmetic,
dependency validation, state copying, or certificate construction. These costs
are visible through Runtime statistics and measurements. Cut classification
and snapshot construction still scan retained data; this implementation does
not claim total update cost proportional only to the changed dependency cone.

`advance(work, goal="value")` can stop when the selected scalar objective value
is certified. The default `goal="frontier"` continues toward the complete
candidate frontier. Certificates report these distinct conclusions:

| Field | Guarantee within the admitted finite problem |
|---|---|
| `selected_value_exact` | The feasible incumbent's objective value is optimal. |
| `canonical_selection_exact` | The declared tie-breaking selection is established over the full candidate frontier. |
| `frontier_complete` | Every eligible nondominated candidate identity is represented. |
| `enumeration_exhausted` | Every complete assignment has been admitted for evaluation, even if some evaluations remain unknown. |
| `finite_domain_infeasible_established` | No assignment in the declared domain can satisfy the admitted constraints. |

For a nonnegative weighted objective over oriented metrics, each open or
blocked region contributes an optimistic lower bound. The best feasible
assignment supplies the upper bound. Their difference is the certified gap.
An unavailable required bound yields an unknown gap, including when costs may
be negative. A zero-weight coordinate does not need a numeric bound to bound
that scalar objective.

The optimistic corner of a metric box is never returned as a realizable
candidate. Distinct equal-metric assignments cannot be removed through weak
dominance. Thus a zero scalar gap may precede discovery of all tied identities,
and complete frontier certification may precede full enumeration.

## Updates, restart, and counterfactuals

- `update_sources(updates, remove=...)` admits external facts through Runtime
  or the existing Journal transaction path.
- `reweight(preference=..., bounds=...)` changes the query while preserving
  search geometry and complete evaluations. Query constraints are applied before
  choosing a feasible pruning witness. This matters for a new lower bound that
  excludes a previously dominant low-cost candidate.
- `select()` rechecks the retained cut against current dependencies and does
  not expand geometry.
- `admit(assignment)` evaluates a nominated configuration in the same domain,
  retaining the rest of the search cut. This permits useful baseline incumbents
  before bound-first exploration reaches its first complete assignment.
- `counterfactual(...)` forks the current state, applies alternative premises
  or preferences, and optionally advances that fork without changing the live
  search.
- `ResidualSearch.durable(journal, branch)` resumes a persisted search. Every
  mutation uses the existing journal's expected-head transaction. Currentness
  checks also fence read-only, zero-work, complete, and blocked search results
  against an advanced durable branch.

Changing the factor inventory or expression program calls `configure()` and
establishes a new domain. This version resets that search's geometry; it does
not claim incremental domain-insertion reuse. Previously issued certificates
remain historical and cannot validate as current. Ordinary source changes do
not require reconfiguration.

## Certificate and proof boundaries

`verify_certificate()` reconstructs the exact binary partition from its root,
rejecting omitted, duplicate, overlapping, or unreachable children. It validates
point and bound definition identities, receipt contents, and the common cut;
recomputes expression bounds and point values from their recorded source
observations; and checks pruning, selection, coverage, and gap arithmetic.
Required absence observations must be present in the trace. An unsupported
extra guarantee field is rejected.
All receipts must agree on repeated source observations and support identities.
Read and existence observations must agree on presence, included node receipts
must match their direct readers, and overlapping membership observations must
agree. Independently replayable bounds with contradictory source values cannot
be combined into one certificate.

Recorded observations remain premises. A self-consistent forged observation is
not authenticated by its hash. `validate_current()` checks the live runtime
and durable head; `audit_cold()` reconstructs an uncached runtime and reexecutes
the complete retained computation, including opaque evaluators. Neither is an
atomic fence for a later external effect. Effects use the existing execution
protocol and its admission checks.

[`Prlm.Search`](../../lean/Prlm/Search.lean) adds kernel-checked results for:

- Disjoint binary splits and coverage derived from a checked tree.
- Signed integer interval interpretation and concrete finite factor ranges.
- Feasible strict-dominance witnesses and constraint exclusion.
- An executable closed-cut checker whose successful result establishes the
  full candidate Pareto frontier, preserving equal-metric identities.
- Lower/upper objective bounds, a closed optimality gap, and composition of
  an abstract deterministic advancement function.

The proof checker computes expression bounds; it does not take a final
frontier or global optimality assertion as a premise. Its examples reject
boundary splits, hidden equal-metric candidates, and infeasible dominators.

The Lean semantics use signed integers, exact context values, binary arithmetic,
a comparison conditional, constraints of the form `expression <= 0`, and
minimization coordinates. Python additionally supports exact rationals,
unknown or ranged sources, general predicates, option lookup, and maximization
through sign orientation. There is no proved Python-to-Lean refinement,
callback/world-truth theorem, or proved equivalence of the Python scheduler
to the abstract Lean advancement function. Tests and cold replay qualify
those implementation boundaries separately.

## Contingent planning improvements

The existing contingent interpreter now compiles positive-support successors
reachable from the actual query. `total_nodes` remains the theoretical state,
horizon, and resource product; `compiled_nodes` counts installed reachable
definitions. A million-unit resource capacity no longer consumes a small
compilation cap before the root's immediate successor is installed.
The bounded reachability pass still runs on every solve outside Runtime
evaluator counters; zero evaluator calls do not mean zero preparation work.
Preparation can change installed definitions and compilation metadata. Durable
applications must stage those changes with the observation/query update and
commit the complete delta. The composed generation example uses the existing
`commit_edit` transaction helper, then checks a fresh Journal restart against
the admitted terminal plan. A locally prepared checkout must not be mistaken
for an already persisted branch state.

An action's `consume` vector is its admission reservation. An outcome can
declare `actual_consume`, coordinatewise bounded by that reservation. Its branch
receives the remaining resources after actual consumption. With capacity 10,
a reservation of 8 can settle at 2 on an easy outcome, allowing a subsequent
8-unit action; a hard outcome can settle at 8 and stop. Omitting
`actual_consume` retains fixed-consumption behavior. These are model resource
semantics, not evidence that a remote provider actually consumed that amount.
An explicitly supplied partial vector defaults unspecified resources to zero.
The separate latent-transition input schema in `lower_beliefs` is unchanged.

The frontier also retains concrete observation-labelled policy trees before
changing enumeration caps. Their actions, guards, resources, probabilities,
and continuations are reinterpreted against the current model. Storing old
metrics alone would be unsound. `checkpoint()` admits these trees in Runtime;
`retention_updates(plan)` supplies validated updates for an existing Journal
transaction. `attach()` retains the current feasible trees when changing caps.

This repairs the reproduced regression in which cap 2 returned cost 0 while
cap 3 lost that incumbent and returned cost 25. The new general residual
controller resumes geometry; the contingent frontier still restarts its capped
combination enumeration and explicitly reports `enumeration_resumed: false`.
Its retained-tree work is separate from the combination allowance.

Both contingent interpreters use operation version 2. A version-1 durable
snapshot is historical evidence, not a current version-2 computation. Import
its ordinary program and admitted facts into a new Runtime, then call current
`Planner.configure()` and `Frontier.attach()`. If necessary, export the program
using its pinned old interpreter first. Current registries do not silently
rename old definitions or accept old source qualification receipts.

## Prior work and the contribution here

Incremental multiobjective search and certified Pareto optimization have clear
prior art. [MOPBD*](https://arxiv.org/abs/2108.00710) reuses prior path-search
work under changing costs. [Certified multiobjective MaxSAT](https://arxiv.org/abs/2501.17493)
provides proof logging for Pareto-optimal results. [Selecting Computations](https://proceedings.mlr.press/r10/hay12a.html)
studies metalevel decisions about which computations are worth performing.
PRLM does not claim to have invented those individual ideas.

The concrete contribution in this repository is their integration with one
evidence-dependent runtime: retained search geometry, retractable exclusion,
pure coupled evaluators, exact arithmetic, source-sensitive receipts,
counterfactual branches, durable restart, and existing execution accounting.
The current search scheduler uses scalar bounds for weighted objectives and
deterministic index ordering otherwise. It is not a learned or Bayes-optimal
value-of-computation policy. Worst-case search remains
exponential. Universality of syntax does not imply efficient optimization or
accurate world models.

## Historical Hugging Face evidence

The completed HF campaign remains frozen at commit
`578aab0bb86667ef5bab2351d87747887dd9befb`. Its original manifest binds source and
documentation as well as raw outputs. Updating that manifest to approve new
code would erase the distinction between the measured implementation and a
later one.

`python harness/verify_historical_cut.py --audit --scoring` checks the current
immutable evidence bytes and replays the original complete verification from
that exact reviewed source cut. It now delegates to the shared
`verify_hf_reviewed_cut` adapter, preserving both the current scientific closure
and every pinned campaign contract. Exact historical source bytes and current
regular evidence files form an isolated offline view without a Git fetch. The
469-file original cut and all four scoring bundles still verify. New runtime
tests qualify the new implementation separately; they do not turn historical
HF accuracy into a claim about a new optimizer or fresh generalization.
