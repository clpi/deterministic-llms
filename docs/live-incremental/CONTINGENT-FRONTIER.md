# Objective-independent contingent frontiers

The implementation in `harness/contingent_frontier.py` adds a maintained policy
frontier to the existing contingent Planner. It consumes the same model, state,
action, query and preference facts. Every frontier, envelope and selection is an
ordinary Runtime computation with current receipts. It introduces no separate
model store, effect authority, event history or invalidation engine.

Before an `attach()` changes the finite combination caps, the frontier now
retains its concrete observation-labelled policy trees as ordinary Runtime
facts. It reinterprets their guards, actions, probabilities, branch resources,
and child policies under current evidence; old metric values are not trusted.
This prevents a larger enumeration cap from discarding a previously feasible
incumbent. `checkpoint(plan=None)` admits the current trees explicitly, and
`retention_updates(plan)` returns validated writes for a Journal transaction.
Call those before arbitrary model edits when preservation across that edit or
restart is needed.

Combination enumeration itself still restarts and reports
`enumeration_resumed: false`. Retained-policy validation is separate work from
`max_combinations`. A general controller with retained region geometry is
documented in [RESIDUAL-SEARCH.md](RESIDUAL-SEARCH.md). Per-outcome
`actual_consume` and reachable query compilation share the version-2 scalar
interpreter's contracts; old interpreter snapshots require explicit program
reconstruction and requalification.

## Why this interpretation exists

The original contingent interpreter chooses one continuation under one common
weighted or lexicographic preference. A changed preference can therefore affect
every predecessor value. A new hard tradeoff limit can require a continuation
that no old weighted objective selected.

For example, consider three complete policies with `(cost, error)` vectors
`(0, 10)`, `(5, 6)` and `(10, 0)`, both metrics minimized. The middle policy is
Pareto efficient but never uniquely best under nonnegative linear weighting.
Under `error <= 6`, minimizing cost selects that middle policy. Maintaining its
frontier once supports this later decision without reevaluating the model.

The new view separates two computations:

1. Model interpretation maintains complete contingent policies and their
   objective-independent payoff envelopes.
2. A small selection root reads the current preference and monotone metric
   limits, filters the frontier, and chooses a policy.

The frontier reads neither preferences nor limits. Reweighting or changing a
limit therefore recomputes selection while reusing all unchanged model/frontier
nodes. A local action or safety change still repairs the dependent frontiers.

## API

```python
import contingent_policy as C
import contingent_frontier as F
import incremental_runtime as R

registry = F.register(C.register(R.Registry()))
runtime = R.Runtime({}, {}, registry)
planner = C.Planner(runtime, namespace="task")
planner.configure(program, max_nodes=10000)
view = F.Frontier(planner)
view.attach(max_combinations=10000, max_envelope_points=10000)
plan = view.solve()

view.reweight({"mode": "weighted", "weights": {"cost": 1}})
view.set_limits({"error": 6})
limited = view.solve()
view.audit_cold(limited)
continuation = view.continuation(limited, "observed-symbol")
```

The final `continuation` call requires that observation to be in the chosen
policy's declared branches. It follows the child-policy identity selected by
the root plan. Reoptimizing a child independently under the original global
limit can violate the root plan's allocation of that limit across branches.
A subsequent admitted event invalidates the old receipt; live replanning must
use an explicitly updated information state and any residual commitments.

`Frontier` also exposes `root_key`, `frontier_key`, `limits_key`, `node_key`,
`validate_current`, and `counterfactual`. `solve` accepts `start`, `resources`
and `steps` using the existing Planner's query facts. `counterfactual` forks the
same Runtime and leaves live state unchanged.

`Planner.configure` owns and replaces the model namespace. A reconfiguration
therefore removes attached frontier definitions. Call `attach` explicitly after
that operation. Local `update_action`, `update_state`, `reweight`, tracked guard
changes, and `set_limits` preserve the existing attached graph.

## Chance policies and exact Pareto continuation

A controller policy is a deterministic executable observation-labelled tree.
The declared policy class chooses one available action at each observed history.
Randomized mixing between controller policies is not implicitly available; it
requires explicit chance actions in the model or an additional mixture solver.
Such mixing can improve an expected-metric constrained objective, so exactness
here is explicitly relative to the deterministic policy class. Each branch
references a child frontier node and a particular retained child policy. At a
chance action, the compiler considers the Cartesian product of feasible child
policies and computes exact rational expected metrics for each complete choice.

Every positive-probability path must satisfy the Program's safety predicates and
integer resource constraints. Expected metrics cannot discharge a pathwise
resource obligation. Zero-probability branches are excluded under the supplied
exact-probability premise.

In a chance-only model, each complete policy has a singleton expected payoff
vector. The maintained frontier is the ordinary componentwise Pareto frontier,
with all metric directions respected. Equal vectors share one deterministic
executable representative. The observer is metric feasibility and choice, not
the syntactic identity of every equal-valued tree. Original action/state facts
remain available, so changing or revoking a winner can revive an alternative.

## Mixed chance and adversarial decisions

An adversarial policy cannot be summarized by a preference-independent vector
that combines the worst coordinate from each branch. Such a vector may never
occur and can distort subsequent chance composition.

Instead, each controller policy carries a finite **payoff envelope**: attainable
expected metric vectors over the declared environment strategies. At an
adversarial action, envelopes are translated by the immediate outcome metric
and unioned across possible adversarial outcomes. At a chance action, envelopes
are translated, probability-scaled and combined by a Minkowski sum. The latter
allows the environment's future choice to depend on the observed chance branch.

Envelope points retain environment witnesses: an adversarial branch identity,
or the selected environment point for each chance branch. Componentwise maximal
points, after orienting every metric to minimization, suffice for worst-case
selection. Equal vectors retain a deterministic witness.

For a fixed controller policy, selection takes the maximum current weighted or
lexicographic objective across its envelope. It then minimizes that value over
controller policies. The reported metric vector is one actual envelope point.
It is never an invented per-coordinate maximum.

### Exact declared order, conservative relative to convex support

The controller pruning order is explicitly:

\[
 A\preceq B
 \quad\Longleftrightarrow\quad
 \forall a\in A,\;\exists b\in B:\;a\leq b
\]

where all metric coordinates are oriented to minimization. This upper-envelope
order is preserved by translation, nonnegative scaling, union and Minkowski sum.
For every nonnegative weight vector `w`, it implies

\[
 \max_{a\in A} w\cdot a\;\leq\;\max_{b\in B} w\cdot b.
\]

The same implication holds for a common lexicographic objective. Pruning a
controller policy dominated under this order therefore preserves the optimum
for every supported preference. With complete interpretation, the returned
frontier is exact under this declared order and minimax selection is exact.

The order is intentionally conservative relative to convex-support comparison.
For example, `{(5,5)}` is no worse for every nonnegative linear objective than
`{(0,10),(10,0)}`, but neither envelope precedes the other under the pointwise
witness rule. Both can remain. No minimal convex-support frontier or arbitrary
risk-functional claim is made.

## Metric limits and scope

`set_limits({metric: threshold})` means:

- `metric <= threshold` for a minimized metric;
- `metric >= threshold` for a maximized metric.

Every point in the policy's envelope must satisfy each limit. In a chance-only
model this is an expected-metric constraint; in a mixed model it must hold for
every represented environment strategy's expected metric. It is not a bound on
every individual chance realization. Use the existing pathwise resource/safety
model for such hard path constraints.

These feasible sets are downward-closed after orientation and therefore survive
Pareto pruning. Arbitrary intervals, reverse-direction bounds, and nonlinear
risk constraints require another observer/state interpretation. Applying them
after this pruning would be unsound, so this API does not accept them.

## Bounded work and incomplete results

Two explicit per-node caps bound policy composition:

- `max_combinations`: the number of child-policy combinations constructed across
  all actions at one value node.
- `max_envelope_points`: the number of environment combinations allowed when
  constructing one candidate's envelope.

The compiler computes product cardinalities before enumeration and uses bounded
iterators. The original Planner's `max_nodes` bounds the compiled state/horizon/
resource inventory and does not materialize enormous resource products.

If a candidate's full environment envelope exceeds the cap, that whole candidate
is withheld. Publishing only a prefix could underestimate the adversary and
falsely certify a limit. A residual identifies the action, continuation identity
and required environment combination count. A controller combination cap records
known and omitted combination counts. Child incompleteness and missing compiled
nodes propagate through tracked dependencies.

The statuses retain their existing meanings:

| Status | Meaning |
| --- | --- |
| `exact` | A feasible selected policy and complete interpretation of the declared frontier. |
| `partial` | A feasible selected policy with a complete envelope, while other policies remain unresolved. |
| `unknown` | No feasible known policy and incomplete interpretation. |
| `infeasible` | Complete interpretation establishes that every declared policy fails the current constraints. |

A known infeasible continuation can establish an action's infeasibility even if
another branch is unresolved. An unknown safety state is checked before any
horizon boundary. Terminal values remain ordinary exact base cases.

The caps bound enumerated composition at each demanded node. They do not imply
constant total time, bounded input decoding, or monotonic incumbent quality as
caps change: the retained child frontiers can change the enumeration order.
Persistent anytime search with certified residual bounds is a separate contract.

## Evidence, reuse and validation

Plans include the selection receipt, the objective-independent frontier receipt,
all demanded frontier-node receipts, model/query/preference/settings/limit source
receipts, completeness and scoped claims. `solve` verifies that the selection,
frontier and reached value nodes are the declared computations. Replacing one
with an ordinary input carrying identical JSON fails validation. Source pins
bind this interpreter and the existing contingent-model interpretation.

`audit_cold` evaluates the same snapshot from empty computation caches and
compares the complete plan. `validate_current` rejects stale or altered plans.
Neither receipt hashes nor successful arithmetic authenticate the supplied world
model, source identity or authority to execute.

The tests include an independent enumerator of complete controller trees and
all attainable environment payoffs. Across 48 generated models and one local
model repair per model, it checks frontier equality under the declared order,
three preferences and four limit requests (1,152 selections). The fixtures
include mixed chance/adversarial nodes, mixed min/max directions, exact rational
probabilities and negative additive metrics. A separate 48 capped-model/cap
case matrix checks that every published incumbent has a complete attainable
envelope, construction counts obey their caps, and incomplete results never
claim optimality or infeasibility.

The preference-change regression asserts that only the selection evaluator runs
and no policy or environment combination work repeats. Local edits are checked
for affected-predecessor repair; unrelated updates reuse all values. Additional
controls cover revocation, unknown coverage and guards, finite horizon boundaries,
resource paths, explicit reattachment, namespace ownership, source pins,
current/cold equality, counterfactual isolation and continuation witnesses.
