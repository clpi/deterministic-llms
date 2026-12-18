# Joint context and contingent decisions

`harness/joint_decision.py` makes context construction part of the decision
variable. It interprets existing context-compiler layouts and existing
context-conditioned contingent frontiers in the same `Runtime`. It owns no
second model, state store, journal, randomness service, or actuator.

The integration addresses a concrete optimization error. A context compiler can
rank layout A above layout B because A has more standalone benefit at the same
token count. The downstream model conditioned on A can nevertheless predict
loss 10 while the model conditioned on B predicts loss 0. Choosing A first and
then optimizing its policy cannot recover B. The joint interpreter directly
reads every declared layout evaluation, including layouts discarded by the
standalone context frontier. Only the composed context and policy envelopes
are compared.

## One declared domain, with explicit omissions

A case is an ordinary record:

```python
{
    "context_namespace": compiler.namespace,
    "layout": "concise-with-evidence",
    "policy_namespace": frontier.namespace,
    "binding": "qualification/concise-model",
}
```

Its context namespace is the compiler's actual namespace, its layout is the
original layout name, and its policy namespace identifies an already attached
`contingent_frontier.Frontier`. The helper `context_case` checks that both views
share one Runtime. Several cases can use the same context layout with different
declared predictive models. The case domain describes which such combinations
are permitted; it does not automatically enumerate every possible model.

Coverage is stricter than the supplied case list alone. For every referenced
compiler, the joint frontier reads the compiler's current candidate manifest.
A materialized layout without a model case contributes a
`context_layouts_without_models` residual. A compiler's unmaterialized layouts
contribute `context_domain_incomplete`; externally omitted cases contribute
`joint_domain_incomplete`. Missing and stale context-to-model premises,
unknown context qualification, incomplete source policy frontiers, joint
composition caps, and mixture basis caps remain explicit residuals.

An unknown candidate is never converted into an infeasible candidate or an
optimistic zero-cost continuation. A currently denied context or predictive
qualification can exclude its case because no decision using it is currently
admissible. Missing applicability evidence cannot exclude a possibly better
case with an exactness claim.

The result statuses have the following meanings:

| Status | Meaning |
| --- | --- |
| `exact` | At least one feasible witness exists, and the entire declared joint domain and required construction have been covered. |
| `partial` | At least one feasible complete witness exists, with explicit unresolved alternatives or construction. |
| `infeasible` | The complete declared domain contains no witness satisfying the selected decision mode's limits. |
| `unknown` | No feasible witness is currently known, and the declared domain or construction remains unresolved. |

An optimum is always scoped to this finite declared domain and the registered
model semantics. It does not establish global optimality over arbitrary
contexts, strategies, models, horizons, or future worlds.

## Context-conditioned predictions require an explicit premise

An existing contingent model is not automatically valid for a different
prompt. `context_model_binding(compiler, layout, frontier)` constructs a
reviewable assertion containing:

- The exact context request hash, model identity, and tokenizer identity.
- A hash of the declared predictive model metadata and all canonical state and
  action records, including currently unchosen alternatives.
- Named live qualification guards whose values must be true.

The caller installs this record as an ordinary Runtime fact. Constructing it
does not independently establish statistical calibration or model truth. The
claim is that the supplied predictive model applies to this exact request;
the surrounding application must supply its justification and provenance.

Changing the rendered request, its token IDs, model identity, tokenizer
identity, reservation, or another request-identity field makes the previous
premise stale. Changing predictive state/action meaning also makes it stale.
The case becomes unknown until the application explicitly qualifies a new
premise. A silent request edit cannot retain old predictions as if they had
been conditioned on the new input.

Ordinary guard values are live dependencies. Permission denial, unknown
permission, and later renewal can update eligibility without rewriting an
unchanged predictive model assertion. The current planning query and
compilation counts are also ordinary dependencies, not predictive-model
identity. Query narrowing within the already declared horizon and capacities
therefore reuses the same premise; changing the declared horizon or capacities
changes the model identity. If predictions themselves depend on changing
external data, that dependence must be represented in the model meaning or a
qualification guard, rather than left as an untracked assumption.

The helper never chooses the standalone context winner. It qualifies the
specified existing layout. The selected joint witness similarly contains the
exact layout payload, without a claim that this layout separately optimizes
standalone context utility.

## Exact metric composition with safe source reuse

Each source contingent policy has a finite envelope of actually attainable
expected payoff vectors. A joint witness adds a context contribution once,
before entering that policy. Metric maps are explicit destination-to-source
maps:

```python
metrics = {"total_cost": "min", "loss": "min", "tokens": "min"}
policy_metrics = {
    "total_cost": {"compute_cost": 1, "tool_cost": [1, 2]},
    "loss": "loss",
}
context_metrics = {"tokens": "tokens"}
```

A string source name means coefficient 1. All coefficients are exact
nonnegative rationals. A source metric and its destination must have the same
minimization or maximization direction. Multiple coordinates can be aggregated
or projected away. Missing contributions are zero, and every destination
requires an explicit policy or context mapping.

These restrictions are necessary because the source contingent frontier has
already removed dominated policies. A negative coefficient or direction
reversal could make a removed policy optimal. Such a transformation is rejected
before configuration changes the Runtime. An arbitrary new objective that
does not preserve the old order requires a new source interpretation retaining
the necessary policy alternatives.

In oriented minimization coordinates, the composed envelope for context c and
policy p is

\[
E(c,p)=\{A v + b(c) : v \in E_p\},\qquad A_{ij}\geq0.
\]

The source upper-envelope order says that every vector in the better envelope
is componentwise no worse than some vector in the worse envelope. Multiplying
by a nonnegative matrix and adding a constant preserves that relation.
Consequently source pruning remains sound for the supported nonnegative
weighted and lexicographic objectives and monotone metric limits. Different
contexts are compared only after this composition. Equivalent envelopes may
retain one canonical executable representative; the observer is feasibility,
objective, and an executable witness, rather than every syntactically distinct
policy with identical outcomes.

Envelope points preserve a reference to their original source point and its
environment witness. The interpreter never synthesizes an unattainable vector
from independent coordinate maxima. For example, the adversarial outcomes
`(cost=10, loss=0)` and `(cost=0, loss=10)` remain those two vectors; selection
under equal weights sees worst objective 10, not a fictional `(10,10)` vector.

## Pure decisions and rational mixtures use the same witnesses

`solve(mode="pure")` selects one complete context and deterministic
observation-contingent policy. Its hard monotone limits must hold for every
point in that policy's envelope.

`solve(mode="mixture")` permits exact rational distributions over those same
complete joint choices. The implementation calls the public
`contingent_mixture.mixture_geometry` and `mixture_selection` functions. The
original `Mixture` view calls those same functions. There is one exact basis
enumerator, one rational linear solver, one preference interpreter, and one
explicit information model:

> The environment observes the sampled complete deterministic policy.

The sampled choice includes its context layout. The environment can therefore
respond differently to different sampled layouts and policies. This is not a
hidden-randomization game or a correlated-strategy solver.

Mixture limits are robust **expected** metric limits under that information
model. Coordinate extrema are valid coefficients for those individual limit
constraints, but are never presented as an attainable joint payoff vector.
The objective uses each member policy's actual worst envelope point under the
current common objective and then weights those actual vectors.

A mixture can use a lower-cost, higher-loss context on half the draws and a
higher-cost, lower-loss context on the rest. For `(cost,loss)=(0,10)` and
`(10,0)`, expected cost limit 5 permits the exact half-and-half mixture with
expected loss 5; the only feasible pure decision has loss 10. Context
permissions and physical model-window constraints are checked individually
before entering the mixture. Randomization does not average away a denied
context or an invalid model request.

`draw(plan, rational_u)` and `draw_index(plan, index)` interpret explicitly
supplied observations. `draw_index` exposes a finite uniform domain whose
size is the least common multiple of the selected weights' denominators.
Neither function produces randomness, authenticates a random source, nor
authorizes an external effect. The returned witness preserves the selected
context and original contingent policy, so an execution layer can durably
record the choice before dispatch.

## Incrementality and source integrity

The graph has separate maintained case, joint frontier, pure selection,
mixture geometry, and mixture selection nodes. Preferences and metric limits
are facts separate from the model and case configuration. A preference update
changes objective evaluation while reusing context tokenization, source
policy/envelope composition, joint metric composition, and mixture geometry.
A source edit to an old loser is still tracked and can change the selected
decision; losing a previous comparison does not remove its dependencies.

`max_policies` caps actual joint envelope compositions before mapping or
pruning. The result reports known, processed, and omitted counts. It does not
cap upstream source-model interpretation: each attached source frontier has
its own explicit compilation, policy-combination, and envelope caps. Mixture
`max_bases` independently caps actual rational basis enumeration. None of
these caps silently converts a restricted search into an exact answer.

`Reader.evidence` binds value, definition identity, definition stamp, and
dependency evidence without exposing unrelated snapshot metadata inside a
derived value. The joint interpreter checks the expected registered definition
of every case/root and all reached contingent value nodes. It also traverses
the context layout's reached qualification, rendering, text, and tokenizer
computations. Replacing one of these computations by a fact with the same
value fails validation. A receipt-shaped value cannot confer interpreter
authority. Interpreter source pins are explicit configuration premises.

The plan exposes the checked original contingent nodes and their receipts.
Each selected joint witness contains:

```python
{
    "context": exact_context_payload,
    "context_ref": {
        "namespace": actual_compiler_namespace,
        "layout": original_layout_name,
        "evaluation": exact_layout_evaluation_key,
    },
    "source": {
        "namespace": original_planner_namespace,
        "node": original_contingent_value_node,
        "policy": original_policy_id,
        "case": case_id,
    },
    "source_policy": original_complete_root_policy,
    "continuations": original_observation_to_child_witnesses,
    "envelope": exact_composed_points,
}
```

Continuation references retain their original node and policy IDs. Execution
can follow the selected child witness after an observation instead of
reoptimizing a child under a different resource allocation or root limit.
`source_closure` extracts the selected case's checked source receipts and
original contingent nodes. Initial choice and mixture-distribution freshness
still require the full joint selection, so an edit to an unchosen alternative
cannot silently retain a superseded global decision.

`validate_current` rejects a stale or altered supplied plan. `audit_cold`
re-evaluates the same specification in the Runtime's cold view and compares
the complete result. These checks establish registered-interpreter
consistency at an observed cut; durable effect fencing belongs to the shared
Journal and execution integration.

## Minimal integration

```python
import joint_decision as J

# Install J.register alongside the existing context, contingent-model, and
# frontier interpreters when constructing the single shared registry.
binding_key = "qualification/concise-model"
runtime.update({
    binding_key: J.context_model_binding(
        compiler, "concise-with-evidence", frontier,
        guards=["qualification/current-model-evidence"],
    )
})

joint = J.Joint(runtime, "request/decision")
joint.configure(
    {"concise": J.context_case(
        compiler, "concise-with-evidence", frontier, binding_key
    )},
    metrics={"loss": "min", "tokens": "min"},
    policy_metrics={"loss": "loss"},
    context_metrics={"tokens": "tokens"},
    preference={"mode": "weighted", "weights": {"loss": 1}},
)
plan = joint.solve()
witness = joint.witness(plan)
joint.audit_cold(plan)
```

The example must supply cases for the compiler's other layouts before claiming
a complete joint optimum. An unknown model-evidence guard also leaves the
result unknown. Installing a premise and a guard is an explicit application
act, never an automatic inference that the predictive model is empirically
correct.

## Validation and boundaries

`test_joint_decision.py` checks a strict context-first counterexample; edits to
old model and context losers; exact request/model/tokenizer binding; live
permission renewal; incomplete and unmodeled domains; real composition and
basis caps; monotone metric aggregation; preserved child witnesses; same-value
forgery of root, case, source child, qualification, render, text, and tokenizer
definitions; pure/mixture cold equivalence; and zero composition work after
preference changes. Its independent exhaustive oracle enumerates original
two-stage chance/adversarial programs, every controller tree and environment
payoff, across 24 model families and three objectives per family.

The mixture refactoring also retains the original 30 mixture tests and the
independent 160-case numerical LP review. The current review receipt is
`results/joint-decision/mixture-lp-review.json`; earlier source receipts remain
historical pins rather than being rewritten to describe newer source files.

These checks establish finite declared algebra and implementation behavior.
They do not establish the empirical accuracy of the context-conditioned
models, arbitrary objective support, hidden randomized equilibria, unbounded
horizons, or universal domain completeness. Those are separate modeling and
interpretation obligations, exposed by the architecture rather than concealed
by an optimizer's `complete` flag.
