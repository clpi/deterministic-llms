# Contingent policy programs and information states

The general runtime's original `incremental_policy.Controller` solves a finite
set of complete configurations. [`contingent_policy.py`](../../harness/contingent_policy.py)
adds an operational policy interpreter: a decision can purchase information,
branch on the resulting observation, choose a different next action in each
branch, and continue while preserving path constraints. All intermediate values
are definitions in the existing `incremental_runtime.Runtime`.

The interpreter is a concrete finite instance of the broader policy protocol.
It does not replace the static coupled optimizer or claim to solve arbitrary
open-ended control problems. A one-step action whose outcome is terminal is the
same selection shape as a static candidate; the original static optimizer keeps
its more general arbitrary coupled evaluator interface and Pareto certificates.

## 1. The supported algebra

A program fixes a finite set of **information states**, action interpretations,
named objectives, a horizon, finite integer resource capacities, and a total
preference. An information state must contain everything needed to determine
the supplied model's future behavior and must contain only information available
to the controller. It is not automatically a hidden world state.

Each decision node minimizes one common additive criterion:

- A nonnegative weighted sum of oriented metric values; maximized metrics are
  negated before selection.
- Or a lexicographic ordering of every oriented metric.

Immediate and terminal metric values use exact integers or rational pairs.
No floating-point comparison participates in choice. Action IDs break controller
ties; observation labels break adversarial ties. These deterministic tie rules
are part of the interpretation.

For a chance action, each distinct observation leads to a continuation, and the
action value is the exact expectation of immediate plus continuation metrics.
For an adversarial action, the environment chooses the actual branch with the
worst total preference. The returned metric vector belongs to that single worst
branch. Taking a separate maximum of each coordinate could manufacture a vector
that no branch realizes, so the interpreter does not use that rule.

The common additive weighted/lexicographic ordering is load-bearing: it allows
each continuation to be optimized independently at its information state while
preserving the root optimum. A nonadditive history objective needs sufficient
history encoded into the state, or a different interpreter with its own
composition argument. A chance constraint, conditional risk metric, or a
multiagent equilibrium cannot silently inherit this interpreter's claim.

## 2. Plain data and one dependency graph

```python
from contingent_policy import Program, Planner, register
from incremental_runtime import Registry, Runtime

runtime = Runtime({}, {}, register(Registry()), scope="routing")
program = Program(
    states={
        "start": {"terminal": None, "actions": ["cheap", "checked"]},
        "done": {"terminal": {"cost": 0}, "actions": []},
    },
    actions={
        "cheap": {"kind": "chance", "consume": {"calls": 1}, "outcomes": [
            {"observation": "finished", "next": "done", "probability": 1,
             "metrics": {"cost": 3}}]},
        "checked": {"kind": "chance", "consume": {"calls": 2}, "outcomes": [
            {"observation": "finished", "next": "done", "probability": 1,
             "metrics": {"cost": 2}}]},
    },
    metrics={"cost": "min"}, horizon=1, start="start", capacities={"calls": 2},
)
planner = Planner(runtime, namespace="routing")
planner.configure(program)
plan = planner.solve()
assert plan["root"]["value"]["selected"] == "checked"
assert planner.audit_cold(plan)["verified"]
```

`Program.to_record()` is a strict JSON value; `Program.from_record()` validates
the same path again. A program, including the generated belief-state program,
is an ordinary recheckable input. It is not an opaque Python closure.

`configure()` installs separately versioned state and action facts, preference
and query facts, and a computation for every compiled tuple:

```
(information state, remaining steps, remaining named resource inventory)
```

Each computation reads only its state, applicable action records and guards,
and the positive-support continuations required by those actions. Dynamic reads,
absence, support renewal, branches, invalidation and result receipts all come
from `Runtime`. `Planner` owns no independent cache or fact store.

A local action cost or successor edit repairs the dependent policy nodes. A
change in an unrelated branch can leave a demanded branch's callback untouched.
All actions remain in the source state, including currently inferior actions,
so withdrawing the winner can restore a previously inferior alternative.

Preference changes can alter choices throughout the continuation graph and
therefore invalidate the corresponding decision computations. This module does
not promise that reweighting an arbitrary contingent program requires zero
callback evaluations.

## 3. Guards, resources and uncertainty

States have a declared `safe` value of `true`, `false`, or `null`. States and
actions can also name a tracked `guard` computation whose result is exactly one
of those three values. Guards are evidence-sensitive reads. A missing guard is
unknown, not permission; an explicit false value is known inadmissibility.

An action declares a nonnegative integer reservation vector in `consume`.
The full reservation must fit before the action is admitted. Each outcome may
declare `actual_consume`, a nonnegative vector bounded coordinatewise by that
reservation; its branch receives the inventory after that actual consumption.
Omitting `actual_consume` uses the full action vector, preserving fixed
consumption. Explicit partial vectors default unspecified resources to zero.
Any positive-probability or
adversarial continuation that cannot meet its subsequent resource or state
constraints makes that action infeasible. The optimizer cannot pay an expected
resource amount that overspends on a low-probability branch. These vectors are
declared model semantics; the interpreter does not reserve or settle a remote
execution ledger. The latent-transition schema in `lower_beliefs` is unchanged.

Exactly zero-probability outcomes do not enter the reachable policy graph. This
is sound only under the supplied exact model. Raising their probability above
zero introduces the corresponding dependency and can make a formerly feasible
action infeasible. A probability estimate from data is not automatically an
exact statement that an event is impossible.

| Result | Interpretation |
|---|---|
| `exact` | A feasible policy is optimal under the declared complete finite model and boundary semantics. |
| `partial` | A feasible incumbent policy exists, but unresolved alternatives or continuations prevent an optimality claim. |
| `unknown` | Available information does not establish a feasible policy or complete infeasibility. |
| `infeasible` | The supported complete interpretation has no feasible continuation at this configuration. |

Unknown action eligibility, incomplete outcome coverage, unresolved state
alternatives and omitted compiled nodes remain explicit. A known infeasible
branch is enough to reject its action even if another branch is unknown: the
hard all-path condition is already violated. An unknown competing action is
not enough to reject a known safe incumbent, but it prevents declaring that
incumbent optimal.

### Horizon and compilation bounds

An actual terminal state has a declared terminal metric vector. Reaching zero
steps at a nonterminal state produces `unknown` by default. The program may
instead provide an explicit `boundary` vector, which defines a finite-horizon
objective. Such a result is exact for that declared truncation, and still makes
no unbounded-horizon optimality claim.

The potential compilation domain has size

\[
|S|(H+1)\prod_r(B_r+1).
\]

`configure(max_nodes=...)` limits how many value definitions are installed. The
compiler follows positive-support successors from the actual query with a
bounded queue. It does not spend that allowance on an unrelated Cartesian
resource prefix. `total_nodes` retains the theoretical count above;
`compiled_nodes` counts the installed reachable tuples.
An omitted node is observed as absent and contributes `unknown`, never zero
cost, terminal success, or proven infeasibility. Increasing the cap through
configuration can make those nodes available through normal dependency repair.

`solve()` calls `prepare_query()` to synchronize the reachable definitions
after query or structural model changes. This bounded reachability pass runs
outside Runtime evaluator counters, including on a repeated solve. It is not
an incrementally maintained graph compiler. Directly demanding an old root
without preparation can remain conservatively unknown after a structural edit.
For Journal-backed applications, preparation's definition and model changes
must be admitted in the same durable edit as the query/observation. The
`compositional_examples.joint_example` uses the existing `commit_edit` helper
and verifies both event replay and an independent Journal restart.

Interpreter version 2 requires current program admission and qualification.
For an old durable snapshot, export its ordinary program/facts under the pinned
old implementation and import them into a new Runtime with current
`Planner.configure()`. A current registry does not silently accept or rename
version-1 computations.

## 4. Hidden state and value of information

`lower_beliefs()` accepts a finite hidden-state transition model, an initial
exact belief distribution, observation labels, resource costs, and a horizon.
For each admissible action it groups all latent transitions producing the same
observable symbol **before** making another decision. The group gives an exact
posterior belief and conditional expected immediate metric vector. The next
policy choice is indexed by that posterior, not by the latent state.

For belief \(b\), action \(a\), observable symbol \(o\), and supplied joint
transition/observation kernel \(T\):

\[
p(o\mid b,a)=\sum_{s,s'} b(s)T(s',o\mid s,a),\qquad
b'(s')=\frac{\sum_s b(s)T(s',o\mid s,a)}{p(o\mid b,a)}.
\]

Only positive-probability observations create a continuation. An action must
be available in every latent state with positive posterior support. Every such
state must satisfy hard safety. Thus a hidden-state-specific cheap action cannot
be selected before the corresponding state becomes known.

The observation model must include every observation available to the real
controller. If receiving a cost or reward reveals information, that information
belongs in the observation symbol. The lowering does not reveal a hidden reward
to the policy merely because the expected-value calculation uses it.

The executable tests use two equally likely latent conditions. Responding
correctly costs zero and responding incorrectly costs ten. A measurement costs
one and can then select the appropriate response:

| Supplied observation model | Chosen policy | Exact expected cost |
|---|---|---:|
| No measurement | Choose one response with the initial belief | 5 |
| Perfect measurement | Measure, then choose according to the observation | 1 |
| Measurement produces the same symbol in both latent states | Skip measurement; its contingent cost would be 6 | 5 |
| Measurement is correct with probability 3/4 | Measure, update belief, then respond | 7/2 |
| Measurement plus response exceeds path budget | Choose an affordable direct response | 5 |

These are evaluated model consequences, not empirical claims about a physical
sensor or language model. They demonstrate a concrete capability that selecting
one row from a static configuration table does not supply by itself.

The belief cap creates an unresolved successor for omitted beliefs. The
expansion reports their count and assumptions. Changed latent
transition or observation models require lowering again before configuration:
the generated belief graph is not silently reused with stale posteriors.
An omitted successor has unknown safety as well as unknown continuation. A
declared horizon boundary cannot replace an omitted unsafe state or erase its
actual terminal cost. Reducing the belief cap can degrade a result to unknown;
it cannot manufacture a feasible or optimal policy.

## 5. Editing, auditing and integrating

| API | Contract |
|---|---|
| `register(registry)` | Register the versioned root and value interpreters before constructing a Runtime. |
| `Planner.configure(program, max_nodes=...)` | Atomically install a declared domain in an owned namespace. |
| `Planner.solve(start=None, resources=None, steps=None)` | Evaluate one coherent query and expose its contingent graph and all visited alternatives. |
| `update_action(id, record)` / `update_state(id, record)` | Validate a local edit within the declared shape and let Runtime repair dependencies. |
| `reweight(preference)` | Change the common total objective through a normal fact update. |
| `counterfactual(updates, remove=...)` | Solve original and changed coherent forks without applying the hypothetical change to live state. |
| `validate_current(plan)` | Recheck the entire supplied plan against the current interpreter execution and snapshot. |
| `audit_cold(plan)` | Reevaluate with empty Runtime caches and compare the complete plan. |
| `root_key`, `action_key()`, `state_key()`, `node_key()` | Expose stable semantic addresses for integration, evidence and local edits. |

The result contains the root receipt, all visited value receipts, and model,
query and preference source receipts. Every chosen action's branches name the
observation, successor information state and successor computation. The graph
therefore presents a contingent policy program, not just a root action score.

Model metadata records the interpreter operation, version and SHA-256 of this
module's source bytes. The callback refuses a different source pin until the
program is reconfigured. `solve()` also checks that the root and every visited
value receipt are computations of the expected interpreter and configuration.
Replacing a derived policy node with an input that happens to contain the old
value cannot masquerade as a newly qualified plan.

The namespace is reserved for this compiler. Directly rewriting definitions or
the model schema changes the semantic program, and must pass configuration and
qualification again. Shape additions use `configure()`; a local action edit
cannot introduce an undeclared successor. An external effect gateway must bind
its policy definition/authority and actual observation admission separately.
Distinct Planner owners cannot use ancestor/descendant namespaces: reconfiguring
one owner must not delete another owner's state. Equal-namespace reconfiguration
and disjoint sibling namespaces remain supported.
This interpreter chooses and explains plans; it does not execute actions,
spend a shared external budget, authenticate observations, or infer that a
world-model premise is true.

## 6. Validation and precise limits

[`test_contingent_policy.py`](../../harness/test_contingent_policy.py) includes an
independent oracle that enumerates every complete contingent policy tree in
360 generated model/repair cases, including chance and adversarial choices,
negative costs, cyclic state graphs with decreasing horizon, and path budgets.
It does not obtain its reference optimum from the interpreter's Bellman values.
Separate tests cover information acquisition, imperfect observations, hidden
eligibility, hard safety, unknown outcomes, guards and revocation, compilation
caps, source identity, coherent snapshots, actual branch repair and cold audits.

The tests establish those executed cases; they are not a universal refinement
proof of the Python interpreter. Exact rational optimization is conditional on
the specified finite model and additive preference. Finite belief expansion can
grow rapidly; the caps expose that growth as incomplete work. Incremental reuse
reduces repeated evaluation of unchanged supported subproblems, while state
enumeration, snapshot metadata and policy inspection can still be large.
