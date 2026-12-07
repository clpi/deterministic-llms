# Incremental finite factor policy

`harness/incremental_factor_policy.py` adds separator-aware Pareto elimination to the existing `Runtime`. It handles interacting finite choices, keeps unaffected subproblems after an edit, and resumes an interrupted join at the next unvisited pair. Factor tables, interpretation, budgets, preferences and results remain ordinary facts and computations in the same dependency graph. The existing journal supplies durability and branch history.

This is a separate, explicitly scoped optimization law alongside complete-candidate and contingent-policy interpreters. It does not change the meaning or source-pinned implementation of `pareto_policy.py`, or reinterpret archived independently additive evidence as evidence for a newly interacting model.

## Model and expressiveness

A domain declares finite variables, their distinct string-valued options, named metric directions, an ordered collection of scoped factors, and model context. A factor assigns an exact metric contribution and eligibility state to an assignment of its scope. Contributions may be signed integers or exact rationals. Factors can inspect one variable, a pair, an arbitrary subset, or the entire assignment.

The composition law is explicit:

\[
M(x)=\sum_{f\in\mathcal F}m_f(x|_{\operatorname{scope}(f)}).
\]

This permits interactions: the contribution of a factor on `model`, `verifier` and `context` can be an arbitrary finite table of those joint choices. An assignment is feasible only when all its factor rows are eligible. Missing rows are explicitly declared `ineligible` or `unknown`; they are never silently assigned zero or treated as observations.

Every finite assignment-to-vector function can be represented by one factor over all variables. Useful computational savings require a decomposition with manageable separators and frontiers. A dense interaction can make either grow exponentially. The implementation provides neither a polynomial-time guarantee nor automatic discovery of a correct decomposition from empirical observations.

Each row can also require Boolean guard roots in the shared Runtime. The factor evaluator tracks these reads. False makes the row ineligible; missing or null makes it unresolved. A row already marked unknown remains unknown until its source changes. Unknown rows conservatively prevent exact closure of their factor and its ancestors. An explicitly ineligible row needs no guard evaluation.

The engine uses deterministic, exact arithmetic. It does not estimate model accuracy, infer probabilities, call a model or tool, or execute a selected assignment.

## Why separators are necessary

For a subtree of factors, let its separator be the variables used both inside that subtree and by a factor outside it. Its table retains a separate frontier for every separator assignment. Two partial rows can be compared for dominance only when those assignments agree.

Suppose a unary factor assigns costs zero and one to `x=0` and `x=1`. Another factor charges fifty when `x=0` and zero when `x=1`. Pruning the unary factor independently loses the globally optimal cost-one assignment. The retained separator contains `x`, so this engine preserves both unary rows until their interaction has been composed. The regression test explicitly checks that the incorrect shortcut produces cost fifty while the complete solution costs one.

The justification is a replacement argument. If partial assignments have the same separator, every outside factor sees the same values from both. They therefore admit the same outside continuations. A dominating oriented vector remains dominating after adding the same continuation vector. Variables can be eliminated from the separator after no remaining outside factor can inspect them.

`lean/Prlm/FactorPolicy.lean` formalizes this argument for integer vectors. It includes an executable local coverage checker and proves coverage preservation through compatible joins, boundary projection, concatenation, monotone observers and resumed checkpoint extension. Separate subset laws preserve the attainability of retained boundary/vector rows through joins and projection; combined refinement laws preserve both attainability and coverage. Coverage alone would permit invented better rows, so these are distinct obligations. The module also checks a concrete rejection of pruning across unequal separators. The theorem concerns the mathematical composition law; it does not prove the Python implementation, rational encoding, multiplicities, model decomposition, journal, or empirical truth.

## Compilation and reuse

The supplied factor order is split recursively into a balanced binary tree. Every leaf and internal join becomes an ordinary Runtime definition. Leaves depend on their source table, interpretation and relevant guards. Joins depend on the interpretation, two child tables and their own pair budget. The root selection depends on the root frontier, current preference and current limits.

An edit to one factor can therefore reevaluate its leaf and ancestors while preserving other subtrees. With eight factors, the first, middle and last edit regressions each execute one leaf, three join ancestors and selection; the remaining eleven tree nodes are reused. Value equality can stop propagation earlier. Reasserting equal supporting evidence changes evidence identities without requiring evaluator execution when value observations remain equal.

Reweighting or changing supported limits reevaluates selection without constructing any factor rows or join pairs. Structural changes use `configure()` to atomically replace the compiled topology and remove obsolete owned definitions. Updating a factor through `update_factor()` requires its scope to remain unchanged.

Tree balance bounds the number of ancestor nodes of a leaf. It does not bound the size of those nodes. Factor order can substantially change separator width and join cost; this version does not implement treewidth minimization, automatic variable ordering or a parallel scheduler.

## Observable choices and multiplicities

Every retained row contains:

| Field | Meaning |
|---|---|
| `values` | Exact contributions in the original metric directions. |
| `separator` | The boundary assignment under which pruning was performed. |
| `assignment` | One complete witness for variables in that subtree. |
| `equivalent_count` | The number of distinct assignments with the retained vector and boundary. |

The witness is the lexicographically smallest option sequence in sorted variable-name order. Counts preserve all equally valued assignments represented by a frontier point. The engine does not expose an iterator over every tied assignment, and does not retain eliminated strictly dominated assignment classes in derived tables; the original source rows remain available for rebuilding.

At a join, every shared variable is necessarily in both child separators. The engine checks that those assignments agree. Child multiplicities vary only over eliminated variables that are disjoint between the children, so their counts multiply. Equal resulting vector classes add their counts. Unique factor rows and deterministic contributions prevent alternative join paths from counting the same complete assignment twice. A three-factor cyclic overlap test checks eight assignments produce count eight, rather than multiplying shared-variable choices again.

Unused declared variables receive zero-contribution domain leaves, preserving their choices and multiplicities. A domain with no variables and no factors contains one empty assignment.

## Limits and preferences

Internally, maximized metrics are negated so all coordinates are minimized. Selection supports complete lexicographic orders and nonnegative weighted objectives. Its tie break is the entire oriented metric vector, followed by the canonical witness.

Limits are nonnegative linear upper bounds on oriented metrics:

\[
\sum_i a_i\widetilde M_i(x)\le b,\qquad a_i\ge0.
\]

This family is closed under replacement by a dominating vector, so it can be changed after frontier construction. For a maximized quality metric, `quality >= 1/3` is encoded as an upper bound of `-1/3` on the oriented quality coordinate. Negative coefficients and arbitrary nonmonotone constraints are rejected. Such constraints must be modeled before the relevant elimination, for example as scoped eligibility factors; applying them only after pruning can lose feasible choices.

## Bounded joins and progressive continuation

Each join has a nullable cumulative pair budget. A finite budget counts visited positions in the Cartesian product of its two retained child tables, including incompatible pairs. The evaluator records `processed_pairs` and `total_pairs` and returns a partial frontier over the visited prefix. A partial result can supply a current witness, but it cannot establish finite-domain optimality or infeasibility.

A join waits for both children to be complete. This keeps the enumeration and already visited prefix stable. `advance(n)` finds the first ready incomplete join in postorder and admits at most `n` additional pair positions for that join. An optional `path` chooses a specific ready join. No ready join means unresolved source evidence is blocking progress; increasing a pair budget cannot resolve it.

When child tables and interpretation are unchanged and a budget increases, the registered derivative carries the previous frontier and resumes from its cursor. It combines the old frontier with newly constructed compatible pairs, then prunes again. Previously dominated visited pairs need not be reconstructed: their surviving cover remains valid under subsequent union and pruning. Decreasing a budget or changing either child causes a rebuild, so no old candidate escapes a new cap or changed model.

The budget covers pair construction, not all processor work. Factor validation, leaf parsing, compatibility checks for those pairs, sorting, pruning the carried frontier, defensive copies, hashing, serialization and graph bookkeeping still cost time. It is not a wall-clock, memory or total-instruction bound. This version does not stop in the middle of pruning, nor separately cap the number of retained frontier rows.

### Checked and trusted derivatives

`install(registry)` checks every successful repair against the registered reference evaluator, including the complete read trace. This is the default. Checking performs reference construction as well as repair work.

`install(registry, verify_repairs=False)` trusts this versioned derivative and avoids that reference recomputation. Source hashes pin the factor interpreter and reused Pareto pruner. The switch is explicit; the tests compare trusted continuation to cold evaluation at every budget step.

Runtime work counters distinguish these costs:

| Counter | Work recorded |
|---|---|
| `factor_rows` | Explicit source factor rows evaluated. |
| `factor_pair_visits` | All visited pair positions in reference and repair executions. |
| `factor_reference_pair_visits` | Pair positions visited by the reference construction. |
| `factor_repair_pair_visits` | Newly admitted pair positions visited by a repair. |
| `factor_pairs_reused` | Prior visited positions represented by a reused checkpoint; this is a reuse diagnostic, not additional work. |
| Runtime `repair_checks` | Repairs accompanied by a reference-value and trace comparison. |

For a two-to-five pair budget increase, the checked test reports three repair visits plus five reference visits; trusted mode performs the three new visits. Metrics belong to execution reports, not canonical semantic certificates, because cold and warm paths intentionally perform different amounts of work.

## Shared persistence and qualification

No optimizer-specific database, event log, current-state object or authority store is introduced. Factor sources, budgets and definitions are admitted through the existing Runtime; journal commits use its existing compare-and-swap transition and integrity checks. Warm journal branches reuse copied Runtime caches. After process restart, replay reconstructs those caches cold from the admitted sources and budgets. The same partial result is reproduced, but already performed physical construction is not durably skipped after restart.

`solve()` validates the definition identity of selection and every compiled factor node. `validate_current()` requires exact certificate equality at the current snapshot; `audit_cold()` rebuilds the same snapshot and compares complete receipts. Stale certificates, altered claims, substituted tree facts, changed interpreter pins and journal event tampering are rejected by the corresponding controls. Raw Runtime demand of a node remains the registered computation protocol; callers that need the full factor-certificate contract use `solve()`.

`from_additive()` lowers the original `independent_sum` domain into unary factors, retaining group and option identifiers and the original canonical domain digest. It preserves metric vectors and multiplicities. If original group order differs from sorted variable order, the equivalent-vector canonical witness convention can differ; vectors and counts do not. The original certificate and its verifier remain separate evidence. An edited factorization can still be solved, but empirical qualification must be re-established against the actual source domain by the integration layer.

## API

```python
import incremental_runtime as R
import incremental_factor_policy as F

registry = F.install(R.Registry())  # checked repairs by default
runtime = R.Runtime({}, {}, registry, scope="planning")
policy = F.FactorPolicy(runtime, "route")

problem = F.domain(
    {"model": ["small", "large"], "verifier": ["off", "on"]},
    {"cost": "min", "errors": "min"},
    {"interaction": F.table(["model", "verifier"], [
        F.row({"model": "small", "verifier": "off"}, {"cost": 1, "errors": 5}),
        F.row({"model": "small", "verifier": "on"}, {"cost": 3, "errors": 1}),
        F.row({"model": "large", "verifier": "off"}, {"cost": 5, "errors": 2}),
        F.row({"model": "large", "verifier": "on"}, {"cost": 7, "errors": 0}),
    ])},
)
policy.configure(problem, preference={"mode": "lexicographic", "order": ["cost", "errors"]},
                 limits=[{"coefficients": {"errors": 1}, "maximum": 1}])
certificate = policy.solve()
selected = certificate["root"]["value"]["selected"]
assert selected["assignment"] == {"model": "small", "verifier": "on"}
assert policy.audit_cold(certificate)["verified"]
```

Public inventory consists of `spec_key`, `preference_key`, `limits_key`, `source_factor_keys`, `node_key(path)`, `factor_key(id)`, `budget_key(path)`, `topology()` and `domain_record()`. `configure`, `update_factor`, `reweight`, `set_limits`, `set_budget`, `advance`, `solve`, `validate_current` and `audit_cold` operate on that same shared state.

## Validation

`python -m unittest test_incremental_factor_policy -v`, run from `harness`, covers twenty-two focused tests. One test independently enumerates the full Cartesian domain for 120 deterministic randomized interacting factorizations with two to four variables, two to five factors, one to four metrics, signed rational values, mixed directions, omitted forbidden assignments and shuffled factor order. It compares the entire frontier, canonical witnesses and tied assignment counts, then compares cold receipts.

Other tests cover the incorrect independent-pruning shortcut, cyclic shared-variable counts, empty and constant domains, original additive conversion, first/middle/last edit reuse, dominated alternatives returning, preference-only reuse, unknown guards and omitted rows, evidence renewal and revocation, within-join resume, checked work accounting, reduced budgets, child-change recovery, structural reconfiguration, malformed atomic inputs, stale and forged certificates, replaced definitions, interpreter pin drift and journal replay/tampering.

These are finite implementation checks. The Lean composition law and concrete oracle coverage support the declared scope; neither establishes universal performance, model truth, execution authority or an optimum outside the admitted finite domain.
