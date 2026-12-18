# Exact mixtures of contingent policies

`harness/contingent_mixture.py` closes a concrete gap in deterministic policy
selection: randomization can improve an objective constrained by an expected
metric. It is a maintained interpretation over an existing `Frontier`, using
the same model, query, limits, preference, Runtime and evidence. It adds no model
store, authority, resource ledger, random source or execution driver.

## A strict improvement within an explicit larger policy class

Three deterministic policies have `(cost, loss)` vectors `(0,10)`, `(5,6)` and
`(10,0)`. With `loss <= 6`, the deterministic frontier selects the middle policy
at cost 5. A distribution assigning probability `3/5` to the first policy and
`2/5` to the last has expected cost 4 and expected loss 6. The mixture view
constructs and selects that distribution exactly.

The expected loss condition is about the distribution. The first sampled
policy still has loss 10. A hard condition that must hold on every realized
path belongs in the existing resource/safety model or an individually enforced
constraint before mixing. Every mixture member already satisfies those hard
path constraints in its declared pure policy interpretation.

## API and one dependency graph

```python
import contingent_mixture as M

# Add to the Registry before constructing/restoring its Runtime:
M.register(registry)

mixture = M.Mixture(frontier)
mixture.attach(max_bases=100000)
mixture.set_limits({"loss": 6})
mixture.reweight({"mode": "weighted", "weights": {"cost": 1}})
plan = mixture.solve()
mixture.audit_cold(plan)

# Interpret an explicitly supplied observation; neither call samples or acts.
draw = mixture.draw(plan, [2, 5])
draw = mixture.draw_index(plan, 2)
```

`root_key` is the current preference-dependent mixture selection.
`geometry_key` is the preference-independent feasible vertex set.
`solve(start=None, resources=None, steps=None)`, `validate_current`,
`audit_cold` and `counterfactual` use the same cut and source facts as the
existing Planner/Frontier.

The geometry reads the pure frontier and monotone limits. It never reads the
preference. A preference change therefore reevaluates only the mixture selection
root. A changed limit rebuilds geometry while reusing the pure frontier. A local
model change repairs its affected pure frontier predecessors, then the geometry
and selection that depend on them.

Reconfiguring the underlying Planner replaces its owned namespace, so the
Frontier and Mixture must be explicitly attached again. Reattaching the Frontier
with different construction caps changes its ordinary facts/definitions; the
existing mixture then observes that revision normally.

## Exact rational feasible geometry

For retained pure policies `i`, let `p_i` be their mixture probabilities. The
feasible geometry is:

\[
 p_i\ge0,\qquad \sum_i p_i=1,
 \qquad \sum_i p_i g_{ji}\le b_j\quad\text{for each limit }j.
\]

Every metric is oriented to minimization. For a minimized metric the supplied
limit is an upper bound. For a maximized metric its negation supplies the upper
bound. Each `g_ji` is the oriented worst coordinate over policy `i`'s attainable
environment envelope. These are explicitly named **limit coefficients**, not
an asserted attainable multi-metric payoff vector.

The implementation enumerates simplex vertices. With `m` limits, it considers
supports of size `k <= m+1`, chooses `k-1` active limit rows, and solves those
rows together with the sum-to-one equation using exact Fraction Gaussian
elimination. It rejects singular bases, negative probabilities and every point
violating any limit. Zero-weight members are removed and equal vertices share a
canonical identity. Degeneracy is covered by independent active-row subsets
and smaller supports.

The support bound follows directly from the vertex condition: if the active
limit rows plus sum-to-one have deficient rank on the positive support, a
nonzero supported direction preserves all those equalities. A sufficiently
small positive or negative displacement also preserves positivity and every
inactive inequality, so the point is not a vertex. Thus every vertex occurs in
one enumerated full-rank basis. A nonempty bounded polytope has a linear optimum
at a vertex; lexicographic optimization successively restricts its optimal
faces and also has a vertex optimum. This is the mathematical basis of the
enumeration claim. The Python enumerator has independent oracle tests, not a
machine-checked refinement proof.

The exact total basis count is:

\[
 \sum_{k=1}^{\min(n,m+1)} {n\choose k}{m\choose k-1}.
\]

`max_bases` caps actual processed bases, including singular and infeasible ones.
Product cardinalities are computed before enumeration. The output reports
processed/total bases, residual count, feasible vertices, basis witnesses,
active limits and exact weights. A basis cap can leave a feasible incumbent
without an optimality claim. An incomplete pure frontier also blocks a global
mixture optimality or infeasibility claim, even when all bases over the currently
known pure policies were processed.

The reference rebuilds this bounded geometry when its inputs change. It does
not claim a warm-start simplex algorithm, delta-time geometric repair or a
polynomial bound on the number of vertices.

## Revealed randomization and adversarial outcomes

The implemented information contract is:

> The environment observes the sampled complete deterministic policy.

After the draw, the environment can select its strategy for that particular
policy. For a fixed common weighted or lexicographic preference, the worst value
of a mixture is therefore the probability-weighted sum of each member's worst
value. Selection computes each member's one actual worst envelope point under
the current preference and averages those points. `attainable_metrics` records
that attainable expected vector; `objective` records its exact current score.

Robust expected limits are separate. Each coordinate must satisfy its bound
against every allowed environment strategy. Its worst coordinate may occur
under a different strategy from the worst objective or another coordinate.
`robust_limit_values` therefore reports separate guaranteed coordinate bounds.
It does not claim those bounds occur together.

For example, one policy has envelope `{(10,0),(0,10)}` and another has `{(6,6)}`.
With both metric bounds 8 and objective equal to their sum, the revealed
half-and-half mixture has worst objective 11. Its reported worst-objective
expected vector can be `(8,3)`, while its separate robust coordinate bounds are
`(8,8)`. Reporting the latter as an attainable worst vector would give the wrong
objective.

The pure Frontier's upper-envelope pruning is sound for this larger class:
replacing a removed policy by its cover preserves every relevant robust
coordinate limit and every supported worst objective. Retaining conservative
extra pure policies does not invalidate mixture optimization.

Private randomization, an adversary unable to observe the commitment,
correlated multi-agent strategies, and different risk functionals require
additional information models. This module explicitly refuses a changed
information assumption in its settings.

## Recorded draws and execution

`draw(plan, rational_u)` selects a member using half-open cumulative intervals
for exact `0 <= u < 1`. `draw_index(plan, index)` uses `u = index / D`, where `D`
is the least common multiple of the selected probabilities' denominators. A
uniform external integer from `0` through `D-1` would realize the declared
probabilities exactly. For the `3/5,2/5` example, the five possible indices
produce three first-policy and two last-policy selections.

The view does not generate or authenticate randomness. It records the supplied
draw, chosen interval, probability, pure policy, node identity, mixture identity,
snapshot, and geometry evidence. A trusted source/adapter must admit the draw
and implement any claimed sampling law. Selectively retrying draws changes
that law. A recorded rational by itself proves neither uniformity nor honesty.

A draw performs no state mutation and confers no execution permission. The
execution layer still needs an admitted current draw, a guard for the selected
pure action, resource reservation, a claim, and any provider enforcement. The
chosen policy's continuation witness must be followed after its observations.
A fresh independently optimized deterministic policy cannot replace it while
preserving the original mixture's expected-limit claim automatically.

Stale or altered plans cannot be drawn. Current partial plans can identify a
known feasible mixture, but remain partial; drawing does not turn them into an
optimality certificate.

## Validation

The analytic examples cover the cost-5 to cost-4 improvement, an exact
three-member optimum requiring two active limits, feasible mixtures with no
individually limit-feasible pure member, and attainable-versus-bound vector
separation for revealed adversaries.

An independent 2D polygon oracle eliminates the third probability and intersects
pairs of half-plane boundaries using explicit determinants. It does not use the
implementation's Gaussian elimination, support enumeration, dominance or
objective helpers. It checks 32 models, one model repair each, three preferences
and three limit sets: 576 selections. Cases include one or two adversarial points
per policy, mixed min/max metrics, negative values, weighted and lexicographic
preferences.

A separate exact finite grid oracle checks 40 two-policy integer models. Every
feasible boundary probability in those fixtures has denominator dividing
`lcm(1..7)=420`, so checking all 421 probabilities is exact for those cases.

Further controls cover singular/degenerate bases, strict construction caps,
incomplete pure frontiers, current/cold equality, preference-only reuse,
constraint-only geometric rebuilding, counterfactual isolation, direct metadata
schema attacks, interpreter/source pins, forged inputs, stale draws, interval
boundaries, and exact finite-index frequencies. External model truth, source
authentication, actual randomness and remote execution are separate claims.
