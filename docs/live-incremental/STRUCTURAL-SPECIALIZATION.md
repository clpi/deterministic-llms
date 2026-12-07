# Automatic structural specialization

PRLM can now derive an exact scoped factorization from an ordinary residual
expression program. Users supply the finite variables, objectives, constraints
and tracked sources once. The compiler identifies local contributions; the
existing factor interpreter performs separator-aware elimination; the same
Runtime and Journal maintain the resulting computations. Unsupported opaque
evaluators and structurally oversized local expressions retain residual search.

The distinction matters on the retained Hugging Face experiment. The previous
general residual search visited a bounded prefix and left more than 55 billion
assignments unresolved. The new path compiles that **unchanged DEV expression
program** and establishes its finite optimum across all **114,415,582,592**
assignments. It reads the existing evidence; it performs no new model inference.
See the source-pinned [measurement bundle](../../out/structural-search/README.md)
for current timings, work counts and qualifications.

## One problem, two lawful execution strategies

```python
import incremental_runtime as R
import residual_search as S
import residual_specialization as Z

runtime = R.Runtime(facts, {}, S.register(R.Registry()))
search = S.ResidualSearch(runtime, "routing")
search.configure(problem, preference=preference, bounds=bounds)
result = search.optimize()

# The original facts, variables and program remain the authority.
search.update_sources({"measurement/cost": corrected_cost})
result = search.optimize()
Z.verify_certificate(result)
```

`optimize()` compiles a supported program automatically and returns a
`mode: specialized` certificate. A structurally rejected or opaque program
returns `mode: residual`, its reason, and the existing residual certificate.
No unvisited assignment becomes infeasible because a compilation limit was hit.

For bounded construction, configure an explicit pair cap:

```python
compiled = Z.SpecializedSearch(search)
compiled.configure(initial_pair_budget=0)
partial = compiled.solve()
later = compiled.advance(1000)
```

Each call advances one ready join by at most the requested number of **new
visited pairs**. This is not a wall-clock budget: reference checks, pruning,
dependency validation, copying and snapshot hashing also cost time. The default
Runtime checks repair implementations against reference recomputation; those
reference visits are included in work counters. Unknown evidence can block a
join without leaving any budget work ready. In that case `advance` preserves
the incomplete result and waits for changed evidence.

The specialized view uses a sibling namespace, preserving the original search's
exact node inventory. Its facts and definitions commit through the original
search's `_apply` operation. A durable search therefore has one event history,
one branch head, one source cut and one restart mechanism.

## What the compiler derives

The compilation is a transformation of a validated AST, not an inference that
unrelated choices happen to be independent.

1. It preserves each variable's original option order, including arbitrary
   exact JSON values. Padded index labels permit the factor interpreter to use
   string assignments without changing the original candidate ID.
2. It flattens `add`, `sub` and `neg` into signed additive terms. Each term's
   syntactic variable scope is explicit. Multiplication, indexed selection,
   conditionals, minima and maxima remain exact local expressions on their
   full scope.
3. It packs terms with the same scope into one local factor. A computed table
   interprets each local assignment with the existing rational expression
   interpreter. Missing, null or nonpoint source values produce unknown rows.
4. It lowers global comparisons to sums of local accumulator contributions,
   followed by a root predicate. A seven-variable sum constraint therefore
   does not require a seven-variable Cartesian table.
5. It pushes predicate negations to comparisons and retains the original
   three-valued semantics. Equality channels are protected from dominance.
   An existing minimized public metric can serve as an identical inequality
   channel, avoiding duplicate coordinates.
6. It calculates local row counts before materialization. A local expression
   exceeding `max_factor_rows`, or total local work exceeding `max_total_rows`,
   produces an explicit residual fallback. The defaults are 4,096 rows per
   factor and 65,536 total local rows.

Public AST metrics, query upper/lower bounds and original program constraints
participate in the same compilation. A lower bound on a minimized objective
cannot be applied after discarding all larger values: its opposing accumulator
preserves the necessary distinctions during elimination. Signed contributions
are permitted. No prefix is discarded merely because its current sum exceeds
a budget that a later negative contribution could restore.

`Plan.from_record` recomputes and compares the entire derivation, including
source pins, original program, options, scopes, expressions, accumulator
channels, predicates and row limits. Rehashing a modified plan does not make it
valid. The compiler and expression interpreter remain versioned Python code;
this check is not a formal refinement proof of their implementations.

## Preserve the observer, including canonical choices

Ordinary Pareto pruning of public and hidden constraint coordinates is
insufficient. Suppose two assignments have public cost zero. The first original
assignment uses one unit of a hidden resource; the second uses zero. Both meet
the limit. Removing the first would preserve the objective value but change
the original canonical answer.

The compiled observer therefore permits replacement only when:

- the separator assignments agree;
- every oriented public and monotone hidden coordinate weakly improves;
- every protected coordinate is equal; and
- some public coordinate strictly improves, **or** the replacing assignment
  is no later in the original canonical order.

This relation survives adding a compatible common continuation. Its ordering
also supports the existing fast three-coordinate prefix-minimum pruning
algorithm. Canonical tie handling is part of the law, not a cosmetic sort
applied after a useful assignment has already been discarded.

The public result contains each feasible nondominated metric vector and its
least original candidate ID. Its separate claims are:

| Claim | Meaning |
|---|---|
| `selected_value_exact` | The selected objective value is exact over the declared original finite domain. |
| `canonical_selection_exact` | Selection preserves the original preference and candidate-ID tie rule. |
| `frontier_values_complete` | Every feasible nondominated public metric vector has a retained representative. |
| `finite_domain_infeasible_established` | The completed checked domain contains no feasible assignment. |
| `all_candidate_ids_enumerated` | Always false for this view; tied identities are not all materialized. |

The selected assignment is re-evaluated through the original expression
program and tracked current source reads before presentation. `nominate()` can
then admit that assignment to the original residual search, which evaluates it
again through its ordinary point mechanism. The residual cut is not falsely
marked enumerated or closed by this admission.

## Live evidence and reuse

Each factor input is a computed Definition. It directly reads the source facts
used by its local expressions, including tracked absence and conditional reads.
Source updates invalidate affected local tables and dependent separator
messages. Other messages remain reusable. Preferences are read only by public
selection, so changing weights performs no local factor rows or joins.

Changing the program, variable domains or bounds requires checking the
compilation again. The bridge detects those changes before solving. This
implementation does not promise that arbitrary bound changes reuse existing
pruned messages. Changing an objective's order law can make a previously
discarded row necessary.

Source repair is also not automatically sublinear in total join work. An edit
can affect a root frontier even when most leaf messages remain cached. The
measurement bundle reports actual visited pairs, local rows and elapsed time;
cached-node counts alone are not a performance claim.

Restart reconstructs evaluator caches cold. Durable state preserves source
facts, interpreter definitions, compiler plans, pair budgets and original
residual geometry. It does not persist Python caches as trusted evidence.
Currentness checks fence reads and no-op advances against a changed Journal
head. Historical certificates remain inspectable but fail current validation.

## Executable checks and formal scope

`verify_certificate` checks the compiler derivation, every computed local table
against recorded source observations, the public choice against the original
program, and one coherent receipt cut. The independent factor checker:

- reconstructs factor ownership and separators from scopes;
- verifies each original factor occurs exactly once;
- reconstructs every visited compatible row pair;
- checks each retained row is attainable with its exact signed sum;
- checks every visited candidate has a lawful same-separator replacement;
- checks canonical representatives and equal-vector multiplicities;
- derives complete/partial/infeasible status from actual work and unknowns.

It does not call the factor solver, join implementation, planner or pruner.
Its recorded source observations are premises, not external authenticity
attestations. `validate_current` and `audit_cold` separately check currentness
and maintenance equivalence in the actual Runtime.

`Prlm.FactorPlan` proves the corresponding integer relational laws. A checked
plan consumes the declared factors exactly once, retains every variable read
outside a subtree, reconstructs compatible source witnesses and exact sums,
and derives global coverage by induction from local checked reductions. It
also proves closure of the public/hidden/protected/canonical observer under
composition. The final global cover is a conclusion, not an assumed premise.
The formal choice theorem uses conjunctions of monotone caps and an arbitrary
predicate on protected coordinates. General NNF and three-valued AST predicate
lowering is covered by executable checks and independent oracles, not by that
formal choice theorem.

The Lean model does not prove Python or rational implementation refinement,
AST scope extraction, tuple-to-positional-rank encoding, persistence, source
truth or model accuracy. Formal closure is relative to the declared finite
factor relations. The independent exhaustive and transfer-matrix oracles test
the executable connection on the recorded cases.

## Integration and compatibility

This change builds on the landed joint context-policy, live recorded-execution
and Journal admission integration. Both historical HF command entry points
delegate to its shared reviewed-source verifier: current scientific bytes and
all frozen experiment contracts are checked, while historical source-dependent
analyses run against their unchanged reviewed source cut. The old result
manifests and failed scientific controls are not regenerated.

The factor interpreter is version 2 because its declared observer affects
pruning semantics. Existing version-1 snapshots are not silently reinterpreted.
Reconfigure from the admitted original domain or program under the new
registry; retain old journals with their original interpreter for historical
replay. Ordinary legacy factor domains created with the current API use
`observer=None` and retain their previous metric-frontier behavior.

## Limits and research attribution

Bucket/variable elimination and multiobjective coordination graphs are prior
art. This contribution is their checked automatic connection to PRLM's
ordinary expression semantics, current evidence, canonical observer, residual
fallback and durable decision history. It is not a claim to have invented
variable elimination or to outperform all optimizers.

Complexity depends on separator width, local table sizes and the number of
retained tradeoffs. Dense interactions can remain exponential. Scope ordering
is deterministic and preserves locality in the recorded chains and grids; it
is not a proof of minimum treewidth. Source uncertainty may conservatively
prevent closure even when a stronger symbolic method could eliminate it.

The retained HF optimum says what the frozen DEV domain supports. It does not
establish future accuracy, universally optimal routing, calibrated uncertainty
or a new state-of-the-art language model.

Primary prior art: Rina Dechter, *Bucket Elimination: A Unifying Framework for
Reasoning* (1999), DOI 10.1016/S0004-3702(99)00059-4; Diederik Roijers, Shimon
Whiteson and Frans Oliehoek, [*Computing Convex Coverage Sets for Multi-Objective
Coordination Graphs*](https://www.cs.ox.ac.uk/people/shimon.whiteson/pubs/roijersadt13.pdf)
(2013).
