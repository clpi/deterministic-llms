# Automatic structural specialization

PRLM can now derive an exact scoped factorization from an ordinary residual
expression program. Users supply the finite variables, objectives, constraints
and tracked sources once. The compiler identifies local contributions; the
existing factor interpreter performs separator-aware elimination; the same
Runtime and Journal maintain the resulting computations. Unsupported opaque
evaluators, structurally oversized local expressions and constrained programs
whose sources cannot safely be evaluated eagerly retain residual search.

The distinction matters on the retained Hugging Face experiment. The PR #20
measurement compiled the **unchanged DEV expression program** and established
its finite optimum across all **114,415,582,592** assignments, where the earlier
general residual run left more than 55 billion assignments unresolved. It read
existing evidence and performed no new model inference. The source-pinned
[measurement bundle](../../out/structural-search/README.md) records those timings,
work counts and qualifications at its original compiler source cut. They are
historical measurements; they do not qualify the changed implementation of the
post-#20 short-circuit correction described below.
The correction's [separate qualification](../../results/integration-followup/validation.json)
records the complete 81-script evaluator gate and the current HF closure regression.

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
if result["mode"] == "specialized":
    Z.verify_certificate(result)
else:
    S.verify_certificate(result["residual"])
```

`optimize()` compiles a supported program automatically and returns a
`mode: specialized` certificate when both compilation and current source
qualification succeed. A structurally rejected or opaque program, or a
constrained program with unqualified sources, returns `mode: residual`, its
reason, and the existing residual certificate. Verify the certificate for the
returned mode. Declining specialization never makes an original assignment
infeasible or marks an unvisited assignment complete.

For bounded construction, configure an explicit pair cap:

```python
compiled = Z.SpecializedSearch(search)
compiled.configure(initial_pair_budget=0)
partial = compiled.solve()
later = compiled.advance(1000)
```

In specialized mode, each `advance` call advances one ready join by at most the
requested number of **new visited pairs**. In residual mode, the same allowance
goes to the original search's split/point-admission steps. Neither is a wall-clock
budget: reference checks, pruning, dependency validation, copying and snapshot
hashing also cost time. The default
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
   interpreter. Missing, null or nonpoint source values can produce unknown
   rows in unconstrained programs. Original constrained programs first pass
   the source qualification below, or continue through residual search.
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

## Preserve short-circuit source reads

The post-#20 correction addresses an executable mismatch in eager constraint
lowering. For example, the original predicate `true OR unused <= 1` succeeds
without reading `unused`. Compiling both operands into eagerly evaluated
accumulators could instead block on a missing value or raise on malformed data.
The same issue applies when a failed original constraint suppresses later
constraints or metric evaluation.

A tracked `source_guard` now runs before any factor is demanded. For an original
program with constraints, it qualifies every statically possible source in the
metrics and constraints as an exact numeric **base fact**: an exact rational or
a singleton numeric range. It observes base-fact membership before reading
values. A missing or computed source, malformed numeric value, null, nonpoint
range, or explicit partial numeric conditional chooses the original residual
strategy before factor materialization. Unconstrained programs retain their
existing local-expression evaluation behavior.

Qualification may inspect direct fact data that an original predicate would
skip. It never invokes a computed-source callback speculatively. The residual
decision continues to use the original ordered, lazy reads and dependency
receipts, including uncertainty and errors from sources it actually requires.
A failed qualification is a choice of execution strategy, not an observation
that any candidate is unknown or infeasible.

The guard remains part of the same Runtime and Journal. Withdrawing or changing
a source rechecks qualification; admitting exact base facts automatically allows
the next solve to return to factor mode. The residual geometry is retained
through either transition. Every specialized certificate includes the guard
receipt, and its verifier replays the qualification from recorded observations
and checks that the guard, factors and root share one coherent evidence cut.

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
The source guard additionally tracks the membership and values needed to admit
eager reads for constrained programs. Source updates invalidate affected local
tables, dependent separator messages and the relevant qualification receipt.
Other messages remain reusable. Preferences are read only by public selection,
so changing weights performs no local factor rows or joins.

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

For `mode: specialized`, `residual_specialization.verify_certificate` checks the
compiler derivation, independently replays the required source qualification,
checks every computed local table against recorded source observations, and
checks the public choice against the original program and one coherent receipt
cut. It rejects a missing, altered or nonqualifying guard even if certificate
hashes are recomputed. For `mode: residual`, pass the nested `residual` certificate
to `residual_search.verify_certificate`. The independent factor checker:

- reconstructs factor ownership and separators from scopes;
- verifies each original factor occurs exactly once;
- reconstructs every visited compatible row pair;
- checks each retained row is attainable with its exact signed sum;
- checks every visited candidate has a lawful same-separator replacement;
- checks canonical representatives and equal-vector multiplicities;
- derives complete/partial/infeasible status from actual work and unknowns.

It does not call the factor solver, join implementation, planner or pruner.
Its recorded source observations are premises, not external authenticity
attestations. `validate_current` checks the returned view against current Runtime
state. For a specialized certificate, `audit_cold` separately checks maintenance
equivalence against a cold Runtime.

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
AST scope extraction, short-circuit evaluation or source-read traces,
tuple-to-positional-rank encoding, persistence, source truth or model accuracy.
The source-guard correction therefore changes the executable compiler boundary,
not the finite-relation theorem statements or proofs. Formal closure is relative
to the declared finite factor relations. The independent exhaustive and
transfer-matrix oracles test the executable connection on the recorded cases.

## Integration and compatibility

This change builds on the landed joint context-policy, live recorded-execution
and Journal admission integration. Both historical HF command entry points
delegate to its shared reviewed-source verifier: current scientific bytes and
all frozen experiment contracts are checked, while historical source-dependent
analyses run against their unchanged reviewed source cut. The old result
manifests and failed scientific controls are not regenerated.

The factor interpreter is version 2 because its declared observer affects
pruning semantics. The post-#20 correction also versions the compiler plan and
specialized certificate as `prlm.residual-factor-plan.v2` and
`prlm.residual-specialization.v2`; factor-table, source-guard and selection
operations use version 2. Existing version-1 records are not silently
reinterpreted or accepted as version-2 certificates. Reconfigure from the
admitted original domain or program under the current registry. The specialized
view detects changed compiler/source pins and rebuilds using its stored options.
Retain old journals and certificates with their original interpreter and source
cut for historical replay.

Ordinary legacy factor domains created with the current API use `observer=None`
and retain their previous metric-frontier behavior. An explicit compiled
observer must have nonempty public coordinates disjoint from protected
coordinates, so its active pruning vector cannot be empty. Supplying structural
options to `optimize` applies them through `configure`; omitting options resumes
the stored configuration. Explicit reconfiguration can reset its initial pair
budget. These two reviewed behaviors required no corrective code change.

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
