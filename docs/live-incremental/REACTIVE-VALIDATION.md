# Reactive context and policy validation

This is the retained gate for the source/contingent integration in PR #15.
[COMPOSITIONAL-VALIDATION.md](COMPOSITIONAL-VALIDATION.md) records the subsequent
context compiler, frontier/mixture, generation binding and storage strengthening.
Historical measurements and source fingerprints below are retained as recorded.

Baseline: `clpi/deterministic-llms@3ab53203ea88384f7694910b349ad298a598a052`.
The current architecture is [REACTIVE-CONTEXT-POLICY.md](../../REACTIVE-CONTEXT-POLICY.md).
The raw local gate is [reactive-validation-results.json](reactive-validation-results.json).
The executed examples and matching source fingerprints are in
[reactive-examples-results.json](reactive-examples-results.json).

## What is tested

| Suite | Tests | Scope |
| --- | ---: | --- |
| Existing dynamic runtime | 31 | Dynamic observations, evidence, updates, cycles, independent oracle. |
| Existing coupled finite policy | 22 | Exact frontier/selection, coverage, context changes, counterfactuals. |
| Journal and receipt decoding | 21 | Replay, current publication, concurrency, corruption, exact record schemas. |
| Existing adapters | 16 | Existing selective and positive-rule semantics. |
| Existing incremental system | 13 | Cross-cut dependencies and race controls. |
| Existing positive-rule reference | 23 | Grounded closure, withdrawal and independent finite closure oracle. |
| Existing selective policy | 16 | Ordered evidence/cost/stopping contract. |
| Change algebra and relations | 29 | Derivative protocol, cross-term joins, multiplicities, absence, ordering, cold equality. |
| Contingent policy | 44 | Chance/adversarial semantics, complete-tree oracle, information, caps, resource paths. |
| Independent hidden-state oracle | 1 | 40 latent models and 1,280 complete observation-only policy trees. |
| Live knowledge | 28 | Source sequence/epoch, coverage, evidence conflicts, time, atomic deliveries, recovery. |
| Local execution | 23 | Reservations, guard changes, fences, retries, forks, unknown outcomes, overruns and imported schema failures. |
| General graph watcher | 11 | Coherent bundles, value/evidence modes, cursors, races, corruption and namespaces. |
| Integrated reactive scenarios | 2 | Information value and evidence→policy→claim→observation→continuation. |
| **Total focused tests** | **280** | **143 additions relative to the previous 137-test focused gate.** |

The exact final command outputs, source hashes, exit codes and timings are in the
JSON gate receipt. The repository-wide evaluator runner discovers 33 scripts,
including suites requiring dependencies unavailable in this local focused
environment; the PR's CI executes that full gate separately. Timings in the
local test receipt describe test execution and are not performance benchmarks.
The initial complete local gate ran 277 tests. External review then led to two
execution validation fixes and three additional tests; the execution and
integrated suites were rerun, with unchanged source hashes for other semantic
modules. Both phases and the superseded command outputs are retained in the
receipt. Repository CI checks every script again at the final PR commit.

### Independent oracles

The relation tests run 400 generated multi-source histories and compare six
maintained views with independent expanded-row calculations, as well as fresh
Runtime receipts. Contingent tests run 360 generated model/repair comparisons
against enumeration of complete policy trees. These are generated cases within
declared finite bounds, not exhaustive enumeration of all possible models.

The separate hidden-state oracle fixes observation-contingent policy trees,
executes each tree on the original latent transitions and averages under the
initial distribution. It does not use the solver's belief lowering, Bellman,
objective, normalization or rational helpers. Its 40 models include ambiguous
observations, posterior changes, horizons two/three and negative additive costs.

Knowledge tests include an 80-transition independent source-history oracle with
current/cold bundle comparisons. A longer 180-transition development run passed,
but the checked-in CI case uses 80 because full journal snapshots and retained
delivery witnesses make long histories expensive. The shorter permanent run
does not change the scope of the semantic claim.

Earlier focused suites retain their own generated and exhaustive controls,
including the original positive-rule reference's 10,816 finite transition cases.
These layers establish different properties and are not pooled into a fabricated
single exhaustive proof count.

## Executed examples

Run:

```sh
python harness/reactive_examples.py
python harness/test_reactive_integration.py -v
python harness/incremental_relations.py
```

### Information value

| Declared observation model | Selected behavior | Exact expected fixture cost |
| --- | --- | ---: |
| No measurement available | Respond immediately under the current belief. | 5 |
| Perfect measurement | Inspect, then respond according to the observation. | 1 |
| Measurement accuracy 3/4 | Inspect, then respond according to the posterior. | 7/2 |
| Uninformative measurement | Skip measurement and respond immediately. | 5 |

The unused uninformative measurement would cost 6, including its acquisition
cost. The planner does not condition a response on an unobserved latent state.
These are consequences of supplied fixture costs/probabilities; they are not
measurements of an LLM, sensor or production policy.

### One journal from evidence to feedback

The integration scenario builds a relational context join, a source-evidence
query, a contingent planner, a derived action guard, generic observer delivery,
and local resource execution on one Registry/Runtime/Journal substrate.

An owner's supporting assertion permits an inspection. A second source's
refutation changes the proposition to `both`; the current guard becomes unknown
and a prepared claim is refused. The preparation is canceled. Withdrawing that
refutation restores eligibility; a new intent is reserved and claimed.

A simulated transport timeout changes completion to uncertain, preserving the
held call. A later declared fixture observation settles the charge at one call.
That observation is admitted and advances the policy to the corresponding
continuation, `respond-left`. The complete journal replay equals the stored
current state, and selected current receipts equal their fresh cold evaluations.
The scenario makes zero external calls. It emits four knowledge deliveries and
four generic graph deliveries at the checked cuts.

### Actual operator work

The measured query starts with 32 left rows and 24 matching right rows. After
inserting one left row:

| Counted work | Incremental | Cold |
| --- | ---: | ---: |
| Join pair contributions | 24 | 792 |
| Group row contributions | 24 | 792 |
| Ordering comparisons | 6 | 113 |
| Ordering validation comparisons | 32 | 32 |
| Right-side rows indexed | 24 | 24 |

The result and full current receipts match the cold interpretation. This example
explicitly uses trusted versioned derivatives, then performs an independent
empty-cache audit. Default derivative registration runs the ordinary reference
evaluator for the repaired node and compares value plus full current trace.
That per-node check can reuse children; it is distinct from the cold audit.

There is no end-to-end latency or O(delta) claim here. Parsing old/current bags,
constructing differences, copying, index building, list movement, snapshot
hashing and durable full-snapshot storage remain accounted implementation work.

## Formal results

[Prlm/Change.lean](../../lean/Prlm/Change.lean) adds seven theorems:

- `compose_exact`: local exact derivative laws compose.
- `replacement_exact`: full replacement is a correct fallback interpretation.
- `identity_exact`: forwarding a change preserves the identity computation.
- `product_delta_exact`: simultaneous product updates include the cross-term.
- `filter_delta_exact`: signed filter updates are linear.
- `reserve_vector`: a fitting joint reservation preserves every capacity.
- `settle_vector`: substituting an actual charge within its held ceiling preserves capacity.

The full cold Lean build, hygiene scan and axiom check are executed by
`bash lean/check.sh`. The new composition/replacement/identity theorems use no
axioms; the other new theorems use only Lean's standard `propext`/`Quot.sound`.
There are no new custom axioms or proof gaps. These are abstract laws; the Python
implementation is tested against them and independent oracles but has no
machine-checked refinement proof. Resource theorems assume charges within their
declared ceilings; observed overruns are retained as breaches by the protocol.

## Review findings resolved

| Finding | Resolution and permanent control |
| --- | --- |
| An omitted belief plus a declared horizon value could conceal unsafe support or erase terminal cost. | Omitted beliefs have unknown safety before boundary interpretation. Lower-budget regressions preserve unknown status. |
| Reconfiguring a parent planner could delete a nested planner namespace. | Distinct ancestor/descendant ownership is rejected before mutation. |
| Hierarchical actuator/watcher namespaces could contaminate prefix inventories. | Canonical namespace encoding and independent-inventory regressions. |
| A decision root could change implementation between prepare and claim while returning the same action. | Require a derived decision and pin its root Definition/generation for the intent. |
| Nested malformed publication receipts could pass an outer hash check and crash consumers. | Shared exact Receipt/Dependency decoders, evidence self-consistency checks, typed IntegrityError across read APIs. |
| A newly detected source gap could be confused with an automatic retraction of old completeness. | Reject source batch without mutation; explicitly admit `invalidate_coverage`, requiring fresh source watermarks. |
| Missing action on an allow result had inconsistent error classification. | Check required schema before comparing the exact action; distinguish explicit null from absence. |
| Malformed imported terminal costs could crash accounting. | Refuse invalid intent/capacity/accounting records with ContractError; never skip a charge or substitute zero. |

The receipt decoder validates structure and evidence binding, not authenticity.
A negative control constructs a self-consistent forged receipt that passes
decoding but fails current Runtime validation. Exact business retries remain
historical results, even after a denied guard or changed expected-head condition;
they neither execute again nor grant fresh permission.

The reported adversarial-order inversion was rejected after checking its
arithmetic and existing independent tests: with a lower-is-better objective,
minimizing its negation selects the largest original objective, exactly the
adversary's worst branch. The reference's publication scan also retains its
documented whole-journal integrity boundary: corruption encountered in another
branch may stop reads. Per-branch availability/indexing is an explicit later
storage contract, rather than a silent weakening of validation.

## Boundaries retained

All remote data in these tests are declared fixtures or locally admitted records.
Callbacks are trusted pure versioned interpreters, not sandboxed Python. Source
authentication, resource issuance and namespace access control belong to
admission/service adapters. The contingent optimizer uses a declared finite
model/horizon and common additive preference; richer risk constraints or
unbounded planning need their own interpreters. Generic subscriptions reconcile
current cuts and may coalesce intermediate states. Local fences do not enforce
remote exactly-once behavior. These boundaries are explicit design contracts,
not silently assumed capabilities of a successful local test run.
