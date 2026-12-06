# Compositional context and policy validation

This is the current local validation record for the strengthening built on
`efcc65d6b46aabd9245d76c0d2d79d3761362b9b`. It extends the previously merged reactive
runtime. The [architecture](../../REACTIVE-CONTEXT-POLICY.md) remains the design
authority; the [prior validation](REACTIVE-VALIDATION.md) is retained as historical
evidence for its own source revision.

The implementation adds exact context compilation, objective-independent
contingent frontiers, exact rational policy mixtures, current generation binding,
and checkpoint/delta Journal storage. All use the existing Runtime, Registry,
Definition, Receipt, Journal and Actuator contracts.

## Gate and reproducibility

The [combined local receipt](compositional-validation-results.json) records
**403 passing tests across 19 focused suites**, in 66.622 seconds on the recorded
host. It records every command, output, exit code, test count, environment and
SHA-256 source fingerprint. All harness Python and Lean source hashes were the
same before and after the run. This is 123 more tests than the prior 280-test
reactive gate, including an original-planner metadata control and a fresh-schema rollback control.

| Suite | Tests |
| --- | ---: |
| Incremental Runtime | 31 |
| Finite coupled policy | 22 |
| Original Journal | 21 |
| Incremental adapters | 16 |
| Incremental system | 13 |
| Initial live incremental reference | 23 |
| Selective policy | 16 |
| Incremental relations | 29 |
| Original contingent policy | 45 |
| Independent belief oracle | 1 |
| Live knowledge | 28 |
| Reactive execution | 23 |
| Reactive watcher | 11 |
| Reactive integration | 2 |
| Context compiler | 23 |
| Contingent frontier | 32 |
| Contingent mixture | 30 |
| Journal storage | 20 |
| Live generation binding | 17 |
| **Total** | **403** |

The local gate covers the dependency-free semantic suites. The repository's full
`harness/check_python.py` discovers **38 evaluator test scripts**, including those
requiring the dependency-complete CI environment. Remote CI and merge evidence
are recorded on the associated pull request; this local receipt does not claim
that a remote gate ran before publication.

The new focused commands are:

```sh
python harness/test_context_compiler.py -v
python harness/test_contingent_frontier.py -v
python harness/test_contingent_mixture.py -v
python harness/test_journal_storage.py -v
python harness/test_live_generation.py -v
python harness/compositional_examples.py
bash lean/check.sh
```

The optional independent LP comparison requires SciPy and is deliberately not a
dependency-free `test_` script:

```sh
python harness/check_mixture_lp.py --output docs/live-incremental/mixture-lp-review-results.json
```

## Exact context compilation

The [context compiler](CONTEXT-COMPILER.md) is compared against an independently
written exhaustive oracle across **100 live revisions and eight layouts**. The
oracle independently computes constraints, complete rendered prompt tokenization,
Pareto membership and weighted selection. It does not call the implementation's
selection helper to obtain its expected result.

Permanent controls cover mandatory obligations, dependencies and exclusions,
permission revocation, unknown guards, source-value bindings, inherited source
and permission qualification, framing, tokenizer identity, model identity,
nonadditive token boundaries, current certificate validation, incomplete domains,
and cold recomputation. Admission pins a summary's inherited premises; refreshing
its parent does not rewrite the premises of an already admitted summary.

The executable fixture changes the selected prompt from a 16-token full layout,
to a four-token summary after a smaller window, to a two-token public question
after revocation. Budget and permission updates execute **no tokenizer node**.
The exact node work is in [the example receipt](compositional-examples-results.json).
This is a measured reuse property of that dependency graph, not a general
latency or memory complexity bound.

## Contingent frontiers and observer laws

The [frontier](CONTINGENT-FRONTIER.md) retains deterministic policies contingent on
observations. It is compared with an independent complete policy-tree oracle
over **96 model states and 1,152 preference/limit selections**, plus 48 capped
cases. Tests exercise partial information without hidden-state clairvoyance,
chance composition, mixed adversarial envelopes, model changes, hard resources,
unknown transitions, exact caps, continuation witnesses, currentness and cold
recomputation.

Every envelope point represents an attainable expected payoff under an
environment strategy. A vector composed from independently worst coordinates is
never reported as if one strategy attained it. Metrics are oriented for
minimization before comparing envelopes. The declared pruning order is:

\[
A\preceq B\quad\Longleftrightarrow\quad
\forall a\in A\;\exists b\in B:\;a\leq b.
\]

The implementation retains canonical executable representatives of equivalent
envelopes. It does not enumerate every behaviorally distinct tied policy.

Preference and limit changes in the fixture evaluate exactly **one selection
node**, with **zero policy or environment-envelope compositions**. Following an
already selected policy uses its stored child witness. Reoptimizing each child
independently under an original global expected limit would change that policy
and can invalidate its resource or risk allocation.

### Lean gate

The complete existing Lean gate passed with the new
[`Prlm.Frontier`](../../lean/Prlm/Frontier.lean) module. Its 16 checked theorems
establish reflexivity/transitivity, translation, nonnegative scaling, envelope
composition/union, monotone weighted scores, bounds, finite worst-case observers,
hard-limit preservation, and replacement under the declared observer class.

The module uses signed integer coordinate functions and nonnegative integer
weights. Its exact nonempty-envelope maximum handles negative costs without
introducing a spurious zero payoff. The new theorem audit reports only the
standard `propext` and `Quot.sound` axioms where needed; no `sorry` is introduced.

This is an algebraic theorem layer. It is not a Python refinement proof, a proof
of rational normalization, a formal simplex vertex theorem, or a proof that an
empirical world model is correct. The full proof output is retained in the
combined local receipt.

## A strictly stronger policy class: rational mixtures

The [mixture interpreter](CONTINGENT-MIXTURE.md) solves an exact rational linear
problem over the retained pure policies. Its geometry is preference-independent;
its selection is preference-dependent. Supports and active constraints are
enumerated with an actual basis-work cap. An incomplete pure frontier or
incomplete basis enumeration withholds a global optimality/infeasibility claim.

The fixture contains these deterministic `(cost, loss)` pairs:

| Policy | Cost | Loss |
| --- | ---: | ---: |
| Fast | 0 | 10 |
| Balanced | 5 | 6 |
| Careful | 10 | 0 |

With expected loss at most 6, the best deterministic choice costs 5. The exact
mixture assigns `3/5` to Fast and `2/5` to Careful, yielding cost 4 and loss 6.
The five possible uniform integer draws reproduce those weights exactly.
These are declared fixture metrics, not measured language-model accuracy.

Thirty tests include **576 exact independent polygon-oracle comparisons** and
**40 two-policy models checked at 421 exact applicable probabilities each**.
Other controls check signed metrics, mixed minimization/maximization, lexicographic
preferences, adversarial payoff sets, cap accounting, malformed draws, forged
source definitions, live metadata, currentness and cold equality.

An independent reviewer additionally compared **160 generated models** against
SciPy 1.17.0 / HiGHS 1.8.0, using the original unpruned payoff sets. All weighted
and sequential lexicographic objectives agreed within an absolute tolerance of
`1e-7`. [The independent receipt](mixture-lp-review-results.json) records seed
6221, source/checker fingerprints, cases and controls. This is independent
floating-point evidence, separate from the exact rational test oracles.

The fixture's preference update evaluates one mixture selection node and three
vertex objectives. It performs **zero new LP basis solves and zero contingent
policy compositions**. Changes to limits can change feasible geometry and must
rebuild the affected geometry.

The randomization law is explicit: the environment can observe the sampled pure
policy. Robust expected coordinate limits and the worst objective payoff are
computed separately. An individual draw may exceed an expected metric limit;
pathwise safety and resource constraints apply to every pure member. Supplied
draws are recorded inputs. The interpreter does not authenticate the random
source, sample secretly, or dispatch actions.

## Actual PRLM invocation interface and live continuation

The [generation binding](GENERATION-BINDING.md) joins current complete context and
policy selections to an explicit route/action/model contract. It checks the real
LM input identity and encoder before and after preflight and produces exactly the
argument shape consumed by `gpu_gen.LM.generate`.

The composed fixture invokes that actual batching method with an injected
completion. It performs **one local interface call and zero remote model calls**.
Its sequence establishes all of the following:

1. Prepare an invocation with full context.
2. Revoke an inherited permission and refuse its stale claim.
3. Cancel the old intent and bind the remaining public context.
4. Reserve the exact four-token output ceiling under a coherent Journal head.
5. Claim, obtain the injected one-token completion, and settle its actual spend.
6. Admit the observation and checked continuation query in one Journal event.
7. Observe terminal policy state `done` and deny the completed generation request.
8. Replay to the same state and compare current and cold receipts.

Final generated-token accounting is capacity 8, spent 1, held 0, available 7.
The complete Journal also passes `audit_storage()`.

Seventeen binding controls cover stale optima after an alternative improves,
route/action/model mismatch, request parameters, mutable encoders, imported
definitions, insufficient output-token capacity, redefinition pins, permissions,
and concurrent Journal revocation during preflight. The latter mutation is
outside the checkout's local cut; the captured Journal head lease refuses
preparation and creates no resource hold.

This establishes local composition and interface behavior. The costs, tokenizer
and completion in the fixture remain declared inputs. Prediction calibration,
model-quality gains, driver enforcement, remote idempotency/fencing, and units
other than generated-output tokens retain their explicit adapter obligations.

## Storage: measured durable improvement and recovery tradeoff

The [storage implementation](JOURNAL-STORAGE.md) stores exact changed-key deltas
and periodic checkpoints while preserving the full canonical semantic state ID.
Warm reconstruction checks the current stored bytes of every checkpoint/delta
record used to reconstruct the requested state before reusing a validated
semantic snapshot. Full audit also covers older history. Publication indexes
route branch/node queries without turning those indexes into semantic authority.

Twenty storage tests cover full/delta equality, independently maintained facts,
fork replay, equal-value evidence renewal, checkpoints, malformed deltas, missing
bases, warm ancestry tampering, migration rollback, concurrent admission, typed
corruption errors, indexed page isolation, altered routes and forged historical
receipts. The original Journal and watcher suites also pass.

The [final benchmark](journal-storage-results.json) uses fresh subprocesses and
identical 32-update sparse histories. Both arms use the same verified-cache
optimization. It compares all state IDs, final receipts, independently maintained
facts and replay, and records storage, commit time, recovery and peak RSS.

| Measure, 10,000 input keys | Full snapshots | Checkpoints and deltas |
| --- | ---: | ---: |
| State-body bytes | 58,310,770 | 3,548,046 |
| Actual database bytes | 60,223,488 | 5,390,336 |
| 32 commits, seconds | 26.689 | 20.298 |
| Replay, seconds | 19.945 | 13.327 |
| Terminal cold restore, seconds | 0.577 | 0.571 |
| Peak worker RSS, KiB | 245,444 | 240,400 |

This run has 16.4 times fewer state-body bytes and 23.9% lower measured commit
time. Terminal cold restoration is similar in this run. The last step is a checkpoint, so
the terminal restore measures checkpoint recovery; the commit sequence traverses
the intervening delta depths. Single-run times are observations, not a statistical
latency guarantee or deployment-independent speedup.

The earlier verified-cache run, retained in the
[preceding source revision](https://github.com/clpi/deterministic-llms/blob/95f3522a2ffcf284b7fd2769c9fef3e29e9ce201/docs/live-incremental/journal-storage-results.json),
recorded 30.739 → 25.582 seconds for commits and 0.672 → 0.800 seconds for terminal
restoration, with identical storage sizes. The final-source rerun refreshes the
implementation fingerprint after the constructor fix; timing variation does not
establish that this fix accelerates commits or that cold recovery is faster.

The [pre-cache experiment](journal-storage-before-cache-results.json) is retained,
including its exact earlier Journal source. It found a real CPU regression despite
smaller storage. Verified warm reconstruction addressed that regression; the full
snapshot comparison received the same optimization.

Runtime snapshot copying and hashing still traverse complete state, and a changed
fact/definition is a whole-record delta. This is not end-to-end O(delta) execution.
Hashes detect inconsistency under the stated access model; they do not authenticate
a malicious database writer or prevent a complete rollback. Indexed reads check
returned routes; full audit is required to discover a row hidden by altered routing.

## Review corrections and remaining gates

Independent and adversarial review led to permanent corrections for:

- An old context winner remaining individually eligible after a better alternative
  appears; the current selection now tracks the whole declared alternative set.
- A refreshed parent silently refreshing an old summary's inherited premises.
- Mutable model identity during encoding and missing route/model/action binding.
- Malformed imported generation parameters and concurrent preflight revocation.
- Invalid live model metadata such as a metric direction of `sideways`; the same
  canonical validator now serves original Planner, Frontier and Mixture.
- Warm ancestry BLOB corruption escaping the Journal's typed integrity boundary.
- Fresh schema creation surviving a constructor failure; one explicit transaction
  now covers base tables and routing migration, with a red/green rollback control.
- Completion inspection without actually advancing the live continuation.

Generalization proceeds through declared interpreters and their laws. It does not
follow from accepting arbitrary JSON. Current open gates include learned model
qualification, production source authentication and scope ownership, scalable
unbounded or approximate solvers with residual certificates, persistent in-memory
structures and incremental commitments, multimodal and model-state reuse
contracts, distributed admission, and provider-enforced remote effects. The
separate additive/selective continuation remains a reviewed convergence target,
not a capability merged by this increment.
