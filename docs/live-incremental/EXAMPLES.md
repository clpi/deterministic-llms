# Executable cross-domain examples and repair measurements

The general runtime is exercised through three adapters without changing its
scheduler, dependency representation, or receipt implementation. The examples
operate on explicit JSON observations. Their exactness is relative to those
observations and the registered deterministic evaluators; supplied observations
are not automatically established as true facts about the external world.

Run all scenarios:

```bash
python harness/incremental_examples.py
```

Run the independent integration attacks:

```bash
python harness/test_incremental_system.py -v
```

Run scenarios and the reproducible synthetic comparison:

```bash
python harness/incremental_examples.py --benchmark --nodes 96 --rounds 3000 --repeats 7 --output docs/live-incremental/examples-results.json
```

The runner checks source hashes before and after measurement and refuses to
write a result if the runtime, policy, or examples file changed during the run.
The JSON report retains source hashes, environment, individual timings, work
counts, and the cold/incremental value comparisons. Reproducing it on another
machine is expected to change timings; no timing threshold is a CI gate.

## 1. Retrieval and context assembly

A tracked query selects the two highest-ranked active documents containing a
specified literal term. A second computation renders those selected documents.
The evaluator reads document membership through `Reader.scan`, so a document
that did not exist when the query was first evaluated can invalidate the query.

| Event | Expected context |
|---|---|
| Initial documents A and B | A, then B. |
| Unrelated telemetry changes | Same context; neither query nor renderer callback runs. |
| New correction Z enters with a higher rank | Z, then A. |
| Correction Z is withdrawn | A, then B again, under a later snapshot. |

The example independently asserts the selected document IDs and rendered text.
It exercises an unseen query-member insertion rather than only editing a source
already included in the old result. Collection evidence includes membership
history, so a temporary insertion and withdrawal can change provenance even
when the rendered value returns to its initial value.

This adapter is a literal lexical query. It is not an embedding implementation
or a measurement of semantic relevance or model-answer accuracy. An embedding
or remote-search adapter must supply index identity, completed result scope,
and all other changing inputs through the same tracked interface.

## 2. Artifact and release eligibility

A source record contains content bytes and an origin identifier. One evaluator
computes the SHA-256 identity of the content. A value-only consumer renders the
artifact label. An evidence-sensitive release evaluator checks the artifact,
a matching test observation, a grant, and the absence of a revocation.

| Change | Required result |
|---|---|
| Change the source origin while preserving content bytes | Artifact value remains equal; release evidence is recertified; value-only label callback is retained. |
| Insert a previously absent revocation | Release eligibility becomes false. |
| Withdraw the revocation | Eligibility becomes true at the new cut, subject to all other conditions. |
| Change content while retaining the old test report | Eligibility becomes false because the test names the old artifact. |

This separates value equivalence from evidence equivalence in actual execution.
The output can remain byte-for-byte identical while its supporting derivation
changes. Consumers choose which observation matters through `observe="value"`
or `observe="evidence"`; current receipts still bind their complete derivation.

The example hashes supplied bytes and consumes a supplied test observation.
It does not run a compiler or test executable, authenticate a grant, or perform
a release. The same computation can be fed real build and test receipts by an
adapter, with those adapter validity obligations stated separately.

## 3. Coupled model/checker routing

The policy evaluator evaluates complete assignments from a four-candidate domain.
The risk numbers are supplied example observations, with a deliberately
non-additive interaction: adding the checker reduces the small model's risk by
five units and the large model's risk by one unit.

| Candidate | Cost | Risk |
|---|---:|---:|
| Small model, no checker | 2 | 6 |
| Small model, checker | 5 | 1 |
| Large model, no checker | 7 | 2 |
| Large model, checker | 10 | 1 |

Both metrics are minimized. Under `cost + 2 × risk`, the chosen route is the
small model with a checker. Changing the preference to `4 × cost + risk` selects
the small model without a checker and executes no candidate evaluator callbacks.
The existing candidate outcomes support the new preference query.

An explicit denial of the small-model/checker candidate then makes the large
model without a checker the preferred route. That candidate was previously
dominated; retaining the complete candidate domain allows it to reappear on
the frontier. Only the newly denied candidate's evaluator reruns before the
separate cold semantic audit, which reexecutes all four candidate evaluators.
The report records live callbacks and audit callbacks separately.

The independent certificate checker covers candidate-table completeness,
constraint filtering, exact rational comparisons, nondominance, dominance
witnesses, and preference selection. The cold audit checks correspondence to
fresh registered evaluator execution. Neither establishes that the example
risk values predict real models. No model calls are made by this scenario.

## 4. Adversarial integration coverage

The separate system suite adds checks beyond the component unit tests:

- Four hundred deterministic edits are checked against a direct formula over
  raw input mappings. The oracle does not call the runtime's cold evaluator or
  read its dependency graph. Edits include dynamic branch selection, optional
  input insertion/removal, collection membership, equal-value source writes,
  changed definition parameters, and periodic restoration.
- Forks mutate independently and restore with the expected selected inputs.
- A failed child evaluation cannot publish the old successful parent result.
- A different registered implementation version changes the computation even
  when its input value is unchanged.
- A controlled update between two policy candidate demands must raise
  `RevisionConflict`; a mixed-cut optimum cannot be published as exact.
- Two journal instances race to update one parent event. Exactly one update
  is admitted, and a restarted replay reproduces the winning result.
- A source-lineage change between evaluation and publication rejects both an
  old head and an old receipt at the new head, even when the result value is
  unchanged. Fresh evaluation enables a new local publication.
- Invalid falsy update mappings and tuple/list JSON-coercion aliases are refused
  before the idempotency path can treat them as an already admitted request.

The policy interleaving and journal request-coercion cases found concrete bugs
during independent review. They now have regression tests. The race tests concern
SQLite-local admission and publication; they do not establish distributed
exactly-once delivery, remote effect fencing, or arbitrary concurrent callbacks.

## 5. Measurement contract

The measured graph contains 96 input leaves, 96 derived leaves, and one aggregate.
Each derived callback performs 3,000 deterministic integer recurrence steps.
This supplies controlled computation cost without model downloads, network
calls, or paid execution. Both arms execute the same registered functions.

The incremental arm includes input admission, snapshot serialization/hashing,
dependency propagation/validation, and demand. The cold arm includes construction
from the updated input mapping plus demand. Initial incremental construction is
recorded separately. Each sample checks equal final values. Callback counts are
recorded separately from wall time; leaf callback timing is also recorded, and
is contained within the end-to-end time rather than added to it.

Three workloads are measured:

1. **Sparse:** one leaf value changes; one leaf callback and the aggregate rerun.
2. **Dense:** all leaf values change; every leaf callback and the aggregate rerun.
3. **Evidence-only:** a leaf is readmitted with the same value. Provenance is
   refreshed while value-only consumers avoid callback execution.

The dense arm deliberately retains a case in which incremental machinery may
cost more than a rebuild. The source implementation still copies and hashes
complete snapshots; there is no claim that total update complexity is solely
proportional to the changed dependency cone. Journal disk operations are not
included in this in-memory comparison, and journal commits persist full snapshots.

Observed in the retained run (Python 3.12.16, seven samples per workload):

| Workload | Median incremental | Median cold | Cold / incremental | Leaf callbacks, incremental / cold |
|---|---:|---:|---:|---:|
| sparse | 3.298 ms | 51.762 ms | 15.70× | 1 / 96 |
| dense | 56.653 ms | 54.686 ms | 0.97× | 96 / 96 |
| evidence only | 2.856 ms | 62.903 ms | 22.02× | 0 / 96 |

Raw samples, initial-build costs, callback times, and source hashes: [examples-results.json](examples-results.json).

These observations establish actual skipped computation and measured behavior
for this declared synthetic workload. They establish no production speedup,
inference acceleration, superior model accuracy, or universal optimality claim.
The reusable capability is the common tracked computation protocol, with each
real adapter responsible for deterministic semantics, complete input capture,
and its own evidence about external systems.
