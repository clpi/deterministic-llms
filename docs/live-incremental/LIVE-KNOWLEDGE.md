# Live knowledge, temporal evidence and subscribed projections

[`live_knowledge.py`](../../harness/live_knowledge.py) turns the shared incremental
runtime into an admitted stream of source assertions and maintained epistemic
views. The application declares which sources a question uses and what those
sources' evidence means. Support, refutation, source completeness, clock time,
corrections and subscriber delivery all participate in the same versioned state.

The implementation owns no second database, inference cache or truth store.
Source facts, source cursors, query interpretations, subscriptions, deliveries
and consumer acknowledgements are ordinary `Runtime` facts. Queries and bundles
are ordinary `Definition` objects. The existing `Journal` atomically persists
the complete admitted batch and can replay it through the usual runtime path.

## What the query means

Each query selects an explicit source population and independent positive and
negative quorums. Multiple claims from the same source count once toward a given
quorum. A source can support and refute a proposition simultaneously; the engine
does not resolve that conflict by whichever message happened to arrive last.

| Positive quorum | Negative quorum | Reported epistemic state |
|---|---|---|
| Reached | Not reached | `true` |
| Not reached | Reached | `false` |
| Reached | Reached | `both` |
| Not reached | Not reached | `neither` |

These names describe the declared evidence interpretation. They are not an
assertion that an external proposition has become objectively true or false.
`neither` preserves missing or insufficient evidence; `both` preserves a
contradiction. The result separately reports how many selected sources support
and refute the proposition.

A proposition is any exact finite JSON value, not a fixed business vocabulary.
It can identify an artifact property, a permission, a sensor condition, a model
qualification, a workflow precondition or a structured relation. Payloads and
the complete active supporting/refuting claim records remain in the evidence
face of the result.

The query result has two faces:

```python
{
    "value": {
        "proposition": {"predicate": "qualified", "artifact": "build-7"},
        "truth": "both",
        "supporting_sources": 1,
        "refuting_sources": 1,
        "coverage": "incomplete",
        "absence": "refuted",
        "closed_world_refutation": False,
    },
    "evidence": {
        "interpretation": ...,
        "clock": ...,
        "support": [...],
        "refutation": [...],
        "sources": {...},
        "coverage": {...},
    },
}
```

Every active claim exposes its source, epoch, sequence, event ID, claim ID,
polarity, valid interval, payload and recorded admission coordinates. The
interpretation is an ordinary input. Raising a quorum or changing the selected
source population therefore repairs the query and its subscribers through the
same dependency graph as a changed assertion.

## Absence requires a scoped completeness premise

A missing claim never becomes a refutation merely because a scan returned no
rows. A `watermark` event attests that one source has supplied its current claim
state for **one exact proposition scope** through a specified valid time. A
query's coverage is complete only if every selected source has an attestation
from its current epoch covering the query's current clock.

The result distinguishes:

- `absence="unknown"`: no active claims were observed, and coverage is incomplete.
- `absence="established"`: no active claims were observed within the declared
  complete source population and proposition scope.
- `absence="refuted"`: at least one active supporting or refuting claim exists.

Even `absence="established"` leaves the default truth state `neither`. A caller
can explicitly configure `absence_as_negative=True`. That interpretation adds a
refutation when coverage is complete and **no selected source currently supports
the proposition**. The output labels that inference with
`closed_world_refutation=True`. It does not turn an incomplete source population
or a below-quorum positive claim into an absence proof.

Coverage is a supplied semantic premise. Contiguous sequence validation detects
a missing event in the declared stream, but cannot establish that an outside
provider reported everything it knew. Cryptographic identity, source reliability
and physical truth remain responsibilities of an authentic admission adapter.

## Source events and two temporal coordinates

Every event has this exact envelope:

```python
{
    "event_id": "source-event-17",
    "source": "tests",
    "epoch": "process-2",
    "seq": 17,
    "kind": "assert",  # also retract, watermark, restart
    "body": {...},
}
```

| Event | Transition and checks |
|---|---|
| `assert` | Creates or corrects a source-local claim. A correction names the exact current predecessor event. Its body includes proposition, polarity, payload and half-open validity interval. |
| `retract` | Withdraws an active source-local claim and names its current predecessor. The event history and withdrawal remain inspectable. |
| `watermark` | Supplies completeness for an exact proposition and integer valid-time bound. A bound cannot retreat while its prior attestation remains current. |
| `restart` | Closes the current source epoch and starts a fresh, never-before-used epoch at sequence zero. Old-epoch claims and coverage stop supporting queries. |

The next new event must have exactly the next sequence for the current source
epoch. Gaps and stale positions reject the **whole batch**. Identical admitted
source events are idempotent, including an old event retried after an epoch
restart. Reusing an event ID for different canonical bytes fails before it can
alter state. Epoch names cannot be reused, preventing a restart cycle from
making old evidence current again.

A rejected batch leaves the previous admitted cut unchanged, including its
previous coverage. Detecting a gap or disconnected transport is a separate
local observation. The connector can record it explicitly:

```python
live.invalidate_coverage("connection-lost-17", "tests",
                         "Missing source sequence 17")
```

This atomically withdraws every current-epoch coverage attestation for that
source and materializes the resulting subscribed views. It retains valid
supporting/refuting claims and does not advance the source's sequence. Its reason,
admission event and recorded coordinates are ordinary facts and appear under
`latest_coverage_invalidations` in query evidence. These records are an audit
of the latest invalidation, not a permanent availability veto. Fresh contiguous
source watermarks can re-establish each scope independently. A late duplicate
of an old watermark remains idempotent and cannot undo the withdrawal.

Validity uses `valid_from <= clock < valid_until`, with `None` for an unbounded
upper endpoint. The clock is a monotone, explicit nonnegative integer supplied
to `admit`; no callback reads wall time. The recorded coordinate is the batch,
admitted runtime revision and clock at which the observation arrived. These are
separate from the claim's valid interval.

A correction may become valid before the current clock. It supersedes the
named source-local claim and reopens coverage for both the old and new proposition
if it moves between scopes. A subsequent watermark must explicitly re-establish
completeness. The implementation evaluates current knowledge at the admitted
clock; it is not a general indexed historical bitemporal query database.

## Executable API

```python
import incremental_journal as J
import incremental_runtime as R
import live_knowledge as K

registry = K.install(R.Registry())
journal = J.Journal("context.sqlite", registry)
live = K.Knowledge.bootstrap(
    journal, "main", "genesis", {"tests": "run-1", "review": "run-1"})

proposition = {"predicate": "qualified", "artifact": "build-7"}
live.define_query("define-qualified", "qualified", proposition,
                  ["tests", "review"])
live.subscribe("subscribe-release", "release", ["qualified"], observe="evidence")

result = live.admit("observations-1", [
    K.assertion("test-result", "tests", "run-1", 1, "build-7", proposition,
                valid_from=0, valid_until=100, payload={"suite": "integration"}),
    K.assertion("review-result", "review", "run-1", 1, "build-7", proposition,
                polarity="refute", payload={"finding": "missing migration"}),
], clock=20)

head, receipt = live.current("release")
assert receipt.value["qualified"]["value"]["truth"] == "both"
assert receipt.snapshot_sha256 == head.state_id

deliveries = live.poll(after=0)
live.acknowledge("ack-ui", "ui", deliveries[-1]["sequence"])
assert live.poll(after=live.acknowledged("ui")) == []
live.audit_current("release")
```

Install the interpreters before constructing a runtime or journal because the
existing registry is pinned at construction. `bootstrap` can also accept
application facts and definitions outside its reserved namespace. Additional
sources use `declare_source`. Existing branches attach through
`Knowledge(journal, branch, namespace)`; existing `Journal.fork` creates isolated
counterfactual branches with the same ordinary source and delivery state.

`live.query_node(query_id)` and `live.bundle_node(subscription_id)` expose stable
computation IDs. A policy guard can read the query with an ordinary `Reader.get`
and require its chosen evidence contract, such as `truth == "true"`, fresh
coverage and an applicable source population. The knowledge engine does not
decide that every `true` result grants every action.

## Atomic delivery and a coherent current receipt

`subscribe` names knowledge queries and chooses `observe="value"` or
`observe="evidence"`. Initial subscription emits its initial view. Every
subsequent mutation through this admission API evaluates all active subscribed
projections and stores changed deliveries in the **same Journal commit** as the
source changes. A batch containing a supporting and a refuting claim emits the
combined `both` view; it does not expose a transient intermediate `true` view.

An equal-value correction can change source event IDs, provenance or coverage.
An evidence subscriber receives that change. A value subscriber receives it
only if the semantic value face changes. Unrelated proposition changes preserve
the query's evidence because query reads are indexed by proposition and selected
source; source sequencing bookkeeping is not itself a query dependency.

This semantic-support observer compares source event identity, validity inputs,
coverage, the selected source epochs, query interpretation and interpreter
operation/version. It does not equate those with every internal runtime
generation stamp. Reissuing an identical query interpretation, for example,
does not create a new semantic witness. Consumers requiring exact Runtime
evidence-generation changes can observe the current bundle receipt directly.

Each delivery contains the base event/state/revision, new source revision,
admitted source event IDs, branch, subscription, new values, semantic source
witnesses and their fingerprints. It intentionally does not embed its own future
snapshot hash: including a result inside the snapshot that the result hashes
would create a circular definition. The record's binding field names this
semantic-witness contract. `current(subscription)` evaluates one ordinary bundle
node and returns the genuine current-cut `Runtime` receipt with transitive
dependencies, final snapshot identity and all subscribed roots coherently bound.
That receipt may be passed to `Journal.publish` for the existing local
publication gate.

Polling uses a durable, monotonically increasing delivery sequence. Reading is
at least once: `poll` does not acknowledge implicitly. A caller chooses when its
consumer cursor advances with `acknowledge`; acknowledgements are ordinary
idempotent journaled inputs. This does not promise exactly-once handling by an
external consumer. Delivery history is retained after unsubscribe, and restart
can read the same records without recovering process-local memory.

Batch idempotency compares the exact original request before recomputing source
state or checking whether the branch later advanced. The result of an exact
retry is the original historical admission result, and the current branch does
not rewind. Compare-and-swap at `Journal.commit` prevents concurrent admissions
from both succeeding from the same source cut. A failed query, invalid event or
conflicting predecessor leaves sources and deliveries uncommitted together.

The event-complete delivery guarantee applies to writes through this API.
Arbitrary calls to `Journal.commit` can bypass source protocol and delivery
materialization; such callers must use the appropriate admission adapter or a
separate current-state watcher. Knowledge subscriptions are restricted to the
pure query interpreter above, which cannot depend on its own delivery metadata.
This restriction is what makes atomic source-plus-delivery materialization
well-defined without a feedback loop.

## Operational cost and validation

The runtime tracks dynamic query reads, membership and supporting evidence.
Journal snapshots and this layer's staging/export operations still copy finite
state. Deliveries retain complete witnesses, so long streams grow storage;
compaction and retention are separate operations requiring their own historical
replay contract. No source-throughput, O(affected-cone) total-update, or distributed
stream-completeness claim is made here. Warm computation reuse is supplied by
the shared runtime; restart reconstructs trusted computations cold.

The test suite checks the four evidence states, selected-source quorums,
completeness, explicit closed-world interpretation, validity boundaries, late
corrections, claim moves, sequence gaps, explicit local coverage invalidation,
scope-by-scope reattestation, epoch ABA, duplicate requests, strict
JSON, atomic multi-query subscriptions, value-versus-evidence notifications,
forks, restart, consumer cursors, cold replay and concurrent CAS admission. A
separate direct history interpreter checks generated histories against the
epistemic result and cold bundle receipts. That oracle does not call the query
evaluator or its source/index helpers.

```sh
python harness/test_live_knowledge.py -v
```
