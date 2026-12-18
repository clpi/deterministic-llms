# Local execution, resources and general subscriptions

The implementation is in [reactive_execution.py](../../harness/reactive_execution.py),
[reactive_watch.py](../../harness/reactive_watch.py), and the existing
[incremental_journal.py](../../harness/incremental_journal.py).

## Local execution API

`Actuator(journal, branch, namespace="execution")` uses ordinary Runtime facts
in that journal. It exposes:

| Method | Contract |
| --- | --- |
| `configure(event_id, capacities, clock_key=None)` | Establish named nonnegative integer capacities and an optional recorded clock. |
| `prepare(event_id, intent_id, action, decision_id, reservation, expires_at=None)` | Check the current exact action decision and atomically hold every requested resource. |
| `claim(event_id, intent_id, worker)` | Recheck the decision and expiry; persist one worker/fence claim with stable dispatch ID. |
| `cancel(event_id, intent_id, reason)` | Release an undispatched preparation. |
| `settle(event_id, intent_id, worker, fence, status, observation, actual=None)` | Record completed/failed/uncertain outcome and cost under the original claim. |
| `status()` | Inspect current intents, spent/held/available quantities and capacity breaches. |

Keyword-only parameters appear without `*` in this table for readability; the
source signatures are authoritative. Mutation methods accept an optional
`expected_head` precondition for a first attempt. Exact business retries return
their historical outcome even if a different current-head precondition is
supplied; the retry performs no execution or new admission. A racing first
attempt causes `Conflict`; callers reevaluate at a new cut. Mutations use the
Journal's existing compare-and-swap commit, so the checks' captured state cannot
change unnoticed before commit.

A decision is an ordinary derived value containing `status` equal to `allow`,
`deny` or `unknown`, and an `action` payload. Only `allow` for the exact canonical
requested action can prepare/claim. Any details such as source authority,
contradictions, model identity, obligations and required evidence belong in the
tracked decision callback. A bool, truthy value, or approximate action match is
insufficient.

Preparation requires a registered derived decision, and claim pins its root
Definition and generation to those recorded at preparation. Replacing that root
with a different implementation or a fact requires a new intent. This is a root
interpretation pin; current transitive dependencies are reevaluated, and their
implementations are not collectively frozen by this API. Their allowed evolution
belongs to the trusted governance and namespace-ownership contract.

### State and accounting

```mermaid
stateDiagram-v2
    [*] --> Prepared: current guard and joint reservation
    Prepared --> Canceled: cancel before dispatch
    Prepared --> Claimed: current guard and fence
    Claimed --> Completed: observed success and cost
    Claimed --> Failed: observed failure and cost
    Claimed --> Uncertain: completion unknown
    Uncertain --> Completed: reconcile
    Uncertain --> Failed: reconcile
```

Prepared, claimed and uncertain intents hold their ceilings. Completed/failed
intents consume their actual recorded charge. Canceled preparations consume no
charge. An expired preparation continues holding capacity until its cancellation
is committed. Every terminal charge must name exactly the reserved dimensions.

A charge beyond the reservation is retained and reported as an overrun. A
capacity breach blocks new preparation and dispatch; canceling other prepared
work may restore available capacity. This is an honest observation of a broken
ceiling premise, rather than an unearned proof that outside costs cannot exceed
the declaration.

Forked histories retain evidence for simulation but cannot use the originating
branch's resource configuration for dispatch. Configuration binds branch and
scope. Worker IDs and fences bind settlements; another worker cannot silently
claim or settle the same intent through this protocol.

Idempotency binds validated canonical request bytes. Retrying after later state
changes returns the original historical outcome, without changing the current
head or charging twice. A historical `claimed` return is not new authority to
repeat an external action. The driver must use its stable dispatch ID.

### Trust and effect boundary

This is a local protocol for trusted writers. Direct writes into reserved
namespaces, mutable hidden callback state and forged provider observations are
outside it. A service should enforce namespace ownership and authenticate its
adapters before exposing any mutation surface.

There are no external calls in this module. Local atomicity does not create
remote exactly-once effects. After a successful local claim, preventing a remote
action that was subsequently revoked requires a target-supported fence,
cancellation or equivalent protocol. Ambiguous completion stays uncertain and
holds the reservation until an admitted reconciliation observation resolves it.

The existing HF BudgetLedger remains the source of provider monetary accounting
for its jobs. A provider adapter should expose or reconcile those reservations,
rather than independently charging a second pool for the same cost.

## General graph subscriptions

Call `reactive_watch.install(registry)` before constructing a Runtime or Journal.
`Watcher(journal, branch, namespace="watch")` provides:

```python
watcher.subscribe("subscribe-event", "dashboard", ["policy/root", "context/view"],
                  observe="evidence")
deliveries = watcher.refresh()
next_page = watcher.poll("dashboard", after=consumer_cursor, limit=100)
```

The subscription is an ordinary fact and a bundle Definition. Every root is
read at one Runtime cut, including explicit presence so missing differs from
present-null. `Journal.publish` validates the complete current receipt inside
its write transaction. Publication records live in the existing publication
table, so publication itself does not dirty the context graph.

`refresh` is level-triggered reconciliation. A source commit can be durable
before its generic delivery exists; replaying `refresh` after restart publishes
the current projection. Concurrent updates can coalesce intermediate cuts.
For admission-complete knowledge-query histories, use Knowledge subscriptions,
whose delivery facts commit with the source batch.

`value` subscriptions emit changed bundled values. `evidence` additionally emits
changed support. Unrelated source changes need not emit either. Delivery IDs
bind branch, subscription and cut. Polling is replayable, with operational
insertion-order cursors. Consumers acknowledge/idempotently apply their own
delivery; a poll does not promise a remote consumer processed it exactly once.

The Journal now exposes validated historical `publication`, `publications`,
and `latest_publication` reads. Shared Receipt/Dependency decoders check exact
schemas, embedded canonical observations and evidence-hash consistency. This
does not authenticate sources or prove execution; current Runtime validation
and cold reevaluation establish different properties. Historical receipts
remain historical after a new source event. The current Journal uses
transaction-maintained branch/node routing indexes and cross-checks selected
envelopes against their routes. Corrupt payloads in an unrelated branch no longer
block a healthy branch's indexed read. A full `audit_storage()` validates every
route, state, event and historical derived receipt. Altered routing that hides a
record requires this full audit to detect; indexes do not authenticate storage.
See [JOURNAL-STORAGE.md](JOURNAL-STORAGE.md) for migration and integrity scope.

The [generation binding](GENERATION-BINDING.md) supplies a derived guard for a
current exact context/policy request and a preparation helper that reserves its
output-token ceiling. It retains this document's local-versus-provider boundary.
