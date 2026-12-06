# Incremental journal storage and isolated delivery reads

The existing Journal now stores canonical checkpoints and changed-key state
deltas under the same semantic snapshot identities. It also maintains indexed
publication routing. Runtime, Knowledge, Planner, Watcher and Actuator APIs share
the same journal; this change introduces no second history or state authority.

## Contract and API

```python
journal = Journal(path, registry, cache_limit=16, checkpoint_interval=32)
report = journal.storage_stats()
audit = journal.audit_storage()
```

`checkpoint_interval` is a positive integer. The default stores at most 31 delta
records between checkpoints. An interval of 1 stores every state as a full
checkpoint and provides the comparison baseline. A delta is chosen only when its
canonical bytes are smaller than the full state. Reopening with a different
interval affects subsequent admissions; existing records remain immutable.

All existing public methods and Head fields keep their meanings. In particular,
`Head.state_id` remains SHA256 of the complete canonical Runtime snapshot,
including scope, revision, inputs, definitions, generation stamps and tombstones.
Two different storage encodings of the same semantic state have the same ID.
Receipts, retries, compare-and-swap, replay and branch scope use that identity.

Legacy full-snapshot state rows and legacy event records remain readable.
An old implementation that only understands full state bodies cannot read new
delta bodies; backward compatibility here means reading and extending existing
databases with the upgraded implementation, not a downgrade guarantee.

## State encoding

The `states` table retains its `(state_id, body)` schema. A body is either the
ordinary canonical Runtime snapshot or an exact `prlm.incremental-state-delta.v1`
record containing:

- The parent semantic state ID and stored delta depth.
- Update or fork kind, resulting scope, and resulting revision.
- Fact and definition sets/removals.
- New generation stamps for every changed fact/definition identity, including
  removal tombstones.

Changes are at Runtime fact/definition boundaries. Updating one field inside a
large fact still stores that fact's complete new value. Domain adapters should
choose their semantic input granularity accordingly.

An update delta must preserve scope and increment revision exactly once. A fork
delta preserves revision and changes only scope. Exact schemas, registered
definitions, labels, stamps, sorted distinct removals, and disjoint sets/removals
are checked. Applying a delta cannot remove an absent key or overlap input and
computation identities. A fact can become a computation, or vice versa, through
the corresponding coordinated removals and insertions; both generation histories
remain present.

On reconstruction, the implementation checks the complete resulting snapshot hash
after every delta. Missing bases, lineage cycles, incorrect depths, malformed
patches and changed checkpoints are errors. Event replay independently executes
the admitted requests through Runtime validation and compares every resulting
state with its stored commitment.

The event request still records the exact operation for idempotency and replay.
Its storage and the state delta overlap intentionally: request semantics and
resulting state are separately checkable artifacts. Genesis continues to include
a complete input snapshot in its event.

## Admission and failure atomicity

Fresh base-table creation and publication routing migration share one explicit
write transaction. The constructor executes each DDL statement individually;
SQLite's script interface would first commit the surrounding transaction. A
failure injected after routing migration now leaves no base tables, and a normal
retry can initialize and audit the Journal. Existing-database migration retains
its original rollback protection.

SQLite transactions atomically insert the state encoding, append the event and
advance the branch head. A stale expected head fails before admission. A storage
failure after state insertion rolls back the state, event and head together.
Competing Journal instances starting from the same head admit at most one next
event. Exact retries return the original historical Head without rewriting the
current branch or introducing another state row.

The encoding does not persist or trust Python computation caches. A reopened
process restores ordinary input/definition state and evaluates demanded
computations under the pinned registry.

## Verified warm reconstruction

Reconstructing and rehashing every full intermediate state on every warm read
introduced a measurable CPU regression. The implementation therefore has a
bounded storage cache, in addition to its existing evaluator cache.

A storage cache entry contains validated canonical semantic bytes and fingerprints
of **every** physical checkpoint/delta record that established them. On each new
transaction, reuse first rereads and checks all those ancestry records. This
includes the exact parent/depth envelope and patch bytes. A changed or missing
base is rejected even if the requested derived value is warm.

After successful validation, the same transaction can reuse its checked bytes
under SQLite's consistent snapshot. New transactions always recheck storage.
`cache_limit` bounds the process runtime cache, storage cache, and transaction
memoization separately. These caches are replaceable accelerators; eviction or
restart changes reconstruction work without changing semantics.

The same cache optimization applies to the full-checkpoint baseline. This avoids
attributing a general restoration optimization exclusively to delta storage.
Canonical snapshot construction, Runtime copying, input validation and full
snapshot hashing still occur. No end-to-end O(changes) bound is claimed.

## Indexed publications

Publication envelopes remain immutable semantic records. The publication table
now adds transaction-maintained `branch` and `node_id` routing columns, with
indexes for branch/cursor and branch/node queries. SQLite's row ID remains the
global operational delivery cursor; existing delivery sequence values survive
migration.

Opening a legacy database verifies each legacy publication before backfilling
its routes. The schema change, backfill and index creation run in one transaction;
invalid legacy content causes migration to roll back.

`publications(branch, after=..., limit=...)` reads only its selected branch and
page. `latest_publication(branch, node_id)` selects the newest matching row.
Every returned envelope is checked for canonical bytes, outer integrity,
exact Receipt/Dependency structure and agreement with its routing metadata.
Historical receipt decoding by itself does not establish evaluator truth or
currentness; publication admission and full audit make their stronger checks.

Corrupt content in an unrelated branch no longer blocks healthy indexed reads.
If routing metadata itself is maliciously or accidentally changed, it can hide a
row from its proper branch until a full audit. Reads that encounter the mismatched
row reject it. Transactional routing and explicit audit are the stated contract;
public integrity hashes do not authenticate a database writer, protect against
whole-database rollback, or prevent denial of service by a writer with database
access.

## Full audit and statistics

`audit_storage()` performs an explicit whole-journal verification:

1. Reconstruct every state and check its semantic commitment.
2. Validate every event and reject missing or cyclic lineage.
3. Execute each event request from its recorded parent state and compare the
   resulting commitment.
4. Validate all branch-head references.
5. Validate every publication and route, then cold-evaluate its historical node
   at the referenced state and compare the complete receipt.

The result reports verified counts. It assumes the registered evaluators obey
their existing pure, versioned contract. This audit can be expensive and is
deliberately separate from branch-local polling.

`storage_stats()` reports state/event/publication counts and UTF-8 body bytes,
checkpoint/delta counts, maximum delta depth, SQLite logical page bytes and the
database file size. Statistics are observations of storage layout, not an audit
or a count of physical bytes written by the filesystem.

## Validation and measurements

The new storage tests cover independently maintained histories in full and delta
formats, exact receipt and state-ID agreement, role changes, equal-value evidence
renewal, tombstones, fork replay, checkpoint limits, legacy migration, storage
failure rollback, concurrent admission, malformed deltas, missing/corrupt bases,
warm-cache corruption, indexed page isolation, altered routing, and a structurally
self-consistent forged receipt that fails historical reexecution.

Run:

```sh
python harness/test_journal_storage.py -v
python harness/test_incremental_journal.py -v
python harness/test_reactive_watch.py -v
python harness/journal_storage_benchmark.py --output docs/live-incremental/journal-storage-results.json
```

[The final benchmark receipt](journal-storage-results.json) compares identical
32-update sparse histories at 1,000 and 10,000 input keys. Each storage mode runs
in a fresh subprocess. It records every state ID, the final receipt, logical and
physical storage, commit latency, cold restoration, replay and worker peak RSS.
Final facts are compared with an independent direct dictionary, and complete
state IDs/receipts are compared across modes. The final update at step 32 creates
a checkpoint, so the reported terminal cold restore measures checkpoint recovery;
the commit sequence exercises every intervening delta depth.

[The earlier measurement](journal-storage-before-cache-results.json) records the
same experiment before verified warm reconstruction, including its original
source fingerprints and the exact earlier Journal implementation. It exposed the actual CPU regression that motivated the
cache change. These are source-pinned single-machine measurements, not a
statistical performance guarantee. The benchmark includes full validation,
copying, hashing, SQLite transactions and fsync in commit latency.

The final recorded run, with the same verified-cache implementation in both modes:

| Input keys | State body bytes: full → delta | Database bytes: full → delta | 32 commits, seconds: full → delta |
| --- | ---: | ---: | ---: |
| 1,000 | 5,741,242 → 361,983 | 6,049,792 → 606,208 | 2.715 → 1.928 |
| 10,000 | 58,310,770 → 3,548,046 | 60,223,488 → 5,390,336 | 26.689 → 20.298 |

At 10,000 keys this is 16.4 times fewer state-body bytes and 23.9% lower measured
commit time for this run. Terminal cold restoration took 0.577 seconds full and
0.571 seconds delta; replay took 19.945 and 13.327 seconds respectively. Peak worker
RSS, including replay, was 245,444 and 240,400 KiB. The receipt retains the exact
values and every semantic equality check. Single-run timing differences and
recovery-phase differences should be evaluated under a deployment's own workload.

An [earlier verified-cache run](https://github.com/clpi/deterministic-llms/blob/95f3522a2ffcf284b7fd2769c9fef3e29e9ce201/docs/live-incremental/journal-storage-results.json)
before the constructor's transaction correction recorded 30.739 → 25.582 seconds
for the same commits, and 0.672 → 0.800 seconds for terminal cold restoration.
The physical body/database sizes were identical. The final-source rerun updates
the implementation fingerprint; its faster timings do not establish a benefit
caused by the constructor change or a reliable cold-recovery speedup.

## Remaining structural work

Delta persistence removes repeated durable full-state bodies. Runtime snapshots
and generation stamps still depend on the existing complete-state canonical
representation. Further work includes persistent maps, fact-level immutable
blobs, incremental snapshot commitments, indexed dynamic membership and bounded
history compaction with replay anchors and tombstone retention. Those changes
must preserve the observer and identity contract or introduce an explicitly
versioned replacement with an equivalence argument.
