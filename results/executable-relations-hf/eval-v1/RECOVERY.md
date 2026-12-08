# Recovery contract after the interrupted held-out run

The frozen historical launcher emits parts before the snapshot index. If
its deadline interrupts this ordering, observed part envelopes cannot establish
which original files they belonged to. Its final receipt is retained separately;
there is no complete held-out result.

The new launcher preserves existing exact INDEX.json assembly and adds
RECOVERY.json catalogs, emitted before bulk parts. Each catalog commits the
producer, contract, attempt, phase, sequence, whether the snapshot is terminal,
and original file path, byte count, SHA-256 and ordered part identities.
Catalog batches are bounded by the existing artifact encoder. A too-large
single-file catalog is explicitly skipped, rather than falsely advertised as
recoverable; full index assembly is still available for it. Catalogs do not
claim checkpoint or scientific completion. A single catalog of at most 16
transport lines does not take an additional bulk pacing slot; larger split
catalogs are paced.

Parts remain content-addressed and can be reused only within an exact
source/contract/attempt/phase scope. Recovery prioritizes caller-declared
evidence paths, then smaller files, to preserve useful evidence before bulk
payloads under a deadline. The relational adapter prioritizes RUN, SUMMARY,
records and inference receipts. Recovery does not supply missing bytes,
selectively promote favorable cells, or mix snapshot catalogs.

```sh
python harness/hf_idol_run.py ingest FRAMES SAVED_LOG_1 SAVED_LOG_2
python harness/hf_idol_run.py recover FRAMES RECOVERED \
  --catalog EXACT_RECOVERY_ARTIFACT_ID --file experiment/records.jsonl
```

The selected files must match the catalog exactly, with missing or tampered
parts refusing the requested recovery atomically. This command never returns
scope_complete=true, including when the catalog represents a terminal snapshot.
The ordinary assemble command still requires a qualifying index and every part;
scientific replay remains independently required. This is a recovery mechanism,
not a replacement for durable storage, a continuously collecting reader, or a
completed benchmark. In particular the old job has no such early catalog.

Adversarial controls exercise deadline interruption before INDEX.json,
successful priority-file recovery, missing files/parts, cross-attempt donors,
catalog tampering, and preservation of the complete-index gate. Existing
full-snapshot and pacing/headroom controls remain applicable.

No new model inference is used in these tests.
