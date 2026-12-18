# Exact Journal payload storage: offline DEV3 spike

The finalized copied-journal experiment reduces the six DEV3 Journals from **39,796,736 bytes to 3,239,936 bytes**: **12.2832× smaller than the original/dense legacy layout**, and **3.19469× smaller than independent per-body zlib compression**. Every decoded original body, state ID, event/publication SHA, non-body column, explicit SQLite rowid, and original schema/index definition matches. All six materialized legacy copies passed the unchanged Journal's integrity audit, branch replay, and current-answer evaluation. [R]

**Encoding and reading became slower in this measurement. This is a storage result, not an execution-latency improvement.** The current runtime still clones, canonicalizes, and hashes complete snapshots. This offline codec neither removes that O(state-size) CPU path nor supplies live Journal storage integration. It operates after the original bodies already exist. [R; C]

## Physical sizes

| Journal | Original / fresh legacy bytes | Per-body zlib bytes | CAS bytes | Original / CAS |
|---|---:|---:|---:|---:|
| access | 9,834,496 | 2,531,328 | 602,112 | 16.33× |
| eligibility | 6,230,016 | 1,626,112 | 442,368 | 14.08× |
| events | 6,504,448 | 1,691,648 | 540,672 | 12.03× |
| orders | 9,297,920 | 2,404,352 | 659,456 | 14.10× |
| ranking | 3,063,808 | 831,488 | 471,040 | 6.50× |
| reconciliation | 4,866,048 | 1,265,664 | 524,288 | 9.28× |
| **Total** | **39,796,736** | **10,350,592** | **3,239,936** | **12.2832×** |

The CAS result includes recipes and its shared SQLite fragment table, indexes, and page overhead. Each Journal has its own fragment store; there is no cross-Journal deduplication. Both zlib modes use level 6. The conventional baseline compresses each entire body independently; the candidate compresses each unique content-defined byte fragment only when that fragment becomes smaller. Original and freshly rebuilt legacy totals are identical, so page-layout cleanup alone did not produce the reported gain. [R]

## Recorded encoding and read costs

Times below are seconds, summed over six files in one local experiment. Two readbacks occurred sequentially after construction. These are warm/fixture scans, not uncached-storage benchmarks or production latency distributions. Environment: CPython 3.12.16, SQLite 3.53.1, zlib 1.3.2, x86_64 Linux; this is not the L40S worker environment. [R; E]

| Measurement | Fresh legacy | Per-body zlib | CAS |
|---|---:|---:|---:|
| Complete copy construction | 0.374790 | 0.980024 | 6.543366 |
| Body encoding inside construction | 0.000032 | 0.741428 | 6.340450 |
| First full scan/decode/identity | 0.183678 | 0.285572 | 0.371438 |
| Second full scan/decode/identity | 0.148099 | 0.261209 | 0.384687 |
| Decode functions inside second scan | 0.001445 | 0.125396 | 0.235437 |

CAS construction took **6.68×** the per-body-zlib construction time and **17.46×** the legacy copy time. Its second complete scan took **1.47×** the zlib pass and **2.60×** the legacy pass. Python byte chunking, fragment lookups, decompression, and identity checks have real costs. The storage claim includes those measured slowdowns. [R]

Complete construction includes source-file hashing, SQLite schema/row creation, body processing, transaction completion, integrity checking, and output hashing. The nested encoding timer measures codec calls and fragment-store operations. Complete read scans include SQL reads, exact decoding, and a canonical typed record/schema/rowid identity hash; the decode-only figure is nested within that scan. None measures the original answer or commit hot path. [M: `materialize`, `semantic_identity`]

## Mechanism and integrity boundary

The codec provides one general byte-level mechanism. It does not parse, rewrite, or normalize original JSON. Literal SQLite TEXT remains literal, including ref-shaped text and noncanonical whitespace/escapes. Encoded SQLite BLOB bodies use a versioned binary header containing original byte length and SHA-256. They contain either an inline zlib stream or a flat list of byte-fragment identities and lengths. Fragments hold bytes directly or one bounded zlib stream. Fragment bytes are never interpreted as further references, so recursive decoding and reference cycles are absent by construction. [C]

Every decoded body checks fragment lengths/digests and its complete original body digest. Every store read, including repeated reads, checks content again. The default bounds are 64 MiB per body, 32 KiB per chunk, 4 MiB per recipe, and 32,768 parts. Oversized SQLite fragment BLOBs are refused before transfer to Python. Decompression rejects oversized output, truncation, trailing data, and concatenated streams. These hashes verify content; they do not authenticate a writer. Legacy TEXT is also subject to the body bound, so this is not an unbounded historical-data compatibility claim. [C; T]

The helper recreates original tables/indexes and inserts explicit rowids and all non-body columns. A regression uses a real Journal with publication rowids 3 and 11 and checks pagination, latest-publication identity, and unchanged replay after materialization. Actual DEV3 Journals have zero publication rows: receipt/cursor coverage comes from that functional fixture, not fabricated DEV observations. [R; T]

Independent review found that a read-only connection could copy old events with new heads after a concurrent WAL commit. The finalized helper holds one explicit read transaction across the entire copy/scan. Two deterministic concurrent-WAL controls now verify one consistent snapshot. File hashes cover SQLite main files, not WAL sidecars. [M; T]

The measurement report's `materialization.copy` hashes were captured **at copy completion, before Journal initialization/audit**. Initialization can change SQLite header/journal-mode state without changing decoded records. [CONTEXT.json](CONTEXT.json) records final post-audit materialized-file hashes separately. Both phases retain the same independently compared decoded schema/record/rowid identities. [R; E]

## What remains unchanged

This candidate is **offline-only**. Existing Journal readers and the independent evidence verifier expect ordinary textual bodies. Encoded copies must first be materialized into legacy copies, where unchanged Journal checks run. Live adoption requires separate review of every body reader, publication retry comparisons, cache-ancestry checks, transaction/rollback behavior, blob reachability and retention, and existing-evidence compatibility. No original Journal, producer, benchmark, or active EVAL source was changed. [M; T]

The runtime still clones full facts in `Runtime.export`, restores them on `fork`, canonicalizes full snapshots, and hashes them before the Journal chooses a smaller durable delta. An offline byte codec cannot remove that work. It may reduce storage/transport requirements, but putting it beneath the current runtime would add encoding/decoding work unless a separately measured integration changes the larger cost structure. [C; M; D]

## Can existing diagnostics identify the dominant non-provider cost?

**Not precisely.** The [DEV3 cost diagnosis](../COST_DIAGNOSIS.md) found 75.273 seconds inside state timers but outside provider calls, plus 46.744 benchmark seconds outside state timers. Existing records contain no per-commit, serialization, fork, SQLite, checker, or lifecycle timing spans. The 180 observation copies and repeated whole-state operations identify concrete candidates, not causal timing percentages. [D]

This local experiment supplies a narrower observation: a complete CAS scan/decode/identity pass over the original bodies takes **0.384687 seconds**, whereas the unchanged Journal audit/replay/current-answer procedures after legacy materialization total **37.109996 seconds**. Those procedures also reconstruct, validate, copy, and evaluate states repeatedly. One-pass byte access is much smaller than that complete local verification workload. The operations and hardware differ from original worker execution, so the difference cannot be attributed back to its 75.273-second or 46.744-second remainders. [R]

No new inference or speculative profiling was used. A future performance intervention needs named timing spans or a bounded profile on copied data, followed by a fresh matched comparison including complete costs. Compression alone does not solve the full-snapshot CPU path.

## Reproduce from the published immutable evidence

From the repository root, choose fresh temporary/output directories. This restores the published DEV3 archive and runs the CPU-only experiment with no model calls:

```bash
python - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, 'harness')
from verify_executable_relations_publication import unpack
unpack(
    Path('results/executable-relations-hf/dev-v3/evidence'),
    Path('/tmp/prlm-dev3-payload-source'),
    '7ee46ae64ce517f267ba1aeddaf967b96aa24411c75d2be79da8f15f6b98d04f',
)
PY
python harness/measure_journal_payloads.py \
  --journals /tmp/prlm-dev3-payload-source/experiment/journals \
  --output /tmp/prlm-dev3-payload-measurement
python harness/verify_journal_payloads.py --experiment /tmp/prlm-dev3-payload-measurement --source /tmp/prlm-dev3-payload-source/experiment/journals --report /tmp/prlm-dev3-payload-review.json
python harness/test_journal_payloads.py -v
python harness/test_journal_payloads_adversarial.py -v
```

[RESULTS.json](RESULTS.json) records v2, SHA-256 `29a8a3cccabb56fe47c1066b4678f2cddf5b115b4c31a5b81c9796a4b5a1386c`. It binds original/copy identities, timings, and Journal check results. [CONTEXT.json](CONTEXT.json) records environment, all four new source hashes, test provenance, and final materialized-file hashes. Controls passed **24/24**: ten functional/materialization and fourteen independently authored adversarial tests. A separate decoder independently compared **696 rows** across the four copy modes. Actual answer readiness remains **one of six**. [R; E; T; I]

The codec source SHA-256 is `c3cce8dd3103af67b5d547ed6a76847283862f067ee49560290bcc01322c3160`; measurement-helper SHA-256 is `11bd65b68ebfe3629702c80168dde1504b1a6b961fd0d0c63a4f817a29628925`. Original DEV3 contract remains `daac459acb3b68063fcac8b70abad0c975fa24649ef66d9acea44edca29ef646`, produced at commit `97cbc219c347a1391e72ef439aaef3a9ef7b9e7d`. [R; E]

References: [R] [measurements](RESULTS.json); [E] [context](CONTEXT.json); [D] [prior diagnosis](../COST_DIAGNOSIS.json); [C] [codec](../../../../harness/journal_payloads.py); [M] [measurement helper](../../../../harness/measure_journal_payloads.py); [T] [functional controls](../../../../harness/test_journal_payloads.py) and [independent controls](../../../../harness/test_journal_payloads_adversarial.py); [I] [independent row comparison](INDEPENDENT_REVIEW.json).
