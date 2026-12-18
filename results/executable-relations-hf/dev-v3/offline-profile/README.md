# Local profile of unchanged Journal verification

The bounded profile points to **repeated JSON validation, encoding, and cloning** as the dominant named CPU paths in this local audit/replay workload. It does **not** allocate the original HF worker's unmeasured time or establish answer-service latency. No model calls or producer edits were made; the commands operated on temporary copies of the original orders and ranking Journals. Both copies passed unchanged storage audit, branch replay, and current-answer evaluation. [S]

## Recorded workload

| Measurement | Orders | Ranking |
|---|---:|---:|
| Profiled process CPU seconds | 18.444327 | 2.900856 |
| Profiled wall seconds | 18.515055 | 2.942259 |
| cProfile summed self seconds | 18.511295 | 2.940694 |
| Function calls | 48,013,102 | 7,526,758 |
| Journal states / events | 15 / 15 | 9 / 9 |
| Original main-file bytes | 9,297,920 | 3,063,808 |
| Result status | needs model | ready |

The process had a 240-second CPU soft limit; the two measured workloads used about **21.35 process-CPU seconds** combined. Imports were completed before profiling, and every loaded original producer module was compared with the frozen source manifest before execution. Inputs were checked against the published DEV3 archive. Original main-file hashes remained unchanged. [S; P]

## Named CPU paths

The following are **cumulative** times. They overlap: `clone` calls `canonical`, and `canonical` calls `_json_value`. Do not add these rows.

| Function | Orders seconds | Ranking seconds | Meaning |
|---|---:|---:|---|
| `incremental_runtime.canonical` | 15.050067 | 2.395585 | Full JSON validation followed by canonical encoding |
| `incremental_runtime._json_value` | 11.401948 | 1.809208 | Recursive admissible-JSON/type validation |
| `incremental_runtime.clone` | 9.557956 | 1.436962 | Canonical encode followed by JSON decode |
| `Journal.audit_storage` | 8.558701 | 1.102501 | Whole-store integrity and semantic event audit |
| `Journal.replay` | 7.459202 | 1.040593 | Rebuild and compare the branch's complete history |

`canonical` accounts for approximately **81% of the instrumented total** in each case. `_json_value` was called **24,438,246 times** for orders and **3,988,926 times** for ranking, including recursive calls. These counts show how a small number of Journal states can induce many repeated traversals of nested retained evidence. [O; R]

These **self times** exclude callees and expose separate observed work:

| Function | Orders self seconds | Ranking self seconds |
|---|---:|---:|
| `_json_value` | 7.640132 | 1.242536 |
| Its dictionary-key validation generator | 2.033025 | 0.306118 |
| JSON encoder `iterencode` | 3.622323 | 0.577051 |
| JSON decoder `raw_decode` | 2.679791 | 0.409027 |
| SHA-256 constructor | 0.182816 | 0.028654 |
| SQLite connection `execute` | 0.020850 | 0.006653 |

JSON decoding contributes approximately 14% of the instrumented total; direct SHA-256 constructor time is approximately 1%. Recorded `execute` self time is small. The latter is not a complete database/I/O measurement: cursor iteration, connection work, operating-system caching, and higher-level restoration have other scopes. It nonetheless does not support attributing this observed local CPU bottleneck simply to SQLite write latency. [O; R]

## Interpretation and next architectural target

The current representation repeatedly validates and copies entire JSON-valued worlds and then reconstructs canonical bytes. `Runtime.export`, `fork`, restore, snapshot hashing, and Journal audits run through these paths. A next bounded experiment should test immutable, already-validated values with safe sharing and reuse of canonical bytes or content identities, preserving exact snapshot semantics and source obligations. Boundary validation must remain; removing necessary checks is not the proposed optimization. [P; O; R]

The [offline storage codec](../payload-spike/README.md) reduces durable bytes but decodes the same full bodies for existing readers and leaves this CPU path intact. Its measured encoding/read slowdowns remain in that report. A smaller database is therefore useful storage evidence, not proof of faster answer execution. [C]

cProfile adds overhead and can disproportionately affect heavily recursive Python code. These profiles describe two local, instrumented **audit/replay/current-answer procedures**, not model inference, normal incremental update latency, or the original L40S environment. The [DEV3 worker's 75.273-second state-minus-provider and 46.744-second outside-state remainders](../COST_DIAGNOSIS.md) remain unallocated. The profile identifies named local candidates for a future controlled optimization; it does not retroactively assign percentages to those worker timers. [S; D]

## Reproduction and source identity

After reconstructing original DEV3 evidence with the [published archive instructions](../payload-spike/README.md), use a fresh output directory:

```bash
python harness/profile_journal_checks.py \
  --root /tmp/prlm-dev3-payload-source \
  --output /tmp/prlm-dev3-journal-profile
```

The [profile command](../../../../harness/profile_journal_checks.py) has SHA-256 `1ff3d882be6bb66c01a44405018206c80f4d6ca8fc1a427b4639593e94c19240`. [SUMMARY.json](SUMMARY.json) binds the original Journal hashes, producer commit `97cbc219c347a1391e72ef439aaef3a9ef7b9e7d`, all executed source hashes, limits, environment, and outcomes. The per-Journal JSON files retain every recorded function, primitive/recursive call count, self/cumulative time, and caller relation. No new empirical correctness or generalization claim is made. [S]

References: [S] [summary](SUMMARY.json); [O] [orders profile](orders-0-retained_repair.sqlite.json); [R] [ranking profile](ranking-0-retained_repair.sqlite.json); [P] [profile source](../../../../harness/profile_journal_checks.py); [C] [storage experiment](../payload-spike/README.md); [D] [worker cost diagnosis](../COST_DIAGNOSIS.json).
