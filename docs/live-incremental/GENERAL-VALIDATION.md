# General incremental runtime: validation receipt

Local validation against baseline `15daea1fad687416ad9db96ad1fc5af155d2dc80`. All Python suites were rerun after review hardening, with stable source hashes; the unchanged Lean files retain their recorded successful cold gate. Repository-wide GitHub CI is a separate gate from this retained local receipt.

## Observed results

**98 new tests and 39 existing tests passed: 137 focused Python tests in total. The Lean cold build, warnings-as-errors gate, hygiene scans and theorem axiom checks passed.**

| Suite | Tests | Result |
|---|---:|---|
| `test_incremental_runtime.py` | 31 | PASS |
| `test_incremental_policy.py` | 22 | PASS |
| `test_incremental_journal.py` | 16 | PASS |
| `test_incremental_adapters.py` | 16 | PASS |
| `test_incremental_system.py` | 13 | PASS |
| `test_live_incremental.py` | 23 | PASS |
| `test_selective_policy.py` | 16 | PASS |

The new suites include 1,000 dynamic-program updates against an independent recursive oracle, 400 additional edits against a direct raw-input oracle, and 100 policy updates against independent brute-force frontier arithmetic. These are test samples, not an exhaustive proof for arbitrary program sizes. The original positive-rule suite also retains its 10,816 finite transition comparisons.

Additional controls exercise missing inputs, membership insertion and deletion, ABA provenance, implementation changes, evidence-only updates, caught failed reads, exact JSON types, stale and forged receipts, independent concurrent writers, mixed policy cuts, retry coercion, corrupted snapshots, delta replay disagreement, counterfactual isolation, and unchanged selective-prefix semantics.

## Formal gate

Command: `PATH=<Lean-4.19.0-bin>:$PATH bash lean/check.sh`. The gate cold-builds the complete declared package, treats warnings as errors, scans forbidden proof gaps/escapes/custom axioms, and prints theorem dependencies. The temporary axiom-check source now uses a unique file so concurrent checkouts cannot overwrite it.

```text
✔ [22/23] Built Main:c.o
✔ [23/23] Built prlm
Build completed successfully.
'Prlm.Incremental.run_trace_valid' depends on axioms: [propext, Quot.sound]
'Prlm.Incremental.trace_replay_exact' depends on axioms: [propext]
'Prlm.Incremental.result_reuse_exact' depends on axioms: [propext]
'Prlm.Incremental.checkTrace_sound' depends on axioms: [propext, Quot.sound]
'Prlm.Incremental.checkTrace_complete' depends on axioms: [propext, Quot.sound]
'Prlm.Incremental.repair_exact' depends on axioms: [propext, Quot.sound]
check: pass
```

The six new theorems establish operational trace validity, exact replay and result reuse under old-trace agreement, soundness/completeness of the trace checker, and exact checked-reuse/fallback. They do not establish Python refinement, callback purity, source truth, neural-state equivalence, or remote effect fencing.

## Cross-domain demonstrations and measurements

Three working scenarios cover retrieval/context assembly, artifact/release eligibility and coupled model/checker policy. Their assertions passed. The general runtime guide’s complete introductory Python example was executed verbatim and passed. All general-runtime contract implementation/test/proof paths exist.

| Workload | Incremental median | Cold median | Cold / incremental |
|---|---:|---:|---:|
| sparse | 3.298 ms | 51.762 ms | 15.70× |
| dense | 56.653 ms | 54.686 ms | 0.97× |
| evidence_only | 2.856 ms | 62.903 ms | 22.02× |

Measurement scope: 96 synthetic deterministic integer-work leaves, 3,000 steps per leaf, seven samples per workload. Timing includes full local update/demand versus cold construction/demand. Every corresponding output matched. The dense penalty is retained. These measurements do not establish model inference speedup, database throughput, large-graph latency, or hardware-independent performance.

## Reproduce

```sh
python harness/test_incremental_runtime.py -v
python harness/test_incremental_policy.py -v
python harness/test_incremental_journal.py -v
python harness/test_incremental_adapters.py -v
python harness/test_incremental_system.py -v
python harness/test_live_incremental.py -v
python harness/test_selective_policy.py -v
bash lean/check.sh
python harness/incremental_examples.py --benchmark --repeats 7 --output /tmp/prlm-incremental-results.json
```

No paid inference, provider action, or external effect was needed. Local Python was `3.12.16 (main, Oct 26 2026, 14:08:45) [Clang 23.1.3 ]`.

## Retained evidence

- [Machine-readable validation output and source hashes](general-validation-results.json)
- [Source-bound example and benchmark results](examples-results.json)
- [Example interpretation and workload limitations](EXAMPLES.md)
- [Runtime contract and formal-model scope](GENERAL-RUNTIME.md)

## Repository-review hardening

Replay now reconstructs definitions through exact schema validation and reports malformed nested event payloads as integrity failures. Policy encoding and cloning now share the runtime validator; concrete tuple/list and integer/string-key certificate aliases are refused before hash checking. Four focused regressions cover these paths. The set-duplicate warning was inapplicable because sets already hold unique IDs; the reviewer retracted the SQLite pragma-order warning after confirming the existing ordering.
