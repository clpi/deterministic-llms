# DEV3 cost diagnosis

DEV3 establishes a checked development result, not an economic advantage: **one of six initial tasks was accepted correctly after eleven model calls; five tasks remained unresolved.** There were no input-update trajectories and no direct-answer, synthesize-once, or current-only-repair comparator runs in DEV. All quantities below are recomputed from the complete original capture; the frozen producer and evaluation protocol were not modified. [D]

## Measured time and output

| Family | Calls | Input tokens | Output tokens | State seconds | Provider seconds | State minus provider | Cold audit seconds | Journal MiB | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| orders | 2 | 4656 | 1134 | 51.633 | 32.565 | 19.068 | not run | 8.867 | needs model |
| access | 2 | 4660 | 1218 | 53.595 | 34.187 | 19.408 | not run | 9.379 | needs model |
| events | 2 | 4260 | 702 | 32.573 | 20.023 | 12.549 | not run | 6.203 | needs model |
| reconciliation | 2 | 3880 | 450 | 22.009 | 13.053 | 8.955 | not run | 4.641 | needs model |
| ranking | 1 | 1859 | 238 | 9.709 | 6.916 | 2.794 | 0.477 | 2.922 | ready |
| eligibility | 2 | 4054 | 663 | 31.418 | 18.919 | 12.499 | not run | 5.941 | needs model |

Totals: **200.936 seconds** across the six retained-repair state timers; **125.663 seconds** inside the eleven measured provider calls; **75.273 seconds** outside provider calls but inside those state timers. The last quantity is **37.5%** of recorded state time. It includes protocol initialization, reservation/settlement, parsing, execution/checking, copying, canonicalization, persistence, attempt checkpointing, and inspection. It is **not a measured pure Journal, SQLite, or bookkeeping cost**. No timer separates those components. [D; B: `MeasuredProvider.propose`, `_program_step`, `run`]

The benchmark timer is **247.681 seconds**. Subtracting retained-repair state timers and the six handwritten-oracle timers leaves **46.744 seconds** outside the state measurements. The source places whole-Journal integrity audits, branch replay, restart comparison, and state/lifecycle checkpoint writes in this scope, together with other loop/report overhead. Their individual durations were not retained. Calling the whole remainder “Journal audit time” would overstate the evidence. [D; B: `run`]

Worker-body time was **294.559 seconds**, including **46.724 seconds** in the recorded load scope; another **0.154 seconds** separates load plus benchmark from worker total. Container setup before the worker and final export afterward are outside these timers. This is not a full billed-job duration. [D; H: `run`]

Within provider time, the generation-loop timers total **125.206 seconds**. Native selection accounts for **8.914 seconds** and its reference selector **1.826 seconds**, both nested within generation. The remaining **114.466 seconds** includes neural forwards **and** transfers, quantization, feature construction, hashing, trace writes, and repeated decoding; it cannot be relabeled pure GPU inference time. All eleven calls used the same pinned 7B model, one-request batches, and the declared zero-weight quantized-greedy selector. [D; I: `Model.generate`]

## Retry economics

Five second attempts used **2,143 output tokens** (48.6% of all output), **12,098 input tokens**, and **60.984 provider seconds**. None produced an accepted program. Orders, access, and events repeated exactly the same raw output after public compiler feedback: those three duplicate retries alone used **1,527 output tokens and 43.366 provider seconds**. [D]

Original admission records classify the ten rejected proposals as **seven parsing/grammar failures, two independent-checker disagreements, and one domain refusal**. Ranking succeeded on its first attempt. This development run therefore supplies no measured benefit from retained history over a synthesize-once plan. Reconciliation retained one failed source cut, but its proposals failed the current checker before historical qualification; ranking's first successful proposal encountered no older retained cases. [D; W: `_promote`, `_retained_failure`]

The grammar document occupies 5,812 canonical JSON bytes in every program request; initial public requests total approximately 7.1–7.4 KB before the fixed outer prompt. Each initial prompt has 1,852–1,943 tokens, whereas each family's actual logical inputs occupy only 221–431 canonical JSON bytes. These are distinct byte and token measurements; a byte ratio is not a token-cost attribution. A future typed or constrained construction interface is worth testing because grammar correctness is currently a larger admission barrier than history handling. That is a proposed intervention after this frozen experiment, not a credited result. [D; E: `PROGRAM_GUIDE`]

## A concrete storage problem

The six SQLite files total **39,796,736 bytes (37.953 MiB)** for 29 initial input rows. Their 84 state records include **six snapshots and 78 deltas**, so delta persistence was already active. State bodies occupy 19,668,558 bytes and event bodies 19,636,525 bytes. [D]

A recursive count of complete original observation objects in those stored state and event bodies finds **180 copies for eleven physical outputs**. Each rejected proposal appears sixteen times; the accepted ranking proposal appears twenty times. These nonoverlapping observation subobjects account for **35,488,220 canonical bytes**, or **90.3%** of stored state/event JSON. The eleven original observation objects need 2,185,229 canonical bytes once each. Thus **33,302,991 bytes** are repeated observation payload in this capture. This measures serialized duplication, not CPU time or a promised database-size reduction. [D]

The full experiment export also retains the observations in `RESULTS.json` and `records.jsonl`, inference records, traces, and score vectors. The 39.8 MB of Journals coexist with 4.15 MB of results, 2.35 MB of record checkpoints, 0.72 MB of inference records, 1.51 MB of traces, 2.84 MB of compressed first-score vectors, and 11.52 MB of tokenizer assets. A compact export and a small execution state are separate objectives. [D]

The strongest concrete optimization target is to keep immutable raw inference evidence once in content-addressed storage, with exact content-verified references in protocol state and events. Historical cuts must still resolve the original bytes, budgets, model identity, and retained obligations. That would attack the measured duplication; its latency benefit requires a new measurement. [J: `_insert`, `commit`; W: `_start`, `_promote`; inference from D]

## Scaling hazards in the frozen implementation

1. **Growing history adds qualification work.** A candidate that passes the current checker is executed against every retained case until failure. Each case restores a historical Journal state, installs the candidate definitions, executes it, and runs the checker. With H retained cases and P successful-current candidate attempts, this path can require O(PH) case evaluations; restore and evaluation costs vary with state/program size. The default limit is 128 cases and 256 distinct rejected programs. Capacity exhaustion refuses work instead of silently forgetting obligations. DEV3 did not measure large H. [W: `_remember_case`, `_failure`, `_retained_failure`]
2. **Delta storage still performs full-state work.** `Runtime.export` clones the facts, `snapshot_identity` canonicalizes the snapshot, and `Journal._insert` exports and hashes a complete candidate before choosing a smaller delta. `checkout` returns a fork. A new inference record that embeds large raw evidence can make later unrelated state operations more expensive. These code paths support the hypothesis; their separate wall costs were not instrumented. [R: `export`, `snapshot_identity`, `fork`; J: `_insert`, `checkout`, `commit`]
3. **Checked derivatives include reference recomputation.** The relational adapter installs checked repairs by default. A repaired value is also evaluated through the reference callback and compared on value and full dependency trace. The adapter's resource preflight also reads relation data, and the benchmark cold-checks each ready answer. Consequently, “incremental” does not yet imply work proportional only to changed rows on the recorded path. Safe specialization needs either proved/qualified derivatives or a declared audit policy whose full cost and correctness are measured. [R: `demand`; E: `install`, `_preflight`; B: `_program_step`]
4. **The admissible domain is bounded.** Plans have at most 64 nodes; relation intermediates are capped at 4,096 rows, with additional byte, field, expression, and integer bounds. The current evidence concerns tiny finite relational tasks, not arbitrary workflows or universal computation. [E: bounds and `validated_program`]

## What an orders-of-magnitude claim would require

A fair cost model is:

`PRLM(N) = synthesis + execution/current-check cost over N updates + repair generation + retained-history qualification + persistence/audit/export cost`.

Compare that with both direct answers **and a strong synthesize-once executable baseline**. Stable generated programs can already remove repeated model calls without retained counterexamples. PRLM must earn its additional history machinery by reducing later failures, repair calls, or change-handling cost at matched answer quality. DEV supplies no comparative measurement for that claim. The handwritten floor here totals only 0.000818470 seconds, but it is six tiny authored imperative calculations that omit synthesis and Journals; using its ratio to claim a production speedup would be invalid. [D; B: claim boundaries]

For a simplified stable workload, let S be initial synthesis cost, D direct-answer cost per update, and H the complete steady-state hot-path cost. Achieving a factor K requires `S + N*H <= N*D/K`: necessarily `H < D/K`, with enough updates to amortize S. Repairs, failures, verification, retention, and exports must be added back. There is no measured DEV value for direct-answer D or reusable hot-path H, so no numerical break-even or 100x prediction is justified.

The next evidence should decide whether improvements persist against synthesize-once, and should vary update horizon, retained-case count, input size, join fan-out, and semantic revisions. Keep all failed construction and repair attempts in the denominator. Measure named costs before optimizing them; preserve immutable evidence while removing repeated payload from the execution state. These are testable requirements for the product economics, not achieved speedups.

## Source and method notes

[D] [COST_DIAGNOSIS.json](COST_DIAGNOSIS.json) contains the recomputed aggregates, every attempt's timing/token counts, per-family storage measurements, exact raw-source hashes, and timer-scope qualifications. Original evidence is committed by [evidence/MANIFEST.json](evidence/MANIFEST.json), SHA-256 `7ee46ae64ce517f267ba1aeddaf967b96aa24411c75d2be79da8f15f6b98d04f`. Each Journal was opened with SQLite `mode=ro`; state/event JSON byte sizes and observation subobjects were counted without replaying or mutating it. No new model call, benchmark run, or producer source edit was made.

The offline [recomputation command](../../../harness/analyze_executable_relations_cost.py) validates every analyzed file against that pinned archive manifest and checks the eight historical source files against producer Git objects. It reproduces the diagnosis JSON exactly, without importing or executing model code:

```bash
python harness/analyze_executable_relations_cost.py \
  --root /tmp/prlm-dev3-payload-source \
  --check results/executable-relations-hf/dev-v3/COST_DIAGNOSIS.json
```

Use an extracted original export or its `experiment` directory as `--root`; the [payload-spike reproduction instructions](payload-spike/README.md) show exact archive reconstruction. File-group totals include only manifest-listed evidence. Transient SQLite SHM and empty WAL sidecars created during read access are excluded; this corrects the initial ancillary directory count, without changing the six main-file sizes, token/timing totals, or observation-duplication measurements.

| Raw retained source | SHA-256 |
|---|---|
| `experiment/RESULTS.json` | `b2c85a587717d85ffa97581a49b493b3aa1d545beebe823642bfd645f1d0d585` |
| `experiment/RUN.json` | `e6ff644c7e30ccd52d336eea1119479f0a2b34daa117ad50b8a135376b7e142e` |
| `experiment/MODEL.json` | `2816bcd9817431f352b82445ad1481f69f40a964f0e21f356ab57fac6ca42691` |
| `experiment/records.jsonl` | `a3fa9db6e471e7c1040029f57253d84116e48d336a066e1f640fe7154dbdd63e` |
| `experiment/inference.jsonl` | `a555c58be50a1560cab5a2f36ca1662c9dd8def11950dd96287eb7831fd06ad3` |

Producer commit: `97cbc219c347a1391e72ef439aaef3a9ef7b9e7d`. Code references are to immutable files at that commit: [B: benchmark](https://github.com/clpi/deterministic-llms/blob/97cbc219c347a1391e72ef439aaef3a9ef7b9e7d/harness/executable_relations_benchmark.py), [H: worker](https://github.com/clpi/deterministic-llms/blob/97cbc219c347a1391e72ef439aaef3a9ef7b9e7d/harness/executable_relations_hf.py), [W: work](https://github.com/clpi/deterministic-llms/blob/97cbc219c347a1391e72ef439aaef3a9ef7b9e7d/harness/executable_work.py), [J: Journal](https://github.com/clpi/deterministic-llms/blob/97cbc219c347a1391e72ef439aaef3a9ef7b9e7d/harness/incremental_journal.py), [R: runtime](https://github.com/clpi/deterministic-llms/blob/97cbc219c347a1391e72ef439aaef3a9ef7b9e7d/harness/incremental_runtime.py), [E: relations adapter](https://github.com/clpi/deterministic-llms/blob/97cbc219c347a1391e72ef439aaef3a9ef7b9e7d/harness/executable_relations.py), [I: inference](https://github.com/clpi/deterministic-llms/blob/97cbc219c347a1391e72ef439aaef3a9ef7b9e7d/harness/idol_inference.py). Their SHA-256 identities are also recorded in the diagnosis JSON and were compared with original `SOURCE.json` before analysis.
