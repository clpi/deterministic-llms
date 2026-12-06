# Public Qwen3.5: frozen, draw-bounded MATH-500 replay

This is a separate secondary experiment on an externally generated public
archive. It uses no additional paid generation. The complete 37-policy family
was committed and published before its MATH response records or labels were
used. All 500 questions match the pinned reference MATH-500 problem texts
exactly. The observed results demonstrate a useful voting tradeoff; they do not
establish a new algorithm, fresh-benchmark generalization, or state of the art.

## Frozen selections

Even reference indices (250 questions) calibrate the choice. Odd indices (250)
evaluate it. All 18,500 policy predictions were saved before correctness grading;
`SELECTION.json` was saved before odd-index grading.

| Frozen calibration query | Selected policy | Calibration correct / 250 | Evaluation correct / 250 | Evaluation mean draws | Repairs / regressions vs first draw |
|---|---|---:|---:|---:|---:|
| Match first-draw errors and abstentions; minimize draws | First draw | 230 | 244 | 1 | 0 / 0 |
| At most 2 mean draws, same-or-better coverage; minimize errors | First draw | 230 | 244 | 1 | 0 / 0 |
| At most 4 mean draws, same-or-better coverage; minimize errors | Majority of 4 | 237 | 249 | 4 | 5 / 0 |
| At most 8 mean draws, same-or-better coverage; minimize errors | Majority of 8 | 242 | 250 | 8 | 6 / 0 |

The first-draw policy abstains once on each partition. The selected four- and
eight-draw policies cover every evaluation question. Majority of 32 also scores
250/250 on the odd partition. Thus the frozen eight-draw choice matches that
observed score while consuming eight rather than 32 stored draws. Token-time
and dollar savings cannot be inferred.

## Complete-population fixed-policy descriptions

These rows report all 500 previously used benchmark questions and do not select
a deployable winner using evaluation outcomes.

| Fixed policy | Correct / 500 | Errors | Abstentions | Mean completed draws |
|---|---:|---:|---:|---:|
| First draw | 474 | 24 | 2 | 1 |
| Majority of 2 | 476 | 24 | 0 | 2 |
| Majority of 4 | 486 | 14 | 0 | 4 |
| Majority of 8 | 492 | 8 | 0 | 8 |
| Majority of 16 | 493 | 7 | 0 | 16 |
| Majority of 32 | 493 | 7 | 0 | 32 |
| Predeclared selective: at most 4 draws, 2 votes, share ≥ 2/3 | 488 | 7 | 5 | 2.076 |

The last policy scores 250/250 on the odd partition with 2.052 mean draws. It
was **not selected by the frozen calibration queries**: its five calibration
abstentions violate their coverage constraint. This remains an explicitly
descriptive result from the complete family, not a replacement chosen after
seeing the evaluation outcome. `REPORT.json` retains all 37 policies.

## What the certificate establishes

The finite optimizer checked all 37 calibration configurations. Its certificate
contains 18 nondominated metric vectors and 19 tied configurations. The metrics
are completed draws, errors, and abstentions; safe elimination and every query
are independently checked. Exact optimality applies to this observed finite
table and its declared queries.

Every draw uses the shared `Action`/`Observation` budget guard with reservation
and charge of one completed draw. Answer extraction, invalid/truncated-output
handling, and incremental equivalence clustering use only the executed prefix.
The audit rebuilds every consumed answer and equivalence key from the pinned
raw responses. It also verifies threshold stopping, shared runtime receipts,
all counts, population identities, the complete finite domain, and frozen
selections. These are resource/receipt guarantees, not proofs of answer truth.

## Independent grader check and provenance limits

All 16,000 individual draws were independently regraded with the campaign's
Math-Verify 0.8.0 boxed-answer adapter. It scores 15,313/16,000 (95.70625%);
the publisher's Math-Verify 0.9.0 labels score 15,294/16,000 (95.5875%). The 33
disagreements remain recorded, without changing the frozen extractor or rules.
Five concern an exact tuple, seven percent notation, twenty ordinal grade
notation, and one equivalent root-set notation. See `DRAW_GRADES.jsonl.gz`.

The public file records 32,715,437 total output tokens over all 16,000 draws,
but no per-response token lengths or original token IDs. Completed draws are
therefore the primary cost. The separate bound of 32,768 tokens per draw is
conditional on the publisher's declared cap. An early prefix's actual token
usage, GPU time, and billing are unknown.

The [Apache-2.0 public dataset](https://huggingface.co/datasets/ChuGyouk/Qwen3.5-4B-nothink-benchmarks/tree/67f877409d2b2ebbf5ac63d78d41f03457791462)
is pinned by revision and exact Parquet SHA-256. Its
[reconstruction audit](https://huggingface.co/datasets/ChuGyouk/Qwen3.5-4B-nothink-benchmarks/blob/67f877409d2b2ebbf5ac63d78d41f03457791462/reproduction/AUDIT.md)
states that the original execution scripts and dependency lock are unavailable.
A later reconstruction's model revision is not proof of the original weights'
byte identity. These external outputs remain distinct from the owned GPU
Qwen3/Nemotron campaign. Published pass@k is oracle availability, not voting
accuracy; the two metrics are never substituted.

## Reproduce

With Python and the recorded Math-Verify 0.8.0, SymPy 1.14.0, and PyArrow 26.0.1:

```sh
python out/value/public-qwen35-draw-replay/reproduce.py --verify-only
python out/value/public-qwen35-draw-replay/reproduce.py
```

The second command downloads only the two pinned public input files if local
paths are not supplied, replays the fixed protocol, and compares exact decision,
selection, judgment, and metric artifacts. It loads no model. Runtime metadata
is preserved but excluded from equality if the Python build string differs.
The initial 37-policy results and decisions reproduced identically after a
review fix that required non-abstaining policies to retain their runtime receipt.
