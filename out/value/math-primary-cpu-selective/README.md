# Selective decisions on retained MATH-500 evidence

**No policy qualified for the declared 10% conditional-error target.** All 18 policies were fixed before this replay. Calibration used 125 questions, evaluation used a disjoint 125 questions, and the original 250 even-index questions remained reserved for training and unused. No model generation or paid compute was used.

The operational selection is `null`. The evaluation of the unselected family is exploratory analysis; its results cannot be used to choose a deployment policy or to claim that the risk target was achieved.

## What was executed

The source is the recovered `Qwen/Qwen3-1.7B-Base` primary MATH-500 corpus. The original even/odd split is preserved: indices modulo 4 equal to 1 calibrate the family; indices modulo 4 equal to 3 evaluate it. Every action follows the fixed sequence CoT₀, PAL₀, CoT₁, PAL₁, …, CoT₇, PAL₇. The 18 policies vary token budget (1,024, 2,048, 4,096), required votes (2, 3, 4), and required vote share (2/3 or 1).

Each action must reserve the original 512-token generation maximum before its callback runs. The callback alone reads that trace’s answer and actual generated-token count. Equivalence clusters grow from executed generated answers only, with first-observed representatives; no gold answer or future trace participates. Gold parsing is confined to a separate post-decision judge.

Calibration applies a one-sided exact binomial upper bound at 0.05/18 to every fixed policy. Selection is saved and hashed before evaluation decisions or evaluation label judging. An event hash chain records this order.

## Calibration decision

The smallest simultaneous upper bound was **27.56%** for `b2048-v4-s2_3`: 38 accepted calibration questions, including 3 errors. Its observed error rate was 7.89%, but the uncertainty bound did not meet 10%. A unanimous four-vote policy made no errors on 17 accepted calibration questions, yet its upper bound was 29.27%. Zero observed errors on a small accepted subset do not establish zero risk.

## Full fixed-family results

Every evaluation row below belongs to an unselected policy. Coverage is the fraction of all 125 evaluation questions answered. Mean tokens include work spent on questions where the policy abstained.

| Policy | Calibration accepted / errors | Calibration upper error | Evaluation accepted / errors | Evaluation coverage | Evaluation conditional error | Mean evaluation tokens |
|---|---:|---:|---:|---:|---:|---:|
| `b1024-v2-s2_3` | 51 / 12 | 43.22% | 56 / 11 | 44.8% | 19.64% | 448.872 |
| `b1024-v2-s1` | 31 / 5 | 41.11% | 34 / 3 | 27.2% | 8.82% | 502.080 |
| `b1024-v3-s2_3` | 35 / 3 | 29.63% | 38 / 2 | 30.4% | 5.26% | 527.560 |
| `b1024-v3-s1` | 19 / 1 | 35.47% | 16 / 0 | 12.8% | 0.00% | 564.232 |
| `b1024-v4-s2_3` | 32 / 2 | 27.59% | 29 / 0 | 23.2% | 0.00% | 551.736 |
| `b1024-v4-s1` | 17 / 0 | 29.27% | 14 / 0 | 11.2% | 0.00% | 573.312 |
| `b2048-v2-s2_3` | 59 / 18 | 49.20% | 65 / 16 | 52.0% | 24.62% | 920.640 |
| `b2048-v2-s1` | 32 / 5 | 40.04% | 37 / 5 | 29.6% | 13.51% | 1117.040 |
| `b2048-v3-s2_3` | 41 / 6 | 35.44% | 47 / 6 | 37.6% | 12.77% | 1121.992 |
| `b2048-v3-s1` | 19 / 1 | 35.47% | 19 / 2 | 15.2% | 10.53% | 1283.584 |
| `b2048-v4-s2_3` | 38 / 3 | 27.56% | 40 / 2 | 32.0% | 5.00% | 1197.840 |
| `b2048-v4-s1` | 17 / 0 | 29.27% | 15 / 0 | 12.0% | 0.00% | 1317.584 |
| `b4096-v2-s2_3` | 59 / 18 | 49.20% | 65 / 16 | 52.0% | 24.62% | 1333.216 |
| `b4096-v2-s1` | 32 / 5 | 40.04% | 37 / 5 | 29.6% | 13.51% | 1582.560 |
| `b4096-v3-s2_3` | 42 / 7 | 37.61% | 47 / 6 | 37.6% | 12.77% | 1590.408 |
| `b4096-v3-s1` | 19 / 1 | 35.47% | 19 / 2 | 15.2% | 10.53% | 1778.376 |
| `b4096-v4-s2_3` | 39 / 4 | 30.46% | 40 / 2 | 32.0% | 5.00% | 1681.296 |
| `b4096-v4-s1` | 17 / 0 | 29.27% | 15 / 0 | 12.0% | 0.00% | 1849.160 |

## Fixed evaluation baselines

Baselines answer whenever their fixed extraction/voting rule produces an answer. They are not risk-calibrated. Conditional error measures only accepted answers; correct-overall uses all 125 questions and therefore exposes the coverage cost of abstention.

| Baseline | Accepted | Correct / 125 | Coverage | Conditional error | Mean generated tokens |
|---|---:|---:|---:|---:|---:|
| `cot-greedy` | 119 | 50 / 125 | 95.2% | 57.98% | 161.344 |
| `pal-greedy` | 87 | 41 / 125 | 69.6% | 52.87% | 85.168 |
| `cot8-plurality` | 125 | 67 / 125 | 100.0% | 46.40% | 1289.120 |
| `interleaved16-plurality` | 125 | 74 / 125 | 100.0% | 40.80% | 1994.384 |

## Interpretation and limits

The replay demonstrates a real risk/coverage/cost tradeoff. For example, an unselected policy answered 29 evaluation questions with no observed errors while consuming 551.736 tokens per original question on average. That observation does not override the failed calibration gate. The fixed 16-trace plurality baseline answered all 125 questions, with 74 correct, at 1,994.384 generated tokens per question. These methods provide different coverage, so conditional error alone is not an accuracy comparison.

The tokens are simulated costs of collecting evidence in the declared order. The traces had already been generated: this replay does not retroactively save their original collection cost. Prompt processing, program execution, latency, reward-model work, and dollars are outside this cost metric.

This is a reused benchmark, with base-model training contamination and IID assumptions unestablished. The numerical calibration bounds are conditional on their stated statistical assumptions. Results are scored by math-verify 0.8.0, not by a proof of mathematical correctness. No fresh external confirmation, future risk guarantee, state-of-the-art superiority, or universal no-regression claim is made.

## Evidence and reproduction

- `CONTRACT.json`: complete family, immutable source/model/dataset identities, exact split IDs, and action/cost protocol, written before this replay.
- `SELECTION.json`: all 18 calibration rows and the frozen null selection.
- `REPORT.json`: all calibration/evaluation metrics and fixed baselines.
- `decisions.jsonl.gz`: all 4,500 policy decisions, their exact evidence/action prefixes, costs, and post-decision correctness observations.
- `EVENTS.json`: hash-chained declaration, selection, and evaluation events.
- `AUDIT.json` and `verify_receipts.py`: independent standard-library recount of all 4,500 decisions, source-token costs, action prefixes, hard caps, threshold checks, summary counts, and event ordering. This recount does not independently redo symbolic mathematical judgments.
- `SHA256SUMS.json`: hashes of the delivered files.

The adapter was committed as `8db090f` before the real replay. From the repository root:

```bash
python3 -m pip install -r out/value/math-primary-cpu-selective/requirements-scoring.txt
python3 harness/selective_math.py out/value/math-primary-cpu/math-Qwen_Qwen3-1.7B-Base.jsonl.gz /tmp/prlm-selective-replay
python3 out/value/math-primary-cpu-selective/verify_receipts.py
```

Reproduce into a new output directory. A changed input archive, implementation, or declared protocol is rejected when resuming into an already-declared directory. Event timestamps and gzip container metadata may differ between reproductions; the recorded source/policy identities and substantive metrics are the comparison.
