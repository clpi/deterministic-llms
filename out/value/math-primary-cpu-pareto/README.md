# Finite subject-routing Pareto replay

This is an exploratory replay of the unchanged, previously generated CPU Qwen3-1.7B-Base MATH-500 traces. It is separate from the new GPU cheap/strong cascade. No model generation or paid compute was used here.

## Measured result

The complete domain contains **19⁷ = 893,871,739 routes**: one of18 fixed selective policies or abstention for each of seven public MATH subjects. Exact additive dynamic programming expanded6,289 prefix/option pairs. The checked final frontier has150 distinct vectors representing158 tied configurations. One verified prefix stage was reused.

The fixed query maximizes calibration acceptance subject to mean generated tokens≤1024, observed errors among accepted answers≤10%, and at least one acceptance; ties minimize errors and then tokens. The subject route and best single global policy were frozen using original calibration125 before evaluation125 outcomes were parsed. Original even-index training250 remained unused.

| Population | Frozen policy | Accepted | Correct | Accepted errors | Coverage | Mean generated tokens |
|---|---|---:|---:|---:|---:|---:|
| Calibration125 | Subject route | 42 | 38 | 4 | 33.6% | 655.880 |
| Calibration125 | Single global policy | 35 | 32 | 3 | 28.0% | 525.992 |
| Evaluation125 | Subject route | 43 | 39 | 4 | 34.4% | 612.712 |
| Evaluation125 | Single global policy | 38 | 36 | 2 | 30.4% | 527.560 |

The evaluation route answers three additional questions correctly and accepts five additional questions, while spending more tokens and making two additional accepted errors. This is a measured tradeoff. It is not dominance in every metric, a future-risk guarantee, fresh external validation or a SOTA result. The original18-policy confidence correction does not apply to the19⁷ family.

## Evidence and scope

`DOMAIN.json` declares the complete option table. `CERTIFICATE.json` contains every stage expansion's coverage witnesses, retained representatives and exact tied classes. `PARTIAL.json` demonstrates bounded unfinished search; it cannot support a full-domain choice. `GLOBAL_CERTIFICATE.json` covers the single-global-policy comparator. `SELECTION.json` binds the exact query, choices and budgets before evaluation. `REPORT.json` contains all measured scores.

`AUDIT.json` verifies4,500 original decision records, recounts152 option vectors, checks both constrained choices and all four score rows. Its certificate checker does not call the optimizing sweep; its table/query audit does not call the producer's measurement or route-scoring functions. Mathematical correctness judgments are reused from the source receipts, not independently regraded.

The token cap is an aggregate calibration mean. Per-question reservation limits remain those of each original policy:1024,2048 or4096 tokens. Generated tokens exclude prompt/prefill, grading and other overhead. Simulated early stopping does not refund the already incurred generation expense.

## Recovery provenance

An unrequested workspace reset removed the previous local Pareto source and result files before their publication. The optimizer and adapter were reconstructed from retained implementation transcripts, then this complete result was regenerated from the unchanged published source archives. The reproduced counts and all reported scores match the previously observed result. `RECOVERY.json` records the new source hashes and preserved input identities; source-byte equality to the lost implementation is not claimed.

Source receipts SHA256: `51faf65a272be0903f393b67e1cd16e965a228624f13c9a0c1168f5645591e42`.

Original CPU archive SHA256: `1581c73c412f8f1bd11a4e8489379af176d2fe7a9a00becfc0113207f8f762ae`.

## Reproduce

From the repository root:

```sh
python harness/pareto_math.py replay \
  out/value/math-primary-cpu-selective \
  out/value/math-primary-cpu/math-Qwen_Qwen3-1.7B-Base.jsonl.gz \
  /tmp/prlm-pareto-replay

python harness/pareto_math.py audit \
  out/value/math-primary-cpu-selective \
  out/value/math-primary-cpu/math-Qwen_Qwen3-1.7B-Base.jsonl.gz \
  /tmp/prlm-pareto-replay
```

The replay and auditor use only the Python standard library. Detailed domain/query semantics are in [`PARETO_POLICY.md`](../../../harness/PARETO_POLICY.md). All files are bound by `SHA256SUMS.json`.
