# Math inference research and bounded implementation scope

Research checked December5,2026. This note reconstructs the research record after
the workspace reset. The adaptive contract and all12,000 historical decision
bytes survived; this prose is newly written. Literature results below are
reported results from the linked sources, not measurements from this repository.

## Comparisons that preserve the experiment definition

|Source|Model/population|Reported result|Limit on comparison|
|---|---|---|---|
|[Qwen3 technical report](https://arxiv.org/html/2505.09388v1)|Qwen3 Base0.6B/1.7B/4B/8B, full MATH, four-shot CoT|32.44/43.50/54.10/60.80%|These are full-MATH results; they are not the MATH500 population or this harness's prompt.|
|[NVIDIA model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)|Nemotron3Nano4B, reasoning enabled, MATH500|95.4%|Provider-reported NeMo-Skills evaluation; exact generation cap/sample aggregation is not fully specified in the card. Our greedy8192 protocol is a different declared measurement.|
|[DeepConf](https://arxiv.org/html/2508.15260v1)|GPT-OSS120B, AIME2025|91.8% single response;97.0% majority512;99.9% offline DeepConf512|A much larger model and a different benchmark. Its online84.7% generated-token saving belongs to a separate setting, not the same99.9% point.|
|[Adaptive inference study](https://arxiv.org/html/2602.01070v1)|Qwen2.5-7BInstruct, MATH500|71.2% direct;72.0% direct10+PRM;74.2% dynamic;81.4% dynamic10+PRM|The setup uses up to10 iterations, temperature.7/top_p.9,1024 tokens per trajectory, and Qwen2.5-Math-PRM7B; its FLOP accounting includes controller/PRM work.|
|[Optimal Aggregation of LLM and PRM Signals](https://openreview.net/pdf/8ca520515b4f95887cde6c6a979928a5d77e9af6.pdf)|Five LLMs×seven PRMs;MATH500 split into200 calibration-pool and300 test problems|At one aggregate comparison, learned logit weighting uses21.3% of vanilla weighted-vote compute|112 responses/problem and three seeds; some oracle variants use gold. Our small fixed logistic fit is an exploratory adaptation, not a replication of all paper settings.|

The [Open Benchmarks MATH500 leaderboard](https://www.kaggle.com/benchmarks/open-benchmarks/math-500/leaderboard)
reported ClaudeSonnet5.5 at99.4% with±.2 variation and marked the benchmark as
saturated/deprecated in its October2026 update. Public board rankings with
different prompts, reasoning budgets, sampling, and graders are context for
absolute capability. They do not establish same-model or equal-compute
improvement. The small-budget project should claim a measured point on a
declared model/quality/cost surface, not universal state of the art.

## Why the implementation uses bounded evidence allocation

The frozen adaptive family combines two already available channels, CoT and
program-generated answers, with fixed interleaving or an observed-information
allocation heuristic. Both confidence and signed-logit votes are explicitly
bounded. DEV-only fitting excludes all original odd-index evaluation labels.
The runtime can stop when no permitted remaining bounded vote can change the
winner, including an unseen answer key whose current score is zero. That is a
winner-invariance result, never a correctness certificate.

The [compute-optimal inference study](https://arxiv.org/html/2408.03314v1)
motivates conditioning inference allocation on problem difficulty, but its
PaLM2 training and verifier/search setting is different. The
[process-verifier study](https://aclanthology.org/2025.findings-acl.547/)
motivates separating step-level reward quality from response-level
best-of-N performance. Agreement, execution, reward, and correctness therefore
remain separate observations in this project. Executing a program does not
prove that the program correctly formalizes the question.

The preserved adaptive results are reported in
`out/value/math-primary-cpu-adaptive/REPORT.json`. On reused odd250,
information/confidence at budget4096 obtains148/250 with1775.884 mean generated
solution tokens. Fixed interleaving obtains the same148/250 with1793.780 tokens;
the original descriptive F1@16 baseline also obtains148/250 with1934.096 tokens.
The8.18% modeled token difference against F1@16 is descriptive and excludes
prefill, reward/confidence computation, execution, scoring, and prior collection.
Lower-budget information routing loses3–4 correct answers; signed aggregation
substantially reduces coverage and overall correctness. No policy is selected
for deployment from these reused evaluation outcomes.

## Two-model escalation is established prior art

The current [v2 of Is Escalation Worth It?](https://arxiv.org/abs/2605.06350v2),
revised October5,2026, reports two-model gains of2.1–8.2 percentage points over
single-model selection across its settings. Greater depth fails to improve
mean test accuracy in118/135 comparisons and adds at most.43 points. The old
v1 title and its earlier pre-generation-routing comparison should not be
silently substituted for this revised result.

Search also identified a potentially direct prior-art record,
[Signed Rescue Routing: Harm-Aware Cascades for Efficient LLM Inference](https://arxiv.org/abs/2609.07786).
The record was not accessible during this pass, so no numerical result or
theorem is attributed to it. In particular, predicting rescue minus regression
is not claimed as this project's invention. The separate frozen paired-gate
contract implements a controlled, auditable integration of that decision
principle with bounded lazy actions, full model-cost accounting, and out-of-fold
DEV selection. Its efficacy is still an empirical question.

## Saturation, reuse, and contamination

An already examined benchmark cannot become a fresh holdout merely by changing
policy names or fitting another model. The original even250 are the only
adaptive fitting population; odd250 and the previously examined final125
remain explicitly reused. A [contamination study](https://arxiv.org/html/2507.10532v3)
examines Qwen2.5 and procedural calculation controls; it does not establish
contamination of this exact Qwen3 or Nemotron snapshot. A
[November2026 detection study](https://arxiv.org/abs/2611.10307)
also documents limitations of partial-prompt contamination tests. Fresh,
independent task populations and declared resource accounting are needed for
new generalization claims.

## Reproduce and reuse

The historical auditor is `harness/verify_adaptive_math.py`. The new replay
entry point deliberately requires a new output directory and labels its output
as a new reconstructed-runtime invocation:

```sh
PYTHONPATH=/path/to/math-verify-0.8.0-dependencies \
  python harness/replay_adaptive_math.py --output /new/adaptive-replay
```

It reuses the retained DEV fit, executes all24 declared policies/controls, and
writes a losslessly verified multipart decision archive plus cost/coverage
counters. It never reads gold for a routing decision and performs no model
generation or account activity. `--limit 2` produces a clearly incomplete
diagnostic. The callable
`adaptive_math.decide` accepts lazy shared Action callbacks for new adapters.
The historical archive and the fresh replay remain separate artifacts.
