# Frozen cheap/strong cascade analysis

`cascade_analysis.py` combines validated retained Qwen and Nemotron observations through the existing `hybrid_solver` and `selective_policy.Action / Observation / decide` runtime. It performs no generation and creates no paid jobs. The fixed experiment is declared in [`HYBRID_CASCADE_CONTRACT.json`](../tasks/HYBRID_CASCADE_CONTRACT.json), SHA256 `9600dc2f7ec3e85d5baec760aa11a7d95a26d4abbc861e63a938be4ca54826e7`.

## Required primary evidence

| Stage | Complete retained cohort |
|---|---|
| Small | GPU Qwen3-1.7B-Base, all500 MATH questions, source `96f91c67d8d8ad0fb3221836a8e429a668f51b70`, full `hf_campaign` cohort validation |
| Strong | Nemotron-3-Nano-4B-BF16, all500 greedy questions,8192 output-token limit, frozen capability/runtime contracts, model revision `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f` |
| Dataset | Exact MATH-500 JSONL SHA256 `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132` |

Small validation checks provider completion, immutable source files, exact phases, model/data identities and checkpoint reconstruction. Strong validation checks the worker's primary population, model, regime, source, raw receipts and token/reservation ledger; its source files are compared with the supplied immutable Git commit. The adapter does not independently attest provider billing. CPU results, smoke subsets, sampled/custom populations, incomplete jobs and mismatched identities cannot substitute for primary evidence.

Provenance validation may parse or compare reference answers to check source alignment. Prediction itself receives only generated small methods, a lazy strong observation, identity and policy. It has no gold or grading interface. TEST labels enter grading only after the three DEV selections have been saved.

## Runtime and finite domain

The unchanged18 selective small policies appear in both small-only and cascade modes. Strong-only and explicit abstention complete **38 options per subject**. Seven public MATH subjects define **38⁷ = 114,415,582,592** routes. Public subject is the only routing feature.

Small actions retain the fixed interleaved CoT/PAL order and incremental first-observed answer-equivalence keys. Each action reserves512 tokens before reading its generated answer or realized length. The cascade reserves8192 tokens for fallback before allocating the small-stage budget. A small acceptance returns immediately. Only small abstention with an affordable reservation invokes the strong action. The largest per-question budget is4096+8192=12,288 tokens.

Both stages reuse the same primitive. The result records separate small and strong charges and verifies their sum. Every fixed-policy prediction and its executed observation prefix is retained. All38×500 predictions are saved before DEV grading. Malformed stored observations fail analysis instead of being silently counted as completed evidence.

## Frozen selection

Even indices are **DEV250**; odd indices are **TEST250**. Each subject/option contributes additive observed tokens, accepted errors and abstentions. The exact Pareto engine checks full-domain coverage and safe prefix elimination. It preserves equal-vector tied configuration classes.

| Query | DEV constraints | Objective order |
|---|---|---|
| `match-strong-calibration` | Errors≤strong-only errors; abstentions≤strong-only abstentions | Minimize tokens, then errors, then abstentions |
| `eighty-percent-tokens` | Tokens≤floor(4×strong-only tokens/5); abstentions≤strong-only abstentions | Minimize errors, then tokens, then abstentions |
| `ninety-percent-tokens` | Tokens≤floor(9×strong-only tokens/10); abstentions≤strong-only abstentions | Minimize errors, then tokens, then abstentions |

Each query also chooses its best single global policy from the same38 options. An infeasible query has no chosen route. `SELECTION.json` freezes all three subject routes, global comparators and per-subject budgets before TEST grading starts. TEST reports the fixed routes, all global family rows and paired repairs/regressions against strong-only. A correct/error/abstention transition table exposes coverage changes. TEST family results are exploratory and cannot choose or retune the frozen routes.

The optimization caps are **aggregate observed DEV limits**. Runtime policy budgets remain **per-question reservation limits**. A DEV aggregate cap is not a cap on every TEST question or a guarantee for future populations.

`--max-expansions` limits newly expanded policy-prefix pairs. If search remains unresolved, the adapter retains the partial certificate, missing groups and remaining coordinate bounds, refuses a complete optimum claim and stops before TEST grading. A complete family prediction inventory and DEV measurements remain available.

## Commands

Use the pinned mathematical dependencies, including math-verify0.8.0. No GPU or model weights are required for replay.

```sh
python harness/cascade_analysis.py run \
  --small-dir /path/to/qwen-primary \
  --strong-dir /path/to/nemotron-primary \
  --dataset /path/to/math-test.jsonl \
  --provider-jobs /path/to/hf-inspections.json \
  --strong-source-sha EXACT_IMMUTABLE_NEMOTRON_SOURCE \
  --output /path/to/new-cascade-result

python harness/cascade_analysis.py audit /path/to/new-cascade-result
python -m unittest discover -s harness -p test_cascade_analysis.py -v
```

The output directory must be fresh. Source artifacts and implementation hashes are checked again before final reporting. The mathematical judge keeps the existing three-second comparison timeout and nonmatch behavior.

Artifacts include the complete contract/family/public metadata, multipart xz decisions and executed observations, DEV domain and frontier certificates, global certificate, frozen selection, separate judgments, full results, event chain, audit and manifest. For deployment, resolve a selected subject policy ID against the serialized `HybridPolicy` family in `CONTRACT.json`. A custom input without a declared subject requires a separate explicit routing rule.

The auditor validates the full family/population inventory, replays saved observations through the shared runtime, recounts model costs and every finite metric option, independently checks frontier coverage and recomputes each constrained choice. It also verifies frozen paired counts and event ordering. It reuses mathematical judgments and answer-equivalence keys; it does not independently regrade their semantics. Local event timestamps are not external time attestations.

## Claim and cost scope

Exact optimality applies to the frozen finite observed DEV table. The benchmark has already been reused. No statistical confidence correction from the18-policy experiment transfers to this route family. No fresh benchmark, universal Pareto optimum, future-risk guarantee or SOTA claim is established.

Cost sums generated solution tokens, including thinking and unsuccessful attempts, with separate model totals. Prompt/prefill work, confidence computation, program execution, grading, loading and already incurred collection are excluded. Tokens from different models are not equivalent GPU-time or dollar units. Those savings require separate measurements. Replaying stored traces does not retroactively save their generation cost.

Synthetic tests demonstrate mechanism properties, including an exhaustive38² oracle and TEST-label perturbation invariance. They are not model performance evidence. Primary numerical results require both complete validated source cohorts.
