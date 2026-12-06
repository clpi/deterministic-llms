# PRLM: completed Hugging Face campaign and integration

## Result and operational decision

The completed GPU outputs are recovered and retained. All four Qwen cohorts
pass exact population, phase, source and original-byte validation; both
Nemotron capability runs are complete. The original generation jobs were not
rerun. One 16.318-second CPU helper recovered 22 missing original log frames
under a one-cent reservation.

**For the declared MATH matching objective, execute the strong model directly.**
The frozen seven-subject search selects `strong_only` everywhere. Its 250-question
odd-index evaluation score is 237/250 (94.8%). The full Nemotron population is
454/500 (90.8%). The learned escalation gate obtains 236/250 and consumes more
summed output tokens, so it is retained as an unsuccessful experiment.

This completes the scheduled campaign's collection, recovery, scoring,
finite-family optimization, executable selection and integration. It does not
complete unrestricted language-model research, prove future answers correct,
or establish universal superiority.

## Evidence inventory

| Cohort | Exact retained population | Generation phases | Canonical control result |
|---|---:|---|---|
| Qwen3-1.7B MATH | 500 | Base, verifier, extra generations, reward | Passed |
| Qwen3-1.7B GSM8K | 400 | Same four phases | Passed |
| Qwen3-0.6B GSM8K | 400 | Same four phases | Passed |
| Qwen3-4B MATH | 100 | Same four phases | Two of six single-question replays differ |
| Nemotron greedy MATH | 500 | Frozen 8192-token greedy protocol | Full population; batch-size token identity fails on four overlaps |
| Nemotron sampled MATH | 100 | Fixed indices divisible by five | Full separate population |

The Qwen 1,400 records are model-question pairs. They are not 1,400 distinct
questions: both GSM models share the 400-question set, and the MATH 4B 100-question cohort is a
subset of MATH-500. The benchmark and internal holdouts have been reused.

`VALIDATION.json` is the authority for scientific controls. Legacy scoring
reports check fewer replay conditions; an old `controls_pass=true` does not
override the canonical Qwen 4B failure. Completeness establishes availability
and integrity, separately from the success of a scientific hypothesis.

The Qwen worker source is `96f91c67d8d8ad0fb3221836a8e429a668f51b70`.
Nemotron generation and its immutable grader use
`7b0649f6335c6134854c318f7598ef89f8cbadaf`, model revision
`dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`, and the retained image digest.
Original dataset bytes, model revisions, checkpoint recipes and source hashes
are retained. Qwen did not record an explicit dataset revision; its observed
content hashes remain available. Nemotron records both revision and content.

## What the results support

### Primary capability and frozen routing

| Evaluation | Correct | Summed generated output tokens | Interpretation |
|---|---:|---:|---|
| Nemotron full greedy population | 454/500 | 579,752 | Observed reused-benchmark capability |
| Frozen matching route, odd TEST 250 | 237/250 | 258,515 | Strong-only selected using DEV |
| Frozen learned escalation, same TEST 250 | 236/250 | 388,126 | One regression, zero repairs; no gain |
| Greedy on fixed 100-question subset overlap | 90/100 | See paired source receipts | No net accuracy advantage from sampling |
| Sampled on same fixed 100-question subset | 90/100 | 112,994 | Five repairs and five regressions |

The exact cascade search covers 38 choices per subject over seven subjects:
**114,415,582,592** routes. Safe prefix elimination reduces the actual search
to 21,470 expanded pairs with 418 frontier vectors. The independent certificate
checker verifies full-domain coverage and all three frozen queries.
The 80% and 90% token-budget queries are infeasible at the declared development
coverage. Finite optimality is over the observed additive DEV table.

The paired gate fits 15 out-of-fold and three full-development models. Its
independent audit replays 10,500 gate decisions and 2,000 baseline decisions,
recomputes the fitted models, and checks the freeze before TEST grading.
Those fits do not become calibrated confidence or a future-risk certificate.

### Original campaign policies

The original Qwen 1.7B MATH override scores 139/250 against its frozen
base at 144/250 and the observational best comparison at 148/250. Three overrides
repair a wrong base answer; eight regress a correct one. The full checker
experiment records 34 rescues and 113 regressions across its reported populations.
These losses are preserved rather than replaced with a favorable selection.

The complete nested cross-validation results are:

| Model / domain | S17 correct | Best observed fixed member | Training-fold-selected member | Mean solution tokens: S17 / observed fixed |
|---|---:|---:|---:|---:|
| GSM8K 0.6B | 310/400 | 304/400 | 300/400 | 1519.8 / 1745.4 |
| GSM8K 1.7B | 342/400 | 323/400 | 323/400 | 1455.3 / 2003.4 |
| MATH 1.7B | 325/500 | 296/500 | 288/500 | 2640.7 / 3252.1 |
| MATH 4B | 70/100 | 73/100 | 72/100 | 2325.2 / 2465.4 |

The historical pooled criterion passes, but the primary claim remains
**inadmissible**: folds share training questions, and models share benchmark
questions. The retained report therefore sets `S17_primary=false` and
`generalization_established=false`. The lower observed MATH 4B score remains
recorded; its paired comparison is statistically inconclusive. The
training-fold-selected comparator and the best observed fixed member are
different comparisons, both retained explicitly.

The separately frozen Qwen 1.7B MATH stack improves on its training-selected
comparison member: **164/250 (65.6%) versus 151/250 (60.4%)**. The frozen
configuration uses the `F4@16` base, lambda 0.1 and threshold 0.6; its comparison
member is `F2@24`. It repairs 20 answers and regresses 7, with conditional exact
paired p=0.01915729. Mean solution tokens fall from 3182.532 to 2307.416
(**27.5% fewer**). The even 250 questions select and fit the configuration before
the odd 250 are graded, and configuration replay is identical. This is an
exploratory internal holdout on a reused benchmark, not fresh external
confirmation; the p-value is conditional on the report's stated paired-sampling
assumptions. Total hardware cost is not measured by these solution-token counts.

The separately frozen GSM 1.7B 196-question odd-index holdout selects
an ordinary comparison member and ties its floor at 152/196. GSM 0.6B's frozen
holdout gives 153/196 versus 146/196, with 15 rescues and 8 regressions and exact
paired p=0.21004. These reused-benchmark observations do not establish
independent generalization or state of the art. All original fixed, nested and
frozen results are retained, including unsuccessful controls and comparisons.

[The detailed scoring report](SCORING_README.md) records all frozen holdouts,
the bounded-grader diagnostics and exactly which reproduction checks ran.

Full campaign reports:

- `MATH_AMEND15.json`: both MATH model cohorts with the GPU 1.7B DEV-frozen base.
- `CHECKER_AMEND16.json`: all four checker comparisons against their frozen bases.
- `STACK_AMEND19.json`: nested training/evaluation with per-fold base selection.
- `FROZEN_HOLDOUT.json`: explicit frozen even/odd holdout results and comparisons.

The external public Qwen3.5 eight-draw replay remains in its own result bundle.
It is not part of these owned provider runs; its perfect observed subset is
not a claim about PRLM's own full GPU campaign.

## Executable result and integration

The new `FrozenCascade` API loads a fully audited, feasible frozen query,
resolves its route to the unchanged budgeted `Action` engine, and retains an
immutable in-memory selection. Prediction performs no artifact I/O. Unknown
subjects, infeasible queries, incomplete certificates and changed action bounds
fail closed. Explicit reload audits a new snapshot; disk edits cannot silently
change an active policy.

```sh
PYTHONPATH=harness python - <<'PYCODE'
from frozen_cascade import FrozenCascade
route = FrozenCascade('out/value/math-gpu-cascade', 'match-strong-calibration')
print(route.policy_for('Algebra'))
# receipt = route.decide('Algebra', small_actions, strong_action)
PYCODE
```

The selected route reserves 8192 output tokens for each required strong action;
its callbacks never invoke the small model. This is a policy reservation, not
a hardware charge. Backend/protocol equivalence must still be established for
new live providers. The actual previously executed hybrid GPU smoke and its
cold/warm persisted replay are retained in `../hybrid-live-gpu/`.

The integrated tree preserves the general live context/knowledge, relational
change, contingent policy, journal and effect runtime from PRs 13–16. The
inference-specific persistent cache and finite prefix optimizer complement
that runtime. The Lean gate now includes Change, Incremental, Frontier and ParetoPolicy
together. Formal Python refinement and universal backend determinism are not
asserted.

Two implementation defects were repaired during integration:

1. A cache/receipt write failure could hide already consumed model work. The
   valid observation and exact charge are now retained before persistence,
   with explicit durability status and failure evidence. Integrity failures
   still abort without erasing the charge.
2. Tuple/list conversion and integer/string dictionary-key conversion could
   alias distinct contexts. Declarations now require exact JSON round trips
   before cache lookup or execution.

## Reproduce and validate

The raw outputs are compressed without altering their original bytes. Source
snapshots make full scoring independent of later changes to the working
harness. Follow [the exact scoring environment setup](SCORING_ENVIRONMENT.md):
the parent scorer and isolated generated-checker workers use separately recorded
package versions. The worker environment intentionally ignores `PYTHONPATH`.
Full replay checks that split before scoring. Worker CPU/wall limits can yield
different outcomes on different machines; exact JSON comparison detects such
divergence rather than promising hardware-independent results.

```sh
# Standard-library archive/source identity checks, no model or network access.
python out/value/hf-completion/reproduce_scoring.py --verify-only

# Integrated evidence hashes plus recorded policy/certificate/fit audits.
python out/value/hf-completion/verify.py --audit

# Recompute the four original campaign scoring reports from immutable sources.
python out/value/hf-completion/reproduce_scoring.py

# Independently extract and regrade complete Nemotron populations.
python harness/nemotron_evidence.py reproduce \
  out/value/nemotron-primary-v1 /tmp/prlm-primary-regrade
python harness/nemotron_evidence.py reproduce \
  out/value/nemotron-secondary-v1 /tmp/prlm-secondary-regrade

# Complete implementation gates, including negative controls.
python harness/check_python.py
bash lean/check.sh
```

Use fresh Nemotron extraction destinations. The retained statistical/certificate
audits replay recorded mathematical judgments; the immutable full-scoring
commands separately rerun the actual mathematical judge. `SHA256SUMS.json`
binds the integrated evidence cut; its trust anchor is the reviewed Git pin,
not an external signature.

## Determinism, cost and spending

Qwen 4B's two single-question replay failures are retained. All four declared
Nemotron smoke/primary overlaps differ at the token level across batch sizes,
although all four final answers are mathematically equivalent. Neither cached
identity nor exact policy replay establishes global model batch invariance.

The original and extra CoT seed formulas also coincide at question index 0
in all four Qwen cohorts. All eight corresponding token paths match in each
GSM cohort and MATH 1.7B; four of eight match in MATH 4B. These are reused RNG
seeds, not 16 independently seeded CoT draws. `VALIDATION.json` does not test
seed independence; `SEED_REUSE_DIAGNOSTIC.json` records the separate finding.
Index 0 belongs to training in every frozen even/odd holdout. The original
outputs and scoring protocol are preserved.

Token costs include the declared generated solution observations. They exclude
loading, prompt prefill, confidence computation, grading, padding and already
incurred collection. Tokens from different models do not equate GPU seconds
or dollars. Offline replays do not retroactively save the generation bill.

The total authorization remains 30 USD. Prior observed hardware usage was 2.29 USD;
the continuation's conservative hardware upper bound, including the recovery
helper, is 16.62 USD: combined 18.91 USD. **This is not a final invoice amount.**
The previously purchased 25 USD in credits is tracked separately, with no new
credit purchase or automatic recharge. Nineteen provider jobs are retained,
including historical cancellations and failures; none was running at the final
provider observation. `BUDGET.json` contains per-job evidence and exclusions.
