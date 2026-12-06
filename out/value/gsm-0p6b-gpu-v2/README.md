# Qwen/Qwen3-0.6B-Base: complete 400-question GSM8K GPU cohort

All 400 predeclared seeded question identities and all four observation phases
are retained. The original generation source is
`96f91c67d8d8ad0fb3221836a8e429a668f51b70`. The model revision is
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, and provider job
`6b14da17dccc34da9456dd9b` finished with a complete scope and exit zero.
`VALIDATION.json` independently checks model, dataset, source, provider,
checkpoint and phase identities. Its top-level campaign flag remains false
because this particular diagnostic contains the two GSM cohorts, not all four
campaign cohorts. Both GSM cohorts individually pass complete validation.

## Fixed policies

These policies are specified without reference labels; all 15 are reported.
The table is a readable subset. The historical frozen baseline is the retained
`CERTIFY.json` selection, not a new selection from this cohort's answers.

| Fixed policy | Correct / 400 | Abstentions | Mean solution tokens |
|---|---:|---:|---:|
| Chain-of-thought greedy (cot_greedy) | 238 | 12 | 113.7000 |
| Program greedy (pal_greedy) | 185 | 9 | 52.8425 |
| Chain-of-thought 8-sample majority (F0) | 273 | 1 | 878.5250 |
| Program 8-sample majority (F6) | 202 | 0 | 443.6875 |
| Mixed 16-sample majority (F0@16) | 272 | 0 | 1322.2125 |
| Historical frozen baseline (F2@16) | 272 | 0 | 1322.2125 |

`FIXED_BASELINES.json` contains every prediction, abstention, identity and token
count, together with descriptive even/odd subsets. Choosing the best observed
rule using this table would be test selection; no such selected winner is
promoted by this bundle.

## Learned selectors and negative controls

The nested cross-fitting analysis scores S17 **310/400**, the observational
best fixed library member **304/400**, and the member selected using training
folds **300/400**. S17 uses 1519.8 mean solution tokens
versus 1745.4 for the observational comparison. Shuffled
signals score **296/400**. `STACK.json` preserves all comparisons, folds,
selection details and the observed finite solution-token frontier. Overlapping
training folds prevent treating its pooled statistic as independent evidence.

The separately frozen even/odd internal holdout uses
**204 even-index training questions and 196 odd-index test questions**.
The training-selected decoder scores **153/196 (78.06%)** versus
**146/196 (74.49%)** for the independently training-selected comparison
`F9@c16`. There are
15 correct rescues and 8 regressions;
the conditional exact paired p-value is **0.210040**.
Mean solution tokens are 1374.0408
versus 1747.4133.
`HOLDOUT.json` retains the exact fitted configuration before test grading and
its full test predictions. This is an exploratory holdout on a previously used
benchmark, with no fresh external or universal no-regression claim.

The older D16 checker override loses: **236/400**
versus its frozen base's **272/400**, with
**9 rescues and 45 regressions**.
`VERIFY.json` keeps this negative result and shuffled-checker controls.

## Controls and costs

Teacher-forced greedy alignment passes **800/800** paths; original-batch replay
passes **6/6**, and single-question replay passes **6/6**. These are checks on
the recorded cases, not a claim of universal batch or hardware invariance.

The retained collection has **1,099,575 generated
tokens** across base, extra, checker and CSV phases, plus
**1,101,500 reward-input tokens**. Solution-token
counts stop at the first EOS and include it. They do not include confidence
computation, prompt prefill, padding, CPU checker time, total GPU time or billed
dollars. No total-compute, state-of-the-art or unseen-task superiority claim is
established here.

## Exact offline reproduction

The original eight raw files are compressed with gzip mtime zero. `MANIFEST.json`
binds both compressed and original bytes, every saved output and an immutable
snapshot of all evaluator dependencies plus the historical frozen baseline.
Reproduction executes that snapshot; subsequent edits to the repository cannot
silently change this experiment. The local scoring runtime is recorded in
`RUNTIME.json` and uses NumPy 2.5.3. Other numerical libraries or platforms must
produce exact saved JSON to pass; changed fitted weights are not rounded away.

```sh
python out/value/gsm-0p6b-gpu-v2/reproduce.py --verify-only
python out/value/gsm-0p6b-gpu-v2/reproduce.py
```

Follow [SCORING_ENVIRONMENT.md](../hf-completion/SCORING_ENVIRONMENT.md) to recreate
the separate parent and isolated-worker library versions first. The original
parent used NumPy 2.5.3; generated-checker workers ignored PYTHONPATH and used
NumPy 2.3.5, SymPy 1.14.0, SciPy 1.17.0, Matplotlib 3.10.8 and mpmath 1.3.0.
`--check-runtime` rejects a changed worker environment without running scorers.

The second command recomputes all four analyses without model loading,
network requests, paid compute or new generation. Integrity controls reject
incomplete populations, substituted question IDs, changed bytes, unbound source
files, path escapes and symlinks. The fixed-baseline prediction interface excludes reference labels.

`REPRODUCTION.json` records the successful exact replay. `EXECUTION_MANIFEST.json`
and `EXECUTION_REPRODUCER.py` preserve the manifest and wrapper used by that
execution. The current wrapper adds the later verified worker-environment
precheck; raw observations, scorer sources and score JSON are unchanged.
