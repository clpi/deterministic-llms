# Qwen/Qwen3-1.7B-Base: complete 400-question GSM8K GPU cohort

All 400 predeclared seeded question identities and all four observation phases
are retained. The original generation source is
`96f91c67d8d8ad0fb3221836a8e429a668f51b70`. The model revision is
`ea980cb0a6c2ae4b936e82123acc929f1cec04c1`, and provider job
`6b14d806dccc34da9456d5f2` finished with a complete scope and exit zero.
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
| Chain-of-thought greedy (cot_greedy) | 259 | 17 | 100.6450 |
| Program greedy (pal_greedy) | 241 | 4 | 50.7975 |
| Chain-of-thought 8-sample majority (F0) | 297 | 0 | 786.6250 |
| Program 8-sample majority (F6) | 277 | 0 | 429.0575 |
| Mixed 16-sample majority (F0@16) | 315 | 0 | 1215.6825 |
| Historical frozen baseline (F1@16) | 316 | 0 | 1215.6825 |

`FIXED_BASELINES.json` contains every prediction, abstention, identity and token
count, together with descriptive even/odd subsets. Choosing the best observed
rule using this table would be test selection; no such selected winner is
promoted by this bundle.

## Learned selectors and negative controls

The nested cross-fitting analysis scores S17 **342/400**, the observational
best fixed library member **323/400**, and the member selected using training
folds **323/400**. S17 uses 1455.3 mean solution tokens
versus 2003.4 for the observational comparison. Shuffled
signals score **336/400**. `STACK.json` preserves all comparisons, folds,
selection details and the observed finite solution-token frontier. Overlapping
training folds prevent treating its pooled statistic as independent evidence.

The separately frozen even/odd internal holdout uses
**204 even-index training questions and 196 odd-index test questions**.
The training-selected decoder scores **152/196 (77.55%)** versus
**152/196 (77.55%)** for the independently training-selected comparison
`F4@24`. There are
0 correct rescues and 0 regressions;
the conditional exact paired p-value is **1.000000**.
Mean solution tokens are 2005.7857
versus 2005.7857.
`HOLDOUT.json` retains the exact fitted configuration before test grading and
its full test predictions. This is an exploratory holdout on a previously used
benchmark, with no fresh external or universal no-regression claim.

The older D16 checker override loses: **282/400**
versus its frozen base's **316/400**, with
**7 rescues and 41 regressions**.
`VERIFY.json` keeps this negative result and shuffled-checker controls.

## Controls and costs

Teacher-forced greedy alignment passes **800/800** paths; original-batch replay
passes **6/6**, and single-question replay passes **6/6**. These are checks on
the recorded cases, not a claim of universal batch or hardware invariance.

The retained collection has **1,044,843 generated
tokens** across base, extra, checker and CSV phases, plus
**1,036,099 reward-input tokens**. Solution-token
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
python out/value/gsm-1p7b-gpu-v2/reproduce.py --verify-only
python out/value/gsm-1p7b-gpu-v2/reproduce.py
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
