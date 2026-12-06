# GPU Qwen3-4B: complete 100-question secondary cohort

**Status update:** the complete four-cohort continuation, including the
previously deferred GPU1.7-dependent analyses, is now available in
[the completion report](../hf-completion/README.md). The original per-cohort
reports below retain their own earlier evidence cut and scoring identities.

This bundle contains all 100 declared MATH questions (indices 0–99), all four
generation phases, their exact original artifacts, and three local scoring
analyses. It does **not** complete the four-cohort campaign or establish an
improvement over the comparison methods.

The original generation source is
`96f91c67d8d8ad0fb3221836a8e429a668f51b70`. Its model, dataset, provider job,
checkpoint identities, generation dependencies, and complete per-phase coverage
are recorded in `VALIDATION.json`. Local scorer identities and its distinct
runtime are recorded in `MANIFEST.json`.

## Measured results

| Fixed policy | Correct / 100 | Abstentions | Mean solution tokens |
|---|---:|---:|---:|
| Chain-of-thought greedy | 60 | 5 | 124.23 |
| Program greedy | 42 | 16 | 44.70 |
| Chain-of-thought 8-sample majority (F0) | 63 | 0 | 1009.90 |
| Program 8-sample majority (F6) | 51 | 2 | 415.46 |
| Mixed 16-sample majority (F0@16) | 67 | 0 | 1425.36 |

`FIXED_BASELINES.json` retains every one of the 15 fixed rules and all their
per-question predictions, as well as even/odd descriptive breakdowns. The best
observed fixed 16-sample score is 70/100 (F5@16); choosing that rule using these
outcomes would be test selection and is not presented as a deployable gain.

Nested cross-validation in `STACK.json` gives S17 **70/100**, the member selected
using training folds **72/100**, and the observational best member **73/100**.
S17 uses a mean of 2325.2 solution tokens; the observational floor uses 2465.4.
The shuffled-signal control scores 71/100. These results provide no evidence
that the added stack improves this cohort. The pooled legacy criterion and
confidence-bound limitations remain explicitly labeled in the saved output.

The separate even-50 / odd-50 frozen holdout in `HOLDOUT.json` selects F4 on
training data. It answers **32/50 (64%)** correctly on the odd questions, exactly
matching the independently training-selected floor. The observational test-best
F2@24 score is 40/50; it was not selected for deployment. This is a reused
benchmark internal holdout, not fresh external confirmation.

## Controls and costs

Teacher-forced greedy alignment passes for 200/200 paths. Original-batch replay
passes 6/6. Single-question replay passes only 4/6: chain-of-thought indices 1
and 2 differ. Thus generation is complete, **scientific controls are not all
passed**, and batch invariance is not established.

The retained collection records 159,429 base, 104,009 extra, 36,044 checker, and
35,428 CSV generation tokens (334,910 retained total), plus 305,603 reward input
tokens. The table counts solution tokens through the first EOS, including EOS.
Confidence computation, replay, prefill, padding, checker CPU time, total GPU
time, and billed dollars are not inferred from these counts.

The amendment 15/16 MATH summaries that fit their base on GPU Qwen1.7 development
questions remain deferred until that cohort is complete. No CPU development
labels or another model's test labels have been substituted.

## Reproduction

The eight `raw/*.gz` files use gzip mtime zero and preserve their original
uncompressed bytes exactly; both hashes are in `MANIFEST.json`. This includes
the provider receipt and all generation/verification/reward records.

```sh
python out/value/math-4b-gpu-v2/reproduce.py --verify-only
python out/value/math-4b-gpu-v2/reproduce.py
```

Install the scoring dependency versions from the manifest first. The second
command replays the three scorers and requires exact JSON equality, with source
and input checks before and after scoring. It loads no model and uses no paid
service. Symbolic equivalence timeouts and execution sandbox behavior remain
part of the recorded scoring method.
