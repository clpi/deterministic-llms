# Complete Hugging Face campaign scoring

All four predeclared Qwen GPU cohorts are retained and independently validated:
GSM8K 0.6B (400), GSM8K 1.7B (400), MATH 1.7B (500), and MATH 4B (100).
This is **1,400 model–question records**, with four observation phases per
record. It is not 1,400 distinct problems: the GSM models share their 400
questions, and the MATH 4B set is the first 100 primary MATH questions.

The original generation pin is
`96f91c67d8d8ad0fb3221836a8e429a668f51b70`. `VALIDATION.json` has complete generation and
zero identity/coverage errors. Scientific controls are a separate result:
Qwen4B CoT single-question replay differs at indices 1 and 2. Every other
recorded alignment and replay control passes. Completed generation does not
establish that the failed control passed or that a decoder improved.

## Preserved analyses

| Report | Frozen selection and population | Result scope |
|---|---|---|
| `MATH_AMEND15.json` | Base/search fit on 250 even-index 1.7B questions; evaluate odd 250 plus secondary 100 | Original override primary 139/250, base 144/250, observational fixed comparator 148/250; M1/M2/M3 false |
| `CHECKER_AMEND16.json` | Historical GSM frozen bases and this campaign's own MATH15 DEV selection; all four evaluation cohorts | 34 correct rescues and 113 regressions; V1/V2 false |
| `STACK_AMEND19.json` | Nested training-fold selection, all four complete model/question sets | Exploratory cross-fitting; primary claim explicitly inadmissible; empirical solution-token frontier only |
| `FROZEN_HOLDOUT.json` | Separate even-index fit and odd-index evaluation within each model/domain | Frozen configurations and per-question predictions; no pooled significance claim |

The MATH4B set overlaps primary development and evaluation questions; it is not
an independent unseen-question test. Both models within a domain also share
benchmark questions, and cross-validation training folds overlap. Historical
pooled comparison statistics are retained for transparency and do not establish
unseen-task generalization. The original MATH report's legacy `controls_pass`
field checks original-batch replay and greedy alignment only; the separate
full `VALIDATION.json` additionally checks single-question replay and is the
canonical campaign control result.

## Frozen internal holdouts

| Model/domain | Frozen decoder correct | Training-selected comparator correct | Decoder mean solution tokens | Comparator mean solution tokens | Conditional exact paired p |
|---|---:|---:|---:|---:|---:|
| gsm8k:Qwen/Qwen3-0.6B-Base | 153/196 | 146/196 | 1374.04 | 1747.41 | 0.210040 |
| gsm8k:Qwen/Qwen3-1.7B-Base | 152/196 | 152/196 | 2005.79 | 2005.79 | 1.000000 |
| math:Qwen/Qwen3-1.7B-Base | 164/250 | 151/250 | 2307.42 | 3182.53 | 0.019157 |
| math:Qwen/Qwen3-4B-Base | 32/50 | 32/50 | 1039.80 | 1039.80 | 1.000000 |

All numbers in this table use the same row's odd-index questions; comparisons
are selected using only that row's even-index training questions. These are
reused benchmark holdouts, not fresh external confirmation. The full JSON files
retain exact fitted parameters, split identities and all saved predictions.

## Source and raw artifact identity

`SCORING_MANIFEST.json` binds all **32 original raw artifacts**, including the
16 model-observation JSONL files. It refers to the four per-cohort raw bundles
without copying the same bytes twice. Compressed and uncompressed hashes,
source identities, population coverage, and every report are checked together.
`SCORING_SOURCE.tar.gz` retains the full scorer import closure and both frozen
inputs (`CERTIFY.json` and the exact MATH15 result used by the checker).

Amendment16 cannot run with a missing MATH15 frozen input. The reproduction
pipeline first recomputes and matches MATH15, then installs that same result as
the checker's frozen input. It never silently substitutes the historical CPU
result or a policy chosen using evaluation labels.

The source snapshot insulates this record from subsequent source edits. See
[SCORING_ENVIRONMENT.md](SCORING_ENVIRONMENT.md) for the distinct parent and
isolated generated-checker dependency contexts; parent PYTHONPATH does not
control the workers. Full replay checks both before evaluation. Runtime
versions are in `SCORING_RUNTIME.json`. Math grading uses math-verify 0.8.0 with
the retained timeout behavior; comparison timeout diagnostics are preserved in
the logs. A cross-platform or different numerical-library run is required to
match the full JSON values, including fitted floating-point parameters, before
it may claim exact replay. No such universal numerical-equivalence claim is
made by this single-environment receipt.

Retained symbolic-grading diagnostics:

| Original report log | `Timeout during comparison` messages |
|---|---:|
| `MATH_AMEND15.log` | 4 |
| `CHECKER_AMEND16.log` | 3 |
| `STACK_AMEND19.log` | 4 |
| `FROZEN_HOLDOUT.log` | 4 |

These are diagnostic message counts, not counts of distinct affected questions
or model-judge exceptions. The bounded comparison behavior is part of the
retained evaluator and has not been silently replaced after seeing results.

## Reproduction

```sh
# Standard-library checks; no model, numerical dependencies, or network needed.
python out/value/hf-completion/reproduce_scoring.py --verify-only
# Exact recorded evaluator versions; installs no model weights.
# Recreate the parent/isolated-worker dependency split in SCORING_ENVIRONMENT.md.
python out/value/hf-completion/reproduce_scoring.py --check-runtime
# Runs only archived scorers against retained observations.
python out/value/hf-completion/reproduce_scoring.py
```

`SCORING_VERIFICATION.json` records the checks actually executed: complete
raw/source/output verification, both runtime contexts, 14 negative integrity
controls, and equality between the full-run GSM rows and the independently
replayed GSM bundles. Both GSM bundles reran all four of their analyses and
matched every saved JSON value. The four complete campaign reports were
computed once; a redundant second full campaign replay was not executed.

Solution-token counts exclude prompt prefill, padding, confidence computation,
checker CPU time, full GPU execution and billed dollars. Saved collection
counts and separately reconciled budget receipts are not interchangeable.
No state-of-the-art, full-cost Pareto, or universal no-regression claim is
established by these results.
