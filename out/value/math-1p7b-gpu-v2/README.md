# Qwen3-1.7B GPU MATH-500: complete original campaign

All **500 original questions and all four 500-row observation phases** are
retained: base samples, checker observations, extra samples, and process-reward
observations. The original generation source is
`96f91c67d8d8ad0fb3221836a8e429a668f51b70`, and Hugging Face job
`6b14d7f55f905d98005e8226` completed with exit zero and a complete declared scope.
`RAW_MANIFEST.json` records its provider metadata and both hashes for each of the
eight original files. The gzip files have mtime zero and recover the original
uncompressed bytes exactly.

[The full campaign validation](../hf-completion/VALIDATION.json) checks the exact
source, model weights, dataset, question IDs, checkpoint reconstruction, phase
links and provider receipt. This primary cohort passes greedy alignment on
1,000/1,000 paths, original-batch replay on 6/6, and single-question replay on
6/6. The campaign's separate Qwen4B secondary cohort fails two single-question
replays; that failure remains visible in the campaign result.

## Original amendment 15 result

The original split uses **250 even-index development questions and 250
odd-index evaluation questions**. The development-selected frozen base is
`F4@16`. The original decoder and all comparisons below are evaluated on the
same 250 odd questions.

| Method | Correct / 250 | Accuracy |
|---|---:|---:|
| Original certified override | 139 | 55.6% |
| Development-selected frozen base F4@16 | 144 | 57.6% |
| Observational best fixed comparator F5@16 | 148 | 59.2% |
| Development-selected 16-sample search | 143 | 57.2% |
| Development-selected 8-sample search | 135 | 54.0% |
| Chain-of-thought greedy | 109 | 43.6% |
| Program greedy | 80 | 32.0% |

The original override produces **3 correct rescues and 8 regressions** relative
to its frozen base. Its primary improvement claim fails. These GPU outcomes
match the historical CPU headline; recovering a completed GPU run does not
turn the decoder's loss into an improvement. The observational best comparator
is reported as a diagnostic and is not promoted through test-set selection.

[MATH_AMEND15.json](../hf-completion/MATH_AMEND15.json) includes the exact
development selections, complete primary and secondary results, all fixed
comparisons, and negative claim decisions. The same generation also feeds the
full checker, nested-stack and frozen-holdout reports in
[the complete scoring bundle](../hf-completion/SCORING_README.md).

## Reproduction

```sh
python out/value/math-1p7b-gpu-v2/verify_raw.py
python out/value/hf-completion/reproduce_scoring.py --verify-only
python out/value/hf-completion/reproduce_scoring.py
```

The final command uses the retained scorer snapshot and recorded numerical and
grading package versions. It recomputes all four complete campaign analyses
without loading a model or making a paid inference request. The checker reads
this campaign's own development-frozen MATH selection, and no earlier CPU or
test-selected replacement is substituted. Solution-token observations do not
establish total inference compute or billed cost. These reused benchmark
results do not establish state-of-the-art or unseen-task superiority.
