# Immutable Nemotron result artifacts

`harness/nemotron_evidence.py` packages only a complete declared primary500 or
sampled secondary100 cohort. A smoke, partial population, mixed source, changed
dataset, or incomplete ledger fails before a capability report is created.
The primary and secondary stay in separate directories.

```sh
PYTHONPATH=/path/to/math-verify-0.8.0-dependencies \
  python harness/nemotron_evidence.py build \
    --worker /retained/nemotron-primary-v1 \
    --snapshot /immutable/source7b \
    --dataset /pinned/math-test.jsonl \
    --provider /retained/provider.json \
    --smoke /retained/nemotron-smoke-v3 \
    --output out/value/nemotron-primary-v1
```

For the secondary, pass its complete worker/provider receipts, omit `--smoke`,
and use `out/value/nemotron-secondary-v1`. The builder validates every worker
row and receipt, verifies grader bytes against the worker's immutable Git
revision, and invokes that grader in a fresh process. It never generates a model
response or launches a job. The standalone grader records mathematical errors
and truncation counts rather than silently dropping failed answers.

The bundle contains the exact transported worker files, the exact pinned grader
source tree, and the pinned input dataset. Its deterministic xz tar archive is
split into1MiB files; `BUNDLE.json` binds every compressed part and every restored
member by length and SHA256. Original source and worker bytes are preserved.
Neither the current evaluator checkout nor network access is needed by the
bundled grading operation.

```sh
PYTHONPATH=/path/to/math-verify-0.8.0-dependencies \
  python harness/nemotron_evidence.py reproduce \
    out/value/nemotron-primary-v1 /new/reproduction-directory
```

Reproduction requires a new destination, rejects archive tampering and path
escape, checks every source file against the worker's source manifest, then
requires exact equality with the retained `SCORE.json`. The convenience launcher
itself uses the current source for archive handling; grading executes only the
restored immutable source snapshot. The mathematical dependency version remains
the declared math-verify0.8.0 and its recorded environment.

`REPORT.json` contains complete population/model/source identities, accuracy,
missing/truncated outputs, prompt and generated tokens, load and batch timings,
and the raw archive identity. Provider metadata is retained separately.
Reservations are not treated as money spent; actual provider charge is left
unknown unless separately established by billing evidence. This report neither
deduces cost from token counts nor equates different models' token costs.

When the primary smoke is supplied, the four predeclared overlapping greedy
questions compare exact prompts, sampling, token sequences, final-answer text,
and symbolic answer equivalence between batch4 and batch32. The report records
the first token divergence when present. Four observed matches or differences
do not establish global batch invariance or a throughput-equivalence result.

Primary500 capability accuracy, the original250-question comparison, and the
sampled100 paired comparison are different populations. The frozen sampled
comparison uses `nemotron_eval.paired_grade` from the same immutable source;
it checks distinct run IDs and identical model/source/protocol pins before
reporting paired greedy-only and sampled-only outcomes. No decoding policy is
selected from that comparison.
