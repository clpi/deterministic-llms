# Nemotron MATH-500: completed primary run

The retained Hugging Face run scored **454/500 (90.8%)** using the frozen
8192-token greedy configuration of `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`
at revision `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`.
All 500 declared problem identities are present. Fifteen outputs reached the
limit without a final answer and remain in the denominator; the judge reported
zero exceptions. This is model capability on an already reused benchmark.

The generator ran at source `7b0649f6335c6134854c318f7598ef89f8cbadaf`.
`PROVIDER.json` records the completed original job; `BUNDLE.json` hashes every
byte of the original worker outputs, input dataset and immutable scorer.
The raw data are in the multipart xz archive. `REPRODUCTION.json` records an
independent extraction and exact rescoring with the archived source.

## Cost and deterministic replay

Generation returned 579,752 output tokens and 57,835 prompt tokens over 16
batches. Recorded batch generation took 1,880.758 seconds, separately from
65.124 seconds of model loading. These timings are recorded observations;
they are not end-to-end provider billing or general throughput guarantees.

The four predeclared smoke/primary overlaps compare batch size 4 with 32.
**None of the four token sequences matched exactly**, while all four final
answers were mathematically equivalent. Global batch-invariant generation is
therefore not established. The deterministic policy and replay layer must
bind the exact observed model/runtime/batch evidence.

## Reproduce without inference

Install the package versions used by the pinned grader, including
`math-verify==0.8.0`, then choose a new extraction directory:

```sh
python harness/nemotron_evidence.py reproduce \
  out/value/nemotron-primary-v1 /tmp/prlm-nemotron-primary-reproduction
```

This verifies the archive and regrades the original 500 outputs. It launches
no model and makes no paid service call. `REPORT.json` contains the exact scope,
source, model, data, accounting, control and grading identities.
