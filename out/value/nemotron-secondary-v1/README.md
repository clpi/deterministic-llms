# Nemotron: fixed 100-question sampled comparison

The separately generated sampled cohort scored **90/100** on the fixed
indices divisible by five. The greedy primary run also scored **90/100**
on these same questions: 85 both correct, five greedy-only, five sampled-only,
and five neither correct. Sampling provides no observed net accuracy gain
on this comparison; no decoding rule was selected using these outcomes.
One sampled output was truncated and had no final answer. All 100 examples
remain in the denominator, and the judge reported zero exceptions.

`PAIRED.json` retains the exact matched question population and comparisons.
`PROVIDER.json`, `PROVENANCE.json` and the multipart archive retain the original
worker, frozen source, model and dataset identities. `REPRODUCTION.json`
records exact independent rescoring from the bundled immutable source.
The model and generation source match the primary cohort; these are distinct
provider runs. Generated output was 112,994 tokens, with 11,341 prompt tokens.

```sh
python harness/nemotron_evidence.py reproduce \
  out/value/nemotron-secondary-v1 /tmp/prlm-nemotron-secondary-reproduction
```

Use a new destination and the pinned mathematical scoring dependencies.
The run is a separate reused-benchmark capability result, not a fresh external
benchmark or a state-of-the-art claim. No new inference is performed by replay.
