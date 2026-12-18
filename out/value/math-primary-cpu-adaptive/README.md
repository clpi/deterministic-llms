# Recovered adaptive MATH evidence

The original 12,000 decision records are preserved byte-for-byte. An unexpected workspace reset removed unpublished runtime source and aggregate reports; the runtime and independent auditor were reconstructed from the frozen contract and retained events. `RECOVERY.json` preserves historical source/fit/report identities and explicitly distinguishes newly reconstructed files.

All 12,000 decisions, 107,476 events and 2,688 winner-invariance certificates passed a fresh audit. The rebuilt runtime returns identical answers, action sequences, costs, and stopping reasons on every archived trace. DEV-only refitting reproduces original votes to maximum absolute difference 8.88e-16. No model was generated or paid job launched during recovery.

## Reused evaluation population

Original odd 250 indices; all previously examined. The even 250 fit population and previously examined final 125 subset are reported separately in REPORT.json. Policy selection remains null.

|Policy|Correct/250|Accepted|Mean generated tokens|
|---|---:|---:|---:|
|b1024-interleave-confidence|131|243|600.132|
|b1024-interleave-signed|74|109|603.940|
|b1024-information-confidence|128|243|595.392|
|b1024-information-signed|72|107|600.328|
|b2048-interleave-confidence|138|250|1322.064|
|b2048-interleave-signed|70|123|1353.596|
|b2048-information-confidence|134|250|1298.052|
|b2048-information-signed|74|126|1342.452|
|b4096-interleave-confidence|148|250|1793.780|
|b4096-interleave-signed|75|132|1845.328|
|b4096-information-confidence|148|250|1775.884|
|b4096-information-signed|75|131|1844.240|

At 4096 tokens, the information/confidence policy and fixed interleaving both obtain 148/250. Their mean costs are 1775.884 and 1793.780 generated solution tokens. The original descriptive F1@16 baseline obtains148/250 at 1934.096 mean tokens, so the adaptive route uses 8.18% fewer modeled solution tokens at the same aggregate accuracy. This is not a fresh generalization or matched wall-clock/billing result. Lower-budget information routing loses 3–4 correct answers relative to interleaving; signed weighting performs substantially worse. All controls and negative results are retained.

Cost excludes prompt/prefill, confidence computation, program execution, symbolic comparison, fitting, and historical collection. Winner invariance does not certify correctness.

## Verify

```sh
PYTHONPATH=/path/to/math-verify-0.8.0-dependencies python harness/verify_adaptive_math.py out/value/math-primary-cpu-adaptive
python -m unittest discover -s harness -p test_adaptive_math.py
python -m unittest discover -s harness -p test_verify_adaptive_math.py
```

The auditor checks the exact historical archive, full frozen policy inventory, raw observed inputs, incremental equivalence keys, route choices, reservations, weights, earliest terminal guards, certificate fields, and all stored metrics/paired counts. Add `--score` to independently rejudge the preserved predictions using math-verify 0.8.0. Runtime functions `fit_dev`, `replay_actions`, and `decide` in harness/adaptive_math.py remain usable with the shared Action/Observation interface.

Four verified xz parts preserve the exact compressed and uncompressed historical bytes; harness/adaptive_archive.py can verify or rehydrate them with only Python standard libraries.
