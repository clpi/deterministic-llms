# Completed frozen paired escalation analysis

The predeclared 21-policy family fits rescue-minus-regression gates with five
out-of-fold DEV partitions. The full DEV fits and chosen policy IDs are saved
before any TEST grading. The complete source cohorts are the same Qwen 1.7B 500-question
and Nemotron 500-question runs used by the cascade analysis.

The matching query selected `b1024-v3-s1:gain>0` from out-of-fold DEV results.
On the 250 odd-index TEST questions it obtained **236/250 (94.4%)**, compared
with **237/250 (94.8%)** for strong-only: zero repairs and one regression.
It consumed 388,126 summed solution tokens compared with 258,515 for strong-only,
including 139,333 small-model and 248,793 strong-model tokens. It therefore
provides no observed improvement in accuracy or the declared token objective.
Both 80% and 90% token-budget queries were infeasible on DEV.

This gate remains research evidence. The executable frozen cascade selection
uses its own complete finite-family result and resolves to strong-only; it does
not promote this worse gate because a fit exists.

`AUDIT.json` verifies 10,500 gate decisions,2,000 baseline decisions and 115,802
observations. It recomputes all 15 out-of-fold and three full-DEV fits, checks
selection/input hashes and confirms the saved label-barrier event ordering.
It reuses stored mathematical judgments rather than independently regrading
answer semantics.

```sh
PYTHONPATH=harness python - <<'PYCODE'
from pathlib import Path
from paired_escalation import audit
print(audit(Path('out/value/math-gpu-paired')))
PYCODE
```

The frozen family and original full-cohort replay command are documented in
[`tasks/PAIRED_ESCALATION.md`](../../../tasks/PAIRED_ESCALATION.md).
Training/evaluation observations are retained as separate bounded archives.
The benchmark is reused. Scores are not calibrated probabilities, and neither
generalization nor state of the art is established. Accepted consensus features
are largely constant in this family; cost and subject provide most variation.
