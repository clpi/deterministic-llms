# Completed frozen MATH cascade analysis

The complete GPU Qwen3-1.7B 500-question and Nemotron 500-question cohorts were evaluated through
the predeclared shared `Action`/`Observation` reservation engine. All 38 global
options were evaluated on all 500 questions, with public subject as the only
routing variable. The seven-subject domain contains **38^7 =114,415,582,592**
routes. The exact additive Pareto search expanded 21,470 prefixes and retained
418 frontier vectors; the independent checker confirms complete coverage.

## Frozen decision

Even indices supply DEV 250; odd indices supply TEST 250. Selections and all
query constraints were committed in `SELECTION.json` before TEST grading.

| Query | Frozen DEV result | TEST result |
|---|---|---|
| Match strong-model DEV errors and abstentions, then minimize tokens | Strong-only for all seven subjects | 237/250 correct;7 errors;6 abstentions;258,515 output tokens |
| At most 80% of strong DEV tokens, with no extra abstentions | Infeasible | No route evaluated as a selected policy |
| At most 90% of strong DEV tokens, with no extra abstentions | Infeasible | No route evaluated as a selected policy |

The experiment rejects the hypothesis that one of the declared cheap/strong
subject routes supplies the requested saving at the coverage constraint. It
does not justify tuning a new route against TEST. The finite matching optimum
is useful operationally: the frozen loader executes strong-only directly and
never invokes the small-model callbacks for this selection.

`AUDIT.json` records 19,000 decision receipts,172,857 replayed observations,
304 independently recounted metric options, complete frontier coverage and
three rechecked frozen queries. Stored mathematical judgments and answer
equivalence keys are reused by this audit; they are not independently regraded.

## Execute and audit

```sh
PYTHONPATH=harness python - <<'PYCODE'
from frozen_cascade import FrozenCascade
route = FrozenCascade('out/value/math-gpu-cascade', 'match-strong-calibration')
print(route.policy_for('Algebra'))
# Existing lazy callbacks supply observations; no gold or labels enter decide.
# receipt = route.decide('Algebra', small_actions, strong_action)
PYCODE
python harness/cascade_analysis.py audit out/value/math-gpu-cascade
```

The complete source/raw-input replay command is documented in
[`harness/CASCADE_ANALYSIS.md`](../../../harness/CASCADE_ANALYSIS.md).
The raw datasets are retained in the adjacent Qwen and Nemotron result bundles.
A new replay creates new provenance paths/timestamps and is a distinct run;
its finite metrics and selections can be compared with the retained result.

The certificate is exact for the observed finite DEV table. It does not prove
future accuracy, universal Pareto optimality, backend equivalence, or total
compute/dollar savings. Output-token sums exclude prefill, grading, confidence
computation, model loading and already incurred collection work. Tokens from
different model implementations are not interchangeable hardware costs.
