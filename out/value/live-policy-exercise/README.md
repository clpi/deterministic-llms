# Persisted policy revisions over the retained MATH metric table

This integration exercise uses the existing125-question calibration domain of
19 choices for each of7 subjects:893,871,739 combinations. It generates no model
outputs and makes no new accuracy measurement.

| Operation | Reused stages | New pair expansions | Current result |
|---|---:|---:|---|
| Initial complete optimization |0|6,289|Closed finite optimum|
| Change only the aggregate token query |7|0|Closed finite optimum for new query|
| Interrupt a group-three edit before new expansion |3|0|Unresolved; no stale selection|
| Resume the edit |3|5,890|Same selected vector as a full recomputation|
| Explicitly restore the original revision |7|0|Original selected vector restored|

The one-token table edit is explicitly synthetic; it tests dependency
invalidation and does not replace the observed calibration measurements.
Every stage was reloaded through a new controller and independently reverified.
Zero new search expansions does not mean zero verification work: the checker
still validates all certificate stages.

The compressed store retains exact context database and immutable revision
bytes. Audit and replay them without running inference:

```sh
python harness/demo_live_policy.py --audit out/value/live-policy-exercise
```

Regenerate into a fresh destination:

```sh
python harness/demo_live_policy.py --outdir /tmp/prlm-policy-exercise
```
