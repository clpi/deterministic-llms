# Execute a frozen cascade route

`frozen_cascade.FrozenCascade` loads a completed cascade analysis, runs its full
independent receipt and finite-certificate audit, and resolves one explicit DEV
query to the unchanged `hybrid_solver` family. It fits no new policy and never
chooses the best TEST result.

```python
from frozen_cascade import FrozenCascade

route = FrozenCascade("out/value/math-gpu-cascade", "match-strong-calibration")
policy = route.policy_for("Algebra")
result = route.decide("Algebra", small_actions, strong_action)
print(result["decision"]["answer"])
print(result["decision"]["consumed_cost"])
```

The other explicit query IDs are `eighty-percent-tokens` and
`ninety-percent-tokens`. A partial search, infeasible query, unknown subject,
changed source, or tampered artifact is rejected. There is no default subject
or automatically substituted policy.

The caller supplies lazy `selective_policy.Action` callbacks. Small actions have
the declared 512-token bounds; the strong action has its 8192-token bound. The
unchanged shared engine controls admission, acceptance, fallback reservation,
and charging. A route that never uses one stage does not inspect or execute it.
The caller is responsible for backend/model, prompting, sample order, and answer
equivalence contracts. Merely using this bridge does not establish equivalence
between a new adapter and the retained benchmark experiment.

The execution receipt binds the exact selection, certificate, domain, manifest,
query, subject, and per-question budget, and retains the shared engine's complete
decision. The finite optimum concerns recorded DEV observations; new answers
carry no mathematical-correctness or future-accuracy guarantee.

## Immutable snapshot behavior

Loading verifies all declared artifact and source bytes before and after the
full audit. Repeated `policy_for` and `decide` calls use the immutable in-memory
policy snapshot and perform no artifact reads. Editing files therefore cannot
silently change a running route. `verify_current()` explicitly rechecks the
original byte identities; `reload()` constructs a separate, fully audited new
snapshot. A reload never mutates the already loaded policy.
