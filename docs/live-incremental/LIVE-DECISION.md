# Recorded joint decisions and observed execution

[`live_decision.py`](../../harness/live_decision.py) closes the execution boundary
between the [joint optimizer](JOINT-DECISION.md), exact context packets, PRLM's
existing `LM.generate` arguments, the [Actuator](REACTIVE-EXECUTION.md), and the
original observation-contingent policy. It introduces no second history,
resource store, model owner, clock, authority service or policy evaluator.

The durable object is a **recorded choice**. Its immutable contract contains the
checked joint selection, full current frontier, mixture geometry when relevant,
exact supplied draw, selected original pure-policy witness tree, context packet,
route contracts and authority evidence. Its mutable part contains the observed
path, lifecycle state and outcome records. Both are ordinary facts in the same
Runtime and Journal used by context, policy and resource accounting.

## Selection and execution share one contract

`Session.admit` accepts only a current complete `Joint.solve` result. For pure
mode it records the selected witness. For mixture mode it records either one
exact rational value in `[0,1)` or one integer in the optimizer's declared
uniform domain. It checks that the chosen witness is precisely the member
selected by that observation, with the original probability and interval.
Reusing a choice identity with a new event cannot draw again. Reusing an event
identity with different bytes is a conflict. An exact retry returns the original
historical result.

Recording a supplied draw does not establish that its source was uniform or
unbiased. Expected mixture bounds are conditional on that declared randomization
premise. A sampled member can individually exceed an expected-metric bound.
Modeled hard resources and the Actuator's actual resource limits remain enforced.
Later cancellations, retries or choosing to execute only certain sampled
members change the realized distribution. Such conditional selection does not
automatically inherit the original mixture's expected bound; the sampling and
execution protocol must support the distribution premise being claimed.

The generated guard is bound to its exact registered interpreter and immutable
contract digest. Every source root must have its expected interpreter, and live
evidence must still match the checked source. A fact containing the same JSON
value cannot replace a derived source. Changes to an unselected alternative,
objective, distribution, context, authority, route or model invalidate the old
choice. Reasserting equal source data also changes its evidence generation.
Unrelated Journal updates do not invalidate it.

`Reader.evidence(key)` supports these checks without exposing an untracked
snapshot or revision. Its result contains only node identity, value, definition,
definition generation, dependencies and evidence identity. Absence is tracked.

## Lifecycle and atomic publication

| Operation | Admitted transition | Resource behavior |
|---|---|---|
| `admit` | New identity → ready, or terminal for a terminal witness | No reservation or effect |
| `prepare` | Ready → prepared | Generation ceiling, every explicitly bound modeled reservation, and choice update share one Journal CAS |
| `claim` | Prepared intent → claimed intent | Current guard is rechecked; one stable intent and dispatch fence |
| `cancel` | Undispatched prepared → aborted | Releases reserve and records abort in the same CAS |
| `settle(uncertain)` | Claimed → uncertain | Full reserve remains held; no semantic advancement |
| Known outcome with current interpretation | Prepared/uncertain choice → original child or terminal | Actual cost and observed path advance share one CAS |
| Known outcome without a justified continuation | Prepared/uncertain choice → reconciliation-needed | Actual cost is still recorded in the same CAS; no invented child |

`Session.prepare` uses the existing generation-argument model/tokenizer preflight
and the same Actuator reservation protocol. Preflight verifies the model's exact
`inputs` and the complete prompt encoding. Preparation reserves at least the
generation ceiling under the captured head lease, together with every bound
modeled resource. An edit during encoding causes a conflict and publishes
neither the prepared cursor nor a hold. The guard binds a stable intent identity
for its current choice and observed path, preventing a differently named intent
from dispatching that same selected step.

The Actuator's optional `admission` mapping is the narrow atomic composition
seam. It is part of canonical idempotency bytes, is published with the existing
effect accounting, and cannot overwrite any configured Actuator namespace.
Original calls without this mapping retain their request and response shapes.
An exact historical retry is resolved before checking present namespace ownership:
it returns its original result and performs no write. Changed admission bytes
still conflict, and a new operation cannot write a namespace that has since
become an Actuator's property.

The local claim is a driver request. A real remote driver must enforce its
dispatch ID/fence and provide the observed outcome and model identity. This
module makes no remote call and does not authenticate those external assertions.

## Continuation means the originally selected child

The original optimizer query remains the source of the decision. The live
`path` is the cursor through the selected original witness. Each observation
resolves an existing `(node, policy)` continuation from that tree. The code never
solves the child under the original unconditional expected limit.

The current Session reuses its chosen exact context packet throughout that
selected rollout. Observations advance the policy cursor; they do not rewrite
the prompt. A new prompt, model or context needs a new qualified choice. A model
that requires observation-specific prompts must declare and qualify those
requests before this execution contract can represent them.

For example, suppose the first action reaches a branch with probability `1/2`.
The cheap child has loss `10`, so the original root has expected loss `5` and
satisfies a bound of `5`. Applying `loss ≤ 5` afresh at that child would select a
different, more expensive action. The recorded choice follows its cheap child.
This is the behavior already promised by the root witness.

All original optimizer evidence remains pinned during the rollout. A changed
root or model causes reconciliation instead of silently switching the child.
This is deliberately strict: a new optimization with changed premises must be
admitted under a new choice identity. No automatic policy repair is claimed.

Known completed work is accounted for even when the observed branch is unmapped,
the source model was revised or malformed, the model identity differs, or the
generation guard is no longer interpretable. The record enters
`reconciliation-needed`, preserving its prior path and actual charge. Unknown
completion is different: it retains liability until a known outcome is supplied.
An actual overrun is recorded and blocks further dispatch according to existing
Actuator accounting. Exact duplicate outcomes return their historical result;
different events cannot settle an already completed step again.

## Observed resource settlement and version migration

Version-2 contingent outcomes can declare `actual_consume`, releasing unused
reservation before their selected continuation. Recorded execution requires an
explicit `resource_bindings` map for every resource whose declared consumption
can differ from its action reservation. For example, admission can bind the
model's `budget` coordinate to the Actuator's `work` coordinate:

```python
session.admit("choose-1", "choice-1", "joint", plan, routes=routes,
              resource_bindings={"budget": "work", "calls": "calls"})
```

Bindings must name modeled and configured execution resources, and distinct
modeled coordinates must have distinct execution coordinates. The caller
qualifies the unit correspondence; matching names do not infer it. Fixed
unbound coordinates remain abstract logical budgets. Every mapped action bound
is reserved before dispatch, together with generated tokens. If a modeled bound
maps to the generated-token dimension, it must cover the exact generation
ceiling. Settlement must report all reserved coordinates, and each mapped
observed charge must equal that branch's declared consumption. A mismatch
records the actual work and enters `reconciliation-needed` without advancing
the original path; unknown completion retains the complete reserve.

Retained original children remain available even after another policy dominates
them. They are read from the frontier's revalidated witness inventory. This does
not allow a partial frontier to masquerade as a complete admission certificate.

The recorded choice and contract schemas are now `prlm.live-decision.v2` and
`prlm.recorded-decision-contract.v2`; the generation guard interpreter is version
`2`. Existing version-1 records require explicit reconstruction and qualified
readmission under a new choice identity. They are not silently relabeled.

`Joint.prepare()` synchronizes version-2 reachable definitions without choosing
a policy. `Joint.solve()` performs that preparation before capturing its cut.
Durable structural model/query edits must include `Joint.prepare()` in the same
Journal transaction. A plan generated from an unjournaled preparation cannot be
admitted against the old durable head. Replay and a fresh Journal restart must
recover the same prepared definitions and original continuation.

## Minimal driver flow

Register `live_decision.install` together with the context, contingent, mixture,
joint and generation operations before creating the Journal. Configure the
Actuator resource pool, solve the joint view at the current checkout, and then:

```python
session = live_decision.Session(journal, "live")
session.admit("choose-1", "choice-1", "joint", plan,
              routes={"fast": "route/fast", "careful": "route/careful"},
              guards=["execution-permitted"], draw_index=observed_integer)
session.prepare("prepare-1", "choice-1", lm=lm)
claim = session.claim("claim-1", "choice-1", worker="driver")
receipt, arguments = live_generation.generation_arguments(
    journal.checkout("live"), session.guard_key("choice-1"), lm)
result = lm.generate(**arguments)
session.settle("complete-1", "choice-1", intent_id=claim["intent_id"],
               worker="driver", fence=claim["fence"], status="completed",
               observation={"tokens": result[0][0]}, outcome="completion",
               actual={"generated_tokens": len(result[0][0])}, model=lm.inputs)
```

This snippet illustrates the local protocol. It does not make a remote effect
transactional with SQLite. The host owns admission and namespaces; schema tags,
hashes, ordinary facts and Python object types are not capabilities against an
untrusted in-process writer.

## Executable evidence

The runnable [end-to-end example](../../harness/joint_decision_examples.py) writes
[its captured result](../../results/joint-decision/execution-example.json):

```sh
python harness/joint_decision_examples.py --out results/joint-decision/execution-example.json
```

It records rational draw `3/10` from a mixture containing the cheap continuation
with weight `3/5` and the costly continuation with weight `2/5`. Expected fixture
loss is `6`; the chosen member's loss is `10`. After observing the first action,
the live cursor keeps `cheap`, while a fresh child solve under the old bound
would choose `costly`. The real generation batching interface is called for the
two selected steps and a separate late-completion scenario. That scenario first
holds four tokens of uncertain liability, then records the late actual charge
and reconciliation after the context source changes. The result includes source
hashes, current lifecycle/accounting states, shared publication generations,
replay equality and the Journal storage audit.

Run `python harness/test_live_decision.py -v`. The deterministic fixture calls
the real `gpu_gen.LM.generate` batching method with an injected `_batch`, downloads
no model and makes no provider call. Tests cover exact integer/rational/pure
selection, expected versus hard limits, source substitution, revocation and
encoding races, originally selected continuation preservation, uncertain and
unmapped outcomes, revised model interpretation, abort, accounting overrun,
atomic failure, exact retries, replay and cold evaluation. Fixture loss/cost
values are declared model values, not measured language-model quality.

`python harness/test_joint_runtime_convergence.py -v` exercises the cross-version
boundaries: newly reachable successors and durable replay, missing evidence,
retained dominated children, explicit resource bindings, exact retries,
observed mismatches/overruns, uncertain liability, generation ceilings, and the
detached value returned by atomic admission validation.
