# Compiled context and policy at the PRLM invocation boundary

[`live_generation.py`](../../harness/live_generation.py) connects the context
compiler, contingent frontier and existing local Actuator. Its output is an
ordinary derived action guard. It owns no separate model store, execution
authority, resource ledger or event history.

## Request contract

A bound invocation identifies the complete rendered prompt, exact input token
IDs, model identity, tokenizer/renderer contract, selected contingent policy,
generation mode, seed, stop strings and output-token ceiling. The guard reads
the current context selection and current policy selection through Reader.

The context selection includes every declared alternative. An improved or newly
eligible alternative can invalidate an old winner even while that old candidate
remains individually eligible. An incomplete context or policy selection cannot
produce an allowed invocation through this binding API.

The default binding fixes the current context domain and preference. Revising
either requires an explicit new binding. Ordinary source, evidence and guard
changes are interpreted live. If the selected prompt or policy changes, the old
guard refuses its old action; a new binding creates a new root definition. The
Actuator's existing definition-generation pin prevents an old prepared intent
from silently inheriting the new invocation.

## Route-to-invocation premise

The association between a planner's action and an actual model invocation is an
explicit ordinary fact. Construct one with:

```python
contract = G.route_contract(
    "balanced", runtime.demand(planner.action_key("balanced")).value,
    model=lm.inputs, tokenizer=tokenizer["identity"],
    max_new=512, mode="greedy", seed=None, stops=["END"],
)
runtime.update({"routes/balanced": contract})
```

This fact binds the current policy action record to the exact model, tokenizer,
generation mode/seed, ceiling and stops. The generation guard reads it live and
compares both sides. Replacing an action's predicted outcomes or resource model
requires updating its associated route premise. A changed model cannot be
paired with an unchanged cost/quality model merely by retaining the route name.

The premise is not a statistical qualification of those predictions. Model
calibration, data quality and admission authority remain separately established
facts. Registered interpreters and namespace writers are trusted by this local
reference; the API is not a sandbox against a writer able to replace arbitrary
definitions and authority inputs.

## Bind and inspect a current invocation

Install `G.install(registry)` alongside the context, contingent and frontier
interpreters before constructing a Runtime or Journal. All views must reference
the same Runtime during binding.

```python
context = compiler.solve()
plan = frontier.solve()
G.bind_generation(
    runtime, "assistant/generate", compiler, context, frontier, plan, lm,
    route_contract_key="routes/balanced",
    mode="greedy", max_new=512, stops=["END"],
    guards=["authority/may-infer"],
)
receipt, kwargs = G.generation_arguments(runtime, "assistant/generate", lm)
```

`bind_generation` validates the complete current certificates, checks the actual
LM encoder, stages the new guard in an isolated fork, and admits its definition
only if that guard currently allows the request. Invalid input leaves the live
Runtime unchanged. Imported definition parameters receive explicit type checks.

`generation_arguments` returns the exact `gpu_gen.LM.generate` keyword shape:
`items=[(input_ids, mode, seed)]`, `stops`, `max_new`, and `batch=1`. It makes no
generation call. It checks the LM identity before and after encoding and checks
that the Runtime cut did not change during preflight. Model-object mutation and
graph mutation during an encoder callback therefore refuse the result.

The packet sent to a model contains selected permitted content. Administrative
Controller certificates contain the whole Runtime snapshot and must remain
within the privileged control plane.

## Reservation, claim, execution and settlement

Use the existing Actuator for durable local effects:

```python
G.prepare_current_generation(
    actuator, "prepare-1", "invocation-1",
    decision_id="assistant/generate", lm=lm,
    token_resource="generated_tokens",
)
claim = actuator.claim("claim-1", "invocation-1", worker="worker-1")
receipt, kwargs = G.generation_arguments(
    journal.checkout("live"), "assistant/generate", lm,
)
# A provider driver checks/honors the claim's dispatch identity and fence.
# outputs = lm.generate(**kwargs)
```

`prepare_current_generation` captures a coherent Journal head, validates the
current invocation and actual encoder, and mechanically reserves exactly
`max_new` in the named generated-token resource. It delegates to Actuator.prepare
with that head as the compare-and-swap condition. A three-token capacity cannot
prepare a four-token invocation through this helper.

This helper always performs fresh preflight. Historical idempotent result lookup
remains the generic Actuator API. A driver can use that historical result for
reconciliation; it is not fresh permission to generate again.

The named resource must actually mean generated tokens. Input-token billing,
money, memory occupancy and other charges require their own provider contracts.
The generic Actuator remains capable of other vectors; arbitrary direct callers
are not automatically coupled to this helper's token ceiling. The model/driver
must enforce the admitted generation limit and pass the returned arguments
unchanged.

Final local preflight and a claim cannot make an arbitrary remote provider
atomic with the Journal. Target-supported fencing, cancellation and idempotency
still define remote execution behavior. Uncertain completion retains the
existing reservation until reconciliation.

## Completion changes the live continuation

[`compositional_examples.py`](../../harness/compositional_examples.py) follows a
complete local sequence: full context selection, reservation, permission
revocation, blocked claim, cancellation, rebinding to public-only context, a new
claim, an injected completion through the actual PRLM batching method, and
settlement at its observed token count.

The example then admits both the completion observation and the checked
continuation's state/steps/resources in one Journal commit. The live policy
becomes terminal and its old generation guard becomes denied. Merely inspecting
a continuation would not establish this behavior. Model changes between a
committed choice and an outcome require explicit reconciliation of that
continuation's assumptions before advancing it.

The example makes zero external calls. Its tokenizer, costs and completion are
declared fixtures. It establishes interface and local protocol behavior, not
model accuracy or production inference performance.
