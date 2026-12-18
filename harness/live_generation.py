"""Bind compiled context and a contingent policy to PRLM generation arguments.

This is an ordinary derived action guard in the existing Runtime. The existing
Actuator can reserve, claim and settle it. It owns no model, authority, history,
resource pool or remote driver. Host admission/namespace ownership is trusted.
No function here calls a model or provider; generation_arguments returns the
exact keyword arguments consumed by gpu_gen.LM.generate.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import context_compiler as X
import contingent_frontier as F
import incremental_runtime as R

OP = "prlm.live-generation-guard"
VERSION = "1"
SCHEMA = "prlm.live-generation.v1"
ROUTE_SCHEMA = "prlm.live-generation-route.v1"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise R.ContractError(message)


def _generation_shape(mode, seed, max_new, stops):
    require(mode in ("greedy", "sample"), "unsupported generation mode")
    require((mode == "greedy" and seed is None) or
            (mode == "sample" and type(seed) is int and seed >= 0), "invalid generation seed")
    require(type(max_new) is int and max_new > 0, "positive exact generation ceiling required")
    require(type(stops) is list and all(type(s) is str and s for s in stops), "exact stop-string list required")


def route_contract(route, policy_action, *, model, tokenizer, max_new, mode="greedy", seed=None, stops=()):
    """Declare the modeling premise connecting a policy action to an invocation.

    This binds bytes/identities; the caller must qualify the action's predicted
    outcomes separately. Replacing its model or policy action requires a new
    admitted contract. It neither authenticates a writer nor grants execution.
    """
    require(type(stops) in (list, tuple), "finite stop-string sequence required")
    record = {"schema": ROUTE_SCHEMA, "route": route, "policy_action": policy_action,
              "model": model, "tokenizer": tokenizer, "mode": mode, "seed": seed,
              "max_new": max_new, "stops": list(stops)}
    return _route(record)


def _route(value):
    fields = {"schema", "route", "policy_action", "model", "tokenizer", "mode", "seed", "max_new", "stops"}
    require(type(value) is dict and set(value) == fields and value["schema"] == ROUTE_SCHEMA,
            "exact route-to-invocation contract required")
    R._label(value["route"])
    require(type(value["policy_action"]) is dict and type(value["model"]) is dict and bool(value["model"]),
            "route requires a policy action and exact model identity")
    require(type(value["tokenizer"]) is dict and set(value["tokenizer"]) == {"id", "version"},
            "route requires tokenizer identity")
    R._label(value["tokenizer"]["id"]); R._label(value["tokenizer"]["version"])
    _generation_shape(value["mode"], value["seed"], value["max_new"], value["stops"])
    return R.clone(value)


def _guard(reader, params):
    fields = {"interpreter", "selection_key", "context_selected", "context_request_sha256", "context_policy_key",
              "context_policy", "context_preference_key", "context_preference", "frontier_key",
              "policy_id", "route", "route_contract_key", "route_action_key", "mode", "seed", "max_new", "stops", "guards"}
    require(type(params) is dict and set(params) == fields, "exact generation binding required")
    require(params["interpreter"] == {"op": OP, "version": VERSION, "source_sha256": SOURCE_SHA256},
            "generation interpreter changed; explicitly rebind")
    _generation_shape(params["mode"], params["seed"], params["max_new"], params["stops"])
    for key in ("selection_key", "context_policy_key", "context_preference_key", "frontier_key",
                "route_contract_key", "route_action_key", "route", "policy_id", "context_selected"):
        R._label(params[key])
    require(type(params["guards"]) is list and all(type(k) is str and k for k in params["guards"])
            and len(set(params["guards"])) == len(params["guards"]), "distinct generation guards required")
    denied, unknown = [], []
    for key in params["guards"]:
        value = reader.get(key) if reader.exists(key) else None
        require(value is None or type(value) is bool, "generation authority guard must be Boolean or null")
        if value is False:
            denied.append("authority-denied:" + key)
        elif value is None:
            unknown.append("authority-unknown:" + key)
    spec = reader.get(params["context_policy_key"])
    pref = reader.get(params["context_preference_key"])
    if R.canonical(spec) != R.canonical(params["context_policy"]):
        denied.append("context-domain-revised")
    if R.canonical(pref) != R.canonical(params["context_preference"]):
        denied.append("context-preference-revised")
    context = reader.get(params["selection_key"])
    require(type(context) is dict and context.get("status") in ("exact", "partial", "unknown", "infeasible"),
            "bound context selection returned an invalid result")
    if context["status"] == "infeasible":
        denied.append("context-ineligible")
    elif context["status"] != "exact":
        unknown.append("context-incomplete")
    payload = context.get("payload")
    contract = reader.get(params["route_contract_key"]) if reader.exists(params["route_contract_key"]) else None
    if contract is None:
        unknown.append("route-contract-missing")
    else:
        contract = _route(contract)
        actual_action = reader.get(params["route_action_key"])
        if R.canonical(actual_action) != R.canonical(contract["policy_action"]):
            denied.append("policy-action-contract-revised")
        if any(R.canonical(contract[k]) != R.canonical(params[k])
               for k in ("route", "mode", "seed", "max_new", "stops")):
            denied.append("generation-route-contract-revised")
    if context["status"] == "exact":
        if context["selected"] != params["context_selected"]:
            denied.append("context-choice-revised")
        require(type(payload) is dict and payload.get("schema") == X.SCHEMA,
                "eligible context lacks its compiled packet")
        if payload["request_sha256"] != params["context_request_sha256"]:
            denied.append("context-request-revised")
        if params["max_new"] > payload["output_reserve"]:
            denied.append("output-reservation-reduced")
        if contract is not None and any(R.canonical(contract[k]) != R.canonical(payload[k])
                                        for k in ("model", "tokenizer")):
            denied.append("route-model-or-tokenizer-revised")
    policy = reader.get(params["frontier_key"])
    require(type(policy) is dict and policy.get("status") in ("exact", "partial", "unknown", "infeasible"),
            "bound frontier returned an invalid result")
    if policy["status"] == "infeasible":
        denied.append("policy-infeasible")
    elif policy["status"] != "exact":
        unknown.append("policy-incomplete")
    if policy["selected_policy"] != params["policy_id"] or policy["selected"] != params["route"]:
        denied.append("policy-choice-revised")
    status = "deny" if denied else "unknown" if unknown else "allow"
    action = None
    if status == "allow":
        action = {"schema": SCHEMA, "operation": "generate", "route": params["route"],
                  "policy_id": params["policy_id"], "model": payload["model"],
                  "context_request_sha256": payload["request_sha256"], "prompt": payload["prompt"],
                  "input_ids": payload["input_ids"], "mode": params["mode"], "seed": params["seed"],
                  "max_new": params["max_new"], "stops": params["stops"]}
    return {"status": status, "action": action, "reasons": denied + unknown,
            "scope": "current compiled input and exact finite policy; local guard, provider enforcement external"}


def install(registry):
    return registry.register(OP, VERSION, _guard)


def bind_generation(runtime, node_id, compiler, context, frontier, plan, lm, *, route_contract_key,
                    mode="greedy", seed=None, max_new=None, stops=(), guards=()):
    """Freeze one reviewed request as a derived guard at a coherent current cut.

    Domain/preference revisions require explicit rebinding; premise changes are
    interpreted live. The selected packet and policy must both have complete
    finite-domain certificates. Defining a guard does not confer authority.
    """
    require(type(compiler) is X.Compiler and compiler.runtime is runtime,
            "context compiler must share the binding Runtime")
    require(type(frontier) is F.Frontier and frontier.runtime is runtime,
            "contingent frontier must share the binding Runtime")
    cut, revision = runtime.snapshot_sha256, runtime.revision
    compiler.generation_item(context, lm, mode=mode, seed=seed, max_new=max_new)
    packet = compiler.packet(context)
    require(packet["finite_domain_optimum_established"], "complete context selection required for binding")
    frontier.validate_current(plan)
    chosen = plan["root"]["value"]
    require(chosen["status"] == "exact" and chosen["selected"] is not None,
            "complete actionable contingent policy required for binding")
    require(type(stops) in (list, tuple) and all(type(s) is str and s for s in stops),
            "finite nonempty stop strings required")
    require(type(guards) in (list, tuple) and all(type(s) is str and s for s in guards)
            and len(set(guards)) == len(guards), "distinct authority-guard identities required")
    policy_key = compiler.controller._key("spec")
    preference_key = compiler.controller._key("preference")
    params = {"interpreter": {"op": OP, "version": VERSION, "source_sha256": SOURCE_SHA256},
              "selection_key": compiler.selection_key, "context_selected": context["selected"],
              "context_request_sha256": packet["request_sha256"],
              "context_policy_key": policy_key, "context_policy": runtime.demand(policy_key).value,
              "context_preference_key": preference_key,
              "context_preference": runtime.demand(preference_key).value,
              "frontier_key": frontier.root_key, "policy_id": chosen["selected_policy"],
              "route": chosen["selected"], "mode": mode, "seed": seed,
              "route_contract_key": R._label(route_contract_key),
              "route_action_key": frontier.planner.action_key(chosen["selected"]),
              "max_new": packet["output_reserve"] if max_new is None else max_new,
              "stops": list(stops), "guards": list(guards)}
    if runtime.snapshot_sha256 != cut:
        raise R.RevisionConflict("context changed while binding generation")
    # Validate imported contracts and resulting eligibility before mutation.
    staged = runtime.fork()
    staged.update(definitions={node_id: R.Definition(OP, VERSION, params)})
    require(staged.demand(node_id).value["status"] == "allow", "generation binding is not currently eligible")
    runtime.update(definitions={node_id: R.Definition(OP, VERSION, params)}, expected_revision=revision)
    return runtime.demand(node_id)


def generation_arguments(runtime, node_id, lm):
    """Return (current guard receipt, exact LM.generate kwargs), without dispatch.

    An Actuator claim and a real driver are still required for an external effect.
    A caller must reserve the returned max_new in generated-token units and pass
    these arguments unchanged. The provider owns actual limit enforcement.
    """
    cut = runtime.snapshot_sha256
    receipt = runtime.demand(node_id)
    require(receipt.definition is not None, "generation requires a derived guard")
    definition = R.Definition.from_record(json.loads(receipt.definition))
    # The recorded joint-decision guard is a second checked interpretation of
    # the same exact generation action. A matching generic payload is not one.
    import live_decision as D
    require((definition.op, definition.version) in ((OP, VERSION), (D.OP, D.VERSION)),
            "generation guard has a different interpreter")
    value = receipt.value
    require(value["status"] == "allow", "current generation guard does not allow dispatch")
    action = value["action"]
    require(R.canonical(getattr(lm, "inputs", None)) == R.canonical(action["model"]),
            "model identity changed after binding")
    require(callable(getattr(lm, "encode", None)), "model encoder required")
    ids = lm.encode(action["prompt"])
    require(R.canonical(getattr(lm, "inputs", None)) == R.canonical(action["model"]),
            "model identity changed during encoding")
    require(type(ids) is list and all(type(t) is int and t >= 0 for t in ids)
            and ids == action["input_ids"], "model tokenization changed after binding")
    if runtime.snapshot_sha256 != cut:
        raise R.RevisionConflict("context changed during final generation validation")
    return receipt, {"items": [(list(ids), action["mode"], action["seed"])],
                     "stops": list(action["stops"]), "max_new": action["max_new"], "batch": 1}


def prepare_current_generation(actuator, event_id, intent_id, *, decision_id, lm,
                               token_resource="generated_tokens", expires_at=None,
                               expected_head=None, admission=None):
    """Prepare a currently valid invocation with its exact output-token ceiling.

    This convenience path always performs fresh model/context preflight before
    delegating to Actuator.prepare. Historical idempotent result lookup remains
    the generic Actuator API. The resource unit must mean generated tokens;
    input-token, monetary and other provider charges need separate contracts.
    """
    from reactive_execution import Actuator
    require(type(actuator) is Actuator, "existing local Actuator required")
    R._label(token_resource)
    head = actuator.journal.head(actuator.branch)
    runtime = actuator.journal.checkout(actuator.branch)
    if runtime.snapshot_sha256 != head.state_id:
        raise R.RevisionConflict("branch advanced during generation preflight")
    if expected_head is not None and head.event_id != expected_head:
        from incremental_journal import Conflict
        raise Conflict("generation expected a different branch head")
    receipt, args = generation_arguments(runtime, decision_id, lm)
    return actuator.prepare(event_id, intent_id, action=receipt.value["action"], decision_id=decision_id,
        reservation={token_resource: args["max_new"]}, expires_at=expires_at, expected_head=head.event_id,
        admission=admission)
