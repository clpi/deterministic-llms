"""Recorded joint choices, exact generation and observed contingent execution.

The choice, cursor, observations and effect accounting are ordinary facts in one
Journal. A supplied draw is recorded once; this module neither generates nor
authenticates randomness. A continuation follows the original selected pure
witness, never a newly optimized child under an unconditional expected limit.
All interpreter/source evidence is pinned. Changed premises require a new
reviewed choice; already incurred work is nevertheless settled atomically.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
from pathlib import Path

import contingent_frontier as F
import contingent_policy as C
import incremental_policy as P
import incremental_runtime as R
import joint_decision as J
import live_generation as G
from incremental_journal import Conflict
from reactive_execution import Actuator, Refused

SCHEMA = "prlm.live-decision.v2"
CONTRACT_SCHEMA = "prlm.recorded-decision-contract.v2"
OP = "prlm.recorded-decision-generation"
VERSION = "2"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _require(condition, message):
    if not condition:
        raise R.ContractError(message)


def _digest(value):
    return hashlib.sha256(R.canonical(value).encode()).hexdigest()


def _key(namespace, kind, identity):
    return R.canonical(namespace) + "/" + kind + "/" + R.canonical(identity)


def _same(left, right):
    return R.canonical(left) == R.canonical(right)


def _fields(value, names, message):
    _require(type(value) is dict and set(value) == set(names.split()), message)


def _receipt(record):
    return R.Receipt.from_record(record)


def _original(nodes, namespace, node, policy_id):
    _require(node in nodes, "chosen continuation node is absent")
    receipt = _receipt(nodes[node])
    value = receipt.value
    _require(type(value) is dict and {"state", "steps", "resources", "policies"} <= set(value),
             "malformed original contingent node")
    params = {"namespace": namespace, **{k: value[k] for k in ("state", "steps", "resources")}}
    _require(receipt.node_id == node == F.value_key(namespace, value["state"], value["steps"], value["resources"])
             and receipt.definition == R.Definition(F.VALUE_OP, F.VERSION, params).identity,
             "chosen continuation is not the registered source interpreter")
    # Revalidated parent witnesses can still refer to an original child that
    # a newer alternative dominates. Such children remain explicitly retained
    # by the version-2 frontier and must not be replaced by local optimization.
    policy = F._available(value).get(policy_id)
    _require(policy is not None, "original selected pure-policy witness is absent")
    return policy


def _cursor(contract, path):
    _require(type(path) is list and all(type(x) is str and x for x in path), "finite observed continuation path required")
    source = contract["chosen"]["source"]
    node, policy_id = source["node"], source["policy"]
    policy = _original(contract["nodes"], source["namespace"], node, policy_id)
    for observation in path:
        branch = next((b for b in policy["continuations"] if b["observation"] == observation), None)
        _require(branch is not None, "observed path is not in the original selected witness")
        node, policy_id = branch["node"], branch["policy"]
        child = _original(contract["nodes"], source["namespace"], node, policy_id)
        _require(child["steps"] == policy["steps"] - 1, "continuation must consume one modeled step")
        policy = child
    return {"node": node, "policy": R.clone(policy), "step": len(path)}


def _resource_bindings(value, resources):
    _require(type(value) is dict and set(value) <= set(resources)
             and all(type(k) is str and k and type(v) is str and v for k, v in value.items())
             and len(set(value.values())) == len(value),
             "distinct modeled-resource to execution-resource bindings required")
    return R.clone(value)


def _validate_contract(contract):
    _fields(contract, "schema joint_namespace mode origin chosen draw nodes routes guards resource_bindings", "exact recorded decision contract required")
    _require(contract["schema"] == CONTRACT_SCHEMA and contract["mode"] in ("pure", "mixture"),
             "unsupported recorded decision contract")
    namespace = R._label(contract["joint_namespace"])
    origin = contract["origin"]
    _fields(origin, "root frontier geometry", "exact optimizer origin required")
    root, frontier = _receipt(origin["root"]), _receipt(origin["frontier"])
    root_op = J.SELECT_OP if contract["mode"] == "pure" else J.MIXTURE_OP
    root_kind = "selection" if contract["mode"] == "pure" else "mixture"
    _require(root.node_id == J._key(namespace, root_kind)
             and root.definition == R.Definition(root_op, J.VERSION, {"namespace": namespace}).identity,
             "recorded choice lacks the exact joint selection interpreter")
    _require(frontier.node_id == J._key(namespace, "frontier")
             and frontier.definition == R.Definition(J.FRONTIER_OP, J.VERSION, {"namespace": namespace}).identity,
             "recorded choice lacks the exact joint frontier interpreter")
    _require(root.value.get("complete") is True and root.value.get("status") == "exact"
             and frontier.value.get("complete") is True, "complete checked joint decision required")
    chosen = contract["chosen"]
    _require(type(chosen) is dict and {"id", "source", "source_policy", "context", "context_ref"} <= set(chosen),
             "exact joint pure witness required")
    candidate = next((p for p in frontier.value["policies"] if p["id"] == chosen["id"]), None)
    _require(candidate is not None and _same(candidate, chosen), "chosen witness is not in the original checked joint frontier")
    draw = contract["draw"]
    if contract["mode"] == "pure":
        _require(origin["geometry"] is None and draw == {"kind": "deterministic"}
                 and root.value["selected_policy"] == chosen["id"], "deterministic choice differs from optimizer selection")
    else:
        geometry = _receipt(origin["geometry"])
        _require(geometry.node_id == J._key(namespace, "geometry")
                 and geometry.definition == R.Definition(J.GEOMETRY_OP, J.VERSION, {"namespace": namespace}).identity,
                 "recorded choice lacks the exact mixture geometry interpreter")
        _fields(draw, "kind value rational interval probability uniform_index_bound", "exact recorded mixture draw required")
        _require(draw["kind"] in ("rational", "index"), "unsupported recorded draw kind")
        u = P.rational(draw["rational"])
        _require(0 <= u < 1, "recorded rational draw must be in [0,1)")
        if draw["kind"] == "index":
            bound = root.value["uniform_index_bound"]
            _require(type(draw["value"]) is int and type(bound) is int and 0 <= draw["value"] < bound
                     and draw["uniform_index_bound"] == bound and u == Fraction(draw["value"], bound),
                     "recorded integer draw does not match the exact mixture domain")
        else:
            _require(draw["uniform_index_bound"] is None and P.rational(draw["value"]) == u,
                     "recorded rational choice was resampled")
        lower, selected = Fraction(0), None
        for row in root.value["weights"]:
            upper = lower + P.rational(row["weight"])
            if lower <= u < upper:
                selected = row
                break
            lower = upper
        _require(selected is not None and selected["policy"] == chosen["id"]
                 and _same(draw["interval"], [P.encoded(lower), P.encoded(upper)])
                 and P.rational(draw["probability"]) == P.rational(selected["weight"]),
                 "recorded draw does not select this original mixture member")
    _fields(chosen["source"], "namespace node policy case", "exact original source reference required")
    _require(type(contract["nodes"]) is dict and bool(contract["nodes"]), "selected original witness tree required")
    initial = _cursor(contract, [])
    _require(_same(initial["policy"], chosen["source_policy"]), "joint witness changed its original pure policy")
    bindings = _resource_bindings(contract["resource_bindings"], initial["policy"]["resources"])
    _require(type(contract["routes"]) is dict, "route binding map required")
    for action, binding in contract["routes"].items():
        R._label(action)
        record = _receipt(binding)
        route = G._route(record.value)
        _require(route["route"] == action, "route identity differs from original policy action")
        _require(all(_same(route[k], chosen["context"][k]) for k in ("model", "tokenizer"))
                 and route["max_new"] <= chosen["context"]["output_reserve"],
                 "route is incompatible with the chosen exact context packet")
        modeled = route["policy_action"]
        variable = {name for outcome in modeled["outcomes"]
                    if modeled["kind"] != "chance" or P.rational(outcome["probability"]) > 0
                    for name, amount in outcome.get("actual_consume", {}).items()
                    if amount != modeled["consume"][name]}
        _require(variable <= set(bindings),
                 "variable actual consumption requires explicit execution resource bindings")
    _require(type(contract["guards"]) is dict, "authority evidence map required")
    for key, record in contract["guards"].items():
        proof = _receipt(record)
        _require(proof.node_id == key and proof.value is True, "choice requires explicit admitted authority evidence")
    return contract


def _validate_choice(choice):
    _fields(choice, "schema choice_id branch scope contract contract_sha256 path phase intent_id observations reconciliation",
            "exact live decision record required")
    _require(choice["schema"] == SCHEMA, "unsupported live decision record")
    for name in ("choice_id", "branch", "scope"):
        R._label(choice[name])
    _validate_contract(choice["contract"])
    _require(_digest(choice["contract"]) == choice["contract_sha256"], "recorded choice contract was altered")
    _require(choice["phase"] in ("ready", "prepared", "uncertain", "terminal", "aborted", "reconciliation-needed"),
             "invalid live decision phase")
    _require(type(choice["observations"]) is list and type(choice["reconciliation"]) is list,
             "recorded observations and reconciliation reasons required")
    return _cursor(choice["contract"], choice["path"])


def _intent(namespace, choice_id, path):
    return "decision/" + _digest({"namespace": namespace, "choice_id": choice_id, "path": path})


def _params(namespace, actuator_namespace, choice):
    return {"interpreter": {"op": OP, "version": VERSION, "source_sha256": SOURCE_SHA256},
            "namespace": namespace, "actuator_namespace": actuator_namespace,
            "choice_id": choice["choice_id"], "contract_sha256": choice["contract_sha256"]}


def _guard(reader, params):
    _fields(params, "interpreter namespace actuator_namespace choice_id contract_sha256", "exact recorded generation binding required")
    _require(params["interpreter"] == {"op": OP, "version": VERSION, "source_sha256": SOURCE_SHA256},
             "recorded decision interpreter changed; explicitly readmit")
    for name in ("namespace", "actuator_namespace", "choice_id", "contract_sha256"):
        R._label(params[name])
    choice = reader.get(_key(params["namespace"], "choice", params["choice_id"]))
    cursor = _validate_choice(choice)
    _require(choice["choice_id"] == params["choice_id"] and choice["contract_sha256"] == params["contract_sha256"],
             "generation guard is bound to another recorded choice")
    denied = []
    if choice["phase"] not in ("ready", "prepared"):
        denied.append("choice-" + choice["phase"])
    contract = choice["contract"]
    pins = [p for p in contract["origin"].values() if p is not None]
    pins += list(contract["nodes"].values()) + list(contract["routes"].values()) + list(contract["guards"].values())
    for pin in pins:
        current = reader.evidence(pin["node_id"])
        if current is None or current["evidence_identity"] != pin["evidence_identity"]:
            denied.append("source-evidence-revised:" + pin["node_id"])
        elif current["definition"] != pin["definition"]:
            denied.append("source-interpreter-revised:" + pin["node_id"])
    policy = cursor["policy"]
    intent_id = _intent(params["namespace"], choice["choice_id"], choice["path"])
    intent_key = _key(params["actuator_namespace"], "intent", intent_id)
    intent = reader.get(intent_key)
    if choice["phase"] == "ready" and (choice["intent_id"] is not None or intent is not None):
        denied.append("choice-step-already-admitted")
    if choice["phase"] == "prepared" and (choice["intent_id"] != intent_id or type(intent) is not dict
                                             or intent.get("status") not in ("prepared", "claimed")):
        denied.append("choice-step-not-dispatchable")
    action = None
    if policy["action"] is None:
        denied.append("chosen-policy-terminal")
    else:
        _require(policy["action"] in contract["routes"], "chosen continuation lacks a bound generation route")
        route = G._route(contract["routes"][policy["action"]]["value"])
        current_action = reader.get(C._key(contract["chosen"]["source"]["namespace"], "action", policy["action"]))
        if not _same(current_action, route["policy_action"]):
            denied.append("route-source-action-revised")
        packet = contract["chosen"]["context"]
        if not denied:
            action = {"schema": G.SCHEMA, "operation": "generate", "route": policy["action"],
                "choice_id": choice["choice_id"], "choice_step": cursor["step"], "policy_id": policy["id"],
                "joint_policy_id": contract["chosen"]["id"], "model": packet["model"],
                "context_request_sha256": packet["request_sha256"], "prompt": packet["prompt"],
                "input_ids": packet["input_ids"], **{k: route[k] for k in ("mode", "seed", "max_new", "stops")}}
    return {"status": "deny" if denied else "allow", "action": action, "intent_id": intent_id,
            "reasons": denied, "scope": "one recorded original pure witness and current source evidence; local dispatch guard"}


def install(registry):
    return registry.register(OP, VERSION, _guard)


class Session:
    """Durable recorded-choice protocol for trusted local Journal writers.

    The optimizer query remains the original source. `path` is the live cursor;
    a separate derived view can observe it without reoptimizing the chosen tree.
    Admission and each outcome use one Journal CAS, including effect accounting.
    """
    def __init__(self, journal, branch, namespace="decisions", actuator_namespace="execution"):
        self.journal, self.branch = journal, R._label(branch)
        self.namespace, self.actuator_namespace = R._label(namespace), R._label(actuator_namespace)
        _require(namespace != actuator_namespace, "decision facts require their own owned namespace")
        self.actuator = Actuator(journal, branch, actuator_namespace)

    def choice_key(self, choice_id):
        return _key(self.namespace, "choice", R._label(choice_id))

    def guard_key(self, choice_id):
        return _key(self.namespace, "guard", R._label(choice_id))

    def _cut(self):
        head, runtime = self.actuator._cut()
        self.actuator._configuration(runtime, runtime.export()["facts"])
        return head, runtime, runtime.export()["facts"]

    def _retry(self, facts, event_id, request):
        record = facts.get(_key(self.namespace, "request", event_id))
        if record is None:
            return None
        if not _same(record["request"], request):
            raise Conflict("decision event identity has different request bytes")
        if "result" in record:
            return R.clone(record["result"])
        _require(record.get("actuator_result") in facts, "atomic decision event lacks its effect result")
        return R.clone(facts[record["actuator_result"]]["result"])

    def _addition(self, event_id, request, choice):
        return {self.choice_key(choice["choice_id"]): choice,
                _key(self.namespace, "request", event_id): {"request": request,
                    "actuator_result": self.actuator._key("request", event_id)}}

    def _state(self, runtime, choice_id):
        choice = runtime.demand(self.choice_key(choice_id)).value
        _validate_choice(choice)
        _require(choice["branch"] == self.branch and choice["scope"] == runtime.scope,
                 "recorded choice belongs to another branch or scope")
        return choice

    def status(self, choice_id):
        head, runtime, _ = self._cut()
        choice = self._state(runtime, choice_id)
        return {"head": head.event_id, **R.clone(choice), "cursor": _cursor(choice["contract"], choice["path"])}

    def admit(self, event_id, choice_id, joint_namespace, plan, *, routes, guards=(), draw=None, draw_index=None,
              resource_bindings=None):
        """Record exactly one current deterministic selection or supplied draw."""
        R._label(event_id); R._label(choice_id); R._label(joint_namespace)
        _require(type(routes) is dict and all(type(k) is str and k and type(v) is str and v for k, v in routes.items()),
                 "action-to-route-contract key map required")
        _require(type(guards) in (tuple, list) and all(type(k) is str and k for k in guards)
                 and len(set(guards)) == len(guards), "distinct authority identities required")
        _require(draw is None or draw_index is None, "record only one draw observation")
        request = {"kind": "admit", "choice_id": choice_id, "joint_namespace": joint_namespace,
            "plan": R.clone(plan), "routes": R.clone(routes), "guards": list(guards),
            "draw": None if draw is None else P.encoded(P.rational(draw)), "draw_index": draw_index,
            "resource_bindings": {} if resource_bindings is None else R.clone(resource_bindings)}
        head, runtime, facts = self._cut()
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        if self.choice_key(choice_id) in facts:
            raise Conflict("choice identity was already recorded; resampling is forbidden")
        exported = runtime.export()
        _require(self.guard_key(choice_id) not in exported["facts"]
                 and self.guard_key(choice_id) not in exported["definitions"], "choice guard identity is already owned")
        view = J.Joint(runtime, joint_namespace)
        view.validate_current(plan)
        _require(plan["root"]["value"]["status"] == "exact" and plan["root"]["value"]["complete"],
                 "complete actionable joint decision required")
        if plan["mode"] == "pure":
            _require(draw is None and draw_index is None, "deterministic choice cannot carry a draw")
            chosen, recorded_draw = view.witness(plan), {"kind": "deterministic"}
        else:
            _require(draw is not None or draw_index is not None, "mixture choice requires a recorded draw")
            selected = view.draw_index(plan, draw_index) if draw_index is not None else view.draw(plan, draw)
            chosen = selected["policy"]
            recorded_draw = {"kind": "index" if draw_index is not None else "rational",
                "value": draw_index if draw_index is not None else P.encoded(P.rational(draw)),
                "rational": selected["draw"], "interval": selected["interval"], "probability": selected["probability"],
                "uniform_index_bound": selected.get("uniform_index_bound")}
        nodes, actions, pending = {}, {}, [(chosen["source"]["node"], chosen["source"]["policy"])]
        seen = set()
        while pending:
            node, policy_id = pending.pop()
            if (node, policy_id) in seen:
                continue
            seen.add((node, policy_id))
            policy = _original(plan["nodes"], chosen["source"]["namespace"], node, policy_id)
            nodes[node] = plan["nodes"][node]
            if policy["action"] is not None:
                actions[policy["action"]] = runtime.demand(C._key(chosen["source"]["namespace"], "action", policy["action"])).value
            pending.extend((b["node"], b["policy"]) for b in policy["continuations"])
        route_records = {}
        for action, action_value in actions.items():
            _require(action in routes, "every selected continuation action needs a route contract")
            receipt = runtime.demand(routes[action])
            contract = G._route(receipt.value)
            _require(_same(contract["policy_action"], action_value), "route does not bind the actual source action")
            route_records[action] = receipt.to_record()
        contract = {"schema": CONTRACT_SCHEMA, "joint_namespace": joint_namespace, "mode": plan["mode"],
            "origin": {k: R.clone(plan[k]) for k in ("root", "frontier", "geometry")}, "chosen": chosen,
            "draw": recorded_draw, "nodes": nodes, "routes": route_records,
            "guards": {key: runtime.demand(key).to_record() for key in guards},
            "resource_bindings": _resource_bindings(request["resource_bindings"], chosen["resources"])}
        _validate_contract(contract)
        configuration = self.actuator._configuration(runtime, facts)
        _require(set(contract["resource_bindings"].values()) <= set(configuration["capacities"]),
                 "resource binding names an unconfigured execution resource")
        choice = {"schema": SCHEMA, "choice_id": choice_id, "branch": self.branch, "scope": runtime.scope,
            "contract": contract, "contract_sha256": _digest(contract), "path": [], "phase": "ready",
            "intent_id": None, "observations": [], "reconciliation": []}
        if chosen["action"] is None:
            choice["phase"] = "terminal"
        definition = R.Definition(OP, VERSION, _params(self.namespace, self.actuator_namespace, choice))
        result = {"schema": SCHEMA, "event_id": event_id, "choice_id": choice_id, "phase": choice["phase"],
                  "policy_id": chosen["id"], "draw": recorded_draw, "contract_sha256": choice["contract_sha256"]}
        updates = {self.choice_key(choice_id): choice,
            _key(self.namespace, "request", event_id): {"request": request, "result": result}}
        updates = self.actuator._admission(facts, updates)
        staged = runtime.fork()
        staged.update(updates, definitions={self.guard_key(choice_id): definition})
        value = staged.demand(self.guard_key(choice_id)).value
        _require(choice["phase"] == "terminal" or value["status"] == "allow", "recorded choice is not currently eligible")
        self.journal.commit(self.branch, event_id, expected_head=head.event_id, updates=updates,
                            definitions={self.guard_key(choice_id): definition})
        return result

    def prepare(self, event_id, choice_id, *, lm, token_resource="generated_tokens", expires_at=None):
        R._label(event_id); R._label(token_resource)
        request = {"kind": "prepare", "choice_id": choice_id, "model": R.clone(getattr(lm, "inputs", None)),
                   "token_resource": token_resource, "expires_at": expires_at}
        head, runtime, facts = self._cut()
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        choice = self._state(runtime, choice_id)
        if choice["phase"] != "ready":
            raise Refused("only a ready recorded choice can prepare")
        receipt, args = G.generation_arguments(runtime, self.guard_key(choice_id), lm)
        _require(receipt.definition == R.Definition(OP, VERSION,
            _params(self.namespace, self.actuator_namespace, choice)).identity,
            "recorded choice generation guard was replaced")
        intent_id = receipt.value["intent_id"]
        policy = _cursor(choice["contract"], choice["path"])["policy"]
        route = G._route(choice["contract"]["routes"][policy["action"]]["value"])
        reservation = {target: route["policy_action"]["consume"][source]
                       for source, target in choice["contract"]["resource_bindings"].items()}
        _require(token_resource not in reservation or reservation[token_resource] >= args["max_new"],
                 "modeled token reservation is smaller than the generation ceiling")
        reservation.setdefault(token_resource, args["max_new"])
        choice.update(phase="prepared", intent_id=intent_id)
        return self.actuator.prepare(event_id, intent_id, action=receipt.value["action"],
            decision_id=self.guard_key(choice_id), reservation=reservation,
            expires_at=expires_at, expected_head=head.event_id, admission=self._addition(event_id, request, choice))

    def claim(self, event_id, choice_id, *, worker):
        # An exact retry refers to the original intent even after the live
        # cursor advances; the Actuator returns its original historical result.
        _, _, facts = self._cut()
        previous = facts.get(self.actuator._key("request", event_id))
        if previous is not None:
            request = previous["request"]
            _require(request.get("kind") == "claim", "event identity belongs to another operation")
            intent = facts.get(self.actuator._key("intent", request["intent_id"]))
            _require(type(intent) is dict and intent["action"].get("choice_id") == choice_id
                     and intent["decision_id"] == self.guard_key(choice_id),
                     "claim event belongs to another recorded choice")
            return self.actuator.claim(event_id, request["intent_id"], worker=worker)
        state = self.status(choice_id)
        if state["phase"] != "prepared":
            raise Refused("only a prepared recorded choice can claim")
        return self.actuator.claim(event_id, state["intent_id"], worker=worker, expected_head=state["head"])

    def cancel(self, event_id, choice_id, *, reason):
        R._label(event_id); R._label(reason)
        request = {"kind": "cancel", "choice_id": choice_id, "reason": reason}
        head, runtime, facts = self._cut()
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        choice = self._state(runtime, choice_id)
        if choice["phase"] != "prepared":
            raise Refused("cancel requires an undispatched prepared choice")
        choice.update(phase="aborted", reconciliation=[reason])
        return self.actuator.cancel(event_id, choice["intent_id"], reason=reason, expected_head=head.event_id,
                                    admission=self._addition(event_id, request, choice))

    def settle(self, event_id, choice_id, *, intent_id, worker, fence, status, observation,
               actual=None, outcome=None, model=None):
        """Account for observed work and admit its original continuation together.

        Missing/unknown external completion retains liability. A known completed
        or failed invocation always records its actual cost even if its model,
        source or observation cannot justify a semantic continuation. `model`
        is the driver's observed model identity, not an authenticated attestation.
        """
        R._label(event_id); R._label(intent_id)
        request = R.clone({"kind": "settle", "choice_id": choice_id, "intent_id": intent_id,
            "worker": worker, "fence": fence, "status": status, "observation": observation,
            "actual": actual, "outcome": outcome, "model": model})
        head, runtime, facts = self._cut()
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        choice = self._state(runtime, choice_id)
        if choice["phase"] not in ("prepared", "uncertain") or choice["intent_id"] != intent_id:
            raise Refused("completion does not belong to the active recorded choice step")
        reasons = []
        if status == "uncertain":
            choice["phase"] = "uncertain"
        else:
            expected_definition = R.Definition(OP, VERSION, _params(self.namespace, self.actuator_namespace, choice)).identity
            try:
                current = runtime.demand(self.guard_key(choice_id))
                # A formerly uncertain effect is not dispatchable again, but
                # its source evidence can still justify a later known outcome.
                relevant = [reason for reason in current.value["reasons"] if reason != "choice-uncertain"]
                if current.definition != expected_definition or relevant:
                    reasons.append("source-or-choice-revised")
            except Exception:
                # This is outcome accounting after observed work, not a new
                # authorization. A failed source evaluator or malformed body
                # cannot erase that charge. Actuator.settle still checks the
                # actual vector, owner and fence before any atomic publication.
                reasons.append("source-interpretation-unavailable")
            if not _same(model, choice["contract"]["chosen"]["context"]["model"]):
                reasons.append("observed-model-revised-or-unknown")
            cursor = _cursor(choice["contract"], choice["path"])
            branch = next((b for b in cursor["policy"]["continuations"] if b["observation"] == outcome), None)
            if type(outcome) is not str or branch is None:
                reasons.append("observation-not-in-selected-witness")
            elif choice["contract"]["resource_bindings"]:
                route = G._route(choice["contract"]["routes"][cursor["policy"]["action"]]["value"])
                modeled = branch.get("actual_consume", route["policy_action"]["consume"])
                for source, target in choice["contract"]["resource_bindings"].items():
                    if type(actual) is not dict or actual.get(target) != modeled[source]:
                        reasons.append("observed-resource-consumption-mismatch:" + source + "->" + target)
            if reasons:
                choice.update(phase="reconciliation-needed", reconciliation=reasons)
            else:
                choice["path"].append(outcome)
                child = _cursor(choice["contract"], choice["path"])
                choice.update(phase="terminal" if child["policy"]["action"] is None else "ready", intent_id=None)
        choice["observations"].append({"event_id": event_id, "intent_id": intent_id, "status": status,
            "outcome": outcome, "observation": R.clone(observation), "actual": R.clone(actual), "model": R.clone(model)})
        return self.actuator.settle(event_id, intent_id, worker=worker, fence=fence, status=status,
            observation=observation, actual=actual, expected_head=head.event_id,
            admission=self._addition(event_id, request, choice))
