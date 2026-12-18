"""Contingent decisions over the shared incremental computation runtime.

This interpreter solves a declared finite information-state, finite-horizon
model. Policies select subsequent actions after observations; exact chance and
adversarial outcomes share one additive weighted or lexicographic objective.
All positive-probability paths must satisfy state and integer resource guards.
Unknown support, missing compiled nodes and an undeclared horizon boundary do
not become infeasibility or optimality claims. No effects are executed here.

The optional belief lowering constructs information states from a finite hidden
state model. It combines indistinguishable outcomes before optimizing, so the
controller cannot select an action using a hidden state it has not observed.
The supplied probabilities, model coverage and observation semantics remain
premises. This is not a proof that those premises describe the outside world.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import itertools
import math
from pathlib import Path

from incremental_runtime import ContractError, Definition, RevisionConflict, canonical, clone
from incremental_policy import encoded, preference_record, rational


MODEL_SCHEMA = "prlm.contingent-model.v1"
PLAN_SCHEMA = "prlm.contingent-plan.v1"
VALUE_OP = "prlm.contingent-value"
ROOT_OP = "prlm.contingent-root"
VERSION = "2"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ContractError(message)


def label(value):
    require(type(value) is str and 0 < len(value) <= 1024, "nonempty bounded identifier required")
    return value


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def metric_vector(value, metrics):
    require(type(value) is dict and set(value) <= set(metrics), "undeclared metric or non-object vector")
    return {key: encoded(rational(value.get(key, 0))) for key in sorted(metrics)}


def resource_vector(value, capacities):
    require(type(value) is dict and set(value) <= set(capacities), "undeclared resource")
    result = {name: value.get(name, 0) for name in sorted(capacities)}
    require(all(type(v) is int and v >= 0 for v in result.values()), "nonnegative integer resources required")
    return result


def state_record(record, metrics, action_names):
    record = clone(record)
    require(type(record) is dict and set(record) <= {"terminal", "actions", "guard", "safe", "unresolved"}
            and {"terminal", "actions"} <= set(record), "malformed information-state record")
    terminal = record["terminal"]
    terminal = None if terminal is None else metric_vector(terminal, metrics)
    actions = record["actions"]
    require(type(actions) is list and all(type(a) is str and a in action_names for a in actions)
            and len(actions) == len(set(actions)), "state actions must be distinct declared IDs")
    require(terminal is None or not actions, "terminal state cannot also choose actions")
    guard = record.get("guard")
    require(guard is None or type(guard) is str and bool(guard), "guard must name a tracked boolean input")
    safe = record.get("safe", True)
    require(safe is None or type(safe) is bool, "state safety must be true, false, or unknown")
    unresolved = record.get("unresolved", False)
    require(type(unresolved) is bool and (terminal is None or not unresolved), "invalid unresolved state flag")
    return {"terminal": terminal, "actions": sorted(actions), "guard": guard,
            "safe": safe, "unresolved": unresolved}


def action_record(record, metrics, capacities, state_names):
    record = clone(record)
    fields = {"kind", "outcomes", "consume", "guard", "enabled", "complete"}
    require(type(record) is dict and set(record) <= fields and {"kind", "outcomes"} <= set(record),
            "malformed action record")
    kind = record["kind"]
    require(kind in ("chance", "adversarial"), "action kind must be chance or adversarial")
    guard = record.get("guard")
    require(guard is None or type(guard) is str and bool(guard), "guard must name a tracked boolean input")
    enabled = record.get("enabled", True)
    require(enabled is None or type(enabled) is bool, "action eligibility must be true, false, or unknown")
    complete = record.get("complete", True)
    require(type(complete) is bool and type(record["outcomes"]) is list, "explicit outcome coverage required")
    consume = resource_vector(record.get("consume", {}), capacities)
    outcomes, observations, mass = [], set(), Fraction(0)
    for item in record["outcomes"]:
        require(type(item) is dict and set(item) <= {"observation", "next", "metrics", "probability", "actual_consume"}
                and {"observation", "next", "metrics"} <= set(item), "malformed outcome")
        observation = label(item["observation"])
        require(observation not in observations, "indistinguishable outcomes must be merged into one information state")
        observations.add(observation)
        require(type(item["next"]) is str and item["next"] in state_names, "outcome names an undeclared information state")
        if kind == "chance":
            require("probability" in item, "chance outcome requires exact probability")
            probability = rational(item["probability"])
            require(0 <= probability <= 1, "probability outside unit interval")
            mass += probability
            probability = encoded(probability)
        else:
            require(item.get("probability") is None, "adversarial outcomes do not have probabilities")
            probability = None
        outcome = {"observation": observation, "next": item["next"],
                   "metrics": metric_vector(item["metrics"], metrics), "probability": probability}
        if "actual_consume" in item:
            actual = resource_vector(item["actual_consume"], capacities)
            require(all(actual[r] <= consume[r] for r in consume),
                    "outcome actual consumption exceeds the action reservation")
            outcome["actual_consume"] = actual
        outcomes.append(outcome)
    require(not complete or bool(outcomes), "complete action needs an outcome")
    if kind == "chance":
        require(mass == 1 if complete else mass <= 1, "chance outcome mass disagrees with coverage")
    return {"kind": kind, "outcomes": sorted(outcomes, key=lambda x: x["observation"]),
            "consume": consume, "guard": guard, "enabled": enabled, "complete": complete}


def remaining_resources(resources, action, outcome):
    """Reserve the action bound before dispatch, then settle its observed cost.

    Admission still requires the entire action.consume vector. A declared
    outcome may release unused reservation before its continuation. Omitting
    actual_consume retains the original fixed-consumption interpretation.
    """
    actual = outcome.get("actual_consume", action["consume"])
    return {r: resources[r] - actual[r] for r in resources}


class Program:
    """Immutable ordinary JSON description of the supported decision algebra."""
    def __init__(self, states, actions, metrics, horizon, start, capacities=None,
                 preference=None, boundary=None):
        raw = clone({"states": states, "actions": actions, "metrics": metrics,
                     "horizon": horizon, "start": start, "capacities": {} if capacities is None else capacities,
                     "preference": preference, "boundary": boundary})
        states, actions, metrics, horizon, start = (raw[k] for k in ("states", "actions", "metrics", "horizon", "start"))
        preference, boundary = raw["preference"], raw["boundary"]
        require(type(metrics) is dict and bool(metrics)
                and all(type(k) is str and k and v in ("min", "max") for k, v in metrics.items()),
                "named min/max metrics required")
        require(type(horizon) is int and horizon >= 0, "nonnegative finite horizon required")
        capacities = raw["capacities"]
        require(type(capacities) is dict and all(type(k) is str and k and type(v) is int and v >= 0
                                               for k, v in capacities.items()), "finite integer resource capacities required")
        require(type(states) is dict and bool(states) and type(actions) is dict, "finite state/action mappings required")
        for name in itertools.chain(states, actions):
            label(name)
        require(type(start) is str and start in states, "start must name a declared information state")
        raw["states"] = {s: state_record(v, metrics, actions) for s, v in sorted(states.items())}
        raw["actions"] = {a: action_record(v, metrics, capacities, states) for a, v in sorted(actions.items())}
        raw["preference"] = preference_record(preference, metrics)
        raw["boundary"] = None if boundary is None else metric_vector(boundary, metrics)
        self._record = canonical(raw)

    def to_record(self):
        import json
        return json.loads(self._record)

    @classmethod
    def from_record(cls, record):
        require(type(record) is dict and set(record) == {"states", "actions", "metrics", "horizon", "start",
                                                       "capacities", "preference", "boundary"}, "malformed program")
        return cls(**record)


def model_record(meta):
    fields = {"schema", "states", "actions", "metrics", "capacities", "horizon", "boundary",
              "total_nodes", "compiled_nodes", "compilation", "interpreter"}
    require(type(meta) is dict and set(meta) == fields and meta["schema"] == MODEL_SCHEMA
              and meta["interpreter"] == {"op": VALUE_OP, "version": VERSION,
                                          "source_sha256": SOURCE_SHA256},
              "declared contingent model interpreter or source pin invalid")
    for field in ("states", "actions"):
        names = meta[field]
        require(type(names) is list and all(type(name) is str and 0 < len(name) <= 1024 for name in names)
                  and names == sorted(set(names)), "canonical declared model names required")
    require(bool(meta["states"]), "declared model requires information states")
    directions, capacities = meta["metrics"], meta["capacities"]
    require(type(directions) is dict and bool(directions)
              and all(type(k) is str and k and v in ("min", "max") for k, v in directions.items()),
              "declared model requires named min/max metrics")
    require(type(capacities) is dict and all(type(k) is str and k and type(v) is int and v >= 0
                                               for k, v in capacities.items()),
              "declared model requires nonnegative integer capacities")
    require(type(meta["horizon"]) is int and meta["horizon"] >= 0, "invalid declared model horizon")
    boundary = meta["boundary"]
    require(boundary is None or canonical(metric_vector(boundary, directions)) == canonical(boundary),
              "noncanonical declared model boundary")
    total = len(meta["states"]) * (meta["horizon"] + 1) * math.prod(v + 1 for v in capacities.values())
    require(type(meta["total_nodes"]) is int and meta["total_nodes"] == total
              and type(meta["compiled_nodes"]) is int and 0 <= meta["compiled_nodes"] <= total,
              "invalid declared model compilation counts")
    compilation = meta["compilation"]
    require(type(compilation) is dict and set(compilation) == {"strategy", "max_nodes"}
            and compilation["strategy"] == "reachable-from-query"
            and type(compilation["max_nodes"]) is int and compilation["max_nodes"] >= 0
            and meta["compiled_nodes"] <= compilation["max_nodes"], "invalid reachable compilation contract")
    return meta


def _key(namespace, kind, name=None):
    return namespace + "/" + kind + ("/" + digest(name) if name is not None else "")


def value_key(namespace, state, steps, resources):
    return _key(namespace, "value", [state, steps, resources])


def _objective(metrics, directions, preference):
    oriented = {name: rational(value) * (1 if directions[name] == "min" else -1)
                for name, value in metrics.items()}
    if preference["mode"] == "weighted":
        return (sum((oriented[k] * rational(preference["weights"][k]) for k in oriented), Fraction(0)),)
    return tuple(oriented[k] for k in preference["order"])


def _guard(reader, name):
    if name is None:
        return True
    value = reader.get(name, observe="evidence")
    require(value is None or type(value) is bool, "tracked policy guard must return true, false, or null")
    return value


def _empty(state, steps, resources, status, reason, *, terminal=False):
    return {"state": state, "steps": steps, "resources": clone(resources), "status": status,
            "selected": None, "metrics": None, "objective": None, "alternatives": [],
            "terminal": terminal, "reasons": [reason]}


def _value(reader, params):
    namespace, state, steps, resources = (params[k] for k in ("namespace", "state", "steps", "resources"))
    meta = model_record(reader.get(_key(namespace, "model")))
    directions = meta["metrics"]
    preference = preference_record(reader.get(_key(namespace, "preference")), directions)
    raw = reader.get(_key(namespace, "state", state))
    require(raw is not None, "declared information-state record was withdrawn")
    current = state_record(raw, directions, meta["actions"])
    guard = _guard(reader, current["guard"])
    if current["safe"] is False or guard is False:
        return _empty(state, steps, resources, "infeasible", "state_guard")
    if current["safe"] is None or guard is None:
        return _empty(state, steps, resources, "unknown", "state_guard_unknown")
    if current["terminal"] is not None or steps == 0 and meta["boundary"] is not None:
        metrics = current["terminal"] if current["terminal"] is not None else meta["boundary"]
        result = _empty(state, steps, resources, "exact", "terminal" if current["terminal"] is not None
                        else "declared_horizon_boundary", terminal=True)
        result.update(metrics=metrics, objective=[encoded(v) for v in _objective(metrics, directions, preference)])
        return result
    if steps == 0:
        return _empty(state, steps, resources, "unknown", "undeclared_horizon_boundary")
    alternatives = []
    for action_id in current["actions"]:
        raw_action = reader.get(_key(namespace, "action", action_id))
        require(raw_action is not None, "declared action record was withdrawn")
        action = action_record(raw_action, directions, meta["capacities"], meta["states"])
        allowed = _guard(reader, action["guard"])
        row = {"action": action_id, "status": "unknown", "metrics": None, "objective": None,
               "branches": [], "adversarial_witness": None, "reasons": []}
        if action["enabled"] is False or allowed is False:
            row.update(status="infeasible", reasons=["action_guard"])
        elif any(action["consume"][r] > resources[r] for r in resources):
            row.update(status="infeasible", reasons=["resource_guard"])
        elif action["enabled"] is None or allowed is None:
            row["reasons"] = ["action_guard_unknown"]
        elif not action["complete"]:
            row["reasons"] = ["outcome_coverage_unknown"]
        else:
            for outcome in action["outcomes"]:
                if action["kind"] == "chance" and rational(outcome["probability"]) == 0:
                    continue
                remaining = remaining_resources(resources, action, outcome)
                child_key = value_key(namespace, outcome["next"], steps - 1, remaining)
                child = reader.get(child_key) if reader.exists(child_key) else None
                branch = {"observation": outcome["observation"], "probability": outcome["probability"],
                          "next": outcome["next"], "node": child_key,
                          "status": "unknown" if child is None else child["status"], "metrics": None,
                          "reason": "compilation_cap" if child is None else None}
                if "actual_consume" in outcome:
                    branch.update(reserved=clone(action["consume"]), actual_consume=clone(outcome["actual_consume"]),
                                  remaining_resources=remaining)
                if child is not None and child["metrics"] is not None:
                    branch["metrics"] = {m: encoded(rational(outcome["metrics"][m]) + rational(child["metrics"][m]))
                                         for m in directions}
                row["branches"].append(branch)
            branches = row["branches"]
            if any(b["status"] == "infeasible" for b in branches):
                row.update(status="infeasible", reasons=["unsafe_or_infeasible_continuation"])
            elif any(b["metrics"] is None for b in branches):
                row["reasons"] = ["unresolved_continuation"]
            else:
                if action["kind"] == "chance":
                    metrics = {m: encoded(sum((rational(b["probability"]) * rational(b["metrics"][m])
                                              for b in branches), Fraction(0))) for m in directions}
                else:
                    # One actual worst continuation under the common preference.
                    # Independent per-coordinate maxima could be unattainable.
                    worst = min(branches, key=lambda b: (tuple(-v for v in _objective(b["metrics"], directions, preference)),
                                                        b["observation"]))
                    metrics = worst["metrics"]
                    row["adversarial_witness"] = worst["observation"]
                row.update(status="exact" if all(b["status"] == "exact" for b in branches) else "partial",
                           metrics=metrics, objective=[encoded(v) for v in _objective(metrics, directions, preference)])
        alternatives.append(row)
    unresolved = current["unresolved"] or any(a["status"] in ("unknown", "partial") for a in alternatives)
    viable = [a for a in alternatives if a["metrics"] is not None]
    result = _empty(state, steps, resources, "unknown" if unresolved else "infeasible", "no_feasible_continuation")
    result["alternatives"] = alternatives
    if viable:
        best = min(viable, key=lambda a: (tuple(rational(v) for v in a["objective"]), a["action"]))
        result.update(status="partial" if unresolved else "exact", selected=best["action"],
                      metrics=best["metrics"], objective=best["objective"],
                      reasons=["unresolved_alternatives"] if unresolved else [])
    elif unresolved:
        result["reasons"] = ["unresolved_alternatives"]
    return result


def _root(reader, params):
    namespace = params["namespace"]
    meta = model_record(reader.get(_key(namespace, "model")))
    query = reader.get(_key(namespace, "query"))
    _validate_query(query, meta)
    key = value_key(namespace, query["state"], query["steps"], query["resources"])
    result = reader.get(key) if reader.exists(key) else _empty(query["state"], query["steps"], query["resources"],
                                                               "unknown", "compilation_cap")
    return {**result, "node": key, "scope": "declared finite information-state model and horizon",
            "unbounded_optimality_claimed": False}


def register(registry):
    registry.register(VALUE_OP, VERSION, _value)
    registry.register(ROOT_OP, VERSION, _root)
    return registry


def _validate_query(query, meta):
    require(type(query) is dict and set(query) == {"state", "steps", "resources"}, "malformed policy query")
    require(query["state"] in meta["states"] and type(query["steps"]) is int
            and 0 <= query["steps"] <= meta["horizon"], "query outside declared state/horizon domain")
    resources = resource_vector(query["resources"], meta["capacities"])
    require(canonical(resources) == canonical(query["resources"])
            and all(resources[k] <= meta["capacities"][k] for k in resources), "query resource inventory outside domain")


def _reachable_definitions(namespace, query, meta, facts):
    """Compile the bounded reachable graph, never a Cartesian resource prefix.

    Guards remain tracked runtime observations. Compilation follows declared
    positive-support outcomes, including guarded alternatives, so a later guard
    change does not need to know hidden information or invent a transition.
    Missing successors at the cap remain explicit unknowns in the interpreter.
    """
    _validate_query(query, meta)
    limit = meta["compilation"]["max_nodes"]
    if not limit:
        return {}
    pending, seen, definitions = deque([clone(query)]), {value_key(namespace, **query)}, {}
    states, actions = {}, {}
    while pending:
        node = pending.popleft()
        key = value_key(namespace, **node)
        definitions[key] = Definition(VALUE_OP, VERSION, {"namespace": namespace, **node})
        state = node["state"]
        if state not in states:
            raw = facts.get(_key(namespace, "state", state))
            require(raw is not None, "declared information-state record was withdrawn")
            states[state] = state_record(raw, meta["metrics"], meta["actions"])
        current = states[state]
        if current["terminal"] is not None or node["steps"] == 0 or current["safe"] is False:
            continue
        for action_id in current["actions"]:
            if action_id not in actions:
                raw = facts.get(_key(namespace, "action", action_id))
                require(raw is not None, "declared action record was withdrawn")
                actions[action_id] = action_record(raw, meta["metrics"], meta["capacities"], meta["states"])
            action = actions[action_id]
            if action["enabled"] is False or not action["complete"] or any(
                    action["consume"][r] > node["resources"][r] for r in node["resources"]):
                continue
            for outcome in action["outcomes"]:
                if action["kind"] == "chance" and rational(outcome["probability"]) == 0:
                    continue
                successor = {"state": outcome["next"], "steps": node["steps"] - 1,
                             "resources": remaining_resources(node["resources"], action, outcome)}
                child = value_key(namespace, **successor)
                if child not in seen and len(seen) < limit:
                    seen.add(child)
                    pending.append(successor)
    return definitions


class Planner:
    """A policy view; definitions, facts, evidence, caching and branches are Runtime-owned."""
    def __init__(self, runtime, namespace="contingent"):
        self.runtime = runtime
        self.namespace = label(namespace)

    @property
    def root_key(self):
        return _key(self.namespace, "root")

    def action_key(self, action):
        return _key(self.namespace, "action", action)

    def state_key(self, state):
        return _key(self.namespace, "state", state)

    def node_key(self, state, steps, resources):
        return value_key(self.namespace, state, steps, resources)

    def configure(self, program, *, max_nodes=10000):
        require(type(program) is Program, "validated Program required")
        require(type(max_nodes) is int and max_nodes >= 0, "nonnegative compilation cap required")
        spec = program.to_record()
        before = self.runtime.export()
        prefix = self.namespace + "/"
        for key, existing in before["facts"].items():
            if key.endswith("/model") and type(existing) is dict and existing.get("schema") == MODEL_SCHEMA:
                owner = key[:-len("/model")]
                require(owner == self.namespace or not (owner.startswith(prefix) or self.namespace.startswith(owner + "/")),
                        "contingent planner namespaces cannot overlap")
        previous = before["facts"].get(_key(self.namespace, "model"))
        reserved = {k for k in before["facts"] | before["definitions"] if k.startswith(prefix)}
        require(not reserved or type(previous) is dict and previous.get("schema") == MODEL_SCHEMA,
                "namespace already contains a different owner")
        total = len(spec["states"]) * (spec["horizon"] + 1) * math.prod(v + 1 for v in spec["capacities"].values())
        meta = {"schema": MODEL_SCHEMA, "states": sorted(spec["states"]), "actions": sorted(spec["actions"]),
                "metrics": spec["metrics"], "capacities": spec["capacities"], "horizon": spec["horizon"],
                "boundary": spec["boundary"], "total_nodes": total, "compiled_nodes": 0,
                "compilation": {"strategy": "reachable-from-query", "max_nodes": max_nodes},
                "interpreter": {"op": VALUE_OP, "version": VERSION, "source_sha256": SOURCE_SHA256}}
        query = {"state": spec["start"], "steps": spec["horizon"], "resources": spec["capacities"]}
        facts = {_key(self.namespace, "model"): meta, _key(self.namespace, "query"): query,
                 _key(self.namespace, "preference"): spec["preference"]}
        facts.update({self.state_key(s): v for s, v in spec["states"].items()})
        facts.update({self.action_key(a): v for a, v in spec["actions"].items()})
        definitions = {self.root_key: Definition(ROOT_OP, VERSION, {"namespace": self.namespace})}
        reachable = _reachable_definitions(self.namespace, query, meta, facts)
        definitions.update(reachable)
        meta["compiled_nodes"] = len(reachable)
        # The namespace is the controller's explicit ownership boundary. No
        # metadata or closure lives in Planner and nothing is changed mid-read.
        return self.runtime.update(facts, definitions=definitions,
            remove=sorted(k for k in reserved & before["facts"].keys() if k not in facts),
            remove_definitions=sorted(k for k in reserved & before["definitions"].keys() if k not in definitions),
            expected_revision=before["revision"])

    def _meta(self):
        receipt = self.runtime.demand(_key(self.namespace, "model"))
        model_record(receipt.value)
        return receipt

    def update_action(self, action, record):
        meta = self._meta()
        require(action in meta.value["actions"], "new action requires configure")
        checked = action_record(record, meta.value["metrics"], meta.value["capacities"], meta.value["states"])
        return self.runtime.update({self.action_key(action): checked}, expected_revision=meta.revision)

    def update_state(self, state, record):
        meta = self._meta()
        require(state in meta.value["states"], "new state requires configure")
        checked = state_record(record, meta.value["metrics"], meta.value["actions"])
        return self.runtime.update({self.state_key(state): checked}, expected_revision=meta.revision)

    def reweight(self, preference):
        meta = self._meta()
        return self.runtime.update({_key(self.namespace, "preference"): preference_record(preference, meta.value["metrics"])},
                                   expected_revision=meta.revision)

    def prepare_query(self, start=None, *, resources=None, steps=None):
        """Atomically compile the current query's reachable tuples before demand.

        Existing definitions are checked, not silently repaired if replaced by
        inputs or foreign code. This also discovers newly reachable successors
        after an admitted model edit, while unchanged definitions keep their
        original runtime identities and caches.
        """
        before = self.runtime.export()
        meta = model_record(before["facts"].get(_key(self.namespace, "model")))
        original = before["facts"].get(_key(self.namespace, "query"))
        _validate_query(original, meta)
        query = clone(original)
        if start is not None:
            query["state"] = start
        if resources is not None:
            query["resources"] = clone(resources)
        if steps is not None:
            query["steps"] = steps
        _validate_query(query, meta)
        reachable = _reachable_definitions(self.namespace, query, meta, before["facts"])
        changed = {}
        for key, definition in reachable.items():
            require(key not in before["facts"], "policy value was replaced by an input")
            existing = before["definitions"].get(key)
            require(existing is None or canonical(existing) == canonical(definition.to_record()),
                    "policy value was replaced by another computation")
            if existing is None:
                changed[key] = definition
        removed = sorted(k for k in before["definitions"]
                         if k.startswith(self.namespace + "/value/") and k not in reachable)
        updates = {}
        if canonical(original) != canonical(query):
            updates[_key(self.namespace, "query")] = query
        if meta["compiled_nodes"] != len(reachable):
            updates[_key(self.namespace, "model")] = {**meta, "compiled_nodes": len(reachable)}
        if updates or changed or removed:
            self.runtime.update(updates, definitions=changed, remove_definitions=removed,
                                expected_revision=before["revision"])

    def solve(self, start=None, *, resources=None, steps=None):
        self.prepare_query(start, resources=resources, steps=steps)
        cut = self.runtime.snapshot_sha256
        root = self.runtime.demand(self.root_key)
        require(root.definition == Definition(ROOT_OP, VERSION, {"namespace": self.namespace}).identity,
                "policy root is not the declared interpreter computation")
        nodes, pending = {}, deque([root])
        prefix = self.namespace + "/value/"
        while pending:
            receipt = pending.popleft()
            for dependency in receipt.dependencies:
                if dependency.kind == "read" and dependency.key.startswith(prefix) and dependency.key not in nodes:
                    child = self.runtime.demand(dependency.key)
                    child_value = child.value
                    require(type(child_value) is dict and {"state", "steps", "resources"} <= set(child_value),
                            "malformed policy value computation")
                    parameters = {"namespace": self.namespace, **{k: child_value[k] for k in ("state", "steps", "resources")}}
                    require(child.definition == Definition(VALUE_OP, VERSION, parameters).identity
                            and child.node_id == self.node_key(child_value["state"], child_value["steps"], child_value["resources"]),
                            "policy value was replaced by another computation or input")
                    nodes[dependency.key] = child.to_record()
                    pending.append(child)
        sources = {name: self.runtime.demand(_key(self.namespace, name)).to_record()
                   for name in ("model", "query", "preference")}
        if cut != self.runtime.snapshot_sha256:
            raise RevisionConflict("context changed during contingent policy synthesis")
        return {"schema": PLAN_SCHEMA, "snapshot_sha256": cut, "revision": root.revision,
                "root": root.to_record(), "nodes": nodes, "sources": sources,
                "claim": {"feasible": root.value["metrics"] is not None,
                          "optimal_in_declared_model": root.value["status"] == "exact",
                          "infeasible_in_declared_model": root.value["status"] == "infeasible",
                          "unbounded_optimality": False, "external_model_truth": False}}

    def validate_current(self, plan):
        require(canonical(plan) == canonical(self.solve()), "stale or altered contingent plan")
        return {"current": True, "snapshot_sha256": plan["snapshot_sha256"]}

    def audit_cold(self, plan):
        require(plan["snapshot_sha256"] == self.runtime.snapshot_sha256, "cold audit requires current plan")
        cold = Planner(self.runtime.cold_runtime(), self.namespace).solve()
        require(canonical(cold) == canonical(plan), "incremental contingent plan differs from cold evaluation")
        return {"verified": True, "nodes": len(cold["nodes"]), "scope": "registered interpreter at this snapshot"}

    def counterfactual(self, updates=None, *, remove=()):
        baseline = self.runtime.fork()
        original = Planner(baseline, self.namespace).solve()
        alternative = baseline.fork()
        alternative.update(updates, remove=remove)
        changed = Planner(alternative, self.namespace).solve()
        return {"base": original, "alternative": changed, "applied_to_live": False}


@dataclass(frozen=True)
class BeliefExpansion:
    program: Program
    beliefs: dict
    omitted_beliefs: int
    assumptions: tuple[str, ...]


def lower_beliefs(model, *, metrics, horizon, capacities=None, preference=None,
                 boundary=None, max_beliefs=1000):
    """Exact finite belief expansion; equal observations are combined first.

    Model = {states: {hidden: {terminal: vector|null, safe: bool}},
             actions: {id: {transitions: {hidden: [outcome...]}, consume: {}, guard: optional}},
             initial: {hidden: exact probability}}.
    Each transition outcome contains next, observation, probability and metrics.
    Omitting an action's transition row makes it unavailable in that hidden state.
    An action is admissible at a belief only if it has a row for every supported
    state. A cap creates an explicit unresolved successor, never a guessed belief.
    """
    model = clone(model)
    require(type(model) is dict and set(model) == {"states", "actions", "initial"}, "malformed hidden-state model")
    require(type(horizon) is int and horizon >= 0 and type(max_beliefs) is int and max_beliefs >= 1,
            "finite horizon and positive belief cap required")
    hidden, matrix = model["states"], model["actions"]
    require(type(hidden) is dict and bool(hidden) and type(matrix) is dict, "finite hidden states/actions required")
    capacities = {} if capacities is None else capacities
    terminals, safety = {}, {}
    for state, record in hidden.items():
        label(state)
        require(type(record) is dict and set(record) == {"terminal", "safe"} and type(record["safe"]) is bool,
                "hidden state must declare termination and safety")
        terminals[state] = None if record["terminal"] is None else metric_vector(record["terminal"], metrics)
        safety[state] = record["safe"]
    checked = {}
    for name, action in matrix.items():
        label(name)
        require(type(action) is dict and set(action) <= {"transitions", "consume", "guard"}
                and "transitions" in action and type(action["transitions"]) is dict
                and set(action["transitions"]) <= set(hidden), "malformed latent transition matrix")
        rows = {}
        for state, outcomes in action["transitions"].items():
            # Latent transitions may share observations; this is precisely what
            # action_record forbids until belief lowering has combined them.
            require(type(outcomes) is list and bool(outcomes), "latent transition row must be complete")
            total, normalized = Fraction(0), []
            for outcome in outcomes:
                require(type(outcome) is dict and set(outcome) == {"next", "observation", "probability", "metrics"}
                        and outcome["next"] in hidden, "malformed latent outcome")
                label(outcome["observation"])
                p = rational(outcome["probability"])
                require(0 <= p <= 1, "invalid latent probability")
                total += p
                normalized.append({**outcome, "probability": encoded(p), "metrics": metric_vector(outcome["metrics"], metrics)})
            require(total == 1, "latent probabilities must sum to one")
            rows[state] = normalized
        checked[name] = {"transitions": rows, "consume": resource_vector(action.get("consume", {}), capacities),
                         "guard": action.get("guard")}
    initial = model["initial"]
    require(type(initial) is dict and bool(initial) and set(initial) <= set(hidden), "invalid initial belief support")
    initial = {s: rational(p) for s, p in initial.items()}
    require(all(p >= 0 for p in initial.values()) and sum(initial.values()) == 1, "initial belief must be a distribution")

    def normalize(belief):
        return {s: encoded(p) for s, p in sorted(belief.items()) if p > 0}

    first = normalize(initial)
    start = "belief/" + digest(first)
    beliefs, states, actions = {start: first}, {}, {}
    queue = deque([(start, horizon)])
    omitted = set()
    sentinel = "belief/unexplored"
    while queue:
        name, remaining = queue.popleft()
        belief = {s: rational(p) for s, p in beliefs[name].items()}
        terminal_flags = [terminals[s] is not None for s in belief]
        require(not any(terminal_flags) or all(terminal_flags), "observation conflates terminal and active states")
        terminal = {m: encoded(sum((p * rational(terminals[s][m]) for s, p in belief.items()), Fraction(0)))
                    for m in metrics} if all(terminal_flags) else None
        state_record_value = {"terminal": terminal, "actions": [], "safe": all(safety[s] for s in belief),
                              "unresolved": remaining == 0 and terminal is None}
        states[name] = state_record_value
        if terminal is not None or remaining == 0:
            continue
        for action_id, action in sorted(checked.items()):
            if not all(s in action["transitions"] for s in belief):
                continue
            groups = {}
            for source, prior in belief.items():
                for outcome in action["transitions"][source]:
                    mass = prior * rational(outcome["probability"])
                    if mass == 0:
                        continue
                    group = groups.setdefault(outcome["observation"], {"mass": Fraction(0), "posterior": {},
                                                                      "metrics": {m: Fraction(0) for m in metrics}})
                    group["mass"] += mass
                    group["posterior"][outcome["next"]] = group["posterior"].get(outcome["next"], Fraction(0)) + mass
                    for metric in metrics:
                        group["metrics"][metric] += mass * rational(outcome["metrics"][metric])
            outcomes = []
            for observation, group in sorted(groups.items()):
                mass = group["mass"]
                posterior = normalize({s: p / mass for s, p in group["posterior"].items()})
                successor = "belief/" + digest(posterior)
                if successor not in beliefs:
                    if len(beliefs) >= max_beliefs:
                        omitted.add(successor)
                        successor = sentinel
                        # A cap omits the successor's entire semantic state,
                        # including safety and whether its actual terminal cost
                        # overrides a declared horizon boundary. Unknown safety
                        # must be checked before that boundary can be applied.
                        states[sentinel] = {"terminal": None, "actions": [], "unresolved": True, "safe": None}
                    else:
                        beliefs[successor] = posterior
                        queue.append((successor, remaining - 1))
                outcomes.append({"observation": observation, "next": successor, "probability": encoded(mass),
                                 "metrics": {m: encoded(v / mass) for m, v in group["metrics"].items()}})
            lowered_action = name + "/" + action_id
            actions[lowered_action] = {"kind": "chance", "outcomes": outcomes, "consume": action["consume"],
                                      "guard": action["guard"]}
            state_record_value["actions"].append(lowered_action)
    program = Program(states, actions, metrics, horizon, start, capacities, preference, boundary)
    return BeliefExpansion(program, clone(beliefs), len(omitted), (
        "Exact supplied finite transition and observation probabilities.",
        "Each observable symbol includes every observation available to the controller, including informative cost if visible.",
        "Action eligibility must hold for every latent state with positive posterior support.",
        "Every positive-support latent state satisfies hard safety; resource consumption is action-level and pathwise.",
        "Changed latent models require new belief lowering before configuration; no hidden-state clairvoyance is assumed."))
