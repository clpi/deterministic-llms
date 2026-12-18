"""Objective-independent contingent policy frontiers on the shared Runtime.

Attaches a second interpretation to an existing contingent_policy.Planner's
ordinary model/action/state/query facts. No model copy, effect authority, cache
or ledger is owned by this view. Chance policies have exact expected vectors.
Mixed adversarial policies have finite attainable expected payoff envelopes;
selection takes one actual worst vector under the requested common preference.
The controller policy class is deterministic and observation-contingent; no
implicit randomized mixing between complete policies is introduced.

The robust frontier uses the explicit upper-envelope order A <= B iff every
oriented vector in A is componentwise <= some vector in B. This is sound for
all nonnegative weighted and lexicographic objectives and monotone metric
limits. It may retain more policies than convex-support dominance. Enumeration
and envelope caps produce incompleteness, never optimistic adversarial values.
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
import hashlib
import itertools
import math
from pathlib import Path

import contingent_policy as C
from incremental_policy import encoded, preference_record, rational
from incremental_runtime import ContractError, Definition, RevisionConflict, canonical, clone

SCHEMA = "prlm.contingent-frontier.v1"
SETTINGS_SCHEMA = "prlm.contingent-frontier-settings.v1"
VALUE_OP = "prlm.contingent-frontier-value"
FRONTIER_OP = "prlm.contingent-frontier-root"
SELECT_OP = "prlm.contingent-frontier-selection"
VERSION = "2"
RETAINED_SCHEMA = "prlm.contingent-retained-policies.v1"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ORDER = "upper-envelope componentwise order after orienting every metric to minimization"


def _key(namespace, kind, item=None):
    return namespace + "/pareto/" + kind + ("/" + C.digest(item) if item is not None else "")


def value_key(namespace, state, steps, resources):
    return _key(namespace, "value", [state, steps, resources])


def retained_key(namespace, state, steps, resources):
    return _key(namespace, "retained", [state, steps, resources])


def limits_record(limits, metrics):
    """Upper limits for min metrics, lower limits for max metrics.

    These are downward-closed after orientation. Arbitrary intervals are not
    safe to apply after Pareto pruning and are intentionally not accepted.
    """
    limits = {} if limits is None else clone(limits)
    C.require(type(limits) is dict and set(limits) <= set(metrics), "limits must name declared metrics")
    return {name: encoded(rational(value)) for name, value in sorted(limits.items())}


def _settings(value):
    C.require(type(value) is dict and set(value) == {"schema", "interpreter", "max_combinations", "max_envelope_points"}
              and value["schema"] == SETTINGS_SCHEMA, "malformed frontier settings")
    C.require(value["interpreter"] == {"op": VALUE_OP, "version": VERSION, "source_sha256": SOURCE_SHA256},
              "frontier interpreter source pin changed; reattach and requalify")
    C.require(all(type(value[k]) is int and value[k] >= 0 for k in ("max_combinations", "max_envelope_points")),
              "nonnegative frontier construction caps required")
    return value


def _model_record(meta):
    return C.model_record(meta)


def _meta(reader, namespace):
    return _model_record(reader.get(C._key(namespace, "model")))


def _vector(metrics, directions):
    return tuple(rational(metrics[m]) * (1 if directions[m] == "min" else -1) for m in sorted(directions))


def _leq(a, b):
    return all(x <= y for x, y in zip(a, b))


def _envelope_leq(left, right, directions):
    """Sound, explicitly scoped robust order; not a convex-hull claim."""
    av = [_vector(p["metrics"], directions) for p in left]
    bv = [_vector(p["metrics"], directions) for p in right]
    return all(any(_leq(a, b) for b in bv) for a in av)


def _maximal_points(points, directions):
    # Equal metrics have one deterministic environment-strategy witness.
    by_vector = {}
    for point in points:
        key = _vector(point["metrics"], directions)
        previous = by_vector.get(key)
        if previous is None or point["id"] < previous["id"]:
            by_vector[key] = point
    return sorted((point for vector, point in by_vector.items()
                   if not any(vector != other and _leq(vector, other) for other in by_vector)), key=lambda p: p["id"])


def _prune(policies, directions):
    # Retain one canonical representative of each equivalent envelope. The
    # observer is metrics/feasibility and executable witness, not all equal-cost
    # syntactically distinct policy trees. Nonselected definitions still exist.
    ordered = sorted(policies, key=lambda p: p["id"])
    kept = []
    for candidate in ordered:
        if any(_envelope_leq(other["envelope"], candidate["envelope"], directions)
               and (not _envelope_leq(candidate["envelope"], other["envelope"], directions)
                    or other["id"] < candidate["id"])
               for other in ordered if other["id"] != candidate["id"]):
            continue
        kept.append(candidate)
    witnesses = {}
    retained = {p["id"] for p in kept}
    for candidate in ordered:
        if candidate["id"] not in retained:
            witnesses[candidate["id"]] = next(p["id"] for p in kept
                if _envelope_leq(p["envelope"], candidate["envelope"], directions))
    return kept, witnesses


def _point(metrics, witness):
    data = {"metrics": metrics, "witness": witness}
    return {"id": C.digest(data), **data}


def _policy(params, action, branches, points):
    description = {"state": params["state"], "steps": params["steps"], "resources": params["resources"],
                   "action": action, "continuations": branches}
    return {"id": C.digest(description), **description, "envelope": points}


def _description(policy):
    return {k: clone(policy[k]) for k in ("id", "state", "steps", "resources", "action", "continuations")}


def _retained(record, params):
    """Stored trees are candidate descriptions, never trusted payoff caches."""
    if record is None:
        return {}
    C.require(type(record) is dict and set(record) == {"schema", "policies"}
              and record["schema"] == RETAINED_SCHEMA and type(record["policies"]) is dict,
              "malformed retained policy inventory")
    for identity, policy in record["policies"].items():
        C.require(type(policy) is dict and set(policy) ==
                  {"id", "state", "steps", "resources", "action", "continuations"}
                  and identity == policy["id"] == C.digest({k: v for k, v in policy.items() if k != "id"})
                  and all(canonical(policy[k]) == canonical(params[k]) for k in ("state", "steps", "resources"))
                  and (policy["action"] is None or type(policy["action"]) is str)
                  and type(policy["continuations"]) is list,
                  "retained policy identity or information state differs")
        for branch in policy["continuations"]:
            C.require(type(branch) is dict and {"observation", "next", "node", "policy", "probability", "metrics"} <= set(branch)
                      and set(branch) <= {"observation", "next", "node", "policy", "probability", "metrics", "actual_consume"}
                      and all(type(branch[k]) is str and branch[k] for k in ("observation", "next", "node", "policy")),
                      "malformed retained continuation")
    return record["policies"]


def _available(value):
    return {p["id"]: p for p in value["policies"] + value["retained_policies"]}


def _point_count(kind, chosen):
    return (math.prod(len(p["envelope"]) for p in chosen) if kind == "chance"
            else sum(len(p["envelope"]) for p in chosen))


def _compose(params, action_id, action, branches, chosen, directions):
    continuation = []
    for (outcome, key, _), policy in zip(branches, chosen):
        branch = {"observation": outcome["observation"], "next": outcome["next"], "node": key,
                  "policy": policy["id"], "probability": outcome["probability"], "metrics": outcome["metrics"]}
        if "actual_consume" in outcome:
            branch["actual_consume"] = clone(outcome["actual_consume"])
        continuation.append(branch)
    points = []
    if action["kind"] == "chance":
        for environment in itertools.product(*(p["envelope"] for p in chosen)):
            metrics = {m: encoded(sum((rational(outcome["probability"]) *
                (rational(outcome["metrics"][m]) + rational(point["metrics"][m]))
                for (outcome, _, _), point in zip(branches, environment)), Fraction(0))) for m in directions}
            witness = {"kind": "chance", "branches": [{"observation": outcome["observation"],
                "point": point["id"]} for (outcome, _, _), point in zip(branches, environment)]}
            points.append(_point(metrics, witness))
    else:
        for (outcome, _, _), policy in zip(branches, chosen):
            for point in policy["envelope"]:
                metrics = {m: encoded(rational(outcome["metrics"][m]) + rational(point["metrics"][m]))
                           for m in directions}
                points.append(_point(metrics, {"kind": "adversarial", "observation": outcome["observation"],
                                              "point": point["id"]}))
    return _policy(params, action_id, continuation, _maximal_points(points, directions))


def _rebind(saved, branches):
    """Resolve every saved child through its freshly revalidated witness.

    Changed probabilities/metrics are recomputed by _compose. Changed observed
    branch structure or resource configurations reject the saved tree. Child
    witnesses remain available even when a new policy now dominates them.
    """
    old = saved["continuations"]
    if len(old) != len(branches) or len({b["observation"] for b in old}) != len(old):
        return None
    by_observation = {b["observation"]: b for b in old}
    selected = []
    for outcome, key, child in branches:
        prior = by_observation.get(outcome["observation"])
        if prior is None or prior["next"] != outcome["next"] or prior["node"] != key or child is None:
            return None
        identity = child["policy_rebindings"].get(prior["policy"], prior["policy"])
        policy = _available(child).get(identity)
        if policy is None:
            return None
        selected.append(policy)
    return selected


def _empty(params, status, reason, *, complete=False):
    return {"state": params["state"], "steps": params["steps"], "resources": clone(params["resources"]),
            "status": status, "complete": complete, "policies": [], "alternatives": [],
            "residuals": [] if complete else [{"kind": reason}], "reasons": [reason],
            "dominance_witnesses": {}, "order": ORDER,
            "retained_policies": [], "policy_rebindings": {},
            "retention": {"candidates": 0, "revalidated": 0, "enumeration_resumed": False},
            "work": {"policy_combinations": 0, "envelope_combinations": 0,
                     "retained_policy_combinations": 0, "retained_envelope_combinations": 0}}


def _value(reader, params):
    namespace, state, steps, resources = (params[k] for k in ("namespace", "state", "steps", "resources"))
    meta = _meta(reader, namespace)
    settings = _settings(reader.get(_key(namespace, "settings")))
    directions = meta["metrics"]
    raw = reader.get(C._key(namespace, "state", state))
    C.require(raw is not None, "declared information-state record was withdrawn")
    current = C.state_record(raw, directions, meta["actions"])
    guard = C._guard(reader, current["guard"])
    if current["safe"] is False or guard is False:
        return _empty(params, "infeasible", "state_guard", complete=True)
    if current["safe"] is None or guard is None:
        return _empty(params, "unknown", "state_guard_unknown")
    terminal = current["terminal"]
    if terminal is not None or steps == 0 and meta["boundary"] is not None:
        metrics = terminal if terminal is not None else meta["boundary"]
        reason = "terminal" if terminal is not None else "declared_horizon_boundary"
        result = _empty(params, "exact", reason, complete=True)
        result["policies"] = [_policy(params, None, [], [_point(metrics, {"kind": reason})])]
        return result
    if steps == 0:
        return _empty(params, "unknown", "undeclared_horizon_boundary")
    result = _empty(params, "infeasible", "no_feasible_continuation", complete=True)
    result["reasons"] = []
    if current["unresolved"]:
        result["residuals"].append({"kind": "state_alternatives_unknown"})
    retained = _retained(reader.get(retained_key(namespace, state, steps, resources)), params)
    result["retention"]["candidates"] = len(retained)
    candidates = []
    budget = settings["max_combinations"]
    for action_id in current["actions"]:
        raw_action = reader.get(C._key(namespace, "action", action_id))
        C.require(raw_action is not None, "declared action record was withdrawn")
        action = C.action_record(raw_action, directions, meta["capacities"], meta["states"])
        allowed = C._guard(reader, action["guard"])
        row = {"action": action_id, "status": "unknown", "known_combinations": 0,
               "evaluated_combinations": 0, "policies": [], "reasons": []}
        result["alternatives"].append(row)
        if action["enabled"] is False or allowed is False:
            row.update(status="infeasible", reasons=["action_guard"])
            continue
        if any(action["consume"][r] > resources[r] for r in resources):
            row.update(status="infeasible", reasons=["resource_guard"])
            continue
        if action["enabled"] is None or allowed is None:
            row["reasons"] = ["action_guard_unknown"]
            result["residuals"].append({"kind": "action_guard_unknown", "action": action_id})
            continue
        if not action["complete"]:
            row["reasons"] = ["outcome_coverage_unknown"]
            result["residuals"].append({"kind": "outcome_coverage_unknown", "action": action_id})
            continue
        branches = []
        for outcome in action["outcomes"]:
            if action["kind"] == "chance" and rational(outcome["probability"]) == 0:
                continue
            remaining = C.remaining_resources(resources, action, outcome)
            key = value_key(namespace, outcome["next"], steps - 1, remaining)
            child = reader.get(key) if reader.exists(key) else None
            branches.append((outcome, key, child))
        if any(child is not None and child["complete"] and not child["policies"] for _, _, child in branches):
            row.update(status="infeasible", reasons=["unsafe_or_infeasible_continuation"])
            continue
        incomplete = False
        for outcome, key, child in branches:
            if child is None or not child["complete"]:
                incomplete = True
                result["residuals"].append({"kind": "compilation_cap" if child is None else "unresolved_continuation",
                    "action": action_id, "observation": outcome["observation"], "node": key})
        if any(child is None or not child["policies"] for _, _, child in branches):
            row["reasons"] = ["unresolved_continuation"]
            continue
        options = [child["policies"] for _, _, child in branches]
        total = math.prod(len(group) for group in options)
        allowed_count = min(total, budget)
        row["known_combinations"] = total
        row["evaluated_combinations"] = allowed_count
        if allowed_count < total:
            incomplete = True
            result["residuals"].append({"kind": "combination_cap", "action": action_id,
                                        "known_combinations": total, "omitted_combinations": total - allowed_count})
        for chosen in itertools.islice(itertools.product(*options), allowed_count):
            budget -= 1
            result["work"]["policy_combinations"] += 1
            reader.record_work("frontier_policy_combinations")
            # An incomplete adversarial payoff envelope is NOT a feasible
            # candidate: omitted environment strategies could make it unsafe
            # under root limits or change its minimax value.
            point_count = _point_count(action["kind"], chosen)
            if point_count > settings["max_envelope_points"]:
                incomplete = True
                result["residuals"].append({"kind": "envelope_cap", "action": action_id,
                    "continuation": C.digest([p["id"] for p in chosen]), "required_combinations": point_count})
                continue
            result["work"]["envelope_combinations"] += point_count
            reader.record_work("frontier_envelope_combinations", point_count)
            policy = _compose(params, action_id, action, branches, chosen, directions)
            candidates.append(policy)
            row["policies"].append(policy["id"])
        for old_id, saved in sorted(retained.items()):
            if saved["action"] != action_id:
                continue
            chosen = _rebind(saved, branches)
            if chosen is None:
                continue
            point_count = _point_count(action["kind"], chosen)
            if point_count > settings["max_envelope_points"]:
                continue
            policy = _compose(params, action_id, action, branches, chosen, directions)
            candidates.append(policy)
            result["retained_policies"].append(policy)
            result["policy_rebindings"][old_id] = policy["id"]
            row["policies"].append(policy["id"])
            result["work"]["retained_policy_combinations"] += 1
            result["work"]["retained_envelope_combinations"] += point_count
            reader.record_work("frontier_retained_policy_combinations")
            reader.record_work("frontier_retained_envelope_combinations", point_count)
        row["policies"] = sorted(set(row["policies"]))
        row["status"] = "partial" if incomplete and row["policies"] else "unknown" if incomplete else "exact"
        row["reasons"] = ["unresolved_policy_combinations"] if incomplete else []
    unique = {}
    for policy in candidates:
        C.require(policy["id"] not in unique or canonical(unique[policy["id"]]) == canonical(policy),
                  "same concrete policy has inconsistent fresh payoffs")
        unique[policy["id"]] = policy
    result["retained_policies"] = sorted({p["id"]: p for p in result["retained_policies"]}.values(), key=lambda p: p["id"])
    result["retention"]["revalidated"] = len(result["policy_rebindings"])
    result["policies"], result["dominance_witnesses"] = _prune(list(unique.values()), directions)
    result["complete"] = not result["residuals"]
    result["status"] = ("exact" if result["complete"] else "partial") if result["policies"] else (
        "infeasible" if result["complete"] else "unknown")
    result["reasons"] = ["unresolved_policy_space"] if not result["complete"] else ([] if result["policies"] else ["no_feasible_continuation"])
    return result


def _frontier(reader, params):
    namespace = params["namespace"]
    meta = _meta(reader, namespace)
    _settings(reader.get(_key(namespace, "settings")))
    query = reader.get(C._key(namespace, "query"))
    C._validate_query(query, meta)
    key = value_key(namespace, query["state"], query["steps"], query["resources"])
    result = reader.get(key) if reader.exists(key) else _empty(query, "unknown", "compilation_cap")
    return {**result, "node": key}


def _within(envelope, limits, directions):
    return all(all(rational(p["metrics"][m]) <= rational(limit) if directions[m] == "min"
                   else rational(p["metrics"][m]) >= rational(limit) for m, limit in limits.items())
               for p in envelope)


def _selection(reader, params):
    namespace = params["namespace"]
    meta = _meta(reader, namespace)
    frontier = reader.get(_key(namespace, "frontier"))
    preference = preference_record(reader.get(C._key(namespace, "preference")), meta["metrics"])
    limits = limits_record(reader.get(_key(namespace, "limits")), meta["metrics"])
    feasible, worst = [], {}
    for policy in frontier["policies"]:
        if not _within(policy["envelope"], limits, meta["metrics"]):
            continue
        feasible.append(policy)
        worst[policy["id"]] = max(policy["envelope"], key=lambda p: (
            C._objective(p["metrics"], meta["metrics"], preference), _vector(p["metrics"], meta["metrics"]), p["id"]))
    selected = min(feasible, key=lambda p: (C._objective(worst[p["id"]]["metrics"], meta["metrics"], preference), p["id"])) if feasible else None
    point = None if selected is None else worst[selected["id"]]
    return {"state": frontier["state"], "steps": frontier["steps"], "resources": frontier["resources"],
            "status": ("exact" if frontier["complete"] else "partial") if selected else (
                "infeasible" if frontier["complete"] else "unknown"),
            "selected": None if selected is None else selected["action"],
            "selected_policy": None if selected is None else selected["id"],
            "metrics": None if point is None else point["metrics"],
            "objective": None if point is None else [encoded(v) for v in C._objective(point["metrics"], meta["metrics"], preference)],
            "worst_point": point, "continuations": [] if selected is None else selected["continuations"],
            "envelope": [] if selected is None else selected["envelope"],
            "frontier_node": frontier["node"], "frontier_complete": frontier["complete"],
            "known_frontier_size": len(frontier["policies"]), "eligible_policies": [p["id"] for p in feasible],
            "limits": limits, "preference": preference, "order": ORDER,
            "scope": "declared finite deterministic contingent policies; complete payoff envelopes; monotone metric limits"}


def register(registry):
    registry.register(VALUE_OP, VERSION, _value)
    registry.register(FRONTIER_OP, VERSION, _frontier)
    registry.register(SELECT_OP, VERSION, _selection)
    return registry


class Frontier:
    """A maintained view of an existing Planner's model, not another model owner."""
    def __init__(self, planner):
        C.require(type(planner) is C.Planner, "existing contingent Planner required")
        self.planner = planner
        self.runtime = planner.runtime
        self.namespace = planner.namespace

    @property
    def root_key(self):
        return _key(self.namespace, "selection")

    @property
    def frontier_key(self):
        return _key(self.namespace, "frontier")

    @property
    def limits_key(self):
        return _key(self.namespace, "limits")

    def node_key(self, state, steps, resources):
        return value_key(self.namespace, state, steps, resources)

    def _value_definitions(self, before):
        meta = before["facts"].get(C._key(self.namespace, "model"))
        _model_record(meta)
        definitions = {}
        for key, raw in before["definitions"].items():
            definition = Definition.from_record(raw)
            params = definition.params
            if definition.op != C.VALUE_OP or definition.version != C.VERSION or type(params) is not dict or params.get("namespace") != self.namespace:
                continue
            C.require(set(params) == {"namespace", "state", "steps", "resources"}
                      and key == C.value_key(self.namespace, params["state"], params["steps"], params["resources"]),
                      "malformed declared contingent computation")
            C._validate_query({k: params[k] for k in ("state", "steps", "resources")}, meta)
            definitions[self.node_key(params["state"], params["steps"], params["resources"])] = Definition(VALUE_OP, VERSION, params)
        return definitions

    def _retained_updates(self, plan, before):
        C.require(plan["snapshot_sha256"] == self.runtime.snapshot_sha256
                  and plan["revision"] == before["revision"], "retention requires the current coherent plan")
        updates = {}
        for receipt in plan["nodes"].values():
            value = receipt["value"]
            params = {k: value[k] for k in ("state", "steps", "resources")}
            key = retained_key(self.namespace, **params)
            previous = before["facts"].get(key)
            policies = clone(_retained(previous, params))
            for policy in _available(value).values():
                policies[policy["id"]] = _description(policy)
            if not policies:
                continue
            record = {"schema": RETAINED_SCHEMA, "policies": policies}
            if canonical(record) != canonical(previous):
                updates[key] = record
        return updates

    def retention_updates(self, plan):
        """Return ordinary fact updates that a caller may atomically journal.

        No payoff value is persisted. Every stored action/observation tree is
        interpreted again against the current state, model, guards and budget.
        """
        self.validate_current(plan)
        return self._retained_updates(plan, self.runtime.export())

    def checkpoint(self, plan=None):
        """Retain complete discovered trees; this does not resume enumeration."""
        plan = self.solve() if plan is None else plan
        updates = self.retention_updates(plan)
        if updates:
            self.runtime.update(updates, expected_revision=plan["revision"])
        return {"updated_nodes": len(updates), "snapshot_sha256": self.runtime.snapshot_sha256,
                "enumeration_resumed": False}

    def attach(self, *, max_combinations=10000, max_envelope_points=10000, limits=None):
        settings = _settings({"schema": SETTINGS_SCHEMA,
            "interpreter": {"op": VALUE_OP, "version": VERSION, "source_sha256": SOURCE_SHA256},
            "max_combinations": max_combinations, "max_envelope_points": max_envelope_points})
        before = self.runtime.export()
        meta = before["facts"].get(C._key(self.namespace, "model"))
        _model_record(meta)
        prefix = self.namespace + "/pareto/"
        owned = {k for k in before["facts"] | before["definitions"] if k.startswith(prefix)}
        previous = before["facts"].get(_key(self.namespace, "settings"))
        C.require(not owned or type(previous) is dict and previous.get("schema") == SETTINGS_SCHEMA,
                  "frontier namespace contains another owner")
        retained_updates = {}
        if previous is not None and previous.get("interpreter") == settings["interpreter"]:
            # Take the old feasible cut before changing enumeration order/caps.
            # Capture occurs in the same final update as the new settings.
            plan = self.solve()
            before = self.runtime.export()
            meta = before["facts"].get(C._key(self.namespace, "model"))
            owned = {k for k in before["facts"] | before["definitions"] if k.startswith(prefix)}
            retained_updates = self._retained_updates(plan, before)
        definitions = {self.root_key: Definition(SELECT_OP, VERSION, {"namespace": self.namespace}),
                       self.frontier_key: Definition(FRONTIER_OP, VERSION, {"namespace": self.namespace})}
        definitions.update(self._value_definitions(before))
        facts = {_key(self.namespace, "settings"): settings, self.limits_key: limits_record(limits, meta["metrics"])}
        facts.update({k: v for k, v in before["facts"].items() if k.startswith(_key(self.namespace, "retained") + "/")})
        facts.update(retained_updates)
        return self.runtime.update(facts, definitions=definitions,
            remove=sorted(k for k in owned & before["facts"].keys() if k not in facts),
            remove_definitions=sorted(k for k in owned & before["definitions"].keys() if k not in definitions),
            expected_revision=before["revision"])

    def set_limits(self, limits):
        meta = self.planner._meta()
        return self.runtime.update({self.limits_key: limits_record(limits, meta.value["metrics"])}, expected_revision=meta.revision)

    def reweight(self, preference):
        return self.planner.reweight(preference)

    def _query(self, start, resources, steps):
        self.planner.prepare_query(start, resources=resources, steps=steps)
        before = self.runtime.export()
        if _key(self.namespace, "settings") not in before["facts"]:
            return  # solve reports the explicit reattachment requirement.
        wanted = self._value_definitions(before)
        definitions = {}
        for key, definition in wanted.items():
            C.require(key not in before["facts"], "frontier computation was replaced by an input")
            existing = before["definitions"].get(key)
            C.require(existing is None or canonical(existing) == canonical(definition.to_record()),
                      "frontier computation was replaced by another evaluator")
            if existing is None:
                definitions[key] = definition
        removed = sorted(k for k in before["definitions"]
                         if k.startswith(self.namespace + "/pareto/value/") and k not in wanted)
        if definitions or removed:
            self.runtime.update(definitions=definitions, remove_definitions=removed,
                                expected_revision=before["revision"])

    def solve(self, start=None, *, resources=None, steps=None):
        self._query(start, resources, steps)
        cut = self.runtime.snapshot_sha256
        try:
            root = self.runtime.demand(self.root_key)
        except KeyError as error:
            if error.args == (self.root_key,):
                raise ContractError("frontier is not attached; attach after model reconfiguration") from error
            raise
        C.require(root.definition == Definition(SELECT_OP, VERSION, {"namespace": self.namespace}).identity,
                  "frontier selection root is not the declared interpreter")
        frontier = self.runtime.demand(self.frontier_key)
        C.require(frontier.definition == Definition(FRONTIER_OP, VERSION, {"namespace": self.namespace}).identity,
                  "frontier root is not the declared interpreter")
        nodes, pending = {}, deque([frontier])
        prefix = self.namespace + "/pareto/value/"
        while pending:
            receipt = pending.popleft()
            for dependency in receipt.dependencies:
                if dependency.kind == "read" and dependency.key.startswith(prefix) and dependency.key not in nodes:
                    child = self.runtime.demand(dependency.key)
                    value = child.value
                    C.require(type(value) is dict and {"state", "steps", "resources"} <= set(value), "malformed frontier computation")
                    params = {"namespace": self.namespace, **{k: value[k] for k in ("state", "steps", "resources")}}
                    C.require(child.definition == Definition(VALUE_OP, VERSION, params).identity
                              and child.node_id == self.node_key(value["state"], value["steps"], value["resources"]),
                              "frontier computation was replaced by another evaluator or input")
                    nodes[dependency.key] = child.to_record()
                    pending.append(child)
        sources = {name: self.runtime.demand(C._key(self.namespace, name)).to_record() for name in ("model", "query", "preference")}
        sources.update({name: self.runtime.demand(_key(self.namespace, name)).to_record() for name in ("settings", "limits")})
        if cut != self.runtime.snapshot_sha256:
            raise RevisionConflict("context changed during contingent frontier synthesis")
        feasible = root.value["selected_policy"] is not None
        return {"schema": SCHEMA, "snapshot_sha256": cut, "revision": root.revision,
                "root": root.to_record(), "frontier": frontier.to_record(), "nodes": nodes, "sources": sources,
                "claim": {"feasible": feasible, "frontier_complete": frontier.value["complete"],
                          "optimal_in_declared_model": feasible and frontier.value["complete"],
                          "infeasible_in_declared_model": not feasible and frontier.value["complete"],
                          "frontier_order": ORDER, "policy_class": "deterministic observation-contingent policies",
                          "unbounded_optimality": False, "external_model_truth": False}}

    def validate_current(self, plan):
        C.require(canonical(plan) == canonical(self.solve()), "stale or altered contingent frontier plan")
        return {"current": True, "snapshot_sha256": plan["snapshot_sha256"]}

    def audit_cold(self, plan):
        C.require(plan["snapshot_sha256"] == self.runtime.snapshot_sha256, "cold audit requires current frontier plan")
        cold = Frontier(C.Planner(self.runtime.cold_runtime(), self.namespace)).solve()
        C.require(canonical(cold) == canonical(plan), "incremental contingent frontier differs from cold evaluation")
        return {"verified": True, "nodes": len(cold["nodes"]), "scope": "registered frontier interpreter at this snapshot"}

    def continuation(self, plan, observation, *, node=None, policy_id=None):
        """Follow the chosen witness; local reoptimization can violate a root limit."""
        self.validate_current(plan)
        if node is None:
            node = plan["root"]["value"]["frontier_node"]
            policy_id = plan["root"]["value"]["selected_policy"] if policy_id is None else policy_id
        C.require(node in plan["nodes"] and policy_id is not None, "no selected contingent policy")
        policy = _available(plan["nodes"][node]["value"]).get(policy_id)
        C.require(policy is not None, "continuation policy is not in the checked plan")
        branch = next((b for b in policy["continuations"] if b["observation"] == observation), None)
        C.require(branch is not None, "observation is not a declared continuation")
        child = _available(plan["nodes"][branch["node"]]["value"]).get(branch["policy"])
        C.require(child is not None, "continuation witness is absent")
        return {"node": branch["node"], "policy": clone(child)}

    def counterfactual(self, updates=None, *, remove=()):
        baseline = self.runtime.fork()
        original = Frontier(C.Planner(baseline, self.namespace)).solve()
        alternative = baseline.fork()
        alternative.update(updates, remove=remove)
        changed = Frontier(C.Planner(alternative, self.namespace)).solve()
        return {"base": original, "alternative": changed, "applied_to_live": False}
