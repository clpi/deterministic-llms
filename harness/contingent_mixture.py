"""Exact revealed randomization over the existing contingent policy frontier.

The geometry is a simplex intersected with robust expected-metric limits. It is
maintained independently of preference. Selection evaluates all known vertices
using each policy's actual worst attainable vector under the current objective.
The environment observes the sampled complete policy; hidden randomization and
correlated game strategies require a different model. No randomness or effect
is performed here. draw/draw_index interpret an explicitly supplied observation.
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
import hashlib
import itertools
import math
from pathlib import Path

import contingent_policy as C
import contingent_frontier as F
from incremental_policy import encoded, preference_record, rational
from incremental_runtime import ContractError, Definition, RevisionConflict, canonical, clone

SCHEMA = "prlm.contingent-mixture.v1"
SETTINGS_SCHEMA = "prlm.contingent-mixture-settings.v1"
GEOMETRY_OP = "prlm.contingent-mixture-geometry"
SELECT_OP = "prlm.contingent-mixture-selection"
VERSION = "1"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
INFORMATION = "environment observes the sampled complete deterministic policy"


def _key(namespace, kind):
    return namespace + "/mixture/" + kind


def _settings(value):
    C.require(type(value) is dict and set(value) == {"schema", "interpreter", "max_bases", "information"}
              and value["schema"] == SETTINGS_SCHEMA and value["information"] == INFORMATION,
              "malformed revealed-mixture settings")
    C.require(value["interpreter"] == {"op": GEOMETRY_OP, "version": VERSION, "source_sha256": SOURCE_SHA256},
              "mixture interpreter source pin changed; reattach and requalify")
    C.require(type(value["max_bases"]) is int and value["max_bases"] >= 0, "nonnegative mixture basis cap required")
    return value


def _solve_square(matrix, rhs):
    """Exact unique solution, or None for a singular proposed basis."""
    n = len(rhs)
    rows = [[Fraction(x) for x in row] + [Fraction(y)] for row, y in zip(matrix, rhs)]
    for column in range(n):
        pivot = next((i for i in range(column, n) if rows[i][column]), None)
        if pivot is None:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        rows[column] = [x / divisor for x in rows[column]]
        for i in range(n):
            if i == column:
                continue
            multiplier = rows[i][column]
            if multiplier:
                rows[i] = [x - multiplier * y for x, y in zip(rows[i], rows[column])]
    return [row[-1] for row in rows]


def _geometry(reader, params):
    namespace = params["namespace"]
    meta = F._meta(reader, namespace)
    settings = _settings(reader.get(_key(namespace, "settings")))
    F._settings(reader.get(F._key(namespace, "settings")))
    frontier = reader.get(F._key(namespace, "frontier"))
    limits = F.limits_record(reader.get(F._key(namespace, "limits")), meta["metrics"])
    return mixture_geometry(frontier, meta["metrics"], limits, settings["max_bases"], reader.record_work)


def mixture_geometry(frontier, directions, limits, max_bases, record_work=None):
    """Shared exact rational geometry over any complete-envelope policy view.

    The caller supplies validated metrics, envelopes and monotone limits.
    This function owns no Runtime, model store, random source or effect.
    """
    record_work = (lambda name, amount=1: None) if record_work is None else record_work
    names = sorted(limits)
    policies = sorted(frontier["policies"], key=lambda p: p["id"])
    sign = {m: 1 if directions[m] == "min" else -1 for m in names}
    # These coordinate extrema are bound coefficients, never reported as an
    # attainable payoff vector. Each limit must hold against all strategies.
    columns = {p["id"]: {m: max(sign[m] * rational(point["metrics"][m]) for point in p["envelope"])
                             for m in names} for p in policies}
    bounds = {m: sign[m] * rational(limits[m]) for m in names}
    n, m = len(policies), len(names)
    total = sum(math.comb(n, k) * math.comb(m, k - 1) for k in range(1, min(n, m + 1) + 1))
    processed = 0
    vertices = {}
    singular, infeasible, duplicates = 0, 0, 0
    budget = max_bases
    for k in range(1, min(n, m + 1) + 1):
        if processed >= budget:
            break
        for support in itertools.combinations(policies, k):
            if processed >= budget:
                break
            ids = [p["id"] for p in support]
            for active in itertools.combinations(names, k - 1):
                if processed >= budget:
                    break
                processed += 1
                record_work("mixture_bases")
                matrix = [[Fraction(1)] * k] + [[columns[pid][metric] for pid in ids] for metric in active]
                rhs = [Fraction(1)] + [bounds[metric] for metric in active]
                solution = _solve_square(matrix, rhs)
                if solution is None:
                    singular += 1
                    continue
                if any(weight < 0 for weight in solution):
                    infeasible += 1
                    continue
                values = {metric: sum((weight * columns[pid][metric] for pid, weight in zip(ids, solution)), Fraction(0))
                          for metric in names}
                if any(values[metric] > bounds[metric] for metric in names):
                    infeasible += 1
                    continue
                weights = [{"policy": pid, "weight": encoded(weight)} for pid, weight in zip(ids, solution) if weight > 0]
                vertex_id = C.digest(weights)
                if vertex_id in vertices:
                    duplicates += 1
                    continue
                vertices[vertex_id] = {"id": vertex_id, "weights": weights,
                    "basis_support": ids, "basis_limits": list(active),
                    "active_limits": [metric for metric in names if values[metric] == bounds[metric]],
                    "robust_limit_values": {metric: encoded(sign[metric] * values[metric]) for metric in names},
                    "uniform_index_bound": math.lcm(*(rational(row["weight"]).denominator for row in weights))}
    geometry_complete = processed == total
    complete = frontier["complete"] and geometry_complete
    residuals = []
    if not frontier["complete"]:
        residuals.append({"kind": "pure_frontier_incomplete", "node": frontier["node"]})
    if not geometry_complete:
        residuals.append({"kind": "basis_cap", "total_bases": total, "processed_bases": processed,
                          "unprocessed_bases": total - processed})
    ordered = sorted(vertices.values(), key=lambda v: v["id"])
    return {"state": frontier["state"], "steps": frontier["steps"], "resources": frontier["resources"],
            "frontier_node": frontier["node"], "policies": [p["id"] for p in policies],
            "directions": directions, "limits": limits,
            "oriented_limit_coefficients": {pid: {metric: encoded(v) for metric, v in row.items()} for pid, row in columns.items()},
            "vertices": ordered, "total_bases": total, "processed_bases": processed,
            "geometry_complete": geometry_complete, "frontier_complete": frontier["complete"], "complete": complete,
            "status": ("exact" if complete else "partial") if ordered else ("infeasible" if complete else "unknown"),
            "residuals": residuals, "information": INFORMATION,
            "work": {"bases": processed, "singular_bases": singular, "infeasible_bases": infeasible,
                     "duplicate_vertices": duplicates}}


def _select(reader, params):
    namespace = params["namespace"]
    meta = F._meta(reader, namespace)
    geometry = reader.get(_key(namespace, "geometry"))
    frontier = reader.get(F._key(namespace, "frontier"))
    preference = preference_record(reader.get(C._key(namespace, "preference")), meta["metrics"])
    return mixture_selection(geometry, frontier, meta["metrics"], preference, reader.record_work)


def mixture_selection(geometry, frontier, directions, preference, record_work=None):
    """Select a revealed mixture using the same actual envelope witnesses.

    Preference changes do not rebuild geometry or contingent policies.
    """
    record_work = (lambda name, amount=1: None) if record_work is None else record_work
    policies = {p["id"]: p for p in frontier["policies"]}
    worst = {pid: max(policies[pid]["envelope"], key=lambda point: (
        C._objective(point["metrics"], directions, preference), F._vector(point["metrics"], directions), point["id"]))
        for pid in geometry["policies"]}
    rows = []
    for vertex in geometry["vertices"]:
        record_work("mixture_vertex_objectives")
        metrics = {metric: encoded(sum((rational(weight["weight"]) * rational(worst[weight["policy"]]["metrics"][metric])
            for weight in vertex["weights"]), Fraction(0))) for metric in directions}
        objective = [encoded(value) for value in C._objective(metrics, directions, preference)]
        rows.append({"vertex": vertex, "attainable_metrics": metrics, "objective": objective})
    selected = min(rows, key=lambda row: (tuple(rational(v) for v in row["objective"]), row["vertex"]["id"])) if rows else None
    vertex = None if selected is None else selected["vertex"]
    members = [] if vertex is None else [{"policy": row["policy"], "action": policies[row["policy"]]["action"],
        "weight": row["weight"], "worst_point": worst[row["policy"]]} for row in vertex["weights"]]
    return {"status": geometry["status"], "selected": None if vertex is None else vertex["id"],
            "weights": [] if vertex is None else vertex["weights"], "members": members,
            "attainable_metrics": None if selected is None else selected["attainable_metrics"],
            "objective": None if selected is None else selected["objective"],
            "robust_limit_values": None if vertex is None else vertex["robust_limit_values"],
            "uniform_index_bound": None if vertex is None else vertex["uniform_index_bound"],
            "randomization_required": vertex is not None and len(vertex["weights"]) > 1,
            "complete": geometry["complete"], "frontier_node": geometry["frontier_node"],
            "preference": preference, "limits": geometry["limits"], "information": INFORMATION,
            "scope": "revealed distributions over declared deterministic contingent policies; robust expected limits"}


def register(registry):
    registry.register(GEOMETRY_OP, VERSION, _geometry)
    registry.register(SELECT_OP, VERSION, _select)
    return registry


class Mixture:
    """A simplex interpretation over an existing Frontier, sharing all its facts."""
    def __init__(self, frontier):
        C.require(type(frontier) is F.Frontier, "existing contingent Frontier required")
        self.frontier = frontier
        self.runtime = frontier.runtime
        self.namespace = frontier.namespace

    @property
    def root_key(self):
        return _key(self.namespace, "selection")

    @property
    def geometry_key(self):
        return _key(self.namespace, "geometry")

    def attach(self, *, max_bases=100000):
        settings = _settings({"schema": SETTINGS_SCHEMA,
            "interpreter": {"op": GEOMETRY_OP, "version": VERSION, "source_sha256": SOURCE_SHA256},
            "max_bases": max_bases, "information": INFORMATION})
        before = self.runtime.export()
        F._model_record(before["facts"].get(C._key(self.namespace, "model")))
        expected = Definition(F.FRONTIER_OP, F.VERSION, {"namespace": self.namespace}).to_record()
        C.require(before["definitions"].get(self.frontier.frontier_key) == expected,
                  "attach the declared contingent frontier first")
        prefix = self.namespace + "/mixture/"
        owned = {k for k in before["facts"] | before["definitions"] if k.startswith(prefix)}
        previous = before["facts"].get(_key(self.namespace, "settings"))
        C.require(not owned or type(previous) is dict and previous.get("schema") == SETTINGS_SCHEMA,
                  "mixture namespace contains another owner")
        facts = {_key(self.namespace, "settings"): settings}
        definitions = {self.geometry_key: Definition(GEOMETRY_OP, VERSION, {"namespace": self.namespace}),
                       self.root_key: Definition(SELECT_OP, VERSION, {"namespace": self.namespace})}
        return self.runtime.update(facts, definitions=definitions,
            remove=sorted(k for k in owned & before["facts"].keys() if k not in facts),
            remove_definitions=sorted(k for k in owned & before["definitions"].keys() if k not in definitions),
            expected_revision=before["revision"])

    def reweight(self, preference):
        return self.frontier.reweight(preference)

    def set_limits(self, limits):
        return self.frontier.set_limits(limits)

    def solve(self, start=None, *, resources=None, steps=None):
        self.frontier._query(start, resources, steps)
        cut = self.runtime.snapshot_sha256
        try:
            root = self.runtime.demand(self.root_key)
        except KeyError as error:
            if error.args == (self.root_key,):
                raise ContractError("mixture is not attached; reattach after model reconfiguration") from error
            raise
        C.require(root.definition == Definition(SELECT_OP, VERSION, {"namespace": self.namespace}).identity,
                  "mixture selection root is not the declared interpreter")
        geometry = self.runtime.demand(self.geometry_key)
        C.require(geometry.definition == Definition(GEOMETRY_OP, VERSION, {"namespace": self.namespace}).identity,
                  "mixture geometry is not the declared interpreter")
        frontier = self.runtime.demand(self.frontier.frontier_key)
        C.require(frontier.definition == Definition(F.FRONTIER_OP, F.VERSION, {"namespace": self.namespace}).identity,
                  "mixture source frontier is not the declared interpreter")
        nodes, pending = {}, deque([frontier])
        prefix = self.namespace + "/pareto/value/"
        while pending:
            receipt = pending.popleft()
            for dependency in receipt.dependencies:
                if dependency.kind == "read" and dependency.key.startswith(prefix) and dependency.key not in nodes:
                    child = self.runtime.demand(dependency.key)
                    value = child.value
                    C.require(type(value) is dict and {"state", "steps", "resources"} <= set(value), "malformed source frontier computation")
                    params = {"namespace": self.namespace, **{k: value[k] for k in ("state", "steps", "resources")}}
                    C.require(child.definition == Definition(F.VALUE_OP, F.VERSION, params).identity
                              and child.node_id == self.frontier.node_key(value["state"], value["steps"], value["resources"]),
                              "mixture source frontier was replaced by an input or another interpreter")
                    nodes[dependency.key] = child.to_record()
                    pending.append(child)
        sources = {name: self.runtime.demand(C._key(self.namespace, name)).to_record()
                   for name in ("model", "query", "preference")}
        sources.update({name: self.runtime.demand(F._key(self.namespace, name)).to_record() for name in ("settings", "limits")})
        sources["mixture_settings"] = self.runtime.demand(_key(self.namespace, "settings")).to_record()
        if cut != self.runtime.snapshot_sha256:
            raise RevisionConflict("context changed during mixture synthesis")
        feasible = root.value["selected"] is not None
        return {"schema": SCHEMA, "snapshot_sha256": cut, "revision": root.revision,
                "root": root.to_record(), "geometry": geometry.to_record(), "frontier": frontier.to_record(),
                "nodes": nodes, "sources": sources,
                "claim": {"feasible": feasible, "optimal_in_declared_mixture_class": feasible and geometry.value["complete"],
                          "infeasible_in_declared_mixture_class": not feasible and geometry.value["complete"],
                          "geometry_complete": geometry.value["geometry_complete"],
                          "pure_frontier_complete": geometry.value["frontier_complete"],
                          "information": INFORMATION, "actual_randomness_established": False,
                          "unbounded_optimality": False, "external_model_truth": False}}

    def validate_current(self, plan):
        C.require(canonical(plan) == canonical(self.solve()), "stale or altered contingent mixture plan")
        return {"current": True, "snapshot_sha256": plan["snapshot_sha256"]}

    def audit_cold(self, plan):
        C.require(plan["snapshot_sha256"] == self.runtime.snapshot_sha256, "cold audit requires current mixture plan")
        cold = Mixture(F.Frontier(C.Planner(self.runtime.cold_runtime(), self.namespace))).solve()
        C.require(canonical(cold) == canonical(plan), "incremental mixture differs from cold evaluation")
        return {"verified": True, "scope": "registered mixture interpreter at this snapshot"}

    def _draw(self, plan, u):
        selected = plan["root"]["value"]
        C.require(selected["selected"] is not None, "no feasible mixture to draw")
        C.require(0 <= u < 1, "draw must be an exact rational in [0,1)")
        cursor = Fraction(0)
        chosen = None
        for row in selected["weights"]:
            upper = cursor + rational(row["weight"])
            if cursor <= u < upper:
                chosen = row
                break
            cursor = upper
        C.require(chosen is not None, "mixture weights did not cover the recorded draw")
        policy = next(p for p in plan["frontier"]["value"]["policies"] if p["id"] == chosen["policy"])
        return {"schema": "prlm.contingent-mixture-draw.v1", "snapshot_sha256": plan["snapshot_sha256"],
                "geometry_evidence": plan["geometry"]["evidence_identity"], "mixture": selected["selected"],
                "draw": encoded(u), "interval": [encoded(cursor), encoded(upper)],
                "probability": chosen["weight"], "node": selected["frontier_node"], "policy": clone(policy),
                "information": INFORMATION, "effect_authorized": False, "randomness_authenticated": False}

    def draw(self, plan, rational_u):
        self.validate_current(plan)
        return self._draw(plan, rational(rational_u))

    def draw_index(self, plan, index):
        """Interpret a supplied integer; a uniform source would realize exact weights."""
        self.validate_current(plan)
        bound = plan["root"]["value"]["uniform_index_bound"]
        C.require(type(index) is int and type(bound) is int and 0 <= index < bound,
                  "draw index must lie in the declared finite uniform domain")
        return {**self._draw(plan, Fraction(index, bound)), "index": index, "uniform_index_bound": bound}

    def counterfactual(self, updates=None, *, remove=()):
        baseline = self.runtime.fork()
        original = Mixture(F.Frontier(C.Planner(baseline, self.namespace))).solve()
        alternative = baseline.fork()
        alternative.update(updates, remove=remove)
        changed = Mixture(F.Frontier(C.Planner(alternative, self.namespace))).solve()
        return {"base": original, "alternative": changed, "applied_to_live": False}
