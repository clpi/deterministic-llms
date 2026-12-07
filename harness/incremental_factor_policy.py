"""Incremental Pareto elimination of finite, interacting scoped factors.

A balanced factor tree is compiled into the existing Runtime. Each subtree
retains its shared-variable separator; Pareto elimination compares rows only
under the same separator assignment. Factors may therefore express genuine
interactions, constraints, and guarded evidence without an independent-choice
assumption. Metrics compose by the explicitly declared sum law.

Join budgets count visited row pairs. Raising a budget resumes a previous pair
cursor if both child tables and the interpretation are unchanged. The Runtime
checks this derivative by default; disabling that check trusts this versioned
implementation and avoids reference recomputation. Cold recovery rebuilds
caches. There is no separate history, authorization system, or persistence store.
"""
from __future__ import annotations

from collections import defaultdict
from bisect import bisect_left, bisect_right
from fractions import Fraction
import hashlib
import math
from pathlib import Path

import incremental_runtime as R
import incremental_policy as P
import pareto_policy as A

SCHEMA = "prlm.incremental-factor-policy.v2"
DOMAIN_SCHEMA = "prlm.factor-domain.v2"
SPEC_SCHEMA = "prlm.factor-spec.v2"
NODE_SCHEMA = "prlm.factor-table.v1"
VALUE_OP = "prlm.factor-table"
SELECT_OP = "prlm.factor-selection"
VERSION = "2"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
PRUNER_SHA256 = hashlib.sha256(Path(A.__file__).read_bytes()).hexdigest()
COMPOSITION = "sum-of-scoped-factors"


def require(value, message):
    if not value:
        raise R.ContractError(message)


def _pin():
    return {"op": VALUE_OP, "version": VERSION, "source_sha256": SOURCE_SHA256,
            "pareto_pruner_sha256": PRUNER_SHA256}


def _key(namespace, part, item=None):
    return namespace + "/factor/" + part + ("/" + item.encode().hex() if item is not None else "")


def _metrics(value):
    require(type(value) is dict and bool(value), "nonempty metric directions required")
    for name, direction in value.items():
        R._label(name)
        require(direction in ("min", "max"), "metric direction must be min or max")
    return dict(sorted(value.items()))


def _variables(value):
    require(type(value) is dict, "finite variable mapping required")
    for name, options in value.items():
        R._label(name)
        require(type(options) is list and bool(options), "nonempty variable option list required")
        for option in options:
            R._label(option)
        require(len(set(options)) == len(options), "duplicate variable option")
    return {name: sorted(options) for name, options in sorted(value.items())}


def _observer(value, metrics):
    """Declare which coordinates users observe and which may not be ordered.

    Compiler accumulators can constrain feasibility without becoming public
    objectives. Improving such an accumulator must not erase the canonical
    representative of an equal public vector. Protected coordinates compare
    only for equality, permitting nonmonotone root predicates.
    """
    if value is None:
        return None
    require(type(value) is dict and set(value) == {"public", "protected"},
            "exact public/protected observer required")
    for name in ("public", "protected"):
        items = value[name]
        require(type(items) is list and all(type(m) is str and m in metrics for m in items)
                and len(items) == len(set(items)), "distinct declared observer coordinates required")
    require(bool(value["public"]) and not set(value["public"]) & set(value["protected"]),
            "nonempty public objectives and separate protected channels required")
    return {name: sorted(value[name]) for name in ("public", "protected")}


def row(assignment, metrics=None, *, status="eligible", guards=()):
    """Construct a factor row; domain validation fixes its complete metric shape."""
    require(type(guards) in (tuple, list), "finite guard sequence required")
    return R.clone({"assignment": assignment, "metrics": {} if metrics is None else metrics,
                    "status": status, "guards": list(guards)})


def table(scope, rows, *, default="ineligible"):
    require(type(scope) in (tuple, list), "finite factor scope required")
    return R.clone({"scope": list(scope), "rows": rows, "default": default})


def _factor(value, variables, metrics):
    require(type(value) is dict and set(value) == {"scope", "rows", "default"}, "exact factor schema required")
    scope = value["scope"]
    require(type(scope) is list and all(type(v) is str and v in variables for v in scope)
            and len(scope) == len(set(scope)), "factor scope must name distinct variables")
    require(value["default"] in ("ineligible", "unknown"), "omitted rows must be explicitly ineligible or unknown")
    require(type(value["rows"]) is list, "finite factor rows required")
    result, seen = [], set()
    for raw in value["rows"]:
        require(type(raw) is dict and set(raw) == {"assignment", "metrics", "status", "guards"}, "exact factor row required")
        assignment = raw["assignment"]
        require(type(assignment) is dict and set(assignment) == set(scope)
                and all(type(option) is str and option in variables[var] for var, option in assignment.items()),
                "factor row assignment escapes its declared domain")
        key = R.canonical(assignment)
        require(key not in seen, "duplicate factor assignment")
        seen.add(key)
        require(raw["status"] in ("eligible", "ineligible", "unknown"), "invalid factor row status")
        require(type(raw["metrics"]) is dict and set(raw["metrics"]) <= set(metrics), "undeclared factor metric")
        values = {m: P.encoded(P.rational(raw["metrics"].get(m, 0))) for m in metrics}
        guards = raw["guards"]
        require(type(guards) is list and all(type(g) is str and g for g in guards)
                and len(guards) == len(set(guards)), "distinct guard roots required")
        result.append({"assignment": dict(sorted(assignment.items())), "metrics": values,
                       "status": raw["status"], "guards": sorted(guards)})
    return {"scope": sorted(scope), "rows": sorted(result, key=lambda r: R.canonical(r["assignment"])),
            "default": value["default"]}


def domain(variables, metrics, factors, *, order=None, context=None, observer=None):
    """A complete finite factorization; row omission semantics are explicit."""
    variables, metrics = _variables(R.clone(variables)), _metrics(R.clone(metrics))
    require(type(factors) is dict, "named finite factors required")
    for name in factors:
        R._label(name)
    factors = {name: _factor(R.clone(value), variables, metrics) for name, value in sorted(factors.items())}
    order = sorted(factors) if order is None else R.clone(order)
    require(type(order) is list and all(type(name) is str for name in order)
            and len(order) == len(factors) and set(order) == set(factors),
            "factor order must include every factor exactly once")
    context = {} if context is None else R.clone(context)
    require(type(context) is dict, "explicit factorization context required")
    return {"schema": DOMAIN_SCHEMA, "composition": COMPOSITION, "variables": variables,
            "metrics": metrics, "factors": factors, "order": order, "context": context,
            "observer": _observer(observer, metrics)}


def validate_domain(value):
    R.canonical(value)
    require(type(value) is dict and set(value) == {"schema", "composition", "variables", "metrics", "factors", "order", "context", "observer"}
            and value["schema"] == DOMAIN_SCHEMA and value["composition"] == COMPOSITION,
            "exact finite scoped-factor domain required")
    return domain(value["variables"], value["metrics"], value["factors"], order=value["order"], context=value["context"], observer=value["observer"])


def from_additive(value):
    """Lower the existing independently additive law, retaining its original IDs.

    The original certificate and canonical digest remain separate evidence. This
    adapter does not assert that an arbitrary interacting problem is additive.
    """
    R.canonical(value)
    original = A.validate_domain(value)
    variables, factors = {}, {}
    for group in original["groups"]:
        name = group["id"]
        variables[name] = [o["id"] for o in group["options"]]
        factors[name] = table([name], [row({name: o["id"]}, dict(zip(original["metrics"], o["values"])))
                                      for o in group["options"]])
    return domain(variables, {m: "min" for m in original["metrics"]}, factors,
                  order=[g["id"] for g in original["groups"]],
                  context={"original_schema": A.SCHEMA, "original_domain_sha256": A.digest(original),
                           "original_context": original["context"],
                           "original_group_order": [g["id"] for g in original["groups"]]})


def _spec(value):
    fields = {"schema", "interpreter", "variables", "metrics", "factor_scopes", "order", "context", "observer"}
    require(type(value) is dict and set(value) == fields and value["schema"] == SPEC_SCHEMA,
            "exact factor interpretation required")
    require(value["interpreter"] == _pin(), "factor interpreter changed; explicitly reconfigure")
    require(value["variables"] == _variables(value["variables"]), "canonical variable domains required")
    _metrics(value["metrics"])
    require(value["observer"] == _observer(value["observer"], value["metrics"]), "canonical observer required")
    scopes = value["factor_scopes"]
    require(type(scopes) is dict, "factor scope mapping required")
    for name, scope in scopes.items():
        R._label(name)
        require(type(scope) is list and all(type(v) is str for v in scope)
                and scope == sorted(set(scope)) and set(scope) <= set(value["variables"]),
                "canonical factor scope required")
    require(type(value["order"]) is list and all(type(name) is str for name in value["order"])
            and len(value["order"]) == len(scopes)
            and set(value["order"]) == set(scopes), "complete factor order required")
    require(type(value["context"]) is dict, "factor context object required")
    return value


def _plan(spec):
    leaves = [{"kind": "factor", "factor": name, "variables": spec["factor_scopes"][name]}
              for name in spec["order"]]
    used = set(v for leaf in leaves for v in leaf["variables"])
    leaves += [{"kind": "domain", "variable": v, "variables": [v]} for v in spec["variables"] if v not in used]
    if not leaves:
        leaves = [{"kind": "unit", "variables": []}]
    nodes = {}
    def build(start, end, path):
        variables = sorted({v for leaf in leaves[start:end] for v in leaf["variables"]})
        outside = {v for leaf in leaves[:start] + leaves[end:] for v in leaf["variables"]}
        separator = sorted(set(variables) & outside)
        if end - start == 1:
            item = {**leaves[start], "separator": separator}
        else:
            middle = (start + end) // 2
            left, right = path + "0", path + "1"
            build(start, middle, left); build(middle, end, right)
            item = {"kind": "join", "left": left, "right": right,
                    "variables": variables, "separator": separator}
        nodes[path] = item
    build(0, len(leaves), "r")
    return nodes


def _vector(values, metrics):
    return tuple(P.rational(values[m]) * (1 if metrics[m] == "min" else -1) for m in metrics)


def _observer_prune(candidates, metrics, observer):
    """Coverage under public dominance, hidden limits, and canonical ties.

    Public vectors precede assignment ranks in the traversal order. Therefore
    an earlier weakly dominating row either improves a public coordinate, or
    has an equal public vector and a no-larger canonical assignment. Equality
    channels have already partitioned the input. For three ordered coordinates
    use the same prefix-minimum geometry as the existing additive pruner.
    """
    names = list(metrics)
    public = [names.index(m) for m in observer["public"]]
    active = public + [i for i, m in enumerate(names) if i not in public and m not in observer["protected"]]
    vectors = [tuple(row["values"][i] for i in active) for row in candidates]
    order = sorted(range(len(candidates)), key=lambda i: (
        tuple(candidates[i]["values"][j] for j in public), candidates[i]["choices"], vectors[i]))
    kept, cover = [], [None] * len(candidates)
    three = len(active) == 3
    if three:
        coordinates = sorted({v[1] for v in vectors})
        tree = [None] * (len(coordinates) + 1)
    for index in order:
        value, witness = vectors[index], None
        if three:
            position, best = bisect_right(coordinates, value[1]), None
            while position:
                item = tree[position]
                if item is not None and (best is None or item < best):
                    best = item
                position -= position & -position
            if best is not None and best[0] <= value[2]:
                witness = best[1]
        else:
            witness = next((j for j, old in enumerate(kept)
                            if all(a <= b for a, b in zip(vectors[old], value))), None)
        if witness is None:
            witness = len(kept)
            kept.append(index)
            if three:
                position = bisect_left(coordinates, value[1]) + 1
                item = (value[2], witness)
                while position < len(tree):
                    if tree[position] is None or item < tree[position]:
                        tree[position] = item
                    position += position & -position
        cover[index] = witness
    return kept, cover


def _prune(rows, separator, variables, metrics, observer=None):
    groups = defaultdict(list)
    for item in rows:
        key = tuple(item["assignment"][v] for v in separator)
        protected = (() if observer is None else
                     tuple(P.rational(item["values"][m]) for m in observer["protected"]))
        groups[(key, protected)].append(item)
    result = []
    for (key, _), group in sorted(groups.items()):
        candidates = [{"values": list(_vector(item["values"], metrics)),
                       "choices": [item["assignment"][v] for v in variables]} for item in group]
        kept, cover = (A._prune(candidates) if observer is None else
                       _observer_prune(candidates, metrics, observer))
        counts = [0] * len(kept)
        for i, witness in enumerate(cover):
            if candidates[i]["values"] == candidates[kept[witness]]["values"]:
                counts[witness] += group[i]["equivalent_count"]
        for index, count in zip(kept, counts):
            item = group[index]
            result.append({"separator": dict(zip(separator, key)), "values": item["values"],
                           "assignment": item["assignment"], "equivalent_count": count})
    return sorted(result, key=lambda item: (tuple(item["separator"][v] for v in separator),
                  _vector(item["values"], metrics), tuple(item["assignment"][v] for v in variables)))


def _result(path, node, rows, complete, *, processed=0, total=0, unknown=0, waiting=()):
    return {"schema": NODE_SCHEMA, "path": path, "variables": node["variables"], "separator": node["separator"],
            "rows": rows, "complete": complete,
            "status": ("exact" if complete else "partial") if rows else ("infeasible" if complete else "unknown"),
            "processed_pairs": processed, "total_pairs": total, "unknown_factor_rows": unknown,
            "waiting_for": list(waiting), "retained_assignment_count": sum(r["equivalent_count"] for r in rows)}


def _inputs(reader, params):
    require(type(params) is dict and set(params) == {"namespace", "path"}, "exact factor node parameters required")
    namespace = R._label(params["namespace"])
    spec = _spec(reader.get(_key(namespace, "spec")))
    plan = _plan(spec)
    require(params["path"] in plan, "factor node is absent from the compiled decomposition")
    return namespace, spec, plan[params["path"]]


def _leaf(reader, namespace, spec, node, path):
    metrics = spec["metrics"]
    if node["kind"] == "factor":
        source = _factor(reader.get(_key(namespace, "input", node["factor"])), spec["variables"], metrics)
        require(source["scope"] == node["variables"], "factor scope changed; reconfigure decomposition")
        total = math.prod(len(spec["variables"][v]) for v in source["scope"])
        unknown = total - len(source["rows"]) if source["default"] == "unknown" else 0
        rows = []
        for item in source["rows"]:
            reader.record_work("factor_rows")
            status = item["status"]
            if status != "ineligible":
                guards = [reader.get(key) for key in item["guards"]]
                require(all(value is None or type(value) is bool for value in guards), "factor guard must be Boolean or null")
                if any(value is False for value in guards):
                    status = "ineligible"
                elif any(value is None for value in guards):
                    status = "unknown"
            if status == "unknown":
                unknown += 1
            elif status == "eligible":
                rows.append({"assignment": item["assignment"], "values": item["metrics"], "equivalent_count": 1})
        return _result(path, node, _prune(rows, node["separator"], node["variables"], metrics, spec["observer"]), unknown == 0, unknown=unknown)
    zero = {m: 0 for m in metrics}
    rows = ([{"assignment": {node["variable"]: option}, "values": zero, "equivalent_count": 1}
             for option in spec["variables"][node["variable"]]] if node["kind"] == "domain" else
            [{"assignment": {}, "values": zero, "equivalent_count": 1}])
    return _result(path, node, _prune(rows, node["separator"], node["variables"], metrics, spec["observer"]), True)


def _join_inputs(reader, namespace, node):
    left = reader.get(_key(namespace, "tree", node["left"]))
    right = reader.get(_key(namespace, "tree", node["right"]))
    budget = reader.get(_key(namespace, "budget", node["left"][:-1]))
    require(budget is None or type(budget) is int and budget >= 0, "nonnegative pair budget or null required")
    for child in (left, right):
        require(type(child) is dict and child.get("schema") == NODE_SCHEMA, "factor child table required")
    return left, right, budget


def _join(reader, spec, node, path, left, right, budget, previous=None):
    if not left["complete"] or not right["complete"]:
        return _result(path, node, [], False, total=None,
                       waiting=[c["path"] for c in (left, right) if not c["complete"]])
    total = len(left["rows"]) * len(right["rows"])
    stop = total if budget is None else min(total, budget)
    start = 0 if previous is None else previous["processed_pairs"]
    rows = [] if previous is None else R.clone(previous["rows"])
    if previous is not None:
        reader.record_work("factor_pairs_reused", start)
    shared = sorted(set(left["variables"]) & set(right["variables"]))
    width = len(right["rows"])
    for cursor in range(start, stop):
        reader.record_work("factor_pair_visits")
        reader.record_work("factor_reference_pair_visits" if previous is None else "factor_repair_pair_visits")
        a, b = left["rows"][cursor // width], right["rows"][cursor % width]
        if any(a["assignment"][v] != b["assignment"][v] for v in shared):
            continue
        rows.append({"assignment": {**a["assignment"], **b["assignment"]},
                     "values": {m: P.encoded(P.rational(a["values"][m]) + P.rational(b["values"][m])) for m in spec["metrics"]},
                     "equivalent_count": a["equivalent_count"] * b["equivalent_count"]})
    rows = _prune(rows, node["separator"], node["variables"], spec["metrics"], spec["observer"])
    return _result(path, node, rows, stop == total, processed=stop, total=total)


def _value(reader, params):
    namespace, spec, node = _inputs(reader, params)
    if node["kind"] != "join":
        return _leaf(reader, namespace, spec, node, params["path"])
    left, right, budget = _join_inputs(reader, namespace, node)
    return _join(reader, spec, node, params["path"], left, right, budget)


def _repair(reader, params, previous):
    namespace, spec, node = _inputs(reader, params)
    if node["kind"] != "join":
        return R.REBUILD
    left, right, budget = _join_inputs(reader, namespace, node)
    if (spec != previous.get(_key(namespace, "spec"))
            or left != previous.get(_key(namespace, "tree", node["left"]))
            or right != previous.get(_key(namespace, "tree", node["right"]))):
        return R.REBUILD
    old = previous.value
    if not left["complete"] or not right["complete"] or (budget is not None and budget < old["processed_pairs"]):
        return R.REBUILD
    return _join(reader, spec, node, params["path"], left, right, budget, previous=old)


def _limits(value, metrics):
    require(type(value) is list, "finite oriented linear upper limits required")
    result = []
    for bound in value:
        require(type(bound) is dict and set(bound) == {"coefficients", "maximum"}
                and type(bound["coefficients"]) is dict and set(bound["coefficients"]) <= set(metrics),
                "linear bound must name declared oriented metrics")
        coefficients = {m: P.encoded(P.rational(bound["coefficients"].get(m, 0))) for m in metrics}
        require(all(P.rational(x) >= 0 for x in coefficients.values()), "nonnegative bound coefficients required after metric orientation")
        result.append({"coefficients": coefficients, "maximum": P.encoded(P.rational(bound["maximum"]))})
    return result


def _selection(reader, params):
    require(type(params) is dict and set(params) == {"namespace"}, "exact factor selection parameters required")
    namespace = R._label(params["namespace"])
    spec = _spec(reader.get(_key(namespace, "spec")))
    frontier = reader.get(_key(namespace, "tree", "r"))
    pref = P.preference_record(reader.get(_key(namespace, "preference")), spec["metrics"])
    limits = _limits(reader.get(_key(namespace, "limits")), spec["metrics"])
    feasible = []
    for item in frontier["rows"]:
        vector = dict(zip(spec["metrics"], _vector(item["values"], spec["metrics"])))
        if all(sum((P.rational(b["coefficients"][m]) * vector[m] for m in vector), Fraction(0))
               <= P.rational(b["maximum"]) for b in limits):
            feasible.append(item)
    def key(item):
        values = dict(zip(spec["metrics"], _vector(item["values"], spec["metrics"])))
        objective = ([sum((P.rational(pref["weights"][m]) * values[m] for m in values), Fraction(0))]
                     if pref["mode"] == "weighted" else [values[m] for m in pref["order"]])
        return (*objective, *values.values(), *[item["assignment"][v] for v in spec["variables"]])
    selected = min(feasible, key=key) if feasible else None
    complete = frontier["complete"]
    return {"status": ("exact" if complete else "partial") if selected else ("infeasible" if complete else "unknown"),
            "selected": selected, "complete": complete, "frontier_size": len(frontier["rows"]),
            "eligible_vectors": len(feasible), "preference": pref, "limits": limits,
            "domain_configurations": math.prod(len(options) for options in spec["variables"].values()),
            "scope": "declared finite factorization; exact metric sums; one canonical assignment and all tied assignment counts"}


def install(registry, *, verify_repairs=True):
    registry.register(VALUE_OP, VERSION, _value, repair=_repair, verify_repair=verify_repairs)
    registry.register(SELECT_OP, VERSION, _selection)
    return registry


class FactorPolicy:
    def __init__(self, runtime, namespace):
        require(type(runtime) is R.Runtime, "existing Runtime required")
        self.runtime, self.namespace = runtime, R._label(namespace)

    @property
    def root_key(self): return _key(self.namespace, "selection")
    @property
    def frontier_key(self): return self.node_key("r")
    @property
    def spec_key(self): return _key(self.namespace, "spec")
    @property
    def preference_key(self): return _key(self.namespace, "preference")
    @property
    def limits_key(self): return _key(self.namespace, "limits")
    @property
    def source_factor_keys(self):
        return {name: self.factor_key(name) for name in self._current_spec()["factor_scopes"]}
    def node_key(self, path): return _key(self.namespace, "tree", path)
    def factor_key(self, name): return _key(self.namespace, "input", name)
    def budget_key(self, path): return _key(self.namespace, "budget", path)

    def _current_spec(self):
        return _spec(self.runtime.demand(self.spec_key).value)

    def topology(self):
        """The compiled decomposition, including every retained separator."""
        return R.clone(_plan(self._current_spec()))

    def domain_record(self):
        """Reconstruct the current admitted factorization through Runtime reads."""
        cut, spec = self.runtime.snapshot_sha256, self._current_spec()
        factors = {name: self.runtime.demand(self.factor_key(name)).value for name in spec["factor_scopes"]}
        result = domain(spec["variables"], spec["metrics"], factors, order=spec["order"], context=spec["context"], observer=spec["observer"])
        require(cut == self.runtime.snapshot_sha256, "factor domain read crossed runtime revisions")
        return result

    def configure(self, problem, *, preference=None, limits=(), initial_pair_budget=None):
        problem = validate_domain(problem)
        require(type(limits) in (tuple, list), "finite limit sequence required")
        require(initial_pair_budget is None or type(initial_pair_budget) is int and initial_pair_budget >= 0,
                "nonnegative initial pair budget or null required")
        spec = {"schema": SPEC_SCHEMA, "interpreter": _pin(), "variables": problem["variables"],
                "metrics": problem["metrics"], "factor_scopes": {name: f["scope"] for name, f in problem["factors"].items()},
                "order": problem["order"], "context": problem["context"], "observer": problem["observer"]}
        plan = _plan(spec)
        before = self.runtime.export()
        prefix = self.namespace + "/factor/"
        owned = {k for k in before["facts"] | before["definitions"] if k.startswith(prefix)}
        old = before["facts"].get(_key(self.namespace, "spec"))
        require(not owned or type(old) is dict and old.get("schema") == SPEC_SCHEMA, "factor namespace has another owner")
        facts = {_key(self.namespace, "spec"): spec,
                 _key(self.namespace, "preference"): P.preference_record(preference, spec["metrics"]),
                 _key(self.namespace, "limits"): _limits(list(limits), spec["metrics"])}
        facts.update({self.factor_key(name): value for name, value in problem["factors"].items()})
        facts.update({self.budget_key(path): initial_pair_budget for path, item in plan.items() if item["kind"] == "join"})
        definitions = {self.node_key(path): R.Definition(VALUE_OP, VERSION, {"namespace": self.namespace, "path": path}) for path in plan}
        definitions[self.root_key] = R.Definition(SELECT_OP, VERSION, {"namespace": self.namespace})
        return self.runtime.update(facts, definitions=definitions,
            remove=sorted(k for k in owned & before["facts"].keys() if k not in facts),
            remove_definitions=sorted(k for k in owned & before["definitions"].keys() if k not in definitions),
            expected_revision=before["revision"])

    def update_factor(self, name, value):
        spec = self._current_spec()
        require(name in spec["factor_scopes"], "factor is outside current domain")
        value = _factor(R.clone(value), spec["variables"], spec["metrics"])
        require(value["scope"] == spec["factor_scopes"][name], "factor scope changed; reconfigure")
        return self.runtime.update({self.factor_key(name): value})

    def reweight(self, preference):
        return self.runtime.update({_key(self.namespace, "preference"): P.preference_record(preference, self._current_spec()["metrics"])})

    def set_limits(self, limits):
        return self.runtime.update({_key(self.namespace, "limits"): _limits(limits, self._current_spec()["metrics"])})

    def set_budget(self, path, pair_budget):
        plan = _plan(self._current_spec())
        require(path in plan and plan[path]["kind"] == "join", "join path required")
        require(pair_budget is None or type(pair_budget) is int and pair_budget >= 0, "nonnegative pair budget or null required")
        return self.runtime.update({self.budget_key(path): pair_budget})

    def solve(self):
        cut = self.runtime.snapshot_sha256
        spec = self._current_spec()
        plan = _plan(spec)
        root = self.runtime.demand(self.root_key)
        require(root.definition == R.Definition(SELECT_OP, VERSION, {"namespace": self.namespace}).identity,
                "factor selection is not the declared interpreter")
        nodes = {}
        for path in plan:
            receipt = self.runtime.demand(self.node_key(path))
            expected = R.Definition(VALUE_OP, VERSION, {"namespace": self.namespace, "path": path})
            require(receipt.definition == expected.identity, "factor table replaced by a fact or another interpreter")
            nodes[path] = receipt.to_record()
        sources = {name: self.runtime.demand(_key(self.namespace, name)).to_record() for name in ("spec", "preference", "limits")}
        require(cut == self.runtime.snapshot_sha256, "factor synthesis crossed runtime revisions")
        return {"schema": SCHEMA, "snapshot_sha256": cut, "revision": root.revision,
                "root": root.to_record(), "frontier": nodes["r"], "nodes": nodes, "sources": sources,
                "claim": {"complete": root.value["complete"],
                          "finite_domain_optimum_established": root.value["complete"] and root.value["selected"] is not None,
                          "infeasible_established": root.value["status"] == "infeasible",
                          "external_model_truth": False, "unbounded_optimality": False}}

    def advance(self, additional_pairs, *, path=None):
        require(type(additional_pairs) is int and additional_pairs > 0, "positive additional pair work required")
        current = self.solve()
        if current["claim"]["complete"]:
            return current
        plan = _plan(self._current_spec())
        ready = [p for p, item in plan.items() if item["kind"] == "join"
                 and not current["nodes"][p]["value"]["complete"] and not current["nodes"][p]["value"]["waiting_for"]]
        require(bool(ready), "no budget-blocked join is ready; unresolved factors require new evidence")
        path = ready[0] if path is None else path
        require(path in ready, "requested join cannot advance before its children are complete")
        self.set_budget(path, current["nodes"][path]["value"]["processed_pairs"] + additional_pairs)
        return self.solve()

    def validate_current(self, certificate):
        require(R.canonical(certificate) == R.canonical(self.solve()), "stale or altered factor certificate")
        return {"current": True, "snapshot_sha256": self.runtime.snapshot_sha256}

    def audit_cold(self, certificate):
        require(certificate["snapshot_sha256"] == self.runtime.snapshot_sha256, "cold audit requires current certificate")
        cold = FactorPolicy(self.runtime.cold_runtime(), self.namespace).solve()
        require(R.canonical(certificate) == R.canonical(cold), "factor maintenance differs from cold evaluation")
        return {"verified": True, "nodes": len(cold["nodes"]), "complete": cold["claim"]["complete"]}
