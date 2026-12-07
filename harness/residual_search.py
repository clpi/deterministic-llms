"""Retained, evidence-dependent search cuts on the shared incremental runtime.

The domain is implicit, evaluation need not be separable, and a work limit never
turns unvisited assignments into infeasibility. Only the checked expression
adapter supplies region bounds. Arbitrary registered evaluators remain supported
through exact enumeration without an asserted bound callback.

Geometry is durable ordinary Runtime data. Bounds and complete evaluations are
ordinary tracked computations. Exclusion is a view, not destructive deletion:
changing a premise, a query bound, or a feasible witness can reopen a region.
The trusted boundary is the registered evaluator implementation, as elsewhere in
this runtime; a hash is not an external authenticity or Python refinement proof.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import json
import math

import incremental_policy as P
from incremental_runtime import Definition, Receipt, RevisionConflict, canonical, clone
import residual_bounds as B


SCHEMA = "prlm.residual-search.v1"
CLAIM = "Finite-domain search under admitted evaluator and interval-expression semantics."
BOUND_OP = "prlm.residual-bound"
POINT_OP = "prlm.residual-point"


@dataclass(frozen=True)
class Problem:
    problem_id: str
    factors: dict
    metrics: dict
    program: dict | None = None
    evaluator_op: str | None = None
    evaluator_version: str | None = None
    parameters: dict = field(default_factory=dict)

    def __post_init__(self):
        P.label(self.problem_id)
        factors = clone(self.factors)
        P.require(type(factors) is dict and factors, "nonempty finite factor mapping required")
        for name, options in factors.items():
            P.label(name)
            P.require(type(options) is list and options, "nonempty option list required")
            P.require(len({canonical(v) for v in options}) == len(options), "duplicate option")
        P.require(type(self.metrics) is dict and self.metrics, "named objective directions required")
        for name, direction in self.metrics.items():
            P.label(name)
            P.require(direction in ("min", "max"), "min/max objective direction required")
        P.require(type(self.parameters) is dict, "evaluator parameters must be an object")
        if self.program is not None:
            P.require(self.evaluator_op is None and self.evaluator_version is None,
                      "expression programs own point and bound interpretation")
            checked = B.validate_program(self.program, factors)
            P.require(set(checked["metrics"]) == set(self.metrics), "expression metrics differ")
            object.__setattr__(self, "program", clone(checked))
        else:
            P.label(self.evaluator_op); P.label(self.evaluator_version)
        object.__setattr__(self, "factors", factors)
        object.__setattr__(self, "metrics", clone(self.metrics))
        object.__setattr__(self, "parameters", clone(self.parameters))

    def to_record(self):
        return clone({name: getattr(self, name) for name in (
            "problem_id", "factors", "metrics", "program", "evaluator_op",
            "evaluator_version", "parameters")})

    @classmethod
    def from_record(cls, record):
        P.require(type(record) is dict and set(record) == {
            "problem_id", "factors", "metrics", "program", "evaluator_op",
            "evaluator_version", "parameters"}, "malformed residual problem")
        return cls(**record)


def _read(reader):
    def get(key):
        # The failed existence check itself is a dependency, including absence.
        if not reader.exists(key):
            raise KeyError(key)
        return reader.get(key)
    return get


def register(registry):
    def bound(reader, params):
        spec = Problem.from_record(reader.get(params["problem"])).to_record()
        box = _box(params["box"], spec)
        reader.record_work("residual.bound_interpretations")
        if spec["program"] is None:
            return {"feasible": None, "metrics": {name: None for name in spec["metrics"]}}
        return B.bound_program(spec["program"], spec["factors"], box, _read(reader))

    def point(reader, params):
        spec = Problem.from_record(reader.get(params["problem"])).to_record()
        box = _box(params["box"], spec)
        P.require(_size(box) == 1 and spec["program"] is not None, "expression point required")
        reader.record_work("residual.point_interpretations")
        return B.point_outcome(spec["program"], spec["factors"], box, _read(reader))

    registry.register(BOUND_OP, "1", bound)
    registry.register(POINT_OP, "1", point)
    # Every expression search can derive its structural specialization without
    # replacing the Runtime or requiring a second evaluator registry.
    from residual_specialization import register as register_specialization
    register_specialization(registry)
    return registry


def _key(namespace, kind, identifier=None):
    return namespace + "/" + kind + ("/" + identifier if identifier is not None else "")


def _box(box, spec):
    P.require(type(box) is dict and set(box) == set(spec["factors"]), "box must name every factor")
    for name, interval in box.items():
        P.require(type(interval) is list and len(interval) == 2
                  and all(type(x) is int for x in interval)
                  and 0 <= interval[0] < interval[1] <= len(spec["factors"][name]),
                  "nonempty half-open index interval required")
    return clone(box)


def _root(spec):
    return {name: [0, len(options)] for name, options in sorted(spec["factors"].items())}


def _size(box):
    return math.prod(hi - lo for lo, hi in box.values())


def _split(box):
    for name in sorted(box):
        lo, hi = box[name]
        if hi - lo > 1:
            middle = (lo + hi) // 2
            left, right = clone(box), clone(box)
            left[name], right[name] = [lo, middle], [middle, hi]
            return [left, right]
    raise ValueError("cannot split a singleton")


def _region_id(spec, box):
    return P.digest({"problem": spec, "box": box})


def _candidate(spec, box):
    P.require(_size(box) == 1, "a candidate requires a singleton box")
    ordinal, total = 0, 1
    assignment = {}
    for name in sorted(spec["factors"]):
        options = spec["factors"][name]
        ordinal = ordinal * len(options) + box[name][0]
        total *= len(options)
        assignment[name] = options[box[name][0]]
    return "c" + str(ordinal).zfill(len(str(total - 1))), assignment


def _bound_definition(namespace, box):
    return Definition(BOUND_OP, "1", {"problem": _key(namespace, "problem"), "box": box})


def _point_definition(spec, namespace, box):
    if spec["program"] is not None:
        return Definition(POINT_OP, "1", {"problem": _key(namespace, "problem"), "box": box})
    name, _ = _candidate(spec, box)
    return Definition(spec["evaluator_op"], spec["evaluator_version"], {
        "candidate_id": name, "candidate_key": _key(namespace, "candidate", name),
        "parameters": spec["parameters"]})


def _bound_record(value, metrics):
    P.require(type(value) is dict and set(value) == {"feasible", "metrics"}
              and (type(value["feasible"]) is bool or value["feasible"] is None)
              and type(value["metrics"]) is dict and set(value["metrics"]) == set(metrics),
              "malformed region enclosure")
    result = {"feasible": value["feasible"], "metrics": {}}
    for name, interval in value["metrics"].items():
        if interval is None:
            result["metrics"][name] = None
        else:
            P.require(type(interval) is dict and set(interval) == {"lower", "upper"},
                      "closed metric interval required")
            lo, hi = P.rational(interval["lower"]), P.rational(interval["upper"])
            P.require(lo <= hi, "inverted metric interval")
            result["metrics"][name] = {"lower": P.encoded(lo), "upper": P.encoded(hi)}
    return result


def _optimistic(enclosure, metrics):
    result = {}
    for name, direction in metrics.items():
        interval = enclosure["metrics"][name]
        result[name] = (None if interval is None else
                        P.rational(interval["lower"]) if direction == "min" else
                        -P.rational(interval["upper"]))
    return result


def _score(vector, preference):
    if preference["mode"] != "weighted":
        return None
    score = Fraction(0)
    for name, weight in preference["weights"].items():
        weight = P.rational(weight)
        if weight:
            if vector[name] is None:
                return None
            score += weight * vector[name]
    return score


def _excluded(enclosure, bounds):
    if enclosure["feasible"] is False:
        return "program_constraints"
    for name, limit in bounds.items():
        interval = enclosure["metrics"][name]
        if interval is not None:
            if "lower" in limit and P.rational(interval["upper"]) < P.rational(limit["lower"]):
                return "query_lower:" + name
            if "upper" in limit and P.rational(interval["lower"]) > P.rational(limit["upper"]):
                return "query_upper:" + name
    return None


def _summarize(spec, preference, bounds, geometry, region_bounds, rows):
    selection = P.select_qualified_rows(rows, spec["metrics"], preference)
    by_id = {row["id"]: row for row in rows}
    vectors = {name: dict(zip(sorted(spec["metrics"]), P.vector(by_id[name]["result"], spec["metrics"])))
               for name in selection["frontier"]}
    regions, residual_scores, unknown_score = [], [], False
    for item in geometry:
        if item["state"] == "split":
            continue
        rid, box = item["id"], item["box"]
        enclosure = region_bounds[rid]
        optimistic = _optimistic(enclosure, spec["metrics"])
        row = by_id.get(_candidate(spec, box)[0]) if item["state"] == "point" else None
        witness, reason = None, None
        if row is not None and row["result"]["status"] != "unknown":
            status = "point" if row["result"]["status"] == "eligible" else "excluded_point"
        elif (reason := _excluded(enclosure, bounds)) is not None:
            status = "excluded"
        else:
            if all(value is not None for value in optimistic.values()):
                for name in selection["frontier"]:
                    value = vectors[name]
                    if (all(value[m] <= optimistic[m] for m in spec["metrics"])
                            and any(value[m] < optimistic[m] for m in spec["metrics"])):
                        witness = name
                        break
            status = "covered" if witness is not None else "blocked" if row is not None else "open"
        score = _score(optimistic, preference)
        if status in ("open", "blocked"):
            if score is None:
                unknown_score = True
            else:
                residual_scores.append(score)
        regions.append({"id": rid, "box": box, "count": _size(box), "status": status,
                        "witness": witness, "reason": reason,
                        "optimistic_score": None if score is None else P.encoded(score)})
    unresolved = sum(r["count"] for r in regions if r["status"] in ("open", "blocked"))
    complete = unresolved == 0
    selected = selection["selected"]
    upper = None if selected is None else _score(vectors[selected], preference)
    lower = None if unknown_score or upper is None else min([upper, *residual_scores])
    gap = None if lower is None else upper - lower
    value_exact = selected is not None and (complete or gap == 0)
    return {**selection, "regions": regions,
            "total_candidates": _size(_root(spec)), "evaluated_candidates": len(rows),
            "unresolved_candidates": unresolved,
            "covered_candidates": sum(r["count"] for r in regions if r["status"] == "covered"),
            "excluded_candidates": sum(r["count"] for r in regions if r["status"] in ("excluded", "excluded_point")),
            "progress": {"splits": sum(g["state"] == "split" for g in geometry), "points": len(rows)},
            "frontier_complete": complete,
            "enumeration_exhausted": all(g["state"] == "point" for g in geometry if g["state"] != "split"),
            "selected_value_exact": value_exact,
            "canonical_selection_exact": complete and selected is not None,
            "finite_domain_infeasible_established": complete and selected is None,
            "objective_bounds": {"lower": None if lower is None else P.encoded(lower),
                                 "upper": None if upper is None else P.encoded(upper),
                                 "gap": None if gap is None else P.encoded(gap)},
            "claim_scope": CLAIM, "real_world_correctness_established": False}


def _check_geometry(spec, geometry):
    P.require(type(geometry) is list and geometry, "nonempty cut geometry required")
    index = {}
    for item in geometry:
        P.require(type(item) is dict and set(item) == {"id", "box", "state", "children"},
                  "malformed geometry record")
        box = _box(item["box"], spec)
        P.require(item["id"] == _region_id(spec, box) and item["id"] not in index, "duplicate or wrong region ID")
        P.require(item["state"] in ("open", "split", "point") and type(item["children"]) is list,
                  "unsupported geometry state")
        if item["state"] == "split":
            P.require(item["children"] == [_region_id(spec, child) for child in _split(box)],
                      "children must be the exact disjoint covering split")
        else:
            P.require(not item["children"], "terminal region cannot have children")
            P.require(item["state"] != "point" or _size(box) == 1, "point region is not singleton")
        index[item["id"]] = item
    seen, pending = set(), [_region_id(spec, _root(spec))]
    while pending:
        name = pending.pop()
        P.require(name in index and name not in seen, "cut omits a child or repeats a region")
        seen.add(name)
        pending.extend(index[name]["children"])
    P.require(seen == set(index), "unreachable region in cut")
    P.require(sum(_size(item["box"]) for item in geometry if item["state"] != "split") == _size(_root(spec)),
              "cut cardinality mismatch")
    return index


def _replay_expression_receipt(spec, namespace, box, record, *, point=False):
    """Reinterpret expressions from recorded values, without authenticating them.

    Runtime value-mode dependencies contain the actual presence/value observed,
    not merely a value hash. Requiring the exact trace also prevents a forged
    receipt from inventing unobserved absence or hiding a needed source read.
    Currentness and the truth of computed source values remain Runtime duties.
    """
    receipt = Receipt.from_record(record)
    observations = {(dep.kind, dep.key, dep.observe): dep for dep in receipt.dependencies}
    used = set()

    def observe(kind, key):
        identity = (kind, key, "value")
        P.require(identity in observations, "expression certificate omits a required source observation")
        used.add(identity)
        return json.loads(observations[identity].observed_identity)

    problem = observe("read", _key(namespace, "problem"))
    P.require(problem["present"] is True and P.same(problem["value"], spec), "expression trace has a different problem")

    def read(key):
        present = observe("exists", key)
        if not present:
            raise KeyError(key)
        value = observe("read", key)
        P.require(value["present"] is True, "inconsistent existence/value observations")
        return value["value"]

    evaluator = B.point_outcome if point else B.bound_program
    result = evaluator(spec["program"], spec["factors"], box, read)
    P.require(set(observations) == used, "expression certificate contains an unexplained dependency")
    return result


def _check_receipt_cut(receipts):
    """Require one logically consistent set of recorded source observations."""
    nodes, observations, supports, presence, memberships = {}, {}, {}, {}, {}
    for receipt in receipts:
        previous = nodes.setdefault(receipt.node_id, receipt)
        P.require(P.same(previous.to_record(), receipt.to_record()), "conflicting receipts for one node")
        for dep in receipt.dependencies:
            triple = (dep.kind, dep.key, dep.observe)
            identity = (dep.observed_identity, dep.support_identity)
            P.require(observations.setdefault(triple, identity) == identity,
                      "contradictory observations in the claimed cut")
            pair = (dep.kind, dep.key)
            P.require(supports.setdefault(pair, dep.support_identity) == dep.support_identity,
                      "contradictory source support in the claimed cut")
            if dep.observe == "value":
                value = json.loads(dep.observed_identity)
                if dep.kind in ("read", "exists"):
                    present = value if dep.kind == "exists" else value["present"]
                    P.require(presence.setdefault(dep.key, present) is present,
                              "read/existence observations disagree")
                else:
                    memberships[dep.key] = value
    for receipt in receipts:
        for dep in receipt.dependencies:
            if dep.kind == "keys":
                continue
            node = nodes.get(dep.key)
            if node is None:
                continue
            if node.definition is None:
                support = P.digest({"kind": "input", "id": node.node_id,
                                    "value": node.value, "stamp": node.definition_stamp})
            elif dep.kind == "exists":
                support = P.digest({"kind": "definition", "id": node.node_id,
                                    "definition": json.loads(node.definition), "stamp": node.definition_stamp})
            else:
                support = node.evidence_identity
            value = True if dep.kind == "exists" else {"present": True, "value": node.value}
            observed = support if dep.observe == "evidence" else canonical(value)
            P.require(dep.support_identity == support and dep.observed_identity == observed,
                      "source observation disagrees with its included node receipt")
    for prefix, members in memberships.items():
        for key, present in presence.items():
            P.require(present or key not in members, "absent source appears in a membership observation")
        for key, node in nodes.items():
            if node.definition is None and key.startswith(prefix):
                P.require(key in members, "membership omits an included base-node receipt")
        for nested, nested_members in memberships.items():
            if nested.startswith(prefix):
                P.require([key for key in members if key.startswith(nested)] == nested_members,
                          "overlapping membership observations disagree")


def verify_certificate(certificate):
    """Check cuts, expression replay, dominance/gaps and receipt binding.

    Recorded observations are premises, not authenticated world facts. Arbitrary
    callback results require the separate current/cold evaluator check.
    """
    c = clone(certificate)
    P.require(type(c) is dict and c.get("schema") == SCHEMA, "unsupported residual certificate")
    claimed_digest = c.pop("certificate_sha256", None)
    P.require(claimed_digest == P.digest(c), "residual certificate digest differs")
    namespace = P.label(c["namespace"])
    spec = Problem.from_record(c["problem"]).to_record()
    preference, bounds = P.preference_record(c["preference"], spec["metrics"]), P.bounds_record(c["bounds"], spec["metrics"])
    P.require(P.same(spec, c["problem"]) and P.same(preference, c["preference"]) and P.same(bounds, c["bounds"]),
              "noncanonical problem/query")
    index = _check_geometry(spec, c["geometry"])
    checked_receipts = []

    def receipt(record, node, value, definition=None):
        r = Receipt.from_record(record)
        P.require(r.node_id == node and r.scope == c["scope"] and r.revision == c["revision"]
                  and r.snapshot_sha256 == c["snapshot_sha256"] and P.same(r.value, value)
                  and r.definition == (None if definition is None else definition.identity),
                  "receipt does not bind the declared node, definition, value and cut")
        checked_receipts.append(r)

    P.require(set(c["configuration_receipts"]) == {"problem", "preference", "bounds"}, "configuration receipts missing")
    for kind in ("problem", "preference", "bounds"):
        receipt(c["configuration_receipts"][kind], _key(namespace, kind), c[kind])
    P.require(set(c["geometry_receipts"]) == set(index), "geometry receipt inventory differs")
    for name, item in index.items():
        receipt(c["geometry_receipts"][name], _key(namespace, "region", name),
                {k: item[k] for k in ("box", "state", "children")})
    terminals = {name for name, item in index.items() if item["state"] != "split"}
    P.require(set(c["region_bounds"]) == terminals and set(c["bound_receipts"]) == terminals,
              "bound inventory must cover exactly the terminal cut")
    for name in terminals:
        value = _bound_record(c["region_bounds"][name], spec["metrics"])
        P.require(P.same(value, c["region_bounds"][name]), "noncanonical bound")
        receipt(c["bound_receipts"][name], _key(namespace, "bound", name), value,
                _bound_definition(namespace, index[name]["box"]))
        if spec["program"] is None:
            P.require(value["feasible"] is None and all(v is None for v in value["metrics"].values()),
                      "opaque evaluator cannot assert interval bounds")
        else:
            replayed = _replay_expression_receipt(spec, namespace, index[name]["box"], c["bound_receipts"][name])
            P.require(P.same(value, _bound_record(replayed, spec["metrics"])), "expression bound replay differs")
    points = {_candidate(spec, item["box"])[0]: item for item in index.values() if item["state"] == "point"}
    P.require(type(c["rows"]) is list and len(c["rows"]) == len(points)
              and {r["id"] for r in c["rows"]} == set(points), "point inventory differs")
    for row in c["rows"]:
        P.require(set(row) == {"id", "candidate", "outcome", "result", "receipt", "candidate_receipt"}, "malformed point row")
        name, assignment = _candidate(spec, points[row["id"]]["box"])
        P.require(P.same(row["candidate"], assignment), "candidate does not match its region")
        outcome = P.outcome_record(row["outcome"], spec["metrics"])
        P.require(P.same(outcome, row["outcome"]) and P.same(row["result"], P.filtered_outcome(outcome, bounds)),
                  "point outcome/query filtering differs")
        receipt(row["candidate_receipt"], _key(namespace, "candidate", name), assignment)
        raw_outcome = Receipt.from_record(row["receipt"]).value
        P.require(P.same(P.outcome_record(raw_outcome, spec["metrics"]), outcome), "receipt outcome differs")
        receipt(row["receipt"], _key(namespace, "evaluation", name), raw_outcome,
                _point_definition(spec, namespace, points[name]["box"]))
        if spec["program"] is not None:
            replayed = _replay_expression_receipt(spec, namespace, points[name]["box"], row["receipt"], point=True)
            P.require(P.same(outcome, P.outcome_record(replayed, spec["metrics"])), "expression point replay differs")
    _check_receipt_cut(checked_receipts)
    expected = _summarize(spec, preference, bounds, c["geometry"], c["region_bounds"], c["rows"])
    P.require(set(c) == {"schema", "namespace", "scope", "snapshot_sha256", "revision", "problem",
                         "preference", "bounds", "configuration_receipts", "geometry", "geometry_receipts",
                         "region_bounds", "bound_receipts", "rows"} | set(expected),
              "unsupported residual certificate field")
    for key, value in expected.items():
        P.require(P.same(c.get(key), value), "incorrect residual conclusion: " + key)
    return {"verified": True, "semantic_evaluator_reexecuted": False,
            "expression_interpreter_reexecuted": spec["program"] is not None,
            "frontier_complete": c["frontier_complete"], "selected_value_exact": c["selected_value_exact"],
            "total_candidates": c["total_candidates"], "evaluated_candidates": len(c["rows"])}


class ResidualSearch:
    """A resumable view over Runtime, optionally committing through its Journal."""
    def __init__(self, runtime, namespace="search", *, journal=None, branch=None):
        self.runtime, self.namespace = runtime, P.label(namespace)
        P.require((journal is None) == (branch is None), "journal and branch must be supplied together")
        self.journal, self.branch = journal, branch

    @classmethod
    def durable(cls, journal, branch, namespace="search"):
        return cls(journal.checkout(branch), namespace, journal=journal, branch=branch)

    def _check_head(self):
        if self.journal is not None:
            if self.journal.checkout(self.branch).snapshot_sha256 != self.runtime.snapshot_sha256:
                raise RevisionConflict("durable search head changed; reopen the current branch")

    def _apply(self, updates=None, *, definitions=None, remove=(), remove_definitions=(), expected_revision=None):
        if self.journal is None:
            return self.runtime.update(updates, definitions=definitions, remove=remove,
                remove_definitions=remove_definitions, expected_revision=expected_revision)
        head = self.journal.head(self.branch)
        current = self.journal.checkout(self.branch)
        P.require(current.snapshot_sha256 == self.runtime.snapshot_sha256
                  and (expected_revision is None or current.revision == expected_revision), "durable search head changed")
        record = {"parent": head.event_id, "namespace": self.namespace, "updates": updates,
                  "definitions": {k: v.to_record() for k, v in (definitions or {}).items()},
                  "remove": list(remove), "remove_definitions": list(remove_definitions)}
        result = self.journal.commit(self.branch, "residual/" + P.digest(record), expected_head=head.event_id,
            updates=updates, definitions=definitions, remove=remove, remove_definitions=remove_definitions)
        self.runtime = self.journal.checkout(self.branch)
        return result

    def configure(self, problem, preference=None, bounds=None):
        P.require(type(problem) is Problem, "validated Problem required")
        spec = Problem.from_record(problem.to_record()).to_record()
        prefix = self.namespace + "/"
        snapshot = self.runtime.export()
        old_facts = {k for k in snapshot["facts"] if k.startswith(prefix)}
        old_defs = {k for k in snapshot["definitions"] if k.startswith(prefix)}
        P.require(not old_facts and not old_defs or _key(self.namespace, "problem") in old_facts,
                  "search namespace already belongs to other data")
        box = _root(spec)
        rid = _region_id(spec, box)
        updates = {_key(self.namespace, "problem"): spec,
                   _key(self.namespace, "preference"): P.preference_record(preference, spec["metrics"]),
                   _key(self.namespace, "bounds"): P.bounds_record(bounds, spec["metrics"]),
                   _key(self.namespace, "region", rid): {"box": box, "state": "open", "children": []}}
        definitions = {_key(self.namespace, "bound", rid): _bound_definition(self.namespace, box)}
        return self._apply(updates, definitions=definitions, remove=tuple(sorted(old_facts - updates.keys())),
            remove_definitions=tuple(sorted(old_defs - definitions.keys())), expected_revision=snapshot["revision"])

    def update_sources(self, updates=None, *, remove=()):
        P.require(not any(key.startswith(self.namespace + "/") for key in [*(updates or {}), *remove]),
                  "source update cannot replace search-owned state")
        return self._apply(updates, remove=remove, expected_revision=self.runtime.revision)

    def optimize(self, additional_work=0, **structural_options):
        """Derive a factor specialization, with retained residual fallback.

        Exact structural results cover metric vectors and their least original
        candidate ID. They do not enumerate every tied candidate identity.
        Work units are visited factor pairs when specialized and ordinary
        residual split/admission steps otherwise; receipts distinguish them.
        """
        from residual_specialization import SpecializedSearch
        compiled = SpecializedSearch(self)
        if structural_options:
            compiled.configure(**structural_options)
        return compiled.advance(additional_work)

    def reweight(self, preference=None, bounds=None):
        spec = self.runtime.demand(_key(self.namespace, "problem")).value
        updates = {}
        if preference is not None:
            updates[_key(self.namespace, "preference")] = P.preference_record(preference, spec["metrics"])
        if bounds is not None:
            updates[_key(self.namespace, "bounds")] = P.bounds_record(bounds, spec["metrics"])
        if updates:
            return self._apply(updates, expected_revision=self.runtime.revision)
        return None

    def select(self):
        self._check_head()
        snapshot = self.runtime.export()
        identity = self.runtime.snapshot_sha256
        namespace = self.namespace
        receipts = {kind: self.runtime.demand(_key(namespace, kind)) for kind in ("problem", "preference", "bounds")}
        spec = Problem.from_record(receipts["problem"].value).to_record()
        preference = P.preference_record(receipts["preference"].value, spec["metrics"])
        bounds = P.bounds_record(receipts["bounds"].value, spec["metrics"])
        geometry, geometry_receipts = [], {}
        prefix = _key(namespace, "region") + "/"
        for key in sorted(snapshot["facts"]):
            if key.startswith(prefix):
                name = key[len(prefix):]
                receipt = self.runtime.demand(key)
                item = receipt.value
                P.require(type(item) is dict and set(item) == {"box", "state", "children"}, "malformed stored region")
                geometry.append({"id": name, **item})
                geometry_receipts[name] = receipt.to_record()
        _check_geometry(spec, geometry)

        def definition(key, expected):
            P.require(key not in snapshot["facts"] and P.same(snapshot["definitions"].get(key), expected.to_record()),
                      "search computation was replaced or its interpreter changed")

        region_bounds, bound_receipts, rows = {}, {}, []
        expected_facts = {_key(namespace, kind) for kind in ("problem", "preference", "bounds")}
        expected_defs = set()
        for item in geometry:
            name, box = item["id"], item["box"]
            expected_facts.add(_key(namespace, "region", name))
            bound_key = _key(namespace, "bound", name)
            expected_defs.add(bound_key)
            definition(bound_key, _bound_definition(namespace, box))
            if item["state"] != "split":
                receipt = self.runtime.demand(bound_key)
                region_bounds[name] = _bound_record(receipt.value, spec["metrics"])
                bound_receipts[name] = receipt.to_record()
            if item["state"] == "point":
                cid, assignment = _candidate(spec, box)
                candidate_key, evaluation_key = _key(namespace, "candidate", cid), _key(namespace, "evaluation", cid)
                expected_facts.add(candidate_key); expected_defs.add(evaluation_key)
                definition(evaluation_key, _point_definition(spec, namespace, box))
                candidate_receipt = self.runtime.demand(candidate_key)
                P.require(P.same(candidate_receipt.value, assignment), "stored candidate differs from geometry")
                receipt = self.runtime.demand(evaluation_key)
                outcome = P.outcome_record(receipt.value, spec["metrics"])
                rows.append({"id": cid, "candidate": assignment, "outcome": outcome,
                             "result": P.filtered_outcome(outcome, bounds), "receipt": receipt.to_record(),
                             "candidate_receipt": candidate_receipt.to_record()})
        P.require({k for k in snapshot["facts"] if k.startswith(namespace + "/")} == expected_facts
                  and {k for k in snapshot["definitions"] if k.startswith(namespace + "/")} == expected_defs,
                  "unbound or missing search-owned nodes")
        rows.sort(key=lambda row: row["id"])
        if self.runtime.snapshot_sha256 != identity:
            raise RevisionConflict("context changed while checking the retained cut")
        self._check_head()
        result = {"schema": SCHEMA, "namespace": namespace, "scope": self.runtime.scope,
                  "snapshot_sha256": identity, "revision": snapshot["revision"], "problem": spec,
                  "preference": preference, "bounds": bounds,
                  "configuration_receipts": {k: v.to_record() for k, v in receipts.items()},
                  "geometry": geometry, "geometry_receipts": geometry_receipts,
                  "region_bounds": region_bounds, "bound_receipts": bound_receipts, "rows": rows,
                  **_summarize(spec, preference, bounds, geometry, region_bounds, rows)}
        result["certificate_sha256"] = P.digest(result)
        verify_certificate(result)
        return result

    def advance(self, additional_work, *, goal="frontier"):
        """Perform at most this many new split/point-admission steps.

        The deterministic scheduler does not inspect the remaining allowance.
        Bound interpretation, dependency validation, snapshot copying and cut
        classification are measured separately; this is not a wall-time cap.
        Unknown admitted points wait for changed evidence instead of busy retry.
        """
        P.require(type(additional_work) is int and additional_work >= 0, "nonnegative additional work required")
        P.require(goal in ("frontier", "value"), "search goal must be frontier or value")
        result = self.select()
        for _ in range(additional_work):
            if goal == "value" and result["selected_value_exact"]:
                break
            pending = [region for region in result["regions"] if region["status"] == "open"]
            if not pending:
                break
            def rank(region):
                score = region["optimistic_score"]
                # Unknown bounds are explored first, so negative or absent
                # costs cannot be silently ranked as the number zero.
                return (score is not None, Fraction(0) if score is None else P.rational(score),
                        tuple(region["box"][name][0] for name in sorted(region["box"])), region["id"])
            region = min(pending, key=rank)
            spec, box, rid = result["problem"], region["box"], region["id"]
            updates, definitions = {}, {}
            if _size(box) == 1:
                cid, assignment = _candidate(spec, box)
                updates[_key(self.namespace, "region", rid)] = {"box": box, "state": "point", "children": []}
                updates[_key(self.namespace, "candidate", cid)] = assignment
                definitions[_key(self.namespace, "evaluation", cid)] = _point_definition(spec, self.namespace, box)
            else:
                children = _split(box)
                ids = [_region_id(spec, child) for child in children]
                updates[_key(self.namespace, "region", rid)] = {"box": box, "state": "split", "children": ids}
                for child, name in zip(children, ids):
                    updates[_key(self.namespace, "region", name)] = {"box": child, "state": "open", "children": []}
                    definitions[_key(self.namespace, "bound", name)] = _bound_definition(self.namespace, child)
            self._apply(updates, definitions=definitions, expected_revision=result["revision"])
            result = self.select()
        return result

    def admit(self, assignment):
        """Evaluate a nominated assignment, never trust proposed metric values.

        Baselines, previous solutions, generators, or users can nominate a
        complete configuration. Its split path and point are admitted in one
        transaction; the ordinary current evaluator decides its eligibility.
        Existing geometry is reused, and all other regions remain represented.
        """
        result = self.select()
        spec = result["problem"]
        assignment = clone(assignment)
        P.require(type(assignment) is dict and set(assignment) == set(spec["factors"]),
                  "nominated assignment must name every declared factor")
        indices = {}
        for name, options in spec["factors"].items():
            identities = [canonical(value) for value in options]
            value = canonical(assignment[name])
            P.require(value in identities, "nominated value is outside the declared factor domain")
            indices[name] = identities.index(value)
        index = {item["id"]: item for item in result["geometry"]}
        updates, definitions = {}, {}
        box = _root(spec)
        while True:
            rid = _region_id(spec, box)
            item = index[rid]
            if item["state"] == "point":
                # This point already has an ordinary, currently checked result.
                P.require(not updates, "existing point cannot lie below a newly split region")
                return result
            if _size(box) == 1:
                cid, candidate = _candidate(spec, box)
                updates[_key(self.namespace, "region", rid)] = {"box": box, "state": "point", "children": []}
                updates[_key(self.namespace, "candidate", cid)] = candidate
                definitions[_key(self.namespace, "evaluation", cid)] = _point_definition(spec, self.namespace, box)
                break
            children = _split(box)
            if item["state"] == "open":
                ids = [_region_id(spec, child) for child in children]
                updates[_key(self.namespace, "region", rid)] = {"box": box, "state": "split", "children": ids}
                for child, name in zip(children, ids):
                    state = {"box": child, "state": "open", "children": []}
                    updates[_key(self.namespace, "region", name)] = state
                    definitions[_key(self.namespace, "bound", name)] = _bound_definition(self.namespace, child)
                    index[name] = {"id": name, **state}
            box = next(child for child in children if all(child[name][0] <= value < child[name][1]
                                                         for name, value in indices.items()))
        self._apply(updates, definitions=definitions, expected_revision=result["revision"])
        return self.select()

    def validate_current(self, certificate):
        audit = verify_certificate(certificate)
        P.require(certificate["namespace"] == self.namespace
                  and certificate["snapshot_sha256"] == self.runtime.snapshot_sha256,
                  "stale or differently scoped search certificate")
        P.require(P.same(certificate, self.select()), "certificate differs from current retained search")
        return {**audit, "current": True}

    def audit_cold(self, certificate):
        self.validate_current(certificate)
        fresh = ResidualSearch(self.runtime.cold_runtime(), self.namespace).select()
        P.require(P.same(certificate, fresh), "cold cut/evaluator replay differs")
        return {"verified": True, "semantic_evaluator_reexecuted": True,
                "regions_checked": len(certificate["regions"]),
                "points_checked": len(certificate["rows"]), "full_domain": certificate["frontier_complete"]}

    def counterfactual(self, updates=None, *, remove=(), preference=None, bounds=None, additional_work=0, goal="frontier"):
        captured = self.runtime.fork()
        base = ResidualSearch(captured, self.namespace).select()
        alternate = ResidualSearch(captured.fork(scope=captured.scope + "/counterfactual"), self.namespace)
        if updates is not None or remove:
            alternate.update_sources(updates, remove=remove)
        alternate.reweight(preference, bounds)
        changed = alternate.advance(additional_work, goal=goal)
        return {"base": base, "alternative": changed, "applied_to_live": False,
                "alternative_stats": alternate.runtime.stats}
