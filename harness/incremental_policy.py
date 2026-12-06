"""Coupled finite policy synthesis on the shared incremental runtime.

Each complete candidate is an ordinary tracked computation. Its evaluator may
use arbitrary interactions between choices and dynamically read context. There
is no additivity assumption and no model/tool callback in the optimizer itself.
All candidates, including dominated ones, remain in the declared domain.

An exact certificate covers only that explicit finite domain and the admitted
evaluator semantics. Unknown or unenumerated alternatives prevent an exact
frontier/optimum claim. Metrics and preferences are exact rational numbers;
floating point, expected future accuracy and real-world truth are not inferred.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import itertools
import json
import math

from incremental_runtime import (Definition, RevisionConflict, RECEIPT_SCHEMA,
                                 SCHEMA as RUNTIME_SCHEMA, canonical, clone)


SCHEMA = "prlm.incremental-coupled-policy.v1"
CLAIM = "Exact qualified nondominance and selection in the declared finite domain under its evaluator semantics."


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def same(left, right):
    return canonical(left) == canonical(right)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def label(value):
    require(type(value) is str and bool(value), "nonempty string identifier required")
    return value


def rational(value):
    if type(value) is int:
        return Fraction(value)
    if (type(value) is list and len(value) == 2 and type(value[0]) is int
            and type(value[1]) is int and value[1] > 0):
        return Fraction(value[0], value[1])
    raise ValueError("exact integer or [numerator, positive denominator] required")


def encoded(value):
    value = Fraction(value)
    return value.numerator if value.denominator == 1 else [value.numerator, value.denominator]


@dataclass(frozen=True)
class CandidateSpace:
    candidates: dict
    total_configurations: int
    unresolved_count: int

    def __post_init__(self):
        require(type(self.candidates) is dict and all(type(key) is str and key for key in self.candidates),
                "explicit named candidate mapping required")
        require(type(self.total_configurations) is int and self.total_configurations >= len(self.candidates)
                and type(self.unresolved_count) is int
                and self.unresolved_count == self.total_configurations - len(self.candidates),
                "candidate space must account for every omitted configuration")
        object.__setattr__(self, "candidates", clone(self.candidates))


def cartesian_candidates(factors, max_candidates=None):
    """Enumerate complete assignments, never prune interacting partial choices.

    The explicit cap bounds enumeration work. Callers must propagate the returned
    unresolved_count into Policy; omitted assignments are not deemed infeasible.
    Factor options must be distinct JSON values, preserving input list order.
    """
    require(type(factors) is dict and bool(factors), "nonempty finite factors required")
    factors = clone(factors)
    for key, options in factors.items():
        label(key)
        require(type(options) is list and bool(options), "each factor needs an explicit nonempty option list")
        require(len({canonical(v) for v in options}) == len(options), "duplicate factor option")
    require(max_candidates is None or type(max_candidates) is int and max_candidates >= 0,
            "nonnegative enumeration cap required")
    names = sorted(factors)
    total = math.prod(len(factors[name]) for name in names)
    count = total if max_candidates is None else min(total, max_candidates)
    combinations = itertools.islice(itertools.product(*(factors[name] for name in names)), count)
    candidates = {"c" + str(i): dict(zip(names, row)) for i, row in enumerate(combinations)}
    return CandidateSpace(candidates, total, total - count)


@dataclass(frozen=True)
class Policy:
    policy_id: str
    candidates: dict
    metrics: dict
    evaluator_op: str
    evaluator_version: str
    parameters: dict = field(default_factory=dict)
    unresolved_count: int = 0

    def __post_init__(self):
        label(self.policy_id); label(self.evaluator_op); label(self.evaluator_version)
        require(type(self.candidates) is dict, "explicit candidate mapping required")
        for name in self.candidates:
            label(name)
        require(type(self.metrics) is dict and bool(self.metrics), "named objective directions required")
        for name, direction in self.metrics.items():
            label(name)
            require(direction in ("min", "max"), "objective direction must be min or max")
        require(type(self.parameters) is dict, "evaluator parameters must be JSON object")
        require(type(self.unresolved_count) is int and self.unresolved_count >= 0,
                "nonnegative unenumerated candidate count required")
        object.__setattr__(self, "candidates", clone(self.candidates))
        object.__setattr__(self, "metrics", clone(self.metrics))
        object.__setattr__(self, "parameters", clone(self.parameters))

    def to_record(self):
        return clone({"policy_id": self.policy_id, "candidates": self.candidates,
                      "metrics": self.metrics, "evaluator_op": self.evaluator_op,
                      "evaluator_version": self.evaluator_version, "parameters": self.parameters,
                      "unresolved_count": self.unresolved_count})

    @classmethod
    def from_record(cls, value):
        require(type(value) is dict and set(value) == {"policy_id", "candidates", "metrics",
                "evaluator_op", "evaluator_version", "parameters", "unresolved_count"},
                "unsupported policy specification")
        return cls(**value)

    @classmethod
    def from_space(cls, policy_id, space, metrics, evaluator_op, evaluator_version, parameters=None):
        """Construct a policy without dropping a Cartesian enumeration's cap."""
        require(type(space) is CandidateSpace, "validated CandidateSpace required")
        checked = CandidateSpace(space.candidates, space.total_configurations, space.unresolved_count)
        return cls(policy_id, checked.candidates, metrics, evaluator_op, evaluator_version,
                   {} if parameters is None else parameters, checked.unresolved_count)


def preference_record(preference, metrics):
    names = sorted(metrics)
    if preference is None:
        return {"mode": "lexicographic", "order": names}
    require(type(preference) is dict, "explicit preference required")
    if preference.get("mode") == "lexicographic":
        require(set(preference) == {"mode", "order"} and type(preference["order"]) is list
                and len(preference["order"]) == len(names) and set(preference["order"]) == set(names),
                "lexicographic preference must order every objective exactly once")
        return clone(preference)
    require(preference.get("mode") == "weighted" and set(preference) == {"mode", "weights"}
            and type(preference["weights"]) is dict and set(preference["weights"]) <= set(names),
            "weighted preference must name declared objectives only")
    weights = {name: rational(preference["weights"].get(name, 0)) for name in names}
    require(all(weight >= 0 for weight in weights.values()), "nonnegative objective weights required")
    return {"mode": "weighted", "weights": {name: encoded(weight) for name, weight in weights.items()}}


def bounds_record(bounds, metrics):
    bounds = {} if bounds is None else bounds
    require(type(bounds) is dict and set(bounds) <= set(metrics), "bounds must name declared objectives only")
    result = {}
    for name, bound in bounds.items():
        require(type(bound) is dict and bool(bound) and set(bound) <= {"lower", "upper"},
                "bound must declare lower and/or upper")
        result[name] = {key: encoded(rational(value)) for key, value in bound.items()}
        if "lower" in bound and "upper" in bound:
            require(rational(bound["lower"]) <= rational(bound["upper"]), "inverted metric interval")
    return clone(result)


def outcome_record(outcome, metrics):
    require(type(outcome) is dict and {"status", "metrics", "reasons"} <= set(outcome)
            and set(outcome) <= {"status", "metrics", "reasons", "payload"}, "unsupported candidate outcome")
    require(outcome["status"] in ("eligible", "ineligible", "unknown"), "invalid eligibility status")
    values = outcome["metrics"]
    require(type(values) is dict and set(values) <= set(metrics), "invalid metric vector")
    require(outcome["status"] != "eligible" or set(values) == set(metrics),
            "eligible candidate requires every objective")
    require(type(outcome["reasons"]) is list and all(type(v) is str for v in outcome["reasons"]),
            "reason strings required")
    result = {"status": outcome["status"], "metrics": {name: encoded(rational(v)) for name, v in values.items()},
              "reasons": list(outcome["reasons"])}
    if "payload" in outcome:
        result["payload"] = clone(outcome["payload"])
    return clone(result)


def filtered_outcome(outcome, bounds):
    result = clone(outcome)
    if result["status"] == "eligible":
        for name, bound in sorted(bounds.items()):
            value = rational(result["metrics"][name])
            for direction, endpoint in sorted(bound.items()):
                if (direction == "lower" and value < rational(endpoint)
                        or direction == "upper" and value > rational(endpoint)):
                    result["status"] = "ineligible"
                    result["reasons"].append("bound:" + name + ":" + direction)
    return result


def vector(outcome, metrics):
    return tuple(rational(outcome["metrics"][name]) * (1 if metrics[name] == "min" else -1)
                 for name in sorted(metrics))


def _frontier(rows, metrics):
    values = {row["id"]: vector(row["result"], metrics) for row in rows if row["result"]["status"] == "eligible"}
    dominates = lambda a, b: all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))
    frontier = sorted(name for name, value in values.items()
                      if not any(dominates(other, value) for other in values.values()))
    cover = {name: next((other for other in frontier if dominates(values[other], value)), None)
             for name, value in sorted(values.items())}
    return frontier, cover


def _selection(frontier, rows, metrics, preference):
    by_id = {row["id"]: row for row in rows}
    def key(name):
        outcome = by_id[name]["result"]
        normalized = {metric: rational(outcome["metrics"][metric]) * (1 if direction == "min" else -1)
                      for metric, direction in metrics.items()}
        if preference["mode"] == "weighted":
            score = sum((rational(preference["weights"][m]) * normalized[m] for m in metrics), Fraction(0))
            return (score, *vector(outcome, metrics), name)
        return (*[normalized[m] for m in preference["order"]], name)
    return min(frontier, key=key) if frontier else None


def select_qualified_rows(rows, metrics, preference):
    """Shared pure finite selection for certificates and ordinary graph views.

    Rows contain unique IDs and already constraint-filtered result records. This
    function establishes dominance/preference arithmetic only; its caller owns
    candidate coverage and the provenance of the supplied evaluations. The
    certificate verifier intentionally retains its independent implementation.
    """
    require(type(metrics) is dict and bool(metrics)
            and all(type(name) is str and name and direction in ("min", "max")
                    for name, direction in metrics.items()), "declared objective directions required")
    preference = preference_record(preference, metrics)
    require(type(rows) is list and all(type(row) is dict and {"id", "result"} <= set(row)
            and type(row["id"]) is str and row["id"] for row in rows), "named outcome rows required")
    require(len({row["id"] for row in rows}) == len(rows), "duplicate selection row")
    checked = [{"id": row["id"], "result": outcome_record(row["result"], metrics)} for row in rows]
    frontier, cover = _frontier(checked, metrics)
    return {"frontier": frontier, "domination_witnesses": cover,
            "selected": _selection(frontier, checked, metrics, preference)}


def _certificate(spec, namespace, state_identity, revision, preference, bounds, rows,
                 source_receipts, demanded_ids):
    selection = select_qualified_rows(rows, spec["metrics"], preference)
    frontier, cover = selection["frontier"], selection["domination_witnesses"]
    unresolved = sorted(set(spec["candidates"]) - set(demanded_ids)
                        | {row["id"] for row in rows if row["result"]["status"] == "unknown"})
    complete = not unresolved and spec["unresolved_count"] == 0
    selected = selection["selected"]
    result = {"schema": SCHEMA, "namespace": namespace, "policy": clone(spec),
              "snapshot_identity": state_identity, "snapshot_sha256": hashlib.sha256(state_identity.encode()).hexdigest(),
              "revision": revision, "preference": clone(preference), "bounds": clone(bounds),
              "rows": clone(rows), "source_receipts": clone(source_receipts), "evaluated_ids": list(demanded_ids),
              "unresolved_ids": unresolved, "unresolved_count": spec["unresolved_count"],
              "complete": complete, "frontier": frontier, "domination_witnesses": cover,
              "selected": selected, "finite_domain_optimum_established": complete and selected is not None,
              "finite_domain_infeasible_established": complete and selected is None,
              "claim_scope": CLAIM, "real_world_correctness_established": False}
    result["certificate_sha256"] = digest(result)
    verify_certificate(result)
    return result


def verify_certificate(certificate):
    """Independently check finite coverage, dominance and preference arithmetic.

    Does not call Controller.solve, _certificate, _frontier, or _selection.
    Raw candidate evaluations remain premises; audit_cold checks their incremental
    correspondence to registered evaluator execution. Hashes authenticate neither.
    """
    c = certificate
    expected_fields = {"schema", "namespace", "policy", "snapshot_identity", "snapshot_sha256", "revision",
        "preference", "bounds", "rows", "source_receipts", "evaluated_ids", "unresolved_ids", "unresolved_count",
        "complete", "frontier", "domination_witnesses", "selected", "finite_domain_optimum_established",
        "finite_domain_infeasible_established", "claim_scope", "real_world_correctness_established", "certificate_sha256"}
    require(type(c) is dict and set(c) == expected_fields, "unsupported certificate fields")
    require(c["schema"] == SCHEMA and c["certificate_sha256"] == digest({k: v for k, v in c.items() if k != "certificate_sha256"}),
            "certificate identity mismatch")
    spec = Policy.from_record(c["policy"]).to_record()
    require(same(spec, c["policy"]), "noncanonical policy specification")
    require(type(c["snapshot_identity"]) is str and c["snapshot_sha256"] == hashlib.sha256(c["snapshot_identity"].encode()).hexdigest(),
            "snapshot identity mismatch")
    require(type(c["revision"]) is int and c["revision"] >= 0, "invalid revision")
    snapshot = json.loads(c["snapshot_identity"])
    require(type(snapshot) is dict and set(snapshot) == {"schema", "scope", "revision", "facts", "definitions",
                "input_stamps", "definition_stamps"} and snapshot["schema"] == RUNTIME_SCHEMA
            and canonical(snapshot) == c["snapshot_identity"], "invalid or noncanonical snapshot")
    require(type(snapshot["revision"]) is int and snapshot["revision"] == c["revision"]
            and type(snapshot["scope"]) is str and type(snapshot["facts"]) is dict
            and type(snapshot["definitions"]) is dict and type(snapshot["input_stamps"]) is dict
            and type(snapshot["definition_stamps"]) is dict, "invalid snapshot cut")
    label(c["namespace"])
    require(same(c["preference"], preference_record(c["preference"], spec["metrics"]))
            and same(c["bounds"], bounds_record(c["bounds"], spec["metrics"])), "noncanonical query")
    require(type(c["source_receipts"]) is dict and set(c["source_receipts"]) == {"policy", "preference", "bounds"},
            "policy/query source receipts required")
    def check_receipt(receipt, node, *, definition=None):
        require(type(receipt) is dict and set(receipt) == {"schema", "node_id", "scope", "revision",
                "snapshot_sha256", "value", "definition", "definition_stamp", "dependencies", "evidence_identity"},
                "unsupported kernel receipt")
        require(receipt["schema"] == RECEIPT_SCHEMA and receipt["node_id"] == node
                and receipt["scope"] == snapshot["scope"] and type(receipt["revision"]) is int
                and receipt["revision"] == c["revision"] and receipt["snapshot_sha256"] == c["snapshot_sha256"],
                "receipt is from a different node or snapshot cut")
        stamps = snapshot["input_stamps"] if definition is None else snapshot["definition_stamps"]
        require(node in stamps and receipt["definition_stamp"] == stamps[node], "receipt generation stamp mismatch")
        require(receipt["definition"] == definition and type(receipt["dependencies"]) is list,
                "receipt evaluator definition mismatch")
        for dependency in receipt["dependencies"]:
            require(type(dependency) is dict and set(dependency) == {"kind", "key", "observe", "observed_identity", "support_identity"}
                    and dependency["kind"] in ("read", "keys", "exists") and type(dependency["key"]) is str
                    and dependency["observe"] in ("value", "evidence") and type(dependency["observed_identity"]) is str
                    and type(dependency["support_identity"]) is str, "invalid tracked dependency receipt")
        if definition is None:
            require(not receipt["dependencies"], "source receipt cannot declare derived dependencies")
        require(receipt["evidence_identity"] == digest({key: receipt[key] for key in
                    ("node_id", "value", "definition", "definition_stamp", "dependencies")}),
                "receipt evidence fingerprint mismatch")
    for source, suffix, expected in (("policy", "spec", spec), ("preference", "preference", c["preference"]),
                                     ("bounds", "bounds", c["bounds"])):
        node = c["namespace"] + "/" + suffix
        receipt = c["source_receipts"][source]
        check_receipt(receipt, node)
        require(node in snapshot["facts"] and same(snapshot["facts"][node], expected)
                and same(receipt["value"], expected), "source receipt does not bind the declared policy/query")
    require(type(c["rows"]) is list and type(c["evaluated_ids"]) is list, "finite rows required")
    ids = [row.get("id") for row in c["rows"]]
    require(ids == sorted(ids) and len(set(ids)) == len(ids) and set(ids) <= set(spec["candidates"])
            and ids == c["evaluated_ids"], "duplicate, missing, or undeclared evaluation row")
    values = {}
    for row in c["rows"]:
        require(type(row) is dict and set(row) == {"id", "candidate", "outcome", "result", "receipt"}, "unsupported row")
        require(same(row["candidate"], spec["candidates"][row["id"]]), "candidate assignment changed")
        outcome = outcome_record(row["outcome"], spec["metrics"])
        require(same(outcome, row["outcome"]) and same(row["result"], filtered_outcome(outcome, c["bounds"])),
                "candidate outcome/filter mismatch")
        candidate_key = c["namespace"] + "/candidate/" + row["id"]
        evaluation_key = c["namespace"] + "/evaluation/" + row["id"]
        definition = Definition(spec["evaluator_op"], spec["evaluator_version"],
            {"candidate_id": row["id"], "candidate_key": candidate_key, "parameters": spec["parameters"]})
        require(candidate_key in snapshot["facts"] and same(snapshot["facts"][candidate_key], row["candidate"])
                and evaluation_key in snapshot["definitions"] and same(snapshot["definitions"][evaluation_key], definition.to_record()),
                "candidate or evaluator definition does not belong to the declared snapshot")
        check_receipt(row["receipt"], evaluation_key, definition=definition.identity)
        require(same(outcome_record(row["receipt"]["value"], spec["metrics"]), outcome),
                "row outcome differs from the kernel evaluation receipt")
        if row["result"]["status"] == "eligible":
            values[row["id"]] = tuple(rational(row["result"]["metrics"][m]) * (1 if spec["metrics"][m] == "min" else -1)
                                     for m in sorted(spec["metrics"]))
    require(type(c["frontier"]) is list and c["frontier"] == sorted(set(c["frontier"]))
            and set(c["frontier"]) <= set(values), "invalid qualified frontier")
    # Every retained vector must actually be nondominated by the complete evaluated table.
    expected_frontier = []
    for name, coordinates in values.items():
        eliminated = False
        for other, candidate in values.items():
            if other != name and all(a <= b for a, b in zip(candidate, coordinates)) and candidate != coordinates:
                eliminated = True
                break
        if not eliminated:
            expected_frontier.append(name)
    require(c["frontier"] == sorted(expected_frontier), "frontier omits or retains the wrong alternatives")
    require(type(c["domination_witnesses"]) is dict and set(c["domination_witnesses"]) == set(values),
            "complete dominance coverage required")
    for name, witness in c["domination_witnesses"].items():
        if name in c["frontier"]:
            require(witness is None, "nondominated candidate cannot have elimination witness")
        else:
            require(witness in c["frontier"] and values[witness] != values[name]
                    and all(a <= b for a, b in zip(values[witness], values[name])), "invalid strict dominance witness")
    unresolved = sorted(set(spec["candidates"]) - set(ids)
                        | {row["id"] for row in c["rows"] if row["result"]["status"] == "unknown"})
    complete = not unresolved and spec["unresolved_count"] == 0
    require(c["unresolved_ids"] == unresolved and type(c["unresolved_count"]) is int
            and c["unresolved_count"] == spec["unresolved_count"]
            and c["complete"] is complete, "false full-domain coverage claim")
    metrics = sorted(spec["metrics"])
    preference = c["preference"]
    ranking = []
    for name in c["frontier"]:
        normalized = dict(zip(metrics, values[name]))
        if preference["mode"] == "weighted":
            score = sum((rational(preference["weights"][metric]) * normalized[metric] for metric in metrics), Fraction(0))
            rank = (score, *values[name], name)
        else:
            rank = (*[normalized[metric] for metric in preference["order"]], name)
        ranking.append((rank, name))
    expected_selection = min(ranking)[1] if ranking else None
    require(c["selected"] == expected_selection, "wrong preferred alternative")
    require(c["finite_domain_optimum_established"] is (complete and expected_selection is not None)
            and c["finite_domain_infeasible_established"] is (complete and expected_selection is None), "false optimality/infeasibility claim")
    require(c["claim_scope"] == CLAIM and c["real_world_correctness_established"] is False,
            "unsupported guarantee scope")
    return {"verified": True, "complete": complete, "evaluated_candidates": len(ids),
            "frontier_candidates": len(c["frontier"]), "selected": c["selected"],
            "semantic_evaluator_reexecuted": False}


class Controller:
    """A policy view over Runtime; no independent fact store, ledger, or cache."""
    def __init__(self, runtime, namespace="policy"):
        self.runtime = runtime
        self.namespace = label(namespace)

    def _key(self, kind, candidate=None):
        return self.namespace + "/" + kind + ("/" + candidate if candidate is not None else "")

    def candidate_key(self, candidate):
        return self._key("candidate", label(candidate))

    def evaluation_key(self, candidate):
        return self._key("evaluation", label(candidate))

    def configure(self, policy, preference=None, bounds=None):
        require(type(policy) is Policy, "validated Policy required")
        # Validate everything before applying a single runtime transaction.
        spec = Policy.from_record(policy.to_record()).to_record()
        pref = preference_record(preference, spec["metrics"])
        limits = bounds_record(bounds, spec["metrics"])
        snapshot = self.runtime.export()
        previous = snapshot["facts"].get(self._key("spec"))
        old_ids = set(previous["candidates"]) if previous is not None else set()
        removed = old_ids - set(spec["candidates"])
        updates = {self._key("spec"): spec, self._key("preference"): pref, self._key("bounds"): limits}
        definitions = {}
        for name, candidate in spec["candidates"].items():
            updates[self.candidate_key(name)] = candidate
            definitions[self.evaluation_key(name)] = Definition(spec["evaluator_op"], spec["evaluator_version"],
                {"candidate_id": name, "candidate_key": self.candidate_key(name), "parameters": spec["parameters"]})
        return self.runtime.update(updates=updates, definitions=definitions,
            remove=tuple(self.candidate_key(name) for name in sorted(removed)),
            remove_definitions=tuple(self.evaluation_key(name) for name in sorted(removed)),
            expected_revision=snapshot["revision"])

    def reweight(self, preference=None, bounds=None):
        policy_receipt = self.runtime.demand(self._key("spec"))
        spec = Policy.from_record(policy_receipt.value).to_record()
        updates = {}
        if preference is not None:
            updates[self._key("preference")] = preference_record(preference, spec["metrics"])
        if bounds is not None:
            updates[self._key("bounds")] = bounds_record(bounds, spec["metrics"])
        return self.runtime.update(updates=updates, expected_revision=policy_receipt.revision)

    def solve(self, max_candidates=None):
        require(max_candidates is None or type(max_candidates) is int and max_candidates >= 0,
                "nonnegative candidate-demand cap required")
        # Demands are individually serialized by Runtime. The exported cut and
        # final identity comparison detect interleaved writes across this group.
        # A later write can make the returned historical certificate stale, but
        # cannot turn it into a certificate assembled from mixed snapshots.
        snapshot = self.runtime.export()
        snapshot_identity = canonical(snapshot)
        policy_receipt = self.runtime.demand(self._key("spec"))
        spec = Policy.from_record(policy_receipt.value).to_record()
        pref_receipt = self.runtime.demand(self._key("preference"))
        bounds_receipt = self.runtime.demand(self._key("bounds"))
        preference = preference_record(pref_receipt.value, spec["metrics"])
        bounds = bounds_record(bounds_receipt.value, spec["metrics"])
        names = sorted(spec["candidates"])
        if max_candidates is not None:
            names = names[:max_candidates]
        rows = []
        for name in names:
            receipt = self.runtime.demand(self.evaluation_key(name))
            outcome = outcome_record(receipt.value, spec["metrics"])
            rows.append({"id": name, "candidate": spec["candidates"][name], "outcome": outcome,
                         "result": filtered_outcome(outcome, bounds), "receipt": receipt.to_record()})
        if self.runtime.snapshot_identity != snapshot_identity:
            raise RevisionConflict("context changed during policy synthesis; retry at a coherent cut")
        return _certificate(spec, self.namespace, snapshot_identity, snapshot["revision"],
            preference, bounds, rows, {"policy": policy_receipt.to_record(), "preference": pref_receipt.to_record(),
                                      "bounds": bounds_receipt.to_record()}, names)

    def validate_current(self, certificate):
        """Validate at the observed cut; this is not an atomic external-effect fence."""
        audit = verify_certificate(certificate)
        require(certificate["namespace"] == self.namespace
                and certificate["snapshot_identity"] == self.runtime.snapshot_identity,
                "stale or differently scoped policy certificate; solve again at the current cut")
        # Current demanded receipts bind evaluator results and provenance, including
        # equal-value source replacements. No external effect is committed here.
        current = self.solve(max_candidates=len(certificate["evaluated_ids"]))
        require(canonical(current) == canonical(certificate), "certificate does not match current policy evaluation")
        return dict(audit, current=True)

    def audit_cold(self, certificate):
        self.validate_current(certificate)
        fresh = Controller(self.runtime.cold_runtime(), self.namespace).solve(max_candidates=len(certificate["evaluated_ids"]))
        # Cache/traversal details of proof witnesses may differ; the declared
        # observer is semantic rows, coverage, frontier and preferred candidate.
        fields = ("policy", "preference", "bounds", "evaluated_ids", "unresolved_ids", "unresolved_count",
                  "complete", "frontier", "domination_witnesses", "selected", "finite_domain_optimum_established",
                  "finite_domain_infeasible_established")
        require(all(same(certificate[field], fresh[field]) for field in fields), "cold policy synthesis mismatch")
        observed = lambda c: [{k: row[k] for k in ("id", "candidate", "outcome", "result")} for row in c["rows"]]
        require(same(observed(certificate), observed(fresh)), "incremental candidate outcome differs from cold execution")
        return {"verified": True, "semantic_evaluator_reexecuted": True,
                "candidates_checked": len(certificate["rows"]), "full_domain": certificate["complete"]}

    def counterfactual(self, updates=None, *, remove=(), preference=None, bounds=None,
                       policy=None, scope=None, max_candidates=None):
        """Compare a captured live cut with an isolated alternative.

        The base and alternative start from the same atomic fork. Concurrent
        updates to the original runtime cannot mix their premises. This method
        applies no update to the original, executes no effects, and makes no
        claim that a historical base remains current when the caller uses it.
        Registered evaluator purity remains the kernel contract.
        """
        captured = self.runtime.fork()
        base = Controller(captured, self.namespace).solve(max_candidates=max_candidates)
        alternative = captured.fork(scope=scope or captured.scope + "/counterfactual")
        if updates is not None or remove:
            alternative.update(updates=updates, remove=remove)
        controller = Controller(alternative, self.namespace)
        if policy is not None:
            controller.configure(policy, preference=preference, bounds=bounds)
        elif preference is not None or bounds is not None:
            controller.reweight(preference=preference, bounds=bounds)
        changed = controller.solve(max_candidates=max_candidates)
        def selected_assignment(certificate):
            selected = certificate["selected"]
            return certificate["policy"]["candidates"][selected] if selected is not None else None
        return {"schema": "prlm.incremental-policy-comparison.v1", "base": base, "alternative": changed,
                "selected_id_changed": base["selected"] != changed["selected"],
                "selected_assignment_changed": not same(selected_assignment(base), selected_assignment(changed)),
                "frontier_added": sorted(set(changed["frontier"]) - set(base["frontier"])),
                "frontier_removed": sorted(set(base["frontier"]) - set(changed["frontier"])),
                "applied_to_live": False, "alternative_stats": alternative.stats}
