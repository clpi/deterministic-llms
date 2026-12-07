"""Joint context construction and contingent decisions on one Runtime.

Every declared context layout remains a candidate until its context-conditioned
policy envelope has been composed. The source frontier's envelope order is
preserved by nonnegative, direction-preserving metric maps. A context/model
binding is an explicit predictive premise, not evidence that predictions are
true. It pins the complete request and declared model meaning; live guards and
queries remain ordinary dependencies. Rational mixtures use the same algebra
as contingent_mixture, with the same revealed-randomization information model.
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
import hashlib
from pathlib import Path

import context_compiler as X
import contingent_frontier as F
import contingent_mixture as M
import contingent_policy as C
import incremental_policy as P
import incremental_runtime as R

SCHEMA = "prlm.joint-decision.v1"
SPEC_SCHEMA = "prlm.joint-decision-spec.v1"
BINDING_SCHEMA = "prlm.context-model-binding.v1"
CASE_OP = "prlm.joint-decision-case"
FRONTIER_OP = "prlm.joint-decision-frontier"
SELECT_OP = "prlm.joint-decision-selection"
GEOMETRY_OP = "prlm.joint-decision-geometry"
MIXTURE_OP = "prlm.joint-decision-mixture"
VERSION = "1"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _key(namespace, kind, name=None):
    return namespace + "/decision/" + kind + ("/" + C.digest(name) if name is not None else "")


def _directions(value):
    C.require(type(value) is dict and bool(value)
              and all(type(k) is str and k and v in ("min", "max") for k, v in value.items()),
              "joint metrics require named min/max directions")
    return R.clone(value)


def _mapping(value, directions):
    """Destination -> source, or destination -> {source: nonnegative weight}."""
    C.require(type(value) is dict and set(value) <= set(directions), "metric map names an undeclared joint metric")
    result = {}
    for destination, terms in value.items():
        terms = {terms: 1} if type(terms) is str else terms
        C.require(type(terms) is dict and all(type(k) is str and k for k in terms), "metric map requires source names")
        result[destination] = {}
        for source, coefficient in sorted(terms.items()):
            coefficient = P.rational(coefficient)
            C.require(coefficient >= 0, "joint metric maps must preserve source dominance; negative coefficient")
            if coefficient:
                result[destination][source] = P.encoded(coefficient)
    return result


def _map_check(mapping, source_directions, directions):
    for destination, terms in mapping.items():
        for source in terms:
            C.require(source in source_directions and source_directions[source] == directions[destination],
                      "joint metric map must preserve every source metric direction")


def _mapped(mapping, values, destination):
    return sum((P.rational(weight) * P.rational(values[source])
                for source, weight in mapping.get(destination, {}).items()), Fraction(0))


def context_case(compiler, layout, frontier, binding):
    """Reference existing views; creates no copied model or Runtime."""
    C.require(type(compiler) is X.Compiler and type(frontier) is F.Frontier
              and compiler.runtime is frontier.runtime, "context and frontier must share one Runtime")
    return {"context_namespace": compiler.namespace, "layout": C.label(layout),
            "policy_namespace": frontier.namespace, "binding": C.label(binding)}


def _case_record(record):
    fields = {"context_namespace", "layout", "policy_namespace", "binding"}
    C.require(type(record) is dict and set(record) == fields, "joint case needs existing context, layout, frontier and binding")
    return {key: C.label(record[key]) for key in sorted(fields)}


def _spec(value):
    fields = {"schema", "interpreter", "cases", "metrics", "policy_metrics", "context_metrics", "unresolved_count"}
    C.require(type(value) is dict and set(value) == fields and value["schema"] == SPEC_SCHEMA,
              "malformed joint decision specification")
    C.require(value["interpreter"] == {"op": FRONTIER_OP, "version": VERSION,
              "source_sha256": SOURCE_SHA256, "frontier_source_sha256": F.SOURCE_SHA256,
              "mixture_source_sha256": M.SOURCE_SHA256}, "joint interpreter source changed; reconfigure and requalify")
    directions = _directions(value["metrics"])
    C.require(type(value["cases"]) is dict, "explicit finite joint cases required")
    for case_id, case in value["cases"].items():
        C.label(case_id); _case_record(case)
    for kind in ("policy_metrics", "context_metrics"):
        C.require(R.canonical(_mapping(value[kind], directions)) == R.canonical(value[kind]), "noncanonical joint metric map")
    C.require(set(value["policy_metrics"]) | set(value["context_metrics"]) == set(directions),
              "every joint metric requires an explicit context or policy contribution")
    C.require(type(value["unresolved_count"]) is int and value["unresolved_count"] >= 0,
              "nonnegative omitted joint-case count required")
    return value


def _settings(value):
    C.require(type(value) is dict and set(value) == {"max_policies", "max_bases"}
              and all(type(v) is int and v >= 0 for v in value.values()), "nonnegative joint construction caps required")
    return value


def _checked(reader, key, definition, message):
    """Evidence is tracked before consuming any definition or dependency data."""
    evidence = reader.evidence(key)
    C.require(evidence is not None and evidence["definition"] == definition.identity, message)
    return evidence


def _context_spec(reader, namespace):
    prefix = namespace + "/"
    spec = P.Policy.from_record(reader.get(prefix + "policy/spec", observe="evidence")).to_record()
    C.require(spec["evaluator_op"] == X.EVALUATE_OP and spec["evaluator_version"] == X.VERSION
              and spec["parameters"] == {"config": prefix + "configuration", "frame": prefix + "frame",
                  "qualify_prefix": prefix + "qualified/", "token_prefix": prefix + "tokens/"},
              "joint context source must use the declared context compiler")
    return spec


def _context(reader, namespace, layout):
    """Read one compiler layout without demanding standalone context selection."""
    prefix, candidate = namespace + "/", X._part(layout)
    spec = _context_spec(reader, namespace)
    C.require(candidate in spec["candidates"], "joint context layout was withdrawn; reconfigure the case domain")
    config = X._config(reader.get(prefix + "configuration", observe="evidence"))
    candidate_key = prefix + "policy/candidate/" + candidate
    C.require(reader.get(candidate_key, observe="evidence") == spec["candidates"][candidate],
              "context candidate fact disagrees with its declared domain")
    evaluation = prefix + "policy/evaluation/" + candidate

    def expected(key):
        suffix = key[len(prefix):] if key.startswith(prefix) else ""
        if suffix.startswith("policy/evaluation/"):
            identity = suffix[len("policy/evaluation/"):]
            C.require(identity in spec["candidates"], "undeclared context evaluation dependency")
            return R.Definition(X.EVALUATE_OP, X.VERSION, {"candidate_id": identity,
                "candidate_key": prefix + "policy/candidate/" + identity, "parameters": spec["parameters"]})
        if suffix.startswith("qualified/"):
            identity = suffix[len("qualified/"):]
            return R.Definition(X.QUALIFY_OP, X.VERSION, {"item": prefix + "item/" + identity,
                "metrics": config["metrics"], "qualify_prefix": prefix + "qualified/"})
        if suffix.startswith("text/"):
            return R.Definition(X.TEXT_OP, X.VERSION, {"item": prefix + "item/" + suffix[len("text/"):]})
        if suffix.startswith("render/"):
            identity = suffix[len("render/"):]
            return R.Definition(X.RENDER_OP, X.VERSION, {"candidate": prefix + "policy/candidate/" + identity,
                "frame": prefix + "frame", "text_prefix": prefix + "text/"})
        if suffix.startswith("tokens/"):
            identity = suffix[len("tokens/"):]
            token = config["tokenizer"]
            return R.Definition(token["op"], token["version"], {"render": prefix + "render/" + identity,
                "tokenizer": token})
        return None

    keys = {prefix + "policy/spec", prefix + "configuration", candidate_key}
    root = _checked(reader, evaluation, expected(evaluation), "context layout was replaced by another interpreter or input")
    pending, visited = deque([root]), set()
    while pending:
        evidence = pending.popleft()
        key = evidence["node_id"]
        if key in visited:
            continue
        visited.add(key); keys.add(key)
        for dependency in evidence["dependencies"]:
            if dependency["kind"] != "read":
                continue
            child = dependency["key"]
            keys.add(child)
            definition = expected(child)
            if definition is not None and child not in visited:
                pending.append(_checked(reader, child, definition,
                    "context computation was replaced by another interpreter or input"))
    outcome = P.outcome_record(root["value"], spec["metrics"])
    return outcome, {"namespace": namespace, "layout": layout, "evaluation": evaluation}, sorted(keys), spec


def _model(reader, namespace):
    key = C._key(namespace, "model")
    meta = C.model_record(reader.get(key, observe="evidence"))
    keys = [key]
    states, actions = {}, {}
    for name in meta["states"]:
        key = C._key(namespace, "state", name)
        states[name] = C.state_record(reader.get(key, observe="evidence"), meta["metrics"], meta["actions"])
        keys.append(key)
    for name in meta["actions"]:
        key = C._key(namespace, "action", name)
        actions[name] = C.action_record(reader.get(key, observe="evidence"), meta["metrics"], meta["capacities"], meta["states"])
        keys.append(key)
    # Compilation counts and current query are execution scope, not predictions.
    meaning = {"model": {k: v for k, v in meta.items() if k not in ("total_nodes", "compiled_nodes")},
               "states": states, "actions": actions}
    return meta, C.digest(meaning), keys


def _context_identity(packet):
    C.require(type(packet) is dict and packet.get("schema") == X.SCHEMA
              and packet.get("request_sha256") == X.value_digest({k: v for k, v in packet.items() if k != "request_sha256"}),
              "malformed exact context request identity")
    return {key: R.clone(packet[key]) for key in ("request_sha256", "model", "tokenizer")}


def _binding(value):
    C.require(type(value) is dict and set(value) == {"schema", "context", "model_sha256", "guards"}
              and value["schema"] == BINDING_SCHEMA, "malformed explicit context-to-model premise")
    C.require(type(value["context"]) is dict and set(value["context"]) == {"request_sha256", "model", "tokenizer"}
              and type(value["model_sha256"]) is str and len(value["model_sha256"]) == 64,
              "context-to-model premise needs exact request and predictive model identities")
    C.require(type(value["guards"]) is list and value["guards"] == sorted(set(value["guards"]))
              and all(type(k) is str and k for k in value["guards"]), "canonical qualification guard names required")
    return value


class _SnapshotReader:
    """Read adapter used only outside evaluators while authoring a premise."""
    def __init__(self, runtime):
        self.runtime = runtime

    def get(self, key, default=None, *, observe="value"):
        try:
            return self.runtime.demand(key).value
        except KeyError as error:
            if error.args == (key,):
                return R.clone(default)
            raise

    def evidence(self, key):
        try:
            receipt = self.runtime.demand(key).to_record()
        except KeyError as error:
            if error.args == (key,):
                return None
            raise
        return {k: receipt[k] for k in ("node_id", "value", "definition", "definition_stamp", "dependencies", "evidence_identity")}


def context_model_binding(compiler, layout, frontier, *, guards=()):
    """Construct a reviewable assertion; the caller explicitly installs it as a fact.

    This attests only the supplied prediction model's applicability to this
    request. No statistical calibration, external truth, or effect is implied.
    """
    C.require(type(compiler) is X.Compiler and type(frontier) is F.Frontier
              and compiler.runtime is frontier.runtime, "context and model require one shared Runtime")
    runtime, cut = compiler.runtime, compiler.runtime.snapshot_sha256
    reader = _SnapshotReader(runtime)
    outcome, _, _, _ = _context(reader, compiler.namespace, layout)
    C.require(outcome["status"] == "eligible", "only a currently admitted context request can qualify predictions")
    _, model_sha256, _ = _model(reader, frontier.namespace)
    result = _binding({"schema": BINDING_SCHEMA, "context": _context_identity(outcome["payload"]),
                       "model_sha256": model_sha256, "guards": sorted(set(guards))})
    C.require(runtime.snapshot_sha256 == cut, "context changed while constructing model premise")
    return result


def _source_frontier(reader, namespace):
    root_key = F._key(namespace, "frontier")
    root = _checked(reader, root_key, R.Definition(F.FRONTIER_OP, F.VERSION, {"namespace": namespace}),
                    "joint source frontier was replaced by another interpreter or input")
    pending, nodes, keys = deque([root]), {}, {root_key}
    prefix = namespace + "/pareto/value/"
    while pending:
        evidence = pending.popleft()
        for dependency in evidence["dependencies"]:
            if dependency["kind"] != "read":
                continue
            key = dependency["key"]
            keys.add(key)
            if not key.startswith(prefix) or key in nodes:
                continue
            child = reader.evidence(key)
            value = child["value"]
            C.require(type(value) is dict and {"state", "steps", "resources"} <= set(value), "malformed source frontier computation")
            parameters = {"namespace": namespace, **{k: value[k] for k in ("state", "steps", "resources")}}
            C.require(child["definition"] == R.Definition(F.VALUE_OP, F.VERSION, parameters).identity
                      and key == F.value_key(namespace, value["state"], value["steps"], value["resources"]),
                      "source frontier child was replaced by another interpreter or input")
            nodes[key] = child
            pending.append(child)
    return root["value"], sorted(nodes), sorted(keys)


def _case(reader, params):
    namespace, case_id = params["namespace"], params["case"]
    spec = _spec(reader.get(_key(namespace, "spec")))
    case = spec["cases"][case_id]
    outcome, context_ref, keys, context_spec = _context(reader, case["context_namespace"], case["layout"])
    base = {"case": case_id, "context_ref": context_ref, "policies": [], "source_nodes": [],
            "source_keys": keys, "residuals": [], "complete": False, "status": "unknown"}
    _map_check(spec["context_metrics"], context_spec["metrics"], spec["metrics"])
    if outcome["status"] != "eligible":
        complete = outcome["status"] == "ineligible"
        return {**base, "complete": complete, "status": "infeasible" if complete else "unknown",
                "residuals": [] if complete else [{"kind": "context_unknown", "reasons": outcome["reasons"]}]}
    meta, model_sha256, model_keys = _model(reader, case["policy_namespace"])
    _map_check(spec["policy_metrics"], meta["metrics"], spec["metrics"])
    base["source_keys"] = sorted(set(keys + model_keys + [case["binding"]]))
    premise = reader.get(case["binding"], observe="evidence")
    if premise is None:
        return {**base, "residuals": [{"kind": "context_model_premise_missing", "binding": case["binding"]}]}
    premise = _binding(premise)
    mismatches = []
    if premise["context"] != _context_identity(outcome["payload"]):
        mismatches.append("context_request_changed")
    if premise["model_sha256"] != model_sha256:
        mismatches.append("predictive_model_changed")
    if mismatches:
        return {**base, "residuals": [{"kind": "context_model_premise_stale", "mismatches": mismatches,
                                       "binding": case["binding"]}]}
    qualifications = {key: reader.get(key, observe="evidence") for key in premise["guards"]}
    C.require(all(value is None or type(value) is bool for value in qualifications.values()), "model qualification guard must be true, false or unknown")
    base["source_keys"] = sorted(set(base["source_keys"] + premise["guards"]))
    if any(value is False for value in qualifications.values()):
        return {**base, "complete": True, "status": "infeasible"}
    if any(value is None for value in qualifications.values()):
        return {**base, "residuals": [{"kind": "model_qualification_unknown"}]}
    source, nodes, source_keys = _source_frontier(reader, case["policy_namespace"])
    policies = []
    for policy in source["policies"]:
        source_ref = {"namespace": case["policy_namespace"], "node": source["node"], "policy": policy["id"], "case": case_id}
        description = {"source": source_ref, "request_sha256": outcome["payload"]["request_sha256"]}
        policies.append({**R.clone(policy), "id": C.digest(description), "source": source_ref,
                         "source_policy": R.clone(policy), "context": R.clone(outcome["payload"]),
                         "context_ref": context_ref, "context_metrics": outcome["metrics"]})
    return {**base, "complete": source["complete"], "status": source["status"], "policies": policies,
            "source_nodes": nodes, "source_keys": sorted(set(base["source_keys"] + source_keys)),
            "residuals": [{"kind": "policy_frontier_incomplete", "node": source["node"], "residuals": source["residuals"]}]
                         if not source["complete"] else []}


def _frontier(reader, params):
    namespace = params["namespace"]
    spec = _spec(reader.get(_key(namespace, "spec")))
    settings = _settings(reader.get(_key(namespace, "settings")))
    residuals, all_policies, alternatives = [], [], []
    by_context = {}
    for case_id, case in sorted(spec["cases"].items()):
        by_context.setdefault(case["context_namespace"], set()).add(X._part(case["layout"]))
        result = _checked(reader, _key(namespace, "case", case_id),
            R.Definition(CASE_OP, VERSION, {"namespace": namespace, "case": case_id}),
            "joint case was replaced by another interpreter or input")["value"]
        alternatives.append({"case": case_id, "status": result["status"], "complete": result["complete"],
                             "known_policies": len(result["policies"]), "residuals": result["residuals"]})
        residuals.extend({"case": case_id, **row} for row in result["residuals"])
        all_policies.extend(result["policies"])
    for context_namespace, covered in sorted(by_context.items()):
        context_spec = _context_spec(reader, context_namespace)
        missing = sorted(set(context_spec["candidates"]) - covered)
        if missing:
            residuals.append({"kind": "context_layouts_without_models", "context_namespace": context_namespace,
                "layouts": [context_spec["candidates"][candidate]["layout"] for candidate in missing], "count": len(missing)})
        if context_spec["unresolved_count"]:
            residuals.append({"kind": "context_domain_incomplete", "context_namespace": context_namespace,
                              "unresolved_count": context_spec["unresolved_count"]})
    if spec["unresolved_count"]:
        residuals.append({"kind": "joint_domain_incomplete", "unresolved_count": spec["unresolved_count"]})
    all_policies.sort(key=lambda policy: policy["id"])
    count = min(len(all_policies), settings["max_policies"])
    if count < len(all_policies):
        residuals.append({"kind": "joint_policy_cap", "known_policies": len(all_policies),
                          "processed_policies": count, "omitted_policies": len(all_policies) - count})
    composed = []
    for policy in all_policies[:count]:
        points = []
        for point in policy["source_policy"]["envelope"]:
            values = {metric: P.encoded(_mapped(spec["policy_metrics"], point["metrics"], metric)
                        + _mapped(spec["context_metrics"], policy["context_metrics"], metric)) for metric in spec["metrics"]}
            points.append(F._point(values, {"kind": "joint", "case": policy["source"]["case"],
                                           "source_point": point["id"], "source_witness": point["witness"]}))
        identity = {"source": policy["source"], "request_sha256": policy["context"]["request_sha256"], "envelope": points}
        composed.append({**policy, "id": C.digest(identity), "envelope": points})
        reader.record_work("joint_policy_compositions")
    policies, witnesses = F._prune(composed, spec["metrics"])
    complete = not residuals
    return {"node": _key(namespace, "frontier"), "state": "joint", "steps": None, "resources": {},
            "policies": policies, "complete": complete,
            "status": ("exact" if complete else "partial") if policies else ("infeasible" if complete else "unknown"),
            "alternatives": alternatives, "residuals": residuals, "dominance_witnesses": witnesses,
            "order": F.ORDER, "known_policies": len(all_policies), "processed_policies": count,
            "work": {"joint_policies": count}, "context_first_pruning": False,
            "scope": "all qualified declared context-layout/model cases and accounted residual domain"}


def _read_joint_frontier(reader, namespace):
    return _checked(reader, _key(namespace, "frontier"),
        R.Definition(FRONTIER_OP, VERSION, {"namespace": namespace}),
        "joint frontier was replaced by another interpreter or input")["value"]


def _select(reader, params):
    namespace = params["namespace"]
    spec = _spec(reader.get(_key(namespace, "spec")))
    frontier = _read_joint_frontier(reader, namespace)
    preference = P.preference_record(reader.get(_key(namespace, "preference")), spec["metrics"])
    limits = F.limits_record(reader.get(_key(namespace, "limits")), spec["metrics"])
    eligible, worst = [], {}
    for policy in frontier["policies"]:
        if F._within(policy["envelope"], limits, spec["metrics"]):
            eligible.append(policy)
            worst[policy["id"]] = max(policy["envelope"], key=lambda point: (
                C._objective(point["metrics"], spec["metrics"], preference), F._vector(point["metrics"], spec["metrics"]), point["id"]))
            reader.record_work("joint_policy_objectives")
    selected = min(eligible, key=lambda policy: (C._objective(worst[policy["id"]]["metrics"], spec["metrics"], preference),
                                                policy["id"])) if eligible else None
    point = worst[selected["id"]] if selected else None
    return {"status": ("exact" if frontier["complete"] else "partial") if selected else (
                "infeasible" if frontier["complete"] else "unknown"),
            "selected": None if selected is None else selected["action"],
            "selected_policy": None if selected is None else selected["id"],
            "metrics": None if point is None else point["metrics"],
            "objective": None if point is None else [P.encoded(v) for v in C._objective(point["metrics"], spec["metrics"], preference)],
            "worst_point": point, "continuations": [] if selected is None else selected["continuations"],
            "envelope": [] if selected is None else selected["envelope"],
            "context_ref": None if selected is None else selected["context_ref"],
            "source": None if selected is None else selected["source"],
            "frontier_node": frontier["node"], "frontier_complete": frontier["complete"], "complete": frontier["complete"],
            "known_frontier_size": len(frontier["policies"]), "eligible_policies": [policy["id"] for policy in eligible],
            "limits": limits, "preference": preference, "order": F.ORDER,
            "scope": "joint declared context and deterministic contingent decisions with exact attainable envelopes"}


def _geometry(reader, params):
    namespace = params["namespace"]
    spec = _spec(reader.get(_key(namespace, "spec")))
    settings = _settings(reader.get(_key(namespace, "settings")))
    frontier = _read_joint_frontier(reader, namespace)
    limits = F.limits_record(reader.get(_key(namespace, "limits")), spec["metrics"])
    return M.mixture_geometry(frontier, spec["metrics"], limits, settings["max_bases"], reader.record_work)


def _mixture(reader, params):
    namespace = params["namespace"]
    spec = _spec(reader.get(_key(namespace, "spec")))
    frontier = _read_joint_frontier(reader, namespace)
    geometry = _checked(reader, _key(namespace, "geometry"), R.Definition(GEOMETRY_OP, VERSION, {"namespace": namespace}),
                        "joint geometry was replaced by another interpreter or input")["value"]
    preference = P.preference_record(reader.get(_key(namespace, "preference")), spec["metrics"])
    return M.mixture_selection(geometry, frontier, spec["metrics"], preference, reader.record_work)


def register(registry):
    for op, function in ((CASE_OP, _case), (FRONTIER_OP, _frontier), (SELECT_OP, _select),
                         (GEOMETRY_OP, _geometry), (MIXTURE_OP, _mixture)):
        registry.register(op, VERSION, function)
    return registry


class Joint:
    """Maintained decision view, never a second context/model/state owner."""
    def __init__(self, runtime, namespace="joint"):
        self.runtime, self.namespace = runtime, C.label(namespace)

    def root_key(self, mode="pure"):
        C.require(mode in ("pure", "mixture"), "joint mode must be pure or mixture")
        return _key(self.namespace, "selection" if mode == "pure" else "mixture")

    @property
    def frontier_key(self):
        return _key(self.namespace, "frontier")

    @property
    def geometry_key(self):
        return _key(self.namespace, "geometry")

    def case_key(self, case_id):
        return _key(self.namespace, "case", case_id)

    def source_descriptor(self):
        return {"namespace": self.namespace}

    def expected_definitions(self, mode="pure"):
        """Exact interpreter contracts for replay/dispatch admission guards."""
        definitions = {self.root_key(mode): R.Definition(SELECT_OP if mode == "pure" else MIXTURE_OP,
                           VERSION, {"namespace": self.namespace}),
                       self.frontier_key: R.Definition(FRONTIER_OP, VERSION, {"namespace": self.namespace})}
        if mode == "mixture":
            definitions[self.geometry_key] = R.Definition(GEOMETRY_OP, VERSION, {"namespace": self.namespace})
        spec = _spec(self.runtime.demand(_key(self.namespace, "spec")).value)
        definitions.update({self.case_key(case_id): R.Definition(CASE_OP, VERSION,
            {"namespace": self.namespace, "case": case_id}) for case_id in spec["cases"]})
        return definitions

    def configure(self, cases, *, metrics, policy_metrics, context_metrics=None, preference=None,
                  limits=None, max_policies=100000, max_bases=100000, unresolved_count=0):
        directions = _directions(metrics)
        spec = _spec({"schema": SPEC_SCHEMA, "interpreter": {"op": FRONTIER_OP, "version": VERSION,
            "source_sha256": SOURCE_SHA256, "frontier_source_sha256": F.SOURCE_SHA256,
            "mixture_source_sha256": M.SOURCE_SHA256},
            "cases": {C.label(k): _case_record(v) for k, v in cases.items()}, "metrics": directions,
            "policy_metrics": _mapping(policy_metrics, directions),
            "context_metrics": _mapping({} if context_metrics is None else context_metrics, directions),
            "unresolved_count": unresolved_count})
        settings = _settings({"max_policies": max_policies, "max_bases": max_bases})
        preference = P.preference_record(preference, directions)
        limits = F.limits_record(limits, directions)
        before = self.runtime.export()
        prefix = self.namespace + "/decision/"
        owned = {key for key in before["facts"] | before["definitions"] if key.startswith(prefix)}
        previous = before["facts"].get(_key(self.namespace, "spec"))
        C.require(not owned or type(previous) is dict and previous.get("schema") == SPEC_SCHEMA,
                  "joint namespace contains another owner")
        facts = {_key(self.namespace, "spec"): spec, _key(self.namespace, "settings"): settings,
                 _key(self.namespace, "preference"): preference, _key(self.namespace, "limits"): limits}
        definitions = {self.frontier_key: R.Definition(FRONTIER_OP, VERSION, {"namespace": self.namespace}),
            self.root_key(): R.Definition(SELECT_OP, VERSION, {"namespace": self.namespace}),
            self.root_key("mixture"): R.Definition(MIXTURE_OP, VERSION, {"namespace": self.namespace}),
            self.geometry_key: R.Definition(GEOMETRY_OP, VERSION, {"namespace": self.namespace})}
        definitions.update({self.case_key(case_id): R.Definition(CASE_OP, VERSION, {"namespace": self.namespace, "case": case_id})
                            for case_id in spec["cases"]})
        # Validate metric safety and references without evaluating the expensive
        # policy product, and without leaving partial state if validation fails.
        reader = _SnapshotReader(self.runtime)
        for case in spec["cases"].values():
            context_spec = _context_spec(reader, case["context_namespace"])
            C.require(X._part(case["layout"]) in context_spec["candidates"], "joint case names an undeclared context layout")
            meta = C.model_record(reader.get(C._key(case["policy_namespace"], "model")))
            _map_check(spec["context_metrics"], context_spec["metrics"], directions)
            _map_check(spec["policy_metrics"], meta["metrics"], directions)
            source_key = F._key(case["policy_namespace"], "frontier")
            expected = R.Definition(F.FRONTIER_OP, F.VERSION, {"namespace": case["policy_namespace"]})
            C.require(before["definitions"].get(source_key) == expected.to_record(),
                      "attach the source contingent frontier before the joint view")
        return self.runtime.update(facts, definitions=definitions,
            remove=sorted(key for key in owned & before["facts"].keys() if key not in facts),
            remove_definitions=sorted(key for key in owned & before["definitions"].keys() if key not in definitions),
            expected_revision=before["revision"])

    def reweight(self, preference):
        receipt = self.runtime.demand(_key(self.namespace, "spec"))
        spec = _spec(receipt.value)
        return self.runtime.update({_key(self.namespace, "preference"): P.preference_record(preference, spec["metrics"])},
                                   expected_revision=receipt.revision)

    def set_limits(self, limits):
        receipt = self.runtime.demand(_key(self.namespace, "spec"))
        spec = _spec(receipt.value)
        return self.runtime.update({_key(self.namespace, "limits"): F.limits_record(limits, spec["metrics"])},
                                   expected_revision=receipt.revision)

    def set_caps(self, *, max_policies=None, max_bases=None):
        receipt = self.runtime.demand(_key(self.namespace, "settings"))
        settings = receipt.value
        for key, value in (("max_policies", max_policies), ("max_bases", max_bases)):
            if value is not None:
                settings[key] = value
        return self.runtime.update({_key(self.namespace, "settings"): _settings(settings)}, expected_revision=receipt.revision)

    def prepare(self):
        """Synchronize the reachable source programs before capturing a cut.

        The version-2 contingent compiler installs only reachable definitions.
        Structural edits and query changes can therefore require definitions
        that were absent in the old query. Durable callers must include this
        preparation in the same Journal edit as those source changes.
        """
        spec = _spec(self.runtime.demand(_key(self.namespace, "spec")).value)
        for namespace in sorted({case["policy_namespace"] for case in spec["cases"].values()}):
            F.Frontier(C.Planner(self.runtime, namespace))._query(None, None, None)

    def solve(self, *, mode="pure"):
        self.prepare()
        cut = self.runtime.snapshot_sha256
        root = self.runtime.demand(self.root_key(mode))
        expected = R.Definition(SELECT_OP if mode == "pure" else MIXTURE_OP, VERSION, {"namespace": self.namespace})
        C.require(root.definition == expected.identity, "joint selection root is not the declared interpreter")
        frontier = self.runtime.demand(self.frontier_key)
        C.require(frontier.definition == R.Definition(FRONTIER_OP, VERSION, {"namespace": self.namespace}).identity,
                  "joint frontier is not the declared interpreter")
        spec = _spec(self.runtime.demand(_key(self.namespace, "spec")).value)
        cases, node_keys, source_keys = {}, set(), {_key(self.namespace, kind) for kind in ("spec", "settings", "preference", "limits")}
        for case_id in spec["cases"]:
            receipt = self.runtime.demand(self.case_key(case_id))
            C.require(receipt.definition == R.Definition(CASE_OP, VERSION, {"namespace": self.namespace, "case": case_id}).identity,
                      "joint case is not the declared interpreter")
            cases[case_id] = receipt.to_record()
            node_keys.update(receipt.value["source_nodes"])
            source_keys.update(receipt.value["source_keys"])
        nodes = {key: self.runtime.demand(key).to_record() for key in sorted(node_keys)}
        sources = {}
        for key in sorted(source_keys - node_keys):
            try:
                sources[key] = self.runtime.demand(key).to_record()
            except KeyError as error:
                if error.args != (key,):
                    raise
                # Missing qualification is represented by the tracked case
                # read and explicit unknown residual; it is not a source fact.
        geometry = None if mode == "pure" else self.runtime.demand(self.geometry_key)
        if geometry is not None:
            C.require(geometry.definition == R.Definition(GEOMETRY_OP, VERSION, {"namespace": self.namespace}).identity,
                      "joint geometry is not the declared interpreter")
        if cut != self.runtime.snapshot_sha256:
            raise R.RevisionConflict("context changed during joint decision synthesis")
        complete = root.value["complete"]
        feasible = root.value["selected_policy" if mode == "pure" else "selected"] is not None
        return {"schema": SCHEMA, "namespace": self.namespace, "mode": mode, "snapshot_sha256": cut,
                "revision": root.revision, "root": root.to_record(), "frontier": frontier.to_record(),
                "geometry": None if geometry is None else geometry.to_record(), "cases": cases,
                "nodes": nodes, "sources": sources,
                "claim": {"feasible": feasible, "complete": complete,
                    "optimal_in_declared_joint_class": feasible and complete,
                    "infeasible_in_declared_joint_class": not feasible and complete,
                    "context_first_pruning": False, "external_model_truth": False,
                    "unbounded_optimality": False, "actual_randomness_established": False,
                    "information": "deterministic" if mode == "pure" else M.INFORMATION,
                    "scope": "declared finite joint context-layout/model decision domain"}}

    def validate_current(self, plan):
        C.require(type(plan) is dict and plan.get("schema") == SCHEMA and plan.get("namespace") == self.namespace,
                  "joint plan belongs to another interpreter or namespace")
        C.require(R.canonical(plan) == R.canonical(self.solve(mode=plan["mode"])), "stale or altered joint decision plan")
        return {"current": True, "snapshot_sha256": plan["snapshot_sha256"]}

    def audit_cold(self, plan):
        C.require(plan["snapshot_sha256"] == self.runtime.snapshot_sha256, "cold audit requires current joint plan")
        cold = Joint(self.runtime.cold_runtime(), self.namespace).solve(mode=plan["mode"])
        C.require(R.canonical(plan) == R.canonical(cold), "incremental joint decision differs from cold evaluation")
        return {"verified": True, "scope": "registered joint interpreter at this snapshot"}

    def witness(self, plan, policy_id=None):
        self.validate_current(plan)
        if policy_id is None:
            C.require(plan["mode"] == "pure", "mixture witness requires an explicit draw or member policy ID")
            policy_id = plan["root"]["value"]["selected_policy"]
        policy = next((row for row in plan["frontier"]["value"]["policies"] if row["id"] == policy_id), None)
        C.require(policy is not None, "no such currently checked joint witness")
        return R.clone(policy)

    def source_closure(self, plan, policy_id=None):
        policy = self.witness(plan, policy_id)
        case = plan["cases"][policy["source"]["case"]]["value"]
        keys = set(case["source_keys"]) | {_key(self.namespace, "spec")}
        return {key: R.clone(policy[key]) for key in ("context", "context_ref", "source")} | {
            "case": policy["source"]["case"],
            "nodes": {key: R.clone(plan["nodes"][key]) for key in case["source_nodes"]},
            "sources": {key: R.clone(value) for key, value in plan["sources"].items() if key in keys}}

    def _draw(self, plan, u):
        C.require(plan["mode"] == "mixture", "draw requires joint mixture mode")
        # The existing interpretation is independent of its owning view and
        # retains annotated joint policies unchanged.
        return {**M.Mixture._draw(self, plan, u), "schema": "prlm.joint-decision-draw.v1"}

    def draw(self, plan, rational_u):
        self.validate_current(plan)
        return self._draw(plan, P.rational(rational_u))

    def draw_index(self, plan, index):
        self.validate_current(plan)
        bound = plan["root"]["value"].get("uniform_index_bound")
        C.require(type(index) is int and type(bound) is int and 0 <= index < bound,
                  "draw index must lie in the declared finite uniform domain")
        return {**self._draw(plan, Fraction(index, bound)), "index": index, "uniform_index_bound": bound}
