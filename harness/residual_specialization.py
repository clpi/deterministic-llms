"""Automatic finite-program specialization on the existing Runtime and Journal.

The compiler derives scoped additive factors from the residual expression AST.
The existing factor interpreter eliminates only under a sufficient separator
and an observer order that preserves public objectives and canonical choices.
Dense/opaque programs retain the original residual search. No model response,
external truth, or infinite-domain optimum is inferred from finite closure.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import incremental_runtime as R
import incremental_policy as P
import incremental_factor_policy as F
import residual_bounds as B
import residual_factor_compiler as C
import residual_search as S

SCHEMA = "prlm.residual-specialization.v2"
SELECT_OP = "prlm.specialized-residual-selection"
VERSION = "2"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _key(namespace, part):
    return namespace + "/" + part


def _selection_definition(namespace, search_namespace):
    return R.Definition(SELECT_OP, VERSION, {"namespace": namespace, "search_namespace": search_namespace})


def _read(reader):
    def read(key):
        if not reader.exists(key):
            raise KeyError(key)
        return reader.get(key)
    return read


def _selection(reader, params):
    P.require(type(params) is dict and set(params) == {"namespace", "search_namespace"},
              "exact specialization selection parameters required")
    namespace, search_namespace = params["namespace"], params["search_namespace"]
    plan = C.Plan.from_record(reader.get(_key(namespace, "plan")))
    record = plan.to_record()
    problem = S.Problem.from_record(reader.get(S._key(search_namespace, "problem"))).to_record()
    bounds = P.bounds_record(reader.get(S._key(search_namespace, "bounds")), problem["metrics"])
    pref = P.preference_record(reader.get(S._key(search_namespace, "preference")), problem["metrics"])
    original = record["original"]
    P.require(original == {"program": problem["program"], "factors": problem["factors"],
                           "metrics": problem["metrics"], "bounds": bounds},
              "compiled program no longer matches the residual problem/query")
    guard = reader.evidence(_key(namespace, "source-guard"))
    P.require(guard is not None
              and guard["definition"] == C.source_guard_definition(_key(namespace, "plan")).identity
              and guard["value"] == {"qualified": True, "reason": None},
              "eager constraint channels require current total-source qualification")
    table = reader.get(F._key(namespace, "tree", "r"))
    P.require(type(table) is dict and table.get("schema") == F.NODE_SCHEMA,
              "compiled root factor table required")
    rows, unknown = {}, 0
    for item in table["rows"]:
        truth = B._Interpreter({}, lambda name: item["values"][name]).predicate(record["predicate"], {})
        if truth is None:
            unknown += 1
            continue
        if truth is False:
            continue
        labels = record["variables"]
        P.require(set(item["assignment"]) == set(labels), "compiled root omits an original variable")
        indices = {v: labels[v].index(item["assignment"][v]) for v in labels}
        assignment = {v: problem["factors"][v][i] for v, i in indices.items()}
        ordinal, total = 0, 1
        for v in sorted(labels):
            ordinal = ordinal * len(labels[v]) + indices[v]
            total *= len(labels[v])
        name = "c" + str(ordinal).zfill(len(str(total - 1)))
        outcome = P.outcome_record({"status": "eligible", "metrics": {
            m: item["values"][m] for m in problem["metrics"]}, "reasons": []}, problem["metrics"])
        row = {"id": name, "assignment": assignment, "result": outcome}
        vector = P.vector(outcome, problem["metrics"])
        if vector not in rows or name < rows[vector]["id"]:
            rows[vector] = row
    rows = sorted(rows.values(), key=lambda row: row["id"])
    selection = P.select_qualified_rows(rows, problem["metrics"], pref)
    by_id = {row["id"]: row for row in rows}
    frontier = [by_id[name] for name in selection["frontier"]]
    selected = by_id.get(selection["selected"])
    # Re-execute the chosen original program, with tracked live reads, before
    # presenting its assignment. The optimizer never supplies a trusted score.
    if selected is not None:
        box = {v: [next(i for i, option in enumerate(problem["factors"][v])
                        if R.canonical(option) == R.canonical(selected["assignment"][v])), 0]
               for v in problem["factors"]}
        box = {v: [interval[0], interval[0] + 1] for v, interval in box.items()}
        original_result = P.filtered_outcome(P.outcome_record(B.point_outcome(
            problem["program"], problem["factors"], box, _read(reader)), problem["metrics"]), bounds)
        P.require(original_result["status"] == "eligible"
                  and original_result["metrics"] == selected["result"]["metrics"],
                  "specialized witness differs from original program evaluation")
    complete = table["complete"] and unknown == 0
    return {"selected": selected, "frontier": frontier, "complete": complete,
            "status": ("exact" if complete else "partial") if selected else ("infeasible" if complete else "unknown"),
            "internal_frontier_rows": len(table["rows"]), "unknown_root_rows": unknown,
            "total_candidates": math.prod(len(options) for options in problem["factors"].values()),
            "claim": {"selected_value_exact": complete and selected is not None,
                      "canonical_selection_exact": complete and selected is not None,
                      "frontier_values_complete": complete,
                      "finite_domain_infeasible_established": complete and selected is None,
                      "all_candidate_ids_enumerated": False,
                      "external_model_truth": False, "unbounded_optimality": False}}


def register(registry):
    C.register(registry)
    F.install(registry)
    registry.register(SELECT_OP, VERSION, _selection)
    return registry


def _changes(before, after):
    facts = {k: v for k, v in after["facts"].items() if k not in before["facts"] or before["facts"][k] != v}
    definitions = {k: R.Definition.from_record(v) for k, v in after["definitions"].items()
                   if k not in before["definitions"] or before["definitions"][k] != v}
    return facts, definitions, sorted(before["facts"].keys() - after["facts"].keys()), sorted(
        before["definitions"].keys() - after["definitions"].keys())


class SpecializedSearch:
    """A compiled view of an existing search, sharing its commits and facts."""
    def __init__(self, search):
        P.require(type(search) is S.ResidualSearch, "existing residual search required")
        self.search = search
        self.namespace = search.namespace + "::compiled"

    @property
    def runtime(self): return self.search.runtime
    @property
    def plan_key(self): return _key(self.namespace, "plan")
    @property
    def root_key(self): return _key(self.namespace, "selection")
    @property
    def settings_key(self): return _key(self.namespace, "settings")
    @property
    def source_guard_key(self): return _key(self.namespace, "source-guard")
    @property
    def factor_policy(self): return F.FactorPolicy(self.runtime, self.namespace)

    def _commit(self, before, staged):
        facts, definitions, remove, remove_definitions = _changes(before, staged.export())
        if facts or definitions or remove or remove_definitions:
            return self.search._apply(facts, definitions=definitions, remove=remove,
                remove_definitions=remove_definitions, expected_revision=before["revision"])
        return None

    def configure(self, *, max_factor_rows=4096, max_total_rows=65536, initial_pair_budget=None):
        self.search._check_head()
        before = self.runtime.export()
        problem = S.Problem.from_record(self.runtime.demand(S._key(self.search.namespace, "problem")).value)
        bounds = P.bounds_record(self.runtime.demand(S._key(self.search.namespace, "bounds")).value, problem.metrics)
        options = {"max_factor_rows": max_factor_rows, "max_total_rows": max_total_rows,
                   "initial_pair_budget": initial_pair_budget}
        for limit in (max_factor_rows, max_total_rows):
            P.require(limit is None or type(limit) is int and limit >= 0, "nonnegative structural row limit or null required")
        P.require(initial_pair_budget is None or type(initial_pair_budget) is int and initial_pair_budget >= 0,
                  "nonnegative pair budget or null required")
        settings = {"problem_sha256": P.digest(problem.to_record()), "bounds": bounds, "options": options,
                    "source_sha256": SOURCE_SHA256, "compiler_pin": C._pin()}
        staged = self.runtime.fork()
        old = before["facts"].get(self.settings_key)
        owned = {k for k in before["facts"] | before["definitions"] if k.startswith(self.namespace + "/")}
        P.require(not owned or type(old) is dict and "source_sha256" in old,
                  "compiled namespace has another owner")
        if problem.program is None:
            fallback = "opaque evaluator has no admitted expression decomposition"
            staged.update({self.settings_key: dict(settings, fallback_reason=fallback)},
                remove=sorted(owned & before["facts"].keys() - {self.settings_key}),
                remove_definitions=sorted(owned & before["definitions"].keys()))
            self._commit(before, staged)
            return {"specialized": False, "fallback_reason": fallback}
        plan = C.compile_program(problem.program, problem.factors, problem.metrics, bounds=bounds,
            max_factor_rows=max_factor_rows, max_total_rows=max_total_rows)
        record = plan.to_record()
        if not plan.specialized:
            staged.update({self.settings_key: dict(settings, fallback_reason=plan.fallback_reason), self.plan_key: record},
                remove=sorted((owned & before["facts"].keys()) - {self.settings_key, self.plan_key}),
                remove_definitions=sorted(owned & before["definitions"].keys()))
            self._commit(before, staged)
            return {"specialized": False, "fallback_reason": plan.fallback_reason}
        factors = {name: F.table(item["scope"], [], default="unknown") for name, item in record["factors"].items()}
        domain = F.domain(record["variables"], record["metrics"], factors,
            order=plan.factor_order, observer=plan.observer,
            context={"compiler_plan_sha256": P.digest(record), "search_namespace": self.search.namespace})
        policy = F.FactorPolicy(staged, self.namespace)
        policy.configure(domain, initial_pair_budget=initial_pair_budget)
        definitions = {policy.factor_key(name): C.table_definition(self.plan_key, name) for name in factors}
        definitions[self.source_guard_key] = C.source_guard_definition(self.plan_key)
        definitions[self.root_key] = _selection_definition(self.namespace, self.search.namespace)
        staged.update({self.plan_key: record, self.settings_key: dict(settings, fallback_reason=None)},
                      remove=sorted(policy.factor_key(name) for name in factors), definitions=definitions)
        self._commit(before, staged)
        return {"specialized": True, "fallback_reason": None, "estimated_rows": record["estimated_rows"]}

    def _ensure(self):
        self.search._check_head()
        exported = self.runtime.export()
        settings = exported["facts"].get(self.settings_key)
        problem = self.runtime.demand(S._key(self.search.namespace, "problem")).value
        bounds = self.runtime.demand(S._key(self.search.namespace, "bounds")).value
        if (settings is None or settings.get("source_sha256") != SOURCE_SHA256
                or settings.get("compiler_pin") != C._pin()
                or settings.get("problem_sha256") != P.digest(problem) or settings.get("bounds") != bounds):
            self.configure(**({} if settings is None else settings["options"]))
            settings = self.runtime.demand(self.settings_key).value
        return settings

    def _strategy(self, settings):
        """Check the source guard before any eagerly materialized factor.

        Failure declines this optimization; the original expression evaluator
        retains ordered reads, uncertainty, and errors from required sources.
        """
        if settings["fallback_reason"] is not None:
            return settings["fallback_reason"], None
        guard = self.runtime.demand(self.source_guard_key)
        P.require(guard.definition == C.source_guard_definition(self.plan_key).identity,
                  "source qualification replaced by another definition or fact")
        return (None if guard.value["qualified"] else guard.value["reason"]), guard

    def solve(self):
        settings = self._ensure()
        snapshot = self.runtime.export()
        identity = P.digest(snapshot)
        fallback, guard = self._strategy(settings)
        if fallback is not None:
            result = {"schema": SCHEMA, "mode": "residual", "fallback_reason": fallback,
                      "residual": self.search.select()}
            P.require(identity == self.runtime.snapshot_sha256, "compiled synthesis crossed runtime revisions")
            self.search._check_head()
            return result
        plan_receipt = self.runtime.demand(self.plan_key)
        plan = C.Plan.from_record(plan_receipt.value)
        factor = self.factor_policy.solve()
        root = self.runtime.demand(self.root_key)
        P.require(root.definition == _selection_definition(self.namespace, self.search.namespace).identity,
                  "compiled selection replaced by another definition or fact")
        inputs = {}
        for name in plan.to_record()["factors"]:
            receipt = self.runtime.demand(self.factor_policy.factor_key(name))
            P.require(receipt.definition == C.table_definition(self.plan_key, name).identity,
                      "compiled factor replaced by supplied table or another interpreter")
            inputs[name] = receipt.to_record()
        configuration = {kind: self.runtime.demand(S._key(self.search.namespace, kind)).to_record()
                         for kind in ("problem", "preference", "bounds")}
        P.require(identity == self.runtime.snapshot_sha256, "compiled synthesis crossed runtime revisions")
        self.search._check_head()
        result = {"schema": SCHEMA, "mode": "specialized", "namespace": self.namespace,
                  "search_namespace": self.search.namespace, "scope": self.runtime.scope,
                  "snapshot_sha256": identity, "revision": snapshot["revision"],
                  "plan": plan.to_record(), "plan_receipt": plan_receipt.to_record(),
                  "source_guard": guard.to_record(),
                  "configuration_receipts": configuration, "factor": factor,
                  "factor_inputs": inputs, "root": root.to_record(), **root.value,
                  "claim_scope": "finite original expression program; complete public metric frontier with one canonical assignment per vector"}
        result["certificate_sha256"] = P.digest(result)
        return result

    def advance(self, additional_pairs):
        P.require(type(additional_pairs) is int and additional_pairs >= 0, "nonnegative additional pair work required")
        settings = self._ensure()
        fallback, _ = self._strategy(settings)
        if fallback is not None:
            self.search.advance(additional_pairs)
            return self.solve()
        if additional_pairs:
            policy = self.factor_policy
            current = policy.solve()
            ready = [path for path, item in policy.topology().items()
                     if item["kind"] == "join" and not current["nodes"][path]["value"]["complete"]
                     and not current["nodes"][path]["value"]["waiting_for"]]
            if not current["claim"]["complete"] and ready:
                before = self.runtime.export()
                staged = self.runtime.fork()
                # Commit only the budget delta. Evaluating inside this staged
                # fork would repeat the same new pairs after the real commit.
                F.FactorPolicy(staged, self.namespace).set_budget(ready[0],
                    current["nodes"][ready[0]]["value"]["processed_pairs"] + additional_pairs)
                self._commit(before, staged)
        return self.solve()

    def nominate(self):
        certificate = self.solve()
        if certificate["mode"] == "residual":
            return certificate["residual"]
        if certificate["selected"] is not None:
            return self.search.admit(certificate["selected"]["assignment"])
        return self.search.select()

    def validate_current(self, certificate):
        P.require(R.canonical(certificate) == R.canonical(self.solve()), "stale or altered specialization certificate")
        return {"current": True, "snapshot_sha256": self.runtime.snapshot_sha256}

    def audit_cold(self, certificate):
        self.search._check_head()
        P.require(certificate.get("snapshot_sha256") == self.runtime.snapshot_sha256,
                  "cold specialization audit requires current certificate")
        cold = SpecializedSearch(S.ResidualSearch(self.runtime.cold_runtime(), self.search.namespace)).solve()
        P.require(R.canonical(certificate) == R.canonical(cold), "compiled maintenance differs from cold evaluation")
        self.search._check_head()
        return {"verified": True, "complete": cold["complete"], "nodes": len(cold["factor"]["nodes"])}


class _ReplayReader:
    """Replay exact recorded observations without claiming external authenticity."""
    def __init__(self, receipt, evidence_receipts=None):
        self.observations = {(d.kind, d.key, d.observe): d for d in receipt.dependencies}
        self.evidence_receipts = {} if evidence_receipts is None else evidence_receipts
        self.used = set()

    def _observe(self, kind, key):
        identity = (kind, key, "value")
        P.require(identity in self.observations, "certificate omits a required observation")
        self.used.add(identity)
        return json.loads(self.observations[identity].observed_identity)

    def get(self, key, default=None):
        item = self._observe("read", key)
        return item["value"] if item["present"] else default

    def exists(self, key): return self._observe("exists", key)
    def keys(self, prefix=""): return self._observe("keys", prefix)
    def evidence(self, key):
        identity = ("read", key, "evidence")
        P.require(identity in self.observations and key in self.evidence_receipts,
                  "certificate omits required source evidence")
        dependency, receipt = self.observations[identity], self.evidence_receipts[key]
        P.require(dependency.observed_identity == dependency.support_identity == receipt.evidence_identity,
                  "source evidence differs from its recorded dependency")
        self.used.add(identity)
        record = receipt.to_record()
        return {name: record[name] for name in
                ("node_id", "value", "definition", "definition_stamp", "dependencies", "evidence_identity")}
    def record_work(self, *_): pass
    def finish(self):
        P.require(self.used == set(self.observations), "certificate contains unexplained observations")


def verify_certificate(certificate):
    """Check AST derivation, local cover, live-observation coherence and choice.

    The factor checker reconstructs visited joins and checks covers without
    calling the factor optimizer or its pruner. Compilation and expression
    interpretation remain versioned Python implementations, not a Lean
    refinement claim. Recorded external observations are explicit premises.
    """
    from factor_certificate import verify_factor_certificate
    c = R.clone(certificate)
    P.require(c.get("schema") == SCHEMA and c.get("mode") == "specialized", "specialized certificate required")
    supplied = c.pop("certificate_sha256", None)
    P.require(supplied == P.digest(c), "specialization certificate digest differs")
    plan = C.Plan.from_record(c["plan"])
    namespace, search_namespace = c["namespace"], c["search_namespace"]
    P.require(namespace == search_namespace + "::compiled", "unbound compiled namespace")
    checked = []

    def receipt(record, key, definition=None):
        value = R.Receipt.from_record(record)
        P.require(value.node_id == key and value.scope == c["scope"] and value.revision == c["revision"]
                  and value.snapshot_sha256 == c["snapshot_sha256"]
                  and value.definition == (None if definition is None else definition.identity),
                  "specialization receipt does not bind its declared node and cut")
        checked.append(value)
        return value

    plan_receipt = receipt(c["plan_receipt"], _key(namespace, "plan"))
    P.require(plan_receipt.value == c["plan"], "compiler plan receipt differs")
    guard = receipt(c["source_guard"], _key(namespace, "source-guard"),
                    C.source_guard_definition(_key(namespace, "plan")))
    replay = _ReplayReader(guard)
    qualified = C.evaluate_source_guard(replay, {"plan_key": _key(namespace, "plan")})
    replay.finish()
    P.require(qualified == guard.value == {"qualified": True, "reason": None},
              "specialization lacks total-source qualification")
    P.require(set(c["configuration_receipts"]) == {"problem", "bounds", "preference"}, "missing search configuration")
    for kind, record in c["configuration_receipts"].items():
        receipt(record, S._key(search_namespace, kind))
    expected = plan.to_record()["factors"]
    P.require(set(c["factor_inputs"]) == set(expected), "compiled factor inventory differs")
    for name, record in c["factor_inputs"].items():
        value = receipt(record, F._key(namespace, "input", name), C.table_definition(_key(namespace, "plan"), name))
        replay = _ReplayReader(value)
        replay_plan = C.Plan.from_record(replay.get(_key(namespace, "plan")))
        P.require(replay_plan.to_record() == c["plan"], "factor observation binds another compiler plan")
        table = C.materialize_table(replay_plan, name, _read(replay))
        replay.finish()
        P.require(value.value == table, "compiled factor differs from local expression evaluation")
    factor_check = verify_factor_certificate(c["factor"], expected_inputs={name: r["value"] for name, r in c["factor_inputs"].items()})
    for record in [c["factor"]["root"], *c["factor"]["nodes"].values(), *c["factor"]["sources"].values()]:
        value = R.Receipt.from_record(record)
        P.require(value.scope == c["scope"] and value.revision == c["revision"] and value.snapshot_sha256 == c["snapshot_sha256"],
                  "factor receipts cross the declared evidence cut")
        checked.append(value)
    spec = c["factor"]["sources"]["spec"]["value"]
    p = plan.to_record()
    P.require(spec["variables"] == p["variables"] and spec["metrics"] == p["metrics"]
              and spec["observer"] == plan.observer and spec["factor_scopes"] == {k: v["scope"] for k, v in p["factors"].items()}
              and spec["order"] == plan.factor_order
              and spec["context"] == {"compiler_plan_sha256": P.digest(p), "search_namespace": search_namespace},
              "factor decomposition differs from checked program compilation")
    root = receipt(c["root"], _key(namespace, "selection"), _selection_definition(namespace, search_namespace))
    replay = _ReplayReader(root, {guard.node_id: guard})
    result = _selection(replay, {"namespace": namespace, "search_namespace": search_namespace})
    replay.finish()
    P.require(root.value == result and all(c.get(k) == v for k, v in result.items()), "incorrect public selection or closure claim")
    expected_fields = {"schema", "mode", "namespace", "search_namespace", "scope", "snapshot_sha256", "revision",
                       "plan", "plan_receipt", "source_guard", "configuration_receipts", "factor", "factor_inputs", "root", "claim_scope"} | set(result)
    P.require(set(c) == expected_fields and c["claim_scope"] == "finite original expression program; complete public metric frontier with one canonical assignment per vector",
              "unsupported specialization claim field")
    S._check_receipt_cut(checked)
    return {"verified": True, "complete": c["complete"], "compiled_factors": len(expected),
            "factor_check": factor_check, "external_observations_authenticated": False}
