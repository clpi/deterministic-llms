"""Admit an audited retained cascade table into the shared factor Runtime.

The full original artifact auditor owns empirical provenance. This bridge only
lowers its explicit independent-sum DEV domain into scoped factors and binds the
current factors to that admitted import. Edited factors remain usable for
counterfactual optimization, but lose the recorded-table qualification. Neither
a new objective nor a new optimizer creates new model-performance evidence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import frozen_cascade as F
import incremental_factor_policy as K
import incremental_policy as P
import incremental_runtime as R
import pareto_policy as A


SCHEMA = "prlm.audited-factor-cascade.v1"
BINDING_SCHEMA = "prlm.audited-factor-cascade-binding.v1"
QUALIFY_OP = "prlm.audited-factor-cascade-qualification"
VERSION = "1"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise R.ContractError(message)


def _key(namespace, name):
    return namespace + "/cascade/" + name


def _pin():
    return {"op": QUALIFY_OP, "version": VERSION, "source_sha256": SOURCE_SHA256,
            "factor_source_sha256": K.SOURCE_SHA256}


def _binding(value):
    fields = {"schema", "interpreter", "import", "expected_sources", "queries",
              "metric_order", "group_order"}
    require(type(value) is dict and set(value) == fields and value["schema"] == BINDING_SCHEMA,
            "exact audited factor binding required")
    require(value["interpreter"] == _pin(), "audited bridge interpretation changed; reimport required")
    require(type(value["expected_sources"]) is dict and bool(value["expected_sources"]),
            "complete imported factor source bindings required")
    require(type(value["queries"]) is dict and set(value["queries"]) == set(F.C.QUERY_IDS),
            "all predeclared frozen queries required")
    return value


def _qualify(reader, params):
    require(type(params) is dict and set(params) == {"namespace", "binding_identity"}
            and type(params["binding_identity"]) is str, "exact qualification parameters required")
    namespace = R._label(params["namespace"])
    binding = _binding(reader.get(_key(namespace, "binding")))
    require(R.canonical(binding) == params["binding_identity"],
            "admitted import binding changed; audited reimport required")
    changed = []
    for key, expected in binding["expected_sources"].items():
        evidence = reader.evidence(key)
        if (evidence is None or evidence["definition"] is not None
                or R.canonical(evidence["value"]) != R.canonical(expected)):
            changed.append(key)
    return {"qualified": not changed, "status": "recorded-table" if not changed else "modified-table",
            "changed_sources": sorted(changed), "import": binding["import"],
            "scope": "Exact retained DEV observations under the original audited artifact contract.",
            "future_accuracy_guaranteed": False, "new_empirical_experiment": False,
            "execution_authority_established": False,
            "disk_changes_require_explicit_recheck_or_reimport": True}


def install(registry, *, verify_repairs=True):
    K.install(registry, verify_repairs=verify_repairs)
    registry.register(QUALIFY_OP, VERSION, _qualify)
    return registry


def _query(choice, metrics):
    query = choice["query"]
    preference = {"mode": "lexicographic", "order": query["lexicographic_minimize"]}
    limits = [{"coefficients": dict(zip(metrics, bound["coefficients"])), "maximum": bound["maximum"]}
              for bound in query["upper_bounds"]]
    return preference, limits


def _query_records(choice, metric_order, directions):
    preference, limits = _query(choice, metric_order)
    return P.preference_record(preference, directions), [
        {"coefficients": {m: P.encoded(P.rational(b["coefficients"].get(m, 0))) for m in directions},
         "maximum": P.encoded(P.rational(b["maximum"]))} for b in limits]


def _agrees(value, choice, binding):
    selected, original = value["selected"], choice["selected"]
    if original is None:
        return selected is None and value["status"] == "infeasible"
    return (selected is not None
            and [P.rational(selected["values"][m]) for m in binding["metric_order"]] == original["values"]
            and [selected["assignment"][g] for g in binding["group_order"]] == original["choices"]
            and selected["equivalent_count"] == original["equivalent_count"])


def _adopt(runtime, staged, before):
    """Publish a staged reconfiguration in one Runtime revision."""
    after = staged.export()
    facts = {k: v for k, v in after["facts"].items()
             if k not in before["facts"] or R.canonical(v) != R.canonical(before["facts"][k])}
    definitions = {k: R.Definition.from_record(v) for k, v in after["definitions"].items()
                   if k not in before["definitions"] or v != before["definitions"][k]}
    return runtime.update(facts, definitions=definitions,
                          remove=sorted(set(before["facts"]) - set(after["facts"])),
                          remove_definitions=sorted(set(before["definitions"]) - set(after["definitions"])),
                          expected_revision=before["revision"])


class Cascade:
    """An audited metric-table import and a factor view over the same Runtime.

    This class has no mutable authority outside that Runtime. Reloading source
    files is explicit. Journal users admit the configured Runtime through the
    existing checked Journal commit, exactly as for other interpreters.
    """
    def __init__(self, runtime, namespace):
        require(type(runtime) is R.Runtime, "shared Runtime required")
        self.runtime, self.namespace = runtime, R._label(namespace)
        self.policy = K.FactorPolicy(runtime, namespace)

    @property
    def binding_key(self):
        return _key(self.namespace, "binding")

    @property
    def qualification_key(self):
        return _key(self.namespace, "qualification")

    def configure(self, directory, *, query_id="match-strong-calibration", initial_pair_budget=None):
        require(query_id in F.C.QUERY_IDS, "predeclared cascade query required")
        # FrozenCascade audits the complete receipt/judgment/certificate archive,
        # source inventory and immutable manifests before and after loading.
        frozen = F.FrozenCascade(directory, F.C.QUERY_IDS[0])
        directory = Path(directory)
        original = A.validate_domain(json.loads((directory / "DOMAIN.json").read_bytes()))
        selection = json.loads((directory / "SELECTION.json").read_bytes())
        require(A.digest(original) == frozen.identity["domain_sha256"], "mixed audited domain import")
        frozen.verify_current()
        before = self.runtime.export()
        prefix = self.namespace + "/cascade/"
        owned = {k for k in before["facts"] | before["definitions"] if k.startswith(prefix)}
        require(not owned or (owned == {self.binding_key, self.qualification_key}
                              and self.binding_key in before["facts"]
                              and type(before["facts"][self.binding_key]) is dict
                              and before["facts"][self.binding_key].get("schema") == BINDING_SCHEMA),
                "cascade namespace has another owner")
        staged = self.runtime.fork()
        policy = K.FactorPolicy(staged, self.namespace)
        pref, limits = _query(selection["queries"][query_id]["choice"], original["metrics"])
        policy.configure(K.from_additive(original), preference=pref, limits=limits,
                         initial_pair_budget=initial_pair_budget)
        expected = {policy.spec_key: staged.demand(policy.spec_key).value}
        expected.update({policy.factor_key(name): value for name, value in policy.domain_record()["factors"].items()})
        binding = {"schema": BINDING_SCHEMA, "interpreter": _pin(), "import": frozen.identity,
                   "expected_sources": expected, "queries": selection["queries"],
                   "metric_order": original["metrics"], "group_order": [g["id"] for g in original["groups"]]}
        staged.update({self.binding_key: binding}, definitions={self.qualification_key:
            R.Definition(QUALIFY_OP, VERSION, {"namespace": self.namespace,
                                              "binding_identity": R.canonical(binding)})})
        require(staged.demand(self.qualification_key).value["qualified"], "fresh import did not qualify")
        frozen.verify_current()
        return _adopt(self.runtime, staged, before)

    def select_query(self, query_id):
        binding = _binding(self.runtime.demand(self.binding_key).value)
        require(query_id in binding["queries"], "predeclared cascade query required")
        pref, limits = _query(binding["queries"][query_id]["choice"], binding["metric_order"])
        before, staged = self.runtime.export(), self.runtime.fork()
        policy = K.FactorPolicy(staged, self.namespace)
        policy.reweight(pref)
        policy.set_limits(limits)
        return _adopt(self.runtime, staged, before)

    def recheck_source(self, directory):
        binding = _binding(self.runtime.demand(self.binding_key).value)
        frozen = F.FrozenCascade(directory, F.C.QUERY_IDS[0])
        require(R.canonical(frozen.identity) == R.canonical(binding["import"]),
                "audited source changed; explicitly reimport the new source")
        return {"verified": True, "import": frozen.identity}

    def solve(self):
        cut = self.runtime.snapshot_sha256
        result = self.policy.solve()
        qualification = self.runtime.demand(self.qualification_key)
        binding = _binding(self.runtime.demand(self.binding_key).value)
        require(qualification.definition == R.Definition(QUALIFY_OP, VERSION,
                {"namespace": self.namespace, "binding_identity": R.canonical(binding)}).identity,
                "cascade qualification replaced by a fact or another interpreter")
        value = result["root"]["value"]
        queries = []
        for name, query in binding["queries"].items():
            current_pref, limits = _query_records(query["choice"], binding["metric_order"],
                                                 result["sources"]["spec"]["value"]["metrics"])
            if (R.canonical(value["preference"]) == R.canonical(current_pref)
                    and R.canonical(value["limits"]) == R.canonical(limits)):
                queries.append(name)
        agrees = None
        if qualification.value["qualified"] and value["complete"] and queries:
            agrees = all(_agrees(value, binding["queries"][name]["choice"], binding) for name in queries)
            require(agrees, "factor selection disagrees with independently audited frozen certificate")
        require(cut == self.runtime.snapshot_sha256, "audited factor result crossed revisions")
        return {"schema": SCHEMA, "snapshot_sha256": cut, "optimizer": result,
                "qualification": qualification.to_record(), "matching_frozen_query_parameters": sorted(queries),
                "archived_selection_agrees": agrees,
                "claim": {"recorded_DEV_table": qualification.value["qualified"],
                          "finite_domain_optimum_established": result["claim"]["finite_domain_optimum_established"],
                          "infeasible_established": result["claim"]["infeasible_established"],
                          "future_accuracy_guaranteed": False, "new_empirical_experiment": False}}

    def validate_current(self, certificate):
        require(R.canonical(certificate) == R.canonical(self.solve()), "stale or altered audited factor result")
        return {"current": True, "snapshot_sha256": self.runtime.snapshot_sha256}

    def audit_cold(self, certificate):
        require(certificate["snapshot_sha256"] == self.runtime.snapshot_sha256, "cold audit requires current result")
        cold = type(self)(self.runtime.cold_runtime(), self.namespace).solve()
        require(R.canonical(certificate) == R.canonical(cold), "audited factor maintenance differs from cold evaluation")
        return {"verified": True, "complete": cold["optimizer"]["claim"]["complete"]}
