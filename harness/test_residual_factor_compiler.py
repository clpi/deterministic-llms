"""Contract and negative controls for automatic expression specialization.

The cross-domain Cartesian oracle lives in the independent structural-search
tests.  These checks target schema trust, absent evidence, exact option identity,
nonmonotone constraints and structural fallback rather than duplicating joins.
"""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import incremental_policy as P
import incremental_runtime as R
import residual_factor_compiler as C


def make_plan():
    return C.compile_program(
        {"metrics": {"cost": ["add", ["var", "x"], ["mul", ["var", "x"], ["var", "y"]]]},
         "constraints": [["le", ["add", ["var", "x"], ["var", "y"]], ["lit", 2]]]},
        {"x": [0, 1], "y": [-1, 2]}, {"cost": "min"})


def missing(key):
    raise KeyError(key)


class CompilerContractTests(unittest.TestCase):
    def test_plan_round_trip_and_rehashed_derivation_tampering(self):
        plan = make_plan()
        self.assertEqual(C.Plan.from_record(plan.to_record()).to_record(), plan.to_record())
        for mutation in ("scope", "expression", "label", "predicate", "protected", "metric", "estimate", "extra"):
            with self.subTest(mutation=mutation):
                record = plan.to_record()
                name = next(name for name, spec in record["factors"].items() if spec["scope"])
                if mutation == "scope": record["factors"][name]["scope"] = []
                elif mutation == "expression": record["factors"][name]["expressions"]["cost"] = ["lit", -999]
                elif mutation == "label": record["variables"]["x"].reverse()
                elif mutation == "predicate": record["predicate"] = ["bool", True]
                elif mutation == "protected": record["protected_channels"] = ["cost"]
                elif mutation == "metric": record["metrics"]["cost"] = "max"
                elif mutation == "estimate": record["estimated_rows"]["domain_assignments"] = 1
                else: record["invented_guarantee"] = True
                record["plan_sha256"] = P.digest({k: v for k, v in record.items() if k != "plan_sha256"})
                with self.assertRaises(ValueError): C.Plan.from_record(record)

    def test_interpreter_pins_and_limits_are_verified(self):
        for mutation in ("pin", "limit", "original"):
            record = make_plan().to_record()
            if mutation == "pin": record["interpreter"]["compiler_sha256"] = "0" * 64
            elif mutation == "limit": record["limits"]["max_factor_rows"] = 0
            else: record["original"]["program"]["metrics"]["cost"] = ["lit", 0]
            record["plan_sha256"] = P.digest({k: v for k, v in record.items() if k != "plan_sha256"})
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): C.verify_plan(record)

    def test_global_constraint_is_lifted_without_cartesian_enumeration(self):
        factors = {"x%02d" % i: [0, 1] for i in range(40)}
        sum_bits = ["add", *(["var", name] for name in factors)]
        with patch.object(C.itertools, "product", side_effect=AssertionError("compile enumerated")):
            plan = C.compile_program({"metrics": {"cost": sum_bits},
                                      "constraints": [["le", sum_bits, ["lit", 5]]]},
                                     factors, {"cost": "min"})
        self.assertTrue(plan.specialized)
        self.assertEqual(plan.estimated_rows["domain_assignments"], 2 ** 40)
        self.assertEqual(plan.estimated_rows["total_rows"], 80)
        self.assertEqual(plan.estimated_rows["largest_factor_rows"], 2)
        self.assertEqual(plan.metrics, {"cost": "min"})
        self.assertEqual(plan.predicate, ["le", ["read", "cost"], ["lit", 5]])

    def test_dense_and_total_caps_request_fallback_without_truncation(self):
        factors = {"x%02d" % i: [0, 1] for i in range(20)}
        product = ["mul", *(["var", name] for name in factors)]
        with patch.object(C.itertools, "product", side_effect=AssertionError("compile enumerated")):
            dense = C.compile_program({"metrics": {"cost": product}, "constraints": []}, factors, {"cost": "min"})
            total = C.compile_program({"metrics": {"cost": ["add", *(["var", n] for n in factors)]},
                                       "constraints": []}, factors, {"cost": "min"}, max_total_rows=39)
        self.assertFalse(dense.specialized)
        self.assertIn("max_factor_rows", dense.fallback_reason)
        self.assertEqual(dense.estimated_rows["largest_factor_rows"], 2 ** 20)
        self.assertFalse(total.specialized)
        self.assertEqual(total.estimated_rows["total_rows"], 40)
        self.assertIn("max_total_rows", total.fallback_reason)
        with self.assertRaisesRegex(ValueError, "requires specialization"):
            C.materialize_table(dense, next(iter(dense.factors)), missing)

    def test_arbitrary_json_options_keep_original_padded_index_order(self):
        values = [{"option": i} if i % 2 else [i, i + 1] for i in range(12)]
        plan = C.compile_program({"metrics": {"cost": ["at", "z", [["lit", i] for i in range(12)]]},
                                  "constraints": []}, {"z": values, "a": [True, 1]}, {"cost": "min"})
        self.assertEqual(plan.variables["z"], ["i%02d" % i for i in range(12)])
        self.assertEqual(plan.variables["z"], sorted(plan.variables["z"]))
        assignment = {"a": "i1", "z": "i10"}
        self.assertEqual(plan.decode_assignment(assignment), {"a": 1, "z": [10, 11]})
        self.assertEqual(plan.candidate_id(assignment), "c22")
        self.assertEqual(C.candidate_id(plan.to_record(), assignment), "c22")
        with self.assertRaises(ValueError): plan.decode_assignment({"a": "i1", "z": "i99"})
        with self.assertRaises(ValueError): plan.candidate_id({"z": "i10"})

    def test_signed_coupling_stays_local_and_is_not_split_independently(self):
        plan = make_plan()
        coupled = next(name for name, item in plan.factors.items() if item["scope"] == ["x", "y"])
        table = C.materialize_table(plan, coupled, missing)
        self.assertEqual(len(table["rows"]), 4)
        costs = {tuple(row["assignment"][v] for v in ("x", "y")): row["metrics"]["cost"]
                 for row in table["rows"]}
        self.assertEqual(costs, {("i0", "i0"): 0, ("i0", "i1"): 0, ("i1", "i0"): -1, ("i1", "i1"): 2})
        self.assertEqual([plan.factors[name]["scope"] for name in plan.factor_order],
                         sorted(item["scope"] for item in plan.factors.values()))

    def test_public_alias_keeps_constant_offset_and_lower_bound_channel(self):
        program = {"metrics": {"cost": ["add", ["var", "x"], ["lit", 5]]}, "constraints": []}
        upper = C.compile_program(program, {"x": [0, 1, 2]}, {"cost": "min"}, bounds={"cost": {"upper": 6}})
        self.assertEqual(upper.metrics, {"cost": "min"})
        self.assertEqual(upper.predicate, ["le", ["read", "cost"], ["lit", 6]])
        lower = C.compile_program(program, {"x": [0, 1, 2]}, {"cost": "min"}, bounds={"cost": {"lower": 6}})
        self.assertEqual(len(lower.metrics), 2)
        channel = next(m for m in lower.metrics if m != "cost")
        self.assertFalse(C.predicate_truth(lower, {"cost": 5, channel: 0}))
        self.assertTrue(C.predicate_truth(lower, {"cost": 6, channel: -1}))

    def test_equality_protected_and_negation_has_exact_boolean_meaning(self):
        eq = C.compile_program({"metrics": {"cost": ["var", "x"]},
                                "constraints": [["eq", ["var", "x"], ["lit", 1]]]},
                               {"x": [0, 1, 2]}, {"cost": "min"})
        self.assertEqual(len(eq.protected_channels), 1)
        self.assertEqual(eq.observer, {"public": ["cost"], "protected": eq.protected_channels})
        channel = eq.protected_channels[0]
        for value in range(3): self.assertEqual(C.predicate_truth(eq, {"cost": value, channel: value}), value == 1)
        ne = C.compile_program({"metrics": {"cost": ["var", "x"]},
                                "constraints": [["not", ["eq", ["var", "x"], ["lit", 1]]]]},
                               {"x": [0, 1, 2]}, {"cost": "min"})
        self.assertEqual(ne.protected_channels, [])
        table = C.materialize_table(ne, ne.factor_order[0], missing)
        for index, row in enumerate(table["rows"]):
            self.assertEqual(C.predicate_truth(ne, row["metrics"]), index != 1)

    def test_missing_null_and_uncertain_values_are_not_eligible_zero(self):
        plan = C.compile_program({"metrics": {"cost": ["read", "source"]}, "constraints": []},
                                 {"unused": [0]}, {"cost": "min"})
        name = plan.factor_order[0]
        for source in ({}, {"source": None}, {"source": {"range": [2, 3]}}):
            with self.subTest(source=source):
                row = C.materialize_table(plan, name, source.__getitem__)["rows"][0]
                self.assertEqual(row["status"], "unknown")
                self.assertNotIn("cost", row["metrics"])
        row = C.materialize_table(plan, name, {"source": {"range": [[3, 2], [3, 2]]}}.__getitem__)["rows"][0]
        self.assertEqual(row["status"], "eligible")
        self.assertEqual(row["metrics"], {"cost": [3, 2]})
        for invalid in (True, 1.5, {"range": [3, 2]}, {"value": 2}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                C.materialize_table(plan, name, {"source": invalid}.__getitem__)

    def test_dynamic_branches_read_only_needed_sources(self):
        plan = C.compile_program({"metrics": {"cost": ["if", ["le", ["read", "gate"], ["lit", 0]],
                                                          ["read", "low"], ["read", "high"]]}, "constraints": []},
                                 {"unused": [0, 1]}, {"cost": "min"})
        visited, data = [], {"gate": 0, "low": 4, "high": {"malformed": "unreached"}}
        def read(key):
            visited.append(key)
            return data[key]
        row = C.materialize_table(plan, plan.factor_order[0], read)["rows"][0]
        self.assertEqual(row["metrics"]["cost"], 4)
        self.assertEqual(visited, ["gate", "low"])

    def test_runtime_absence_is_tracked_and_inactive_changes_reuse(self):
        program = {"metrics": {"cost": ["if", ["le", ["read", "gate"], ["lit", 0]],
                                               ["read", "low"], ["read", "high"]]}, "constraints": []}
        plan = C.compile_program(program, {"unused": [0]}, {"cost": "min"})
        runtime = R.Runtime({"plan": plan.to_record(), "gate": 0, "low": 4},
                            {"table": C.table_definition("plan", plan.factor_order[0])}, C.register(R.Registry()))
        first = runtime.demand("table")
        self.assertEqual(first.value["rows"][0]["metrics"]["cost"], 4)
        runtime.reset_stats()
        runtime.update({"high": 99})
        self.assertEqual(runtime.demand("table").value, first.value)
        self.assertEqual(runtime.stats["evaluator_calls"], 0)
        runtime.update({"gate": 1}, remove=["high"])
        absent = runtime.demand("table")
        self.assertEqual(absent.value["rows"][0]["status"], "unknown")
        self.assertTrue(any(dep.kind == "exists" and dep.key == "high" for dep in absent.dependencies))
        runtime.update({"high": 7})
        self.assertEqual(runtime.demand("table").value["rows"][0]["metrics"], {"cost": 7})

    def test_root_unknown_and_kleene_short_circuit(self):
        for predicate, expected in ((["bool", None], None),
                                    (["or", ["bool", None], ["bool", True]], True),
                                    (["and", ["bool", None], ["bool", False]], False)):
            plan = C.compile_program({"metrics": {"cost": ["lit", 1]}, "constraints": [predicate]},
                                     {"unused": [0]}, {"cost": "min"})
            self.assertIs(C.predicate_truth(plan, {"cost": 1}), expected)

    def test_separately_replayable_factors_cannot_claim_contradictory_source_values(self):
        import residual_search as S
        import residual_specialization as V

        # With independent tA=1,tB=-1 this is x+y, whose optimum is zero.
        # Rewrite both reads to tA: x-y has optimum -1, but the forged local
        # tables retain the two incompatible tA observations and claim zero.
        program = {"metrics": {"cost": ["add", ["mul", ["var", "x"], ["read", "tA"]],
                                         ["neg", ["mul", ["var", "y"], ["read", "tB"]]]]},
                   "constraints": []}
        search = S.ResidualSearch(R.Runtime({"tA": 1, "tB": -1}, {}, S.register(R.Registry())))
        search.configure(S.Problem("contradictory-factor-sources", {"x": [0, 1], "y": [0, 1]},
                                   {"cost": "min"}, program))
        view = V.SpecializedSearch(search)
        view.configure()
        original = view.solve()
        self.assertTrue(V.verify_certificate(original)["verified"])
        bad = deepcopy(original)

        def rename(value):
            if isinstance(value, list): return [rename(v) for v in value]
            if isinstance(value, dict): return {k: rename(v) for k, v in value.items()}
            return "tA" if value == "tB" else value

        new_program = rename(program)
        new_plan = C.compile_program(new_program, {"x": [0, 1], "y": [0, 1]}, {"cost": "min"}).to_record()
        bad["plan"] = new_plan
        bad["plan_receipt"]["value"] = new_plan
        bad["configuration_receipts"]["problem"]["value"]["program"] = new_program
        bad["factor"]["sources"]["spec"]["value"]["context"]["compiler_plan_sha256"] = P.digest(new_plan)
        records = [bad["plan_receipt"], bad["source_guard"], *bad["configuration_receipts"].values(), *bad["factor_inputs"].values(),
                   *bad["factor"]["sources"].values(), *bad["factor"]["nodes"].values(),
                   bad["factor"]["root"], bad["root"]]
        nodes = {record["node_id"]: record for record in records}
        for record in records:
            seen, dependencies = set(), []
            for dependency in record["dependencies"]:
                if dependency["key"] in ("tA", "tB"):
                    dependency["key"] = "tA"
                    dependency["support_identity"] = "e" * 64
                identity = (dependency["kind"], dependency["key"], dependency["observe"])
                if identity not in seen:
                    dependencies.append(dependency)
                    seen.add(identity)
            record["dependencies"] = dependencies

        rebuilt = set()

        def rebind(key):
            if key in rebuilt: return
            record = nodes[key]
            for dependency in record["dependencies"]:
                if dependency["key"] not in nodes: continue
                rebind(dependency["key"])
                child = nodes[dependency["key"]]
                if child["definition"] is None:
                    support = P.digest({"kind": "input", "id": child["node_id"], "value": child["value"],
                                        "stamp": child["definition_stamp"]})
                elif dependency["kind"] == "exists":
                    support = P.digest({"kind": "definition", "id": child["node_id"],
                                        "definition": json.loads(child["definition"]), "stamp": child["definition_stamp"]})
                else:
                    support = child["evidence_identity"]
                dependency["support_identity"] = support
                observed = True if dependency["kind"] == "exists" else {"present": True, "value": child["value"]}
                dependency["observed_identity"] = support if dependency["observe"] == "evidence" else R.canonical(observed)
            record["evidence_identity"] = P.digest({k: record[k] for k in
                ("node_id", "value", "definition", "definition_stamp", "dependencies")})
            rebuilt.add(key)

        for key in nodes: rebind(key)

        def substitute(value):
            if isinstance(value, dict):
                if value.get("schema") == R.RECEIPT_SCHEMA: return deepcopy(nodes[value["node_id"]])
                return {k: substitute(v) for k, v in value.items()}
            if isinstance(value, list): return [substitute(v) for v in value]
            return value

        bad = substitute(bad)
        bad["certificate_sha256"] = P.digest({k: v for k, v in bad.items() if k != "certificate_sha256"})
        self.assertEqual(bad["selected"]["result"]["metrics"]["cost"], 0)
        with self.assertRaisesRegex(ValueError, "contradictory observations in the claimed cut"):
            V.verify_certificate(bad)

    def test_invalid_inputs_fail_before_constructing_a_plan(self):
        good = {"metrics": {"cost": ["var", "x"]}, "constraints": []}
        cases = [({"metrics": {"cost": ["callback", "x"]}, "constraints": []}, {"x": [0, 1]}, {"cost": "min"}, {}),
                 (good, {"x": [0, 0]}, {"cost": "min"}, {}),
                 (good, {"x": [0, 1]}, {"cost": "sideways"}, {}),
                 (good, {"x": [0, 1]}, {"cost": "min"}, {"max_factor_rows": True}),
                 (good, {"x": [0, 1]}, {"cost": "min"}, {"bounds": {"cost": {"lower": 2, "upper": 1}}})]
        for program, factors, metrics, options in cases:
            with self.subTest(options=options, program=program), self.assertRaises(ValueError):
                C.compile_program(program, factors, metrics, **options)


if __name__ == "__main__":
    unittest.main()
