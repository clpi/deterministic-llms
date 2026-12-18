"""Residual coverage, real reuse, retraction, and independent finite oracles."""
from copy import deepcopy
from fractions import Fraction
import itertools
from pathlib import Path
import random
import tempfile
import unittest

import incremental_policy as P
from incremental_runtime import Definition, Registry, Runtime
from incremental_journal import Journal
import residual_search as S


def fixture(factors=None, program=None, metrics=None, facts=None, preference=None):
    factors = factors or {"x": [0, 1, 2], "y": [0, 1, 2]}
    metrics = metrics or {"cost": "min"}
    program = program or {"metrics": {"cost": ["add", ["var", "x"], ["var", "y"],
                                               ["mul", ["var", "x"], ["var", "y"]]]}, "constraints": []}
    registry = S.register(Registry())
    runtime = Runtime(facts or {}, {}, registry, scope="residual-tests")
    search = S.ResidualSearch(runtime)
    search.configure(S.Problem("test", factors, metrics, program), preference or
                     {"mode": "weighted", "weights": {name: 1 for name in metrics}})
    return search, registry


def semantic(c):
    return {key: c[key] for key in ("geometry", "problem", "preference", "bounds", "regions",
        "total_candidates", "evaluated_candidates", "unresolved_candidates", "frontier", "selected",
        "frontier_complete", "enumeration_exhausted", "selected_value_exact", "canonical_selection_exact",
        "objective_bounds", "covered_candidates", "excluded_candidates", "progress")}


class ResidualSearchTests(unittest.TestCase):
    def test_implicit_coupled_trillion_domain_needs_one_complete_evaluation(self):
        factors = {f"b{i:02}": [0, 1] for i in range(40)}
        variables = [["var", name] for name in factors]
        program = {"metrics": {"cost": ["add", *variables,
            ["mul", ["var", "b00"], ["var", "b39"]]]}, "constraints": []}
        search, _ = fixture(factors, program)
        result = search.advance(50)
        self.assertEqual(result["total_candidates"], 2 ** 40)
        self.assertEqual(result["evaluated_candidates"], 1)
        self.assertEqual(result["progress"], {"splits": 40, "points": 1})
        self.assertEqual(result["covered_candidates"], 2 ** 40 - 1)
        self.assertTrue(result["frontier_complete"])
        self.assertFalse(result["enumeration_exhausted"])
        self.assertTrue(search.audit_cold(result)["verified"])

    def test_resume_three_plus_two_is_five_without_restarting(self):
        program = {"metrics": {"cost": ["lit", 0]}, "constraints": []}
        split, _ = fixture(program=program)
        single, _ = fixture(program=program)
        split.advance(3)
        a, b = split.advance(2), single.advance(5)
        self.assertEqual(a, b)
        steps = sum(a["progress"].values())
        self.assertEqual(steps, 5)
        calls = split.runtime.stats["evaluator_calls"]
        split.advance(0)
        self.assertEqual(split.runtime.stats["evaluator_calls"], calls)

    def test_equal_metric_candidates_remain_until_all_tied_ids_covered(self):
        program = {"metrics": {"cost": ["lit", 0]}, "constraints": []}
        search, _ = fixture({"x": [0, 1]}, program)
        partial = search.advance(2)
        self.assertTrue(partial["selected_value_exact"])
        self.assertFalse(partial["canonical_selection_exact"])
        self.assertFalse(partial["frontier_complete"])
        self.assertEqual(partial["objective_bounds"], {"lower": 0, "upper": 0, "gap": 0})
        full = search.advance(1)
        self.assertEqual(full["frontier"], ["c0", "c1"])
        self.assertTrue(full["canonical_selection_exact"])
        self.assertTrue(full["enumeration_exhausted"])

    def test_value_goal_stops_on_value_certificate_without_claiming_tied_ids(self):
        search, _ = fixture({"x": [0, 1]}, {"metrics": {"cost": ["lit", 0]}, "constraints": []})
        partial = search.advance(50, goal="value")
        self.assertTrue(partial["selected_value_exact"])
        self.assertFalse(partial["frontier_complete"])
        self.assertEqual(partial["evaluated_candidates"], 1)
        self.assertEqual(search.advance(50, goal="value"), partial)
        self.assertTrue(search.advance(50)["frontier_complete"])
        with self.assertRaises(ValueError):
            search.advance(1, goal="world")

    def test_nominated_incumbent_is_evaluated_and_geometry_is_reused(self):
        search, _ = fixture()
        nominated = search.admit({"x": 2, "y": 2})
        self.assertEqual(nominated["objective_bounds"]["upper"], 8)
        self.assertFalse(nominated["selected_value_exact"])
        self.assertEqual(nominated["evaluated_candidates"], 1)
        self.assertEqual(search.admit({"x": 2, "y": 2}), nominated)
        calls = search.runtime.stats["by_node"].get("search/evaluation/c8", 0)
        solved = search.advance(30)
        self.assertEqual(solved["objective_bounds"]["upper"], 0)
        self.assertTrue(solved["frontier_complete"])
        self.assertEqual(search.runtime.stats["by_node"].get("search/evaluation/c8", 0), calls)
        self.assertTrue(search.audit_cold(solved)["verified"])
        before = search.runtime.snapshot_sha256
        for assignment in ({"x": 0}, {"x": 99, "y": 1}, {"x": False, "y": 1}):
            with self.assertRaises(ValueError):
                search.admit(assignment)
            self.assertEqual(search.runtime.snapshot_sha256, before)

    def test_nominated_ineligible_or_unknown_point_never_becomes_an_incumbent(self):
        program = {"metrics": {"cost": ["read", "missing"]},
                   "constraints": [["eq", ["var", "x"], ["lit", 0]]]}
        search, _ = fixture({"x": [0, 1]}, program)
        denied = search.admit({"x": 1})
        self.assertIsNone(denied["selected"])
        unknown = search.admit({"x": 0})
        self.assertIsNone(unknown["selected"])
        self.assertFalse(unknown["frontier_complete"])
        search.update_sources({"missing": -3})
        solved = search.select()
        self.assertEqual(solved["objective_bounds"]["upper"], -3)
        self.assertTrue(solved["frontier_complete"])

    def test_no_componentwise_candidate_or_greedy_context_policy_assumption(self):
        # Short context costs 1 but disables the cheap correct route. Choosing
        # context in isolation gives 101; the coupled solution costs 4.
        program = {"metrics": {"cost": ["add", ["at", "context", [["lit", 1], ["lit", 4]]],
            ["at", "route", [["lit", 0], ["lit", 100]]]]},
            "constraints": [["or", ["eq", ["var", "context"], ["lit", 1]],
                              ["eq", ["var", "route"], ["lit", 1]]]]}
        search, _ = fixture({"context": [0, 1], "route": [0, 1]}, program)
        result = search.advance(100)
        selected = next(row for row in result["rows"] if row["id"] == result["selected"])
        self.assertEqual(selected["candidate"], {"context": 1, "route": 0})
        self.assertEqual(selected["result"]["metrics"]["cost"], 4)
        self.assertTrue(search.audit_cold(result)["verified"])

    def test_revoked_witness_reopens_region_then_resumes_its_geometry(self):
        program = {"metrics": {"cost": ["at", "route", [["read", "cost/a"], ["read", "cost/b"]]]},
            "constraints": [["eq", ["at", "route", [["read", "permit/a"], ["read", "permit/b"]]], ["lit", 1]]]}
        search, _ = fixture({"route": ["a", "b"]}, program,
            facts={"cost/a": 1, "cost/b": 2, "permit/a": 1, "permit/b": 1})
        before = search.advance(10)
        self.assertEqual(before["selected"], "c0")
        self.assertEqual(before["covered_candidates"], 1)
        search.update_sources({"permit/a": 0})
        reopened = search.select()
        self.assertEqual(reopened["geometry"], before["geometry"])
        self.assertIsNone(reopened["selected"])
        self.assertEqual(reopened["unresolved_candidates"], 1)
        self.assertFalse(reopened["finite_domain_infeasible_established"])
        after = search.advance(1)
        self.assertEqual(after["selected"], "c1")
        self.assertTrue(after["frontier_complete"])
        self.assertEqual(after["progress"], {"splits": 1, "points": 2})
        self.assertTrue(search.audit_cold(after)["verified"])

    def test_source_correction_reopens_a_bound_without_reexecuting_unaffected_point(self):
        program = {"metrics": {"cost": ["at", "route", [["read", "cost/a"], ["read", "cost/b"]]]}, "constraints": []}
        search, _ = fixture({"route": ["a", "b"]}, program, facts={"cost/a": 1, "cost/b": 2})
        search.advance(10)
        old_calls = search.runtime.stats["by_node"].get("search/evaluation/c0", 0)
        search.update_sources({"cost/b": -5})
        self.assertFalse(search.select()["frontier_complete"])
        after = search.advance(1)
        self.assertEqual(after["selected"], "c1")
        self.assertEqual(after["objective_bounds"]["upper"], -5)
        self.assertEqual(search.runtime.stats["by_node"].get("search/evaluation/c0", 0), old_calls)

    def test_nonmonotone_query_constraints_reopen_old_dominated_assignments(self):
        search, _ = fixture({"x": [1, 2]}, {"metrics": {"cost": ["var", "x"]}, "constraints": []})
        before = search.advance(10)
        self.assertEqual(before["selected"], "c0")
        search.reweight(bounds={"cost": {"lower": 2}})
        current = search.select()
        self.assertEqual(current["unresolved_candidates"], 1)
        self.assertIsNone(current["selected"])
        self.assertEqual(search.advance(1)["selected"], "c1")
        search.reweight(bounds={})
        self.assertEqual(search.select()["selected"], "c0")

    def test_reweighting_changes_selection_without_point_evaluation(self):
        program = {"metrics": {"cost": ["var", "x"], "quality": ["var", "x"]}, "constraints": []}
        search, _ = fixture({"x": [1, 2, 3]}, program, {"cost": "min", "quality": "max"})
        result = search.advance(20)
        self.assertEqual(result["frontier"], ["c0", "c1", "c2"])
        calls = search.runtime.stats["evaluator_calls"]
        search.reweight({"mode": "weighted", "weights": {"quality": 1}})
        self.assertEqual(search.select()["selected"], "c2")
        self.assertEqual(search.runtime.stats["evaluator_calls"], calls)

    def test_missing_and_interval_sources_stay_unknown_without_busy_retries(self):
        program = {"metrics": {"cost": ["read", "evidence"]}, "constraints": []}
        search, _ = fixture({"x": [0]}, program)
        missing = search.advance(20)
        self.assertTrue(missing["enumeration_exhausted"])
        self.assertFalse(missing["frontier_complete"])
        self.assertIsNone(missing["selected"])
        revision = search.runtime.revision
        calls = search.runtime.stats["evaluator_calls"]
        search.advance(20)
        self.assertEqual(search.runtime.revision, revision)
        self.assertEqual(search.runtime.stats["evaluator_calls"], calls)
        search.update_sources({"evidence": {"range": [-7, -3]}})
        self.assertFalse(search.select()["frontier_complete"])
        search.update_sources({"evidence": -4})
        self.assertEqual(search.select()["objective_bounds"], {"lower": -4, "upper": -4, "gap": 0})

    def test_opaque_coupled_callback_falls_back_to_complete_finite_search(self):
        registry = S.register(Registry())
        table = {(0, 0): 9, (0, 1): -4, (1, 0): 2, (1, 1): 20}
        def arbitrary(reader, params):
            candidate = reader.get(params["candidate_key"])
            reader.record_work("opaque.points")
            return {"status": "eligible", "metrics": {"cost": [table[candidate["a"], candidate["b"]] * 2, 2]}, "reasons": []}
        registry.register("opaque", "1", arbitrary)
        search = S.ResidualSearch(Runtime({}, {}, registry))
        search.configure(S.Problem("opaque", {"a": [0, 1], "b": [0, 1]}, {"cost": "min"},
                                   evaluator_op="opaque", evaluator_version="1"),
                         {"mode": "weighted", "weights": {"cost": 1}})
        partial = search.advance(3)
        self.assertIsNone(partial["objective_bounds"]["lower"])
        self.assertFalse(partial["selected_value_exact"])
        full = search.advance(10)
        self.assertEqual(full["selected"], "c1")
        self.assertEqual(full["evaluated_candidates"], 4)
        self.assertTrue(full["frontier_complete"])
        self.assertTrue(full["enumeration_exhausted"])
        self.assertEqual(search.runtime.stats["operator_work"]["opaque.points"], 4)
        self.assertTrue(search.audit_cold(full)["verified"])

    def test_random_small_coupled_programs_match_independent_exhaustive_arithmetic(self):
        rng = random.Random(523)
        for _ in range(18):
            a, b, c, d = (rng.randint(-5, 5) for _ in range(4))
            expr = ["add", ["mul", ["lit", a], ["var", "x"]],
                ["mul", ["lit", b], ["var", "y"]],
                ["mul", ["lit", c], ["var", "x"], ["var", "y"]], ["lit", d]]
            program = {"metrics": {"cost": expr}, "constraints": [["le", ["add", ["var", "x"], ["var", "y"]], ["lit", 2]]]}
            search, _ = fixture({"x": [-1, 0, 1, 2], "y": [-1, 1, 2]}, program)
            result = search.advance(100)
            values = {(x, y): a*x + b*y + c*x*y + d for x, y in itertools.product([-1, 0, 1, 2], [-1, 1, 2]) if x+y <= 2}
            expected = min(values.values())
            self.assertTrue(result["frontier_complete"])
            self.assertEqual(P.rational(result["objective_bounds"]["upper"]), expected)
            tied = {k for k, value in values.items() if value == expected}
            actual = {(row["candidate"]["x"], row["candidate"]["y"]) for row in result["rows"] if row["id"] in result["frontier"]}
            self.assertEqual(actual, tied)

    def test_all_exclusions_can_prove_infeasibility_without_enumeration(self):
        search, _ = fixture(program={"metrics": {"cost": ["lit", 9]}, "constraints": [["bool", False]]})
        result = search.advance(10)
        self.assertTrue(result["finite_domain_infeasible_established"])
        self.assertFalse(result["selected_value_exact"])
        self.assertEqual(result["evaluated_candidates"], 0)
        self.assertFalse(result["enumeration_exhausted"])

    def test_certificate_rejects_duplicate_children_wrong_gap_and_forged_point(self):
        search, _ = fixture(program={"metrics": {"cost": ["lit", 0]}, "constraints": []})
        result = search.advance(6)
        def reject(mutator):
            bad = deepcopy(result)
            mutator(bad)
            bad["certificate_sha256"] = P.digest({k: v for k, v in bad.items() if k != "certificate_sha256"})
            with self.assertRaises(ValueError):
                S.verify_certificate(bad)
        def duplicate(c):
            item = next(g for g in c["geometry"] if g["state"] == "split")
            item["children"][1] = item["children"][0]
        reject(duplicate)
        reject(lambda c: c["objective_bounds"].update(lower=-5, gap=5))
        reject(lambda c: c["rows"][0]["candidate"].update(x=999))
        reject(lambda c: c.update(frontier_complete=True))
        reject(lambda c: c.update(world_optimality_established=True))
        key = "search/evaluation/" + result["rows"][0]["id"]
        search.runtime.update({key: result["rows"][0]["outcome"]}, remove_definitions=[key])
        with self.assertRaises(ValueError):
            search.select()

    def test_hash_consistent_false_bound_and_unobserved_absence_are_rejected(self):
        search, _ = fixture({"x": [0, 1]}, {"metrics": {"cost": ["var", "x"]}, "constraints": []})
        certificate = search.select()

        def rehash_receipt(record):
            record["evidence_identity"] = P.digest({key: record[key] for key in
                ("node_id", "value", "definition", "definition_stamp", "dependencies")})

        forged = deepcopy(certificate)
        rid = forged["geometry"][0]["id"]
        fake = {"feasible": True, "metrics": {"cost": {"lower": -100, "upper": -100}}}
        forged["region_bounds"][rid] = fake
        forged["bound_receipts"][rid]["value"] = fake
        rehash_receipt(forged["bound_receipts"][rid])
        forged.update(S._summarize(forged["problem"], forged["preference"], forged["bounds"],
                                  forged["geometry"], forged["region_bounds"], forged["rows"]))
        forged["certificate_sha256"] = P.digest({k: v for k, v in forged.items() if k != "certificate_sha256"})
        with self.assertRaisesRegex(ValueError, "expression bound replay differs"):
            S.verify_certificate(forged)

        missing, _ = fixture({"x": [0]}, {"metrics": {"cost": ["read", "absent"]}, "constraints": []})
        forged = missing.select()
        record = next(iter(forged["bound_receipts"].values()))
        record["dependencies"] = [d for d in record["dependencies"] if d["key"] != "absent"]
        rehash_receipt(record)
        forged["certificate_sha256"] = P.digest({k: v for k, v in forged.items() if k != "certificate_sha256"})
        with self.assertRaisesRegex(ValueError, "required source observation"):
            S.verify_certificate(forged)

    def test_stale_receipts_counterfactual_and_domain_change(self):
        search, _ = fixture({"x": [1, 2]}, {"metrics": {"cost": ["var", "x"]}, "constraints": []})
        before = search.advance(10)
        comparison = search.counterfactual(bounds={"cost": {"lower": 2}}, additional_work=1)
        self.assertEqual(comparison["alternative"]["selected"], "c1")
        self.assertTrue(search.validate_current(before)["current"])
        search.update_sources({"unrelated": 1})
        with self.assertRaises(ValueError):
            search.validate_current(before)
        changed = S.Problem("extended", {"x": [1, 2, -1]}, {"cost": "min"},
                            {"metrics": {"cost": ["var", "x"]}, "constraints": []})
        search.configure(changed, {"mode": "weighted", "weights": {"cost": 1}})
        self.assertFalse(search.select()["frontier_complete"])
        self.assertEqual(search.advance(20)["objective_bounds"]["upper"], -1)

    def test_durable_restart_resumes_same_cut_and_journal_replay(self):
        initial, registry = fixture(program={"metrics": {"cost": ["lit", 0]}, "constraints": []})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "journal.sqlite"
            journal = Journal(path, registry, checkpoint_interval=3)
            journal.create("main", "init", initial.runtime)
            search = S.ResidualSearch.durable(journal, "main")
            part = search.advance(3)
            reopened_journal = Journal(path, registry, checkpoint_interval=3)
            resumed = S.ResidualSearch.durable(reopened_journal, "main")
            self.assertEqual(resumed.select(), part)
            after = resumed.advance(2)
            expected = initial.advance(5)
            self.assertEqual(semantic(after), semantic(expected))
            self.assertTrue(resumed.audit_cold(after)["verified"])
            replay = reopened_journal.replay("main")
            self.assertEqual(replay.snapshot_sha256, resumed.runtime.snapshot_sha256)
            stale = search
            with self.assertRaises(ValueError):
                stale.advance(1)

    def test_durable_closed_and_blocked_reads_reject_an_advanced_branch(self):
        for known in (True, False):
            program = {"metrics": {"cost": ["read", "evidence"]}, "constraints": []}
            initial, registry = fixture({"x": [0]}, program, facts={"evidence": 1} if known else {})
            with tempfile.TemporaryDirectory() as directory:
                journal = Journal(Path(directory) / "state.sqlite", registry)
                journal.create("main", "init", initial.runtime)
                stale = S.ResidualSearch.durable(journal, "main")
                old = stale.advance(10)
                current = S.ResidualSearch.durable(journal, "main")
                current.update_sources({"evidence": -8})
                for operation in (stale.select, lambda: stale.advance(0), lambda: stale.advance(10),
                                  lambda: stale.validate_current(old), lambda: stale.audit_cold(old)):
                    with self.assertRaises(ValueError):
                        operation()


if __name__ == "__main__":
    unittest.main()
