"""Coupled policy regressions and independent finite arithmetic checks."""
from copy import deepcopy
from fractions import Fraction
import itertools
import random
import unittest

import incremental_policy as P
from incremental_runtime import Definition, Registry, Runtime


def table_evaluator(reader, params):
    candidate = reader.get(params["candidate_key"])
    return reader.get(candidate["source"])


def outcome(cost, quality, status="eligible"):
    return {"status": status, "metrics": {"cost": cost, "quality": quality}, "reasons": []}


def configured(values=None):
    values = values or {"a": outcome(2, 4), "b": outcome(4, 9), "c": outcome(5, 3)}
    registry = Registry().register("table", "v1", table_evaluator)
    runtime = Runtime({"evidence/" + name: value for name, value in values.items()}, {}, registry, scope="policy-test")
    policy = P.Policy("choose", {name: {"source": "evidence/" + name} for name in values},
                      {"cost": "min", "quality": "max"}, "table", "v1")
    controller = P.Controller(runtime, "planning")
    controller.configure(policy, preference={"mode": "weighted", "weights": {"cost": 1, "quality": 1}})
    return runtime, controller, policy, registry


class CoupledPolicyTests(unittest.TestCase):
    def test_complete_coupled_assignments_defeat_componentwise_greedy_choice(self):
        # Both individually cheap settings look attractive; their interaction is
        # infeasible. The strongest result is a mixed assignment, not all-strong.
        registry = Registry()
        def coupled(reader, params):
            config = reader.get(params["candidate_key"])
            model, checker = config["model"], config["checker"]
            table = {("cheap", "cheap"): outcome(1, 0, "ineligible"),
                     ("cheap", "strong"): outcome(3, 10),
                     ("strong", "cheap"): outcome(4, 7),
                     ("strong", "strong"): outcome(8, 9)}
            return table[model, checker]
        registry.register("coupled", "v1", coupled)
        space = P.cartesian_candidates({"model": ["cheap", "strong"], "checker": ["cheap", "strong"]})
        runtime = Runtime({}, {}, registry)
        controller = P.Controller(runtime)
        controller.configure(P.Policy("coupled", space.candidates, {"cost": "min", "quality": "max"}, "coupled", "v1"))
        result = controller.solve()
        self.assertTrue(result["complete"])
        selected = result["policy"]["candidates"][result["selected"]]
        self.assertEqual(selected, {"model": "cheap", "checker": "strong"})
        self.assertEqual(len(result["rows"]), 4)
        self.assertEqual(len(result["frontier"]), 1)
        self.assertTrue(controller.audit_cold(result)["verified"])

    def test_named_reweighting_reuses_every_candidate_evaluator(self):
        runtime, controller, _, _ = configured()
        before = controller.solve()
        self.assertEqual(before["selected"], "b")
        calls = runtime.stats["evaluator_calls"]
        controller.reweight(preference={"mode": "weighted", "weights": {"cost": 10, "quality": 1}})
        after = controller.solve()
        self.assertEqual(after["selected"], "a")
        self.assertEqual(runtime.stats["evaluator_calls"], calls)
        self.assertTrue(controller.validate_current(after)["current"])
        with self.assertRaises(ValueError):
            controller.validate_current(before)

    def test_sparse_source_edit_reexecutes_only_affected_candidate(self):
        runtime, controller, _, _ = configured()
        controller.solve()
        before = runtime.stats["evaluator_calls"]
        runtime.update({"evidence/c": outcome(1, 20)})
        result = controller.solve()
        self.assertEqual(result["selected"], "c")
        self.assertEqual(runtime.stats["evaluator_calls"] - before, 1)
        self.assertTrue(controller.audit_cold(result)["verified"])

    def test_previously_dominated_candidate_returns_when_dominator_revoked(self):
        runtime, controller, _, _ = configured({"a": outcome(1, 10), "b": outcome(2, 9)})
        before = controller.solve()
        self.assertEqual(before["frontier"], ["a"])
        self.assertEqual(before["domination_witnesses"], {"a": None, "b": "a"})
        runtime.update({"evidence/a": outcome(1, 10, "ineligible")})
        after = controller.solve()
        self.assertEqual(after["frontier"], ["b"])
        self.assertEqual(after["selected"], "b")
        self.assertEqual(len(after["rows"]), 2)

    def test_nonmonotone_metric_bound_filters_before_dominance(self):
        runtime, controller, _, _ = configured({"a": outcome(1, 10), "b": outcome(2, 9)})
        self.assertEqual(controller.solve()["frontier"], ["a"])
        calls = runtime.stats["evaluator_calls"]
        # An upper bound on maximized quality removes the old dominator.
        controller.reweight(bounds={"quality": {"upper": 9}})
        result = controller.solve()
        self.assertEqual(result["frontier"], ["b"])
        self.assertEqual(runtime.stats["evaluator_calls"], calls)
        controller.reweight(bounds={})
        self.assertEqual(controller.solve()["frontier"], ["a"])

    def test_unknown_and_demand_caps_prevent_optimum_and_infeasibility_claims(self):
        runtime, controller, _, _ = configured()
        none = controller.solve(max_candidates=0)
        self.assertFalse(none["complete"])
        self.assertIsNone(none["selected"])
        self.assertFalse(none["finite_domain_infeasible_established"])
        partial = controller.solve(max_candidates=1)
        self.assertEqual(partial["selected"], "a")
        self.assertFalse(partial["finite_domain_optimum_established"])
        runtime.update({"evidence/b": {"status": "unknown", "metrics": {}, "reasons": ["missing qualification"]}})
        unknown = controller.solve()
        self.assertEqual(unknown["unresolved_ids"], ["b"])
        self.assertFalse(unknown["complete"])
        self.assertTrue(P.verify_certificate(unknown)["verified"])
        runtime.update({"evidence/b": outcome(4, 9)})
        self.assertTrue(controller.solve()["finite_domain_optimum_established"])

    def test_unenumerated_cartesian_choices_remain_unresolved(self):
        space = P.cartesian_candidates({"a": [0, 1], "b": [0, 1, 2]}, max_candidates=2)
        self.assertEqual((space.total_configurations, space.unresolved_count), (6, 4))
        registry = Registry().register("constant", "v1", lambda reader, params: outcome(1, 1))
        runtime = Runtime({}, {}, registry)
        controller = P.Controller(runtime)
        controller.configure(P.Policy.from_space("partial", space, {"cost": "min", "quality": "max"},
                                                 "constant", "v1"))
        result = controller.solve()
        self.assertFalse(result["complete"])
        self.assertEqual(result["unresolved_count"], 4)
        self.assertFalse(result["finite_domain_optimum_established"])

    def test_exact_rationals_mixed_directions_and_equal_frontier_alternatives(self):
        runtime, controller, _, _ = configured({"a": outcome([1, 3], [2, 3]),
                                               "b": outcome([2, 6], [4, 6]),
                                               "c": outcome([1, 2], [2, 3])})
        result = controller.solve()
        self.assertEqual(result["frontier"], ["a", "b"])
        self.assertEqual(result["selected"], "a")
        self.assertEqual(result["rows"][1]["outcome"]["metrics"]["cost"], [1, 3])
        self.assertEqual(result["domination_witnesses"]["c"], "a")

    def test_complete_empty_and_all_ineligible_domains_prove_only_scoped_infeasibility(self):
        runtime, controller, policy, _ = configured()
        empty = P.Policy(policy.policy_id, {}, policy.metrics, "table", "v1")
        controller.configure(empty)
        result = controller.solve()
        self.assertTrue(result["complete"])
        self.assertTrue(result["finite_domain_infeasible_established"])
        self.assertFalse(result["finite_domain_optimum_established"])
        self.assertFalse(result["real_world_correctness_established"])
        self.assertFalse(any(key.startswith("planning/evaluation/") for key in runtime.export()["definitions"]))

    def test_current_certificate_rejects_equal_output_but_changed_support_and_unrelated_cut(self):
        runtime, controller, _, _ = configured()
        first = controller.solve()
        # An explicit no-op admission still changes the historical cut.
        runtime.update({"evidence/a": outcome(2, 4)})
        with self.assertRaises(ValueError):
            controller.validate_current(first)
        second = controller.solve()
        self.assertEqual(first["selected"], second["selected"])
        self.assertNotEqual(first["snapshot_identity"], second["snapshot_identity"])
        runtime.update({"unrelated": 17})
        with self.assertRaises(ValueError):
            controller.validate_current(second)
        self.assertTrue(controller.validate_current(controller.solve())["current"])

    def test_counterfactual_branch_and_cold_restore_do_not_mutate_live_selection(self):
        runtime, controller, _, registry = configured()
        original = controller.solve()
        branch = runtime.fork(scope="counterfactual")
        alternate = P.Controller(branch, controller.namespace)
        alternate.reweight(preference={"mode": "lexicographic", "order": ["cost", "quality"]})
        self.assertEqual(alternate.solve()["selected"], "a")
        self.assertEqual(controller.solve()["selected"], "b")
        self.assertTrue(controller.validate_current(original)["current"])
        restored = P.Controller(Runtime.restore(runtime.export(), registry), controller.namespace)
        self.assertEqual(restored.solve()["selected"], original["selected"])
        self.assertTrue(restored.audit_cold(restored.solve())["verified"])

    def test_counterfactual_helper_compares_context_and_policy_without_live_mutation(self):
        runtime, controller, _, _ = configured()
        live = controller.solve()
        identity = runtime.snapshot_identity
        comparison = controller.counterfactual(preference={"mode": "weighted", "weights": {"cost": 10}})
        self.assertEqual(comparison["base"]["selected"], "b")
        self.assertEqual(comparison["alternative"]["selected"], "a")
        self.assertTrue(comparison["selected_assignment_changed"])
        self.assertFalse(comparison["applied_to_live"])
        self.assertEqual(comparison["alternative_stats"]["evaluator_calls"], 0)
        corrected = controller.counterfactual({"evidence/c": outcome(1, 20)}, scope="source-correction")
        self.assertEqual(corrected["alternative"]["frontier"], ["c"])
        self.assertEqual(corrected["alternative_stats"]["evaluator_calls"], 1)
        self.assertEqual(runtime.snapshot_identity, identity)
        self.assertTrue(controller.validate_current(live)["current"])

    def test_candidate_changes_addition_and_removal(self):
        runtime, controller, policy, registry = configured()
        controller.solve()
        next_policy = P.Policy("choose2", {"b": policy.candidates["b"], "d": {"source": "evidence/d"}},
                               policy.metrics, "table", "v1")
        runtime.update({"evidence/d": outcome(1, 10)})
        controller.configure(next_policy)
        result = controller.solve()
        self.assertEqual(result["selected"], "d")
        self.assertEqual(result["evaluated_ids"], ["b", "d"])
        self.assertNotIn("planning/evaluation/a", runtime.export()["definitions"])
        self.assertTrue(controller.audit_cold(result)["verified"])

    def test_evaluator_version_change_reexecutes_all_candidate_semantics(self):
        registry = Registry().register("table", "v1", table_evaluator)
        def version_two(reader, params):
            result = table_evaluator(reader, params)
            result["metrics"]["quality"] = -result["metrics"]["quality"]
            return result
        registry.register("table", "v2", version_two)
        runtime = Runtime({"evidence/a": outcome(1, 1), "evidence/b": outcome(1, 5)}, {}, registry)
        candidates = {name: {"source": "evidence/" + name} for name in ("a", "b")}
        controller = P.Controller(runtime)
        controller.configure(P.Policy("versions", candidates, {"cost": "min", "quality": "max"}, "table", "v1"))
        self.assertEqual(controller.solve()["selected"], "b")
        calls = runtime.stats["evaluator_calls"]
        controller.configure(P.Policy("versions", candidates, {"cost": "min", "quality": "max"}, "table", "v2"))
        result = controller.solve()
        self.assertEqual(result["selected"], "a")
        self.assertEqual(runtime.stats["evaluator_calls"] - calls, 2)
        self.assertTrue(controller.audit_cold(result)["verified"])

    def test_certificate_tampering_cannot_omit_dominator_or_forge_closure(self):
        runtime, controller, _, _ = configured()
        original = controller.solve()
        mutations = [lambda c: c["frontier"].remove("b"),
                     lambda c: c.update(selected="c"),
                     lambda c: c["domination_witnesses"].update(c="a"),
                     lambda c: c.update(real_world_correctness_established=True)]
        # c is dominated by a; target an actually invalid witness explicitly.
        mutations[2] = lambda c: c["domination_witnesses"].update(c="c")
        for mutate in mutations:
            altered = deepcopy(original)
            mutate(altered)
            altered["certificate_sha256"] = P.digest({k: v for k, v in altered.items() if k != "certificate_sha256"})
            with self.assertRaises(ValueError):
                P.verify_certificate(altered)
        partial = controller.solve(max_candidates=1)
        partial["complete"] = True
        partial["certificate_sha256"] = P.digest({k: v for k, v in partial.items() if k != "certificate_sha256"})
        with self.assertRaises(ValueError):
            P.verify_certificate(partial)

    def test_table_certificate_does_not_authenticate_evaluator_truth(self):
        runtime, controller, _, _ = configured()
        original = controller.solve()
        forged = deepcopy(original)
        # Forge an internally consistent evaluator result. The Pareto arithmetic
        # remains valid, but executing the actual callback cannot produce it.
        row = forged["rows"][0]
        for key in ("outcome", "result"):
            row[key]["metrics"]["quality"] = 5
        row["receipt"]["value"]["metrics"]["quality"] = 5
        row["receipt"]["evidence_identity"] = P.digest({key: row["receipt"][key] for key in
            ("node_id", "value", "definition", "definition_stamp", "dependencies")})
        forged["certificate_sha256"] = P.digest({k: v for k, v in forged.items() if k != "certificate_sha256"})
        self.assertFalse(P.verify_certificate(forged)["semantic_evaluator_reexecuted"])
        with self.assertRaises(ValueError):
            controller.validate_current(forged)

    def test_receipts_bind_snapshot_source_values_definition_and_exact_json_types(self):
        runtime, controller, _, _ = configured()
        original = controller.solve()
        mutations = [lambda c: c["rows"][0]["receipt"].update(revision=c["revision"] + 1),
                     lambda c: c["rows"][0]["receipt"].update(scope="other"),
                     lambda c: c["rows"][0]["receipt"].update(node_id="other"),
                     lambda c: c["rows"][0]["receipt"].update(snapshot_sha256="0" * 64),
                     lambda c: c["rows"][0]["receipt"].update(definition="{}"),
                     lambda c: c["rows"][0]["receipt"].update(definition_stamp="0" * 64),
                     lambda c: c["source_receipts"]["preference"]["value"]["weights"].update(cost=5),
                     lambda c: c["rows"][0]["receipt"]["value"]["metrics"].update(cost=True)]
        for mutate in mutations:
            forged = deepcopy(original)
            mutate(forged)
            forged["certificate_sha256"] = P.digest({k: v for k, v in forged.items() if k != "certificate_sha256"})
            with self.assertRaises(ValueError):
                P.verify_certificate(forged)
        runtime, controller, policy, _ = configured()
        changed = deepcopy(policy.candidates)
        changed["a"]["typed"] = 1
        controller.configure(P.Policy(policy.policy_id, changed, policy.metrics, "table", "v1"))
        forged = controller.solve()
        forged["rows"][0]["candidate"]["typed"] = True
        forged["certificate_sha256"] = P.digest({k: v for k, v in forged.items() if k != "certificate_sha256"})
        with self.assertRaises(ValueError):
            P.verify_certificate(forged)

    def test_canonicalization_rejects_type_aliases_before_hashing(self):
        # json.dumps alone coerces tuples to arrays and integer object keys to
        # strings. These values must never reach hashing/equality as JSON aliases.
        invalid = [(1, 2), {1: 1}, {"nested": (1, 2)}, {"nested": {1: 1}}]
        for value in invalid:
            for operation in (P.canonical, P.clone, P.digest):
                with self.assertRaisesRegex(ValueError, "exact finite JSON"):
                    operation(value)

    def test_certificate_rejects_tuple_and_integer_key_receipt_aliases(self):
        registry = Registry().register("constant", "v1", lambda reader, params:
            {"status": "eligible", "metrics": {"1": 1}, "reasons": []})
        controller = P.Controller(Runtime({}, {}, registry))
        controller.configure(P.Policy("typed", {"a": {}}, {"1": "min"}, "constant", "v1",
                                      parameters={"sequence": [1, 2]}),
                             preference={"mode": "weighted", "weights": {"1": 1}})
        original = controller.solve()
        self.assertTrue(controller.validate_current(original)["current"])
        for kind in ("tuple", "integer_key"):
            forged = deepcopy(original)
            if kind == "tuple":
                forged["source_receipts"]["policy"]["value"]["parameters"]["sequence"] = (1, 2)
            else:
                forged["source_receipts"]["preference"]["value"]["weights"] = {1: 1}
            # The old permissive canonicalizer encoded these mutations to exactly
            # the original bytes, so both checks accepted the unchanged hash.
            # Rejection must now arise from the shared exact-JSON contract itself.
            with self.assertRaisesRegex(ValueError, "exact finite JSON"):
                P.verify_certificate(forged)
            with self.assertRaisesRegex(ValueError, "exact finite JSON"):
                controller.validate_current(forged)

    def test_reweight_and_configure_reject_concurrent_revision_change(self):
        for operation in ("configure", "reweight"):
            runtime, controller, policy, _ = configured()
            ordinary_update = runtime.update
            intercepted = False
            def racing_update(*args, **kwargs):
                nonlocal intercepted
                if not intercepted:
                    intercepted = True
                    ordinary_update({"concurrent": 1})
                return ordinary_update(*args, **kwargs)
            runtime.update = racing_update
            with self.assertRaises(ValueError):
                if operation == "configure":
                    controller.configure(policy)
                else:
                    controller.reweight(preference={"mode": "weighted", "weights": {"cost": 10}})
            self.assertEqual(runtime.export()["facts"]["concurrent"], 1)

    def test_malformed_metrics_preferences_bounds_and_spaces_are_rejected(self):
        _, controller, _, _ = configured({"a": outcome(0.5, 2)})
        with self.assertRaises(ValueError):
            controller.solve()
        for value in (True, 0.1, [1, 0], [1, -2], [True, 2], "1"):
            with self.assertRaises(ValueError):
                P.rational(value)
        runtime, controller, _, _ = configured()
        before = runtime.snapshot_identity
        for query in ({"mode": "weighted", "weights": {"cost": -1}},
                      {"mode": "weighted", "weights": {"unknown": 1}},
                      {"mode": "lexicographic", "order": ["cost", "cost"]}):
            with self.assertRaises(ValueError):
                controller.reweight(preference=query)
            self.assertEqual(before, runtime.snapshot_identity)
        with self.assertRaises(ValueError):
            controller.reweight(bounds={"cost": {"lower": 5, "upper": 1}})
        with self.assertRaises(ValueError):
            P.cartesian_candidates({"x": [1, 1]})
        with self.assertRaises(ValueError):
            P.CandidateSpace({"one": {}}, 2, 0)

    def test_independent_bruteforce_frontier_and_selection_over_100_context_edits(self):
        randomizer = random.Random(1701)
        values = {str(i): outcome(1, 1) for i in range(7)}
        runtime, controller, _, _ = configured(values)
        for iteration in range(100):
            name = str(randomizer.randrange(7))
            values[name] = outcome([randomizer.randrange(-4, 10), randomizer.randrange(1, 5)],
                                   [randomizer.randrange(-3, 15), randomizer.randrange(1, 5)],
                                   randomizer.choice(["eligible", "eligible", "ineligible"]))
            runtime.update({"evidence/" + name: values[name]})
            result = controller.solve()
            # Independent brute force uses raw external table values and explicit
            # min-cost/max-quality comparisons, not policy solver helper code.
            def frac(value):
                return Fraction(value) if type(value) is int else Fraction(value[0], value[1])
            admitted = {k: (frac(v["metrics"]["cost"]), frac(v["metrics"]["quality"]))
                        for k, v in values.items() if v["status"] == "eligible"}
            frontier = sorted(k for k, (cost, quality) in admitted.items()
                if not any(other_cost <= cost and other_quality >= quality and (other_cost < cost or other_quality > quality)
                           for other_cost, other_quality in admitted.values()))
            selected = min(frontier, key=lambda k: (admitted[k][0] - admitted[k][1], admitted[k][0], -admitted[k][1], k)) if frontier else None
            self.assertEqual(result["frontier"], frontier, iteration)
            self.assertEqual(result["selected"], selected, iteration)
            self.assertTrue(controller.audit_cold(result)["verified"])


if __name__ == "__main__":
    unittest.main()
