"""Independent falsification of automatic expression/factor specialization."""
import itertools
from pathlib import Path
import unittest

import incremental_runtime as R
import residual_examples as E
import residual_factor_compiler as C
import residual_search as S
import residual_specialization as Z
import structural_oracles as O


def make(data, preference, *, bounds=None, pair_budget=None, max_factor_rows=4096):
    runtime = R.Runtime(R.clone(data.facts), {}, S.register(R.Registry()), scope="independent-structural-oracle")
    search = S.ResidualSearch(runtime, "decision")
    search.configure(S.Problem("raw-scoped-fixture", data.factors, data.metrics, data.program()), preference, bounds)
    compiled = Z.SpecializedSearch(search)
    compiled.configure(initial_pair_budget=pair_budget, max_factor_rows=max_factor_rows)
    return runtime, search, compiled


def public_row(row):
    if row is None:
        return None
    return {"id": row["id"], "assignment": row["assignment"], "metrics": row["result"]["metrics"]}


def oracle_row(row):
    return None if row is None else {key: row[key] for key in ("id", "assignment", "metrics")}


class StructuralOracles(unittest.TestCase):
    def compare(self, certificate, expected):
        self.assertEqual(certificate["mode"], "specialized")
        self.assertTrue(certificate["claim"]["frontier_values_complete"])
        self.assertFalse(certificate["claim"]["all_candidate_ids_enumerated"])
        self.assertEqual(public_row(certificate["selected"]), oracle_row(expected["selected"]))
        actual = sorted((public_row(row) for row in certificate["frontier"]), key=lambda row: row["id"])
        wanted = sorted((oracle_row(row) for row in expected["frontier"]), key=lambda row: row["id"])
        self.assertEqual(actual, wanted)
        self.assertEqual(certificate["claim"]["canonical_selection_exact"], expected["selected"] is not None)
        self.assertEqual(certificate["claim"]["finite_domain_infeasible_established"], expected["selected"] is None)

    def test_120_raw_scoped_models_match_exhaustive_frontiers_and_public_ties(self):
        total, eligible = 0, 0
        for seed in range(7300, 7420):
            with self.subTest(seed=seed):
                data, preference = O.random_fixture(seed)
                expected = O.exhaustive(data, preference)
                total += expected["count"]
                eligible += expected["eligible"]
                _, _, compiled = make(data, preference)
                certificate = compiled.solve()
                self.compare(certificate, expected)
                if seed % 20 == 0:
                    self.assertTrue(compiled.audit_cold(certificate)["verified"])
        self.assertEqual((total, eligible), (4692, 2275))

    def test_hidden_feasibility_improvement_cannot_delete_public_canonical_tie(self):
        data = O.fixture({"x": ["first", "second"]}, {"cost": "min"}, [
            (["x"], {(0,): {"cost": 0, "load": 1}, (1,): {"cost": 0, "load": 0}})],
            constraints=[["le", ["total", "load"], ["lit", 1]]])
        preference = {"mode": "weighted", "weights": {"cost": 1}}
        _, _, compiled = make(data, preference)
        certificate = compiled.solve()
        self.compare(certificate, O.exhaustive(data, preference))
        self.assertEqual(certificate["selected"]["assignment"], {"x": "first"})

    def test_equality_and_adverse_bounds_preserve_required_distinctions(self):
        data = O.fixture({"x": [0, 1, 2]}, {"cost": "min", "quality": "max"}, [
            (["x"], {(0,): {"cost": -10, "quality": 100, "balance": 0},
                     (1,): {"cost": 0, "quality": 10, "balance": 1},
                     (2,): {"cost": 2, "quality": 5, "balance": 1}})],
            constraints=[["eq", ["total", "balance"], ["lit", 1]]])
        preference = {"mode": "lexicographic", "order": ["cost", "quality"]}
        # Lower-bounding a minimized coordinate and upper-bounding a maximized
        # coordinate are deliberately adverse to naive public Pareto pruning.
        bounds = {"cost": {"lower": 1}, "quality": {"upper": 6}}
        _, _, compiled = make(data, preference, bounds=bounds)
        certificate = compiled.solve()
        self.compare(certificate, O.exhaustive(data, preference, bounds=bounds))
        self.assertEqual(certificate["selected"]["assignment"], {"x": 2})
        self.assertTrue(compiled.audit_cold(certificate)["verified"])

    def test_negative_future_contribution_can_restore_global_feasibility(self):
        data = O.fixture({"a": [0, 1], "b": [0, 1]}, {"cost": "min"}, [
            (["a"], {(0,): {"cost": 3, "load": 100}, (1,): {"cost": 1, "load": 110}}),
            (["b"], {(0,): {"cost": -4, "load": -200}, (1,): {"cost": 2, "load": 0}})],
            constraints=[["le", ["total", "load"], ["lit", 0]]])
        preference = {"mode": "weighted", "weights": {"cost": 1}}
        _, _, compiled = make(data, preference)
        certificate = compiled.solve()
        self.compare(certificate, O.exhaustive(data, preference))
        self.assertEqual(certificate["selected"]["result"]["metrics"], {"cost": -3})

    def test_original_index_order_and_arbitrary_json_options_survive_lowering(self):
        data = O.fixture({"x": [{"choice": 2}, [1], False, None], "unused": [2, 1]},
                         {"cost": "min"}, [
            (["x"], {(i,): {"cost": 0, "load": 4 - i} for i in range(4)})],
            constraints=[["le", ["total", "load"], ["lit", 4]]])
        preference = {"mode": "weighted", "weights": {"cost": 0}}
        _, _, compiled = make(data, preference)
        certificate = compiled.solve()
        self.compare(certificate, O.exhaustive(data, preference))
        self.assertEqual(certificate["selected"]["id"], "c0")
        self.assertEqual(certificate["selected"]["assignment"], {"unused": 2, "x": {"choice": 2}})

    def test_more_than_three_public_coordinates_and_two_protected_channels(self):
        metrics = {"a": "min", "b": "max", "c": "min", "d": "max", "e": "min"}
        rows = {(i,): {**{name: (i + 1) * (j % 3 - 1) for j, name in enumerate(metrics)},
                       "left": i % 2, "right": (i // 2) % 2} for i in range(8)}
        data = O.fixture({"x": list(range(8))}, metrics, [(["x"], rows)], constraints=[
            ["eq", ["total", "left"], ["lit", 1]], ["eq", ["total", "right"], ["lit", 1]]])
        preference = {"mode": "weighted", "weights": {"a": 0, "b": 1, "c": 1, "d": 0, "e": 2}}
        _, _, compiled = make(data, preference)
        self.compare(compiled.solve(), O.exhaustive(data, preference))

    def test_source_correction_withdrawal_unknown_and_restoration_recompute_current_answer(self):
        data, preference = O.random_fixture(7300)
        runtime, search, compiled = make(data, preference)
        initial = compiled.solve()
        self.compare(initial, O.exhaustive(data, preference))
        source = next(key for key in data.facts if key.endswith("/m0"))
        original = data.facts[source]
        facts = R.clone(data.facts)
        facts[source] = -999
        search.update_sources({source: -999})
        corrected = compiled.solve()
        self.compare(corrected, O.exhaustive(data, preference, facts=facts))
        self.assertTrue(compiled.audit_cold(corrected)["verified"])
        with self.assertRaises(ValueError):
            compiled.validate_current(initial)
        for value in (None, {"range": [-1000, 1000]}):
            search.update_sources({source: value})
            unresolved = compiled.solve()
            self.assertEqual(unresolved["mode"], "residual")
            self.assertFalse(unresolved["residual"]["frontier_complete"])
            self.assertFalse(unresolved["residual"]["finite_domain_infeasible_established"])
            self.assertTrue(S.verify_certificate(unresolved["residual"])["verified"])
        search.update_sources(remove=[source])
        absent = compiled.solve()
        self.assertEqual(absent["mode"], "residual")
        self.assertFalse(absent["residual"]["frontier_complete"])
        search.update_sources({source: original})
        restored = compiled.solve()
        self.compare(restored, O.exhaustive(data, preference))
        self.assertTrue(compiled.audit_cold(restored)["verified"])
        runtime.update({"unrelated-telemetry": 1})
        runtime.reset_stats()
        self.compare(compiled.solve(), O.exhaustive(data, preference))
        self.assertEqual(runtime.stats["evaluator_calls"], 0)

    def test_pair_caps_never_claim_an_unclosed_frontier_and_nomination_rechecks_original(self):
        data, layers = O.grid_fixture(1, 6)
        preference = {"mode": "weighted", "weights": {"cost": 1}}
        _, search, compiled = make(data, preference, pair_budget=0)
        first = compiled.solve()
        self.assertFalse(first["claim"]["frontier_values_complete"])
        self.assertFalse(first["claim"]["selected_value_exact"])
        certificate = first
        for _ in range(200):
            if certificate["claim"]["frontier_values_complete"]:
                break
            certificate = compiled.advance(8)
            self.assertTrue(compiled.audit_cold(certificate)["verified"])
        self.compare(certificate, O.exhaustive(data, preference))
        nominated = compiled.nominate()
        chosen = next(row for row in nominated["rows"] if row["id"] == nominated["selected"])
        self.assertEqual(chosen["candidate"], certificate["selected"]["assignment"])
        self.assertEqual(chosen["result"]["metrics"], certificate["selected"]["result"]["metrics"])
        self.assertTrue(search.audit_cold(nominated)["verified"])

    def test_nonlinear_local_expressions_do_not_assume_variable_independence(self):
        factors = {"x": [-2, 0, 3], "y": [-1, 2], "z": [0, 1]}
        program = {"metrics": {"cost": ["add", ["mul", ["var", "x"], ["var", "y"]],
            ["if", ["eq", ["var", "z"], ["lit", 1]],
             ["max", ["var", "x"], ["lit", 0]], ["min", ["var", "y"], ["lit", 0]]]]},
            "constraints": [["lt", ["mul", ["var", "x"], ["var", "y"]], ["lit", 5]]]}
        rows = []
        for index, (x, y, z) in enumerate(itertools.product(factors["x"], factors["y"], factors["z"])):
            if x * y < 5:
                rows.append((x * y + (max(x, 0) if z else min(y, 0)), index, {"x": x, "y": y, "z": z}))
        wanted = min(rows)
        runtime = R.Runtime({}, {}, S.register(R.Registry()))
        search = S.ResidualSearch(runtime, "nonlinear")
        search.configure(S.Problem("nonlinear-local", factors, {"cost": "min"}, program))
        compiled = Z.SpecializedSearch(search)
        result = compiled.solve()
        self.assertEqual(result["selected"]["assignment"], wanted[2])
        self.assertEqual(result["selected"]["result"]["metrics"], {"cost": wanted[0]})
        self.assertTrue(result["claim"]["canonical_selection_exact"])

    def test_dense_scope_and_opaque_program_fall_back_without_fabricated_coverage(self):
        factors = {f"x{i}": [0, 1, 2] for i in range(6)}
        program = {"metrics": {"cost": ["mul", *[["var", name] for name in factors]]}, "constraints": []}
        plan = C.compile_program(program, factors, {"cost": "min"}, max_factor_rows=32)
        self.assertFalse(plan.specialized)
        self.assertTrue(plan.fallback_reason)
        with self.assertRaises(ValueError):
            C.materialize_table(plan, next(iter(plan.factors)), {}.__getitem__)
        runtime = R.Runtime({}, {}, S.register(R.Registry()))
        search = S.ResidualSearch(runtime, "dense")
        search.configure(S.Problem("dense", factors, {"cost": "min"}, program))
        compiled = Z.SpecializedSearch(search)
        compiled.configure(max_factor_rows=32)
        result = compiled.solve()
        self.assertEqual(result["mode"], "residual")
        self.assertFalse(result["residual"]["frontier_complete"])
        registry = S.register(R.Registry())
        registry.register("oracle.opaque", "1", lambda reader, params: {
            "status": "eligible", "metrics": {"cost": reader.get(params["candidate_key"])["x"]}, "reasons": []})
        other = S.ResidualSearch(R.Runtime({}, {}, registry), "opaque")
        other.configure(S.Problem("opaque", {"x": [2, 1]}, {"cost": "min"},
                                  evaluator_op="oracle.opaque", evaluator_version="1"))
        unresolved = Z.SpecializedSearch(other).solve()
        self.assertEqual(unresolved["mode"], "residual")
        self.assertFalse(unresolved["residual"]["frontier_complete"])

    def test_column_oracle_itself_matches_exhaustive_small_grids(self):
        preference = {"mode": "weighted", "weights": {"cost": 1}}
        for rows, columns in ((1, 8), (2, 4), (3, 3)):
            data, layers = O.grid_fixture(rows, columns)
            exact = O.exhaustive(data, preference)
            self.assertEqual(O.layered_minimum(data, layers), oracle_row(exact["selected"]))

    def test_coupled_negative_cost_chain_and_grid_match_independent_transfer_oracle(self):
        preference = {"mode": "weighted", "weights": {"cost": 1}}
        for rows, columns in ((1, 40), (3, 8)):
            with self.subTest(rows=rows, columns=columns):
                data, layers = O.grid_fixture(rows, columns)
                runtime, _, compiled = make(data, preference)
                runtime.reset_stats()
                result = compiled.solve()
                self.assertTrue(result["claim"]["canonical_selection_exact"])
                self.assertEqual(public_row(result["selected"]), O.layered_minimum(data, layers))
                self.assertLess(runtime.stats["operator_work"].get("factor_pair_visits", 0), 50000)

    def test_variable_renaming_changes_order_without_changing_the_finite_answer(self):
        data, _ = O.grid_fixture(1, 8)
        names = list(data.factors)
        renamed = {name: f"z{index:02}" for name, index in zip(names, [5, 2, 7, 0, 6, 1, 4, 3])}
        data.factors = {renamed[name]: choices for name, choices in data.factors.items()}
        for term in data.terms:
            term["scope"] = [renamed[name] for name in term["scope"]]
        preference = {"mode": "weighted", "weights": {"cost": 1}}
        _, _, compiled = make(data, preference)
        self.compare(compiled.solve(), O.exhaustive(data, preference))

    def test_unchanged_hf_dev_ast_closes_full_domain_with_audited_score(self):
        # Exercise the original expression program, without a handwritten
        # factor-table adapter or a supplied incumbent score. Other gates audit
        # the full archive; this gate checks the automatic route end to end.
        bundle = Path(__file__).resolve().parents[1] / "out/value/math-gpu-cascade"
        problem, facts, _ = E.load_hf_dev(bundle)
        runtime = R.Runtime(facts, {}, S.register(R.Registry()), scope="hf-automatic-regression")
        search = S.ResidualSearch(runtime, "hf")
        search.configure(problem, {"mode": "weighted", "weights": {"dev_lex_score": 1}})
        compiled = Z.SpecializedSearch(search)
        configured = compiled.configure()
        self.assertEqual(configured["estimated_rows"]["total_rows"], 266)
        runtime.reset_stats()
        certificate = compiled.solve()
        self.assertEqual(certificate["total_candidates"], 114415582592)
        self.assertTrue(certificate["claim"]["frontier_values_complete"])
        self.assertTrue(certificate["claim"]["selected_value_exact"])
        self.assertTrue(certificate["claim"]["canonical_selection_exact"])
        self.assertFalse(certificate["claim"]["all_candidate_ids_enumerated"])
        self.assertEqual(certificate["selected"]["assignment"], {name: "strong_only" for name in problem.factors})
        self.assertEqual(certificate["selected"]["result"]["metrics"], {"dev_lex_score": 80309499})
        work = runtime.stats["operator_work"]
        self.assertEqual(work["factor_pair_visits"], 6048)
        self.assertEqual(work["residual.factor_rows"], 266)
        self.assertEqual(work["factor_rows"], 266)
        self.assertTrue(Z.verify_certificate(certificate)["verified"])


if __name__ == "__main__":
    unittest.main()
