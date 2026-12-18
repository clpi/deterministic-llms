"""Durable/current evidence and adversarial checks for automatic specialization."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import factor_certificate as V
import incremental_factor_policy as F
import incremental_journal as J
import incremental_policy as P
import incremental_runtime as R
import residual_search as S
import residual_specialization as Z


def problem():
    return S.Problem("live", {"x": [0, 1, 2], "y": [0, 1]}, {"cost": "min", "risk": "min"},
        program={"metrics": {"cost": ["add", ["at", "x", [["read", "c0"], ["lit", 2], ["lit", 5]]], ["var", "y"]],
                             "risk": ["sub", ["lit", 4], ["add", ["var", "x"], ["var", "y"]]]},
                 "constraints": [["le", ["var", "y"], ["var", "x"]]]})


def fixture():
    registry = S.register(R.Registry())
    search = S.ResidualSearch(R.Runtime({"c0": 0}, {}, registry))
    search.configure(problem())
    return search, Z.SpecializedSearch(search), registry


def reseal(c):
    c["certificate_sha256"] = P.digest({k: v for k, v in c.items() if k != "certificate_sha256"})
    return c


class SpecializationEvidenceTests(unittest.TestCase):
    def test_independent_checker_reconstructs_local_cover_and_original_witness(self):
        _, compiled, _ = fixture()
        certificate = compiled.solve()
        checked = Z.verify_certificate(certificate)
        self.assertTrue(checked["factor_check"]["global_coverage_from_local_checks"])
        self.assertTrue(compiled.audit_cold(certificate)["verified"])
        self.assertFalse(certificate["claim"]["all_candidate_ids_enumerated"])

    def test_checker_rejects_resealed_public_and_structural_forgery(self):
        _, compiled, _ = fixture()
        good = compiled.solve()
        mutations = []
        bad = deepcopy(good); bad["selected"]["result"]["metrics"]["cost"] = -999; mutations.append(bad)
        bad = deepcopy(good); bad["claim"]["all_candidate_ids_enumerated"] = True; mutations.append(bad)
        bad = deepcopy(good); bad["plan"]["factors"][next(k for k, v in bad["plan"]["factors"].items() if v["scope"])]["scope"] = []; mutations.append(bad)
        bad = deepcopy(good); bad["factor"]["nodes"].pop(next(p for p in bad["factor"]["nodes"] if p != "r")); mutations.append(bad)
        bad = deepcopy(good); bad["factor_inputs"].pop(next(iter(bad["factor_inputs"]))); mutations.append(bad)
        bad = deepcopy(good); bad["unbounded_optimality"] = True; mutations.append(bad)
        for bad in mutations:
            with self.subTest(mutation=list(bad)):
                with self.assertRaises((ValueError, R.ContractError)):
                    Z.verify_certificate(reseal(bad))

    def test_local_checker_rejects_unsound_public_canonical_pruning(self):
        spec = {"variables": {"x": ["0", "1"]}, "metrics": {"cost": "min", "hidden": "min"},
                "observer": {"public": ["cost"], "protected": []}}
        node = {"variables": ["x"], "separator": []}
        candidates = [{"assignment": {"x": "0"}, "values": {"cost": 0, "hidden": 1}, "equivalent_count": 1},
                      {"assignment": {"x": "1"}, "values": {"cost": 0, "hidden": 0}, "equivalent_count": 1}]
        with self.assertRaisesRegex(ValueError, "uncovered"):
            V._check_rows([dict(candidates[1], separator={})], candidates, node, spec)

    def test_same_value_replaced_computation_is_not_admitted(self):
        search, compiled, _ = fixture()
        good = compiled.solve()
        name = next(iter(good["factor_inputs"]))
        key = compiled.factor_policy.factor_key(name)
        search.runtime.update({key: good["factor_inputs"][name]["value"]}, remove_definitions=[key])
        with self.assertRaisesRegex(ValueError, "compiled factor replaced"):
            compiled.solve()

    def test_stale_certificate_and_cross_cut_receipt_are_rejected(self):
        search, compiled, _ = fixture()
        old = compiled.solve()
        search.update_sources({"c0": 9})
        current = compiled.solve()
        with self.assertRaisesRegex(ValueError, "stale"):
            compiled.validate_current(old)
        with self.assertRaisesRegex(ValueError, "current"):
            compiled.audit_cold(old)
        forged = deepcopy(current)
        name = next(iter(forged["factor_inputs"]))
        forged["factor_inputs"][name] = old["factor_inputs"][name]
        with self.assertRaises(ValueError): Z.verify_certificate(reseal(forged))
        self.assertTrue(Z.verify_certificate(current)["verified"])

    def test_preference_reuses_factors_and_nomination_evaluates_original(self):
        search, compiled, _ = fixture()
        first = compiled.solve()
        search.runtime.reset_stats()
        search.reweight({"mode": "weighted", "weights": {"risk": 1}})
        second = compiled.solve()
        self.assertNotEqual(first["selected"]["id"], second["selected"]["id"])
        work = search.runtime.stats["operator_work"]
        self.assertEqual(work.get("residual.factor_rows", 0), 0)
        self.assertEqual(work.get("factor_pair_visits", 0), 0)
        nominated = compiled.nominate()
        self.assertEqual(nominated["selected"], second["selected"]["id"])
        self.assertTrue(S.verify_certificate(nominated)["verified"])

    def test_missing_evidence_does_not_turn_budget_into_infeasibility(self):
        search, compiled, _ = fixture()
        compiled.solve()
        search.update_sources(remove=["c0"])
        current = compiled.advance(100)
        self.assertEqual(current["mode"], "residual")
        self.assertFalse(current["residual"]["frontier_complete"])
        self.assertFalse(current["residual"]["finite_domain_infeasible_established"])
        self.assertTrue(S.verify_certificate(current["residual"])["verified"])

    def test_durable_budget_source_and_cold_restart_share_one_journal(self):
        _, _, registry = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "search.db"
            journal = J.Journal(path, registry)
            journal.create("main", "initial", R.Runtime({"c0": 0}, {}, registry))
            search = S.ResidualSearch.durable(journal, "main")
            search.configure(problem())
            compiled = Z.SpecializedSearch(search)
            compiled.configure(initial_pair_budget=0)
            current = compiled.solve()
            self.assertFalse(current["complete"])
            for _ in range(20):
                current = compiled.advance(4)
                self.assertTrue(Z.verify_certificate(current)["verified"])
                if current["complete"]: break
            self.assertTrue(current["complete"])
            restarted = J.Journal(path, registry)
            restored = Z.SpecializedSearch(S.ResidualSearch.durable(restarted, "main"))
            self.assertEqual(restored.solve(), current)
            stale = Z.SpecializedSearch(S.ResidualSearch.durable(journal, "main"))
            restored.search.update_sources({"c0": -10})
            for action in (stale.solve, lambda: stale.advance(0), stale.nominate):
                with self.assertRaises(R.RevisionConflict): action()
            changed = restored.solve()
            self.assertTrue(restored.audit_cold(changed)["verified"])
            self.assertEqual(restarted.replay("main").snapshot_sha256, restored.runtime.snapshot_sha256)
            self.assertTrue(restarted.audit_storage()["verified"])


if __name__ == "__main__": unittest.main()
