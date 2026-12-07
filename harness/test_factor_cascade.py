"""The shared factor importer preserves audited evidence and query scope."""
import json
from pathlib import Path
import tempfile
import unittest

import factor_cascade as B
import incremental_runtime as R
from test_frozen_cascade import analyze


class FactorCascadeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "analysis"
        analyze(self.path)
        self.registry = B.install(R.Registry())
        self.runtime = R.Runtime({}, {}, self.registry)
        self.bridge = B.Cascade(self.runtime, "real")

    def test_audited_import_matches_every_frozen_query_and_cold_frontier(self):
        self.bridge.configure(self.path)
        for query in B.F.C.QUERY_IDS:
            self.bridge.select_query(query)
            result = self.bridge.solve()
            self.assertEqual(result["matching_frozen_query_parameters"], [query])
            self.assertTrue(result["archived_selection_agrees"])
            self.assertTrue(result["claim"]["recorded_DEV_table"])
            self.assertFalse(result["claim"]["future_accuracy_guaranteed"])
            self.assertTrue(self.bridge.audit_cold(result)["verified"])
        self.assertTrue(self.bridge.recheck_source(self.path)["verified"])

    def test_counterfactual_edit_loses_source_qualification_and_restore_recovers_it(self):
        self.bridge.configure(self.path)
        source = next(iter(self.bridge.policy.source_factor_keys))
        key = self.bridge.policy.factor_key(source)
        original = self.runtime.demand(key).value
        changed = R.clone(original)
        changed["rows"][0]["metrics"]["generated_tokens"] = 999999
        self.bridge.policy.update_factor(source, changed)
        result = self.bridge.solve()
        self.assertFalse(result["claim"]["recorded_DEV_table"])
        self.assertEqual(result["qualification"]["value"]["changed_sources"], [key])
        self.assertIsNone(result["archived_selection_agrees"])
        self.assertTrue(result["optimizer"]["claim"]["complete"])
        self.bridge.policy.update_factor(source, original)
        self.assertTrue(self.bridge.solve()["archived_selection_agrees"])

    def test_preference_edit_reuses_factor_tree_without_relabeling_a_frozen_query(self):
        self.bridge.configure(self.path)
        self.bridge.solve()
        self.runtime.reset_stats()
        self.bridge.policy.reweight({"mode": "weighted", "weights": {"errors": 1}})
        result = self.bridge.solve()
        self.assertTrue(result["claim"]["recorded_DEV_table"])
        self.assertEqual(result["matching_frozen_query_parameters"], [])
        self.assertIsNone(result["archived_selection_agrees"])
        self.assertEqual(self.runtime.stats["by_node"], {self.bridge.policy.root_key: 1})

    def test_budget_cap_is_unknown_even_when_the_underlying_import_is_qualified(self):
        self.bridge.configure(self.path, initial_pair_budget=0)
        result = self.bridge.solve()
        self.assertTrue(result["claim"]["recorded_DEV_table"])
        self.assertFalse(result["optimizer"]["claim"]["complete"])
        self.assertFalse(result["claim"]["infeasible_established"])
        self.assertIsNone(result["archived_selection_agrees"])
        while not self.bridge.policy.solve()["claim"]["complete"]:
            self.bridge.policy.advance(7)
        self.assertTrue(self.bridge.solve()["archived_selection_agrees"])

    def test_import_failure_is_atomic_and_namespace_collision_is_refused(self):
        self.runtime.update({"real/cascade/owned_elsewhere": True})
        before = self.runtime.export()
        with self.assertRaisesRegex(R.ContractError, "another owner"):
            self.bridge.configure(self.path)
        self.assertEqual(self.runtime.export(), before)
        self.runtime.update({}, remove=["real/cascade/owned_elsewhere"])
        before = self.runtime.export()
        manifest = self.path / "MANIFEST.json"
        bad = json.loads(manifest.read_text())
        del bad["outputs"]["DOMAIN.json"]
        manifest.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            self.bridge.configure(self.path)
        self.assertEqual(self.runtime.export(), before)

    def test_same_value_fact_cannot_replace_qualification_definition(self):
        self.bridge.configure(self.path)
        old = self.bridge.solve()
        key = self.bridge.qualification_key
        value = self.runtime.demand(key).value
        self.runtime.update({key: value}, remove_definitions=[key])
        with self.assertRaisesRegex(R.ContractError, "replaced"):
            self.bridge.solve()
        with self.assertRaises(R.ContractError):
            self.bridge.validate_current(old)

    def test_editing_expected_sources_cannot_requalify_hypothetical_metrics(self):
        self.bridge.configure(self.path)
        name = next(iter(self.bridge.policy.source_factor_keys))
        key = self.bridge.policy.factor_key(name)
        changed = self.runtime.demand(key).value
        changed["rows"][0]["metrics"]["generated_tokens"] = 123456
        self.bridge.policy.update_factor(name, changed)
        self.assertFalse(self.bridge.solve()["claim"]["recorded_DEV_table"])
        # Remove the independent archived-query comparison: the qualification
        # itself must bind what was admitted, even for a new preference.
        self.bridge.policy.reweight({"mode": "weighted", "weights": {"errors": 1}})
        binding = self.runtime.demand(self.bridge.binding_key).value
        binding["expected_sources"][key] = self.runtime.demand(key).value
        self.runtime.update({self.bridge.binding_key: binding})
        with self.assertRaisesRegex(R.ContractError, "admitted import binding changed"):
            self.bridge.solve()

    def test_loaded_model_is_immutable_until_explicit_source_recheck_or_reimport(self):
        self.bridge.configure(self.path)
        original = self.bridge.solve()
        domain = self.path / "DOMAIN.json"
        domain.write_text(domain.read_text() + " ")
        self.assertEqual(self.bridge.solve(), original)
        with self.assertRaises(ValueError):
            self.bridge.recheck_source(self.path)

    def test_runtime_roundtrip_preserves_import_qualification_and_cold_selection(self):
        self.bridge.configure(self.path)
        original = self.bridge.solve()
        restored = R.Runtime.restore(self.runtime.export(), self.registry)
        replayed = B.Cascade(restored, "real").solve()
        self.assertEqual(original, replayed)
        self.assertTrue(replayed["archived_selection_agrees"])


if __name__ == "__main__":
    unittest.main()
