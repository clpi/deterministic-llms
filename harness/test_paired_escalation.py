"""Adversarial CPU controls for the frozen paired rescue/regression extension."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import adaptive_archive as Z
import paired_escalation as P
import selective_math as M
import selective_policy as S
from test_cascade_analysis import ExactComparison, ExactJudge, Forbidden, methods


def fitted(policy=None):
    p = policy or P.family()[0]
    return P.fit_gate([], ["A", "B"], p.small.policy_id, list(range(0, 20, 2)))


def fixture():
    metadata = [{"index": i, "unique_id": "q" + str(i), "subject": "A" if i % 4 < 2 else "B"} for i in range(20)]
    small = {i: methods(None if i % 10 == 8 else "right" if i % 4 < 2 else "wrong") for i in range(20)}
    strong = {i: {"answer": None if i % 10 == 6 else "wrong" if i % 10 == 4 else "right",
                  "generated_tokens": 1000 + i} for i in range(20)}
    return small, strong, metadata


class PairedGateTests(unittest.TestCase):
    def test_exact_frozen_family_and_no_probability_claim(self):
        contract = P.declared_contract()
        self.assertEqual(len(P.family()), 21)
        self.assertEqual([p.policy_id for p in P.small_policies()], contract["small_policy_ids"])
        self.assertEqual(sorted({p.threshold for p in P.family()}), list(P.THRESHOLDS))
        self.assertFalse(fitted()["probability_calibration_established"])

    def test_lazy_gate_never_reads_unadmitted_strong(self):
        p = next(p for p in P.family() if p.small.budget == 1024 and p.threshold == 1.0)
        result = P.predict(methods("right"), Forbidden(), "q", "A", p, fitted(p), ExactComparison())
        d = result["decision"]
        self.assertEqual((d["origin"], d["small_consumed_cost"], d["strong_consumed_cost"]), ("small", 300, 0))
        self.assertEqual(len(result["observations"]), 3)
        self.assertFalse(d["gate"]["escalate"])

    def test_abstention_escalates_even_at_maximum_threshold(self):
        p = next(p for p in P.family() if p.small.budget == 1024 and p.threshold == 1.0)
        r = P.predict(methods(None, 512), {"answer": "right", "generated_tokens": 100}, "q", "A", p, fitted(p))
        d = r["decision"]
        self.assertEqual((d["origin"], d["consumed_cost"]), ("strong", 1124))
        self.assertTrue(d["gate"]["escalate"])
        self.assertEqual(r["observations"][-1]["reservation"], 8192)

    def test_invalid_strong_retains_accepted_cheap_and_all_cost(self):
        p = P.family()[0]
        result = P.predict(methods("right"), {"answer": None, "generated_tokens": 1377}, "q", "A", p, fitted(p), ExactComparison())
        d = result["decision"]
        self.assertEqual((d["answer"], d["origin"], d["consumed_cost"]), ("right", "small_retained", 1677))
        self.assertEqual(d["accounting_decision"]["status"], "abstained")
        self.assertEqual(d["strong_consumed_cost"], 1377)

    def test_failed_strong_charges_entire_bound_and_retains_cheap(self):
        p = P.family()[0]
        def failure():
            raise RuntimeError("synthetic backend failure")
        d = P.decide(M.actions(methods("right"), "q", ExactComparison()),
                     S.Action("strong", 8192, failure), p, fitted(p), "A")
        self.assertEqual((d["answer"], d["strong_consumed_cost"], d["consumed_cost"]), ("right", 8192, 8492))

    def test_contract_overrun_aborts_without_certifying_cost(self):
        p = P.family()[0]
        with self.assertRaises(S.ContractViolation):
            P.predict(methods("right"), {"answer": "right", "generated_tokens": 8193}, "q", "A", p, fitted(p), ExactComparison())
        with self.assertRaises(S.ContractViolation):
            P.decide(M.actions(methods("right"), "q", ExactComparison()),
                     S.Action("strong", 8192, lambda: S.Observation("strong", "a", "right", 8193)), p, fitted(p), "A")

    def test_duplicate_nested_action_is_rejected_before_execution(self):
        p, called = P.family()[0], []
        action = S.Action("q:cot:0", 8192, lambda: called.append(True))
        with self.assertRaises(S.ContractViolation):
            P.decide(M.actions(methods("right"), "q", ExactComparison()), action, p, fitted(p), "A")
        self.assertEqual(called, [])

    def test_empty_fit_and_strict_zero_threshold(self):
        p = next(p for p in P.family() if p.small.budget == 1024 and p.threshold == 0.0)
        fit = fitted(p)
        self.assertEqual(fit["rescue"]["weights"], [0.0] * 8)
        self.assertTrue(fit["rescue"]["empty_training_case"])
        result = P.predict(methods("right"), Forbidden(), "q", "UNKNOWN", p, fit, ExactComparison())
        self.assertEqual(result["decision"]["gate"]["gain_score"], 0.0)
        self.assertEqual(result["decision"]["origin"], "small")
        self.assertEqual(result["decision"]["gate"]["features"][-2:], [0.0, 0.0])

    def test_fit_rejects_evaluation_indices_and_degenerate_targets_are_finite(self):
        with self.assertRaises(ValueError):
            P.fit_gate([], ["A"], P.small_policies()[0].policy_id, [1])
        one = P.fit_head([[1.0] + [0.0] * 5] * 3, [True] * 3, 6)
        self.assertGreater(one["weights"][0], 0)
        self.assertEqual(one["ridge"], 10.0)
        self.assertEqual(one["iterations"], 600)
        self.assertTrue(one["penalize_intercept"])

    def test_infeasible_queries_stay_null(self):
        metrics = {"x": {"generated_tokens": 100, "errors": 10, "abstentions": 10}}
        result = P.choose(metrics, {"generated_tokens": 1, "errors": 0, "abstentions": 0})
        self.assertTrue(all(r["selected_policy_id"] is None and r["status"] == "infeasible" for r in result.values()))

    def run_fixture(self, path, flipped=False):
        small, strong, metadata = fixture()
        seen = []
        def labels(split, indices):
            seen.append(split)
            self.assertTrue((path / "baselines" / Z.DESCRIPTOR).exists())
            if split == "TEST":
                self.assertTrue((path / "test" / Z.DESCRIPTOR).exists())
                selection = json.loads((path / "SELECTION.json").read_text())
                self.assertFalse(selection["TEST_grading_started"])
                self.assertTrue((path / "FULL_DEV_FITS.json").exists())
            return {i: "wrong" if split == "TEST" and flipped else "right" for i in indices}
        report = P.analyze(small, strong, metadata, labels, path, provenance={"fixture": True},
                           comparison_factory=ExactComparison, judge_factory=ExactJudge)
        return report, seen

    def test_oof_exclusions_and_persisted_barrier_full_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            report, seen = self.run_fixture(path)
            self.assertEqual(seen, ["DEV", "TEST"])
            self.assertEqual(report["designation"], "NONPRIMARY_DIAGNOSTIC")
            self.assertEqual(len(report["TEST"]), 21)
            self.assertEqual(Z.verify(path / "oof")["records"], 210)
            self.assertEqual(Z.verify(path / "test")["records"], 210)
            fits = json.loads((path / "OOF_FITS.json").read_text())
            for name, folds in fits.items():
                for fold, fit in folds.items():
                    self.assertTrue(all((i // 2) % 5 != int(fold) for i in fit["training_universe"]))
                    self.assertTrue(set(fit["accepted_training_indices"]) <= set(fit["training_universe"]))
            audit = P.audit(path)
            self.assertTrue(audit["verified"])
            self.assertEqual(audit["gate_decisions"], 420)
            self.assertEqual(audit["OOF_fits_recomputed"], 15)

    def test_rehashed_metric_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            self.run_fixture(path)
            report = json.loads((path / "REPORT.json").read_text())
            report["TEST"][next(iter(report["TEST"]))]["correct"] += 1
            M.atomic_json(path / "REPORT.json", report)
            manifest = json.loads((path / "MANIFEST.json").read_text())
            manifest["outputs"]["REPORT.json"] = M.file_hash(path / "REPORT.json")
            M.atomic_json(path / "MANIFEST.json", manifest)
            with self.assertRaisesRegex(ValueError, "reported gate metrics"):
                P.audit(path)

    def test_corrupt_fit_is_rejected_before_any_model_callback(self):
        p, calls = P.family()[0], []
        fit = fitted(p)
        fit["rescue"]["weights"][0] = 999
        with self.assertRaisesRegex(ValueError, "fit identity"):
            P.decide([], S.Action("strong", 8192, lambda: calls.append(True)), p, fit, "A")
        self.assertEqual(calls, [])

    def test_test_labels_cannot_change_fits_predictions_or_selection(self):
        with tempfile.TemporaryDirectory() as d:
            first, second = Path(d) / "a", Path(d) / "b"
            before, _ = self.run_fixture(first)
            after, _ = self.run_fixture(second, True)
            for name in ("SELECTION.json", "FULL_DEV_FITS.json", "OOF_FITS.json", "DEV_TRAINING.json",
                         "test/decisions.archive.json", "oof/decisions.archive.json", "baselines/decisions.archive.json"):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)
            self.assertNotEqual(before["baseline_TEST"]["strong_only"]["correct"], after["baseline_TEST"]["strong_only"]["correct"])


if __name__ == "__main__":
    unittest.main()
