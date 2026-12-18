"""Negative controls for bounded, label-blind selective decisions."""
from dataclasses import replace
import inspect
import json
import math
from pathlib import Path
import unittest

import selective_policy as S


def records(keys, costs=None):
    return [{"answer_key": k, "answer": k, "consumed_cost": (costs or [1] * len(keys))[i]}
            for i, k in enumerate(keys)]


class SelectiveTests(unittest.TestCase):
    def test_observed_agreement_accepts_without_reading_future(self):
        touched = []
        class Traces:
            def __len__(self):
                return 8
            def __getitem__(self, i):
                touched.append(i)
                if i >= 2:
                    raise AssertionError("future evidence read")
                return records(["answer"])[0]
        p = S.Policy("two-votes", 20, min_votes=2)
        d = S.decide(S.replay_actions(Traces(), 5), p)
        self.assertEqual((d.status, d.answer, d.consumed_cost), ("accepted", "answer", 2))
        self.assertEqual(touched, [0, 1])
        self.assertEqual(d.evidence_ids, ("replay:0", "replay:1"))

    def test_budget_refuses_before_reading_hidden_future_trace(self):
        touched = []
        class Traces:
            def __len__(self):
                return 4
            def __getitem__(self, i):
                touched.append(i)
                if i >= 2:
                    raise AssertionError("budget guard read a hidden future answer/cost")
                return records(["x"], [2])[0]
        d = S.decide(S.replay_actions(Traces(), 4), S.Policy("three-votes", 7, min_votes=3))
        self.assertEqual((d.status, d.reason, d.consumed_cost), ("abstained", "budget_guard", 4))
        self.assertEqual(touched, [0, 1])

    def test_long_refused_action_is_not_skipped_for_cheaper_future(self):
        calls = []
        def run(i):
            calls.append(i)
            return S.Observation(str(i), "x", "x", 1)
        actions = [S.Action("first", 1, lambda: run(0)),
                   S.Action("too-long", 10, lambda: run(1)),
                   S.Action("cheap-later", 1, lambda: run(2))]
        d = S.decide(actions, S.Policy("strict", 5, min_votes=2))
        self.assertEqual(d.reason, "budget_guard")
        self.assertEqual(calls, [0])

    def test_no_runtime_labels_and_posthoc_judgment_does_not_change_answer(self):
        self.assertEqual(list(inspect.signature(S.decide).parameters), ["actions", "policy"])
        def decide():
            return S.decide(S.replay_actions(records(["a", "a", "b"]), 1), S.Policy("p", 3))
        d = decide()
        good = S.report({"heldout": d}, {"heldout": True})
        bad = S.report({"heldout": d}, {"heldout": False})
        self.assertEqual(decide(), d)
        self.assertEqual((good["conditional_risk"], bad["conditional_risk"]), (0, 1))

    def test_replay_cannot_read_poisoned_gold_fields(self):
        label_reads = []
        class RuntimeRecord(dict):
            def __getitem__(self, key):
                if key in ("gold", "correctness", "label"):
                    label_reads.append(key)
                    raise AssertionError("runtime read an evaluation label")
                return super().__getitem__(key)
            def get(self, key, default=None):
                return self[key] if key in self else default
        traces = [RuntimeRecord(answer_key="x", answer="x", consumed_cost=1,
                                gold="poison", correctness="poison", label="poison") for _ in range(2)]
        d = S.decide(S.replay_actions(traces, 1), S.Policy("p", 2))
        self.assertEqual((d.status, d.answer), ("accepted", "x"))
        self.assertEqual(label_reads, [])

    def test_invalid_observations_cost_money_without_votes(self):
        rs = records([None, "a", "a"], [2, 2, 2])
        rs[0]["status"] = "invalid"
        d = S.decide(S.replay_actions(rs, 2), S.Policy("p", 6))
        self.assertEqual((d.status, d.valid_observations, d.support, d.consumed_cost), ("accepted", 2, 2, 6))

    def test_failure_charged_reserved_cost_and_overrun_rejected(self):
        def failed():
            raise RuntimeError("provider failure")
        d = S.decide([S.Action("failed", 7, failed)], S.Policy("p", 7))
        self.assertEqual((d.status, d.consumed_cost), ("abstained", 7))
        with self.assertRaisesRegex(ValueError, "contract"):
            S.decide([S.Action("over", 3, lambda: S.Observation("e", "a", "a", 4))], S.Policy("p", 4))

    def test_duplicate_evidence_rejected(self):
        actions = [S.Action(str(i), 1, lambda: S.Observation("same", "a", "a", 1)) for i in range(2)]
        with self.assertRaisesRegex(ValueError, "duplicate evidence"):
            S.decide(actions, S.Policy("p", 4))

    def test_zero_budget_never_starts_actions_and_zero_coverage_is_not_zero_risk(self):
        def actions():
            raise AssertionError("zero budget advanced action stream")
            yield
        d = S.decide(actions(), S.Policy("zero", 0))
        row = S.report({"x": d}, {"x": None})
        self.assertEqual((row["accepted"], row["coverage"], row["total_cost"]), (0, 0, 0))
        self.assertIsNone(row["conditional_risk"])
        self.assertEqual(S.binomial_upper(0, 0, 0.05), 1)

    def test_exact_binomial_inversion_and_monotonicity(self):
        self.assertAlmostEqual(S.binomial_upper(0, 10, 0.05), 1 - 0.05 ** 0.1, places=12)
        upper = S.binomial_upper(2, 20, 0.01)
        cdf = sum(math.comb(20, i) * upper ** i * (1 - upper) ** (20 - i) for i in range(3))
        self.assertAlmostEqual(cdf, 0.01, places=10)
        self.assertGreater(S.binomial_upper(3, 20, 0.01), upper)
        self.assertGreater(upper, S.binomial_upper(2, 20, 0.05))
        self.assertEqual(S.binomial_upper(20, 20, 0.05), 1)

    def calibration(self):
        policies = [S.Policy("loose", 3, min_votes=2), S.Policy("strict", 3, min_votes=3)]
        decisions, correctness = {}, {}
        for policy in policies:
            decisions[policy.policy_id] = {
                f"cal:{i}": S.decide(S.replay_actions(records(["a", "a"]), 1, f"e:{i}"), policy)
                for i in range(80)}
            correctness[policy.policy_id] = {i: True if d.status == "accepted" else None
                                             for i, d in decisions[policy.policy_id].items()}
        return policies, decisions, correctness

    def test_calibration_selects_frozen_family_with_simultaneous_bound(self):
        p, d, c = self.calibration()
        result = S.calibrate(p, d, c, evaluation_ids=["test:1"], training_ids=["train:1"])
        self.assertEqual(result["selected_policy_id"], "loose")
        self.assertEqual(result["campaign_status"], "exploratory")
        self.assertFalse(result["future_risk_guarantee_established"])
        self.assertAlmostEqual(result["rows"]["loose"]["conditional_risk_upper"],
                               S.binomial_upper(0, 80, 0.05 / 2))
        self.assertFalse(result["rows"]["strict"]["feasible"])
        self.assertIsNone(S.calibrate(p, d, c, evaluation_ids=["test:1"], risk_limit=0)["selected_policy_id"])

    def test_disjoint_ids_enforced_all_three_ways(self):
        p, d, c = self.calibration()
        for evaluation, training in ((["cal:0"], []), (["test"], ["cal:0"]), (["test"], ["test"])):
            with self.assertRaisesRegex(ValueError, "disjoint"):
                S.calibrate(p, d, c, evaluation_ids=evaluation, training_ids=training)

    def test_population_identity_not_just_count_and_family_complete(self):
        p, d, c = self.calibration()
        old = d["strict"].pop("cal:0")
        d["strict"]["different:0"] = old
        c["strict"]["different:0"] = c["strict"].pop("cal:0")
        with self.assertRaisesRegex(ValueError, "populations differ"):
            S.calibrate(p, d, c, evaluation_ids=["test"])
        p, d, c = self.calibration()
        del d["strict"]
        with self.assertRaisesRegex(ValueError, "entire predeclared"):
            S.calibrate(p, d, c, evaluation_ids=["test"])

    def test_family_digest_binds_contract_not_just_names(self):
        p = [S.Policy("p", 4)]
        self.assertNotEqual(S.family_digest(p), S.family_digest([replace(p[0], budget=5)]))
        with self.assertRaisesRegex(ValueError, "cost units"):
            S.family_digest(p + [S.Policy("other", 4, cost_unit="checker_calls")])
        with self.assertRaises(ValueError):
            S.population_digest(["a", "a"])

    def test_predeclared_family_matches_contract(self):
        contract = json.loads((Path(__file__).parents[1] / "tasks" / "SELECTIVE_POLICY_CONTRACT.json").read_text())
        grid = contract["predeclared_family"]
        family = S.predeclared_family()
        self.assertEqual(len(family), grid["family_size"])
        self.assertEqual(len({p.policy_id for p in family}), grid["family_size"])
        for field in ("budget", "min_votes", "min_share"):
            self.assertEqual({getattr(p, field) for p in family}, set(grid[field]))
        for field in ("min_margin", "max_actions", "cost_unit"):
            self.assertEqual({getattr(p, field) for p in family}, {grid[field]})

    def test_same_policy_name_cannot_hide_changed_thresholds(self):
        policies, decisions, correctness = self.calibration()
        policies[0] = replace(policies[0], min_votes=3)
        with self.assertRaisesRegex(ValueError, "policy contract"):
            S.calibrate(policies, decisions, correctness, evaluation_ids=["test"])
        mixed = {"a": decisions["loose"]["cal:0"], "b": decisions["strict"]["cal:0"]}
        with self.assertRaisesRegex(ValueError, "mixed policy"):
            S.report(mixed, {"a": True, "b": None})


if __name__ == "__main__":
    unittest.main()
