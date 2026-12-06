"""Adversarial controls for lazy escalation and combined resource accounting."""
import unittest
from unittest.mock import Mock

import hybrid_solver as H
import selective_policy as S


def action(name, answer, cost, bound=10, evidence=None):
    run = Mock(return_value=S.Observation(evidence or name, answer, answer, cost,
                                         "ok" if answer is not None else "invalid"))
    return S.Action(name, bound, run)


class HybridTests(unittest.TestCase):
    def small(self, budget=20):
        return S.Policy("small", budget, max_actions=2, min_votes=2, min_share="1")

    def test_acceptance_never_executes_or_inspects_fallback(self):
        cheap = [action("a", "yes", 3), action("b", "yes", 4)]
        strong = action("strong", "no", 12, 30)
        result = H.decide(cheap, strong, H.HybridPolicy("p", "cascade", 50, self.small()))
        self.assertEqual((result["answer"], result["consumed_cost"], result["origin"]), ("yes", 7, "small"))
        strong.execute.assert_not_called()

    def test_escalation_uses_actual_remaining_budget(self):
        cheap = [action("a", "x", 8), action("b", "y", 6)]
        strong = action("strong", "z", 19, 30)
        result = H.decide(cheap, strong, H.HybridPolicy("p", "cascade", 50, self.small()))
        self.assertEqual((result["answer"], result["small_consumed_cost"], result["strong_consumed_cost"]), ("z", 14, 19))
        self.assertEqual(result["consumed_cost"], 33)

    def test_protects_fallback_before_any_small_callback(self):
        cheap = [action("a", "x", 10), action("b", "y", 10)]
        strong = action("strong", "z", 30, 30)
        result = H.decide(cheap, strong, H.HybridPolicy("p", "cascade", 35, self.small()))
        for a in cheap:
            a.execute.assert_not_called()
        self.assertEqual(result["consumed_cost"], 30)

    def test_no_reservation_mode_refuses_unaffordable_fallback(self):
        cheap = [action("a", "x", 10), action("b", "y", 10)]
        strong = action("strong", "z", 30, 30)
        result = H.decide(cheap, strong, H.HybridPolicy("p", "cascade", 35, self.small(), False))
        strong.execute.assert_not_called()
        self.assertEqual((result["status"], result["reason"], result["consumed_cost"]), ("abstained", "fallback_budget_guard", 20))

    def test_failure_charges_entire_fallback_bound(self):
        fail = Mock(side_effect=RuntimeError("backend unavailable"))
        result = H.decide([], S.Action("strong", 30, fail), H.HybridPolicy("p", "strong_only", 30))
        self.assertEqual((result["status"], result["consumed_cost"]), ("abstained", 30))

    def test_action_overrun_invalidates_result(self):
        with self.assertRaises(ValueError):
            H.decide([], action("strong", "z", 31, 30), H.HybridPolicy("p", "strong_only", 30))

    def test_combined_duplicate_evidence_rejected(self):
        with self.assertRaises(ValueError):
            H.decide([action("small", "x", 2)], action("strong", "z", 5, 30, "small"),
                     H.HybridPolicy("p", "cascade", 50, self.small()))

    def test_unaffordable_reservation_fails_before_callbacks(self):
        strong = action("strong", "z", 1, 30)
        with self.assertRaises(ValueError):
            H.decide([], strong, H.HybridPolicy("p", "strong_only", 29))
        strong.execute.assert_not_called()

    def test_unused_stage_inventory_is_lazy(self):
        def forbidden():
            raise AssertionError("read unused inventory")
            yield
        result = H.decide(forbidden(), action("strong", "z", 5), H.HybridPolicy("p", "strong_only", 10))
        self.assertEqual(result["answer"], "z")
        self.assertEqual(H.decide(forbidden(), None, H.HybridPolicy("p", "abstain", 0))["consumed_cost"], 0)

    def test_nonmath_units_reuse_identical_runtime(self):
        policy = S.Policy("api", 20, max_actions=2, min_votes=2, min_share="1", cost_unit="microcents")
        result = H.decide([action("cache", "response", 1)], action("remote", "response", 7, 30),
                          H.HybridPolicy("p", "cascade", 50, policy, cost_unit="microcents"))
        self.assertEqual((result["consumed_cost"], result["cost_unit"]), (8, "microcents"))

    def test_exact_family_and_caps(self):
        policies = H.family()
        self.assertEqual(len(policies), 38)
        self.assertEqual(len({p.policy_id for p in policies}), 38)
        self.assertEqual(max(p.budget for p in policies), 12288)


if __name__ == "__main__":
    unittest.main()
