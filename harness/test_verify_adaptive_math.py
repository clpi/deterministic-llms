"""Adversarial self-rehashed receipts must fail the independent adaptive audit."""
import copy
import unittest
from unittest.mock import patch

import adaptive_math as A
import selective_math as M
import verify_adaptive_math as V
from test_adaptive_math import calibration


class ExactComparison:
    def equivalent(self, left, right):
        return left == right


def fixture(no_early_stop=False):
    row = {"index": 0, "methods": {}, "conf": {}}
    for channel in A.CHANNELS:
        row["methods"][channel + "-8"] = {"answers": ["a"] * 8, "paths": [[1] * 10 for _ in range(8)]}
        row["conf"][channel + "-8"] = [{**{name: 0.0 for name in A.FEATURES[:-1]}, "mean": 1.0} for _ in range(8)]
    policy, fit = A.family()[0], calibration()
    actions = A.replay_actions(row["methods"], row["conf"], M.example_id(0), ExactComparison())
    if no_early_stop:
        with patch.object(A, "winner_certificate", return_value=None):
            decision = A.decide(actions, policy, fit)
    else:
        decision = A.decide(actions, policy, fit)
    decision["calibration_sha256"] = A.HISTORICAL_FIT_SHA256
    decision["sha256"] = A.digest({k: v for k, v in decision.items() if k != "sha256"})
    return {"identity": M.example_id(0), "decision": decision}, row, policy, fit


def rehash(record):
    previous = None
    for event in record["decision"]["events"]:
        event["previous_sha256"] = previous
        event["sha256"] = A.digest({k: v for k, v in event.items() if k != "sha256"})
        previous = event["sha256"]
    d = record["decision"]
    d["last_event_sha256"] = previous
    d["sha256"] = A.digest({k: v for k, v in d.items() if k != "sha256"})


class AuditTests(unittest.TestCase):
    def audit(self, record, row, policy, fit):
        return V.audit_decision(record, row, policy, fit, ExactComparison())

    def test_valid_receipt_passes(self):
        self.assertEqual(self.audit(*fixture()), 0.0)

    def test_winner_reason_without_certificate_rejected(self):
        args = list(fixture())
        args[0]["decision"]["certificate"] = None
        rehash(args[0])
        with self.assertRaises(ValueError):
            self.audit(*args)

    def test_inference_after_mandatory_early_stop_rejected(self):
        with self.assertRaisesRegex(ValueError, "mandatory terminal"):
            self.audit(*fixture(no_early_stop=True))

    def test_rehashed_false_cost_and_missing_reservation_rejected(self):
        for mutate in (lambda d: d.update(consumed_cost=d["consumed_cost"] + 1),
                       lambda d: d["events"][0].update(reserved_total_before_callback=0)):
            args = list(fixture())
            mutate(args[0]["decision"])
            rehash(args[0])
            with self.assertRaises(ValueError):
                self.audit(*args)

    def test_rehashed_unbounded_vote_and_future_key_rejected(self):
        for name, value in (("vote", 3.0), ("answer_key", "future:answer"), ("evidence_id", "duplicated:other")):
            args = list(fixture())
            args[0]["decision"]["events"][0][name] = value
            rehash(args[0])
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.audit(*args)

    def test_modified_fixed_policy_rejected(self):
        args = list(fixture())
        args[0]["decision"]["policy_sha256"] = A.digest({"budget": 9999})
        rehash(args[0])
        with self.assertRaisesRegex(ValueError, "frozen policy"):
            self.audit(*args)

    def test_rehashed_wrong_terminal_reason_rejected(self):
        args = list(fixture())
        args[0]["decision"].update(reason="budget_guard", certificate=None)
        rehash(args[0])
        with self.assertRaisesRegex(ValueError, "terminal reason"):
            self.audit(*args)


if __name__ == "__main__":
    unittest.main()
