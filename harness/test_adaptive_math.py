"""CPU-only adversarial tests for the reconstructed frozen adaptive runtime."""
from collections import Counter
from dataclasses import asdict
import itertools
import unittest
from unittest.mock import patch

import adaptive_math as A
import selective_policy as S
import verify_adaptive_math as V


def calibration():
    models = {channel: A.fit_channel([]) for channel in A.CHANNELS}
    value = {"channels": models}
    value["sha256"] = A.digest(value)
    return value


def actions(answers, *, cost=10, calls=None, fail=False):
    result = {channel: [] for channel in A.CHANNELS}
    for channel in A.CHANNELS:
        for i, answer in enumerate(answers.get(channel, [])):
            identity = f"x:{channel}:{i}"
            def callback(identity=identity, answer=answer):
                if calls is not None:
                    calls.append(identity)
                if fail:
                    raise RuntimeError("synthetic callback failure")
                values = {name: 0.0 for name in A.FEATURES}
                values.update(mean=1.0, tokens_over_512=cost / 512)
                return A.Observation(identity, answer, answer, cost, "ok" if answer is not None else "invalid", values)
            result[channel].append(S.Action(identity, 512, callback))
    return result


class AdaptiveTests(unittest.TestCase):
    def test_exact_frozen_family_and_historical_policy_hashes(self):
        self.assertEqual(len(A.family()), 12)
        self.assertEqual(len(A.controls()), 12)
        self.assertEqual(A.digest(asdict(A.family()[0])), "d163c4ecda147ece19659836f12fc4a4d84a7e1bf0525aeeec94b1d828a5017a")
        self.assertEqual(A.digest(asdict(A.controls()[0])), "e5606c37ce4d0223fc3563ea1820310f7a4ce094e359319aec4f28dc106e10a4")
        self.assertEqual(A.frozen_contract()["evaluation"]["deployment_selection"], None)

    def test_cannot_peek_before_worst_case_reservation(self):
        called = []
        d = A.decide(actions({"cot": ["a"]}, calls=called), A.Policy("guard", 511, "interleave", "confidence"), calibration())
        self.assertEqual(called, [])
        self.assertEqual(d["reason"], "budget_guard")
        self.assertEqual(d["consumed_cost"], 0)

    def test_success_refunds_actual_tokens_and_failures_charge_entire_bound(self):
        called = []
        d = A.decide(actions({"cot": ["a"], "pal": ["b"]}, calls=called),
                     A.Policy("refund", 522, "interleave", "confidence"), calibration())
        self.assertEqual(len(called), 2)
        self.assertEqual(d["consumed_cost"], 20)
        self.assertEqual([e["reserved_total_before_callback"] for e in d["events"]], [512, 522])
        d = A.decide(actions({"cot": ["a", "b"]}, fail=True), A.Policy("failure", 512, "cot_only", "confidence"), calibration())
        self.assertEqual(d["consumed_cost"], 512)
        self.assertEqual(d["action_count"], 1)
        self.assertEqual(d["status"], "abstained")

    def test_all_nonpositive_votes_abstain_and_unseen_key_is_a_rival(self):
        fit = calibration()
        for model in fit["channels"].values():
            model["coefficients"][0] = -2
        fit["sha256"] = A.digest({k: v for k, v in fit.items() if k != "sha256"})
        d = A.decide(actions({"cot": ["a"]}), A.Policy("negative", 512, "cot_only", "signed"), fit)
        self.assertEqual(d["status"], "abstained")
        self.assertIsNone(A.winner_certificate({"a": 1, "b": -100}, 1))
        self.assertIsNone(A.winner_certificate({"a": 2, "b": -100}, 1))

    def test_winner_certificate_survives_all_discrete_adversarial_continuations(self):
        starting = {"a": 5.5, "b": 1.0}
        certificate = A.winner_certificate(starting, 2)
        self.assertIsNotNone(certificate)
        for sequence in itertools.product(list(itertools.product(("a", "b", "unseen"), (-2.0, 0.0, 2.0))), repeat=2):
            scores = dict(starting)
            for key, vote in sequence:
                scores[key] = scores.get(key, 0.0) + vote
            self.assertEqual(A.winner(scores), "a")
        self.assertFalse(certificate["correctness_certified"])

    def test_guard_priority_and_earliest_stop(self):
        p = A.Policy("p", 10000, "interleave", "confidence")
        counts, costs, scores = {"cot": 8, "pal": 8}, {"cot": 80, "pal": 80}, {"a": 100.0}
        self.assertEqual(V.terminal_guard(p, counts, costs, scores)[0], "action_limit")
        p = A.Policy("p", 10000, "cot_only", "confidence")
        counts = {"cot": 8, "pal": 0}
        self.assertEqual(V.terminal_guard(p, counts, costs, scores)[0], "actions_exhausted")
        d = A.decide(actions({"cot": ["a"] * 8, "pal": ["a"] * 8}), A.Policy("stop", 4096, "interleave", "confidence"), calibration())
        self.assertEqual(d["reason"], "winner_invariant")
        self.assertEqual(d["action_count"], 11)
        self.assertEqual(d["certificate"]["remaining_observations"], 5)

    def test_logistic_degenerate_fallbacks_and_clipping(self):
        zero = {name: 0.0 for name in A.FEATURES}
        empty = A.fit_channel([])
        same = A.fit_channel([(zero, True)] * 3)
        self.assertEqual(empty["fallback"], "empty")
        self.assertEqual(same["fallback"], "constant_class")
        self.assertEqual(same["prior"], .8)
        self.assertEqual(A.transform({name: 1e100 for name in A.FEATURES}, empty)[1:9], [5.0] * 8)
        fit = calibration()
        fit["channels"]["cot"]["coefficients"][0] = 100.0
        self.assertEqual(A.weight(zero, "cot", "signed", fit), 2.0)
        self.assertEqual(A.weight({"mean": None}, "cot", "confidence", fit), .25)

    def test_fitting_never_accesses_odd_evaluation_gold(self):
        class Poisoned(dict):
            def __getitem__(self, key):
                if key == "gold":
                    raise AssertionError("evaluation label accessed")
                return super().__getitem__(key)
        rows = []
        for i in range(500):
            value = {"index": i, "gold": "42", "methods": {c + "-8": {"answers": [None] * 8} for c in A.CHANNELS}}
            rows.append(Poisoned(value) if i % 2 else value)
        result = A.fit_dev(rows)
        self.assertEqual(result["channels"]["cot"]["count"], 0)
        self.assertEqual(len(result["training_ids"]), 250)

    def test_replay_adapter_does_not_read_future_answers_features_or_costs(self):
        class Poisoned(dict):
            def __getitem__(self, key):
                raise AssertionError("future trace accessed")
        contracts = A.replay_actions(Poisoned(), Poisoned(), "q")
        d = A.decide(contracts, A.Policy("guard", 511, "information", "signed"), calibration())
        self.assertEqual(d["action_count"], 0)

    def test_information_route_uses_only_completed_channel_statistics(self):
        p = A.Policy("route", 4096, "information", "confidence")
        counts, costs = {"cot": 1, "pal": 1}, {"cot": 500, "pal": 10}
        votes = {"cot": Counter(a=1), "pal": Counter(a=1)}
        self.assertEqual(A.choose_channel(p, counts, costs, votes, {"a": 2}, {"cot": 8, "pal": 8}), "pal")
        self.assertEqual(V.choose(p, counts, costs, {"cot": 1, "pal": 1}, votes, {"a": 2}), "pal")


if __name__ == "__main__":
    unittest.main()
