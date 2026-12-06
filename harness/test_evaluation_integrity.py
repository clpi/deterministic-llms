"""Negative controls for incomplete/conflicting evidence and cost frontiers."""
import copy
import json
import os
import tempfile
import unittest

import evaluation_integrity as E


class IntegrityTests(unittest.TestCase):
    def test_coverage_uses_identity_not_count(self):
        self.assertFalse(E.coverage({}, {})["complete"])
        self.assertFalse(E.coverage({"row": [1, 2]}, {"row": [0, 1]})["complete"])
        self.assertTrue(E.coverage({"row": [0, 1]}, {"row": [0, 1]})["complete"])
        self.assertFalse(E.coverage({"row": [0, 1], "unknown": []}, {"row": [0, 1]})["complete"])

    def test_conflicting_duplicate_is_not_last_writer_wins(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "row.jsonl")
            with open(p, "w") as f:
                f.write('{"index":1,"answer":2}\n' * 2)
            self.assertEqual(len(E.load_unique(d, "*.jsonl", lambda r: r["index"])), 1)
            with open(p, "a") as f:
                f.write('{"index":1,"answer":3}\n')
            with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
                E.load_unique(d, "*.jsonl", lambda r: r["index"])

    def test_resume_rejects_partial_and_wrong_model(self):
        row = {"index": 0, "repo": "model", "bench": "math", "extra": {"paths": [[]] * 8, "answers": [None] * 8},
               "conf_extra": [None] * 8, "texts16": [""] * 16}
        self.assertTrue(E.validate_phase([row], "math", "model", [0], "extra")["complete"])
        self.assertFalse(E.validate_phase([row], "math", "model", [0, 1], "extra")["complete"])
        self.assertFalse(E.validate_phase([row], "math", "different", [0], "extra")["complete"])
        self.assertFalse(E.validate_phase([row], "math", "model", [0], "extra", True)["complete"])

    def test_phase_provenance_cannot_mix_cpu_and_gpu(self):
        E.require_compatible_provenance({"inputs": {"commit": "a"}}, {"inputs": {"commit": "a"}})
        with self.assertRaisesRegex(ValueError, "incompatible phase provenance"):
            E.require_compatible_provenance({"inputs": {"commit": "a"}}, {"inputs": {"commit": "b"}})

    def test_rewards_require_finite_consistent_evidence_and_identity(self):
        row = {"index": 0, "repo": "model", "bench": "math",
               "inputs": {"repo": "model", "commit": "a" * 40, "dtype": "float32"},
               "extra": {"paths": [[]] * 8, "answers": [None] * 8}, "conf_extra": [None] * 8,
               "prm16": [0.5] * 16, "prm16_steps": [[0.25, 0.75] for _ in range(16)],
               "prm16_input_tokens": [10] * 16, "reward_source_sha256": "c" * 64,
               "prm_inputs": {"repo": "reward-model", "commit": "b" * 40, "dtype": "float32",
                              "device": "GPU", "weights_sha256": "d" * 64}}
        check = lambda r: E.validate_phase([r], "math", "model", [0], "stack", True)["complete"]
        self.assertTrue(check(row))
        for field, bad in (("prm16", [float("nan")] * 16), ("prm_inputs", {}),
                           ("prm16_steps", [[float("inf")]] * 16),
                           ("prm16_input_tokens", [-1] * 16), ("reward_source_sha256", None),
                           ("prm16", [0.75] * 16)):
            changed = copy.deepcopy(row)
            changed[field] = bad
            self.assertFalse(check(changed), field)
        other = copy.deepcopy(row)
        other["index"] = 1
        other["prm_inputs"]["commit"] = "e" * 40
        self.assertFalse(E.validate_phase([row, other], "math", "model", [0, 1], "stack", True)["complete"])

    def test_frontier_and_budget_are_separate_operations(self):
        p = {"cheap": {"problems": 10, "correct": 7, "cost": 10},
             "expensive": {"problems": 10, "correct": 9, "cost": 30},
             "dominated": {"problems": 10, "correct": 6, "cost": 20}}
        f = E.empirical_frontier(p)
        self.assertEqual(f["frontier"], ["cheap", "expensive"])
        self.assertEqual(f["dominated_by"], {"dominated": "cheap"})
        self.assertIsNone(E.choose_under_budget(p, 0.9))
        self.assertEqual(E.choose_under_budget(p, 1), "cheap")
        self.assertEqual(E.choose_under_budget(p, 3), "expensive")
        for cost in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                E.empirical_frontier({"bad": {"problems": 10, "correct": 7, "cost": cost}})

    def test_equal_counts_cannot_hide_different_populations(self):
        a = {"problems": 2, "correct": 1, "cost": 4, "population_ids": ["q1", "q2"]}
        b = {"problems": 2, "correct": 2, "cost": 5, "population_ids": ["q1", "q3"]}
        with self.assertRaisesRegex(ValueError, "different evaluation populations"):
            E.empirical_frontier({"a": a, "b": b})
        with self.assertRaisesRegex(ValueError, "mixed population identity declarations"):
            E.empirical_frontier({"a": a, "b": {k: v for k, v in b.items() if k != "population_ids"}})
        b["population_ids"] = ["q2", "q1"]
        f = E.empirical_frontier({"a": a, "b": b})
        self.assertTrue(f["population_identity_checked"])
        self.assertEqual(f["population_digest"], E.population_fingerprint(["q1", "q2"]))
        with self.assertRaisesRegex(ValueError, "IDs and digest disagree"):
            E.empirical_frontier({"a": a}, population_ids=["q1", "q2"], population_digest="0" * 64)
        with self.assertRaisesRegex(ValueError, "duplicate population identity"):
            E.empirical_frontier({"a": {"problems": 2, "correct": 1, "cost": 1}}, population_ids=["q1", "q1"])


if __name__ == "__main__":
    unittest.main()
