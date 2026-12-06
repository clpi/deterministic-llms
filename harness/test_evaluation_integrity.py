"""Negative controls for incomplete/conflicting evidence and cost frontiers."""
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


if __name__ == "__main__":
    unittest.main()
