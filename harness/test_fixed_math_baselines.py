import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fixed_math_baselines as F


class FixedBaselinesTest(unittest.TestCase):
    def test_predictions_have_no_gold_interface(self):
        methods, conf = {}, {}
        c = {name: 1.0 for name in F.S.CONF11}
        for side in ("cot", "pal"):
            methods[side + "-8"] = {"answers": ["2"] * 5 + ["3"] * 3,
                                     "paths": [[1, 151643, 999]] * 8}
            methods[side + "-greedy"] = {"answers": ["2"], "paths": [[1, 151643, 999]]}
            conf[side + "-8"] = [c.copy() for _ in range(8)]
        # Correctness is prohibited in prediction. Its interface accepts only
        # generated answers, token paths, and model confidence observations.
        with patch.object(F.M.Clusters, "correct", side_effect=AssertionError("gold access")):
            predictions = F.fixed_predictions(methods, conf)
        self.assertEqual(len(predictions), 15)
        self.assertEqual(predictions["F0"], {"answer": "2", "solution_tokens": 16})
        self.assertEqual(predictions["F0@16"]["solution_tokens"], 32)
        self.assertEqual(predictions["cot_greedy"]["solution_tokens"], 2)

    def test_counts_include_abstentions_without_false_correctness(self):
        rows = [{"policies": {"x": {"answer": a, "correct": c, "solution_tokens": t}}}
                for a, c, t in (("1", True, 10), ("2", False, 20), (None, False, 5))]
        result = F.summarize(rows)["x"]
        self.assertEqual((result["correct"], result["errors"], result["abstentions"]), (1, 1, 1))
        self.assertEqual(result["generated_solution_tokens"], 35)
        with self.assertRaises(ValueError):
            F.summarize([])

    def test_incomplete_or_replaced_source_is_rejected(self):
        repo = "Qwen/Qwen3-4B-Base"
        key = "math:" + repo
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.jsonl"
            path.write_text("original")
            cohort = {"generation_complete": True, "errors": [],
                      "files": {path.name: {"sha256": F.sha(path)}}}
            validation = {"cohorts": {key: cohort}}
            rows = {(repo, i): {} for i in range(100)}
            with patch.object(F.M, "rows_of", return_value=rows):
                F.validate_inputs(directory, validation, repo)
                missing = copy.deepcopy(validation)
                missing["cohorts"][key]["generation_complete"] = False
                with self.assertRaises(ValueError):
                    F.validate_inputs(directory, missing, repo)
                path.write_text("changed")
                with self.assertRaises(ValueError):
                    F.validate_inputs(directory, validation, repo)

    def test_wrong_population_rejected_even_at_same_count(self):
        repo = "Qwen/Qwen3-4B-Base"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.jsonl"
            path.write_text("x")
            validation = {"cohorts": {"math:" + repo: {"generation_complete": True, "errors": [],
                           "files": {path.name: {"sha256": F.sha(path)}}}}}
            with patch.object(F.M, "rows_of", return_value={(repo, i): {} for i in range(1, 101)}):
                with self.assertRaises(ValueError):
                    F.validate_inputs(directory, validation, repo)


if __name__ == "__main__":
    unittest.main()
