"""Negative controls for gold isolation and lazy, bounded MATH trace replay."""
from dataclasses import asdict
from fractions import Fraction
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import selective_math as M
import selective_policy as S


class ToyComparison:
    def equivalent(self, first, second):
        return Fraction(first) == Fraction(second)


class GuardedTrace:
    def __init__(self, name, first, reads):
        self.name, self.first, self.reads = name, first, reads

    def __getitem__(self, index):
        self.reads.append((self.name, index))
        if index != 0:
            raise AssertionError("future trace was read")
        return self.first


class SelectiveMathTests(unittest.TestCase):
    def methods(self, reads, first_cost=100):
        return {side + "-8": {"answers": GuardedTrace(side + "-answer", "1/2" if side == "cot" else "0.5", reads),
                              "paths": GuardedTrace(side + "-path", [1] * first_cost, reads)} for side in ("cot", "pal")}

    def test_incremental_equivalence_stops_without_reading_future_traces(self):
        reads = []
        policy = S.Policy("test", budget=1024, max_actions=16, min_votes=2, min_share="1")
        decision = M.decision(self.methods(reads), "fixture", policy, ToyComparison())
        self.assertEqual(decision.status, "accepted")
        self.assertEqual(decision.answer, "1/2")
        self.assertEqual(decision.consumed_cost, 200)
        self.assertEqual(reads, [("cot-answer", 0), ("cot-path", 0), ("pal-answer", 0), ("pal-path", 0)])

    def test_fixed_generation_bound_is_not_the_future_realized_length(self):
        reads = []
        methods = self.methods(reads, first_cost=1)
        generator = M.actions(methods, "fixture", ToyComparison())
        self.assertEqual(next(generator).worst_case_cost, 512)
        self.assertEqual(reads, [])
        # Both actual paths cost one token. Only one can run because the second
        # still requires the predeclared 512-token reservation, not a peek at 1.
        decision = M.decision(methods, "fixture", S.Policy("test", 512, min_votes=2), ToyComparison())
        self.assertEqual(decision.status, "abstained")
        self.assertEqual(decision.reason, "budget_guard")
        self.assertEqual(decision.consumed_cost, 1)
        self.assertEqual(reads, [("cot-answer", 0), ("cot-path", 0)])

    def test_only_observed_representatives_can_define_a_key(self):
        clusters = M.IncrementalKeys(ToyComparison())
        self.assertEqual(clusters.representatives, [])
        self.assertEqual(clusters.observe("1/2"), "cluster:0")
        self.assertEqual(clusters.observe("0.5"), "cluster:0")
        self.assertEqual(clusters.observe("2"), "cluster:1")
        self.assertEqual(clusters.representatives, ["1/2", "2"])

    def test_selection_is_written_before_any_evaluation_judge_receives_labels(self):
        with tempfile.TemporaryDirectory() as d:
            source, out = Path(d) / "rows.jsonl.gz", Path(d) / "result"
            rows = []
            for i in range(500):
                methods = {name: {"answers": ["1"] * n, "paths": [[1]] * n} for name, n in
                           (("cot-greedy", 1), ("pal-greedy", 1), ("cot-8", 8), ("pal-8", 8))}
                rows.append({"index": i, "repo": M.MODEL, "amendment": "VALUE_AMEND_15", "gold": "1",
                             "data_sha256": "fixture-data", "inputs": {"commit": "fixture-model"}, "methods": methods})
            with gzip.open(source, "wt") as stream:
                stream.write("".join(json.dumps(row) + "\n" for row in rows))
            stages = []
            class CheckedJudge:
                def __init__(self, labels):
                    self.labels = labels
                    residues = {int(identity.rsplit(":", 1)[1]) % 4 for identity in labels}
                    assert residues in ({1}, {3})  # training labels never reach a judge
                    stages.append(residues)
                    if residues == {3}:
                        assert (out / "SELECTION.json").exists()
                        selection = json.loads((out / "SELECTION.json").read_text())
                        assert selection["selected_policy_id"] is not None
                def correct(self, identity, answer):
                    return None if answer is None else self.labels[identity] == answer
            with patch.object(M, "MathComparison", ToyComparison), patch.object(M, "MathJudge", CheckedJudge), \
                 patch.object(M.importlib.metadata, "version", return_value="fixture"):
                report = M.run(source, out)
            self.assertEqual(stages, [{1}, {3}])
            self.assertEqual(len(report["calibration"]), 18)
            self.assertEqual(report["actual_new_model_generations"], 0)
            self.assertFalse(report["fresh_external_confirmation"])
            events = json.loads((out / "EVENTS.json").read_text())
            names = [event["event"] for event in events]
            self.assertLess(names.index("selection_frozen_before_evaluation"), names.index("evaluation_decisions_complete"))


if __name__ == "__main__":
    unittest.main()
