import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import public_qwen35_replay as R


class Exact:
    def equivalent(self, left, right):
        return left == right


class ExactJudge:
    def __init__(self, labels):
        self.labels = labels

    def correct(self, identity, answer):
        return None if answer is None else answer == self.labels[identity]


class PrefixTrap:
    def __init__(self, values, allowed):
        self.values, self.allowed, self.reads = values, allowed, []

    def __getitem__(self, index):
        if index >= self.allowed:
            raise AssertionError("hidden future read")
        self.reads.append(index)
        return self.values[index]


def fixture():
    result = []
    for i in range(6):
        answers = ["0", "1", "1", "1"] + ["1"] * 28 if i % 3 == 0 else ["1"] * 32
        result.append({"index": i, "source_id": str(i), "example_id": "fixture:" + str(i),
                       "problem_sha256": R.P.digest("problem" + str(i)), "category": "fixture",
                       "responses": ["solution \\boxed{" + a + "}" for a in answers], "finishes": ["stop"] * 32})
    return result


class PublicReplayTest(unittest.TestCase):
    def test_complete_contract_family_and_separate_cost_unit(self):
        c = R.contract()
        self.assertEqual(len(c["family"]), 37)
        self.assertEqual([sum(p["kind"] == k for p in c["family"]) for k in ("fixed_majority", "selective", "abstain")], [6,30,1])
        self.assertFalse(c["cost"]["exact_per_response_generated_tokens_available"])
        for definition in c["family"]:
            policy = R.execution_policy(definition)
            if policy:
                self.assertEqual(policy.cost_unit, "completed_draws")

    def test_lazy_acceptance_does_not_read_future_response_or_finish(self):
        definition = next(d for d in R.contract()["family"] if d["id"] == "selective-b8-v2-s2_3")
        responses = PrefixTrap(["\\boxed{2}"] * 32, 2)
        finishes = PrefixTrap(["stop"] * 32, 2)
        result = R.predict(responses, finishes, "x", 0, definition, Exact())
        self.assertEqual(result["completed_draws"], 2)
        self.assertEqual(result["answer"], "2")
        self.assertEqual(responses.reads, [0,1]); self.assertEqual(finishes.reads, [0,1])

    def test_fixed_prefix_uses_shared_guard_and_stable_tie(self):
        definition = next(d for d in R.contract()["family"] if d["id"] == "majority-2")
        responses = PrefixTrap(["\\boxed{7}", "\\boxed{8}"] + ["\\boxed{8}"] * 30, 2)
        finishes = PrefixTrap(["stop"] * 32, 2)
        result = R.predict(responses, finishes, "x", 0, definition, Exact())
        self.assertEqual(result["answer"], "7")
        self.assertEqual(result["runtime"]["consumed_cost"], 2)
        self.assertEqual(result["runtime"]["status"], "abstained")

    def test_abstain_never_touches_observations(self):
        definition = R.contract()["family"][-1]
        result = R.predict(PrefixTrap([], 0), PrefixTrap([], 0), "x", 0, definition, Exact())
        self.assertEqual(result["observations"], [])
        self.assertEqual(result["completed_draws"], 0)

    def test_truncation_empty_boxes_and_malformed_inputs(self):
        definition = R.contract()["family"][0]
        for response, finish in (("\\boxed{1}", "length"), ("\\boxed{}", "stop"), ("no answer", "stop")):
            result = R.predict([response], [finish], "x", 0, definition, Exact())
            self.assertEqual(result["status"], "abstained")
            self.assertEqual(result["completed_draws"], 1)
        with self.assertRaises(R.S.ContractViolation):
            R.predict(["\\boxed{1}"], ["invented"], "x", 0, definition, Exact())

    def test_frozen_prediction_and_label_partition_order(self):
        problems = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "result"
            calls = []
            def labels(identities):
                self.assertTrue((out / R.A.DESCRIPTOR).exists())
                self.assertEqual(R.A.verify(out)["records"], 37 * len(problems))
                if calls:
                    self.assertTrue((out / "SELECTION.json").exists())
                    self.assertTrue(all(int(i.rsplit(":",1)[1]) % 2 for i in identities))
                else:
                    self.assertFalse((out / "SELECTION.json").exists())
                    self.assertTrue(all(int(i.rsplit(":",1)[1]) % 2 == 0 for i in identities))
                calls.append(list(identities)); return {i:"1" for i in identities}
            with patch.object(R.M, "MathJudge", ExactJudge):
                report = R.analyze(problems, labels, out, source_metadata={"fixture":True}, comparison_factory=Exact)
            self.assertEqual(len(calls), 2)
            self.assertTrue(report["search_complete"])
            self.assertEqual(R.audit(out)["decisions"], 222)

    def test_evaluation_label_perturbation_cannot_change_selection_or_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary)/str(j) for j in (0,1)]
            for j, out in enumerate(paths):
                def labels(identities, change=j):
                    return {i:("changed" if change and int(i.rsplit(":",1)[1]) % 2 else "1") for i in identities}
                with patch.object(R.M, "MathJudge", ExactJudge):
                    R.analyze(fixture(), labels, out, source_metadata={"fixture":True}, comparison_factory=Exact)
            self.assertEqual((paths[0]/"SELECTION.json").read_bytes(), (paths[1]/"SELECTION.json").read_bytes())
            self.assertEqual(R.A.load_descriptor(paths[0]), R.A.load_descriptor(paths[1]))
            self.assertNotEqual((paths[0]/"EVALUATION_JUDGMENTS.json").read_bytes(), (paths[1]/"EVALUATION_JUDGMENTS.json").read_bytes())

    def test_independent_audit_does_not_trust_solver_or_producer_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)/"r"
            with patch.object(R.M, "MathJudge", ExactJudge):
                R.analyze(fixture(), lambda ids:{i:"1" for i in ids}, out, source_metadata={}, comparison_factory=Exact)
            with patch.object(R, "predict", side_effect=AssertionError("producer used")), patch.object(R, "score", side_effect=AssertionError("producer used")), patch.object(R.P, "solve", side_effect=AssertionError("solver used")), patch.object(R.P, "choose", side_effect=AssertionError("selector used")):
                self.assertTrue(R.audit(out)["verified"])

    def test_rehashed_metric_and_choice_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)/"r"
            with patch.object(R.M, "MathJudge", ExactJudge):
                R.analyze(fixture(), lambda ids:{i:"1" for i in ids}, out, source_metadata={}, comparison_factory=Exact)
            report = json.loads((out/"REPORT.json").read_text())
            report["evaluation"]["majority-1"]["correct"] += 1
            R.P._write(out/"REPORT.json", report); R.seal(out, R.source_hashes())
            with self.assertRaises(ValueError): R.audit(out)

    def test_wrong_input_hash_rejected_before_parquet_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"fake.parquet"; path.write_bytes(b"bad")
            with self.assertRaises(ValueError): R.load_problems(path, path)

    def test_rehashed_missing_runtime_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)/"r"
            with patch.object(R.M, "MathJudge", ExactJudge):
                R.analyze(fixture(), lambda ids:{i:"1" for i in ids}, out, source_metadata={}, comparison_factory=Exact)
            rows = [json.loads(line) for line in R.A.iter_lines(out)]
            self.assertEqual(rows[0]["policy_id"], "majority-1")
            rows[0]["runtime"] = None
            R.A.write_records(rows, out); R.seal(out, R.source_hashes())
            with self.assertRaisesRegex(ValueError, "missing or unexpected shared runtime receipt"):
                R.audit(out)


if __name__ == "__main__":
    unittest.main()
