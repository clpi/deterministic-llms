"""Actual small cascade analyses exercise the frozen runtime bridge."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cascade_analysis as C
import frozen_cascade as F
import hybrid_solver as H
import selective_policy as S


class ExactComparison:
    def equivalent(self, left, right):
        return left == right


class ExactJudge:
    def __init__(self, labels):
        self.labels = labels
    def correct(self, identity, answer):
        return answer == self.labels[identity]


def analyze(path, *, partial=False, infeasible=False):
    metadata = [{"index": i, "unique_id": "q" + str(i), "subject": "A" if i < 2 else "B"}
                for i in range(4)]
    small = {i: {side + "-8": {"answers": ["right" if i < 2 else "wrong"] * 8,
                               "paths": [[1] * 100 for _ in range(8)]}
                 for side in ("cot", "pal")} for i in range(4)}
    strong = {i: {"answer": "right", "generated_tokens": 1 if infeasible else 1000} for i in range(4)}
    return C.analyze(small, strong, metadata, lambda split, ids: {i: "right" for i in ids}, path,
                     provenance={"fixture": True}, comparison_factory=ExactComparison,
                     judge_factory=ExactJudge, max_expansions=38 if partial else None)


class FrozenCascadeTests(unittest.TestCase):
    def test_loaded_route_executes_exact_selected_policy_without_disk_reads(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            analyze(path)
            frozen = F.FrozenCascade(path, C.QUERY_IDS[0])
            selected = json.loads((path / "SELECTION.json").read_text())["queries"][C.QUERY_IDS[0]]
            self.assertEqual({s: frozen.policy_for(s).policy_id for s in ("A", "B")}, selected["route"])
            small_calls, strong_calls = [], []
            def actions():
                for i in range(16):
                    def callback(i=i):
                        small_calls.append(i)
                        return S.Observation("small:" + str(i), "right", "right", 100)
                    yield S.Action("small:" + str(i), 512, callback)
            strong = S.Action("strong", 8192, lambda: (strong_calls.append(1), S.Observation("strong", "right", "right", 1000))[1])
            with patch.object(F.P, "file_digest", side_effect=AssertionError("prediction read disk")), \
                    patch.object(F.C, "audit", side_effect=AssertionError("prediction re-audited")):
                cheap = frozen.decide("A", actions(), strong)
                expensive = frozen.decide("B", iter(()), strong)
            self.assertEqual(cheap["decision"]["origin"], "small")
            self.assertEqual((len(small_calls), cheap["decision"]["consumed_cost"]), (2, 200))
            self.assertEqual((strong_calls, expensive["decision"]["consumed_cost"]), ([1], 1000))
            self.assertEqual(cheap["selection"]["selection_sha256"], C.P.file_digest(path / "SELECTION.json"))
            self.assertEqual(cheap["budget"], frozen.policy_for("A").budget)
            self.assertEqual(cheap["decision"]["policy_sha256"], H.digest(cheap["policy"]))
            invalid = [S.Action("invalid:" + str(i), 512,
                       lambda i=i: S.Observation("invalid:" + str(i), None, None, 512, "invalid"))
                       for i in range(2)]
            fallback = frozen.decide("A", invalid, strong)
            self.assertEqual((fallback["decision"]["origin"], fallback["decision"]["small_consumed_cost"],
                              fallback["decision"]["strong_consumed_cost"]), ("strong", 1024, 1000))
            self.assertEqual(fallback["decision"]["consumed_cost"], 2024)
            self.assertLessEqual(fallback["decision"]["consumed_cost"], fallback["budget"])
            identity = frozen.identity
            identity["per_question_budget_by_subject"]["A"] = -1
            self.assertGreaterEqual(frozen.identity["per_question_budget_by_subject"]["A"], 0)

    def test_unknown_subject_query_and_changed_action_bounds_fail_before_execution(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d); analyze(path)
            frozen = F.FrozenCascade(path, C.QUERY_IDS[0])
            callback = Mock(return_value=S.Observation("e", "x", "x", 1))
            with self.assertRaisesRegex(ValueError, "unknown subject"):
                frozen.decide("unseen", [], S.Action("s", 8192, callback))
            with self.assertRaisesRegex(ValueError, "predeclared"):
                F.FrozenCascade(path, "test-best")
            with self.assertRaisesRegex(ValueError, "8192-token"):
                frozen.decide("B", [], S.Action("s", 1000, callback))
            with self.assertRaisesRegex(ValueError, "512-token"):
                frozen.decide("A", [S.Action("small", 100, callback)], S.Action("s", 8192, callback))
            callback.assert_not_called()

    def test_partial_and_infeasible_queries_do_not_get_a_fallback_policy(self):
        with tempfile.TemporaryDirectory() as d:
            partial, impossible = Path(d) / "partial", Path(d) / "infeasible"
            analyze(partial, partial=True)
            with self.assertRaisesRegex(ValueError, "partial"):
                F.FrozenCascade(partial, C.QUERY_IDS[0])
            analyze(impossible, infeasible=True)
            with self.assertRaisesRegex(ValueError, "infeasible"):
                F.FrozenCascade(impossible, C.QUERY_IDS[1])

    def test_disk_tampering_cannot_change_loaded_route_and_is_rejected_on_recheck(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d); analyze(path)
            frozen = F.FrozenCascade(path, C.QUERY_IDS[0])
            original = frozen.policy_for("A")
            selection = path / "SELECTION.json"
            changed = json.loads(selection.read_text())
            changed["queries"][C.QUERY_IDS[0]]["route"]["A"] = "strong_only"
            selection.write_text(json.dumps(changed))
            self.assertEqual(frozen.policy_for("A"), original)
            with self.assertRaisesRegex(ValueError, "changed"):
                frozen.verify_current()
            with self.assertRaises(ValueError):
                frozen.reload()
            # Rehashing the manifest cannot turn a TEST-driven edit into a
            # valid frozen DEV optimum; the complete auditor recomputes it.
            manifest = json.loads((path / "MANIFEST.json").read_text())
            manifest["outputs"]["SELECTION.json"] = C.P.file_digest(selection)
            (path / "MANIFEST.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                F.FrozenCascade(path, C.QUERY_IDS[0])

    def test_manifest_omission_and_archive_mutation_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d); analyze(path)
            manifest_path = path / "MANIFEST.json"
            original = manifest_path.read_bytes()
            manifest = json.loads(original)
            del manifest["outputs"]["CERTIFICATE.json"]
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "complete output"):
                F.FrozenCascade(path, C.QUERY_IDS[0])
            manifest_path.write_bytes(original)
            frozen = F.FrozenCascade(path, C.QUERY_IDS[0])
            archive = next(path.glob("decisions.jsonl.xz.part-*"))
            archive.write_bytes(archive.read_bytes() + b"tampered")
            with self.assertRaisesRegex(ValueError, "changed"):
                frozen.verify_current()


if __name__ == "__main__":
    unittest.main()
