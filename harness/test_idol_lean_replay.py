"""Executable correspondence controls for the original Lean replay format."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import resource
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import idol_lean_replay as L
import idol_native as N
import idol_prlm_verify as V
from test_idol_prlm_verify import fixture


class ReplayFormatTests(unittest.TestCase):
    def test_variable_vocabulary_header_and_signed_feature_encoding(self):
        encoded = L.encode_step([10, -2, 3], [2, 5], [-2, -5], [(0, 0, -2), (1, 1, -1)], 0, 0)
        self.assertEqual(struct.unpack_from("<II", encoded), (3, 2))
        self.assertEqual(struct.unpack_from("<3i", encoded, 8), (10, -2, 3))
        self.assertEqual(struct.unpack_from("<4i", encoded, 20), (2, 5, -2, -5))
        self.assertEqual(struct.unpack_from("<I", encoded, 36), (2,))
        self.assertEqual(struct.unpack_from("<6i", encoded, 40), (0, 0, -2, 1, 1, -1))
        self.assertEqual(struct.unpack_from("<2i", encoded, 64), (0, 0))

    def test_sparse_axes_use_the_original_prefix_and_bounded_repetition_window(self):
        self.assertEqual(L.sparse_features([0, 1, 0, 1], 4), [(0, 0, -2), (0, 1, -1), (1, 0, -2)])
        self.assertEqual(L.sparse_features([0, 1, 0, 1], 4, 1), [(0, 1, -1), (1, 0, -1)])
        self.assertEqual(L.sparse_features([], 4), [])

    def test_invalid_format_cannot_escape_into_the_lean_decoder(self):
        examples = [
            ([], [0], [0], [], 0, 0),
            ([1], [0], [], [], 0, 0),
            ([1], [True], [0], [], 0, 0),
            ([2 ** 31], [0], [0], [], 0, 0),
            ([1], [0], [0], [(1, 0, 1)], 0, 0),
            ([1], [0], [0], [(0, 1, 1)], 0, 0),
            ([1], [0], [0], [(0, 0, 1), (0, 0, 1)], 0, 0),
            ([1], [0], [0], [], -1, 0),
        ]
        for args in examples:
            with self.subTest(args=args), self.assertRaises(ValueError):
                L.encode_step(*args)


class ReplayExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selector = N.Selector()
        cls.lean = L.REPOSITORY / "lean" / ".lake" / "build" / "bin" / "prlm"
        if not cls.lean.is_file():
            raise unittest.SkipTest("build the existing Lean executable with lake build prlm")

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="idol-lean-test-", dir="/tmp")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.bundle = self.root / "bundle"
        self.rows = fixture(self.bundle)

    def test_real_idol_and_lean_agree_on_original_and_changed_weights(self):
        limits = resource.getrlimit(resource.RLIMIT_STACK)
        report = L.replay(self.bundle, self.root / "replay", selector=self.selector)
        self.assertTrue(report["verified"])
        self.assertEqual(report["steps"], 4)
        for name in ("steps", "agree", "agreeRe", "reEqRec", "sparseEq"):
            self.assertEqual(report["lean_tally"][name], 4)
        self.assertEqual(report["lean_tally"]["changed"], 4)
        self.assertEqual(report["model_forward_calls"], 0)
        self.assertFalse(report["compiler_refinement_established"])
        self.assertFalse(report["whole_sequence_reweighting_established"])
        records = json.loads((self.root / "replay" / "steps.json").read_text())
        self.assertEqual(records[0]["weights"], [0, 0])
        self.assertEqual(records[0]["alternate_weights"], [32, 256])
        self.assertEqual(records[2]["weights"], [2, 5])
        self.assertEqual(records[2]["delta"], [-2, -5])
        self.assertEqual(report["replay_sha256"], L.file_hash(self.root / "replay" / "steps.bin"))
        self.assertEqual(resource.getrlimit(resource.RLIMIT_STACK), limits)
        expected = L.LEAN_STACK_BYTES if limits[1] == resource.RLIM_INFINITY else min(L.LEAN_STACK_BYTES, limits[1])
        self.assertEqual(report["lean_child_stack"]["effective_soft_bytes"], expected)
        self.assertFalse(report["lean_child_stack"]["hard_limit_changed"])

    def test_real_qwen_vocabulary_replays_without_changing_caller_stack(self):
        # Actual Qwen3 vocabulary size overflowed the checker's default 8 MiB
        # stack even though the original tiny test fixtures succeeded.
        vocabulary = 151936
        base = np.zeros(vocabulary, dtype=np.int64)
        base[0], base[1] = 100, 90
        features = np.zeros((vocabulary, 2), dtype=np.int64)
        features[0, 0] = -1
        original = self.selector.select(base, features, np.array([0, 0], dtype=np.int64))
        alternate = self.selector.select(base, features, np.array([32, 256], dtype=np.int64))
        self.assertEqual((original["token"], alternate["token"]), (0, 1))
        source = self.root / "qwen-vocabulary.bin"
        source.write_bytes(L.encode_step(base.tolist(), [0, 0], [32, 256], [(0, 0, -1)], 0, 1))
        limits = resource.getrlimit(resource.RLIMIT_STACK)
        completed, budget = L.run_checker(self.lean, source, timeout=60)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        tally = L.check_output(completed.stdout, [{"original": original, "alternate": alternate}])
        self.assertEqual(tally["changed"], 1)
        self.assertEqual(tally["sparseEq"], 1)
        self.assertEqual(resource.getrlimit(resource.RLIMIT_STACK), limits)
        self.assertEqual(budget["inherited_hard_bytes"], None if limits[1] == resource.RLIM_INFINITY else limits[1])

    def test_lean_itself_rejects_deliberately_wrong_native_pick(self):
        source = self.root / "wrong.bin"
        source.write_bytes(L.encode_step([10, 9, 8], [0, 0], [0, 0], [], 1, 0))
        completed = subprocess.run([str(self.lean), "decide", str(source), "-v"],
                                   capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 1)
        self.assertIn("pick 0 harness 1", completed.stdout)

    def test_hash_only_steps_do_not_become_lean_replay_evidence(self):
        for row in self.rows:
            if row["native"] is None:
                continue
            path = self.bundle / row["native"]["trace_path"]
            trace = V.json_lines(path)
            trace[1].pop("raw_base_path")
            path.write_text("".join(json.dumps(item) + "\n" for item in trace))
            row["native"]["trace_sha256"] = L.file_hash(path)
            row["native"]["audit_steps"] = [0]
        (self.bundle / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        # This fixture's dev default requires both first steps. The bridge must
        # inherit the independent verifier's refusal of missing raw evidence.
        with self.assertRaisesRegex(ValueError, "audit steps are missing"):
            L.export_replay(self.bundle, self.root / "replay", selector=self.selector)

    def test_changed_trace_after_initial_verification_is_rejected(self):
        original = L.V.verify
        def change_after(*args, **kwargs):
            result = original(*args, **kwargs)
            row = next(row for row in self.rows if row["native"] is not None)
            path = self.bundle / row["native"]["trace_path"]
            path.write_bytes(path.read_bytes() + b"\n")
            return result
        with patch.object(L.V, "verify", side_effect=change_after):
            with self.assertRaisesRegex(ValueError, "trace changed during replay export"):
                L.export_replay(self.bundle, self.root / "replay", selector=self.selector)

    def test_every_lean_margin_is_checked_even_if_tallies_and_picks_agree(self):
        report = L.replay(self.bundle, self.root / "replay", selector=self.selector)
        steps = json.loads((self.root / "replay" / "steps.json").read_text())
        stdout = (self.root / "replay" / "lean.stdout.txt").read_text()
        self.assertEqual(L.check_output(stdout, steps), report["lean_tally"])
        with self.assertRaisesRegex(ValueError, "margin or uniqueness"):
            L.check_output(stdout.replace("margin 1", "margin 2", 1), steps)
        with self.assertRaisesRegex(ValueError, "every replay step"):
            L.check_output("\n".join(stdout.splitlines()[1:]), steps)


if __name__ == "__main__":
    unittest.main()
