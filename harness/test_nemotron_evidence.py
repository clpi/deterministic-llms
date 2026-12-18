"""Offline bundle boundaries, exact round trips and source isolation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import nemotron_evidence as E


class EvidenceTests(unittest.TestCase):
    def test_exact_binary_members_deterministic_archive_and_fresh_destination(self):
        members = {"worker/RAW.jsonl": b'{"answer":"42"}\n', "source/file.py": b"print('preserved')\n",
                   "inputs/data.bin": bytes(range(256)) * 50}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = E.pack(members, root / "a")
            second = E.pack(members, root / "b")
            self.assertEqual(first, second)
            E.unpack(root / "a", root / "restored")
            for name, raw in members.items():
                self.assertEqual((root / "restored" / name).read_bytes(), raw)
            with self.assertRaisesRegex(ValueError, "new extraction"):
                E.unpack(root / "a", root / "restored")

    def test_archive_part_tampering_fails_before_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            descriptor = E.pack({"worker/raw": b"immutable"}, root / "bundle")
            part = root / "bundle" / descriptor["parts"][0]["name"]
            data = bytearray(part.read_bytes()); data[-1] ^= 1; part.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "part digest"):
                E.unpack(root / "bundle", root / "restored")
            self.assertFalse((root / "restored").exists())

    def test_unsafe_member_and_missing_declared_content_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("../escape", "/absolute", "a/../b", "a//b"):
                with self.assertRaisesRegex(ValueError, "unsafe"):
                    E.pack({name: b"bad"}, root / "bad")
            E.pack({"worker/raw": b"immutable"}, root / "bundle")
            p = root / "bundle" / "BUNDLE.json"
            descriptor = json.loads(p.read_text())
            descriptor["members"]["worker/missing"] = {"bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}
            p.write_text(json.dumps(descriptor))
            with self.assertRaisesRegex(ValueError, "omitted"):
                E.unpack(root / "bundle", root / "restored")

    def test_grader_uses_snapshot_and_refuses_changed_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot, worker = root / "source", root / "worker"
            (snapshot / "harness").mkdir(parents=True); worker.mkdir()
            # A tiny stand-in tests process/source isolation, not mathematical accuracy.
            code = ("import json,pathlib\n"
                    "def grade(worker,dataset):\n"
                    " pathlib.Path(worker,'SCORE.json').write_text(json.dumps({'standin_only':True}))\n")
            path = snapshot / "harness/nemotron_eval.py"
            path.write_text(code)
            (worker / "SOURCE.json").write_text(json.dumps({"files": {"harness/nemotron_eval.py": hashlib.sha256(code.encode()).hexdigest()}}))
            score, _ = E.grade_snapshot(snapshot, worker, root / "unused")
            self.assertEqual(score, {"standin_only": True})
            path.write_text(code + "raise AssertionError('modified')\n")
            with self.assertRaisesRegex(ValueError, "immutable grader snapshot"):
                E.grade_snapshot(snapshot, worker, root / "unused")


if __name__ == "__main__":
    unittest.main()
