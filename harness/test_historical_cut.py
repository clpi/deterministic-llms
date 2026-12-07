"""Frozen evidence may not be silently updated to match new implementation."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import verify_historical_cut as H


class HistoricalCutTests(unittest.TestCase):
    def test_only_implementation_is_allowed_to_evolve(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "out/run/result.json"
            output.parent.mkdir(parents=True)
            output.write_bytes(b"evidence")
            identity = {"bytes": 8, "sha256": hashlib.sha256(b"evidence").hexdigest()}
            manifest = {"files": {"out/run/result.json": identity,
                                  "harness/changed.py": {"bytes": 1, "sha256": "old"}}}
            self.assertEqual(H.verify_present_evidence(root, manifest), {"files": 1, "bytes": 8})
            output.write_bytes(b"altered!")
            with self.assertRaises(ValueError):
                H.verify_present_evidence(root, manifest)
            output.unlink()
            with self.assertRaises(ValueError):
                H.verify_present_evidence(root, manifest)
            target = root / "target"
            target.write_bytes(b"evidence")
            output.symlink_to(target)
            with self.assertRaises(ValueError):
                H.verify_present_evidence(root, manifest)

    def test_experiment_contracts_are_frozen_too(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                H.verify_present_evidence(Path(directory), {"files": {
                    "tasks/contract.json": {"bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}}})

    def test_unsafe_and_empty_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for manifest in ({"files": {}}, {"files": {"../escape": {}}},
                             {"files": {"/out/escape": {}}}):
                with self.assertRaises(ValueError):
                    H.verify_present_evidence(Path(directory), manifest)


if __name__ == "__main__":
    unittest.main()
