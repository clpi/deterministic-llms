"""Historical-source separation cannot conceal current scientific changes."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import verify_hf_reviewed_cut as W


class ReviewedCutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real_root = Path(W.__file__).resolve().parents[1]
        cls.manifest, cls.descriptor, cls.sources, cls.original = W.load_reviewed(cls.real_root)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hf-review-control-", dir=self.real_root.parent)
        self.root = Path(self.temp.name) / "checkout"
        self.root.mkdir()
        names = set(self.manifest["files"]) | {W.MANIFEST_PATH, W.DESCRIPTOR_PATH, W.SNAPSHOT_PATH}
        for name in names:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(self.real_root / name, target)

    def tearDown(self):
        self.temp.cleanup()

    def replace(self, name, raw):
        """Break a fixture hardlink before tampering; never alter the real cut."""
        target = self.root / name
        staging = target.with_name(target.name + ".test-replacement")
        staging.write_bytes(raw)
        staging.replace(target)

    def write_snapshot(self, value, descriptor):
        raw = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
        self.replace(W.SNAPSHOT_PATH, raw)
        descriptor["snapshot"].update(bytes=len(raw), sha256=W.sha256(raw))

    def test_mutable_current_document_changes_are_only_historical_view(self):
        content = b"Current architecture documentation deliberately differs.\n"
        self.replace("README.md", content)
        _, _, _, original = W.load_reviewed(self.root)
        with self.assertRaisesRegex(ValueError, "evidence bytes differ"):
            original.verify()
        result = W.verify(root=self.root)
        self.assertTrue(result["verified"])
        self.assertEqual(result["original_verification"]["files"], 469)
        self.assertEqual(result["current_scientific_closure"]["files"], 117)
        self.assertEqual((self.root / "README.md").read_bytes(), content)
        self.assertFalse(result["original_verification"]["scientific_controls_passed"])

    def test_source_snapshot_tamper_is_rejected(self):
        self.replace(W.SNAPSHOT_PATH, (self.root / W.SNAPSHOT_PATH).read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "reviewed-cut bytes differ"):
            W.verify(root=self.root)

    def test_self_consistent_snapshot_hash_cannot_change_an_original_member(self):
        descriptor = deepcopy(self.descriptor)
        snapshot = json.loads((self.root / W.SNAPSHOT_PATH).read_bytes())
        snapshot["files"]["README.md"] += "\nAltered historical content.\n"
        self.write_snapshot(snapshot, descriptor)
        # Exercise member validation beneath the outer sealed-descriptor check.
        with self.assertRaisesRegex(ValueError, "reviewed-cut bytes differ: README.md"):
            W._snapshot(self.root, descriptor, self.manifest)

    def test_missing_inventory_rejected_even_with_recomputed_snapshot_metadata(self):
        descriptor = deepcopy(self.descriptor)
        snapshot = json.loads((self.root / W.SNAPSHOT_PATH).read_bytes())
        removed = descriptor["snapshot"]["members"].pop("README.md")
        del snapshot["files"]["README.md"]
        descriptor["snapshot"]["member_count"] -= 1
        descriptor["snapshot"]["source_bytes"] -= removed["bytes"]
        self.write_snapshot(snapshot, descriptor)
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            W._snapshot(self.root, descriptor, self.manifest)

    def test_evidence_cannot_be_added_to_historical_source_inventory(self):
        descriptor = deepcopy(self.descriptor)
        snapshot = json.loads((self.root / W.SNAPSHOT_PATH).read_bytes())
        name = "out/value/hf-completion/VALIDATION.json"
        snapshot["files"][name] = (self.root / name).read_text()
        descriptor["snapshot"]["members"][name] = self.manifest["files"][name]
        descriptor["snapshot"]["member_count"] += 1
        descriptor["snapshot"]["source_bytes"] += self.manifest["files"][name]["bytes"]
        self.write_snapshot(snapshot, descriptor)
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            W._snapshot(self.root, descriptor, self.manifest)

    def test_current_scientific_sources_and_contracts_checked_before_staging(self):
        for name in ("harness/frozen_cascade.py", "harness/pareto_policy.py", "tasks/HYBRID_CASCADE_CONTRACT.json"):
            with self.subTest(path=name):
                original = (self.root / name).read_bytes()
                self.replace(name, original + b"\n")
                with patch.object(W, "historical_view", side_effect=AssertionError("staging must not start")):
                    with self.assertRaisesRegex(ValueError, "evidence bytes differ"):
                        W.verify(root=self.root)
                self.replace(name, original)

    def test_current_scientific_data_tamper_rejected_before_staging(self):
        name = "out/value/math-gpu-cascade/REPORT.json"
        self.replace(name, (self.root / name).read_bytes() + b" ")
        with patch.object(W, "historical_view", side_effect=AssertionError("staging must not start")):
            with self.assertRaisesRegex(ValueError, "evidence bytes differ"):
                W.verify(root=self.root)

    def test_non_source_files_outside_required_closure_still_checked_current(self):
        name = "out/value/hf/README.md"
        self.assertNotIn(name, self.original._required_records())
        self.replace(name, b"This non-source manifest file must never be overlaid.\n")
        with self.assertRaisesRegex(ValueError, "unchanged original HF verifier rejected"):
            W.verify(root=self.root)

    def test_missing_current_data_has_no_git_or_archive_fallback(self):
        (self.root / "out/value/hf-completion/VALIDATION.json").unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            W.verify(root=self.root)

    def test_changed_original_manifest_or_verifier_cannot_be_executed(self):
        for name, message in ((W.MANIFEST_PATH, "original HF manifest changed"),
                              (W.VERIFIER_PATH, "original HF verifier changed"),
                              (W.DESCRIPTOR_PATH, "reviewed source descriptor changed")):
            with self.subTest(path=name):
                raw = (self.root / name).read_bytes()
                self.replace(name, b"raise RuntimeError('altered verifier must not execute')\n")
                with self.assertRaisesRegex(ValueError, message):
                    W.verify(root=self.root)
                self.replace(name, raw)

    def test_symlink_to_matching_current_scientific_source_rejected(self):
        name = "harness/frozen_cascade.py"
        (self.root / name).unlink()
        (self.root / name).symlink_to(self.real_root / name)
        with self.assertRaisesRegex(ValueError, "symlink"):
            W.verify(root=self.root)

    def test_historical_sources_are_regular_and_evidence_uses_current_inodes(self):
        with W.historical_view(self.root, self.manifest, self.sources) as view:
            source = view / "README.md"
            evidence_name = "out/value/math-gpu-cascade/REPORT.json"
            self.assertFalse(source.is_symlink())
            self.assertEqual(source.read_bytes(), self.sources["README.md"])
            self.assertNotEqual(source.stat().st_ino, (self.root / "README.md").stat().st_ino)
            self.assertEqual((view / evidence_name).stat().st_ino, (self.root / evidence_name).stat().st_ino)

    def test_audit_isolated_from_parent_cached_modules_and_pythonpath(self):
        poison = types.ModuleType("frozen_cascade")
        poison.FrozenCascade = lambda *a, **k: (_ for _ in ()).throw(AssertionError("host module reused"))
        with patch.dict(sys.modules, {"frozen_cascade": poison}), patch.dict(os.environ, {"PYTHONPATH": "/nonexistent-host-injection"}):
            result = W.verify(root=self.root, audit=True)
        original = result["original_verification"]
        self.assertIn("frozen_cascade", original)
        self.assertIn("paired_analysis", original)
        self.assertFalse(original["mathematical_judgments_independently_regraded"])
        self.assertEqual(result["new_model_calls"], 0)
        self.assertEqual(result["network_calls"], 0)


if __name__ == "__main__":
    unittest.main()
