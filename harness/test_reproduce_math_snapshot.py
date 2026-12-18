"""Offline archive controls for the exact historical MATH source snapshot."""
import copy
import gzip
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

import reproduce_math_snapshot as R


def repack(entries):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in entries:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mode = 0o444
            tar.addfile(member, io.BytesIO(data))
    return raw.getvalue(), gzip.compress(raw.getvalue(), mtime=0)


class SnapshotControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt, cls.manifest, cls.sources, cls.evidence = R.read_snapshot()

    def altered(self, entries, expected):
        expanded, packed = repack(entries)
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            for name, data in self.evidence.items():
                (bundle / name).write_bytes(data)
            receipt = copy.deepcopy(self.receipt)
            # Grant new outer archive hashes. The retained source allowlist
            # and original individual source hashes must still reject it.
            receipt["archive"].update(sha256=R.digest(packed), compressed_bytes=len(packed),
                                      tar_bytes=len(expanded), source_bytes=sum(len(v) for _, v in entries))
            receipt["source_files"] = len(entries)
            (bundle / R.ARCHIVE).write_bytes(packed)
            (bundle / "snapshot-receipt.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(R.SnapshotError, expected):
                R.read_snapshot(bundle)

    def test_exact_historical_source_set(self):
        self.assertEqual(set(self.sources), set(self.manifest["scorer_sources"]))
        self.assertEqual(len(self.sources), 12)

    def test_changed_source_with_new_archive_digest(self):
        entries = list(self.sources.items())
        name, data = entries[0]
        entries[0] = (name, data + b"\n# altered scoring semantics\n")
        self.altered(entries, "snapshot source hash mismatch")

    def test_traversal_member(self):
        self.altered(list(self.sources.items()) + [("../value_math.py", b"bad")], "unexpected snapshot member")

    def test_duplicate_member(self):
        entries = list(self.sources.items())
        self.altered(entries + entries[:1], "duplicate snapshot member")

    def test_missing_member(self):
        self.altered(list(self.sources.items())[1:], "snapshot source set differs")

    def test_corrupt_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            for name in ("manifest.json", "snapshot-receipt.json", R.ARCHIVE):
                shutil.copyfile(R.BUNDLE / name, bundle / name)
            packed = bytearray((bundle / R.ARCHIVE).read_bytes())
            packed[-1] ^= 1
            (bundle / R.ARCHIVE).write_bytes(packed)
            with self.assertRaisesRegex(R.SnapshotError, "snapshot archive hash mismatch"):
                R.read_snapshot(bundle)

    def test_verify_only_ignores_current_reproducer(self):
        with tempfile.TemporaryDirectory() as tmp:
            foreign = Path(tmp)
            (foreign / "harness").mkdir()
            launcher = foreign / "harness" / "reproduce_math_snapshot.py"
            shutil.copyfile(Path(R.__file__), launcher)
            (foreign / "harness" / "reproduce_math_primary.py").write_text(
                "raise AssertionError('current reproduction program was imported')\n")
            result = subprocess.run([sys.executable, str(launcher), "--bundle", str(R.BUNDLE), "--verify-only"],
                                    cwd=foreign, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('"raw_verified": true', result.stdout)
            self.assertIn('"snapshot_imports_verified": true', result.stdout)


if __name__ == "__main__":
    unittest.main()
