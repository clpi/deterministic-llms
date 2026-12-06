"""Receipt integrity, safe extraction, bounded expansion, and budget invariants."""
import base64
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import tarfile
import tempfile
import unittest

import hf_receipts as H


class Receipts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "nested").mkdir()
        (self.source / "nested" / "résults.json").write_bytes(b'{"result": 42}\n')
        (self.source / "empty").write_bytes(b"")

    def tearDown(self):
        self.temp.cleanup()

    def encoded(self, **kwargs):
        stream = io.StringIO()
        manifest = H.emit_artifact(self.source, stream=stream, **kwargs)
        return manifest, stream.getvalue()

    def decode(self, text, **kwargs):
        return H.decode_artifact(io.StringIO(text), self.root / "decoded", **kwargs)

    def test_round_trip_deterministic_and_repeated(self):
        first, text = self.encoded(repeat=2)
        other, again = self.encoded(repeat=2)
        self.assertEqual(text, again)
        self.assertEqual(first, other)
        self.assertLessEqual(len(text.splitlines()), H.MAX_LINES)
        self.assertEqual(self.decode("ordinary log\n" + text + "job complete\n"), first)
        for file in first["files"]:
            p = file["path"]
            self.assertEqual((self.source / p).read_bytes(), (self.root / "decoded" / p).read_bytes())

    def test_saved_structured_tool_result(self):
        manifest, text = self.encoded()
        wrapped = {"structuredContent": {"outcome": {"kind": "logs", "lines": text.splitlines()}}}
        self.assertEqual(self.decode(json.dumps(wrapped)), manifest)

    @staticmethod
    def provider_wrap(text):
        return [line[i:i + H.PROVIDER_LINE_BYTES] for line in text.splitlines()
                for i in range(0, len(line), H.PROVIDER_LINE_BYTES)]

    def test_actual_provider_wrapping_of_payload_manifest_and_job_end(self):
        (self.source / "payload").write_bytes(random.Random(42).randbytes(130000))
        for i in range(160):
            (self.source / f"evidence-{i:04d}.json").write_text("{}")
        manifest, text = self.encoded(chunk_bytes=48 * 1024)
        self.assertGreater(len(text.splitlines()[0]), H.PROVIDER_LINE_BYTES)
        text += "PRLM_JOB_END " + json.dumps({"padding": "x" * 20000}) + "\n"
        physical = self.provider_wrap(text)
        self.assertGreater(len(physical), len(text.splitlines()))
        wrapped = {"structuredContent": {"outcome": {"lines": physical}}}
        self.assertEqual(self.decode(json.dumps(wrapped)), manifest)
        self.assertEqual((self.root / "decoded" / "payload").read_bytes(), (self.source / "payload").read_bytes())

    def test_wrapped_payload_missing_or_tampered_continuation_rejected(self):
        (self.source / "payload").write_bytes(random.Random(42).randbytes(130000))
        _, text = self.encoded(chunk_bytes=48 * 1024)
        lines = self.provider_wrap(text)
        first_chunk = next(i for i, line in enumerate(lines) if line.startswith(H.CHUNK))
        for changed in (lines[:first_chunk + 1] + lines[first_chunk + 2:],
                        lines[:first_chunk + 1] + ["!" + lines[first_chunk + 1][1:]] + lines[first_chunk + 2:],
                        lines[:first_chunk + 2]):
            with self.assertRaises(H.ReceiptError):
                self.decode(json.dumps(changed))
            self.assertFalse((self.root / "decoded").exists())

    def test_wrapped_manifest_truncation_and_bound_rejected(self):
        for i in range(160):
            (self.source / f"evidence-{i:04d}.json").write_text("{}")
        _, text = self.encoded()
        lines = self.provider_wrap(text)
        del lines[1]
        with self.assertRaisesRegex(H.ReceiptError, "manifest"):
            self.decode(json.dumps(lines))
        malicious = [H.BEGIN + " " * (H.PROVIDER_LINE_BYTES - len(H.BEGIN))]
        malicious += [" " * H.PROVIDER_LINE_BYTES] * (H.MAX_MANIFEST_BYTES // H.PROVIDER_LINE_BYTES)
        with self.assertRaisesRegex(H.ReceiptError, "byte limit"):
            self.decode(json.dumps(malicious))

    def test_retention_counts_physical_fragments_before_emitting(self):
        (self.source / "payload").write_bytes(random.Random(42).randbytes(130000))
        _, large = self.encoded(chunk_bytes=48 * 1024)
        self.assertGreater(len(self.provider_wrap(large)), len(large.splitlines()))
        stream = io.StringIO()
        with self.assertRaisesRegex(H.ReceiptError, "fit retained"):
            H.emit_artifact(self.source, stream=stream, chunk_bytes=48 * 1024, max_lines=len(large.splitlines()))
        self.assertEqual(stream.getvalue(), "")
        _, safe = self.encoded()
        self.assertTrue(all(len(line) < H.PROVIDER_LINE_BYTES for line in safe.splitlines()))
        worst_lines = math.ceil(H.MAX_EMIT_COMPRESSED_BYTES / H.CHUNK_BYTES)
        worst_lines += math.ceil(H.MAX_MANIFEST_BYTES / H.PROVIDER_LINE_BYTES) + 1
        self.assertLessEqual(worst_lines, H.MAX_LINES)

    def test_partial_final_repetition_preserves_previous_complete(self):
        manifest, text = self.encoded()
        self.assertEqual(self.decode(text + text.splitlines()[0] + "\n"), manifest)

    def test_partial_only_rejected(self):
        _, text = self.encoded()
        with self.assertRaisesRegex(H.ReceiptError, "no complete"):
            self.decode("\n".join(text.splitlines()[:-1]))
        self.assertFalse((self.root / "decoded").exists())

    def test_duplicate_chunk_rejected(self):
        _, text = self.encoded()
        lines = text.splitlines()
        lines.insert(2, lines[1])
        with self.assertRaisesRegex(H.ReceiptError, "duplicate"):
            self.decode("\n".join(lines))

    def test_corrupt_chunk_rejected(self):
        _, text = self.encoded()
        lines = text.splitlines()
        fields = lines[1].split(" ")
        fields[-1] = ("A" if fields[-1][0] != "A" else "B") + fields[-1][1:]
        lines[1] = " ".join(fields)
        with self.assertRaisesRegex(H.ReceiptError, "digest"):
            self.decode("\n".join(lines))

    def test_manifest_duplicate_and_traversal_rejected(self):
        for path in ("../outside", "/outside", "a/../outside", "a\\outside", "./inside"):
            manifest, text = self.encoded()
            manifest["files"][0]["path"] = path
            lines = text.splitlines()
            lines[0] = H.BEGIN + json.dumps(manifest)
            with self.assertRaises(H.ReceiptError):
                self.decode("\n".join(lines))
        manifest, text = self.encoded()
        manifest["files"].append(dict(manifest["files"][0]))
        with self.assertRaisesRegex(H.ReceiptError, "duplicate"):
            self.decode(H.BEGIN + json.dumps(manifest) + "\n" + "\n".join(text.splitlines()[1:]))

    def test_encode_rejects_symlink_and_duplicate_file(self):
        with self.assertRaisesRegex(H.ReceiptError, "duplicate"):
            self.encoded(files=["empty", "empty"])
        (self.source / "link").symlink_to(self.root / "outside")
        with self.assertRaisesRegex(H.ReceiptError, "symbolic"):
            self.encoded()

    def test_limits_applied_before_outputs(self):
        with self.assertRaisesRegex(H.ReceiptError, "uncompressed"):
            self.encoded(max_bytes=1)
        stream = io.StringIO()
        with self.assertRaisesRegex(H.ReceiptError, "fit retained"):
            H.emit_artifact(self.source, stream=stream, max_lines=3, chunk_bytes=1)
        self.assertEqual(stream.getvalue(), "")
        _, text = self.encoded()
        with self.assertRaisesRegex(H.ReceiptError, "uncompressed"):
            self.decode(text, max_bytes=1)
        with self.assertRaisesRegex(H.ReceiptError, "log input"):
            self.decode(text, max_log_bytes=5)

    def hostile(self, names, *, symlink=False, extra=None):
        entries = []
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w") as tar:
            for name in names:
                info = tarfile.TarInfo(name)
                if symlink:
                    info.type, info.linkname = tarfile.SYMTYPE, "../../outside"
                else:
                    info.size = 1
                tar.addfile(info, None if symlink else io.BytesIO(b"x"))
                entries.append({"path": name, "size": 0 if symlink else 1,
                                "sha256": hashlib.sha256(b"" if symlink else b"x").hexdigest()})
        raw = out.getvalue() + (extra or b"")
        payload = gzip.compress(raw, mtime=0)
        digest = hashlib.sha256(payload).hexdigest()
        unique_entries = list({e["path"]: e for e in entries}.values())
        m = {"protocol": H.PROTOCOL, "id": digest, "encoding": "tar+gzip+base64", "chunks": 1,
             "compressed_bytes": len(payload), "uncompressed_bytes": sum(e["size"] for e in unique_entries),
             "files": unique_entries}
        return (H.BEGIN + json.dumps(m) + "\n" + H.CHUNK + digest + " 0/1 "
                + base64.b64encode(payload).decode() + "\n" + H.END + digest + "\n")

    def test_archive_symlinks_and_duplicate_members_rejected(self):
        with self.assertRaisesRegex(H.ReceiptError, "non-regular"):
            self.decode(self.hostile(["link"], symlink=True))
        with self.assertRaisesRegex(H.ReceiptError, "duplicate"):
            self.decode(self.hostile(["same", "same"]))
        self.assertFalse((self.root / "decoded").exists())
        self.assertEqual(list(self.root.glob(".hf-receipt-*")), [])

    def test_decompression_bomb_is_bounded(self):
        with self.assertRaisesRegex(H.ReceiptError, "decompressed archive"):
            self.decode(self.hostile(["a"], extra=b"\x00" * (2 * 1024 * 1024)), max_bytes=1)
        self.assertFalse((self.root / "decoded").exists())

    def test_existing_destination_is_untouched(self):
        existing = self.root / "decoded"
        existing.mkdir()
        (existing / "keep").write_text("unchanged")
        _, text = self.encoded()
        with self.assertRaisesRegex(H.ReceiptError, "already exists"):
            self.decode(text)
        self.assertEqual((existing / "keep").read_text(), "unchanged")


class Budget(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "budget.json"
        self.budget = H.BudgetLedger(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_rate_rounding_and_duration(self):
        self.assertEqual(H.cost_ceiling("2.50", "5h"), Decimal("12.50"))
        self.assertEqual(H.cost_ceiling("2.50", "61s"), Decimal("0.09"))
        self.assertEqual(H.cost_ceiling("0.01", "1s"), Decimal("0.01"))
        self.assertEqual(H.timeout_seconds("1.5h"), 5400)
        self.assertEqual(H.timeout_seconds("0.1s"), 1)
        for bad in (0, -1, True, "NaN", "0h", "1d"):
            with self.assertRaises(ValueError):
                H.timeout_seconds(bad)

    def test_cap_and_idempotent_job_binding(self):
        first = self.budget.reserve("main", "2.50", "5h")
        self.assertEqual(first, self.budget.reserve("main", "2.5", 18000))
        self.budget.bind("main", "job-1")
        self.budget.bind("main", "job-1")
        self.budget.reserve("retry", "2.50", "5h")
        self.assertEqual(self.budget.status()["remaining_usd"], "5.00")
        with self.assertRaisesRegex(ValueError, "cap"):
            self.budget.reserve("over", "2.50", "3h")
        with self.assertRaisesRegex(ValueError, "already"):
            self.budget.bind("retry", "job-1")
        with self.assertRaisesRegex(ValueError, "different"):
            self.budget.reserve("main", "2.50", "6h")
        self.assertEqual(self.budget.status()["committed_usd"], "25.00")

    def test_actual_bound_and_immutable_settlement(self):
        self.budget.reserve("main", "2.50", "5h", job_id="job-1")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.budget.settle("main", "12.51")
        self.assertEqual(self.budget.status()["remaining_usd"], "17.50")
        self.budget.settle("main", "1.25")
        self.budget.settle("main", "1.25")
        with self.assertRaisesRegex(ValueError, "rewritten"):
            self.budget.settle("main", "0.00")
        self.assertEqual(self.budget.status()["remaining_usd"], "28.75")
        self.budget.reserve("main", "2.50", "5h", job_id="job-1")
        self.assertEqual(self.budget.status()["committed_usd"], "1.25")

    def test_invalid_money_and_cap_rejected(self):
        for bad in ("NaN", "Infinity", "-1", 2.5, True):
            with self.assertRaises(ValueError):
                self.budget.reserve("bad", bad, "1h")
        for cap in ("31", "0", "-1", "NaN"):
            with self.assertRaises(ValueError):
                H.BudgetLedger(self.path, cap)
        self.budget.reserve("ok", "1", "1h")
        with self.assertRaisesRegex(ValueError, "cap mismatch"):
            H.BudgetLedger(self.path, "20").status()

    def test_concurrent_reservations_cannot_overspend(self):
        def attempt(i):
            try:
                H.BudgetLedger(self.path).reserve(f"job-{i}", "4", "1h")
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(attempt, range(12)))
        self.assertEqual(sum(results), 7)
        self.assertEqual(self.budget.status()["committed_usd"], "28.00")


if __name__ == "__main__":
    unittest.main()
