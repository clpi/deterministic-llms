import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import hf_checkpoint_stream as S
import hf_receipts as R


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_multipart_incompressible_payload_recovered_across_overlapping_tails(self):
        data = hashlib.shake_256(b"independent-transport-test").digest(350000)
        output = io.StringIO()
        with patch.object(S, "MAX_COMPRESSED_PART", 64 * 1024):
            emitted = S.emit_bytes(data, {"kind": "probe"}, pace_seconds=0, stream=output)
        self.assertGreater(emitted["parts"], 1)
        lines = output.getvalue().splitlines()
        split = len(lines) // 2
        frames = self.root / "frames"
        S.ingest(io.StringIO("\n".join(lines[:split + 3])), frames)
        S.ingest(io.StringIO("\n".join(lines[max(0, split - 12):])), frames)
        S.ingest(io.StringIO(output.getvalue()), frames)
        records, missing = S.logical_records(frames)
        self.assertEqual(missing, [])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0][1], data)
        self.assertEqual(len(list(frames.iterdir())), emitted["parts"])

    def phase_fixture(self):
        # Deliberately noncanonical spacing/key order: assembly must retain bytes.
        parts = [b'{"z": 7, "index":0}\n', b'{ "index":1,"z":8 }\n']
        raw = b"".join(parts)
        manifest = dict(schema="prlm.hf.retained.v1", source_sha="a" * 40, attempt_id="one",
                        files={"phase.jsonl": dict(bytes=len(raw), sha256=S.sha(raw))})
        manifest["manifest_sha256"] = S.sha(S.canonical(manifest).encode())
        receipt = dict(source_sha="a" * 40, attempt_id="one", retained_manifest_sha256=manifest["manifest_sha256"])
        files = {"JOB_RECEIPT.json": json.dumps(receipt), "ARTIFACT_MANIFEST.json": json.dumps(manifest)}
        output = io.StringIO()
        for start, data in enumerate(parts):
            S.emit_bytes(data, dict(kind="phase", filename="phase.jsonl", start=start, ids=[start], source_sha="a" * 40,
                attempt_id="one", sequence=start + 1, snapshot_files=files), pace_seconds=0, stream=output)
        S.emit_bytes(b"", dict(kind="terminal", source_sha="a" * 40, attempt_id="one", sequence=0,
                     snapshot_files=files), pace_seconds=0, stream=output)
        S.ingest(io.StringIO(output.getvalue()), self.root / "frames")
        return raw

    def test_exact_original_jsonl_bytes_assembled_against_terminal_hash(self):
        raw = self.phase_fixture()
        result = S.assemble(self.root / "frames", self.root / "assembled")
        self.assertTrue(result["terminal"])
        self.assertEqual((self.root / "assembled/phase.jsonl").read_bytes(), raw)

    def test_missing_chunk_and_changed_payload_never_produce_complete_output(self):
        self.phase_fixture()
        frames = self.root / "frames"
        first = next(p for p in frames.iterdir() if json.loads((p / "FRAME.json").read_text()).get("start") == 0)
        original = (first / "payload.bin").read_bytes()
        (first / "payload.bin").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            S.assemble(frames, self.root / "bad")
        (first / "payload.bin").write_bytes(original)
        import shutil
        shutil.rmtree(first)
        with self.assertRaisesRegex(ValueError, "gap|missing"):
            S.assemble(frames, self.root / "bad")
        self.assertFalse((self.root / "bad").exists())

    def test_orphan_tail_and_incomplete_next_frame_do_not_hide_prior_complete_frame(self):
        output = io.StringIO()
        for i in range(3):
            S.emit_bytes(bytes([i]) * 30, {"kind": "probe", "probe": i}, pace_seconds=0, stream=output)
        lines = output.getvalue().splitlines()
        # One leading orphan chunk/end, then one full frame, then a partial next.
        S.ingest(io.StringIO("\n".join(lines[1:-1])), self.root / "frames")
        records, missing = S.logical_records(self.root / "frames")
        self.assertEqual(missing, [])
        self.assertEqual([(m["probe"], data) for m, data in records], [(1, bytes([1]) * 30)])

    def test_generation_hook_runs_only_after_complete_aggregate_replace(self):
        import gpu_gen as G
        path = self.root / "phase.jsonl"
        rows = [{"index": i} for i in range(32)]
        observed = []
        def capture(filename, start):
            observed.append((json.loads(Path(filename).read_text().splitlines()[-1])["index"], start))
            self.assertFalse(Path(str(filename) + ".tmp").exists())
        with patch.object(G, "CHECKPOINT_STREAM", True), patch.object(S, "emit_checkpoint", side_effect=capture):
            G.write(str(path), rows, chunk_start=0)
        self.assertEqual(observed, [(31, 0)])


if __name__ == "__main__":
    unittest.main()
