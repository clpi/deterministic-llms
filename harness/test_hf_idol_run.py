"""Local launcher controls: no provider operation, model download or inference."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import sqlite3
import tempfile
import textwrap
import time
import unittest
from unittest.mock import patch

import hf_idol_run as L
import hf_receipts as H


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="idol-launcher-test-", dir="/tmp")
        self.root = Path(self.temporary.name)
        self.contract = {"runtime": {"image": L.IMAGE,
                                    "dependencies": {"wasmtime": "51.0.0", "pyarrow": "26.0.1"}}}
        self.contract_bytes = (json.dumps(self.contract, sort_keys=True) + "\n").encode()
        self.contract_sha = L.sha(self.contract_bytes)

    def tearDown(self):
        self.temporary.cleanup()

    def source_fixture(self):
        data = {name: (name + "\n").encode() for name in L.REQUIRED}
        data[L.CONTRACT] = self.contract_bytes
        data["out/large-history.bin"] = b"historical outputs must not be downloaded"
        entries = [{"path": name, "mode": "100644", "type": "blob", "size": len(value),
                    "sha": hashlib.sha1(b"blob " + str(len(value)).encode() + b"\0" + value).hexdigest()}
                   for name, value in data.items()]
        tree = {"sha": "2" * 40, "truncated": False, "tree": entries}
        requested = []
        def download(url, limit, deadline):
            requested.append(url)
            if "api.github.com" in url:
                return json.dumps(tree).encode()
            return data[url.split("/" + "1" * 40 + "/", 1)[1]]
        return data, tree, requested, download

    def test_checkout_preserves_native_bytes_and_excludes_historical_outputs(self):
        data, _, requested, download = self.source_fixture()
        manifest = L.checkout("1" * 40, self.root / "source", self.contract_sha,
                              time.monotonic() + 10, download=download)
        self.assertEqual((self.root / "source/native/idol/select.wasm").read_bytes(), data["native/idol/select.wasm"])
        self.assertEqual(manifest["files"][L.CONTRACT]["sha256"], self.contract_sha)
        self.assertFalse(any("large-history" in url for url in requested))
        self.assertEqual(set(manifest["files"]), L.REQUIRED)

    def test_checkout_rejects_mutated_native_blob(self):
        data, _, _, download = self.source_fixture()
        data["native/idol/select.wasm"] += b"mutation"
        with self.assertRaisesRegex(ValueError, "Git blob"):
            L.checkout("1" * 40, self.root / "source", self.contract_sha,
                       time.monotonic() + 10, download=download)

    def test_checkout_rejects_native_symlink_and_contract_relabel(self):
        _, tree, _, download = self.source_fixture()
        native = next(row for row in tree["tree"] if row["path"] == "native/idol/select.wasm")
        native["mode"] = "120000"
        with self.assertRaisesRegex(ValueError, "regular"):
            L.checkout("1" * 40, self.root / "bad-link", self.contract_sha,
                       time.monotonic() + 10, download=download)
        native["mode"] = "100644"
        with self.assertRaisesRegex(ValueError, "contract differs"):
            L.checkout("1" * 40, self.root / "bad-contract", "0" * 64,
                       time.monotonic() + 10, download=download)

    def test_source_path_and_missing_native_closure_are_rejected(self):
        for name in ("native/idol/unrelated.sh", "native/idol/rebuild.py", "native/idol/extra.wasm"):
            self.assertFalse(L.source_member(name))
        with self.assertRaises(ValueError):
            L.source_member("native/idol/../../credential")
        _, tree, _, download = self.source_fixture()
        tree["tree"] = [row for row in tree["tree"] if row["path"] != "native/idol/select.wasm"]
        with self.assertRaisesRegex(ValueError, "closure"):
            L.checkout("1" * 40, self.root / "missing", self.contract_sha,
                       time.monotonic() + 10, download=download)

    def test_runtime_pins_cannot_replace_torch_or_image(self):
        self.assertEqual(L.runtime_dependencies(self.contract)["wasmtime"], "51.0.0")
        self.contract["runtime"]["dependencies"]["torch"] = "2.10.0"
        with self.assertRaises(ValueError):
            L.runtime_dependencies(self.contract)
        del self.contract["runtime"]["dependencies"]["torch"]
        self.contract["runtime"]["image"] = "vllm/vllm-openai:latest"
        with self.assertRaises(ValueError):
            L.runtime_dependencies(self.contract)

    def test_model_environment_has_no_hf_token_or_prior_credential_lookup(self):
        env, removed = L.clean_environment({"HF_TOKEN": "fixture-secret", "HUGGING_FACE_HUB_TOKEN": "another",
            "HF_TOKEN_PATH": "/prior/token", "HF_HOME": "/prior", "PYTHONPATH": "/prior/python",
            "PATH": "/bin", "LD_LIBRARY_PATH": "/driver"}, self.root / "anonymous")
        self.assertNotIn("HF_TOKEN", env)
        self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env)
        self.assertNotIn("PYTHONPATH", env)
        self.assertEqual(env["PATH"], "/bin")
        self.assertEqual(env["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")
        self.assertEqual(env["HF_TOKEN_PATH"], str(self.root / "anonymous/no-token"))
        self.assertIn("HF_TOKEN", removed)
        self.assertNotIn("fixture-secret", json.dumps([env, removed]))

    def test_active_sqlite_is_exported_as_a_readable_checkpoint(self):
        output = self.root / "out"
        output.mkdir()
        db = sqlite3.connect(output / "journal.sqlite")
        try:
            db.execute("pragma journal_mode=wal")
            db.execute("create table observations (id text, cost integer)")
            db.execute("insert into observations values ('original',7)")
            db.commit()
            (output / "partial.tmp").write_text("not a committed record")
            target = self.root / "snapshot"
            target.mkdir()
            files, skipped = L.snapshot(output, target, final=False, deadline=time.monotonic() + 5)
            self.assertTrue(files["journal.sqlite"]["sqlite_backup"])
            with sqlite3.connect(target / "journal.sqlite") as restored:
                self.assertEqual(restored.execute("select * from observations").fetchall(), [("original", 7)])
            self.assertIn("partial.tmp", skipped)
            self.assertFalse((target / "partial.tmp").exists())
        finally:
            db.close()

    def test_snapshot_rejects_symlinks(self):
        output = self.root / "out"
        output.mkdir()
        (self.root / "outside").write_text("outside")
        (output / "link").symlink_to(self.root / "outside")
        with self.assertRaisesRegex(ValueError, "symbolic"):
            L.snapshot(output, self.root / "snapshot", final=True, deadline=time.monotonic() + 5)

    def args(self, *, seconds=10, phase="smoke"):
        return argparse.Namespace(source_sha="1" * 40, contract_sha256=self.contract_sha,
            attempt_id="local-fixture", outdir=self.root / "out", seconds=seconds,
            phase=phase, export_every_seconds=60)

    def fixture_checkout(self, worker):
        def checkout(source_sha, destination, contract_sha256, deadline):
            root = Path(destination)
            (root / "harness").mkdir(parents=True, exist_ok=True)
            (root / "tasks").mkdir()
            (root / L.CONTRACT).write_bytes(self.contract_bytes)
            (root / L.WORKER).write_text(worker)
            (root / "harness/hf_receipts.py").write_bytes(Path(H.__file__).read_bytes())
            (root / "harness/cuda_driver_probe.py").write_text(
                "def diagnose(*args):\n    return {'host_first_working':False,'default_working':True}\n")
            return {"source_sha": source_sha, "contract_sha256": contract_sha256,
                    "files": {L.SELF: {"sha256": L.sha(Path(L.__file__).read_bytes())}}}
        return checkout

    def worker(self, *, complete=True, delay=False, exit_code=0):
        code = '''
import argparse,hashlib,json,os,pathlib,time
p=argparse.ArgumentParser()
p.add_argument('--outdir');p.add_argument('--contract');p.add_argument('--seconds');p.add_argument('--phase')
a=p.parse_args();out=pathlib.Path(a.outdir);out.mkdir(parents=True)
(out/'records.jsonl').write_text('{"answer":"42","cost":7}\\n')
(out/'ENV.json').write_text(json.dumps({'token_present':'HF_TOKEN' in os.environ,'implicit_token':os.environ.get('HF_HUB_DISABLE_IMPLICIT_TOKEN')}))
record={'schema':'prlm.idol-hf.run.v1','completed':COMPLETE,'controls_completed':COMPLETE,
 'expected_runs':1,'completed_runs':1,'contract_sha256':hashlib.sha256(pathlib.Path(a.contract).read_bytes()).hexdigest(),'phase':a.phase}
(out/'RUN.json').write_text(json.dumps(record))
if DELAY: time.sleep(30)
raise SystemExit(EXIT_CODE)
'''
        return textwrap.dedent(code).replace("COMPLETE", repr(complete)).replace("DELAY", repr(delay)).replace("EXIT_CODE", str(exit_code))

    def invoke(self, worker, args):
        stream = io.StringIO()
        versions = {name: None for name in L.PACKAGES}
        versions.update(self.contract["runtime"]["dependencies"])
        with patch.dict(os.environ, {"HF_TOKEN": "fixture-secret"}), patch.object(L, "checkout", self.fixture_checkout(worker)), \
                patch.object(L, "installed_versions", return_value=versions), \
                patch.object(L, "TRANSPORT_PACE_SECONDS", 0), redirect_stdout(stream):
            result = L.run(args)
        lines = stream.getvalue().splitlines()
        terminal = json.loads(next(line[len("PRLM_IDOL_JOB_END "):] for line in reversed(lines)
                                   if line.startswith("PRLM_IDOL_JOB_END ")))
        restored = self.root / "recovered"
        frames = self.root / "frames"
        L.ingest_frames(io.StringIO(stream.getvalue()), frames)
        transport = L.assemble_frames(frames, restored, index_id=terminal["artifact_id"])
        return result, terminal, restored, transport

    def test_success_requires_phase_receipt_and_round_trips_exact_outputs(self):
        code, end, restored, transport = self.invoke(self.worker(), self.args())
        self.assertEqual(code, 0)
        self.assertTrue(end["scope_complete"])
        self.assertTrue(end["artifact_export_complete"])
        self.assertEqual(end["artifact_id"], transport["index_artifact_id"])
        self.assertEqual((restored / "experiment/records.jsonl").read_bytes(), b'{"answer":"42","cost":7}\n')
        self.assertFalse(json.loads((restored / "experiment/ENV.json").read_text())["token_present"])
        self.assertTrue(json.loads((restored / "TRANSPORT.json").read_text())["final"])
        self.assertEqual(end["completion"]["completed_runs"], 1)

    def test_clean_child_exit_cannot_relabel_incomplete_experiment(self):
        code, end, restored, _ = self.invoke(self.worker(complete=False), self.args())
        self.assertNotEqual(code, 0)
        self.assertFalse(end["scope_complete"])
        self.assertTrue(end["artifact_export_complete"])
        self.assertTrue((restored / "experiment/records.jsonl").is_file())

    def test_deadline_stops_child_and_salvages_partial_rows(self):
        began = time.monotonic()
        code, end, restored, _ = self.invoke(self.worker(complete=False, delay=True), self.args(seconds=1))
        self.assertEqual(code, 124)
        self.assertLess(time.monotonic() - began, 6)
        self.assertFalse(end["scope_complete"])
        self.assertIsNotNone(end["child_exit_code"])
        self.assertTrue(end["artifact_export_complete"])
        self.assertEqual((restored / "experiment/records.jsonl").read_bytes(), b'{"answer":"42","cost":7}\n')

    def test_failure_preserves_partial_outputs_without_completion_claim(self):
        code, end, restored, _ = self.invoke(self.worker(complete=False, exit_code=3), self.args())
        self.assertEqual(code, 3)
        self.assertFalse(end["scope_complete"])
        self.assertEqual(end["status"], "CHILD_FAILED")
        self.assertTrue((restored / "experiment/RUN.json").is_file())

    def test_wrong_phase_receipt_is_rejected(self):
        code, end, _, _ = self.invoke(self.worker().replace("'phase':a.phase", "'phase':'main'"), self.args())
        self.assertNotEqual(code, 0)
        self.assertFalse(end["scope_complete"])

    def test_completed_main_uses_unused_body_budget_without_extending_total_limit(self):
        code, end, restored, _ = self.invoke(self.worker(), self.args(seconds=1000, phase="main"))
        self.assertEqual(code, 0)
        self.assertEqual(end["total_wall_seconds_limit"], 1315)
        self.assertEqual(end["shutdown_export_allowance_seconds"], 315)
        budget = end["final_export_budget"]
        self.assertTrue(budget["qualified_completed_main"])
        self.assertTrue(budget["qualified_completed_worker"])
        self.assertTrue(budget["unused_body_headroom_admitted"])
        self.assertAlmostEqual(budget["deadline_at_wall_seconds"], 1315, delta=1e-9)
        self.assertGreater(budget["available_seconds"], 300)
        self.assertEqual(json.loads((restored / "launcher/JOB_RECEIPT.json").read_text())["final_export_budget"], budget)

    def test_completed_smoke_uses_unused_body_budget_without_extending_total_limit(self):
        code, end, restored, _ = self.invoke(self.worker(), self.args(seconds=300, phase="smoke"))
        self.assertEqual(code, 0)
        self.assertEqual(end["total_wall_seconds_limit"], 360)
        self.assertEqual(end["shutdown_export_allowance_seconds"], 60)
        budget = end["final_export_budget"]
        self.assertTrue(budget["qualified_completed_worker"])
        self.assertFalse(budget["qualified_completed_main"])
        self.assertTrue(budget["unused_body_headroom_admitted"])
        self.assertAlmostEqual(budget["deadline_at_wall_seconds"], 360, delta=1e-9)
        self.assertGreater(budget["available_seconds"], 45)
        self.assertEqual(json.loads((restored / "launcher/JOB_RECEIPT.json").read_text())["final_export_budget"], budget)

    def test_failed_and_incomplete_phases_keep_existing_export_caps(self):
        for label, worker, phase, cap, expected in (
                ("failed", self.worker(complete=False, exit_code=3), "main", 300, 3),
                ("incomplete", self.worker(complete=False), "main", 300, 1),
                ("failed-smoke", self.worker(complete=False, exit_code=3), "smoke", 45, 3),
                ("incomplete-smoke", self.worker(complete=False), "smoke", 45, 1)):
            with self.subTest(case=label):
                # Each real child gets a fresh output/recovery directory.
                old_root = self.root
                self.root = old_root / label
                self.root.mkdir()
                try:
                    code, end, _, _ = self.invoke(worker, self.args(seconds=1000, phase=phase))
                finally:
                    self.root = old_root
                budget = end["final_export_budget"]
                self.assertEqual(code, expected)
                self.assertFalse(budget["qualified_completed_main"])
                self.assertFalse(budget["qualified_completed_worker"])
                self.assertFalse(budget["unused_body_headroom_admitted"])
                self.assertAlmostEqual(budget["available_seconds"], cap, places=5)
                self.assertLessEqual(budget["deadline_at_wall_seconds"], end["total_wall_seconds_limit"])

    def test_signal_before_completion_keeps_main_cancellation_cap(self):
        original_wait = L.subprocess.Popen.wait
        interrupted = False
        def cancel_once(process, *args, **kwargs):
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                signal.raise_signal(signal.SIGTERM)
            return original_wait(process, *args, **kwargs)
        with patch.object(L.subprocess.Popen, "wait", cancel_once):
            code, end, _, _ = self.invoke(self.worker(delay=True), self.args(seconds=1000, phase="main"))
        self.assertEqual(code, 143)
        self.assertEqual(end["status"], "INTERRUPTED")
        self.assertFalse(end["final_export_budget"]["qualified_completed_main"])
        self.assertLessEqual(end["final_export_budget"]["available_seconds"], 300)

    def test_shutdown_time_counts_against_the_original_absolute_deadline(self):
        original_stop, original_clock = L.stop_group, time.monotonic
        elapsed_offset = 0
        def delayed_shutdown(process):
            nonlocal elapsed_offset
            original_stop(process)
            # Model body-budget exhaustion plus an actual15s teardown. The
            # final export must not start a fresh315s or extend the body limit.
            elapsed_offset = 1015
        with patch.object(L, "stop_group", delayed_shutdown), \
                patch.object(L.time, "monotonic", side_effect=lambda: original_clock() + elapsed_offset):
            code, end, _, _ = self.invoke(self.worker(), self.args(seconds=1000, phase="main"))
        self.assertEqual(code, 0)
        budget = end["final_export_budget"]
        self.assertEqual(budget["deadline_at_wall_seconds"], 1315)
        self.assertLessEqual(budget["available_seconds"], 300)
        self.assertFalse(budget["unused_body_headroom_admitted"])

    def _assert_extended_success_export_remains_interruptible(self, phase):
        original_export = L.export_checkpoint
        observed = []
        def cancel_export(*args, **kwargs):
            observed.append(kwargs)
            signal.raise_signal(signal.SIGTERM)
            self.fail("extended export ignored SIGTERM")
        stream = io.StringIO()
        versions = {name: None for name in L.PACKAGES}
        versions.update(self.contract["runtime"]["dependencies"])
        handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        with patch.dict(os.environ, {}), patch.object(L, "checkout", self.fixture_checkout(self.worker())), \
                patch.object(L, "installed_versions", return_value=versions), \
                patch.object(L, "export_checkpoint", side_effect=cancel_export), redirect_stdout(stream):
            code = L.run(self.args(seconds=300, phase=phase))
        end = json.loads(next(line[len("PRLM_IDOL_JOB_END "):] for line in stream.getvalue().splitlines()
                              if line.startswith("PRLM_IDOL_JOB_END ")))
        self.assertEqual(code, 143)
        self.assertEqual(end["status"], "INTERRUPTED")
        self.assertFalse(end["artifact_export_complete"])
        self.assertEqual(end["artifact_export_status"], "failed")
        self.assertEqual(end["export_failure"]["type"], "StopRequested")
        self.assertEqual(len(observed), 1)
        self.assertTrue(observed[0]["allow_success_headroom"])
        self.assertEqual({sig: signal.getsignal(sig) for sig in handlers}, handlers)
        self.assertIs(L.export_checkpoint, original_export)

    def test_extended_main_success_export_remains_interruptible(self):
        self._assert_extended_success_export_remains_interruptible("main")

    def test_extended_smoke_success_export_remains_interruptible(self):
        self._assert_extended_success_export_remains_interruptible("smoke")

    def export_fixture(self):
        output = self.root / "drain"
        output.mkdir()
        #22 incompressible512KiB parts need330s at the real15s main pace,
        # including the final index. The fake clock removes wall-time waiting.
        (output / "retained.bin").write_bytes(hashlib.shake_256(b"paced-final-drain").digest(11 * 1024 * 1024))
        return output, {"source_sha": "1" * 40, "contract_sha256": self.contract_sha,
                        "attempt_id": "headroom-control", "phase": "main", "status": "CHILD_COMPLETED",
                        "child_exit_code": 0, "launcher_exit_code": 0, "scope_complete": True}

    def paced_export(self, output, receipt, *, deadline_offset, headroom):
        class Clock:
            value = 1000.0
            def now(self): return self.value
            def sleep(self, seconds): self.value += seconds
        clock, stream = Clock(), io.StringIO()
        self.last_clock, self.last_stream = clock, stream
        with patch.object(L.time, "monotonic", side_effect=clock.now), \
                patch.object(L.time, "sleep", side_effect=clock.sleep):
            return L.export_checkpoint(output, H, receipt, 1, final=True, stream=stream,
                                       deadline=1000 + deadline_offset, allow_success_headroom=headroom)

    def test_explicit_success_mode_really_exports_beyond_the_old300_second_cap(self):
        output, receipt = self.export_fixture()
        manifest = self.paced_export(output, receipt, deadline_offset=420, headroom=True)
        self.assertGreater(self.last_clock.value - 1000, 300)
        self.assertLess(self.last_clock.value - 1000, 420)
        frames = self.root / "drain-frames"
        L.ingest_frames(io.StringIO(self.last_stream.getvalue()), frames)
        restored = self.root / "drain-restored"
        L.assemble_frames(frames, restored, index_id=manifest["id"])
        self.assertEqual((restored / "retained.bin").read_bytes(), (output / "retained.bin").read_bytes())

    def test_completed_smoke_really_exports_beyond_the_old45_second_cap(self):
        output, receipt = self.export_fixture()
        receipt["phase"] = "smoke"
        manifest = self.paced_export(output, receipt, deadline_offset=180, headroom=True)
        self.assertGreater(self.last_clock.value - 1000, 45)
        self.assertLess(self.last_clock.value - 1000, 180)
        frames = self.root / "smoke-drain-frames"
        L.ingest_frames(io.StringIO(self.last_stream.getvalue()), frames)
        restored = self.root / "smoke-drain-restored"
        L.assemble_frames(frames, restored, index_id=manifest["id"])
        self.assertEqual((restored / "retained.bin").read_bytes(), (output / "retained.bin").read_bytes())

    def test_absolute_deadline_and_routine_export_cap_are_both_enforced(self):
        output, receipt = self.export_fixture()
        for seconds, headroom, maximum in ((60, True, 60), (420, False, 300), (0, True, 0)):
            with self.subTest(seconds=seconds, headroom=headroom), self.assertRaises(L.DeadlineExceeded):
                self.paced_export(output, receipt, deadline_offset=seconds, headroom=headroom)
            self.assertLessEqual(self.last_clock.value - 1000, maximum)
            self.assertNotIn('"path":"INDEX.json"', self.last_stream.getvalue())

    def test_smoke_absolute_deadline_and_default_short_cap_are_both_enforced(self):
        output, receipt = self.export_fixture()
        receipt["phase"] = "smoke"
        for seconds, headroom, maximum in ((60, True, 60), (180, False, 45), (0, True, 0)):
            with self.subTest(seconds=seconds, headroom=headroom), self.assertRaises(L.DeadlineExceeded):
                self.paced_export(output, receipt, deadline_offset=seconds, headroom=headroom)
            self.assertLessEqual(self.last_clock.value - 1000, maximum)
            self.assertNotIn('"path":"INDEX.json"', self.last_stream.getvalue())

    def test_partial_or_unknown_phase_callers_cannot_opt_into_success_headroom(self):
        _, receipt = self.export_fixture()
        for change in ({"scope_complete": False}, {"status": "INTERRUPTED"}, {"status": "CHILD_FAILED"},
                       {"phase": "unknown"}, {"child_exit_code": 3}, {"launcher_exit_code": 124}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "completed worker"):
                L.export_checkpoint("/unused", H, {**receipt, **change}, 1, final=True,
                                    deadline=time.monotonic() + 1000, allow_success_headroom=True)
        for deadline in (None, float("inf"), float("nan")):
            with self.subTest(deadline=deadline), self.assertRaisesRegex(ValueError, "finite absolute"):
                L.export_checkpoint("/unused", H, receipt, 1, final=True, deadline=deadline,
                                    allow_success_headroom=True)
        with self.assertRaisesRegex(ValueError, "completed worker"):
            L.export_checkpoint("/unused", H, receipt, 1, deadline=time.monotonic() + 1000,
                                allow_success_headroom=True)

    def test_large_incompressible_artifact_round_trip_and_incremental_part_reuse(self):
        output = self.root / "large"
        output.mkdir()
        # Larger than the inherited single-artifact 16MiB compressed ceiling.
        original = hashlib.shake_256(b"owned-idol-audit-witness").digest(20 * 1024 * 1024)
        (output / "native.i32.gz").write_bytes(original)
        receipt = {"source_sha": "1" * 40, "contract_sha256": self.contract_sha,
                   "attempt_id": "large-control", "phase": "main", "child_exit_code": 0}
        first, second, cache = io.StringIO(), io.StringIO(), {"parts": {}}
        with patch.object(L, "TRANSPORT_PACE_SECONDS", 0):
            L.export_checkpoint(output, H, receipt, 1, stream=first, cache=cache)
            first_parts = dict(cache["parts"])
            with (output / "native.i32.gz").open("ab") as stream:
                stream.write(b"new exact tail")
            final = L.export_checkpoint(output, H, receipt, 2, final=True, stream=second, cache=cache)
        self.assertGreater(len(first_parts), 1)
        self.assertEqual({key: cache["parts"][key] for key in first_parts}, first_parts)
        self.assertEqual(len(cache["parts"]) - len(first_parts), 1)
        self.assertLess(len(second.getvalue()), 30000)
        frames = self.root / "large-frames"
        L.ingest_frames(io.StringIO(first.getvalue()), frames)
        self.assertEqual(L.ingest_frames(io.StringIO(first.getvalue()), frames), [])
        L.ingest_frames(io.StringIO(second.getvalue()), frames)
        destination = self.root / "large-restored"
        result = L.assemble_frames(frames, destination, index_id=final["id"])
        self.assertTrue(result["final"])
        self.assertEqual((destination / "native.i32.gz").read_bytes(), original + b"new exact tail")

    def test_missing_or_changed_part_never_yields_a_complete_reconstruction(self):
        output = self.root / "source"
        output.mkdir()
        (output / "trace.jsonl").write_bytes(b"raw observed evidence\n")
        receipt = {"source_sha": "1" * 40, "contract_sha256": self.contract_sha,
                   "attempt_id": "transport-control", "phase": "smoke", "child_exit_code": 0}
        stream = io.StringIO()
        with patch.object(L, "TRANSPORT_PACE_SECONDS", 0):
            final = L.export_checkpoint(output, H, receipt, 1, final=True, stream=stream)
        frames = self.root / "parts"
        L.ingest_frames(io.StringIO(stream.getvalue()), frames)
        index = json.loads((frames / final["id"] / "INDEX.json").read_text())
        part_sha, part = next(iter(index["parts"].items()))
        payload = frames / part["artifact_id"] / "parts" / (part_sha + ".bin")
        payload.write_bytes(b"changed raw evidence\n")
        with self.assertRaisesRegex(ValueError, "artifact bytes changed"):
            L.assemble_frames(frames, self.root / "bad", index_id=final["id"])
        self.assertFalse((self.root / "bad").exists())
        payload.unlink()
        with self.assertRaises(ValueError):
            L.assemble_frames(frames, self.root / "missing", index_id=final["id"])
        self.assertFalse((self.root / "missing").exists())



    def test_interrupted_export_preserves_catalog_and_priority_file_without_final_index(self):
        output = self.root / "recovery-source"
        output.mkdir()
        (output / "small.json").write_bytes(b'{"observed":true}\n')
        (output / "bulk.bin").write_bytes(hashlib.shake_256(b"recovery-bulk").digest(3 * 1024 * 1024))
        receipt = {"source_sha": "1" * 40, "contract_sha256": self.contract_sha,
                   "attempt_id": "recovery-deadline", "phase": "main", "child_exit_code": -15}
        class Clock:
            value = 1000.0
            def now(self): return self.value
            def sleep(self, seconds): self.value += seconds
        clock, stream = Clock(), io.StringIO()
        with patch.object(L.time, "monotonic", side_effect=clock.now), \
                patch.object(L.time, "sleep", side_effect=clock.sleep), \
                patch.object(L, "GROUP_RAW_BYTES", L.PART_BYTES):
            with self.assertRaises(L.DeadlineExceeded):
                L.export_checkpoint(output, H, receipt, 1, final=True, stream=stream,
                                    deadline=1031, priority_paths=("small.json",))
        frames = self.root / "recovery-frames"
        L.ingest_frames(io.StringIO(stream.getvalue()), frames)
        catalogs = [p for p in frames.iterdir() if (p / "RECOVERY.json").is_file()]
        self.assertEqual(len(catalogs), 1)
        self.assertFalse(any((p / "INDEX.json").exists() for p in frames.iterdir()))
        target = self.root / "recovered"
        result = L.recover_files(frames, target, catalog_id=catalogs[0].name, names=["small.json"])
        self.assertFalse(result["scope_complete"])
        self.assertTrue(result["independent_scientific_validation_required"])
        self.assertEqual((target / "small.json").read_bytes(), (output / "small.json").read_bytes())
        absent = self.root / "absent"
        with self.assertRaisesRegex(ValueError, "missing recovery parts"):
            L.recover_files(frames, absent, catalog_id=catalogs[0].name, names=["bulk.bin"])
        self.assertFalse(absent.exists())
        with self.assertRaisesRegex(ValueError, "file not committed"):
            L.recover_files(frames, absent, catalog_id=catalogs[0].name, names=["missing"])
        self.assertFalse(absent.exists())
        # The catalog's final_snapshot flag must not weaken the complete-index gate.
        with self.assertRaisesRegex(ValueError, "no qualifying checkpoint"):
            L.assemble_frames(frames, absent)

    def test_recovery_cannot_borrow_parts_from_another_attempt_or_tampered_catalog(self):
        output = self.root / "recovery-other"
        output.mkdir()
        (output / "value").write_bytes(b"same physical bytes")
        frames = self.root / "mixed-frames"
        scope = {"source_sha": "1" * 40, "contract_sha256": self.contract_sha, "phase": "smoke"}
        for attempt in ("one", "two"):
            stream = io.StringIO()
            with patch.object(L, "TRANSPORT_PACE_SECONDS", 0):
                L.export_checkpoint(output, H, {**scope, "attempt_id": attempt}, 1, stream=stream)
            L.ingest_frames(io.StringIO(stream.getvalue()), frames)
        catalog = next(p for p in frames.iterdir() if (p / "RECOVERY.json").is_file()
                       and json.loads((p / "RECOVERY.json").read_text())["attempt_id"] == "one")
        import shutil
        for p in list(frames.iterdir()):
            if (p / "PARTS.json").is_file() and json.loads((p / "PARTS.json").read_text())["attempt_id"] == "one":
                shutil.rmtree(p)
        target = self.root / "mixed-recovered"
        with self.assertRaisesRegex(ValueError, "missing recovery parts"):
            L.recover_files(frames, target, catalog_id=catalog.name, names=["value"])
        self.assertFalse(target.exists())
        original = json.loads((catalog / "RECOVERY.json").read_text())
        original["files"]["value"]["bytes"] += 1
        (catalog / "RECOVERY.json").write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, "artifact bytes changed"):
            L.recover_files(frames, target, catalog_id=catalog.name, names=["value"])
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
