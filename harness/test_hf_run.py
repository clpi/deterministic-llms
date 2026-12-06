"""An export failure cannot leave a successful terminal job receipt."""
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hf_run as H


class ReceiptTests(unittest.TestCase):
    def invoke(self, export_error, *, mounted=False, requested=False, required=False, child_code=0, export_mode="logs"):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "work"
            out = Path(directory) / "volume" if requested else root / "results"
            fake_torch = SimpleNamespace(version=SimpleNamespace(cuda="test"), cuda=SimpleNamespace(
                is_available=lambda: True, get_device_name=lambda _: "test-device",
                get_device_properties=lambda _: SimpleNamespace(total_memory=80)))
            output = io.StringIO()
            self.lifecycle = []
            def checkout(*args):
                initial = json.loads((out / "JOB_RECEIPT.json").read_text())
                self.assertEqual(initial["status"], "initializing")
                self.assertEqual(initial["source_sha"], "a" * 40)
                self.lifecycle.append("checkout")
                return {"harness/gpu_gen.py": "b" * 64}
            def launch(command, **kwargs):
                starting = json.loads((out / "JOB_RECEIPT.json").read_text())
                self.assertEqual(starting["status"], "launching")
                self.assertEqual(starting["source_files"], {"harness/gpu_gen.py": "b" * 64})
                self.assertIn(str(out), command)
                self.assertTrue(kwargs["start_new_session"])
                self.lifecycle.append("launch")
                return SimpleNamespace(wait=lambda **_: child_code)
            argv = ["hf_run", "a" * 40, "--model", "Qwen/Qwen3-1.7B-Base", "--bench", "math"]
            argv += ["--export-mode", export_mode]
            if requested:
                argv += ["--output-dir", str(out)]
            if required:
                argv += ["--require-mounted-output"]
            previous_handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM)}
            with (patch.object(H, "WORK_ROOT", str(root)),
                  patch.object(H.os.path, "ismount", return_value=mounted) as ismount,
                  patch.object(H, "source_checkout", side_effect=checkout),
                  patch.object(H.importlib.metadata, "version", return_value="test"),
                  patch.object(H.subprocess, "Popen", side_effect=launch),
                  patch.dict(sys.modules, {"torch": fake_torch}),
                  patch("hf_receipts.emit_artifact", side_effect=export_error) as emit,
                  patch.object(sys, "argv", argv),
                  contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO())):
                code = H.main()
                ismount.assert_called_once_with(out)
            self.assertEqual({s: signal.getsignal(s) for s in previous_handlers}, previous_handlers)
            terminal = json.loads(next(line for line in output.getvalue().splitlines()
                                       if line.startswith("PRLM_JOB_END ")).split(" ", 1)[1])
            saved = json.loads((out / "JOB_RECEIPT.json").read_text())
            return code, terminal, saved, emit.call_count

    def test_failed_export_invalidates_success_in_both_receipts(self):
        code, terminal, saved, calls = self.invoke(ValueError("archive too large"))
        self.assertEqual((code, calls), (2, 1))
        for receipt in (terminal, saved):
            self.assertEqual(receipt["exit_code"], 2)
            self.assertFalse(receipt["scope_complete"])
            self.assertFalse(receipt["campaign_complete"])
            self.assertFalse(receipt["complete"])
            self.assertFalse(receipt["artifact_export_complete"])

    def test_completed_cohort_does_not_claim_whole_campaign(self):
        code, terminal, saved, calls = self.invoke(None)
        self.assertEqual((code, calls), (0, 1))
        for receipt in (terminal, saved):
            self.assertTrue(receipt["scope_complete"])
            self.assertFalse(receipt["campaign_complete"])
            self.assertFalse(receipt["complete"])

    def test_required_mount_refuses_before_source_checkout_or_model_work(self):
        code, terminal, saved, calls = self.invoke(None, requested=True, required=True, mounted=False)
        self.assertEqual(code, 1)
        self.assertEqual(self.lifecycle, [])
        for receipt in (terminal, saved):
            self.assertFalse(receipt["mount_observed"])
            self.assertFalse(receipt["scope_complete"])
            self.assertIn("not an observed filesystem mount", receipt["error"])

    def test_worker_credentials_are_refused_before_model_source_or_launch(self):
        with patch.dict(os.environ, {"HF_TOKEN": "not-a-real-token"}):
            code, terminal, _, _ = self.invoke(None)
        self.assertEqual(code, 1)
        self.assertEqual(self.lifecycle, [])
        self.assertIn("must not receive", terminal["error"])

    def test_observed_mount_has_initial_receipt_without_durability_claim(self):
        code, terminal, saved, _ = self.invoke(None, requested=True, required=True, mounted=True)
        self.assertEqual(code, 0)
        self.assertEqual(self.lifecycle, ["checkout", "launch"])
        for receipt in (terminal, saved):
            self.assertTrue(receipt["mount_observed"])
            self.assertEqual(receipt["persistence_mode"], "requested_mounted_volume")
            self.assertFalse(receipt["durability_guaranteed"])

    def test_default_ephemeral_output_is_explicit(self):
        _, terminal, saved, _ = self.invoke(None)
        for receipt in (terminal, saved):
            self.assertEqual(receipt["persistence_mode"], "ephemeral/final_logs_only")
            self.assertFalse(receipt["durability_guaranteed"])

    def test_mounted_export_does_not_depend_on_stdout_archive_capacity(self):
        code, terminal, saved, calls = self.invoke(ValueError("archive too large"),
            requested=True, required=True, mounted=True, export_mode="mounted")
        self.assertEqual((code, calls), (0, 0))
        for receipt in (terminal, saved):
            self.assertTrue(receipt["scope_complete"])
            self.assertFalse(receipt["artifact_export_complete"])
            self.assertEqual(receipt["artifact_export_status"], "not_requested_mounted_manifest")
            self.assertEqual(len(receipt["retained_manifest_sha256"]), 64)
            self.assertFalse(receipt["durability_guaranteed"])

    def test_checkpoint_mode_emits_terminal_metadata_without_large_final_archive(self):
        with patch("hf_checkpoint_stream.emit_terminal") as terminal:
            code, end, saved, calls = self.invoke(ValueError("whole archive too large"), export_mode="checkpoints")
        self.assertEqual((code, calls), (0, 0))
        terminal.assert_called_once()
        self.assertEqual(saved["transport_mode"], "checkpoint_frames")
        self.assertTrue(saved["scope_complete"])
        self.assertTrue(end["artifact_export_complete"])

    def test_resume_preserves_exact_prior_receipt_and_refuses_changed_recipe(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            old_args = dict(source_sha="a" * 40, model="repo", bench="math", batch=64, limit=None)
            previous = dict(source_sha="a" * 40, arguments=old_args, attempt_id="first",
                            prior_attempts=[], scope_complete=False, exit_code=124)
            H.save_receipt(out, previous)
            original = (out / "JOB_RECEIPT.json").read_bytes()
            new = SimpleNamespace(**old_args, attempt_id="second", resume=True)
            history = H.prepare_attempt(out, new)
            self.assertEqual((out / history[0]["receipt"]).read_bytes(), original)
            self.assertEqual((out / "JOB_RECEIPT.json").read_bytes(), original)
            self.assertEqual(history[0]["sha256"], H.hashlib.sha256(original).hexdigest())
            for mutation in (dict(resume=False), dict(source_sha="b" * 40), dict(batch=32), dict(attempt_id="first")):
                args = SimpleNamespace(**dict(vars(new), **mutation))
                with self.assertRaises(ValueError):
                    H.prepare_attempt(out, args)
                self.assertEqual((out / "JOB_RECEIPT.json").read_bytes(), original)

    def test_resume_rejects_lost_attempt_history_and_completed_work(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            args = SimpleNamespace(source_sha="a" * 40, model="repo", bench="math", batch=64,
                                   limit=None, attempt_id="third", resume=True)
            previous = dict(source_sha=args.source_sha, arguments=vars(args), attempt_id="second", scope_complete=False,
                            prior_attempts=[dict(attempt_id="first", receipt="attempts/first.json", sha256="b" * 64)])
            H.save_receipt(out, previous)
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                H.prepare_attempt(out, args)
            previous.update(prior_attempts=[], scope_complete=True)
            H.save_receipt(out, previous)
            with self.assertRaisesRegex(ValueError, "already complete"):
                H.prepare_attempt(out, args)

    def test_relative_output_and_mount_requirement_without_output_rejected(self):
        for extra in (["--output-dir", "relative"], ["--require-mounted-output"], ["--export-mode", "mounted"]):
            with (patch.object(sys, "argv", ["hf_run", "a" * 40] + extra),
                  patch.object(H, "source_checkout") as checkout,
                  contextlib.redirect_stderr(io.StringIO())):
                with self.assertRaises(SystemExit) as stopped:
                    H.main()
                self.assertEqual(stopped.exception.code, 2)
                checkout.assert_not_called()

    def test_export_timeout_is_bounded_and_invalidates_success(self):
        def slow_export(*args, **kwargs):
            time.sleep(0.2)
        with patch.object(H, "FINAL_EXPORT_SECONDS", 0.025):
            code, terminal, saved, _ = self.invoke(slow_export)
        self.assertEqual(code, 2)
        for receipt in (terminal, saved):
            self.assertEqual(receipt["artifact_export_status"], "timed_out")
            self.assertFalse(receipt["artifact_export_complete"])
            self.assertFalse(receipt["scope_complete"])

    def test_export_failure_preserves_original_nonzero_child_exit(self):
        code, terminal, saved, _ = self.invoke(ValueError("export failed"), child_code=23)
        self.assertEqual(code, 23)
        self.assertEqual(terminal["child_exit_code"], 23)
        self.assertEqual(saved["exit_code"], 23)

    def test_lost_output_storage_does_not_erase_original_failure_status(self):
        save = H.save_receipt
        def fail_final(out, receipt):
            if receipt.get("artifact_export_complete") is True:
                raise OSError("output storage disappeared")
            return save(out, receipt)
        with patch.object(H, "save_receipt", side_effect=fail_final):
            code, terminal, _, _ = self.invoke(None, child_code=23)
        self.assertEqual(code, 23)
        self.assertEqual(terminal["exit_code"], 23)
        self.assertIn("storage disappeared", terminal["terminal_receipt_error"])
        self.assertFalse(terminal["scope_complete"])

    @unittest.skipUnless(hasattr(os, "killpg") and hasattr(signal, "setitimer"), "requires POSIX process groups")
    def test_sigterm_stops_real_child_group_and_attempts_final_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "work" / "results"
            grandchild = (
                "import os,signal,sys,time\nfrom pathlib import Path\np=Path(sys.argv[1])\n"
                "def stop(*args):\n (p/'grandchild-terminated').write_text('SIGTERM')\n raise SystemExit(0)\n"
                "signal.signal(signal.SIGTERM,stop)\n(p/'grandchild-ready').write_text(str(os.getpid()))\n"
                "while True: time.sleep(1)\n")
            child = (
                "import os,signal,subprocess,sys,time,json\nfrom pathlib import Path\np=Path(sys.argv[3])\n"
                "signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
                f"child=subprocess.Popen([sys.executable,'-c',{grandchild!r},str(p)])\n"
                "(p/'PIDS.json').write_text(json.dumps({'child':os.getpid(),'grandchild':child.pid}))\n"
                "while True: time.sleep(1)\n")
            bootstrap = (
                "import sys\nfrom pathlib import Path\nfrom types import SimpleNamespace\nimport hf_run as H\n"
                "H.WORK_ROOT=str(Path(sys.argv[1])/'work')\nH.CHILD_TERM_GRACE_SECONDS=0.1\n"
                "H.CHILD_KILL_WAIT_SECONDS=1\nH.FINAL_EXPORT_SECONDS=3\n"
                "H.importlib.metadata.version=lambda _: 'test'\n"
                "def checkout(sha,d):\n"
                " (d/'harness').mkdir(parents=True,exist_ok=True)\n"
                f" (d/'harness'/'gpu_gen.py').write_text({child!r})\n"
                " return {'harness/gpu_gen.py':'b'*64}\n"
                "H.source_checkout=checkout\n"
                "sys.modules['torch']=SimpleNamespace(version=SimpleNamespace(cuda='test'),cuda=SimpleNamespace("
                "is_available=lambda: True,get_device_name=lambda _: 'test',"
                "get_device_properties=lambda _: SimpleNamespace(total_memory=80)))\n"
                "sys.argv=['hf_run','a'*40,'--model','Qwen/Qwen3-1.7B-Base','--bench','math']\n"
                "raise SystemExit(H.main())\n")
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(Path(H.__file__).parent) + os.pathsep + environment.get("PYTHONPATH", "")
            logfile = root / "logs.txt"
            with logfile.open("w") as log:
                wrapper = subprocess.Popen([sys.executable, "-c", bootstrap, str(root)], env=environment,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    deadline = time.monotonic() + 8
                    while not ((out / "PIDS.json").exists() and (out / "grandchild-ready").exists()):
                        if wrapper.poll() is not None or time.monotonic() > deadline:
                            self.fail("test process failed to start: " + logfile.read_text())
                        time.sleep(0.01)
                    os.kill(wrapper.pid, signal.SIGTERM)
                    self.assertEqual(wrapper.wait(timeout=8), 128 + signal.SIGTERM)
                finally:
                    if wrapper.poll() is None:
                        wrapper.kill()
                        wrapper.wait(timeout=3)
                    if (out / "PIDS.json").exists():
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(json.loads((out / "PIDS.json").read_text())["child"], signal.SIGKILL)
            saved = json.loads((out / "JOB_RECEIPT.json").read_text())
            self.assertEqual(saved["status"], "terminated")
            self.assertEqual(saved["termination_signal"], signal.SIGTERM)
            self.assertEqual(saved["child_exit_code"], -signal.SIGKILL)
            self.assertTrue(saved["artifact_export_complete"])
            self.assertFalse(saved["scope_complete"])
            self.assertEqual((out / "grandchild-terminated").read_text(), "SIGTERM")
            self.assertIn("PRLM_ARTIFACT_END ", logfile.read_text())
            self.assertIn('"exit_code": 143', logfile.read_text())


if __name__ == "__main__":
    unittest.main()
