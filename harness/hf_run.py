# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.24.1", "numpy==2.5.3", "huggingface_hub==2.6.0", "safetensors==0.8.0", "pyarrow==26.0.1", "sympy==1.14.0", "math-verify==0.8.0"]
# ///
"""Bounded Hugging Face entry point; immutable source, log receipts, optional mounted output.

hf_run.py SOURCE_SHA [--limit 2] [--batch 64] [--seconds 16800]
Optional --model REPO --bench math select one declared model/benchmark,
including its reward scores. Cross-cohort scoring runs after verified retrieval.
The provider's timeout must exceed --seconds plus download/export time. This script
never launches another paid job. --output-dir /output --require-mounted-output
requires an observed mount before model work. This does not attest remote storage
durability. Cooperative termination attempts a bounded final archive; hard kills
can prevent cleanup and export. Mounted output also receives an initial receipt.
"""
import argparse
import concurrent.futures
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
import uuid

WORK_ROOT = "/tmp/prlm-job"
CHILD_TERM_GRACE_SECONDS = 10
CHILD_KILL_WAIT_SECONDS = 5
FINAL_EXPORT_SECONDS = 45
SOURCE_PROFILE = "persistent-v2"


class TerminationRequested(BaseException):
    def __init__(self, signum):
        self.signum = signum


class ExportTimeout(TimeoutError):
    pass


def save_receipt(out, receipt):
    """Atomic local replacement; mounted backend persistence is not attested."""
    path = out / "JOB_RECEIPT.json"
    temporary = out / "JOB_RECEIPT.json.tmp"
    with temporary.open("w") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def prepare_attempt(out, args):
    """Preserve interrupted receipts before explicitly resuming the same source.

    The caller must ensure that no earlier provider Job is still active. The
    generator separately verifies every reused checkpoint's full recipe/hash.
    Validation happens before replacing the previous attempt's receipt.
    """
    previous_path = out / "JOB_RECEIPT.json"
    if not previous_path.exists():
        if args.resume:
            raise ValueError("--resume requires an existing JOB_RECEIPT.json")
        if any(out.iterdir()):
            raise ValueError("fresh output directory must be empty")
        return []
    if not args.resume:
        raise ValueError("existing output requires explicit --resume after the prior Job is terminal")
    if previous_path.is_symlink():
        raise ValueError("unsafe prior receipt")
    raw = previous_path.read_bytes()
    previous = json.loads(raw)
    old = previous.get("arguments", {})
    if previous.get("source_sha") != args.source_sha or any(old.get(k) != getattr(args, k) for k in ("model", "bench", "batch", "limit")):
        raise ValueError("resume cannot mix source, model, benchmark, batch, or smoke scope")
    if previous.get("scope_complete") is True:
        raise ValueError("previous generation scope is already complete")
    history = previous.get("prior_attempts", [])
    previous_id = previous.get("attempt_id")
    if not isinstance(history, list) or len(history) >= 64 or not isinstance(previous_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", previous_id):
        raise ValueError("invalid prior attempt chain")
    for entry in history:
        if not isinstance(entry, dict) or not isinstance(entry.get("attempt_id"), str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", entry["attempt_id"]):
            raise ValueError("invalid archived attempt identity")
        name = f"attempts/{entry['attempt_id']}.json"
        path = out / name
        if entry.get("receipt") != name or path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry.get("sha256"):
            raise ValueError("archived attempt receipt is missing or changed")
    history_ids = [entry["attempt_id"] for entry in history]
    if len(set(history_ids)) != len(history_ids) or previous_id in history_ids:
        raise ValueError("duplicate prior attempt identity")
    if args.attempt_id in {previous_id} | {r.get("attempt_id") for r in history}:
        raise ValueError("resume requires a fresh attempt ID")
    directory = out / "attempts"
    if directory.is_symlink():
        raise ValueError("unsafe attempt archive directory")
    directory.mkdir(exist_ok=True)
    target = directory / f"{previous_id}.json"
    if target.exists() and (target.is_symlink() or target.read_bytes() != raw):
        raise ValueError("prior receipt archive conflicts")
    if not target.exists():
        with target.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    return history + [{"attempt_id": previous_id, "receipt": target.relative_to(out).as_posix(),
                       "sha256": hashlib.sha256(raw).hexdigest()}]


def retained_files(out):
    files = [path.name for path in sorted(out.iterdir())
             if path.is_file() and not path.name.endswith(".tmp") and path.name != "ARTIFACT_MANIFEST.json"]
    files += [path.relative_to(out).as_posix() for path in sorted((out / "attempts").glob("*.json"))]
    return files


def save_artifact_manifest(out, receipt):
    """Bind retained bytes; offline collection must independently retrieve them."""
    files = {}
    for name in retained_files(out):
        if name == "JOB_RECEIPT.json":          # final receipt changes after export
            continue
        path = out / name
        if path.is_symlink():
            raise ValueError("unsafe retained artifact")
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        files[name] = {"sha256": sha, "bytes": path.stat().st_size}
    manifest = {"schema": "prlm.hf.retained.v1", "source_sha": receipt["source_sha"],
                "attempt_id": receipt["attempt_id"], "files": files}
    manifest["manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    temporary = out / "ARTIFACT_MANIFEST.json.tmp"
    with temporary.open("w") as stream:
        json.dump(manifest, stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, out / "ARTIFACT_MANIFEST.json")
    return manifest


def save_checkpoint_identities(out):
    checkpoints = {}
    for path in sorted((out / "checkpoints").rglob("*.json")):
        record = json.loads(path.read_text())
        checkpoints[path.relative_to(out).as_posix()] = {
            "input_sha256": record["input_sha256"], "row_sha256": record["row_sha256"],
            "ids": [row["index"] for row in record["rows"]]}
    temporary = out / "CHECKPOINT_IDENTITIES.json.tmp"
    with temporary.open("w") as stream:
        json.dump(checkpoints, stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, out / "CHECKPOINT_IDENTITIES.json")


def stop_process_group(process):
    """Bounded cooperative shutdown, then kill any remaining group members."""
    if process is None:
        return None
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=CHILD_TERM_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    # A leader can exit before its grandchildren. Kill the remaining group too.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    try:
        return process.wait(timeout=CHILD_KILL_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        return None


@contextlib.contextmanager
def bounded_export(seconds):
    """Bound the final export attempt; SIGKILL/provider teardown cannot be caught."""
    def expired(signum, frame):
        raise ExportTimeout(f"final artifact export exceeded {seconds} seconds")
    previous_handler = signal.signal(signal.SIGALRM, expired)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0]:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def download(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "PRLM-reproducible-evaluation"}), timeout=90) as response:
                return response.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def source_checkout(sha, dest):
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("an exact 40-character Git source commit is required")
    tree = json.loads(download(f"https://api.github.com/repos/clpi/deterministic-llms/git/trees/{sha}?recursive=1"))
    if tree.get("truncated"):
        raise ValueError("truncated source tree")
    entries = [x for x in tree["tree"] if x["type"] == "blob" and
               ((x["path"].startswith("harness/") and x["path"].endswith(".py")) or
                (x["path"].startswith("tasks/") and x["path"].endswith(".json")) or
                x["path"] == "out/value/final/CERTIFY.json")]
    def one(entry):
        path = dest / entry["path"]
        data = download(f"https://raw.githubusercontent.com/clpi/deterministic-llms/{sha}/{entry['path']}")
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != entry["sha"]:
            raise ValueError(f"Git blob digest mismatch: {entry['path']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return entry["path"], hashlib.sha256(data).hexdigest()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(one, entries))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source_sha")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seconds", type=int, default=16800)
    ap.add_argument("--model")
    ap.add_argument("--bench", choices=["math", "gsm8k"])
    ap.add_argument("--output-dir", help="Absolute output directory; use the mount root with --require-mounted-output")
    ap.add_argument("--require-mounted-output", action="store_true", help="Fail before model work unless os.path.ismount(output_dir) is true")
    ap.add_argument("--attempt-id", default=uuid.uuid4().hex, help="Unique label for this bounded provider Job")
    ap.add_argument("--resume", action="store_true", help="Reuse the exact prior source/recipe after its Job is terminal")
    ap.add_argument("--export-mode", choices=("logs", "mounted", "checkpoints"), default="logs",
                    help="checkpoints streams small bounded frames; mounted writes a digest manifest")
    args = ap.parse_args()
    if args.seconds <= 0 or args.batch <= 0 or (args.limit is not None and args.limit <= 0):
        ap.error("positive runtime, batch, and smoke limit required")
    if args.bench and not args.model:
        ap.error("--bench requires --model")
    if args.output_dir is not None and not Path(args.output_dir).is_absolute():
        ap.error("--output-dir must be an absolute path")
    if args.require_mounted_output and args.output_dir is None:
        ap.error("--require-mounted-output requires an explicit --output-dir")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", args.attempt_id):
        ap.error("invalid --attempt-id")
    if args.export_mode == "mounted" and not args.require_mounted_output:
        ap.error("mounted export requires --require-mounted-output")
    root = Path(WORK_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    out = Path(args.output_dir) if args.output_dir is not None else root / "results"
    out.mkdir(parents=True, exist_ok=True)
    mounted = os.path.ismount(out)
    try:
        history = prepare_attempt(out, args)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        ap.error(str(exc))
    begun = time.time()
    receipt = {"schema": "prlm.hf.job.v2", "source_profile": SOURCE_PROFILE,
               "source_sha": args.source_sha, "started_unix": begun, "arguments": vars(args),
               "attempt_id": args.attempt_id, "prior_attempts": history,
               "production": args.limit is None, "complete": False,
               "scope_complete": False, "campaign_complete": False,
               "status": "initializing", "exit_code": None, "python": sys.version,
               "output_directory": str(out), "mount_required": args.require_mounted_output,
               "mount_observed": mounted,
               "persistence_mode": "requested_mounted_volume" if args.output_dir is not None and mounted else "ephemeral/final_logs_only",
               "durability_guaranteed": False,
               "persistence_scope": "Mount presence is checked with os.path.ismount; remote backend, synchronization and retention are not verified. Hard kills can prevent final export.",
               "artifact_export_complete": None, "artifact_export_status": "not_attempted",
               "export_mode": args.export_mode, "retained_manifest_sha256": None,
               "transport_mode": "checkpoint_frames" if args.export_mode == "checkpoints" else args.export_mode,
               "final_export_timeout_seconds": FINAL_EXPORT_SECONDS}
    code, process = 1, None
    termination = {"signal": None, "finalizing": False}
    def terminated(signum, frame):
        termination["signal"] = termination["signal"] or signum
        if not termination["finalizing"]:
            raise TerminationRequested(signum)
    previous_signals = {s: signal.signal(s, terminated) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        # Persist source intent before downloads/model imports/subprocess launch.
        save_receipt(out, receipt)
        if args.require_mounted_output and not mounted:
            raise RuntimeError("required mounted output is not an observed filesystem mount")
        token_path = Path(os.environ.get("HF_TOKEN_PATH", str(Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "token")))
        if any(os.environ.get(k) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")) or token_path.exists():
            raise RuntimeError("model workers must not receive a Hugging Face credential")
        receipt["packages"] = {p: importlib.metadata.version(p) for p in
                    ("torch", "transformers", "numpy", "huggingface_hub", "safetensors", "pyarrow", "sympy", "math-verify")}
        receipt["source_files"] = source_checkout(args.source_sha, root / "source")
        sys.path.insert(0, str(root / "source" / "harness"))
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("GPU job has no available CUDA device")
        receipt["device"] = torch.cuda.get_device_name(0)
        receipt["cuda"] = torch.version.cuda
        receipt["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        print("PRLM_JOB_START " + json.dumps({k: v for k, v in receipt.items() if k != "source_files"}, sort_keys=True), flush=True)
        cmd = [sys.executable, "-u", str(root / "source" / "harness" / "gpu_gen.py")]
        cmd += ["model", args.model, str(out), "--with-prm"] if args.model else ["all", str(out)]
        cmd += ["--batch", str(args.batch)]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        if args.bench:
            cmd += ["--bench", args.bench]
        if args.export_mode == "checkpoints":
            cmd += ["--checkpoint-stream"]
        receipt["status"] = "launching"
        save_receipt(out, receipt)
        process = subprocess.Popen(cmd, start_new_session=True)
        receipt["status"] = "running"
        save_receipt(out, receipt)
        try:
            child_code = process.wait(timeout=args.seconds)
            receipt["child_exit_code"] = child_code
            code = child_code if child_code >= 0 else 128 - child_code
        except subprocess.TimeoutExpired:
            receipt["timeout"] = True
            receipt["child_exit_code"] = stop_process_group(process)
            code = 124
        receipt["status"] = "completed" if code == 0 else "timed_out" if code == 124 else "failed"
        receipt["scope_complete"] = code == 0 and args.limit is None
        receipt["campaign_complete"] = receipt["scope_complete"] and args.model is None
        receipt["complete"] = receipt["campaign_complete"]
    except TerminationRequested as exc:
        termination["finalizing"] = True
        code = 128 + exc.signum
        receipt["status"] = "terminated"
        receipt["termination_signal"] = exc.signum
        receipt["termination_signal_name"] = signal.Signals(exc.signum).name
        receipt["child_exit_code"] = stop_process_group(process)
    except BaseException as exc:
        receipt["error"] = repr(exc)
        receipt["status"] = "failed"
        if process is not None:
            receipt["child_exit_code"] = stop_process_group(process)
        traceback.print_exc()
    finally:
        termination["finalizing"] = True
        try:
            if termination["signal"] is not None:
                code = 128 + termination["signal"]
                receipt.update(status="terminated", termination_signal=termination["signal"],
                               termination_signal_name=signal.Signals(termination["signal"]).name)
            if code:
                receipt.update(scope_complete=False, campaign_complete=False, complete=False)
            receipt["exit_code"] = code
            receipt["elapsed_seconds"] = time.time() - begun
            receipt["artifact_export_status"] = "in_progress"
            with bounded_export(FINAL_EXPORT_SECONDS):
                save_receipt(out, receipt)
                from hf_receipts import emit_artifact
                save_checkpoint_identities(out)
                manifest = save_artifact_manifest(out, receipt)
                receipt["retained_manifest_sha256"] = manifest["manifest_sha256"]
                save_receipt(out, receipt)
                if args.export_mode == "logs":
                    emit_artifact(out, files=retained_files(out) + ["ARTIFACT_MANIFEST.json"], chunk_bytes=9 * 1024)
                elif args.export_mode == "checkpoints":
                    from hf_checkpoint_stream import emit_terminal
                    emit_terminal(out)
                else:
                    print("PRLM_RETAINED_MANIFEST " + json.dumps(manifest, sort_keys=True), flush=True)
            receipt.update(artifact_export_complete=args.export_mode != "mounted",
                           artifact_export_status="succeeded" if args.export_mode != "mounted" else "not_requested_mounted_manifest")
        except Exception as exc:
            traceback.print_exc()
            code = code or 2                    # preserve signal/timeout failures
            receipt.update(artifact_export_complete=False, artifact_export_error=repr(exc),
                           artifact_export_status="timed_out" if isinstance(exc, ExportTimeout) else "failed",
                           scope_complete=False, campaign_complete=False, complete=False)
            if receipt["status"] == "completed":
                receipt["status"] = "export_failed"
        finally:
            try:
                if termination["signal"] is not None:
                    code = 128 + termination["signal"]
                    receipt.update(status="terminated", termination_signal=termination["signal"],
                                   termination_signal_name=signal.Signals(termination["signal"]).name,
                                   scope_complete=False, campaign_complete=False, complete=False)
                receipt["exit_code"] = code
                receipt["elapsed_seconds"] = time.time() - begun
                # The archived receipt predates export completion; this final
                # mounted/local receipt and terminal record carry the outcome.
                with bounded_export(5):
                    save_receipt(out, receipt)
                    print("PRLM_JOB_END " + json.dumps({k: v for k, v in receipt.items() if k != "source_files"}, sort_keys=True), flush=True)
            except Exception as exc:
                code = code or 2
                receipt.update(exit_code=code, terminal_receipt_error=repr(exc),
                               scope_complete=False, campaign_complete=False, complete=False)
                if receipt["status"] == "completed":
                    receipt["status"] = "receipt_failed"
                # Storage or stdout can disappear during teardown. Preserve the
                # original nonzero status even if this last report cannot leave.
                with contextlib.suppress(Exception):
                    with bounded_export(1):
                        print("PRLM_JOB_END " + json.dumps({k: v for k, v in receipt.items() if k != "source_files"}, sort_keys=True), flush=True)
            finally:
                for signum, handler in previous_signals.items():
                    signal.signal(signum, handler)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
