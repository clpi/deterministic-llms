"""Small stdlib bootstrap for a pinned offline Nemotron worker. No job creation.

python nemotron_run.py SOURCE_SHA --phase smoke --outdir /tmp/nemotron-out --seconds 900

Launch this full Python command in the exact image declared by the frozen
contract. HF Jobs runs it directly, so no API server or exposed port is needed.
The provider hard timeout must cover this worker plus source/export grace time.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import urllib.request

FILES = ("harness/nemotron_eval.py", "harness/nemotron_run.py", "harness/selective_policy.py",
         "harness/hf_receipts.py", "harness/hf_checkpoint_stream.py", "harness/hf_run.py",
         "tasks/NEMOTRON_MATH_CONTRACT.json",
         "tasks/NEMOTRON_MATH_RUNTIME_AMENDMENT.json", "tasks/NEMOTRON_IMAGE_RECEIPT.json",
         "tasks/NEMOTRON_CUSTOM_CONTRACT.json")


def fetch_source(source_sha, destination):
    if not re.fullmatch(r"[0-9a-f]{40}", source_sha):
        raise ValueError("full immutable source SHA required")
    root, hashes = Path(destination), {}
    for name in FILES:
        url = f"https://raw.githubusercontent.com/clpi/deterministic-llms/{source_sha}/{name}"
        with urllib.request.urlopen(url, timeout=45) as response:
            raw = response.read(2 * 1024 * 1024)
        if len(raw) >= 2 * 1024 * 1024:
            raise ValueError("source file exceeds expected bound")
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    manifest = {"source_sha": source_sha, "files": hashes}
    (root / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_sha")
    p.add_argument("--phase", choices=("smoke", "primary", "secondary", "custom"), required=True)
    p.add_argument("--outdir", default="/tmp/nemotron-out")
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--dataset")
    p.add_argument("--input-jsonl")
    p.add_argument("--regime", choices=("greedy", "sampled"), default="greedy")
    p.add_argument("--attempt-id")
    p.add_argument("--export-mode", choices=("checkpoints", "logs", "local"), default="checkpoints")
    p.add_argument("--require-mounted-output", action="store_true")
    args = p.parse_args()
    if not 1 <= args.seconds <= 86400:
        raise ValueError("bounded runtime required")
    source = Path(tempfile.mkdtemp(prefix="prlm-nemotron-source-"))
    manifest = fetch_source(args.source_sha, source)
    print(json.dumps({"nemotron_source_sha": args.source_sha, "source_files": manifest["files"]}), flush=True)
    command = [sys.executable, "-u", str(source / "harness/nemotron_eval.py"), "run",
               "--source-sha", args.source_sha, "--phase", args.phase,
               "--outdir", str(Path(args.outdir).resolve()), "--seconds", str(args.seconds),
               "--export-mode", args.export_mode]
    if args.attempt_id:
        command += ["--attempt-id", args.attempt_id]
    if args.dataset:
        command += ["--dataset", str(Path(args.dataset).resolve())]
    if args.input_jsonl:
        command += ["--input-jsonl", str(Path(args.input_jsonl).resolve()), "--regime", args.regime]
    if args.require_mounted_output:
        command += ["--require-mounted-output"]
    child = subprocess.Popen(command, cwd=source, start_new_session=True)
    def terminate_child(signum, frame):
        if child.poll() is None:
            try:
                os.killpg(child.pid, signum)
                child.wait(timeout=45)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate_child)
    signal.signal(signal.SIGINT, terminate_child)
    try:
        return child.wait(timeout=args.seconds + 60)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            return child.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
            print("NEMOTRON_WORKER_KILLED_AFTER_EXPORT_GRACE", flush=True)
            return 124
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
