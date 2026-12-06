# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.24.1", "numpy==2.5.3", "huggingface_hub==2.6.0", "safetensors==0.8.0", "pyarrow==26.0.1", "sympy==1.14.0", "math-verify==0.8.0"]
# ///
"""Bounded Hugging Face entry point; immutable source, durable log receipts, no write token.

hf_run.py SOURCE_SHA [--limit 2] [--batch 64] [--seconds 16800]
Optional --model REPO --bench math select one declared model/benchmark,
including its reward scores. Cross-cohort scoring runs after verified retrieval.
The provider's timeout must exceed --seconds plus download/export time. This script
never launches another paid job. Logs include a verified archive even on failure.
"""
import argparse
import concurrent.futures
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
    args = ap.parse_args()
    if args.seconds <= 0 or args.batch <= 0 or (args.limit is not None and args.limit <= 0):
        ap.error("positive runtime, batch, and smoke limit required")
    if args.bench and not args.model:
        ap.error("--bench requires --model")
    root = Path("/tmp/prlm-job")
    root.mkdir(exist_ok=True)
    out = root / "results"
    out.mkdir(exist_ok=True)
    begun = time.time()
    receipt = {"source_sha": args.source_sha, "started_unix": begun, "arguments": vars(args),
               "production": args.limit is None, "complete": False,
               "scope_complete": False, "campaign_complete": False,
               "python": sys.version, "packages": {p: importlib.metadata.version(p) for p in
                    ("torch", "transformers", "numpy", "huggingface_hub", "safetensors", "pyarrow", "sympy", "math-verify")}}
    code = 1
    try:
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
        process = subprocess.Popen(cmd, start_new_session=True)
        try:
            code = process.wait(timeout=args.seconds)
        except subprocess.TimeoutExpired:
            receipt["timeout"] = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
        receipt["scope_complete"] = code == 0 and args.limit is None
        receipt["campaign_complete"] = receipt["scope_complete"] and args.model is None
        receipt["complete"] = receipt["campaign_complete"]
    except BaseException as exc:
        receipt["error"] = repr(exc)
        traceback.print_exc()
    finally:
        receipt["exit_code"] = code
        receipt["elapsed_seconds"] = time.time() - begun
        (out / "JOB_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))
        try:
            from hf_receipts import emit_artifact
            # Completed checkpoints duplicate the canonical aggregate rows. Save
            # their identities without a second copy of all generated text.
            checkpoints = {}
            for path in sorted((out / "checkpoints").rglob("*.json")):
                record = json.loads(path.read_text())
                checkpoints[path.relative_to(out).as_posix()] = {
                    "input_sha256": record["input_sha256"],
                    "row_sha256": record["row_sha256"],
                    "ids": [row["index"] for row in record["rows"]],
                }
            (out / "CHECKPOINT_IDENTITIES.json").write_text(json.dumps(checkpoints, sort_keys=True))
            # Aggregates are rewritten atomically after each checkpoint, including
            # interrupted jobs; retrieval preserves every completed aggregate.
            files = [path.name for path in sorted(out.iterdir()) if path.is_file()]
            emit_artifact(out, files=files, chunk_bytes=9 * 1024)
        except Exception:
            traceback.print_exc()
            code = 2
        print("PRLM_JOB_END " + json.dumps({k: v for k, v in receipt.items() if k != "source_files"}, sort_keys=True), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
