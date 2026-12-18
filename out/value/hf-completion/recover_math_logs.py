"""Read original completed HF logs and replay missing authenticated receipt frames.

CPU transport only: no model generation and no writes to source job or repositories.
The injected credential is used only for the single authenticated HF logs request.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

SOURCE_JOB = "6b14d7f55f905d98005e8226"
SOURCE_SHA = "96f91c67d8d8ad0fb3221836a8e429a668f51b70"
TERMINAL_MANIFEST = "71b1a1fc81775e137ca3fee3dd3ad74ac5cf1ee505365883d99f7e183e902ae5"
HELPER_SHA = "b3fc416bbd6c48948009ad65d38af2f22911f87f0fe614ce78b63dac4180535a"
HELPER_URL = "https://raw.githubusercontent.com/clpi/deterministic-llms/" + SOURCE_SHA + "/harness/hf_receipts.py"
LOG_URL = "https://huggingface.co/api/jobs/clpi/" + SOURCE_JOB + "/logs?tail=2000"


def main():
    with tempfile.TemporaryDirectory(prefix="prlm-log-recovery-") as directory:
        root = Path(directory)
        helper = urllib.request.urlopen(HELPER_URL, timeout=30).read(100000)
        assert hashlib.sha256(helper).hexdigest() == HELPER_SHA, "helper digest mismatch"
        (root / "hf_receipts.py").write_bytes(helper)
        sys.path.insert(0, str(root))
        import hf_receipts as R

        token = os.environ.pop("HF_TOKEN")
        request = urllib.request.Request(LOG_URL, headers={"Authorization": "Bearer " + token, "Accept": "text/event-stream"})
        del token
        lines, total_bytes, terminal = [], 0, None
        with urllib.request.urlopen(request, timeout=15) as response:
            for physical in response:
                total_bytes += len(physical)
                assert total_bytes <= 64 * 1024 * 1024, "source log exceeds bounded read"
                if not physical.startswith(b"data: {"):
                    continue
                event = json.loads(physical[6:])
                data = event.get("data")
                assert isinstance(data, str), "unexpected event data"
                lines.extend(data.splitlines())
                if data.startswith("PRLM_JOB_END "):
                    terminal = json.loads(data[len("PRLM_JOB_END "):])
                    break
        del request
        assert terminal is not None, "original terminal receipt missing"
        assert terminal["source_sha"] == SOURCE_SHA
        assert terminal["retained_manifest_sha256"] == TERMINAL_MANIFEST
        assert terminal["scope_complete"] is True and terminal["child_exit_code"] == 0
        selected, current, receipts = [], None, []
        for line in R._logical_lines(lines):
            if line.startswith(R.BEGIN):
                current = [line]
            elif current is not None:
                current.append(line)
                if line.startswith(R.END):
                    digest = line[len(R.END):]
                    decoded = root / digest
                    R.decode_artifact(io.StringIO("\n".join(current) + "\n"), decoded)
                    meta = json.loads((decoded / "FRAME.json").read_text())
                    filename = meta.get("filename", "")
                    wanted = (filename == "verify-math-Qwen_Qwen3-1.7B-Base-gpu.jsonl" or
                              filename == "stackgen-math-Qwen_Qwen3-1.7B-Base-gpu.jsonl" and meta["start"] < 192)
                    if wanted:
                        assert meta["source_sha"] == SOURCE_SHA and meta["attempt_id"] == "math-1p7b-500-v2"
                        selected.extend(current)
                        receipts.append({"frame_id": digest, "filename": filename, "start": meta["start"], "ids": meta["ids"], "payload_sha256": meta["payload_sha256"]})
                    current = None
        expected = {("verify-math-Qwen_Qwen3-1.7B-Base-gpu.jsonl", i) for i in range(0, 500, 32)}
        expected |= {("stackgen-math-Qwen_Qwen3-1.7B-Base-gpu.jsonl", i) for i in range(0, 192, 32)}
        assert {(r["filename"], r["start"]) for r in receipts} == expected, "missing required original blocks"
        assert len(receipts) == len(expected), "duplicate original blocks"
        output = "\n".join(selected) + "\n"
        assert len(output.encode()) <= 3_500_000, "recovered frames exceed safe connector output"
        receipt = {"schema": "prlm.original-log-recovery.v1", "source_job_id": SOURCE_JOB, "source_sha": SOURCE_SHA,
                   "source_terminal_manifest_sha256": TERMINAL_MANIFEST, "helper_sha256": HELPER_SHA,
                   "source_physical_lines": len(lines), "source_event_bytes": total_bytes,
                   "selected_frames": receipts, "replayed_bytes": len(output.encode()),
                   "replayed_sha256": hashlib.sha256(output.encode()).hexdigest(), "new_inference": False}
        print("PRLM_LOG_RECOVERY_RECEIPT " + json.dumps(receipt, sort_keys=True), flush=True)
        print(output, end="", flush=True)
        print("PRLM_LOG_RECOVERY_COMPLETE " + json.dumps({"original_job": SOURCE_JOB, "frames": len(receipts), "sha256": receipt["replayed_sha256"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Deliberately avoid request representations, headers and environment values.
        print("PRLM_LOG_RECOVERY_FAILED " + json.dumps({"error_type": type(error).__name__}), flush=True)
        raise SystemExit(1)
