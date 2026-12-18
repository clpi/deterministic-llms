"""Token-free, two-job HF bucket persistence probe; uses only the Python stdlib.

First run ``write /output NONCE`` with a read-write bucket mounted at /output.
After that Job completes, run ``verify /output NONCE`` in a different Job.
Only the second successful read demonstrates recovery across those two Jobs;
neither os.path.ismount nor fsync alone attests a remote retention guarantee.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re


COHORT_DIRS = ("gsm8k-Qwen_Qwen3-0.6B-Base", "gsm8k-Qwen_Qwen3-1.7B-Base",
               "math-Qwen_Qwen3-1.7B-Base", "math-Qwen_Qwen3-4B-Base")


def atomic_write(path, data):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def probe(mode, output, nonce):
    root = Path(output)
    if mode not in ("write", "verify") or not re.fullmatch(r"[a-zA-Z0-9_-]{8,80}", nonce):
        raise ValueError("invalid mode or persistence nonce")
    if not root.is_absolute() or not os.path.ismount(root):
        raise ValueError("probe output must be an absolute observed mount root")
    token_names = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")
    if any(os.environ.get(name) for name in token_names):
        raise ValueError("probe refuses an injected Hugging Face token")
    token_path = Path(os.environ.get("HF_TOKEN_PATH", str(Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "token")))
    if token_path.exists():
        raise ValueError("probe refuses an available Hugging Face credential file")
    directory = root / "_persistence_probes" / nonce
    payload = hashlib.sha256(nonce.encode()).digest() * 2048
    identity = {"schema": "prlm.hf.persistence-probe.v1", "nonce": nonce,
                "payload_bytes": len(payload), "payload_sha256": hashlib.sha256(payload).hexdigest(),
                "cohort_directories": list(COHORT_DIRS)}
    manifest = (json.dumps(identity, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if mode == "write":
        if directory.exists():
            raise ValueError("probe nonce already exists; use a fresh nonce")
        directory.mkdir(parents=True)
        # Exercise the same close/fsync/rename pattern used by GPU checkpoints.
        atomic_write(directory / "payload.bin", b"first atomic version")
        atomic_write(directory / "payload.bin", payload)
        for name in COHORT_DIRS:
            (root / name).mkdir(exist_ok=True)
        atomic_write(directory / "MANIFEST.json", manifest)
    if (directory / "MANIFEST.json").read_bytes() != manifest:
        raise ValueError("persistence manifest mismatch")
    if (directory / "payload.bin").read_bytes() != payload:
        raise ValueError("persistence payload mismatch")
    if any(not (root / name).is_dir() for name in COHORT_DIRS):
        raise ValueError("cohort output directories are missing")
    return dict(identity, operation=mode, verified=True, mount_observed=True,
                credentials_injected=False, remote_retention_guaranteed=False,
                scope="Verification establishes only that the recorded bytes are readable in this invocation; pair a write Job with a distinct completed verify Job.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("write", "verify"))
    parser.add_argument("output")
    parser.add_argument("nonce")
    args = parser.parse_args()
    print("PRLM_PERSISTENCE " + json.dumps(probe(args.mode, args.output, args.nonce), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
