"""Verify this complete secondary cohort and reproduce its three local scorers.

Run with the dependency versions in MANIFEST.json available on PYTHONPATH.
No model is loaded and no paid service is called. --verify-only checks saved
source/input/output identities without recomputing results.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BUNDLE = Path(__file__).resolve().parent
ROOT = BUNDLE.parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(manifest):
    for path, digest in manifest["source_sha256"].items():
        if sha(ROOT / path) != digest:
            raise ValueError("source differs from scored revision: " + path)
    for path, digest in manifest["output_sha256"].items():
        if sha(BUNDLE / path) != digest:
            raise ValueError("saved artifact differs: " + path)
    for name, identity in manifest["inputs"].items():
        path = BUNDLE / "raw" / (name + ".gz")
        if sha(path) != identity["gzip_sha256"]:
            raise ValueError("compressed raw artifact differs: " + name)
        raw = gzip.decompress(path.read_bytes())
        if len(raw) != identity["bytes"] or hashlib.sha256(raw).hexdigest() != identity["sha256"]:
            raise ValueError("uncompressed raw artifact differs: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    verify(manifest)
    if args.verify_only:
        print("Source, all 8 exact raw files, validation and saved results verified.")
        return
    with tempfile.TemporaryDirectory(prefix="prlm-gpu4b-replay-") as temporary:
        work = Path(temporary)
        source, empty = work / "raw", work / "empty"
        source.mkdir(); empty.mkdir()
        for name in manifest["inputs"]:
            (source / name).write_bytes(gzip.decompress((BUNDLE / "raw" / (name + ".gz")).read_bytes()))
        commands = [
            ("FIXED_BASELINES.json", ["fixed_math_baselines.py", str(source), str(BUNDLE / "VALIDATION.json"), str(work / "FIXED_BASELINES.json")]),
            ("STACK.json", ["stack_score.py", str(work / "STACK.json"), str(source), str(source), str(empty), str(source)]),
            ("HOLDOUT.json", ["frozen_holdout.py", str(work / "HOLDOUT.json"), str(source), str(source), str(empty), str(source)]),
        ]
        for name, command in commands:
            command[0] = str(ROOT / "harness" / command[0])
            with (work / (name + ".log")).open("w") as stream:
                subprocess.run([sys.executable] + command, cwd=ROOT, env=os.environ.copy(), stdout=stream, stderr=stream, check=True)
            if json.loads((work / name).read_text()) != json.loads((BUNDLE / name).read_text()):
                raise ValueError("recomputed result differs: " + name)
        verify(manifest)  # Reject concurrent edits during the replay.
    print("All three complete secondary-cohort results reproduce exactly.")


if __name__ == "__main__":
    main()
