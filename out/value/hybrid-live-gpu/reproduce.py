"""Verify and replay the retained custom GPU exercise without loading a model."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "MANIFEST.json").read_text())
    for name, expected in manifest["files"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError("artifact identity mismatch: " + name)
    if args.verify_only:
        print("All retained hybrid GPU artifact identities verified")
        return 0
    with tempfile.TemporaryDirectory(prefix="prlm-hybrid-replay-") as temp:
        temp = Path(temp)
        source, raw = temp / "source", temp / "raw"
        source.mkdir(); raw.mkdir()
        with tarfile.open(ROOT / "SOURCE_SNAPSHOT.tar.gz", "r:gz") as archive:
            for member in archive:
                path = Path(member.name)
                if not member.isfile() or path.is_absolute() or ".." in path.parts:
                    raise ValueError("unsafe archived source")
                target = source / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())
        for path in (ROOT / "raw").glob("*.gz"):
            (raw / path.name[:-3]).write_bytes(gzip.decompress(path.read_bytes()))
        for name, expected in json.loads((raw / "SOURCE.json").read_text())["files"].items():
            if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
                raise ValueError("source pin mismatch")
        subprocess.run([sys.executable, str(source / "harness/hybrid_smoke.py"), "audit", str(raw)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
