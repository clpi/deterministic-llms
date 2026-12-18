#!/usr/bin/env python3
"""Rebuild the selector with the exact recorded Idol executable and compare bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(compiler, lock=None):
    root = Path(__file__).resolve().parent
    record = json.loads((root / "SOURCE.json").read_text())
    compiler = Path(compiler).resolve()
    if sha256(compiler) != record["compiler"]["sha256"]:
        raise ValueError("compiler executable differs from the recorded binary pin")
    if sha256(root / "select.id") != record["source"]["sha256"]:
        raise ValueError("Idol source differs from the recorded source pin")
    if sha256(root / "select.wasm") != record["artifact"]["sha256"]:
        raise ValueError("checked-in Wasm differs from the recorded artifact pin")
    with tempfile.TemporaryDirectory(prefix="prlm-idol-rebuild-") as temporary:
        work = Path(temporary)
        (work / "select.id").write_bytes((root / "select.id").read_bytes())
        command = [str(compiler), *record["command"][1:]]
        if lock is not None:
            command = [str(Path(lock).resolve()), "--timeout", "30", "--", *command]
        subprocess.run(command, cwd=work, check=True, timeout=60)
        rebuilt = sha256(work / "select.wasm")
    if sha256(compiler) != record["compiler"]["sha256"]:
        raise ValueError("compiler executable changed during rebuild")
    if rebuilt != record["artifact"]["sha256"]:
        raise ValueError("rebuilt Wasm differs from the checked-in artifact")
    return {"verified": True, "source_sha256": record["source"]["sha256"],
            "wasm_sha256": rebuilt, "compiler_sha256": record["compiler"]["sha256"],
            "compiler_source_binary_mapping": record["compiler"]["source_binary_mapping"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True, help="exact Idol executable recorded in SOURCE.json")
    parser.add_argument("--lock", help="optional Idol checkout tools/node/dev/idol-lock")
    args = parser.parse_args()
    print(json.dumps(verify(args.compiler, args.lock), sort_keys=True))
