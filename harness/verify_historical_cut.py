"""Verify frozen HF evidence against its reviewed historical code, offline.

The old cut intentionally binds source files and documentation. Development
must not rewrite that manifest to bless new source. This gate checks current
immutable evidence bytes, then executes the original complete verifier and
optional scorer-identity check from the exact reviewed Git commit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile


PIN = "578aab0bb86667ef5bab2351d87747887dd9befb"
MANIFEST = "out/value/hf-completion/SHA256SUMS.json"
MANIFEST_SHA256 = "19147f8c92f3d22b4ef2ace667a0e33743f51a87d98fe2c709366be141e8c962"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(name):
    require(type(name) is str and name, "empty evidence path")
    path = PurePosixPath(name)
    require(str(path) == name and not path.is_absolute() and ".." not in path.parts and "\\" not in name,
            "unsafe evidence path")
    return path


def verify_present_evidence(root, manifest):
    """Current historical outputs and registered experiment contracts stay fixed."""
    require(type(manifest) is dict and type(manifest.get("files")) is dict and manifest["files"],
            "nonempty historical manifest required")
    count, size = 0, 0
    for name, identity in manifest["files"].items():
        relative = safe_path(name)
        if relative.parts[0] not in ("out", "tasks"):
            continue
        require(type(identity) is dict and type(identity.get("bytes")) is int
                and identity["bytes"] >= 0 and type(identity.get("sha256")) is str,
                "malformed frozen evidence identity")
        path = root / relative
        require(path.is_file() and not path.is_symlink(), "missing regular frozen evidence: " + name)
        # Reject a symlinked ancestor as well as a symlinked file.
        require(all(not (root / Path(*relative.parts[:i])).is_symlink()
                    for i in range(1, len(relative.parts))), "symlinked frozen evidence ancestor")
        raw = path.read_bytes()
        require(len(raw) == identity["bytes"] and hashlib.sha256(raw).hexdigest() == identity["sha256"],
                "current frozen evidence differs: " + name)
        count += 1
        size += len(raw)
    return {"files": count, "bytes": size}


def verify(root, *, audit=False, scoring=False):
    root = Path(root).resolve()
    raw = (root / MANIFEST).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MANIFEST_SHA256, "reviewed historical manifest was changed")
    manifest = json.loads(raw)
    current = verify_present_evidence(root, manifest)
    commit = subprocess.check_output(["git", "rev-parse", "--verify", PIN + "^{commit}"], cwd=root, text=True).strip()
    require(commit == PIN, "reviewed historical commit unavailable")
    with tempfile.TemporaryDirectory(prefix="prlm-historical-") as directory:
        base = Path(directory)
        archive, checkout = base / "cut.tar", base / "cut"
        checkout.mkdir()
        with archive.open("wb") as stream:
            # The reviewed manifest is the complete executable evidence closure.
            # Archiving unrelated historical model/checkpoint files would waste
            # disk and would not strengthen this cut's verification.
            paths = sorted({MANIFEST, *(str(safe_path(name)) for name in manifest["files"])})
            subprocess.run(["git", "--literal-pathspecs", "archive", "--format=tar", PIN, "--", *paths],
                           cwd=root, stdout=stream, check=True)
        with tarfile.open(archive) as stream:
            stream.extractall(checkout, filter="data")
        require((checkout / MANIFEST).read_bytes() == raw, "current manifest differs from pinned commit")
        evidence = checkout / "out/value/hf-completion"
        command = [sys.executable, str(evidence / "verify.py")]
        if audit:
            command.append("--audit")
        subprocess.run(command, cwd=checkout, check=True)
        if scoring:
            subprocess.run([sys.executable, str(evidence / "reproduce_scoring.py"), "--verify-only"],
                           cwd=checkout, check=True)
    result = {"verified": True, "historical_commit": PIN, "current_immutable_evidence": current,
              "historical_analysis_reexecuted": audit, "scoring_bundle_verified": scoring,
              "current_implementation_qualified_by_historical_results": False}
    print(json.dumps(result, sort_keys=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--scoring", action="store_true")
    args = parser.parse_args()
    verify(Path(__file__).resolve().parents[1], audit=args.audit, scoring=args.scoring)


if __name__ == "__main__":
    main()
