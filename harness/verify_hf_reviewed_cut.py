"""Verify the unchanged HF evidence cut with its reviewed historical sources.

The old manifest also pins mutable project documentation and runtime sources.
This wrapper first checks the CURRENT scientific dependency closure with the
unchanged original verifier, then supplies the exact historical project sources
in an isolated temporary view. Every non-source manifest member remains the
CURRENT regular file, hardlinked into that view. There is no mismatch fallback,
new scientific result, network operation, or model call.

Trust remains the reviewed Git pin. The additional descriptor and text snapshot
preserve the historical source cut; they do not replace or regenerate the old
manifest, verifier, scientific contracts, raw artifacts, or saved results.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tempfile
import types


ROOT = Path(__file__).resolve().parents[1]
REVIEWED_COMMIT = "578aab0bb86667ef5bab2351d87747887dd9befb"
REVIEWED_TREE = "f8a5b5f2840d7fe1b4f1939d2d5874749b5c2ff2"
MANIFEST_PATH = "out/value/hf-completion/SHA256SUMS.json"
MANIFEST_SHA256 = "19147f8c92f3d22b4ef2ace667a0e33743f51a87d98fe2c709366be141e8c962"
VERIFIER_PATH = "out/value/hf-completion/verify.py"
VERIFIER_SHA256 = "ef65cb4b2191dd412eaaa620662474fd21f512decb3e71bce25c7411187e4377"
DESCRIPTOR_PATH = "out/value/hf-reviewed-cut/REVIEWED_CUT.json"
DESCRIPTOR_SHA256 = "b271611970860935e1eec2968165e8ed800d53bf04f3d756ac1750327329633a"
SNAPSHOT_PATH = "out/value/hf-reviewed-cut/REVIEWED_SOURCE.json"
INVENTORY_RULE = "exact original manifest paths outside out/ and replay/"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def _regular(root, name):
    require(type(name) is str and bool(name), "nonempty reviewed-cut path required")
    relative = PurePosixPath(name)
    require(str(relative) == name and not relative.is_absolute() and ".." not in relative.parts
            and "\\" not in name and relative.parts, "invalid reviewed-cut path")
    current = root
    for part in relative.parts:
        current = current / part
        require(not current.is_symlink(), "symlink in reviewed-cut path: " + name)
    require(current.is_file() and stat.S_ISREG(current.stat().st_mode), "missing regular reviewed-cut file: " + name)
    return current


def _identity(raw, record, label):
    require(type(record) is dict and type(record.get("bytes")) is int
            and record["bytes"] == len(raw) and record.get("sha256") == sha256(raw),
            "reviewed-cut bytes differ: " + label)


def _snapshot(root, descriptor, manifest):
    """Validate exact inventory and every member against the ORIGINAL manifest."""
    metadata = descriptor["snapshot"]
    require(metadata["path"] == SNAPSHOT_PATH and metadata["encoding"] == "utf-8-text-map",
            "unexpected historical source snapshot")
    raw = _regular(root, SNAPSHOT_PATH).read_bytes()
    _identity(raw, metadata, SNAPSHOT_PATH)
    value = json.loads(raw)
    require(type(value) is dict and set(value) == {"schema", "reviewed_commit", "reviewed_tree", "original_manifest_sha256", "files"}
            and value["schema"] == "prlm.hf-reviewed-source-snapshot.v1"
            and value["reviewed_commit"] == REVIEWED_COMMIT and value["reviewed_tree"] == REVIEWED_TREE
            and value["original_manifest_sha256"] == MANIFEST_SHA256, "historical source snapshot has another reviewed identity")
    expected = {name: record for name, record in manifest["files"].items()
                if not name.startswith(("out/", "replay/"))}
    require(type(value["files"]) is dict and set(value["files"]) == set(expected)
            and metadata["members"] == expected and metadata["member_count"] == len(expected),
            "historical source inventory differs from exact original manifest")
    require(metadata["source_bytes"] == sum(record["bytes"] for record in expected.values()),
            "historical source byte count differs")
    sources = {}
    for name, text in value["files"].items():
        require(type(text) is str, "historical source member must be exact UTF-8 text: " + name)
        data = text.encode("utf-8")
        _identity(data, expected[name], name)
        sources[name] = data
    return sources


def load_reviewed(root):
    """Check original bytes BEFORE executing any original verification code."""
    root = Path(root).resolve()
    manifest_raw = _regular(root, MANIFEST_PATH).read_bytes()
    require(sha256(manifest_raw) == MANIFEST_SHA256, "original HF manifest changed")
    manifest = json.loads(manifest_raw)
    require(manifest["schema"] == "prlm.hf-completion-cut.v1" and type(manifest["files"]) is dict
            and manifest["files"], "original HF manifest inventory is empty")
    verifier_raw = _regular(root, VERIFIER_PATH).read_bytes()
    require(sha256(verifier_raw) == VERIFIER_SHA256, "original HF verifier changed")
    _identity(verifier_raw, manifest["files"][VERIFIER_PATH], VERIFIER_PATH)
    descriptor_raw = _regular(root, DESCRIPTOR_PATH).read_bytes()
    require(sha256(descriptor_raw) == DESCRIPTOR_SHA256, "reviewed source descriptor changed")
    descriptor = json.loads(descriptor_raw)
    require(descriptor["schema"] == "prlm.hf-reviewed-source-view.v1"
            and descriptor["reviewed_commit"] == REVIEWED_COMMIT and descriptor["reviewed_tree"] == REVIEWED_TREE
            and descriptor["inventory_rule"] == INVENTORY_RULE, "unexpected historical source cut")
    require(descriptor["original_manifest"]["path"] == MANIFEST_PATH
            and descriptor["original_verifier"]["path"] == VERIFIER_PATH, "original verification paths changed")
    _identity(manifest_raw, descriptor["original_manifest"], MANIFEST_PATH)
    _identity(verifier_raw, descriptor["original_verifier"], VERIFIER_PATH)
    sources = _snapshot(root, descriptor, manifest)
    # Execute the exact checked bytes, avoiding a file-read race in an importer.
    original = types.ModuleType("_reviewed_hf_original")
    original.__file__ = str(root / VERIFIER_PATH)
    exec(compile(verifier_raw, original.__file__, "exec"), original.__dict__)
    require(original.ROOT == root, "original verifier is not rooted in the current checkout")
    return manifest, descriptor, sources, original


def current_scientific_closure(root, manifest, original):
    """Original contract extraction and hash checks over CURRENT files only."""
    required = original._required_records()
    require(set(required) <= set(manifest["files"]), "current scientific closure escapes the original reviewed manifest")
    for name in required:
        _regular(root, name)
    files = {name: manifest["files"][name] for name in required}
    count = original._verify_files(files, required)
    return required, {"files": len(required), "bytes": count,
        "current_source_paths": sorted(name for name in required if not name.startswith(("out/", "replay/")))}


def current_experiment_contracts(root, manifest, original):
    """Preserve every campaign contract/document pinned by the original cut."""
    names = {name for name in manifest["files"] if name.startswith("tasks/")}
    for name in names:
        _regular(root, name)
    files = {name: manifest["files"][name] for name in names}
    size = original._verify_files(files, files)
    return {"files": len(names), "bytes": size, "paths": sorted(names)}


@contextmanager
def historical_view(root, manifest, sources):
    """Only exact archived source members replace current paths; no fallback."""
    # Same-filesystem staging makes hardlinks explicit; unsupported filesystems
    # fail instead of silently supplying copied or alternate evidence.
    with tempfile.TemporaryDirectory(prefix="prlm-hf-reviewed-", dir=root.parent) as directory:
        view = Path(directory)
        for name in sorted(set(manifest["files"]) | {MANIFEST_PATH}):
            target = view / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name in sources:
                target.write_bytes(sources[name])
            else:
                os.link(_regular(root, name), target, follow_symlinks=False)
        yield view


def verify(*, audit=False, scoring=False, root=None):
    require(type(audit) is bool, "audit must be Boolean")
    require(type(scoring) is bool, "scoring must be Boolean")
    root = ROOT if root is None else Path(root).resolve()
    manifest, descriptor, sources, original = load_reviewed(root)
    required, current = current_scientific_closure(root, manifest, original)
    contracts = current_experiment_contracts(root, manifest, original)
    with historical_view(root, manifest, sources) as view:
        command = [sys.executable, "-I", "-B", str(view / VERIFIER_PATH)]
        if audit:
            command.append("--audit")
        completed = subprocess.run(command, cwd=view, check=False, capture_output=True, text=True)
        require(completed.returncode == 0, "unchanged original HF verifier rejected historical view:\n"
                + completed.stderr[-12000:] + completed.stdout[-12000:])
        historical = json.loads(completed.stdout)
        require(historical.get("verified") is True, "original verifier did not establish the retained evidence cut")
        if scoring:
            scored = subprocess.run(
                [sys.executable, "-I", "-B", str(view / "out/value/hf-completion/reproduce_scoring.py"), "--verify-only"],
                cwd=view, check=False, capture_output=True, text=True,
            )
            require(scored.returncode == 0, "unchanged original scoring verifier rejected historical view:\n"
                    + scored.stderr[-12000:] + scored.stdout[-12000:])
        # Report a current closure, not one that changed while replay was running.
        after_required, after = current_scientific_closure(root, manifest, original)
        require(required == after_required and current == after, "current scientific closure changed during verification")
        require(contracts == current_experiment_contracts(root, manifest, original),
                "current experiment contracts changed during verification")
        require(sha256(_regular(root, MANIFEST_PATH).read_bytes()) == MANIFEST_SHA256,
                "original HF manifest changed during verification")
    return {"schema": "prlm.hf-reviewed-cut-verification.v1", "verified": True,
        "reviewed_commit": REVIEWED_COMMIT, "reviewed_tree": REVIEWED_TREE,
        "original_manifest_sha256": MANIFEST_SHA256,
        "current_scientific_closure": current,
        "current_experiment_contracts": contracts,
        "historical_source_members": len(sources), "historical_source_snapshot": descriptor["snapshot"]["path"],
        "historical_source_sha256": descriptor["snapshot"]["sha256"],
        "original_verification": historical, "audit": audit, "scoring_bundle_verified": scoring,
        "new_model_calls": 0, "network_calls": 0,
        "scope": "Current scientific closure plus unchanged historical HF evidence cut; mutable project sources are reviewed historical bytes, not current-source attestation."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="also replay original saved cascade and learned-policy audits")
    parser.add_argument("--scoring", action="store_true", help="also verify the original frozen scorer bundles")
    args = parser.parse_args()
    print(json.dumps(verify(audit=args.audit, scoring=args.scoring), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
