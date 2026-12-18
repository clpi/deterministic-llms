"""Reproduce retained CPU MATH-500 evidence using its exact offline source snapshot.

The original data, manifest, summaries, and reproduction program are unchanged.
Only the twelve source files named by that manifest are loaded in a temporary
repository layout. A fresh isolated Python process runs the original program;
current harness files, the caller's working directory, and PYTHONPATH cannot
substitute newer scoring code. No model or dataset download is performed.

Use a Python environment with the bundle's pinned requirements installed.
--packages-dir also supports dependencies installed with pip --target.
--verify-only verifies sources and retained evidence using only Python's stdlib.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "out" / "value" / "math-primary-cpu"
SCHEMA = "prlm.math.primary.scorer.snapshot.v1"
ARCHIVE = "scorer-sources.tar.gz"
MAX_COMPRESSED = 1024 * 1024
MAX_EXPANDED = 2 * 1024 * 1024
SOURCE_PATH = re.compile(r"harness/[a-z_]+\.py\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class SnapshotError(ValueError):
    """Retained snapshot or evidence failed an identity/isolation check."""


def require(condition, reason):
    if not condition:
        raise SnapshotError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_snapshot(bundle=BUNDLE):
    """Verify the archive and every member against the existing scorer manifest.

    Files are read into a bounded byte snapshot before materialization. No tar
    extraction method is used, so archive paths, links, or modes cannot write
    outside the private temporary layout.
    """
    bundle = Path(bundle)
    manifest_bytes = (bundle / "manifest.json").read_bytes()
    receipt = json.loads((bundle / "snapshot-receipt.json").read_text())
    require(receipt.get("schema") == SCHEMA, "unknown snapshot receipt schema")
    require(digest(manifest_bytes) == receipt.get("manifest_sha256"), "historical manifest hash mismatch")
    manifest = json.loads(manifest_bytes)
    expected = manifest["scorer_sources"]
    require(bool(expected) and all(SOURCE_PATH.fullmatch(name) and SHA256.fullmatch(sha)
                                  for name, sha in expected.items()), "invalid source allowlist")
    require("harness/reproduce_math_primary.py" in expected, "original reproducer is absent")
    archive = receipt["archive"]
    require(archive.get("file") == ARCHIVE, "unexpected snapshot archive name")
    packed = (bundle / ARCHIVE).read_bytes()
    require(len(packed) <= MAX_COMPRESSED and len(packed) == archive.get("compressed_bytes"),
            "snapshot archive size mismatch")
    require(digest(packed) == archive.get("sha256"), "snapshot archive hash mismatch")
    with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream:
        expanded = stream.read(MAX_EXPANDED + 1)
    require(len(expanded) <= MAX_EXPANDED, "snapshot archive expands beyond its bound")
    require(len(expanded) == archive.get("tar_bytes"), "expanded snapshot size mismatch")
    sources = {}
    with tarfile.open(fileobj=io.BytesIO(expanded), mode="r:") as tar:
        for member in tar:
            name = member.name
            require(name in expected and SOURCE_PATH.fullmatch(name), "unexpected snapshot member")
            require(name not in sources, "duplicate snapshot member")
            require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and member.sparse is None,
                    "snapshot members must be regular files")
            require(0 <= member.size <= MAX_EXPANDED, "snapshot member is too large")
            stream = tar.extractfile(member)
            require(stream is not None, "snapshot member has no content")
            data = stream.read(MAX_EXPANDED + 1)
            require(len(data) == member.size, "snapshot member size mismatch")
            require(digest(data) == expected[name], f"snapshot source hash mismatch: {name}")
            sources[name] = data
    require(set(sources) == set(expected), "snapshot source set differs from historical manifest")
    require(len(sources) == receipt.get("source_files") and
            sum(map(len, sources.values())) == archive.get("source_bytes"), "snapshot source count/size mismatch")

    # Pin all inputs needed by the original reproducer, then copy these exact
    # bytes. The original program independently checks shards and row identities.
    evidence = {"manifest.json": manifest_bytes}
    raw = manifest["raw"]
    require(Path(raw["file"]).name == raw["file"], "raw capture must be a basename")
    evidence[raw["file"]] = (bundle / raw["file"]).read_bytes()
    require(digest(evidence[raw["file"]]) == raw["gzip_sha256"], "compressed capture hash mismatch")
    for name, sha in manifest["summary_sha256"].items():
        require(Path(name).name == name, "summary must be a basename")
        evidence[name] = (bundle / name).read_bytes()
        require(digest(evidence[name]) == sha, f"retained summary hash mismatch: {name}")
    evidence["requirements-scoring.txt"] = (bundle / "requirements-scoring.txt").read_bytes()
    require(digest(evidence["requirements-scoring.txt"]) == receipt.get("requirements_sha256"),
            "scoring requirements hash mismatch")
    return receipt, manifest, sources, evidence


def materialize(root, sources, evidence):
    """Write only verified, explicitly allowed files into a new private layout."""
    root = Path(root)
    for name, data in sources.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(0o444)
    bundle = root / "out" / "value" / "math-primary-cpu"
    bundle.mkdir(parents=True)
    for name, data in evidence.items():
        target = bundle / name
        target.write_bytes(data)
        target.chmod(0o444)


# -I removes unsafe path defaults, user site packages, and PYTHONPATH. The
# verified harness is first; explicitly requested pip --target locations come
# next. An ordinary virtual environment needs no additional package directory.
BOOTSTRAP = r"""
import json, runpy, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
package_dirs = json.loads(sys.argv[2])
bound_sources = json.loads(sys.argv[3])
script = root / 'harness' / 'reproduce_math_primary.py'
sys.path[:0] = [str(root / 'harness')] + package_dirs
sys.argv = [str(script)] + sys.argv[4:]
verify_only = '--verify-only' in sys.argv[1:]
runpy.run_path(str(script), run_name='__main__')
loaded = []
for relative in bound_sources:
    name = Path(relative).stem
    if name == 'reproduce_math_primary':
        continue
    module = sys.modules.get(name)
    if module is None:
        if not verify_only:
            raise RuntimeError('expected snapshot dependency was not loaded: ' + name)
        continue
    if Path(module.__file__).resolve() != (root / relative).resolve():
        raise RuntimeError('dependency escaped source snapshot: ' + name)
    loaded.append(name)
print(json.dumps({'snapshot_imports_verified': True, 'imported_source_modules': len(loaded)}, sort_keys=True))
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE, help="retained CPU primary evidence bundle")
    parser.add_argument("--verify-only", action="store_true", help="verify all sources and data without scoring packages")
    parser.add_argument("--output", type=Path, help="optional destination outside the historical bundle for fresh JSON")
    parser.add_argument("--packages-dir", type=Path, action="append", default=[],
                        help="explicit pip --target directory; repeat if needed")
    args = parser.parse_args(argv)
    bundle = args.bundle.resolve()
    output = args.output.resolve() if args.output is not None else None
    if output is not None:
        require(not output.is_relative_to(bundle), "output must remain outside the historical evidence bundle")
    package_dirs = [str(path.resolve()) for path in args.packages_dir]
    require(all(Path(path).is_dir() for path in package_dirs), "package directory is absent")
    receipt, manifest, sources, evidence = read_snapshot(bundle)
    print(json.dumps({"snapshot_verified": True, "snapshot_sha256": receipt["archive"]["sha256"],
                      "source_commit": receipt["source_commit"], "source_files": len(sources),
                      "isolated_process": True}, sort_keys=True), flush=True)
    with tempfile.TemporaryDirectory(prefix="prlm-math-snapshot-") as temporary:
        root = Path(temporary)
        materialize(root, sources, evidence)
        command = [sys.executable, "-I", "-c", BOOTSTRAP, str(root), json.dumps(package_dirs),
                   json.dumps(sorted(manifest["scorer_sources"]))]
        if args.verify_only:
            command.append("--verify-only")
        if output is not None:
            command += ["--output", str(output)]
        return subprocess.run(command, cwd=root, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
