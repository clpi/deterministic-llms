"""Recheck and rescore the retained 500-problem CPU MATH cohort without inference.

Install out/value/math-primary-cpu/requirements-scoring.txt first. The default
command verifies the retained source/data identities, runs the corrected scorer,
and requires exact JSON equality with both the retained corrected summary and
every field of the historical summary. --verify-only needs only Python's stdlib.
No model, dataset, network request, or generated program execution is required.
"""
import argparse
import contextlib
import gzip
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "out" / "value" / "math-primary-cpu"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_bundle(directory=BUNDLE):
    """Verify the compressed capture and reconstruct all 50 original shards."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = manifest["raw"]
    require(Path(raw["file"]).name == raw["file"], "raw file must be a basename")
    compressed = (directory / raw["file"]).read_bytes()
    require(digest(compressed) == raw["gzip_sha256"], "compressed capture hash mismatch")
    payload = gzip.decompress(compressed)
    require(digest(payload) == raw["jsonl_sha256"], "expanded capture hash mismatch")
    lines = {}
    rows = []
    for line in payload.splitlines(keepends=True):
        row = json.loads(line)
        index = row.get("index")
        require(type(index) is int and index not in lines, "invalid or duplicated problem identity")
        require(row.get("repo") == manifest["model"], f"wrong model at {index}")
        require(row.get("inputs") == manifest["model_inputs"], f"mixed model inputs at {index}")
        require(row.get("data_sha256") == manifest["dataset_sha256"], f"mixed dataset at {index}")
        lines[index] = line
        rows.append(row)
    require(sorted(lines) == manifest["indices"] == list(range(500)), "primary coverage is not exactly 0..499")
    require(len(rows) == manifest["row_count"] == 500, "primary row count mismatch")
    covered = []
    for source in manifest["source_artifacts"]:
        indices = source["row_indices"]
        require(all(index in lines for index in indices), "source shard references an absent row")
        restored = b"".join(lines[index] for index in indices)
        require(digest(restored) == source["file_sha256"], f"original shard hash mismatch: {source['file']}")
        require(len(indices) == source["row_count"], "source shard count mismatch")
        covered.extend(indices)
    require(len(manifest["source_artifacts"]) == 50 and sorted(covered) == list(range(500)),
            "source shards do not partition the primary cohort")
    return manifest, payload


def verify_environment(manifest):
    """Do not silently rescore retained evidence with changed semantics."""
    for relative, expected in manifest["scorer_sources"].items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT), "source path escapes the repository")
        require(digest(path.read_bytes()) == expected, f"scorer source changed: {relative}")
    for package, expected in manifest["scoring_packages"].items():
        actual = importlib.metadata.version(package)
        require(actual == expected, f"{package} is {actual}; expected {expected}; install requirements-scoring.txt")
    for name, expected in manifest["summary_sha256"].items():
        require(Path(name).name == name, "summary file must be a basename")
        require(digest((BUNDLE / name).read_bytes()) == expected, f"retained summary changed: {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="verify retained data and original shard hashes only")
    parser.add_argument("--output", type=Path, help="optional destination for the newly recomputed corrected summary")
    args = parser.parse_args(argv)
    manifest, payload = verify_bundle()
    if args.verify_only:
        print(json.dumps({"raw_verified": True, "rows": 500, "source_shards": 50,
                          "generation_run": manifest["source_run_id"]}, sort_keys=True))
        return
    verify_environment(manifest)
    import value_math as M
    with tempfile.TemporaryDirectory(prefix="prlm-math-primary-") as temporary:
        work = Path(temporary)
        (work / "math-primary.jsonl").write_bytes(payload)
        output = work / "CORRECTED.json"
        with contextlib.redirect_stdout(io.StringIO()):
            M.check(str(work))
            M.summary(str(output), str(work))
        # A concurrent edit must not qualify a run against hashes that were
        # true only before evaluation began.
        verify_environment(manifest)
        actual = json.loads(output.read_text())
        expected = json.loads((BUNDLE / "CORRECTED.json").read_text())
        historical = json.loads((BUNDLE / "HISTORICAL.json").read_text())
        require(actual == expected, "recomputed corrected summary differs from retained evidence")
        require(all(actual.get(key) == value for key, value in historical.items()),
                "a historical result or frozen choice changed")
        require(actual["complete"] is False and actual["controls_pass"] is True,
                "primary-only evidence must pass controls and leave overall completion false")
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(output, args.output)
        print(json.dumps({"raw_verified": True, "rows": 500, "held_out_problems": 250,
                          "source_shards": 50, "summary_matches": True, "historical_fields_match": True,
                          "complete_for_full_contract": False, "summary_sha256": digest(output.read_bytes()),
                          "python": sys.version, "packages": manifest["scoring_packages"]}, sort_keys=True))


if __name__ == "__main__":
    main()
