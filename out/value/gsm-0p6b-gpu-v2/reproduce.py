"""Verify and replay an immutable, complete GSM GPU cohort without model calls.

--verify-only checks retained bytes and source identities. Reproduction runs the
archived evaluator sources, so later repository edits cannot silently change
the recorded experiment. Numerical equality is checked against every saved JSON
result; another BLAS/platform may require a separately recorded result.
"""
import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile

BUNDLE = Path(__file__).resolve().parent
POLICIES = ("FIXED_BASELINES", "VERIFY", "STACK", "HOLDOUT")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_name(name):
    path = PurePosixPath(name)
    if not isinstance(name, str) or not name or path.is_absolute() or any(p in ("..", ".") for p in path.parts) or "\\" in name:
        raise ValueError("unsafe artifact path")
    return name


def read_sources(manifest):
    identity = manifest["source_snapshot"]
    data = (BUNDLE / safe_name(identity["file"])).read_bytes()
    if len(data) != identity["bytes"] or digest(data) != identity["sha256"]:
        raise ValueError("source snapshot differs")
    sources = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for item in archive.getmembers():
            name = safe_name(item.name)
            if not item.isfile() or name in sources:
                raise ValueError("non-file or duplicate source entry")
            sources[name] = archive.extractfile(item).read()
    if set(sources) != set(manifest["source_sha256"]):
        raise ValueError("source inventory differs")
    for name, data in sources.items():
        if digest(data) != manifest["source_sha256"][name]:
            raise ValueError("archived source differs: " + name)
    return sources


def verify(manifest):
    if manifest.get("schema") != "prlm.gsm-gpu-score-bundle.v1":
        raise ValueError("unsupported bundle schema")
    required_outputs = {name + ".json" for name in POLICIES} | {"VALIDATION.json"}
    if not isinstance(manifest.get("output_sha256"), dict) or not required_outputs <= set(manifest["output_sha256"]):
        raise ValueError("missing required scoring outputs")
    if manifest.get("model") not in ("Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base"):
        raise ValueError("undeclared cohort")
    for name, expected in manifest["output_sha256"].items():
        path = BUNDLE / safe_name(name)
        if path.is_symlink() or digest(path.read_bytes()) != expected:
            raise ValueError("saved result differs: " + name)
    raw = {}
    for name, identity in manifest["inputs"].items():
        safe_name(name)
        if Path(name).name != name:
            raise ValueError("raw artifact must have a flat filename")
        compressed = (BUNDLE / "raw" / (name + ".gz")).read_bytes()
        if len(compressed) != identity["gzip_bytes"] or digest(compressed) != identity["gzip_sha256"]:
            raise ValueError("compressed raw artifact differs: " + name)
        data = gzip.decompress(compressed)
        if len(data) != identity["bytes"] or digest(data) != identity["sha256"]:
            raise ValueError("raw artifact differs: " + name)
        raw[name] = data
    validation = json.loads((BUNDLE / "VALIDATION.json").read_text())
    cohort = validation["cohorts"]["gsm8k:" + manifest["model"]]
    if not cohort["generation_complete"] or cohort["errors"] or validation["source_pin"] != manifest["generation_source"]:
        raise ValueError("cohort validation is incomplete")
    if len(raw) != 8 or set(cohort["files"]) != set(raw):
        raise ValueError("validated raw inventory differs")
    for name, identity in cohort["files"].items():
        if digest(raw[name]) != identity["sha256"] or len(raw[name]) != identity["bytes"]:
            raise ValueError("raw data do not match independent validation: " + name)
    return raw, read_sources(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify-only", action="store_true")
    modes.add_argument("--check-runtime", action="store_true", help="Check parent and isolated-worker package versions without rescoring")
    args = parser.parse_args()
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    raw, sources = verify(manifest)
    if args.verify_only:
        print("Verified exact raw files, immutable evaluator sources and all four saved GSM results.")
        return
    for package, version in manifest["reproduction_dependencies"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError("reproduction requires " + package + "==" + version)
    expected_worker = manifest["reproduction_worker_dependencies"]
    probe = ("import json,importlib.metadata\nresult={}\n"
             "for name in " + repr(sorted(expected_worker)) + ":\n"
             " try: result[name]=importlib.metadata.version(name)\n"
             " except importlib.metadata.PackageNotFoundError: result[name]=None\n"
             "print(json.dumps(result))\n")
    observed_worker = json.loads(subprocess.check_output(
        [sys.executable, "-I", "-c", probe], env={}, text=True))
    if observed_worker != expected_worker:
        raise ValueError("isolated checker dependencies differ; see ../hf-completion/SCORING_ENVIRONMENT.md: " + repr(observed_worker))
    if args.check_runtime:
        print("Parent scorer and isolated generated-checker package versions match the recorded environments.")
        return
    with tempfile.TemporaryDirectory(prefix="prlm-gsm-replay-") as temporary:
        work = Path(temporary)
        source, observations = work / "source", work / "raw"
        observations.mkdir()
        for name, data in sources.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        for name, data in raw.items():
            (observations / name).write_bytes(data)
        commands = {
            "FIXED_BASELINES": ["fixed_gsm_baselines.py", str(observations), str(BUNDLE / "VALIDATION.json"),
                                str(work / "FIXED_BASELINES.json"), "--repo", manifest["model"]],
            "VERIFY": ["value_verify.py", "summary", str(work / "VERIFY.json"), str(observations), str(observations)],
            "STACK": ["stack_score.py", str(work / "STACK.json"), *[str(observations)] * 3],
            "HOLDOUT": ["frozen_holdout.py", str(work / "HOLDOUT.json"), *[str(observations)] * 3],
        }
        environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        for name in POLICIES:
            command = commands[name]
            command[0] = str(source / "harness" / command[0])
            with (work / (name + ".log")).open("w") as log:
                subprocess.run([sys.executable, *command], cwd=source, env=environment,
                               stdout=log, stderr=log, check=True)
            if json.loads((work / (name + ".json")).read_text()) != json.loads((BUNDLE / (name + ".json")).read_text()):
                raise ValueError("recomputed JSON differs: " + name)
            print(name + ": exact JSON match", flush=True)
        verify(manifest)
    print("All four complete GSM cohort analyses reproduce exactly without model inference.")


if __name__ == "__main__":
    main()

