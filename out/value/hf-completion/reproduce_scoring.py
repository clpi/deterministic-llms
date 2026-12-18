"""Verify and reproduce the complete Hugging Face PRLM scoring campaign.

--verify-only is dependency-free and checks the retained evidence on any Python
version. Full replay runs the immutable scorer snapshot on the original bytes,
loads no model, and requires the recorded numerical/grading package versions.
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
ROOT = BUNDLE.parents[2]
RESULTS = ("MATH_AMEND15", "CHECKER_AMEND16", "STACK_AMEND19", "FROZEN_HOLDOUT")
COHORTS = {
    "gsm8k:Qwen/Qwen3-0.6B-Base": 400,
    "gsm8k:Qwen/Qwen3-1.7B-Base": 400,
    "math:Qwen/Qwen3-1.7B-Base": 500,
    "math:Qwen/Qwen3-4B-Base": 100,
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_name(name):
    if not isinstance(name, str) or not name:
        raise ValueError("invalid artifact path")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError("unsafe artifact path")
    return name


def read_sources(manifest):
    identity = manifest["source_snapshot"]
    data = (BUNDLE / safe_name(identity["file"])).read_bytes()
    if len(data) != identity["bytes"] or digest(data) != identity["sha256"]:
        raise ValueError("immutable scorer snapshot differs")
    sources = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for entry in archive.getmembers():
            name = safe_name(entry.name)
            if not entry.isfile() or name in sources:
                raise ValueError("invalid or duplicate source entry")
            sources[name] = archive.extractfile(entry).read()
    if set(sources) != set(manifest["source_sha256"]):
        raise ValueError("scorer source inventory differs")
    for name, data in sources.items():
        if digest(data) != manifest["source_sha256"][name]:
            raise ValueError("scorer source differs: " + name)
    # Amendment 16 must use this same GPU generation's DEV-frozen amendment 15
    # base. An old CPU result or test-selected replacement is not interchangeable.
    if sources.get("out/value/final/MATH.json") != (BUNDLE / "MATH_AMEND15.json").read_bytes():
        raise ValueError("checker frozen MATH input differs from this campaign")
    return sources


def verify(manifest):
    if manifest.get("schema") != "prlm.hf-complete-scoring-bundle.v1":
        raise ValueError("unsupported scoring bundle")
    required_outputs = {name + ".json" for name in RESULTS} | {"VALIDATION.json"}
    if not isinstance(manifest.get("output_sha256"), dict) or not required_outputs <= set(manifest["output_sha256"]):
        raise ValueError("missing required scoring outputs")
    for name, expected in manifest["output_sha256"].items():
        path = BUNDLE / safe_name(name)
        if path.is_symlink() or digest(path.read_bytes()) != expected:
            raise ValueError("saved scoring output differs: " + name)
    validation = json.loads((BUNDLE / "VALIDATION.json").read_text())
    if not validation["generation_complete"] or validation["errors"] or set(validation["cohorts"]) != set(COHORTS):
        raise ValueError("four-cohort generation validation is incomplete")
    if validation["source_pin"] != manifest["generation_source"] or set(manifest["raw_inputs"]) != set(COHORTS):
        raise ValueError("campaign identity differs")
    observations = {}
    for cohort, expected_count in COHORTS.items():
        result = validation["cohorts"][cohort]
        files = manifest["raw_inputs"][cohort]
        if (not result["generation_complete"] or result["errors"] or len(files) != 8
                or set(files) != set(result["files"])):
            raise ValueError("cohort input inventory differs: " + cohort)
        if set(result["phases"]) != {"base", "verify", "extra", "stack"}:
            raise ValueError("missing or unexpected cohort phase: " + cohort)
        if any(not phase["complete"] or phase["rows"] != expected_count for phase in result["phases"].values()):
            raise ValueError("cohort phase population differs: " + cohort)
        for name, identity in files.items():
            if Path(name).name != name:
                raise ValueError("non-flat raw filename")
            path = ROOT / safe_name(identity["path"])
            if path.is_symlink():
                raise ValueError("raw artifact is a symlink")
            compressed = path.read_bytes()
            if len(compressed) != identity["gzip_bytes"] or digest(compressed) != identity["gzip_sha256"]:
                raise ValueError("compressed raw artifact differs: " + name)
            raw = gzip.decompress(compressed)
            if len(raw) != identity["bytes"] or digest(raw) != identity["sha256"]:
                raise ValueError("original raw artifact differs: " + name)
            validated = result["files"][name]
            if digest(raw) != validated["sha256"] or len(raw) != validated["bytes"]:
                raise ValueError("raw bytes differ from independent validation: " + name)
            if name.endswith(".jsonl"):
                if name in observations:
                    raise ValueError("duplicate campaign observation filename")
                observations[name] = raw
    if len(observations) != 16:
        raise ValueError("expected 16 original observation phase files")
    return observations, read_sources(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify-only", action="store_true")
    modes.add_argument("--check-runtime", action="store_true", help="Check parent and isolated-worker package versions without rescoring")
    args = parser.parse_args()
    manifest = json.loads((BUNDLE / "SCORING_MANIFEST.json").read_text())
    observations, sources = verify(manifest)
    if args.verify_only:
        print("Verified all 4 cohorts, 32 raw artifacts, 16 observation phases, immutable scorers and 4 complete scoring results.")
        print("Generation complete; scientific control failures remain recorded separately.")
        return
    for package, version in manifest["reproduction_dependencies"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError("reproduction requires " + package + "==" + version)
    # The historical generated-checker launcher deliberately uses -I and an
    # empty environment. Parent PYTHONPATH pins therefore do not identify the
    # libraries used by the actual generated-code workers.
    expected_worker = manifest["reproduction_worker_dependencies"]
    probe = ("import json,importlib.metadata\nresult={}\n"
             "for name in " + repr(sorted(expected_worker)) + ":\n"
             " try: result[name]=importlib.metadata.version(name)\n"
             " except importlib.metadata.PackageNotFoundError: result[name]=None\n"
             "print(json.dumps(result))\n")
    observed_worker = json.loads(subprocess.check_output(
        [sys.executable, "-I", "-c", probe], env={}, text=True))
    if observed_worker != expected_worker:
        raise ValueError("isolated checker dependencies differ; see SCORING_ENVIRONMENT.md: " + repr(observed_worker))
    if args.check_runtime:
        print("Parent scorer and isolated generated-checker package versions match the recorded environments.")
        return
    with tempfile.TemporaryDirectory(prefix="prlm-hf-complete-replay-") as temporary:
        work = Path(temporary)
        source, raw = work / "source", work / "raw"
        raw.mkdir()
        for name, data in sources.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        for name, data in observations.items():
            (raw / name).write_bytes(data)
        commands = {
            "MATH_AMEND15": ["value_math.py", "summary", str(work / "MATH_AMEND15.json"), str(raw)],
            "CHECKER_AMEND16": ["value_verify.py", "summary", str(work / "CHECKER_AMEND16.json"), *[str(raw)] * 3],
            "STACK_AMEND19": ["stack_score.py", str(work / "STACK_AMEND19.json"), *[str(raw)] * 4],
            "FROZEN_HOLDOUT": ["frozen_holdout.py", str(work / "FROZEN_HOLDOUT.json"), *[str(raw)] * 4],
        }
        environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        for name in RESULTS:
            command = commands[name]
            command[0] = str(source / "harness" / command[0])
            with (work / (name + ".log")).open("w") as log:
                subprocess.run([sys.executable, *command], cwd=source, env=environment,
                               stdout=log, stderr=log, check=True)
            actual = (work / (name + ".json")).read_bytes()
            if json.loads(actual) != json.loads((BUNDLE / (name + ".json")).read_text()):
                raise ValueError("recomputed scoring JSON differs: " + name)
            if name == "MATH_AMEND15":
                (source / "out/value/final/MATH.json").write_bytes(actual)
            print(name + ": exact JSON match", flush=True)
        verify(manifest)
    print("All four complete campaign scoring reports reproduce exactly without new model generation.")


if __name__ == "__main__":
    main()

