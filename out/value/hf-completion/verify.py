"""Verify the completed HF evidence cut without model calls or network access.

The manifest is a consistency receipt; trust comes from the reviewed Git pin.
--audit also replays the saved cascade/learned-policy decisions and certificates.
Mathematical grading is separately reproducible with reproduce_scoring.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "out/value/hf-completion/"
COHORTS = {
    "gsm8k:Qwen/Qwen3-0.6B-Base": ("gsm-0p6b-gpu-v2", 400),
    "gsm8k:Qwen/Qwen3-1.7B-Base": ("gsm-1p7b-gpu-v2", 400),
    "math:Qwen/Qwen3-1.7B-Base": ("math-1p7b-gpu-v2", 500),
    "math:Qwen/Qwen3-4B-Base": ("math-4b-gpu-v2", 100),
}
REPORTS = {name + ".json" for name in
           ("MATH_AMEND15", "CHECKER_AMEND16", "STACK_AMEND19", "FROZEN_HOLDOUT")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(name):
    require(isinstance(name, str) and name, "empty evidence path")
    p = PurePosixPath(name)
    require(str(p) == name and not p.is_absolute() and ".." not in p.parts and "\\" not in name,
            "unsafe evidence path")
    return name


def _required_records():
    """Close the reviewed evidence contract over its manifests and archives.

    Fixed required names cannot disappear by deleting an inventory entry. The
    remaining paths come from separately bound scientific manifests, including
    unchanged harness sources needed by the actual analysis auditors.
    """
    records = {}
    def add(name, sha=None, size=None):
        name = safe_path(name)
        identity = {k: v for k, v in (("sha256", sha), ("bytes", size)) if v is not None}
        previous = records.setdefault(name, {})
        require(all(k not in previous or previous[k] == v for k, v in identity.items()),
                "conflicting referenced artifact identity: " + name)
        previous.update(identity)
    def read(name):
        add(name)
        return json.loads((ROOT / name).read_text())
    for name in REPORTS | {"VALIDATION.json", "SCORING_MANIFEST.json", "SCORING_RUNTIME.json",
            "SCORING_ENVIRONMENT.md", "reproduce_scoring.py", "verify.py", "PROVIDER_JOBS.json",
            "BUDGET.json", "MATH500_ASSEMBLY_RECEIPT.json", "RAW_IDENTITY_REVIEW.json",
            "RECOVERY_JOB.json", "RECOVERY_RESERVATION.json", "RECOVERY_TRANSPORT_RECEIPT.json",
            "SEED_REUSE_DIAGNOSTIC.json"}:
        add(PREFIX + name)
    validation = read(PREFIX + "VALIDATION.json")
    require(set(validation["cohorts"]) == set(COHORTS), "exact four-cohort identity inventory required")
    for key, (directory, count) in COHORTS.items():
        cohort = validation["cohorts"][key]
        bench, model = key.split(":", 1)
        tag = model.replace("/", "_")
        names = {"ARTIFACT_MANIFEST.json", "CHECKPOINT_IDENTITIES.json", "JOB_RECEIPT.json",
                 f"manifest-{bench}-{tag}.json", f"verify-{bench}-{tag}-gpu.jsonl",
                 f"stackgen-{bench}-{tag}-gpu.jsonl", f"stack-{bench}-{tag}-gpu.jsonl",
                 f"{'fresh' if bench == 'gsm8k' else 'math'}-{tag}-gpu.jsonl"}
        require(set(cohort["files"]) == names, "validated cohort must bind all eight original artifacts: " + key)
        require(cohort["expected_problems"] == count and set(cohort["phases"]) == {"base", "extra", "stack", "verify"}
                and all(p["complete"] is True and p["rows"] == count for p in cohort["phases"].values()),
                "validated cohort phase populations differ: " + key)
        for name in names:
            add(f"out/value/{directory}/raw/{name}.gz")
    scoring = read(PREFIX + "SCORING_MANIFEST.json")
    require(scoring["schema"] == "prlm.hf-complete-scoring-bundle.v1"
            and REPORTS <= scoring["output_sha256"].keys()
            and set(scoring["raw_inputs"]) == set(COHORTS)
            and scoring["generation_source"] == validation["source_pin"], "incomplete campaign scoring manifest")
    snapshot = scoring["source_snapshot"]
    add(PREFIX + safe_path(snapshot["file"]), snapshot["sha256"], snapshot["bytes"])
    require(scoring["source_sha256"], "immutable scorer source inventory is empty")
    for name, sha in scoring["output_sha256"].items():
        add(PREFIX + safe_path(name), sha)
    for key, (directory, _) in COHORTS.items():
        require(set(scoring["raw_inputs"][key]) == set(validation["cohorts"][key]["files"]),
                "scoring input inventory differs from validated cohort: " + key)
        for name, item in scoring["raw_inputs"][key].items():
            path = f"out/value/{directory}/raw/{name}.gz"
            require(item["path"] == path and item["sha256"] == validation["cohorts"][key]["files"][name]["sha256"],
                    "scoring input identity differs from validated cohort: " + name)
            add(path, item["gzip_sha256"], item["gzip_bytes"])
    for directory in ("math-gpu-cascade", "math-gpu-paired"):
        prefix = f"out/value/{directory}/"
        manifest = read(prefix + "MANIFEST.json")
        required = {"AUDIT.json", "CONTRACT.json", "EVENTS.json", "REPORT.json", "SELECTION.json"}
        required |= ({"DOMAIN.json", "CERTIFICATE.json", "GLOBAL_CERTIFICATE.json", "judgments.jsonl"}
                     if directory == "math-gpu-cascade" else
                     {"DEV_TRAINING.json", "FULL_DEV_FITS.json", "OOF_FITS.json", "JUDGMENTS.json"})
        require(required <= manifest["outputs"].keys() and manifest["source_hashes"], "incomplete analysis manifest")
        for name, sha in manifest["outputs"].items():
            add(prefix + safe_path(name), sha)
        for name, sha in manifest["source_hashes"].items():
            add(name, sha)
        for subdir in (("",) if directory == "math-gpu-cascade" else ("baselines/", "oof/", "test/")):
            descriptor = read(prefix + subdir + "decisions.archive.json")
            require(descriptor["schema"] == "prlm.decision-archive.v1" and descriptor["parts"], "missing decision archive")
            for part in descriptor["parts"]:
                add(prefix + subdir + safe_path(part["name"]), part["sha256"], part["bytes"])
    for directory in ("nemotron-primary-v1", "nemotron-secondary-v1"):
        prefix = f"out/value/{directory}/"
        manifest = read(prefix + "MANIFEST.json")
        names = {"BUNDLE.json", "GRADER_LOG.json", "PROVENANCE.json", "PROVIDER.json",
                 "REPORT.json", "SCORE.json", "REPRODUCTION.json"}
        names.add("BATCH_REPLAY_DIAGNOSTIC.json" if directory == "nemotron-primary-v1" else "PAIRED.json")
        for name in names:
            add(prefix + name)
        require(names - {"PAIRED.json"} <= manifest["files"].keys(), "incomplete Nemotron evidence manifest")
        for name, item in manifest["files"].items():
            add(prefix + safe_path(name), item["sha256"], item["bytes"])
        bundle = read(prefix + "BUNDLE.json")
        require(bundle["schema"] == "prlm.nemotron-evidence-bundle.v1" and bundle["parts"]
                and {"source/harness/nemotron_eval.py", "worker/SOURCE.json", "worker/RUN.json",
                     "worker/PROVENANCE.json", "worker/nemotron.jsonl", "inputs/math-test.jsonl"} <= bundle["members"].keys(),
                "missing immutable Nemotron source, worker, or dataset")
        for part in bundle["parts"]:
            add(prefix + safe_path(part["name"]), part["sha256"], part["bytes"])
    for name in ("harness/frozen_cascade.py", "harness/nemotron_evidence.py",
                 "tasks/HYBRID_CASCADE_CONTRACT.json", "tasks/PAIRED_ESCALATION_CONTRACT.json"):
        add(name)
    return records


def required_paths():
    """Repository-relative dependency closure for constructing the final cut."""
    return set(_required_records())


def _verify_files(files, required):
    require(isinstance(files, dict) and files, "empty evidence cut")
    missing = set(required) - files.keys()
    require(not missing, "evidence cut omits required files: " + ", ".join(sorted(missing)))
    byte_count = 0
    for name, item in files.items():
        path = ROOT / safe_path(name)
        require(isinstance(item, dict) and type(item.get("bytes")) is int and item["bytes"] >= 0
                and isinstance(item.get("sha256"), str) and len(item["sha256"]) == 64
                and all(c in "0123456789abcdef" for c in item["sha256"]), "invalid evidence identity: " + name)
        require(path.is_file() and not path.is_symlink(), "missing regular evidence file: " + name)
        raw = path.read_bytes()
        require(len(raw) == item["bytes"] and hashlib.sha256(raw).hexdigest() == item["sha256"],
                "evidence bytes differ from reviewed cut: " + name)
        require(all(item.get(k) == v for k, v in required.get(name, {}).items()),
                "evidence identity differs from scientific manifest: " + name)
        byte_count += len(raw)
    return byte_count


def verify(audit=False):
    manifest = json.loads((HERE / "SHA256SUMS.json").read_text())
    require(manifest["schema"] == "prlm.hf-completion-cut.v1", "unknown receipt schema")
    require(isinstance(manifest["files"], dict) and manifest["files"], "empty evidence cut")
    required = _required_records()
    byte_count = _verify_files(manifest["files"], required)
    validation = json.loads((HERE / "VALIDATION.json").read_text())
    require(validation["complete"] and validation["generation_complete"] and not validation["errors"],
            "the four-cohort population is incomplete")
    require(set(validation["cohorts"]) == set(COHORTS) and all(
        c["generation_complete"] and not c["errors"] for c in validation["cohorts"].values()),
        "missing or failed cohort identity validation")
    result = {"verified": True, "files": len(manifest["files"]), "bytes": byte_count,
              "required_evidence_files": len(required),
              "four_cohort_generation_complete": True,
              "scientific_controls_passed": validation["control_passed"],
              "new_model_calls": 0, "network_calls": 0,
              "scope": "Exact retained evidence cut; this is not a new hardware execution or a signature."}
    if audit:
        sys.path.insert(0, str(ROOT / "harness"))
        from frozen_cascade import FrozenCascade
        from paired_escalation import audit as paired_audit

        route = FrozenCascade(ROOT / "out/value/math-gpu-cascade", "match-strong-calibration")
        result["frozen_cascade"] = route.identity
        result["selected_policies"] = {
            subject: route.policy_for(subject).policy_id
            for subject in route.identity["per_question_budget_by_subject"]
        }
        result["paired_analysis"] = paired_audit(ROOT / "out/value/math-gpu-paired")
        result["mathematical_judgments_independently_regraded"] = False
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.audit), indent=2))
