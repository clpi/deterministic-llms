"""Package and reproduce a complete Nemotron cohort with its immutable grader.

No model generation or network is performed. The builder requires complete500
primary500 or secondary100 receipts, verifies sources against recorded Git, and
stores exact worker/source/dataset bytes in bounded-size archive parts.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import lzma
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile

import nemotron_eval as N


MIB = 1024 * 1024
BUNDLE_SCHEMA = "prlm.nemotron-evidence-bundle.v1"
PART_BYTES = MIB


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_name(name):
    require(isinstance(name, str) and name and not PurePosixPath(name).is_absolute()
            and ".." not in PurePosixPath(name).parts and str(PurePosixPath(name)) == name,
            "unsafe archive member name")
    return name


def pack(members, directory):
    """Write a deterministic archive of byte payloads, each explicitly hashed."""
    directory = Path(directory)
    require(not (directory / "BUNDLE.json").exists(), "bundle already exists")
    directory.mkdir(parents=True, exist_ok=True)
    require(members and all(isinstance(b, bytes) for b in members.values()), "nonempty byte payloads required")
    require(all(len(b) <= 128 * MIB for b in members.values())
            and sum(len(b) for b in members.values()) <= 512 * MIB, "bundle exceeds declared byte limit")
    inventory = {safe_name(name): {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                 for name, raw in sorted(members.items())}
    with tempfile.TemporaryDirectory(prefix=".nemotron-bundle-", dir=directory) as temp:
        archive = Path(temp) / "worker-and-grader.tar.xz"
        with lzma.open(archive, "wb", preset=6) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as stream:
                for name, raw in sorted(members.items()):
                    info = tarfile.TarInfo(safe_name(name))
                    info.size, info.mode, info.mtime = len(raw), 0o644, 0
                    stream.addfile(info, io.BytesIO(raw))
        parts, sha, count = [], hashlib.sha256(), 0
        with archive.open("rb") as stream:
            while raw := stream.read(PART_BYTES):
                name = f"worker-and-grader.tar.xz.part-{len(parts):04d}"
                (directory / name).write_bytes(raw)
                parts.append({"name": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
                sha.update(raw)
                count += len(raw)
    descriptor = {"schema": BUNDLE_SCHEMA, "compression": "xz", "part_bytes": PART_BYTES,
                  "compressed": {"bytes": count, "sha256": sha.hexdigest()}, "parts": parts, "members": inventory}
    N.atomic_json(directory / "BUNDLE.json", descriptor)
    return descriptor


def unpack(directory, destination):
    directory, destination = Path(directory), Path(destination)
    require(not destination.exists() and not destination.is_symlink(), "new extraction destination required")
    descriptor = json.loads((directory / "BUNDLE.json").read_text())
    require(descriptor["schema"] == BUNDLE_SCHEMA and descriptor["compression"] == "xz"
            and descriptor["part_bytes"] == PART_BYTES, "unsupported bundle format")
    require(descriptor["members"] and sum(m["bytes"] for m in descriptor["members"].values()) <= 512 * MIB,
            "invalid bundle byte bound")
    for name, item in descriptor["members"].items():
        safe_name(name)
        require(type(item["bytes"]) is int and 0 <= item["bytes"] <= 128 * MIB, "invalid member size")
    with tempfile.TemporaryFile() as assembled:
        sha, count = hashlib.sha256(), 0
        for number, part in enumerate(descriptor["parts"]):
            name = f"worker-and-grader.tar.xz.part-{number:04d}"
            require(part["name"] == name and type(part["bytes"]) is int and 0 < part["bytes"] <= PART_BYTES,
                    "archive part identity or size mismatch")
            path = directory / name
            require(path.is_file() and not path.is_symlink(), "missing regular archive part")
            raw = path.read_bytes()
            require(len(raw) == part["bytes"] and hashlib.sha256(raw).hexdigest() == part["sha256"], "archive part digest mismatch")
            assembled.write(raw); sha.update(raw); count += len(raw)
        require(count == descriptor["compressed"]["bytes"] and sha.hexdigest() == descriptor["compressed"]["sha256"],
                "assembled archive digest mismatch")
        assembled.seek(0)
        destination.mkdir(parents=True)
        seen = set()
        with lzma.LZMAFile(assembled, "rb") as decompressed, tarfile.open(fileobj=decompressed, mode="r|") as stream:
            for member in stream:
                name = safe_name(member.name)
                require(name in descriptor["members"] and name not in seen and member.isfile(), "unexpected, duplicate or nonregular member")
                item = descriptor["members"][name]
                require(member.size == item["bytes"], "member size mismatch")
                raw = stream.extractfile(member).read(item["bytes"] + 1)
                require(len(raw) == item["bytes"] and hashlib.sha256(raw).hexdigest() == item["sha256"], "member content digest mismatch")
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
                seen.add(name)
        require(seen == set(descriptor["members"]), "bundle omitted a declared member")
    return descriptor


def grade_snapshot(snapshot, worker, dataset):
    """Run the bundled grader in a fresh process, without importing current code."""
    snapshot, worker, dataset = map(lambda p: Path(p).resolve(), (snapshot, worker, dataset))
    source = json.loads((worker / "SOURCE.json").read_text())
    for name, sha in source["files"].items():
        safe_name(name)
        require(N.file_hash(snapshot / name) == sha, "immutable grader snapshot does not match worker source")
    script = "import sys; sys.path.insert(0,sys.argv[1]); import nemotron_eval as n; n.grade(sys.argv[2],sys.argv[3])"
    result = subprocess.run([sys.executable, "-c", script, str(snapshot / "harness"), str(worker), str(dataset)],
                            cwd=snapshot, capture_output=True, text=True, timeout=1800)
    require(result.returncode == 0, "pinned grader failed: " + result.stderr[-3000:])
    return json.loads((worker / "SCORE.json").read_text()), {"returncode": result.returncode,
            "stderr": result.stderr[-8192:], "stdout": result.stdout[-8192:]}


def batch_diagnostic(primary_directory, smoke_directory, dataset):
    _, primary, p_provenance, _, p_rows = N.validate_run(primary_directory, dataset)
    _, smoke, s_provenance, _, s_rows = N.validate_run(smoke_directory, dataset)
    require(primary["phase"] == "primary" and primary["complete"]
            and smoke["phase"] == "smoke" and smoke["complete"], "complete primary and fixed smoke required")
    require(all(p_provenance[k] == s_provenance[k] for k in ("source", "model", "effective_contract_sha256", "model_files_sha256")),
            "batch replay comparison requires identical source, model snapshot and protocol")
    from selective_math import MathComparison
    compare, rows = MathComparison(), []
    for index in (0, 127, 255, 383):
        a, b = s_rows["greedy", index], p_rows["greedy", index]
        require(a["prompt_sha256"] == b["prompt_sha256"] and a["prompt_token_ids"] == b["prompt_token_ids"]
                and a["sampling"] == b["sampling"] and a["seed"] == b["seed"], "greedy overlap prompt or sampling differs")
        x, y = a["output_token_ids"], b["output_token_ids"]
        first = next((i for i in range(max(len(x), len(y))) if x[i:i+1] != y[i:i+1]), None)
        batch_size = lambda run, i: next(len(batch["specs"]) for batch in run["batches"] if ["greedy", i] in batch["specs"])
        rows.append({"index": index, "smoke_generated_tokens": len(x), "primary_generated_tokens": len(y),
            "smoke_batch_size": batch_size(smoke, index), "primary_batch_size": batch_size(primary, index),
            "token_sequence_identical": x == y, "first_token_divergence": first,
            "answer_text_identical": a["answer"] == b["answer"],
            "both_have_answers": a["answer"] is not None and b["answer"] is not None,
            "answer_math_equivalent": compare.equivalent(a["answer"], b["answer"]) if a["answer"] is not None and b["answer"] is not None else False,
            "smoke_row_sha256": a["sha256"], "primary_row_sha256": b["sha256"]})
    return {"scope": "Four predeclared greedy overlaps: batch4 smoke versus batch32 primary; no gold consulted.",
        "questions": 4, "rows": rows, "identical_token_sequences": sum(r["token_sequence_identical"] for r in rows),
        "equivalent_answers": sum(r["answer_math_equivalent"] for r in rows),
        "same_runtime_receipt": p_provenance["runtime_sha256"] == s_provenance["runtime_sha256"],
        "global_batch_invariance_established": False, "performance_equivalence_established": False,
        "smoke_run_sha256": N.file_hash(Path(smoke_directory) / "RUN.json"),
        "primary_run_sha256": N.file_hash(Path(primary_directory) / "RUN.json")}


def build(worker, snapshot, dataset, output, *, provider=None, smoke=None):
    worker, snapshot, dataset, output = map(Path, (worker, snapshot, dataset, output))
    require(not output.exists(), "new report directory required")
    c, run, provenance, expected, rows = N.validate_run(worker, dataset)
    populations = {"primary": {("greedy", i) for i in range(500)},
                   "secondary": {("sampled", i) for i in range(0, 500, 5)}}
    require(run["phase"] in populations and run["complete"] and run["status"] == "COMPLETED"
            and set(rows) == expected == populations[run["phase"]], "report requires complete primary500 or secondary100")
    require(not smoke or run["phase"] == "primary", "smoke overlap diagnostic applies to greedy primary only")
    for name, sha in provenance["source"]["files"].items():
        blob = subprocess.check_output(["git", "show", provenance["source"]["source_sha"] + ":" + safe_name(name)], cwd=N.ROOT)
        require(hashlib.sha256(blob).hexdigest() == sha and (snapshot / name).read_bytes() == blob,
                "grader snapshot differs from immutable Git source")
    score, grader_log = grade_snapshot(snapshot, worker, dataset)
    regime = "greedy" if run["phase"] == "primary" else "sampled"
    require(score["complete"] and score["metrics"][regime]["observed"] == len(expected), "pinned score is incomplete")
    manifest = json.loads((worker / "ARTIFACT_MANIFEST.json").read_text())
    names = sorted(set(manifest["files"]) | {"ARTIFACT_MANIFEST.json", "JOB_RECEIPT.json"})
    members = {"worker/" + safe_name(name): (worker / name).read_bytes() for name in names}
    members.update({"source/" + safe_name(name): (snapshot / name).read_bytes() for name in provenance["source"]["files"]})
    members["inputs/math-test.jsonl"] = dataset.read_bytes()
    output.mkdir(parents=True)
    bundle = pack(members, output)
    N.atomic_json(output / "SCORE.json", score)
    N.atomic_json(output / "GRADER_LOG.json", grader_log)
    N.atomic_json(output / "PROVENANCE.json", provenance)
    provider_data = json.loads(Path(provider).read_text()) if provider else None
    if provider_data is not None:
        N.atomic_json(output / "PROVIDER.json", provider_data)
    diagnostic = batch_diagnostic(worker, smoke, dataset) if smoke else None
    if diagnostic:
        N.atomic_json(output / "BATCH_REPLAY_DIAGNOSTIC.json", diagnostic)
    report = {"schema": "prlm.nemotron-capability-report.v1", "phase": run["phase"], "complete": True,
        "model": c["model"], "dataset": c["dataset"], "source_sha": provenance["source"]["source_sha"],
        "effective_contract_sha256": c["effective_sha256"], "metrics": score["metrics"],
        "generated_token_cap": run["generation_token_cap"], "generated_token_charge": run["generation_token_charge"],
        "prompt_tokens": run["prompt_tokens"], "total_returned_processed_tokens": run["total_returned_processed_tokens"],
        "model_loading_wall_seconds": provenance["model_loading_wall_seconds"],
        "generation_batch_wall_seconds": sum(b["batch_wall_seconds"] for b in run["batches"]),
        "batch_count": len(run["batches"]), "batch_replay_diagnostic": diagnostic,
        "raw_bundle_sha256": bundle["compressed"]["sha256"], "raw_member_count": len(bundle["members"]),
        "pinned_grader_source_sha": provenance["source"]["source_sha"],
        "current_validator_sha256": N.file_hash(N.__file__), "report_builder_sha256": N.file_hash(__file__),
        "actual_provider_charge_usd": None, "reservation_is_spending": False,
        "scope": "Separate new-model capability evaluation on reused MATH-500; primary500 and sampled secondary100 are distinct from the original250-question heldout comparison.",
        "fresh_benchmark": False, "SOTA_established": False, "new_model_generations_by_report": 0}
    N.atomic_json(output / "REPORT.json", report)
    N.atomic_json(output / "MANIFEST.json", {"files": {p.name: {"bytes": p.stat().st_size, "sha256": N.file_hash(p)}
        for p in sorted(output.iterdir()) if p.is_file() and p.name != "MANIFEST.json"}})
    return report


def reproduce(directory, destination):
    directory, destination = Path(directory), Path(destination)
    unpack(directory, destination)
    score, _ = grade_snapshot(destination / "source", destination / "worker", destination / "inputs/math-test.jsonl")
    expected = json.loads((directory / "SCORE.json").read_text())
    require(score == expected, "pinned offline score differs from retained score")
    return {"verified": True, "exact_score_reproduced": True, "complete": score["complete"], "metrics": score["metrics"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    for name in ("worker", "snapshot", "dataset", "output"):
        build_parser.add_argument("--" + name, type=Path, required=True)
    build_parser.add_argument("--provider", type=Path)
    build_parser.add_argument("--smoke", type=Path)
    for command in ("unpack", "reproduce"):
        child = sub.add_parser(command)
        child.add_argument("directory", type=Path); child.add_argument("destination", type=Path)
    a = p.parse_args()
    if a.command == "build":
        result = build(a.worker, a.snapshot, a.dataset, a.output, provider=a.provider, smoke=a.smoke)
    else:
        result = reproduce(a.directory, a.destination) if a.command == "reproduce" else unpack(a.directory, a.destination)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
