"""Bounded relational-synthesis adapter for the existing HF launcher/transport.

The source and native bytes, environment, CUDA qualification, process deadlines,
SQLite snapshots, content-addressed export, and recovery use hf_idol_run. This
module changes only the experiment source contract, worker command, and required
completion evidence. It never submits a paid job.

Transport phase smoke means worker phase dev; transport main means worker eval.
Incomplete experiments are exported but never classified as complete.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import hf_idol_run as L

CONTRACT = "tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json"
WORKER = "harness/executable_relations_hf.py"
SELF = "harness/hf_executable_run.py"
REQUIRED = (L.REQUIRED - {L.CONTRACT, L.WORKER}) | {CONTRACT, WORKER, SELF,
    "harness/executable_relations.py", "harness/executable_relations_benchmark.py",
    "harness/executable_work.py", "harness/executable_work_provider.py"}
FRONTENDS = ("json_unconstrained", "json_constrained", "sql_typed")


def checkout(source_sha, destination, contract_sha256, deadline, *, download=L.fetch):
    result = L.checkout(source_sha, destination, contract_sha256, deadline,
        download=download, contract_path=CONTRACT, required=REQUIRED, workers=8)
    if result["files"][SELF]["sha256"] != L.sha(Path(__file__).read_bytes()):
        raise ValueError("relational launcher bytes differ from immutable source")
    return result


def worker_command(source, output, child_seconds, args):
    reserve = 30 if args.phase == "smoke" else 120
    if child_seconds <= reserve + 5:
        raise L.DeadlineExceeded("insufficient time for bounded worker finalization")
    command = [sys.executable, "-u", str(source / WORKER), "--outdir", str(output / "experiment"),
               "--contract", str(source / CONTRACT), "--seconds", str(child_seconds - reserve),
               "--phase", "dev" if args.phase == "smoke" else "eval", "--source-commit", args.source_sha]
    frontends = tuple(getattr(args, "frontends", ()) or ())
    if frontends:
        command += ["--frontends", *frontends]
    return command


def worker_completion(output, contract_sha256, phase):
    path = Path(output) / "experiment/RUN.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("relational worker completion receipt is absent")
    record = json.loads(path.read_text())
    expected_phase = "dev" if phase == "smoke" else "eval"
    expected_contracts, expected_states, expected_methods = ((6, 1, ["retained_repair"])
        if phase == "smoke" else (18, 8, ["direct_cache", "synthesize_once", "current_only_repair", "retained_repair"]))
    if (record.get("schema") != "prlm.executable-relations-hf.v1"
            or record.get("status") != "completed" or record.get("phase") != expected_phase
            or record.get("contract_sha256") != contract_sha256
            or len(record.get("cases", [])) != expected_contracts
            or len(set(record.get("cases", []))) != expected_contracts
            or record.get("states_per_case") != [expected_states] * expected_contracts
            or record.get("methods") != expected_methods):
        raise ValueError("worker exit does not establish the complete frozen relational phase")
    results = Path(output) / "experiment/RESULTS.json"
    if (not results.is_file() or results.is_symlink()
            or L.sha(results.read_bytes()) != record.get("results_sha256")):
        raise ValueError("relational results differ from completion receipt")
    return {"path": "experiment/RUN.json", "sha256": L.sha(path.read_bytes()),
        "worker_phase": expected_phase, "contracts": expected_contracts,
        "states_per_method": expected_contracts * expected_states,
        "independent_scientific_validation_required": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_sha")
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--phase", choices=("dev", "eval"), required=True)
    parser.add_argument("--frontends", nargs="+", default=None, choices=FRONTENDS)
    parser.add_argument("--export-every-seconds", type=int, default=60)
    args = parser.parse_args(argv)
    if args.frontends is not None:
        if len(set(args.frontends)) != len(args.frontends):
            parser.error("duplicate frontend")
        args.frontends = tuple(args.frontends)
    if (not re.fullmatch(r"[0-9a-f]{40}", args.source_sha)
            or not re.fullmatch(r"[0-9a-f]{64}", args.contract_sha256)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", args.attempt_id)
            or not 36 <= args.seconds <= (810 if args.phase == "dev" else 4600)
            or not 30 <= args.export_every_seconds <= 300 or not args.outdir.is_absolute()):
        parser.error("immutable pins, bounded execution, and absolute output path required")
    args.phase = "smoke" if args.phase == "dev" else "main"
    return L.run(args, contract_path=CONTRACT, worker_path=WORKER, self_path=SELF,
        checkout_fn=checkout, completion_fn=worker_completion, command_fn=worker_command,
        recovery_priority=("experiment/RUN.json", "experiment/SUMMARY.json",
                           "experiment/records.jsonl", "experiment/inference.jsonl"))


if __name__ == "__main__":
    raise SystemExit(main())
