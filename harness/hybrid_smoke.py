"""Bounded real-GPU exercise of custom inference and persistent evidence reuse.

No job is created here. Run in the pinned vLLM image after the CUDA driver probe.
Three fixed cases exercise cheap inference, actual cheap-to-strong escalation,
then a fresh-process cache replay. These are integration checks, not a benchmark.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import hybrid_live as L
import hybrid_solver as H
import live_context as C
import selective_policy as S

ROOT = Path(__file__).resolve().parents[1]
PLAN = [
    {"name": "small-cold", "id": "custom-smoke:arithmetic", "problem": "What is 6 times 7?",
     "mode": "small_only", "small_budget": 1024},
    {"name": "cascade-cold", "id": "custom-smoke:quadratic",
     "problem": "Find the positive real root of x^2 - 5x - 14 = 0.",
     "mode": "cascade", "small_budget": 512},
    {"name": "cascade-warm", "id": "custom-smoke:quadratic",
     "problem": "Find the positive real root of x^2 - 5x - 14 = 0.",
     "mode": "cascade", "small_budget": 512},
]


def bundle(directory, index):
    directory = Path(directory)
    files = {p.relative_to(directory).as_posix(): p.read_text()
             for p in sorted(directory.rglob("*.json")) if p.is_file() and not p.is_symlink()}
    row = {"schema": "prlm.hybrid-smoke.row.v1", "index": index, "case": PLAN[index], "files": files}
    row["sha256"] = H.digest(row)
    return row


def check_rows(rows, *, require_production=True):
    """Replay decisions from retained observations, including warm-cache costs.

    This validates receipt consistency and production pins, not authentication,
    model mathematics or independence of repeated cached observations.
    """
    import nemotron_eval as N
    from value_math import COT_PREFIX, boxed, cut_text
    if len(rows) != 3 or [r["index"] for r in rows] != [0, 1, 2]:
        raise ValueError("all three fixed cases required")
    summaries, decisions, retained = [], [], []
    for index, row in enumerate(rows):
        if (row.get("case") != PLAN[index] or row.get("schema") != "prlm.hybrid-smoke.row.v1"
                or row.get("sha256") != H.digest({k: v for k, v in row.items() if k != "sha256"})):
            raise ValueError("smoke case identity changed")
        files = {k: json.loads(v) for k, v in row["files"].items()}
        req, result = files["REQUEST.json"], files["RESULT.json"]
        for key in ("id", "problem"):
            if req[key] != PLAN[index][key]:
                raise ValueError("request does not match fixed smoke input")
        policy_fields = dict(req["policy"])
        policy_fields["small"] = S.Policy(**policy_fields["small"])
        policy = H.HybridPolicy(**policy_fields)
        expected_policy = H.HybridPolicy("custom-" + PLAN[index]["mode"], PLAN[index]["mode"],
            PLAN[index]["small_budget"] + (8192 if index else 0),
            S.Policy("custom-cot", PLAN[index]["small_budget"], max_actions=8, min_votes=3,
                     min_share="1", min_margin=1))
        if policy != expected_policy or result["request_sha256"] != H.digest(req):
            raise ValueError("request policy changed")
        if result["sha256"] != H.digest({k: v for k, v in result.items() if k != "sha256"}):
            raise ValueError("result digest changed")
        context = C.Context.from_dict(files["CONTEXT.json"])
        account = result["incremental_reuse"]
        receipts = [v for k, v in sorted(files.items()) if k.startswith("cache/")]
        if (account["context_sha256"] != context.sha256 or not account["execution_contract_valid"]
                or account["cache_reuse_is_new_independent_evidence"] is not False):
            raise ValueError("invalid context/accounting claim")
        observed, events = {}, {}
        for rec in receipts:
            event, record = rec["event"], rec["retained_observation"]
            identity, obs = record["identity"], record["observation"]
            action_id = identity["action_id"]
            stage = "strong" if action_id.endswith(":strong") else "small"
            bound = 8192 if stage == "strong" else 512
            if (action_id in observed or identity["worst_case_cost"] != bound
                    or identity["cost_unit"] != "generated_tokens"
                    or identity["node_sha256"] != context.fingerprint(stage)
                    or record["action_key"] != C.digest(identity)
                    or event["action_key"] != record["action_key"]
                    or event["action_id"] != action_id or event["evidence_id"] != obs["evidence_id"]):
                raise ValueError("cached action identity mismatch")
            base = S.Observation(**{k: obs[k] for k in S.Observation.__dataclass_fields__})
            S.validate_observation(base, bound)
            if (event["logical_consumed_cost"] != base.consumed_cost
                    or event["new_consumed_cost"] != (0 if event["cache_hit"] else base.consumed_cost)):
                raise ValueError("cached execution accounting changed")
            if stage == "small":
                raw = obs["raw"]
                sample = int(action_id.rsplit(":", 1)[1])
                seed = int(hashlib.sha256((req["id"] + "\0" + req["problem"]).encode()).hexdigest()[:12], 16) + sample
                if (raw["sha256"] != H.digest({k: v for k, v in raw.items() if k != "sha256"})
                        or raw["seed"] != seed or raw["action_id"] != action_id
                        or raw["prompt"] != COT_PREFIX + f"Problem:\n{req['problem']}\n\nSolution:\n"
                        or raw["answer"] != boxed(cut_text(raw["output_text"]))
                        or raw["consumed_cost"] != len(raw["output_tokens"])
                        or base.consumed_cost != raw["consumed_cost"] or base.answer != raw["answer"]):
                    raise ValueError("small raw generation mismatch")
                if require_production and (raw["model"]["revision"] != L.SMALL_REVISION
                        or raw["model"]["weight_sha256"] != L.SMALL_WEIGHTS_SHA256
                        or raw["model"]["dtype"] != "float32"):
                    raise ValueError("small production model pin mismatch")
            else:
                spec = {"index": 0, "unique_id": req["id"], "problem": req["problem"],
                        "regime": "greedy", "seed": 1729}
                N.validate_generated_row(obs["row"], spec, N.custom_configuration())
                if base.answer != obs["row"]["answer"] or base.consumed_cost != obs["row"]["generated_tokens"]:
                    raise ValueError("strong raw generation mismatch")
                if require_production and index == 1:
                    runtime = result["strong_runtime"]
                    if (runtime["model"] != N.custom_configuration()["model"]
                            or H.digest(files["strong/RUNTIME.json"]) != runtime["runtime_sha256"]
                            or H.digest(files["strong/MODEL_FILES.json"]) != runtime["model_files_sha256"]):
                        raise ValueError("strong production provenance mismatch")
            observed[action_id] = (base, bound, obs)
            events[action_id] = event
        def action(action_id, bound):
            def execute():
                if action_id not in observed or observed[action_id][1] != bound:
                    raise S.ContractViolation("unretained or mismatched action")
                return observed[action_id][0]
            return S.Action(action_id, bound, execute)
        replay = H.decide((action(f"{req['id']}:small:cot:{i}", 512) for i in range(8)),
                          action(req["id"] + ":strong", 8192), policy)
        if json.loads(json.dumps(replay)) != result["decision"]:
            raise ValueError("live decision differs from raw observation replay")
        ordered = [a for stage in replay["stages"] for a in stage["decision"]["action_ids"]]
        if set(ordered) != set(observed) or account["events"] != [events[a] for a in ordered]:
            raise ValueError("cache contains unexecuted or reordered evidence")
        if (account["calls"] != len(ordered) or account["hits"] != sum(events[a]["cache_hit"] for a in ordered)
                or account["logical_consumed_cost"] != replay["consumed_cost"]
                or account["new_consumed_cost"] != sum(events[a]["new_consumed_cost"] for a in ordered)):
            raise ValueError("cache totals changed")
        new_small = sum(a.startswith(req["id"] + ":small:") and not events[a]["cache_hit"] for a in ordered)
        new_strong = sum(a.endswith(":strong") and not events[a]["cache_hit"] for a in ordered)
        if (result["small_observation_count"] != new_small
                or result.get("strong_observation_count", 0) != new_strong):
            raise ValueError("model invocation counts changed")
        summaries.append({"name": PLAN[index]["name"], "answer": replay["answer"],
                          "status": replay["status"], "origin": replay["origin"],
                          "logical_generated_tokens": replay["consumed_cost"],
                          "new_generated_tokens": account["new_consumed_cost"],
                          "small_generations": new_small, "strong_generations": new_strong,
                          "cache_hits": account["hits"], "wall_seconds": result["measured_wall_seconds"]})
        decisions.append(result["decision"])
        retained.append({a: value[2] for a, value in observed.items()})
    if (summaries[0]["small_generations"] < 1 or summaries[0]["strong_generations"] != 0
            or summaries[1]["small_generations"] != 1 or summaries[1]["strong_generations"] != 1
            or summaries[1]["origin"] != "strong" or decisions[1] != decisions[2]
            or retained[1] != retained[2] or summaries[2]["new_generated_tokens"] != 0
            or summaries[2]["cache_hits"] != 2 or summaries[2]["small_generations"] != 0
            or summaries[2]["strong_generations"] != 0):
        raise ValueError("required live escalation and exact warm replay not demonstrated")
    return {"schema": "prlm.hybrid-smoke.audit.v1", "verified": True, "cases": summaries,
            "scope": "three custom integration cases; no benchmark or future accuracy claim",
            "production_pins_checked": require_production, "mathematical_correctness_certified": False,
            "hashes_are_authenticated_attestation": False}


def run(args):
    import hf_checkpoint_stream as F
    import hf_run as B
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != "CUDA_DRIVER_PROBE.json" for p in out.iterdir()):
        raise ValueError("fresh smoke output directory required")
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_sha) or not 1 <= args.seconds <= 3600:
        raise ValueError("immutable source and bounded runtime required")
    started = time.monotonic()
    manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text())
    if manifest["source_sha"] != args.source_sha:
        raise ValueError("source revision mismatch")
    for name, expected in manifest["files"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError("downloaded source changed")
    L.atomic_json(out / "SOURCE.json", manifest)
    L.atomic_json(out / "SMOKE_PLAN.json", PLAN)
    receipt = {"source_sha": args.source_sha, "attempt_id": args.attempt_id,
               "status": "RUNNING", "scope_complete": False, "export_mode": "checkpoints",
               "provider_actual_charge_usd": None}
    B.save_receipt(out, receipt)
    rows, process, exit_code = [], None, 1
    def stop(signum, frame):
        raise B.TerminationRequested(signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for i in range(3):
            remaining = args.seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("custom integration body deadline reached")
            directory = out / "work" / f"case-{i}"
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "case", "--index", str(i),
                       "--outdir", str(directory), "--cache", str(out / "work" / "evidence.sqlite")]
            process = subprocess.Popen(command, cwd=ROOT, start_new_session=True)
            code = process.wait(timeout=remaining)
            if code:
                raise RuntimeError(f"case {i} exited {code}")
            rows.append(bundle(directory, i))
            import nemotron_eval as N
            N.write_batch(out / "hybrid.jsonl", rows)
            F.emit_checkpoint(out / "hybrid.jsonl", i)
        audit = check_rows(rows)
        L.atomic_json(out / "AUDIT.json", audit)
        exit_code = 0
    except (Exception, B.TerminationRequested) as exc:
        if process is not None:
            B.stop_process_group(process)
        L.atomic_json(out / "FAILURE.json", {"type": type(exc).__name__, "message": str(exc), "complete": False})
        print("HYBRID_SMOKE_FAILURE " + type(exc).__name__ + ": " + str(exc), flush=True)
    finally:
        receipt.update(status="COMPLETED" if exit_code == 0 else "FAILED",
                       scope_complete=exit_code == 0, wall_seconds=time.monotonic() - started)
        B.save_receipt(out, receipt)
        with B.bounded_export(45):
            F.emit_terminal(out)
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    p = sub.add_parser("run")
    p.add_argument("--source-sha", required=True)
    p.add_argument("--attempt-id", required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--seconds", type=int, default=900)
    p = sub.add_parser("case")
    p.add_argument("--index", type=int, choices=range(3), required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p = sub.add_parser("audit")
    p.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.operation == "run":
        return run(args)
    if args.operation == "case":
        case = PLAN[args.index]
        L.solve(case["problem"], case["id"], args.outdir, mode=case["mode"],
                small_budget=case["small_budget"], cache_path=args.cache)
        return 0
    audit = check_rows([json.loads(line) for line in (args.directory / "hybrid.jsonl").read_text().splitlines()])
    if audit != json.loads((args.directory / "AUDIT.json").read_text()):
        raise ValueError("saved smoke audit differs from recomputation")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
