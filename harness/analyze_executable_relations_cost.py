"""Recompute the original DEV3 cost diagnosis without model calls or source edits.

All analyzed bytes are pinned by the published DEV3 archive manifest. The
historical source files used to interpret timer boundaries are checked against
literal producer Git objects, so a later checkout cannot silently relabel the
analysis. This computes descriptive costs; run the full evidence verifier for
behavioral/observation validation. SQLite access is immutable/read-only.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PRODUCER = "97cbc219c347a1391e72ef439aaef3a9ef7b9e7d"
MANIFEST_SHA = "7ee46ae64ce517f267ba1aeddaf967b96aa24411c75d2be79da8f15f6b98d04f"
MANIFEST_PATH = "results/executable-relations-hf/dev-v3/evidence/MANIFEST.json"
CORE = ["harness/executable_relations_benchmark.py", "harness/executable_relations_hf.py", "harness/executable_work.py",
        "harness/incremental_journal.py", "harness/incremental_runtime.py", "harness/executable_relations.py",
        "harness/incremental_relations.py", "harness/idol_inference.py"]

DECLARATION = {'limitations': ['No DEV direct_cache, synthesize_once, or current_only_repair measurements exist.',
                 'No DEV input updates or semantic revisions were run.',
                 'No clean runtime-only hot-path, prefill, neural-forward, SQLite, commit, serialization, or '
                 'per-lifecycle timing was retained.',
                 'Handwritten timings are six tiny authored imperative oracle calculations, omit '
                 'model/Journal cost, and are not a production service comparison.',
                 'Observed memory sizes are output evidence sizes, not process RSS; MODEL allocation is GPU '
                 'weight-load metadata.',
                 'No latency or accuracy generalization follows from this one small development sample.'],
 'proposed_next_measurements': ['Compare full cost and correctness against the actual synthesize_once '
                                'baseline on the unchanged EVAL population.',
                                'For a future separately frozen protocol, measure named timer spans for '
                                'canonicalization, commit, qualification, execution, current checking, and '
                                'complete audit.',
                                'Separate immutable raw inference evidence from mutable semantic state using '
                                'content-verified references; retain all failures and source-cut '
                                'obligations.',
                                'Measure increasing update horizons and retained-case counts, with '
                                'construction, repair, persistence, cold audit, and failures included.'],
 'schema': 'prlm.executable-relations-cost-diagnosis.v1',
 'scope': 'DEV3 only: six initial contracts, retained_repair and imperative handwritten oracle; no '
          'comparator or changing-input amortization measurement',
 'timer_boundaries': {'attribution_limit': 'State minus provider is unallocated observed elapsed time, not a '
                                           'measured pure Journal or SQLite cost.',
                      'benchmark_outside_states': 'Includes full-Journal audit/replay/restart and final '
                                                  'state/lifecycle checkpoint writes and other loop/report '
                                                  'overhead. No separate lifecycle timer was retained.',
                      'cold_audit': 'Only ranking performed checkout+cold(answer). Other five rows retain '
                                    'approximately microsecond timing of a skipped conditional.',
                      'generation': 'Includes neural forwards, synchronized logit transfer, '
                                    'quantization/features, selectors, hashing, trace writes, repeated '
                                    'output decoding. Remainder after selector timers is not pure neural/GPU '
                                    'compute.',
                      'provider': 'MeasuredProvider timer includes request/identity copying, encoding, '
                                  'actual provider generation, observation creation; excludes its final '
                                  'checkpoint emit.',
                      'state': 'Includes initialization, work protocol, attempts and their checkpoint emits, '
                               'parsing/lowering/current checks, historical qualification if reached, cold '
                               'audit if ready, resource/learning inspection; excludes its final state '
                               'checkpoint emit.',
                      'worker': 'Worker-body timer; excludes container startup/bootstrap before run() and '
                                'final transport export after run(). It is not full billed job duration.'}}


def require(value, message):
    if not value:
        raise ValueError(message)


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def identity(path):
    data = Path(path).read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def compute(root, *, manifest=ROOT / MANIFEST_PATH):
    root, manifest = Path(root), Path(manifest)
    if (root / "experiment").is_dir():
        root = root / "experiment"
    require(identity(manifest)["sha256"] == MANIFEST_SHA, "published DEV3 manifest differs")
    inventory = json.loads(manifest.read_bytes())["files"]
    used = {}
    def retained(relative):
        path = root / relative
        actual = identity(path)
        require(actual == inventory.get("experiment/" + relative), "original evidence differs: " + relative)
        used[relative] = actual
        return path
    report = json.loads(retained("RESULTS.json").read_bytes())
    run = json.loads(retained("RUN.json").read_bytes())
    model = json.loads(retained("MODEL.json").read_bytes())
    source = json.loads(retained("SOURCE.json").read_bytes())
    require(source["declared_source_commit"] == PRODUCER and run["phase"] == "dev"
            and report["configuration"]["methods"] == ["retained_repair"], "analysis requires original DEV3 scope")
    for name in CORE:
        data = subprocess.check_output(["git", "--no-replace-objects", "cat-file", "blob", PRODUCER + ":" + name], cwd=ROOT)
        require(hashlib.sha256(data).hexdigest() == source["files_sha256"][name], "historical timer/source meaning differs")
    bycase = defaultdict(list)
    for item in report["attempts"]:
        bycase[item["case"]].append(item)
    def tokens(attempts, field):
        return sum(len(a["observation"][field]) for a in attempts)
    def timing(attempts, field):
        return sum(a["observation"]["generation_metrics"][field] for a in attempts)
    rows, admissions, journal_totals = [], [], Counter()
    for state in report["records"]:
        if state["method"] == "handwritten":
            continue
        case, attempts = state["case"], bycase[state["case"]]
        relative = "journals/" + case + "-retained_repair.sqlite"
        path = retained(relative)
        wal = Path(str(path) + "-wal")
        require(not wal.exists() or wal.stat().st_size == 0,
                "analysis requires immutable exported main files, not a live WAL Journal")
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        tables, copies, formats, case_admissions = {}, Counter(), Counter(), []
        observation_bytes = [0]
        def visit(value):
            if isinstance(value, dict):
                if {"generation_id", "generated_token_ids", "answer", "input_token_ids"} <= value.keys():
                    copies[value["generation_id"]] += 1
                    observation_bytes[0] += len(canon(value).encode())
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)
        try:
            for table in ("states", "events"):
                bodies = [body for (body,) in db.execute("SELECT body FROM " + table)]
                tables[table] = {"rows": len(bodies), "body_bytes": sum(len(x.encode()) for x in bodies),
                                 "max_body_bytes": max(len(x.encode()) for x in bodies)}
                for text in bodies:
                    value = json.loads(text); visit(value)
                    if table == "states":
                        formats[value.get("schema", "unknown")] += 1
                    elif value["event_id"].endswith("/admit"):
                        for admission in value["request"]["updates"].values():
                            if isinstance(admission, dict) and {"accepted", "reasons", "new_consumed_cost"} <= admission.keys():
                                item = {"case": case, **admission}
                                case_admissions.append(item); admissions.append(item)
        finally:
            db.close()
        provider = sum(a["wall_seconds"] for a in attempts)
        inputs = {k: v["value"] for k, v in attempts[0]["request"]["inputs"].items()}
        life = next(item for item in report["lifecycle"] if item["case"] == case)
        require(used[relative]["bytes"] == life["journal_bytes"], "reported Journal size differs")
        rows.append({"case": case, "family": state["family"], "status": state["status"], "correct": state["correct"],
            "state_wall_seconds": state["wall_seconds"], "provider_wall_seconds": provider,
            "state_minus_provider_seconds": state["wall_seconds"] - provider, "cold_audit_seconds": state["cold_audit_seconds"],
            "cold_audit_performed": state["status"] == "ready", "physical_calls": len(attempts), "retries": len(attempts) - 1,
            "input_tokens": tokens(attempts, "input_token_ids"), "generated_tokens": tokens(attempts, "generated_token_ids"),
            "generation_seconds": timing(attempts, "generation_seconds"), "native_seconds": timing(attempts, "native_seconds"),
            "reference_seconds": timing(attempts, "reference_seconds"),
            "retry_same_raw_output_as_first": len(attempts) > 1 and attempts[0]["observation"]["answer"] == attempts[1]["observation"]["answer"],
            "input_rows": {k: len(v) if isinstance(v, list) else None for k, v in inputs.items()}, "input_json_bytes": len(canon(inputs).encode()),
            "grammar_json_bytes": len(canon(attempts[0]["request"]["grammar"]).encode()),
            "initial_public_request_json_bytes": len(canon(attempts[0]["request"]).encode()),
            "retained_cases": len(state["learning"]["cases"]), "refuted_programs": len(state["learning"]["rejected"]),
            "journal": {"path": relative, **used[relative], "tables": tables, "state_formats": dict(formats),
                        "complete_observation_copies": sum(copies.values()), "copies_by_generation_id": dict(copies),
                        "serialized_observation_subobject_bytes": observation_bytes[0]}, "admissions": case_admissions})
        journal_totals.update({"bytes": used[relative]["bytes"], "states": tables["states"]["rows"], "events": tables["events"]["rows"],
            "state_body_bytes": tables["states"]["body_bytes"], "event_body_bytes": tables["events"]["body_bytes"],
            "complete_observation_copies": sum(copies.values()), "serialized_observation_subobject_bytes": observation_bytes[0],
            "full_snapshots": formats["prlm.incremental-runtime.v1"], "deltas": formats["prlm.incremental-state-delta.v1"]})
    attempts = report["attempts"]
    retries = [items[1] for items in bycase.values() if len(items) > 1]
    repeated = [items[1] for items in bycase.values() if len(items) > 1 and items[0]["observation"]["answer"] == items[1]["observation"]["answer"]]
    state_wall = sum(row["state_wall_seconds"] for row in rows)
    provider = sum(a["wall_seconds"] for a in attempts)
    oracle = sum(row["wall_seconds"] for row in report["records"] if row["method"] == "handwritten")
    generation, native, reference = (timing(attempts, key) for key in ("generation_seconds", "native_seconds", "reference_seconds"))
    unique = sum(len(canon(a["observation"]).encode()) for a in attempts)
    journal_totals["unique_original_observation_json_bytes"] = unique
    journal_totals["duplicate_observation_subobject_bytes"] = journal_totals["serialized_observation_subobject_bytes"] - unique
    journal_totals["observation_share_of_state_event_json_bytes"] = journal_totals["serialized_observation_subobject_bytes"] / (journal_totals["state_body_bytes"] + journal_totals["event_body_bytes"])
    groups = defaultdict(lambda: {"files": 0, "bytes": 0})
    for name, item in inventory.items():
        if name.startswith("experiment/"):
            relative = name[len("experiment/"):]
            retained(relative)
            group = relative.split("/")[0]
            groups[group]["files"] += 1; groups[group]["bytes"] += item["bytes"]
    raw_names = ["RESULTS.json", "RUN.json", "MODEL.json", "SOURCE.json", "CONTRACT.json", "records.jsonl", "inference.jsonl"] + [row["journal"]["path"] for row in rows]
    result = {**deepcopy(DECLARATION), "source_commit": source["declared_source_commit"], "contract_sha256": run["contract_sha256"],
      "archive_manifest": {"path": MANIFEST_PATH, **identity(manifest)}, "raw_sources": {name: used[name] for name in raw_names},
      "producer_code_sha256": {name: source["files_sha256"][name] for name in CORE}, "device": model["device"],
      "model": {"repo": model["repo"], "revision": model["revision"], "dtype": model["dtype"], "decoder": model["actual_decoder"]},
      "outcomes": {"initial_states": len(rows), "ready_correct": sum(row["correct"] for row in rows),
        "unsafe_ready": sum(row["status"] == "ready" and not row["correct"] for row in rows), "provider_calls": len(attempts),
        "accepted_proposals": sum(a["accepted"] for a in admissions),
        "invalid_program_rejections": sum(any(reason.startswith("proposal-rejected:") for reason in a["reasons"]) for a in admissions),
        "checker_rejections": sum(any(reason.startswith("checker-rejected:") for reason in a["reasons"]) for a in admissions),
        "domain_refusals": sum("program-domain-refused" in a["reasons"] for a in admissions),
        "successful_retries": sum(len(bycase[row["case"]]) > 1 and row["correct"] for row in rows)},
      "timing_seconds": {"worker": run["wall_seconds"], "load_scope": run["load_seconds"], "benchmark": report["wall_seconds"],
        "summed_retained_repair_states": state_wall, "summed_handwritten_oracle": oracle, "summed_provider_calls": provider,
        "state_minus_provider": state_wall - provider, "recorded_cold_audit_inside_states": sum(row["cold_audit_seconds"] for row in rows),
        "benchmark_outside_state_timers": report["wall_seconds"] - state_wall - oracle,
        "worker_minus_load_and_benchmark": run["wall_seconds"] - run["load_seconds"] - report["wall_seconds"],
        "generation_inside_provider": generation, "native_selection_inside_generation": native, "reference_selection_inside_generation": reference,
        "generation_minus_timed_selectors": generation - native - reference, "provider_minus_generation": provider - generation},
      "token_and_retry_totals": {"input_tokens": tokens(attempts, "input_token_ids"), "generated_tokens": tokens(attempts, "generated_token_ids"),
        "retry_calls": len(retries), "retry_input_tokens": tokens(retries, "input_token_ids"), "retry_generated_tokens": tokens(retries, "generated_token_ids"),
        "retry_provider_seconds": sum(a["wall_seconds"] for a in retries), "identical_output_retry_calls": len(repeated),
        "identical_output_retry_input_tokens": tokens(repeated, "input_token_ids"), "identical_output_retry_generated_tokens": tokens(repeated, "generated_token_ids"),
        "identical_output_retry_provider_seconds": sum(a["wall_seconds"] for a in repeated)},
      "journal_totals": dict(journal_totals), "experiment_file_groups": dict(groups), "families": rows,
      "attempts": [{"case": a["case"], "generation_id": a["observation"]["generation_id"],
         "input_tokens": len(a["observation"]["input_token_ids"]), "generated_tokens": len(a["observation"]["generated_token_ids"]),
         "provider_seconds": a["wall_seconds"], "generation_metrics": a["observation"]["generation_metrics"],
         "raw_output_sha256": hashlib.sha256(a["observation"]["answer"].encode()).hexdigest()} for a in attempts]}
    for name, expected in used.items():
        require(identity(root / name) == expected, "retained input changed during analysis")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Recovered export or experiment directory")
    parser.add_argument("--manifest", type=Path, default=ROOT / MANIFEST_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path, help="Require exact reproduction of an existing diagnosis JSON")
    args = parser.parse_args(argv)
    result = compute(args.root, manifest=args.manifest)
    encoded = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.check:
        require(encoded == args.check.read_bytes(), "recomputed diagnosis differs from the retained JSON")
    if args.output:
        args.output.write_bytes(encoded)
    print(json.dumps({"schema": result["schema"], "sha256": hashlib.sha256(encoded).hexdigest(),
                      "bytes": len(encoded), "exact_reproduction": bool(args.check), "new_model_calls": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
