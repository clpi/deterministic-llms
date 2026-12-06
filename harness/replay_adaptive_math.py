"""Replay the frozen adaptive family into a fresh directory without reading gold.

This is a new invocation of the reconstructed runtime. It cannot overwrite or
masquerade as the byte-preserved historical prediction archive. It uses the
retained DEV-only fit unless an explicit calibration file is supplied.
"""
from collections import Counter
from dataclasses import asdict
import argparse
import json
from pathlib import Path

import adaptive_archive as Z
import adaptive_math as A
import selective_math as M


DEFAULT_DIRECTORY = A.ROOT / "out/value/math-primary-cpu-adaptive"
DEFAULT_INPUT = A.ROOT / "out/value/math-primary-cpu/math-Qwen_Qwen3-1.7B-Base.jsonl.gz"


def records(rows, calibration, statistics, comparison_factory=M.MathComparison):
    """Expose only observed trace callbacks to the runtime; gold is never used."""
    policies = A.family() + A.controls()
    for row in rows:
        identity = M.example_id(row["index"])
        comparison = comparison_factory()
        for policy in policies:
            actions = A.replay_actions(row["methods"], row["conf"], identity, comparison)
            decision = A.decide(actions, policy, calibration)
            stats = statistics.setdefault(policy.policy_id, Counter())
            stats["problems"] += 1
            stats["accepted"] += decision["status"] == "accepted"
            stats["generated_solution_tokens"] += decision["consumed_cost"]
            stats["actions"] += decision["action_count"]
            stats["invariance_stops"] += decision["reason"] == "winner_invariant"
            yield {"identity": identity, "decision": decision}


def replay(input_path, calibration_path, output_directory, limit=500):
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("limit must be one through500; partial runs are marked incomplete")
    output = Path(output_directory)
    if output.exists() or output.is_symlink():
        raise ValueError("new replay requires a nonexistent output directory")
    contract = A.frozen_contract()
    calibration = json.loads(Path(calibration_path).read_text())
    if (calibration.get("contract_sha256") != A.CONTRACT_SHA256
            or calibration.get("sha256") != A.digest({k: v for k, v in calibration.items() if k != "sha256"})
            or calibration.get("training_ids") != [M.example_id(i) for i in range(0, 500, 2)]):
        raise ValueError("calibration identity or frozen DEV training population differs")
    rows = M.load_rows(input_path)
    selected = rows[:limit]
    output.mkdir(parents=True)
    receipt = {"schema": "prlm.adaptive-reconstructed-replay.v1", "status": "RUNNING",
        "complete": False, "historical_archive_replacement": False,
        "input_sha256": M.file_hash(input_path), "model": M.MODEL,
        "model_revision": rows[0]["inputs"]["commit"], "dataset_sha256": rows[0]["data_sha256"],
        "contract_sha256": A.CONTRACT_SHA256, "calibration_sha256": calibration["sha256"],
        "calibration_file_sha256": M.file_hash(calibration_path),
        "source_sha256": {Path(p).name: M.file_hash(p) for p in (__file__, A.__file__, M.__file__, Z.__file__, A.S.__file__)},
        "indices": [r["index"] for r in selected], "policies": [asdict(p) for p in A.family() + A.controls()],
        "gold_used_by_replay": False, "new_model_generations": 0, "policy_selection": None,
        "generalization_established": False, "cost_excludes": contract["excluded_costs"]}
    M.atomic_json(output / "REPLAY.json", receipt)
    M.atomic_json(output / "CALIBRATION.json", calibration)
    statistics = {}
    try:
        descriptor = Z.write_records(records(selected, calibration, statistics), output)
        verification = Z.verify(output)
        if verification["records"] != limit * 24:
            raise ValueError("replay archive does not contain the complete declared family")
        receipt.update(status="COMPLETE" if limit == 500 else "PARTIAL_DIAGNOSTIC",
                       complete=limit == 500, archive=descriptor, archive_verified=True,
                       statistics={k: dict(v) for k, v in statistics.items()})
    except Exception as exc:
        receipt.update(status="FAILED", error={"type": type(exc).__name__, "message": str(exc)})
        M.atomic_json(output / "REPLAY.json", receipt)
        raise
    M.atomic_json(output / "REPLAY.json", receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--calibration", type=Path, default=DEFAULT_DIRECTORY / "CALIBRATION_RECONSTRUCTED.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=500, help="diagnostic prefix only; values below500 cannot be complete")
    args = p.parse_args()
    result = replay(args.input, args.calibration, args.output, args.limit)
    print(json.dumps({k: result[k] for k in ("status", "complete", "gold_used_by_replay", "policy_selection", "statistics")}, indent=2))


if __name__ == "__main__":
    main()
