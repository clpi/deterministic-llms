"""Fixed MATH baselines on one separately validated GPU cohort; no fitting.

The validation report may describe an incomplete campaign. The requested cohort
must itself be complete and its exact files must match the validator's hashes.
Failed scientific controls are preserved; they do not become successful claims.
"""
import argparse
import hashlib
import json
from pathlib import Path

import evaluation_integrity as E
import value_math as M
import value_search as S


SCHEMA = "prlm.fixed-math-baselines.v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixed_predictions(methods, confidences):
    """Generated observations only. Gold is not part of this interface."""
    clusters = M.Clusters("")
    pools = {}
    for side in ("cot", "pal"):
        method = methods[side + "-8"]
        pools[side + "8"] = [
            (clusters.id(method["answers"][j]), confidences[side + "-8"][j],
             side, M.ntok(method["paths"][j])) for j in range(8)
        ]
    pools["cot8+pal8"] = pools["cot8"] + pools["pal8"]
    rules = dict(S.FLOOR)
    rules.update({name + "@16": rule for name, rule in S.FLOOR16.items()})
    result = {}
    for name, (pool, aggregator) in rules.items():
        candidate = S.aggregate(pools[pool], aggregator)
        result[name] = {
            "answer": None if candidate is None else clusters.reps[int(candidate)],
            "solution_tokens": sum(trace[3] for trace in pools[pool]),
        }
    for side in ("cot", "pal"):
        method = methods[side + "-greedy"]
        result[side + "_greedy"] = {
            "answer": method["answers"][0],
            "solution_tokens": M.ntok(method["paths"][0]),
        }
    return result


def summarize(predictions):
    if not predictions:
        raise ValueError("empty evaluation")
    names = list(predictions[0]["policies"])
    if any(set(row["policies"]) != set(names) for row in predictions):
        raise ValueError("inconsistent fixed family")
    result = {}
    for name in names:
        rows = [row["policies"][name] for row in predictions]
        n = len(rows)
        accepted = sum(row["answer"] is not None for row in rows)
        correct = sum(row["correct"] for row in rows)
        tokens = sum(row["solution_tokens"] for row in rows)
        result[name] = {
            "problems": n, "accepted": accepted, "correct": correct,
            "errors": accepted - correct, "abstentions": n - accepted,
            "accuracy": correct / n, "coverage": accepted / n,
            "generated_solution_tokens": tokens, "mean_solution_tokens": tokens / n,
        }
    return result


def validate_inputs(directory, validation, repo):
    key = "math:" + repo
    cohort = validation.get("cohorts", {}).get(key)
    if not cohort or not cohort.get("generation_complete") or cohort.get("errors"):
        raise ValueError("requested cohort has not passed complete generation validation")
    files = cohort.get("files", {})
    if not files:
        raise ValueError("validation does not bind source files")
    directory = Path(directory)
    for name, identity in files.items():
        if Path(name).name != name or sha(directory / name) != identity["sha256"]:
            raise ValueError("validated source-file identity mismatch: " + name)
    rows = M.rows_of(directory)
    if set(rows) != {(repo, i) for i in E.expected_indices("math", repo)}:
        raise ValueError("exact declared cohort identities required")
    return cohort, rows


def run(directory, validation_path, repo, output):
    validation = json.loads(Path(validation_path).read_text())
    cohort, rows = validate_inputs(directory, validation, repo)
    source_files = [__file__, E.__file__, M.__file__, S.__file__]
    source_hashes = {Path(p).name: sha(p) for p in source_files}
    # Construct every prediction before any correctness evaluation. This family
    # is declared in source and has no label-dependent selection step.
    predictions = [{"index": i, "policies": fixed_predictions(row["methods"], row["conf"])}
                   for (_, i), row in sorted(rows.items())]
    for prediction in predictions:
        cluster = M.Clusters(rows[(repo, prediction["index"])]["gold"])
        for result in prediction["policies"].values():
            result["correct"] = bool(cluster.correct(cluster.id(result["answer"])))
    report = {
        "schema": SCHEMA, "benchmark": "math", "model": repo,
        "designation": "FIXED_POLICIES_ON_COMPLETE_SECONDARY_COHORT",
        "generation_complete": True,
        "campaign_complete": validation.get("generation_complete", False),
        "controls": cohort["controls"], "control_passed": cohort["control_passed"],
        "source_pin": validation["source_pin"], "source_profile": validation["source_profile"],
        "validation_sha256": sha(validation_path), "input_files": cohort["files"],
        "model_inputs": cohort["model_inputs"], "dataset_identities": cohort["phases"]["base"]["dataset_identities"],
        "population_ids": [row["index"] for row in predictions],
        "population_digest": E.population_fingerprint([("math", repo, row["index"]) for row in predictions]),
        "selection": "None. Every fixed rule is reported; no test-selected winner is declared.",
        "rules": {**S.FLOOR, **{name + "@16": rule for name, rule in S.FLOOR16.items()}},
        "all": summarize(predictions),
        "even": summarize([row for row in predictions if row["index"] % 2 == 0]),
        "odd": summarize([row for row in predictions if row["index"] % 2 == 1]),
        "predictions": predictions,
        "cost_scope": "Stored solution tokens through first EOS, including EOS. Does not include confidence computation, prompt prefill, checker execution, reward scoring, padding, total GPU time or dollars.",
        "observed_collection_cost": cohort["cost"],
        "primary_claim_admissible": False, "generalization_established": False,
        "batch_invariance_established": False, "SOTA_established": False,
        "fitted_amendment15_16_summary": "Deferred until the same-generation Qwen1.7 development cohort exists.",
        "source_sha256": source_hashes,
    }
    # Refuse a result assembled while the source or validated input files change.
    validate_inputs(directory, validation, repo)
    if source_hashes != {Path(p).name: sha(p) for p in source_files}:
        raise ValueError("scoring source changed during evaluation")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "all": report["all"]}))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("validation")
    parser.add_argument("output")
    parser.add_argument("--repo", default="Qwen/Qwen3-4B-Base")
    args = parser.parse_args()
    run(args.directory, args.validation, args.repo, args.output)
