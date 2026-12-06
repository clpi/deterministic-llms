"""Reconstructed independent auditor and scorer of the preserved adaptive archive.

The original JSONL is never rewritten. Recovered source and rescored summaries
have new identities; original inference-source and fit hashes remain historical.
"""
from collections import Counter
from dataclasses import asdict
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import time

import adaptive_archive as Z
import adaptive_math as A
import selective_math as M


PAYLOAD_SHA = "0abb1b7c03a4ed14e51a35220caebc66507aa7b301605116e114bfd578dfec2e"
CPU_SHA = "1581c73c412f8f1bd11a4e8489379af176d2fe7a9a00becfc0113207f8f762ae"
HISTORICAL_REPORT_SHA = "3abc70ae9be1b1f78b68c201471b0ef38e30e8d315ccc3d79ef766573ce0b189"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def terminal_guard(policy, counts, costs, scores):
    """Independent reconstruction of mandatory guard priority and certificate."""
    channels = (policy.route.split("_")[0],) if policy.route.endswith("_only") else ("cot", "pal")
    actions = sum(counts.values())
    if actions >= policy.max_actions:
        return "action_limit", None
    remaining = min(policy.max_actions - actions, sum(8 - counts[channel] for channel in channels))
    if remaining == 0:
        return "actions_exhausted", None
    if sum(costs.values()) + 512 > policy.budget:
        return "budget_guard", None
    if not scores:
        return None, None
    leader = max(scores, key=scores.get)
    rival = max([0.0] + [value for key, value in scores.items() if key != leader])
    margin, bound = scores[leader] - rival, 2.0 * remaining
    guard = max(1.0, abs(scores[leader]), abs(rival), abs(bound)) * 1e-12
    if scores[leader] <= 0 or margin <= bound + guard:
        return None, None
    return "winner_invariant", {"leader_key": leader, "leader_score": scores[leader],
        "largest_rival_or_unseen": rival, "margin": margin, "remaining_observations": remaining,
        "per_vote_absolute_bound": 2.0, "adversarial_margin_reduction_bound": bound,
        "numerical_guard": guard, "winner_invariant": True, "correctness_certified": False}


def choose(policy, counts, costs, valid_counts, key_counts, scores):
    channels = (policy.route.split("_")[0],) if policy.route.endswith("_only") else ("cot", "pal")
    available = [channel for channel in channels if counts[channel] < 8]
    if policy.route != "information":
        return min(available, key=lambda channel: (counts[channel], channel != "cot"))
    for channel in ("cot", "pal"):
        if channel in available and counts[channel] == 0:
            return channel
    leader = max(scores, key=scores.get) if scores else None
    if leader is not None and scores[leader] <= 0:
        leader = None
    utilities = {}
    for channel in available:
        n, valid = counts[channel], valid_counts[channel]
        probability_valid = (valid + 1) / (n + 2)
        probability_leader = (key_counts[channel][leader] + 1) / (valid + len(scores) + 1)
        value = 1 - probability_leader + 1 / (1 + valid) + math.sqrt(math.log(2 + sum(counts.values())) / (1 + n))
        utilities[channel] = probability_valid * value / ((costs[channel] + 512) / (n + 1))
    return max(available, key=lambda channel: utilities[channel])


def audit_decision(record, row, policy, calibration, comparison=None):
    identity, d = record["identity"], record["decision"]
    require(identity == M.example_id(row["index"]), "wrong question identity")
    require(d["policy_id"] == policy.policy_id and d["policy_sha256"] == A.digest(asdict(policy)), "wrong frozen policy")
    require(d["contract_sha256"] == A.CONTRACT_SHA256 and d["calibration_sha256"] == A.HISTORICAL_FIT_SHA256,
            "changed historical contract or calibration identity")
    require(d["sha256"] == A.digest({k: v for k, v in d.items() if k != "sha256"}), "decision hash mismatch")
    counts, costs, valid = {"cot": 0, "pal": 0}, {"cot": 0, "pal": 0}, {"cot": 0, "pal": 0}
    key_counts, scores, representatives = {"cot": Counter(), "pal": Counter()}, {}, {}
    keys = M.IncrementalKeys(comparison)
    previous, evidence_ids, max_delta = None, set(), 0.0
    for index, e in enumerate(d["events"]):
        require(terminal_guard(policy, counts, costs, scores)[0] is None, "event after a mandatory terminal guard")
        channel = choose(policy, counts, costs, valid, key_counts, scores)
        require(e["channel"] == channel, "route used unobserved or wrong-channel information")
        sample = counts[channel]
        action_id = f"{identity}:{channel}:{sample}"
        require(e["action_id"] == action_id and e["evidence_id"] == action_id and action_id not in evidence_ids,
                "nonprefix or duplicated evidence")
        require(e["sequence"] == index and e["previous_sha256"] == previous
                and e["sha256"] == A.digest({k: v for k, v in e.items() if k != "sha256"}), "event hash chain mismatch")
        require(e["reserved_total_before_callback"] == sum(costs.values()) + 512
                and e["reserved_total_before_callback"] <= policy.budget, "missing or unaffordable reservation")
        method = row["methods"][channel + "-8"]
        answer, token_cost = method["answers"][sample], M.token_cost(method["paths"][sample])
        key = keys.observe(answer)
        confidence = row["conf"][channel + "-8"][sample] or {}
        observed_features = {name: float(confidence[name]) if A.finite(confidence.get(name)) else None for name in A.FEATURES[:-1]}
        observed_features["tokens_over_512"] = token_cost / 512
        require(e["answer"] == answer and e["answer_key"] == key and e["features"] == observed_features,
                "answer, incremental key, or observed feature differs from original trace")
        require(e["consumed_cost"] == token_cost and e["status"] == ("ok" if key is not None else "invalid"),
                "response cost/status differs from original trace")
        predicted = A.weight(observed_features, channel, policy.aggregator, calibration) if key is not None else 0.0
        require(A.finite(e["vote"]) and -2 <= e["vote"] <= 2, "unbounded or nonfinite vote")
        delta = abs(e["vote"] - predicted)
        max_delta = max(max_delta, delta)
        require(delta <= 1e-10, "archived vote disagrees with DEV-only reconstructed fit")
        counts[channel] += 1
        costs[channel] += token_cost
        require(e["cumulative_cost"] == sum(costs.values()), "cumulative cost mismatch")
        if key is not None:
            valid[channel] += 1
            key_counts[channel][key] += 1
            scores[key] = scores.get(key, 0.0) + e["vote"]
            representatives.setdefault(key, answer)
        evidence_ids.add(action_id)
        previous = e["sha256"]
    reason, certificate = terminal_guard(policy, counts, costs, scores)
    leader = max(scores, key=scores.get) if scores else None
    if leader is not None and scores[leader] <= 0:
        leader = None
    require(reason is not None and d["reason"] == reason and d["certificate"] == certificate,
            "terminal reason, earliest stopping, or full certificate mismatch")
    require(d["channel_counts"] == counts and d["action_count"] == sum(counts.values())
            and d["consumed_cost"] == sum(costs.values()) and d["scores"] == scores
            and d["last_event_sha256"] == previous and d["cost_unit"] == "generated_solution_tokens",
            "final counters, costs, or scores differ")
    require(d["answer_key"] == leader and d["answer"] == (representatives[leader] if leader is not None else None)
            and d["status"] == ("accepted" if leader is not None else "abstained"), "selected answer or abstention mismatch")
    return max_delta


def audit(directory, cpu_path):
    directory = Path(directory)
    A.frozen_contract()
    require(M.file_hash(cpu_path) == CPU_SHA, "recovery must use the exact authoritative primary CPU archive")
    descriptor = Z.load_descriptor(directory)
    require(descriptor["uncompressed"]["sha256"] == PAYLOAD_SHA, "historical decision bytes changed")
    rows = M.load_rows(cpu_path)
    calibration = json.loads((directory / "CALIBRATION_RECONSTRUCTED.json").read_text())
    require(calibration["sha256"] == A.digest({k: v for k, v in calibration.items() if k != "sha256"}), "reconstructed fit hash mismatch")
    require(calibration["training_ids"] == [M.example_id(i) for i in range(0, 500, 2)], "fit population changed")
    policies = {p.policy_id: p for p in A.family() + A.controls()}
    comparisons = {M.example_id(i): M.MathComparison() for i in range(500)}
    decisions, count, events, certificates, max_delta = {name: {} for name in policies}, 0, 0, 0, 0.0
    for line in Z.iter_lines(directory):
        record = json.loads(line)
        identity, d = record["identity"], record["decision"]
        policy = policies.get(d["policy_id"])
        require(policy is not None and identity in comparisons, "undeclared policy or question")
        require(identity not in decisions[policy.policy_id], "duplicate question/policy decision")
        row = rows[int(identity.rsplit(":", 1)[1])]
        delta = audit_decision(record, row, policy, calibration, comparisons[identity])
        max_delta = max(max_delta, delta)
        decisions[policy.policy_id][identity] = d
        count += 1
        events += len(d["events"])
        certificates += d["certificate"] is not None
        if count % 1000 == 0:
            print(f"audited {count}/12000 preserved decisions", flush=True)
    expected_ids = {M.example_id(i) for i in range(500)}
    require(all(set(population) == expected_ids for population in decisions.values()), "incomplete frozen family population")
    if (directory / "REPORT.json").exists():
        verify_report(directory, decisions)
    result = {"schema": "prlm.adaptive-reconstruction-audit.v1", "verified": True,
              "decisions": count, "events": events, "certificates": certificates,
              "original_decision_payload_sha256": PAYLOAD_SHA, "source_cpu_sha256": CPU_SHA,
              "reconstructed_calibration_sha256": calibration["sha256"],
              "maximum_archived_vote_vs_refit_absolute_difference": max_delta,
              "numerical_comparison_tolerance": 1e-10,
              "gold_used_for_runtime_audit": False, "incremental_answer_keys_rechecked": True,
              "all_pre_event_terminal_guards_checked": True, "source_reconstruction_byte_identical": False,
              "generalization_established": False, "correctness_certified": False}
    M.atomic_json(directory / "AUDIT.json", result)
    return rows, decisions, result


def metrics(population, judgments):
    n = len(population)
    accepted = sum(d["status"] == "accepted" for d in population.values())
    correct = sum(judgments[key] is True for key in population)
    cost = sum(d["consumed_cost"] for d in population.values())
    actions = sum(d["action_count"] for d in population.values())
    return {"problems": n, "accepted": accepted, "correct": correct, "coverage": accepted / n,
            "correct_overall": correct / n, "conditional_risk": (accepted - correct) / accepted if accepted else None,
            "total_cost": cost, "mean_cost": cost / n, "actions": actions, "mean_actions": actions / n,
            "invariance_stops": sum(d["reason"] == "winner_invariant" for d in population.values()),
            "terminal_reasons": dict(Counter(d["reason"] for d in population.values())),
            "cost_unit": "generated_solution_tokens", "population_sha256": A.digest(sorted(population))}


def verify_report(directory, decisions):
    """Rebuild every stored metric and paired count from retained decisions/judgments."""
    directory = Path(directory)
    report = json.loads((directory / "REPORT.json").read_text())
    require(report["policies"] == [asdict(p) for p in A.family()]
            and report["controls"] == [asdict(p) for p in A.controls()], "reported policy grid differs from frozen family")
    require(report["policy_selection"] is None and report["generalization_established"] is False
            and report["fresh_benchmark"] is False and report["correctness_certified"] is False,
            "report makes an unsupported selection or inference claim")
    expected = {(name, identity) for name, population in decisions.items() for identity in population}
    judgments = {}
    with (directory / "judgments.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            key = record["policy_id"], record["identity"]
            require(key in expected and key not in judgments and type(record["correct"]) in (bool, type(None)), "invalid stored judgment inventory")
            decision = decisions[key[0]][key[1]]
            require((record["correct"] is None) == (decision["status"] != "accepted"), "judgment missingness differs from abstention")
            judgments[key] = record["correct"]
    require(set(judgments) == expected, "incomplete stored judgments")
    splits = {"dev_even250": range(0, 500, 2), "evaluation_odd250": range(1, 500, 2), "previous_final125_reused": range(3, 500, 4)}
    require(set(report["metrics"]) == set(splits) and set(report["paired"]) == set(splits), "report split inventory mismatch")
    for split, indices in splits.items():
        ids = [M.example_id(i) for i in indices]
        require(set(report["metrics"][split]) == set(decisions), "reported metric policy inventory mismatch")
        for name, population in decisions.items():
            expected_metrics = metrics({key: population[key] for key in ids}, {key: judgments[name, key] for key in ids})
            require(report["metrics"][split][name] == expected_metrics, "reported metric value mismatch")
        information_policies = [p for p in A.family() if p.route == "information"]
        require(set(report["paired"][split]) == {p.policy_id for p in information_policies}, "paired comparison inventory mismatch")
        for p in information_policies:
            control = f"b{p.budget}-interleave-{p.aggregator}"
            counts = Counter((judgments[p.policy_id, key] is True, judgments[control, key] is True) for key in ids)
            expected_pair = {"control": control, "problems": len(ids), "both_correct": counts[True, True],
                "information_only": counts[True, False], "interleave_only": counts[False, True], "neither_correct": counts[False, False],
                "mean_cost_difference": report["metrics"][split][p.policy_id]["mean_cost"] - report["metrics"][split][control]["mean_cost"]}
            require(report["paired"][split][p.policy_id] == expected_pair, "reported paired counts differ")
    return True


def score(directory, cpu_path):
    """First audit every decision, then introduce gold to the separate judge."""
    started = time.monotonic()
    directory = Path(directory)
    rows, decisions, audit_result = audit(directory, cpu_path)
    judge = M.MathJudge({M.example_id(row["index"]): row["gold"] for row in rows})
    judgments = {name: {identity: (bool(judge.correct(identity, d["answer"])) if d["status"] == "accepted" else None)
                        for identity, d in population.items()} for name, population in decisions.items()}
    splits = {"dev_even250": list(range(0, 500, 2)), "evaluation_odd250": list(range(1, 500, 2)),
              "previous_final125_reused": list(range(3, 500, 4))}
    table, paired = {}, {}
    for split, indices in splits.items():
        ids = [M.example_id(i) for i in indices]
        table[split] = {name: metrics({key: population[key] for key in ids}, judgments[name]) for name, population in decisions.items()}
        paired[split] = {}
        for p in A.family():
            if p.route != "information":
                continue
            other = f"b{p.budget}-interleave-{p.aggregator}"
            counts = Counter((judgments[p.policy_id][key] is True, judgments[other][key] is True) for key in ids)
            paired[split][p.policy_id] = {"control": other, "problems": len(ids),
                "both_correct": counts[True, True], "information_only": counts[True, False],
                "interleave_only": counts[False, True], "neither_correct": counts[False, False],
                "mean_cost_difference": table[split][p.policy_id]["mean_cost"] - table[split][other]["mean_cost"]}
    corrected = json.loads((A.ROOT / "out/value/math-primary-cpu/CORRECTED.json").read_text())
    primary = corrected["rows"][M.MODEL]
    full_cost = sum(M.token_cost(path) for row in rows if row["index"] % 2
                    for channel in A.CHANNELS for path in row["methods"][channel + "-8"]["paths"])
    report = {"protocol": "prlm-adaptive-math-v1", "status": "RECOVERED_PREDICTIONS_INDEPENDENTLY_RESCORED",
        "original_inference_bytes_preserved": True, "original_report_bytes_recovered": False,
        "historical_report_sha256": HISTORICAL_REPORT_SHA, "contract_sha256": A.CONTRACT_SHA256,
        "original_decision_payload_sha256": PAYLOAD_SHA, "policies": [asdict(p) for p in A.family()],
        "controls": [asdict(p) for p in A.controls()], "metrics": table, "paired": paired,
        "strongest_observed_baseline": {"policy_id": primary["best_floor"], "population": "evaluation_odd250",
            "accuracy": primary["accuracy"]["floor"], "problems": 250,
            "correct": round(250 * primary["accuracy"]["floor"]), "mean_cost": full_cost / 250,
            "cost_unit": "generated_solution_tokens", "budget_matched": False,
            "source": "out/value/math-primary-cpu/CORRECTED.json",
            "source_sha256": M.file_hash(A.ROOT / "out/value/math-primary-cpu/CORRECTED.json")},
        "policy_selection": None, "generalization_established": False, "fresh_benchmark": False,
        "correctness_certified": False, "cost_excludes": A.frozen_contract()["excluded_costs"],
        "historical_collection_cost_refunded": False, "reconstruction_wall_seconds": time.monotonic() - started,
        "reconstruction_audit_sha256": M.file_hash(directory / "AUDIT.json")}
    M.atomic_json(directory / "REPORT.json", report)
    with (directory / "judgments.jsonl").open("w") as stream:
        for name in sorted(judgments):
            for identity in sorted(judgments[name]):
                stream.write(json.dumps({"policy_id": name, "identity": identity, "correct": judgments[name][identity]}, sort_keys=True) + "\n")
    with (directory / "METRICS.csv").open("w", newline="") as stream:
        columns = ["split", "policy_id", "problems", "accepted", "correct", "coverage", "correct_overall", "conditional_risk",
                   "mean_cost", "total_cost", "mean_actions", "invariance_stops"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for split, population in table.items():
            for name, values in population.items():
                writer.writerow({"split": split, "policy_id": name, **{key: values[key] for key in columns[2:]}})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--cpu", default=str(A.ROOT / "out/value/math-primary-cpu/math-Qwen_Qwen3-1.7B-Base.jsonl.gz"))
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    result = score(args.directory, args.cpu) if args.score else audit(args.directory, args.cpu)[2]
    print(json.dumps(result if not args.score else result["metrics"]["evaluation_odd250"], indent=2))
