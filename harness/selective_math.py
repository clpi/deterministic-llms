"""Exploratory selective-policy replay on the retained primary MATH-500 rows.

  python selective_math.py INPUT.jsonl.gz OUTDIR

Even indices remain reserved for training. Indices mod 4 = 1 calibrate the
complete fixed family; indices mod 4 = 3 evaluate the frozen selection. No
additional generation occurs. Training labels are unused by this fixed family.
"""
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import selective_policy as S


PROTOCOL = "prlm-selective-math-replay-v1"
MODEL = "Qwen/Qwen3-1.7B-Base"
MAX_GENERATED_TOKENS = 512
EOS = {151643, 151645}
ORDER = tuple((side, sample) for sample in range(8) for side in ("cot", "pal"))
ROOT = Path(__file__).resolve().parent.parent


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".tmp", "w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    os.replace(str(path) + ".tmp", path)


def example_id(index):
    return f"math:{MODEL}:{index}"


class MathComparison:
    """Memoize only comparisons of the two currently supplied generated answers.

    Cache entries may be reused across policies, but each policy constructs its
    own representatives from its own observed prefix. No full-trace clustering
    or gold-dependent canonicalization is performed.
    """
    def __init__(self):
        self.parsed = {}
        self.compared = {}

    def parse(self, answer):
        if answer not in self.parsed:
            from math_verify import parse
            try:
                self.parsed[answer] = parse(f"${answer}$")
            except Exception:
                self.parsed[answer] = []
        return self.parsed[answer]

    def equivalent(self, first, second):
        if first.strip() == second.strip():
            return True
        key = (first, second)
        if key not in self.compared:
            from math_verify import verify
            a, b = self.parse(first), self.parse(second)
            try:
                self.compared[key] = bool(a) and bool(b) and bool(verify(a, b, timeout_seconds=3))
            except Exception:
                self.compared[key] = False
        return self.compared[key]


class IncrementalKeys:
    """Stable first-observed equivalence keys for one executed prefix only."""
    def __init__(self, comparison=None):
        self.comparison = comparison or MathComparison()
        self.representatives = []
        self.keys = {}

    def observe(self, answer):
        if answer is None:
            return None
        if not isinstance(answer, str):
            raise ValueError("MATH observations must be strings or missing")
        if answer in self.keys:
            return self.keys[answer]
        for i, representative in enumerate(self.representatives):
            if self.comparison.equivalent(representative, answer):
                self.keys[answer] = f"cluster:{i}"
                return self.keys[answer]
        self.representatives.append(answer)
        self.keys[answer] = f"cluster:{len(self.representatives) - 1}"
        return self.keys[answer]


def token_cost(path):
    if not isinstance(path, list) or len(path) > MAX_GENERATED_TOKENS:
        raise ValueError("stored path exceeds the declared generation limit")
    for i, token in enumerate(path):
        if type(token) is not int or token < 0:
            raise ValueError("invalid token ID")
        if token in EOS:
            return i + 1
    return len(path)


def actions(methods, identity, comparison=None, order=ORDER):
    """Create contracts without reading any future answer or realized length."""
    keys = IncrementalKeys(comparison)
    for side, sample in order:
        action_id = f"{identity}:{side}:{sample}"
        def execute(side=side, sample=sample, action_id=action_id):
            # These are the only trace accesses; decide() invokes the callback
            # only after reserving the fixed 512-token worst-case contract.
            method = methods[side + "-8"]
            answer = method["answers"][sample]
            cost = token_cost(method["paths"][sample])
            key = keys.observe(answer)
            return S.Observation(action_id, key, answer, cost, "ok" if key is not None else "invalid")
        yield S.Action(action_id, MAX_GENERATED_TOKENS, execute)


def decision(methods, identity, policy, comparison=None):
    """The runtime interface contains no problem row, gold, or correctness API."""
    return S.decide(actions(methods, identity, comparison), policy)


class MathJudge:
    """Gold access is confined to post-decision scoring, with a separate cache."""
    def __init__(self, labels):
        self.labels = labels
        self.comparison = MathComparison()
        self.cache = {}

    def correct(self, identity, answer):
        if answer is None:
            return None
        key = (identity, answer)
        if key not in self.cache:
            from math_verify import verify
            gold = self.comparison.parse(self.labels[identity])
            predicted = self.comparison.parse(answer)
            try:
                self.cache[key] = bool(gold) and bool(predicted) and bool(verify(gold, predicted, timeout_seconds=3))
            except Exception:
                self.cache[key] = False
        return self.cache[key]


def replay_population(rows, policies):
    result = {p.policy_id: {} for p in policies}
    for n, row in enumerate(rows, 1):
        identity = example_id(row["index"])
        methods = row["methods"]
        comparison = MathComparison()
        for policy in policies:
            result[policy.policy_id][identity] = decision(methods, identity, policy, comparison)
        if n % 25 == 0:
            print(f"replayed {n}/{len(rows)} problems across {len(policies)} fixed policies", flush=True)
    return result


def score_population(decisions, judge):
    return {name: {identity: (judge.correct(identity, d.answer) if d.status == "accepted" else None)
                   for identity, d in by_example.items()} for name, by_example in decisions.items()}


def baseline_decision(methods, identity, name):
    """Fixed baselines, also using only observed answers and incurred costs."""
    if name in ("cot-greedy", "pal-greedy"):
        method = methods[name]
        return {"answer": method["answers"][0], "cost": token_cost(method["paths"][0]), "actions": 1}
    order = tuple(("cot", j) for j in range(8)) if name == "cot8-plurality" else ORDER
    votes, representatives, cost, count = {}, {}, 0, 0
    for action in actions(methods, identity, order=order):
        observation = action.execute()
        cost += observation.consumed_cost
        count += 1
        if observation.answer_key is not None:
            key = observation.answer_key
            votes[key] = votes.get(key, 0) + 1
            representatives.setdefault(key, observation.answer)
    leader = max(votes, key=votes.get) if votes else None
    return {"answer": representatives[leader] if leader is not None else None, "cost": cost, "actions": count}


def score_baselines(rows, judge):
    report = {}
    for name in ("cot-greedy", "pal-greedy", "cot8-plurality", "interleaved16-plurality"):
        predictions = {example_id(row["index"]): baseline_decision(row["methods"], example_id(row["index"]), name) for row in rows}
        accepted = [identity for identity, p in predictions.items() if p["answer"] is not None]
        correct = sum(judge.correct(identity, predictions[identity]["answer"]) for identity in accepted)
        total = sum(p["cost"] for p in predictions.values())
        report[name] = {"problems": len(rows), "accepted": len(accepted), "correct": correct,
                        "coverage": len(accepted) / len(rows), "correct_overall": correct / len(rows),
                        "conditional_risk": (len(accepted) - correct) / len(accepted) if accepted else None,
                        "total_cost": total, "mean_cost": total / len(rows), "cost_unit": "generated_tokens",
                        "risk_calibrated": False}
    return report


def load_rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != 500 or sorted(r["index"] for r in rows) != list(range(500)):
        raise ValueError("this replay requires exactly the original 500 unique indices")
    if {r["repo"] for r in rows} != {MODEL} or {r["amendment"] for r in rows} != {"VALUE_AMEND_15"}:
        raise ValueError("wrong model or source contract")
    if len({r["data_sha256"] for r in rows}) != 1 or len({r["inputs"]["commit"] for r in rows}) != 1:
        raise ValueError("mixed dataset/model identities")
    return sorted(rows, key=lambda row: row["index"])


def contract(path, rows, policies):
    split = {"training": [example_id(r["index"]) for r in rows if r["index"] % 2 == 0],
             "calibration": [example_id(r["index"]) for r in rows if r["index"] % 4 == 1],
             "evaluation": [example_id(r["index"]) for r in rows if r["index"] % 4 == 3]}
    return {"protocol": PROTOCOL, "designation": "EXPLORATORY_REUSED_BENCHMARK_REPLAY",
            "source_archive_sha256": file_hash(path), "model": MODEL,
            "model_revision": rows[0]["inputs"]["commit"], "dataset_sha256": rows[0]["data_sha256"],
            "original_generation_contract_sha256": file_hash(ROOT / "tasks" / "VALUE_AMEND_15.json"),
            "implementation_sha256": {Path(p).name: file_hash(p) for p in (__file__, S.__file__)},
            "policies": [asdict(p) for p in policies], "family_sha256": S.family_digest(policies),
            "split_ids": split, "split_sha256": {name: S.population_digest(ids) for name, ids in split.items()},
            "split_rule": "even original indices reserved for training; index mod4=1 calibration; index mod4=3 evaluation",
            "training_use": "No policy parameters or equivalence adapter are fitted; even-index training rows and their labels are reserved and unused.",
            "action_order": [[side, sample] for side, sample in ORDER],
            "worst_case_action_tokens": MAX_GENERATED_TOKENS,
            "action_cost_rule": "Reserve original fixed 512-token generation maximum; actual future lengths never determine affordability.",
            "risk_limit": 0.1, "family_failure_probability": 0.05,
            "selection": "Full18-family simultaneous calibration bound, then freeze before evaluation labels; no qualifying policy means no selected policy.",
            "evaluation_family_analysis": "All18 evaluation rows are exploratory analysis only; selection or retuning from them is prohibited.",
            "answer_adapter": "First-observed incremental math-verify clusters using executed generated answers only, never gold or future trace representatives.",
            "baselines": ["cot-greedy", "pal-greedy", "cot8-plurality", "interleaved16-plurality"],
            "cost_scope": "Generated solution tokens only. Recorded traces were already generated; simulated early stopping does not retroactively save their collection cost.",
            "statistical_scope": "Disjoint IDs and frozen selection are checked; IID and absence of benchmark/model contamination are not established. No fresh-external, future-risk, or no-regression claim."}


def run(path, outdir):
    rows, policies = load_rows(path), S.predeclared_family()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    declared = contract(path, rows, policies)
    cp = outdir / "CONTRACT.json"
    if cp.exists() and json.loads(cp.read_text()) != declared:
        raise ValueError("output directory already declares a different source or protocol")
    atomic_json(cp, declared)
    events = []
    def event(name, **metadata):
        body = {"sequence": len(events), "event": name, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "previous": events[-1]["sha256"] if events else "0" * 64, **metadata}
        events.append({**body, "sha256": digest(body)})
        atomic_json(outdir / "EVENTS.json", events)
    event("protocol_declared", contract_sha256=file_hash(cp))
    calibration_rows = [r for r in rows if r["index"] % 4 == 1]
    evaluation_rows = [r for r in rows if r["index"] % 4 == 3]
    calibration_decisions = replay_population(calibration_rows, policies)
    event("calibration_decisions_complete")
    calibration_judge = MathJudge({example_id(r["index"]): r["gold"] for r in calibration_rows})
    calibration_correctness = score_population(calibration_decisions, calibration_judge)
    selection = S.calibrate(policies, calibration_decisions, calibration_correctness,
                            evaluation_ids=declared["split_ids"]["evaluation"], training_ids=declared["split_ids"]["training"],
                            risk_limit=0.1, delta=0.05)
    sp = outdir / "SELECTION.json"
    atomic_json(sp, selection)
    selection_hash = file_hash(sp)
    event("selection_frozen_before_evaluation", selection_sha256=selection_hash,
          selected_policy_id=selection["selected_policy_id"])

    # Evaluation labels are not even passed to a judge until selection is saved.
    evaluation_decisions = replay_population(evaluation_rows, policies)
    event("evaluation_decisions_complete", frozen_selection_sha256=selection_hash)
    evaluation_judge = MathJudge({example_id(r["index"]): r["gold"] for r in evaluation_rows})
    evaluation_correctness = score_population(evaluation_decisions, evaluation_judge)
    evaluation_table = {name: S.report(evaluation_decisions[name], evaluation_correctness[name]) for name in evaluation_decisions}
    baselines = score_baselines(evaluation_rows, evaluation_judge)
    if file_hash(sp) != selection_hash:
        raise ValueError("selection changed during evaluation")
    if contract(path, rows, policies) != declared:
        raise ValueError("source or implementation changed during replay")
    selected = selection["selected_policy_id"]
    report = {"protocol": PROTOCOL, "designation": declared["designation"], "contract_sha256": file_hash(cp),
              "selection_sha256": selection_hash, "selected_policy_id": selected,
              "selected_evaluation": evaluation_table[selected] if selected else None,
              "operational_result": "No policy met the preregistered calibration risk bound; no deployment policy selected." if selected is None else "Calibrated policy frozen before exploratory evaluation.",
              "calibration": selection["rows"],
              "evaluation_analysis_selection_prohibited": evaluation_table, "fixed_evaluation_baselines": baselines,
              "actual_new_model_generations": 0, "training_problems_reserved": 250,
              "calibration_problems": len(calibration_rows), "evaluation_problems": len(evaluation_rows),
              "packages": {name: importlib.metadata.version(name) for name in ("math-verify", "sympy", "numpy")},
              "fresh_external_confirmation": False, "future_risk_guarantee_established": False, "no_regression_claim": False,
              "cost_scope": declared["cost_scope"], "statistical_scope": declared["statistical_scope"]}
    atomic_json(outdir / "REPORT.json", report)
    with gzip.open(outdir / "decisions.jsonl.gz", "wt") as stream:
        for split, decisions, correctness in (("calibration", calibration_decisions, calibration_correctness),
                                               ("evaluation", evaluation_decisions, evaluation_correctness)):
            for name, by_example in decisions.items():
                for identity, d in by_example.items():
                    stream.write(json.dumps({"split": split, "example_id": identity, "decision": asdict(d),
                                             "correct": correctness[name][identity]}) + "\n")
    event("evaluation_scored", report_sha256=file_hash(outdir / "REPORT.json"), decisions_sha256=file_hash(outdir / "decisions.jsonl.gz"))
    atomic_json(outdir / "SHA256SUMS.json", {p.name: file_hash(p) for p in sorted(outdir.iterdir()) if p.is_file() and p.name != "SHA256SUMS.json"})
    print(json.dumps({"selected_policy_id": selected, "evaluation_baselines": baselines, "output": str(outdir)}, indent=2), flush=True)
    return report


if __name__ == "__main__":
    run(*sys.argv[1:3])
