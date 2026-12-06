"""DEV-fitted rescue/regression gates using the existing bounded Action runtime.

The21-policy family is frozen before successful strong-model generation. This
module launches no generation or jobs. Primary analysis requires complete pinned
small/strong cohorts. All OOF DEV choices and full-DEV fits are persisted before
TEST grading. Fitted scores are not calibrated probabilities or novel algorithms.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
import math
from pathlib import Path

import adaptive_archive as Z
import cascade_analysis as C
import hybrid_solver as H
import selective_math as M
import selective_policy as S


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_SHA = "c59f61c6ac5a2c52944da598a9b83ec67c09e00da0955bec5996c52029fcd3d7"
PROTOCOL = "prlm.paired-escalation.v1"
THRESHOLDS = (-1.0, 0.0, 0.01, 0.025, 0.05, 0.10, 1.0)
STRONG_BOUND = 8192
BASE_FEATURES = ("intercept", "valid_observations/16", "support/16", "margin/16",
                 "support/max(1,valid_observations)", "consumed_cost/4096")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def declared_contract():
    path = ROOT / "tasks/PAIRED_ESCALATION_CONTRACT.json"
    require(M.file_hash(path) == CONTRACT_SHA, "frozen paired-escalation contract changed")
    return json.loads(path.read_text())


def small_policies():
    return [p for p in S.predeclared_family() if p.min_votes == 3 and p.min_share == "1"]


@dataclass(frozen=True)
class GatePolicy:
    policy_id: str
    small: S.Policy
    threshold: float

    def __post_init__(self):
        require(isinstance(self.policy_id, str) and self.policy_id and self.small in small_policies()
                and type(self.threshold) is float and self.threshold in THRESHOLDS, "undeclared paired gate")

    @property
    def budget(self):
        return self.small.budget + STRONG_BOUND


def family():
    return [GatePolicy(f"{p.policy_id}:gain>{t:g}", p, t) for p in small_policies() for t in THRESHOLDS]


def feature_vector(decision, subject, subjects):
    require(isinstance(subject, str) and subject, "public subject required")
    require(subjects == sorted(set(subjects)) and all(isinstance(s, str) and s for s in subjects), "ordered DEV vocabulary required")
    values = (decision.valid_observations, decision.support, decision.margin, decision.consumed_cost)
    require(all(type(v) is int and v >= 0 for v in values)
            and decision.support <= decision.valid_observations <= 16
            and decision.margin <= decision.support and decision.consumed_cost <= 4096,
            "small-stage receipt violates frozen feature bounds")
    return [1.0, decision.valid_observations / 16, decision.support / 16, decision.margin / 16,
            decision.support / max(1, decision.valid_observations), decision.consumed_cost / 4096,
            *[float(subject == known) for known in subjects]]


def sigmoid(value):
    # This form avoids overflow while preserving ordinary float64 calculations.
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    e = math.exp(value)
    return e / (1.0 + e)


def fit_head(matrix, labels, dimension):
    require(type(dimension) is int and dimension >= len(BASE_FEATURES)
            and len(matrix) == len(labels) and all(type(y) is bool for y in labels), "invalid supervised DEV fit")
    require(all(len(x) == dimension and all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in x)
                for x in matrix), "features outside frozen bounded design")
    beta = [0.0] * dimension
    n, ridge = len(matrix), 10.0
    step = 1.0 / (0.25 * n * dimension + ridge)
    for _ in range(600):
        gradient = [ridge * w for w in beta]
        for row, target in zip(matrix, labels):
            residual = sigmoid(sum(w * x for w, x in zip(beta, row))) - float(target)
            for j, x in enumerate(row):
                gradient[j] += residual * x
        beta = [w - step * g for w, g in zip(beta, gradient)]
    require(all(math.isfinite(v) for v in beta), "nonfinite fitted weights")
    return {"weights": beta, "examples": n, "positive_targets": sum(labels),
            "step": step, "ridge": ridge, "iterations": 600, "penalize_intercept": True,
            "empty_training_case": n == 0}


def fit_gate(examples, subjects, small_policy_id, training_universe):
    """Examples contain only accepted-small DEV features and paired outcomes."""
    require(small_policy_id in {p.policy_id for p in small_policies()}, "unknown cheap policy")
    universe = sorted(training_universe)
    require(len(universe) == len(set(universe)) and all(type(i) is int and i >= 0 and i % 2 == 0 for i in universe),
            "only distinct DEV indices may enter fit universe")
    require(subjects == sorted(set(subjects)), "subject vocabulary is not canonical")
    ids = [e["index"] for e in examples]
    require(len(ids) == len(set(ids)) and set(ids) <= set(universe), "fit population escapes its DEV fold")
    dimension = len(BASE_FEATURES) + len(subjects)
    matrix = [e["features"] for e in examples]
    result = {"schema": "prlm.paired-logistic-fit.v1", "contract_sha256": CONTRACT_SHA,
              "small_policy_id": small_policy_id, "subjects": subjects,
              "feature_names": list(BASE_FEATURES) + ["subject:" + s for s in subjects],
              "training_universe": universe, "accepted_training_indices": ids,
              "rescue": fit_head(matrix, [e["rescue"] for e in examples], dimension),
              "regression": fit_head(matrix, [e["regression"] for e in examples], dimension),
              "probability_calibration_established": False}
    result["sha256"] = H.digest(result)
    return result


def validate_fit(fit, policy):
    require(fit.get("sha256") == H.digest({k: v for k, v in fit.items() if k != "sha256"})
            and fit.get("contract_sha256") == CONTRACT_SHA
            and fit.get("small_policy_id") == policy.small.policy_id, "gate fit identity mismatch")
    subjects = fit["subjects"]
    require(subjects == sorted(set(subjects)) and all(isinstance(s, str) and s for s in subjects), "invalid fitted vocabulary")
    for head in ("rescue", "regression"):
        weights = fit[head]["weights"]
        require(len(weights) == len(BASE_FEATURES) + len(subjects)
                and all(type(w) in (int, float) and math.isfinite(w) for w in weights), "invalid fitted head")


def decide(small_actions, strong_action, policy, fit, subject):
    """Admit lazy stages through H/S; gate sees completed cheap observations only.

    The nested small Action reserves the entire cheap budget. Its callback runs
    S.decide, then withholds an accepted answer exactly when the fitted gate
    requests escalation. H.decide reserves the strong bound before this callback.
    Invalid or failed strong output retains an accepted cheap answer, with all
    consumed work charged by H/S. No reference answer enters this function.
    """
    require(isinstance(policy, GatePolicy), "invalid paired policy")
    validate_fit(fit, policy)
    require(isinstance(strong_action, S.Action) and strong_action.worst_case_cost == STRONG_BOUND,
            "strong stage requires the frozen8192-token lazy contract")
    state = {}
    wrapper_id = policy.policy_id + ":small-stage"
    def small_callback():
        first = S.decide(small_actions, policy.small)
        state["small"] = first
        vector = feature_vector(first, subject, fit["subjects"])
        rescue = sigmoid(sum(w * x for w, x in zip(fit["rescue"]["weights"], vector)))
        regression = sigmoid(sum(w * x for w, x in zip(fit["regression"]["weights"], vector)))
        score = rescue - regression
        escalate = first.status != "accepted" or score > policy.threshold
        state["gate"] = {"features": vector, "rescue_score": rescue, "regression_score": regression,
                         "gain_score": score, "threshold": policy.threshold, "escalate": escalate,
                         "fit_sha256": fit["sha256"], "probability_calibration_established": False}
        return S.Observation(wrapper_id, first.answer_key if not escalate else None,
                             first.answer if not escalate else None, first.consumed_cost,
                             "ok" if not escalate else "invalid")
    nested = S.Policy(wrapper_id, policy.small.budget, max_actions=1, min_votes=1,
                      min_share="1", min_margin=1, cost_unit="generated_tokens")
    outer_policy = H.HybridPolicy(policy.policy_id, "cascade", policy.budget, nested)
    def guarded_strong_callback():
        first = state.get("small")
        if first is not None and strong_action.action_id in first.action_ids:
            raise S.ContractViolation("duplicate action across nested stages")
        return strong_action.execute()
    guarded_strong = S.Action(strong_action.action_id, STRONG_BOUND, guarded_strong_callback)
    outer = H.decide([S.Action(wrapper_id, policy.small.budget, small_callback)], guarded_strong, outer_policy)
    first = state.get("small")
    if first is not None:
        require(strong_action.action_id not in first.action_ids, "duplicate action across nested stages")
        strong_stages = [s for s in outer["stages"] if s["stage"] == "strong"]
        if strong_stages:
            require(not set(first.evidence_ids) & set(strong_stages[0]["decision"]["evidence_ids"]),
                    "duplicate evidence across nested stages")
    answer, key, origin, reason = outer["answer"], outer["answer_key"], outer["origin"], outer["reason"]
    if outer["status"] == "abstained" and first is not None and first.status == "accepted":
        answer, key, origin, reason = first.answer, first.answer_key, "small_retained", "invalid_strong_retained_small"
    result = {"schema": "prlm.paired-gate-decision.v1", "policy_id": policy.policy_id,
              "policy_sha256": H.digest(asdict(policy)), "fit_sha256": fit["sha256"],
              "subject": subject, "answer": answer, "answer_key": key,
              "status": "accepted" if origin is not None else "abstained", "origin": origin, "reason": reason,
              "consumed_cost": outer["consumed_cost"], "small_consumed_cost": outer["small_consumed_cost"],
              "strong_consumed_cost": outer["strong_consumed_cost"], "budget": policy.budget,
              "cost_unit": "generated_tokens", "small_decision": asdict(first) if first is not None else None,
              "gate": state.get("gate"), "accounting_decision": outer, "correctness_certified": False}
    result["sha256"] = H.digest(result)
    return result


def predict(methods, strong_record, example_id, subject, policy, fit, comparison=None):
    observed = []
    def wrap(action, stage):
        def execute():
            observation = action.execute()
            observed.append({"stage": stage, "action_id": action.action_id,
                             "reservation": action.worst_case_cost, "observation": asdict(observation)})
            return observation
        return S.Action(action.action_id, action.worst_case_cost, execute)
    def small_actions():
        for action in M.actions(methods, example_id + ":small", comparison):
            yield wrap(action, "small")
    action_id = example_id + ":strong:greedy"
    def execute_strong():
        answer, cost = strong_record["answer"], strong_record["generated_tokens"]
        require(answer is None or isinstance(answer, str), "invalid strong answer")
        if type(cost) is not int or not 0 <= cost <= STRONG_BOUND:
            raise S.ContractViolation("strong trace exceeds its frozen reservation")
        key = "strong:" + H.digest(answer) if answer is not None else None
        return S.Observation(action_id, key, answer, cost, "ok" if key is not None else "invalid")
    strong = wrap(S.Action(action_id, STRONG_BOUND, execute_strong), "strong")
    d = decide(small_actions(), strong, policy, fit, subject)
    require(sum(o["observation"]["consumed_cost"] for o in observed) == d["consumed_cost"],
            "replay trace could not reconstruct the full charge")
    return {"decision": d, "observations": observed}


def choose(metrics, reference):
    """Choose only from the frozen21 OOF DEV options; infeasible means null."""
    result = {}
    for name, query in C.queries(reference).items():
        eligible = []
        for policy_id, values in metrics.items():
            vector = [values[m] for m in C.METRICS]
            if all(sum(a * b for a, b in zip(bound["coefficients"], vector)) <= bound["maximum"]
                   for bound in query["upper_bounds"]):
                eligible.append(policy_id)
        order = query["lexicographic_minimize"]
        selected = min(eligible, key=lambda p: tuple(metrics[p][m] for m in order) + (p,)) if eligible else None
        result[name] = {"query": query, "selected_policy_id": selected,
                        "status": "selected" if selected is not None else "infeasible",
                        "OOF_DEV_metrics": metrics[selected] if selected is not None else None}
    return result


def _score(decisions, judgments, ids, subjects, name):
    return C.score(decisions, judgments, ids, {s: name for s in set(subjects.values())}, subjects)


def analyze(small_methods, strong_records, metadata, label_reader, outdir, *, provenance,
            comparison_factory=M.MathComparison, judge_factory=M.MathJudge, source_guard=lambda: None):
    contract = declared_contract()
    metadata, splits, subject_map = C.population(metadata)
    by_index = {m["index"]: m for m in metadata}
    indices = set(by_index)
    require(set(small_methods) == set(strong_records) == indices, "small/strong populations do not align")
    dev_indices = sorted(i for i in indices if i % 2 == 0)
    require({(i // 2) % 5 for i in dev_indices} == set(range(5)), "all five DEV folds are required")
    subjects = sorted({m["subject"] for m in metadata if m["index"] % 2 == 0})
    primary = provenance.get("primary_sources_validated") is True
    if primary:
        require(indices == set(range(500)) and len(subjects) == 7
                and provenance.get("small_source_sha") == C.SMALL_SOURCE
                and provenance.get("dataset_sha256") == C.DATA_SHA
                and provenance.get("strong_model", {}).get("repo") == C.STRONG_MODEL
                and provenance.get("strong_model", {}).get("revision") == C.STRONG_REVISION,
                "primary paired analysis requires the complete pinned500 cohorts")
    outdir = Path(outdir)
    require(not outdir.exists() or not any(outdir.iterdir()), "fresh analysis output directory required")
    outdir.mkdir(parents=True, exist_ok=True)
    write = lambda name, value: M.atomic_json(outdir / name, value)
    policy_list = family()
    require(len(policy_list) == contract["selection"]["family_size"] == 21, "frozen policy inventory differs")
    paths = [Path(__file__), Path(C.__file__), Path(H.__file__), Path(S.__file__), Path(M.__file__), Path(Z.__file__)]
    source_hashes = {str(p.relative_to(ROOT)): M.file_hash(p) for p in paths}
    designation = "EXPLORATORY_REUSED_BENCHMARK" if primary else "NONPRIMARY_DIAGNOSTIC"
    write("CONTRACT.json", {"protocol": PROTOCOL, "frozen_contract_sha256": CONTRACT_SHA,
        "designation": designation, "provenance": provenance, "source_hashes": source_hashes,
        "metadata": metadata, "split_ids": splits, "subjects_from_DEV": subjects,
        "policies": [asdict(p) for p in policy_list], "policy_selection_from": "fivefold OOF DEV only"})
    events = []
    def event(name, **fields):
        value = {"sequence": len(events), "event": name, "utc": datetime.now(timezone.utc).isoformat(),
                 "previous_sha256": events[-1]["sha256"] if events else None, **fields}
        events.append({**value, "sha256": H.digest(value)})
        write("EVENTS.json", events)
    source_guard()
    event("contract_saved")
    baseline_policies = [H.HybridPolicy("strong_only", "strong_only", STRONG_BOUND)] + [
        H.HybridPolicy("small_only:" + p.policy_id, "small_only", p.budget, p) for p in small_policies()]
    baseline, baseline_records = {p.policy_id: {} for p in baseline_policies}, []
    comparisons = {i: comparison_factory() for i in indices}
    for m in metadata:
        i, identity = m["index"], C.identity(m["index"], m["unique_id"])
        for p in baseline_policies:
            row = {"identity": identity, "index": i, "subject": m["subject"],
                   **C.predict(small_methods[i], strong_records[i], identity, p, comparisons[i])}
            baseline[p.policy_id][identity] = row
            baseline_records.append(row)
    Z.write_records(baseline_records, outdir / "baselines")
    event("all_baseline_predictions_saved_before_labels")
    def judge_for(split):
        requested = [m["index"] for m in metadata if (m["index"] % 2 == 0) == (split == "DEV")]
        labels = label_reader(split, requested)
        require(set(labels) == set(requested), "wrong label population")
        return judge_factory({C.identity(i, by_index[i]["unique_id"]): labels[i] for i in requested})
    def judgments(decisions, ids, judge):
        result = {}
        for name, population in decisions.items():
            result[name] = {}
            for identity in ids:
                d = population[identity]["decision"]
                value = judge.correct(identity, d["answer"]) if d["status"] == "accepted" else None
                require(value is None if d["status"] == "abstained" else type(value) is bool, "invalid judge output")
                result[name][identity] = value
        return result
    dev_judge = judge_for("DEV")
    dev_baseline_labels = judgments(baseline, splits["DEV"], dev_judge)
    event("DEV_baselines_graded")
    training, folds, full = {}, {}, {}
    for small in small_policies():
        name = small.policy_id
        examples = []
        for i in dev_indices:
            identity = C.identity(i, by_index[i]["unique_id"])
            raw = baseline["small_only:" + name][identity]["decision"]["stages"][0]["decision"]
            first = S.Decision(**raw)
            if first.status != "accepted":
                continue
            cheap_correct = dev_baseline_labels["small_only:" + name][identity] is True
            strong_correct = dev_baseline_labels["strong_only"][identity] is True
            examples.append({"index": i, "identity": identity,
                "features": feature_vector(first, by_index[i]["subject"], subjects),
                "rescue": not cheap_correct and strong_correct, "regression": cheap_correct and not strong_correct})
        training[name] = examples
        folds[name] = {str(f): fit_gate([e for e in examples if (e["index"] // 2) % 5 != f], subjects, name,
                            [i for i in dev_indices if (i // 2) % 5 != f]) for f in range(5)}
        full[name] = fit_gate(examples, subjects, name, dev_indices)
    write("DEV_TRAINING.json", training)
    write("OOF_FITS.json", folds)
    write("FULL_DEV_FITS.json", full)
    event("fivefold_and_full_DEV_fits_saved")
    def predict_split(split, oof):
        decisions, records = {p.policy_id: {} for p in policy_list}, []
        for m in metadata:
            i = m["index"]
            if (i % 2 == 0) != (split == "DEV"):
                continue
            identity = C.identity(i, m["unique_id"])
            for p in policy_list:
                fit = folds[p.small.policy_id][str((i // 2) % 5)] if oof else full[p.small.policy_id]
                row = {"identity": identity, "index": i, "subject": m["subject"], "split": split,
                       "fit_scope": "OOF_DEV" if oof else "FULL_DEV",
                       **predict(small_methods[i], strong_records[i], identity, m["subject"], p, fit, comparisons[i])}
                decisions[p.policy_id][identity] = row
                records.append(row)
        archive = Z.write_records(records, outdir / ("oof" if oof else "test"))
        return decisions, archive
    oof, oof_archive = predict_split("DEV", True)
    oof_labels = judgments(oof, splits["DEV"], dev_judge)
    oof_metrics = {name: _score(oof, oof_labels, splits["DEV"], subject_map, name) for name in oof}
    strong_dev = _score(baseline, dev_baseline_labels, splits["DEV"], subject_map, "strong_only")
    selection = {"protocol": PROTOCOL, "selected_from": "OOF_DEV", "TEST_grading_started": False,
        "queries": choose(oof_metrics, strong_dev), "OOF_DEV_metrics": oof_metrics, "strong_DEV": strong_dev,
        "oof_prediction_payload_sha256": oof_archive["uncompressed"]["sha256"],
        "full_DEV_fits_sha256": M.file_hash(outdir / "FULL_DEV_FITS.json"),
        "OOF_fits_sha256": M.file_hash(outdir / "OOF_FITS.json"),
        "generalization_established": False, "probability_calibration_established": False}
    source_guard()
    write("SELECTION.json", selection)
    selection_sha = M.file_hash(outdir / "SELECTION.json")
    event("selection_and_full_DEV_weights_frozen_before_TEST", selection_sha256=selection_sha)
    test, test_archive = predict_split("TEST", False)
    event("all21_TEST_predictions_saved_before_TEST_labels", payload_sha256=test_archive["uncompressed"]["sha256"])
    require(M.file_hash(outdir / "SELECTION.json") == selection_sha, "selection changed before TEST")
    test_judge = judge_for("TEST")
    test_labels = judgments(test, splits["TEST"], test_judge)
    test_baseline_labels = judgments(baseline, splits["TEST"], test_judge)
    event("TEST_graded_after_selection")
    test_metrics = {name: _score(test, test_labels, splits["TEST"], subject_map, name) for name in test}
    combined_test = {**test, "strong_only": baseline["strong_only"]}
    combined_labels = {**test_labels, "strong_only": test_baseline_labels["strong_only"]}
    paired = {name: C.paired(combined_test, combined_labels, splits["TEST"],
                           {s: name for s in subjects}, subject_map) for name in test}
    report = {"protocol": PROTOCOL, "designation": designation, "family_size": 21,
        "OOF_DEV": oof_metrics, "TEST": test_metrics,
        "baseline_DEV": {name: _score(baseline, dev_baseline_labels, splits["DEV"], subject_map, name) for name in baseline},
        "baseline_TEST": {name: _score(baseline, test_baseline_labels, splits["TEST"], subject_map, name) for name in baseline},
        "paired_TEST_against_strong_only": paired,
        "selected": {q: {"policy_id": item["selected_policy_id"], "status": item["status"],
            "TEST": test_metrics.get(item["selected_policy_id"]), "paired_TEST": paired.get(item["selected_policy_id"])}
                     for q, item in selection["queries"].items()},
        "selection_sha256": selection_sha, "cost_scope": declared_contract()["accounting"],
        "benchmark_reused": True, "fresh_generalization_established": False,
        "probability_calibration_established": False, "algorithm_priority_claim": False,
        "SOTA_established": False, "new_model_generations": 0}
    write("REPORT.json", report)
    write("JUDGMENTS.json", {"OOF_DEV": oof_labels, "TEST": test_labels,
                             "baseline_DEV": dev_baseline_labels, "baseline_TEST": test_baseline_labels})
    require(M.file_hash(outdir / "SELECTION.json") == selection_sha, "frozen selection was mutated")
    require(all(M.file_hash(ROOT / p) == sha for p, sha in source_hashes.items()), "analysis source changed during replay")
    source_guard()
    outputs = {p.relative_to(outdir).as_posix(): M.file_hash(p) for p in outdir.rglob("*") if p.is_file()}
    write("MANIFEST.json", {"protocol": PROTOCOL, "source_hashes": source_hashes, "outputs": outputs})
    return report


def run_primary(small_dir, strong_dir, dataset, provider, strong_source, outdir):
    small, strong, metadata, evidence = C.validate_primary_sources(small_dir, strong_dir, dataset, provider, strong_source)
    require(importlib.metadata.version("math-verify") == "0.8.0", "math-verify0.8.0 required")
    def labels(split, indices):
        require(all(i % 2 == (0 if split == "DEV" else 1) for i in indices), "wrong label split")
        require(M.file_hash(dataset) == C.DATA_SHA, "dataset changed during scoring")
        data = [json.loads(line) for line in Path(dataset).read_text().splitlines() if line.strip()]
        return {i: data[i]["answer"] for i in indices}
    def guard():
        require(all(M.file_hash(p) == sha for p, sha in evidence["source_files"].items()), "source artifacts changed")
    report = analyze(small, strong, metadata, labels, outdir, provenance=evidence, source_guard=guard)
    verified = audit(outdir)
    M.atomic_json(Path(outdir) / "AUDIT.json", verified)
    manifest_path = Path(outdir) / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"]["AUDIT.json"] = M.file_hash(Path(outdir) / "AUDIT.json")
    M.atomic_json(manifest_path, manifest)
    return report


def _replay_saved(record, policy, fit):
    logs = record["observations"]
    small = [r for r in logs if r["stage"] == "small"]
    strong = [r for r in logs if r["stage"] == "strong"]
    require(logs == small + strong and len(strong) <= 1, "observation stage order or population changed")
    used = []
    def callback(entry, action_id, bound):
        if entry is None:
            raise S.ContractViolation("required observed prefix is missing")
        require(set(entry) == {"stage", "action_id", "reservation", "observation"}
                and entry["action_id"] == action_id and entry["reservation"] == bound,
                "action identity or fixed reservation changed")
        observation = S.Observation(**entry["observation"])
        S.validate_observation(observation, bound)
        used.append(entry)
        return observation
    def actions():
        for n, (side, sample) in enumerate(M.ORDER):
            action_id = f"{record['identity']}:small:{side}:{sample}"
            entry = small[n] if n < len(small) else None
            yield S.Action(action_id, 512, lambda e=entry, a=action_id: callback(e, a, 512))
    strong_id = record["identity"] + ":strong:greedy"
    strong_entry = strong[0] if strong else None
    rebuilt = decide(actions(), S.Action(strong_id, STRONG_BOUND,
                     lambda: callback(strong_entry, strong_id, STRONG_BOUND)), policy, fit, record["subject"])
    require(used == logs and H.digest(rebuilt) == H.digest(record["decision"]),
            "saved observations do not reproduce the exact gate/accounting decision")


def audit(directory):
    """Verify folds, fitting, action receipts, selection and every metric.

    Stored answer-equivalence keys and correctness judgments are inputs to this
    mechanical audit. It does not independently regrade gold or attest GPU bills.
    """
    directory = Path(directory)
    read = lambda name: json.loads((directory / name).read_text())
    declared_contract()
    manifest, declared, selection, report = (read(n) for n in ("MANIFEST.json", "CONTRACT.json", "SELECTION.json", "REPORT.json"))
    require(manifest["source_hashes"] == declared["source_hashes"]
            and all(M.file_hash(ROOT / p) == sha for p, sha in manifest["source_hashes"].items()), "source pin mismatch")
    require(all(M.file_hash(directory / p) == sha for p, sha in manifest["outputs"].items()), "output digest mismatch")
    require(declared["protocol"] == selection["protocol"] == report["protocol"] == PROTOCOL
            and declared["frozen_contract_sha256"] == CONTRACT_SHA, "protocol mismatch")
    policies = {p.policy_id: p for p in family()}
    require(declared["policies"] == [asdict(p) for p in family()], "frozen family changed")
    metadata, splits, subjects = C.population(declared["metadata"])
    known = {C.identity(m["index"], m["unique_id"]): m for m in metadata}
    require(declared["split_ids"] == splits, "split identities changed")
    vocabulary = sorted({subjects[i] for i in splits["DEV"]})
    require(declared["subjects_from_DEV"] == vocabulary, "DEV-only vocabulary changed")
    primary = declared["provenance"].get("primary_sources_validated") is True
    expected_designation = "EXPLORATORY_REUSED_BENCHMARK" if primary else "NONPRIMARY_DIAGNOSTIC"
    require(declared["designation"] == report["designation"] == expected_designation, "false primary designation")
    if primary:
        require({m["index"] for m in metadata} == set(range(500)) and len(vocabulary) == 7, "incomplete primary population")
    baseline_policies = {p.policy_id: p for p in [H.HybridPolicy("strong_only", "strong_only", STRONG_BOUND)] + [
        H.HybridPolicy("small_only:" + s.policy_id, "small_only", s.budget, s) for s in small_policies()]}
    baseline = {name: {} for name in baseline_policies}
    for line in Z.iter_lines(directory / "baselines"):
        row = json.loads(line)
        identity, name = row["identity"], row["decision"]["policy_id"]
        require(identity in known and name in baseline and identity not in baseline[name], "invalid baseline inventory")
        require(row["index"] == known[identity]["index"] and row["subject"] == known[identity]["subject"], "baseline metadata changed")
        C.check_decision(row, baseline_policies)
        C._audit_observations(row, baseline_policies[name])
        baseline[name][identity] = row
    require(all(set(rows) == set(known) for rows in baseline.values()), "missing baseline predictions")
    judgments = read("JUDGMENTS.json")
    require(set(judgments) == {"OOF_DEV", "TEST", "baseline_DEV", "baseline_TEST"}, "judgment scope changed")
    def valid_judgments(values, decisions, ids):
        require(set(values) == set(decisions), "judgment policy inventory changed")
        for name in decisions:
            require(set(values[name]) == set(ids), "judgment population changed")
            for identity in ids:
                status = decisions[name][identity]["decision"]["status"]
                value = values[name][identity]
                require(type(value) is bool if status == "accepted" else value is None, "judgment missingness differs from abstention")
    valid_judgments(judgments["baseline_DEV"], baseline, splits["DEV"])
    valid_judgments(judgments["baseline_TEST"], baseline, splits["TEST"])
    dev_indices = sorted(known[i]["index"] for i in splits["DEV"])
    training, folds, full = read("DEV_TRAINING.json"), read("OOF_FITS.json"), read("FULL_DEV_FITS.json")
    require(set(training) == set(folds) == set(full) == {p.policy_id for p in small_policies()}, "fit inventory changed")
    for small in small_policies():
        name = small.policy_id
        expected = []
        for identity in sorted(splits["DEV"], key=lambda i: known[i]["index"]):
            first = S.Decision(**baseline["small_only:" + name][identity]["decision"]["stages"][0]["decision"])
            if first.status != "accepted":
                continue
            a, b = judgments["baseline_DEV"]["small_only:" + name][identity] is True, judgments["baseline_DEV"]["strong_only"][identity] is True
            expected.append({"index": known[identity]["index"], "identity": identity,
                "features": feature_vector(first, subjects[identity], vocabulary), "rescue": not a and b, "regression": a and not b})
        require(training[name] == expected, "training features or paired targets differ from DEV receipts")
        require(full[name] == fit_gate(expected, vocabulary, name, dev_indices), "full DEV fit differs")
        require(set(folds[name]) == {str(f) for f in range(5)}, "fivefold inventory differs")
        for fold in range(5):
            examples = [e for e in expected if (e["index"] // 2) % 5 != fold]
            universe = [i for i in dev_indices if (i // 2) % 5 != fold]
            require(folds[name][str(fold)] == fit_gate(examples, vocabulary, name, universe), "held-out DEV fold entered fitting")
    all_decisions = {}
    observation_count = 0
    for folder, split, fit_scope in (("oof", "DEV", "OOF_DEV"), ("test", "TEST", "FULL_DEV")):
        decisions = {name: {} for name in policies}
        for line in Z.iter_lines(directory / folder):
            row = json.loads(line)
            identity, name = row["identity"], row["decision"]["policy_id"]
            require(name in policies and identity in splits[split] and identity not in decisions[name], "invalid gate prediction inventory")
            m, policy = known[identity], policies[name]
            require(row["index"] == m["index"] and row["subject"] == m["subject"]
                    and row["split"] == split and row["fit_scope"] == fit_scope, "gate metadata changed")
            fit = folds[policy.small.policy_id][str((m["index"] // 2) % 5)] if folder == "oof" else full[policy.small.policy_id]
            _replay_saved(row, policy, fit)
            require(H.digest(row["decision"]["small_decision"]) == H.digest(baseline["small_only:" + policy.small.policy_id][identity]["decision"]["stages"][0]["decision"]),
                    "gate used a different cheap decision from its declared baseline")
            decisions[name][identity] = row
            observation_count += len(row["observations"])
        require(all(set(rows) == set(splits[split]) for rows in decisions.values()), "incomplete gate prediction population")
        all_decisions[fit_scope if folder == "oof" else "TEST"] = decisions
        values = judgments["OOF_DEV" if folder == "oof" else "TEST"]
        valid_judgments(values, decisions, splits[split])
        expected_metrics = {name: _score(decisions, values, splits[split], subjects, name) for name in decisions}
        require(report["OOF_DEV" if folder == "oof" else "TEST"] == expected_metrics, "reported gate metrics differ")
    for split in ("DEV", "TEST"):
        expected_metrics = {name: _score(baseline, judgments["baseline_" + split], splits[split], subjects, name) for name in baseline}
        require(report["baseline_" + split] == expected_metrics, "baseline metrics differ")
    require(selection["selected_from"] == "OOF_DEV" and selection["TEST_grading_started"] is False
            and selection["OOF_DEV_metrics"] == report["OOF_DEV"]
            and selection["strong_DEV"] == report["baseline_DEV"]["strong_only"]
            and selection["queries"] == choose(report["OOF_DEV"], report["baseline_DEV"]["strong_only"]), "selection differs from OOF DEV optimization")
    require(selection["full_DEV_fits_sha256"] == M.file_hash(directory / "FULL_DEV_FITS.json")
            and selection["OOF_fits_sha256"] == M.file_hash(directory / "OOF_FITS.json")
            and selection["oof_prediction_payload_sha256"] == Z.load_descriptor(directory / "oof")["uncompressed"]["sha256"], "frozen selection dependencies changed")
    events = read("EVENTS.json")
    expected_events = ["contract_saved", "all_baseline_predictions_saved_before_labels", "DEV_baselines_graded",
                       "fivefold_and_full_DEV_fits_saved", "selection_and_full_DEV_weights_frozen_before_TEST",
                       "all21_TEST_predictions_saved_before_TEST_labels", "TEST_graded_after_selection"]
    require([e["event"] for e in events] == expected_events, "label-barrier event order changed")
    for i, e in enumerate(events):
        require(e["sequence"] == i and e["previous_sha256"] == (events[i-1]["sha256"] if i else None)
                and e["sha256"] == H.digest({k: v for k, v in e.items() if k != "sha256"}), "event hash chain changed")
    selection_sha = M.file_hash(directory / "SELECTION.json")
    require(events[4]["selection_sha256"] == report["selection_sha256"] == selection_sha
            and events[5]["payload_sha256"] == Z.load_descriptor(directory / "test")["uncompressed"]["sha256"], "prediction/selection event commitment changed")
    test = {**all_decisions["TEST"], "strong_only": baseline["strong_only"]}
    labels = {**judgments["TEST"], "strong_only": judgments["baseline_TEST"]["strong_only"]}
    paired = {name: C.paired(test, labels, splits["TEST"], {s: name for s in vocabulary}, subjects) for name in policies}
    require(report["paired_TEST_against_strong_only"] == paired, "paired repairs/regressions changed")
    expected_selected = {q: {"policy_id": item["selected_policy_id"], "status": item["status"],
        "TEST": report["TEST"].get(item["selected_policy_id"]), "paired_TEST": paired.get(item["selected_policy_id"])}
                         for q, item in selection["queries"].items()}
    require(report["selected"] == expected_selected and report["family_size"] == 21
            and report["fresh_generalization_established"] is False
            and report["probability_calibration_established"] is False
            and report["SOTA_established"] is False and report["algorithm_priority_claim"] is False,
            "report selection or empirical claims differ")
    return {"protocol": PROTOCOL, "verified": True, "gate_decisions": len(known) * 21,
            "baseline_decisions": len(known) * 4, "observations": observation_count,
            "OOF_fits_recomputed": 15, "full_DEV_fits_recomputed": 3,
            "all_fit_and_prediction_dependencies_rechecked": True,
            "stored_judgments_independently_regraded": False, "external_timestamp_attestation": False,
            "probability_calibration_established": False, "fresh_generalization_established": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--small", type=Path, required=True)
    p.add_argument("--strong", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--provider", type=Path, required=True)
    p.add_argument("--strong-source", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = run_primary(a.small, a.strong, a.dataset, a.provider, a.strong_source, a.output)
    print(json.dumps(result["selected"], indent=2))


if __name__ == "__main__":
    main()
