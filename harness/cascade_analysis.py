"""Frozen cheap/strong MATH cascade replay; never launches model generation.

Primary mode requires both complete pinned GPU cohorts. Inference receives only
generated observations; DEV scoring chooses three routes before TEST grading.
The exact finite optimization concerns the additive observed DEV metric table.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

import adaptive_archive as A
import hybrid_solver as H
import pareto_policy as P
import selective_math as M
import selective_policy as S


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "prlm.hybrid-cascade-analysis.v1"
CONTRACT_SHA = "9600dc2f7ec3e85d5baec760aa11a7d95a26d4abbc861e63a938be4ca54826e7"
SMALL_SOURCE = "96f91c67d8d8ad0fb3221836a8e429a668f51b70"
SMALL_MODEL = "Qwen/Qwen3-1.7B-Base"
STRONG_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
STRONG_REVISION = "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"
DATA_SHA = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
STRONG_BOUND = 8192
METRICS = ["generated_tokens", "errors", "abstentions"]
QUERY_IDS = ("match-strong-calibration", "eighty-percent-tokens", "ninety-percent-tokens")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def declared_contract():
    path = ROOT / "tasks/HYBRID_CASCADE_CONTRACT.json"
    require(P.file_digest(path) == CONTRACT_SHA, "frozen hybrid contract changed")
    return json.loads(path.read_text())


def identity(index, unique_id):
    return f"math500:{index}:{unique_id}"


def predict(methods, strong_record, example_id, policy, comparison=None):
    """No gold, future trace length, or correctness API enters this function."""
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
        # Read only after reserving the fixed8192-token contract.
        answer, cost = strong_record["answer"], strong_record["generated_tokens"]
        require(answer is None or isinstance(answer, str), "invalid strong generated answer")
        require(type(cost) is int and 0 <= cost <= STRONG_BOUND, "invalid strong generated-token charge")
        key = "strong:" + hashlib.sha256(answer.encode()).hexdigest() if answer is not None else None
        return S.Observation(action_id, key, answer, cost, "ok" if key is not None else "invalid")
    strong = wrap(S.Action(action_id, STRONG_BOUND, execute_strong), "strong")
    decision = H.decide(small_actions(), strong, policy)
    require(sum(o["observation"]["consumed_cost"] for o in observed) == decision["consumed_cost"],
            "replay adapter failure: a stored action could not be reconstructed")
    return {"decision": decision, "observations": observed}


def population(metadata):
    require(isinstance(metadata, list) and metadata, "nonempty public metadata required")
    require(all(set(m) == {"index", "unique_id", "subject"} for m in metadata), "metadata must contain public routing fields only")
    require(all(type(m["index"]) is int and m["index"] >= 0 and isinstance(m["unique_id"], str)
                and m["unique_id"] and isinstance(m["subject"], str) and m["subject"] for m in metadata), "invalid public metadata")
    require(len({m["index"] for m in metadata}) == len(metadata)
            and len({m["unique_id"] for m in metadata}) == len(metadata), "duplicate question identity")
    metadata = sorted(metadata, key=lambda m: m["index"])
    splits = {name: [identity(m["index"], m["unique_id"]) for m in metadata if m["index"] % 2 == parity]
              for name, parity in (("DEV", 0), ("TEST", 1))}
    require(all(splits.values()), "both DEV and TEST must be nonempty")
    subjects = {identity(m["index"], m["unique_id"]): m["subject"] for m in metadata}
    require(set(subjects[i] for i in splits["DEV"]) == set(subjects.values()), "TEST contains a routing subject absent from DEV")
    return metadata, splits, subjects


def check_decision(record, policies):
    d = record["decision"]
    require(d.get("policy_id") in policies, "unknown hybrid policy")
    policy = policies[d["policy_id"]]
    require(d.get("policy_sha256") == H.digest(asdict(policy)) and d.get("sha256") == H.digest({k: v for k, v in d.items() if k != "sha256"}),
            "hybrid policy or decision digest mismatch")
    require(d.get("status") in ("accepted", "abstained") and d.get("budget") == policy.budget
            and d.get("cost_unit") == "generated_tokens" and d.get("correctness_certified") is False,
            "invalid hybrid decision contract")
    charges = [d.get(k) for k in ("consumed_cost", "small_consumed_cost", "strong_consumed_cost")]
    require(all(type(v) is int and v >= 0 for v in charges) and charges[0] == charges[1] + charges[2]
            and charges[0] <= policy.budget, "invalid model charge breakdown")
    require((d["status"] == "accepted" and isinstance(d.get("answer"), str) and d.get("origin") in ("small", "strong"))
            or (d["status"] == "abstained" and d.get("answer") is None and d.get("origin") is None), "invalid accepted/abstained answer")


def score(decisions, correctness, ids, route, subjects):
    n, accepted, errors, small, strong = len(ids), 0, 0, 0, 0
    origins, reasons = Counter(), Counter()
    for example_id in ids:
        name = route[subjects[example_id]]
        d, correct = decisions[name][example_id]["decision"], correctness[name][example_id]
        if d["status"] == "accepted":
            require(type(correct) is bool, "accepted result requires a Boolean judgment")
            accepted += 1
            errors += not correct
        else:
            require(correct is None, "abstention must not carry a correctness judgment")
        small += d["small_consumed_cost"]
        strong += d["strong_consumed_cost"]
        origins[str(d["origin"])] += 1
        reasons[d["reason"]] += 1
    return {"population_sha256": S.population_digest(ids), "problems": n, "accepted": accepted,
            "correct": accepted - errors, "errors": errors, "abstentions": n - accepted,
            "coverage": accepted / n, "conditional_risk": errors / accepted if accepted else None,
            "correct_overall": (accepted - errors) / n,
            "generated_tokens": small + strong, "small_model_tokens": small, "strong_model_tokens": strong,
            "mean_generated_tokens": (small + strong) / n, "origins": dict(sorted(origins.items())),
            "stop_reasons": dict(sorted(reasons.items()))}


def paired(decisions, correctness, ids, route, subjects):
    counts, transition = Counter(), Counter()
    for example_id in ids:
        name = route[subjects[example_id]]
        ours, reference = correctness[name][example_id], correctness["strong_only"][example_id]
        a, b = ours is True, reference is True
        counts["repairs" if a and not b else "regressions" if b and not a else "both_correct" if a else "neither_correct"] += 1
        outcome = lambda v: "abstained" if v is None else "correct" if v else "error"
        transition[outcome(reference) + "->" + outcome(ours)] += 1
    return {"comparator": "strong_only", "problems": len(ids),
            **{k: counts[k] for k in ("repairs", "regressions", "both_correct", "neither_correct")},
            "strong_to_route_outcomes": dict(sorted(transition.items())), "pooled_significance_claim": False}


def queries(strong):
    tokens, errors, abstentions = (strong[m] for m in METRICS)
    return {
        QUERY_IDS[0]: {"upper_bounds": [{"coefficients": [0, 1, 0], "maximum": errors},
                                       {"coefficients": [0, 0, 1], "maximum": abstentions}],
                       "lexicographic_minimize": METRICS},
        QUERY_IDS[1]: {"upper_bounds": [{"coefficients": [1, 0, 0], "maximum": 4 * tokens // 5},
                                       {"coefficients": [0, 0, 1], "maximum": abstentions}],
                       "lexicographic_minimize": ["errors", "generated_tokens", "abstentions"]},
        QUERY_IDS[2]: {"upper_bounds": [{"coefficients": [1, 0, 0], "maximum": 9 * tokens // 10},
                                       {"coefficients": [0, 0, 1], "maximum": abstentions}],
                       "lexicographic_minimize": ["errors", "generated_tokens", "abstentions"]}}


def make_domain(decisions, correctness, ids, subjects, policies, context, global_policy=False):
    groups = ["all_subjects"] if global_policy else sorted({subjects[i] for i in ids})
    result = {"schema": P.SCHEMA, "composition": "independent_sum", "metrics": METRICS,
              "context": context, "groups": []}
    for group in groups:
        members = ids if global_policy else [i for i in ids if subjects[i] == group]
        options = []
        for policy in policies:
            metrics = score(decisions, correctness, members, {s: policy.policy_id for s in set(subjects.values())}, subjects)
            options.append({"id": policy.policy_id, "values": [metrics[m] for m in METRICS],
                            "payload": {"policy": asdict(policy), "population_ids": members,
                                        "small_model_tokens": metrics["small_model_tokens"],
                                        "strong_model_tokens": metrics["strong_model_tokens"]}})
        result["groups"].append({"id": group, "options": options})
    return P.validate_domain(result)


def _write(path, value):
    M.atomic_json(path, value)


def analyze(small_methods, strong_records, metadata, label_reader, outdir, *, provenance,
            comparison_factory=M.MathComparison, judge_factory=M.MathJudge, max_expansions=None,
            source_guard=lambda: None):
    """Fixed-family replay; TEST label callback is gated by a persisted selection.

    Generic synthetic fixtures are explicitly nonprimary. run_primary performs
    the production provenance validations before calling this core.
    """
    started = time.monotonic()
    contract = declared_contract()
    metadata, split_ids, subjects = population(metadata)
    indices = {m["index"] for m in metadata}
    require(set(small_methods) == set(strong_records) == indices, "small/strong populations do not align")
    if provenance.get("primary_sources_validated") is True:
        require(indices == set(range(500)) and len(set(subjects.values())) == 7
                and provenance.get("small_source_sha") == SMALL_SOURCE and provenance.get("dataset_sha256") == DATA_SHA
                and provenance.get("strong_model", {}).get("repo") == STRONG_MODEL
                and provenance.get("strong_model", {}).get("revision") == STRONG_REVISION,
                "primary designation requires the complete pinned500-model/dataset context")
    outdir = Path(outdir)
    require(not outdir.exists() or not any(outdir.iterdir()), "analysis needs a fresh output directory")
    outdir.mkdir(parents=True, exist_ok=True)
    policies = H.family(STRONG_BOUND)
    require(len(policies) == 38 and contract["family"]["options_per_subject"] == 38, "frozen family size mismatch")
    source_paths = [Path(__file__), Path(H.__file__), Path(P.__file__), Path(M.__file__), Path(S.__file__), Path(A.__file__)]
    source_hashes = {str(p.relative_to(ROOT)): P.file_digest(p) for p in source_paths}
    source_guard()
    declared = {"protocol": PROTOCOL, "hybrid_contract_sha256": CONTRACT_SHA,
                "designation": "EXPLORATORY_REUSED_BENCHMARK" if provenance.get("primary_sources_validated") is True else "NONPRIMARY_DIAGNOSTIC",
                "source_validation": provenance, "metadata": metadata,
                "split_ids": split_ids, "split_sha256": {s: S.population_digest(v) for s, v in split_ids.items()},
                "family": [asdict(p) for p in policies], "family_sha256": H.digest([asdict(p) for p in policies]),
                "source_hashes": source_hashes, "per_question_policy_budgets": {p.policy_id: p.budget for p in policies},
                "routing_features": ["public subject"], "cost_scope": contract["cost_scope"],
                "label_barrier": "Integrity validation may compare source gold with pinned data; prediction has no gold interface. TEST grading starts only after DEV choices are persisted.",
                "selection_budget_scope": "Aggregate observed DEV generated tokens; each policy separately enforces its per-question reservation budget."}
    _write(outdir / "CONTRACT.json", declared)
    events = []
    def event(name, **fields):
        value = {"sequence": len(events), "event": name, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                 "previous": events[-1]["sha256"] if events else "0" * 64, **fields}
        events.append({**value, "sha256": P.digest(value)})
        _write(outdir / "EVENTS.json", events)
    event("contract_saved", contract_sha256=P.file_digest(outdir / "CONTRACT.json"))
    decisions, records = {p.policy_id: {} for p in policies}, []
    for number, public in enumerate(metadata, 1):
        index = public["index"]
        example_id = identity(index, public["unique_id"])
        comparison = comparison_factory()
        for policy in policies:
            prediction = predict(small_methods[index], strong_records[index], example_id, policy, comparison)
            record = {"identity": example_id, "index": index, "subject": public["subject"],
                      "split": "DEV" if index % 2 == 0 else "TEST", **prediction}
            decisions[policy.policy_id][example_id] = record
            records.append(record)
        if number % 25 == 0:
            print(f"cascade replay {number}/{len(metadata)} across all38 fixed policies", flush=True)
    archive = A.write_records(records, outdir)
    event("all_predictions_saved_before_grading", records=len(records), payload_sha256=archive["uncompressed"]["sha256"])
    correctness, judgments = {}, []
    def grade(split):
        members = [m for m in metadata if (m["index"] % 2 == 0) == (split == "DEV")]
        requested = [m["index"] for m in members]
        labels = label_reader(split, requested)
        require(set(labels) == set(requested), "judge label population mismatch")
        judge = judge_factory({identity(m["index"], m["unique_id"]): labels[m["index"]] for m in members})
        scored = {}
        for policy in policies:
            name = policy.policy_id
            scored[name] = {}
            for example_id in split_ids[split]:
                d = decisions[name][example_id]["decision"]
                correct = judge.correct(example_id, d["answer"]) if d["status"] == "accepted" else None
                require(correct is None if d["status"] == "abstained" else type(correct) is bool, "invalid judge result")
                scored[name][example_id] = correct
                judgments.append({"split": split, "identity": example_id, "policy_id": name, "correct": correct})
        correctness[split] = scored
        event(split.lower() + "_graded", population_sha256=S.population_digest(split_ids[split]))
        return scored
    dev = grade("DEV")
    context = {"contract_sha256": P.file_digest(outdir / "CONTRACT.json"),
               "decision_payload_sha256": archive["uncompressed"]["sha256"],
               "population_sha256": S.population_digest(split_ids["DEV"]), "split": "DEV",
               "metric_scope": "Exact additive observed DEV counts; no statistical correction for the route family."}
    domain = make_domain(decisions, dev, split_ids["DEV"], subjects, policies, context)
    certificate = P.solve(domain, max_expansions=max_expansions)
    _write(outdir / "DOMAIN.json", domain)
    _write(outdir / "CERTIFICATE.json", certificate)
    global_domain = make_domain(decisions, dev, split_ids["DEV"], subjects, policies, context, global_policy=True)
    global_certificate = P.solve(global_domain)
    _write(outdir / "GLOBAL_CERTIFICATE.json", global_certificate)
    group_names = [g["id"] for g in domain["groups"]]
    strong_route = {subject: "strong_only" for subject in group_names}
    strong_dev = score(decisions, dev, split_ids["DEV"], strong_route, subjects)
    frozen = {}
    for query_id, query in queries(strong_dev).items():
        if certificate["complete"]:
            choice = P.choose(certificate, query)
            route = dict(zip(group_names, choice["selected"]["choices"])) if choice["selected"] else None
        else:
            choice, route = {"status": "unresolved", "query": query, "finite_domain_optimum_established": False}, None
        global_choice = P.choose(global_certificate, query)
        global_id = global_choice["selected"]["choices"][0] if global_choice["selected"] else None
        frozen[query_id] = {"choice": choice, "route": route, "global_choice": global_choice,
                            "global_policy_id": global_id,
                            "per_question_budget_by_subject": {s: next(p.budget for p in policies if p.policy_id == v) for s, v in route.items()} if route else None}
    selection = {"protocol": PROTOCOL, "complete_search": certificate["complete"], "queries": frozen,
                 "strong_DEV": strong_dev, "TEST_grading_started": False,
                 "selected_from": "DEV even indices only", "statistical_risk_certified": False}
    source_guard()
    _write(outdir / "SELECTION.json", selection)
    frozen_sha = P.file_digest(outdir / "SELECTION.json")
    event("selection_frozen_before_test_grading", selection_sha256=frozen_sha, complete_search=certificate["complete"])
    if certificate["complete"]:
        grade("TEST")
    require(P.file_digest(outdir / "SELECTION.json") == frozen_sha, "selection changed during evaluation")
    family_scores, query_scores = {}, {name: {} for name in QUERY_IDS}
    for split, judged in correctness.items():
        ids = split_ids[split]
        family_scores[split] = {p.policy_id: score(decisions, judged, ids, {s: p.policy_id for s in group_names}, subjects) for p in policies}
        for name, selected in frozen.items():
            route, global_id = selected["route"], selected["global_policy_id"]
            query_scores[name][split] = {
                "route": score(decisions, judged, ids, route, subjects) if route else None,
                "global": score(decisions, judged, ids, {s: global_id for s in group_names}, subjects) if global_id else None,
                "paired_against_strong": paired(decisions, judged, ids, route, subjects) if route else None}
    report = {"protocol": PROTOCOL, "designation": declared["designation"],
              "analysis_complete": certificate["complete"], "search_complete": certificate["complete"],
              "domain_configurations": certificate["domain_configurations"], "frontier_vectors": len(certificate["frontier"]) if certificate["complete"] else None,
              "retained_prefix_vectors": len(certificate["frontier"]), "expanded_pairs": certificate["total_expansions"],
              "unresolved_groups": certificate["unresolved_groups"], "certificate_check": P.verify_certificate(certificate, domain),
              "selection_sha256": frozen_sha, "queries": query_scores,
              "full_family_TEST_selection_prohibited": family_scores,
              "cost_scope": contract["cost_scope"], "actual_new_model_generations": 0, "new_paid_compute_usd": 0,
              "statistical_risk_certified": False, "SOTA_established": False,
              "universal_pareto_optimality": False, "fresh_external_confirmation": False,
              "limitations": ["The exact optimum is over the frozen finite independent subject-routing family and observed DEV metrics only.",
                              "All TEST results reuse MATH-500; TEST family rows cannot select or retune a policy.",
                              "Generated tokens from different models are reported separately and do not establish GPU-time or dollar savings.",
                              "Replaying stored outputs does not refund already incurred generation costs.",
                              "Provenance validation checks reference-field alignment; inference has no label interface and optimization sees DEV judgments only."]}
    source_guard()
    require(all(P.file_digest(ROOT / name) == sha for name, sha in source_hashes.items()), "implementation changed during analysis")
    _write(outdir / "REPORT.json", report)
    with (outdir / "judgments.jsonl").open("w") as stream:
        for item in judgments:
            stream.write(P.canonical(item) + "\n")
    event("analysis_saved", report_sha256=P.file_digest(outdir / "REPORT.json"))
    manifest = {"protocol": PROTOCOL, "source_hashes": source_hashes,
                "outputs": {p.name: P.file_digest(p) for p in sorted(outdir.iterdir()) if p.is_file() and p.name != "MANIFEST.json"},
                "offline_wall_seconds": time.monotonic() - started,
                "new_model_generations": 0, "new_paid_compute_usd": 0}
    _write(outdir / "MANIFEST.json", manifest)
    return report


def _git_sources(root, source_sha, expected):
    require(isinstance(source_sha, str) and len(source_sha) == 40
            and all(c in "0123456789abcdef" for c in source_sha), "immutable generation source required")
    for name, sha in expected.items():
        contents = subprocess.check_output(["git", "show", f"{source_sha}:{name}"], cwd=root)
        require(hashlib.sha256(contents).hexdigest() == sha, "retained source differs from immutable Git blob: " + name)


def validate_primary_sources(small_dir, strong_dir, dataset_path, provider_path, strong_source_sha, *, source_root=ROOT):
    """Fail closed on coverage, protocol, model, dataset, Git source and ledger."""
    import hf_campaign as F
    import nemotron_eval as N
    declared_contract()
    source_root, small_dir, strong_dir = map(Path, (source_root, small_dir, strong_dir))
    require(P.file_digest(dataset_path) == DATA_SHA, "primary dataset pin mismatch")
    data = [json.loads(line) for line in Path(dataset_path).read_text().splitlines() if line.strip()]
    require(len(data) == 500 and len({r["unique_id"] for r in data}) == 500, "primary dataset must have exactly500 unique examples")
    problems = [{"index": i, "problem": r["problem"], "gold": r["answer"], "level": r.get("level"),
                 "subject": r.get("subject"), "data_sha256": DATA_SHA} for i, r in enumerate(data)]
    errors = []
    provider = json.loads(Path(provider_path).read_text())
    jobs = F._provider_map(provider, errors, allow_attempts=True)
    require(not errors, "invalid provider metadata: " + "; ".join(errors))
    key = F.cohort_key("math", SMALL_MODEL)
    trusted = F.trusted_source_files(source_root, SMALL_SOURCE)
    cohort = F._cohort(small_dir, ("math", SMALL_MODEL, 500, "float32"), trusted, {"math": problems}, jobs.get(key),
                       SMALL_SOURCE, F.PERSISTENT_PROFILE)
    require(cohort.get("generation_complete") is True and not cohort.get("errors"), "small primary cohort failed hf_campaign: " + "; ".join(cohort.get("errors", [])))
    small_file = small_dir / F.names("math", SMALL_MODEL)["base"]
    rows = F._rows(small_file)
    require([r["index"] for r in rows] == list(range(500)) and len({r["inputs"]["commit"] for r in rows}) == 1,
            "small primary population/model mismatch")
    c, run, provenance, expected, strong = N.validate_run(strong_dir, dataset_path)
    keys = {("greedy", i) for i in range(500)}
    require(run.get("phase") == "primary" and run.get("complete") is True and run.get("status") == "COMPLETED"
            and expected == set(strong) == keys, "strong source must be complete primary500 greedy")
    require(c["model"]["repo"] == STRONG_MODEL and c["model"]["revision"] == STRONG_REVISION
            and c["generation"]["max_new_tokens"] == STRONG_BOUND and c["dataset"]["sha256"] == DATA_SHA,
            "strong model/dataset/generation contract mismatch")
    source = provenance["source"]
    require(source["source_sha"] == strong_source_sha, "wrong strong generation source pin")
    _git_sources(source_root, strong_source_sha, source["files"])
    require(all(strong[("greedy", i)]["unique_id"] == data[i]["unique_id"] for i in range(500)), "cross-model question identity mismatch")
    metadata = [{"index": i, "unique_id": r["unique_id"], "subject": r["subject"]} for i, r in enumerate(data)]
    require(len({m["subject"] for m in metadata}) == 7, "primary domain must contain seven public subjects")
    source_files = {str(small_file): P.file_digest(small_file), str(Path(dataset_path)): DATA_SHA,
                    str(Path(provider_path)): P.file_digest(provider_path)}
    for name, item in cohort["files"].items():
        source_files[str(small_dir / name)] = item["sha256"]
    for name in ("RUN.json", "PROVENANCE.json", "SOURCE.json", "EFFECTIVE_CONTRACT.json", "RUNTIME.json", "MODEL_FILES.json"):
        source_files[str(strong_dir / name)] = P.file_digest(strong_dir / name)
    for name, sha in run["row_files"].items():
        source_files[str(strong_dir / name)] = sha
    evidence = {"primary_sources_validated": True, "small_source_sha": SMALL_SOURCE, "small_validation": cohort,
                "strong_source_sha": strong_source_sha, "strong_run_sha256": P.file_digest(strong_dir / "RUN.json"),
                "strong_effective_contract_sha256": c["effective_sha256"], "strong_model": c["model"],
                "strong_population_sha256": P.digest(sorted(keys)), "dataset_sha256": DATA_SHA,
                "source_files": source_files,
                "validators": {"hf_campaign.py": P.file_digest(F.__file__), "nemotron_eval.py": P.file_digest(N.__file__)},
                "strong_provider_attestation": "Raw worker/source/runtime receipts validated; this function does not independently attest provider billing."}
    return {r["index"]: r["methods"] for r in rows}, {i: strong[("greedy", i)] for i in range(500)}, metadata, evidence


def run_primary(small_dir, strong_dir, dataset_path, provider_path, strong_source_sha, outdir, *, max_expansions=None):
    small, strong, metadata, evidence = validate_primary_sources(small_dir, strong_dir, dataset_path, provider_path, strong_source_sha)
    require(importlib.metadata.version("math-verify") == "0.8.0", "math-verify0.8.0 is required")
    def labels(split, indices):
        require(all(i % 2 == (0 if split == "DEV" else 1) for i in indices), "wrong label split")
        require(P.file_digest(dataset_path) == DATA_SHA, "dataset changed during scoring")
        data = [json.loads(line) for line in Path(dataset_path).read_text().splitlines() if line.strip()]
        return {i: data[i]["answer"] for i in indices}
    def source_guard():
        require(all(P.file_digest(path) == sha for path, sha in evidence["source_files"].items()), "source artifacts changed during analysis")
    report = analyze(small, strong, metadata, labels, outdir, provenance=evidence,
                     max_expansions=max_expansions, source_guard=source_guard)
    result = audit(outdir)
    _write(Path(outdir) / "AUDIT.json", result)
    manifest = json.loads((Path(outdir) / "MANIFEST.json").read_text())
    manifest["outputs"]["AUDIT.json"] = P.file_digest(Path(outdir) / "AUDIT.json")
    _write(Path(outdir) / "MANIFEST.json", manifest)
    return report


def _audit_observations(record, policy):
    """Reexecute the shared machine from saved prefixes, without models."""
    logs = record["observations"]
    require(isinstance(logs, list) and all(set(r) == {"stage", "action_id", "reservation", "observation"} for r in logs), "invalid observation ledger")
    small = [r for r in logs if r["stage"] == "small"]
    strong = [r for r in logs if r["stage"] == "strong"]
    require(logs == small + strong and len(strong) <= 1, "reordered, unknown or repeated inference stage")
    require(all(r["reservation"] == (512 if r["stage"] == "small" else STRONG_BOUND) for r in logs), "future length substituted for fixed reservation")
    for entry in logs:
        observation = entry["observation"]
        require(set(observation) == {"evidence_id", "answer_key", "answer", "consumed_cost", "status"}
                and observation["evidence_id"] == entry["action_id"]
                and type(observation["consumed_cost"]) is int and 0 <= observation["consumed_cost"] <= entry["reservation"], "malformed saved observation")
        require((observation["status"] == "ok" and isinstance(observation["answer"], str) and isinstance(observation["answer_key"], str))
                or (observation["status"] == "invalid" and observation["answer"] is None and observation["answer_key"] is None), "malformed observation answer/status")
    used, missing = [], []
    def callback(entry, action_id):
        if entry is None:
            missing.append(action_id)
            raise ValueError("required observation is missing")
        require(entry["action_id"] == action_id, "observation order or identity mismatch")
        used.append(entry)
        return S.Observation(**entry["observation"])
    def small_actions():
        for index, (side, sample) in enumerate(M.ORDER):
            action_id = f"{record['identity']}:small:{side}:{sample}"
            entry = small[index] if index < len(small) else None
            yield S.Action(action_id, 512, lambda entry=entry, action_id=action_id: callback(entry, action_id))
    strong_id = record["identity"] + ":strong:greedy"
    action = S.Action(strong_id, STRONG_BOUND, lambda: callback(strong[0] if strong else None, strong_id))
    rebuilt = H.decide(small_actions(), action, policy)
    require(not missing and used == logs and P.canonical(rebuilt) == P.canonical(record["decision"]),
            "saved observations do not reproduce the exact affordable stopping decision")


def audit(outdir):
    """Mechanical receipt audit and independently checked finite optimization.

    Answer judgments/equivalence keys are retained observations, not independently
    regraded. Event timestamps are local receipts, not external time attestation.
    """
    outdir = Path(outdir)
    read = lambda name: json.loads((outdir / name).read_text())
    manifest, declared, report, selection = (read(n) for n in ("MANIFEST.json", "CONTRACT.json", "REPORT.json", "SELECTION.json"))
    require(manifest["source_hashes"] == declared["source_hashes"]
            and all(P.file_digest(ROOT / name) == sha for name, sha in manifest["source_hashes"].items()),
            "auditor/runtime source differs from the retained analysis source")
    for name, sha in manifest["outputs"].items():
        require(P.file_digest(outdir / name) == sha, "analysis output hash mismatch: " + name)
    require(declared["protocol"] == report["protocol"] == selection["protocol"] == PROTOCOL
            and declared["hybrid_contract_sha256"] == CONTRACT_SHA, "analysis protocol pin mismatch")
    metadata, splits, subjects = population(declared["metadata"])
    is_primary = declared["source_validation"].get("primary_sources_validated") is True
    require(report["designation"] == declared["designation"] == ("EXPLORATORY_REUSED_BENCHMARK" if is_primary else "NONPRIMARY_DIAGNOSTIC"), "false primary designation")
    if is_primary:
        require({m["index"] for m in metadata} == set(range(500)) and len(set(subjects.values())) == 7,
                "primary audit requires all500 questions and seven subjects")
    policies = H.family(STRONG_BOUND)
    policy_map = {p.policy_id: p for p in policies}
    require(declared["family"] == [asdict(p) for p in policies]
            and declared["family_sha256"] == H.digest(declared["family"]), "analysis omits or changes fixed policies")
    require(declared["split_ids"] == splits and declared["split_sha256"] == {k: S.population_digest(v) for k, v in splits.items()}, "analysis split identity mismatch")
    known = {identity(m["index"], m["unique_id"]): m for m in metadata}
    decisions = {p.policy_id: {} for p in policies}
    records, observation_count = 0, 0
    for line in A.iter_lines(outdir):
        row = json.loads(line)
        require(row["identity"] in known, "unknown decision question")
        public = known[row["identity"]]
        require(row["index"] == public["index"] and row["subject"] == public["subject"]
                and row["split"] == ("DEV" if public["index"] % 2 == 0 else "TEST"), "decision metadata mismatch")
        check_decision(row, policy_map)
        name = row["decision"]["policy_id"]
        require(row["identity"] not in decisions[name], "duplicate decision receipt")
        _audit_observations(row, policy_map[name])
        decisions[name][row["identity"]] = row
        records += 1
        observation_count += len(row["observations"])
    require(all(set(by_id) == set(known) for by_id in decisions.values()), "full38-policy prediction population missing")
    domain, certificate, global_certificate = (read(n) for n in ("DOMAIN.json", "CERTIFICATE.json", "GLOBAL_CERTIFICATE.json"))
    proof = P.verify_certificate(certificate, domain)
    P.verify_certificate(global_certificate)
    complete = certificate["complete"]
    require(global_certificate["complete"] and report["analysis_complete"] is complete
            and report["search_complete"] is complete and selection["complete_search"] is complete, "false search/completion claim")
    require(report["domain_configurations"] == certificate["domain_configurations"]
            and report["frontier_vectors"] == (len(certificate["frontier"]) if complete else None)
            and report["retained_prefix_vectors"] == len(certificate["frontier"])
            and report["expanded_pairs"] == certificate["total_expansions"]
            and report["unresolved_groups"] == certificate["unresolved_groups"]
            and report["certificate_check"] == proof, "reported finite search size or completeness differs from checked certificate")
    expected_splits = ("DEV", "TEST") if complete else ("DEV",)
    correctness = {split: {p.policy_id: {} for p in policies} for split in expected_splits}
    for line in (outdir / "judgments.jsonl").read_text().splitlines():
        row = json.loads(line)
        split, name, example_id = row["split"], row["policy_id"], row["identity"]
        require(split in correctness and name in policy_map and example_id in splits[split], "foreign or premature TEST judgment")
        require(example_id not in correctness[split][name], "duplicate mathematical judgment")
        status = decisions[name][example_id]["decision"]["status"]
        require(type(row["correct"]) is bool if status == "accepted" else row["correct"] is None, "judgment/status mismatch")
        correctness[split][name][example_id] = row["correct"]
    require(all(set(values) == set(splits[split]) for split, table in correctness.items() for values in table.values()), "incomplete mathematical judgment grid")
    groups = sorted(set(subjects.values()))
    expected_context = {"contract_sha256": P.file_digest(outdir / "CONTRACT.json"),
                        "decision_payload_sha256": A.load_descriptor(outdir)["uncompressed"]["sha256"],
                        "population_sha256": S.population_digest(splits["DEV"]), "split": "DEV",
                        "metric_scope": "Exact additive observed DEV counts; no statistical correction for the route family."}
    options_checked = 0
    for current, group_names in ((domain, groups), (global_certificate["domain"], ["all_subjects"])):
        require(current["metrics"] == METRICS and current["context"] == expected_context
                and [g["id"] for g in current["groups"]] == group_names, "optimization domain/split mismatch")
        for group in current["groups"]:
            ids = splits["DEV"] if group["id"] == "all_subjects" else [i for i in splits["DEV"] if subjects[i] == group["id"]]
            require({o["id"] for o in group["options"]} == set(policy_map), "finite domain omits a fixed family option")
            for option in group["options"]:
                name = option["id"]
                ds = [decisions[name][i]["decision"] for i in ids]
                cs = [correctness["DEV"][name][i] for i in ids]
                values = [sum(d["consumed_cost"] for d in ds), sum(v is False for v in cs), sum(v is None for v in cs)]
                payload = {"policy": asdict(policy_map[name]), "population_ids": ids,
                           "small_model_tokens": sum(d["small_consumed_cost"] for d in ds),
                           "strong_model_tokens": sum(d["strong_consumed_cost"] for d in ds)}
                require(option["values"] == values and option["payload"] == payload, "finite metric table differs from original receipts")
                options_checked += 1
    strong_route = {s: "strong_only" for s in groups}
    strong_dev = score(decisions, correctness["DEV"], splits["DEV"], strong_route, subjects)
    require(selection["strong_DEV"] == strong_dev and selection["TEST_grading_started"] is False
            and selection["selected_from"] == "DEV even indices only" and selection["statistical_risk_certified"] is False,
            "invalid frozen comparator or split declaration")
    require(set(selection["queries"]) == set(QUERY_IDS), "omitted or extra frozen query")
    require(set(report["queries"]) == set(QUERY_IDS)
            and all(set(r) == set(expected_splits) for r in report["queries"].values()), "query reporting population mismatch")
    for name, query in queries(strong_dev).items():
        item = selection["queries"][name]
        for field, proof_input in (("choice", certificate), ("global_choice", global_certificate)):
            choice = item[field]
            if not proof_input["complete"]:
                require(choice == {"status": "unresolved", "query": query, "finite_domain_optimum_established": False}, "partial search claims an optimum")
                continue
            candidates = [r for r in proof_input["frontier"] if all(sum(a*b for a,b in zip(bound["coefficients"], r["values"])) <= bound["maximum"] for bound in query["upper_bounds"])]
            order = [METRICS.index(m) for m in query["lexicographic_minimize"]]
            optimum = min(candidates, key=lambda r: tuple(r["values"][i] for i in order) + tuple(r["choices"])) if candidates else None
            expected_choice = {"domain_sha256": proof_input["domain_sha256"], "certificate_sha256": proof_input["certificate_sha256"],
                               "query": query, "feasible_frontier_vectors": len(candidates), "selected": optimum,
                               "finite_domain_optimum_established": optimum is not None, "feasible": optimum is not None,
                               "statistical_or_universal_optimality": False}
            require(choice == expected_choice, "query or chosen optimum disagrees with independently checked frontier")
        chosen = item["choice"].get("selected")
        route = dict(zip(groups, chosen["choices"])) if chosen else None
        chosen_global = item["global_choice"]["selected"]
        global_id = chosen_global["choices"][0] if chosen_global else None
        require(item["route"] == route and item["global_policy_id"] == global_id
                and item["per_question_budget_by_subject"] == ({s: policy_map[p].budget for s, p in route.items()} if route else None), "reported deployment route mismatch")
        for split in expected_splits:
            judged, ids = correctness[split], splits[split]
            expected_result = {"route": score(decisions, judged, ids, route, subjects) if route else None,
                               "global": score(decisions, judged, ids, {s: global_id for s in groups}, subjects) if global_id else None,
                               "paired_against_strong": paired(decisions, judged, ids, route, subjects) if route else None}
            require(report["queries"][name][split] == expected_result, "frozen query result or paired count mismatch")
    require(report["selection_sha256"] == P.file_digest(outdir / "SELECTION.json"), "selection changed after evaluation")
    require(set(report["full_family_TEST_selection_prohibited"]) == set(expected_splits), "wrong reporting populations")
    for split in expected_splits:
        expected_family = {p.policy_id: score(decisions, correctness[split], splits[split], {s: p.policy_id for s in groups}, subjects) for p in policies}
        require(report["full_family_TEST_selection_prohibited"][split] == expected_family, "family metric inventory mismatch")
    require(all(report.get(k) is False for k in ("statistical_risk_certified", "SOTA_established", "universal_pareto_optimality", "fresh_external_confirmation")), "overstated scientific claim")
    events = read("EVENTS.json")
    expected_events = ["contract_saved", "all_predictions_saved_before_grading", "dev_graded", "selection_frozen_before_test_grading"] + (["test_graded"] if complete else []) + ["analysis_saved"]
    require([e["event"] for e in events] == expected_events, "prediction/selection/grading order mismatch")
    for index, event in enumerate(events):
        require(event["sequence"] == index and event["previous"] == (events[index-1]["sha256"] if index else "0"*64)
                and event["sha256"] == P.digest({k: v for k, v in event.items() if k != "sha256"}), "event chain mismatch")
    return {"verified": True, "analysis_complete": complete, "decision_records": records,
            "observations_replayed": observation_count, "finite_metric_options_recounted": options_checked,
            "route_configurations": certificate["domain_configurations"], "certificate_check": proof,
            "frozen_queries_rechecked": len(QUERY_IDS), "mathematical_judgments_independently_recomputed": False,
            "answer_equivalence_independently_recomputed": False, "selection_sha256": report["selection_sha256"],
            "auditor_source_sha256": P.file_digest(__file__),
            "scope": "Complete declared family, saved online observations, shared runtime, model token charges, DEV metric table, independent frontier certificate/query check, frozen paired results; mathematical judgments are retained."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--small-dir", required=True)
    run.add_argument("--strong-dir", required=True)
    run.add_argument("--dataset", required=True)
    run.add_argument("--provider-jobs", required=True)
    run.add_argument("--strong-source-sha", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--max-expansions", type=int)
    verify = commands.add_parser("audit")
    verify.add_argument("output")
    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(audit(args.output), indent=2))
        return 0
    result = run_primary(args.small_dir, args.strong_dir, args.dataset, args.provider_jobs, args.strong_source_sha,
                         args.output, max_expansions=args.max_expansions)
    print(json.dumps({k: result[k] for k in ("analysis_complete", "domain_configurations", "frontier_vectors", "queries")}, indent=2))
    return 0 if result["analysis_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
