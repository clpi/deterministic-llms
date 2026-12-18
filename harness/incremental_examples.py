"""Runnable cross-domain uses and explicitly synthetic repair measurements.

The examples are deterministic computations over admitted JSON observations.
They do not claim source truth, model accuracy, a compiler implementation, or
external authorization. The benchmark counts and times the same synthetic work
on the incremental and cold arms; no model inference is represented by timing.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time

import incremental_runtime as R


def retrieval_scenario():
    """A new search member must change the selected context and downstream view."""
    calls = Counter()
    registry = R.Registry()

    def retrieve(reader, params):
        calls["retrieve"] += 1
        query = reader.get("query")
        matching = [(key, doc) for key, doc in reader.scan("document/").items()
                    if doc["active"] and query["term"] in doc["text"].casefold()]
        matching.sort(key=lambda item: (-item[1]["rank"], item[0]))
        return [{"id": key, "text": doc["text"], "source": doc["source"]}
                for key, doc in matching[:query["limit"]]]

    def render(reader, params):
        calls["render"] += 1
        return "\n".join(doc["text"] for doc in reader.get("selected-context"))

    registry.register("retrieve", "1", retrieve)
    registry.register("render", "1", render)
    facts = {
        "query": {"term": "safety", "limit": 2},
        "document/a": {"text": "Safety rule A", "rank": 3, "active": True, "source": "manual:1"},
        "document/b": {"text": "Safety rule B", "rank": 2, "active": True, "source": "manual:2"},
        "document/c": {"text": "Unrelated gardening", "rank": 100, "active": True, "source": "manual:3"},
        "telemetry/temperature": 18,
    }
    definitions = {
        "selected-context": R.Definition("retrieve", "1", {}),
        "rendered-context": R.Definition("render", "1", {}),
    }
    runtime = R.Runtime(facts, definitions, registry, scope="example/retrieval")
    initial = runtime.demand("rendered-context")
    assert initial.value == "Safety rule A\nSafety rule B"
    warm_calls = dict(calls)
    runtime.update({"telemetry/temperature": 19})
    unrelated = runtime.demand("rendered-context")
    assert unrelated.value == initial.value and dict(calls) == warm_calls
    newcomer = {"text": "Safety correction Z", "rank": 9, "active": True, "source": "correction:1"}
    runtime.update({"document/z": newcomer})
    inserted = runtime.demand("rendered-context")
    assert inserted.value == "Safety correction Z\nSafety rule A"
    selected = runtime.demand("selected-context").value
    assert [d["id"] for d in selected] == ["document/z", "document/a"]
    runtime.update(remove=("document/z",))
    withdrawn = runtime.demand("rendered-context")
    assert withdrawn.value == initial.value
    assert withdrawn.revision > initial.revision
    return {
        "domain": "retrieval and context assembly",
        "initial": initial.value,
        "after_new_query_member": inserted.value,
        "after_withdrawal": withdrawn.value,
        "unrelated_edit_callback_reuse": True,
        "recovered_original_evidence_identity": withdrawn.evidence_identity == initial.evidence_identity,
        "selected_after_insertion": [d["id"] for d in selected],
        "callbacks": dict(calls),
        "claim": "Exact declared lexical query and rendering; no semantic-search or answer-quality claim.",
    }


def release_scenario():
    """Equal artifact bytes can retain value users while recertifying evidence users."""
    calls = Counter()
    registry = R.Registry()

    def artifact(reader, params):
        calls["artifact"] += 1
        return hashlib.sha256(reader.get("source/unit")["body"].encode()).hexdigest()

    def artifact_label(reader, params):
        calls["label"] += 1
        return "artifact:" + reader.get("artifact", observe="value")

    def release(reader, params):
        calls["release"] += 1
        artifact_id = reader.get("artifact", observe="evidence")
        test = reader.get("test/result", observe="evidence")
        grant = reader.get("authority/release", False, observe="evidence")
        revoked = reader.get("revocation/release", False, observe="evidence")
        return {"eligible": bool(grant and not revoked and test["passed"]
                                 and test["artifact"] == artifact_id),
                "artifact": artifact_id}

    registry.register("artifact", "1", artifact)
    registry.register("label", "1", artifact_label)
    registry.register("release", "1", release)
    digest = hashlib.sha256(b"unit source bytes").hexdigest()
    source = {"body": "unit source bytes", "origin": "commit:A"}
    runtime = R.Runtime({
        "source/unit": source,
        "test/result": {"passed": True, "artifact": digest},
        "authority/release": True,
    }, {
        "artifact": R.Definition("artifact", "1", {}),
        "artifact-label": R.Definition("label", "1", {}),
        "release": R.Definition("release", "1", {}),
    }, registry, scope="example/release")
    before = runtime.demand("release")
    runtime.demand("artifact-label")
    counts_before = dict(calls)
    runtime.update({"source/unit": {**source, "origin": "commit:B"}})
    after_origin = runtime.demand("release")
    runtime.demand("artifact-label")
    assert after_origin.value == before.value
    assert after_origin.evidence_identity != before.evidence_identity
    assert calls["label"] == counts_before["label"]
    assert calls["release"] == counts_before["release"] + 1
    runtime.update({"revocation/release": True})
    revoked = runtime.demand("release")
    assert revoked.value["eligible"] is False
    runtime.update(remove=("revocation/release",))
    restored = runtime.demand("release")
    assert restored.value["eligible"] is True
    runtime.update({"source/unit": {"body": "changed executable bytes", "origin": "commit:C"}})
    stale_test = runtime.demand("release")
    assert stale_test.value["eligible"] is False
    return {
        "domain": "artifact and release eligibility",
        "initial_eligible": before.value["eligible"],
        "same_artifact_new_origin_requalified": after_origin.evidence_identity != before.evidence_identity,
        "value_only_label_callback_retained": calls["label"] == counts_before["label"],
        "new_revocation_eligible": revoked.value["eligible"],
        "withdrawn_revocation_eligible": restored.value["eligible"],
        "changed_artifact_stale_test_eligible": stale_test.value["eligible"],
        "callbacks": dict(calls),
        "claim": "Local eligibility over admitted observations; no compiler, test runner, or external effect executed.",
    }


def coupled_policy_scenario():
    """A joint model/checker domain with non-additive measured risk."""
    import incremental_policy as P
    calls = Counter()
    registry = R.Registry()

    def evaluate_candidate(reader, params):
        candidate = reader.get(params["candidate_key"])
        candidate_id = params["candidate_id"]
        calls[candidate_id] += 1
        model = reader.get("model/" + candidate["model"])
        checker = reader.get("checker/" + candidate["checker"])
        category = reader.get("task/category")
        joint_risk = reader.get("joint-risk/" + category + "/" + candidate_id)
        denied = reader.get("deny/" + candidate_id, False, observe="evidence")
        return {"status": "ineligible" if denied else "eligible",
                "metrics": {"cost": model["cost"] + checker["cost"], "risk": joint_risk},
                "reasons": ["explicit deny"] if denied else []}

    registry.register("joint-route", "1", evaluate_candidate)
    candidates = {
        "small+none": {"model": "small", "checker": "none"},
        "small+checked": {"model": "small", "checker": "checked"},
        "large+none": {"model": "large", "checker": "none"},
        "large+checked": {"model": "large", "checker": "checked"},
    }
    facts = {
        "model/small": {"cost": 2}, "model/large": {"cost": 7},
        "checker/none": {"cost": 0}, "checker/checked": {"cost": 3},
        "task/category": "symbolic",
        "joint-risk/symbolic/small+none": 6,
        "joint-risk/symbolic/small+checked": 1,
        "joint-risk/symbolic/large+none": 2,
        "joint-risk/symbolic/large+checked": 1,
    }
    runtime = R.Runtime(facts, {}, registry, scope="example/coupled-policy")
    policy = P.Policy("joint-route", candidates, {"cost": "min", "risk": "min"},
                      "joint-route", "1")
    controller = P.Controller(runtime, namespace="routing")
    preference = {"mode": "weighted", "weights": {"cost": 1, "risk": 2}}
    controller.configure(policy, preference=preference)
    first = controller.solve()
    P.verify_certificate(first)
    assert first["selected"] == "small+checked"
    assert set(first["frontier"]) == {"small+none", "small+checked"}
    counts = dict(calls)
    controller.reweight(preference={"mode": "weighted", "weights": {"cost": 4, "risk": 1}})
    reweighted = controller.solve()
    assert reweighted["selected"] == "small+none"
    assert dict(calls) == counts
    controller.reweight(preference=preference)
    runtime.update({"deny/small+checked": True})
    denied = controller.solve()
    P.verify_certificate(denied)
    assert denied["selected"] == "large+none"
    assert "large+none" in denied["frontier"]  # previously dominated, still retained
    assert calls["small+checked"] == counts["small+checked"] + 1
    assert all(calls[k] == counts[k] for k in candidates if k != "small+checked")
    live_calls = dict(calls)
    cold_audit = controller.audit_cold(denied)
    audit_calls = {key: calls[key] - live_calls[key] for key in calls}
    return {
        "domain": "joint model/checker routing with observed non-additive risk",
        "initial_selected": first["selected"], "initial_frontier": first["frontier"],
        "weight_only_selected": reweighted["selected"],
        "weight_only_new_candidate_callbacks": 0,
        "after_dominator_denied_selected": denied["selected"],
        "after_dominator_denied_frontier": denied["frontier"],
        "live_callbacks": live_calls, "cold_audit_callbacks": audit_calls, "cold_audit": cold_audit,
        "interaction": "checker reduces small-model risk by 5 and large-model risk by 1",
        "claim": "Exact finite four-candidate policy over supplied risk numbers, not measured model accuracy.",
    }


def benchmark(*, nodes=96, rounds=3000, repeats=5):
    """End-to-end local synthetic timings, including update or cold construction."""
    if nodes < 2 or rounds < 1 or repeats < 1:
        raise ValueError("nodes >= 2, rounds >= 1, repeats >= 1 required")
    registry = R.Registry()
    work_calls = Counter()
    work_times = Counter()

    def expensive(reader, params):
        started = time.perf_counter_ns()
        work_calls["leaf"] += 1
        value = reader.get(params["source"])
        result = value
        for step in range(rounds):
            result = (result * 1664525 + step + 1013904223) % 4294967291
        work_times["leaf_ns"] += time.perf_counter_ns() - started
        return result

    def total(reader, params):
        work_calls["aggregate"] += 1
        return sum(reader.get(f"derived/{i}") for i in range(nodes))

    registry.register("synthetic-work", "1", expensive)
    registry.register("aggregate", "1", total)
    definitions = {f"derived/{i}": R.Definition("synthetic-work", "1", {"source": f"input/{i}"})
                   for i in range(nodes)}
    definitions["total"] = R.Definition("aggregate", "1", {})
    cases = []
    for kind in ("sparse", "dense", "evidence_only"):
        inputs = {f"input/{i}": i for i in range(nodes)}
        start = time.perf_counter_ns()
        incremental = R.Runtime(inputs, definitions, registry, scope=f"benchmark/{kind}")
        incremental.demand("total")
        initial_ns = time.perf_counter_ns() - start
        samples = []
        for iteration in range(repeats):
            if kind == "sparse":
                updates = {f"input/{iteration % nodes}": nodes + iteration}
            elif kind == "dense":
                updates = {f"input/{i}": nodes * (iteration + 1) + i for i in range(nodes)}
            else:
                updates = {f"input/{iteration % nodes}": inputs[f"input/{iteration % nodes}"]}
            inputs.update(updates)
            before = dict(work_calls)
            before_work_ns = work_times["leaf_ns"]
            start = time.perf_counter_ns()
            incremental.update(updates)
            got = incremental.demand("total")
            incremental_ns = time.perf_counter_ns() - start
            incremental_calls = {k: work_calls[k] - before.get(k, 0) for k in work_calls}
            incremental_work_ns = work_times["leaf_ns"] - before_work_ns
            before = dict(work_calls)
            before_work_ns = work_times["leaf_ns"]
            start = time.perf_counter_ns()
            cold = R.Runtime(inputs, definitions, registry, scope=f"benchmark/{kind}")
            expected = cold.demand("total")
            cold_ns = time.perf_counter_ns() - start
            cold_calls = {k: work_calls[k] - before.get(k, 0) for k in work_calls}
            cold_work_ns = work_times["leaf_ns"] - before_work_ns
            if got.value_identity != expected.value_identity:
                raise AssertionError(f"cold/incremental mismatch in {kind}/{iteration}")
            samples.append({"iteration": iteration, "incremental_ns": incremental_ns,
                            "cold_ns": cold_ns, "incremental_callbacks": incremental_calls,
                            "cold_callbacks": cold_calls, "incremental_leaf_callback_ns": incremental_work_ns,
                            "cold_leaf_callback_ns": cold_work_ns})
        inc_med = statistics.median(x["incremental_ns"] for x in samples)
        cold_med = statistics.median(x["cold_ns"] for x in samples)
        cases.append({"kind": kind, "initial_build_ns": initial_ns,
                      "median_incremental_ns": inc_med, "median_cold_ns": cold_med,
                      "ratio_cold_to_incremental": cold_med / inc_med,
                      "samples": samples})
    return {"schema": "prlm.incremental.synthetic-benchmark.v1", "nodes": nodes,
            "rounds_per_leaf": rounds, "repeats": repeats, "cases": cases,
            "python": platform.python_version(), "platform": platform.platform(),
            "timing_scope": "update+demand versus cold construction+demand; same pure synthetic callbacks",
            "limitations": ["Synthetic integer arithmetic, not inference or production workload",
                            "Wall time is environment-dependent; no fixed CI timing threshold",
                            "Includes full snapshot construction and metadata work in measured operations",
                            "Source admission truth and callback purity are external assumptions"]}


def run_examples():
    results = {"retrieval": retrieval_scenario(), "release": release_scenario(),
               "coupled_policy": coupled_policy_scenario()}
    return {"schema": "prlm.incremental.examples.v1", "scenarios": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--nodes", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=3000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source_paths = [Path(__file__), Path(R.__file__), Path(__file__).with_name("incremental_policy.py")]
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    result = run_examples()
    if args.benchmark:
        result["benchmark"] = benchmark(nodes=args.nodes, rounds=args.rounds, repeats=args.repeats)
    if source_hashes != {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}:
        raise RuntimeError("source files changed during measurement; rerun against a stable revision")
    result["source_sha256"] = source_hashes
    text = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
