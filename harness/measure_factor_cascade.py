"""Reproduce the audited HF frontier through the shared factor graph.

No inference, new labels, or paid service is used. Counterfactual metric edits
only measure maintenance and explicitly lose the retained-data qualification.
Timing is a single-process diagnostic; primitive work and exact cold equality
are the portable acceptance evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import factor_cascade as B
import incremental_factor_policy as K
import incremental_policy as P
import incremental_runtime as R


ROOT = Path(__file__).resolve().parent.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normal_rows(rows, metrics, groups, *, original=False):
    if original:
        return sorted((tuple(P.rational(x) for x in r["values"]), tuple(r["choices"]), r["equivalent_count"])
                      for r in rows)
    return sorted((tuple(P.rational(r["values"][m]) for m in metrics),
                   tuple(r["assignment"][g] for g in groups), r["equivalent_count"]) for r in rows)


def summary(result):
    value = result["optimizer"]["root"]["value"]
    return {"status": value["status"], "selected": value["selected"],
            "frontier_size": value["frontier_size"], "eligible_vectors": value["eligible_vectors"],
            "complete": value["complete"], "recorded_DEV_table": result["claim"]["recorded_DEV_table"],
            "matching_frozen_query_parameters": result["matching_frozen_query_parameters"],
            "archived_selection_agrees": result["archived_selection_agrees"]}


def run(directory):
    directory = Path(directory)
    original = json.loads((directory / "DOMAIN.json").read_text())
    certificate = json.loads((directory / "CERTIFICATE.json").read_text())
    metrics, groups = original["metrics"], [g["id"] for g in original["groups"]]
    expected = normal_rows(certificate["frontier"], metrics, groups, original=True)
    runtime = R.Runtime({}, {}, B.install(R.Registry()))
    bridge = B.Cascade(runtime, "hf-cascade")
    start = time.perf_counter()
    bridge.configure(directory)
    import_seconds = time.perf_counter() - start
    runtime.reset_stats()
    start = time.perf_counter()
    baseline = bridge.solve()
    initial_seconds = time.perf_counter() - start
    initial_stats = runtime.stats
    actual = normal_rows(baseline["optimizer"]["frontier"]["value"]["rows"], metrics, groups)
    assert actual == expected, "Shared factor frontier differs from the original independent certificate"
    assert baseline["archived_selection_agrees"] is True
    bridge.audit_cold(baseline)
    queries = {}
    for name in B.F.C.QUERY_IDS:
        runtime.reset_stats()
        start = time.perf_counter()
        bridge.select_query(name)
        result = bridge.solve()
        elapsed = time.perf_counter() - start
        assert result["archived_selection_agrees"] is True
        assert runtime.stats["operator_work"].get("factor_pair_visits", 0) == 0
        assert set(runtime.stats["by_node"]) <= {bridge.policy.root_key}
        queries[name] = {**summary(result), "update_and_solve_seconds": elapsed, "stats": runtime.stats}
    bridge.select_query(B.F.C.QUERY_IDS[0])
    bridge.solve()
    edits = []
    for index in sorted({0, len(groups) // 2, len(groups) - 1}):
        name = groups[index]
        source = runtime.demand(bridge.policy.factor_key(name)).value
        changed = R.clone(source)
        strong = next(r for r in changed["rows"] if r["assignment"][name] == "strong_only")
        strong["metrics"]["generated_tokens"] = P.encoded(P.rational(strong["metrics"]["generated_tokens"]) + 1)
        runtime.reset_stats()
        start = time.perf_counter()
        bridge.policy.update_factor(name, changed)
        warm = bridge.solve()
        warm_seconds, warm_stats = time.perf_counter() - start, runtime.stats
        assert warm["claim"]["recorded_DEV_table"] is False
        start = time.perf_counter()
        cold_runtime = runtime.cold_runtime()
        cold = B.Cascade(cold_runtime, bridge.namespace).solve()
        cold_seconds = time.perf_counter() - start
        assert R.canonical(warm) == R.canonical(cold), "Factor edit differs from cold interpretation"
        tree_nodes = set(bridge.policy.node_key(p) for p in bridge.policy.topology())
        warm_tree = set(warm_stats["by_node"]) & tree_nodes
        cold_tree = set(cold_runtime.stats["by_node"]) & tree_nodes
        assert warm_tree < cold_tree, "Factor edit failed to reuse an unaffected subtree"
        edits.append({"factor": name, "position": index, "change": "strong_only generated_tokens + 1 (hypothetical)",
                      "warm_seconds": warm_seconds, "cold_seconds_including_restore": cold_seconds,
                      "warm_tree_evaluations": len(warm_tree), "cold_tree_evaluations": len(cold_tree),
                      "warm_stats": warm_stats, "cold_stats": cold_runtime.stats,
                      "canonical_cold_equality": True, "recorded_data_qualification_withdrawn": True})
        bridge.policy.update_factor(name, source)
        assert bridge.solve()["archived_selection_agrees"] is True
    # Both modes start at the same recorded graph. We deliberately cap only the
    # root join, whose children are complete, so the changed budget has exactly
    # one cursor to resume. A smaller budget first discards the old full result.
    resumes = {}
    for checked in (True, False):
        clone = R.Runtime.restore(runtime.export(), B.install(R.Registry(), verify_repairs=checked))
        view = B.Cascade(clone, bridge.namespace)
        view.solve()
        view.policy.set_budget("r", 16)
        partial = view.solve()
        assert not partial["optimizer"]["claim"]["complete"]
        assert not partial["claim"]["infeasible_established"]
        clone.reset_stats()
        start = time.perf_counter()
        view.policy.advance(16, path="r")
        resumed = view.solve()
        elapsed, stats = time.perf_counter() - start, clone.stats
        view.audit_cold(resumed)
        node = resumed["optimizer"]["frontier"]["value"]
        assert node["processed_pairs"] == 32
        work = stats["operator_work"]
        assert work.get("factor_repair_pair_visits") == 16
        assert work.get("factor_pairs_reused") == 16
        assert work.get("factor_reference_pair_visits", 0) == (32 if checked else 0)
        resumes["checked" if checked else "trusted_versioned_derivative"] = {
            "processed_pairs": node["processed_pairs"], "total_pairs": node["total_pairs"],
            "complete": node["complete"], "seconds": elapsed, "stats": stats,
            "canonical_cold_equality": True,
            "reference_check_is_additional_work": checked}
    binding = runtime.demand(bridge.binding_key).value
    sources = {"harness/" + Path(m.__file__).name: sha(m.__file__) for m in (B, K, P, R, B.F, B.A)}
    sources["harness/measure_factor_cascade.py"] = sha(__file__)
    return {"schema": "prlm.factor-cascade-review.v1", "generated_at": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "platform": platform.platform(), "source_hashes": sources,
            "import": binding["import"], "domain_configurations": certificate["domain_configurations"],
            "variables": len(groups), "options_per_variable": [len(g["options"]) for g in original["groups"]],
            "original_prefix_expansions": certificate["total_expansions"],
            "frontier_vectors": len(actual), "all_vectors_witnesses_and_tie_counts_match": True,
            "cold_baseline_equality": True, "audited_import_seconds": import_seconds,
            "initial_solve_seconds": initial_seconds, "initial_stats": initial_stats,
            "frozen_queries": queries, "counterfactual_edits": edits, "within_join_resume": resumes,
            "scope": {"data": "Retained audited DEV counts; frozen TEST reports are unchanged.",
                      "new_model_calls": 0, "new_labels": 0, "paid_jobs": 0,
                      "timing": "One diagnostic process; warm code/OS caches; semantic cold includes restore. No production speedup estimate.",
                      "generalization": "Exactness over the declared finite factorization; no future accuracy or universal optimality guarantee.",
                      "complexity": "Separator and Pareto frontier sizes may grow exponentially; Runtime still copies/hashes whole state.",
                      "derivative": "Default checked repair includes reference recomputation. Trusted mode is explicitly identified and cold-checked here."}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "out/value/math-gpu-cascade")
    parser.add_argument("--output", type=Path, default=ROOT / "results/joint-decision/factor-cascade-review.json")
    args = parser.parse_args()
    report = run(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "frontier_vectors": report["frontier_vectors"],
                      "all_vectors_witnesses_and_tie_counts_match": True,
                      "initial_work": report["initial_stats"]["operator_work"],
                      "edit_tree_evaluations": [[r["warm_tree_evaluations"], r["cold_tree_evaluations"]]
                                                for r in report["counterfactual_edits"]]}, indent=2))


if __name__ == "__main__":
    main()
