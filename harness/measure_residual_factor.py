"""Measure checked AST specialization on retained HF data and coupled graphs.

No inference, new labels, provider calls, or paid work. The original artifact
auditor checks the frozen archive; optimization uses its DEV aggregates only.
Counterfactual source corrections are explicitly hypothetical. Each recorded
measurement separates construction, independent certificate verification, cold
reconstruction and Runtime work counters rather than equating them.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import platform
import time

import frozen_cascade as H
import incremental_policy as P
import incremental_runtime as R
import pareto_policy as A
import residual_examples as E
import residual_factor_compiler as C
import residual_search as S
import residual_specialization as Z
import structural_oracles as O


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "prlm.structural-specialization-measurements.v1"
SOURCES = ["residual_factor_compiler.py", "residual_specialization.py", "residual_search.py",
           "residual_bounds.py", "incremental_factor_policy.py", "factor_certificate.py",
           "incremental_runtime.py", "incremental_policy.py", "pareto_policy.py",
           "residual_examples.py", "structural_oracles.py", "measure_residual_factor.py"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected(certificate):
    row = certificate["selected"]
    return None if row is None else {"id": row["id"], "assignment": row["assignment"],
                                    "metrics": row["result"]["metrics"]}


def setup(problem, facts, preference):
    runtime = R.Runtime(facts, {}, S.register(R.Registry()), scope="structural-measurement")
    search = S.ResidualSearch(runtime, "decision")
    search.configure(problem, preference)
    view = Z.SpecializedSearch(search)
    started = time.perf_counter()
    configured = view.configure()
    seconds = time.perf_counter() - started
    assert configured["specialized"], configured
    return runtime, search, view, {"seconds": seconds, **configured}


def measure(view, *, operation=None, cold=True):
    runtime = view.runtime
    runtime.reset_stats()
    start = time.perf_counter()
    certificate = view.solve() if operation is None else operation()
    seconds, stats = time.perf_counter() - start, runtime.stats
    start = time.perf_counter()
    audit = Z.verify_certificate(certificate)
    verification_seconds = time.perf_counter() - start
    replay = None
    if cold:
        start = time.perf_counter()
        restored = runtime.cold_runtime()
        fresh = Z.SpecializedSearch(S.ResidualSearch(restored, view.search.namespace)).solve()
        cold_seconds = time.perf_counter() - start
        assert R.canonical(certificate) == R.canonical(fresh), "warm/cold specialization mismatch"
        replay = {"seconds_including_restore": cold_seconds, "stats": restored.stats, "canonical_equality": True}
    return {"construction_seconds": seconds, "stats": stats,
            "certificate_verification_seconds": verification_seconds, "independent_certificate_check": audit,
            "cold": replay, "selected": selected(certificate), "claim": certificate["claim"],
            "public_frontier_vectors": len(certificate["frontier"]),
            "internal_frontier_rows": certificate["internal_frontier_rows"],
            "total_candidates": certificate["total_candidates"],
            "certificate_sha256": certificate["certificate_sha256"],
            "certificate_serialized_bytes": len(R.canonical(certificate).encode())}, certificate


def native_program(domain):
    metrics = domain["metrics"]
    factors, facts, keys = {}, {}, {}
    expressions = {metric: [] for metric in metrics}
    for gi, group in enumerate(domain["groups"]):
        name = group["id"]
        factors[name] = [option["id"] for option in group["options"]]
        local = {metric: [] for metric in metrics}
        for oi, option in enumerate(group["options"]):
            for metric, value in zip(metrics, option["values"]):
                key = f"hf-native/{gi}/{oi}/{metric}"
                facts[key] = value
                keys[(name, option["id"], metric)] = key
                local[metric].append(["read", key])
        for metric in metrics:
            expressions[metric].append(["at", name, local[metric]])
    program = {"metrics": {metric: O.sum_expression(parts) for metric, parts in expressions.items()},
               "constraints": []}
    return S.Problem("audited-frozen-dev-native-vector", factors, {m: "min" for m in metrics}, program), facts, keys


def native_rows(certificate, metric_order, group_order):
    plan = C.Plan.from_record(certificate["plan"])
    result = []
    for row in certificate["factor"]["frontier"]["value"]["rows"]:
        assignment = plan.decode_assignment(row["assignment"])
        result.append((tuple(P.rational(row["values"][m]) for m in metric_order),
                       tuple(assignment[g] for g in group_order), row["equivalent_count"]))
    return sorted(result)


def original_rows(certificate):
    return sorted((tuple(P.rational(v) for v in row["values"]), tuple(row["choices"]), row["equivalent_count"])
                  for row in certificate["frontier"])


def hf_measurement(directory):
    directory = Path(directory)
    print("Auditing original frozen HF archive", flush=True)
    start = time.perf_counter()
    admitted = H.FrozenCascade(directory, "match-strong-calibration")
    import_seconds = time.perf_counter() - start
    domain = json.loads((directory / "DOMAIN.json").read_bytes())
    original = json.loads((directory / "CERTIFICATE.json").read_bytes())
    frozen = json.loads((directory / "SELECTION.json").read_bytes())
    problem, facts, provenance = E.load_hf_dev(directory)
    runtime, search, view, compilation = setup(problem, facts,
        {"mode": "weighted", "weights": {"dev_lex_score": 1}})
    print("Solving the unchanged scalar DEV expression program", flush=True)
    scalar, certificate = measure(view)
    assert scalar["claim"]["canonical_selection_exact"]
    assert scalar["total_candidates"] == 114415582592
    assert scalar["selected"]["metrics"] == {"dev_lex_score": provenance["strong_DEV_score"]}
    assert set(scalar["selected"]["assignment"].values()) == {"strong_only"}
    assert scalar["stats"]["operator_work"]["factor_pair_visits"] < 50000
    scalar["compilation"] = compilation
    scalar["original_program_sha256"] = P.digest(problem.to_record())
    scalar["selected_DEV_counts"] = provenance["strong_DEV"]
    scalar["matches_frozen_query_assignment"] = scalar["selected"]["assignment"] == frozen["queries"]["match-strong-calibration"]["route"]
    assert scalar["matches_frozen_query_assignment"]

    native, facts, keys = native_program(domain)
    preference = {"mode": "lexicographic", "order": domain["metrics"]}
    runtime, search, view, compilation = setup(native, facts, preference)
    print("Checking every native HF vector, witness and tie count", flush=True)
    complete, certificate = measure(view)
    expected = original_rows(original)
    groups = [g["id"] for g in domain["groups"]]
    assert native_rows(certificate, domain["metrics"], groups) == expected
    assert len(certificate["frontier"]) == len(expected) == 418
    assert complete["stats"]["operator_work"]["factor_pair_visits"] < 50000
    complete["compilation"] = compilation
    complete["all_original_vectors_witnesses_and_tie_counts_match"] = True
    complete["original_prefix_expansions"] = original["total_expansions"]

    print("Checking selection-only reuse", flush=True)
    def reweight():
        search.reweight({"mode": "weighted", "weights": {"errors": 1}})
        return view.solve()
    changed_preference, _ = measure(view, operation=reweight)
    assert changed_preference["stats"]["operator_work"].get("factor_pair_visits", 0) == 0
    assert changed_preference["stats"]["operator_work"].get("residual.factor_rows", 0) == 0
    search.reweight(preference)
    view.solve()

    edits = []
    for gi in (0, len(groups) // 2, len(groups) - 1):
        group = groups[gi]
        key = keys[(group, "strong_only", "generated_tokens")]
        value = facts[key]
        modified = R.clone(domain)
        option = next(o for o in modified["groups"][gi]["options"] if o["id"] == "strong_only")
        option["values"][0] += 1
        reference = A.solve(modified)
        print("Checking sparse source correction for " + group, flush=True)
        def correction():
            search.update_sources({key: value + 1})
            return view.solve()
        report, corrected = measure(view, operation=correction)
        assert native_rows(corrected, domain["metrics"], groups) == original_rows(reference)
        tree = {view.factor_policy.node_key(path) for path in view.factor_policy.topology()}
        warm_nodes = set(report["stats"]["by_node"]) & tree
        cold_nodes = set(report["cold"]["stats"]["by_node"]) & tree
        assert warm_nodes < cold_nodes
        report.update(group=group, source_key=key, hypothetical_change="one retained token count + 1",
                      warm_tree_nodes=len(warm_nodes), cold_tree_nodes=len(cold_nodes),
                      independent_sequential_frontier_agrees=True,
                      recorded_data_qualification=False)
        edits.append(report)
        search.update_sources({key: value})
        view.solve()

    print("Checking bounded join continuation", flush=True)
    view.factor_policy.set_budget("r", 16)
    partial = view.solve()
    assert not partial["claim"]["frontier_values_complete"]
    resumed, continuation = measure(view, operation=lambda: view.advance(16))
    root_table = continuation["factor"]["frontier"]["value"]
    assert root_table["processed_pairs"] == 32
    assert not continuation["claim"]["selected_value_exact"]
    resumed["processed_pairs"] = root_table["processed_pairs"]
    resumed["total_pairs"] = root_table["total_pairs"]
    admitted.verify_current()
    return {"audited_import": admitted.identity, "audited_import_seconds": import_seconds,
            "immutable_input_sha256": {name: sha(directory / name) for name in
                ("MANIFEST.json", "DOMAIN.json", "CONTRACT.json", "CERTIFICATE.json", "SELECTION.json")},
            "scalar_program": scalar, "native_frontier": complete,
            "preference_only": changed_preference, "source_corrections": edits, "bounded_continuation": resumed}


def coupled_measurement(rows, columns, *, rename=False):
    data, layers = O.grid_fixture(rows, columns)
    if rename:
        names = list(data.factors)
        # A deterministic permutation makes the syntactic order differ from
        # the natural graph order. The independently declared layers survive.
        permutation = list(range(len(names)))[::2] + list(range(len(names)))[1::2]
        mapping = {name: "renamed-" + str(i).zfill(3) for name, i in zip(names, permutation)}
        data.factors = {mapping[name]: values for name, values in data.factors.items()}
        for term in data.terms:
            term["scope"] = [mapping[name] for name in term["scope"]]
        layers = [[mapping[name] for name in layer] for layer in layers]
    problem = S.Problem("signed-coupled-grid", data.factors, data.metrics, data.program())
    preference = {"mode": "weighted", "weights": {"cost": 1}}
    runtime, search, view, compilation = setup(problem, data.facts, preference)
    print(f"Checking signed coupled graph {rows}x{columns} renamed={rename}", flush=True)
    baseline, certificate = measure(view)
    expected = O.layered_minimum(data, layers)
    assert selected(certificate) == expected
    assert baseline["claim"]["canonical_selection_exact"]
    if not rename:
        assert baseline["stats"]["operator_work"]["factor_pair_visits"] < 50000
    corrected_facts = R.clone(data.facts)
    source = next(iter(data.terms[len(data.terms) // 2]["cells"].values()))["cost"]
    corrected_facts[source] += 3
    def correction():
        search.update_sources({source: corrected_facts[source]})
        return view.solve()
    corrected, certificate = measure(view, operation=correction)
    assert selected(certificate) == O.layered_minimum(data, layers, facts=corrected_facts)
    tree = {view.factor_policy.node_key(path) for path in view.factor_policy.topology()}
    corrected["warm_tree_nodes"] = len(set(corrected["stats"]["by_node"]) & tree)
    corrected["cold_tree_nodes"] = len(set(corrected["cold"]["stats"]["by_node"]) & tree)
    return {"rows": rows, "columns": columns, "renamed": rename, "compilation": compilation,
            "oracle": "independent adjacent-column dynamic program on raw signed interaction tables",
            "baseline": baseline, "source_correction": corrected,
            "source_correction_key": source, "declared_fixture_not_empirical_data": True}


def run(directory):
    source_paths = {"harness/" + name: ROOT / "harness" / name for name in SOURCES}
    before = {name: sha(path) for name, path in source_paths.items()}
    started = time.perf_counter()
    report = {"schema": SCHEMA, "generated_at": datetime.now(timezone.utc).isoformat(),
              "python": platform.python_version(), "platform": platform.platform(),
              "source_sha256": before,
              "hf": hf_measurement(directory),
              "coupled_graphs": [coupled_measurement(1, 40), coupled_measurement(3, 8),
                                 coupled_measurement(1, 10, rename=True)],
              "scope": {
                  "solver": "Automatic checked decomposition of the original AST; no supplied factor tables accepted as its derivation.",
                  "empirical": "Frozen DEV aggregates determine HF selection. The archive integrity auditor may inspect retained TEST evidence; no TEST result is used to choose the policy.",
                  "counterfactual": "Source corrections are hypothetical and do not acquire recorded-observation qualification.",
                  "work": "Runtime primitive counters plus observed wall times. Checked derivatives include reference work. Copying, hashing, compilation and validation are separately material costs.",
                  "generalization": "Exact finite-model results, not new model quality or a universal complexity claim.",
                  "new_model_calls": 0, "new_labels": 0, "paid_jobs": 0}}
    assert before == {name: sha(path) for name, path in source_paths.items()}, "source changed during measurement"
    report["total_seconds"] = time.perf_counter() - started
    report["source_stable"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "out/value/math-gpu-cascade")
    parser.add_argument("--output", type=Path, default=ROOT / "results/structural-search/measurements.json")
    args = parser.parse_args()
    report = run(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "HF_scalar": report["hf"]["scalar_program"]["selected"],
                      "HF_native_frontier": report["hf"]["native_frontier"]["public_frontier_vectors"],
                      "HF_work": report["hf"]["scalar_program"]["stats"]["operator_work"],
                      "coupled_graphs": [{"shape": [x["rows"], x["columns"]],
                           "pairs": x["baseline"]["stats"]["operator_work"].get("factor_pair_visits", 0)}
                          for x in report["coupled_graphs"]],
                      "source_stable": report["source_stable"], "total_seconds": report["total_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
