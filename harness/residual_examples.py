"""Measured residual-search examples and a DEV-only frozen HF table lowering.

No model, provider, or test-outcome loader is used. Synthetic examples have
independent finite arithmetic oracles; the 40-bit case has a direct nonnegative
polynomial argument. HF route counts remain premises from the archived DEV
table. The general search may stop partially: its work and wall budgets never
convert missing alternatives into an optimum claim.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import time

import incremental_policy as P
from incremental_runtime import Registry, Runtime, canonical
import residual_bounds as B
import residual_search as S


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "prlm.residual-examples.v1"
HF_METRICS = ("generated_tokens", "errors", "abstentions")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _sum(expressions):
    return ["lit", 0] if not expressions else expressions[0] if len(expressions) == 1 else ["add", *expressions]


def _new(problem, facts=None, preference=None):
    runtime = Runtime(facts or {}, {}, S.register(Registry()), scope="residual-examples")
    search = S.ResidualSearch(runtime)
    search.configure(problem, preference or {"mode": "weighted", "weights": {m: 1 for m in problem.metrics}})
    return search


def _stats_delta(before, after):
    return {key: ({name: value - before[key].get(name, 0) for name, value in after[key].items()
                   if value != before[key].get(name, 0)} if type(after[key]) is dict else after[key] - before[key])
            for key in after}


def _summary(certificate):
    row = next((r for r in certificate["rows"] if r["id"] == certificate["selected"]), None)
    return {**{key: certificate[key] for key in (
        "total_candidates", "evaluated_candidates", "unresolved_candidates", "covered_candidates",
        "excluded_candidates", "frontier_complete", "enumeration_exhausted", "selected_value_exact",
        "canonical_selection_exact", "finite_domain_infeasible_established", "objective_bounds", "progress")},
        "selected": certificate["selected"], "assignment": None if row is None else row["candidate"],
        "metrics": None if row is None else row["result"]["metrics"],
        "certificate_sha256": certificate["certificate_sha256"]}


def _capture(search, operation, *, cold=True):
    before = search.runtime.stats
    started = time.perf_counter()
    certificate = operation()
    elapsed = time.perf_counter() - started
    after = search.runtime.stats
    audit_started = time.perf_counter()
    audit = search.audit_cold(certificate) if cold else S.verify_certificate(certificate)
    return {"summary": _summary(certificate), "operation_wall_seconds": elapsed,
            "runtime_stats_delta": _stats_delta(before, after), "audit": audit,
            "audit_wall_seconds": time.perf_counter() - audit_started, "certificate": certificate,
            "measurement_scope": "Runtime counters and observed local wall time. Copying, hashing, cut traversal and verification are not claimed O(delta)."}


def finite_oracle(factors, metrics, evaluate, preference, *, cap=10000):
    """Independent complete arithmetic enumeration; never used as a bound."""
    names = sorted(factors)
    count = 1
    for name in names:
        count *= len(factors[name])
    _require(count <= cap, "independent enumeration cap exceeded")
    order = sorted(metrics)
    rows = []
    width = len(str(count - 1))
    for index, values in enumerate(itertools.product(*(factors[name] for name in names))):
        assignment = dict(zip(names, values))
        result = evaluate(assignment)
        if result is None:
            continue
        vector = tuple(Fraction(result[name]) * (1 if metrics[name] == "min" else -1) for name in order)
        rows.append({"id": "c" + str(index).zfill(width), "assignment": assignment,
                     "metrics": result, "vector": vector})
    frontier = [r for r in rows if not any(
        all(a <= b for a, b in zip(other["vector"], r["vector"])) and other["vector"] != r["vector"]
        for other in rows)]
    def key(row):
        coordinates = dict(zip(order, row["vector"]))
        if preference["mode"] == "weighted":
            weights = {name: P.rational(preference["weights"].get(name, 0)) for name in metrics}
            return (sum((weights[name] * coordinates[name] for name in metrics), Fraction(0)), *row["vector"], row["id"])
        return (*[coordinates[name] for name in preference["order"]], row["id"])
    selected = min(frontier, key=key) if frontier else None
    return {"enumerated_candidates": count, "eligible_candidates": len(rows),
            "frontier": sorted(r["id"] for r in frontier),
            "selected": None if selected is None else selected["id"],
            "assignment": None if selected is None else selected["assignment"],
            "metrics": None if selected is None else selected["metrics"]}


def _match_oracle(certificate, oracle):
    _require(certificate["frontier_complete"], "example did not close its finite frontier")
    _require(certificate["frontier"] == oracle["frontier"] and certificate["selected"] == oracle["selected"],
             "retained search differs from independent finite enumeration")
    return True


def trillion_example(bits=40):
    _require(type(bits) is int and bits >= 2, "at least two binary factors required")
    factors = {f"b{i:02}": [0, 1] for i in range(bits)}
    names = list(factors)
    expression = ["add", *[["var", name] for name in names],
                  ["mul", ["var", names[0]], ["var", names[-1]]]]
    problem = S.Problem("coupled-binary-design", factors, {"cost": "min"},
                        {"metrics": {"cost": expression}, "constraints": []})
    search = _new(problem)
    run = _capture(search, lambda: search.advance(bits + 2))
    _require(run["summary"]["metrics"] == {"cost": 0}
             and run["summary"]["evaluated_candidates"] == 1
             and run["summary"]["frontier_complete"], "nonnegative polynomial did not close")
    return {"name": "coupled_binary_design", "bits": bits, "run": run,
            "oracle": {"kind": "direct_integer_argument", "minimum": 0,
                       "reason": "All bits and the product are nonnegative; every nonzero bit assignment has sum at least one; only all-zero has cost zero.",
                       "full_domain_enumerated": False},
            "nonseparable_term": [names[0], names[-1]], "model_calls": 0}


def context_route_example():
    factors = {"context": ["summary", "full"], "route": ["fast", "careful"]}
    context_cost = ["at", "context", [["lit", 1], ["lit", 4]]]
    route_cost = ["at", "route", [["lit", 0], ["read", "careful-cost"]]]
    full = ["eq", ["at", "context", [["lit", 0], ["lit", 1]]], ["lit", 1]]
    careful = ["eq", ["at", "route", [["lit", 0], ["lit", 1]]], ["lit", 1]]
    program = {"metrics": {"cost": ["add", context_cost, route_cost]}, "constraints": [
        ["or", full, careful], ["eq", ["at", "context", [["lit", 1], ["read", "permit-full"]]], ["lit", 1]]]}
    facts = {"careful-cost": 100, "permit-full": 1}
    preference = {"mode": "weighted", "weights": {"cost": 1}}
    search = _new(S.Problem("joint-context-route", factors, {"cost": "min"}, program), facts, preference)
    def oracle():
        def evaluate(a):
            if a["context"] == "full" and facts["permit-full"] != 1:
                return None
            if a["context"] == "summary" and a["route"] == "fast":
                return None
            return {"cost": (1 if a["context"] == "summary" else 4)
                    + (facts["careful-cost"] if a["route"] == "careful" else 0)}
        return finite_oracle(factors, {"cost": "min"}, evaluate, preference)
    phases = []
    for name, updates, work in (("initial", {}, 10), ("permission-revoked", {"permit-full": 0}, 10),
                                 ("cost-corrected", {"careful-cost": 20}, 0),
                                 ("permission-restored", {"permit-full": 1}, 10)):
        facts.update(updates)
        def operation(updates=updates, work=work):
            if updates:
                search.update_sources(updates)
            return search.advance(work)
        run = _capture(search, operation)
        expected = oracle()
        _match_oracle(run["certificate"], expected)
        phases.append({"name": name, "updates": updates, "run": run, "oracle": expected})
    return {"name": "context_and_route", "phases": phases, "independent_context_first_cost": 101,
            "joint_initial_cost": 4, "scope": "Synthetic declared costs and guards; joint search, not measured model accuracy."}


def reweight_example():
    factors = {"route": ["a", "b", "c"]}
    facts = {"cost/a": 1, "cost/b": 2, "cost/c": 3}
    program = {"metrics": {"cost": ["at", "route", [["read", "cost/" + name] for name in factors["route"]]],
                           "quality": ["at", "route", [["lit", 1], ["lit", 2], ["lit", 3]]]}, "constraints": []}
    directions = {"cost": "min", "quality": "max"}
    search = _new(S.Problem("route-tradeoff", factors, directions, program), facts,
                  {"mode": "weighted", "weights": {"cost": 1}})
    phases = []
    for name, weights, updates in (("cost-first", {"cost": 1}, {}),
                                  ("quality-first", {"quality": 1}, {}),
                                  ("cost-correction", {"cost": 1}, {"cost/b": -5})):
        facts.update(updates)
        preference = {"mode": "weighted", "weights": weights}
        def operation():
            if updates:
                search.update_sources(updates)
            search.reweight(preference)
            return search.advance(10)
        run = _capture(search, operation)
        oracle = finite_oracle(factors, directions, lambda a: {
            "cost": facts["cost/" + a["route"]], "quality": {"a": 1, "b": 2, "c": 3}[a["route"]]}, preference)
        _match_oracle(run["certificate"], oracle)
        phases.append({"name": name, "run": run, "oracle": oracle})
    _require(phases[1]["run"]["runtime_stats_delta"]["evaluator_calls"] == 0,
             "preference-only edit unexpectedly evaluated a point or bound")
    return {"name": "reweight_and_source_correction", "phases": phases}


def opaque_example():
    factors = {"a": [0, 1, 2], "b": [0, 1, 2]}
    values = [9, -4, 6, 2, 20, -9, 12, 0, 5]
    registry = S.register(Registry())
    def evaluate(reader, params):
        a = reader.get(params["candidate_key"])
        table = reader.get("opaque-costs")
        reader.record_work("examples.opaque_points")
        return {"status": "eligible", "metrics": {"cost": table[3 * a["a"] + a["b"]]}, "reasons": []}
    registry.register("examples.opaque-cost", "1", evaluate)
    search = S.ResidualSearch(Runtime({"opaque-costs": values}, {}, registry, scope="residual-examples"))
    preference = {"mode": "weighted", "weights": {"cost": 1}}
    search.configure(S.Problem("opaque-cost-table", factors, {"cost": "min"},
                               evaluator_op="examples.opaque-cost", evaluator_version="1"), preference)
    partial = _capture(search, lambda: search.advance(5))
    complete = _capture(search, lambda: search.advance(20))
    oracle = finite_oracle(factors, {"cost": "min"}, lambda a: {"cost": values[3 * a["a"] + a["b"]]}, preference)
    _match_oracle(complete["certificate"], oracle)
    _require(complete["summary"]["evaluated_candidates"] == 9
             and not partial["summary"]["frontier_complete"], "opaque fallback lost coverage")
    return {"name": "opaque_interaction_fallback", "partial": partial, "complete": complete, "oracle": oracle,
            "scope": "Arbitrary admitted point evaluation; no asserted lower-bound callback and no pruning claim."}


def load_hf_dev(bundle):
    """Lower only hash-bound frozen DEV aggregates, never TEST outcomes.

    The exact match-strong calibration query permits errors <= E and abstentions
    <= A. For nonnegative integer counts, tokens*(E+1)*(A+1) + errors*(A+1)
    + abstentions has exactly its lexicographic order on feasible assignments.
    """
    bundle = Path(bundle)
    paths = {name: bundle / name for name in ("MANIFEST.json", "DOMAIN.json", "CONTRACT.json")}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    manifest, domain, contract = (json.loads(raw[name]) for name in ("MANIFEST.json", "DOMAIN.json", "CONTRACT.json"))
    for name in ("DOMAIN.json", "CONTRACT.json"):
        _require(manifest["outputs"][name] == _sha(raw[name]), "frozen HF input digest mismatch")
    _require(domain["schema"] == "prlm.pareto-policy.v1" and domain["composition"] == "independent_sum"
             and domain["metrics"] == list(HF_METRICS) and domain["context"]["split"] == "DEV",
             "unsupported frozen DEV domain")
    _require(domain["context"]["contract_sha256"] == _sha(raw["CONTRACT.json"]), "domain contract binding differs")
    dev = contract["split_ids"]["DEV"]
    _require(type(dev) is list and len(dev) == len(set(dev)) and bool(dev), "unique DEV population required")
    population_hash = _sha(json.dumps(sorted(dev), separators=(",", ":")).encode())
    _require(population_hash == domain["context"]["population_sha256"] == contract["split_sha256"]["DEV"],
             "DEV population digest differs")
    metadata = {f"math500:{r['index']}:{r['unique_id']}": r for r in contract["metadata"]}
    _require(all(pid in metadata and type(metadata[pid]["index"]) is int and metadata[pid]["index"] % 2 == 0 for pid in dev),
             "DEV table includes an odd or undeclared question")
    _require(set(dev) == {pid for pid, row in metadata.items() if row["index"] % 2 == 0}, "DEV population is incomplete")
    family = {row["policy_id"]: row for row in contract["family"]}
    _require(len(family) == len(contract["family"]) and "strong_only" in family,
             "frozen route family is missing or duplicated")
    _require(P.digest(contract["family"]) == contract["family_sha256"], "route family identity differs")
    groups, populations, tables = {}, set(), {}
    strong = dict.fromkeys(HF_METRICS, 0)
    for group in domain["groups"]:
        name = group["id"]
        _require(name not in groups and type(name) is str and bool(name), "duplicate or invalid subject")
        options = group["options"]
        _require(len(options) == len(family) and {o["id"] for o in options} == set(family), "route family coverage differs")
        population = set(options[0]["payload"]["population_ids"])
        _require(population and population <= set(dev) and not population & populations, "invalid subject population")
        _require(all(metadata[pid]["subject"] == name for pid in population), "public subject assignment differs")
        populations |= population
        groups[name] = [o["id"] for o in options]
        tables[name] = {}
        for option in options:
            payload, values = option["payload"], option["values"]
            _require(payload["population_ids"] and len(payload["population_ids"]) == len(population)
                     and set(payload["population_ids"]) == population, "route population differs")
            _require(canonical(payload["policy"]) == canonical(family[option["id"]]), "route policy differs from contract")
            _require(type(values) is list and len(values) == 3 and all(type(x) is int and x >= 0 for x in values),
                     "nonnegative integer DEV counts required")
            _require(values[1] + values[2] <= len(population), "errors and abstentions exceed population")
            _require(all(type(payload[k]) is int and payload[k] >= 0 for k in ("small_model_tokens", "strong_model_tokens"))
                     and values[0] == payload["small_model_tokens"] + payload["strong_model_tokens"],
                     "model token charges do not sum to total")
            tables[name][option["id"]] = dict(zip(HF_METRICS, values))
            if option["id"] == "strong_only":
                for metric, value in zip(HF_METRICS, values):
                    strong[metric] += value
    _require(populations == set(dev), "subjects do not cover DEV")
    e, a = strong["errors"], strong["abstentions"]
    weights = {"generated_tokens": (e + 1) * (a + 1), "errors": a + 1, "abstentions": 1}
    facts, terms = {}, {metric: [] for metric in ("errors", "abstentions", "dev_lex_score")}
    for gi, name in enumerate(sorted(groups)):
        per_metric = {metric: [] for metric in terms}
        for oi, option in enumerate(groups[name]):
            values = tables[name][option]
            values = {**values, "dev_lex_score": sum(weights[m] * values[m] for m in HF_METRICS)}
            for metric in terms:
                key = f"hf-dev/{gi}/{oi}/{metric}"
                facts[key] = values[metric]
                per_metric[metric].append(["read", key])
        for metric in terms:
            terms[metric].append(["at", name, per_metric[metric]])
    expressions = {metric: _sum(parts) for metric, parts in terms.items()}
    program = {"metrics": {"dev_lex_score": expressions["dev_lex_score"]}, "constraints": [
        ["le", expressions["errors"], ["lit", e]], ["le", expressions["abstentions"], ["lit", a]]]}
    problem = S.Problem("frozen-hf-dev-match-strong", groups, {"dev_lex_score": "min"}, program)
    strong_box = {name: [choices.index("strong_only"), choices.index("strong_only") + 1] for name, choices in groups.items()}
    check = B.point_outcome(program, groups, strong_box, facts.__getitem__)
    strong_score = sum(weights[m] * strong[m] for m in HF_METRICS)
    _require(check == {"status": "eligible", "metrics": {"dev_lex_score": strong_score}, "reasons": []},
             "lowering differs at the known feasible DEV reference")
    return problem, facts, {"input_sha256": {name: _sha(value) for name, value in raw.items()},
        "population_sha256": population_hash, "development_questions": len(dev),
        "subject_option_counts": {k: len(v) for k, v in groups.items()}, "strong_DEV": strong,
        "strong_DEV_score": strong_score, "score_weights": weights,
        "query": {"upper_bounds": {"errors": e, "abstentions": a}, "lexicographic_minimize": list(HF_METRICS)},
        "tables": tables, "domain_context": domain["context"],
        "selection_scope": "Frozen even-index DEV aggregates only; source judgments are retained premises, not regraded. No TEST outcomes are opened or used.",
        "cost_scope": contract["cost_scope"], "new_accuracy_claim": False}


def hf_dev_example(bundle, *, max_work=16, max_seconds=35):
    _require(type(max_work) is int and max_work >= 0 and type(max_seconds) in (int, float)
             and math.isfinite(max_seconds) and max_seconds > 0,
             "positive wall allowance and nonnegative work limit required")
    problem, facts, provenance = load_hf_dev(bundle)
    search = _new(problem, facts)
    started = time.perf_counter()
    steps = 0
    stopped = "work_limit"
    nomination = {}
    def operation():
        nonlocal steps, stopped
        # The known DEV baseline nominates only an assignment. The kernel must
        # compute its eligibility/score from the current admitted source values;
        # neither a supplied objective nor a historical certificate is trusted.
        assignment = {name: "strong_only" for name in problem.factors}
        admission_started = time.perf_counter()
        result = search.admit(assignment)
        nomination.update({"assignment": assignment, "submitted_metrics": False,
                           "source": "Frozen DEV strong-only baseline, independent of TEST outcomes",
                           "admission_wall_seconds": time.perf_counter() - admission_started,
                           "admission_summary": _summary(result)})
        while steps < max_work and not result["selected_value_exact"] and not result["frontier_complete"]:
            if time.perf_counter() - started >= max_seconds:
                stopped = "wall_allowance"
                break
            result = search.advance(1, goal="value")
            steps += 1
        if result["selected_value_exact"] or result["frontier_complete"]:
            stopped = "certified_value" if result["selected_value_exact"] else "closed_domain"
        return result
    run = _capture(search, operation, cold=False)
    assignment = run["summary"]["assignment"]
    selected_counts = None
    if assignment is not None:
        selected_counts = {metric: sum(provenance["tables"][subject][route][metric] for subject, route in assignment.items())
                           for metric in HF_METRICS}
        _require(selected_counts["errors"] <= provenance["strong_DEV"]["errors"]
                 and selected_counts["abstentions"] <= provenance["strong_DEV"]["abstentions"], "selected route violates DEV query")
        _require(sum(provenance["score_weights"][m] * selected_counts[m] for m in HF_METRICS)
                 == run["summary"]["metrics"]["dev_lex_score"], "selected score differs from direct table arithmetic")
    return {"name": "frozen_hf_development_routes", "run": run, "provenance": provenance,
            "incumbent_nomination": nomination,
            "selected_DEV_counts": selected_counts, "work_steps_requested": max_work,
            "work_steps_executed": steps, "wall_allowance_seconds": max_seconds,
            "stop_reason": stopped, "work_scope": "Additional search steps after independently checked incumbent admission; its required splits/evaluation are recorded separately.",
            "wall_allowance_scope": "Checked after incumbent admission and between complete retained-search steps; not a preemptive execution deadline.",
            "new_model_generations": 0, "test_outcomes_used": False, "frozen_results_modified": False}


def run_examples(*, hf_bundle=None, hf_work=16, hf_seconds=35):
    examples = {"trillion": trillion_example(), "context_route": context_route_example(),
                "reweight": reweight_example(), "opaque": opaque_example()}
    if hf_bundle is not None:
        examples["hf_dev"] = hf_dev_example(hf_bundle, max_work=hf_work, max_seconds=hf_seconds)
    return {"schema": SCHEMA, "runtime": {"python": platform.python_version(), "platform": platform.platform()},
            "source_sha256": {name: _sha((Path(__file__).parent / name).read_bytes()) for name in (
                "residual_examples.py", "residual_search.py", "residual_bounds.py", "incremental_runtime.py", "incremental_policy.py")},
            "examples": examples, "new_model_generations": 0, "new_paid_compute": False,
            "scope": "Declared finite semantics, source-table reuse and measured local search work; no new empirical model capability or universal complexity guarantee."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-hf", action="store_true")
    parser.add_argument("--hf-bundle", type=Path, default=ROOT / "out/value/math-gpu-cascade")
    parser.add_argument("--hf-work", type=int, default=16)
    parser.add_argument("--hf-seconds", type=float, default=35)
    args = parser.parse_args()
    report = run_examples(hf_bundle=None if args.skip_hf else args.hf_bundle,
                          hf_work=args.hf_work, hf_seconds=args.hf_seconds)
    raw = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(raw)
        print(json.dumps({"output": str(args.output), "sha256": _sha(raw.encode()),
                          "examples": list(report["examples"]), "new_model_generations": 0}))
    else:
        print(raw, end="")


if __name__ == "__main__":
    main()
