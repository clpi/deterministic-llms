"""Frozen 37-policy draw-bounded replay of a pinned public MATH-500 archive.

The public archive has no per-response token usage. This adapter measures draws,
keeps its weaker generation provenance explicit, and makes no SOTA claim.
"""
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
import argparse
import gzip
import importlib.metadata
import json
from pathlib import Path
import sys

import adaptive_archive as A
import pareto_policy as P
import selective_math as M
import selective_policy as S
import value_math as V

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = ROOT / "tasks/PUBLIC_QWEN35_REPLAY_CONTRACT.json"
CONTRACT_SHA = "077bfc1ba2bf020d2137d2d4e4049a8668f17187421f5fc3f31787a8e375bb4f"
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
METRICS = ["completed_draws", "errors", "abstentions"]


def contract():
    P.require(P.file_digest(CONTRACT_PATH) == CONTRACT_SHA, "frozen public replay contract changed")
    result = json.loads(CONTRACT_PATH.read_text())
    P.require(len(result["family"]) == 37 and len({p["id"] for p in result["family"]}) == 37,
              "complete 37-policy family required")
    return result


def answer_of(response, finish):
    if not isinstance(response, str) or finish not in ("stop", "length"):
        raise S.ContractViolation("malformed public response or finish reason")
    answer = V.boxed(response) if finish == "stop" else None
    return answer if answer and answer.strip() else None


def action_stream(responses, finishes, identity, observed, comparison):
    """Only an invoked callback reads a response, finish reason or answer key."""
    keys = M.IncrementalKeys(comparison)
    for ordinal in range(32):
        action_id = f"{identity}:sample:{ordinal}"

        def execute(i=ordinal, evidence_id=action_id):
            answer = answer_of(responses[i], finishes[i])
            key = keys.observe(answer)
            observation = S.Observation(evidence_id, key, answer, 1, "ok" if key is not None else "invalid")
            observed.append(observation)
            return observation

        yield S.Action(action_id, 1, execute)


def execution_policy(definition):
    if definition["kind"] == "abstain":
        return None
    fixed = definition["kind"] == "fixed_majority"
    return S.Policy(definition["id"], definition["budget"], definition["max_actions"],
                    definition["max_actions"] + 1 if fixed else definition["min_votes"],
                    "1" if fixed else definition["min_share"],
                    1 if fixed else definition["min_margin"], "completed_draws")


def predict(responses, finishes, identity, index, definition, comparison=None):
    """Prediction interface has no gold, publisher scores or total-token field."""
    observations = []
    policy = execution_policy(definition)
    runtime = S.decide(action_stream(responses, finishes, identity, observations,
                                    comparison or M.MathComparison()), policy) if policy else None
    answer, key, reason = None, None, "declared_abstain"
    if runtime is not None:
        answer, key, reason = runtime.answer, runtime.answer_key, runtime.reason
    if definition["kind"] == "fixed_majority":
        votes, representatives = {}, {}
        for observation in observations:
            if observation.status == "ok" and observation.answer_key is not None:
                votes[observation.answer_key] = votes.get(observation.answer_key, 0) + 1
                representatives.setdefault(observation.answer_key, observation.answer)
        key = max(votes, key=votes.get) if votes else None
        answer = representatives[key] if key is not None else None
        reason = "fixed_prefix_plurality" if key is not None else "no_valid_answer"
    P.require(runtime is None or len(observations) == runtime.consumed_cost == len(runtime.action_ids),
              "completed draw accounting mismatch")
    return {"example_id": identity, "index": index, "policy_id": definition["id"],
            "policy_definition_sha256": P.digest(definition), "answer": answer, "answer_key": key,
            "status": "accepted" if key is not None else "abstained", "reason": reason,
            "completed_draws": len(observations), "runtime": asdict(runtime) if runtime else None,
            "observations": [asdict(o) for o in observations]}


def load_problems(parquet, reference):
    """Read only prediction/public-metadata columns; response labels are excluded.

    The reference JSON is parsed to build an exact problem-text identity map.
    Its answer fields are neither retained here nor passed to the predictor.
    """
    c = contract()
    P.require(P.file_digest(parquet) == c["dataset"]["sha256"], "wrong public Parquet identity")
    P.require(Path(parquet).stat().st_size == c["dataset"]["bytes"], "wrong public Parquet size")
    P.require(P.file_digest(reference) == c["population"]["reference_dataset_sha256"], "wrong reference dataset identity")
    reference_texts = [json.loads(line)["problem"] for line in Path(reference).read_text().splitlines() if line.strip()]
    P.require(len(reference_texts) == len(set(reference_texts)) == 500, "reference population is not exact500")
    mapping = {text: i for i, text in enumerate(reference_texts)}
    import pyarrow.parquet as pq
    rows = pq.read_table(parquet, columns=["benchmark", "problem", "responses", "extra_info.id", "extra_info.n",
                                         "extra_info.finish_reasons", "extra_info.category"]).to_pylist()
    P.require(len(rows) == 500, "public population is not exact500")
    problems, source_ids = {}, set()
    for row in rows:
        P.require(row["benchmark"] == "math500" and row["problem"].endswith(SUFFIX), "foreign benchmark or prompt")
        text = row["problem"][:-len(SUFFIX)]
        P.require(text in mapping, "public question does not match the reference exactly")
        index = mapping[text]
        P.require(index not in problems and row["id"] not in source_ids and isinstance(row["id"], str) and row["id"],
                  "duplicate or invalid question identity")
        P.require(row["n"] == 32 and len(row["responses"]) == len(row["finish_reasons"]) == 32,
                  "every public question must have the declared32 ordered draws")
        source_ids.add(row["id"])
        problems[index] = {"index": index, "source_id": row["id"],
                           "example_id": c["dataset"]["revision"] + ":" + row["id"],
                           "problem_sha256": P.digest(text), "category": row["category"],
                           "responses": row["responses"], "finishes": row["finish_reasons"]}
    P.require(set(problems) == set(range(500)), "public question mapping is incomplete")
    return [problems[i] for i in sorted(problems)]


def score(decisions, identities, correctness):
    records = [decisions[i] for i in identities]
    accepted = sum(r["status"] == "accepted" for r in records)
    good = sum(correctness[i] is True for i in identities)
    draws = sum(r["completed_draws"] for r in records)
    return {"problems": len(records), "accepted": accepted, "correct": good, "errors": accepted - good,
            "abstentions": len(records) - accepted, "accuracy": good / len(records),
            "coverage": accepted / len(records), "conditional_risk": (accepted - good) / accepted if accepted else None,
            "completed_draws": draws, "mean_completed_draws": draws / len(records),
            "conditional_generated_token_upper_bound": 32768 * draws}


def paired(left, right, identities):
    a = [left[i] is True for i in identities]; b = [right[i] is True for i in identities]
    return {"problems": len(identities), "repairs": sum(x and not y for x, y in zip(a, b)),
            "regressions": sum(y and not x for x, y in zip(a, b)),
            "both_correct": sum(x and y for x, y in zip(a, b)),
            "both_not_correct": sum(not x and not y for x, y in zip(a, b)),
            "scope": "Paired observed correctness counts; abstentions count as not correct. No pooled significance or SOTA claim."}


def queries(first, n):
    coverage = {"coefficients": [0, 0, 1], "maximum": first["abstentions"]}
    return {"match-first-draw": {"upper_bounds": [
                {"coefficients": [0, 1, 0], "maximum": first["errors"]}, coverage],
                "lexicographic_minimize": METRICS},
            **{f"draw-cap-{cap}": {"upper_bounds": [
                {"coefficients": [1, 0, 0], "maximum": cap * n}, coverage],
                "lexicographic_minimize": ["errors", "completed_draws", "abstentions"]} for cap in (2, 4, 8)}}


def source_hashes():
    return {Path(path).name: P.file_digest(path) for path in (__file__, S.__file__, M.__file__,
                                                            V.__file__, P.__file__, A.__file__)}


def analyze(problems, label_reader, output, *, source_metadata, comparison_factory=M.MathComparison):
    """All prediction receipts precede grading; selection precedes TEST grading."""
    c, output = contract(), Path(output)
    P.require(not output.exists() or not any(output.iterdir()), "fresh output directory required")
    output.mkdir(parents=True, exist_ok=True)
    P.require(problems and len({p["index"] for p in problems}) == len(problems)
              and len({p["example_id"] for p in problems}) == len(problems), "distinct nonempty problems required")
    ids = {split: [p["example_id"] for p in problems if p["index"] % 2 == parity]
           for split, parity in (("calibration", 0), ("evaluation", 1))}
    P.require(all(ids.values()), "both declared partitions must be nonempty")
    sources = source_hashes()
    P._write(output / "CONTRACT.json", c)
    population = [{k: p[k] for k in ("index", "source_id", "example_id", "problem_sha256", "category")}
                  for p in problems]
    P._write(output / "POPULATION.json", population)
    decisions = {definition["id"]: {} for definition in c["family"]}
    ordered = []
    for number, problem in enumerate(problems, 1):
        comparison = comparison_factory()
        for definition in c["family"]:
            result = predict(problem["responses"], problem["finishes"], problem["example_id"],
                             problem["index"], definition, comparison)
            decisions[definition["id"]][problem["example_id"]] = result
            ordered.append(result)
        if number % 25 == 0:
            print(f"predicted{number}/{len(problems)} questions across37 policies", flush=True)
    descriptor = A.write_records(ordered, output)
    events = [{"event": "all_predictions_saved", "records": len(ordered),
               "payload_sha256": descriptor["uncompressed"]["sha256"]}]
    P._write(output / "EVENTS.json", events)
    judgments, tables = {}, {}
    for split in ("calibration", "evaluation"):
        labels = label_reader(ids[split])
        P.require(set(labels) == set(ids[split]), "judge supplied wrong label partition")
        judge = M.MathJudge(labels)
        current = {name: {i: judge.correct(i, rows[i]["answer"]) for i in ids[split]}
                   for name, rows in decisions.items()}
        judgments[split] = current
        tables[split] = {name: score(rows, ids[split], current[name]) for name, rows in decisions.items()}
        P._write(output / (split.upper() + "_JUDGMENTS.json"), current)
        events.append({"event": split + "_graded", "problems": len(ids[split])})
        if split == "calibration":
            domain = {"schema": P.SCHEMA, "composition": "independent_sum", "metrics": METRICS,
                      "context": {"contract_sha256": CONTRACT_SHA, "population_digest": S.population_digest(ids[split]),
                                  "prediction_payload_sha256": descriptor["uncompressed"]["sha256"],
                                  "scope": "Exact observed calibration metric table for37 global policies only."},
                      "groups": [{"id": "global", "options": [
                          {"id": definition["id"], "values": [tables[split][definition["id"]][m] for m in METRICS],
                           "payload": {"definition": definition}} for definition in c["family"]]}]}
            domain = P.validate_domain(domain)
            certificate = P.solve(domain)
            P._write(output / "DOMAIN.json", domain)
            P._write(output / "CERTIFICATE.json", certificate)
            selection = {"contract_sha256": CONTRACT_SHA, "evaluation_labels_used": False,
                         "queries": {name: P.choose(certificate, query) for name, query in
                                     queries(tables[split]["majority-1"], len(ids[split])).items()}}
            P._write(output / "SELECTION.json", selection)
            selection_hash = P.file_digest(output / "SELECTION.json")
            events.append({"event": "selection_frozen", "sha256": selection_hash})
            P._write(output / "EVENTS.json", events)
        else:
            P.require(P.file_digest(output / "SELECTION.json") == selection_hash, "frozen selection changed")
    selected = {}
    for name, query in selection["queries"].items():
        policy = query["selected"]["choices"][0] if query["selected"] else None
        selected[name] = {"policy_id": policy, "calibration": tables["calibration"].get(policy),
                          "evaluation": tables["evaluation"].get(policy),
                          "paired_vs_first_draw": paired(judgments["evaluation"][policy], judgments["evaluation"]["majority-1"], ids["evaluation"]) if policy else None,
                          "paired_vs_majority32": paired(judgments["evaluation"][policy], judgments["evaluation"]["majority-32"], ids["evaluation"]) if policy else None}
    all_ids = ids["calibration"] + ids["evaluation"]
    all_scores = {name: score(rows, all_ids, {**judgments["calibration"][name], **judgments["evaluation"][name]})
                  for name, rows in decisions.items()}
    report = {"protocol": c["protocol"], "designation": c["designation"], "source_metadata": source_metadata,
              "problems": len(problems), "family_size": 37, "decision_count": len(ordered),
              "split_ids": ids, "split_digests": {name: S.population_digest(value) for name, value in ids.items()},
              "selection_sha256": selection_hash, "source_sha256": sources,
              "search_complete": certificate["complete"], "domain_configurations": certificate["domain_configurations"],
              "frontier_vectors": len(certificate["frontier"]), "certificate_check": P.verify_certificate(certificate, domain),
              "selected": selected, "calibration": tables["calibration"], "evaluation": tables["evaluation"],
              "all500_fixed_policy_descriptive": all_scores,
              "evaluation_family_selection_prohibited": True, "additional_paid_generation": False,
              "cost": c["cost"], "original_generation_provenance_verified": False,
              "fresh_benchmark": False, "SOTA_established": False, "future_risk_guarantee": False,
              "universal_optimality": False}
    P.require(sources == source_hashes(), "replay source changed during execution")
    P._write(output / "EVENTS.json", events)
    P._write(output / "REPORT.json", report)
    seal(output, sources)
    return report


def seal(output, sources):
    output = Path(output)
    P._write(output / "MANIFEST.json", {"source_sha256": sources, "contract_sha256": CONTRACT_SHA,
              "outputs": {p.name: P.file_digest(p) for p in sorted(output.iterdir())
                          if p.is_file() and p.name != "MANIFEST.json"}})


def audit(output, problems=None):
    """Independent receipt recount, threshold replay, full-domain/query checks.

    This checker uses no producer predict/score/paired/queries helpers and never
    treats stored correctness labels as an independent mathematical proof.
    """
    output, c = Path(output), contract()
    read = lambda name: json.loads((output / name).read_text())
    manifest = read("MANIFEST.json")
    P.require(manifest["contract_sha256"] == CONTRACT_SHA and manifest["source_sha256"] == source_hashes(), "audit source/contract mismatch")
    for name, digest in manifest["outputs"].items():
        P.require(Path(name).name == name and P.file_digest(output / name) == digest, "audit artifact hash mismatch")
    P.require(read("CONTRACT.json") == c, "saved frozen contract differs")
    population = read("POPULATION.json")
    P.require(population and len({r["example_id"] for r in population}) == len(population)
              and len({r["index"] for r in population}) == len(population), "audit duplicate population")
    definitions = {d["id"]: d for d in c["family"]}
    by_id = {r["example_id"]: r for r in population}
    raw = {p["example_id"]: p for p in problems} if problems is not None else None
    if raw is not None:
        P.require(set(raw) == set(by_id), "audit raw population mismatch")
        for identity, problem in raw.items():
            P.require(all(problem[k] == by_id[identity][k] for k in by_id[identity]), "audit raw question identity mismatch")
    comparisons = {i: M.MathComparison() for i in by_id} if raw is not None else {}
    records = {}
    for line in A.iter_lines(output):
        row = json.loads(line); name, identity = row["policy_id"], row["example_id"]
        P.require(name in definitions and identity in by_id and (name, identity) not in records, "audit foreign/duplicate decision")
        definition = definitions[name]
        P.require(row["index"] == by_id[identity]["index"] and row["policy_definition_sha256"] == P.digest(definition), "audit decision identity/config mismatch")
        P.require((row["runtime"] is None) == (definition["kind"] == "abstain"),
                  "audit missing or unexpected shared runtime receipt")
        observations = row["observations"]
        P.require(row["completed_draws"] == len(observations) <= definition["budget"], "audit invalid draw charge")
        votes, answers, accepted_at = {}, {}, None
        keys = M.IncrementalKeys(comparisons[identity]) if raw is not None else None
        for ordinal, observation in enumerate(observations):
            expected_id = f"{identity}:sample:{ordinal}"
            P.require(observation["evidence_id"] == expected_id and type(observation["consumed_cost"]) is int and observation["consumed_cost"] == 1
                      and observation["status"] in ("ok", "invalid"), "audit malformed/nonprefix observation")
            key = observation["answer_key"]
            P.require(key is None or isinstance(key, str) and key, "audit malformed answer key")
            P.require((key is None) == (observation["answer"] is None)
                      and (observation["status"] == "ok") == (key is not None), "audit answer/status inconsistency")
            if raw is not None:
                problem = raw[identity]
                observed_answer = answer_of(problem["responses"][ordinal], problem["finishes"][ordinal])
                P.require(observation["answer"] == observed_answer and key == keys.observe(observed_answer),
                          "audit prefix differs from pinned raw response/equivalence")
            if key is not None:
                votes[key] = votes.get(key, 0) + 1; answers.setdefault(key, observation["answer"])
                leader = max(votes, key=votes.get)
                support, valid = votes[leader], sum(votes.values())
                margin = support - max((v for k, v in votes.items() if k != leader), default=0)
                if definition["kind"] == "selective" and support >= definition["min_votes"] and margin >= definition["min_margin"] and Fraction(support, valid) >= Fraction(definition["min_share"]):
                    P.require(accepted_at is None, "audit consumed observations after acceptance")
                    accepted_at = ordinal + 1
            if accepted_at is not None:
                P.require(accepted_at == len(observations), "audit future trace consumed after threshold")
        selected = max(votes, key=votes.get) if votes else None
        if definition["kind"] == "abstain":
            P.require(not observations and row["runtime"] is None, "audit abstention executed work")
            selected = None; reason = "declared_abstain"
        elif definition["kind"] == "fixed_majority":
            P.require(len(observations) == definition["budget"], "audit fixed prefix omitted draws")
            reason = "fixed_prefix_plurality" if selected is not None else "no_valid_answer"
        else:
            P.require(accepted_at is not None or len(observations) == definition["budget"], "audit stopped before budget without acceptance")
            selected = selected if accepted_at is not None else None
            reason = "threshold" if selected is not None else "action_limit"
        P.require(row["answer_key"] == selected and row["answer"] == (answers[selected] if selected else None)
                  and row["status"] == ("accepted" if selected else "abstained") and row["reason"] == reason,
                  "audit answer differs from fixed policy")
        if row["runtime"] is not None:
            runtime = row["runtime"]
            control = execution_policy(definition)
            P.require(runtime["consumed_cost"] == len(observations) and runtime["cost_unit"] == "completed_draws"
                      and runtime["policy_id"] == name and runtime["policy_sha256"] == S.policy_digest(control)
                      and runtime["action_ids"] == runtime["evidence_ids"] == [o["evidence_id"] for o in observations], "audit shared runtime mismatch")
            P.require((runtime["status"] == "accepted") == (definition["kind"] == "selective" and accepted_at is not None), "audit shared runtime acceptance mismatch")
            leader = max(votes, key=votes.get) if votes else None
            support = votes.get(leader, 0)
            margin = support - max((v for k, v in votes.items() if k != leader), default=0)
            runtime_answer = row["answer"] if definition["kind"] == "selective" else None
            runtime_key = row["answer_key"] if definition["kind"] == "selective" else None
            P.require(runtime["answer"] == runtime_answer and runtime["answer_key"] == runtime_key
                      and runtime["support"] == support and runtime["valid_observations"] == sum(votes.values())
                      and runtime["margin"] == margin and runtime["reason"] == ("threshold" if runtime_key else "action_limit"),
                      "audit shared runtime vote/final-answer mismatch")
        records[(name, identity)] = row
    P.require(set(records) == {(name, i) for name in definitions for i in by_id}, "audit incomplete37-policy population")
    report, domain, certificate, selection = (read(name) for name in ("REPORT.json", "DOMAIN.json", "CERTIFICATE.json", "SELECTION.json"))
    ids = {split: [r["example_id"] for r in population if r["index"] % 2 == parity] for split, parity in (("calibration", 0), ("evaluation", 1))}
    judgment = {split: read(split.upper() + "_JUDGMENTS.json") for split in ids}
    counts = {}
    for split, identities in ids.items():
        P.require(set(judgment[split]) == set(definitions), "audit missing judgment policy")
        counts[split] = {}
        for name in definitions:
            labels = judgment[split][name]
            P.require(set(labels) == set(identities), "audit wrong judgment population")
            accepted = good = draws = 0
            for i in identities:
                d = records[(name, i)]; label = labels[i]
                P.require(type(label) is bool if d["status"] == "accepted" else label is None, "audit invalid judged outcome")
                accepted += d["status"] == "accepted"; good += label is True; draws += d["completed_draws"]
            n = len(identities)
            expected = {"problems": n, "accepted": accepted, "correct": good, "errors": accepted-good,
                        "abstentions": n-accepted, "accuracy": good/n, "coverage": accepted/n,
                        "conditional_risk": (accepted-good)/accepted if accepted else None,
                        "completed_draws": draws, "mean_completed_draws": draws/n,
                        "conditional_generated_token_upper_bound": 32768*draws}
            P.require(report[split][name] == expected, "audit reported metric differs from records")
            counts[split][name] = expected
    for name in definitions:
        left, right = counts["calibration"][name], counts["evaluation"][name]
        sums = {key: left[key] + right[key] for key in ("problems", "accepted", "correct", "errors", "abstentions", "completed_draws", "conditional_generated_token_upper_bound")}
        n, accepted = sums["problems"], sums["accepted"]
        expected = {**sums, "accuracy": sums["correct"]/n, "coverage": accepted/n,
                    "conditional_risk": sums["errors"]/accepted if accepted else None,
                    "mean_completed_draws": sums["completed_draws"]/n}
        P.require(report["all500_fixed_policy_descriptive"][name] == expected, "audit full-population table mismatch")
    P.require(report["split_ids"] == ids and report["split_digests"] == {s: S.population_digest(v) for s, v in ids.items()}, "audit split mismatch")
    P.require(domain["metrics"] == METRICS and len(domain["groups"]) == 1 and domain["groups"][0]["id"] == "global", "audit wrong finite domain")
    options = domain["groups"][0]["options"]
    P.require({o["id"] for o in options} == set(definitions), "audit omitted finite candidate")
    for option in options:
        P.require(option["values"] == [counts["calibration"][option["id"]][m] for m in METRICS]
                  and option["payload"] == {"definition": definitions[option["id"]]}, "audit wrong empirical metric table")
    proof = P.verify_certificate(certificate, domain)
    P.require(certificate["complete"] and certificate["domain_configurations"] == 37
              and report["certificate_check"] == proof and report["search_complete"] is True, "audit incomplete finite search")
    P.require(report["problems"] == len(population) and report["family_size"] == report["domain_configurations"] == 37
              and report["decision_count"] == len(records) and report["frontier_vectors"] == len(certificate["frontier"]),
              "audit false population/search counts")
    descriptor = A.load_descriptor(output)
    P.require(domain["context"]["contract_sha256"] == CONTRACT_SHA
              and domain["context"]["population_digest"] == S.population_digest(ids["calibration"])
              and domain["context"]["prediction_payload_sha256"] == descriptor["uncompressed"]["sha256"],
              "audit domain measurement context mismatch")
    first = counts["calibration"]["majority-1"]; n = len(ids["calibration"])
    for name, choice in selection["queries"].items():
        bounds = [{"coefficients": [0, 0, 1], "maximum": first["abstentions"]}]
        if name == "match-first-draw":
            bounds.insert(0, {"coefficients": [0, 1, 0], "maximum": first["errors"]}); order = [0, 1, 2]
        else:
            P.require(name in ("draw-cap-2", "draw-cap-4", "draw-cap-8"), "audit undeclared query")
            bounds.insert(0, {"coefficients": [1, 0, 0], "maximum": int(name.rsplit("-", 1)[1])*n}); order = [1, 0, 2]
        query = {"upper_bounds": bounds, "lexicographic_minimize": [METRICS[k] for k in order]}
        P.require(choice["query"] == query and choice["certificate_sha256"] == certificate["certificate_sha256"], "audit changed query/certificate")
        feasible = [r for r in certificate["frontier"] if all(sum(a*b for a, b in zip(v["coefficients"], r["values"])) <= v["maximum"] for v in bounds)]
        best = min(feasible, key=lambda r: tuple(r["values"][i] for i in order)+tuple(r["choices"])) if feasible else None
        P.require(choice["selected"] == best and choice["domain_sha256"] == certificate["domain_sha256"]
                  and choice["feasible_frontier_vectors"] == len(feasible)
                  and choice["finite_domain_optimum_established"] == choice["feasible"] == (best is not None)
                  and choice["statistical_or_universal_optimality"] is False, "audit calibration query selected nonoptimum")
        selected_name = best["choices"][0] if best else None
        reported = report["selected"][name]
        P.require(reported["policy_id"] == selected_name and reported["calibration"] == counts["calibration"].get(selected_name)
                  and reported["evaluation"] == counts["evaluation"].get(selected_name), "audit selected evaluation mismatch")
        if selected_name:
            for key, comparator in (("paired_vs_first_draw", "majority-1"), ("paired_vs_majority32", "majority-32")):
                a = [judgment["evaluation"][selected_name][i] is True for i in ids["evaluation"]]
                b = [judgment["evaluation"][comparator][i] is True for i in ids["evaluation"]]
                measured = {"problems": len(a), "repairs": sum(x and not y for x, y in zip(a,b)),
                            "regressions": sum(y and not x for x, y in zip(a,b)), "both_correct": sum(x and y for x,y in zip(a,b)),
                            "both_not_correct": sum(not x and not y for x,y in zip(a,b))}
                P.require(all(reported[key][k] == v for k, v in measured.items()), "audit wrong paired counts")
    P.require(set(selection["queries"]) == {"match-first-draw", "draw-cap-2", "draw-cap-4", "draw-cap-8"}, "audit incomplete query family")
    P.require(selection["evaluation_labels_used"] is False and report["selection_sha256"] == P.file_digest(output / "SELECTION.json"), "audit changed selection")
    events = read("EVENTS.json")
    P.require([e["event"] for e in events] == ["all_predictions_saved", "calibration_graded", "selection_frozen", "evaluation_graded"]
              and events[0]["payload_sha256"] == A.load_descriptor(output)["uncompressed"]["sha256"]
              and events[0]["records"] == len(records)
              and events[1]["problems"] == len(ids["calibration"]) and events[3]["problems"] == len(ids["evaluation"])
              and events[2]["sha256"] == report["selection_sha256"], "audit phase-order receipt mismatch")
    P.require(all(report[k] is False for k in ("original_generation_provenance_verified", "fresh_benchmark", "SOTA_established", "future_risk_guarantee", "universal_optimality")), "audit overstated scientific claim")
    return {"verified": True, "decisions": len(records), "finite_options": len(options), "proof": proof,
            "raw_prefix_extraction_and_keys_checked": raw is not None,
            "scope": "Saved draw-prefix/threshold receipts, metrics, full finite-domain certificate and frozen-query replay. When raw input is supplied, each consumed answer/key is independently rebuilt from its pinned response prefix. Mathematical judgment observations are not formal proofs; event order is not external attestation."}


def publisher_checks(parquet, reference, problems, output):
    """Post-selection independent regrading and publisher-label diagnostics."""
    import pyarrow.parquet as pq
    public = pq.read_table(parquet, columns=["extra_info.id", "results", "extra_info.completion_tokens_total"]).to_pylist()
    by_source = {row["id"]: row for row in public}
    labels = [json.loads(line)["answer"] for line in Path(reference).read_text().splitlines() if line.strip()]
    judge = M.MathJudge({p["example_id"]: labels[p["index"]] for p in problems})
    confusion, published, independent, tokens, checked = Counter(), 0, 0, 0, []
    for number, problem in enumerate(problems, 1):
        row = by_source[problem["source_id"]]
        P.require(len(row["results"]) == 32 and all(type(v) in (int, float) and v in (0,1) for v in row["results"]), "malformed publisher correctness")
        total = row["completion_tokens_total"]
        P.require(P.natural(total) and total <= 32*32768, "aggregate token total violates declared bound")
        tokens += total
        for j, recorded in enumerate(row["results"]):
            answer = answer_of(problem["responses"][j], problem["finishes"][j])
            own = bool(judge.correct(problem["example_id"], answer))
            published += bool(recorded); independent += own
            confusion[f"publisher_{int(recorded)}_independent_{int(own)}"] += 1
            checked.append({"index": problem["index"], "source_id": problem["source_id"], "sample": j,
                            "answer": answer, "publisher_correct": bool(recorded), "independent_correct": own})
        if number % 50 == 0:
            print(f"independently graded{number*32}/{len(problems)*32} public draws", flush=True)
    with gzip.GzipFile(filename=str(Path(output)/"DRAW_GRADES.jsonl.gz"), mode="wb", mtime=0) as stream:
        for row in checked:
            stream.write((P.canonical(row)+"\n").encode())
    report = {"draws": len(checked), "publisher_correct": published, "independent_correct": independent,
              "publisher_mean_sample_accuracy": published/len(checked), "independent_mean_sample_accuracy": independent/len(checked),
              "confusion": dict(confusion), "full32_reported_generated_tokens": tokens,
              "full32_mean_tokens_per_draw": tokens/len(checked),
              "prefix_generated_token_usage_established": False,
              "scope": "Independent Math-Verify0.8.0 boxed-answer regrading versus publisher0.9.0 labels. Differences are preserved; no post-hoc extractor or policy tuning."}
    P._write(Path(output)/"GRADER_CHECK.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run"); run.add_argument("parquet"); run.add_argument("reference"); run.add_argument("output")
    check = commands.add_parser("audit"); check.add_argument("output")
    check.add_argument("--parquet"); check.add_argument("--reference")
    args = parser.parse_args()
    if args.command == "audit":
        P.require(bool(args.parquet) == bool(args.reference), "both raw audit inputs are required together")
        raw = load_problems(args.parquet, args.reference) if args.parquet else None
        print(json.dumps(audit(args.output, raw), indent=2)); return
    problems = load_problems(args.parquet, args.reference)
    def labels_for(identities):
        wanted = set(identities)
        indices = {p["index"]: p["example_id"] for p in problems if p["example_id"] in wanted}
        # Only requested indices are parsed for an answer; TEST labels are not
        # materialized by the calibration reader.
        return {indices[i]: json.loads(line)["answer"] for i, line in enumerate(Path(args.reference).read_text().splitlines()) if i in indices}
    metadata = {"public_dataset": contract()["dataset"], "reference_sha256": P.file_digest(args.reference),
                "original_weights_revision_verified": False, "raw_question_mapping": "500 exact problem-text matches",
                "runtime": {"python": sys.version, "packages": {name: importlib.metadata.version(name) for name in ("math-verify","sympy","pyarrow")}}}
    report = analyze(problems, labels_for, args.output, source_metadata=metadata)
    publisher_checks(args.parquet, args.reference, problems, args.output)
    P.require(P.file_digest(args.parquet) == contract()["dataset"]["sha256"]
              and P.file_digest(args.reference) == metadata["reference_sha256"], "source data changed during replay")
    seal(args.output, report["source_sha256"])
    P._write(Path(args.output)/"AUDIT.json", audit(args.output, problems))
    seal(args.output, report["source_sha256"])
    print(json.dumps({"output": args.output, "selected": report["selected"]}))


if __name__ == "__main__":
    main()
