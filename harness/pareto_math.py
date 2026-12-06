"""Reproduce the finite subject-route experiment from unchanged selective receipts.

This adapter was reconstructed after the scratch reset. It regenerates measured
artifacts from the published inputs; it does not recreate results from memory.
"""
from dataclasses import asdict
import argparse
import gzip
import json
from pathlib import Path
import pareto_policy as P
import selective_policy as S


def sources(receipt_directory, metadata_archive):
    source = Path(receipt_directory)
    contract = json.loads((source / "CONTRACT.json").read_text())
    hashes = json.loads((source / "SHA256SUMS.json").read_text())
    for name in ("CONTRACT.json", "decisions.jsonl.gz"):
        P.require(P.file_digest(source / name) == hashes[name], "changed source contract/decisions")
    P.require(P.file_digest(metadata_archive) == contract["source_archive_sha256"], "wrong original metadata archive")
    with gzip.open(metadata_archive, "rt") as stream:
        metadata = [json.loads(line) for line in stream]
    P.require(len(metadata) == 500 and sorted(r["index"] for r in metadata) == list(range(500)), "exact original500 metadata required")
    P.require(contract["model"] == "Qwen/Qwen3-1.7B-Base" and all(r["repo"] == contract["model"] for r in metadata), "wrong source model")
    P.require(contract["policies"] == [asdict(p) for p in S.predeclared_family()]
              and contract["family_sha256"] == S.family_digest(S.predeclared_family()), "changed18-policy family")
    ids = {r["index"]: f"math:{r['repo']}:{r['index']}" for r in metadata}
    expected = {"training": [ids[i] for i in range(0,500,2)], "calibration": [ids[i] for i in range(1,500,4)],
                "evaluation": [ids[i] for i in range(3,500,4)]}
    P.require(contract["split_ids"] == expected and contract["split_sha256"] == {k:S.population_digest(v) for k,v in expected.items()}, "changed original splits")
    subjects = {ids[r["index"]]: r["subject"] for r in metadata}
    P.require(len(set(subjects.values())) == 7 and all(isinstance(s,str) and s for s in subjects.values()), "seven public subjects required")
    return source, contract, hashes, subjects


def split_receipts(path, contract, split):
    """Calibration reads exactly its prefix without parsing evaluation records."""
    width = len(contract["policies"])
    count = len(contract["split_ids"][split]) * width
    skip = 0 if split == "calibration" else len(contract["split_ids"]["calibration"]) * width
    rows = []
    with gzip.open(path, "rt") as stream:
        for _ in range(skip):
            P.require(bool(stream.readline()), "archive ended before evaluation")
        for _ in range(count):
            line = stream.readline()
            P.require(bool(line), "decision archive incomplete")
            row = json.loads(line)
            P.require(row.get("split") == split, "decision splits interleaved or reordered")
            rows.append(row)
        if split == "evaluation":
            P.require(not stream.read().strip(), "unexpected trailing decisions")
    policies = {p["policy_id"]:p for p in contract["policies"]}
    expected = {(p,i) for p in policies for i in contract["split_ids"][split]}
    indexed = {}
    for row in rows:
        d = row["decision"]
        key = d["policy_id"], row["example_id"]
        P.require(key in expected and key not in indexed, "duplicate or foreign decision")
        p = policies[d["policy_id"]]
        P.require(d["policy_sha256"] == P.digest(p) and d["cost_unit"] == "generated_tokens"
                  and P.natural(d["consumed_cost"]) and d["consumed_cost"] <= p["budget"], "invalid policy/charge")
        P.require(d["status"] in ("accepted","abstained")
                  and (type(row["correct"]) is bool if d["status"] == "accepted" else row["correct"] is None), "invalid outcome")
        indexed[key] = row
    P.require(set(indexed) == expected, "incomplete fixed-family population")
    return indexed


def measure(records, ids, policy):
    if policy == "abstain":
        return [0,0,len(ids)]
    rows = [records[(policy,i)] for i in ids]
    return [sum(r["decision"]["consumed_cost"] for r in rows), sum(r["correct"] is False for r in rows), sum(r["correct"] is None for r in rows)]


def score_route(records, ids, subjects, route):
    values = [0,0,0]
    for example_id in ids:
        v = measure(records,[example_id],route[subjects[example_id]])
        values = [a+b for a,b in zip(values,v)]
    cost, errors, misses = values
    accepted = len(ids)-misses
    return {"problems":len(ids),"accepted":accepted,"errors":errors,"correct":accepted-errors,
            "coverage":accepted/len(ids),"conditional_risk":errors/accepted if accepted else None,
            "correct_overall":(accepted-errors)/len(ids),"generated_tokens":cost,"mean_generated_tokens":cost/len(ids)}


def query(mean_budget, population_count):
    P.require(P.natural(mean_budget), "invalid aggregate mean budget")
    return {"upper_bounds":[{"coefficients":[1,0,0],"maximum":mean_budget*population_count},
                             {"coefficients":[0,10,1],"maximum":population_count},
                             {"coefficients":[0,0,1],"maximum":population_count-1}],
            "lexicographic_minimize":["abstentions","errors","generated_tokens"]}


def replay(receipt_directory, metadata_archive, output, mean_token_budget=1024):
    source, contract, hashes, subjects = sources(receipt_directory, metadata_archive)
    output = Path(output)
    P.require(not output.exists() or not any(output.iterdir()), "fresh replay output directory required")
    output.mkdir(parents=True,exist_ok=True)
    policies = {p["policy_id"]:p for p in contract["policies"]}
    options = sorted(set(policies)|{"abstain"})
    ids, evaluation_ids = contract["split_ids"]["calibration"],contract["split_ids"]["evaluation"]
    records = split_receipts(source/"decisions.jsonl.gz",contract,"calibration")
    groups = sorted({subjects[i] for i in ids})
    context = {"source_contract_sha256":hashes["CONTRACT.json"], "decision_archive_sha256":hashes["decisions.jsonl.gz"],
               "metadata_archive_sha256":contract["source_archive_sha256"], "calibration_population_sha256":S.population_digest(ids),
               "scope":"Additive observed calibration tokens/errors/abstentions on original125 IDs only; no statistical correction for19^7 family."}
    domain = {"schema":P.SCHEMA,"composition":"independent_sum","metrics":["generated_tokens","errors","abstentions"],"context":context,"groups":[]}
    for subject in groups:
        population = [i for i in ids if subjects[i] == subject]
        domain["groups"].append({"id":subject,"options":[{"id":p,"values":measure(records,population,p),
                                                          "payload":{"policy":policies.get(p),"population_ids":population}} for p in options]})
    domain = P.validate_domain(domain)
    partial = P.solve(domain,max_expansions=len(options))
    certificate = P.solve(domain,previous=partial)
    P._write(output/"DOMAIN.json",domain)
    P._write(output/"PARTIAL.json",partial)
    P._write(output/"CERTIFICATE.json",certificate)
    frozen_query = query(mean_token_budget,len(ids))
    chosen = P.choose(certificate,frozen_query)
    global_domain = {**domain,"groups":[{"id":"all_subjects","options":[{"id":p,"values":measure(records,ids,p),"payload":{"policy":policies.get(p)}} for p in options]}]}
    global_certificate = P.solve(global_domain)
    comparator = P.choose(global_certificate,frozen_query)
    route = dict(zip(groups,chosen["selected"]["choices"])) if chosen["selected"] else {s:"abstain" for s in groups}
    comparator_id = comparator["selected"]["choices"][0] if comparator["selected"] else "abstain"
    selection = {"schema":P.SCHEMA,"route_choice":chosen,"global_choice":comparator,"route":route,"global_policy_id":comparator_id,
                 "choice_rule":"Minimize calibration abstentions, then errors, then tokens within aggregate token cap and empirical error/accepted<=1/10; require one acceptance.",
                 "aggregate_calibration_token_limit":mean_token_budget*len(ids),"mean_calibration_token_limit":mean_token_budget,
                 "per_question_limits":{s:policies[p]["budget"] if p!="abstain" else 0 for s,p in route.items()},
                 "evaluation_outcomes_read":False,"statistical_risk_certified":False,
                 "risk_scope":"Empirical calibration ratio only. Original18-policy confidence correction does not apply to the compositional domain."}
    P._write(output/"GLOBAL_CERTIFICATE.json",global_certificate)
    P._write(output/"SELECTION.json",selection)
    frozen_sha = P.file_digest(output/"SELECTION.json")
    evaluation = split_receipts(source/"decisions.jsonl.gz",contract,"evaluation")
    P.require(P.file_digest(output/"SELECTION.json")==frozen_sha,"selection changed during evaluation")
    scores = {}
    for name,rec,pop in (("calibration",records,ids),("evaluation",evaluation,evaluation_ids)):
        scores[name]={"route":score_route(rec,pop,subjects,route),"global":score_route(rec,pop,subjects,{s:comparator_id for s in groups})}
    report = {"schema":P.SCHEMA,"designation":"EXPLORATORY_REUSED_BENCHMARK","domain_configurations":certificate["domain_configurations"],
              "search_complete":certificate["complete"],"frontier_vectors":len(certificate["frontier"]),"expanded_pairs":certificate["total_expansions"],
              "reused_stages":certificate["reused_stages"],"equivalent_frontier_configurations":sum(r["equivalent_count"] for r in certificate["frontier"]),
              "selection_sha256":frozen_sha,"selected_route":route,"selected_global_policy":comparator_id,"scores":scores,
              "certificate_check":P.verify_certificate(certificate,domain),"actual_new_model_generations":0,"new_paid_compute_usd":0,
              "universal_pareto_optimality":False,"SOTA_established":False,"statistical_risk_certified":False,"fresh_external_confirmation":False,
              "limitations":["Exact optimality is limited to the declared additive calibration metric table and query.",
                             "Evaluation outcomes are excluded from optimization; benchmark reuse remains exploratory.",
                             "An aggregate mean-token cap is not a per-question or future-population limit.",
                             "Policy per-question reservation limits remain1024/2048/4096 tokens.",
                             "Stored mathematical judgments are reused, not independently regraded."]}
    P._write(output/"REPORT.json",report)
    recovery = {"status":"REGENERATED_FROM_UNCHANGED_PUBLISHED_INPUTS_AFTER_WORKSPACE_RESET", "original_source_byte_identity_claimed":False,
                "source_receipts_sha256":hashes["decisions.jsonl.gz"],"source_contract_sha256":hashes["CONTRACT.json"],
                "metadata_archive_sha256":contract["source_archive_sha256"],"optimizer_source_sha256":P.file_digest(P.__file__),
                "adapter_source_sha256":P.file_digest(__file__),"new_model_generations":0,"new_paid_compute_usd":0}
    P._write(output/"RECOVERY.json",recovery)
    P._write(output/"SHA256SUMS.json",{p.name:P.file_digest(p) for p in sorted(output.iterdir()) if p.is_file()})
    result = audit(output,receipt_directory,metadata_archive)
    P._write(output/"AUDIT.json",result)
    P._write(output/"SHA256SUMS.json",{p.name:P.file_digest(p) for p in sorted(output.iterdir()) if p.is_file() and p.name!="SHA256SUMS.json"})
    return report


def audit(output,receipt_directory,metadata_archive):
    """Independent table/query recount; no producer metric/selection helpers."""
    output, source = Path(output),Path(receipt_directory)
    contract = json.loads((source/"CONTRACT.json").read_text())
    hashes = json.loads((source/"SHA256SUMS.json").read_text())
    for name in ("CONTRACT.json","decisions.jsonl.gz"):
        P.require(P.file_digest(source/name)==hashes[name],"source identity changed")
    P.require(P.file_digest(metadata_archive)==contract["source_archive_sha256"],"metadata identity changed")
    with gzip.open(metadata_archive,"rt") as stream:
        metadata=[json.loads(line) for line in stream]
    subjects={f"math:{r['repo']}:{r['index']}":r["subject"] for r in metadata}
    with gzip.open(source/"decisions.jsonl.gz","rt") as stream:
        records=[json.loads(line) for line in stream]
    indexed={}
    policies={p["policy_id"]:p for p in contract["policies"]}
    for row in records:
        key=row["split"],row["decision"]["policy_id"],row["example_id"]
        P.require(key not in indexed,"duplicate audit decision")
        indexed[key]=row
    expected={(split,p,i) for split in ("calibration","evaluation") for p in policies for i in contract["split_ids"][split]}
    P.require(set(indexed)==expected,"audit fixed-family population incomplete")
    def tally(split,ids,route):
        cost=errors=misses=0
        for i in ids:
            name=route[subjects[i]]
            if name=="abstain": misses+=1; continue
            row=indexed[(split,name,i)];d=row["decision"]
            P.require(d["policy_sha256"]==P.digest(policies[name]) and d["cost_unit"]=="generated_tokens"
                      and P.natural(d["consumed_cost"]) and d["consumed_cost"]<=policies[name]["budget"],"audit policy or charge mismatch")
            P.require(d["status"] in ("accepted","abstained") and (type(row["correct"]) is bool if d["status"]=="accepted" else row["correct"] is None),"invalid audit correctness")
            cost+=d["consumed_cost"];errors+=row["correct"] is False;misses+=row["correct"] is None
        return [cost,errors,misses]
    read=lambda n:json.loads((output/n).read_text())
    domain,certificate,global_certificate,selection,report=(read(n) for n in ("DOMAIN.json","CERTIFICATE.json","GLOBAL_CERTIFICATE.json","SELECTION.json","REPORT.json"))
    proof=P.verify_certificate(certificate,domain);P.verify_certificate(global_certificate)
    P.require(certificate["complete"] and global_certificate["complete"],"replay search unresolved")
    P.require(report["search_complete"] is True and report["domain_configurations"]==certificate["domain_configurations"]
              and report["frontier_vectors"]==len(certificate["frontier"]) and report["expanded_pairs"]==certificate["total_expansions"]
              and report["equivalent_frontier_configurations"]==sum(r["equivalent_count"] for r in certificate["frontier"])
              and report["certificate_check"]==proof,"reported finite search counts differ from checked certificate")
    ids=contract["split_ids"]["calibration"];groups=sorted({subjects[i] for i in ids});allowed=set(policies)|{"abstain"}
    P.require(domain["context"]["decision_archive_sha256"]==hashes["decisions.jsonl.gz"] and domain["context"]["metadata_archive_sha256"]==contract["source_archive_sha256"],"domain source identity mismatch")
    tables=0
    for current,group_names in ((domain,groups),(global_certificate["domain"],["all_subjects"])):
        P.require(current["metrics"]==["generated_tokens","errors","abstentions"] and current["context"]==domain["context"] and [g["id"] for g in current["groups"]]==group_names,"wrong domain groups/metrics")
        for g in current["groups"]:
            members=ids if g["id"]=="all_subjects" else [i for i in ids if subjects[i]==g["id"]]
            P.require({o["id"] for o in g["options"]}==allowed,"omitted finite policy option")
            for option in g["options"]:
                payload={"policy":policies.get(option["id"])}
                if g["id"]!="all_subjects": payload["population_ids"]=members
                P.require(option["values"]==tally("calibration",members,{s:option["id"] for s in groups}) and option["payload"]==payload,"metric table differs from original receipts")
                tables+=1
    expected_query={"upper_bounds":[{"coefficients":[1,0,0],"maximum":selection["mean_calibration_token_limit"]*len(ids)},
                                     {"coefficients":[0,10,1],"maximum":len(ids)}, {"coefficients":[0,0,1],"maximum":len(ids)-1}],
                    "lexicographic_minimize":["abstentions","errors","generated_tokens"]}
    for choice,cert in ((selection["route_choice"],certificate),(selection["global_choice"],global_certificate)):
        P.require(choice["query"]==expected_query and choice["certificate_sha256"]==cert["certificate_sha256"] and choice["domain_sha256"]==cert["domain_sha256"],"frozen query/certificate mismatch")
        feasible=[r for r in cert["frontier"] if all(sum(a*b for a,b in zip(v["coefficients"],r["values"]))<=v["maximum"] for v in expected_query["upper_bounds"])]
        best=min(feasible,key=lambda r:(r["values"][2],r["values"][1],r["values"][0],*r["choices"])) if feasible else None
        P.require(choice["selected"]==best and choice["finite_domain_optimum_established"]==(best is not None)
                  and choice["feasible"]==(best is not None) and choice["feasible_frontier_vectors"]==len(feasible)
                  and choice["statistical_or_universal_optimality"] is False,"false finite optimum")
    route=dict(zip(groups,selection["route_choice"]["selected"]["choices"])) if selection["route_choice"]["selected"] else {s:"abstain" for s in groups}
    global_id=selection["global_choice"]["selected"]["choices"][0] if selection["global_choice"]["selected"] else "abstain"
    P.require(selection["route"]==report["selected_route"]==route and selection["global_policy_id"]==report["selected_global_policy"]==global_id,"reported route mismatch")
    P.require(selection["per_question_limits"]=={s:policies[p]["budget"] if p!="abstain" else 0 for s,p in route.items()}
              and selection["statistical_risk_certified"] is False,"false runtime budget or risk claim")
    P.require(report["selection_sha256"]==P.file_digest(output/"SELECTION.json") and selection["evaluation_outcomes_read"] is False,"selection changed or used evaluation")
    for split in ("calibration","evaluation"):
        population=contract["split_ids"][split]
        for name,chosen_route in (("route",route),("global",{s:global_id for s in groups})):
            cost,errors,misses=tally(split,population,chosen_route);accepted=len(population)-misses
            expected_score={"problems":len(population),"accepted":accepted,"errors":errors,"correct":accepted-errors,"coverage":accepted/len(population),
                            "conditional_risk":errors/accepted if accepted else None,"correct_overall":(accepted-errors)/len(population),"generated_tokens":cost,"mean_generated_tokens":cost/len(population)}
            P.require(report["scores"][split][name]==expected_score,"reported score differs from receipts")
    P.require(all(report.get(k) is False for k in ("universal_pareto_optimality","SOTA_established","statistical_risk_certified","fresh_external_confirmation")),"overstated claim")
    return {"verified":True,"decision_records":len(records),"metric_options_recounted":tables,"domain_configurations":certificate["domain_configurations"],
            "certificate_check":proof,"constrained_choices_rechecked":2,"split_score_rows_recounted":4,"correctness_judgments_independently_recomputed":False,
            "optimizer_source_sha256":P.file_digest(P.__file__),"adapter_source_sha256":P.file_digest(__file__),"selection_sha256":report["selection_sha256"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("replay","audit"))
    parser.add_argument("receipts");parser.add_argument("metadata");parser.add_argument("output")
    parser.add_argument("--mean-token-budget",type=int,default=1024)
    args=parser.parse_args()
    result=replay(args.receipts,args.metadata,args.output,args.mean_token_budget) if args.command=="replay" else audit(args.output,args.receipts,args.metadata)
    print(json.dumps(result,indent=2))
