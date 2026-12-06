"""Label-independent fixed GSM baselines on one complete validated GPU cohort.

The exact seeded question identities and every contributing source file must
match a separately produced provenance validator. All fixed policies are
reported; no test-selected winner is promoted to a deployed policy.
"""
import argparse
import json
from pathlib import Path
import evaluation_integrity as E
import fixed_math_baselines as B
import value as V
import value_fresh as F
import value_search as S


def predictions(methods, confidences):
    pools = F.fresh_traces({"methods": methods, "conf": confidences})
    pools["cot8+pal8"] = pools["cot8"] + pools["pal8"]
    rules = {**S.FLOOR, **{name + "@16": rule for name, rule in S.FLOOR16.items()}}
    result = {name: {"answer": S.aggregate(pools[pool], aggregator),
                     "solution_tokens": sum(t[3] for t in pools[pool])}
              for name, (pool, aggregator) in rules.items()}
    for side in ("cot", "pal"):
        method = methods[side + "-greedy"]
        result[side + "_greedy"] = {"answer": method["answers"][0], "solution_tokens": F.ntok(method["paths"][0])}
    return result


def validated(directory, validation, repo):
    cohort = validation.get("cohorts", {}).get("gsm8k:" + repo)
    if not cohort or cohort.get("errors") or not cohort.get("generation_complete") or not cohort.get("files"):
        raise ValueError("complete separately validated GSM cohort required")
    directory = Path(directory)
    for name, item in cohort["files"].items():
        path = directory / name
        if (Path(name).name != name or path.is_symlink() or not path.is_file()
                or B.sha(path) != item["sha256"]):
            raise ValueError("validated source identity differs: " + name)
    # E.load_unique searches recursively. Refuse any contributing file that is
    # absent from the validator's manifest, even an exact duplicate.
    bound_fresh = {name for name in cohort["files"] if name.startswith("fresh-") and name.endswith(".jsonl")}
    actual_fresh = {str(path.relative_to(directory)) for path in directory.rglob("fresh-*.jsonl")}
    if not bound_fresh or actual_fresh != bound_fresh:
        raise ValueError("unbound or missing GSM observation files")
    rows = E.load_unique(directory, "fresh-*.jsonl", lambda r:(r["repo"],r["index"]),
                         lambda r:r.get("amendment") == "VALUE_AMEND_12")
    if set(rows) != {(repo,i) for i in E.expected_indices("gsm8k",repo)}:
        raise ValueError("exact declared 400 GSM question identities required")
    return cohort, rows


def run(directory, validation_path, repo, output):
    validation = json.loads(Path(validation_path).read_text())
    cohort, rows = validated(directory, validation, repo)
    files = [__file__, E.__file__, B.__file__, V.__file__, F.__file__, S.__file__]
    hashes = {Path(path).name:B.sha(path) for path in files}
    results = [{"index":i,"policies":predictions(row["methods"],row["conf"])} for (_,i),row in sorted(rows.items())]
    for result in results:
        gold = rows[(repo,result["index"])]["gold"]
        for policy in result["policies"].values():
            policy["correct"] = bool(V.same(policy["answer"],gold))
    frozen_path = Path(__file__).resolve().parent.parent/"out/value/final/CERTIFY.json"
    frozen = json.loads(frozen_path.read_text())["frozen_base"][repo]
    report = {"schema":"prlm.fixed-gsm-baselines.v1","benchmark":"gsm8k","model":repo,
              "designation":"FIXED_POLICIES_ON_COMPLETE400_GPU_COHORT","generation_complete":True,
              "campaign_complete":validation.get("generation_complete",False),"control_passed":cohort["control_passed"],
              "controls":cohort["controls"],"source_pin":validation["source_pin"],"validation_sha256":B.sha(validation_path),
              "source_profile":validation["source_profile"],
              "input_files":cohort["files"],"model_inputs":cohort["model_inputs"],"source_sha256":hashes,
              "dataset_identities":cohort["phases"]["base"]["dataset_identities"],
              "population_ids":[r["index"] for r in results],
              "population_digest":E.population_fingerprint([("gsm8k",repo,r["index"]) for r in results]),
              "selection":"No fitting or test selection: all 15 fixed policies are reported.",
              "rules":{**S.FLOOR, **{name + "@16": rule for name, rule in S.FLOOR16.items()}},
              "historical_frozen_base":{"rule":frozen,"source_sha256":B.sha(frozen_path),
                                        "scope":"The fixed CERTIFY base name retained by amendment18, not a new fit on this cohort."},
              "all":B.summarize(results),"even":B.summarize([r for r in results if r["index"]%2==0]),
              "odd":B.summarize([r for r in results if r["index"]%2]),"predictions":results,
              "cost_scope":"Stored solution-generation tokens through first EOS inclusive; no inference of total compute, wall time or dollars.",
              "observed_collection_cost":cohort["cost"],"primary_claim_admissible":False,"SOTA_established":False,
              "generalization_established":False,"global_batch_invariance_established":False}
    validated(directory,validation,repo)
    if hashes != {Path(path).name:B.sha(path) for path in files}:
        raise ValueError("scoring source changed during execution")
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"output":str(output),"all":report["all"]}))
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory");p.add_argument("validation");p.add_argument("output")
    p.add_argument("--repo",default="Qwen/Qwen3-0.6B-Base")
    a=p.parse_args();run(a.directory,a.validation,a.repo,a.output)
