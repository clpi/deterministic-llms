"""Recompute the comparison, including paired row bootstrap intervals."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = json.loads((ROOT/"tasks/PRETRAINED_ADAPTATION.json").read_text())
PIN = json.loads((ROOT/"out/pretrained-adaptation/RESULTS.json").read_text())
PHASES = dict(reference=CONTRACT["comparators"],
              deep=["deep_only","deep_predictive","predictive_only","suffix_cache","neural_cache"],
              response=["response_only","response_predictive"])


def require(ok):
    if not ok:
        raise ValueError("inconsistent deep benchmark evidence")


def verify_steering(record, identity):
    require(record["identity"] == identity)
    q = record["query"]
    grid = q["domains"]["s"]
    prompts = record["prompt_choices"]
    table = record["cold"]
    require(len(grid) == 13 and len(table) == len(prompts) and all(len(t)==13 for t in table))
    a,b = [prompts.index(c["prompt"]) for c in q["constraints"]]
    first,guard = [c["target"][0] for c in q["constraints"]]
    require(first != table[a][0] and guard == table[b][0] and grid[0] == q["origin"]["s"] == 0)
    valid = [k for j,k in enumerate(grid) if table[a][j]==first and table[b][j]==guard]
    answer = record["result"]
    require(answer["status"] == "minimum" and answer["ticks"]["s"] in valid)
    require(answer["cost"] == abs(answer["ticks"]["s"]) == min(map(abs,valid)))
    require(answer["traces"] == [[first],[guard]] and record["live"]["tokens"][0] == first)
    dynamic = record["dynamic"]
    target = dynamic["constraints"][0]["target"]
    solution = record["optimal"]
    paths = record["paths"]
    require(len(paths) == 9 and solution["status"] == "minimum" and target != paths[0]["trace"])
    options = dynamic["choices"]
    require(len(options) == 3 and len(solution["schedule"]) == 2)
    i,j = [options.index(s["ticks"]) for s in solution["schedule"]]
    require(paths[3*i+j]["trace"] == target and solution["traces"] == [target])
    require(sum(abs(options[k]["s"]) for k in (i,j)) == solution["cost"] ==
            min(p["cost"] for p in paths if p["trace"] == target))
    return answer["cost"],solution["cost"]


def report(directory):
    output = ["# Pretrained nonlinear reconfiguration results","",
              "All columns cover 16 passages with 64 held-out targets each. Lower loss is better.",
              "Seconds include selection and scoring. Concurrent CPU jobs shared this host.",
              "Use the paired replay measurements and layer counts for the execution comparison.",
              "See [protocol and limits](../../docs/DEEP_RECONFIGURATION.md).",""]
    indices = None
    for key, revision in CONTRACT["models"].items():
        short = key.split("/")[-1]
        data = {}
        tokens = None
        versions = None
        for phase, names in PHASES.items():
            record = json.loads((directory/f"{short}-{phase}.json").read_text())
            require(record["phase"] == phase and record["dataset"] == PIN["dataset_sha256"])
            require(record["model"] == f'{key}@{revision}:'+PIN["models"][key]["weight_sha256"])
            version = (record["torch"],record["transformers"])
            require(versions is None or version == versions)
            versions = version
            rows = record["rows"]
            idx = [r["row"] for r in rows]
            require(len(rows) == len(set(idx)) == 16 and not set(idx).intersection(PIN["selected_rows"]))
            require(indices is None or indices == idx)
            indices = idx
            sequences = [r["tokens"] for r in rows]
            require(all(len(s) == 128 for s in sequences) and (tokens is None or tokens == sequences))
            tokens = sequences
            require(all(set(r["methods"]) == set(names) for r in rows))
            for name in names:
                values = [r["methods"][name] for r in rows]
                for v in values:
                    require(v["count"] == len(v["loss_micro"]) == 64 and 0 <= v["correct"] <= 64)
                    require(abs(sum(v["loss_micro"])/1e6 - v["nll_sum"]) <= .000033)
                    require(0 < v["seconds"] < math.inf)
                data[name] = values
            if phase == "deep":
                replay = [r["replay"] for r in rows]
                trace = rows[0]["inverse"]
                expected = [[i,h] for i,h in enumerate(trace["cold"]) if h[1] == trace["target"][1]]
                require(trace["complete"] and trace["checked"] == len(trace["cold"]) == 9
                        and trace["matches"] == expected)
                for r in rows:
                    v = r["methods"]["deep_only"]
                    require(v["chosen"] == int(np.argmin(v["guard"])) and len(v["guard"]) == 9)
                require(all(w["checked"] == w["readouts"] == 9 and
                            0 < w["layers"] < w["cold_layers"] for w in replay))
        static, dynamic = verify_steering(json.loads((directory/f"{short}-steering.json").read_text()),
                                          record["model"])
        loss = {k:np.array([v["nll_sum"]/64 for v in vs]) for k,vs in data.items()}
        output += [f"## {short}","",
                   "|Method|NLL|Perplexity|Correct / 1024|Seconds|",
                   "|---|---:|---:|---:|---:|"]
        for k,vs in data.items():
            mean = loss[k].mean()
            correct = sum(v["correct"] for v in vs)
            seconds = sum(v["seconds"] for v in vs)
            output.append(f"|{k}|{mean:.5f}|{math.exp(mean):.3f}|{correct}|{seconds:.2f}|")
        n = sum(v["chosen"] != 0 for v in data["deep_only"])
        a = sum(w["cold_layers"] for w in replay)
        b = sum(w["layers"] for w in replay)
        tc = sum(w["cold_seconds"] for w in replay)
        ts = sum(w["shared_seconds"] for w in replay)
        ratio = median(w["cold_seconds"]/w["shared_seconds"] for w in replay)
        output += ["",f"The guard admitted edits on {n}/16 passages. All 144 prefix logits tensors",
                   f"matched full replay. Layer calls fell from {a} to {b}. Cold and shared runs took",
                   f"{tc:.2f} and {ts:.2f} seconds. Median paired speed ratio was {ratio:.2f}×.",
                   f"Cold enumeration confirmed the constructed guarded minimum of {static} ticks",
                   f"and a minimum total displacement of {dynamic} ticks for a two-step schedule.",
                   "", "Paired loss differences with descriptive 95% intervals follow. Negative favors the first method.",
                   "", "|First|Second|Difference|Interval|Passage wins|","|---|---|---:|---:|---:|"]
        sample = np.random.default_rng(33).integers(0,16,(10000,16))
        best = min(PHASES["reference"]+["suffix_cache","neural_cache"],key=lambda k:loss[k].mean())
        for first, second in [("deep_only","frozen"),("response_only","frozen"),
                              ("deep_predictive","predictive_only"),("response_predictive","predictive_only"),
                              ("deep_predictive",best),("response_predictive",best),("predictive_only",best)]:
            diff = loss[first]-loss[second]
            lo,hi = np.quantile(diff[sample].mean(axis=1),[.025,.975])
            output.append(f"|{first}|{second}|{diff.mean():+.5f}|[{lo:+.5f}, {hi:+.5f}]|{(diff<0).sum()}/16|")
        output.append("")
    return "\n".join(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory",type=Path,default=ROOT/"out/deep")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = report(args.directory)
    path = args.directory/"RESULTS.md"
    if args.check:
        require(result == path.read_text())
    else:
        path.write_text(result)
