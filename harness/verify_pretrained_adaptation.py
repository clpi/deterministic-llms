"""Independent scoring/coverage audit of stored actual-checkpoint observations.

This validates published arithmetic and protocol coverage, not the truth of
neural observations; reproduce with downloaded pinned checkpoints for that.
"""
import json
import math
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent

def verify(data,contract):
    if data["contract"]!=contract or set(data["models"])!=set(contract["models"]):
        raise ValueError("contract or model coverage mismatch")
    idx=data["selected_rows"]
    if len(idx)!=8 or len(set(idx))!=8:raise ValueError("row coverage mismatch")
    expected=contract["held_out_stop"]-contract["observed_prefix_stop"]
    for name,model in data["models"].items():
        if model["revision"]!=contract["models"][name] or len(model["weight_sha256"])!=64:
            raise ValueError("model identity")
        if [r["row"] for r in model["rows"]]!=idx:raise ValueError("model row coverage")
        if set(model["summary"])!=set(contract["comparators"]):raise ValueError("summary methods")
        for method in contract["comparators"]:
            rows=[]
            for row in model["rows"]:
                if len(row["tokens"])!=contract["held_out_stop"] or set(row["methods"])!=set(contract["comparators"]):
                    raise ValueError("row shape/method coverage")
                m=row["methods"][method]
                if (m["count"]!=expected or len(m["loss_micro"])!=expected
                        or not 0<=m["correct"]<=expected
                        or abs(m["nll_sum"]-sum(m["loss_micro"])/1e6)>expected*.5001e-6):
                    raise ValueError("invalid held-out metrics")
                if "admitted_before" in m:
                    if m["admitted_after"]>m["admitted_before"]:raise ValueError("admitted regression")
                    if len(m["attempts"])>contract.get("profiled_candidate_budget",contract["candidate_budget"]):
                        raise ValueError("resource bound")
                    if m["admitted_after"]!=min(a["objective"] for a in m["attempts"] if a["objective"] is not None):
                        raise ValueError("incumbent not minimum observed objective")
                rows.append(m)
            summary=model["summary"][method];n=expected*len(rows)
            nll=sum(x["nll_sum"] for x in rows)/n
            if summary["count"]!=n or summary["correct"]!=sum(x["correct"] for x in rows):
                raise ValueError("summary count")
            if abs(summary["nll"]-nll)>1e-12 or abs(summary["perplexity"]-math.exp(nll))>1e-10:
                raise ValueError("summary loss")
            if any(v!=sum(x["work"].get(k,0) for x in rows) for k,v in summary["work"].items()):
                raise ValueError("summary work")
    return True

def load(name):
    return json.loads((ROOT/name).read_text())

if __name__=="__main__":
    first=load("out/pretrained-adaptation/INITIAL.json")
    next_=load("out/pretrained-adaptation/RESULTS.json")
    verify(first,load("tasks/PRETRAINED_ADAPTATION_V1.json"))
    verify(next_,load("tasks/PRETRAINED_ADAPTATION.json"))
    if set(first["selected_rows"])&set(next_["selected_rows"]) or first["dataset_sha256"]!=next_["dataset_sha256"]:
        raise ValueError("overlapping campaign or dataset changed")
    print("48 checkpoint/windows; all methods, exact observed objective admissions, independent arithmetic and disjoint rows verified")
