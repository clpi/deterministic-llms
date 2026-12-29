"""Audit archived corpus-field metrics; does not claim model replay."""
import argparse,json,math
import numpy as np
from pathlib import Path
from corpus_field import NAMES,BASE_GROUPS
from statistics import mean
from pack_corpus_evidence import unpack

def sign_flip(d):
    """Exact one-sided paired randomization probability under exchangeability."""
    if len(d)>22:raise ValueError("exact sign-flip enumeration limited to 22 paired units")
    observed=sum(d);sums=np.zeros(1,dtype=float)
    for x in d:sums=np.concatenate((sums-x,sums+x))
    return float(np.count_nonzero(sums>=observed-1e-12)/len(sums))

def audit(result,complete=True):
    if result["schema"]!="prlm.corpus-field.v1" or tuple(result["names"])!=NAMES:raise ValueError("schema")
    if result["groups"]!={k:list(v) for k,v in BASE_GROUPS.items()}:raise ValueError("groups")
    test=result["test_rows"];cal=result["calibration_rows"];sel=result["selection_rows"]
    if len(set(test))!=len(test) or set(test)&set(result["excluded_test_rows"]) or set(cal)&set(sel):raise ValueError("split")
    if complete and len(result["models"])<3:raise ValueError("incomplete model set")
    out={}
    for model,r in result["models"].items():
        for name,c in r["configs"].items():
            if c["indices"]!=list(BASE_GROUPS[name]):raise ValueError("indices")
            choices=c["choices"]
            if c["selected"]!=min(range(len(choices)),key=lambda j:choices[j]["selection_loss"]):raise ValueError("selection")
            for v in choices:
                p=v["prior"]
                if len(p)!=len(c["indices"]) or any(not math.isfinite(x) or x<=0 for x in p) or abs(sum(p)-1)>1e-9 or not math.isfinite(v["selection_loss"]):raise ValueError("prior")
        if (complete and [x["row"] for x in r["rows"]]!=test) or [x["row"] for x in r["rows"]]!=test[:len(r["rows"])]:raise ValueError("test identity")
        if not r["rows"]:continue
        names=set(r["rows"][0]["methods"]);n=result["end"]-result["start"]
        if not {"field_"+k for k in BASE_GROUPS}.issubset(names):raise ValueError("missing field ablation")
        for row in r["rows"]:
            if len(row["tokens"])!=result["end"] or row["methods"].keys()!=names:raise ValueError("comparability")
            for value in row["methods"].values():
                if value["count"]!=n or len(value["loss_micro"])!=n or not 0<=value["correct"]<=n or not math.isfinite(value["seconds"]) or value["seconds"]<0:raise ValueError("metric")
                if abs(sum(value["loss_micro"])/1e6-value["nll_sum"])>n*.500001e-6:raise ValueError("NLL accounting")
        score={m:mean(row["methods"][m]["nll_sum"]/n for row in r["rows"]) for m in names}
        pairs={}
        for m in sorted(names-{"field_all"}):
            d=[(row["methods"][m]["nll_sum"]-row["methods"]["field_all"]["nll_sum"])/n for row in r["rows"]]
            pairs[m]={"mean_nll_advantage":mean(d),"wins":sum(x>0 for x in d),"sign_flip_p":sign_flip(d)}
        # Holm step-down adjusted p values, all alternatives including ablations.
        order=sorted(pairs,key=lambda x:pairs[x]["sign_flip_p"]);last=0.
        for i,k in enumerate(order):
            last=max(last,min(1.,(len(order)-i)*pairs[k]["sign_flip_p"]))
            pairs[k]["holm_p"]=last
        out[model]={"nll":dict(sorted(score.items(),key=lambda x:x[1])),"field_all_comparisons":pairs,"rows":len(r["rows"])}
    return out

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("results",type=Path);a.add_argument("--partial",action="store_true");args=a.parse_args()
    data=unpack(args.results) if args.results.stem.endswith("_MANIFEST") else json.loads(args.results.read_text())
    print(json.dumps(audit(data,not args.partial),indent=2,sort_keys=True))
