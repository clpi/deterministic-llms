"""Independent archived product-lattice and fitted-response metric audit."""
import argparse,json,math
from pathlib import Path
from pack_corpus_evidence import unpack

def read(p):return unpack(p) if p.stem.endswith("_MANIFEST") else json.loads(p.read_text())
def audit(d,complete=True):
    kind=d["schema"]
    if kind not in ("prlm.joint-computation.v1","prlm.response-fit.v1"):raise ValueError("schema")
    rows=d["test_rows"]
    if len(set(rows))!=len(rows) or set(rows)&set(d["excluded_test_rows"]):raise ValueError("row split")
    if kind.startswith("prlm.joint") and set(d["calibration_rows"])&set(d["selection_rows"]):raise ValueError("validation split")
    if complete and len(d["models"])!=3:raise ValueError("model count")
    result={}
    for key,r in d["models"].items():
        if [x["row"] for x in r["rows"]]!=rows[:len(r["rows"])] or complete and len(r["rows"])!=len(rows):raise ValueError("row identity")
        if kind.startswith("prlm.joint"):
            for k,cs in r["candidates"].items():
                if r["configs"][k]!=min(cs,key=lambda c:c["selection_loss"]):raise ValueError("validation selection")
            for k,pred in (("flat_global",lambda c:c["flat"]),("bayes",lambda c:c["shares"]==[0.,0.]),("axis_reset",lambda c:not c["flat"] and c["shares"]!=[0.,0.])):
                if r["configs"][k]!=min((x for x in r["candidates"]["all"] if pred(x)),key=lambda c:c["selection_loss"]):raise ValueError("transition selection")
        tally={};cert=[]
        for row in r["rows"]:
            if len(row["tokens"])!=128:raise ValueError("tokens")
            methods=row["methods"]
            for k,v in methods.items():
                if v["count"]!=64 or len(v["loss_micro"])!=64 or not 0<=v["correct"]<=64 or not math.isfinite(v["nll_sum"]):raise ValueError("metrics")
                if abs(v["nll_sum"]-sum(v["loss_micro"])/1e6)>32.0001e-6:raise ValueError("loss accounting")
                if v.get("min_bound_slack",0)<-1e-8:raise ValueError("path regret")
                tally.setdefault(k,[]).append(v["nll_sum"])
            meta=methods["meta"]
            for k,b in meta["regret_bound"].items():
                if b<0 or meta["nll_sum"]>methods[k]["nll_sum"]+b+1e-8:raise ValueError("meta regret")
            if kind.startswith("prlm.joint"):
                c=methods["all"]["certified_argmax"]
                if len(c)!=64 or any(not 1<=x["evaluated"]<=x["available"] or not 0<=x["remaining_mass"]<=1 for x in c):raise ValueError("certificate counts")
                cert.extend(c)
            else:
                rec=row["receipt"];g=rec["guard"];i=min(range(len(g)),key=lambda j:(g[j],j))
                if rec["coordinates"]!=rec["candidate_coordinates"][i] or rec["admitted"]!=bool(i):raise ValueError("guard admission")
                if any(a<b-1e-10 for a,b in zip(rec["surrogate_trace"],rec["surrogate_trace"][1:])):raise ValueError("trust region")
        result[key]={"nll":{k:sum(v)/(len(v)*64) for k,v in tally.items()},"rows":len(r["rows"])}
        if cert:result[key]["certified_worlds"]={"decisions":len(cert),"evaluated":sum(x["evaluated"] for x in cert),"available":sum(x["available"] for x in cert),"early":sum(x["evaluated"]<x["available"] for x in cert)}
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("path",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args();print(json.dumps(audit(read(a.path),not a.partial),sort_keys=True,indent=2))
