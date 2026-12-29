import argparse,json,math,statistics
from pathlib import Path

def audit(d,complete=True):
    if d["schema"]!="prlm.certified-world-latency.v1":raise ValueError("schema")
    if complete and len(d["models"])!=3:raise ValueError("model coverage")
    result={}
    for key,m in d["models"].items():
        if [x["row"] for x in m["rows"]]!=d["test_rows"][:len(m["rows"])] or complete and len(m["rows"])!=len(d["test_rows"]):raise ValueError("row identity")
        trials=[]
        for r in m["rows"]:
            w=r["world_mass"]
            if len(w)!=5 or any(not math.isfinite(x) or x<0 for x in w) or abs(sum(w)-1)>1e-10 or len(r["trials"])!=2:raise ValueError("prior")
            for t in r["trials"]:
                f=t["full"];l=t["lazy"];decision=l["result"];ix=decision["evaluated"];mass=decision["remaining_mass"]
                if f["result"]!=decision["token"] or f["calls"]!=3 or not 1<=l["calls"]<=3:raise ValueError("actual decision or calls")
                if len(set(ix))!=len(ix) or not ix or any(not 0<=i<5 for i in ix) or abs(sum(w[i] for i in range(5) if i not in ix)-mass)>1e-10:raise ValueError("world mass")
                if mass>1e-12 and decision["margin"]<=mass+1e-12:raise ValueError("certificate bound")
                if any(not math.isfinite(t0["seconds"]) or t0["seconds"]<=0 for t0 in (f,l)):raise ValueError("clock")
                trials.append(t)
        if not trials:continue
        full=sum(t["full"]["seconds"] for t in trials);lazy=sum(t["lazy"]["seconds"] for t in trials)
        result[key]=dict(trials=len(trials),same_decisions=len(trials),full_calls=sum(t["full"]["calls"] for t in trials),lazy_calls=sum(t["lazy"]["calls"] for t in trials),
                         full_seconds=full,lazy_seconds=lazy,aggregate_speedup=full/lazy,median_paired_speedup=statistics.median(t["full"]["seconds"]/t["lazy"]["seconds"] for t in trials))
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("path",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args();print(json.dumps(audit(json.loads(a.path.read_text()),not a.partial),sort_keys=True,indent=2))
