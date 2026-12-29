import json,math,operator
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
OPS=(operator.add,operator.sub,lambda x,y:y-x,operator.mul,max,min)

def audit(path=ROOT/"out/pretrained-adaptation/VERIFIED_PORTFOLIO.json"):
    r=json.loads(path.read_text())
    if r["schema"]!="prlm.verified-portfolio.v1" or r["domain"]!=[[-3,3],[-3,3]]:raise ValueError("contract")
    count=0
    for m,rec in r["models"].items():
        if [t["task"] for t in rec["tasks"]]!=list(range(6)):raise ValueError("task coverage")
        for t in rec["tasks"]:
            count+=1
            if sorted(t["order"])!=list(range(6)) or len({tuple(s) for s in t["labels"]})!=6:raise ValueError("language")
            correct=[i for i,k in enumerate(t["order"]) if all(OPS[k](x,y)==OPS[t["task"]](x,y) for x in range(-3,4) for y in range(-3,4))]
            if len(correct)!=1:raise ValueError("oracle uniqueness")
            for method,v in t["methods"].items():
                p=v["labels"]
                if len(p)!=6 or any(not math.isfinite(x) or x<=0 for x in p) or sum(p)>1.000000001:raise ValueError("probability")
                order=sorted(range(6),key=lambda i:(-p[i],t["labels"][i]))
                rank=order.index(correct[0])+1
                s=v["search"]
                if rank!=v["rank"] or s["status"]!="accepted" or s["expanded"]!=1 or len(s["checks"])!=rank or s["tokens"]!=t["labels"][correct[0]]:raise ValueError("rank")
                for i,check in zip(order,s["checks"]):
                    if check["tokens"]!=t["labels"][i] or check["passed"]!=(i==correct[0]) or not math.isclose(check["nll"],-math.log(p[i]),rel_tol=1e-10):raise ValueError("receipt")
        for method,coverage in rec["summary"].items():
            for b,v in coverage.items():
                if v!=sum(t["methods"][method]["rank"]<=int(b) for t in rec["tasks"]):raise ValueError("summary")
    return count
if __name__=="__main__":print("verified finite candidate tasks:",audit())
