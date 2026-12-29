"""Verify complete recalibration-free confirmation and clustered comparisons."""
import argparse,json,math
from pathlib import Path
from verify_corpus_field import sign_flip,audit
from pack_corpus_evidence import unpack
def read(p):return unpack(p) if p.stem.endswith("_MANIFEST") else json.loads(p.read_text())
def compare(rows):
    common=set.intersection(*(set(r["methods"]) for r in rows))
    nll={m:sum(r["methods"][m]["nll_sum"] for r in rows)/sum(r["methods"][m]["count"] for r in rows) for m in sorted(common)}
    ds={m:[(r["methods"][m]["nll_sum"]-r["methods"]["field_all"]["nll_sum"])/r["methods"][m]["count"] for r in rows] for m in sorted(common-{"field_all"})}
    return nll,ds
def statistics(ds):
    result={m:dict(mean_nll_advantage=sum(d)/len(d),wins=sum(x>0 for x in d),sign_flip_p=sign_flip(d)) for m,d in ds.items()}
    ordered=sorted(result,key=lambda m:result[m]["sign_flip_p"]);last=0.
    for i,m in enumerate(ordered):
        last=max(last,min(1.,(len(ordered)-i)*result[m]["sign_flip_p"]));result[m]["holm_p"]=last
    return result
def verify(primary,confirm,complete=True):
    if confirm["schema"]!="prlm.corpus-field.confirm.v1" or confirm["primary_rows"]!=primary["test_rows"] or confirm["train_sha256"]!=primary["train_sha256"] or confirm["test_sha256"]!=primary["test_sha256"]:raise ValueError("identity")
    reserve=confirm["reserve_rows"]
    if set(reserve)&(set(primary["test_rows"])|set(primary["excluded_test_rows"])) or len(reserve)!=len(set(reserve)):raise ValueError("reserve")
    if complete and confirm["models"].keys()!=primary["models"].keys():raise ValueError("models")
    result={};paired=[]
    for model,r in confirm["models"].items():
        p=primary["models"][model];rows=r["rows"]
        if [x["row"] for x in rows]!=reserve[:len(rows)] or complete and len(rows)!=len(reserve):raise ValueError("reserve identity")
        if r["weight_sha256"]!=p["weight_sha256"] or r["replayed_fields"]!=len(primary["test_rows"])*len(primary["groups"]) or r["max_nll_delta"]>1e-8:raise ValueError("replay")
        for row in rows:
            for v in row["methods"].values():
                if v["count"]!=64 or len(v["loss_micro"])!=64 or abs(v["nll_sum"]-sum(v["loss_micro"])/1e6)>32.001e-6:raise ValueError("metric")
        nll,ds=compare(p["rows"]+rows);stats=statistics(ds)
        if len(rows)==len(reserve):
            for m,v in r["combined"].items():
                for k,x in v.items():
                    if not math.isclose(x,stats[m][k],rel_tol=0.,abs_tol=1e-10):raise ValueError("combined evidence")
            paired.append(ds)
        result[model]=dict(rows=len(rows)+len(p["rows"]),nll=nll,comparisons=stats,replayed_fields=r["replayed_fields"],replay_max_abs=r["max_nll_delta"])
    if len(paired)==len(primary["models"]):
        common=set.intersection(*(set(d) for d in paired))
        # Same document is scored on each decoder: average within document,
        # rather than counting checkpoint copies as independent evidence.
        pooled={m:[sum(d[m][j] for d in paired)/len(paired) for j in range(len(reserve)+len(primary["test_rows"]))] for m in common}
        result["document_clustered"]=statistics(pooled)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("primary",type=Path);p.add_argument("confirm",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args();print(json.dumps(verify(read(a.primary),read(a.confirm),not a.partial),sort_keys=True,indent=2))
