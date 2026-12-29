"""Independent arithmetic/evidence audit; does not rerun checkpoint inference."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
DIR=ROOT/"out/pretrained-adaptation"

def digest(x):return hashlib.sha256(x).hexdigest()

def pack(path,dest=DIR,prefix="PORTFOLIO"):
    result=json.loads(path.read_text())
    dest.mkdir(parents=True,exist_ok=True)
    records=result.pop("models");manifest=result
    manifest["models"]={}
    for key,rec in records.items():
        name=prefix+"_"+key.split("/")[-1]+".json"
        data=(json.dumps(rec,sort_keys=True,separators=(",",":"))+"\n").encode()
        (dest/name).write_bytes(data)
        manifest["models"][key]={"file":name,"sha256":digest(data)}
    (dest/(prefix+"_MANIFEST.json")).write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")

def close(a,b,tol=1e-7):
    if not (math.isfinite(a) and math.isfinite(b) and abs(a-b)<=tol):
        raise ValueError("arithmetic mismatch")

def audit(dest=DIR,prefix="PORTFOLIO"):
    m=json.loads((dest/(prefix+"_MANIFEST.json")).read_text())
    projection=prefix=="PROJECTION";admitted=prefix=="ADMITTED"
    expected="prlm.admitted-portfolio.results.v1" if admitted else "prlm.causal-projection.results.v1" if projection else "prlm.portfolio.results.v1"
    if m["schema"]!=expected:raise ValueError("schema")
    if len(set(m["test_rows"]))!=len(m["test_rows"]) or set(m["excluded_test_rows"])&set(m["test_rows"]):
        raise ValueError("overlapping held-out rows")
    if m["validation_sha256"]==m["test_sha256"]:raise ValueError("not separate splits")
    old=set()
    for f in ("INITIAL","RESULTS"):
        old.update(json.loads((DIR/(f+".json")).read_text())["selected_rows"])
    if projection or admitted:
        primary=json.loads((DIR/"PORTFOLIO_MANIFEST.json").read_text())
        if primary["test_rows"]!=(m["prior_test_rows"][0] if admitted else m["primary_test_rows"]):raise ValueError("primary exclusion mismatch")
        old.update(primary["test_rows"])
        if admitted:
            secondary=json.loads((DIR/"PROJECTION_MANIFEST.json").read_text())
            if secondary["test_rows"]!=m["prior_test_rows"][1]:raise ValueError("secondary exclusion mismatch")
            old.update(secondary["test_rows"])
    if old!=set(m["excluded_test_rows"]):raise ValueError("wrong exclusions")
    config_count=len(m["priors"] if admitted else m["configs"]);totals=[0.]*config_count
    if set(m["development"])!=set(m["models"]):raise ValueError("missing development model")
    for rec in m["development"].values():
        if [r["row"] for r in rec["rows"]]!=m["validation_rows"]:raise ValueError("validation row mismatch")
        for row in rec["rows"]:
            if len(row["loss"])!=config_count or any(not math.isfinite(x) or x<0 for x in row["loss"]):raise ValueError("bad development loss")
            for i,x in enumerate(row["loss"]):totals[i]+=x
    for a,b in zip(totals,m["validation_totals"]):close(a,b)
    chosen=min(range(config_count),key=lambda i:totals[i])
    if chosen!=m["selected_prior_index" if admitted else "selected_config_index"]:raise ValueError("configuration selection mismatch")
    share=0. if admitted else m["configs"][chosen][0]
    if admitted:
        replay=json.loads((dest/"ADMITTED_REPLAY.json").read_text())
        if replay["schema"]!="prlm.admitted-factor-replay.v1" or replay["manifest_sha256"]!=digest((dest/"ADMITTED_MANIFEST.json").read_bytes()) or set(replay["models"])!=set(m["models"]):
            raise ValueError("fitted factor replay identity")
    n=m["end"]-m["start"];count=0;leaves=0
    old_methods=set(json.loads((ROOT/"tasks/PRETRAINED_ADAPTATION.json").read_text())["comparators"])
    new_methods={"admitted_portfolio","projection_portfolio"} if admitted else {"projection_portfolio","projection_neural","portfolio_readout"} if projection else {"portfolio_full","portfolio_readout","portfolio_neural"}
    for key,ref in m["models"].items():
        p=dest/ref["file"]
        data=p.read_bytes()
        if digest(data)!=ref["sha256"]:raise ValueError("artifact digest")
        rec=json.loads(data)
        dev=m["development"][key]["identity"]
        if any(rec[x]!=dev[x] for x in ("revision","weight_sha256","files","parameters")):raise ValueError("checkpoint drift")
        if [r["row"] for r in rec["rows"]]!=m["test_rows"]:raise ValueError("test row mismatch")
        if not admitted and (rec["causality_probe"]["prob_max_abs"]>2e-4 or rec["causality_probe"]["hidden_max_abs"]>2e-2):raise ValueError("causality probe")
        if admitted:
            if [x["row"] for x in replay["models"][key]]!=m["test_rows"]:raise ValueError("fitted replay row mismatch")
            replay_rows={x["row"]:x["methods"] for x in replay["models"][key]}
        for row in rec["rows"]:
            if len(row["tokens"])!=m["end"] or set(row["methods"])!=old_methods|new_methods:raise ValueError("incomplete methods")
            count+=1
            for method,r in row["methods"].items():
                if r["count"]!=n or len(r["loss_micro"])!=n or not 0<=r["correct"]<=n:raise ValueError("metric counts")
                close(sum(r["loss_micro"])/1e6,r["nll_sum"],n*.5001e-6)
                if "before" in r and r["after"]>r["before"]:raise ValueError("admission regression")
                if method not in new_methods:continue
                num=r["checked_leaves"];leaves+=num
                if num!=len(r["leaf_nll"]) or num!=len(r["log_prior_at_cut"]) or num!=len(r["final_posterior"]):raise ValueError("leaf count")
                if any(p<0 or not math.isfinite(p) for p in r["final_posterior"]):raise ValueError("posterior")
                close(sum(r["final_posterior"]),1)
                close(sum(math.exp(x) for x in r["log_prior_at_cut"]),1)
                loss=r["nll_sum"];leaf=r["leaf_nll"]
                bounds=[-x-max(0,n-1)*math.log1p(-share) for x in r["log_prior_at_cut"]]
                slack=min(x+b-loss for x,b in zip(leaf,bounds))
                close(slack,r["min_bound_slack"])
                close(r["viterbi_joint_nll"]-loss,r["viterbi_slack"])
                if slack< -1e-7 or r["viterbi_slack"]< -1e-7:raise ValueError("path bound violation")
                if method=="admitted_portfolio":
                    if num!=104 or len(r["unmixed_factor_nll"])!=8:raise ValueError("admitted leaf domain")
                    for i,u in enumerate(r["unmixed_factor_nll"]):close(u,leaf[i*13])
                    for i,baseline in enumerate(("lora_last_projection","soft_prompt")):
                        evidence=replay_rows[row["row"]][baseline]
                        close(evidence["float32_replayed_nll"],row["methods"][baseline]["nll_sum"],1e-7)
                        close(evidence["old_float32_nll"],row["methods"][baseline]["nll_sum"],1e-7)
                        close(evidence["float64_factor_nll"],r["unmixed_factor_nll"][6+i],1e-8)
                        close(evidence["float64_replayed_nll"],r["unmixed_factor_nll"][6+i],1e-8)
                else:
                    i=min(range(num),key=leaf.__getitem__)
                    if i!=r["best_leaf"]:raise ValueError("best leaf index")
                    close(leaf[i],r["best_leaf_nll"]);close(bounds[i],r["best_leaf_regret_bound"])
        for method,s in rec["summary"].items():
            rows=[r["methods"][method] for r in rec["rows"]]
            close(sum(x["nll_sum"] for x in rows)/sum(x["count"] for x in rows),s["nll"])
            close(sum(x["seconds"] for x in rows),s["seconds"])
            if sum(x["count"] for x in rows)!=s["count"] or sum(x["correct"] for x in rows)!=s["correct"]:raise ValueError("summary count")
    return count,leaves

if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument("--pack",type=Path)
    a.add_argument("--prefix",choices=("PORTFOLIO","PROJECTION","ADMITTED"),default="PORTFOLIO")
    x=a.parse_args()
    if x.pack:pack(x.pack,prefix=x.prefix)
    print("verified actual-checkpoint windows and fixed-path bounds:",audit(prefix=x.prefix))
