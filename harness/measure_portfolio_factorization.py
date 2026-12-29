"""Isolated actual-checkpoint factorization diagnostic, not quality benchmark."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from measure_state_portfolio import MODELS,load
from pretrained_portfolio import realize
from state_portfolio import make_chart,causal_memory

def main(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    result={"schema":"prlm.portfolio.factorization.v1","threads":2,"pairs":5,"models":{}}
    for key,rev in MODELS.items():
        if a.models and key.split("/")[-1] not in a.models:continue
        model,tok,ident=load(a.model_dir,key,rev)
        ids=tok(("An incremental computation reuses its unchanged dependencies and validates the new state. ")*16,return_tensors="pt").input_ids[:,:128]
        factors,h,work=realize(model,key+"@"+rev,ids)
        f=make_chart(len(factors),neural_mass=.2,anchor_mass=.65)
        rec={**ident,"work":work,"rows":[]};result["models"][key]=rec
        for j in (32,64,128):
            p=factors[:,j-1];q=causal_memory(ids[0,:j].numpy(),h[:j],p.shape[-1])
            w=f.predictive_weights()
            def explicit():
                leaves=p[f.neural]*(1-f.strength[:,None])+q[f.memory]*f.strength[:,None]
                return w@leaves
            def factored():
                r=f.predict(p,q);f.cancel();return r
            x,y=explicit(),factored();err=float(np.max(np.abs(x-y)))
            if err>1e-12:raise ArithmeticError("mixture mismatch")
            cold=[];fast=[]
            for i in range(5):
                methods=((explicit,cold),(factored,fast)) if i%2==0 else ((factored,fast),(explicit,cold))
                for fn,times in methods:
                    t=time.perf_counter();fn();times.append(time.perf_counter()-t)
            rec["rows"].append({"tokens":j,"leaves":len(f.leaves),"neural_factors":len(p),"memory_factors":len(q),"vocabulary":p.shape[-1],
                "leaf_matrix_bytes":len(f.leaves)*p.shape[-1]*8,"factor_bytes":(len(p)+len(q))*p.shape[-1]*8,
                "max_abs_error":err,"explicit_seconds":cold,"factor_seconds":fast,"median_ratio":float(np.median(cold)/np.median(fast))})
            print(key,j,rec["rows"][-1]["median_ratio"],err,flush=True)
        a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
        del model,factors
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--model-dir",type=Path,required=True);a.add_argument("--output",type=Path,required=True);a.add_argument("--models",nargs="*");main(a.parse_args())
