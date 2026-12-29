"""Actual pretrained ranking of finite candidate programs against exhaustive oracle."""
import argparse,json,operator
from pathlib import Path
import numpy as np
import torch
from state_portfolio import make_chart,causal_memory
from pretrained_portfolio import realize,augment_projection
from verified_portfolio_search import search
from measure_state_portfolio import MODELS,load

# Small intentionally bounded pure computation language, no eval/exec.
PROGRAMS=(("x + y",operator.add),("x - y",operator.sub),("y - x",lambda x,y:y-x),
          ("x * y",operator.mul),("max(x,y)",max),("min(x,y)",min))
TASKS=("Return the sum of x and y.","Subtract y from x.","Subtract x from y.",
       "Return the product of x and y.","Return the larger of x and y.","Return the smaller of x and y.")
DOMAIN=tuple((x,y) for x in range(-3,4) for y in range(-3,4))

def posterior(f,h,ids):
    p=make_chart(len(f),share=0.,neural_mass=.2,anchor_mass=.65)
    for j in range(1,len(ids)):
        p.predict(f[:,j-1],causal_memory(ids[:j],h[:j],f.shape[-1]));p.reveal(int(ids[j]))
    x=p.predict(f[:,-1],causal_memory(ids,h,f.shape[-1]));p.cancel()
    return x

def main(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(0)
    result={"schema":"prlm.verified-portfolio.v1","domain":[[-3,3],[-3,3]],"programs":[p for p,_ in PROGRAMS],"tasks":TASKS,"models":{}}
    for key,rev in MODELS.items():
        if a.models and key.split("/")[-1] not in a.models:continue
        model,tok,ident=load(a.model_dir,key,rev);rec={**ident,"tasks":[]};result["models"][key]=rec
        for i,task in enumerate(TASKS):
            order=[(j*5+i*2+1)%6 for j in range(6)]
            letters="ABCDEF"
            prompt="Choose the correct function expression.\n"+task+"\n"+"\n".join(f"{letter}. {PROGRAMS[k][0]}" for letter,k in zip(letters,order))+"\nAnswer:"
            ids=tok(prompt,return_tensors="pt").input_ids
            labels=[tuple(tok.encode(" "+letter,add_special_tokens=False)) for letter in letters]
            if len(set(labels))!=6 or any(len(x)!=1 for x in labels):raise ValueError("diagnostic requires six single-token labels")
            lookup=dict(zip(labels,order));f,h,work=realize(model,key+"@"+rev,ids,full=False)
            tokens=ids[0].numpy();aug=augment_projection(f,h,tokens)
            probs={"frozen":f[0,-1],"portfolio_readout":posterior(f,h,tokens),"projection_portfolio":posterior(aug,h,tokens)}
            def verify(seq):
                k=lookup[seq]
                return all(PROGRAMS[k][1](x,y)==PROGRAMS[i][1](x,y) for x,y in DOMAIN)
            methods={}
            for name,p in probs.items():
                r=search(labels,lambda prefix:p,verify,max_nodes=1,max_checks=6)
                if r["status"]!="accepted":raise ArithmeticError("finite correct expression missing")
                methods[name]={"rank":len(r["checks"]),"search":r,"labels":[float(p[x[0]]) for x in labels]}
            rec["tasks"].append({"task":i,"prompt":prompt,"order":order,"labels":[list(p) for p in labels],"methods":methods,"work":work})
            print(key,i,{k:v["rank"] for k,v in methods.items()},flush=True)
        rec["summary"]={method:{str(b):sum(t["methods"][method]["rank"]<=b for t in rec["tasks"]) for b in (1,2,4,6)} for method in rec["tasks"][0]["methods"]}
        a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
        del model

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--model-dir",type=Path,required=True);parser.add_argument("--output",type=Path,required=True);parser.add_argument("--models",nargs="*")
    main(parser.parse_args())
