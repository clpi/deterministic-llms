"""Actual fitted-proposal portfolio. New untouched test rows, fixed evidence cut."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from transformers import __version__ as transformers_version
from admitted_portfolio import evaluate
from pretrained_adaptation import PretrainedAtlas
from pretrained_portfolio import realize,augment_projection,rows
from measure_state_portfolio import ROOT,MODELS,START,END,FIT,CONTRACT,sample,load,token_ids,baseline,report
from measure_pretrained_adaptation import atlas_for,sha,gradient_baseline

PRIORS=((1.,)*8,(.15,.05,.05,.05,.05,.05,.45,.15),(.3,.05,.05,.05,.05,.05,.25,.2))
CONFIG=(0.,.2,.4)

def factors(model,identity,ids):
    t=time.perf_counter();f,h,work=realize(model,identity,ids,full=False);cold=time.perf_counter()-t
    t=time.perf_counter();aug=augment_projection(f,h,ids[0].numpy());project=time.perf_counter()-t
    fitted=[];metrics={}
    for method in ("lora_last_projection","soft_prompt"):
        t=time.perf_counter();metric,row=gradient_baseline(model,ids,FIT,START,method,return_logits=True)
        q=row[0].double().softmax(-1).clamp_min(1e-300);q=q/q.sum(-1,keepdim=True)
        fitted.append(q.cpu().numpy());metric["seconds"]=time.perf_counter()-t;metrics[method]=metric
    return f,h,aug,np.concatenate((aug,np.stack(fitted))),metrics,cold,project,work

def main(a):
    torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True);torch.manual_seed(0)
    primary=json.loads(a.prior_campaign.read_text());secondary=json.loads(a.projection_campaign.read_text())
    old=set(secondary["excluded_test_rows"])|set(secondary["test_rows"])
    vi_data,vi=sample(a.validation,a.dev_windows);test,ti=sample(a.test,a.test_windows,old)
    result={"schema":"prlm.admitted-portfolio.results.v1","validation_sha256":sha(a.validation),"test_sha256":sha(a.test),"validation_rows":vi,"test_rows":ti,"excluded_test_rows":sorted(old),"prior_test_rows":[primary["test_rows"],secondary["test_rows"]],"start":START,"end":END,"fit":FIT,
            "priors":PRIORS,"factor_names":["base","temperature_.85","temperature_1.15","ridge_.25","ridge_1","ridge_2","admitted_rank4_lora","admitted_soft_prompt"],"versions":{"torch":torch.__version__,"transformers":transformers_version,"numpy":np.__version__},"threads":a.threads,"timing_context":"may overlap preceding experiments; no isolated latency claim","models":{},"development":{}}
    def save():a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    keys=[k for k in MODELS if not a.models or k.split("/")[-1] in a.models]
    totals=np.zeros(len(PRIORS))
    for key in keys:
        m,tok,ident=load(a.model_dir,key,MODELS[key]);rs=[]
        for idx in vi:
            ids=token_ids(tok,vi_data[idx]);f,h,aug,p,_,_,_,_=factors(m,key+"@"+MODELS[key],ids)
            values=[evaluate(p,h,ids[0].numpy(),START,weights=w)["nll_sum"] for w in PRIORS]
            totals+=values;rs.append({"row":idx,"loss":values});print("ADMITTED DEV",key,idx,[round(x/64,4) for x in values],flush=True)
        result["development"][key]={"identity":ident,"rows":rs};save();del m
    ix=int(np.argmin(totals));prior=PRIORS[ix];result.update(selected_prior_index=ix,validation_totals=totals.tolist());save()
    print("ADMITTED CONFIG",prior,flush=True)
    for key in keys:
        m,tok,ident=load(a.model_dir,key,MODELS[key]);identity=key+"@"+MODELS[key]+":"+ident["weight_sha256"]
        rs={method:PretrainedAtlas(m,atlas_for(m,method),identity) for method in CONTRACT["comparators"] if method not in ("unigram_cache","lora_last_projection","soft_prompt")}
        record={**ident,"rows":[]};result["models"][key]=record
        for idx in ti:
            ids=token_ids(tok,test[idx]);f,h,aug,p,metrics,cold,project,work=factors(m,identity,ids)
            t=time.perf_counter();v=evaluate(p,h,ids[0].numpy(),START,weights=prior)
            v["seconds"]=time.perf_counter()-t+cold+project+sum(r["seconds"] for r in metrics.values());v["work"]={**work,"fitted_proposals":2,"gradient_forwards":4,"backwards":4}
            item={"row":idx,"tokens":ids[0].tolist(),"methods":{"admitted_portfolio":v,**metrics}}
            t=time.perf_counter();v=rows(aug,h,ids[0].numpy(),start=START,share=CONFIG[0],neural_mass=CONFIG[1],anchor_mass=CONFIG[2])
            v.update(seconds=time.perf_counter()-t+cold+project,work=work);item["methods"]["projection_portfolio"]=v
            t=time.perf_counter()
            with torch.no_grad():base=rs["frozen"].logits(ids,(0,))
            c=time.perf_counter()-t
            for method in CONTRACT["comparators"]:
                if method in metrics:continue
                t=time.perf_counter();v=baseline(rs.get(method),m,ids,method,base)
                v["seconds"]=time.perf_counter()-t+(c if method in ("frozen","unigram_cache") else 0.);item["methods"][method]=v
            record["rows"].append(item);save()
            print("ADMITTED TEST",key,idx,{k:round(v["nll_sum"]/v["count"],4) for k,v in item["methods"].items()},flush=True)
        del rs,m
    report(result);save()

if __name__=="__main__":
    a=argparse.ArgumentParser()
    for name in ("model-dir","validation","test","output","prior-campaign","projection-campaign"):a.add_argument("--"+name,type=Path,required=True)
    a.add_argument("--dev-windows",type=int,default=4);a.add_argument("--test-windows",type=int,default=4);a.add_argument("--threads",type=int,default=2);a.add_argument("--models",nargs="*")
    main(a.parse_args())
