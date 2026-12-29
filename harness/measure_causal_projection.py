"""Disjoint exploratory qualification of the analytic residual factors."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from transformers import __version__ as transformers_version
from pretrained_adaptation import PretrainedAtlas
from pretrained_portfolio import realize,rows,augment_projection,TEMPERATURES
from measure_state_portfolio import ROOT,MODELS,START,END,FIT,CONTRACT,sample,load,token_ids,baseline,report
from measure_pretrained_adaptation import atlas_for,sha

CONFIGS=tuple((0.,mass,anchor) for mass in (.2,.5) for anchor in (.4,.75))
READOUT=(0.,.2,.65) # frozen from the preceding independent validation campaign.
def score(f,h,ids,c,memory=True):
    s,m,a=c
    return rows(f,h,ids[0].numpy(),start=START,share=s,neural_mass=m,anchor_mass=a,memory=memory)

def main(a):
    torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True);torch.manual_seed(0)
    prev=json.loads(a.prior_campaign.read_text())
    excluded=set(prev["excluded_test_rows"])|set(prev["test_rows"])
    vi_data,vi=sample(a.validation,a.dev_windows)
    test,ti=sample(a.test,a.test_windows,excluded)
    result={"schema":"prlm.causal-projection.results.v1","validation_sha256":sha(a.validation),"test_sha256":sha(a.test),"validation_rows":vi,"test_rows":ti,"excluded_test_rows":sorted(excluded),"primary_test_rows":prev["test_rows"],"start":START,"end":END,"fit":FIT,
            "configs":CONFIGS,"readout_config":READOUT,"projection":{"gains":[.25,1.,2.],"ridge":.5,"bandwidth":4.,"capacity":64},"versions":{"torch":torch.__version__,"transformers":transformers_version,"numpy":np.__version__},"threads":a.threads,"timing_context":"concurrent with the preceding portfolio job; work and quality primary, wall times not isolated","models":{},"development":{}}
    def save():a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    totals=np.zeros(len(CONFIGS));keys=[k for k in MODELS if not a.models or k.split("/")[-1] in a.models]
    for key in keys:
        m,tok,ident=load(a.model_dir,key,MODELS[key]);rs=[]
        for idx in vi:
            ids=token_ids(tok,vi_data[idx]);f,h,_=realize(m,key+"@"+MODELS[key],ids,full=False)
            aug=augment_projection(f,h,ids[0].numpy())
            values=[score(aug,h,ids,c)["nll_sum"] for c in CONFIGS];totals+=values;rs.append({"row":idx,"loss":values})
            print("PROJECTION DEV",key,idx,[round(x/(END-START),4) for x in values],flush=True)
        result["development"][key]={"identity":ident,"rows":rs};save();del m
    choice=int(np.argmin(totals));config=CONFIGS[choice];result.update(selected_config_index=choice,validation_totals=totals.tolist());save()
    print("PROJECTION CONFIG",config,flush=True)
    for key in keys:
        m,tok,ident=load(a.model_dir,key,MODELS[key]);identity=key+"@"+MODELS[key]+":"+ident["weight_sha256"]
        rs={method:PretrainedAtlas(m,atlas_for(m,method),identity) for method in CONTRACT["comparators"] if method not in ("unigram_cache","lora_last_projection","soft_prompt")}
        record={**ident,"rows":[]};result["models"][key]=record
        for idx in ti:
            ids=token_ids(tok,test[idx]);item={"row":idx,"tokens":ids[0].tolist(),"methods":{}}
            t=time.perf_counter();f,h,work=realize(m,identity,ids,full=False);base_time=time.perf_counter()-t
            t=time.perf_counter();aug=augment_projection(f,h,ids[0].numpy());proj_time=time.perf_counter()-t
            if not record["rows"]:
                pt,ph,_=realize(m,identity,ids[:,:START],full=False);pa=augment_projection(pt,ph,ids[0,:START].numpy())
                err=float(np.max(np.abs(pa-aug[:,:START])));herr=float(np.max(np.abs(ph-h[:START])))
                if err>2e-4 or herr>2e-2:raise ArithmeticError((key,err,herr))
                record["causality_probe"]={"prob_max_abs":err,"hidden_max_abs":herr}
            for method,factors,c,mem in (("projection_portfolio",aug,config,True),("projection_neural",aug,config,False),("portfolio_readout",f,READOUT,True)):
                t=time.perf_counter();value=score(factors,h,ids,c,mem)
                value.update(seconds=time.perf_counter()-t+base_time+(proj_time if method.startswith("projection") else 0.),work={**work,"analytic_projection_steps":END if method.startswith("projection") else 0})
                item["methods"][method]=value
            t=time.perf_counter()
            with torch.no_grad():base=rs["frozen"].logits(ids,(0,))
            cold=time.perf_counter()-t
            for method in CONTRACT["comparators"]:
                t=time.perf_counter();value=baseline(rs.get(method),m,ids,method,base)
                value["seconds"]=time.perf_counter()-t+(cold if method in ("frozen","unigram_cache") else 0.)
                item["methods"][method]=value
            record["rows"].append(item);save()
            print("PROJECTION TEST",key,idx,{k:round(v["nll_sum"]/v["count"],4) for k,v in item["methods"].items()},flush=True)
        del rs,m
    report(result);save()

if __name__=="__main__":
    a=argparse.ArgumentParser()
    for name in ("model-dir","validation","test","output","prior-campaign"):a.add_argument("--"+name,type=Path,required=True)
    a.add_argument("--dev-windows",type=int,default=4);a.add_argument("--test-windows",type=int,default=4);a.add_argument("--threads",type=int,default=2);a.add_argument("--models",nargs="*")
    main(a.parse_args())
