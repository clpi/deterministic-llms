"""Observed-prefix trust-region response solve on fresh actual checkpoint rows."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from measure_corpus_field import data,make_atlas,neural,MODELS,START,END,load,token_ids,sha
from pretrained_adaptation import PretrainedAtlas
from measure_pretrained_adaptation import atlas_for
from response_fit import fit_actual
from joint_computation import evaluate
from deep_experiment import metric,predictive

def main(a):
    torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True);torch.manual_seed(0)
    primary=json.loads(a.primary.read_text());joint=json.loads(a.joint.read_text());train=data(a.train);test=data(a.test)
    if sha(a.train)!=primary["train_sha256"] or sha(a.test)!=primary["test_sha256"]:raise ValueError("dataset identity")
    excluded=set(primary["excluded_test_rows"])|set(primary["test_rows"])|set(joint["test_rows"])|{i for i,x in enumerate(test) if len(x)>=1600}
    eligible=[i for i,x in enumerate(test) if 1100<=len(x)<1600 and i not in excluded]
    ti=[eligible[(2*j+1)*len(eligible)//(2*a.windows)] for j in range(a.windows)]
    if len(set(ti))!=a.windows:raise ValueError("insufficient independent rows")
    training_texts=set(train)
    if any(test[i] in training_texts for i in ti):raise ValueError("exact train overlap")
    result=dict(schema="prlm.response-fit.v1",train_sha256=primary["train_sha256"],test_sha256=primary["test_sha256"],test_rows=ti,excluded_test_rows=sorted(excluded),models={})
    if a.output.exists():
        old=json.loads(a.output.read_text())
        if any(old[k]!=v for k,v in result.items() if k!="models"):raise ValueError("resume contract")
        result=old
    def save():a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    for key,r in primary["models"].items():
        if key.split("/")[-1] not in a.models:continue
        model,tok,ident=load(a.model_dir,key,MODELS[key]);identity=key+"@"+MODELS[key]+":"+ident["weight_sha256"];realizer=PretrainedAtlas(model,atlas_for(model,"frozen"),identity)
        atlas,ratio,_,_=make_atlas(model,tok,train,model.config.vocab_size)
        base=r["configs"]["all"];fc=base["choices"][base["selected"]];fprior=np.array(fc["prior"])
        common=dict(factors=list(base["indices"]),shares=[0.,.025 if fc["mode"]=="share" else 0.],static=fc["mode"]=="static")
        configs={"frozen_field":dict(worlds=[0],prior=[fprior.tolist()],**common),"fitted_field":dict(worlds=[1],prior=[fprior.tolist()],**common),
                 "admitted":dict(worlds=[0,1],prior=np.outer([.8,.2],fprior).tolist(),factors=list(base["indices"]),shares=[0.,.025 if fc["mode"]=="share" else 0.],static=fc["mode"]=="static")}
        record=result["models"].setdefault(key,dict(identity=ident,rows=[]))
        for idx in ti[len(record["rows"]):]:
            ids=token_ids(tok,test[idx]);t=time.perf_counter();logits,p,_=neural(model,ids);cold=time.perf_counter()-t
            t=time.perf_counter();fitted,receipt=fit_actual(realizer,ids);fit_time=time.perf_counter()-t
            q=fitted[0].double().softmax(-1).clamp_min(1e-250);q=(q/q.sum(-1,keepdim=True)).cpu().numpy()
            # Fitted program sees all 64 prefix observations; its predictions
            # must not receive retrospective evidence. Prefix emissions are
            # exactly those of the original frozen decoder.
            q[:START-1]=p[:START-1]
            t=time.perf_counter();methods=evaluate(atlas,ratio,np.stack((p,q)),ids[0].numpy(),configs);shared=time.perf_counter()-t
            for v in methods.values():v["shared_seconds"]=cold+fit_time+shared
            methods["frozen"]=dict(metric(logits.softmax(-1),ids[0]),seconds=cold)
            methods["fitted"]=dict(metric(torch.from_numpy(q),ids[0]),seconds=fit_time)
            methods["predictive"]=metric(predictive(logits,ids[0]),ids[0])
            record["rows"].append(dict(row=idx,tokens=ids[0].tolist(),receipt=receipt,methods=methods));save()
            print("FIT TEST",key,idx,receipt["coordinates"],{k:round(v["nll_sum"]/v["count"],4) for k,v in methods.items()},flush=True)
        del model,realizer,atlas
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("primary","joint","train","test","model-dir","output"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--windows",type=int,default=4);p.add_argument("--models",nargs="+",required=True);main(p.parse_args())
