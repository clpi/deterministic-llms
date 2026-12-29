"""Confirm frozen calibration on every remaining eligible, unused test row.

Also replays the original field on its original rows using the shared
log-domain posterior (the first campaign used an equivalent direct filter).
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from measure_corpus_field import data,neural,make_atlas,score,MODELS,START,END,load,token_ids,sha
from measure_pretrained_adaptation import atlas_for
from pretrained_adaptation import PretrainedAtlas
from deep_response import response
from deep_experiment import metric,predictive
from pretrained_portfolio import realize,augment_projection,rows
from verify_corpus_field import sign_flip

def main(a):
    torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True);torch.manual_seed(0)
    primary=json.loads(a.primary.read_text());train=data(a.train);test=data(a.test)
    if sha(a.train)!=primary["train_sha256"] or sha(a.test)!=primary["test_sha256"]:raise ValueError("data identity")
    old=set(primary["excluded_test_rows"])|set(primary["test_rows"])
    reserve=[i for i,t in enumerate(test) if len(t)>=1600 and i not in old]
    training_texts=set(train)
    if any(test[i] in training_texts for i in primary["test_rows"]+reserve):raise ValueError("exact train overlap")
    result=dict(schema="prlm.corpus-field.confirm.v1",train_sha256=primary["train_sha256"],test_sha256=primary["test_sha256"],primary_rows=primary["test_rows"],reserve_rows=reserve,models={})
    if a.output.exists():
        prev=json.loads(a.output.read_text())
        if any(prev[k]!=result[k] for k in ("schema","train_sha256","test_sha256","primary_rows","reserve_rows")):raise ValueError("resume identity")
        result=prev
    def save():a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    for key,r in primary["models"].items():
        if key.split("/")[-1] not in a.models or len(r["rows"])!=len(primary["test_rows"]):continue
        if key in result["models"] and len(result["models"][key]["rows"])==len(reserve):continue
        model,tok,id0=load(a.model_dir,key,MODELS[key]);identity=key+"@"+MODELS[key]+":"+id0["weight_sha256"]
        if any(r[k]!=v for k,v in id0.items()):raise ValueError("checkpoint identity")
        realizer=PretrainedAtlas(model,atlas_for(model,"frozen"),identity)
        atlas,ratio,trainrows,build=make_atlas(model,tok,train,model.config.vocab_size)
        if trainrows!=r["domain_train_rows"] or atlas.token_count!=r["corpus_tokens"]:raise ValueError("corpus identity")
        replay=0.;replayed=0
        for prior in r["rows"]:
            ids=token_ids(tok,test[prior["row"]]);_,p,_=neural(model,ids)
            if ids[0].tolist()!=prior["tokens"]:raise ValueError("token identity")
            m=score(atlas,ratio,p,ids[0].numpy(),r["configs"])
            for name,v in m.items():
                expected=prior["methods"]["field_"+name];replay=max(replay,abs(v["nll_sum"]-expected["nll_sum"]))
                if abs(v["nll_sum"]-expected["nll_sum"])>1e-8 or v["correct"]!=expected["correct"] or max(abs(x-y) for x,y in zip(v["loss_micro"],expected["loss_micro"]))>1:raise ArithmeticError("shared filter replay")
                replayed+=1
        rec=result["models"].setdefault(key,dict(weight_sha256=id0["weight_sha256"],replayed_fields=replayed,max_nll_delta=replay,rows=[]));save()
        for idx in reserve[len(rec["rows"]):]:
            ids=token_ids(tok,test[idx]);t=time.perf_counter();logits,p,h=neural(model,ids);cold=time.perf_counter()-t
            methods={"field_"+k:v for k,v in score(atlas,ratio,p,ids[0].numpy(),r["configs"]).items()}
            for v in methods.values():v["seconds"]+=cold
            methods["frozen"]={**metric(logits.softmax(-1),ids[0]),"seconds":cold}
            t=time.perf_counter();methods["predictive_only"]={**metric(predictive(logits,ids[0]),ids[0]),"seconds":cold+time.perf_counter()-t}
            item=dict(row=idx,tokens=ids[0].tolist(),methods=methods)
            response(realizer,ids,item)
            t=time.perf_counter();f,hp,_=realize(model,identity,ids,full=False);aug=augment_projection(f,hp,ids[0].numpy())
            v=rows(aug,hp,ids[0].numpy(),start=START,share=0.,neural_mass=.2,anchor_mass=.4);v["seconds"]=time.perf_counter()-t;methods["projection_portfolio"]=v
            rec["rows"].append(item);save()
            print("CONFIRM",key,idx,{k:round(v["nll_sum"]/v["count"],4) for k,v in methods.items()},flush=True)
        common=set.intersection(*(set(row["methods"]) for row in r["rows"]+rec["rows"]))
        rr=r["rows"]+rec["rows"];summary={}
        for name in sorted(common-{"field_all"}):
            d=[(row["methods"][name]["nll_sum"]-row["methods"]["field_all"]["nll_sum"])/row["methods"][name]["count"] for row in rr]
            summary[name]=dict(mean_nll_advantage=float(np.mean(d)),wins=sum(x>0 for x in d),sign_flip_p=sign_flip(d))
        rec["combined"]=summary;save()
        print("CONFIRMED",key,"replay",replay,"matched",summary["field_matched_corpus_mixture"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("primary","train","test","model-dir","output"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--models",nargs="+",required=True);main(p.parse_args())
