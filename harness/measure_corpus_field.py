"""Fresh, corpus-matched, prequential checkpoint evaluation.

Train is indexed in full. Validation selects mixture and update mode.
Test rows are independent of all preceding reported campaigns.
"""
import argparse,json,time,math
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import __version__ as transformers_version
from corpus_field import SuffixAtlas,Field,NAMES,BASE_GROUPS,fit_weights,likelihood_rows,online,merge,Evidence
from measure_state_portfolio import ROOT,MODELS,CONTRACT,START,END,FIT,sample,load,token_ids,baseline,report
from measure_pretrained_adaptation import atlas_for,sha
from pretrained_adaptation import PretrainedAtlas
from pretrained_portfolio import realize,augment_projection,rows
from deep_experiment import predictive,control,metric,experiment
from deep_response import response

DEEP_TEST=(131,286,431,798,1123,1252,1504,1606,1784,2212,2388,2648,3241,3437,3831,4027)
MODES=("static","bayes","share")
PSEUDO=(1.,16.,64.)

def data(path):
    return pq.read_table(path,columns=["text"]).column("text").to_pylist()

@torch.no_grad()
def neural(model,ids):
    out=model(input_ids=ids,use_cache=False,output_hidden_states=True)
    logits=out.logits[0].float()
    p=logits.double().softmax(-1).clamp_min(1e-250);p=p/p.sum(-1,keepdim=True)
    return logits,p.cpu().numpy(),out.hidden_states[-1][0]

def make_atlas(model,tok,train,vocab):
    t=time.perf_counter();docs=[]
    for i in range(0,len(train),256):
        docs.extend(tok(train[i:i+256],add_special_tokens=False,verbose=False)["input_ids"])
    a=SuffixAtlas(docs,vocab)
    eligible=[i for i,x in enumerate(train) if len(x)>=1600]
    ii=[eligible[(2*j+1)*len(eligible)//48] for j in range(24)]
    obs=np.zeros(vocab);exp=np.zeros(vocab)
    for i in ii:
        ids=token_ids(tok,train[i]);_,p,_=neural(model,ids)
        exp+=p[:-1].sum(0);obs+=np.bincount(ids[0,1:].numpy(),minlength=vocab)
    prior=2+500*a.unigram
    ratio=np.clip((obs+prior)/(exp+prior),.25,4.)
    return a,ratio,ii,time.perf_counter()-t

def calibrate(a,ratio,model,tok,validation,cal,sel):
    def get(ii):
        out=[]
        for i in ii:
            ids=token_ids(tok,validation[i]);_,p,_=neural(model,ids)
            out.append(likelihood_rows(a,ratio,p,ids[0].numpy()))
        return np.array(out)
    L=get(cal);S=get(sel);configs={}
    for name,ix in BASE_GROUPS.items():
        x=L[:,START-1:,ix].reshape(-1,len(ix));z=S[:,:,ix];choices=[]
        for pc in PSEUDO:
            w=fit_weights(x,pc)
            for mode in MODES:
                loss=sum(online(r,w,mode=mode,start=START) for r in z)
                choices.append(dict(prior=w.tolist(),mode=mode,pseudocount=pc,selection_loss=loss))
        best=min(range(len(choices)),key=lambda j:choices[j]["selection_loss"])
        configs[name]=dict(indices=list(ix),selected=best,choices=choices)
    return configs

def score(a,ratio,p,ids,configs):
    state=Field(a,ratio);state.reveal_initial(int(ids[0]))
    evidence={k:Evidence(v["choices"][v["selected"]]["prior"],v["choices"][v["selected"]]["mode"]) for k,v in configs.items()}
    loss={k:[] for k in evidence};correct={k:0 for k in evidence};seconds={k:0. for k in evidence};shared=0.
    for j in range(len(ids)-1):
        t=time.perf_counter();anc,f=state.factors(p[j]);y=int(ids[j+1]);L=np.array([z.probability(anc,y) for z in f]);shared+=time.perf_counter()-t
        for k,c in configs.items():
            t=time.perf_counter();ix=c["indices"];w=evidence[k].weights;l=L[ix];prob=float(w@l)
            if j+1>=START:
                q=merge(anc,[f[i] for i in ix],w)
                if abs(float(q[y])-prob)>1e-12 or abs(float(q.sum())-1)>1e-10:raise ArithmeticError("factorization")
                loss[k].append(-math.log(prob));correct[k]+=int(q.argmax()==y)
            observed=evidence[k].reveal(l)
            if abs(observed+math.log(prob))>1e-10:raise ArithmeticError("evidence transition mismatch")
            seconds[k]+=time.perf_counter()-t
        t=time.perf_counter();state.reveal(y);shared+=time.perf_counter()-t
    return {k:dict(nll_sum=sum(v),count=len(v),correct=correct[k],loss_micro=[round(x*1e6) for x in v],seconds=shared+seconds[k]) for k,v in loss.items()}

def main(args):
    torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True);torch.manual_seed(0)
    old=set(DEEP_TEST)
    for f in ("INITIAL","RESULTS"):
        old.update(json.loads((ROOT/f"out/pretrained-adaptation/{f}.json").read_text())["selected_rows"])
    for f in ("PORTFOLIO","PROJECTION","ADMITTED"):
        old.update(json.loads((ROOT/f"out/pretrained-adaptation/{f}_MANIFEST.json").read_text())["test_rows"])
    train=data(args.train);validation=data(args.validation)
    vi=[i for i,t in enumerate(validation) if len(t)>=1600]
    cal=vi[::2];sel=vi[1::2]
    test,ti=sample(args.test,args.windows,old)
    result=dict(schema="prlm.corpus-field.v1",train_sha256=sha(args.train),validation_sha256=sha(args.validation),test_sha256=sha(args.test),calibration_rows=cal,selection_rows=sel,test_rows=ti,excluded_test_rows=sorted(old),start=START,end=END,fit=FIT,names=NAMES,groups=BASE_GROUPS,threads=args.threads,versions=dict(torch=torch.__version__,transformers=transformers_version,numpy=np.__version__),models={})
    if args.resume:
        previous=json.loads(args.output.read_text())
        for k,v in result.items():
            if k!="models" and previous[k]!=json.loads(json.dumps(v)):raise ValueError("resume contract mismatch: "+k)
        result=previous
    def save():
        tmp=args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");tmp.replace(args.output)
    for key in MODELS:
        if key.split("/")[-1] not in args.models:continue
        record=result["models"].get(key)
        if record is not None:
            done=[x["row"] for x in record["rows"]]
            if done!=ti[:len(done)]:raise ValueError("resume row identity")
            if len(done)==len(ti):continue
        model,tok,ident=load(args.model_dir,key,MODELS[key]);identity=key+"@"+MODELS[key]+":"+ident["weight_sha256"]
        rs={m:PretrainedAtlas(model,atlas_for(model,m),identity) for m in CONTRACT["comparators"] if m not in ("unigram_cache","lora_last_projection","soft_prompt")}
        a,ratio,tr,build=make_atlas(model,tok,train,model.config.vocab_size)
        if record is None:
            cfg=calibrate(a,ratio,model,tok,validation,cal,sel)
            record={**ident,"corpus_tokens":a.token_count,"index_bytes":a.index.nbytes+a.tokens.nbytes+a.unigram.nbytes+a.first.nbytes,"build_seconds":build,"domain_train_rows":tr,"configs":cfg,"rows":[]}
            result["models"][key]=record;save()
        else:
            if any(record[k]!=v for k,v in ident.items()) or record["corpus_tokens"]!=a.token_count or record["domain_train_rows"]!=tr:raise ValueError("resume model identity")
            cfg=record["configs"]
        print("CALIBRATED",key,{k:round(v["choices"][v["selected"]]["selection_loss"]/(len(sel)*64),4) for k,v in cfg.items()},flush=True)
        for idx in ti[len(record["rows"]):]:
            ids=token_ids(tok,test[idx]);item=dict(row=idx,tokens=ids[0].tolist(),methods={})
            t=time.perf_counter();logits,p,h=neural(model,ids);cold=time.perf_counter()-t
            m=score(a,ratio,p,ids[0].numpy(),cfg)
            for k,v in m.items():v["seconds"]+=cold;item["methods"]["field_"+k]=v
            for k,fn in [("predictive_only",lambda:metric(predictive(logits,ids[0]),ids[0])),("suffix_cache",lambda:control(logits,ids[0])),("neural_cache",lambda:control(logits,ids[0],h))]:
                t=time.perf_counter();v=fn();v["seconds"]=cold+time.perf_counter()-t;item["methods"][k]=v
            t=time.perf_counter();f,hp,_=realize(model,identity,ids,full=False);aug=augment_projection(f,hp,ids[0].numpy())
            v=rows(aug,hp,ids[0].numpy(),start=START,share=0.,neural_mass=.2,anchor_mass=.4)
            v["seconds"]=time.perf_counter()-t;item["methods"]["projection_portfolio"]=v
            for method in CONTRACT["comparators"]:
                t=time.perf_counter();v=baseline(rs.get(method),model,ids,method,logits[None])
                v["seconds"]=time.perf_counter()-t+(cold if method in ("frozen","unigram_cache") else 0.);item["methods"][method]=v
            response(rs["frozen"],ids,item)
            record["rows"].append(item);save()
            print("TEST",key,idx,{k:round(v["nll_sum"]/v["count"],4) for k,v in item["methods"].items()},flush=True)
        del rs,model,a
    report(result);save()
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("model-dir","train","validation","test","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--windows",type=int,default=8);p.add_argument("--threads",type=int,default=2);p.add_argument("--models",nargs="+",default=["pythia-70m","SmolLM2-135M","gpt2"]);p.add_argument("--resume",action="store_true")
    main(p.parse_args())
