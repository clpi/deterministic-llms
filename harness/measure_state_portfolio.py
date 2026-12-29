"""Independent validation tuning and held-out actual-checkpoint qualification."""
import argparse
import json
from pathlib import Path
import time
import math
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,__version__ as transformers_version
from adaptive_compute import State,optimize
from pretrained_adaptation import PretrainedAtlas,PretrainedProblem,GradientStep,ProfileMemory,evaluate_held_out
from pretrained_portfolio import realize,rows,STATES,TEMPERATURES
from measure_pretrained_adaptation import CONTRACT,atlas_for,cache_eval,gradient_baseline,sha

ROOT=Path(__file__).resolve().parent.parent
MODELS={**CONTRACT["models"],"EleutherAI/pythia-410m":"9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"}
CONFIGS=tuple((share,mass,anchor) for share in (0.,.03125) for mass in (.2,.5,.8) for anchor in (.65,))
START=64
END=128
FIT=40
def sample(path,n,exclude=()):
    data=pq.read_table(path,columns=["text"]).column("text").to_pylist()
    eligible=[i for i,t in enumerate(data) if len(t)>=1600 and i not in exclude]
    if len(eligible)<n:raise ValueError("insufficient rows")
    ix=[eligible[(2*i+1)*len(eligible)//(2*n)] for i in range(n)]
    return data,ix

def load(model_dir,key,revision):
    path=model_dir/key.split("/")[-1]
    if json.loads((path/"identity.json").read_text())!={"model":key,"revision":revision}:
        raise ValueError("wrong checkpoint")
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval()
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    return model,tok,{"revision":revision,"weight_sha256":sha(path/"model.safetensors"),"files":{p.name:sha(p) for p in sorted(path.iterdir()) if p.is_file() and p.name!="model.safetensors"},"parameters":sum(p.numel() for p in model.parameters())}

def token_ids(tok,text):
    x=tok(text,return_tensors="pt",add_special_tokens=False,truncation=True,max_length=END).input_ids
    if x.shape[1]!=END:raise ValueError("short row")
    return x

def run_portfolio(f,h,ids,config,*,memory=True,full=True):
    s,m,a=config
    return rows(f if full else f[:len(TEMPERATURES)],h,ids[0].numpy(),start=START,share=s,neural_mass=m,anchor_mass=a,memory=memory)

def baseline(r,model,ids,method,frozen):
    if method=="unigram_cache":
        metric=cache_eval(frozen,ids,START,FIT);metric["work"]={"heldout_forwards":1};return metric
    if method in ("lora_last_projection","soft_prompt"):return gradient_baseline(model,ids,FIT,START,method)
    state=State((0,)*len(r.atlas.axes))
    if method=="frozen":
        targets=ids[:,START:]
        lp=frozen[:,START-1:-1]
        losses=torch.nn.functional.cross_entropy(lp.reshape(-1,lp.shape[-1]),targets.reshape(-1),reduction="none")
        return {"nll_sum":float(losses.double().sum()),"count":targets.numel(),"correct":int((lp.argmax(-1)==targets).sum()),"loss_micro":[round(float(x)*1e6) for x in losses],"work":{"heldout_forwards":1}}
    problem=PretrainedProblem(r,ids[:,:START],FIT,robust=method=="robust_profiled_joint")
    proposals=(GradientStep(32),GradientStep(16)) if method.endswith("gradient") else (GradientStep(32),) if method=="joint_hybrid" else ()
    scales=(32,8) if method in ("temperature","joint_pattern","joint_hybrid") else ()
    budget=CONTRACT["candidate_budget"]
    if method in ("profiled_joint","robust_profiled_joint"):
        budget=CONTRACT["profiled_candidate_budget"];i=len(r.atlas.axes)-1
        proposals=(ProfileMemory(i),GradientStep(32),ProfileMemory(i),GradientStep(16),ProfileMemory(i));scales=()
    state,z,receipt=optimize(problem,state,budget=budget,proposals=proposals,scales=scales)
    metric=evaluate_held_out(r,ids,z,START)
    metric.update(work={**receipt["work"],"heldout_forwards":1},state=list(z),before=receipt["baseline"],after=receipt["result"])
    return metric

def report(result):
    for k,v in result["models"].items():
        methods=v["rows"][0]["methods"]
        v["summary"]={}
        for m in methods:
            rs=[r["methods"][m] for r in v["rows"]]
            n=sum(r["count"] for r in rs)
            v["summary"][m]={"nll":sum(r["nll_sum"] for r in rs)/n,"count":n,"correct":sum(r["correct"] for r in rs),"seconds":sum(r["seconds"] for r in rs)}
        print("SUMMARY",k,{m:round(v["nll"],5) for m,v in v["summary"].items()},flush=True)

def qualify(args):
    torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    old=set()
    for f in ("INITIAL","RESULTS"):
        old.update(json.loads((ROOT/f"out/pretrained-adaptation/{f}.json").read_text())["selected_rows"])
    validation,vi=sample(args.validation,args.dev_windows)
    test,ti=sample(args.test,args.test_windows,old)
    result={"schema":"prlm.portfolio.results.v1","validation_sha256":sha(args.validation),"test_sha256":sha(args.test),"validation_rows":vi,"test_rows":ti,"excluded_test_rows":sorted(old),"start":START,"end":END,"fit":FIT,
            "states":STATES,"temperatures":TEMPERATURES,"configs":CONFIGS,"versions":{"torch":torch.__version__,"transformers":transformers_version,"numpy":np.__version__},"threads":args.threads,"models":{},"development":{}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    keys=[k for k in MODELS if not args.models or k.split("/")[-1] in args.models]
    # Globally select one config using validation only, not a per-test model or row.
    if args.resume:
        saved=json.loads(args.output.read_text())
        for field in ("schema","validation_sha256","test_sha256","validation_rows","test_rows","excluded_test_rows","start","end","fit","states","temperatures","configs","versions","threads"):
            if saved[field]!=json.loads(json.dumps(result[field])):raise ValueError("resume contract mismatch: "+field)
        if set(saved["development"])!=set(keys):raise ValueError("resume requires completed validation")
        result=saved
    totals=np.zeros(len(CONFIGS))
    for key in keys:
        if args.resume:
            rows0=result["development"][key]["rows"]
            if [r["row"] for r in rows0]!=vi:raise ValueError("resume validation rows")
            for row in rows0:totals+=row["loss"]
            continue
        model,tok,ident=load(args.model_dir,key,MODELS[key]);seq=[]
        for idx in vi:
            ids=token_ids(tok,validation[idx]);f,h,work=realize(model,key+"@"+MODELS[key],ids)
            values=[run_portfolio(f,h,ids,c)["nll_sum"] for c in CONFIGS]
            totals+=values;seq.append({"row":idx,"loss":values})
            print("DEV",key,idx,[round(x/(END-START),4) for x in values],flush=True)
            del f,h
        result["development"][key]={"identity":ident,"rows":seq};save()
        del model
    choice=int(np.argmin(totals));config=CONFIGS[choice]
    if args.resume and (choice!=result["selected_config_index"] or not np.allclose(totals,result["validation_totals"],rtol=0,atol=1e-8)):
        raise ValueError("resume validation selection drift")
    result["selected_config_index"]=choice;result["validation_totals"]=totals.tolist();save()
    print("SELECTED VALIDATION ONLY",config,totals.tolist(),flush=True)
    for key in keys:
        existing=result["models"].get(key)
        done=[] if existing is None else [r["row"] for r in existing["rows"]]
        if done!=ti[:len(done)]:raise ValueError("resume test rows")
        if len(done)==len(ti):continue
        model,tok,ident=load(args.model_dir,key,MODELS[key]);identity=key+"@"+MODELS[key]+":"+ident["weight_sha256"]
        realizers={m:PretrainedAtlas(model,atlas_for(model,m),identity) for m in CONTRACT["comparators"] if m not in ("unigram_cache","lora_last_projection","soft_prompt")}
        if existing is None:record={**ident,"rows":[]};result["models"][key]=record
        else:
            record=existing
            if any(record[k]!=v for k,v in ident.items()):raise ValueError("resume checkpoint drift")
        for idx in ti[len(done):]:
            ids=token_ids(tok,test[idx]);item={"row":idx,"tokens":ids[0].tolist(),"methods":{}}
            t=time.perf_counter();f,h,work=realize(model,identity,ids);compute=time.perf_counter()-t
            if not record["rows"]:
                pt,ph,_=realize(model,identity,ids[:,:START])
                # Kernel shapes can change rounding; causal consistency is tested
                # numerically and not asserted to be bitwise across shapes.
                err=float(np.max(np.abs(pt-f[:,:START])))
                hidden_err=float(np.max(np.abs(ph-h[:START])))
                if err>2e-4 or hidden_err>2e-2:raise ArithmeticError((key,err,hidden_err))
                record["causality_probe"]={"prob_max_abs":err,"hidden_max_abs":hidden_err}
                del pt,ph
            t=time.perf_counter();rf,rh,rwork=realize(model,identity,ids,full=False);rcompute=time.perf_counter()-t
            for m,mem,full in (("portfolio_full",True,True),("portfolio_readout",True,False),("portfolio_neural",False,True)):
                t=time.perf_counter();metric=run_portfolio(f if full else rf,h if full else rh,ids,config,memory=mem,full=full)
                metric.update(seconds=time.perf_counter()-t+(compute if full else rcompute),work=work if full else rwork)
                item["methods"][m]=metric
            t=time.perf_counter()
            with torch.no_grad():frozen=realizers["frozen"].logits(ids,(0,))
            cold_time=time.perf_counter()-t
            for method in CONTRACT["comparators"]:
                t=time.perf_counter();metric=baseline(realizers.get(method),model,ids,method,frozen)
                metric["seconds"]=time.perf_counter()-t+(cold_time if method in ("frozen","unigram_cache") else 0.)
                item["methods"][method]=metric
            record["rows"].append(item);save()
            print("TEST",key,idx,{m:round(v["nll_sum"]/v["count"],4) for m,v in item["methods"].items()},flush=True)
            del f,h,rf,rh,frozen
        del realizers,model
    report(result);save()
    return result

if __name__=="__main__":
    a=argparse.ArgumentParser()
    for name in ("model-dir","validation","test","output"):a.add_argument("--"+name,type=Path,required=True)
    a.add_argument("--dev-windows",type=int,default=6);a.add_argument("--test-windows",type=int,default=12)
    a.add_argument("--models",nargs="*");a.add_argument("--threads",type=int,default=2);a.add_argument("--resume",action="store_true")
    qualify(a.parse_args())
