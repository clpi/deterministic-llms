"""Pinned real checkpoint / held-out Wikitext qualification. No model downloads
in unit tests. The benchmark accepts local immutable model and dataset files.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer,__version__ as transformers_version
from activation_runtime import Frame
from adaptive_compute import Atlas,Axis,State,optimize
from computation_controls import Control
from parametric_activation import Plan,Rule
from pretrained_adaptation import PretrainedAtlas,PretrainedProblem,GradientStep,ProfileMemory,evaluate_held_out,cross_entropy

ROOT=Path(__file__).resolve().parent.parent
CONTRACT=json.loads((ROOT/"tasks/PRETRAINED_ADAPTATION.json").read_text())

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        while b:=f.read(2**20):h.update(b)
    return h.hexdigest()

def atlas_for(model,method):
    last=model.config.num_hidden_layers-1
    shift=Axis("late-shift",-128,128,Frame(Plan((Rule("shift",64,layer=last),))))
    slope=Axis("late-slope",-128,128,Frame(Plan((Rule("slope",64,layer=last),))))
    global_gain=Axis("global-gain",-128,128,Frame(Plan((Rule("gain",64),))))
    temp=Axis("readout",-128,128,Frame(controls=(Control("output",128),)))
    cross=Axis("coupled",-128,128,Frame(Plan((Rule("shift",32,layer=last),)),
            controls=(Control("mixer",-64,last),Control("ffn",64,last),Control("attention",64,last))))
    norm=Axis("norm",-128,128,Frame(controls=(Control("norm",64,last),)))
    axes=(temp,) if method in ("frozen","temperature","unigram_cache") else (shift,slope,global_gain) if method=="activation_gradient" else (temp,shift,slope,cross,norm,global_gain)
    if method in ("profiled_joint","robust_profiled_joint"):
        axes=(*axes,Axis("lexical-memory",0,160,Frame(controls=(Control("lexical_memory",256),))))
    return Atlas(axes)

def cache_eval(logits,ids,prefix_stop,fit_stop):
    # Standard convex neural LM + empirical unigram cache. Select mixture
    # coefficient from observed guard only, then prequentially update cache.
    def rows(start,stop,weight):
        all_losses=[]; correct=0
        for j in range(start,stop):
            counts=torch.bincount(ids[0,:j],minlength=logits.shape[-1]).float()
            p=logits[0,j-1].softmax(-1)*(1-weight)+weight*counts/counts.sum()
            target=ids[0,j]
            all_losses.append(float(-torch.log(p[target])))
            correct+=int(p.argmax()==target)
        return all_losses,correct
    weights=(0.,.025,.05,.1,.2,.4,.6)
    w=min(weights,key=lambda x:(sum(rows(fit_stop,prefix_stop,x)[0]),x))
    losses,correct=rows(prefix_stop,ids.shape[1],w)
    return {"nll_sum":sum(losses),"count":len(losses),"correct":correct,
            "loss_micro":[round(v*1_000_000) for v in losses],"mixture":w}

def gradient_baseline(model,ids,fit_stop,prefix_stop,method):
    """Two-step Adam on rank-4 last-projection LoRA or four virtual embeddings.
    Compare each state on observed guard; keep original model as an anchor.
    No original parameters receive gradients or updates.
    """
    prefix=ids[:,:prefix_stop]
    with torch.no_grad():
        baseline=model(input_ids=prefix,use_cache=False).logits.float()
        best=float(cross_entropy(baseline,prefix,fit_stop,prefix_stop))
    selection=None
    rank=4
    if method=="lora_last_projection":
        typ=model.config.model_type
        module=(model.transformer.h[-1].mlp.c_proj if typ=="gpt2" else
                model.gpt_neox.layers[-1].mlp.dense_4h_to_h if typ=="gpt_neox" else model.model.layers[-1].mlp.down_proj)
        conv=type(module).__name__=="Conv1D"
        d_in,d_out=(module.weight.shape if conv else tuple(reversed(module.weight.shape)))
        gen=torch.Generator().manual_seed(41)
        A=(torch.randn(d_in,rank,generator=gen)*.02).requires_grad_()
        B=torch.zeros(rank,d_out,requires_grad=True)
        params=(A,B)
        def forward(tokens):
            hook=module.register_forward_hook(lambda m,a,y:y+(a[0]@A)@B)
            try:return model(input_ids=tokens,use_cache=False).logits.float()
            finally:hook.remove()
        lr=.01
    else:
        prompt=model.get_input_embeddings()(prefix[:,:4]).detach().clone().requires_grad_()
        params=(prompt,)
        def forward(tokens):
            embed=model.get_input_embeddings()(tokens)
            return model(inputs_embeds=torch.cat((prompt,embed),dim=1),use_cache=False).logits.float()[:,4:]
        lr=.02
    opt=torch.optim.Adam(params,lr=lr)
    choices=[]
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        loss=cross_entropy(forward(prefix),prefix,1,fit_stop)
        loss.backward();opt.step()
        with torch.no_grad():
            guard=float(cross_entropy(forward(prefix),prefix,fit_stop,prefix_stop))
        choices.append(guard)
        if guard<best:
            best=guard;selection=tuple(p.detach().clone() for p in params)
    with torch.no_grad():
        if selection is None:row=model(input_ids=ids,use_cache=False).logits.float()
        else:
            for p,q in zip(params,selection):p.copy_(q)
            row=forward(ids)
        logits=row[:,prefix_stop-1:-1]
        targets=ids[:,prefix_stop:]
        loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),targets.flatten(),reduction="none")
    return {"nll_sum":float(loss.double().sum()),"count":targets.numel(),
            "correct":int((logits.argmax(-1)==targets).sum()),"loss_micro":[round(float(v)*1e6) for v in loss],
            "admitted":selection is not None,"guard":choices,
            "work":{"candidate_forwards":3,"gradient_forwards":2,"backwards":2,"heldout_forwards":1}}

def qualify(model_dir,dataset,out,models,windows,threads):
    torch.set_num_threads(threads);torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    all_rows=pq.read_table(dataset,columns=["text"]).column("text").to_pylist()
    eligible=[i for i,t in enumerate(all_rows) if len(t)>=1400]
    original={eligible[(i*(len(eligible)-1))//7] for i in range(8)}
    eligible=[i for i in eligible if i not in original]
    indices=[eligible[((2*i+1)*len(eligible))//(2*windows)] for i in range(windows)]
    results={"schema":"prlm.pretrained-adaptation.results.v1","contract":CONTRACT,
             "dataset_sha256":sha(dataset),"selected_rows":indices,"versions":{"torch":torch.__version__,"transformers":transformers_version,
             "numpy":np.__version__},"threads":threads,"windows":windows,"models":{}}
    out.parent.mkdir(parents=True,exist_ok=True)
    for key,revision in CONTRACT["models"].items():
        short=key.split("/")[-1]
        if models and short not in models:continue
        path=model_dir/short
        manifest=json.loads((path/"identity.json").read_text())
        if manifest!={"model":key,"revision":revision}:raise ValueError("model identity mismatch")
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager")
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        model_hash=sha(path/"model.safetensors")
        realizer_identity=key+"@"+revision+":"+model_hash
        rec={"revision":revision,"weight_sha256":model_hash,
             "file_sha256":{p.name:sha(p) for p in sorted(path.iterdir()) if p.is_file() and p.name not in ("identity.json","model.safetensors")},
             "parameter_count":sum(p.numel() for p in model.parameters()),"rows":[]}
        results["models"][key]=rec
        realizers={m:PretrainedAtlas(model,atlas_for(model,m),realizer_identity) for m in CONTRACT["comparators"] if m not in ("unigram_cache","lora_last_projection","soft_prompt")}
        fit_stop=CONTRACT["gradient_fit_stop"];prefix_stop=CONTRACT["observed_prefix_stop"];end=CONTRACT["held_out_stop"]
        for idx in indices:
            ids=tokenizer(all_rows[idx],add_special_tokens=False,truncation=True,max_length=end,return_tensors="pt").input_ids
            if ids.shape[1]!=end:raise ValueError("short frozen row")
            item={"row":idx,"tokens":ids[0].tolist(),"methods":{}}
            for method in CONTRACT["comparators"]:
                start=time.perf_counter()
                if method=="unigram_cache":
                    base=realizers["frozen"]
                    with torch.no_grad(): logits=base.logits(ids,(0,))
                    metric=cache_eval(logits,ids,prefix_stop,fit_stop)
                    metric.update(work={"candidate_forwards":0,"gradient_forwards":0,"backwards":0,"heldout_forwards":1})
                elif method in ("lora_last_projection","soft_prompt"):
                    metric=gradient_baseline(model,ids,fit_stop,prefix_stop,method)
                else:
                    r=realizers[method]
                    state=State((0,)*len(r.atlas.axes))
                    if method=="frozen":
                        selected=state.realize()
                        work={"candidate_forwards":0,"gradient_forwards":0,"backwards":0,"candidate_layer_calls":0,"candidate_readouts":0}
                    else:
                        problem=PretrainedProblem(r,ids[:,:prefix_stop],fit_stop,robust=method=="robust_profiled_joint")
                        proposals=(GradientStep(32),GradientStep(16)) if method.endswith("gradient") else (GradientStep(32),) if method=="joint_hybrid" else ()
                        scales=(32,8) if method in ("temperature","joint_pattern","joint_hybrid") else ()
                        budget=CONTRACT["candidate_budget"]
                        if method in ("profiled_joint","robust_profiled_joint"):
                            budget=CONTRACT["profiled_candidate_budget"]
                            proposals=(ProfileMemory(len(r.atlas.axes)-1),GradientStep(32),ProfileMemory(len(r.atlas.axes)-1),GradientStep(16),ProfileMemory(len(r.atlas.axes)-1))
                            scales=()
                        state,selected,receipt=optimize(problem,state,budget=budget,proposals=proposals,scales=scales)
                        work=receipt["work"]
                    metric=evaluate_held_out(r,ids,selected,prefix_stop)
                    metric.update(state=list(selected),work={**work,"heldout_forwards":1})
                    if method!="frozen":
                        metric.update(admitted_before=receipt["baseline"],admitted_after=receipt["result"],
                                      attempts=[{"state":a["state"],"objective":a["objective"],"method":a["method"]} for a in receipt["attempts"]],
                                      receipt_sha256=hashlib.sha256(json.dumps(receipt,sort_keys=True,separators=(",",":")).encode()).hexdigest())
                metric["seconds"]=time.perf_counter()-start
                item["methods"][method]=metric
            rec["rows"].append(item)
            print(key,idx,{m:round(v["nll_sum"]/v["count"],4) for m,v in item["methods"].items()},flush=True)
            out.write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
        summary={}
        for method in CONTRACT["comparators"]:
            rows=[r["methods"][method] for r in rec["rows"]]
            n=sum(r["count"] for r in rows)
            summary[method]={"nll":sum(r["nll_sum"] for r in rows)/n,"perplexity":math.exp(sum(r["nll_sum"] for r in rows)/n),
              "count":n,"correct":sum(r["correct"] for r in rows),"seconds":sum(r["seconds"] for r in rows),
              "work":{k:sum(r["work"].get(k,0) for r in rows) for k in sorted({k for r in rows for k in r["work"]})}}
        rec["summary"]=summary
        out.write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
        print("SUMMARY",key,{m:round(v["nll"],5) for m,v in summary.items()},flush=True)
        del realizers,model
    return results

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=ROOT/"out/pretrained-adaptation/RESULTS.json")
    parser.add_argument("--models",nargs="*")
    parser.add_argument("--windows",type=int,default=8)
    parser.add_argument("--threads",type=int,default=2)
    a=parser.parse_args()
    qualify(a.model_dir,a.dataset,a.output,a.models,a.windows,a.threads)
