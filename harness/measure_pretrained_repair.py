"""Paired actual-checkpoint fixed-context suffix-repair qualification."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from activation_runtime import Frame
from adaptive_compute import Atlas,Axis
from computation_controls import Control
from parametric_activation import Plan,Rule
from pretrained_adaptation import PretrainedAtlas,FrozenPrefix
from measure_pretrained_adaptation import CONTRACT,sha

def run(model_dir,output,threads=2):
    torch.set_num_threads(threads);torch.use_deterministic_algorithms(True)
    result={"threads":threads,"torch":torch.__version__,"models":{}}
    for key,revision in CONTRACT["models"].items():
        path=model_dir/key.split("/")[-1]
        if json.loads((path/"identity.json").read_text())!={"model":key,"revision":revision}:raise ValueError("model identity")
        m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager")
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        # Authored diagnostic, distinct from held-out quality experiment.
        ids=tok("The compiler uses a sequence of verified transformations. A change in the final layer must not change any prior computation. This is a deterministic repair diagnostic.",return_tensors="pt").input_ids
        last=m.config.num_hidden_layers-1
        atlas=Atlas((Axis("late",-256,256,Frame(Plan((Rule("shift",64,layer=last),)),controls=(Control("attention",64,last),))),
                     Axis("output",-256,256,Frame(controls=(Control("output",64),))),
                     Axis("memory",0,160,Frame(controls=(Control("lexical_memory",256),)))))
        r=PretrainedAtlas(m,atlas,key+"@"+revision)
        states=[(0,0,0),(32,0,0),(-32,0,0),(0,64,0),(64,64,0),(0,0,32),(32,0,32)]
        with torch.no_grad():
            # Warm both paths outside measurement.
            cut=FrozenPrefix(r,ids)
            for z in states:
                a=r.logits(ids,z);b=cut.logits(z)
                if not torch.equal(a,b):raise AssertionError((key,z,float((a-b).abs().max())))
            cold=[];repair=[]
            for repeat in range(3):
                def run_cold():
                    start=time.perf_counter()
                    for z in states:r.logits(ids,z)
                    return time.perf_counter()-start
                def run_repair():
                    start=time.perf_counter();candidate=FrozenPrefix(r,ids)
                    for z in states:candidate.logits(z)
                    return time.perf_counter()-start,candidate.layer_calls,candidate.readouts
                if repeat%2:
                    t,l,h=run_repair(); repair.append(t);cold.append(run_cold())
                else:
                    cold.append(run_cold());t,l,h=run_repair();repair.append(t)
        result["models"][key]={"weight_sha256":sha(path/"model.safetensors"),"revision":revision,
             "tokens":ids.numel(),"states":[list(z) for z in states],"bitwise_equal":len(states),
             "cold_layer_calls":len(states)*len(cut.layers),"repair_layer_calls":l,"repair_readouts":h,
             "cold_seconds":cold,"repair_seconds":repair,"median_ratio":sorted(cold)[1]/sorted(repair)[1]}
        print(key,result["models"][key],flush=True)
        output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
        del r,m,cut

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--model-dir",type=Path,required=True);a.add_argument("--output",type=Path,required=True);a.add_argument("--threads",type=int,default=2);x=a.parse_args();run(x.model_dir,x.output,x.threads)
