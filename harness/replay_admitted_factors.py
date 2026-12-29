"""Independent fitted-state numerical replay against recorded float64 factors."""
import argparse,json
from pathlib import Path
import torch
from measure_state_portfolio import MODELS,load,ROOT
from measure_pretrained_adaptation import gradient_baseline,sha
from pretrained_adaptation import PretrainedAtlas
from measure_pretrained_adaptation import atlas_for
def main(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(0)
    manifest=json.loads((ROOT/"out/pretrained-adaptation/ADMITTED_MANIFEST.json").read_text())
    results={"schema":"prlm.admitted-factor-replay.v1","manifest_sha256":sha(ROOT/"out/pretrained-adaptation/ADMITTED_MANIFEST.json"),"models":{}}
    for key,ref in manifest["models"].items():
        m,_,identity=load(a.model_dir,key,MODELS[key])
        PretrainedAtlas(m,atlas_for(m,"frozen"),key) # freeze exactly as benchmark
        rec=json.loads((ROOT/"out/pretrained-adaptation"/ref["file"]).read_text())
        if identity["weight_sha256"]!=rec["weight_sha256"]:raise ValueError("checkpoint drift")
        out=[];results["models"][key]=out
        for row in rec["rows"]:
            ids=torch.tensor([row["tokens"]]);res={"row":row["row"],"methods":{}}
            for i,method in enumerate(("lora_last_projection","soft_prompt")):
                metric,logits=gradient_baseline(m,ids,manifest["fit"],manifest["start"],method,return_logits=True)
                targets=ids[0,manifest["start"]:]
                logprob=logits[0,manifest["start"]-1:-1].double().log_softmax(-1)
                nll=float(-logprob.gather(-1,targets[:,None]).sum())
                old=row["methods"][method]["nll_sum"]
                factor=row["methods"]["admitted_portfolio"]["unmixed_factor_nll"][6+i]
                if abs(nll-factor)>1e-8 or abs(metric["nll_sum"]-old)>1e-7:raise ArithmeticError((key,row["row"],method,nll-factor,metric["nll_sum"]-old))
                res["methods"][method]={"float32_replayed_nll":metric["nll_sum"],"float64_replayed_nll":nll,"float64_factor_nll":factor,"old_float32_nll":old}
            out.append(res);print(key,row["row"],res["methods"],flush=True)
        a.output.write_text(json.dumps(results,indent=2,sort_keys=True)+"\n");del m
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--model-dir",type=Path,required=True);a.add_argument("--output",type=Path,required=True);main(a.parse_args())
