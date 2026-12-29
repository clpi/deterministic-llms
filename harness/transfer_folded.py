"""Replay frozen recipes on archived 128-token windows from another experiment."""
import argparse
import json
from pathlib import Path

import torch
import pyarrow.parquet as pq

from causal_readout import vocabulary
from deep_experiment import metric
from folded_runtime import decode_recipe,Live
from folded_suffix import load_suffix
from measure_deep import load,prior,CONTRACT,PIN,ROOT


def campaign(live,suffix,source,texts,tokenizer,identity):
    data = json.loads(source.read_text())
    key = identity.split("@")[0]
    if "models" in data:
        data = data["models"][key]
    info = data.get("identity",data)
    revision = info.get("revision",CONTRACT["models"][key])
    if identity!=f'{key}@{revision}:{info["weight_sha256"]}':
        raise ValueError("reference checkpoint mismatch")
    rows = []
    for r in data["rows"]:
        idx = r["row"]
        ids = tokenizer(texts[idx],add_special_tokens=False,truncation=True,
                        max_length=128,return_tensors="pt").input_ids
        if ids.shape!=(1,128) or ids[0].tolist()!=r["tokens"]:
            raise ValueError("reference window mismatch")
        def score(z):
            # Match the archive's scorer, including its softmax precision.
            if source.name.startswith("JOINT_COMPUTATION_"):
                z = z.double()
            if not source.name.startswith(("JOINT_COMPUTATION_","RESPONSE_FIT_")):
                loss = torch.nn.functional.cross_entropy(z[63:-1],ids[0,64:],reduction="none")
                return dict(nll_sum=float(loss.double().sum()),count=64,
                            correct=int((z[63:-1].argmax(-1)==ids[0,64:]).sum()),
                            loss_micro=(loss.double()*1e6).round().long().tolist())
            return metric(z.softmax(-1),ids[0])
        baseline = score(live.forward(ids,0))
        ref = r["methods"]["frozen"]
        if abs(baseline["nll_sum"]-ref["nll_sum"])>.0002 or baseline["correct"]!=ref["correct"]:
            raise ValueError(f"reference model replay mismatch {key} {source.name} {idx} {baseline['nll_sum']} {ref['nll_sum']}")
        methods = {k:{s:v[s] for s in ("nll_sum","count","correct")}
                   for k,v in r["methods"].items()}
        if any(v["count"]!=64 for v in methods.values()):
            raise ValueError("inconsistent targets")
        z = live.forward(ids,256)
        rows.append(dict(row=idx,archived=methods,replay_error=abs(baseline["nll_sum"]-ref["nll_sum"]),
                         coupled_cal=score(z),coupled_cal_suffix=score(suffix.apply(z,ids[0],start=63))))
    return dict(source=source.name,sha256=prior.sha(source),rows=rows)


def main(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if prior.sha(args.dataset)!=PIN["dataset_sha256"]:
        raise ValueError("dataset mismatch")
    texts = pq.read_table(args.dataset,columns=["text"]).column("text").to_pylist()
    for key in CONTRACT["models"]:
        name = key.split("/")[-1]
        if args.models and name not in args.models:
            continue
        model,tok,identity = load(args.model_dir/name,key)
        path = args.directory/f"{name}-recipe.json"
        live = Live(model,*decode_recipe(json.loads(path.read_text()),identity,model,
                                         vocabulary(tok,model.config.vocab_size)))
        head = args.directory/f"{name}-suffix.json"
        suffix = load_suffix(head,path,identity,tok,model.config.vocab_size,args.train)
        result = dict(identity=identity,recipe=prior.sha(path),suffix=prior.sha(head),campaigns={})
        for prefix in args.campaigns:
            file = args.archive/f"{prefix}_{name}.json"
            result["campaigns"][prefix] = campaign(live,suffix,file,texts,tok,identity)
            print(name,prefix,flush=True)
        (args.directory/f"{name}-transfer.json").write_text(json.dumps(result,separators=(",",":"))+"\n")
        del live,model,suffix


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--directory",type=Path,default=ROOT/"out/folded")
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--campaigns",nargs="+",default=["PORTFOLIO","PROJECTION",
            "CORPUS_FIELD","CORPUS_CONFIRM","JOINT_COMPUTATION","RESPONSE_FIT","ADMITTED"])
    p.add_argument("--models",nargs="+")
    main(p.parse_args())
