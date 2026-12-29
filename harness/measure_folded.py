"""Disjoint remeasurement and calibration of foldable nonlinear edits."""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch

from measure_deep import load, prior, ROOT, PIN, CONTRACT

OUT = ROOT / "out/folded"
VALID = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"


def passages(path, calibration):
    if prior.sha(path) != (VALID if calibration else PIN["dataset_sha256"]):
        raise ValueError("unexpected split")
    texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    old = json.loads((ROOT/"out/deep/gpt2-reference.json").read_text())
    excluded = {row["row"] for row in old["rows"]} if not calibration else set()
    eligible = [i for i,t in enumerate(texts) if 900 <= len(t) < 1300 and i not in excluded]
    count = 80 if calibration else 64
    # Four interleaved panels. Panel zero gets all 18 prior procedures.
    rows = [eligible[(2*i+1)*len(eligible)//(2*count)]
            for offset in range(4) for i in range(offset,count,4)]
    if len(set(rows)) != count:
        raise ValueError("insufficient unique windows")
    return [(i,texts[i]) for i in rows]


def encode(tokenizer, texts):
    ids = tokenizer([s for _,s in texts],add_special_tokens=False,truncation=True,
                    max_length=128,return_tensors="pt").input_ids
    if ids.shape != (len(texts),128):
        raise ValueError("short passage")
    return ids


def reference(model, identity, ids, row, deep):
    if deep:
        from deep_experiment import experiment
        from deep_response import response
        frozen = prior.PretrainedAtlas(model,prior.atlas_for(model,"frozen"),identity)
        experiment(frozen,ids,row)
        response(frozen,ids,row)
        return
    realizers = {m:prior.PretrainedAtlas(model,prior.atlas_for(model,m),identity)
                 for m in CONTRACT["comparators"] if m not in ("unigram_cache","lora_last_projection","soft_prompt")}
    for method in CONTRACT["comparators"]:
        result = prior.measure_method(model,ids,method,realizers,40,64)
        row["methods"][method] = {k:v for k,v in result.items()
                                  if k not in ("attempts","admitted_before","admitted_after")}


def portfolio(model,identity,ids,row):
    """Replay #36 using its validation-selected prior and configurations."""
    from admitted_portfolio import evaluate
    from measure_admitted_portfolio import factors
    from measure_state_portfolio import run_portfolio
    from measure_causal_projection import score
    from pretrained_portfolio import realize
    import time

    def selected(name,field,index):
        path = ROOT/"out/pretrained-adaptation"/(name+"_MANIFEST.json")
        cfg = json.loads(path.read_text())
        return cfg[field][cfg[index]]

    def record(name,overhead,fn):
        start = time.perf_counter()
        value = fn()
        item = {k:value[k] for k in ("count","nll_sum","correct","loss_micro")}
        item["seconds"] = overhead+time.perf_counter()-start
        row["methods"][name] = item

    cfg = selected("PORTFOLIO","configs","selected_config_index")
    projection = selected("PROJECTION","configs","selected_config_index")
    weights = selected("ADMITTED","priors","selected_prior_index")
    start = time.perf_counter()
    full,h,_ = realize(model,identity,ids)
    elapsed = time.perf_counter()-start
    record("portfolio_full",elapsed,lambda:run_portfolio(full,h,ids,cfg))
    record("portfolio_neural",elapsed,lambda:run_portfolio(full,h,ids,cfg,memory=False))
    del full,h
    f,h,aug,p,metrics,cold,project,_ = factors(model,identity,ids)
    record("portfolio_readout",cold,lambda:run_portfolio(f,h,ids,cfg,full=False))
    record("projection_neural",cold+project,lambda:score(aug,h,ids,projection,memory=False))
    record("projection_portfolio",cold+project,lambda:score(aug,h,ids,projection))
    cost = cold+project+sum(v["seconds"] for v in metrics.values())
    record("admitted_portfolio",cost,lambda:evaluate(p,h,ids[0].numpy(),64,weights=weights))


def run(model_dir, dataset, validation, phase, output, artifacts, models=None, resume=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True,exist_ok=True)
    for key in CONTRACT["models"]:
        short = key.split("/")[-1]
        if models and short not in models:
            continue
        torch.manual_seed(36)
        model, tokenizer, identity = load(model_dir/short,key)
        record = dict(identity=identity,phase=phase,torch=torch.__version__,
                      transformers=prior.transformers_version,rows=[])
        path = output/f"{short}-{phase}.json"
        if phase == "fit":
            from folded_experiment import fit_models
            artifacts.mkdir(parents=True,exist_ok=True)
            fit_models(model,tokenizer,passages(validation,True),identity,artifacts)
            del model
            continue
        texts = passages(dataset,False)
        if phase in ("reference","deep","portfolio"):
            texts = texts[:16]
            windows = encode(tokenizer,texts)
            if resume and path.exists():
                saved = json.loads(path.read_text())
                if any(saved[k]!=record[k] for k in ("identity","phase","torch","transformers")):
                    raise ValueError("mismatched resume metadata")
                if len(saved["rows"])>len(texts) or any(
                    r["row"]!=texts[i][0] or r["tokens"]!=windows[i].tolist()
                    for i,r in enumerate(saved["rows"])):
                    raise ValueError("mismatched resume prefix")
                record = saved
            start = len(record["rows"])
            for (idx,_),tokens in zip(texts[start:],windows[start:]):
                item = dict(row=idx,tokens=tokens.tolist(),methods={})
                if phase=="portfolio":
                    portfolio(model,identity,tokens[None],item)
                else:
                    reference(model,identity,tokens[None],item,phase=="deep")
                record["rows"].append(item)
                print(short,phase,len(record["rows"]),flush=True)
                path.write_text(json.dumps(record,separators=(",",":"))+"\n")
        else:
            from folded_experiment import evaluate, controls
            calibration = passages(validation,True)
            if set(s for _,s in calibration).intersection(s for _,s in texts):
                raise ValueError("repeated passage across splits")
            if phase=="controls":
                controls(model,tokenizer,calibration,texts,record,path)
            else:
                evaluate(model,tokenizer,calibration,texts,record,path,artifacts)
        del model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--validation",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--models",nargs="+")
    p.add_argument("--phase",choices=("reference","deep","fit","folded","controls","portfolio"),required=True)
    p.add_argument("--artifacts",type=Path,default=Path("folded-cache"))
    p.add_argument("--output",type=Path,default=OUT)
    run(**vars(p.parse_args()))
