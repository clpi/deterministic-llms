"""Compare rematerializing a changed level with bounded prepared switching."""
import argparse
import json
from pathlib import Path
import time

import torch

from causal_readout import vocabulary
from deep_reconfiguration import pick, inverse
from deep_experiment import family
from folded_runtime import Live, RecipeDecoder, decode_recipe
from measure_deep import CONTRACT, ROOT, load, prior


@torch.no_grad()
def measure(live,ids):
    schedule = [128,256]*4
    # Warm the model and both level constructors. Clear before each trial.
    for level in schedule[:2]:
        live.forward(ids,level)
    live.clear()
    traces = []
    for pinned in (False,True):
        start = time.process_time()
        if pinned:
            live.prepare(schedule,2*live.bytes_per_level())
        setup = time.process_time()-start
        tokens = ids.clone()
        steps = []
        for level in schedule:
            start = time.process_time()
            row = live.forward(tokens,level)[-1]
            idx = int(pick(row))
            duration = time.process_time()-start
            steps.append(dict(level=level,token=idx,cpu=duration,logits=row.clone()))
            tokens = torch.cat((tokens,tokens.new_tensor([[idx]])),1)
        traces.append(dict(steps=steps,setup=setup,bytes=sum(p.bytes() for p in live._cache.values())))
        live.clear()
    for a,b in zip(traces[0]["steps"],traces[1]["steps"]):
        if not torch.equal(a.pop("logits"),b.pop("logits")) or a["token"]!=b["token"]:
            raise ValueError("prepared schedule changed prediction")
    return dict(prompt=ids[0].tolist(),rebuild=traces[0],prepared=traces[1],matched_logits=len(schedule))


@torch.no_grad()
def verify_programs(live,identity,prompt):
    model = live.model
    realizer = prior.PretrainedAtlas(model,prior.atlas_for(model,"frozen"),identity)
    decoder = RecipeDecoder(realizer,live)
    programs = family(decoder)
    rows,work = decoder.shared(prompt,programs)
    tokens = []
    for program,actual in zip(programs,rows):
        cold = decoder.cold(prompt,program)
        if not torch.equal(actual,cold):
            raise ValueError("branch mismatch")
        tokens.append(int(pick(cold[0,-1])))
    if torch.equal(rows[0],rows[-1]):
        raise ValueError("inactive intervention")
    result = inverse(decoder,prompt,programs,[tokens[-1]],len(programs))
    if not result["complete"] or result["matches"]!=[
            (i,(t,)) for i,t in enumerate(tokens) if t==tokens[-1]]:
        raise ValueError("inverse mismatch")
    return dict(depth=decoder.depth,tokens=tokens,matched=len(programs),work=work,inverse=result)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--directory",type=Path,default=ROOT/"out/folded")
    parser.add_argument("--models",nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for key in CONTRACT["models"]:
        short = key.split("/")[-1]
        if args.models and short not in args.models:
            continue
        model,tok,identity = load(args.model_dir/short,key)
        recipe = args.directory/f"{short}-recipe.json"
        live = Live(model,*decode_recipe(json.loads(recipe.read_text()),identity,model,
                                         vocabulary(tok,model.config.vocab_size)))
        prompt = tok("The first permanent settlement on the island was",
                     add_special_tokens=False,return_tensors="pt").input_ids
        result = measure(live,prompt)
        result.update(identity=identity,recipe=prior.sha(recipe),programs=verify_programs(live,identity,prompt))
        (args.directory/f"{short}-switch.json").write_text(json.dumps(result,separators=(",",":"))+"\n")
        print(short,result["matched_logits"],flush=True)
        del live,model
