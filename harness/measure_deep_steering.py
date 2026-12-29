"""Construct nontrivial guarded inverse queries and verify with cold enumeration."""
import argparse
import json
import itertools
from pathlib import Path
import torch

from deep_reconfiguration import Decoder, bind, pick
from deep_response import response_programs
from measure_deep import CONTRACT, ROOT, load, prior
from steer_pretrained import run


def demonstrate(d, tokenizer):
    prompts = ["The first thing I noticed was", "Once upon a time, there was",
               "The capital of France is", "The quick brown fox jumps over the",
               "In the beginning", "My favorite color is", "One, two, three,"]
    prompts = [tokenizer.encode(p,add_special_tokens=False) for p in prompts]
    domain = [0,-4,4,-16,16,-32,32,-64,64,-128,128,-256,256]
    sample = response_programs(d)[1]
    template = [(e.layer,e.path,tuple(("param","s") if n[0]=="const" else n for n in e.code),{})
                for e in sample]
    programs = [bind(template,{"s":s}) for s in domain]
    # This is a constructed reachability test. Inspect the cold truth table
    # first, then independently ask the solver for a least-change witness.
    table = []
    for prompt in prompts:
        ids = torch.tensor([prompt])
        table.append([int(pick(d.cold(ids,p)[0,-1])) for p in programs])
        pair = next(((a,b,j) for j in range(1,len(domain))
                     for a,u in enumerate(table) for b,v in enumerate(table)
                     if u[j]!=u[0] and v[j]==v[0]),None)
        if pair:
            break
    if not pair:
        raise ValueError("no changed continuation with preserved guard")
    a,b,j = pair
    query = dict(edits=[dict(layer=i,path=p,code=code) for i,p,code,_ in template],
                 constraints=[dict(prompt=prompts[a],target=[table[a][j]]),
                              dict(prompt=prompts[b],target=[table[b][0]])],
                 domains=dict(s=domain),origin=dict(s=0),budget=len(domain))
    result = run(d,query)
    if result["status"] != "minimum" or result["cost"] != abs(domain[j]):
        raise ValueError("minimum disagrees with enumeration")
    schedule = dict(prompt=prompts[a],edits=query["edits"],
                    schedule=[dict(ticks=result["ticks"],retroactive=True),None,
                              dict(ticks=dict(s=0)),dict(ticks=dict(s=0),retroactive=True)])
    live = run(d,schedule)
    if live["tokens"][0] != table[a][j]:
        raise ValueError("dynamic replay mismatch")
    # Enumerate two prospective decisions independently. Choose a changed
    # trace reachable by switching once. Verify the minimum across all nine.
    choices = [{"s":v} for v in (0,-256,256)]
    paths = []
    for steps in itertools.product(choices,repeat=2):
        trace = run(d,dict(prompt=prompts[a],edits=query["edits"],
                           schedule=[dict(ticks=x) for x in steps]))["tokens"]
        paths.append(dict(trace=trace,cost=sum(abs(x["s"]) for x in steps)))
    goal = next(x for x in paths if x["trace"] != paths[0]["trace"] and x["cost"] == 256)
    dynamic = dict(edits=query["edits"],origin=query["origin"],budget=4,choices=choices,
                   constraints=[dict(prompt=prompts[a],target=goal["trace"])])
    optimum = run(d,dynamic)
    if optimum["status"] != "minimum" or optimum["cost"] != min(
            x["cost"] for x in paths if x["trace"] == goal["trace"]):
        raise ValueError("schedule disagrees with enumeration")
    return dict(identity=d.realizer.identity,query=query,result=result,
                dynamic=dynamic,optimal=optimum,paths=paths,
                prompt_choices=prompts[:len(table)],cold=table,
                schedule=schedule,live=live)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=ROOT/"out/deep")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for key in CONTRACT["models"]:
        name = key.split("/")[-1]
        model,tok,identity = load(args.model_dir/name,key)
        decoder = Decoder(prior.PretrainedAtlas(model,prior.atlas_for(model,"frozen"),identity))
        record = demonstrate(decoder,tok)
        print(key,record["result"],flush=True)
        (args.output/f"{name}-steering.json").write_text(json.dumps(record,separators=(",",":"))+"\n")
        del decoder,model
