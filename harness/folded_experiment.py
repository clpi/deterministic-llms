"""Paired experiment. Fit only on validation data and seal parameters before test."""
from contextlib import nullcontext
import json
import time

import torch
from safetensors.torch import save_file, load_file

from deep_reconfiguration import Decoder
from folded_activation import Fit, Warp, logits, train
from measure_folded import encode, prior, VALID


def fit_models(model, tokenizer, calibration, identity, output):
    tokens = encode(tokenizer,calibration)
    short = identity.split("@")[0].split("/")[-1]
    for kind in ("warp","lora"):
        start = time.process_time()
        learner, stats = train(model,kind,tokens[:64],tokens[64:])
        stats["cpu_seconds"] = time.process_time()-start
        stats["calibration"] = VALID
        stats["rows"] = [i for i,_ in calibration]
        stats["identity"] = identity
        path = output/f"{short}-{kind}.safetensors"
        save_file({str(i):p.detach() for i,p in enumerate(learner.params)},path)
        stats["sha256"] = prior.sha(path)
        path.with_suffix(".json").write_text(json.dumps(stats)+"\n")
        print(short,kind,stats["selected"],stats["guard"],flush=True)


def restore(model,kind,identity,calibration,output):
    short = identity.split("@")[0].split("/")[-1]
    path = output/f"{short}-{kind}.safetensors"
    stats = json.loads(path.with_suffix(".json").read_text())
    if (stats["identity"] != identity or stats["calibration"] != VALID or
            stats["rows"] != [i for i,_ in calibration] or stats["sha256"] != prior.sha(path)):
        raise ValueError("calibration mismatch")
    learner = Fit(model,kind)
    saved = load_file(path)
    with torch.no_grad():
        for i,p in enumerate(learner.params):
            p.copy_(saved[str(i)])
    return learner,stats


@torch.no_grad()
def couple(model,warp,lora,guard,identity,groups):
    from folded_runtime import encode_recipe, decode_recipe
    from causal_readout import Readout
    from folded_activation import loss
    c = int(groups.max())+1
    dummy = Readout(groups,torch.zeros(c),torch.zeros(c,c),torch.zeros(11))
    checks = []
    best = None
    # Fixed grid, including under- and over-relaxation. Compress before scoring.
    for a,b in ((.25,.875),(.5,.5),(.625,.625),(.875,.25)):
        w = Warp.from_params([a*v for v in warp.params])
        factors = list(zip(lora.params[::2],[b*p for p in lora.params[1::2]]))
        packed = encode_recipe(identity,w,dummy,factors)
        w,_,residual = decode_recipe(packed,identity,model,groups)
        with w.compile(model,residual).active():
            score = sum(float(loss(model,x))*len(x) for x in guard.split(2))/len(guard)
        checks.append((a,b,score))
        if best is None or score<best[0]:
            best = score,w,factors,residual
    return best[1:],checks


def prepare_readout(model,patch,ids,groups):
    from causal_readout import Statistics,fit_readout
    samples = []
    with torch.no_grad(), (patch.active() if patch else nullcontext(model)) as current:
        for batch in ids.split(2):
            for row,tokens in zip(logits(current,batch),batch):
                samples.append(Statistics.collect(row,tokens,groups))
    return fit_readout(groups,samples)


@torch.no_grad()
def audit(model,identity,warp,patch,guard):
    d = Decoder(prior.PretrainedAtlas(model,prior.atlas_for(model,"frozen"),identity))
    program = warp.program(model)
    records = []
    for ids in guard[:4]:
        x = ids[None]
        start = time.process_time()
        original = d.cold(x,program)
        cold = time.process_time()-start
        start = time.process_time()
        with patch.active():
            fused = logits(model,x)
        elapsed = time.process_time()-start
        diff = (fused-original).abs()
        records.append(dict(cold=cold,compiled=elapsed,
                            max_abs=float(diff.max()),mean_abs=float(diff.mean()),
                            changed=int((original.argmax(-1)!=fused.argmax(-1)).sum())))
    return records


@torch.no_grad()
def test_row(model,patches,heads,ids,index):
    from deep_experiment import metric
    # Rotate execution order. The calibrated row includes the common forward
    # and its own correction and scoring, excluding the uncorrected metric.
    names = list(patches)
    order = names[index%len(names):]+names[:index%len(names)]
    result = {}
    for name in order:
        patch = patches[name]
        wall = time.perf_counter()
        start = time.process_time()
        with (patch.active() if patch else nullcontext(model)) as current:
            row = logits(current,ids[None])[0]
        shared = time.process_time()-start
        elapsed = time.perf_counter()-wall
        for corrected in (False,True):
            wall = time.perf_counter()
            start = time.process_time()
            z = heads[name].apply(row,ids) if corrected else row
            y = metric(z.softmax(-1),ids)
            y["cpu_seconds"] = shared+time.process_time()-start
            y["seconds"] = elapsed+time.perf_counter()-wall
            result[name+("_cal" if corrected else "")] = y
    return result


def evaluate(model,tokenizer,calibration,texts,record,path,artifacts):
    from causal_readout import vocabulary
    from folded_runtime import encode_recipe, decode_recipe, Live
    identity = record["identity"]
    name = identity.split("@")[0].split("/")[-1]
    train_ids = encode(tokenizer,calibration)
    warp,record["warp"] = restore(model,"warp",identity,calibration,artifacts)
    lora,record["lora"] = restore(model,"lora",identity,calibration,artifacts)
    groups = vocabulary(tokenizer,model.config.vocab_size)
    start = time.process_time()
    (combined,factors,residual),record["coupling"] = couple(
        model,warp,lora,train_ids[64:],identity,groups)
    record["coupling_cpu"] = time.process_time()-start
    builds = {"base":lambda:None,"lora":lora.compile,"warp":warp.compile,
              "coupled":lambda:combined.compile(model,residual)}
    heads = {}
    record["calibration_cpu"] = {}
    record["extra_bytes"] = {}
    # Keep only one replacement set during calibration. The timed test
    # constructs all variants afterwards to permit rotated serving order.
    for k,build in builds.items():
        print(name,"readout",k,flush=True)
        patch = build()
        record["extra_bytes"][k] = patch.bytes() if patch else 0
        if k=="warp":
            record["audit"] = audit(model,identity,Warp.from_params(warp.params),patch,train_ids[64:])
        start = time.process_time()
        heads[k] = prepare_readout(model,patch,train_ids[:64],groups)
        record["calibration_cpu"][k] = time.process_time()-start
        del patch
    recipe = encode_recipe(identity,combined,heads["coupled"],factors)
    recipe_path = path.with_name(name+"-recipe.json")
    recipe_path.write_text(json.dumps(recipe,separators=(",",":"))+"\n")
    record["recipe"] = prior.sha(recipe_path)
    live = Live(model,*decode_recipe(json.loads(recipe_path.read_text()),identity,model,groups))
    with torch.no_grad():
        prompt = train_ids[64:65,:40]
        with builds["coupled"]().active():
            expected = heads["coupled"].apply(logits(model,prompt)[0],prompt[0])
        if not torch.equal(expected,live.forward(prompt,256)):
            raise ValueError("recipe roundtrip mismatch")
        schedule = [0,128,256,0]
        trace = live.generate(prompt,schedule)
        if live.generate(prompt,schedule) != trace:
            raise ValueError("schedule replay mismatch")
        record["switch"] = dict(prompt=prompt[0].tolist(),schedule=schedule,tokens=trace)
    del live
    patches = {k:build() for k,build in builds.items()}
    # Test tokens are encoded only after calibration and parameter selection.
    tokens = encode(tokenizer,texts)
    for i,((idx,_),ids) in enumerate(zip(texts,tokens)):
        methods = test_row(model,patches,heads,ids,i)
        record["rows"].append(dict(row=idx,tokens=ids.tolist(),methods=methods))
        if i%8==7:
            print(name,"test",i+1,flush=True)
            path.write_text(json.dumps(record,separators=(",",":"))+"\n")


def controls(model,tokenizer,calibration,texts,record,path):
    """Gain-only and prompt controls with the same optimizer step budget."""
    from causal_readout import vocabulary
    ids = encode(tokenizer,calibration)
    groups = vocabulary(tokenizer,model.config.vocab_size)
    heads,patches = {},{}
    for k in ("gain","prompt"):
        start = time.process_time()
        learner,record[k] = train(model,k,ids[:64],ids[64:])
        record[k]["cpu_seconds"] = time.process_time()-start
        patches[k] = learner.compile()
        start = time.process_time()
        heads[k] = prepare_readout(model,patches[k],ids[:64],groups)
        record[k]["calibration_cpu"] = time.process_time()-start
        print(record["identity"].split("@")[0],k,record[k]["selected"],flush=True)
    for i,((idx,_),x) in enumerate(zip(texts,encode(tokenizer,texts))):
        methods = test_row(model,patches,heads,x,i)
        record["rows"].append(dict(row=idx,tokens=x.tolist(),methods=methods))
    path.write_text(json.dumps(record,separators=(",",":"))+"\n")
