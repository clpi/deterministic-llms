"""A matched-context comparison on model implementation source files."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from collect_context import CONTEXT, MODELS, OUT
from measure_prefix import baseline, decisions, history
from prefix_field import calibrate

PRIOR = (.15, .15, .20, .50)
DIMS = {"surface": 10, "deep": 19, "feedback": 30}


def batch(folder, split, binding, docs, indices):
    samples = []
    for i in indices:
        path = folder / f"context-{split}-{i}.safetensors"
        with safe_open(path, framework="pt", device="cpu") as handle:
            if handle.metadata() != dict(binding, source=docs[i]):
                raise ValueError("wrong model or input file")
            samples.append({k: handle.get_tensor(k) for k in handle.keys()})
    return {k:torch.cat([sample[k] for sample in samples]) for k in samples[0]}


def tune_cache(p, target, neural):
    # The mixture is affine in its weight. Evaluate the scale once per grid point.
    trials = []
    for scale in ((1.,5.,15.,40.,80.) if neural else (0.,.02,.1,.25,.5)):
        gain = p.observed(p.cache(neural, scale, .5), target)[:,CONTEXT:]
        slope = 2*gain.expm1()
        for weight in (0., .01, .025, .05, .1, .2, .4):
            trials.append((float(torch.log1p(weight*slope).mean()), scale, weight))
    _, scale, weight = max(trials)
    return [scale, weight]


def fit(data):
    p, target = history(data), data["target"]
    params = {k:tune_cache(p, target, k=="neural") for k in ("recency","neural")}
    design = p.design(feedback=True)
    for key, width in DIMS.items():
        theta = calibrate(p, target, design[...,:width], start=CONTEXT)
        params[key] = theta.tolist()
    return params


def variants(p, params, data):
    design = p.design(feedback=True).double()
    out = {"lora":baseline(p)}
    protected = [out["lora"]]
    for key, width in DIMS.items():
        shift = design[...,:width] @ design.new_tensor(params[key])
        out[key] = p.tilted(shift)
        protected.append(p.protected(shift, data["other"], data["index"]))
    out["mixture"] = p.blend(list(out.values()), PRIOR)
    out["protected"] = p.blend(protected, PRIOR)
    for key in ("neural", "recency"):
        out[key] = p.cache(key=="neural", *params[key])
    return out


def evaluate(data, params):
    p, target = history(data), data["target"]
    output = variants(p, params, data)
    ref = decisions(p, data, output["lora"])
    metrics = {}
    for key, pair in output.items():
        pred = decisions(p, data, pair)
        if key == "protected" and not torch.equal(pred, ref):
            raise ArithmeticError("protected decision changed")
        nll = -data["truth"].double()-p.observed(pair, target)
        metrics[key] = dict(nll=nll[:,CONTEXT:].mean(-1).tolist(),
                            correct=(pred==target)[:,CONTEXT:].sum(-1).tolist(),
                            changed=(pred!=ref)[:,CONTEXT:].sum(-1).tolist())
    return metrics


def run(args):
    torch.set_num_threads(1)
    name = args.model.split("/")[-1]
    folder = args.cache / name
    binding = json.loads((OUT/f"{name}-prefix.json").read_text())["binding"]
    docs = json.loads((OUT/"models.json").read_text())
    train, test = [list(docs[k].values()) for k in ("calibration", "holdout")]
    params = fit(batch(folder, "calibration", binding, train, range(16)))
    print("fit", name, flush=True)
    results = {}
    for i in range(0, 32, 2):
        data = batch(folder, "holdout", binding, test, range(i, i+2))
        scores = evaluate(data, params)
        for method, row in scores.items():
            dest = results.setdefault(method, {})
            for k, values in row.items():
                dest.setdefault(k, []).extend(values)
    for k, row in results.items():
        print(name, k, sum(row["nll"])/32, sum(row["correct"]), flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    report = dict(model=args.model, binding=binding, prior=PRIOR, params=params, results=results)
    (args.output/f"{name}-context.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
