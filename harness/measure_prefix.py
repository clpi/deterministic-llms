"""Package-disjoint evaluation with exact sparse recomputation of loss and top-1."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from collect_prefix import MODELS, RECIPES, OUT
from prefix_field import Prefix, calibrate

PRIOR = (.20, .20, .60)


def baseline(p):
    return torch.zeros_like(p.old, dtype=torch.double), torch.zeros_like(p.old[:,:,0], dtype=torch.double)


def tune(p, target, neural):
    grid = (1., 5., 15., 40., 80.) if neural else (0., .02, .1, .25, .5)
    trials = []
    for scale in grid:
        for weight in (0., .01, .025, .05, .1, .2, .4):
            improvement = p.observed(p.cache(neural, scale, weight), target).mean()
            trials.append((float(improvement), scale, weight))
    gain, scale, weight = max(trials)
    return dict(calibration_gain=gain, scale=scale, weight=weight)


def parameters(p, target):
    design = p.design()
    return dict(surface=calibrate(p, target, design[...,:10]).tolist(),
                deep=calibrate(p, target, design).tolist(),
                neural=tune(p, target, True), recency=tune(p, target, False))


def predictors(p, params, data=None):
    design = p.design().double()
    ref = baseline(p)
    a = design[...,:10] @ design.new_tensor(params["surface"])
    b = design @ design.new_tensor(params["deep"])
    surface, deep = p.tilted(a), p.tilted(b)
    out = dict(lora=ref, surface=surface, deep=deep,
               mixture=p.blend([ref, surface, deep], PRIOR))
    if data is not None:
        protected = [p.protected(s, data["other"], data["index"]) for s in (a,b)]
        out["protected"] = p.blend([ref, *protected], PRIOR)
    for key in ("neural", "recency"):
        cfg = params[key]
        out[key] = p.cache(key == "neural", cfg["scale"], cfg["weight"])
    return out


def decisions(p, data, ratios):
    inside, outside = ratios
    candidate = (p.old + inside).masked_fill(~p.valid, -torch.inf)
    best = torch.maximum(candidate.amax(-1), data["other"] + outside)
    limit = torch.iinfo(torch.int64).max
    predicted = torch.where(candidate == best[...,None], p.ids[:,None,:], limit).amin(-1)
    predicted = torch.minimum(predicted, torch.where(data["other"] + outside == best,
                                                     data["index"], limit))
    return predicted


def measure(p, data, ratios):
    correct = (decisions(p, data, ratios) == data["target"]).sum(-1)
    nll = -data["truth"].double() - p.observed(ratios, data["target"])
    return dict(nll=nll.mean(-1).tolist(), correct=correct.tolist())


def history(batch):
    return Prefix(batch["ids"], batch["old"], batch["gram"])


def run(args):
    torch.set_num_threads(1)
    name = args.model.split("/")[-1]
    folder = args.cache/name
    data = load_file(folder/"calibration.safetensors")
    params = parameters(history(data), data["target"])
    print("calibrated", name, flush=True)
    with safe_open(folder/"base.safetensors", framework="pt") as f:
        binding = f.metadata()
    manifests = {}
    for split in ("calibration", "holdout"):
        with safe_open(folder/f"{split}.safetensors", framework="pt") as f:
            metadata = f.metadata()
            manifests[split] = metadata.pop("tokens")
            if metadata != binding:
                raise ValueError("incompatible evidence")
    holdout = load_file(folder/"holdout.safetensors")
    results = dict(frozen=json.loads((folder/"frozen.json").read_text()))
    changes = {}
    for j in range(0, 48, 4):
        batch = {k:v[j:j+4] for k,v in holdout.items()}
        p = history(batch)
        pairs = predictors(p, params, batch)
        ref = decisions(p, batch, pairs["lora"])
        for method, pair in pairs.items():
            mismatch = (decisions(p, batch, pair) != ref).sum(-1)
            changes.setdefault(method, []).extend(mismatch.tolist())
            if method == "protected" and mismatch.any():
                raise ArithmeticError("changed winner")
            metrics = measure(p, batch, pair)
            dest = results.setdefault(method, dict(nll=[], correct=[]))
            for key in metrics:
                dest[key].extend(metrics[key])
    for method, row in results.items():
        print(method, sum(row["nll"])/48, sum(row["correct"]), flush=True)
    report = dict(model=args.model, binding=binding, tokens=manifests, prior=PRIOR,
                  params=params, results=results, changes=changes,
                  manifest=hashlib.sha256((OUT/"packages.json").read_bytes()).hexdigest())
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output/f"{name}-prefix.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    run(p.parse_args())
