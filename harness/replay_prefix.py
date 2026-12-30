"""Compare cached pretrained decoding with batched package evidence."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from measure_prefix import history, predictors, decisions, MODELS, OUT
from measure_transport import load_checkpoint
from prefix_runtime import Decoder
from transport_runtime import load


@torch.no_grad()
def replay(args):
    name = args.model.split("/")[-1]
    report = json.loads((args.output/f"{name}-prefix.json").read_text())
    folder = args.cache/name
    identity, model, _ = load_checkpoint(args.model_dir, args.model)
    if report["binding"]["checkpoint"] != identity["weight_sha256"]:
        raise ValueError("wrong checkpoint")
    adapter = load(model, folder/"base.safetensors", report["binding"])
    data = {k: v[:1] for k,v in load_file(folder/"holdout.safetensors").items()}
    p = history(data)
    predictions = predictors(p, report["params"], data)
    results = {}
    for method in ("mixture", "protected"):
        pair = predictions[method]
        expected = decisions(p, data, pair)[0,:16]
        truth = (p.observed(pair, data["target"]) + data["truth"])[0,:16]
        dec = Decoder(model, adapter, report["params"], protected=(method == "protected"))
        actual = torch.stack([dec.step(int(token)) for token in p.ids[0,:16]])
        selected = actual.gather(1, data["target"][0,:16,None]).flatten()
        results[method] = dict(disagreements=int((actual.argmax(-1) != expected).sum()),
                               max_target_error=float((truth-selected).abs().max()),
                               max_log_partition=float(actual.logsumexp(-1).abs().max()))
    print(name, results, flush=True)
    (args.output/f"{name}-replay.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, default=OUT)
    replay(p.parse_args())
