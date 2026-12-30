"""Check live cached mixture after a real 256-token warmup."""
import argparse
import json
from pathlib import Path
import torch

from collect_context import CONTEXT, MODELS, OUT
from measure_context import batch, variants
from measure_prefix import history, decisions
from measure_transport import load_checkpoint
from prefix_runtime import Decoder
from transport_runtime import load


def run(args):
    name = args.model.split("/")[-1]
    identity, model, _ = load_checkpoint(args.model_dir, args.model)
    folder = args.output if args.output else OUT.parent/"switch" if args.switch else OUT
    filename = f"{name}.json" if args.switch else f"{name}-context.json"
    report = json.loads((folder/filename).read_text())
    binding = report["binding"]
    if identity["weight_sha256"] != binding["checkpoint"]:
        raise ValueError("checkpoint mismatch")
    adapter = load(model, OUT/f"{name}.safetensors", binding)
    sources = json.loads((OUT/"models.json").read_text())["holdout"]
    data = batch(args.cache/name, "holdout", binding, list(sources.values()), [0])
    p = history(data)
    if args.switch:
        from switch_field import panel
        pair = panel(p,report["params"],data,CONTEXT)["switch"]
    else:
        pair = variants(p, report["params"], data)["mixture"]
    sl = slice(CONTEXT, CONTEXT+16)
    expected = decisions(p, data, pair)[0,sl]
    truth = (p.observed(pair, data["target"]) + data["truth"])[0,sl]
    decoder = Decoder(model, adapter, report["params"], component="switch" if args.switch else "mixture")
    tokens = p.ids[0].tolist()
    logits = [decoder.extend(tokens[:CONTEXT+1])]
    for token in tokens[CONTEXT+1:CONTEXT+16]:
        logits.append(decoder.step(token))
    actual = torch.stack(logits)
    selected = actual.gather(1, data["target"][0,sl,None]).flatten()
    result = dict(disagreements=int((actual.argmax(-1) != expected).sum()),
                  max_target_error=float((truth-selected).abs().max()),
                  max_log_partition=float(actual.logsumexp(-1).abs().max()))
    print(name, result, flush=True)
    (folder/f"{name}-stream.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--switch", action="store_true")
    run(p.parse_args())
