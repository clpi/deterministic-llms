"""Run the previously published adapter and all ten readouts on new windows."""

import argparse
import json
from pathlib import Path

import torch
from collect_context import CONTEXT, LENGTH, extract
from measure_context import decisions, history
from measure_transport import check, load_checkpoint
from source_panels import DEST, MODELS, ROOT, ROSTER, digest, documents, manifest
from switch_field import panel
from transport_runtime import load


def window(ids):
    k = len(ids) // 2
    tokens = ids[k - CONTEXT : k + 1 + LENGTH]
    if len(tokens) != CONTEXT + 1 + LENGTH:
        raise ValueError("short window")
    return tokens


def publish(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


@torch.no_grad()
def run(args):
    key = args.model.split("/")[-1]
    binding, model, tokenizer = load_checkpoint(args.model_dir, args.model, threads=args.threads)
    path = ROOT / "transport" / f"{key}.safetensors"
    sums = {
        k: v
        for v, k in (line.split() for line in (path.parent / "SHA256SUMS").read_text().splitlines())
    }
    check(path, sums[path.name])
    profile = ROOT / "switch" / f"{key}.json"
    record = json.loads(profile.read_text())
    if record["model"] != args.model or binding["weight_sha256"] != record["binding"]["checkpoint"]:
        raise ValueError("profile mismatch")
    adapter = load(model, path, record["binding"])
    panels = manifest()
    for split in ("transformers", "sympy"):
        examples = list(map(window, documents(panels[split], tokenizer)))
        data = []
        for i in range(0, len(examples), 2):
            x = torch.tensor(examples[i : i + 2])
            with adapter.active():
                batch = extract(model, x)
            p = history(batch)
            pairs = panel(p, record["params"], batch, CONTEXT)
            target = batch["target"]
            outputs = {}
            for name, pair in pairs.items():
                losses = (-batch["truth"].double() - p.observed(pair, target))[:, CONTEXT:]
                correct = (decisions(p, batch, pair) == target)[:, CONTEXT:].sum(-1)
                outputs[name] = list(zip(losses.mean(-1).tolist(), correct.tolist()))
            for j in range(len(x)):
                data.append({k: v[j] for k, v in outputs.items()})
            if (i + 2) % 8 == 0:
                print(key, split, i + 2, flush=True)
        publish(
            args.output / f"{key}-{split}-baselines.json",
            {
                "model": args.model,
                "split": split,
                "manifest": digest(ROSTER.read_bytes()),
                "profile": digest(profile.read_bytes()),
                "adapter": sums[path.name],
                "rows": data,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=DEST)
    run(parser.parse_args())
