"""Prepare a pinned transport adapter once, then stream greedy tokens."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sysconfig

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from measure_transport import MODELS, OUT, RATES, load_checkpoint, new_adapter, updates, windows
from report_transport import select


def prepare(model, rows, selected, kind="transport"):
    lr, steps = selected
    obj = new_adapter(model, kind)
    if (lr, steps) == (0, 0):
        return obj
    if lr not in RATES[kind] or steps not in (12, 24) or len(rows) != 48:
        raise ValueError("unrecognized fitting recipe")
    for step in updates(obj, kind, rows, lr):
        if step == steps:
            break
    return obj


def save(obj, path, binding):
    tensors = {str(i): p.detach() for i, p in enumerate(obj.params)}
    save_file(tensors, path, metadata=binding)


def load(model, path, binding):
    obj = new_adapter(model, binding.get("kind", "transport"))
    with safe_open(path, framework="pt", device="cpu") as source, torch.no_grad():
        if source.metadata() != binding or set(source.keys()) != set(map(str, range(len(obj.params)))):
            raise ValueError("wrong adapter binding or keys")
        for i, p in enumerate(obj.params):
            x = source.get_tensor(str(i))
            if x.shape != p.shape or x.dtype != p.dtype or not torch.isfinite(x).all():
                raise ValueError("invalid adapter tensor")
            p.copy_(x)
    return obj


@torch.no_grad()
def greedy(ids, levels, predict):
    state, tokens = None, []
    for level in levels:
        z, state = predict(ids, state, level)
        scores = z[:, -1]
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite logits")
        ids = scores.argmax(-1, keepdim=True)
        tokens.append(ids)
    return torch.cat(tokens, dim=1)


def generate(obj, ids, levels, budget):
    if not levels or any(type(x) is not int or not 0 <= x <= 256 for x in levels):
        raise ValueError("expected at least one integer level from 0 through 256")
    cap = obj.limit(budget)
    return greedy(ids, levels, lambda x, s, t: obj.step(x, s, strength=min(cap, t / 256)))


def selected_generate(model, obj, kind, ids, count):
    """Use the selected setting at full strength for the entire request."""
    if count <= 0:
        raise ValueError("positive generation count required")
    if kind == "transport":
        return greedy(ids, range(count), lambda x, s, _: obj.step(x, s))

    def predict(x, past, _):
        if kind == "frozen":
            context = nullcontext()
        elif kind == "local":
            context = obj._install((), False, False, 1.)
        else:
            context = obj.active()
        with context:
            result = model(input_ids=x, past_key_values=past, use_cache=True)
        if result.past_key_values is None:
            raise RuntimeError("decoder did not return a KV cache")
        return result.logits.float(), result.past_key_values
    return greedy(ids, range(count), predict)


def run(args):
    name = args.model.split("/")[-1]
    path = OUT / f"{name}.json"
    report = json.loads(path.read_text())
    identity, model, tokenizer = load_checkpoint(args.model_dir, args.model, threads=2)
    if report["revision"] != identity["revision"] or report["model"] != args.model:
        raise ValueError("checkpoint mismatch")
    if args.auto is not None:
        if args.budget is not None:
            raise ValueError("auto runs the development winner at full strength")
        _, kind, selected = select(report["dev_frozen"], report["fitting"])
    else:
        if args.budget is None:
            raise ValueError("supply --budget for scheduled transport")
        kind = "transport"
        selected = report["fitting"][kind]["selected"]
    binding = {"checkpoint": identity["weight_sha256"], "kind": kind,
               "report": hashlib.sha256(path.read_bytes()).hexdigest(),
               "format": "transport-v1"}
    if kind != "frozen" and not args.adapter.exists():
        data = windows(args.stdlib, tokenizer, only="train")
        if hashlib.sha256(data["train"].numpy().tobytes()).hexdigest() != report["windows"]["train"]:
            raise ValueError("training token mismatch")
        obj = prepare(model, data["train"], selected, kind)
        save(obj, args.adapter, binding)
    obj = None if kind == "frozen" else load(model, args.adapter, binding)
    ids = tokenizer(args.prompt, add_special_tokens=False, return_tensors="pt").input_ids
    details = dict(method=kind, selected=selected)
    if args.auto is not None:
        tokens = selected_generate(model, obj, kind, ids, args.auto)[0].tolist()
    else:
        tokens = generate(obj, ids, args.levels, args.budget)[0].tolist()
        details.update(peak=max(obj.envelope()), strength_cap=obj.limit(args.budget))
    print(json.dumps(dict(tokens=tokens, completion=tokenizer.decode(tokens), **details)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", choices=[MODELS[0]], required=True)
    parser.add_argument("--stdlib", type=Path, default=Path(sysconfig.get_path("stdlib")))
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--levels", type=int, nargs="+")
    mode.add_argument("--auto", type=int, metavar="TOKENS")
    parser.add_argument("--budget", type=float)
    run(parser.parse_args())
