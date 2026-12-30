"""Matched-budget adaptation on file-disjoint CPython source windows."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sysconfig
import time

import torch
from torch.nn import functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from folded_activation import Fit
from transport_activation import Transport

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/transport"
PINS = ROOT / "out/pretrained-adaptation/PORTFOLIO_MANIFEST.json"
RATES = {"lora": (.001, .004), "warp": (.004, .016),
         "local": (.004, .016), "transport": (.004, .016)}
MODELS = ["EleutherAI/pythia-70m", "HuggingFaceTB/SmolLM2-135M", "openai-community/gpt2"]


def check(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"wrong digest for {path}")


def windows(root, tokenizer, only=None, manifest="cpython.json"):
    splits = json.loads((OUT/manifest).read_text())
    seen, sequences = set(), {}
    for split, files in splits.items():
        if only is not None and split != only:
            continue
        rows = []
        for name, digest in files.items():
            path = root / name
            check(path, digest)
            if digest in seen:
                raise ValueError("reused document")
            seen.add(digest)
            source = path.read_text(encoding="utf8")
            offset = len(source)//2
            ids = tokenizer(source[offset:], add_special_tokens=False,
                            truncation=True, max_length=97).input_ids
            if len(ids) != 97:
                raise ValueError(f"short window in {name}")
            rows.append(ids)
        sequences[split] = torch.tensor(rows)
    return sequences


def forward(adapter, ids, kind):
    if kind == "frozen":
        return adapter(input_ids=ids, use_cache=False).logits.float()
    if isinstance(adapter, Transport):
        return adapter.logits(ids, time=kind in ("transport", "time"),
                              depth=kind in ("transport", "depth"))
    with adapter.active() as model:
        return forward(model, ids, "frozen")


def metrics(adapter, ids, kind):
    z = forward(adapter, ids[:, :-1], kind)
    target = ids[:, 1:]
    nll = F.cross_entropy(z.flatten(0, 1), target.flatten(), reduction="none")
    return nll.view_as(target).mean(1), (z.detach().argmax(-1) == target).sum(1)


@torch.no_grad()
def score(adapter, rows, kind):
    nll, hits = zip(*(metrics(adapter, batch, kind) for batch in rows.split(2)))
    loss = torch.cat(nll)
    if not torch.isfinite(loss).all():
        raise ValueError("nonfinite score")
    return {"nll": loss.tolist(), "correct": torch.cat(hits).tolist()}


def updates(obj, kind, rows, lr):
    optimizer = torch.optim.AdamW(obj.params, lr=lr)
    for step, batch in enumerate(rows.split(2), 1):
        optimizer.zero_grad(set_to_none=True)
        metrics(obj, batch, kind)[0].mean().backward()
        torch.nn.utils.clip_grad_norm_(obj.params, 1., error_if_nonfinite=True)
        optimizer.step()
        yield step


def new_adapter(model, kind):
    return Transport(model) if kind in ("local", "transport") else Fit(model, kind)


def fit(model, kind, rows, dev, neutral):
    start = time.perf_counter()
    best, choice, params = neutral, [0, 0], None
    trace = []
    for lr in RATES[kind]:
        obj = new_adapter(model, kind)
        for step in updates(obj, kind, rows, lr):
            if step % 12 == 0:
                value = sum(score(obj, dev, kind)["nll"]) / len(dev)
                print(kind, lr, step, value, flush=True)
                trace.append([lr, step, value])
                if value < best:
                    best, choice = value, [lr, step]
                    params = [p.detach().clone() for p in obj.params]
    with torch.no_grad():
        if params is None:
            for p in obj.params:
                p.zero_()
        else:
            for p, value in zip(obj.params, params):
                p.copy_(value)
    print(kind, choice, best, flush=True)
    return obj, dict(trace=trace, selected=choice, trainable=sum(p.numel() for p in obj.params),
                     seconds=time.perf_counter()-start)


@torch.no_grad()
def replay(obj, ids):
    full = obj.logits(ids)
    state, outputs = None, []
    for chunk in ids.split([13, 1, 17, 1], dim=1):
        logits, state = obj.step(chunk, state)
        outputs.append(logits)
    streamed = torch.cat(outputs, dim=1)
    return dict(max_abs_error=(full-streamed).abs().max().item(),
                disagreements=int((full.argmax(-1) != streamed.argmax(-1)).sum()),
                lag_bytes=sum(x.numel()*x.element_size() for x in state.lag))


def load_checkpoint(model_dir, key, threads=1):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(36)
    path = model_dir/key.split("/")[-1]
    identity = json.loads(PINS.read_text())["development"][key]["identity"]
    for filename, digest in {**identity["files"], "model.safetensors": identity["weight_sha256"]}.items():
        check(path/filename, digest)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, attn_implementation="eager").eval().requires_grad_(False)
    return identity, model, tokenizer


def run(args):
    name = args.model.split("/")[-1]
    identity, model, tokenizer = load_checkpoint(args.model_dir, args.model, threads=2)
    data = windows(args.stdlib, tokenizer)
    neutral = sum(score(model, data["dev"], "frozen")["nll"]) / len(data["dev"])
    print(args.model, neutral, flush=True)
    candidates = {"frozen": model}
    fit_info = {}
    for kind in RATES:
        candidates[kind], fit_info[kind] = fit(model, kind, data["train"], data["dev"], neutral)
    transport = candidates["transport"]
    candidates.update(time=transport, depth=transport, disconnected=transport)
    results = {}
    for kind, adapter in candidates.items():
        start = time.perf_counter()
        values = score(adapter, data["test"], kind)
        results[kind] = dict(**values, seconds=time.perf_counter()-start)
        print(kind, sum(values["nll"])/len(data["test"]), sum(values["correct"]), flush=True)
    report = dict(model=args.model, revision=identity["revision"], python=platform.python_version(),
                  torch=torch.__version__, transformers=transformers.__version__,
                  windows={k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in data.items()},
                  dev_frozen=neutral, fitting=fit_info, test=results,
                  replay=replay(transport, data["test"][:1, :32]))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--stdlib", type=Path, default=Path(sysconfig.get_path("stdlib")))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
