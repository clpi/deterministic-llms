"""Score fixed executable alternatives before observing any target behavior."""

import argparse
import json
import platform
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import transformers
from behavior_tasks import UNIQUE, tasks
from collect_prefix import extract
from measure_context import variants
from measure_prefix import history
from measure_transport import MODELS, OUT, check, load_checkpoint
from transport_runtime import load


@torch.no_grad()
def score(model, tokenizer, adapter, params, prefix, choices):
    """Fixed token boundary. Teacher force through the terminating newline."""

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    start = encode(prefix)
    sequences = [start + encode(option + "\n") for option in choices]
    if any(
        tokenizer.decode(x, clean_up_tokenization_spaces=False) != prefix + choice + "\n"
        for x, choice in zip(sequences, choices)
    ):
        raise ValueError("tokenization changed candidate")
    n = max(map(len, sequences))
    if n > 352:
        raise ValueError("candidate exceeds the feedback window")
    valid = torch.arange(n - 1)[None, :] < torch.tensor(list(map(len, sequences)))[:, None] - 1
    valid[:, : len(start) - 1] = False
    ids = torch.tensor([seq + [0] * (n - len(seq)) for seq in sequences])
    result = {k: [] for k in ("frozen", "lora", "deep", "feedback", "mixture")}
    for i in range(0, len(ids), 4):
        batch, mask = ids[i : i + 4], valid[i : i + 4]
        for method in ("frozen", "lora"):
            with nullcontext() if method == "frozen" else adapter.active():
                data = extract(model, batch)
            truth = data["truth"].double()
            result[method].extend((truth * mask).sum(1).tolist())
        p = history(data)
        pairs = variants(p, params, data)
        for k in ("deep", "feedback", "mixture"):
            logp = truth + p.observed(pairs[k], data["target"])
            result[k].extend((logp * mask).sum(1).tolist())
    return {"tokens": [s[len(start) :] for s in sequences], "scores": result}


def run(args):
    name = args.model.split("/")[-1]
    identity, model, tokenizer = load_checkpoint(args.model_dir, args.model)
    adapter_path = OUT / f"{name}.safetensors"
    checksums = {
        n: h for h, n in (line.split() for line in (OUT / "SHA256SUMS").read_text().splitlines())
    }
    check(adapter_path, checksums[adapter_path.name])
    profile = json.loads((OUT / f"{name}-context.json").read_text())
    if identity["weight_sha256"] != profile["binding"]["checkpoint"]:
        raise ValueError("wrong checkpoint")
    obj = load(model, adapter_path, profile["binding"])
    evidence = {
        "model": args.model,
        "revision": identity["revision"],
        "adapter": checksums[adapter_path.name],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "families": {},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{name}.json"
    for task in tasks():
        begin = time.perf_counter()
        row = score(
            model,
            tokenizer,
            obj,
            profile["params"],
            task.prefix,
            [task.completion(i) for i in range(len(task.choices))],
        )
        row["digest"] = task.digest(tuple(task.outcomes()))
        evidence["families"][task.name] = row
        print(name, task.name, round(time.perf_counter() - begin, 2), flush=True)
    evidence["regression"] = score(
        model, tokenizer, obj, profile["params"], UNIQUE, [*tasks()[0].choices, "append(item)"]
    )
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(name, "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model", required=True, choices=MODELS)
    run(p.parse_args())
