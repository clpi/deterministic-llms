"""Extract sufficient statistics once per pretrained model and package window."""
import argparse
import hashlib
import json
from pathlib import Path
import sysconfig

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from measure_transport import MODELS, OUT, load_checkpoint, windows, score
from transport_runtime import load, prepare, save

# Fixed before package evaluation, from the top-level module development runs.
RECIPES = dict(zip(MODELS, (.001, .004, .004)))


def keys(hidden):
    """Three views of the decoder residual trajectory, without embeddings."""
    layers = len(hidden) - 1
    return torch.stack([F.normalize(hidden[i].float(), dim=-1)
                        for i in (1, (layers + 1)//2, layers)], dim=1)


@torch.no_grad()
def extract(model, rows, *, options=None):
    ids, target = rows[:, :-1], rows[:, 1:]
    result = model(input_ids=ids, use_cache=False, output_hidden_states=True)
    h = keys(result.hidden_states)
    logp = result.logits.float().log_softmax(-1)
    selected = {} if options is None else {"options": result.logits.float().index_select(2, options)}
    old = logp.gather(2, ids.unsqueeze(1).expand(-1, ids.size(1), -1))
    truth = logp.gather(2, target.unsqueeze(-1)).squeeze(-1)
    # Preserve the best token outside the prefix for exact top-1 recomputation.
    t = torch.arange(ids.size(1))
    seen = t[None, :] <= t[:, None]
    mask = torch.zeros_like(logp, dtype=torch.bool)
    mask.scatter_add_(2, ids[:, None, :].expand_as(old), seen.expand_as(old))
    logp.masked_fill_(mask, -torch.inf)
    other, index = logp.max(-1)
    return dict(ids=ids.clone(), target=target.clone(), truth=truth,
                old=old, other=other, index=index, gram=h @ h.transpose(-1, -2), **selected)


def collect(args):
    key = args.model
    identity, model, tokenizer = load_checkpoint(args.model_dir, key)
    training = windows(args.stdlib, tokenizer, only="train")["train"]
    data = windows(args.stdlib, tokenizer, manifest="packages.json")
    folder = args.cache / key.split("/")[-1]
    folder.mkdir(exist_ok=True, parents=True)
    binding = {"kind": "lora", "checkpoint": identity["weight_sha256"],
               "training": hashlib.sha256(training.numpy().tobytes()).hexdigest(),
               "recipe": str(RECIPES[key]) + "/24"}
    path = folder/"base.safetensors"
    if not path.exists():
        fit = prepare(model, training, [RECIPES[key], 24], "lora")
        save(fit, path, binding)
    fit = load(model, path, binding)
    print("fitted", key, flush=True)
    for split, rows in data.items():
        digest = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
        path = folder/f"{split}.safetensors"
        if not path.exists():
            batches = []
            with fit.active():
                for i, batch in enumerate(rows.split(2)):
                    batches.append(extract(model, batch))
                    if i % 4 == 3:
                        print(split, 2*(i+1), flush=True)
            tensors = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
            save_file(tensors, path, metadata=dict(binding, tokens=digest))
    path = folder/"frozen.json"
    if not path.exists():
        path.write_text(json.dumps(score(model, data["holdout"], "frozen")))
    print("done", key, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--stdlib", type=Path, default=Path(sysconfig.get_path("stdlib")))
    collect(p.parse_args())
