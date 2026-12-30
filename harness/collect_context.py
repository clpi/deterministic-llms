"""One full-context LoRA forward per source file, keeping causal cache statistics."""
from pathlib import Path
import argparse
import json

import torch
import transformers
from safetensors.torch import save_file

from collect_prefix import MODELS, OUT, extract
from measure_transport import load_checkpoint, check
from transport_runtime import load

CONTEXT = 256
LENGTH = 96


def collect(args):
    torch.set_num_threads(1)
    name = args.model.split("/")[-1]
    root = Path(transformers.__file__).parent / "models"
    identity, model, tokenizer = load_checkpoint(args.model_dir, args.model)
    report = json.loads((OUT/f"{name}-prefix.json").read_text())
    binding = report["binding"]
    if binding["checkpoint"] != identity["weight_sha256"]:
        raise ValueError("checkpoint mismatch")
    obj = load(model, OUT/f"{name}.safetensors", binding)
    directory = args.cache/name
    directory.mkdir(exist_ok=True, parents=True)
    files = json.loads((OUT/"models.json").read_text())
    with obj.active():
        for split, docs in files.items():
            for i, (filename, digest) in enumerate(docs.items()):
                path = root / filename
                check(path, digest)
                dest = directory / f"context-{split}-{i}.safetensors"
                if dest.exists():
                    continue
                ids = tokenizer(path.read_text(encoding="utf8"), add_special_tokens=False,
                                verbose=False).input_ids
                k = len(ids)//2
                rows = torch.tensor([ids[k-CONTEXT:k+LENGTH+1]])
                if rows.size(1) != CONTEXT + LENGTH + 1:
                    raise ValueError("short model source")
                result = extract(model, rows)
                temp = dest.with_suffix(".tmp")
                save_file(result, temp, metadata=dict(binding, source=digest))
                temp.replace(dest)
                if i % 4 == 3:
                    print(name, split, i+1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    collect(p.parse_args())
