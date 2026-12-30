"""Out-of-sample evaluation on a second, disjoint set of implementation files."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
import transformers
from collect_context import CONTEXT, LENGTH, MODELS, OUT, extract
from measure_context import decisions, history
from measure_paths import DEST, path_margin
from measure_transport import check, load_checkpoint
from switch_field import EXPERTS, panel
from transport_runtime import load


def sample(root):
    old = json.loads((OUT / "models.json").read_text())
    excluded = {name.split("/")[0] for docs in old.values() for name in docs}
    hashes = {h for docs in old.values() for h in docs.values()}
    choices = []
    for path in root.glob("*/modeling_*.py"):
        if path.parent.name in excluded or path.name != f"modeling_{path.parent.name}.py":
            continue
        raw = path.read_bytes()
        if len(raw) < 20000 or sha256(raw).hexdigest() in hashes:
            continue
        name = path.relative_to(root).as_posix()
        choices.append(
            (sha256(("switch-v1/" + name).encode()).hexdigest(), name, sha256(raw).hexdigest())
        )
    selected = {name: digest for _, name, digest in sorted(choices)[:32]}
    if len(selected) != 32 or len(set(selected.values())) != 32:
        raise ValueError("insufficient unique files")
    return selected


def run(args):
    root = Path(transformers.__file__).parent / "models"
    paths = sample(root)
    manifest = args.output / "transfer.json"
    if manifest.exists() and paths != json.loads(manifest.read_text()):
        raise ValueError("mismatched split")
    manifest.write_text(json.dumps(paths, indent=2) + "\n")
    name = args.model.split("/")[-1]
    record = json.loads((args.output / f"{name}.json").read_text())
    identity, model, tokenizer = load_checkpoint(args.model_dir, args.model)
    if (
        identity["weight_sha256"] != record["binding"]["checkpoint"]
        or args.model != record["model"]
    ):
        raise ValueError("wrong model")
    sums = {
        k: v for v, k in (line.split() for line in (OUT / "SHA256SUMS").read_text().splitlines())
    }
    path = OUT / f"{name}.safetensors"
    check(path, sums[path.name])
    adapter = load(model, path, record["binding"])
    results = []
    for filename, digest in paths.items():
        check(root / filename, digest)
        ids = tokenizer(
            (root / filename).read_text(encoding="utf8"), add_special_tokens=False, verbose=False
        ).input_ids
        k = len(ids) // 2
        tokens = torch.tensor([ids[k - CONTEXT : k + LENGTH + 1]])
        if tokens.shape != (1, CONTEXT + LENGTH + 1):
            raise ValueError("short window")
        with torch.no_grad():
            frozen = model(tokens[:, :-1], use_cache=False).logits[0, CONTEXT:].float()
            labels = tokens[0, CONTEXT + 1 :]
            loss = torch.nn.functional.cross_entropy(frozen, labels, reduction="none").double()
            correct = int((frozen.argmax(-1) == labels).sum())
            del frozen
        with adapter.active():
            data = extract(model, tokens)
        p = history(data)
        pairs = panel(p, record["params"], data, CONTEXT)
        losses = {
            k: (-data["truth"].double() - p.observed(v, data["target"]))[:, CONTEXT:]
            for k, v in pairs.items()
        }
        hits = {
            k: int((decisions(p, data, v) == data["target"])[:, CONTEXT:].sum())
            for k, v in pairs.items()
        }
        hits["frozen"] = correct
        losses["frozen"] = loss[None]
        opt, gap = path_margin(torch.stack([losses[k] for k in EXPERTS], -1), losses["switch"])
        results.append(
            {
                "source": digest,
                "nll": {k: float(v.mean()) for k, v in losses.items()},
                "correct": hits,
                "path_minimum": opt[0].tolist(),
                "margin": float(gap[0]),
            }
        )
        if len(results) % 4 == 0:
            print(name, len(results), flush=True)
    result = {
        "model": args.model,
        "profile": sha256((args.output / f"{name}.json").read_bytes()).hexdigest(),
        "transformers": transformers.__version__,
        "rows": results,
    }
    (args.output / f"{name}-transfer.json").write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    run(parser.parse_args())
