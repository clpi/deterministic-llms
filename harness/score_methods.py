"""No-oracle, cross-package method ranking with matched candidate sets."""

import argparse
import json
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path

import torch
from collect_prefix import extract
from measure_context import variants
from measure_prefix import history
from measure_transport import MODELS, check, load_checkpoint
from measure_transport import OUT as ADAPTERS
from method_sites import API, NAMES, OUT, digest, sites
from transport_runtime import load


def inputs(examples):
    for rec in examples:
        path = Path(find_spec(rec["package"]).origin).parent / rec["path"]
        raw = path.read_bytes()
        if digest(raw) != rec["sha"]:
            raise ValueError("wrong source")
        rows = [
            (d, p)
            for d, p in sites(raw.decode("utf8"))
            if (d["line"], d["col"]) == (rec["line"], rec["col"])
        ]
        if len(rows) != 1 or not rows[0][0].items() <= rec.items():
            raise ValueError("site mismatch")
        yield rows[0][1]


@torch.no_grad()
def rank(model, tokenizer, obj, params, prompts):
    """Compute logits without the held-out token or subsequent source text."""

    def encode(x):
        return tokenizer.encode(x, add_special_tokens=False)

    options = [encode(name) for name in NAMES]
    if not all(len(x) == 1 for x in options):
        raise ValueError("expected one token per option")
    ids = torch.tensor([x[0] for x in options])
    sequences = [encode(text)[-64:] for text in prompts]
    results = {k: [] for k in ("frozen", "lora", "feedback", "mixture")}
    for i in range(0, len(sequences), 4):
        seq = sequences[i : i + 4]
        batch = torch.tensor([x + [0] * (65 - len(x)) for x in seq])
        pos = torch.tensor([len(x) - 1 for x in seq])
        row = torch.arange(len(seq))
        for method in ("frozen", "lora"):
            with nullcontext() if method == "frozen" else obj.active():
                if method == "frozen":
                    base = (
                        model(batch[:, :-1], use_cache=False)
                        .logits[row, pos]
                        .float()[:, ids]
                        .double()
                    )
                else:
                    data = extract(model, batch, options=ids)
                    # Use the same forward pass for candidates that haven't occurred.
                    # Capture these via the final projection, before sparse reduction.
                    base = data["options"][row, pos].double()
            results[method].extend(base.log_softmax(-1).tolist())
        p = history(data)
        pairs = variants(p, params, data)
        match = (p.ids[:, :, None] == ids) & p.valid[row, pos, :, None]
        for k in ("feedback", "mixture"):
            inside, outside = pairs[k]
            z = torch.where(
                match.any(1), (inside[row, pos, :, None] * match).sum(1), outside[row, pos, None]
            )
            results[k].extend((base + z).log_softmax(-1).tolist())
        if i % 16 == 12:
            print(i + 4, flush=True)
    return results


def run(args):
    name = args.model.split("/")[-1]
    identity, model, tokenizer = load_checkpoint(args.model_dir, args.model)
    cfg = json.loads((ADAPTERS / f"{name}-context.json").read_text())
    sums = {
        k: v for v, k in (s.split() for s in (ADAPTERS / "SHA256SUMS").read_text().splitlines())
    }
    path = ADAPTERS / f"{name}.safetensors"
    check(path, sums[path.name])
    if cfg["binding"]["checkpoint"] != identity["weight_sha256"]:
        raise ValueError("wrong checkpoint")
    obj = load(model, path, cfg["binding"])
    manifest = (OUT / "sites.json").read_bytes()
    if args.prompt is not None:
        from report_methods import order

        if (
            not args.prompt.endswith(".")
            or args.receiver is None
            or args.arity is None
            or args.arity < 0
        ):
            raise ValueError("expected a prefix ending in '.', --receiver and --arity")
        counts = {(k, m): n for k, m, n in json.loads(manifest)["counts"]}
        scores = rank(model, tokenizer, obj, cfg["params"], [args.prompt])
        result = {
            k: {
                mode: order(v[0], counts, args.receiver, args.arity, args.used, mode)
                for mode in ("raw", "receiver", "shape", "combined", "prior")
            }
            for k, v in scores.items()
        }
        print(json.dumps(result))
        return
    prompts = list(inputs(json.loads(manifest)["examples"]))
    scores = rank(model, tokenizer, obj, cfg["params"], prompts)
    report = {
        "model": args.model,
        "revision": identity["revision"],
        "manifest": digest(manifest),
        "names": NAMES,
        "scores": scores,
    }
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / f"{name}-methods.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--prompt")
    p.add_argument("--receiver", choices=API)
    p.add_argument("--arity", type=int)
    p.add_argument("--used", action="store_true")
    run(p.parse_args())
