"""Fresh KV-cache replay of one complete transfer window for the outer portfolio."""

import argparse
import json
from pathlib import Path

import torch
import transformers
from collect_context import CONTEXT, LENGTH, MODELS, OUT
from measure_paths import DEST
from measure_transport import check, load_checkpoint
from path_portfolio import ARMS, Portfolio
from report_switch import portfolio
from transport_runtime import load


def run(args):
    name = args.model.split("/")[-1]
    record = json.loads((args.output / f"{name}.json").read_text())
    first = json.loads((args.output / f"{name}-transfer.json").read_text())["rows"][0]
    manifest = json.loads((args.output / "transfer.json").read_text())
    filename = next(iter(manifest))
    file = Path(transformers.__file__).parent / "models" / filename
    check(file, first["source"])
    identity, model, tokenizer = load_checkpoint(args.model_dir, args.model)
    if (
        record["model"] != args.model
        or identity["weight_sha256"] != record["binding"]["checkpoint"]
    ):
        raise ValueError("wrong profile")
    path = OUT / f"{name}.safetensors"
    sums = {
        k: v for v, k in (line.split() for line in (OUT / "SHA256SUMS").read_text().splitlines())
    }
    check(path, sums[path.name])
    adapter = load(model, path, record["binding"])
    ids = tokenizer(
        file.read_text(encoding="utf8"), add_special_tokens=False, verbose=False
    ).input_ids
    k = len(ids) // 2
    decoder = Portfolio(model, adapter, record["params"])
    prediction = decoder.extend(ids[k - CONTEXT : k + 1])
    targets = ids[k + 1 : k + 1 + LENGTH]
    correct = 0
    total = 0.0
    losses = torch.zeros(len(ARMS), dtype=torch.double)
    for i, token in enumerate(targets):
        total -= float(prediction[token])
        losses -= decoder.pending[:, token]
        correct += int(int(prediction.argmax()) == token)
        if i + 1 == LENGTH:
            decoder.finish(token)
        else:
            prediction = decoder.step(token)
    expected = portfolio([first])[0]
    nll = {key: float(v) / LENGTH for key, v in zip(ARMS, losses)}
    difference = max(abs(v - first["nll"][key]) for key, v in nll.items())
    report = dict(
        model=args.model,
        source=first["source"],
        tokens=len(targets),
        correct=correct,
        nll=total / LENGTH,
        reconstructed=expected,
        components=nll,
        max_component_error=difference,
    )
    print(report, flush=True)
    (args.output / f"{name}-portfolio.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEST)
    run(parser.parse_args())
