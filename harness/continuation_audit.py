"""Measure transfer by available context length, defined before observing the label."""

import argparse
from pathlib import Path

import torch
from continuation_baselines import publish
from continuation_field import measure
from continuation_runtime import corrections, profile
from fit_continuations import load
from source_panels import DEST, MODELS, digest, manifest


def audit(args):
    key = args.model.split("/")[-1]
    params = profile(args.model, args.output)
    for split in args.splits:
        rows = []
        for data in load(args.cache, args.model, split, manifest()[split]):
            # Longest exact match in the reference tape, using only the prefix.
            length = data["summary"][:, 0].expm1().round().int()
            bands = [length < 4, (length >= 4) & (length < 12), length >= 12]
            scores = corrections(data, params)
            predictions = {
                k: measure(data, scores[k]) for k in ("frozen", "cache", "external", "joint")
            }
            row = []
            for mask in bands:
                stats = {
                    k: [float(loss[mask].sum()), int((winner[mask] == data["target"][mask]).sum())]
                    for k, (loss, winner) in predictions.items()
                }
                row.append([int(mask.sum()), stats])
            rows.append(row)
        publish(
            args.output / f"{key}-{split}-contexts.json",
            {
                "model": args.model,
                "split": split,
                "fit": digest((args.output / f"{key}-fit.json").read_bytes()),
                "rows": rows,
            },
        )
        print(key, split, "audited", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, default=DEST)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument(
        "--splits", nargs="+", choices=["transformers", "sympy"], default=["transformers", "sympy"]
    )
    torch.set_num_threads(1)
    audit(p.parse_args())
