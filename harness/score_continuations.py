"""Replay predictions and check all guards using complete causal sparse statistics."""

import argparse
from pathlib import Path

import torch
from continuation_baselines import publish
from continuation_field import measure
from continuation_runtime import aggregate, corrections, guard, profile
from fit_continuations import MIX, load
from source_panels import DEST, MODELS, ROSTER, digest, manifest


def evaluate(data, params):
    shifts = corrections(data, params)
    shifts["protected"] = guard(data, shifts["joint"])
    shifts["hedge"] = aggregate(data, shifts)
    outcomes = {k: measure(data, s) for k, s in shifts.items()}
    truth = data["target"]
    previous = outcomes["frozen"][1]
    if not torch.equal(previous, outcomes["protected"][1]):
        raise ArithmeticError("protected choice changed")
    # Float32 vocabulary log-softmax need not sum to one in float64. Independently
    # sum the represented masses and verify the normalized target for every row.
    mass = (data["base"].double().exp() * data["valid"]).sum(1) + data["tail"].double().exp()
    normalized = mass.log() - data["truth"].double()
    if (outcomes["frozen"][0] - normalized).abs().max() > 1e-12:
        raise ArithmeticError("inexact base partition")
    cumulative = outcomes["hedge"][0].cumsum(0)
    paths = torch.stack([outcomes[k][0].cumsum(0) for k in MIX], 1)
    limit = paths - paths.new_tensor(list(MIX.values())).log()
    if (cumulative + (-limit).logsumexp(1)).abs().max() > 1e-6:
        raise ArithmeticError("posterior identity failed")
    result = {}
    for k, (loss, pred) in outcomes.items():
        if not torch.isfinite(loss).all():
            raise ArithmeticError("nonfinite losses")
        result[k] = [float(loss.mean()), int((pred == truth).sum()), int((pred != previous).sum())]
    return result


def run(args):
    name = args.model.split("/")[-1]
    params = profile(args.model, args.output)
    panels = manifest()
    for split in args.splits:
        rows = []
        maximum = 0.0
        for data in load(args.cache, args.model, split, panels[split]):
            rows.append(evaluate(data, params))
            maximum = max(
                maximum,
                float(
                    (
                        data["base"].double().exp().masked_fill(~data["valid"], 0.0).sum(1)
                        + data["tail"].double().exp()
                        - 1
                    )
                    .abs()
                    .max()
                ),
            )
        print(
            name,
            split,
            {
                k: (round(sum(r[k][0] for r in rows) / len(rows), 5), sum(r[k][1] for r in rows))
                for k in rows[0]
            },
            flush=True,
        )
        publish(
            args.output / f"{name}-{split}.json",
            {
                "model": args.model,
                "split": split,
                "manifest": digest(ROSTER.read_bytes()),
                "mass_error": maximum,
                "fit": digest((args.output / f"{name}-fit.json").read_bytes()),
                "rows": rows,
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, default=DEST)
    p.add_argument(
        "--splits",
        nargs="+",
        choices=["legacy", "transformers", "sympy"],
        default=["legacy", "transformers", "sympy"],
    )
    torch.set_num_threads(1)
    run(p.parse_args())
