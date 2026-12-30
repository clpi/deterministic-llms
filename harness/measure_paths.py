"""Fit on the original calibration split. Re-evaluate every matched source window."""

import argparse
import json
from pathlib import Path

import torch
from measure_context import CONTEXT, MODELS, OUT, batch, decisions, history
from prefix_field import calibrate
from switch_field import EXPERTS, features, panel, penalty

DEST = OUT.parent / "switch"


def path_margin(losses, actual):
    """Viterbi minimum at every exact switch count, less the achieved loss."""
    b, t, e = losses.shape
    costs = losses[:, :1]
    for i in range(1, t):
        best, idx = costs.topk(2, largest=False)
        cheaper = torch.where(idx[:, :, :1] == torch.arange(e), best[:, :, 1:], best[:, :, :1])
        extended = costs.new_full((b, i + 1, e), torch.inf)
        extended[:, :-1] = costs
        extended[:, 1:] = torch.minimum(extended[:, 1:], cheaper)
        costs = extended + losses[:, i : i + 1]
    optimal = costs.amin(-1)
    bound = optimal.new_tensor([penalty(t, s, e) for s in range(t)])
    gaps = optimal + bound - actual.sum(1, keepdim=True)
    if not torch.isfinite(gaps).all() or gaps.min() < -1e-6:
        raise ArithmeticError("path comparison failed")
    return optimal, gaps.amin(-1)


def measure(folder, name, output):
    src = json.loads((OUT / f"{name}-context.json").read_text())
    docs = json.loads((OUT / "models.json").read_text())
    train, test = [list(docs[k].values()) for k in ("calibration", "holdout")]
    params = src["params"]

    def fit():
        data = batch(folder, "calibration", src["binding"], train, range(len(train)))
        p = history(data)
        x = features(p, p.design(feedback=True).double(), params)
        return calibrate(p, data["target"], x, start=CONTEXT).tolist()

    params["interaction"] = fit()
    print(name, "calibrated", flush=True)
    rows = []
    for i in range(0, len(test), 2):
        data = batch(folder, "holdout", src["binding"], test, range(i, i + 2))
        p = history(data)
        preds = panel(p, params, data, CONTEXT)
        losses = {
            k: (-data["truth"].double() - p.observed(v, data["target"]))[:, CONTEXT:]
            for k, v in preds.items()
        }
        hits = {
            k: (decisions(p, data, v) == data["target"])[:, CONTEXT:].sum(1)
            for k, v in preds.items()
        }
        minimum, gap = path_margin(torch.stack([losses[k] for k in EXPERTS], -1), losses["switch"])
        for j in (0, 1):
            nll = {k: float(v[j].mean()) for k, v in losses.items()}
            correct = {k: int(v[j]) for k, v in hits.items()}
            for k, result in src["results"].items():
                if (
                    abs(nll[k] - result["nll"][i + j]) > 1e-5
                    or correct[k] != result["correct"][i + j]
                ):
                    raise ValueError(f"reference changed {name} {i + j} {k}")
            rows.append(
                {
                    "source": test[i + j],
                    "nll": nll,
                    "correct": correct,
                    "path_minimum": minimum[j].tolist(),
                    "margin": float(gap[j]),
                }
            )
        if i % 8 == 6:
            print(name, i + 2, flush=True)
    report = {
        "model": src["model"],
        "binding": src["binding"],
        "experts": EXPERTS,
        "params": params,
        "rows": rows,
    }
    output.mkdir(exist_ok=True, parents=True)
    (output / f"{name}.json").write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(
        name,
        {k: round(sum(r["nll"][k] for r in rows) / len(rows), 5) for k in rows[0]["nll"]},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for model in MODELS:
        key = model.split("/")[-1]
        measure(args.cache / key, key, args.output)
