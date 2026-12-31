"""Fit sparse logit controls on the calibration files only."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import torch
from collect_continuations import START, TOP, binding
from continuation_baselines import publish
from continuation_field import design, field
from continuation_index import DEPTHS, WIDTH
from measure_transport import PINS
from safetensors import safe_open
from source_panels import DEST, MODELS, ROSTER, digest, manifest

MODES = ("local", "external", "joint")
RIDGE = 12.0
MIX = {"frozen": 0.125, "cache": 0.125, "local": 0.125, "external": 0.125, "joint": 0.5}


def identity(model):
    return json.loads(PINS.read_text())["development"][model]["identity"]


def load(cache, model, split, records):
    key = model.split("/")[-1]
    info = identity(model)
    for i, sha in enumerate(records.values()):
        with safe_open(cache / key / f"{split}-{i}.safetensors", framework="pt") as f:
            if f.metadata() != binding(info, split, sha):
                raise ValueError("cache binding mismatch")
            names = f.keys()
            row = {k: f.get_tensor(k) for k in names}
        yield row


def tune_cache(samples):
    # A probability mixture is affine. The sufficient statistics are the
    # ratios of the two retrieval probabilities to the observed base score.
    slope = []
    for data, fields in samples:
        match = data["valid"] & (data["columns"] == data["target"][:, None])

        pair = []
        for key in ("local", "remote"):
            values = fields[key].double()
            pair.append((values * match).sum(1) * (-data["truth"].double()).exp() - values.sum(1))
        slope.append(torch.stack(pair, 1))
    ratios = torch.cat(slope)
    grid = (0.0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9)
    trials = [
        (float(torch.log1p(a * ratios[:, 0] + b * ratios[:, 1]).sum()), -a, -b)
        for a in grid
        for b in grid
        if a + b < 0.99
    ]
    _, a, b = max(trials)
    return [-a, -b]


def validate(bundle):
    a, b = bundle["cache"]
    if not (a >= 0 and b >= 0 and a + b < 1):
        raise ValueError("invalid retrieval weights")
    for mode, dim in zip(MODES, (38, 44, 59)):
        coeff = torch.tensor(bundle["params"][mode], dtype=torch.double)
        if coeff.shape != (dim,) or not torch.isfinite(coeff).all():
            raise ValueError("bad calibration coefficients")
    return bundle


class Partition(NamedTuple):
    """Per-candidate group, base log probability, per-row tail mass and target mask."""

    group: torch.Tensor
    base: torch.Tensor
    tail: torch.Tensor
    truth: torch.Tensor


def fit(x, partition, ridge=RIDGE):
    """Regularized conditional log likelihood, with an exact outside partition."""
    group, base, tail, truth = partition
    if ridge <= 0 or not torch.isfinite(x).all():
        raise ValueError("invalid fit")
    mass = base.double().exp()
    # Whiten the initial curvature to make correlated suffix features tractable.
    means = x.new_zeros(len(tail), x.size(1)).index_add_(0, group, x * mass.float()[:, None])
    fisher = (x.T @ (x * mass.float()[:, None])).double() - means.double().T @ means.double()
    eye = torch.eye(x.size(1), dtype=torch.double)
    transform = torch.linalg.solve_triangular(
        torch.linalg.cholesky((fisher + fisher.T) * 0.5 + ridge * eye).T, eye, upper=True
    )
    u = torch.zeros(x.size(1), dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([u], lr=1.0, max_iter=45, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad(set_to_none=True)
        theta = transform @ u
        shift = (x @ theta.float()).double()
        z = tail.index_add(0, group, mass * shift.exp())
        val = z.log().sum() - shift[truth].sum() + 0.5 * ridge * theta.square().sum()
        val.backward()
        return val

    opt.step(objective)
    theta = transform @ u.detach()
    if not torch.isfinite(theta).all():
        raise ArithmeticError("nonfinite parameters")
    return theta.tolist()


def metadata(model):
    return {
        "model": model,
        "checkpoint": identity(model)["weight_sha256"],
        "manifest": digest(ROSTER.read_bytes()),
        "start": START,
        "top": TOP,
        "width": WIDTH,
        "depths": list(DEPTHS),
        "ridge": RIDGE,
        "prior": MIX,
    }


def calibrate(cache, model):
    records = manifest()["fit"]
    samples = [(d, field(d)) for d in load(cache, model, "fit", records)]
    return dict(metadata(model), **estimate(samples, model))


def estimate(samples, model):
    mixture = tune_cache(samples)
    print(model, "cache", mixture, flush=True)
    base, tail, truth, groups = [], [], [], []
    offset = 0
    for d, _ in samples:
        i, j = d["valid"].nonzero(as_tuple=True)
        groups.append(i + offset)
        offset += len(d["target"])
        base.append(d["base"][i, j])
        tail.append(d["tail"].double().exp())
        truth.append(d["columns"][i, j] == d["target"][i])
    partition = Partition(*(torch.cat(v) for v in (groups, base, tail, truth)))
    params = {}
    for mode in MODES:
        x = torch.cat([design(f, mode)[d["valid"]] for d, f in samples])
        params[mode] = fit(x, partition)
        print(model, mode, x.shape, flush=True)
        del x
    return {"params": params, "cache": mixture}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    torch.set_num_threads(1)
    name = args.model.split("/")[-1]
    publish(args.output / f"{name}-fit.json", calibrate(args.cache, args.model))
