"""Rebuild the summary and paired package-level uncertainty from per-file evidence."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "out/transport"
NAMES = ("pythia-70m", "SmolLM2-135M", "gpt2")
METHODS = ("frozen", "lora", "recency", "neural", "surface", "deep", "mixture", "protected")


def validate(record, manifest):
    if record["manifest"] != hashlib.sha256(manifest).hexdigest():
        raise ValueError("wrong panels")
    if record["prior"] != [.2, .2, .6]:
        raise ValueError("unexpected prior")
    results = record["results"]
    if set(results) != set(METHODS) or set(record["changes"]) != set(METHODS[1:]):
        raise ValueError("incomplete comparison")
    for k, row in results.items():
        if (len(row["nll"]) != 48 or len(row["correct"]) != 48 or
                not all(math.isfinite(v) and v >= 0 for v in row["nll"]) or
                not all(type(v) is int and 0 <= v <= 96 for v in row["correct"])):
            raise ValueError("invalid observations")
        if k != "frozen":
            diff = record["changes"][k]
            if len(diff) != 48 or not all(type(v) is int and 0 <= v <= 96 for v in diff):
                raise ValueError("invalid decision counts")
            for a, b, c in zip(results["lora"]["correct"], row["correct"], diff):
                if abs(a-b) > c or (k in ("protected", "lora") and c):
                    raise ValueError("inconsistent decisions")
    for k, weight in zip(("lora","surface","deep"), record["prior"]):
        gap = np.subtract(results["mixture"]["nll"], results[k]["nll"])
        if (gap * 96 > -math.log(weight) + 1e-7).any():
            raise ValueError("mixture regret bound violated")


def render(root=OUT):
    manifest = (root/"packages.json").read_bytes()
    files = json.loads(manifest)
    train, test = ([s.split("/")[0] for s in files[k]] for k in ("calibration","holdout"))
    if len(train) != 24 or len(test) != 48 or set(train).intersection(test):
        raise ValueError("package overlap or wrong panel size")
    _, group = np.unique(test, return_inverse=True)
    count = group.max()+1
    draws = np.random.default_rng(37).integers(count, size=(20000, count))
    lengths = np.bincount(group)[draws].sum(1)
    lines = ["# Package transfer on three frozen checkpoints", "",
             "Each checkpoint scores 48 files × 96 predictions. The last column counts changes",
             "in top-1 token identity relative to LoRA. Lower NLL is better. Δ is row minus LoRA",
             "in nats/token, with a paired 95% percentile interval resampling whole packages",
             f"({count} groups, 20,000 draws, seed 37). These descriptive intervals do not",
             "cover training variability, pretraining overlap or multiple comparisons.",
             "See [methods and caveats](../../docs/PREFIX_FIELD.md).", ""]
    for name in NAMES:
        record = json.loads((root/f"{name}-prefix.json").read_text())
        if record["model"].split("/")[-1] != name:
            raise ValueError("wrong model")
        validate(record, manifest)
        results = record["results"]
        lines.extend([f"## [{name}]({name}-prefix.json)", "",
                      "| Method | NLL | Δ [95%] | Correct / 4608 | Changed |",
                      "|---|---:|---:|---:|---:|"])
        for key in METHODS:
            row = results[key]
            diff = np.subtract(row["nll"], results["lora"]["nll"])
            means = np.bincount(group, weights=diff)[draws].sum(1)/lengths
            low, high = np.quantile(means, [.025,.975])
            delta = f"{diff.mean():+.4f} [{low:+.4f}, {high:+.4f}]" if key != "lora" else "—"
            changes = "—" if key == "frozen" else sum(record["changes"][key])
            lines.append(f"| {key} | {np.mean(row['nll']):.4f} | {delta} | "
                         f"{sum(row['correct'])} | {changes} |")
        lines.append("")
        for label in ("recency", "neural"):
            cfg = record["params"][label]
            lines.append(f"The selected {label} cache weight was {cfg['weight']}.")
        replay = json.loads((root/f"{name}-replay.json").read_text())
        lines.append("")
        for k in ("mixture", "protected"):
            v = replay[k]
            lines.append(f"Cached {k} replay changed {v['disagreements']}/16 decisions "
                         f"with a maximum target log-probability difference of {v['max_target_error']:.4g}.")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(), end="")
