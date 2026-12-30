"""Recompute model selection and paired file statistics from raw evidence."""
import json
import math
from pathlib import Path
import re

import numpy as np

OUT = Path(__file__).resolve().parents[1]/"out/transport"
ORDER = ("frozen", "warp", "lora", "local", "transport", "time", "depth", "disconnected")
NAMES = ("pythia-70m",)


def select(neutral, fitting):
    """Choose a whole fitted procedure before generation. Input excludes test."""
    best = (neutral, "frozen", [0, 0])
    for method in ("lora", "warp", "local", "transport"):
        trials = fitting[method]["trace"]
        if len(trials) != 4 or not all(math.isfinite(t[2]) and t[2] >= 0 for t in trials):
            raise ValueError("invalid development trials")
        for rate, step, value in trials:
            if value < best[0]:
                best = value, method, [rate, step]
    if not math.isfinite(neutral) or neutral < 0:
        raise ValueError("invalid development baseline")
    return best


def validate(report):
    if set(report["test"]) != set(ORDER) or set(report["fitting"]) != set(ORDER[1:5]):
        raise ValueError("incomplete comparison")
    if set(report["windows"]) != {"train", "dev", "test"} or not all(
            re.fullmatch("[0-9a-f]{64}", v) for v in report["windows"].values()):
        raise ValueError("invalid token hashes")
    for row in report["test"].values():
        if (len(row["nll"]) != 48 or len(row["correct"]) != 48 or
                not all(math.isfinite(x) and x >= 0 for x in row["nll"]) or
                not all(type(x) is int and 0 <= x <= 96 for x in row["correct"])):
            raise ValueError("invalid file measurements")
    if len({report["fitting"][m]["trainable"] for m in ("lora", "local", "transport")}) != 1:
        raise ValueError("unmatched rank budget")
    for method, info in report["fitting"].items():
        rates = (.001, .004) if method == "lora" else (.004, .016)
        expected = [[lr, step] for lr in rates for step in (12, 24)]
        if [v[:2] for v in info["trace"]] != expected:
            raise ValueError("incomplete development sweep")
        trace = [[0, 0, report["dev_frozen"]]] + info["trace"]
        if (not all(math.isfinite(v) and v >= 0 for _, _, v in trace)
                or min(trace, key=lambda x: x[2])[:2] != info["selected"]):
            raise ValueError("selection disagrees with development loss")


def render(root=OUT):
    lines = [
        "# File-disjoint CPython comparison", "",
        "Each model scores 48 files × 96 next-token predictions. Lower NLL is better.",
        "Δ is transport minus the named row in nats/token. Negative favors transport.",
        "The 95% percentile intervals resample paired files 20,000 times (seed 37).",
        "They describe this panel, with no adjustment for multiple comparisons,",
        "pretraining overlap, related files, different training seeds or model selection.",
        "The final three rows disable paths after fitting transport. They are diagnostics.",
        "See [protocol and limitations](../../docs/TRANSPORT.md).", ""]
    indices = np.random.default_rng(37).integers(48, size=(20000, 48))
    for name in NAMES:
        r = json.loads((root/f"{name}.json").read_text())
        if r["model"].split("/")[-1] != name:
            raise ValueError("wrong model")
        validate(r)
        table = r["test"]
        target = np.asarray(table["transport"]["nll"])
        lines.extend([f"## [{name}]({name}.json)", "",
                      "| Method | Trainable | LR / step | NLL | Correct / 4608 | Δ NLL [95%] |",
                      "|---|---:|---:|---:|---:|---:|"])
        for key in ORDER:
            row = table[key]
            count, schedule = "0", "—"
            if key in r["fitting"]:
                info = r["fitting"][key]
                count = str(info["trainable"])
                rate, step = info["selected"]
                schedule = f"{rate} / {step}"
            elif key != "frozen":
                count, schedule = "shared", "shared"
            delta = target - np.asarray(row["nll"])
            lo, hi = np.quantile(delta[indices].mean(1), [.025, .975])
            interval = "—" if key == "transport" else f"{delta.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
            lines.append(f"| {key} | {count} | {schedule} | {np.mean(row['nll']):.4f} "
                         f"| {sum(row['correct'])} | {interval} |")
        dev, method, _ = select(r["dev_frozen"], r["fitting"])
        lines.extend(["", f"The follow-up development selector picks **{method}** "
                      f"({dev:.4f} development NLL)."])
        replay = r["replay"]
        lines.extend(["", f"Streaming lag adds {replay['lag_bytes']} bytes per sequence. "
                      f"Chunking changed {replay['disagreements']}/32 greedy decisions. "
                      f"Maximum absolute logit difference was {replay['max_abs_error']:.3g}.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(), end="")
