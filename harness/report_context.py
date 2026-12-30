"""Paired source-file results for matched 256-token warmup windows."""
import json
from pathlib import Path
import numpy as np

from report_prefix import OUT, NAMES

METHODS = ("lora", "recency", "neural", "surface", "deep", "feedback", "mixture", "protected")


def render(root=OUT):
    docs = json.loads((root/"models.json").read_text())
    a,b = [set(k.split("/")[0] for k in docs[key]) for key in ("calibration","holdout")]
    if len(a)!=16 or len(b)!=32 or a & b:
        raise ValueError("invalid model split")
    lines = ["# Source completion with a shared 256-token warmup", "",
             "Each model scores 96 next tokens in each of 32 Transformers source files.",
             "Each row uses the same LoRA weights and the same visible tokens. Lower NLL is better.",
             "Δ is row minus LoRA. Brackets show a paired 95% percentile interval over files",
             "(20,000 draws, seed 37). Related implementations can share code. The intervals",
             "do not include training variation, pretraining overlap or multiple comparisons.",
             "See [protocol](../../docs/PREFIX_FIELD.md).", ""]
    draws = np.random.default_rng(37).integers(32, size=(20000, 32))
    for name in NAMES:
        record = json.loads((root/f"{name}-context.json").read_text())
        table = record["results"]
        if (set(table)!=set(METHODS) or record["model"].split("/")[-1]!=name
                or record["prior"]!=[.15,.15,.20,.50]):
            raise ValueError("unexpected profile")
        lines.extend([f"## [{name}]({name}-context.json)", "",
                      "| Method | NLL | Δ [95%] | Correct / 3072 | Changed vs LoRA |",
                      "|---|---:|---:|---:|---:|"])
        for key in METHODS:
            row = table[key]
            if (set(row)!={"nll","correct","changed"} or any(len(s)!=32 for s in row.values())
                    or not all(np.isfinite(x) and x >= 0 for x in row["nll"])
                    or not all(type(v) is int and 0<=v<=96 for v in row["correct"]+row["changed"])):
                raise ValueError("bad file counts or loss")
            if any(abs(i-j)>c or (key in ("lora","protected") and c)
                   for i,j,c in zip(row["correct"],table["lora"]["correct"],row["changed"])):
                raise ValueError("inconsistent decision changes")
            d = np.subtract(row["nll"],table["lora"]["nll"])
            lo, hi = np.quantile(d[draws].mean(1), [.025,.975])
            delta = "—" if key=="lora" else f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
            lines.append(f"| {key} | {np.mean(row['nll']):.4f} | {delta} | "
                         f"{sum(row['correct'])} | {sum(row['changed'])} |")
        lines.append("")
        distance = json.loads((root/f"{name}-distance.json").read_text())
        if len(distance) != 32:
            raise ValueError("missing distance rows")
        for i, file in enumerate(distance):
            if set(file) != {"recent","distant","new"} or sum(v["count"] for v in file.values()) != 96:
                raise ValueError("incorrect distance partition")
            for key in METHODS:
                if any(not 0 <= v["correct"][key] <= v["count"] for v in file.values()):
                    raise ValueError("invalid stratified counts")
                if sum(v["correct"][key] for v in file.values()) != table[key]["correct"][i]:
                    raise ValueError("distance totals disagree")
        lines.extend(["Post-hoc correct counts by previous occurrence of the target", "",
                      "| Previous occurrence | Targets | LoRA | Feedback | Mixture |",
                      "|---|---:|---:|---:|---:|"])
        for key,label in (("recent","Last 96 positions"),("distant","Earlier only"),("new","Unseen in window")):
            n = sum(row[key]["count"] for row in distance)
            counts = [str(sum(row[key]["correct"][m] for row in distance))
                      for m in ("lora","feedback","mixture")]
            lines.append(f"| {label} | {n} | " + " | ".join(counts) + " |")
        stream = json.loads((root/f"{name}-stream.json").read_text())
        lines.extend(["", f"Cached mixture replay changed {stream['disagreements']}/16 decisions. "
                      f"Maximum target log-probability difference was {stream['max_target_error']:.4g}.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(), end="")
