"""Model-free, model-only and combined decisions on the same method holes."""

import json
import math
from collections import Counter

from compile_behavior import MODELS
from method_sites import API, NAMES, OUT, digest, feasible, features


def order(scores, counts, kind, arity, used, mode):
    if len(scores) != len(NAMES) or not all(math.isfinite(s) for s in scores):
        raise ValueError("invalid candidate logits")
    choices = feasible(kind, arity, used)
    if mode == "raw":
        choices = NAMES
    elif mode == "receiver":
        choices = list(API[kind])
    elif mode not in ("shape", "prior", "combined"):
        raise ValueError("unknown ranker")
    condition = features(kind, arity, used)

    def key(name):
        score = scores[NAMES.index(name)]
        boost = math.log1p(counts.get((condition, name), 0))
        value = boost if mode == "prior" else score + (0.5 * boost if mode == "combined" else 0.0)
        return -value, name

    return sorted(choices, key=key)


def ranking(root=OUT):
    raw = (root / "sites.json").read_bytes()
    sites = json.loads(raw)
    counts = {(k, m): n for k, m, n in sites["counts"]}
    rows = sites["examples"]
    if len({(r["package"], r["path"]) for r in rows}) != 64 or len(rows) != 64:
        raise ValueError("expected one site per file")
    result = []
    for model in MODELS:
        report = json.loads((root / f"{model}-methods.json").read_text())
        if (
            report["manifest"] != digest(raw)
            or report["names"] != NAMES
            or report["model"].split("/")[-1] != model
        ):
            raise ValueError("misbound score panel")
        for name in ("frozen", "lora", "feedback", "mixture"):
            values = report["scores"][name]
            for mode in ("raw", "receiver", "shape", "combined", "prior"):
                if mode == "prior" and (model != MODELS[0] or name != "frozen"):
                    continue
                choices = [
                    order(scores, counts, r["kind"], r["arity"], r["used"], mode)
                    for r, scores in zip(rows, values, strict=True)
                ]
                if not all(choices):
                    raise ValueError("empty domain")
                guess = [c[0] for c in choices]
                if mode == "prior":
                    model_name = "no model"
                else:
                    model_name = model + "/" + name
                result.append((model_name, mode, guess))
    return rows, result


def render(root=OUT):
    rows, results = ranking(root)
    labels = Counter(r["label"] for r in rows)
    lines = [
        "# Method holes without behavioral answers",
        "",
        "One site per source file, 32 SymPy and 32 NetworkX. All methods rank",
        "a fixed vocabulary of standalone single-token names. The raw rows are",
        "unconstrained within that vocabulary. Other rows use receiver type",
        "or additional call metadata. Combined adds half the log of one plus",
        "the CPython training count for that shape. Macro recall weights each",
        f"of {len(labels)} observed names equally. See [protocol](../../docs/BEHAVIOR.md).",
        "",
        "| Scorer | Evidence | SymPy | NetworkX | Correct / 64 | Macro recall | Invalid shape |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, mode, pred in results:
        correct = [s == r["label"] for r, s in zip(rows, pred)]
        macro = sum(ok / labels[r["label"]] for ok, r in zip(correct, rows)) / len(labels)
        invalid = sum(
            s not in feasible(r["kind"], r["arity"], r["used"]) for r, s in zip(rows, pred)
        )
        lines.append(
            f"| {name} | {mode} | {sum(correct[:32])} | {sum(correct[32:])} | "
            f"{sum(correct)} | {macro:.1%} | {invalid} |"
        )
    prior = next(guess for _, mode, guess in results if mode == "prior")
    lines.extend(
        [
            "",
            "## Matched differences against the model-free count prior",
            "",
            "Wins and losses are changes in exact match at the same sites. The two-sided",
            "exact sign test uses only discordant pairs. These are descriptive comparisons",
            "on a selected sample, without multiplicity or source-dependence correction.",
            "",
            "| Combined scorer | Wins | Losses | Ties | p |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, mode, pred in results:
        if mode != "combined":
            continue
        diffs = Counter((a == r["label"]) - (b == r["label"]) for a, b, r in zip(pred, prior, rows))
        wins, losses = diffs[1], diffs[-1]
        n = wins + losses
        prob = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
        lines.append(f"| {name} | {wins} | {losses} | {diffs[0]} | {prob:.4f} |")
    lines.extend(
        [
            "",
            "The shape filter uses inferred receiver, positional argument count and",
            "whether the return value is consumed. Passing it does not establish",
            "semantic correctness. Exact match counts the original method spelling.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(), end="")
