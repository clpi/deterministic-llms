"""Recompute all tables from the per-file records. No checkpoints required."""

import json
import math
from statistics import median

import numpy as np
from continuation_runtime import profile
from continuation_runtime import validate as validate_fit
from continuation_text import COUNT, HASHES, REVISION
from fit_continuations import MIX, identity
from source_panels import DEST, MODELS, ROOT, ROSTER, digest, manifest

SPLITS = ("transformers", "sympy", "legacy")
OLD = (
    "lora",
    "surface",
    "deep",
    "feedback",
    "mixture",
    "protected",
    "recency",
    "neural",
    "interaction",
    "switch",
)
PRIOR = ("frozen", *("LoRA guard" if k == "protected" else k for k in OLD))
TITLES = {
    "transformers": "Fresh Transformers modules",
    "sympy": "Fresh SymPy modules",
    "legacy": "Previously examined Transformers modules",
}
N = 96


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(rows, count=32):
    require(len(rows) == count, "file count")
    for r in rows:
        require(set(r) == set(MIX) | {"hedge", "protected"}, "missing method")
        for loss, correct, changes in r.values():
            require(
                math.isfinite(loss)
                and loss >= 0
                and type(correct) is int
                and 0 <= correct <= N
                and type(changes) is int
                and abs(correct - r["frozen"][1]) <= changes <= N,
                "invalid metrics",
            )
        require(r["protected"][2] == r["frozen"][2] == 0, "changed protected decision")
        losses = np.array([-N * r[k][0] + math.log(v) for k, v in MIX.items()])
        require(
            abs(float(np.logaddexp.reduce(losses)) + N * r["hedge"][0]) <= 1e-6,
            "incorrect mixture evidence",
        )


def panel(root, model, split):
    key = model.split("/")[-1]
    profile(model, root)
    fit = digest((root / f"{key}-fit.json").read_bytes())
    sources = digest(ROSTER.read_bytes())
    data = read(root / f"{key}-{split}.json")
    require(
        data["fit"] == fit
        and data["manifest"] == sources
        and data["model"] == model
        and data["split"] == split
        and 0 <= data["mass_error"] < 0.001,
        "wrong fit or source",
    )
    rows = data["rows"]
    validate(rows)
    if split == "legacy":
        old = read(ROOT / "switch" / f"{key}-transfer.json")
        require(
            old["model"] == model
            and [r["source"] for r in old["rows"]] == list(manifest()["legacy"].values()),
            "legacy files changed",
        )
        controls = [{k: [r["nll"][k], r["correct"][k]] for k in OLD} for r in old["rows"]]
    else:
        original = read(root / f"{key}-{split}-baselines.json")
        adapter = ROOT / "transport" / f"{key}.safetensors"
        require(
            original["model"] == model
            and original["split"] == split
            and original["manifest"] == sources
            and original["profile"] == digest((ROOT / "switch" / f"{key}.json").read_bytes())
            and original["adapter"] == digest(adapter.read_bytes()),
            "wrong control binding",
        )
        controls = original["rows"]
    combined = []
    for a, b in zip(rows, controls, strict=True):
        require(
            set(b) == set(OLD)
            and all(
                math.isfinite(x) and x >= 0 and type(y) is int and 0 <= y <= N
                for x, y in b.values()
            ),
            "invalid controls",
        )
        combined.append(
            {
                **{k: a[k][:2] for k in ("frozen", "cache", "local", "external", "joint", "hedge")},
                "frozen guard": a["protected"][:2],
                **{("LoRA guard" if k == "protected" else k): v for k, v in b.items()},
            }
        )
    return combined


def strata(root, model, split, rows):
    key = model.split("/")[-1]
    record = read(root / f"{key}-{split}-contexts.json")
    require(
        record["fit"] == digest((root / f"{key}-fit.json").read_bytes())
        and record["model"] == model
        and record["split"] == split,
        "unbound context audit",
    )
    bands = record["rows"]
    names = ("frozen", "cache", "external", "joint")
    for row, group in zip(rows, bands, strict=True):
        require(len(group) == 3 and sum(n for n, _ in group) == N, "missing stratum")
        for name in names:
            require(
                all(0 <= v[name][1] <= n and v[name][0] >= 0 for n, v in group)
                and sum(v[name][1] for _, v in group) == row[name][1]
                and abs(sum(v[name][0] for _, v in group) / N - row[name][0]) < 1e-7,
                "strata do not reconstruct file",
            )
    for label, group in zip(("0–3", "4–11", "12+"), zip(*bands)):
        n = sum(a for a, _ in group)
        if n:
            yield (
                label,
                n,
                [
                    (sum(v[k][0] for _, v in group) / n, sum(v[k][1] for _, v in group) / n)
                    for k in names
                ],
            )


def summary(rows, k):
    return np.mean([r[k][0] for r in rows]), sum(r[k][1] for r in rows)


def interval(values, draws):
    lo, hi = np.quantile(np.asarray(values)[draws].mean(1), [0.025, 0.975])
    return f"{np.mean(values):+.4f} [{lo:+.4f}, {hi:+.4f}]"


def live(root, model):
    key = model.split("/")[-1]
    data = read(root / f"{key}-live.json")
    require(
        data["source"] == next(iter(manifest()["transformers"].values()))
        and data["fit"] == digest((root / f"{key}-fit.json").read_bytes())
        and data["model"] == model
        and data["prompt"] == 257
        and data["positions"] == 16
        and data["threads"] == 1,
        "live replay mismatch",
    )
    require(set(data["results"]) == {"frozen", "joint", "portfolio"}, "missing runtime")
    for mode, trials in data["results"].items():
        calls = 36 if mode == "portfolio" else 18
        require(
            len(trials) == 3
            and all(
                t["calls"] == calls
                and all(math.isfinite(x) and x > 0 for x in t["step_ms"] + t["prefill_ms"])
                and math.isfinite(t["nll"])
                and 0 <= t["correct"] <= 16
                for t in trials
            ),
            "bad timings",
        )
        times = [
            median(t[k][i] for t in trials) for k in ("prefill_ms", "step_ms") for i in range(2)
        ]
        yield (
            f"| [{key}]({key}-live.json) | {mode} | {calls} | "
            + " | ".join(f"{t:.2f}" for t in times)
            + " |"
        )


def wiki(root, model):
    key = model.split("/")[-1]
    record = read(root / f"{key}-wiki.json")
    validate_fit(record["fit"])
    docs = record["articles"]
    require(
        record["model"] == model
        and record["sources"] == HASHES
        and record["revision"] == REVISION
        and record["checkpoint"] == identity(model)["weight_sha256"]
        and record["python_fit"] == digest((root / f"{key}-fit.json").read_bytes())
        and len(docs["validation"]) == len(docs["test"]) == COUNT
        and len(set(docs["validation"] + docs["test"])) == 2 * COUNT,
        "wrong text binding",
    )
    rows = record["rows"]
    validate([{k: v for k, v in r.items() if k != "python_fit"} for r in rows], COUNT)
    for row in rows:
        nll, hits = row["python_fit"]
        require(math.isfinite(nll) and nll >= 0 and 0 <= hits <= N, "text transfer")
    return record


def render(root=DEST):
    comparisons = {
        (model, split): panel(root, model, split) for model in MODELS for split in SPLITS
    }
    draws = np.random.default_rng(71).integers(32, size=(20000, 32))
    lines = [
        "# One-pass continuation results",
        "",
        "Each checkpoint predicts 96 tokens per file after 256 warmup positions. Lower negative",
        "log likelihood (NLL) is better. Accuracy counts exact next-token matches. The main",
        "comparison uses the joint readout throughout. The reference corpus supplies extra",
        "information. The tuned cache and external readout use that same corpus.",
        "See the [protocol and replay instructions](../../docs/CONTINUATIONS.md).",
        "",
        "## Fresh panels",
        "",
        "Differences are joint minus frozen. Brackets are paired 95% percentile intervals",
        "from 20,000 file bootstrap draws with seed 71. Accuracy differences are percentage",
        "points. These are descriptive intervals without multiple comparison correction.",
        "",
        "| Library | Checkpoint | Joint NLL | Δ NLL [95%] | Joint correct / 3072 | Δ points [95%] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split in SPLITS[:2]:
        for model in MODELS:
            rows = comparisons[model, split]
            key = model.split("/")[-1]
            nll, hits = summary(rows, "joint")
            diff = interval([r["joint"][0] - r["frozen"][0] for r in rows], draws)
            accuracy = interval([100 * (r["joint"][1] - r["frozen"][1]) / N for r in rows], draws)
            lines.append(f"| {split} | {key} | {nll:.5f} | {diff} | {hits} | {accuracy} |")
    lines += [
        "",
        "## Comparison with the strongest previous controls",
        "",
        "Choose the lowest mean loss and the largest number correct separately among",
        "eleven controls on each panel. The winners need not coincide. The intervals",
        "below compare to the selected accuracy winner, without adjusting for selection.",
        "Perplexity reduction is 1 − exp(joint NLL − lowest previous NLL).",
        "",
        "| Library | Checkpoint | Perplexity reduction | Previous best correct | Joint gain | Δ points [95%] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    totals = {k: 0 for k in ("prior", "frozen", "cache", "joint", "external", "hedge")}
    for split in SPLITS[:2]:
        for model in MODELS:
            rows = comparisons[model, split]
            best = min(summary(rows, k)[0] for k in PRIOR)
            winner = max(PRIOR, key=lambda k: summary(rows, k)[1])
            previous = summary(rows, winner)[1]
            loss, hits = summary(rows, "joint")
            delta = interval([100 * (r["joint"][1] - r[winner][1]) / N for r in rows], draws)
            for k in totals:
                totals[k] += previous if k == "prior" else summary(rows, k)[1]
            lines.append(
                f"| {split} | {model.split('/')[-1]} | {1 - math.exp(loss - best):.2%} | "
                f"{previous} ({winner}) | {hits - previous:+d} | {delta} |"
            )
    lines += [
        "",
        "Counts summed across model-specific tokenizations give a descriptive total",
        "over 18,432 predictions. The same source files recur across checkpoints.",
        "",
        "| Method | Correct | Accuracy |",
        "|---|---:|---:|",
        *[f"| {k} | {hits:,} | {hits / 18432:.2%} |" for k, hits in totals.items()],
    ]
    lines += [
        "",
        "## Available matching context",
        "",
        "Positions are grouped by the longest preceding token suffix found in reference",
        "memory with a successor. Grouping does not use the next token. Cells show NLL",
        "and accuracy. Long matches can reflect shared templates or copied code.",
        "",
        "| Library | Checkpoint | Match length | Tokens | Frozen | Cache | External | Joint |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS[:2]:
        for model in MODELS:
            key = model.split("/")[-1]
            for label, n, values in strata(root, model, split, comparisons[model, split]):
                cells = " | ".join(f"{a:.4f} / {b:.1%}" for a, b in values)
                lines.append(
                    f"| {split} | [{key}]({key}-{split}-contexts.json) | {label} | {n} | {cells} |"
                )
    for split in SPLITS:
        lines += [
            "",
            f"## {TITLES[split]}",
            "",
            "Each pair is mean NLL and correct predictions out of 3,072. The frozen",
            "guard preserves the original model's decisions. The LoRA guard preserves",
            "the adapter's decisions.",
            "",
            "| Method | "
            + " | ".join(f"[{m.split('/')[-1]}]({m.split('/')[-1]}-{split}.json)" for m in MODELS)
            + " |",
            "|---|---:|---:|---:|",
        ]
        for method in comparisons[MODELS[0], split][0]:
            cells = [summary(comparisons[m, split], method) for m in MODELS]
            lines.append(f"| {method} | " + " | ".join(f"{a:.5f} / {b}" for a, b in cells) + " |")
        lines += [
            "",
            "### Paired NLL differences",
            "",
            "The strongest prior method is the lowest mean loss among frozen inference",
            "and the ten previous adapted predictors on this panel. This comparison",
            "favors those controls by selecting them after scoring.",
            "",
            "| Checkpoint | Prior method | Joint − prior | Joint − cache | Joint − external |",
            "|---|---|---:|---:|---:|",
        ]
        for model in MODELS:
            rows = comparisons[model, split]
            prior = min(PRIOR, key=lambda k: summary(rows, k)[0])
            gaps = [
                interval([r["joint"][0] - r[k][0] for r in rows], draws)
                for k in (prior, "cache", "external")
            ]
            lines.append(f"| {model.split('/')[-1]} | {prior} | " + " | ".join(gaps) + " |")
    records = [wiki(root, m) for m in MODELS]
    require(
        all(r["articles"] == records[0]["articles"] for r in records), "different article windows"
    )
    lines += [
        "",
        "## WikiText-2 raw article windows",
        "",
        "The memory index uses the training split. Python fit transfers coefficients",
        "unchanged. The other learned methods fit 24 validation windows, then predict 96",
        "tokens in each of 24 separate test articles. Cells show NLL and correct out",
        "of 2,304. This subset differs from standard full-corpus perplexity.",
        "",
        "| Method | "
        + " | ".join(f"[{m.split('/')[-1]}]({m.split('/')[-1]}-wiki.json)" for m in MODELS)
        + " |",
        "|---|---:|---:|---:|",
    ]
    for method in (
        "frozen",
        "python_fit",
        "cache",
        "local",
        "external",
        "joint",
        "hedge",
        "protected",
    ):
        values = [summary(r["rows"], method) for r in records]
        lines.append(f"| {method} | " + " | ".join(f"{a:.5f} / {b}" for a, b in values) + " |")
    lines += [
        "",
        "### Paired article differences",
        "",
        "Joint minus each control, with 20,000 paired article bootstrap draws",
        "using seed 72. Lower loss and higher accuracy favor joint. Intervals",
        "cover variation across sampled articles, conditional on the fitted models.",
        "",
        "| Checkpoint | Control | Δ NLL [95%] | Δ points [95%] |",
        "|---|---|---:|---:|",
    ]
    article_draws = np.random.default_rng(72).integers(COUNT, size=(20000, COUNT))
    for record in records:
        rows = record["rows"]
        key = record["model"].split("/")[-1]
        for control in ("frozen", "cache", "external", "python_fit"):
            loss = interval([r["joint"][0] - r[control][0] for r in rows], article_draws)
            hits = interval(
                [100 * (r["joint"][1] - r[control][1]) / N for r in rows], article_draws
            )
            lines.append(f"| {key} | {control} | {loss} | {hits} |")
    lines += [
        "",
        "## Live CPU replay",
        "",
        "One prompt per model, 257 input tokens and 15 teacher-forced updates. Median",
        "milliseconds over three rotations after warmup, excluding setup. The wall",
        "clock includes contention. The process columns measure CPU time. Call counts",
        "include three prefill chunks per pass. Portfolio uses separate adapted and",
        "frozen caches. These timings do not establish throughput at scale.",
        "",
        "| Model | Mode | Calls | Prefill wall | Prefill CPU | Step wall | Step CPU |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for m in MODELS:
        lines.extend(live(root, m))
    lines += [
        "",
        "| Model | Index payload MiB | Build seconds | Top-1 differences / 16 | Maximum log-probability error |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        key = model.split("/")[-1]
        d = read(root / f"{key}-live.json")
        v = d["results"]["joint"]
        lines.append(
            f"| {key} | {d['index_bytes'] / 2**20:.2f} | {d['index_build_seconds']:.2f} | "
            f"{max(t['disagreements'] for t in v)} | {max(t['max_error'] for t in v):.6g} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
