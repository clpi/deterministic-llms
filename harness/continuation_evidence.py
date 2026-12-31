"""Verify source bindings, per-document evidence and replay records."""

import json
import math
from statistics import median

import numpy as np
from continuation_runtime import profile
from continuation_text import COUNT, HASHES, REVISION
from fit_continuations import MIX, identity
from fit_continuations import validate as validate_fit
from source_panels import ROOT, ROSTER, digest, manifest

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
N = 96


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_score(loss, hits, count):
    require(math.isfinite(loss) and loss >= 0, "invalid loss")
    require(type(hits) is int and 0 <= hits <= count, "invalid number correct")


def check_binding(record, **expected):
    for field, value in expected.items():
        require(record.get(field) == value, f"mismatched {field}")


def validate(rows, count=32):
    require(len(rows) == count, "file count")
    for r in rows:
        require(set(r) == set(MIX) | {"hedge", "protected"}, "missing method")
        for loss, correct, changes in r.values():
            check_score(loss, correct, N)
            require(type(changes) is int, "invalid change count")
            require(abs(correct - r["frozen"][1]) <= changes <= N, "invalid metrics")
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
    check_binding(data, fit=fit, manifest=sources, model=model, split=split)
    require(0 <= data["mass_error"] < 0.001, "mass error")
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
        check_binding(
            original,
            model=model,
            split=split,
            manifest=sources,
            profile=digest((ROOT / "switch" / f"{key}.json").read_bytes()),
            adapter=digest(adapter.read_bytes()),
        )
        controls = original["rows"]
    combined = []
    for a, b in zip(rows, controls, strict=True):
        require(set(b) == set(OLD), "invalid controls")
        for loss, hits in b.values():
            check_score(loss, hits, N)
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
    check_binding(
        data,
        source=next(iter(manifest()["transformers"].values())),
        fit=digest((root / f"{key}-fit.json").read_bytes()),
        model=model,
        prompt=257,
        positions=16,
        threads=1,
    )
    require(set(data["results"]) == {"frozen", "joint", "portfolio"}, "missing runtime")
    for mode, trials in data["results"].items():
        calls = 36 if mode == "portfolio" else 18
        require(len(trials) == 3, "missing trials")
        for trial in trials:
            require(trial["calls"] == calls, "bad forward count")
            check_score(trial["nll"], trial["correct"], 16)
            for field in ("step_ms", "prefill_ms"):
                values = trial[field]
                require(len(values) == 2, "missing timing")
                require(all(math.isfinite(x) and x > 0 for x in values), "bad timings")
            if mode == "joint":
                require(0 <= trial["disagreements"] <= 16, "bad replay count")
                require(0 <= trial["max_error"] < math.inf, "bad replay error")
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
    check_binding(
        record,
        model=model,
        sources=HASHES,
        revision=REVISION,
        checkpoint=identity(model)["weight_sha256"],
        python_fit=digest((root / f"{key}-fit.json").read_bytes()),
    )
    require(len(docs["validation"]) == len(docs["test"]) == COUNT, "missing articles")
    require(len(set(docs["validation"] + docs["test"])) == 2 * COUNT, "article overlap")
    rows = record["rows"]
    validate([{k: v for k, v in r.items() if k != "python_fit"} for r in rows], COUNT)
    for row in rows:
        nll, hits = row["python_fit"]
        check_score(nll, hits, N)
    return record
