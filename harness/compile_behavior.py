"""Offline compiler from finite outcomes and fixed model priors to decision trees."""

import argparse
import json
from pathlib import Path

from behavior_policy import Table, greedy, identify, masses, solve
from behavior_tasks import tasks
from check_behavior import check_plan, lower_bound

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/behavior"
MODELS = ("pythia-70m", "SmolLM2-135M", "gpt2")
MODES = ("frozen", "lora", "deep", "feedback", "mixture")
BASELINES = ("first", "balanced", "gini", "disagreement")


def serialize(table, plan, weights, state):
    if state.bit_count() == 1:
        group = table.members[state.bit_length() - 1]
        return {"program": min(group, key=lambda i: (-weights[i], i))}
    q = plan[state]
    return {
        "ask": q,
        "then": {
            key: serialize(table, plan, weights, mask & state)
            for key, mask in table.columns[q].items()
            if mask & state
        },
    }


def load_priors(task, rows, source):
    priors = {"uniform": (1,) * len(rows)}
    for name in MODELS:
        key = json.loads((source / f"{name}.json").read_text())
        panel = key["families"][task.name]
        if (
            key["model"].split("/")[-1] != name
            or panel["digest"] != task.digest(rows)
            or set(panel["scores"]) != set(MODES)
        ):
            raise ValueError("invalid measurement binding")
        for mode in MODES:
            scores = panel["scores"][mode]
            if len(scores) != len(rows):
                raise ValueError("wrong score count")
            priors[f"{name}/{mode}"] = masses(scores)
    return priors


def evaluate(table, plan, w, rows):
    counts = []
    for expected in rows:
        status, i, trace = identify(table, plan, w, expected.__getitem__, len(rows))
        if status != "identified" or rows[i] != expected:
            raise ValueError("policy failed exhaustive replay")
        counts.append(len(trace))
    return {
        "height": max(counts),
        "numerator": sum(a * b for a, b in zip(counts, w)),
        "total": sum(counts),
    }


def compile_task(task, source=OUT):
    rows = tuple(task.outcomes())
    table = Table(rows)
    priors = load_priors(task, rows, source)
    height, frontier, states = solve(table, tuple(priors.values()), frontier=True)
    floors = lower_bound(rows, tuple(priors.values()), height, frontier=True)
    policies, optimum = frontier[0], floors[0]
    data = {}
    for k, (label, w) in enumerate(priors.items()):
        cost, plan = policies[k]
        minimum = optimum[k]
        witness = serialize(table, plan, w, table.root)
        check_plan(rows, w, height, minimum, witness)
        actual = evaluate(table, plan, w, rows)
        if cost != minimum or actual["numerator"] != minimum:
            raise ValueError("nonoptimal policy")
        comparisons = {k: evaluate(table, greedy(table, w, k), w, rows) for k in BASELINES}
        comparisons["uniform"] = evaluate(table, policies[0][1], w, rows)
        improvements = []
        for j, numbers in enumerate(floors):
            v, tree = frontier[min(j, len(frontier) - 1)][k]
            if v != numbers[k]:
                raise ValueError("wrong tradeoff")
            if v < minimum:
                minimum = v
                alternative = serialize(table, tree, w, table.root)
                check_plan(rows, w, height + j, v, alternative)
                measured = evaluate(table, tree, w, rows)
                if measured["height"] != height + j or measured["numerator"] != v:
                    raise ValueError("frontier replay mismatch")
                improvements.append({"optimum": measured, "witness": alternative})
        if any(minimum > r["numerator"] for r in comparisons.values()):
            raise ValueError("baseline dominates purported optimum")
        data[label] = {
            "denominator": sum(w),
            "optimum": actual,
            "comparisons": comparisons,
            "witness": witness,
            "improvements": improvements,
        }
    return {
        "digest": task.digest(rows),
        "programs": len(rows),
        "classes": len(table.rows),
        "inputs": len(task.inputs),
        "states": states,
        "height": height,
        "policies": data,
    }


def render(records):
    lines = [
        "# Exact behavior identification",
        "",
        "Each probe returns the complete tagged behavior on one input. The target",
        "is promised to be in the finite table. Lower worst-case probe count is better.",
        "Uniform counts each source candidate once, including behavioral aliases.",
        "The independently checked minimum depth applies to every prior.",
        "",
        "| Family | Programs | Behaviors | Inputs | First | Balanced | Minimum | Mean at uniform optimum |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in records.items():
        u = r["policies"]["uniform"]
        base = u["comparisons"]
        lines.append(
            f"| [{k}]({k}-policy.json) | {r['programs']} | {r['classes']} | "
            f"{r['inputs']} | {base['first']['height']} | {base['balanced']['height']} | "
            f"{r['height']} | {u['optimum']['total'] / r['programs']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Prior-weighted mean questions",
            "",
            "Within each family, expectations use that row's integer model weights.",
            "The table averages the six family expectations equally. Compare across",
            "columns within a row only. Uniform tree uses a model-free optimal policy.",
            "Heuristics are unconstrained and may exceed minimum depth. A lower",
            "expected count at greater depth is a different tradeoff.",
            "",
            "| Prior | Uniform tree | Gini | Top-two disagreement | Minimax then mean | Unrestricted mean optimum |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label in records["set"]["policies"]:
        rows = [r["policies"][label] for r in records.values()]

        def mean(k, rows=rows):
            return sum(
                (p["optimum"] if k == "exact" else p["comparisons"][k])["numerator"]
                / p["denominator"]
                for p in rows
            ) / len(rows)

        free = sum(
            (p["improvements"] or [p])[-1]["optimum"]["numerator"] / p["denominator"] for p in rows
        ) / len(rows)
        lines.append(
            f"| {label} | {mean('uniform'):.4f} | {mean('gini'):.4f} | "
            f"{mean('disagreement'):.4f} | {mean('exact'):.4f} | {free:.4f} |"
        )
    lines.extend(
        [
            "",
            "This result concerns worst-case and prior-weighted query counts within",
            "the stated model. It excludes precomputation, scoring, wall time and",
            "the cost of the independent audit. See [scope](../../docs/BEHAVIOR.md).",
            "",
        ]
    )
    return "\n".join(lines)


def build(source):
    records = {}
    for task in tasks():
        r = compile_task(task, source)
        records[task.name] = r
        (source / f"{task.name}-policy.json").write_text(
            json.dumps(r, separators=(",", ":")) + "\n"
        )
    (source / "POLICIES.md").write_text(render(records))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=OUT)
    build(p.parse_args().source)
