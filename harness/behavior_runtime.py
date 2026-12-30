"""Resolve a finite program from real observations or request the next one."""

import argparse
import json
from itertools import product

from behavior_policy import Table, identify, masses, solve
from behavior_tasks import UNIQUE, tasks
from check_behavior import check_plan
from compile_behavior import MODELS, MODES, OUT, load_priors


def encode(value):
    if isinstance(value, dict) and set(value) == {"error"}:
        if value["error"] not in ("KeyError", "IndexError", "ValueError"):
            raise ValueError("unknown exception")
        return "error/" + value["error"]
    return json.dumps([type(value).__name__, value], separators=(",", ":"), allow_nan=False)


def request(task, answers, profile="uniform", budget=None, min_mean=False, root=OUT):
    """Replay an ordered list of responses, keeping the same profile and budget."""
    if not isinstance(answers, list) or (
        budget is not None and (type(budget) is not int or budget < 0)
    ):
        raise ValueError("expected a list and nonnegative budget")
    rows = tuple(task.outcomes())
    report = json.loads((root / f"{task.name}-policy.json").read_text())
    w = load_priors(task, rows, root)[profile]
    p = report["policies"][profile]
    if task.digest(rows) != report["digest"] or sum(w) != p["denominator"]:
        raise ValueError("wrong policy binding")
    choice = p
    for alt in p["improvements"]:
        if (budget is None and min_mean) or (
            budget is not None and alt["optimum"]["height"] <= budget
        ):
            choice = alt
    node, cost = choice["witness"], choice["optimum"]
    check_plan(rows, w, cost["height"], cost["numerator"], node)
    for i, answer in enumerate(answers):
        if "ask" not in node or (budget is not None and i >= budget):
            raise ValueError("unexpected trailing observations")
        node = node["then"].get(encode(answer))
        if node is None:
            return {"status": "inconsistent", "observed": i + 1}
    if "ask" in node:
        if budget is not None and len(answers) >= budget:
            return {"status": "incomplete", "observed": len(answers)}
        q = node["ask"]
        return {"status": "query", "question": q, "arguments": task.inputs[q]}
    i = node["program"]
    return {
        "status": "identified",
        "observed": len(answers),
        "source": task.implementation(i),
        "aliases": [task.choices[j] for j, r in enumerate(rows) if r == rows[i]],
    }


def unique(root=OUT):
    """A known regression, using a separate set-union oracle on the built-in domain."""
    task = tasks()[0]
    rows = tuple(task.outcomes())
    table = Table(rows)
    choices = (*task.choices, "append(item)")
    examples = [seq for n in range(6) for seq in product((-1, 0, 1), repeat=n)]

    def answer(q):
        values, item = task.inputs[q]
        return encode(sorted({*values, item}))

    results = {}
    for model in MODELS:
        panel = json.loads((root / f"{model}.json").read_text())["regression"]["scores"]
        for mode in MODES:
            values = panel[mode]
            if len(values) != len(choices):
                raise ValueError("wrong candidate set")
            raw = max(range(len(values)), key=values.__getitem__)
            prior = masses(values[:-1])
            height, [(_cost, plan)], _ = solve(table, [prior])
            status, i, trace = identify(table, plan, prior, answer, height)
            if status != "identified" or any(v != answer(q) for q, v in enumerate(rows[i])):
                raise ValueError("wrong transition")
            # Only built-in literal fragments can supply the method.
            code = UNIQUE + task.choices[i] + "\n            yield item\n"
            scope = {"__builtins__": {"set": set}}
            exec(compile(code, "<unique>", "exec"), scope)
            if any(list(scope["unique"](x)) != list(dict.fromkeys(x)) for x in examples):
                raise ValueError("wrong implementation")
            results[model + "/" + mode] = {
                "raw": choices[raw],
                "selected": task.choices[i],
                "probes": [q for q, _ in trace],
                "sequences": len(examples),
            }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    registry = {t.name: t for t in tasks()}
    group.add_argument("--task", choices=registry)
    group.add_argument("--demo-unique", action="store_true")
    parser.add_argument("--profile", default="uniform")
    parser.add_argument("--answers", default="[]", type=json.loads)
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--budget", type=int)
    limit.add_argument("--min-mean", action="store_true")
    args = parser.parse_args()
    result = (
        unique()
        if args.demo_unique
        else request(registry[args.task], args.answers, args.profile, args.budget, args.min_mean)
    )
    print(json.dumps(result, indent=2))
