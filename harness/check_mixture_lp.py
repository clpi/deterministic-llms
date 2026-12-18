"""Optional independent numerical LP cross-check of revealed policy mixtures.

Requires SciPy; intentionally not a test_ CI script. The implementation under
review uses exact rationals. This checker uses HiGHS floating arithmetic against
the original unpruned payoff sets, so agreement is evidence, not an exact proof.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import random

import contingent_policy as C
import contingent_frontier as F
import contingent_mixture as M
from incremental_runtime import Registry, Runtime


def frac(value):
    return Fraction(value[0], value[1]) if type(value) is list else Fraction(value)


def build(vectors, directions, preference, limits):
    names = list(directions)
    registry = M.register(F.register(C.register(Registry())))
    runtime = Runtime({}, {}, registry)
    planner = C.Planner(runtime)
    states = {"s": {"terminal": None, "actions": ["a" + str(j) for j in range(len(vectors))]},
              "done": {"terminal": {}, "actions": []}}
    actions = {"a" + str(j): {"kind": "adversarial", "outcomes": [
        {"observation": str(k), "next": "done", "metrics": dict(zip(names, vector))}
        for k, vector in enumerate(points)]} for j, points in enumerate(vectors)}
    planner.configure(C.Program(states, actions, directions, 1, "s", preference=preference))
    frontier = F.Frontier(planner)
    frontier.attach(limits=limits)
    mixture = M.Mixture(frontier)
    mixture.attach()
    return runtime, planner, frontier, mixture


def controls():
    runtime, planner, frontier, mixture = build(
        [[(0, 10)], [(5, 6)], [(10, 0)]], {"cost": "min", "error": "min"},
        {"mode": "weighted", "weights": {"cost": 1}}, {"error": 6})
    plan = mixture.solve()
    assert plan["root"]["value"]["attainable_metrics"] == {"cost": 4, "error": 6}
    bound = plan["root"]["value"]["uniform_index_bound"]
    counts = Counter(mixture.draw_index(plan, i)["policy"]["action"] for i in range(bound))
    assert counts == {"a0": 3, "a2": 2}
    bad_indices = (True, -1, bound, bound + 1, .1, None)
    bad_draws = (True, [-1, 5], 1, [5, 5], .2, [1, 0])
    for operation, values in ((mixture.draw_index, bad_indices), (mixture.draw, bad_draws)):
        for invalid in values:
            try:
                operation(plan, invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid draw accepted")
    total = plan["geometry"]["value"]["total_bases"]
    for cap in range(total + 1):
        mixture.attach(max_bases=cap)
        limited = mixture.solve()
        if cap < limited["geometry"]["value"]["total_bases"]:
            assert not limited["claim"]["optimal_in_declared_mixture_class"]
            assert not limited["claim"]["infeasible_in_declared_mixture_class"]
        else:
            assert limited["claim"]["optimal_in_declared_mixture_class"]
    mixture.attach()
    source = runtime.demand(frontier.frontier_key).value
    runtime.update({frontier.frontier_key: source}, remove_definitions=[frontier.frontier_key])
    try:
        mixture.solve()
    except ValueError:
        pass
    else:
        raise AssertionError("input substituted for interpreter frontier")
    runtime, planner, _, mixture = build([[(1,)], [(9,)]], {"cost": "min"},
                                        {"mode": "weighted", "weights": {"cost": 1}}, {})
    key = C._key(planner.namespace, "model")
    meta = runtime.demand(key).value
    meta["metrics"]["cost"] = "sideways"
    runtime.update({key: meta})
    try:
        mixture.solve()
    except ValueError:
        pass
    else:
        raise AssertionError("malformed model direction produced an optimization claim")
    return {"uniform_indices": bound, "invalid_indices_and_draws_refused": 12,
            "basis_caps_checked": total + 1, "forged_frontier_refused": True,
            "malformed_current_model_direction_refused": True}


def check(seed=6221, cases=160, tolerance=1e-7):
    import scipy
    from scipy.optimize import linprog
    try:
        from scipy.optimize._highspy import _core
        highs_version = ".".join(str(getattr(_core, "HIGHS_VERSION_" + part))
                                 for part in ("MAJOR", "MINOR", "PATCH"))
    except (ImportError, AttributeError):
        highs_version = "not exposed by this SciPy build"
    directory = Path(__file__).resolve().parent
    source_names = ["contingent_policy.py", "contingent_frontier.py", "contingent_mixture.py",
                    "incremental_policy.py", "incremental_runtime.py", "check_mixture_lp.py"]
    fingerprints = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in source_names}
    randomizer = random.Random(seed)
    observations = []
    for case in range(cases):
        dimensions, count = randomizer.randint(1, 4), randomizer.randint(1, 6)
        names = ["m" + str(i) for i in range(dimensions)]
        directions = {name: randomizer.choice(["min", "max"]) for name in names}
        signs = [1 if directions[name] == "min" else -1 for name in names]
        vectors = [[tuple(randomizer.randint(-8, 8) for _ in names)
                    for _ in range(randomizer.randint(1, 4))] for _ in range(count)]
        limits = {name: randomizer.randint(-7, 7) for name in names if randomizer.randrange(3)}
        order = list(names)
        randomizer.shuffle(order)
        weights = {name: randomizer.randint(0, 4) for name in names}
        preference = ({"mode": "weighted", "weights": weights} if case % 2
                      else {"mode": "lexicographic", "order": order})

        def objective(vector):
            oriented = {name: vector[i] * signs[i] for i, name in enumerate(names)}
            return ((sum(weights[name] * oriented[name] for name in names),)
                    if preference["mode"] == "weighted" else tuple(oriented[name] for name in order))

        # Original policies and payoff sets: no frontier pruning, normalization,
        # rational helper, geometry or Gaussian-elimination code is reused.
        worst = [max(points, key=objective) for points in vectors]
        costs = [objective(vector) for vector in worst]
        aub = [[max(signs[names.index(name)] * vector[names.index(name)] for vector in points)
                for points in vectors] for name in limits]
        bub = [signs[names.index(name)] * limits[name] for name in limits]
        equalities, targets = [[1] * count], [1]
        numerical_objective, infeasible = [], False
        for level in range(len(costs[0])):
            coefficients = [costs[j][level] for j in range(count)]
            solution = linprog(coefficients, A_ub=aub or None, b_ub=bub or None,
                               A_eq=equalities, b_eq=targets, bounds=(0, None), method="highs")
            assert solution.status in (0, 2), (case, solution.message)
            if solution.status == 2:
                infeasible = True
                break
            numerical_objective.append(solution.fun)
            equalities.append(coefficients)
            targets.append(solution.fun)
        _, _, _, mixture = build(vectors, directions, preference, limits)
        plan = mixture.solve()
        value = plan["root"]["value"]
        error = None
        if infeasible:
            assert plan["claim"]["infeasible_in_declared_mixture_class"], case
        else:
            actual = [frac(number) for number in value["objective"]]
            assert plan["claim"]["optimal_in_declared_mixture_class"], case
            assert len(actual) == len(numerical_objective)
            error = max(abs(float(a) - b) for a, b in zip(actual, numerical_objective))
            assert error < tolerance, (case, actual, numerical_objective)
            assert len(value["weights"]) <= len(limits) + 1
            assert sum(frac(row["weight"]) for row in value["weights"]) == 1
        observations.append({"case": case, "dimensions": dimensions, "original_policies": count,
                             "limits": len(limits), "preference": preference["mode"],
                             "infeasible": infeasible, "exact_objective": value["objective"],
                             "numerical_objective": numerical_objective,
                             "maximum_absolute_objective_error": error})
    control_results = controls()
    for name, expected in fingerprints.items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == expected, "source changed during review"
    return {"schema": "prlm.mixture-lp-review.v1", "seed": seed, "cases": cases,
            "versions": {"python": platform.python_version(), "scipy": scipy.__version__,
                         "highs": highs_version, "solver": "HiGHS via scipy.optimize.linprog"},
            "absolute_objective_tolerance": tolerance, "source_sha256": fingerprints,
            "scope": "one-stage revealed mixtures over finite adversarial payoff sets; original unpruned policies; weighted and sequential lexicographic objectives",
            "claim": "independent floating numerical cross-check, not an exact theorem or exhaustive model proof",
            "all_agree": True, "controls": control_results, "results": observations}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=6221)
    parser.add_argument("--cases", type=int, default=160)
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("positive case count required")
    result = check(args.seed, args.cases)
    encoded = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
        print(json.dumps({"path": str(args.output), "cases": result["cases"], "all_agree": result["all_agree"],
                          "controls": result["controls"], "source_sha256": result["source_sha256"]}, indent=2))
    else:
        print(encoded, end="")
