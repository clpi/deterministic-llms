"""Independent finite-tree oracle for declared outcome resource consumption.

Expected values come from literal fixture dictionaries before Program validates
or normalizes them. The oracle uses no production metric, resource, objective,
composition, or pruning helper. This checks the finite model's arithmetic, not
agreement between declared consumption and an external execution ledger.
"""
from fractions import Fraction
from itertools import product
import random
import unittest

import contingent_frontier as F
import contingent_policy as C
import incremental_runtime as R


SEED = 90218
CASES = 80


def fraction(value):
    return Fraction(value[0], value[1]) if isinstance(value, list) else Fraction(value)


def controller_trees(spec, state, steps, resources):
    """Every feasible controller tree, each with all possible environment values."""
    current = spec["states"][state]
    if current["terminal"] is not None:
        return [frozenset([fraction(current["terminal"].get("cost", 0))])]
    if steps == 0:
        raise AssertionError("oracle fixture reached an undeclared horizon boundary")
    trees = []
    for name in current["actions"]:
        action = spec["actions"][name]
        reservation = action.get("consume", {})
        if any(reservation.get(resource, 0) > available for resource, available in resources.items()):
            continue
        outcomes = [outcome for outcome in action["outcomes"]
                    if action["kind"] == "adversarial" or fraction(outcome["probability"]) > 0]
        children = []
        for outcome in outcomes:
            actual = outcome.get("actual_consume", reservation)
            after = {resource: available - actual.get(resource, 0)
                     for resource, available in resources.items()}
            children.append(controller_trees(spec, outcome["next"], steps - 1, after))
        if any(not choices for choices in children):
            continue
        for chosen in product(*children):
            if action["kind"] == "adversarial":
                values = (fraction(outcome["metrics"].get("cost", 0)) + value
                          for outcome, child in zip(outcomes, chosen) for value in child)
            else:
                values = (sum((fraction(outcome["probability"]) *
                               (fraction(outcome["metrics"].get("cost", 0)) + value)
                               for outcome, value in zip(outcomes, environment)), Fraction(0))
                          for environment in product(*chosen))
            trees.append(frozenset(values))
    return trees


def fixture(rng, index):
    capacities = {"tokens": rng.randrange(6), "calls": rng.randrange(1, 4)}
    states = {"start": {"terminal": None, "actions": ["a0", "a1"]},
              "child": {"terminal": None, "actions": ["b0", "b1"]},
              "done": {"terminal": {"cost": rng.randrange(-1, 3)}, "actions": []}}
    actions = {}
    for prefix in ("a", "b"):
        for option in range(2):
            reservation = {resource: rng.randrange(capacity + 2)
                           for resource, capacity in capacities.items()}
            kind = rng.choice(("chance", "adversarial"))
            probability = rng.randrange(5)
            outcomes = []
            for branch in range(2):
                outcome = {"observation": str(branch),
                           "next": rng.choice(("child", "done")) if prefix == "a" else "done",
                           "metrics": {"cost": rng.randrange(-3, 8)}}
                if kind == "chance":
                    outcome["probability"] = [probability if branch == 0 else 4 - probability, 4]
                # Mix explicit per-outcome settlement with the fixed-consumption
                # fallback so the oracle also detects an incorrect default.
                if rng.randrange(4):
                    outcome["actual_consume"] = {resource: rng.randrange(bound + 1)
                                                 for resource, bound in reservation.items()}
                outcomes.append(outcome)
            actions[prefix + str(option)] = {"kind": kind, "consume": reservation, "outcomes": outcomes}
    return {"states": states, "actions": actions, "metrics": {"cost": "min" if index % 2 == 0 else "max"},
            "horizon": 2, "start": "start", "capacities": capacities}


class ContingentSettlementOracle(unittest.TestCase):
    def test_fixed_seed_complete_tree_oracle(self):
        rng = random.Random(SEED)
        feasible_count = 0
        kinds, directions = set(), set()
        zero_mass = False
        for index in range(CASES):
            spec = fixture(rng, index)
            # Deliberately compute the expected answer before calling Program.
            trees = controller_trees(spec, spec["start"], spec["horizon"], spec["capacities"])
            direction = spec["metrics"]["cost"]
            sign = 1 if direction == "min" else -1
            expected = None if not trees else min(max(sign * value for value in tree) for tree in trees)
            feasible_count += expected is not None
            directions.add(direction)
            kinds.update(action["kind"] for action in spec["actions"].values())
            zero_mass |= any(action["kind"] == "chance" and
                             any(fraction(outcome["probability"]) == 0 for outcome in action["outcomes"])
                             for action in spec["actions"].values())
            registry = F.register(C.register(R.Registry()))
            runtime = R.Runtime({}, {}, registry, scope="settlement-oracle")
            planner = C.Planner(runtime)
            planner.configure(C.Program(**spec), max_nodes=1000)
            frontier = F.Frontier(planner)
            frontier.attach(max_combinations=1000, max_envelope_points=1000)
            for interpreter, plan in (("scalar", planner.solve()), ("frontier", frontier.solve())):
                with self.subTest(case=index, interpreter=interpreter, direction=direction):
                    value = plan["root"]["value"]
                    if expected is None:
                        self.assertEqual(value["status"], "infeasible")
                        self.assertFalse(plan["claim"]["feasible"])
                    else:
                        self.assertEqual(value["status"], "exact")
                        self.assertTrue(plan["claim"]["optimal_in_declared_model"])
                        self.assertEqual(sign * fraction(value["metrics"]["cost"]), expected)
        self.assertGreaterEqual(feasible_count, 15)
        self.assertLessEqual(feasible_count, CASES - 15)
        self.assertEqual(kinds, {"chance", "adversarial"})
        self.assertEqual(directions, {"min", "max"})
        self.assertTrue(zero_mass)


if __name__ == "__main__":
    unittest.main()
