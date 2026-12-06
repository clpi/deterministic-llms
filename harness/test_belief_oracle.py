"""Independent hidden-model oracle: enumerate observation-only policy trees.

The oracle never calls belief lowering, Bellman recurrence, normalization,
objective or rational helpers. It fixes a complete observation-contingent policy
tree, evaluates that same tree separately under each latent initial state, and
then combines the supplied initial probabilities. It cannot pick a different
action merely because this evaluator knows the hidden state.
"""
from fractions import Fraction
from itertools import product
import random
import unittest

import contingent_policy as C
import incremental_runtime as R


def policy_trees(depth):
    if depth == 0:
        return [None]
    continuations = policy_trees(depth - 1)
    return [(action, zero, one) for action in ("a", "b")
            for zero, one in product(continuations, repeat=2)]


def hidden_execution_value(tree, hidden, model):
    """Exact expected cost of one fixed policy; None means pathwise infeasible."""
    if not model["states"][hidden]["safe"]:
        return None
    if tree is None:
        return Fraction(0)  # The generated family declares boundary value zero.
    action, zero, one = tree
    outcomes = model["actions"][action]["transitions"].get(hidden)
    if outcomes is None:
        return None
    total = Fraction(0)
    for outcome in outcomes:
        probability = Fraction(*outcome["probability"])
        if not probability:
            continue
        continuation = hidden_execution_value(zero if outcome["observation"] == "0" else one,
                                              outcome["next"], model)
        if continuation is None:
            return None
        total += probability * (outcome["metrics"]["cost"] + continuation)
    return total


class HiddenModelOracle(unittest.TestCase):
    def test_40_latent_models_against_1280_observation_policy_trees(self):
        rng = random.Random(94511)
        comparisons = enumerated = 0
        for case in range(40):
            horizon = 2 if case < 32 else 3
            model = {"states": {state: {"terminal": None, "safe": True} for state in ("x", "y")},
                     "actions": {}, "initial": {"x": [1, 3], "y": [2, 3]}}
            for action in ("a", "b"):
                rows = {}
                for hidden in ("x", "y"):
                    numerator = rng.randrange(1, 4)
                    rows[hidden] = [{"next": rng.choice(("x", "y")),
                                    "observation": rng.choice(("0", "1")),
                                    "probability": [mass, 4],
                                    "metrics": {"cost": rng.randrange(-3, 8)}}
                                   for mass in (numerator, 4 - numerator)]
                model["actions"][action] = {"transitions": rows}
            policy_values = []
            for tree in policy_trees(horizon):
                enumerated += 1
                x = hidden_execution_value(tree, "x", model)
                y = hidden_execution_value(tree, "y", model)
                if x is not None and y is not None:
                    policy_values.append(Fraction(1, 3) * x + Fraction(2, 3) * y)
            self.assertTrue(policy_values)
            lowered = C.lower_beliefs(model, metrics={"cost": "min"}, horizon=horizon,
                                      boundary={}, max_beliefs=1000)
            self.assertEqual(lowered.omitted_beliefs, 0)
            runtime = R.Runtime({}, {}, C.register(R.Registry()))
            planner = C.Planner(runtime)
            planner.configure(lowered.program)
            plan = planner.solve()
            result = plan["root"]["value"]
            encoded = result["metrics"]["cost"]
            actual = Fraction(*encoded) if type(encoded) is list else Fraction(encoded)
            with self.subTest(case=case, horizon=horizon):
                self.assertEqual(result["status"], "exact")
                self.assertTrue(plan["claim"]["optimal_in_declared_model"])
                self.assertEqual(actual, min(policy_values))
            comparisons += 1
        self.assertEqual(comparisons, 40)
        self.assertEqual(enumerated, 1280)


if __name__ == "__main__":
    unittest.main()
