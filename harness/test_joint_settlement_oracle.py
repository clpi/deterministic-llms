"""Independent finite-tree/convex-edge oracle for the joined v2 runtime.

The existing literal-model oracle enumerates every resource-feasible controller
tree before Program validates the fixture. This test joins those raw answers
with actual context byte costs, then enumerates feasible pure points and exact
two-point intersections for one expected-token constraint. No production
solver, pruning, objective, mixture, or resource helper computes the answers.
"""
from fractions import Fraction
from itertools import combinations
import random
import unittest

import context_compiler as X
import contingent_frontier as F
import contingent_mixture as M
import contingent_policy as C
import incremental_policy as P
import incremental_runtime as R
import joint_decision as J
from test_contingent_settlement_oracle import controller_trees, fixture, fraction


def exact_mixture(points, token_limit):
    """Minimize cost + tokens on the simplex cut by one expected-token limit."""
    feasible = [cost + tokens for cost, tokens in points if tokens <= token_limit]
    for (cost_a, tokens_a), (cost_b, tokens_b) in combinations(points, 2):
        if tokens_a == tokens_b:
            continue
        weight = Fraction(token_limit - tokens_b, tokens_a - tokens_b)
        if 0 <= weight <= 1:
            feasible.append(weight * cost_a + (1 - weight) * cost_b + token_limit)
    return min(feasible) if feasible else None


class JointSettlementOracle(unittest.TestCase):
    def test_raw_resource_trees_and_exact_expected_context_constraint(self):
        randomizer = random.Random(1801906)
        feasible_cases = 0
        constrained_mixtures = 0
        kinds = set()
        explicit_settlement = False
        zero_mass = False
        for case in range(40):
            # Both layouts use the same objective direction, but have unrelated
            # finite prediction models and resource-feasible controller trees.
            literal = {name: fixture(randomizer, case) for name in ("a", "bbb")}
            sign = 1 if literal["a"]["metrics"]["cost"] == "min" else -1
            points = []
            for name, spec in literal.items():
                trees = controller_trees(spec, spec["start"], spec["horizon"], spec["capacities"])
                points.extend((max(sign * value for value in tree), Fraction(len(name))) for tree in trees)
                kinds.update(action["kind"] for action in spec["actions"].values())
                explicit_settlement |= any("actual_consume" in outcome for action in spec["actions"].values()
                                           for outcome in action["outcomes"])
                zero_mass |= any(action["kind"] == "chance" and fraction(outcome["probability"]) == 0
                                 for action in spec["actions"].values() for outcome in action["outcomes"])
            expected_pure = min((cost + tokens for cost, tokens in points), default=None)
            expected_mixture = exact_mixture(points, Fraction(2))
            feasible_cases += expected_pure is not None

            registry = J.register(M.register(F.register(C.register(X.install(R.Registry())))))
            tokenizer = X.register_tokenizer(registry, "joint-settlement-oracle", "1", lambda text: list(text.encode()))
            runtime = R.Runtime({}, {}, registry, scope="joint-settlement-oracle")
            compiler = X.Compiler(runtime, "contexts")
            compiler.configure(P.CandidateSpace({name: {"items": [name]} for name in literal}, 2, 0),
                               {name: X.item(name, {}) for name in literal}, metrics={}, tokenizer=tokenizer,
                               model={"model": "literal-oracle", "revision": "1"},
                               context_window=128, output_reserve=8)
            cases = {}
            for name, spec in literal.items():
                planner = C.Planner(runtime, "policies/" + name)
                planner.configure(C.Program(**spec), max_nodes=1000)
                frontier = F.Frontier(planner)
                frontier.attach(max_combinations=1000, max_envelope_points=1000)
                binding_key = "premises/" + name
                runtime.update({binding_key: J.context_model_binding(compiler, name, frontier)})
                cases[name] = J.context_case(compiler, name, frontier, binding_key)
            joint = J.Joint(runtime)
            joint.configure(cases, metrics={"cost": literal["a"]["metrics"]["cost"], "tokens": "min"},
                            policy_metrics={"cost": "cost"}, context_metrics={"tokens": "tokens"},
                            preference={"mode": "weighted", "weights": {"cost": 1, "tokens": 1}})
            with self.subTest(case=case, mode="pure"):
                plan = joint.solve()
                value = plan["root"]["value"]
                self.assertTrue(plan["claim"]["complete"])
                self.assertEqual(plan["claim"]["feasible"], expected_pure is not None)
                self.assertEqual(None if value["objective"] is None else fraction(value["objective"][0]), expected_pure)
                if expected_pure is not None:
                    packet = joint.witness(plan)["context"]
                    self.assertEqual(len(packet["input_ids"]), len(packet["layout"]))
            joint.set_limits({"tokens": 2})
            with self.subTest(case=case, mode="expected-token-mixture"):
                plan = joint.solve(mode="mixture")
                value = plan["root"]["value"]
                self.assertTrue(plan["claim"]["complete"])
                self.assertEqual(plan["claim"]["feasible"], expected_mixture is not None)
                self.assertEqual(None if value["objective"] is None else fraction(value["objective"][0]), expected_mixture)
                if expected_mixture is not None:
                    self.assertLessEqual(fraction(value["robust_limit_values"]["tokens"]), 2)
                    constrained_mixtures += value["randomization_required"]
                joint.audit_cold(plan)
        self.assertGreater(feasible_cases, 10)
        self.assertLess(feasible_cases, 40)
        self.assertGreater(constrained_mixtures, 0)
        self.assertEqual(kinds, {"chance", "adversarial"})
        self.assertTrue(explicit_settlement)
        self.assertTrue(zero_mass)


if __name__ == "__main__":
    unittest.main()
