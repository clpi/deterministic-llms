"""Exact mixture geometry, revealed adversaries and independent polytope oracles."""
from fractions import Fraction
import itertools
import math
import random
import unittest

import contingent_mixture as M
import contingent_frontier as F
import contingent_policy as C
import incremental_runtime as R


def frac(value):
    return Fraction(value[0], value[1]) if isinstance(value, list) else Fraction(value)


def program_from_envelopes(envelopes, directions, preference=None):
    states = {"s": {"terminal": None, "actions": list(envelopes)}, "done": {"terminal": {}, "actions": []}}
    actions = {}
    for name, points in envelopes.items():
        kind = "chance" if len(points) == 1 else "adversarial"
        outcomes = []
        for i, point in enumerate(points):
            outcome = {"observation": str(i), "next": "done", "metrics": point}
            if kind == "chance":
                outcome["probability"] = 1
            outcomes.append(outcome)
        actions[name] = {"kind": kind, "outcomes": outcomes}
    return C.Program(states, actions, directions, 1, "s", preference=preference)


def tradeoff():
    return program_from_envelopes({"fast": [{"cost": 0, "loss": 10}],
                                   "balanced": [{"cost": 5, "loss": 6}],
                                   "careful": [{"cost": 10, "loss": 0}]},
                                  {"cost": "min", "loss": "min"},
                                  {"mode": "weighted", "weights": {"cost": 1}})


def make(program=None, *, limits=None, max_bases=100000, **frontier_options):
    registry = M.register(F.register(C.register(R.Registry())))
    runtime = R.Runtime({}, {}, registry, scope="mixture-tests")
    planner = C.Planner(runtime)
    planner.configure(tradeoff() if program is None else program)
    frontier = F.Frontier(planner)
    frontier.attach(limits=limits, **frontier_options)
    mixture = M.Mixture(frontier)
    mixture.attach(max_bases=max_bases)
    return runtime, planner, frontier, mixture


def value(plan):
    return plan["root"]["value"]


def objective(point, directions, preference):
    oriented = {m: Fraction(point.get(m, 0)) * (1 if direction == "min" else -1) for m, direction in directions.items()}
    if preference["mode"] == "weighted":
        return (sum(oriented[m] * frac(preference["weights"].get(m, 0)) for m in directions),)
    return tuple(oriented[m] for m in preference["order"])


def polygon_oracle(envelopes, directions, preference, limits):
    """Independent three-policy 2D half-plane intersection.

    Eliminates the third probability and intersects pairs of boundaries with
    explicit 2x2 determinants. Does not call Gaussian elimination, basis/support
    enumeration, frontier pruning, fraction parsing or objective helpers from
    any implementation module.
    """
    assert len(envelopes) == 3
    columns = list(envelopes.values())
    halfplanes = [(Fraction(-1), Fraction(0), Fraction(0)),
                  (Fraction(0), Fraction(-1), Fraction(0)),
                  (Fraction(1), Fraction(1), Fraction(1))]
    for metric, bound in limits.items():
        sign = 1 if directions[metric] == "min" else -1
        coefficients = [max(sign * Fraction(point.get(metric, 0)) for point in envelope) for envelope in columns]
        halfplanes.append((coefficients[0] - coefficients[2], coefficients[1] - coefficients[2],
                           sign * Fraction(bound) - coefficients[2]))
    vertices = set()
    for (a, b, c), (d, e, f) in itertools.combinations(halfplanes, 2):
        determinant = a * e - b * d
        if not determinant:
            continue
        x, y = (c * e - b * f) / determinant, (a * f - c * d) / determinant
        if all(p * x + q * y <= r for p, q, r in halfplanes):
            vertices.add((x, y, 1 - x - y))
    coefficients = [max(objective(point, directions, preference) for point in envelope) for envelope in columns]
    results = [tuple(sum(weight * coeff[i] for weight, coeff in zip(vertex, coefficients))
                     for i in range(len(coefficients[0]))) for vertex in vertices]
    return min(results) if results else None


class MixtureSemantics(unittest.TestCase):
    def test_randomization_closes_known_deterministic_optimization_gap(self):
        _, _, frontier, mixture = make(limits={"loss": 6})
        deterministic = frontier.solve()
        self.assertEqual(deterministic["root"]["value"]["metrics"], {"cost": 5, "loss": 6})
        plan = mixture.solve()
        self.assertEqual(value(plan)["attainable_metrics"], {"cost": 4, "loss": 6})
        self.assertEqual({r["action"]: frac(r["weight"]) for r in value(plan)["members"]},
                         {"fast": Fraction(3, 5), "careful": Fraction(2, 5)})
        self.assertTrue(plan["claim"]["optimal_in_declared_mixture_class"])
        self.assertTrue(value(plan)["randomization_required"])
        self.assertTrue(mixture.audit_cold(plan)["verified"])

    def test_three_member_vertex_requires_two_active_limits(self):
        program = program_from_envelopes({"a": [{"cost": 0, "first": 10, "second": 0}],
            "b": [{"cost": 0, "first": 0, "second": 10}],
            "c": [{"cost": 9, "first": 0, "second": 0}]},
            {"cost": "min", "first": "min", "second": "min"},
            {"mode": "weighted", "weights": {"cost": 1}})
        _, _, _, mixture = make(program, limits={"first": 3, "second": 3})
        plan = mixture.solve()
        self.assertEqual({r["action"]: frac(r["weight"]) for r in value(plan)["members"]},
                         {"a": Fraction(3, 10), "b": Fraction(3, 10), "c": Fraction(2, 5)})
        self.assertEqual(value(plan)["attainable_metrics"], {"cost": [18, 5], "first": 3, "second": 3})
        self.assertEqual(plan["geometry"]["value"]["total_bases"], 10)
        self.assertEqual(value(plan)["uniform_index_bound"], 10)

    def test_expected_limits_can_be_feasible_without_a_feasible_pure_choice(self):
        program = program_from_envelopes({"a": [{"cost": 0, "risk": 10}], "b": [{"cost": 10, "risk": 0}]},
            {"cost": "min", "risk": "min"}, {"mode": "weighted", "weights": {"cost": 1}})
        _, _, frontier, mixture = make(program, limits={"cost": 6, "risk": 6})
        self.assertTrue(frontier.solve()["claim"]["infeasible_in_declared_model"])
        plan = mixture.solve()
        self.assertEqual(value(plan)["attainable_metrics"], {"cost": 4, "risk": 6})
        self.assertTrue(plan["claim"]["optimal_in_declared_mixture_class"])

    def test_revealed_adversary_uses_robust_coefficients_and_attainable_objective(self):
        program = program_from_envelopes({"uncertain": [{"cost": 10, "risk": 0}, {"cost": 0, "risk": 10}],
                                         "fixed": [{"cost": 6, "risk": 6}]}, {"cost": "min", "risk": "min"},
                                         {"mode": "weighted", "weights": {"cost": 1, "risk": 1}})
        _, _, _, mixture = make(program, limits={"cost": 8, "risk": 8})
        plan = mixture.solve()
        self.assertEqual({r["action"]: frac(r["weight"]) for r in value(plan)["members"]},
                         {"uncertain": Fraction(1, 2), "fixed": Fraction(1, 2)})
        self.assertEqual(value(plan)["objective"], [11])
        self.assertEqual(value(plan)["robust_limit_values"], {"cost": 8, "risk": 8})
        self.assertEqual(value(plan)["attainable_metrics"], {"cost": 8, "risk": 3})
        self.assertEqual(plan["claim"]["information"], M.INFORMATION)
        # The vector (8,8) is a collection of separate guarantees, not a payoff.
        self.assertNotEqual(value(plan)["robust_limit_values"], value(plan)["attainable_metrics"])

    def test_max_metric_limit_has_correct_orientation(self):
        program = program_from_envelopes({"cheap": [{"cost": 0, "quality": 0}],
                                         "high": [{"cost": 10, "quality": 10}]},
                                        {"cost": "min", "quality": "max"},
                                        {"mode": "weighted", "weights": {"cost": 1}})
        _, _, _, mixture = make(program, limits={"quality": 6})
        self.assertEqual(value(mixture.solve())["attainable_metrics"], {"cost": 6, "quality": 6})

    def test_negative_objectives_are_not_clamped_to_zero(self):
        program = program_from_envelopes({"a": [{"cost": -10, "loss": 10}], "b": [{"cost": 0, "loss": 0}]},
                                        {"cost": "min", "loss": "min"},
                                        {"mode": "weighted", "weights": {"cost": 1}})
        _, _, _, mixture = make(program, limits={"loss": 6})
        self.assertEqual(value(mixture.solve())["objective"], [-6])

    def test_unconstrained_linear_choice_can_be_pure(self):
        _, _, _, mixture = make()
        plan = mixture.solve()
        self.assertEqual(value(plan)["objective"], [0])
        self.assertFalse(value(plan)["randomization_required"])
        self.assertEqual(plan["geometry"]["value"]["total_bases"], 3)

    def test_degenerate_and_singular_bases_do_not_create_invalid_vertices(self):
        program = program_from_envelopes({"a": [{"cost": 0, "risk": 10, "twice": 20}],
                                         "b": [{"cost": 5, "risk": 5, "twice": 10}],
                                         "c": [{"cost": 10, "risk": 0, "twice": 0}]},
                                        {"cost": "min", "risk": "min", "twice": "min"},
                                        {"mode": "weighted", "weights": {"cost": 1}})
        _, _, _, mixture = make(program, limits={"risk": 5, "twice": 10})
        plan = mixture.solve()
        work = plan["geometry"]["value"]["work"]
        self.assertGreater(work["singular_bases"], 0)
        self.assertGreater(work["duplicate_vertices"], 0)
        self.assertEqual(value(plan)["objective"], [5])
        for vertex in plan["geometry"]["value"]["vertices"]:
            self.assertEqual(sum(frac(x["weight"]) for x in vertex["weights"]), 1)
            self.assertTrue(all(frac(x["weight"]) > 0 for x in vertex["weights"]))

    def test_impossible_expected_limit_is_exactly_infeasible(self):
        _, _, _, mixture = make(limits={"cost": -1})
        plan = mixture.solve()
        self.assertEqual(value(plan)["status"], "infeasible")
        self.assertTrue(plan["claim"]["infeasible_in_declared_mixture_class"])
        with self.assertRaises(ValueError):
            mixture.draw(plan, 0)

    def test_cap_zero_unknown_and_positive_cap_feasible_partial(self):
        _, _, _, mixture = make(max_bases=0)
        plan = mixture.solve()
        self.assertEqual(value(plan)["status"], "unknown")
        self.assertEqual(plan["geometry"]["value"]["processed_bases"], 0)
        self.assertEqual(plan["geometry"]["value"]["residuals"][0]["unprocessed_bases"], 3)
        mixture.attach(max_bases=1)
        plan = mixture.solve()
        self.assertEqual(value(plan)["status"], "partial")
        self.assertTrue(plan["claim"]["feasible"])
        self.assertFalse(plan["claim"]["optimal_in_declared_mixture_class"])
        self.assertEqual(plan["geometry"]["value"]["processed_bases"], 1)

    def test_cap_bounds_actual_basis_work_without_claiming_missing_vertices(self):
        for cap in range(7):
            runtime, _, _, mixture = make(limits={"loss": 6}, max_bases=cap)
            runtime.reset_stats()
            plan = mixture.solve()
            geometry = plan["geometry"]["value"]
            self.assertEqual(geometry["processed_bases"], min(cap, 6))
            self.assertEqual(runtime.stats["operator_work"].get("mixture_bases", 0), min(cap, 6))
            self.assertEqual(plan["claim"]["geometry_complete"], cap >= 6)
            if cap < 6:
                self.assertFalse(plan["claim"]["optimal_in_declared_mixture_class"])
                self.assertFalse(plan["claim"]["infeasible_in_declared_mixture_class"])
            if value(plan)["selected"] is not None:
                self.assertGreaterEqual(frac(value(plan)["objective"][0]), 4)

    def test_incomplete_pure_frontier_prevents_global_mixture_claim(self):
        _, _, _, mixture = make(max_combinations=1)
        plan = mixture.solve()
        self.assertTrue(plan["claim"]["geometry_complete"])
        self.assertFalse(plan["claim"]["pure_frontier_complete"])
        self.assertEqual(value(plan)["status"], "partial")
        self.assertFalse(plan["claim"]["optimal_in_declared_mixture_class"])

    def test_empty_known_infeasible_pure_domain_cannot_be_repaired_by_mixing(self):
        spec = tradeoff().to_record()
        spec["states"]["s"]["safe"] = False
        _, _, _, mixture = make(C.Program.from_record(spec))
        plan = mixture.solve()
        self.assertEqual(plan["geometry"]["value"]["total_bases"], 0)
        self.assertTrue(plan["claim"]["infeasible_in_declared_mixture_class"])

    def test_terminal_policy_is_feasible_without_dispatch_action(self):
        _, _, _, mixture = make()
        plan = mixture.solve("done", steps=0)
        self.assertTrue(plan["claim"]["feasible"])
        self.assertIsNone(mixture.draw(plan, 0)["policy"]["action"])
        self.assertFalse(mixture.draw(plan, 0)["effect_authorized"])


class MixtureMaintenance(unittest.TestCase):
    def test_preference_only_change_reuses_geometry_and_every_frontier(self):
        runtime, _, _, mixture = make(limits={"loss": 6})
        first = mixture.solve()
        runtime.reset_stats()
        mixture.reweight({"mode": "weighted", "weights": {"loss": 1}})
        second = mixture.solve()
        self.assertEqual(value(second)["objective"], [0])
        self.assertEqual(runtime.stats["by_node"], {mixture.root_key: 1})
        self.assertNotIn("mixture_bases", runtime.stats["operator_work"])
        self.assertEqual(first["geometry"]["value"], second["geometry"]["value"])
        self.assertTrue(mixture.audit_cold(second)["verified"])

    def test_limit_change_reuses_pure_frontier_but_rebuilds_geometry(self):
        runtime, _, frontier, mixture = make(limits={"loss": 6})
        mixture.solve()
        runtime.reset_stats()
        mixture.set_limits({"loss": 4})
        plan = mixture.solve()
        self.assertEqual(value(plan)["attainable_metrics"], {"cost": 6, "loss": 4})
        self.assertEqual(runtime.stats["by_node"], {mixture.geometry_key: 1, mixture.root_key: 1})
        self.assertNotIn("frontier_policy_combinations", runtime.stats["operator_work"])

    def test_local_action_revision_repairs_geometry_and_selection(self):
        runtime, planner, _, mixture = make(limits={"loss": 6})
        old = mixture.solve()
        action = runtime.demand(planner.action_key("balanced")).value
        action["outcomes"][0]["metrics"]["cost"] = 3
        planner.update_action("balanced", action)
        new = mixture.solve()
        self.assertEqual(value(new)["objective"], [3])
        self.assertFalse(value(new)["randomization_required"])
        self.assertTrue(mixture.audit_cold(new)["verified"])
        with self.assertRaises(ValueError):
            mixture.validate_current(old)

    def test_unrelated_update_reuses_all_computations_but_renews_cut(self):
        runtime, _, _, mixture = make(limits={"loss": 6})
        old = mixture.solve()
        runtime.reset_stats()
        runtime.update({"external-unrelated": 1})
        new = mixture.solve()
        self.assertEqual(value(old), value(new))
        self.assertNotEqual(old["snapshot_sha256"], new["snapshot_sha256"])
        self.assertEqual(runtime.stats["by_node"], {})
        self.assertTrue(mixture.audit_cold(new)["verified"])

    def test_counterfactual_isolated_from_live_model(self):
        runtime, planner, _, mixture = make(limits={"loss": 6})
        old = mixture.solve()
        action = runtime.demand(planner.action_key("balanced")).value
        action["outcomes"][0]["metrics"]["cost"] = 3
        comparison = mixture.counterfactual({planner.action_key("balanced"): action})
        self.assertEqual(value(comparison["alternative"])["objective"], [3])
        self.assertEqual(mixture.solve(), old)

    def test_selection_and_geometry_cannot_be_forged_as_inputs(self):
        for target in ("root_key", "geometry_key"):
            runtime, _, _, mixture = make(limits={"loss": 6})
            plan = mixture.solve()
            key = getattr(mixture, target)
            payload = plan["root" if target == "root_key" else "geometry"]["value"]
            runtime.update({key: payload}, remove_definitions=[key])
            with self.assertRaisesRegex(ValueError, "declared interpreter"):
                mixture.solve()

    def test_source_frontier_value_cannot_be_forged_as_input(self):
        runtime, _, _, mixture = make(limits={"loss": 6})
        plan = mixture.solve()
        key = value(plan)["frontier_node"]
        runtime.update({key: plan["nodes"][key]["value"]}, remove_definitions=[key])
        with self.assertRaisesRegex(ValueError, "replaced"):
            mixture.solve()

    def test_invalid_live_metric_direction_cannot_claim_exact_mixture(self):
        runtime, _, _, mixture = make(limits={"loss": 6})
        plan = mixture.solve()
        source = plan["sources"]["model"]
        meta = source["value"]
        meta["metrics"]["cost"] = "sideways"
        runtime.update({source["node_id"]: meta})
        with self.assertRaisesRegex(ValueError, "min/max"):
            mixture.solve()
        before = runtime.snapshot_sha256
        with self.assertRaisesRegex(ValueError, "min/max"):
            mixture.attach()
        self.assertEqual(runtime.snapshot_sha256, before)

    def test_source_pin_and_information_assumptions_are_explicit(self):
        for field in ("interpreter", "information"):
            runtime, _, _, mixture = make(limits={"loss": 6})
            plan = mixture.solve()
            source = plan["sources"]["mixture_settings"]
            data = source["value"]
            if field == "information":
                data[field] = "hidden policy commitment"
            else:
                data[field]["source_sha256"] = "0" * 64
            runtime.update({source["node_id"]: data})
            with self.assertRaises(ValueError):
                mixture.solve()

    def test_reattachment_and_namespace_ownership(self):
        runtime, planner, frontier, mixture = make()
        old = mixture.solve()
        planner.configure(tradeoff())
        with self.assertRaisesRegex(ValueError, "not attached"):
            mixture.solve()
        with self.assertRaisesRegex(ValueError, "frontier first"):
            mixture.attach()
        frontier.attach()
        mixture.attach()
        self.assertTrue(mixture.solve()["claim"]["feasible"])
        runtime.update({}, remove=[M._key(mixture.namespace, "settings")])
        before = runtime.snapshot_sha256
        with self.assertRaisesRegex(ValueError, "another owner"):
            mixture.attach()
        self.assertEqual(runtime.snapshot_sha256, before)


class RecordedDraws(unittest.TestCase):
    def test_finite_uniform_index_domain_realizes_exact_weights(self):
        runtime, _, _, mixture = make(limits={"loss": 6})
        plan = mixture.solve()
        before = runtime.snapshot_sha256
        counts = {}
        for index in range(value(plan)["uniform_index_bound"]):
            draw = mixture.draw_index(plan, index)
            name = draw["policy"]["action"]
            counts[name] = counts.get(name, 0) + 1
            self.assertFalse(draw["effect_authorized"])
            self.assertFalse(draw["randomness_authenticated"])
            self.assertEqual(draw["snapshot_sha256"], plan["snapshot_sha256"])
        self.assertEqual(counts, {"fast": 3, "careful": 2})
        self.assertEqual(runtime.snapshot_sha256, before)
        # The expected loss constraint does not assert loss<=6 for every draw.
        fast = next(mixture.draw_index(plan, i) for i in range(5) if mixture.draw_index(plan, i)["policy"]["action"] == "fast")
        self.assertEqual(fast["policy"]["envelope"][0]["metrics"]["loss"], 10)

    def test_half_open_intervals_and_exact_boundary(self):
        _, _, _, mixture = make(limits={"loss": 6})
        plan = mixture.solve()
        rows = value(plan)["weights"]
        boundary = rows[0]["weight"]
        self.assertEqual(mixture.draw(plan, 0)["policy"]["id"], rows[0]["policy"])
        self.assertEqual(mixture.draw(plan, boundary)["policy"]["id"], rows[1]["policy"])

    def test_invalid_draws_cannot_mutate_or_authorize(self):
        runtime, _, _, mixture = make(limits={"loss": 6})
        plan = mixture.solve()
        before = runtime.snapshot_sha256
        for u in (-1, 1, [6, 5], 0.5, True, [1, 0]):
            with self.assertRaises(ValueError):
                mixture.draw(plan, u)
        for i in (-1, 5, 0.0, True):
            with self.assertRaises(ValueError):
                mixture.draw_index(plan, i)
        self.assertEqual(runtime.snapshot_sha256, before)

    def test_stale_or_altered_plan_cannot_be_drawn(self):
        runtime, _, _, mixture = make(limits={"loss": 6})
        plan = mixture.solve()
        forged = R.clone(plan)
        forged["root"]["value"]["weights"][0]["weight"] = 1
        with self.assertRaises(ValueError):
            mixture.draw(forged, 0)
        runtime.update({"admitted-change": True})
        with self.assertRaises(ValueError):
            mixture.draw(plan, 0)


class IndependentGeometry(unittest.TestCase):
    def test_three_policy_halfplane_oracle_across_preferences_limits_and_repairs(self):
        # 32 models x 3 objectives x 3 limit sets, plus one live model repair
        # each checked under the same independent 2D half-plane construction.
        directions = {"cost": "min", "load": "min", "quality": "max"}
        preferences = [{"mode": "weighted", "weights": {"cost": 1}},
                       {"mode": "weighted", "weights": {"cost": 2, "quality": 1}},
                       {"mode": "lexicographic", "order": ["quality", "load", "cost"]}]
        limits_list = [{}, {"load": 5}, {"load": 7, "quality": 2}]
        for seed in range(32):
            rng = random.Random(seed + 993)
            envelopes = {name: [{m: rng.randrange(-3, 11) for m in directions} for _ in range(1 + rng.randrange(2))]
                         for name in ("a", "b", "c")}
            program = program_from_envelopes(envelopes, directions)
            _, planner, _, mixture = make(program)
            for revision in range(2):
                for preference in preferences:
                    mixture.reweight(preference)
                    for limits in limits_list:
                        mixture.set_limits(limits)
                        plan = mixture.solve()
                        expected = polygon_oracle(envelopes, directions, preference, limits)
                        if expected is None:
                            self.assertTrue(plan["claim"]["infeasible_in_declared_mixture_class"])
                        else:
                            self.assertEqual(tuple(frac(v) for v in value(plan)["objective"]), expected,
                                             (seed, revision, preference, limits))
                            self.assertTrue(plan["claim"]["optimal_in_declared_mixture_class"])
                self.assertTrue(mixture.audit_cold(mixture.solve())["verified"])
                if revision == 0:
                    envelopes["a"][0]["cost"] -= 2
                    changed = program_from_envelopes(envelopes, directions).to_record()["actions"]["a"]
                    planner.update_action("a", changed)

    def test_independent_finite_probability_grid_has_the_same_optimum(self):
        # With two integer risk coefficients in 0..7, all feasible boundary
        # probabilities have denominator dividing lcm(1..7)=420. This grid is
        # therefore exact for these explicit fixtures, not an approximation.
        denominator = math.lcm(*range(1, 8))
        for seed in range(40):
            rng = random.Random(seed + 4001)
            low, high = sorted(rng.sample(range(8), 2))
            bound = rng.randrange(8)
            first = {"cost": rng.randrange(-5, 5), "risk": high}
            second = {"cost": first["cost"] + rng.randrange(1, 8), "risk": low}
            program = program_from_envelopes({"a": [first], "b": [second]},
                {"cost": "min", "risk": "min"}, {"mode": "weighted", "weights": {"cost": 1}})
            _, _, _, mixture = make(program, limits={"risk": bound})
            plan = mixture.solve()
            feasible = []
            for i in range(denominator + 1):
                p = Fraction(i, denominator)
                if p * first["risk"] + (1 - p) * second["risk"] <= bound:
                    feasible.append(p * first["cost"] + (1 - p) * second["cost"])
            if feasible:
                self.assertEqual(frac(value(plan)["objective"][0]), min(feasible))
                self.assertTrue(plan["claim"]["optimal_in_declared_mixture_class"])
            else:
                self.assertTrue(plan["claim"]["infeasible_in_declared_mixture_class"])


if __name__ == "__main__":
    unittest.main()
