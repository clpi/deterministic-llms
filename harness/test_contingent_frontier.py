"""Contingent frontiers, robust envelope semantics and independent tree oracle."""
from fractions import Fraction
import itertools
import random
import unittest

import contingent_frontier as F
import contingent_policy as C
import incremental_runtime as R


def action(next_state, metrics=None, *, kind="chance", consume=None, guard=None):
    outcome = {"observation": "done", "next": next_state, "metrics": {} if metrics is None else metrics}
    if kind == "chance":
        outcome["probability"] = 1
    return {"kind": kind, "consume": {} if consume is None else consume, "guard": guard, "outcomes": [outcome]}


def make(program, *, facts=None, max_nodes=10000, **caps):
    registry = F.register(C.register(R.Registry()))
    runtime = R.Runtime({} if facts is None else facts, {}, registry, scope="frontier-tests")
    planner = C.Planner(runtime)
    planner.configure(program, max_nodes=max_nodes)
    frontier = F.Frontier(planner)
    frontier.attach(**caps)
    return runtime, planner, frontier


def result(plan):
    return plan["root"]["value"]


def choices(rows=None, *, directions=None, **kwargs):
    rows = {"a": {"cost": 0, "error": 10}, "b": {"cost": 5, "error": 6}, "c": {"cost": 10, "error": 0}} if rows is None else rows
    states = {"start": {"terminal": None, "actions": list(rows)}, "done": {"terminal": {}, "actions": []}}
    return C.Program(states, {name: action("done", metrics) for name, metrics in rows.items()},
                     {"cost": "min", "error": "min"} if directions is None else directions, 1, "start", **kwargs)


def frac(value):
    # Independent of the implementation's rational/encoding helpers.
    return Fraction(value[0], value[1]) if isinstance(value, list) else Fraction(value)


def vectors(envelope, names):
    return frozenset(tuple(frac(p["metrics"][m]) for m in names) for p in envelope)


def independent_trees(spec, state=None, steps=None, resources=None):
    """Enumerate complete controller trees and every environment payoff.

    Uses original states/actions and no solver normalization, envelope reduction,
    preference, value recursion or dominance helper. Generated fixtures are fully
    known and unguarded; guard/cap semantics have separate negative controls.
    """
    names = sorted(spec["metrics"])
    state = spec["start"] if state is None else state
    steps = spec["horizon"] if steps is None else steps
    resources = spec["capacities"] if resources is None else resources
    current = spec["states"][state]
    if current.get("safe", True) is False:
        return []
    if current["terminal"] is not None:
        return [frozenset([tuple(frac(current["terminal"].get(m, 0)) for m in names)])]
    if steps == 0:
        return [] if spec["boundary"] is None else [frozenset([tuple(frac(spec["boundary"].get(m, 0)) for m in names)])]
    trees = []
    for name in current["actions"]:
        record = spec["actions"][name]
        if record.get("enabled", True) is False or any(record.get("consume", {}).get(r, 0) > amount for r, amount in resources.items()):
            continue
        after = {r: amount - record.get("consume", {}).get(r, 0) for r, amount in resources.items()}
        branches = [o for o in record["outcomes"] if record["kind"] != "chance" or frac(o["probability"]) > 0]
        children = [independent_trees(spec, o["next"], steps - 1, after) for o in branches]
        if any(not group for group in children):
            continue
        for selected in itertools.product(*children):
            if record["kind"] == "adversarial":
                payoffs = set()
                for outcome, child in zip(branches, selected):
                    for vector in child:
                        payoffs.add(tuple(frac(outcome["metrics"].get(m, 0)) + vector[i] for i, m in enumerate(names)))
            else:
                payoffs = set()
                for environment in itertools.product(*selected):
                    payoffs.add(tuple(sum(frac(o["probability"]) * (frac(o["metrics"].get(m, 0)) + v[i])
                        for o, v in zip(branches, environment)) for i, m in enumerate(names)))
            trees.append(frozenset(payoffs))
    return trees


def maximal(environment, spec):
    signs = [1 if spec["metrics"][m] == "min" else -1 for m in sorted(spec["metrics"])]
    return frozenset(a for a in environment if not any(a != b and all(s * x <= s * y for s, x, y in zip(signs, a, b)) for b in environment))


def independent_frontier(trees, spec):
    unique = set(maximal(t, spec) for t in trees)
    signs = [1 if spec["metrics"][m] == "min" else -1 for m in sorted(spec["metrics"])]
    def precedes(a, b):
        return all(any(all(s * x <= s * y for s, x, y in zip(signs, av, bv)) for bv in b) for av in a)
    return {a for a in unique if not any(b != a and precedes(b, a) and not precedes(a, b) for b in unique)}


def objective(v, spec, preference):
    names = sorted(spec["metrics"])
    normalized = {m: v[i] * (1 if spec["metrics"][m] == "min" else -1) for i, m in enumerate(names)}
    if preference["mode"] == "weighted":
        return (sum(normalized[m] * frac(preference["weights"].get(m, 0)) for m in names),)
    return tuple(normalized[m] for m in preference["order"])


def oracle_best(trees, spec, preference, limits=None):
    limits = {} if limits is None else limits
    names = sorted(spec["metrics"])
    eligible = []
    for env in trees:
        if all(all(v[names.index(m)] <= frac(bound) if spec["metrics"][m] == "min"
                   else v[names.index(m)] >= frac(bound) for m, bound in limits.items()) for v in env):
            eligible.append(max(objective(v, spec, preference) for v in env))
    return min(eligible) if eligible else None


class FrontierSemantics(unittest.TestCase):
    def test_unsupported_pareto_policy_survives_and_later_limit_selects_it(self):
        runtime, planner, view = make(choices(preference={"mode": "weighted", "weights": {"cost": 1}}))
        first = view.solve()
        self.assertEqual(result(first)["selected"], "a")
        self.assertEqual(len(first["frontier"]["value"]["policies"]), 3)
        view.set_limits({"error": 6})
        runtime.reset_stats()
        second = view.solve()
        self.assertEqual(result(second)["selected"], "b")
        self.assertEqual(result(second)["metrics"], {"cost": 5, "error": 6})
        self.assertEqual(runtime.stats["by_node"], {view.root_key: 1})
        self.assertEqual(runtime.stats["operator_work"], {})
        self.assertTrue(view.audit_cold(second)["verified"])
        self.assertTrue(view.validate_current(second)["current"])

    def test_preference_change_only_evaluates_selection(self):
        runtime, planner, view = make(choices(preference={"mode": "weighted", "weights": {"cost": 1}}))
        before = view.solve()
        runtime.reset_stats()
        view.reweight({"mode": "weighted", "weights": {"error": 1}})
        after = view.solve()
        self.assertEqual(result(after)["selected"], "c")
        self.assertEqual(runtime.stats["by_node"], {view.root_key: 1})
        self.assertEqual(runtime.stats["operator_work"], {})
        self.assertEqual(before["frontier"]["value"], after["frontier"]["value"])
        self.assertNotEqual(before["snapshot_sha256"], after["snapshot_sha256"])
        with self.assertRaises(ValueError):
            view.validate_current(before)

    def test_mixed_min_max_and_monotone_limits(self):
        _, _, view = make(choices({"a": {"cost": 1, "quality": 1}, "b": {"cost": 5, "quality": 9}},
                                  directions={"cost": "min", "quality": "max"},
                                  preference={"mode": "weighted", "weights": {"cost": 1}}))
        self.assertEqual(result(view.solve())["selected"], "a")
        view.set_limits({"quality": 8})
        self.assertEqual(result(view.solve())["selected"], "b")
        view.set_limits({"quality": 10})
        self.assertTrue(view.solve()["claim"]["infeasible_in_declared_model"])

    def test_limits_reject_unknown_metric_float_and_interval(self):
        _, _, view = make(choices())
        for limits in ({"missing": 1}, {"cost": 1.5}, {"cost": {"lower": 2}}):
            with self.assertRaises(ValueError):
                view.set_limits(limits)

    def test_frontier_prunes_strict_dominance_and_equivalent_vectors(self):
        _, _, view = make(choices({"a": {"cost": 1, "error": 2}, "b": {"cost": 2, "error": 3},
                                  "c": {"cost": 1, "error": 2}}))
        plan = view.solve()
        f = plan["frontier"]["value"]
        self.assertEqual(len(f["policies"]), 1)
        self.assertEqual(len(f["dominance_witnesses"]), 2)
        self.assertEqual(result(plan)["metrics"], {"cost": 1, "error": 2})

    def test_chance_frontier_composes_different_observation_continuations(self):
        states = {"s": {"terminal": None, "actions": ["inspect"]},
                  "left": {"terminal": None, "actions": ["left-cheap", "left-safe"]},
                  "right": {"terminal": None, "actions": ["right-cheap", "right-safe"]},
                  "done": {"terminal": {}, "actions": []}}
        actions = {"inspect": {"kind": "chance", "outcomes": [
            {"observation": "left", "next": "left", "probability": [1, 2], "metrics": {}},
            {"observation": "right", "next": "right", "probability": [1, 2], "metrics": {}}]},
            "left-cheap": action("done", {"cost": 0, "error": 8}),
            "left-safe": action("done", {"cost": 2, "error": 0}),
            "right-cheap": action("done", {"cost": 0, "error": 4}),
            "right-safe": action("done", {"cost": 10, "error": 0})}
        _, _, view = make(C.Program(states, actions, {"cost": "min", "error": "min"}, 2, "s",
                                   preference={"mode": "weighted", "weights": {"cost": 1}}))
        view.set_limits({"error": 2})
        plan = view.solve()
        self.assertEqual(result(plan)["metrics"], {"cost": 1, "error": 2})
        self.assertEqual(view.continuation(plan, "left")["policy"]["action"], "left-safe")
        self.assertEqual(view.continuation(plan, "right")["policy"]["action"], "right-cheap")
        with self.assertRaisesRegex(ValueError, "observation"):
            view.continuation(plan, "not-observed")

    def adversarial(self):
        states = {"s": {"terminal": None, "actions": ["adversary", "fixed"]}, "done": {"terminal": {}, "actions": []}}
        actions = {"adversary": {"kind": "adversarial", "outcomes": [
            {"observation": "x", "next": "done", "metrics": {"cost": 10, "risk": 0}},
            {"observation": "y", "next": "done", "metrics": {"cost": 0, "risk": 8}}]},
            "fixed": action("done", {"cost": 9, "risk": 9})}
        return C.Program(states, actions, {"cost": "min", "risk": "min"}, 1, "s",
                         preference={"mode": "weighted", "weights": {"cost": 1, "risk": 1}})

    def test_adversarial_envelope_keeps_attainable_vectors(self):
        runtime, _, view = make(self.adversarial())
        first = view.solve()
        self.assertEqual(result(first)["selected"], "adversary")
        self.assertEqual(result(first)["metrics"], {"cost": 10, "risk": 0})
        self.assertEqual({tuple(p["metrics"][m] for m in ("cost", "risk")) for p in result(first)["envelope"]}, {(10, 0), (0, 8)})
        runtime.reset_stats()
        view.reweight({"mode": "weighted", "weights": {"risk": 2}})
        second = view.solve()
        self.assertEqual(result(second)["metrics"], {"cost": 0, "risk": 8})
        self.assertEqual(runtime.stats["by_node"], {view.root_key: 1})
        view.set_limits({"cost": 9})
        self.assertEqual(result(view.solve())["selected"], "fixed")

    def test_robust_order_keeps_conservative_extra_policy(self):
        spec = self.adversarial().to_record()
        spec["actions"]["fixed"] = action("done", {"cost": 5, "risk": 5})
        spec["actions"]["adversary"]["outcomes"][1]["metrics"]["risk"] = 10
        _, _, view = make(C.Program.from_record(spec))
        # fixed is no worse for every nonnegative linear weight, but the scoped
        # pointwise envelope order does not prove it. Both are retained.
        self.assertEqual(len(view.solve()["frontier"]["value"]["policies"]), 2)
        self.assertEqual(view.solve()["claim"]["frontier_order"], F.ORDER)

    def test_chance_over_adversarial_envelopes_uses_environment_products(self):
        states = {"s": {"terminal": None, "actions": ["roll"]},
                  "l": {"terminal": None, "actions": ["l"]}, "r": {"terminal": None, "actions": ["r"]},
                  "done": {"terminal": {}, "actions": []}}
        actions = {"roll": {"kind": "chance", "outcomes": [
            {"observation": "l", "next": "l", "probability": [1, 2], "metrics": {}},
            {"observation": "r", "next": "r", "probability": [1, 2], "metrics": {}}]}}
        for side, pairs in (("l", [(8, 0), (0, 4)]), ("r", [(6, 0), (0, 10)])):
            actions[side] = {"kind": "adversarial", "outcomes": [{"observation": str(i), "next": "done",
                "metrics": {"cost": x, "risk": y}} for i, (x, y) in enumerate(pairs)]}
        program = C.Program(states, actions, {"cost": "min", "risk": "min"}, 2, "s",
                            preference={"mode": "weighted", "weights": {"cost": 1, "risk": 1}})
        _, _, view = make(program)
        plan = view.solve()
        self.assertEqual(result(plan)["objective"], [9])
        self.assertEqual(result(plan)["metrics"], {"cost": 4, "risk": 5})
        self.assertTrue(view.audit_cold(plan)["verified"])

    def test_action_unknown_retains_feasible_incumbent_without_optimality(self):
        spec = choices().to_record()
        spec["actions"]["b"]["enabled"] = None
        _, _, view = make(C.Program.from_record(spec))
        plan = view.solve()
        self.assertEqual(result(plan)["status"], "partial")
        self.assertTrue(plan["claim"]["feasible"])
        self.assertFalse(plan["claim"]["optimal_in_declared_model"])

    def test_unknown_guard_and_revocation_restore_policy(self):
        spec = choices().to_record()
        spec["actions"]["a"]["guard"] = "allow-a"
        runtime, _, view = make(C.Program.from_record(spec), facts={"allow-a": None})
        self.assertEqual(result(view.solve())["status"], "partial")
        runtime.update({"allow-a": False})
        self.assertEqual(result(view.solve())["status"], "exact")
        runtime.update({"allow-a": True})
        self.assertEqual(result(view.solve())["selected"], "a")

    def test_incomplete_outcomes_are_not_a_known_feasible_policy(self):
        spec = choices({"a": {"cost": 0, "error": 0}}).to_record()
        spec["actions"]["a"]["complete"] = False
        spec["actions"]["a"]["outcomes"][0]["probability"] = [1, 2]
        _, _, view = make(C.Program.from_record(spec))
        self.assertEqual(result(view.solve())["status"], "unknown")
        self.assertFalse(view.solve()["claim"]["feasible"])

    def test_cap_zero_and_partial_cover_are_explicit(self):
        runtime, _, view = make(choices(), max_combinations=0)
        plan = view.solve()
        self.assertEqual(result(plan)["status"], "unknown")
        self.assertEqual(plan["frontier"]["value"]["work"]["policy_combinations"], 0)
        self.assertEqual(sum(r.get("omitted_combinations", 0) for r in plan["frontier"]["value"]["residuals"]), 3)
        view.attach(max_combinations=1)
        plan = view.solve()
        self.assertEqual(result(plan)["status"], "partial")
        self.assertEqual(plan["frontier"]["value"]["work"]["policy_combinations"], 1)
        self.assertTrue(plan["claim"]["feasible"])
        self.assertFalse(plan["claim"]["frontier_complete"])

    def test_incomplete_adversarial_envelope_is_discarded_not_optimistic(self):
        _, _, view = make(self.adversarial(), max_envelope_points=1)
        plan = view.solve()
        self.assertEqual(result(plan)["selected"], "fixed")
        self.assertEqual(result(plan)["status"], "partial")
        self.assertTrue(any(r["kind"] == "envelope_cap" for r in plan["frontier"]["value"]["residuals"]))
        self.assertEqual(plan["frontier"]["value"]["work"]["envelope_combinations"], 1)
        view.set_limits({"risk": 8})
        self.assertEqual(result(view.solve())["status"], "unknown")

    def test_compile_cap_and_huge_resource_domain_do_not_expand_it(self):
        _, _, view = make(choices(capacities={"work": 10**30, "memory": 10**30}), max_nodes=1)
        plan = view.solve()
        self.assertEqual(result(plan)["status"], "unknown")
        self.assertEqual(len(plan["nodes"]), 1)
        _, _, empty = make(choices(), max_nodes=0)
        self.assertEqual(result(empty.solve())["status"], "unknown")

    def test_unknown_safety_is_checked_before_horizon_boundary(self):
        program = C.Program({"s": {"terminal": None, "actions": [], "safe": None}}, {}, {"cost": "min"},
                            0, "s", boundary={"cost": 0})
        _, _, view = make(program)
        self.assertEqual(result(view.solve())["status"], "unknown")

    def test_declared_boundary_and_terminal_vectors(self):
        _, _, view = make(choices(boundary={"cost": 7, "error": 2}))
        self.assertEqual(result(view.solve(steps=0))["metrics"], {"cost": 7, "error": 2})
        self.assertTrue(view.solve()["claim"]["optimal_in_declared_model"])
        self.assertEqual(result(view.solve("done", steps=0))["metrics"], {"cost": 0, "error": 0})
        self.assertIsNone(result(view.solve())["selected"])
        self.assertTrue(view.solve()["claim"]["feasible"])

    def test_belief_observations_control_information_value_without_clairvoyance(self):
        for reveal, expected in ((True, 1), (False, 5)):
            active = ("unseen-left", "unseen-right", "left", "right")
            states = {s: {"terminal": None, "safe": True} for s in active}
            states["done"] = {"terminal": {"cost": 0}, "safe": True}
            actions = {}
            for guess in ("left", "right"):
                actions["guess-" + guess] = {"transitions": {s: [{"observation": "done", "next": "done",
                    "probability": 1, "metrics": {"cost": 0 if s.endswith(guess) else 10}}] for s in active}}
            actions["inspect"] = {"transitions": {"unseen-" + s: [{"observation": s if reveal else "same", "next": s,
                "probability": 1, "metrics": {"cost": 1}}] for s in ("left", "right")}}
            lowered = C.lower_beliefs({"states": states, "actions": actions,
                                      "initial": {"unseen-left": [1, 2], "unseen-right": [1, 2]}},
                                     metrics={"cost": "min"}, horizon=2)
            _, _, view = make(lowered.program)
            plan = view.solve()
            self.assertEqual(result(plan)["metrics"], {"cost": expected})
            self.assertTrue(plan["claim"]["optimal_in_declared_model"])
            if reveal:
                self.assertTrue(result(plan)["selected"].endswith("/inspect"))
                self.assertTrue(view.continuation(plan, "left")["policy"]["action"].endswith("/guess-left"))
                self.assertTrue(view.continuation(plan, "right")["policy"]["action"].endswith("/guess-right"))
            self.assertTrue(view.audit_cold(plan)["verified"])

    def test_path_resource_constraint_cannot_be_averaged_away(self):
        states = {"s": {"terminal": None, "actions": ["inspect"]},
                  "long": {"terminal": None, "actions": ["finish"]}, "done": {"terminal": {}, "actions": []}}
        actions = {"inspect": {"kind": "chance", "consume": {"calls": 1}, "outcomes": [
            {"observation": "short", "next": "done", "probability": [99, 100], "metrics": {}},
            {"observation": "long", "next": "long", "probability": [1, 100], "metrics": {}}]},
            "finish": action("done", consume={"calls": 2})}
        _, _, view = make(C.Program(states, actions, {"cost": "min"}, 2, "s", capacities={"calls": 2}))
        self.assertEqual(result(view.solve())["status"], "infeasible")

    def test_zero_probability_unsafe_branch_is_excluded(self):
        states = {"s": {"terminal": None, "actions": ["go"]}, "good": {"terminal": {}, "actions": []},
                  "bad": {"terminal": {}, "actions": [], "safe": False}}
        actions = {"go": {"kind": "chance", "outcomes": [
            {"observation": "good", "next": "good", "probability": 1, "metrics": {}},
            {"observation": "bad", "next": "bad", "probability": 0, "metrics": {}}]}}
        _, planner, view = make(C.Program(states, actions, {"cost": "min"}, 1, "s"))
        self.assertEqual(result(view.solve())["status"], "exact")
        actions["go"]["outcomes"][0]["probability"] = [99, 100]
        actions["go"]["outcomes"][1]["probability"] = [1, 100]
        planner.update_action("go", actions["go"])
        self.assertEqual(result(view.solve())["status"], "infeasible")


class FrontierMaintenance(unittest.TestCase):
    def branching(self):
        states = {"s": {"terminal": None, "actions": ["left", "right"]},
                  "l": {"terminal": None, "actions": ["left-work"]},
                  "r": {"terminal": None, "actions": ["right-work"]}, "done": {"terminal": {}, "actions": []}}
        actions = {"left": action("l"), "right": action("r"),
                   "left-work": action("done", {"cost": 4, "error": 0}),
                   "right-work": action("done", {"cost": 8, "error": 0})}
        return C.Program(states, actions, {"cost": "min", "error": "min"}, 2, "s")

    def test_local_action_edit_repairs_only_relevant_frontiers(self):
        runtime, planner, view = make(self.branching())
        self.assertEqual(result(view.solve())["selected"], "left")
        runtime.reset_stats()
        planner.update_action("right-work", action("done", {"cost": 2}))
        plan = view.solve()
        self.assertEqual(result(plan)["selected"], "right")
        calls = runtime.stats["by_node"]
        self.assertIn(view.node_key("r", 1, {}), calls)
        self.assertNotIn(view.node_key("l", 1, {}), calls)
        self.assertNotIn(view.node_key("done", 0, {}), calls)
        self.assertTrue(view.audit_cold(plan)["verified"])

    def test_dominated_action_can_return_after_winner_revocation(self):
        _, planner, view = make(self.branching())
        view.solve()
        revoked = action("done", {"cost": 4})
        revoked["enabled"] = False
        planner.update_action("left-work", revoked)
        self.assertEqual(result(view.solve())["selected"], "right")

    def test_unrelated_update_changes_evidence_without_recomputing(self):
        runtime, _, view = make(choices())
        old = view.solve()
        runtime.reset_stats()
        runtime.update({"unrelated": 2})
        new = view.solve()
        self.assertEqual(result(old), result(new))
        self.assertNotEqual(old["snapshot_sha256"], new["snapshot_sha256"])
        self.assertEqual(runtime.stats["by_node"], {})
        self.assertTrue(view.audit_cold(new)["verified"])

    def test_counterfactual_keeps_live_state_and_values(self):
        runtime, planner, view = make(choices())
        baseline = view.solve()
        identity = runtime.snapshot_sha256
        altered = action("done", {"cost": -1, "error": 0})
        comparison = view.counterfactual({planner.action_key("b"): altered})
        self.assertEqual(result(comparison["alternative"])["selected"], "b")
        self.assertEqual(runtime.snapshot_sha256, identity)
        self.assertEqual(view.solve(), baseline)

    def test_forged_selection_or_value_inputs_are_refused(self):
        runtime, _, view = make(choices())
        plan = view.solve()
        runtime.update({view.root_key: result(plan)}, remove_definitions=[view.root_key])
        with self.assertRaisesRegex(ValueError, "selection root"):
            view.solve()
        runtime, _, view = make(choices())
        plan = view.solve()
        key = result(plan)["frontier_node"]
        runtime.update({key: plan["nodes"][key]["value"]}, remove_definitions=[key])
        with self.assertRaisesRegex(ValueError, "replaced"):
            view.solve()

    def test_direct_model_metadata_revisions_cannot_bypass_schema(self):
        changes = [lambda m: m["metrics"].update(cost="sideways"),
                   lambda m: m.update(horizon=True),
                   lambda m: m.update(total_nodes=1),
                   lambda m: m.update(compiled_nodes=-1),
                   lambda m: m.update(states=m["states"] * 2),
                   lambda m: m.update(capacities={"tokens": -1}),
                   lambda m: m.update(boundary={"cost": 0})]
        for change in changes:
            runtime, _, view = make(choices())
            plan = view.solve()
            source = plan["sources"]["model"]
            meta = source["value"]
            change(meta)
            runtime.update({source["node_id"]: meta})
            with self.assertRaises(ValueError):
                view.solve()
            before = runtime.snapshot_sha256
            with self.assertRaises(ValueError):
                view.attach()
            self.assertEqual(runtime.snapshot_sha256, before)

    def test_source_pin_change_is_rejected(self):
        runtime, _, view = make(choices())
        plan = view.solve()
        source = plan["sources"]["settings"]
        data = source["value"]
        data["interpreter"]["source_sha256"] = "0" * 64
        runtime.update({source["node_id"]: data})
        with self.assertRaisesRegex(ValueError, "source pin"):
            view.solve()

    def test_foreign_frontier_namespace_is_not_overwritten(self):
        runtime, planner, _ = make(choices())
        settings = F._key(planner.namespace, "settings")
        runtime.update({}, remove=[settings])
        before = runtime.snapshot_sha256
        with self.assertRaisesRegex(ValueError, "another owner"):
            F.Frontier(planner).attach()
        self.assertEqual(runtime.snapshot_sha256, before)

    def test_model_reconfigure_requires_explicit_reattachment(self):
        _, planner, view = make(choices())
        view.solve()
        planner.configure(choices({"new": {"cost": 1, "error": 1}}))
        with self.assertRaises(ValueError):
            view.solve()
        view.attach()
        self.assertEqual(result(view.solve())["selected"], "new")

    def test_corrupted_plan_and_stale_continuation_are_refused(self):
        runtime, _, view = make(choices())
        plan = view.solve()
        bad = R.clone(plan)
        bad["claim"]["external_model_truth"] = True
        with self.assertRaises(ValueError):
            view.validate_current(bad)
        runtime.update({"new-event": 1})
        with self.assertRaises(ValueError):
            view.continuation(plan, "done")


class IndependentOracle(unittest.TestCase):
    def generated(self, seed):
        rng = random.Random(seed)
        directions = {"cost": "min", "quality": "max" if seed % 3 == 0 else "min"}
        states = {"s": {"terminal": None, "actions": ["start-a", "start-b"]},
                  "l": {"terminal": None, "actions": ["l-a", "l-b"]},
                  "r": {"terminal": None, "actions": ["r-a", "r-b"]}, "done": {"terminal": {}, "actions": []}}
        actions = {}
        for name in ("l-a", "l-b", "r-a", "r-b"):
            kind = rng.choice(["chance", "adversarial"])
            outcomes = []
            for i in range(2):
                o = {"observation": str(i), "next": "done", "metrics": {"cost": rng.randrange(-2, 7), "quality": rng.randrange(-2, 7)}}
                if kind == "chance":
                    o["probability"] = [1, 2]
                outcomes.append(o)
            actions[name] = {"kind": kind, "outcomes": outcomes}
        for name in ("start-a", "start-b"):
            kind = rng.choice(["chance", "adversarial"])
            outcomes = []
            for i, child in enumerate(("l", "r")):
                o = {"observation": child, "next": child, "metrics": {"cost": rng.randrange(-1, 3), "quality": rng.randrange(-1, 3)}}
                if kind == "chance":
                    o["probability"] = [i + 1, 3]
                outcomes.append(o)
            actions[name] = {"kind": kind, "outcomes": outcomes}
        return C.Program(states, actions, directions, 2, "s")

    def assert_oracle(self, program, view):
        spec = program.to_record()
        trees = independent_trees(spec)
        plan = view.solve()
        actual = {vectors(p["envelope"], sorted(spec["metrics"])) for p in plan["frontier"]["value"]["policies"]}
        self.assertEqual(actual, independent_frontier(trees, spec))
        self.assertTrue(plan["claim"]["frontier_complete"])
        for preference in ({"mode": "weighted", "weights": {"cost": 1, "quality": 1}},
                           {"mode": "weighted", "weights": {"cost": 2}},
                           {"mode": "lexicographic", "order": ["quality", "cost"]}):
            view.reweight(preference)
            for limits in ({}, {"cost": 4}, {"quality": 3}, {"cost": -10}):
                view.set_limits(limits)
                solved = view.solve()
                best = oracle_best(trees, spec, preference, limits)
                if best is None:
                    self.assertEqual(result(solved)["status"], "infeasible")
                else:
                    self.assertEqual(tuple(frac(x) for x in result(solved)["objective"]), best)
                    self.assertTrue(solved["claim"]["optimal_in_declared_model"])
                    self.assertIn(vectors(result(solved)["envelope"], sorted(spec["metrics"])), {maximal(t, spec) for t in trees})
        self.assertTrue(view.audit_cold(view.solve())["verified"])

    def test_generated_complete_trees_preferences_limits_and_live_repairs(self):
        # 48 models, then one local model repair each; 12 selection requests per
        # model state. Each oracle enumerates eight complete controller trees.
        for seed in range(48):
            with self.subTest(seed=seed):
                program = self.generated(seed)
                _, planner, view = make(program)
                self.assert_oracle(program, view)
                spec = program.to_record()
                spec["actions"]["l-a"]["outcomes"][0]["metrics"]["cost"] += 3
                planner.update_action("l-a", spec["actions"]["l-a"])
                self.assert_oracle(C.Program.from_record(spec), view)

    def test_capped_results_are_feasible_complete_envelopes_without_exactness(self):
        for seed in range(12):
            program = self.generated(seed)
            spec = program.to_record()
            trees = {maximal(t, spec) for t in independent_trees(spec)}
            for combinations, points in ((0, 0), (1, 1), (2, 2), (3, 3)):
                _, _, view = make(program, max_combinations=combinations, max_envelope_points=points)
                plan = view.solve()
                for policy in plan["frontier"]["value"]["policies"]:
                    self.assertIn(vectors(policy["envelope"], sorted(spec["metrics"])), trees)
                for node in plan["nodes"].values():
                    self.assertLessEqual(node["value"]["work"]["policy_combinations"], combinations)
                    self.assertLessEqual(node["value"]["work"]["envelope_combinations"], combinations * points)
                if not plan["claim"]["frontier_complete"]:
                    self.assertFalse(plan["claim"]["optimal_in_declared_model"])
                    self.assertFalse(plan["claim"]["infeasible_in_declared_model"])
                self.assertTrue(view.audit_cold(plan)["verified"])


if __name__ == "__main__":
    unittest.main()
