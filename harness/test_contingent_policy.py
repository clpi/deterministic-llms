"""Contingent policy semantics, no-clairvoyance attacks and exhaustive tree oracle."""
from fractions import Fraction
import itertools
import random
import unittest

import contingent_policy as C
import incremental_runtime as R


def chance(next_state, cost=0, *, consume=None, guard=None):
    return {"kind": "chance", "consume": {} if consume is None else consume, "guard": guard,
            "outcomes": [{"observation": "result", "next": next_state, "probability": 1, "metrics": {"cost": cost}}]}


def make(program, *, facts=None, max_nodes=10000):
    runtime = R.Runtime({} if facts is None else facts, {}, C.register(R.Registry()), scope="contingent-tests")
    planner = C.Planner(runtime)
    planner.configure(program, max_nodes=max_nodes)
    return runtime, planner


def value(plan):
    return plan["root"]["value"]


def information_model(*, reveal=True, noise=None):
    states = {s: {"terminal": None, "safe": True} for s in ("unseen-good", "unseen-bad", "good", "bad")}
    states["done"] = {"terminal": {"cost": 0}, "safe": True}
    actions = {}
    for choose in ("good", "bad"):
        actions["choose-" + choose] = {"transitions": {
            s: [{"next": "done", "observation": "finished", "probability": 1,
                 "metrics": {"cost": 0 if s.endswith(choose) else 10}}]
            for s in states if s != "done"}, "consume": {"tokens": 1}}
    inspect = {}
    for condition in ("good", "bad"):
        if noise is not None:
            inspect["unseen-" + condition] = [
                {"next": condition, "observation": condition, "probability": noise, "metrics": {"cost": 1}},
                {"next": condition, "observation": "bad" if condition == "good" else "good",
                 "probability": C.encoded(1 - C.rational(noise)), "metrics": {"cost": 1}}]
        else:
            inspect["unseen-" + condition] = [{"next": condition,
                "observation": condition if reveal else "same-observation", "probability": 1, "metrics": {"cost": 1}}]
    actions["inspect"] = {"transitions": inspect, "consume": {"tokens": 1}}
    return {"states": states, "actions": actions,
            "initial": {"unseen-good": [1, 2], "unseen-bad": [1, 2]}}


def lower(model=None, **kwargs):
    return C.lower_beliefs(information_model() if model is None else model,
                          metrics={"cost": "min"}, horizon=kwargs.pop("horizon", 2),
                          capacities=kwargs.pop("capacities", {"tokens": 2}), **kwargs)


class ContingentSemantics(unittest.TestCase):
    def simple(self, **kwargs):
        return C.Program({"s": {"terminal": None, "actions": ["a", "b"]},
                          "done": {"terminal": {"cost": 0}, "actions": []}},
                         {"a": chance("done", 3), "b": chance("done", 5)},
                         {"cost": "min"}, 1, "s", **kwargs)

    def test_exact_choice_and_source_binding(self):
        runtime, planner = make(self.simple())
        plan = planner.solve()
        self.assertEqual(value(plan)["selected"], "a")
        self.assertEqual(value(plan)["metrics"], {"cost": 3})
        self.assertTrue(plan["claim"]["optimal_in_declared_model"])
        self.assertEqual(plan["sources"]["model"]["value"]["interpreter"]["source_sha256"], C.SOURCE_SHA256)
        self.assertFalse(plan["claim"]["unbounded_optimality"])
        self.assertTrue(planner.validate_current(plan)["current"])
        self.assertTrue(planner.audit_cold(plan)["verified"])
        self.assertTrue(runtime.validate(runtime.demand(planner.root_key)))

    def test_live_metadata_changes_cannot_bypass_model_schema(self):
        changes = [lambda m: m["metrics"].update(cost="sideways"),
                   lambda m: m.update(horizon=True),
                   lambda m: m.update(compiled_nodes=-1),
                   lambda m: m.update(total_nodes=0),
                   lambda m: m.update(states=m["states"] * 2),
                   lambda m: m.update(capacities={"work": -1})]
        for change in changes:
            runtime, planner = make(self.simple())
            plan = planner.solve()
            source = plan["sources"]["model"]
            meta = source["value"]
            change(meta)
            runtime.update({source["node_id"]: meta})
            with self.assertRaises(ValueError):
                planner.solve()
            before = runtime.snapshot_sha256
            with self.assertRaises(ValueError):
                planner.reweight({"mode": "weighted", "weights": {"cost": 1}})
            self.assertEqual(runtime.snapshot_sha256, before)

    def test_all_alternatives_survive_and_revoked_winner_is_replaced(self):
        _, planner = make(self.simple())
        first = planner.solve()
        self.assertEqual([a["action"] for a in value(first)["alternatives"]], ["a", "b"])
        changed = chance("done", 3)
        changed["enabled"] = False
        planner.update_action("a", changed)
        final = planner.solve()
        self.assertEqual(value(final)["selected"], "b")
        self.assertTrue(planner.audit_cold(final)["verified"])
        with self.assertRaises(ValueError):
            planner.validate_current(first)

    def test_unknown_action_preserves_incumbent_without_optimality(self):
        spec = self.simple().to_record()
        spec["actions"]["b"]["enabled"] = None
        _, planner = make(C.Program.from_record(spec))
        plan = planner.solve()
        self.assertEqual(value(plan)["status"], "partial")
        self.assertEqual(value(plan)["selected"], "a")
        self.assertTrue(plan["claim"]["feasible"])
        self.assertFalse(plan["claim"]["optimal_in_declared_model"])

    def test_no_known_feasible_policy_is_unknown_not_infeasible(self):
        spec = self.simple().to_record()
        spec["actions"]["a"]["enabled"] = None
        spec["actions"]["b"]["enabled"] = False
        _, planner = make(C.Program.from_record(spec))
        plan = planner.solve()
        self.assertEqual(value(plan)["status"], "unknown")
        self.assertFalse(plan["claim"]["infeasible_in_declared_model"])

    def test_all_known_ineligible_is_infeasible(self):
        spec = self.simple().to_record()
        for action in spec["actions"].values():
            action["enabled"] = False
        _, planner = make(C.Program.from_record(spec))
        self.assertTrue(planner.solve()["claim"]["infeasible_in_declared_model"])

    def test_horizon_cutoff_is_explicit_unknown(self):
        _, planner = make(self.simple())
        plan = planner.solve(steps=0)
        self.assertEqual(value(plan)["status"], "unknown")
        self.assertEqual(value(plan)["reasons"], ["undeclared_horizon_boundary"])

    def test_declared_horizon_value_defines_bounded_problem(self):
        _, planner = make(self.simple(boundary={"cost": 7}))
        plan = planner.solve(steps=0)
        self.assertEqual(value(plan)["metrics"], {"cost": 7})
        self.assertTrue(plan["claim"]["optimal_in_declared_model"])
        self.assertEqual(value(plan)["reasons"], ["declared_horizon_boundary"])
        self.assertFalse(plan["claim"]["unbounded_optimality"])

    def test_compile_cap_cannot_invent_a_terminal_state(self):
        _, planner = make(self.simple(), max_nodes=1)
        plan = planner.solve()
        self.assertEqual(value(plan)["status"], "unknown")
        self.assertEqual(plan["sources"]["model"]["value"]["compiled_nodes"], 1)
        self.assertTrue(all(a["branches"][0]["reason"] == "compilation_cap" for a in value(plan)["alternatives"]))

    def test_zero_compilation_cap(self):
        _, planner = make(self.simple(), max_nodes=0)
        self.assertEqual(value(planner.solve())["reasons"], ["compilation_cap"])

    def test_compile_cap_does_not_materialize_enormous_resource_product(self):
        _, planner = make(self.simple(capacities={"work": 10**30, "bytes": 10**30}), max_nodes=1)
        self.assertEqual(value(planner.solve())["status"], "unknown")

    def test_exact_rational_chance_value(self):
        states = {"s": {"terminal": None, "actions": ["a"]}, "done": {"terminal": {"cost": 0}, "actions": []}}
        actions = {"a": {"kind": "chance", "outcomes": [
            {"observation": "x", "next": "done", "probability": [1, 3], "metrics": {"cost": 1}},
            {"observation": "y", "next": "done", "probability": [2, 3], "metrics": {"cost": 2}}]}}
        _, planner = make(C.Program(states, actions, {"cost": "min"}, 1, "s"))
        self.assertEqual(value(planner.solve())["metrics"], {"cost": [5, 3]})

    def test_adversary_reports_one_attainable_vector(self):
        states = {"s": {"terminal": None, "actions": ["a"]}, "done": {"terminal": {}, "actions": []}}
        action = {"kind": "adversarial", "outcomes": [
            {"observation": "costly", "next": "done", "metrics": {"cost": 10, "risk": 0}},
            {"observation": "risky", "next": "done", "metrics": {"cost": 0, "risk": 8}}]}
        _, planner = make(C.Program(states, {"a": action}, {"cost": "min", "risk": "min"}, 1, "s",
                                   preference={"mode": "weighted", "weights": {"cost": 1, "risk": 1}}))
        plan = planner.solve()
        self.assertEqual(value(plan)["metrics"], {"cost": 10, "risk": 0})
        self.assertEqual(value(plan)["alternatives"][0]["adversarial_witness"], "costly")

    def test_maximize_direction_and_reweight(self):
        states = {"s": {"terminal": None, "actions": ["a", "b"]}, "done": {"terminal": {}, "actions": []}}
        actions = {name: {"kind": "chance", "outcomes": [{"observation": "done", "next": "done", "probability": 1,
            "metrics": {"cost": cost, "quality": quality}}]} for name, cost, quality in (("a", 2, 3), ("b", 5, 9))}
        _, planner = make(C.Program(states, actions, {"cost": "min", "quality": "max"}, 1, "s",
                                   preference={"mode": "weighted", "weights": {"cost": 1, "quality": 1}}))
        self.assertEqual(value(planner.solve())["selected"], "b")
        planner.reweight({"mode": "weighted", "weights": {"cost": 3, "quality": 1}})
        self.assertEqual(value(planner.solve())["selected"], "a")

    def test_lexicographic_order_and_ties_are_deterministic(self):
        spec = self.simple().to_record()
        spec["actions"]["b"] = chance("done", 3)
        spec["states"]["s"]["actions"] = ["b", "a"]
        _, planner = make(C.Program.from_record(spec))
        self.assertEqual(value(planner.solve())["selected"], "a")

    def test_path_budget_is_not_an_expected_budget(self):
        states = {"s": {"terminal": None, "actions": ["start"]},
                  "short": {"terminal": {}, "actions": []},
                  "long": {"terminal": None, "actions": ["finish"]},
                  "done": {"terminal": {}, "actions": []}}
        actions = {"start": {"kind": "chance", "consume": {"fuel": 1}, "outcomes": [
            {"observation": "short", "next": "short", "probability": [99, 100], "metrics": {}},
            {"observation": "long", "next": "long", "probability": [1, 100], "metrics": {}}]},
            "finish": chance("done", consume={"fuel": 2})}
        _, planner = make(C.Program(states, actions, {"cost": "min"}, 2, "s", capacities={"fuel": 2}))
        self.assertEqual(value(planner.solve())["status"], "infeasible")

    def test_zero_mass_unsafe_branch_is_excluded_under_exact_probability_premise(self):
        states = {"s": {"terminal": None, "actions": ["a"]}, "good": {"terminal": {}, "actions": []},
                  "bad": {"terminal": {}, "actions": [], "safe": False}}
        action = {"kind": "chance", "outcomes": [
            {"observation": "safe", "next": "good", "probability": 1, "metrics": {}},
            {"observation": "unsafe", "next": "bad", "probability": 0, "metrics": {}}]}
        _, planner = make(C.Program(states, {"a": action}, {"cost": "min"}, 1, "s"))
        self.assertEqual(value(planner.solve())["status"], "exact")
        action["outcomes"][0]["probability"] = [99, 100]
        action["outcomes"][1]["probability"] = [1, 100]
        planner.update_action("a", action)
        self.assertEqual(value(planner.solve())["status"], "infeasible")

    def test_incomplete_outcome_set_is_unknown(self):
        spec = self.simple().to_record()
        spec["actions"]["a"]["complete"] = False
        spec["actions"]["a"]["outcomes"][0]["probability"] = [1, 2]
        _, planner = make(C.Program.from_record(spec))
        plan = planner.solve()
        self.assertEqual(value(plan)["status"], "partial")
        self.assertEqual(value(plan)["selected"], "b")

    def test_equal_observations_with_different_next_states_must_be_lowered(self):
        spec = self.simple().to_record()
        spec["actions"]["a"]["outcomes"] *= 2
        for outcome in spec["actions"]["a"]["outcomes"]:
            outcome["probability"] = [1, 2]
        with self.assertRaisesRegex(ValueError, "indistinguishable"):
            C.Program.from_record(spec)


class IncrementalProgramTests(unittest.TestCase):
    def branching(self):
        states = {"root": {"terminal": None, "actions": ["go-left", "go-right"]},
                  "left": {"terminal": None, "actions": ["left-work"]},
                  "right": {"terminal": None, "actions": ["right-work"]},
                  "done": {"terminal": {}, "actions": []}}
        actions = {"go-left": chance("left"), "go-right": chance("right"),
                   "left-work": chance("done", 5), "right-work": chance("done", 3)}
        return C.Program(states, actions, {"cost": "min"}, 2, "root")

    def test_local_edit_repairs_only_dependent_policy_nodes(self):
        runtime, planner = make(self.branching())
        self.assertEqual(value(planner.solve())["selected"], "go-right")
        runtime.reset_stats()
        planner.update_action("left-work", chance("done", 1))
        plan = planner.solve()
        self.assertEqual(value(plan)["selected"], "go-left")
        calls = runtime.stats["by_node"]
        self.assertEqual(calls.get(planner.node_key("right", 1, {}), 0), 0)
        self.assertEqual(calls.get(planner.node_key("left", 1, {}), 0), 1)
        self.assertEqual(calls.get(planner.node_key("root", 2, {}), 0), 1)
        self.assertTrue(planner.audit_cold(plan)["verified"])

    def test_unrelated_update_and_branch_fork_reuse(self):
        runtime, planner = make(self.branching())
        old = planner.solve()
        runtime.reset_stats()
        runtime.update({"telemetry": 4})
        plan = planner.solve()
        self.assertEqual(value(old), value(plan))
        self.assertEqual(runtime.stats["evaluator_calls"], 0)
        original = runtime.snapshot_sha256
        diff = planner.counterfactual({planner.action_key("left-work"): chance("done", 1)})
        self.assertEqual(value(diff["base"])["selected"], "go-right")
        self.assertEqual(value(diff["alternative"])["selected"], "go-left")
        self.assertEqual(runtime.snapshot_sha256, original)

    def test_guards_track_unknown_retraction_and_revocation(self):
        spec = self.branching().to_record()
        spec["actions"]["right-work"]["guard"] = "permission/right"
        runtime, planner = make(C.Program.from_record(spec))
        self.assertEqual(value(planner.solve())["status"], "partial")
        runtime.update({"permission/right": True})
        self.assertEqual(value(planner.solve())["selected"], "go-right")
        runtime.update({"permission/right": False})
        self.assertEqual(value(planner.solve())["selected"], "go-left")
        runtime.update(remove=["permission/right"])
        self.assertEqual(value(planner.solve())["status"], "partial")

    def test_new_successor_needs_explicit_reconfiguration(self):
        _, planner = make(self.branching())
        with self.assertRaisesRegex(ValueError, "undeclared information state"):
            planner.update_action("left-work", chance("surprise", 1))

    def test_transition_to_existing_new_branch_discovers_dependencies(self):
        runtime, planner = make(self.branching())
        planner.solve()
        planner.update_action("go-left", chance("right", -1))
        plan = planner.solve()
        self.assertEqual(value(plan)["selected"], "go-left")
        self.assertEqual(value(plan)["metrics"], {"cost": 2})
        self.assertTrue(planner.audit_cold(plan)["verified"])

    def test_plan_rejects_mixed_cut(self):
        runtime, planner = make(self.branching())
        original = runtime.demand
        changed = []
        def interleaved(key):
            receipt = original(key)
            if key == planner.root_key and not changed:
                changed.append(True)
                runtime.update({"later": 1})
            return receipt
        runtime.demand = interleaved
        with self.assertRaises(R.RevisionConflict):
            planner.solve()

    def test_interpreter_pin_mismatch_refuses_cached_requalification(self):
        runtime, planner = make(self.branching())
        plan = planner.solve()
        meta = plan["sources"]["model"]["value"]
        meta["interpreter"]["source_sha256"] = "0" * 64
        runtime.update({"contingent/model": meta})
        with self.assertRaisesRegex(ValueError, "source pin"):
            planner.solve()

    def test_defensive_program_and_strict_json(self):
        program = self.branching()
        mutable = program.to_record()
        mutable["actions"]["left-work"]["outcomes"][0]["metrics"]["cost"] = -100
        _, planner = make(program)
        self.assertEqual(value(planner.solve())["selected"], "go-right")
        for bad in (True, 1.0, (1, 2)):
            raw = program.to_record()
            raw["actions"]["left-work"]["outcomes"][0]["metrics"]["cost"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                C.Program.from_record(raw)

    def test_namespace_collision_refused(self):
        runtime = R.Runtime({"contingent/foreign": 1}, {}, C.register(R.Registry()))
        with self.assertRaisesRegex(ValueError, "different owner"):
            C.Planner(runtime).configure(self.branching())

    def test_nested_planner_ownership_cannot_be_deleted_by_parent_reconfigure(self):
        for first, second in (("p", "p/nested"), ("p/nested", "p")):
            with self.subTest(first=first):
                runtime = R.Runtime({}, {}, C.register(R.Registry()))
                owner = C.Planner(runtime, first)
                owner.configure(self.branching())
                before = runtime.snapshot_sha256
                with self.assertRaisesRegex(ValueError, "overlap"):
                    C.Planner(runtime, second).configure(self.branching())
                self.assertEqual(runtime.snapshot_sha256, before)
                self.assertEqual(value(owner.solve())["status"], "exact")
                owner.configure(self.branching())  # Same-owner reconfiguration remains valid.
                self.assertEqual(value(owner.solve())["status"], "exact")
        runtime = R.Runtime({}, {}, C.register(R.Registry()))
        for namespace in ("p/left", "p/right", "prefix"):
            C.Planner(runtime, namespace).configure(self.branching())
        for namespace in ("p/left", "p/right", "prefix"):
            self.assertEqual(value(C.Planner(runtime, namespace).solve())["status"], "exact")

    def test_reconfigure_can_expand_state_domain(self):
        runtime, planner = make(self.branching(), max_nodes=1)
        self.assertEqual(value(planner.solve())["status"], "unknown")
        planner.configure(self.branching(), max_nodes=1000)
        self.assertEqual(value(planner.solve())["status"], "exact")
        self.assertTrue(planner.audit_cold(planner.solve())["verified"])

    def test_cached_node_value_cannot_be_substituted_as_an_input(self):
        runtime, planner = make(self.branching())
        old = planner.solve()
        target = planner.node_key("right", 1, {})
        runtime.update({target: old["nodes"][target]["value"]}, remove_definitions=[target])
        with self.assertRaisesRegex(ValueError, "replaced"):
            planner.solve()

    def test_policy_root_cannot_be_substituted_as_an_input(self):
        runtime, planner = make(self.branching())
        old = planner.solve()
        runtime.update({planner.root_key: value(old)}, remove_definitions=[planner.root_key])
        with self.assertRaisesRegex(ValueError, "declared interpreter"):
            planner.solve()


class BeliefAndInformationTests(unittest.TestCase):
    def test_measurement_value_comes_from_contingent_future_actions(self):
        expansion = lower()
        _, planner = make(expansion.program)
        plan = planner.solve()
        self.assertTrue(value(plan)["selected"].endswith("/inspect"))
        self.assertEqual(value(plan)["metrics"], {"cost": 1})
        direct = [a["metrics"]["cost"] for a in value(plan)["alternatives"] if "/choose-" in a["action"]]
        self.assertEqual(direct, [5, 5])
        branches = next(a for a in value(plan)["alternatives"] if a["action"] == value(plan)["selected"])["branches"]
        choices = {b["observation"]: plan["nodes"][b["node"]]["value"]["selected"].split("/")[-1] for b in branches}
        self.assertEqual(choices, {"bad": "choose-bad", "good": "choose-good"})
        self.assertTrue(planner.audit_cold(plan)["verified"])

    def test_indistinguishable_observations_prevent_clairvoyance(self):
        expansion = lower(information_model(reveal=False))
        _, planner = make(expansion.program)
        plan = planner.solve()
        self.assertFalse(value(plan)["selected"].endswith("/inspect"))
        self.assertEqual(value(plan)["metrics"], {"cost": 5})
        inspect = next(a for a in value(plan)["alternatives"] if a["action"].endswith("/inspect"))
        self.assertEqual(inspect["metrics"], {"cost": 6})
        self.assertEqual(len(inspect["branches"]), 1)
        posterior = expansion.beliefs[inspect["branches"][0]["next"]]
        self.assertEqual(posterior, {"bad": [1, 2], "good": [1, 2]})

    def test_noisy_measurement_has_exact_bayesian_value(self):
        expansion = lower(information_model(noise=[3, 4]))
        _, planner = make(expansion.program)
        plan = planner.solve()
        self.assertTrue(value(plan)["selected"].endswith("/inspect"))
        self.assertEqual(value(plan)["metrics"], {"cost": [7, 2]})
        self.assertIn({"bad": [1, 4], "good": [3, 4]}, expansion.beliefs.values())

    def test_hidden_state_specific_action_is_not_eligible_at_mixed_belief(self):
        model = information_model()
        model["actions"]["magic"] = {"transitions": {"unseen-good": [{"next": "done", "observation": "finished",
            "probability": 1, "metrics": {"cost": -100}}]}}
        expansion = lower(model)
        _, planner = make(expansion.program)
        plan = planner.solve()
        self.assertFalse(any(a["action"].endswith("/magic") for a in value(plan)["alternatives"]))
        self.assertEqual(value(plan)["metrics"], {"cost": 1})

    def test_unobserved_bad_safety_state_cannot_be_averaged_away(self):
        model = information_model(reveal=False)
        model["states"]["bad"]["safe"] = False
        _, planner = make(lower(model).program)
        plan = planner.solve()
        inspect = next(a for a in value(plan)["alternatives"] if a["action"].endswith("/inspect"))
        self.assertEqual(inspect["status"], "infeasible")
        self.assertEqual(value(plan)["metrics"], {"cost": 5})

    def test_insufficient_path_budget_rejects_measure_then_act(self):
        _, planner = make(lower(capacities={"tokens": 1}).program)
        plan = planner.solve()
        self.assertEqual(value(plan)["metrics"], {"cost": 5})
        inspect = next(a for a in value(plan)["alternatives"] if a["action"].endswith("/inspect"))
        self.assertEqual(inspect["status"], "infeasible")

    def test_belief_cap_preserves_unknown_and_safe_incumbent(self):
        expansion = lower(max_beliefs=2)
        self.assertGreater(expansion.omitted_beliefs, 0)
        _, planner = make(expansion.program)
        plan = planner.solve()
        self.assertEqual(value(plan)["status"], "partial")
        self.assertEqual(value(plan)["metrics"], {"cost": 5})
        self.assertFalse(plan["claim"]["optimal_in_declared_model"])

    def test_beliefs_are_plain_recheckable_program_inputs(self):
        expansion = lower()
        restored = C.Program.from_record(expansion.program.to_record())
        _, first = make(expansion.program)
        _, second = make(restored)
        self.assertEqual(first.solve(), second.solve())

    def test_short_horizon_does_not_certify_myopic_winner(self):
        _, planner = make(lower(horizon=1).program)
        plan = planner.solve()
        self.assertEqual(value(plan)["status"], "partial")
        self.assertEqual(value(plan)["metrics"], {"cost": 5})

    def test_smaller_belief_cap_cannot_turn_unsafe_terminal_into_safe_boundary(self):
        model = {"states": {"s": {"terminal": None, "safe": True}, "bad": {"terminal": {}, "safe": False}},
                 "actions": {"go": {"transitions": {"s": [{"next": "bad", "observation": "arrived",
                    "probability": 1, "metrics": {}}]}}}, "initial": {"s": 1}}
        results = []
        for cap in (1, 10):
            expansion = C.lower_beliefs(model, metrics={"cost": "min"}, horizon=1, boundary={}, max_beliefs=cap)
            _, planner = make(expansion.program)
            results.append(planner.solve())
        self.assertEqual(value(results[0])["status"], "unknown")
        self.assertEqual(value(results[1])["status"], "infeasible")
        for plan in results:
            self.assertFalse(plan["claim"]["feasible"])
            self.assertFalse(plan["claim"]["optimal_in_declared_model"])

    def test_smaller_belief_cap_cannot_erase_actual_terminal_cost_at_boundary(self):
        model = {"states": {"s": {"terminal": None, "safe": True}, "done": {"terminal": {"cost": 17}, "safe": True}},
                 "actions": {"go": {"transitions": {"s": [{"next": "done", "observation": "arrived",
                    "probability": 1, "metrics": {}}]}}}, "initial": {"s": 1}}
        results = []
        for cap in (1, 10):
            expansion = C.lower_beliefs(model, metrics={"cost": "min"}, horizon=1, boundary={}, max_beliefs=cap)
            _, planner = make(expansion.program)
            results.append(planner.solve())
        self.assertEqual(value(results[0])["status"], "unknown")
        self.assertFalse(results[0]["claim"]["optimal_in_declared_model"])
        self.assertEqual(value(results[1])["metrics"], {"cost": 17})

    def test_capped_mixed_hidden_support_stays_unknown_at_boundary(self):
        model = {"states": {"s": {"terminal": None, "safe": True}, "a": {"terminal": {}, "safe": True},
                            "b": {"terminal": {}, "safe": False}},
                 "actions": {"go": {"transitions": {"s": [
                     {"next": "a", "observation": "same", "probability": [1, 2], "metrics": {}},
                     {"next": "b", "observation": "same", "probability": [1, 2], "metrics": {}}]}}},
                 "initial": {"s": 1}}
        small = C.lower_beliefs(model, metrics={"cost": "min"}, horizon=1, boundary={}, max_beliefs=1)
        _, planner = make(small.program)
        self.assertEqual(value(planner.solve())["status"], "unknown")
        large = C.lower_beliefs(model, metrics={"cost": "min"}, horizon=1, boundary={}, max_beliefs=10)
        _, planner = make(large.program)
        self.assertEqual(value(planner.solve())["status"], "infeasible")
        # If the same observation also conflates active and terminated states,
        # a complete lowering refuses the invalid observation model. A cap may
        # expose UNKNOWN earlier; it must never turn that ambiguity into success.
        model["states"]["b"]["terminal"] = None
        small = C.lower_beliefs(model, metrics={"cost": "min"}, horizon=1, boundary={}, max_beliefs=1)
        _, planner = make(small.program)
        self.assertEqual(value(planner.solve())["status"], "unknown")
        with self.assertRaisesRegex(ValueError, "conflates"):
            C.lower_beliefs(model, metrics={"cost": "min"}, horizon=1, boundary={}, max_beliefs=10)


def exhaustive_tree_values(states, actions, state, steps, fuel):
    """Independent oracle enumerates every contingent policy tree, not Bellman minima."""
    if states[state]["terminal"] is not None:
        return [Fraction(states[state]["terminal"].get("cost", 0))]
    if steps == 0:
        return [Fraction(0)]  # This generated family explicitly declares boundary zero.
    result = []
    for action_id in states[state]["actions"]:
        action = actions[action_id]
        amount = action.get("consume", {}).get("fuel", 0)
        if amount > fuel:
            continue
        active = [o for o in action["outcomes"] if action["kind"] == "adversarial" or C.rational(o["probability"]) > 0]
        possibilities = [exhaustive_tree_values(states, actions, o["next"], steps - 1, fuel - amount) for o in active]
        for contingent_combination in itertools.product(*possibilities):
            branch_values = [Fraction(o["metrics"]["cost"]) + continuation
                             for o, continuation in zip(active, contingent_combination)]
            if action["kind"] == "adversarial":
                result.append(max(branch_values))
            else:
                result.append(sum((C.rational(o["probability"]) * cost for o, cost in zip(active, branch_values)), Fraction(0)))
    return result


class ExhaustiveTreeOracle(unittest.TestCase):
    def test_360_generated_models_and_repairs_against_full_policy_tree_enumeration(self):
        rng = random.Random(29817)
        comparisons = 0
        for model_number in range(120):
            states = {s: {"terminal": None, "actions": [s + "-a", s + "-b"]} for s in ("x", "y", "z")}
            states["done"] = {"terminal": {"cost": 0}, "actions": []}
            actions = {}
            for state in ("x", "y", "z"):
                for action_id in states[state]["actions"]:
                    kind = rng.choice(("chance", "adversarial"))
                    outcomes = [{"observation": "o" + str(i), "next": rng.choice(list(states)),
                                 "metrics": {"cost": rng.randrange(-3, 9)}} for i in range(2)]
                    if kind == "chance":
                        p = rng.randrange(1, 4)
                        outcomes[0]["probability"], outcomes[1]["probability"] = [p, 4], [4 - p, 4]
                    actions[action_id] = {"kind": kind, "consume": {"fuel": rng.randrange(2)}, "outcomes": outcomes}
            horizon = 2 + model_number % 2
            program = C.Program(states, actions, {"cost": "min"}, horizon, "x", capacities={"fuel": 2}, boundary={"cost": 0})
            _, planner = make(program)
            for edit in range(3):
                if edit:
                    target = rng.choice(list(actions))
                    actions[target]["outcomes"][rng.randrange(2)]["metrics"]["cost"] = rng.randrange(-5, 11)
                    planner.update_action(target, actions[target])
                expected = exhaustive_tree_values(states, actions, "x", horizon, 2)
                plan = planner.solve()
                if expected:
                    self.assertEqual(value(plan)["status"], "exact")
                    self.assertEqual(C.rational(value(plan)["metrics"]["cost"]), min(expected), (model_number, edit))
                else:
                    self.assertEqual(value(plan)["status"], "infeasible")
                if model_number % 20 == 0:
                    self.assertTrue(planner.audit_cold(plan)["verified"])
                comparisons += 1
        self.assertEqual(comparisons, 360)


if __name__ == "__main__":
    unittest.main()
