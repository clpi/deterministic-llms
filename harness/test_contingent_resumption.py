"""Reachable compilation, retained contingent trees and observed settlement.

The finite frontier still restarts its capped Cartesian enumeration. These
controls establish the narrower guarantee: unchanged feasible witnesses survive
budget changes, remain executable, and are reinterpreted after model revisions.
"""
from pathlib import Path
import tempfile
import unittest

import contingent_frontier as F
import contingent_policy as C
import incremental_journal as J
import incremental_runtime as R


def registry():
    return F.register(C.register(R.Registry()))


def action(target, metrics=None, *, consume=None, actual=None, guard=None):
    outcome = {"observation": "ok", "next": target, "probability": 1,
               "metrics": {} if metrics is None else metrics}
    if actual is not None:
        outcome["actual_consume"] = actual
    return {"kind": "chance", "consume": {} if consume is None else consume,
            "guard": guard, "outcomes": [outcome]}


def make(program, *, max_nodes=10000, combinations=100, facts=None, namespace="counter"):
    runtime = R.Runtime({} if facts is None else facts, {}, registry())
    planner = C.Planner(runtime, namespace)
    planner.configure(program, max_nodes=max_nodes)
    frontier = F.Frontier(planner)
    frontier.attach(max_combinations=combinations, max_envelope_points=100)
    return runtime, planner, frontier


def root(plan):
    return plan["root"]["value"]


def cap_counterexample(*, guard=None):
    states = {"start": {"terminal": None, "actions": ["probe"]},
              "child": {"terminal": None, "actions": ["a", "b", "z0"]},
              "done": {"terminal": {}, "actions": []}}
    actions = {"probe": {"kind": "chance", "outcomes": [
        {"observation": "x", "next": "child", "probability": [1, 2], "metrics": {}},
        {"observation": "y", "next": "child", "probability": [1, 2], "metrics": {}}]},
        "a": action("done", {"cost": 0, "error": 100}, guard=guard),
        "b": action("done", {"cost": 100, "error": 0}),
        "z0": action("done", {"cost": 50, "error": 50})}
    return C.Program(states, actions, {"cost": "min", "error": "min"}, 2, "start",
                     preference={"mode": "weighted", "weights": {"cost": 1}})


def settlement_program(*, actual=True, kind="chance"):
    outcomes = [
        {"observation": "easy", "next": "easy", "metrics": {"cost": 2}},
        {"observation": "hard", "next": "done", "metrics": {"cost": 8}},
    ]
    if kind == "chance":
        for outcome in outcomes:
            outcome["probability"] = [1, 2]
    if actual:
        outcomes[0]["actual_consume"] = {"calls": 2}
        outcomes[1]["actual_consume"] = {"calls": 8}
    return C.Program(
        {"start": {"terminal": None, "actions": ["inspect"]},
         "easy": {"terminal": None, "actions": ["follow"]},
         "done": {"terminal": {}, "actions": []}},
        {"inspect": {"kind": kind, "consume": {"calls": 8}, "outcomes": outcomes},
         "follow": action("done", {"cost": 8}, consume={"calls": 8})},
        {"cost": "min"}, 2, "start", capacities={"calls": 10})


class ReachableCompilation(unittest.TestCase):
    def tiny(self):
        return C.Program(
            {"start": {"terminal": None, "actions": ["finish"]},
             "done": {"terminal": {}, "actions": []}},
            {"finish": action("done", {"cost": 1}, consume={"calls": 1})},
            {"cost": "min"}, 1, "start", capacities={"calls": 1000000})

    def test_two_reachable_states_do_not_require_million_resource_product(self):
        _, planner, frontier = make(self.tiny(), max_nodes=16)
        for plan in (planner.solve(), frontier.solve()):
            self.assertEqual(root(plan)["metrics"], {"cost": 1})
            self.assertTrue(plan["claim"]["optimal_in_declared_model"])
            self.assertEqual(len(plan["nodes"]), 2)
            meta = plan["sources"]["model"]["value"]
            self.assertEqual(meta["total_nodes"], 4000004)
            self.assertEqual(meta["compiled_nodes"], 2)
            self.assertEqual(meta["compilation"]["strategy"], "reachable-from-query")
        self.assertTrue(planner.audit_cold(planner.solve())["verified"])
        self.assertTrue(frontier.audit_cold(frontier.solve())["verified"])

    def test_cap_exactness_follows_reachable_closure_not_inventory_count(self):
        for cap, expected in ((0, "unknown"), (1, "unknown"), (2, "exact")):
            _, planner, frontier = make(self.tiny(), max_nodes=cap)
            for plan in (planner.solve(), frontier.solve()):
                self.assertEqual(root(plan)["status"], expected)
                self.assertEqual(plan["claim"]["optimal_in_declared_model"], cap == 2)

    def test_new_query_and_transition_compile_their_actual_successors(self):
        spec = self.tiny().to_record()
        spec["states"]["other"] = {"terminal": {"cost": 7}, "actions": []}
        _, planner, frontier = make(C.Program.from_record(spec), max_nodes=16)
        self.assertEqual(root(frontier.solve())["metrics"], {"cost": 1})
        planner.update_action("finish", action("other", {"cost": 2}, consume={"calls": 3}))
        self.assertEqual(root(planner.solve())["metrics"], {"cost": 9})
        changed = frontier.solve()
        self.assertEqual(root(changed)["metrics"], {"cost": 9})
        self.assertIn(frontier.node_key("other", 0, {"calls": 999997}), changed["nodes"])
        self.assertTrue(frontier.audit_cold(changed)["verified"])
        terminal = frontier.solve("done", steps=0, resources={"calls": 10})
        self.assertEqual(root(terminal)["metrics"], {"cost": 0})
        self.assertEqual(len(terminal["nodes"]), 1)
        self.assertTrue(frontier.audit_cold(terminal)["verified"])


class ObservedConsumption(unittest.TestCase):
    def test_reservation_is_settled_before_observation_specific_continuation(self):
        _, planner, frontier = make(settlement_program(), max_nodes=16)
        scalar, plan = planner.solve(), frontier.solve()
        self.assertEqual(root(scalar)["metrics"], {"cost": 9})
        self.assertEqual(root(plan)["metrics"], {"cost": 9})
        self.assertTrue(scalar["claim"]["optimal_in_declared_model"])
        self.assertTrue(plan["claim"]["optimal_in_declared_model"])
        continuation = frontier.continuation(plan, "easy")
        self.assertEqual(continuation["policy"]["resources"], {"calls": 8})
        self.assertEqual(continuation["policy"]["action"], "follow")
        self.assertEqual(frontier.continuation(plan, "hard")["policy"]["resources"], {"calls": 2})
        self.assertTrue(planner.audit_cold(scalar)["verified"])
        self.assertTrue(frontier.audit_cold(plan)["verified"])

    def test_adversarial_paths_settle_individually_and_use_actual_worst_branch(self):
        _, planner, frontier = make(settlement_program(kind="adversarial"), max_nodes=16)
        self.assertEqual(root(planner.solve())["metrics"], {"cost": 10})
        plan = frontier.solve()
        self.assertEqual(root(plan)["metrics"], {"cost": 10})
        self.assertTrue(frontier.audit_cold(plan)["verified"])

    def test_small_actual_cost_does_not_waive_upfront_reservation(self):
        _, planner, frontier = make(settlement_program())
        for plan in (planner.solve(resources={"calls": 7}), frontier.solve()):
            self.assertEqual(root(plan)["status"], "infeasible")
            self.assertFalse(plan["claim"]["feasible"])

    def test_absent_actual_consumption_preserves_fixed_consumption(self):
        _, planner, frontier = make(settlement_program(actual=False))
        for plan in (planner.solve(), frontier.solve()):
            self.assertEqual(root(plan)["status"], "infeasible")
            self.assertFalse(plan["claim"]["feasible"])
        record = settlement_program(actual=False).to_record()
        self.assertNotIn("actual_consume", record["actions"]["inspect"]["outcomes"][0])
        self.assertEqual(record, C.Program.from_record(record).to_record())

    def test_invalid_settlement_is_rejected_without_mutating_model(self):
        runtime, planner, _ = make(settlement_program())
        for actual in ({"calls": 9}, {"calls": -1}, {"calls": True}, {"other": 0}, None):
            before = runtime.snapshot_sha256
            record = settlement_program().to_record()["actions"]["inspect"]
            record["outcomes"][0]["actual_consume"] = actual
            with self.assertRaises(ValueError):
                planner.update_action("inspect", record)
            self.assertEqual(runtime.snapshot_sha256, before)


class RetainedConcreteTrees(unittest.TestCase):
    def test_cap_two_to_three_never_loses_better_known_policy(self):
        _, _, frontier = make(cap_counterexample(), combinations=2)
        first = frontier.solve()
        self.assertEqual(root(first)["metrics"], {"cost": 0, "error": 100})
        frontier.attach(max_combinations=3, max_envelope_points=100)
        later = frontier.solve()
        self.assertEqual(root(later)["metrics"], {"cost": 0, "error": 100})
        self.assertEqual(root(later)["status"], "partial")
        self.assertFalse(later["claim"]["frontier_complete"])
        self.assertFalse(later["frontier"]["value"]["retention"]["enumeration_resumed"])
        self.assertGreater(later["frontier"]["value"]["retention"]["revalidated"], 0)
        self.assertEqual(frontier.continuation(later, "x")["policy"]["action"], "a")
        self.assertTrue(frontier.audit_cold(later)["verified"])

    def test_zero_new_enumeration_can_keep_a_previously_complete_witness(self):
        _, _, frontier = make(cap_counterexample(), combinations=2)
        frontier.solve()
        frontier.attach(max_combinations=0, max_envelope_points=100)
        plan = frontier.solve()
        self.assertEqual(root(plan)["metrics"], {"cost": 0, "error": 100})
        self.assertEqual(root(plan)["status"], "partial")
        self.assertEqual(plan["frontier"]["value"]["work"]["policy_combinations"], 0)
        self.assertGreater(plan["frontier"]["value"]["work"]["retained_policy_combinations"], 0)
        self.assertTrue(frontier.audit_cold(plan)["verified"])

    def test_changed_metrics_recompute_retained_tree_and_keep_dominated_child_witness(self):
        _, planner, frontier = make(cap_counterexample(), combinations=2)
        frontier.attach(max_combinations=0, max_envelope_points=100)
        planner.update_action("a", action("done", {"cost": 200, "error": 100}))
        plan = frontier.solve()
        # Both a/a and a/b were concrete trees at the earlier cap. Revaluation
        # keeps the better surviving mixed tree (a/b), with no fresh products.
        self.assertEqual(root(plan)["metrics"], {"cost": 150, "error": 50})
        child = frontier.continuation(plan, "x")
        self.assertEqual(child["policy"]["action"], "a")
        self.assertEqual(child["policy"]["envelope"][0]["metrics"], {"cost": 200, "error": 100})
        current_frontier = plan["nodes"][child["node"]]["value"]["policies"]
        self.assertNotIn(child["policy"]["id"], [p["id"] for p in current_frontier])
        self.assertTrue(frontier.audit_cold(plan)["verified"])

    def test_revocation_and_unknown_coverage_withdraw_retained_feasibility(self):
        runtime, planner, frontier = make(cap_counterexample(guard="allow"), combinations=2, facts={"allow": True})
        frontier.attach(max_combinations=0, max_envelope_points=100)
        runtime.update({"allow": False})
        rejected = frontier.solve()
        self.assertEqual(root(rejected)["status"], "unknown")
        self.assertFalse(rejected["claim"]["feasible"])
        runtime.update({"allow": True})
        self.assertEqual(root(frontier.solve())["metrics"]["cost"], 0)
        probe = cap_counterexample(guard="allow").to_record()["actions"]["probe"]
        probe["complete"] = False
        planner.update_action("probe", probe)
        unknown = frontier.solve()
        self.assertFalse(unknown["claim"]["feasible"])
        self.assertEqual(root(unknown)["status"], "unknown")
        probe["complete"] = True
        planner.update_action("probe", probe)
        self.assertEqual(root(frontier.solve())["metrics"]["cost"], 0)

    def test_changed_observation_probabilities_are_not_old_cached_payoffs(self):
        states = {"s": {"terminal": None, "actions": ["inspect"]},
                  "left": {"terminal": {"cost": 2}, "actions": []},
                  "right": {"terminal": {"cost": 10}, "actions": []}}
        actions = {"inspect": {"kind": "chance", "outcomes": [
            {"observation": "left", "next": "left", "probability": [1, 2], "metrics": {}},
            {"observation": "right", "next": "right", "probability": [1, 2], "metrics": {}}]}}
        program = C.Program(states, actions, {"cost": "min"}, 1, "s")
        _, planner, frontier = make(program)
        self.assertEqual(root(frontier.solve())["metrics"], {"cost": 6})
        frontier.attach(max_combinations=0, max_envelope_points=100)
        changed = program.to_record()["actions"]["inspect"]
        changed["outcomes"][0]["probability"] = [1, 4]
        changed["outcomes"][1]["probability"] = [3, 4]
        planner.update_action("inspect", changed)
        plan = frontier.solve()
        self.assertEqual(root(plan)["metrics"], {"cost": 8})
        self.assertEqual(root(plan)["status"], "partial")
        self.assertTrue(frontier.audit_cold(plan)["verified"])
        changed["outcomes"][0]["observation"] = "new-observation"
        planner.update_action("inspect", changed)
        self.assertFalse(frontier.solve()["claim"]["feasible"])

    def test_journal_retention_survives_restart_and_cap_change(self):
        runtime, _, frontier = make(cap_counterexample(), combinations=2)
        plan = frontier.solve()
        before = runtime.snapshot_sha256
        updates = frontier.retention_updates(plan)
        self.assertEqual(runtime.snapshot_sha256, before)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "search.sqlite"
            journal = J.Journal(path, registry())
            journal.create("main", "genesis", runtime)
            journal.commit("main", "retain", expected_head="genesis", updates=updates)
            restored = J.Journal(path, registry()).checkout("main")
            settings = restored.export()["facts"][F._key("counter", "settings")]
            settings["max_combinations"] = 3
            journal.commit("main", "more-work", expected_head="retain",
                           updates={F._key("counter", "settings"): settings})
            replayed = J.Journal(path, registry()).replay("main")
            view = F.Frontier(C.Planner(replayed, "counter"))
            current = view.solve()
            self.assertEqual(root(current)["metrics"], {"cost": 0, "error": 100})
            self.assertTrue(view.audit_cold(current)["verified"])
            self.assertEqual(view.continuation(current, "y")["policy"]["action"], "a")

    def test_tampered_retained_tree_and_stale_checkpoint_are_rejected(self):
        runtime, _, frontier = make(cap_counterexample(), combinations=2)
        plan = frontier.solve()
        updates = frontier.retention_updates(plan)
        key = next(k for k, record in updates.items()
                   if any(p["state"] == "start" for p in record["policies"].values()))
        record = updates[key]
        next(iter(record["policies"].values()))["continuations"][0]["metrics"]["cost"] = -999
        runtime.update({key: record})
        with self.assertRaisesRegex(ValueError, "identity"):
            frontier.solve()
        with self.assertRaises(ValueError):
            frontier.checkpoint(plan)

    def test_retained_query_cannot_escape_changed_resource_inventory(self):
        _, _, frontier = make(settlement_program())
        frontier.checkpoint()
        current = frontier.solve(resources={"calls": 7})
        self.assertEqual(root(current)["status"], "infeasible")
        self.assertFalse(current["claim"]["feasible"])
        self.assertTrue(frontier.audit_cold(current)["verified"])

    def test_unrelated_revision_reuses_retained_policy_computations(self):
        runtime, _, frontier = make(cap_counterexample(), combinations=2)
        frontier.attach(max_combinations=3, max_envelope_points=100)
        first = frontier.solve()
        runtime.reset_stats()
        runtime.update({"telemetry": 1})
        second = frontier.solve()
        self.assertEqual(root(first), root(second))
        self.assertEqual(runtime.stats["evaluator_calls"], 0)
        self.assertEqual(runtime.stats["operator_work"], {})


if __name__ == "__main__":
    unittest.main()
