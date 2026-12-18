"""Cross-PR controls for reachable planning and observed, recorded execution."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import contingent_frontier as F
import contingent_policy as C
import context_compiler as X
import incremental_runtime as R
from incremental_journal import Conflict, Journal
import joint_decision as J
import live_decision as D
import live_generation as G
from reactive_execution import Actuator
from reactive_examples import commit_edit
from test_contingent_resumption import cap_counterexample, action, make as make_frontier
import test_joint_decision as joint_tests
from test_live_decision import fixture


class ReachableJointTests(unittest.TestCase):
    def test_absent_snapshot_evidence_is_none_but_evaluator_errors_propagate(self):
        registry = R.Registry().register("broken", "1", lambda reader, params: (_ for _ in ()).throw(KeyError("internal")))
        runtime = R.Runtime({}, {"broken": R.Definition("broken", "1", {})}, registry)
        reader = J._SnapshotReader(runtime)
        self.assertIsNone(reader.evidence("absent"))
        with self.assertRaisesRegex(KeyError, "internal"):
            reader.evidence("broken")

    def test_missing_context_computation_is_contract_error(self):
        helper = joint_tests.JointTests()
        runtime, compiler, frontiers, _ = helper.make()
        key = compiler.namespace + "/policy/evaluation/" + X._part("a")
        runtime.update(remove_definitions=[key])
        with self.assertRaisesRegex(R.ContractError, "context layout was replaced"):
            J.context_model_binding(compiler, "a", frontiers["a"])

    def test_structural_edit_prepares_new_reachable_joint_successor_and_replays(self):
        program = C.Program(
            {"start": {"terminal": None, "actions": ["inspect"]},
             "later": {"terminal": None, "actions": ["finish"]},
             "done": {"terminal": {}, "actions": []}},
            {"inspect": action("done", {"cost": 3}), "finish": action("done", {"cost": 7})},
            {"cost": "min"}, 2, "start")
        helper = joint_tests.JointTests()
        runtime, compiler, frontiers, joint = helper.make(programs={"packet": program})
        first = joint.solve()
        self.assertTrue(first["claim"]["complete"])
        frontier = frontiers["packet"]
        new_key = frontier.node_key("later", 1, {})
        self.assertNotIn(new_key, runtime.export()["definitions"])
        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(Path(directory) / "joint.sqlite", runtime._registry)
            journal.create("live", "genesis", runtime)
            def edit(current):
                planner = C.Planner(current, frontier.namespace)
                planner.update_action("inspect", action("later", {"cost": 3}))
                current.update({"binding/packet": J.context_model_binding(
                    X.Compiler(current, "fixture"), "packet", F.Frontier(planner))})
                J.Joint(current, joint.namespace).prepare()
            commit_edit(journal, "live", "new-successor", edit)
            live = journal.checkout("live")
            later = J.Joint(live, joint.namespace).solve()
            self.assertIn(new_key, live.export()["definitions"])
            self.assertTrue(later["claim"]["complete"])
            self.assertEqual(later["root"]["value"]["metrics"]["cost"], 10)
            self.assertEqual(later, J.Joint(journal.replay("live"), joint.namespace).solve())
            self.assertTrue(J.Joint(live, joint.namespace).audit_cold(later)["verified"])

    def test_retained_original_child_survives_cap_and_dominance_change(self):
        _, planner, frontier = make_frontier(cap_counterexample(), combinations=2)
        frontier.attach(max_combinations=0)
        planner.update_action("a", action("done", {"cost": 200, "error": 100}))
        plan = frontier.solve()
        witness = {"source": {"namespace": frontier.namespace,
            "node": plan["root"]["value"]["frontier_node"], "policy": plan["root"]["value"]["selected_policy"]}}
        contract = {"chosen": witness, "nodes": plan["nodes"]}
        child = D._cursor(contract, ["x"])
        self.assertEqual(child["policy"]["action"], "a")
        self.assertNotIn(child["policy"]["id"],
                         [p["id"] for p in plan["nodes"][child["node"]]["value"]["policies"]])
        self.assertIn(child["policy"]["id"],
                      [p["id"] for p in plan["nodes"][child["node"]]["value"]["retained_policies"]])
        self.assertFalse(plan["claim"]["frontier_complete"])
        self.assertTrue(frontier.audit_cold(plan)["verified"])


class ObservedResourceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.registry, runtime, joint, _, self.lm = fixture(continuation=True)
        states = {"start": {"terminal": None, "actions": ["inspect"]},
                  "branch": {"terminal": None, "actions": ["follow"]},
                  "done": {"terminal": {}, "actions": []}}
        actions = {
            "inspect": {"kind": "chance", "consume": {"budget": 8, "calls": 1}, "outcomes": [
                {"observation": "rare", "next": "branch", "probability": [1, 2], "metrics": {},
                 "actual_consume": {"budget": 2, "calls": 1}},
                {"observation": "done", "next": "done", "probability": [1, 2], "metrics": {},
                 "actual_consume": {"budget": 8, "calls": 1}}]},
            "follow": {"kind": "chance", "consume": {"budget": 8, "calls": 1}, "outcomes": [
                {"observation": "completion", "next": "done", "probability": 1, "metrics": {}}]}}
        planner = C.Planner(runtime, "recorded-policy")
        planner.configure(C.Program(states, actions, {"cost": "min", "loss": "min"}, 2, "start",
                                    capacities={"budget": 10, "calls": 2}))
        frontier = F.Frontier(planner)
        frontier.attach()
        runtime.update({"context-model": J.context_model_binding(X.Compiler(runtime, "recorded-context"), "packet", frontier)})
        self.routes = {name: "variable-route/" + name for name in actions}
        packet = joint.solve()["frontier"]["value"]["policies"][0]["context"]
        runtime.update({key: G.route_contract(name, runtime.demand(planner.action_key(name)).value,
            model=self.lm.inputs, tokenizer=packet["tokenizer"], max_new=4)
            for name, key in self.routes.items()})
        self.journal = Journal(Path(self.directory.name) / "observed.sqlite", self.registry)
        self.journal.create("live", "genesis", runtime)
        self.actuator = Actuator(self.journal, "live")
        self.actuator.configure("capacity", {"generated_tokens": 16, "work": 10, "calls": 2})
        self.session = D.Session(self.journal, "live")

    def tearDown(self):
        self.directory.cleanup()

    def plan(self):
        return J.Joint(self.journal.checkout("live"), "recorded-joint").solve()

    def admit(self, bindings=None, **kwargs):
        return self.session.admit("choose", "choice", "recorded-joint", self.plan(),
            routes=self.routes, guards=["execute-permitted"],
            resource_bindings={"budget": "work", "calls": "calls"} if bindings is None else bindings, **kwargs)

    def claim(self, suffix=""):
        prepared = self.session.prepare("prepare" + suffix, "choice", lm=self.lm)
        return prepared, self.session.claim("claim" + suffix, "choice", worker="fixture")

    def settle(self, claim, *, event="settle", outcome="rare", work=2):
        return self.session.settle(event, "choice", intent_id=claim["intent_id"], worker="fixture", fence=claim["fence"],
            status="completed", observation={"tokens": [42]}, actual={"generated_tokens": 1, "work": work, "calls": 1},
            outcome=outcome, model=self.lm.inputs)

    def test_bindings_are_explicit_injective_and_name_current_resource_dimensions(self):
        for bindings in ({}, {"budget": "work", "calls": "work"}, {"absent": "work"}, {"budget": "absent"}):
            with self.subTest(bindings=bindings):
                head = self.journal.head("live")
                with self.assertRaises(R.ContractError):
                    self.admit(bindings=bindings)
                self.assertEqual(head, self.journal.head("live"))

    def test_branch_settlement_reserves_every_bound_resource_and_replays_original_child(self):
        plan = self.plan()
        admitted = self.admit()
        prepared, claim = self.claim()
        held = self.actuator.status()["resources"]
        self.assertEqual({k: v["held"] for k, v in held.items()}, {"generated_tokens": 4, "work": 8, "calls": 1})
        settled = self.settle(claim)
        self.assertEqual(settled, self.settle(claim))
        self.assertEqual(settled["resources"]["work"], {"capacity": 10, "held": 0, "spent": 2, "available": 8})
        state = self.session.status("choice")
        self.assertEqual(state["cursor"]["policy"]["resources"], {"budget": 8, "calls": 1})
        self.assertEqual(state["cursor"]["policy"]["action"], "follow")
        self.assertEqual(self.session.prepare("prepare", "choice", lm=self.lm), prepared)
        self.assertEqual(self.session.admit("choose", "choice", "recorded-joint", plan,
            routes=self.routes, guards=["execute-permitted"], resource_bindings={"budget": "work", "calls": "calls"}), admitted)
        reopened = Journal(Path(self.directory.name) / "observed.sqlite", self.registry)
        resumed = D.Session(reopened, "live")
        self.assertEqual(resumed.status("choice"), state)
        _, child_claim = self.claim("-child")
        self.settle(child_claim, event="child-settle", outcome="completion", work=8)
        self.assertEqual(self.session.status("choice")["phase"], "terminal")
        self.assertEqual(self.actuator.status()["resources"]["work"]["spent"], 10)
        self.assertEqual(R.canonical(self.journal.checkout("live").export()), R.canonical(self.journal.replay("live").export()))
        self.journal.audit_storage()

    def test_observed_mismatch_charges_work_without_advancing_or_reselecting(self):
        self.admit()
        _, claim = self.claim()
        result = self.settle(claim, work=3)
        self.assertEqual(result["resources"]["work"]["spent"], 3)
        state = self.session.status("choice")
        self.assertEqual(state["path"], [])
        self.assertEqual(state["phase"], "reconciliation-needed")
        self.assertIn("observed-resource-consumption-mismatch:budget->work", state["reconciliation"])
        self.assertEqual(self.settle(claim, work=3), result)
        with self.assertRaises(Conflict):
            self.settle(claim, work=2)
        self.assertEqual(R.canonical(self.journal.checkout("live").export()), R.canonical(self.journal.replay("live").export()))

    def test_unknown_cost_keeps_full_liability_then_known_cost_can_continue(self):
        self.admit()
        _, claim = self.claim()
        unknown = self.session.settle("unknown", "choice", intent_id=claim["intent_id"], worker="fixture", fence=claim["fence"],
            status="uncertain", observation={"timeout": True})
        self.assertEqual(unknown["resources"]["work"]["held"], 8)
        self.assertEqual(self.session.status("choice")["path"], [])
        self.settle(claim)
        self.assertEqual(self.session.status("choice")["phase"], "ready")
        self.assertEqual(self.session.status("choice")["cursor"]["policy"]["resources"]["budget"], 8)

    def test_semantic_resource_overrun_is_recorded_as_reconciliation(self):
        self.admit()
        _, claim = self.claim()
        result = self.settle(claim, work=9)
        self.assertTrue(result["overrun"])
        self.assertEqual(result["resources"]["work"]["spent"], 9)
        self.assertEqual(self.session.status("choice")["phase"], "reconciliation-needed")
        self.assertEqual(self.session.status("choice")["path"], [])

    def test_admitted_mapping_cannot_be_retried_with_different_resource_meaning(self):
        self.admit()
        with self.assertRaises(Conflict):
            self.admit(bindings={"budget": "generated_tokens", "calls": "calls"})

    def test_generation_ceiling_cannot_exceed_bound_modeled_token_reservation(self):
        def shrink(current):
            planner = C.Planner(current, "recorded-policy")
            for name in self.routes:
                changed = current.demand(planner.action_key(name)).value
                changed["consume"]["budget"] = 2
                for outcome in changed["outcomes"]:
                    if "actual_consume" in outcome:
                        outcome["actual_consume"]["budget"] = 1 if outcome["observation"] == "rare" else 2
                planner.update_action(name, changed)
                route = current.demand(self.routes[name]).value
                route["policy_action"] = current.demand(planner.action_key(name)).value
                current.update({self.routes[name]: route})
            current.update({"context-model": J.context_model_binding(
                X.Compiler(current, "recorded-context"), "packet", F.Frontier(planner))})
            J.Joint(current, "recorded-joint").prepare()
        commit_edit(self.journal, "live", "smaller-modeled-token-budget", shrink)
        self.admit(bindings={"budget": "generated_tokens", "calls": "calls"})
        head = self.journal.head("live")
        with self.assertRaisesRegex(R.ContractError, "smaller than the generation ceiling"):
            self.session.prepare("prepare", "choice", lm=self.lm)
        self.assertEqual(head, self.journal.head("live"))
        self.assertEqual(self.actuator.status()["intents"], {})

    def test_admission_uses_the_validated_detached_value(self):
        original = self.session.actuator._admission
        def detached(facts, updates):
            admitted = original(facts, updates)
            updates[self.session.choice_key("choice")]["path"].append("late-external-alias-change")
            return admitted
        with patch.object(self.session.actuator, "_admission", side_effect=detached):
            self.admit()
        self.assertEqual(self.session.status("choice")["path"], [])
        self.assertEqual(self.session.status("choice")["phase"], "ready")
        self.journal.audit_storage()


if __name__ == "__main__":
    unittest.main()
