"""Recorded joint selection, generation, accounting and original continuations."""
import copy
from pathlib import Path
import tempfile
import unittest

import context_compiler as X
import contingent_frontier as F
import contingent_mixture as M
import contingent_policy as C
import incremental_policy as P
import incremental_runtime as R
from incremental_journal import Conflict, Journal
import joint_decision as J
import live_decision as D
import live_generation as G
from reactive_execution import Actuator, Refused
from reactive_examples import commit_edit
from compositional_examples import FixtureLM, fixture_encode


def fixture(*, continuation=False, capacities=None):
    registry = D.install(G.install(J.register(M.register(F.register(C.register(X.install(R.Registry())))))))
    tokenizer = X.register_tokenizer(registry, "recorded-test", "1", fixture_encode)
    runtime = R.Runtime({"context-permitted": True, "execute-permitted": True, "evidence": "ab"},
                        {}, registry, scope="recorded-fixture")
    compiler = X.Compiler(runtime, "recorded-context")
    compiler.configure(P.CandidateSpace({"packet": {"items": ["evidence"]}}, 1, 0),
        {"evidence": X.item("ab", {"benefit": 1}, guards=["context-permitted"],
                           bindings={"evidence": X.value_digest("ab")})},
        metrics={"benefit": "max"}, tokenizer=tokenizer, model=FixtureLM.inputs,
        context_window=100, output_reserve=4)
    metrics = {"cost": "min", "loss": "min"}
    if continuation:
        # Expected root loss is 5. After observing the expensive branch, the
        # selected child has loss 10, which exceeds that old expected bound.
        actions = {"inspect": {"kind": "chance", "outcomes": [
            {"observation": "rare", "next": "branch", "probability": [1, 2], "metrics": {}},
            {"observation": "done", "next": "done", "probability": [1, 2], "metrics": {}}]},
            "cheap": {"kind": "chance", "outcomes": [
                {"observation": "completion", "next": "done", "probability": 1, "metrics": {"loss": 10}}]},
            "costly": {"kind": "chance", "outcomes": [
                {"observation": "completion", "next": "done", "probability": 1, "metrics": {"cost": 10}}]}}
        states = {"start": {"terminal": None, "actions": ["inspect"]}, "branch": {"terminal": None, "actions": ["cheap", "costly"]},
                  "done": {"terminal": {}, "actions": []}}
        horizon, limit = 2, 5
    else:
        actions = {name: {"kind": "chance", "consume": {"steps": 1}, "outcomes": [
            {"observation": "completion", "next": "done", "probability": 1, "metrics": {"cost": cost, "loss": loss}}]}
            for name, (cost, loss) in {"fast": (0, 10), "balanced": (5, 6), "careful": (10, 0)}.items()}
        states = {"start": {"terminal": None, "actions": list(actions)}, "done": {"terminal": {}, "actions": []}}
        horizon, limit = 1, 6
    program = C.Program(states, actions, metrics, horizon, "start",
        capacities={} if continuation else {"steps": 1}, preference={"mode": "weighted", "weights": {"cost": 1}})
    planner = C.Planner(runtime, "recorded-policy")
    planner.configure(program)
    frontier = F.Frontier(planner)
    frontier.attach(limits={"loss": limit})
    runtime.update({"context-model": J.context_model_binding(compiler, "packet", frontier)})
    joint = J.Joint(runtime, "recorded-joint")
    joint.configure({"case": J.context_case(compiler, "packet", frontier, "context-model")},
        metrics=metrics, policy_metrics={key: key for key in metrics},
        preference={"mode": "weighted", "weights": {"cost": 1}}, limits={"loss": limit})
    routes = {name: "route/" + name for name in actions}
    runtime.update({key: G.route_contract(name, runtime.demand(planner.action_key(name)).value,
        model=FixtureLM.inputs, tokenizer=tokenizer["identity"], max_new=4, stops=["END"])
        for name, key in routes.items()})
    return registry, runtime, joint, routes, FixtureLM()


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.make()

    def tearDown(self):
        self.directory.cleanup()

    def make(self, *, continuation=False, capacity=16):
        registry, runtime, _, self.routes, self.lm = fixture(continuation=continuation)
        self.journal = Journal(Path(self.directory.name) / ("continued.sqlite" if continuation else "single.sqlite"), registry)
        self.journal.create("live", "genesis", runtime)
        self.actuator = Actuator(self.journal, "live")
        self.actuator.configure("capacity", {"generated_tokens": capacity})
        self.session = D.Session(self.journal, "live")

    def plan(self, mode="mixture"):
        return J.Joint(self.journal.checkout("live"), "recorded-joint").solve(mode=mode)

    def admit(self, *, action="fast", mode="mixture", event="choose", choice="choice"):
        plan = self.plan(mode)
        kwargs = {}
        if mode == "mixture":
            view = J.Joint(self.journal.checkout("live"), "recorded-joint")
            index = next(i for i in range(plan["root"]["value"]["uniform_index_bound"])
                         if view.draw_index(plan, i)["policy"]["action"] == action)
            kwargs["draw_index"] = index
        result = self.session.admit(event, choice, "recorded-joint", plan,
            routes=self.routes, guards=["execute-permitted"], **kwargs)
        return plan, kwargs, result

    def prepare_claim(self, choice="choice", suffix=""):
        prepared = self.session.prepare("prepare" + suffix, choice, lm=self.lm)
        claim = self.session.claim("claim" + suffix, choice, worker="fixture")
        return prepared, claim

    def complete(self, claim, *, event="complete", choice="choice", outcome="completion", status="completed", actual=None, model=None):
        return self.session.settle(event, choice, intent_id=claim["intent_id"], worker="fixture", fence=claim["fence"],
            status=status, observation={"tokens": [42]}, actual={"generated_tokens": 1} if actual is None else actual,
            outcome=outcome, model=self.lm.inputs if model is None else model)

    def edit(self, event, updates=None, **kwargs):
        return self.journal.commit("live", event, expected_head=self.journal.head("live").event_id,
                                   updates=updates, **kwargs)

    def test_recorded_mixture_expected_member_actual_generation_and_atomic_terminal(self):
        plan, kwargs, admitted = self.admit()
        state = self.session.status("choice")
        self.assertEqual(state["contract"]["chosen"]["action"], "fast")
        self.assertEqual(state["cursor"]["policy"]["envelope"][0]["metrics"]["loss"], 10)
        self.assertEqual(plan["root"]["value"]["robust_limit_values"]["loss"], 6)
        prepared, claim = self.prepare_claim()
        current = self.journal.checkout("live")
        guard = current.demand(self.session.guard_key("choice"))
        self.assertEqual(guard.to_record(), current.cold(self.session.guard_key("choice")).to_record())
        _, args = G.generation_arguments(current, self.session.guard_key("choice"), self.lm)
        tokens = self.lm.generate(**args)[0][0]
        self.assertEqual(tokens, [42])
        self.assertEqual(len(self.lm.calls), 1)
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["held"], 4)
        settled = self.complete(claim)
        self.assertEqual(settled["resources"]["generated_tokens"], {"capacity": 16, "held": 0, "spent": 1, "available": 15})
        end = self.session.status("choice")
        self.assertEqual(end["phase"], "terminal")
        self.assertEqual(end["path"], ["completion"])
        self.assertEqual(end["cursor"]["policy"]["resources"], {"steps": 0})
        with self.assertRaises((R.ContractError, Refused)):
            G.generation_arguments(self.journal.checkout("live"), self.session.guard_key("choice"), self.lm)
        self.assertEqual(self.complete(claim), settled)
        with self.assertRaises(Refused):
            self.complete(claim, event="second-completion")
        self.assertEqual(len(self.session.status("choice")["observations"]), 1)
        self.assertEqual(self.session.prepare("prepare", "choice", lm=self.lm), prepared)
        self.assertEqual(self.session.claim("claim", "choice", worker="fixture"), claim)
        self.assertEqual(R.canonical(self.journal.checkout("live").export()), R.canonical(self.journal.replay("live").export()))
        self.journal.audit_storage()

    def test_deterministic_and_rational_choices(self):
        _, _, result = self.admit(mode="pure")
        self.assertEqual(result["draw"], {"kind": "deterministic"})
        self.assertEqual(self.session.status("choice")["contract"]["chosen"]["action"], "balanced")
        plan = self.plan()
        result = self.session.admit("rational", "rational", "recorded-joint", plan,
            routes=self.routes, guards=["execute-permitted"], draw=[1, 3])
        self.assertEqual(result["draw"]["kind"], "rational")
        self.assertEqual(result["draw"]["rational"], [1, 3])

    def test_choice_event_retries_are_exact_and_resampling_is_forbidden(self):
        plan, kwargs, result = self.admit()
        self.assertEqual(self.session.admit("choose", "choice", "recorded-joint", plan,
            routes=self.routes, guards=["execute-permitted"], **kwargs), result)
        with self.assertRaises(Conflict):
            self.session.admit("choose", "choice", "recorded-joint", plan,
                routes=self.routes, guards=["execute-permitted"], draw_index=(kwargs["draw_index"] + 1) % 5)
        with self.assertRaises(Conflict):
            self.session.admit("resample", "choice", "recorded-joint", self.plan(),
                routes=self.routes, guards=["execute-permitted"], draw_index=0)

    def test_revocation_between_sampling_and_preparation(self):
        self.admit()
        self.edit("revoke", {"execute-permitted": False})
        before = self.journal.head("live")
        with self.assertRaises(R.ContractError):
            self.session.prepare("prepare", "choice", lm=self.lm)
        self.assertEqual(before, self.journal.head("live"))
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["held"], 0)
        self.edit("restore-permission", {"execute-permitted": True})
        with self.assertRaises(R.ContractError):
            self.session.prepare("prepare-after-restore", "choice", lm=self.lm)

    def test_revocation_between_preparation_and_claim_then_abort(self):
        self.admit()
        self.session.prepare("prepare", "choice", lm=self.lm)
        self.edit("revoke", {"context-permitted": False})
        with self.assertRaises((R.ContractError, Refused)):
            self.session.claim("claim", "choice", worker="fixture")
        canceled = self.session.cancel("abort", "choice", reason="context-revoked")
        self.assertEqual(canceled["status"], "canceled")
        self.assertEqual(self.session.status("choice")["phase"], "aborted")
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["held"], 0)
        self.assertEqual(self.session.cancel("abort", "choice", reason="context-revoked"), canceled)

    def test_changed_losing_alternative_invalidates_the_recorded_distribution(self):
        self.admit()
        def change(runtime):
            key = C._key("recorded-policy", "action", "balanced")
            changed = runtime.demand(key).value
            changed["outcomes"][0]["metrics"] = {"cost": 0, "loss": 0}
            runtime.update({key: changed})
            compiler = X.Compiler(runtime, "recorded-context")
            frontier = F.Frontier(C.Planner(runtime, "recorded-policy"))
            runtime.update({"context-model": J.context_model_binding(compiler, "packet", frontier)})
        commit_edit(self.journal, "live", "better-loser", change)
        self.assertEqual([row["action"] for row in self.plan()["root"]["value"]["members"]], ["balanced"])
        with self.assertRaises((R.ContractError, Refused)):
            self.session.prepare("prepare", "choice", lm=self.lm)

    def test_forged_source_fact_cannot_replace_a_checked_interpreter(self):
        plan, _, _ = self.admit()
        key = plan["root"]["node_id"]
        self.edit("forged-root", {key: plan["root"]["value"]}, remove_definitions=[key])
        with self.assertRaises((R.ContractError, Refused)):
            self.session.prepare("prepare", "choice", lm=self.lm)

    def test_one_choice_cannot_reserve_another_named_intent(self):
        self.admit()
        receipt, args = G.generation_arguments(self.journal.checkout("live"), self.session.guard_key("choice"), self.lm)
        with self.assertRaises(Refused):
            self.actuator.prepare("other-intent", "unbound", action=receipt.value["action"],
                decision_id=self.session.guard_key("choice"), reservation={"generated_tokens": args["max_new"]})
        self.assertEqual(self.actuator.status()["intents"], {})

    def test_known_cost_settles_when_observation_has_no_original_branch(self):
        self.admit()
        _, claim = self.prepare_claim()
        result = self.complete(claim, outcome="unmapped")
        self.assertEqual(result["resources"]["generated_tokens"]["spent"], 1)
        state = self.session.status("choice")
        self.assertEqual(state["phase"], "reconciliation-needed")
        self.assertEqual(state["path"], [])
        self.assertIn("observation-not-in-selected-witness", state["reconciliation"])
        self.assertEqual(self.complete(claim, outcome="unmapped"), result)
        with self.assertRaises(Conflict):
            self.complete(claim)

    def test_known_cost_settles_when_observed_model_changes_before_outcome(self):
        self.admit()
        _, claim = self.prepare_claim()
        self.lm.inputs["revision"] = "changed"
        result = self.complete(claim)
        self.assertEqual(result["resources"]["generated_tokens"]["spent"], 1)
        state = self.session.status("choice")
        self.assertEqual(state["phase"], "reconciliation-needed")
        self.assertEqual(state["path"], [])
        self.assertIn("observed-model-revised-or-unknown", state["reconciliation"])

    def test_known_cost_settles_after_source_model_revocation(self):
        self.admit()
        _, claim = self.prepare_claim()
        self.edit("revise-model", {C._key("recorded-policy", "model"): {"malformed": True}})
        result = self.complete(claim)
        self.assertEqual(result["resources"]["generated_tokens"]["spent"], 1)
        state = self.session.status("choice")
        self.assertEqual(state["phase"], "reconciliation-needed")
        self.assertEqual(state["path"], [])

    def test_known_cost_settles_when_replaced_context_interpreter_raises(self):
        self.admit()
        _, claim = self.prepare_claim()
        state = self.session.status("choice")
        context = state["contract"]["chosen"]["context_ref"]
        key = context["evaluation"]
        # A valid registered operation with malformed imported params can fail
        # before a receipt is produced. That still cannot erase observed work.
        self.edit("broken-context-interpreter", definitions={key: R.Definition(X.EVALUATE_OP, X.VERSION, [])})
        result = self.complete(claim)
        self.assertEqual(result["resources"]["generated_tokens"]["spent"], 1)
        self.assertEqual(self.session.status("choice")["phase"], "reconciliation-needed")
        self.assertEqual(self.session.status("choice")["path"], [])

    def test_unknown_external_completion_holds_liability_until_known_outcome(self):
        self.admit()
        _, claim = self.prepare_claim()
        unknown = self.session.settle("unknown", "choice", intent_id=claim["intent_id"], worker="fixture", fence=claim["fence"],
            status="uncertain", observation={"timeout": True})
        self.assertEqual(unknown["resources"]["generated_tokens"]["held"], 4)
        self.assertEqual(self.session.status("choice")["phase"], "uncertain")
        with self.assertRaises(R.ContractError):
            G.generation_arguments(self.journal.checkout("live"), self.session.guard_key("choice"), self.lm)
        self.complete(claim)
        self.assertEqual(self.session.status("choice")["phase"], "terminal")
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["spent"], 1)

    def test_original_child_is_preserved_without_global_limit_reoptimization(self):
        self.make(continuation=True)
        self.admit(mode="pure")
        _, claim = self.prepare_claim()
        self.complete(claim, outcome="rare")
        state = self.session.status("choice")
        self.assertEqual(state["phase"], "ready")
        self.assertEqual(state["cursor"]["policy"]["action"], "cheap")
        self.assertEqual(state["cursor"]["policy"]["envelope"][0]["metrics"]["loss"], 10)
        # A fresh solve at the child with the old unconditional loss limit
        # chooses costly; that is expressly not the admitted contingent policy.
        hypothetical = self.journal.checkout("live").fork()
        frontier = F.Frontier(C.Planner(hypothetical, "recorded-policy"))
        self.assertEqual(frontier.solve("branch", steps=1)["root"]["value"]["selected"], "costly")
        _, second = self.prepare_claim(suffix="-child")
        self.assertEqual(second["action"]["route"], "cheap")
        self.complete(second, event="child-completion")
        self.assertEqual(self.session.status("choice")["phase"], "terminal")
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["spent"], 2)

    def test_malformed_imported_guard_never_prepares(self):
        self.admit()
        runtime = self.journal.checkout("live")
        node = self.session.guard_key("choice")
        definition = R.Definition.from_record(runtime.export()["definitions"][node])
        params = definition.params
        params["unexpected"] = "smuggled"
        self.edit("malformed-binding", definitions={node: R.Definition(D.OP, D.VERSION, params)})
        with self.assertRaises(R.ContractError):
            self.session.prepare("prepare", "choice", lm=self.lm)

    def test_unrelated_edit_renews_evidence_without_invalidating_the_choice(self):
        self.admit()
        before = self.journal.checkout("live").demand(self.session.guard_key("choice"))
        self.edit("unrelated", {"unrelated": "note"})
        after = self.journal.checkout("live").demand(self.session.guard_key("choice"))
        self.assertNotEqual(before.snapshot_sha256, after.snapshot_sha256)
        self.assertEqual(before.evidence_identity, after.evidence_identity)
        self.prepare_claim()

    def test_revocation_during_encoder_preflight_cannot_publish_choice_or_reserve(self):
        self.admit()
        original = self.lm.encode
        def racing_encode(text):
            self.edit("racing-revoke", {"execute-permitted": False})
            return original(text)
        self.lm.encode = racing_encode
        with self.assertRaises(Conflict):
            self.session.prepare("prepare", "choice", lm=self.lm)
        self.assertEqual(self.journal.head("live").event_id, "racing-revoke")
        self.assertEqual(self.session.status("choice")["phase"], "ready")
        self.assertEqual(self.actuator.status()["intents"], {})

    def test_failed_settlement_does_not_partially_advance_the_choice(self):
        self.admit()
        _, claim = self.prepare_claim()
        before = self.journal.head("live")
        with self.assertRaises(Refused):
            self.session.settle("wrong-fence", "choice", intent_id=claim["intent_id"], worker="fixture",
                fence=claim["fence"] + 1, status="completed", observation={"tokens": [42]},
                actual={"generated_tokens": 1}, outcome="completion", model=self.lm.inputs)
        self.assertEqual(self.journal.head("live"), before)
        self.assertEqual(self.session.status("choice")["path"], [])
        self.assertEqual(self.session.status("choice")["observations"], [])
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["held"], 4)

    def test_reoptimization_after_claim_accounts_cost_without_switching_original_child(self):
        self.make(continuation=True)
        self.admit(mode="pure")
        _, claim = self.prepare_claim()
        self.edit("new-objective", {J._key("recorded-joint", "preference"):
                                    {"mode": "weighted", "weights": {"loss": 1}}})
        result = self.complete(claim, outcome="rare")
        self.assertEqual(result["resources"]["generated_tokens"]["spent"], 1)
        state = self.session.status("choice")
        self.assertEqual(state["phase"], "reconciliation-needed")
        self.assertEqual(state["path"], [])
        self.assertEqual(state["cursor"]["policy"]["action"], "inspect")

    def test_observed_overrun_is_recorded_and_blocks_next_step(self):
        self.make(continuation=True, capacity=4)
        self.admit(mode="pure")
        _, claim = self.prepare_claim()
        result = self.complete(claim, outcome="rare", actual={"generated_tokens": 5})
        self.assertTrue(result["overrun"])
        self.assertEqual(result["resources"]["generated_tokens"]["spent"], 5)
        self.assertEqual(self.session.status("choice")["cursor"]["policy"]["action"], "cheap")
        with self.assertRaises(Refused):
            self.session.prepare("blocked-child", "choice", lm=self.lm)

    def test_hard_generated_capacity_and_contingent_resources_remain_enforced(self):
        self.admit()
        # A modeled expected loss exception cannot authorize a larger actual
        # token reservation or a different hard-resource transition.
        key = self.actuator._key("configuration")
        config = self.journal.checkout("live").demand(key).value
        config["capacities"]["generated_tokens"] = 3
        self.edit("capacity-reduced", {key: config})
        with self.assertRaises(Refused):
            self.session.prepare("prepare", "choice", lm=self.lm)
        self.assertEqual(self.session.status("choice")["phase"], "ready")
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["held"], 0)


if __name__ == "__main__":
    unittest.main()
