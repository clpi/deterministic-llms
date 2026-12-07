import copy
from pathlib import Path
import tempfile
import unittest

import compositional_examples as E
import context_compiler as X
import incremental_runtime as R
import live_generation as G
from incremental_journal import Journal, Conflict
from reactive_execution import Actuator, Refused


class GenerationTests(unittest.TestCase):
    def make(self):
        _, runtime, compiler, frontier, lm = E.make_runtime()
        self.bind(runtime, compiler, frontier, lm)
        return runtime, compiler, frontier, lm

    def bind(self, runtime, compiler, frontier, lm, **kw):
        return G.bind_generation(runtime, "generation", compiler, compiler.solve(), frontier, frontier.solve(), lm,
            route_contract_key=kw.pop("route_contract_key", "route/balanced"),
            guards=["execution-permitted"], stops=["END"], **kw)

    def test_real_prlm_batch_interface_receives_exact_bound_arguments(self):
        runtime, compiler, frontier, lm = self.make()
        receipt, args = G.generation_arguments(runtime, "generation", lm)
        self.assertEqual(args["items"], [(receipt.value["action"]["input_ids"], "greedy", None)])
        self.assertEqual(args["max_new"], 4)
        self.assertEqual(args["stops"], ["END"])
        self.assertEqual(lm.generate(**args), [([42], [])])
        self.assertEqual(len(lm.calls), 1)
        self.assertEqual(receipt.value["action"]["route"], "balanced")

    def test_unrelated_revision_renews_guard_without_rebinding(self):
        runtime, _, _, lm = self.make()
        old = runtime.demand("generation")
        runtime.update({"unrelated": "change"})
        new, _ = G.generation_arguments(runtime, "generation", lm)
        self.assertEqual(old.value["action"], new.value["action"])
        self.assertGreater(new.revision, old.revision)

    def test_revoked_context_and_authority_are_independently_enforced(self):
        for key in ("memory-permitted", "execution-permitted"):
            runtime, _, _, lm = self.make()
            runtime.update({key: False})
            self.assertEqual(runtime.demand("generation").value["status"], "deny")
            with self.assertRaises(R.ContractError):
                G.generation_arguments(runtime, "generation", lm)
            self.assertFalse(lm.calls)

    def test_missing_source_and_unknown_authority_do_not_allow(self):
        for key in ("memory-source", "execution-permitted"):
            runtime, _, _, lm = self.make()
            runtime.update(remove=[key])
            self.assertNotEqual(runtime.demand("generation").value["status"], "allow")
            with self.assertRaises(R.ContractError):
                G.generation_arguments(runtime, "generation", lm)

    def test_previously_losing_context_can_invalidate_old_optimum(self):
        runtime, compiler, _, lm = self.make()
        summary = runtime.demand(compiler.item_key("summary")).value
        summary["metrics"]["benefit"] = 100
        compiler.update_item("summary", summary)
        value = runtime.demand("generation").value
        self.assertIn("context-choice-revised", value["reasons"])
        self.assertEqual(value["status"], "deny")

    def test_changed_policy_preference_changes_route_without_context_encoding(self):
        runtime, _, frontier, lm = self.make()
        frontier.set_limits({})
        runtime.reset_stats()
        value = runtime.demand("generation").value
        self.assertIn("policy-choice-revised", value["reasons"])
        self.assertEqual(runtime.stats["operator_work"].get("context_tokenizations", 0), 0)
        self.assertEqual(runtime.stats["operator_work"].get("frontier_policy_combinations", 0), 0)

    def test_wrong_model_and_changed_encoder_refused_before_generation(self):
        for mutate in (lambda m: m.inputs.update(revision="changed"),
                       lambda m: setattr(m, "encode", lambda text: [999])):
            runtime, _, _, lm = self.make()
            mutate(lm)
            with self.assertRaises(R.ContractError):
                G.generation_arguments(runtime, "generation", lm)
            self.assertFalse(lm.calls)

    def test_model_identity_mutation_during_encoding_is_detected(self):
        runtime, _, _, lm = self.make()
        def encode(text):
            lm.inputs["revision"] = "during"
            return E.fixture_encode(text)
        lm.encode = encode
        with self.assertRaisesRegex(R.ContractError, "during encoding"):
            G.generation_arguments(runtime, "generation", lm)

    def test_runtime_change_during_encoding_is_detected(self):
        runtime, _, _, lm = self.make()
        def encode(text):
            runtime.update({"execution-permitted": False})
            return E.fixture_encode(text)
        lm.encode = encode
        with self.assertRaises(R.RevisionConflict):
            G.generation_arguments(runtime, "generation", lm)

    def test_route_contract_binds_model_and_current_action(self):
        for change in ("model", "action", "limit", "missing"):
            runtime, _, frontier, lm = self.make()
            contract = runtime.demand("route/balanced").value
            if change == "model":
                contract["model"]["revision"] = "different-model"
                runtime.update({"route/balanced": contract})
            elif change == "limit":
                contract["max_new"] = 1
                runtime.update({"route/balanced": contract})
            elif change == "action":
                action = runtime.demand(frontier.planner.action_key("balanced")).value
                action["outcomes"][0]["metrics"]["cost"] = 4
                frontier.planner.update_action("balanced", action)
            else:
                runtime.update(remove=["route/balanced"])
            self.assertNotEqual(runtime.demand("generation").value["status"], "allow")
            with self.assertRaises(R.ContractError):
                G.generation_arguments(runtime, "generation", lm)

    def test_invalid_binding_does_not_partly_mutate_runtime(self):
        _, runtime, compiler, frontier, lm = E.make_runtime()
        before = runtime.export()
        with self.assertRaises(R.ContractError):
            self.bind(runtime, compiler, frontier, lm, route_contract_key="route/fast")
        self.assertEqual(runtime.export(), before)
        with self.assertRaises(R.ContractError):
            self.bind(runtime, compiler, frontier, lm, max_new=5)
        self.assertEqual(runtime.export(), before)

    def test_current_prepare_mechanically_reserves_the_output_ceiling(self):
        for capacity in (3, 8):
            registry, runtime, compiler, frontier, lm = E.make_runtime()
            self.bind(runtime, compiler, frontier, lm)
            with tempfile.TemporaryDirectory() as directory:
                journal = Journal(Path(directory) / "live.db", registry)
                journal.create("live", "create", runtime)
                actuator = Actuator(journal, "live")
                actuator.configure("capacity", {"generated_tokens": capacity})
                before = journal.head("live")
                if capacity == 3:
                    with self.assertRaises(Refused):
                        G.prepare_current_generation(actuator, "prepare", "intent", decision_id="generation", lm=lm)
                    self.assertEqual(journal.head("live"), before)
                else:
                    G.prepare_current_generation(actuator, "prepare", "intent", decision_id="generation", lm=lm)
                    self.assertEqual(actuator.status()["resources"]["generated_tokens"]["held"], 4)

    def test_imported_invalid_generation_definition_fails_closed(self):
        for field, value in (("max_new", 0), ("max_new", True), ("seed", 3),
                             ("mode", "mystery"), ("stops", [""]), ("guards", ["a", "a"])):
            runtime, _, _, lm = self.make()
            params = R.Definition.from_record(runtime.export()["definitions"]["generation"]).params
            params[field] = value
            runtime.update(definitions={"generation": R.Definition(G.OP, G.VERSION, params)})
            with self.assertRaises(R.ContractError):
                G.generation_arguments(runtime, "generation", lm)

    def test_journal_advancement_during_preflight_cannot_reserve_from_old_cut(self):
        registry, runtime, compiler, frontier, lm = E.make_runtime()
        self.bind(runtime, compiler, frontier, lm)
        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(Path(directory) / "live.db", registry)
            journal.create("live", "create", runtime)
            actuator = Actuator(journal, "live")
            actuator.configure("capacity", {"generated_tokens": 8})
            def encode(text):
                head = journal.head("live")
                journal.commit("live", "raced-revocation", expected_head=head.event_id,
                               updates={"execution-permitted": False})
                return E.fixture_encode(text)
            lm.encode = encode
            with self.assertRaises(Conflict):
                G.prepare_current_generation(actuator, "prepare", "intent", decision_id="generation", lm=lm)
            self.assertEqual(journal.head("live").event_id, "raced-revocation")
            self.assertEqual(actuator.status()["resources"]["generated_tokens"]["held"], 0)

    def test_partial_policy_and_partial_context_cannot_bind(self):
        _, runtime, compiler, frontier, lm = E.make_runtime()
        frontier.attach(max_combinations=0)
        before = runtime.export()
        with self.assertRaises(R.ContractError):
            self.bind(runtime, compiler, frontier, lm)
        self.assertEqual(runtime.export(), before)
        _, runtime, compiler, frontier, lm = E.make_runtime()
        runtime.update({"memory-permitted": None})
        before = runtime.export()
        with self.assertRaises(R.ContractError):
            self.bind(runtime, compiler, frontier, lm)
        self.assertEqual(runtime.export(), before)

    def test_cold_guard_equals_live_after_model_context_and_authority_edits(self):
        runtime, _, frontier, _ = self.make()
        for update in ({"unrelated": 1}, {"memory-permitted": False},
                       {"memory-permitted": True}, {"execution-permitted": None}):
            runtime.update(update)
            self.assertEqual(runtime.demand("generation").to_record(), runtime.cold("generation").to_record())

    def test_joint_delta_journal_dispatch_settlement_and_live_continuation(self):
        result = E.joint_example()
        self.assertTrue(result["revoked_dispatch_refused"])
        self.assertTrue(result["completed_request_blocked"])
        self.assertEqual(result["live_policy_state"], "done")
        self.assertEqual(result["final_prompt"], "Q?")
        self.assertEqual(result["resources"]["generated_tokens"], {"capacity": 8, "spent": 1, "held": 0, "available": 7})
        self.assertTrue(result["replay_equal"] and result["current_equals_cold"])
        self.assertTrue(result["restart_plan_equal"])
        self.assertTrue(result["storage_audit"]["verified"])
        self.assertGreater(result["storage"]["state_encodings"]["deltas"], 0)
        self.assertEqual(result["real_LM_generate_interface_calls"], 1)
        self.assertEqual(result["remote_calls"], 0)


if __name__ == "__main__":
    unittest.main()
