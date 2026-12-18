"""Operational tests use real independent SQLite connections and journal replay."""
import concurrent.futures
import pathlib
import tempfile
import threading
import unittest

from incremental_runtime import ContractError, Definition, Registry, Runtime, canonical
from incremental_journal import Conflict, Journal
from reactive_execution import Actuator, Refused


def registry():
    result = Registry()
    def allow(reader, params):
        return {"status": reader.get("permission"), "action": reader.get("chosen"), **params}
    result.register("decision", "1", allow)
    return result


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.directory.name) / "state.sqlite"
        self.registry = registry()
        self.journal = Journal(self.path, self.registry)
        runtime = Runtime({"permission": "allow", "chosen": {"op": "inspect"}, "clock": 0},
                          {"decision": Definition("decision", "1", {})}, self.registry, scope="live")
        self.journal.create("live", "genesis", runtime)
        self.actuator = Actuator(self.journal, "live")
        self.actuator.configure("resources", {"tokens": 10, "calls": 2}, clock_key="clock")

    def tearDown(self):
        self.directory.cleanup()

    def prepare(self, event="prepare", intent="a", **kwargs):
        values = {"action": {"op": "inspect"}, "decision_id": "decision",
                  "reservation": {"tokens": 7, "calls": 1}, "expires_at": 20}
        values.update(kwargs)
        return self.actuator.prepare(event, intent, **values)

    def mutate(self, event, **updates):
        self.journal.commit("live", event, expected_head=self.journal.head("live").event_id, updates=updates)

    def claim(self):
        return self.actuator.claim("claim", "a", worker="worker")

    def test_reserve_claim_settle_and_replay(self):
        self.prepare()
        self.assertEqual(self.actuator.status()["resources"]["tokens"]["available"], 3)
        claim = self.claim()
        self.assertEqual(claim["remote_completion"], "unobserved")
        self.assertEqual(claim["fence"], 1)
        outcome = self.actuator.settle("settle", "a", worker="worker", fence=1,
                                       status="completed", actual={"tokens": 4, "calls": 1},
                                       observation={"completed_id": "provider-7"})
        self.assertEqual(outcome["resources"]["tokens"],
                         {"capacity": 10, "spent": 4, "held": 0, "available": 6})
        self.assertEqual(canonical(self.journal.replay("live").export()),
                         canonical(self.journal.checkout("live").export()))

    def test_vector_reservation_is_atomic(self):
        before = self.journal.head("live")
        with self.assertRaises(Refused):
            self.prepare(reservation={"tokens": 1, "calls": 3})
        self.assertEqual(self.journal.head("live"), before)
        self.assertEqual(self.actuator.status()["intents"], {})

    def test_atomic_admission_shares_accounting_cas_and_idempotency(self):
        admission = {"decision-cursor": {"phase": "prepared"}}
        first = self.prepare(admission=admission)
        self.assertEqual(self.prepare(admission=admission), first)
        with self.assertRaises(Conflict):
            self.prepare(admission={"decision-cursor": {"phase": "ready"}})
        self.assertEqual(self.journal.checkout("live").demand("decision-cursor").value, admission["decision-cursor"])
        self.claim()
        result = self.actuator.settle("done", "a", worker="worker", fence=1, status="completed",
            actual={"tokens": 2, "calls": 1}, observation="ok", admission={"decision-cursor": "terminal"})
        self.assertEqual(result["resources"]["tokens"]["spent"], 2)
        self.assertEqual(self.journal.checkout("live").demand("decision-cursor").value, "terminal")
        self.assertEqual(canonical(self.journal.replay("live").export()),
                         canonical(self.journal.checkout("live").export()))

    def test_atomic_admission_cannot_edit_any_configured_actuator_namespace(self):
        other = Actuator(self.journal, "live", "other")
        other.configure("other-capacity", {"units": 1})
        for key in (self.actuator._key("configuration"), self.actuator._key("intent", "a"),
                    other._key("fence"), other._key("request", "event")):
            before = self.journal.head("live")
            with self.assertRaises(ContractError):
                self.prepare(admission={key: "forged"})
            self.assertEqual(self.journal.head("live"), before)
        before = self.journal.head("live")
        with self.assertRaises(Refused):
            self.prepare(reservation={"tokens": 100}, admission={"cursor": "advanced"})
        self.assertEqual(self.journal.head("live"), before)
        self.assertNotIn("cursor", self.journal.checkout("live").export()["facts"])

    def test_guard_can_bind_one_exact_intent(self):
        self.journal.commit("live", "bind-intent", expected_head=self.journal.head("live").event_id,
                            definitions={"decision": Definition("decision", "1", {"intent_id": "only"})})
        with self.assertRaises(Refused):
            self.prepare(intent="another")
        self.prepare(intent="only")

    def test_historical_admission_retries_survive_later_namespace_ownership(self):
        for operation in ("prepare", "cancel", "settle"):
            with self.subTest(operation=operation):
                pool = Actuator(self.journal, "live", "pool/" + operation)
                pool.configure("pool-" + operation, {"tokens": 10})
                later = Actuator(self.journal, "live", "later/" + operation)
                admission = {later._key("cursor", "step"): "original"}
                initial = {"action": {"op": "inspect"}, "decision_id": "decision",
                           "reservation": {"tokens": 4}}
                if operation != "prepare":
                    pool.prepare("setup-" + operation, "intent", **initial)
                if operation == "prepare":
                    invoke, args = pool.prepare, initial
                elif operation == "cancel":
                    invoke, args = pool.cancel, {"reason": "finished"}
                else:
                    claim = pool.claim("claim-" + operation, "intent", worker="worker")
                    invoke, args = pool.settle, {"worker": "worker", "fence": claim["fence"],
                        "status": "completed", "actual": {"tokens": 2}, "observation": "done"}
                event = "record-" + operation
                original = invoke(event, "intent", admission=admission, **args)
                later.configure("own-" + operation, {"units": 1})
                head = self.journal.head("live")
                self.assertEqual(invoke(event, "intent", admission=admission, **args), original)
                self.assertEqual(self.journal.head("live"), head)
                with self.assertRaises(Conflict):
                    invoke(event, "intent", admission={later._key("cursor", "step"): "changed"}, **args)
                with self.assertRaisesRegex(ContractError, "actuator-owned"):
                    invoke("new-" + operation, "intent", admission=admission, **args)
                self.assertEqual(self.journal.head("live"), head)

    def test_hierarchical_namespace_cannot_enter_another_pool_inventory(self):
        nested = Actuator(self.journal, "live", "execution/intent/nested")
        nested.configure("nested-resources", {"units": 3})
        self.prepare()
        nested.prepare("nested-prepare", "a", action={"op": "inspect"},
                       decision_id="decision", reservation={"units": 2})
        self.assertEqual(self.actuator.status()["resources"]["tokens"]["held"], 7)
        self.assertEqual(nested.status()["resources"]["units"]["held"], 2)
        self.assertEqual(set(self.actuator.status()["intents"]), {"a"})
        self.assertEqual(set(nested.status()["intents"]), {"a"})

    def test_revoke_between_prepare_and_claim(self):
        self.prepare()
        self.mutate("revoke", permission="deny")
        with self.assertRaises(Refused):
            self.claim()
        self.assertEqual(self.actuator.status()["intents"]["a"]["status"], "prepared")

    def test_action_change_cannot_repurpose_prepared_intent(self):
        self.prepare()
        self.mutate("changed-action", chosen={"op": "publish"})
        with self.assertRaises(Refused):
            self.claim()

    def test_replacing_decision_interpretation_requires_new_intent(self):
        self.prepare()
        self.journal.commit("live", "replace-guard", expected_head=self.journal.head("live").event_id,
                            definitions={"decision": Definition("decision", "1", {"changed": True})})
        with self.assertRaises(Refused):
            self.claim()

    def test_input_fact_cannot_substitute_for_derived_decision(self):
        self.journal.commit("live", "replace-guard", expected_head=self.journal.head("live").event_id,
                            remove_definitions=("decision",), updates={"decision":
                            {"status": "allow", "action": {"op": "inspect"}}})
        with self.assertRaises(ContractError):
            self.prepare()

    def test_unknown_decision_never_authorizes(self):
        self.mutate("unknown", permission="unknown")
        with self.assertRaises(Refused):
            self.prepare()

    def test_missing_allow_action_is_malformed_for_null_and_nonnull_requests(self):
        reg = (Registry().register("missing-action", "1", lambda r, p: {"status": "allow"})
               .register("null-action", "1", lambda r, p: {"status": "allow", "action": None}))
        journal = Journal(pathlib.Path(self.directory.name) / "missing-action.sqlite", reg)
        journal.create("live", "genesis", Runtime({}, {
            "missing": Definition("missing-action", "1"),
            "null": Definition("null-action", "1")}, reg, scope="live"))
        actuator = Actuator(journal, "live")
        actuator.configure("resources", {"units": 1})
        head = journal.head("live")
        for index, action in enumerate((None, {"op": "inspect"})):
            with self.assertRaises(ContractError) as error:
                actuator.prepare("bad-" + str(index), "intent", action=action,
                                 decision_id="missing", reservation={"units": 1})
            self.assertIs(type(error.exception), ContractError)
            self.assertEqual(journal.head("live"), head)
        # An explicit null action is a valid bound JSON value, not absence.
        self.assertEqual(actuator.prepare("valid-null", "intent", action=None,
                         decision_id="null", reservation={"units": 1})["status"], "prepared")
        with self.assertRaises(Refused) as error:
            actuator.prepare("mismatch", "other", action={"op": "inspect"},
                             decision_id="null", reservation={"units": 0})
        self.assertIs(type(error.exception), Refused)

    def test_expiry_is_explicit_context(self):
        self.prepare()
        self.mutate("tick", clock=20)
        with self.assertRaises(Refused):
            self.claim()
        # An expired preparation still holds resources until cancellation is journaled.
        self.assertEqual(self.actuator.status()["resources"]["tokens"]["held"], 7)
        self.actuator.cancel("cancel", "a", reason="expired")
        self.assertEqual(self.actuator.status()["resources"]["tokens"]["held"], 0)

    def test_unknown_completion_cannot_free_resources(self):
        self.prepare(); self.claim()
        self.actuator.settle("uncertain", "a", worker="worker", fence=1,
                             status="uncertain", observation={"timeout": True})
        self.assertEqual(self.actuator.status()["resources"]["tokens"]["held"], 7)
        with self.assertRaises(Refused):
            self.actuator.cancel("bad-cancel", "a", reason="timeout")
        with self.assertRaises(Refused):
            self.prepare("another", "b")
        self.actuator.settle("reconcile", "a", worker="worker", fence=1,
                             status="failed", actual={"tokens": 2, "calls": 1},
                             observation={"provider_status": "stopped"})
        self.assertEqual(self.actuator.status()["resources"]["tokens"]["held"], 0)

    def test_duplicate_retry_returns_historical_result_without_rewinding(self):
        prepared = self.prepare()
        claim = self.claim()
        self.mutate("unrelated", telemetry=1)
        head = self.journal.head("live")
        self.assertEqual(self.prepare(), prepared)
        self.assertEqual(self.claim(), claim)
        self.assertEqual(self.journal.head("live"), head)
        with self.assertRaises(Conflict):
            self.prepare(reservation={"tokens": 8, "calls": 1})
        with self.assertRaises(Conflict):
            self.actuator.claim("claim", "a", worker="different")

    def test_historical_retry_does_not_execute_changed_guard_or_head_precondition(self):
        prepared = self.prepare()
        claimed = self.claim()
        self.mutate("changed-context", permission="deny", clock=100)
        head = self.journal.head("live")
        self.assertEqual(self.prepare(expected_head="obsolete-head"), prepared)
        self.assertEqual(self.actuator.claim("claim", "a", worker="worker",
                                           expected_head="obsolete-head"), claimed)
        self.assertEqual(self.journal.head("live"), head)
        self.assertEqual(self.actuator.status()["resources"]["tokens"]["held"], 7)

    def test_strict_json_before_retry(self):
        self.prepare(action={"op": "inspect"})
        with self.assertRaises(ContractError):
            self.prepare(action={1: "inspect"})
        with self.assertRaises(ContractError):
            self.prepare(reservation={"tokens": True})
        self.prepare("zero", "b", action={"op": "inspect"}, reservation={})
        self.actuator.claim("claim-b", "b", worker="w")
        with self.assertRaises(ContractError):
            self.actuator.settle("bad-json", "b", worker="w", fence=1, status="completed",
                                 actual={}, observation=(1, 2))

    def test_worker_and_fence_are_both_checked(self):
        self.prepare(); self.claim()
        for worker, fence in (("another", 1), ("worker", 2), ("worker", 0)):
            with self.assertRaises(Refused):
                self.actuator.settle("wrong", "a", worker=worker, fence=fence,
                                     status="completed", actual={"tokens": 3, "calls": 1}, observation={})

    def test_restart_does_not_reclaim_inflight_work(self):
        self.prepare(); self.claim()
        second = Actuator(Journal(self.path, registry()), "live")
        with self.assertRaises(Refused):
            second.claim("another-claim", "a", worker="another-worker")
        self.assertEqual(second.status()["resources"]["tokens"]["held"], 7)
        second.settle("after-restart", "a", worker="worker", fence=1, status="completed",
                      actual={"tokens": 7, "calls": 1}, observation={"observed": True})
        self.assertEqual(second.status()["resources"]["tokens"]["spent"], 7)

    def test_counterfactual_fork_cannot_duplicate_resource_authority(self):
        self.prepare()
        self.journal.fork("live", "hypothesis", "fork", expected_head=self.journal.head("live").event_id)
        fork = Actuator(self.journal, "hypothesis")
        with self.assertRaises(Refused):
            fork.claim("fork-claim", "a", worker="w")
        with self.assertRaises(Refused):
            fork.configure("resources", {"tokens": 10, "calls": 2}, clock_key="clock")
        self.assertEqual(self.actuator.status()["resources"]["tokens"]["held"], 7)

    def test_overrun_is_reported_and_blocks_new_claims(self):
        self.prepare(reservation={"tokens": 6, "calls": 1})
        self.prepare("prepare-b", "b", reservation={"tokens": 4, "calls": 1})
        self.claim()
        result = self.actuator.settle("overrun", "a", worker="worker", fence=1,
                                      status="completed", actual={"tokens": 9, "calls": 1},
                                      observation={"unexpected_cost": True})
        self.assertTrue(result["overrun"])
        self.assertFalse(result["within_capacity"])
        with self.assertRaises(Refused):
            self.actuator.claim("claim-b", "b", worker="w")
        self.actuator.cancel("cancel-b", "b", reason="reconcile-capacity")
        self.assertTrue(self.actuator.status()["within_capacity"])

    def test_malformed_imported_intents_block_accounting_without_skipping_charges(self):
        self.prepare()
        self.prepare("prepare-b", "b", reservation={"tokens": 1, "calls": 0})
        self.claim()
        self.actuator.settle("settle-a", "a", worker="worker", fence=1, status="completed",
                             actual={"tokens": 4, "calls": 1}, observation={})
        original = self.actuator.status()["intents"]["a"]
        key = self.actuator._key("intent", "a")
        changes = [
            {"actual": None}, {"actual": []}, {"actual": {"tokens": -1, "calls": 1}},
            {"actual": {"tokens": True, "calls": 1}},
            {"actual": {"tokens": 4}},
            {"actual": {"tokens": 4, "calls": 1, "unknown": 9}},
            {"reservation": {"unknown": 1}}, {"reservation": {"tokens": -1, "calls": 1}},
            {"reservation": None}, {"status": "unrecognized"},
            {"status": "uncertain"}, {"status": "canceled"}, {"intent_id": "another"},
        ]
        malformed = [{**original, **change} for change in changes]
        malformed.extend([None, {"status": "completed", "actual": None}])
        for index, record in enumerate(malformed):
            self.mutate("import-" + str(index), **{key: record})
            head = self.journal.head("live")
            operations = [self.actuator.status,
                lambda: self.prepare("blocked-prepare", "new", reservation={"tokens": 1, "calls": 0}),
                lambda: self.actuator.claim("blocked-claim", "b", worker="worker")]
            for operation in operations:
                with self.assertRaises(ContractError) as error:
                    operation()
                self.assertIs(type(error.exception), ContractError)
                self.assertEqual(self.journal.head("live"), head)
        self.mutate("restore-valid-accounting", **{key: original})
        self.assertEqual(self.actuator.status()["resources"]["tokens"],
                         {"capacity": 10, "spent": 4, "held": 1, "available": 5})

    def test_imported_capacity_vectors_are_validated_before_accounting(self):
        key = self.actuator._key("configuration")
        original = self.journal.checkout("live").export()["facts"][key]
        for index, capacities in enumerate((None, [], {"tokens": -1}, {"tokens": True})):
            self.mutate("bad-capacity-" + str(index), **{key: {**original, "capacities": capacities}})
            with self.assertRaises(ContractError) as error:
                self.actuator.status()
            self.assertIs(type(error.exception), ContractError)

    def test_current_head_precondition(self):
        head = self.journal.head("live").event_id
        self.mutate("later", telemetry=1)
        with self.assertRaises(Conflict):
            self.prepare(expected_head=head)

    def test_two_independent_writers_cannot_oversubscribe(self):
        barrier = threading.Barrier(2)
        journals = [Journal(self.path, registry()), Journal(self.path, registry())]
        actuators = [Actuator(j, "live") for j in journals]
        # Both must finish reading the same cut before either commits.
        for journal in journals:
            original = journal.commit
            def synchronized(*args, _original=original, **kwargs):
                barrier.wait(timeout=10)
                return _original(*args, **kwargs)
            journal.commit = synchronized
        def attempt(i):
            try:
                return actuators[i].prepare("race-" + str(i), "intent-" + str(i),
                    action={"op": "inspect"}, decision_id="decision", reservation={"tokens": 7, "calls": 1})
            except Conflict:
                return "conflict"
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(attempt, range(2)))
        self.assertEqual(sum(r == "conflict" for r in results), 1)
        self.assertEqual(self.actuator.status()["resources"]["tokens"]["held"], 7)

    def test_settled_action_cannot_be_charged_twice(self):
        self.prepare(); self.claim()
        result = self.actuator.settle("settle", "a", worker="worker", fence=1,
                                      status="completed", actual={"tokens": 4, "calls": 1}, observation={})
        self.assertEqual(self.actuator.settle("settle", "a", worker="worker", fence=1,
                         status="completed", actual={"tokens": 4, "calls": 1}, observation={}), result)
        with self.assertRaises(Refused):
            self.actuator.settle("settle-again", "a", worker="worker", fence=1,
                                 status="completed", actual={"tokens": 4, "calls": 1}, observation={})


if __name__ == "__main__":
    unittest.main()
