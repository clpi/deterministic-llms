"""Operational convergence of legacy observations and one current Journal."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import incremental_journal as J
import incremental_runtime as R
import journal_inference as I
import live_context as C
from reactive_execution import Refused
import selective_policy as S


INTERPRETATION = {"canonicalizer": {"name": "exact-json-answer", "version": "1"},
                  "verifier": {"name": "none", "version": "1"}}


def source_context(problem="6*7", model=None):
    return C.Context({"problem": problem, "model": {"revision": "pinned"} if model is None else model,
                      "display": "unrelated"},
                     {"answer": C.Node(("problem", "model"), {"adapter": "deterministic-control"})})


def spec(slot="a", *, bound=4, interpretation=None):
    return {"facts": {"problem": "problem", "model": "model", "display": "display"},
            "nodes": {"answer": {"dependencies": ["problem", "model"], "descriptor": {"adapter": "deterministic-control"}}},
            "target": "answer", "action_id": slot, "worst_case_cost": bound, "cost_unit": "tokens",
            "invocation": {"seed": slot}, "interpretation_key": "interpretation",
            "interpretation": deepcopy(INTERPRETATION if interpretation is None else interpretation), "guards": ["allow"]}


def legacy_record(slot="a", *, cost=2, answer="42", context=None, bound=4):
    context = source_context() if context is None else context
    identity = {"schema": "prlm.live-action.v1", "node_sha256": context.fingerprint("answer"),
                "action_id": slot, "worst_case_cost": bound, "cost_unit": "tokens", "invocation": {"seed": slot}}
    observation = asdict(S.Observation("original:" + slot, answer, answer, cost))
    observation["raw"] = {"tokens": [42, 7], "model": {"revision": "pinned"}}
    return {"schema": "prlm.live-observation.v1", "action_key": C.digest(identity),
            "identity": identity, "observation": observation}


class JournalInferenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="prlm-journal-inference-", dir="/tmp")
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "shared.sqlite"
        self.registry = I.install(R.Registry())
        self.journal = J.Journal(self.path, self.registry)
        self.journal.create("live", "genesis", R.Runtime({"problem": "6*7", "model": {"revision": "pinned"},
            "display": "unrelated", "allow": True, "interpretation": INTERPRETATION,
            "policy": asdict(S.Policy("two", 12, min_votes=2, cost_unit="tokens"))}, {}, self.registry, scope="live"))
        self.bridge = I.Bridge(self.journal, "live")
        self.bridge.actuator.configure("resources", {"tokens": 30})
        self.bridge.configure("configure-a", "a", spec())

    def mutate(self, event, **facts):
        self.journal.commit("live", event, expected_head=self.journal.head("live").event_id, updates=facts)

    def import_record(self, event="import-a", slot="a", record=None, context=None, interpretation=None):
        context = source_context() if context is None else context
        return self.bridge.import_observation(event, slot, legacy_record(slot) if record is None else record,
            context=json.loads(C.canonical(context.to_dict())), source="retained-test-artifact",
            original_interpretation=INTERPRETATION if interpretation is None else interpretation)

    def prepare_claim(self):
        prepared = self.bridge.prepare("prepare-a", "attempt-a", "a")
        claim = self.bridge.claim("claim-a", "attempt-a", worker="driver")
        return prepared, claim

    def finish(self, *, event="settle-a", cost=2, observation=None, status="completed", fence=1):
        observation = asdict(S.Observation("original:a", "42", "42", cost)) if observation is None else observation
        return self.bridge.settle(event, "attempt-a", worker="driver", fence=fence, status=status,
                                  observation=observation, actual_cost=cost)

    def test_legacy_bytes_ids_sidecars_and_costs_survive_shared_admission(self):
        record = legacy_record()
        admitted = self.import_record(record=record)
        current = self.bridge.current("a").value
        self.assertEqual(current["observation"]["evidence_id"], "original:a")
        self.assertEqual(current["logical_consumed_cost"], 2)
        self.assertEqual(current["new_consumed_cost"], 0)
        self.assertFalse(current["independent_sample"])
        self.assertEqual(admitted["record_sha256"], C.digest(record))
        facts = self.journal.checkout("live").export()["facts"]
        envelope = facts[I._record_key("inference", current["action"])]
        self.assertEqual(C.canonical(envelope["record"]), C.canonical(record))
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["spent"], 0)

    def test_import_retry_is_historical_and_changed_bytes_conflict(self):
        original = self.import_record()
        self.mutate("revoke", allow=False)
        head = self.journal.head("live")
        self.assertEqual(self.import_record(), original)
        self.assertEqual(self.journal.head("live"), head)
        with self.assertRaises(J.Conflict):
            self.import_record(record=legacy_record(cost=3))
        self.assertEqual(self.bridge.current("a").value["status"], "deny")

    def test_source_changes_require_matching_evidence_but_unrelated_edits_reuse(self):
        self.import_record()
        original = self.bridge.current("a")
        self.mutate("display", display="new display")
        self.assertEqual(self.bridge.current("a").evidence_identity, original.evidence_identity)
        self.mutate("new-problem", problem="7*7")
        self.assertEqual(self.bridge.current("a").value["status"], "missing")
        with self.assertRaisesRegex(R.ContractError, "different dependencies"):
            self.import_record("stale-import")
        self.mutate("rollback", problem="6*7")
        self.assertEqual(self.bridge.current("a").value["observation"], original.value["observation"])

    def test_legacy_wrong_context_and_malformed_record_refused_atomically(self):
        head = self.journal.head("live")
        with self.assertRaises(R.ContractError):
            self.import_record(context=source_context("wrong"))
        record = legacy_record(); record["observation"]["consumed_cost"] = 5
        with self.assertRaises(S.ContractViolation):
            self.import_record(record=record)
        self.assertEqual(self.journal.head("live"), head)

    def test_verifier_change_does_not_relabel_historical_observation(self):
        self.import_record()
        changed = deepcopy(INTERPRETATION); changed["verifier"]["version"] = "2"
        self.mutate("new-verifier", interpretation=changed)
        self.assertEqual(self.bridge.current("a").value["status"], "deny")
        self.bridge.configure("configure-v2", "a", spec(interpretation=changed))
        with self.assertRaisesRegex(R.ContractError, "original observation interpretation"):
            self.import_record("old-semantics")
        with self.assertRaisesRegex(R.ContractError, "cannot be relabeled"):
            self.import_record("relabel", interpretation=changed)

    def test_new_execution_and_replay_use_one_pool(self):
        prepared, claim = self.prepare_claim()
        self.assertEqual(claim["action"], prepared["action"])
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["held"], 4)
        result = self.finish()
        self.assertTrue(result["admitted"]); self.assertTrue(result["current_eligible"])
        totals = self.bridge.actuator.status()["resources"]["tokens"]
        self.assertEqual((totals["spent"], totals["held"]), (2, 0))
        for _ in range(3):
            self.assertEqual(self.bridge.current("a").value["new_consumed_cost"], 0)
        with self.assertRaises(Refused):
            self.bridge.prepare("new-execution", "new-attempt", "a")
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["spent"], 2)

    def test_restart_retry_settles_once_and_audits(self):
        self.prepare_claim()
        result = self.finish()
        self.journal = J.Journal(self.path, I.install(R.Registry()))
        self.bridge = I.Bridge(self.journal, "live")
        self.assertEqual(self.finish(), result)
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["spent"], 2)
        self.assertTrue(self.journal.audit_storage()["verified"])

    def test_outstanding_work_cannot_be_duplicated(self):
        self.prepare_claim()
        with self.assertRaises(Refused):
            self.bridge.prepare("duplicate-work", "attempt-b", "a")
        self.bridge.settle("uncertain-a", "attempt-a", worker="driver", fence=1,
                           status="uncertain", observation={"timeout": True})
        with self.assertRaises(Refused):
            self.bridge.prepare("another-duplicate", "attempt-c", "a")
        with self.assertRaises(Refused):
            self.bridge.cancel("bad-cancel", "attempt-a", reason="unknown is not free")
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["held"], 4)
        self.finish(event="known-after-timeout")
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["held"], 0)

    def test_revoke_after_prepare_blocks_claim(self):
        self.bridge.prepare("prepare-a", "attempt-a", "a")
        self.mutate("revoke", allow=False)
        with self.assertRaises(Refused):
            self.bridge.claim("claim-a", "attempt-a", worker="driver")
        self.bridge.cancel("cancel-a", "attempt-a", reason="permission revoked")
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["held"], 0)

    def test_stale_completion_keeps_cost_and_old_evidence_but_cannot_publish(self):
        self.prepare_claim()
        self.mutate("revoke", allow=False, problem="different")
        result = self.finish()
        self.assertTrue(result["admitted"]); self.assertFalse(result["current_eligible"])
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["spent"], 2)
        with self.assertRaises(Refused):
            self.bridge.publish("forbidden-publication", self.bridge.key("current", "a"))
        self.mutate("restore", allow=True, problem="6*7")
        self.assertEqual(self.bridge.current("a").value["observation"]["evidence_id"], "original:a")

    def test_failed_durability_retains_liability_and_recovery_payload(self):
        self.prepare_claim()
        with patch.object(self.journal, "commit", side_effect=OSError("disk failure")):
            with self.assertRaises(I.SettlementPending) as error:
                self.finish()
        self.assertEqual(error.exception.recovery["actual_cost"], 2)
        self.assertEqual(error.exception.recovery["observation"]["evidence_id"], "original:a")
        totals = self.bridge.actuator.status()["resources"]["tokens"]
        self.assertEqual((totals["spent"], totals["held"]), (0, 4))
        self.assertEqual(self.bridge.current("a").value["status"], "missing")
        self.finish()
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["spent"], 2)

    def test_malformed_and_overrun_outputs_are_charged_without_qualification(self):
        self.prepare_claim()
        result = self.finish(cost=6)
        self.assertFalse(result["admitted"])
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["spent"], 6)
        self.assertEqual(self.bridge.current("a").value["status"], "missing")

    def test_wrong_fence_never_commits_observation_or_cost(self):
        self.prepare_claim()
        with self.assertRaises(Refused):
            self.finish(fence=2)
        self.assertEqual(self.bridge.current("a").value["status"], "missing")
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["held"], 4)

    def test_ordered_selective_prefix_retains_logical_cost_without_future_reads(self):
        self.import_record()
        for slot in ("b", "future"):
            self.bridge.configure("configure-" + slot, slot, spec(slot))
        self.import_record("import-b", "b")
        result = self.bridge.selective("selection-config", "answer", policy_key="policy", slots=["a", "b", "future"], guards=["allow"])
        runtime = self.journal.checkout("live")
        current = runtime.demand(result["node"])
        self.assertEqual(current.value["decision"]["status"], "accepted")
        self.assertEqual(current.value["decision"]["evidence_ids"], ["original:a", "original:b"])
        self.assertEqual(current.value["logical_consumed_cost"], 4)
        self.assertEqual(current.value["new_consumed_cost"], 0)
        self.assertNotIn(self.bridge.key("current", "future"), [dependency.key for dependency in current.dependencies])
        self.bridge.publish("answer-publication", result["node"])
        self.mutate("revoke", allow=False)
        self.assertEqual(self.journal.checkout("live").demand(result["node"]).value["status"], "denied")

    def test_zero_budget_reads_no_observations(self):
        self.mutate("zero", policy=asdict(S.Policy("zero", 0, cost_unit="tokens")))
        result = self.bridge.selective("selection-config", "answer", policy_key="policy", slots=["a"], guards=["allow"])
        current = self.journal.checkout("live").demand(result["node"])
        self.assertEqual(current.value["decision"]["action_ids"], [])
        self.assertNotIn(self.bridge.key("current", "a"), [dependency.key for dependency in current.dependencies])

    def test_missing_required_observation_is_unavailable_not_synthetic_fresh_error(self):
        result = self.bridge.selective("selection-config", "answer", policy_key="policy", slots=["a"], guards=["allow"])
        current = self.journal.checkout("live").demand(result["node"]).value
        self.assertEqual(current["status"], "unavailable")
        self.assertIsNone(current["decision"])
        self.assertEqual(self.bridge.actuator.status()["resources"]["tokens"]["spent"], 0)

    def test_policy_and_observation_example_runs_in_one_journal(self):
        from journal_inference_example import run
        with tempfile.TemporaryDirectory(prefix="prlm-composed-bridge-", dir="/tmp") as directory:
            result = run(directory)
        self.assertEqual(result["callback_calls"], 1)
        self.assertEqual(result["policy_query_new_expansions"], 0)
        self.assertTrue(result["logical_decisions_equal"])
        self.assertTrue(result["stale_policy_withdraws_observation"])
        self.assertTrue(result["journal_audit"]["verified"])


if __name__ == "__main__":
    unittest.main()
