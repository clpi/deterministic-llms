"""Adversarial admission tests across old cache identities and current authority."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import incremental_runtime as R
from incremental_journal import Journal
import journal_inference as Q
import live_context as C
from reactive_execution import Actuator, Refused
import selective_policy as S


INTERPRETATION = {"canonicalizer": {"name": "answer-equivalence", "version": "1"},
                  "verifier": {"name": "fixture-observation", "version": "1"}}


class JournalInferenceAdversary(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        def failed_source(reader, params):
            raise RuntimeError("external source evaluator unavailable")
        self.registry = Q.install(R.Registry().register("failed-source", "1", failed_source))
        self.journal = Journal(Path(self.directory.name) / "audit.sqlite", self.registry)
        runtime = R.Runtime({"prompt": "snowman: ☃", "permit": True, "semantics": INTERPRETATION,
                             "policy": asdict(S.Policy("one-current-vote", 9, max_actions=2, min_votes=1,
                                                       min_share="1", min_margin=1))}, {}, self.registry,
                            scope="inference-adversary")
        self.journal.create("live", "genesis", runtime)
        self.actuator = Actuator(self.journal, "live")
        self.actuator.configure("capacities", {"generated_tokens": 20})
        self.bridge = Q.Bridge(self.journal, "live")

    def tearDown(self):
        self.directory.cleanup()

    def spec(self, action_id):
        return {"facts": {"text": "prompt"},
                "nodes": {"answer": {"dependencies": ["text"], "descriptor": {"operation": "completion"}}},
                "target": "answer", "action_id": action_id, "worst_case_cost": 3,
                "cost_unit": "generated_tokens", "invocation": {"seed": 19, "model": "literal-fixture"},
                "interpretation_key": "semantics", "interpretation": INTERPRETATION, "guards": ["permit"]}

    def source(self, action_id):
        spec = self.spec(action_id)
        context = C.Context({"text": "snowman: ☃"}, {"answer": C.Node(("text",), {"operation": "completion"})})
        identity = {"schema": "prlm.live-action.v1", "node_sha256": context.fingerprint("answer"),
                    **{key: spec[key] for key in ("action_id", "worst_case_cost", "cost_unit", "invocation")}}
        record = {"schema": "prlm.live-observation.v1", "action_key": C.digest(identity), "identity": identity,
                  "observation": asdict(S.Observation("realized:" + action_id, "42", "snowman: ☃; 42", 1))}
        return context, record

    def install(self, slot, action_id, event=None):
        event = slot if event is None else event
        self.bridge.configure("configure-" + event, slot, self.spec(action_id))
        context, record = self.source(action_id)
        self.bridge.import_observation("import-" + event, slot, record,
                                       context=json.loads(C.canonical(context.to_dict())), source="legacy:fixture",
                                       original_interpretation=INTERPRETATION)
        return context, record

    def test_changed_action_manifest_cannot_turn_into_fabricated_model_error(self):
        self.install("first", "original-first")
        self.install("second", "original-second")
        node = self.bridge.selective("selective", "answer", policy_key="policy",
                                     slots=["first", "second"], guards=["permit"])["node"]
        self.install("first", "reconfigured-first", "changed")
        # The old declaration still names original-first. It must not replace
        # a current-admission failure with synthetic evidence error:original-first
        # and a logical charge, then claim the remaining prefix is current.
        try:
            result = self.journal.checkout("live").demand(node).value
        except S.ContractViolation:
            return  # Typed contract refusal must escape the legacy catch-all.
        self.assertNotEqual(result["status"], "current")
        self.assertIsNone(result["decision"])

    def test_revocation_between_prepare_and_claim_prevents_dispatch(self):
        self.bridge.configure("configure", "first", self.spec("fresh"))
        attempt = self.bridge.prepare("prepare", "attempt", "first")
        head = self.journal.head("live")
        self.journal.commit("live", "revoke", expected_head=head.event_id, updates={"permit": False})
        with self.assertRaises(Refused):
            self.bridge.claim("claim", "attempt", worker="worker")
        status = self.actuator.status()["resources"]["generated_tokens"]
        self.assertEqual(status["spent"], 0)
        self.assertEqual(status["held"], 3)
        self.bridge.cancel("cancel", "attempt", reason="authority-revoked")
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["held"], 0)
        self.assertEqual(attempt["action"]["identity"]["action_id"], "fresh")

    def test_foreign_realization_cannot_acquire_same_current_action_key(self):
        self.bridge.configure("configure", "first", self.spec("fresh"))
        context, record = self.source("different-action")
        head = self.journal.head("live")
        with self.assertRaises(R.ContractError):
            self.bridge.import_observation("bad-import", "first", record,
                                            context=json.loads(C.canonical(context.to_dict())), source="legacy:fixture",
                                            original_interpretation=INTERPRETATION)
        self.assertEqual(head, self.journal.head("live"))
        self.assertEqual(self.bridge.current("first").value["status"], "missing")

    def test_semantic_evaluator_failure_cannot_block_known_resource_settlement(self):
        self.bridge.configure("configure", "first", self.spec("fresh"))
        self.bridge.prepare("prepare", "attempt", "first")
        claim = self.bridge.claim("claim", "attempt", worker="worker")
        head = self.journal.head("live")
        self.journal.commit("live", "source-broken", expected_head=head.event_id, remove=["prompt"],
                            definitions={"prompt": R.Definition("failed-source", "1", {})})
        observed = asdict(S.Observation("realized:fresh", "42", "42", 1))
        result = self.bridge.settle("settle", "attempt", worker="worker", fence=claim["fence"],
                                    status="completed", observation=observed, actual_cost=1)
        self.assertEqual(result["new_consumed_cost"], 1)
        self.assertFalse(result["current_eligible"])
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["spent"], 1)
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["held"], 0)
        self.journal.audit_storage()

    def test_new_execution_cannot_be_reimported_as_a_new_verifier_result(self):
        self.bridge.configure("configure", "first", self.spec("fresh"))
        self.bridge.prepare("prepare", "attempt", "first")
        claim = self.bridge.claim("claim", "attempt", worker="worker")
        context, record = self.source("fresh")
        self.bridge.settle("settle", "attempt", worker="worker", fence=claim["fence"],
                           status="completed", observation=record["observation"], actual_cost=1)
        changed = R.clone(INTERPRETATION)
        changed["verifier"]["version"] = "2"
        head = self.journal.head("live")
        self.journal.commit("live", "new-semantics", expected_head=head.event_id, updates={"semantics": changed})
        spec = self.spec("fresh")
        spec["interpretation"] = changed
        self.bridge.configure("configure-new", "second", spec)
        head = self.journal.head("live")
        with self.assertRaises(R.ContractError):
            self.bridge.import_observation("relabel", "second", record,
                                            context=json.loads(C.canonical(context.to_dict())),
                                            source="copied-from-fresh-execution", original_interpretation=changed)
        self.assertEqual(head, self.journal.head("live"))
        self.assertEqual(self.bridge.current("second").value["status"], "missing")
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["spent"], 1)

    def test_non_ascii_legacy_canonical_bytes_and_vote_identity_survive_restart(self):
        context, record = self.install("first", "original")
        original = C.canonical(record)
        self.assertNotEqual(original, R.canonical(record).encode())
        reopened = Q.Bridge(Journal(Path(self.directory.name) / "audit.sqlite", self.registry), "live")
        current = reopened.current("first").value
        self.assertEqual(current["legacy_record_sha256"], C.digest(record))
        self.assertEqual(current["observation"]["evidence_id"], "realized:original")
        self.assertEqual(current["logical_consumed_cost"], 1)
        self.assertEqual(current["new_consumed_cost"], 0)
        self.assertEqual(current["origin"]["context_sha256"], context.sha256)
        self.assertEqual(self.actuator.status()["resources"]["generated_tokens"]["spent"], 0)
        self.journal.audit_storage()


if __name__ == "__main__":
    unittest.main()
