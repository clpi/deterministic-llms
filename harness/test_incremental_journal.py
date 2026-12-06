"""Durability, replay and local publication controls for incremental contexts."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import incremental_journal as J
import incremental_runtime as R


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "journal.sqlite"
        self.calls = []
        self.registry = R.Registry()
        def double(reader, params):
            self.calls.append("double")
            return reader.get("x") * params["scale"]
        self.registry.register("double", "1", double)
        self.runtime = R.Runtime({"x": 3, "unrelated": 0},
            {"output": R.Definition("double", "1", {"scale": 2})}, self.registry, scope="main")
        self.journal = J.Journal(self.path, self.registry)
        self.initial = self.journal.create("main", "genesis", self.runtime)

    def tearDown(self):
        self.temp.cleanup()

    def test_replay_deltas_restart_and_definition_change(self):
        self.journal.evaluate("main", "output")
        first = self.journal.commit("main", "change-x", expected_head="genesis", updates={"x": 4})
        second = self.journal.commit("main", "change-scale", expected_head=first.event_id,
                                    definitions={"output": R.Definition("double", "1", {"scale": 3})})
        head, receipt = self.journal.evaluate("main", "output")
        self.assertEqual(head, second)
        self.assertEqual(receipt.value, 12)
        reopened = J.Journal(self.path, self.registry)
        replayed = reopened.replay("main")
        self.assertEqual(replayed.demand("output").to_record(), receipt.to_record())
        self.assertEqual(reopened.checkout("main").export(), replayed.export())

    def test_retry_is_original_outcome_and_changed_bytes_refused(self):
        first = self.journal.commit("main", "update", expected_head="genesis", updates={"x": 4})
        second = self.journal.commit("main", "later", expected_head="update", updates={"x": 5})
        self.assertEqual(self.journal.commit("main", "update", expected_head="genesis", updates={"x": 4}), first)
        self.assertEqual(self.journal.head("main"), second)
        with self.assertRaises(J.Conflict):
            self.journal.commit("main", "update", expected_head="genesis", updates={"x": 40})

    def test_stale_compare_and_swap_and_invalid_delta_leave_head_unchanged(self):
        first = self.journal.commit("main", "one", expected_head="genesis", updates={"x": 4})
        with self.assertRaises(J.Conflict):
            self.journal.commit("main", "stale", expected_head="genesis", updates={"x": 5})
        with self.assertRaises(ValueError):
            self.journal.commit("main", "invalid", expected_head="one", updates={"x": 6}, remove=("x",))
        self.assertEqual(self.journal.head("main"), first)
        self.assertEqual(self.journal.replay("main").demand("output").value, 8)
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM events").fetchone()[0], 2)

    def test_fork_is_independent_and_replays_parent_lineage(self):
        fork = self.journal.fork("main", "experiment", "fork", expected_head="genesis")
        changed = self.journal.commit("experiment", "counterfactual", expected_head=fork.event_id, updates={"x": 9})
        self.assertEqual(self.journal.evaluate("main", "output")[1].value, 6)
        self.assertEqual(self.journal.evaluate("experiment", "output")[1].value, 18)
        replayed = self.journal.replay("experiment")
        self.assertEqual(replayed.scope, "experiment")
        self.assertEqual(replayed.demand("output").value, 18)
        self.assertEqual(self.journal.head("experiment"), changed)
        with self.assertRaises(J.Conflict):
            self.journal.fork("main", "experiment", "another-fork", expected_head="genesis")

    def test_unrelated_change_recertifies_without_evaluator_execution(self):
        _, original = self.journal.evaluate("main", "output")
        initial_calls = len(self.calls)
        current = self.journal.commit("main", "unrelated", expected_head="genesis", updates={"unrelated": 1})
        head, fresh = self.journal.recertify("main", original)
        self.assertEqual(head, current)
        self.assertEqual(fresh.evidence_identity, original.evidence_identity)
        self.assertNotEqual(fresh.snapshot_sha256, original.snapshot_sha256)
        self.assertEqual(len(self.calls), initial_calls)
        record = self.journal.publish("main", "publish", expected_head=head.event_id, receipt=fresh)
        self.assertEqual(record["receipt"], fresh.to_record())
        self.assertEqual(self.journal.publish("main", "publish", expected_head=head.event_id, receipt=fresh), record)

    def test_equal_value_reassertion_changes_evidence_and_blocks_old_receipt(self):
        _, original = self.journal.evaluate("main", "output")
        self.journal.commit("main", "reassert", expected_head="genesis", updates={"x": 3})
        fresh = self.journal.evaluate("main", "output")[1]
        self.assertEqual(fresh.value, original.value)
        self.assertNotEqual(fresh.evidence_identity, original.evidence_identity)
        with self.assertRaises(J.StaleEvidence):
            self.journal.recertify("main", original)
        with self.assertRaises(J.StaleEvidence):
            self.journal.publish("main", "old", expected_head="reassert", receipt=original)

    def test_tampered_receipt_and_wrong_scope_refused(self):
        _, original = self.journal.evaluate("main", "output")
        forged = replace(original, _value="999")
        with self.assertRaises(J.StaleEvidence):
            self.journal.publish("main", "forged", expected_head="genesis", receipt=forged)
        self.journal.fork("main", "other", "fork", expected_head="genesis")
        with self.assertRaises(J.StaleEvidence):
            self.journal.recertify("other", original)

    def test_publication_key_cannot_be_reused_as_input_event(self):
        _, receipt = self.journal.evaluate("main", "output")
        self.journal.publish("main", "same", expected_head="genesis", receipt=receipt)
        with self.assertRaises(J.Conflict):
            self.journal.commit("main", "same", expected_head="genesis", updates={"x": 4})
        with self.assertRaises(J.Conflict):
            self.journal.publish("main", "genesis", expected_head="genesis", receipt=receipt)

    def test_mutating_checkout_cannot_change_persisted_state(self):
        checkout = self.journal.checkout("main")
        checkout.update({"x": 90})
        self.assertEqual(self.journal.evaluate("main", "output")[1].value, 6)
        self.assertEqual(self.journal.replay("main").demand("output").value, 6)

    def test_corrupt_snapshot_rejected_even_with_warm_cache(self):
        self.journal.evaluate("main", "output")
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE states SET body='{}' WHERE state_id=?", (self.initial.state_id,))
        with self.assertRaises(J.IntegrityError):
            self.journal.evaluate("main", "output")
        with self.assertRaises(J.IntegrityError):
            J.Journal(self.path, self.registry).replay("main")

    def test_rehashed_changed_delta_cannot_replay_to_original_snapshot(self):
        self.journal.commit("main", "updated", expected_head="genesis", updates={"x": 4})
        with sqlite3.connect(self.path) as db:
            event = json.loads(db.execute("SELECT body FROM events WHERE event_id='updated'").fetchone()[0])
            event["request"]["updates"]["x"] = 50
            body = J.canonical(event)
            db.execute("UPDATE events SET body=?,sha=? WHERE event_id='updated'",
                       (body, hashlib.sha256(body.encode()).hexdigest()))
        with self.assertRaises(J.IntegrityError):
            self.journal.replay("main")

    def test_head_must_match_event_branch_and_state(self):
        self.journal.fork("main", "other", "fork", expected_head="genesis")
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE heads SET event_id='fork' WHERE branch='main'")
        with self.assertRaises(J.IntegrityError):
            self.journal.head("main")

    def test_registry_changes_do_not_depend_on_process_cache(self):
        self.journal.evaluate("main", "output")
        self.registry.register("later", "1", lambda reader, params: 42)
        definition = {"later-output": R.Definition("later", "1")}
        with self.assertRaises(ValueError):
            self.journal.commit("main", "later", expected_head="genesis", definitions=definition)
        # Evicting ephemeral cached state cannot change admitted implementations.
        self.journal._cache.clear()
        with self.assertRaises(ValueError):
            self.journal.commit("main", "later", expected_head="genesis", definitions=definition)
        self.assertEqual(self.journal.head("main"), self.initial)

    def test_malformed_rehashed_event_request_has_typed_integrity_error(self):
        with sqlite3.connect(self.path) as db:
            event = json.loads(db.execute("SELECT body FROM events WHERE event_id='genesis'").fetchone()[0])
            event["request"] = []
            body = J.canonical(event)
            db.execute("UPDATE events SET body=?,sha=? WHERE event_id='genesis'",
                       (body, hashlib.sha256(body.encode()).hexdigest()))
        with self.assertRaises(J.IntegrityError):
            self.journal.replay("main")

    def test_definition_missing_defaulted_field_is_not_admitted_during_replay(self):
        # Constructor default params=None must not forgive a malformed stored
        # schema, even if applying the coerced definition would yield the exact
        # previously stored state and pass its hash/snapshot comparison.
        self.journal.commit("main", "definition", expected_head="genesis",
                            definitions={"output": R.Definition("double", "1")})
        with sqlite3.connect(self.path) as db:
            event = json.loads(db.execute("SELECT body FROM events WHERE event_id='definition'").fetchone()[0])
            del event["request"]["definitions"]["output"]["params"]
            body = J.canonical(event)
            db.execute("UPDATE events SET body=?,sha=? WHERE event_id='definition'",
                       (body, hashlib.sha256(body.encode()).hexdigest()))
        with self.assertRaises(J.IntegrityError):
            self.journal.replay("main")

    def test_malformed_nested_replay_payload_has_typed_integrity_error(self):
        self.journal.commit("main", "updated", expected_head="genesis", updates={"x": 4})
        with sqlite3.connect(self.path) as db:
            event = json.loads(db.execute("SELECT body FROM events WHERE event_id='updated'").fetchone()[0])
            event["request"]["definitions"] = []
            body = J.canonical(event)
            db.execute("UPDATE events SET body=?,sha=? WHERE event_id='updated'",
                       (body, hashlib.sha256(body.encode()).hexdigest()))
        with self.assertRaises(J.IntegrityError):
            self.journal.replay("main")


if __name__ == "__main__":
    unittest.main()
