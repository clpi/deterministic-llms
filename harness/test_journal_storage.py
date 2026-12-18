"""Checkpoint/delta persistence and indexed delivery, independently of cache reuse."""
import json
from pathlib import Path
import random
import sqlite3
import tempfile
import threading
import unittest

import incremental_journal as J
import incremental_runtime as R


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.registry = R.Registry().register("total", "1", self.total)

    def tearDown(self):
        self.directory.cleanup()

    @staticmethod
    def total(reader, params):
        return params["scale"] * sum(reader.get(key) for key in reader.keys("v/"))

    def runtime(self, count=64):
        return R.Runtime({**{"v/" + str(i): i for i in range(count)},
                          "padding": "unchanged" * 100},
                         {"total": R.Definition("total", "1", {"scale": 1})},
                         self.registry, scope="main")

    def journal(self, name="journal", interval=4, count=64):
        result = J.Journal(self.root / (name + ".sqlite"), self.registry,
                           checkpoint_interval=interval)
        result.create("main", "genesis", self.runtime(count))
        return result

    def mutate_state(self, journal, state_id, transform):
        with sqlite3.connect(journal.path) as db:
            original = db.execute("SELECT body FROM states WHERE state_id=?", (state_id,)).fetchone()[0]
            changed = transform(json.loads(original))
            db.execute("UPDATE states SET body=? WHERE state_id=?", (R.canonical(changed), state_id))
        return original

    def test_interval_validation_and_small_checkpoint_fallback(self):
        for invalid in (True, 0, -1, 1.5, "32"):
            with self.assertRaises(ValueError):
                J.Journal(self.root / "bad.sqlite", self.registry, checkpoint_interval=invalid)
        journal = J.Journal(self.root / "small.sqlite", R.Registry())
        journal.create("main", "genesis", R.Runtime({}, {}, R.Registry()))
        journal.commit("main", "empty", expected_head="genesis")
        stats = journal.storage_stats()
        self.assertEqual(stats["state_encodings"], {"checkpoints": 2, "deltas": 0})

    def test_periodic_checkpoints_and_storage_reduction(self):
        journal = self.journal()
        for i in range(8):
            journal.commit("main", "e" + str(i), expected_head=journal.head("main").event_id,
                           updates={"v/0": i})
        stats = journal.storage_stats()
        self.assertEqual(stats["state_encodings"], {"checkpoints": 3, "deltas": 6})
        self.assertEqual(stats["maximum_delta_depth"], 3)
        full = self.journal("full", interval=1)
        for i in range(8):
            full.commit("main", "e" + str(i), expected_head=full.head("main").event_id,
                        updates={"v/0": i})
        self.assertEqual(journal.head("main"), full.head("main"))
        self.assertLess(stats["body_bytes"]["states"], full.storage_stats()["body_bytes"]["states"] // 2)
        self.assertEqual(journal.audit_storage()["states"], 9)

    def test_independent_full_and_delta_histories_preserve_all_receipts(self):
        delta, full = self.journal("delta", 5), self.journal("full", 1)
        reference = self.runtime()
        randomizer = random.Random(511)
        for step in range(36):
            event = "event-" + str(step)
            key = "v/" + str(randomizer.randrange(64))
            facts = reference.export()["facts"]
            options = {"updates": {key: randomizer.randrange(-50, 50)}}
            if step % 5 == 1:
                options = {"remove": [key]} if key in facts else {"updates": {key: 3}}
            elif step % 5 == 2:
                options = {"definitions": {"total": R.Definition("total", "1", {"scale": step + 1})}}
            elif step % 5 == 3 and key in facts:
                options = {"updates": {key: facts[key]}}  # Equal values still renew evidence.
            for journal in (delta, full):
                journal.commit("main", event, expected_head=journal.head("main").event_id, **options)
            reference.update(**options)
            self.assertEqual(delta.head("main"), full.head("main"))
            self.assertEqual(delta.checkout("main").export(), reference.export())
            self.assertEqual(delta.evaluate("main", "total")[1].to_record(),
                             reference.cold("total").to_record())
            self.assertEqual(full.evaluate("main", "total")[1].to_record(),
                             reference.cold("total").to_record())
        reopened = J.Journal(delta.path, self.registry)
        self.assertEqual(reopened.replay("main").export(), reference.export())
        self.assertTrue(reopened.audit_storage()["verified"])

    def test_fork_and_tombstone_reintroduction_are_exact(self):
        journal = self.journal(interval=8)
        original = journal.evaluate("main", "v/0")[1]
        journal.commit("main", "remove", expected_head="genesis", remove=["v/0"],
                       remove_definitions=["total"])
        removed = journal.checkout("main").export()
        self.assertIn("v/0", removed["input_stamps"])
        self.assertIn("total", removed["definition_stamps"])
        journal.fork("main", "branch", "fork", expected_head="remove")
        journal.commit("branch", "restore", expected_head="fork", updates={"v/0": 0},
                       definitions={"total": R.Definition("total", "1", {"scale": 1})})
        branch = journal.checkout("branch")
        self.assertEqual(branch.scope, "branch")
        self.assertNotEqual(original.evidence_identity, branch.demand("v/0").evidence_identity)
        self.assertEqual(journal.replay("branch").export(), branch.export())
        self.assertNotIn("v/0", journal.checkout("main").export()["facts"])
        self.assertTrue(journal.audit_storage()["verified"])

    def test_fact_definition_role_change_and_noop_revision(self):
        journal = self.journal(interval=8)
        journal.commit("main", "role", expected_head="genesis", remove_definitions=["total"],
                       updates={"total": None})
        journal.commit("main", "noop", expected_head="role")
        journal.commit("main", "role-back", expected_head="noop", remove=["total"],
                       definitions={"total": R.Definition("total", "1", {"scale": 2})})
        self.assertEqual(journal.replay("main").export(), journal.checkout("main").export())
        self.assertTrue(journal.audit_storage()["verified"])

    def test_reopen_with_different_interval_preserves_old_encodings(self):
        journal = self.journal(interval=32)
        for step in range(3):
            journal.commit("main", str(step), expected_head=journal.head("main").event_id,
                           updates={"v/0": step})
        reopened = J.Journal(journal.path, self.registry, checkpoint_interval=1)
        reopened.commit("main", "checkpoint", expected_head="2", updates={"v/0": 9})
        self.assertEqual(reopened.storage_stats()["state_encodings"], {"checkpoints": 2, "deltas": 3})
        self.assertEqual(reopened.replay("main").export(), reopened.checkout("main").export())

    def test_retry_and_rejected_write_leave_state_records_unchanged(self):
        journal = self.journal()
        first = journal.commit("main", "one", expected_head="genesis", updates={"v/0": 50})
        before = journal.storage_stats()
        self.assertEqual(journal.commit("main", "one", expected_head="genesis", updates={"v/0": 50}), first)
        with self.assertRaises(J.Conflict):
            journal.commit("main", "stale", expected_head="genesis", updates={"v/0": 80})
        with self.assertRaises(ValueError):
            journal.commit("main", "invalid", expected_head="one", remove=["v/missing"])
        self.assertEqual(journal.storage_stats()["records"], before["records"])
        self.assertEqual(journal.head("main"), first)

    def test_sqlite_abort_rolls_back_delta_event_and_head_together(self):
        journal = self.journal()
        initial, before = journal.head("main"), journal.storage_stats()
        with sqlite3.connect(journal.path) as db:
            db.executescript("CREATE TRIGGER reject_event BEFORE INSERT ON events "
                             "WHEN NEW.event_id='abort' BEGIN SELECT RAISE(ABORT,'injected failure'); END;")
        with self.assertRaises(sqlite3.IntegrityError):
            journal.commit("main", "abort", expected_head="genesis", updates={"v/0": 90})
        self.assertEqual(journal.head("main"), initial)
        self.assertEqual(journal.storage_stats()["records"], before["records"])
        self.assertEqual(journal.checkout("main").export(), self.runtime().export())

    def test_two_journals_competing_for_one_head_admit_one_delta(self):
        journal = self.journal()
        other = J.Journal(journal.path, self.registry)
        barrier, outcomes = threading.Barrier(2), []
        def compete(instance, event):
            barrier.wait()
            try:
                head = instance.commit("main", event, expected_head="genesis", updates={"v/0": event})
                outcomes.append(("admitted", head.event_id))
            except J.Conflict:
                outcomes.append(("conflict", event))
        workers = [threading.Thread(target=compete, args=(instance, "candidate-" + str(i)))
                   for i, instance in enumerate((journal, other))]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=10)
            self.assertFalse(worker.is_alive())
        self.assertEqual(sorted(kind for kind, _ in outcomes), ["admitted", "conflict"])
        self.assertEqual(journal.storage_stats()["records"]["states"], 2)
        self.assertEqual(journal.replay("main").export(), journal.checkout("main").export())

    def test_delta_corruption_is_detected_with_warm_cache_and_restart(self):
        journal = self.journal()
        head = journal.commit("main", "delta", expected_head="genesis", updates={"v/0": 5})
        journal.evaluate("main", "total")
        self.mutate_state(journal, head.state_id,
                          lambda d: {**d, "facts": {"set": {"v/0": 500}, "remove": []}})
        for check in (lambda: journal.evaluate("main", "total"),
                      lambda: J.Journal(journal.path, self.registry).checkout("main"),
                      lambda: journal.audit_storage()):
            with self.assertRaises(J.IntegrityError):
                check()

    def test_invalid_delta_schemas_depth_cycles_and_generation_stamps(self):
        journal = self.journal()
        head = journal.commit("main", "delta", expected_head="genesis", updates={"v/0": 5})
        changes = [lambda d: {**d, "extra": 1}, lambda d: {**d, "depth": True},
                   lambda d: {**d, "depth": 2}, lambda d: {**d, "revision": True},
                   lambda d: {**d, "revision": 3}, lambda d: {**d, "scope": "other"},
                   lambda d: {**d, "base": "f" * 64}, lambda d: {**d, "base": head.state_id},
                   lambda d: {**d, "kind": "fork"}, lambda d: {**d, "input_stamps": {}},
                   lambda d: {**d, "facts": {"set": {}, "remove": ["absent"]},
                              "input_stamps": {"absent": "a" * 64}},
                   lambda d: {**d, "facts": {"set": {}, "remove": [1]}},
                   lambda d: {**d, "definitions": {"set": {"bad": {}}, "remove": []}}]
        for change in changes:
            old = self.mutate_state(journal, head.state_id, change)
            with self.assertRaises(J.IntegrityError):
                journal.checkout("main")
            with sqlite3.connect(journal.path) as db:
                db.execute("UPDATE states SET body=? WHERE state_id=?", (old, head.state_id))
        self.assertTrue(journal.audit_storage()["verified"])

    def test_corrupt_base_and_missing_base_cannot_hide_behind_cache(self):
        journal = self.journal()
        initial = journal.head("main")
        journal.commit("main", "delta", expected_head="genesis", updates={"v/0": 5})
        journal.evaluate("main", "total")
        with sqlite3.connect(journal.path) as db:
            original = db.execute("SELECT body FROM states WHERE state_id=?", (initial.state_id,)).fetchone()[0]
            db.execute("UPDATE states SET body='{}' WHERE state_id=?", (initial.state_id,))
        with self.assertRaises(J.IntegrityError):
            journal.evaluate("main", "total")
        with sqlite3.connect(journal.path) as db:
            db.execute("DELETE FROM states WHERE state_id=?", (initial.state_id,))
        with self.assertRaises(J.IntegrityError):
            journal.replay("main")
        with sqlite3.connect(journal.path) as db:
            db.execute("INSERT INTO states VALUES (?,?)", (initial.state_id, original))
        self.assertEqual(journal.evaluate("main", "v/0")[1].value, 5)

    def test_blob_corruption_has_typed_error_for_warm_target_and_ancestor(self):
        journal = self.journal()
        initial = journal.head("main")
        current = journal.commit("main", "delta", expected_head="genesis", updates={"v/0": 5})
        journal.checkout("main")
        for state_id in (current.state_id, initial.state_id):
            with sqlite3.connect(journal.path) as db:
                original = db.execute("SELECT body FROM states WHERE state_id=?", (state_id,)).fetchone()[0]
                db.execute("UPDATE states SET body=? WHERE state_id=?", (sqlite3.Binary(b"{}"), state_id))
            for check in (lambda: journal.checkout("main"),
                          lambda: J.Journal(journal.path, self.registry).checkout("main")):
                with self.assertRaises(J.IntegrityError):
                    check()
            with sqlite3.connect(journal.path) as db:
                db.execute("UPDATE states SET body=? WHERE state_id=?", (original, state_id))
        self.assertEqual(journal.evaluate("main", "v/0")[1].value, 5)

    def legacy(self, corrupt=False):
        path = self.root / "legacy.sqlite"
        runtime = self.runtime()
        body = R.canonical(runtime.export())
        event = {"schema": "prlm.incremental-event.v1", "event_id": "genesis", "branch": "main",
                 "kind": "create", "parent": None, "state_id": J.digest(body),
                 "request": {"kind": "create", "branch": "main", "snapshot": runtime.export()}}
        event_body = R.canonical(event)
        publication = {"schema": "prlm.incremental-publication.v1", "branch": "main",
                       "event_id": "delivery", "head": "genesis", "receipt": runtime.demand("total").to_record()}
        delivery_body = "{}" if corrupt else R.canonical(publication)
        with sqlite3.connect(path) as db:
            db.executescript("CREATE TABLE states(state_id TEXT PRIMARY KEY,body TEXT NOT NULL);"
                             "CREATE TABLE events(event_id TEXT PRIMARY KEY,body TEXT NOT NULL,sha TEXT NOT NULL);"
                             "CREATE TABLE heads(branch TEXT PRIMARY KEY,event_id TEXT NOT NULL,state_id TEXT NOT NULL);"
                             "CREATE TABLE publications(event_id TEXT PRIMARY KEY,body TEXT NOT NULL,sha TEXT NOT NULL);")
            db.execute("INSERT INTO states VALUES (?,?)", (event["state_id"], body))
            db.execute("INSERT INTO events VALUES (?,?,?)", ("genesis", event_body, J.digest(event_body)))
            db.execute("INSERT INTO heads VALUES (?,?,?)", ("main", "genesis", event["state_id"]))
            db.execute("INSERT INTO publications VALUES (?,?,?)", ("delivery", delivery_body, J.digest(delivery_body)))
        return path, runtime, publication

    def test_legacy_database_migrates_without_semantic_identity_changes(self):
        path, runtime, publication = self.legacy()
        journal = J.Journal(path, self.registry)
        self.assertEqual(journal.head("main").state_id, runtime.snapshot_sha256)
        self.assertEqual(journal.publications("main")[0]["publication"], publication)
        journal.commit("main", "new", expected_head="genesis", updates={"v/0": 8})
        self.assertEqual(journal.storage_stats()["state_encodings"], {"checkpoints": 1, "deltas": 1})
        self.assertTrue(journal.audit_storage()["verified"])

    def test_invalid_legacy_publication_rolls_back_routing_migration(self):
        path, _, _ = self.legacy(corrupt=True)
        with self.assertRaises(J.IntegrityError):
            J.Journal(path, self.registry)
        with sqlite3.connect(path) as db:
            self.assertEqual({row[1] for row in db.execute("PRAGMA table_info(publications)")},
                             {"event_id", "body", "sha"})

    def test_fresh_schema_and_routing_migration_rollback_together(self):
        class FailedMigration(J.Journal):
            def _migrate_publications(self, db):
                super()._migrate_publications(db)
                raise J.IntegrityError("injected migration failure")
        path = self.root / "fresh-failure.sqlite"
        with self.assertRaises(J.IntegrityError):
            FailedMigration(path, self.registry)
        with sqlite3.connect(path) as db:
            self.assertEqual(db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall(), [])
        retried = J.Journal(path, self.registry)
        retried.create("main", "genesis", self.runtime())
        self.assertEqual(retried.checkout("main").export(), self.runtime().export())
        self.assertTrue(retried.audit_storage()["verified"])

    def publish_branches(self):
        journal = self.journal()
        for branch in ("other", "third"):
            journal.fork("main", branch, "fork-" + branch, expected_head="genesis")
        for branch in ("main", "other", "third"):
            for index in range(4):
                head, receipt = journal.evaluate(branch, "total")
                journal.publish(branch, branch + "-" + str(index), expected_head=head.event_id, receipt=receipt)
        return journal

    def test_indexed_reads_inspect_only_selected_branch_and_page(self):
        journal = self.publish_branches()
        calls, original = [], journal._publication
        def counted(row):
            calls.append(row[1])
            return original(row)
        journal._publication = counted
        page = journal.publications("other", limit=2)
        self.assertEqual(calls, ["other-0", "other-1"])
        calls.clear()
        following = journal.publications("other", after=page[-1]["sequence"], limit=1)
        self.assertEqual(calls, ["other-2"])
        calls.clear()
        self.assertEqual(journal.latest_publication("main", "total")["publication"]["event_id"], "main-3")
        self.assertEqual(calls, ["main-3"])
        self.assertGreater(following[0]["sequence"], page[-1]["sequence"])
        with sqlite3.connect(journal.path) as db:
            plan = db.execute("EXPLAIN QUERY PLAN SELECT rowid FROM publications WHERE branch=? AND rowid>? ORDER BY rowid LIMIT 2",
                              ("other", 0)).fetchall()
            self.assertTrue(any("publication_branch" in row[3] for row in plan))

    def test_unrelated_corrupt_branch_does_not_block_healthy_deliveries(self):
        journal = self.publish_branches()
        with sqlite3.connect(journal.path) as db:
            db.execute("UPDATE publications SET body='{}' WHERE event_id='other-0'")
        self.assertEqual(len(journal.publications("main")), 4)
        self.assertEqual(journal.latest_publication("main", "total")["publication"]["event_id"], "main-3")
        with self.assertRaises(J.IntegrityError):
            journal.publications("other")
        with self.assertRaises(J.IntegrityError):
            journal.audit_storage()

    def test_routing_mismatch_is_detected_on_selected_reads_and_full_audit(self):
        journal = self.publish_branches()
        with sqlite3.connect(journal.path) as db:
            db.execute("UPDATE publications SET branch='hidden' WHERE event_id='main-0'")
        self.assertEqual(len(journal.publications("main")), 3)
        for check in (lambda: journal.publications("hidden"),
                      lambda: journal.publication("main-0"), lambda: journal.audit_storage()):
            with self.assertRaises(J.IntegrityError):
                check()

    def test_full_audit_reexecutes_self_consistent_historical_receipt(self):
        journal = self.publish_branches()
        with sqlite3.connect(journal.path) as db:
            record = json.loads(db.execute("SELECT body FROM publications WHERE event_id='main-0'").fetchone()[0])
            receipt = record["receipt"]
            receipt["value"] = -1
            bound = {k: receipt[k] for k in ("node_id", "value", "definition", "definition_stamp", "dependencies")}
            receipt["evidence_identity"] = J.digest(R.canonical(bound))
            body = R.canonical(record)
            db.execute("UPDATE publications SET body=?,sha=? WHERE event_id='main-0'", (body, J.digest(body)))
        # Structure/hash checks alone do not establish evaluator truth.
        self.assertEqual(journal.publication("main-0")["publication"]["receipt"]["value"], -1)
        with self.assertRaises(J.IntegrityError):
            journal.audit_storage()


if __name__ == "__main__":
    unittest.main()
