import pathlib
import sqlite3
import tempfile
import unittest

from incremental_runtime import ContractError, Definition, Registry, Runtime, canonical
from incremental_journal import Conflict, IntegrityError, Journal
from reactive_watch import Watcher, install


class WatchTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.directory.name) / "state.sqlite"
        self.registry = install(Registry())
        self.registry.register("double", "1", lambda r, p: r.get("number") * 2)
        self.journal = Journal(self.path, self.registry)
        self.journal.create("main", "genesis", Runtime({"number": 2, "nullable": None},
            {"double": Definition("double", "1", {})}, self.registry, scope="main"))
        self.watcher = Watcher(self.journal, "main")

    def tearDown(self):
        self.directory.cleanup()

    def change(self, event, updates=None, remove=()):
        self.journal.commit("main", event, expected_head=self.journal.head("main").event_id,
                            updates=updates, remove=remove)

    def test_atomic_bundle_and_current_receipt(self):
        self.watcher.subscribe("subscribe", "values", ["number", "double"])
        result = self.watcher.refresh()
        self.assertEqual(len(result), 1)
        publication = result[0]["publication"]
        self.assertEqual(publication["receipt"]["value"],
                         {"double": {"present": True, "value": 4}, "number": {"present": True, "value": 2}})
        current = self.journal.evaluate("main", publication["receipt"]["node_id"])[1]
        self.assertEqual(canonical(current.to_record()), canonical(publication["receipt"]))
        self.assertEqual(self.watcher.refresh(), [])

    def test_value_and_evidence_modes(self):
        self.watcher.subscribe("sub-value", "value", ["double"], observe="value")
        self.watcher.subscribe("sub-evidence", "evidence", ["double"], observe="evidence")
        self.assertEqual(len(self.watcher.refresh()), 2)
        self.change("same-value-new-assertion", {"number": 2})
        result = self.watcher.refresh()
        self.assertEqual(len(result), 1)
        self.assertIn('"evidence"', result[0]["publication"]["receipt"]["node_id"])
        self.change("irrelevant", {"telemetry": 7})
        self.assertEqual(self.watcher.refresh(), [])

    def test_poll_replay_cursor_restart(self):
        self.watcher.subscribe("subscribe", "values", ["double"])
        first = self.watcher.refresh()[0]
        self.change("changed", {"number": 3})
        second = self.watcher.refresh()[0]
        recovered = Watcher(Journal(self.path, self.registry), "main")
        self.assertEqual(recovered.poll("values", after=first["sequence"]), [second])
        self.assertEqual(recovered.poll("values", after=first["sequence"]), [second])
        self.assertEqual(recovered.refresh(), [])

    def test_restart_reconciles_committed_but_unpublished_change(self):
        self.watcher.subscribe("subscribe", "values", ["double"])
        self.watcher.refresh()
        self.change("changed", {"number": 9})
        # Simulated crash between source commit and watcher refresh.
        recovered = Watcher(Journal(self.path, self.registry), "main")
        result = recovered.refresh()
        self.assertEqual(result[0]["publication"]["receipt"]["value"]["double"]["value"], 18)

    def test_missing_differs_from_present_null(self):
        self.watcher.subscribe("subscribe", "values", ["nullable"])
        self.watcher.refresh()
        self.change("removed", remove=("nullable",))
        result = self.watcher.refresh()
        self.assertEqual(result[0]["publication"]["receipt"]["value"]["nullable"],
                         {"present": False, "value": None})

    def test_source_write_race_refuses_stale_publication(self):
        self.watcher.subscribe("subscribe", "values", ["double"])
        publish = self.journal.publish
        def racing(*args, **kwargs):
            self.change("race", {"number": 7})
            return publish(*args, **kwargs)
        self.journal.publish = racing
        with self.assertRaises(Conflict):
            self.watcher.refresh()
        self.assertEqual(self.watcher.poll("values"), [])
        self.journal.publish = publish
        self.assertEqual(len(self.watcher.refresh()), 1)

    def test_subscription_retry_binds_original_bytes(self):
        key = self.watcher.subscribe("subscribe", "values", ["double"])
        self.change("later", {"number": 8})
        head = self.journal.head("main")
        self.assertEqual(self.watcher.subscribe("subscribe", "values", ["double"]), key)
        self.assertEqual(self.journal.head("main"), head)
        with self.assertRaises(Conflict):
            self.watcher.subscribe("subscribe", "values", ["number"])

    def test_corrupt_delivery_is_detected_on_read(self):
        self.watcher.subscribe("subscribe", "values", ["double"])
        delivery = self.watcher.refresh()[0]
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE publications SET body='{}' WHERE event_id=?",
                       (delivery["publication"]["event_id"],))
        with self.assertRaises(IntegrityError):
            self.journal.publication(delivery["publication"]["event_id"])
        with self.assertRaises(IntegrityError):
            self.watcher.poll("values")

    def test_branch_publications_are_isolated(self):
        self.watcher.subscribe("subscribe", "values", ["double"])
        self.watcher.refresh()
        self.journal.fork("main", "hypothesis", "fork", expected_head=self.journal.head("main").event_id)
        alternate = Watcher(self.journal, "hypothesis")
        alternate.refresh()
        self.assertEqual(len(self.watcher.poll("values")), 1)
        self.assertEqual(len(alternate.poll("values")), 1)
        self.assertNotEqual(self.watcher.poll("values")[0]["sequence"], alternate.poll("values")[0]["sequence"])

    def test_hierarchical_namespace_cannot_enter_another_subscription_inventory(self):
        nested = Watcher(self.journal, "main", "watch/subscription/nested")
        self.watcher.subscribe("outer-subscribe", "outer", ["number"])
        nested.subscribe("inner-subscribe", "inner", ["double"])
        self.assertEqual(len(self.watcher.refresh()), 1)
        self.assertEqual(len(nested.refresh()), 1)
        self.assertEqual(len(self.watcher.poll("outer")), 1)
        self.assertEqual(self.watcher.poll("inner"), [])
        self.assertEqual(len(nested.poll("inner")), 1)
        self.assertEqual(nested.poll("outer"), [])

    def test_subscription_validation(self):
        reserved = canonical(self.watcher.namespace) + "/internal"
        for roots in ([], ["double", "double"], [["double"]], ("double",), [reserved]):
            with self.assertRaises(ContractError):
                self.watcher.subscribe("bad", "values", roots)
        with self.assertRaises(ContractError):
            self.watcher.subscribe("bad", "values", ["double"], observe="unknown")
        with self.assertRaises(ValueError):
            self.journal.publications("main", after=True)


if __name__ == "__main__":
    unittest.main()
