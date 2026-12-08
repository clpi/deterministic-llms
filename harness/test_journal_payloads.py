"""Exact codec and legacy-materialization tests; no live Journal integration."""
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import incremental_runtime as R
from incremental_journal import Journal
import journal_payloads as P
import measure_journal_payloads as M


class CodecTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.store = P.SQLiteStore(self.db, create=True)
        self.addCleanup(self.db.close)

    def test_exact_large_body_with_reused_fragments(self):
        common = json.dumps([{ "id": i, "sha": hashlib.sha256(str(i).encode()).hexdigest()} for i in range(2000)])
        first = '{"unrelated-prefix":"short","payload":' + common + '}'
        second = '{"other-prefix":"' + "different" * 50 + '","payload":' + common + '}'
        a, b = P.encode(first, self.store), P.encode(second, self.store)
        self.assertEqual(P.decode(a, self.store), first)
        self.assertEqual(P.decode(b, self.store), second)
        count, raw = self.db.execute("SELECT count(*),sum(raw_bytes) FROM " + P.TABLE).fetchone()
        self.assertGreater(count, 1)
        self.assertLess(raw, (len(first.encode()) + len(second.encode())) * 0.75)

    def test_repeated_encode_is_deterministic_and_adds_no_chunks(self):
        body = json.dumps({"rows": list(range(10000))}, indent=2)
        first = P.encode(body, self.store)
        before = list(self.db.execute("SELECT * FROM " + P.TABLE + " ORDER BY digest"))
        second = P.encode(body, self.store)
        self.assertEqual(first, second)
        self.assertEqual(before, list(self.db.execute("SELECT * FROM " + P.TABLE + " ORDER BY digest")))

    def test_inline_zlib_is_a_separate_exact_compression_baseline(self):
        body = '{ "literal": "' + "repeated text " * 2000 + '" }\n'
        packed = P.encode_compressed(body)
        self.assertIsInstance(packed, bytes)
        self.assertEqual(P.decode(packed), body)
        self.assertEqual(self.db.execute("SELECT count(*) FROM " + P.TABLE).fetchone()[0], 0)

    def test_fragments_are_data_even_when_their_bytes_look_like_a_frame(self):
        # A stored fragment is never recursively interpreted. This construction
        # has no graph of references in which decoding could enter a cycle.
        fragment = P.MAGIC + b"C" + b"opaque nested-looking bytes"
        key = self.store.put(fragment)
        self.assertEqual(self.store.get(key), fragment)

    def test_source_body_is_never_semantically_canonicalized(self):
        variants = ['{ "x" : 1, "escape":"\\u0061" }\n' * 100,
                    '{"x":1,"escape":"a"}\n' * 100]
        outputs = [P.encode(text, self.store) for text in variants]
        self.assertNotEqual(outputs[0], outputs[1])
        self.assertEqual([P.decode(item, self.store) for item in outputs], variants)


class MaterializationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="payload-materialization-test-")
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.original = self.root / "original.sqlite"
        self.registry = R.Registry()
        journal = Journal(self.original, self.registry)
        value = {"records": [{"id": i, "value": "evidence" * 20} for i in range(300)]}
        created = journal.create("live", "created", R.Runtime({"input": value}, {}, self.registry))
        head, receipt = journal.evaluate("live", "input")
        journal.publish("live", "publication-a", expected_head=head.event_id, receipt=receipt)
        updated = journal.commit("live", "changed", expected_head=head.event_id, updates={"unrelated": 7})
        head, receipt = journal.evaluate("live", "input")
        journal.publish("live", "publication-b", expected_head=head.event_id, receipt=receipt)
        with sqlite3.connect(self.original) as db:
            db.execute("UPDATE publications SET rowid=3 WHERE event_id='publication-a'")
            db.execute("UPDATE publications SET rowid=11 WHERE event_id='publication-b'")
            db.execute("PRAGMA user_version=17")
            db.execute("PRAGMA application_id=12345")
        self.before = M.file_identity(self.original)
        self.original_identity = M.semantic_identity(self.original)["sha256"]
        self.publications = Journal(self.original, self.registry).publications("live")

    def test_cas_copy_materializes_exact_legacy_records_and_publication_cursors(self):
        packed, legacy = self.root / "packed.sqlite", self.root / "legacy.sqlite"
        M.materialize(self.original, packed, mode="cas")
        self.assertEqual(M.semantic_identity(packed)["sha256"], self.original_identity)
        M.materialize(packed, legacy, mode="legacy")
        self.assertEqual(M.semantic_identity(legacy)["sha256"], self.original_identity)
        journal = Journal(legacy, self.registry)
        self.assertEqual(journal.publications("live"), self.publications)
        self.assertEqual([item["sequence"] for item in journal.publications("live")], [3, 11])
        self.assertEqual(journal.publications("live", after=3), self.publications[1:])
        self.assertEqual(journal.latest_publication("live", "input"), self.publications[1])
        self.assertTrue(journal.audit_storage()["verified"])
        self.assertEqual(journal.replay("live").export(), journal.checkout("live").export())
        self.assertEqual(M.file_identity(self.original), self.before)

    def test_compressed_and_fresh_legacy_comparators_preserve_all_identities(self):
        for mode in ("inline-zlib", "legacy"):
            with self.subTest(mode=mode):
                path = self.root / (mode + ".sqlite")
                M.materialize(self.original, path, mode=mode)
                self.assertEqual(M.semantic_identity(path)["sha256"], self.original_identity)
        self.assertEqual(M.file_identity(self.original), self.before)

    def test_existing_destination_and_original_cannot_be_overwritten(self):
        with self.assertRaisesRegex(ValueError, "fresh copy path"):
            M.materialize(self.original, self.original, mode="cas")
        self.assertEqual(M.file_identity(self.original), self.before)

    def test_changed_nonbody_publication_cursor_changes_exact_identity(self):
        packed = self.root / "packed.sqlite"
        M.materialize(self.original, packed, mode="cas")
        with sqlite3.connect(packed) as db:
            db.execute("UPDATE publications SET rowid=12 WHERE rowid=11")
        self.assertNotEqual(M.semantic_identity(packed)["sha256"], self.original_identity)

    def test_missing_fragment_cannot_materialize_a_partial_legacy_copy(self):
        packed, legacy = self.root / "packed.sqlite", self.root / "legacy.sqlite"
        M.materialize(self.original, packed, mode="cas")
        with sqlite3.connect(packed) as db:
            db.execute("DELETE FROM " + P.TABLE + " WHERE digest=(SELECT digest FROM " + P.TABLE + " LIMIT 1)")
        with self.assertRaisesRegex(ValueError, "missing content-addressed"):
            M.materialize(packed, legacy, mode="legacy")
        self.assertFalse(legacy.exists())
        self.assertEqual(M.file_identity(self.original), self.before)


if __name__ == "__main__":
    unittest.main()
