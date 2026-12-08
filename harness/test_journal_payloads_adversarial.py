"""Independent storage-boundary controls for the uninstalled payload prototype."""
import hashlib
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch
import zlib

import journal_payloads as P
import incremental_journal as J
import incremental_runtime as R
import measure_journal_payloads as M
import verify_journal_payloads as V


def framed(mode, length, digest, payload):
    return P.MAGIC + P.HEADER.pack(mode, length, digest) + payload


class PayloadAdversarialTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.store = P.SQLiteStore(self.db, create=True)

    def tearDown(self):
        self.db.close()

    def test_reference_shaped_text_and_noncanonical_json_are_exact_literals(self):
        # A storage transform must not reinterpret user keys or normalize JSON
        # numbers, escapes, whitespace, Unicode, or even duplicate fields.
        texts = [
            P.MAGIC.decode() + '{"parts":[["' + "0" * 64 + '",1]]}',
            '{ "schema": "prlm.payload.v1", "ref": "' + "a" * 64 +
            '", "value": -0.0, "value": 1e+03, "text": "π\\n\\u0000" }',
        ]
        for literal in texts:
            text = literal * 50
            with self.subTest(text=literal):
                self.assertEqual(P.decode(text, self.store), text)
                encoded = P.encode(text, self.store)
                self.assertIs(type(encoded), bytes)
                decoded = P.decode(encoded, self.store)
                self.assertEqual(decoded.encode(), text.encode())
                self.assertEqual(hashlib.sha256(decoded.encode()).digest(),
                                 hashlib.sha256(text.encode()).digest())

    def test_warm_reads_do_not_hide_changed_or_missing_fragments(self):
        original = "observation-with-repeated-native-token-evidence;" * 250
        body = P.encode(original, self.store)
        self.assertEqual(P.decode(body, self.store), original)
        key, encoding, size, data = self.db.execute(
            "SELECT digest,encoding,raw_bytes,data FROM " + P.TABLE + " LIMIT 1").fetchone()
        self.db.execute("UPDATE " + P.TABLE + " SET encoding='raw',data=? WHERE digest=?",
                        (b"!" * size, key))
        with self.assertRaisesRegex(ValueError, "digest"):
            P.decode(body, self.store)
        self.db.execute("UPDATE " + P.TABLE + " SET encoding=?,data=? WHERE digest=?",
                        (encoding, data, key))
        self.assertEqual(P.decode(body, self.store), original)
        self.db.execute("DELETE FROM " + P.TABLE + " WHERE digest=?", (key,))
        with self.assertRaisesRegex(ValueError, "missing"):
            P.decode(body, self.store)

    def test_oversized_database_blob_is_not_transferred_to_the_client(self):
        # The refusal must precede returning an oversized SQLite value, not only
        # occur after Python has allocated it. Inspect actual returned rows.
        key = hashlib.sha256(b"expected").hexdigest()
        oversized = b"!" * (P.MAX_CHUNK + 1)
        self.db.execute("INSERT INTO " + P.TABLE + " VALUES (?,?,?,?)",
                        (key, "raw", len(b"expected"), oversized))
        returned = []
        self.db.row_factory = lambda cursor, row: returned.append(row) or row
        with self.assertRaises(ValueError):
            self.store.get(key)
        self.assertTrue(returned)
        self.assertFalse(any(type(value) is bytes and len(value) > P.MAX_CHUNK
                             for row in returned for value in row))

    def test_oversized_frame_is_refused_before_copying_its_payload(self):
        payload = b" " * (2 << 20)
        body = framed(b"C", 0, hashlib.sha256(b"").digest(), payload)
        with patch.object(P, "MAX_RECIPE", 128):
            tracemalloc.start()
            try:
                with self.assertRaises(ValueError):
                    P.decode(body, self.store)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
        self.assertLess(peak, len(payload) // 2)

    def test_manifest_expansion_is_rejected_before_any_fragment_fetch(self):
        class NoFetch:
            calls = 0

            def get(self, key):
                self.calls += 1
                raise AssertionError("invalid inventory reached the content store")

        key = hashlib.sha256(b"x").hexdigest()
        recipe = json.dumps({"parts": [[key, 1], [key, 1]]}).encode()
        body = framed(b"C", 1, hashlib.sha256(b"x").digest(), recipe)
        store = NoFetch()
        with self.assertRaisesRegex(ValueError, "expands"):
            P.decode(body, store)
        self.assertEqual(store.calls, 0)

    def test_body_digest_cannot_be_replaced_by_valid_fragment_digests(self):
        body = bytearray(P.encode("recorded evidence;" * 100, self.store))
        # Mode and uint64 length precede the independent complete-body digest.
        body[len(P.MAGIC) + 9] ^= 1
        with self.assertRaisesRegex(ValueError, "complete body digest"):
            P.decode(bytes(body), self.store)

    def test_concatenated_and_trailing_zlib_streams_are_not_silently_accepted(self):
        raw = b"retained observation;" * 100
        key = hashlib.sha256(raw).hexdigest()
        for extra in (b"\x00", zlib.compress(b"hidden second stream")):
            with self.subTest(extra=extra):
                compressed = zlib.compress(raw) + extra
                self.db.execute("INSERT OR REPLACE INTO " + P.TABLE + " VALUES (?,?,?,?)",
                                (key, "zlib", len(raw), compressed))
                with self.assertRaisesRegex(ValueError, "trailing"):
                    self.store.get(key)
                with self.assertRaisesRegex(ValueError, "trailing"):
                    P.decode(framed(b"Z", len(raw), hashlib.sha256(raw).digest(), compressed))

    def test_false_expansion_length_cannot_force_full_decompression(self):
        raw = b"a" * (2 << 20)
        compressed = zlib.compress(raw)
        body = framed(b"Z", 32, hashlib.sha256(raw).digest(), compressed)
        tracemalloc.start()
        try:
            with self.assertRaises(ValueError):
                P.decode(body)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, len(raw) // 4)

    def test_existing_conflicting_fragment_is_never_overwritten(self):
        raw = b"known content"
        key = hashlib.sha256(raw).hexdigest()
        corrupt = b"wrong content"
        self.db.execute("INSERT INTO " + P.TABLE + " VALUES (?,?,?,?)",
                        (key, "raw", len(corrupt), corrupt))
        with self.assertRaisesRegex(ValueError, "digest"):
            self.store.put(raw)
        self.assertEqual(self.db.execute("SELECT data FROM " + P.TABLE + " WHERE digest=?",
                                         (key,)).fetchone()[0], corrupt)

    def test_rejected_sql_write_rolls_back_new_fragments_and_encoded_body(self):
        existing = self.store.put(b"committed payload")
        self.db.execute("CREATE TABLE bodies (id TEXT PRIMARY KEY, body)")
        self.db.execute("CREATE TRIGGER reject_body BEFORE INSERT ON bodies "
                        "BEGIN SELECT RAISE(ABORT,'injected write failure'); END")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            encoded = P.encode("new observed source-cut data;" * 250, self.store)
            self.assertGreater(self.db.execute("SELECT COUNT(*) FROM " + P.TABLE).fetchone()[0], 1)
            with self.assertRaises(sqlite3.IntegrityError):
                self.db.execute("INSERT INTO bodies VALUES (?,?)", ("failed", encoded))
        finally:
            self.db.rollback()
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM bodies").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM " + P.TABLE).fetchone()[0], 1)
        self.assertEqual(self.store.get(existing), b"committed payload")

    def test_copy_has_one_read_snapshot_during_a_concurrent_wal_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.sqlite"
            target = Path(directory) / "copy.sqlite"
            registry = R.Registry()
            journal = J.Journal(source, registry)
            journal.create("live", "initial", R.Runtime({"x": 1}, {}, registry))
            expected = M.semantic_identity(source)["sha256"]
            real_open, commits = M._open, []

            def opened(path):
                connection = real_open(path)

                def before_select(sql):
                    # Without an explicit reader transaction, the helper copies
                    # old events and then new heads/states. The source main-file
                    # SHA does not expose this committed WAL-only transition.
                    if not commits and sql.startswith('SELECT rowid,* FROM "heads"'):
                        commits.append(journal.commit("live", "later", expected_head="initial",
                                                      updates={"x": 2}))

                connection.set_trace_callback(before_select)
                return connection

            with patch.object(M, "_open", opened):
                M.materialize(source, target, mode="cas")
            self.assertEqual(len(commits), 1)
            self.assertEqual(M.semantic_identity(target)["sha256"], expected)
            restored = Path(directory) / "restored.sqlite"
            M.materialize(target, restored)
            copy = J.Journal(restored, registry)
            self.assertTrue(copy.audit_storage()["verified"])
            self.assertEqual(copy.checkout("live").demand("x").value, 1)
            self.assertEqual(journal.checkout("live").demand("x").value, 2)

    def test_semantic_identity_also_uses_one_committed_read_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.sqlite"
            registry = R.Registry()
            journal = J.Journal(source, registry)
            journal.create("live", "initial", R.Runtime({"x": 1}, {}, registry))
            expected = M.semantic_identity(source)["sha256"]
            real_open, commits = M._open, []

            def opened(path):
                connection = real_open(path)

                def before_select(sql):
                    if not commits and sql.startswith('SELECT rowid,* FROM "heads"'):
                        commits.append(journal.commit("live", "later", expected_head="initial",
                                                      updates={"x": 2}))

                connection.set_trace_callback(before_select)
                return connection

            with patch.object(M, "_open", opened):
                observed = M.semantic_identity(source)
            self.assertEqual(len(commits), 1)
            self.assertEqual(observed["sha256"], expected)
            self.assertNotEqual(M.semantic_identity(source)["sha256"], expected)

    def test_final_source_identity_rejection_removes_the_completed_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / "source.sqlite", Path(directory) / "copy.sqlite"
            registry = R.Registry()
            journal = J.Journal(source, registry)
            journal.create("live", "initial", R.Runtime({"x": 1}, {}, registry))
            identity, source_reads = M.file_identity, []

            def changed_at_final_check(path):
                if Path(path) == source:
                    source_reads.append(path)
                    if len(source_reads) == 2:
                        with source.open("ab") as stream:
                            stream.write(b"changed source bytes")
                return identity(path)

            with patch.object(M, "file_identity", changed_at_final_check):
                with self.assertRaisesRegex(ValueError, "source main SQLite file changed"):
                    M.materialize(source, target)
            self.assertEqual(len(source_reads), 2)
            self.assertFalse(target.exists())

    def test_independent_verifier_rejects_validly_reencoded_changed_body(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, experiment = root / "source", root / "experiment"
            source.mkdir()
            registry = R.Registry()
            journal = J.Journal(source / "fixture.sqlite", registry)
            journal.create("live", "initial", R.Runtime({"x": 1, "padding": "evidence" * 200}, {}, registry))
            with contextlib.redirect_stdout(io.StringIO()):
                M.measure(source, experiment, check_journals=False)
            self.assertTrue(V.verify(experiment)["exact_storage_equivalence"])
            changed = experiment / "cas" / "fixture.sqlite"
            with sqlite3.connect(changed) as db:
                store = P.SQLiteStore(db)
                key, body = db.execute("SELECT state_id,body FROM states LIMIT 1").fetchone()
                value = json.loads(P.decode(body, store))
                value["facts"]["x"] = 2
                encoded = P.encode(R.canonical(value), store)
                db.execute("UPDATE states SET body=? WHERE state_id=?", (encoded, key))
            # Repair the superficial copy hash and byte total. The independent
            # decoder must still detect that logical Journal content changed.
            path = experiment / "RESULTS.json"
            report = json.loads(path.read_text())
            report["journals"][0]["modes"]["cas"]["copy"] = V.identity(changed)
            report["totals"]["cas"]["bytes"] = changed.stat().st_size
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "decoded body"):
                V.verify(experiment)


if __name__ == "__main__":
    unittest.main()
