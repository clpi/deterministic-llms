"""Durable event admission and replay for the shared incremental runtime.

SQLite transactions atomically advance a branch after a compare-and-swap check.
Immutable events retain exact requests and state commitments; replay applies each delta
through ordinary Runtime validation. Cached evaluators are reused within this
process. Restart intentionally reconstructs computation caches cold, rather than
trusting serialized Python or previously computed values as authenticated proof.

Publication here means an atomic LOCAL record of a current derived result. It
does not execute an external effect, grant authority, reserve money, or promise
exactly-once behavior from a remote service. Canonical checkpoints and changed-key
state deltas share the ordinary Runtime snapshot identity. This reduces durable
state bytes; Runtime validation, copying and full snapshot hashing remain.
"""
from __future__ import annotations

from contextlib import contextmanager
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import threading

import incremental_runtime as R

DELTA_SCHEMA = "prlm.incremental-state-delta.v1"


def canonical(value):
    # Use the runtime's exact JSON data model before idempotency lookup too:
    # a tuple must not alias an already-admitted list on a duplicate request.
    return R.canonical(value)


def digest(text):
    if type(text) is not str:
        raise ValueError("canonical text required for journal digest")
    return hashlib.sha256(text.encode()).hexdigest()


def label(value):
    if type(value) is not str or not value or len(value) > 1024:
        raise ValueError("nonempty journal identifier of at most 1024 characters required")
    return value


class Conflict(ValueError):
    """The branch advanced or an idempotency key was used for different bytes."""


class IntegrityError(ValueError):
    """Persisted state does not match its canonical content or event lineage."""


class StaleEvidence(ValueError):
    """A historical computation cannot be recertified as the same current result."""


@dataclass(frozen=True)
class Head:
    branch: str
    event_id: str
    state_id: str
    revision: int


class Journal:
    def __init__(self, path, registry, cache_limit=16, *, checkpoint_interval=32):
        if type(cache_limit) is not int or cache_limit < 1:
            raise ValueError("positive process-cache limit required")
        if type(checkpoint_interval) is not int or checkpoint_interval < 1:
            raise ValueError("positive checkpoint interval required")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if type(registry) is not R.Registry:
            raise ValueError("Registry required")
        # Cache hits and cold restoration must use the same implementation set.
        self.registry = registry._copy()
        self._cache = OrderedDict()
        self._cache_limit = cache_limit
        self._transaction_states = {}
        self._storage_cache = OrderedDict()
        self.checkpoint_interval = checkpoint_interval
        self._lock = threading.RLock()
        with self._db(write=True) as db:
            # executescript would implicitly commit the surrounding transaction.
            # Keep fresh schema creation and routing migration atomic together.
            for statement in (
                "CREATE TABLE IF NOT EXISTS states (state_id TEXT PRIMARY KEY, body TEXT NOT NULL)",
                "CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, body TEXT NOT NULL, sha TEXT NOT NULL)",
                "CREATE TABLE IF NOT EXISTS heads (branch TEXT PRIMARY KEY, event_id TEXT NOT NULL, state_id TEXT NOT NULL)",
                "CREATE TABLE IF NOT EXISTS publications (event_id TEXT PRIMARY KEY, body TEXT NOT NULL, sha TEXT NOT NULL)",
            ):
                db.execute(statement)
            self._migrate_publications(db)

    def _migrate_publications(self, db):
        """Build transactional routing metadata from verified legacy envelopes.

        Selected reads later cross-check these columns against their envelopes.
        A full audit detects tampering that hides a row from its proper index.
        """
        columns = {row[1] for row in db.execute("PRAGMA table_info(publications)")}
        for field in ("branch", "node_id"):
            if field not in columns:
                db.execute("ALTER TABLE publications ADD COLUMN " + field + " TEXT")
        pending = db.execute("SELECT rowid,event_id,body,sha FROM publications "
                             "WHERE branch IS NULL OR node_id IS NULL").fetchall()
        for row in pending:
            item = self._publication(row)["publication"]
            db.execute("UPDATE publications SET branch=?,node_id=? WHERE event_id=?",
                       (item["branch"], item["receipt"]["node_id"], item["event_id"]))
        # SQLite index entries also include rowid, so these support branch-local
        # cursor and newest-node reads without scanning unrelated envelopes.
        db.execute("CREATE INDEX IF NOT EXISTS publication_branch ON publications(branch)")
        db.execute("CREATE INDEX IF NOT EXISTS publication_node ON publications(branch,node_id)")

    @contextmanager
    def _db(self, write=False):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            self._transaction_states[db] = OrderedDict()
            yield db
            if db.in_transaction:
                db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            self._transaction_states.pop(db, None)
            db.close()

    def _state_record(self, db, state_id):
        row = db.execute("SELECT body FROM states WHERE state_id=?", (state_id,)).fetchone()
        if row is None:
            raise IntegrityError("missing state or delta base")
        try:
            value = json.loads(row[0])
            if type(value) is not dict or canonical(value) != row[0]:
                raise ValueError("noncanonical state record")
            if value.get("schema") == DELTA_SCHEMA:
                self._validate_delta(value)
            elif digest(row[0]) != state_id:
                raise ValueError("changed canonical snapshot")
        except (ValueError, TypeError, KeyError) as exc:
            raise IntegrityError("invalid persisted state record") from exc
        return value

    def _validate_delta(self, value):
        fields = {"schema", "base", "depth", "kind", "scope", "revision",
                  "facts", "definitions", "input_stamps", "definition_stamps"}
        if (set(value) != fields or value["schema"] != DELTA_SCHEMA
                or type(value["depth"]) is not int or value["depth"] < 1
                or type(value["revision"]) is not int or value["revision"] < 0
                or value["kind"] not in ("update", "fork")):
            raise ValueError("invalid state delta envelope")
        R._stamp(value["base"])
        R._label(value["scope"], "scope")
        for field in ("facts", "definitions"):
            patch = value[field]
            if (type(patch) is not dict or set(patch) != {"set", "remove"}
                    or type(patch["set"]) is not dict or type(patch["remove"]) is not list
                    or any(type(k) is not str for k in patch["remove"])
                    or patch["remove"] != sorted(set(patch["remove"]))
                    or set(patch["set"]) & set(patch["remove"])):
                raise ValueError("invalid state delta patch")
            for key in set(patch["set"]) | set(patch["remove"]):
                R._label(key, field + " key")
            if field == "definitions":
                for record in patch["set"].values():
                    definition = R.Definition.from_record(record)
                    if (definition.op, definition.version) not in self.registry._functions:
                        raise ValueError("unregistered stored definition")
        for field, patch_field in (("input_stamps", "facts"),
                                   ("definition_stamps", "definitions")):
            stamps = value[field]
            patch = value[patch_field]
            if type(stamps) is not dict or set(stamps) != set(patch["set"]) | set(patch["remove"]):
                raise ValueError("delta generation stamps do not match changed keys")
            for key, stamp in stamps.items():
                R._label(key, "stamp id"); R._stamp(stamp)
        if value["kind"] == "fork" and any(
                value[field]["set"] or value[field]["remove"] for field in ("facts", "definitions")):
            raise ValueError("fork state delta changed inputs")

    def _state_value(self, db, state_id):
        """Reconstruct a bounded checkpoint chain and check every commitment."""
        pending, seen, cursor = [], set(), state_id
        verified = self._transaction_states.get(db, {})
        while True:
            if cursor in seen:
                raise IntegrityError("state delta lineage cycle")
            seen.add(cursor)
            if cursor in verified:
                text, depth, ancestry = verified[cursor]
                value = json.loads(text)
                break
            cached = self._storage_cache.get(cursor)
            if cached is not None:
                text, depth, ancestry = cached
                # A cached semantic state is reusable only while EVERY stored
                # record that established it is byte-identical. Re-read bases,
                # depth/parent envelopes and patches in this SQLite snapshot.
                for ancestor, fingerprint in ancestry:
                    row = db.execute("SELECT body FROM states WHERE state_id=?", (ancestor,)).fetchone()
                    if row is None or digest(row[0]) != fingerprint:
                        raise IntegrityError("changed cached state ancestry")
                value = json.loads(text)
                self._verified_state(db, cursor, text, depth, ancestry)
                break
            record = self._state_record(db, cursor)
            if record.get("schema") != DELTA_SCHEMA:
                try:
                    value = R.Runtime.restore(record, self.registry).export()
                    if canonical(value) != canonical(record):
                        raise ValueError("noncanonical checkpoint")
                except (ValueError, TypeError, KeyError) as exc:
                    raise IntegrityError("invalid persisted checkpoint") from exc
                depth = 0
                ancestry = ((cursor, digest(canonical(record))),)
                self._verified_state(db, cursor, canonical(value), depth, ancestry)
                break
            pending.append((cursor, record))
            cursor = record["base"]
        for current_id, delta in reversed(pending):
            try:
                if delta["depth"] != depth + 1:
                    raise ValueError("incorrect state delta depth")
                if delta["kind"] == "update":
                    if delta["scope"] != value["scope"] or delta["revision"] != value["revision"] + 1:
                        raise ValueError("update changed scope or skipped revision")
                elif delta["revision"] != value["revision"]:
                    raise ValueError("fork changed revision")
                for field in ("facts", "definitions"):
                    patch = delta[field]
                    if not set(patch["remove"]) <= set(value[field]):
                        raise ValueError("delta removes absent key")
                    for key in patch["remove"]:
                        del value[field][key]
                    value[field].update(patch["set"])
                if set(value["facts"]) & set(value["definitions"]):
                    raise ValueError("delta overlaps input and computation IDs")
                for field in ("input_stamps", "definition_stamps"):
                    value[field].update(delta[field])
                value["scope"], value["revision"] = delta["scope"], delta["revision"]
                encoded = canonical(value)
                if digest(encoded) != current_id:
                    raise ValueError("state delta disagrees with snapshot commitment")
                depth = delta["depth"]
                ancestry = (*ancestry, (current_id, digest(canonical(delta))))
                self._verified_state(db, current_id, encoded, depth, ancestry)
            except (ValueError, TypeError, KeyError) as exc:
                raise IntegrityError("invalid state delta reconstruction") from exc
        return value

    def _verified_state(self, db, state_id, body, depth, ancestry):
        # Inside one SQLite snapshot these checked bytes can be reused directly.
        # Cross-transaction reuse verifies every physical ancestry record again.
        verified = self._transaction_states.get(db)
        if verified is not None:
            verified[state_id] = (body, depth, ancestry)
            verified.move_to_end(state_id)
            while len(verified) > self._cache_limit:
                verified.popitem(last=False)
        self._storage_cache[state_id] = (body, depth, ancestry)
        self._storage_cache.move_to_end(state_id)
        while len(self._storage_cache) > self._cache_limit:
            self._storage_cache.popitem(last=False)

    def _state(self, db, state_id):
        try:
            return R.Runtime.restore(self._state_value(db, state_id), self.registry)
        except IntegrityError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise IntegrityError("invalid persisted snapshot") from exc

    def _event(self, db, event_id):
        row = db.execute("SELECT body,sha FROM events WHERE event_id=?", (event_id,)).fetchone()
        if row is None:
            raise IntegrityError("missing event")
        try:
            event = json.loads(row[0])
            if (digest(row[0]) != row[1] or canonical(event) != row[0]
                    or set(event) != {"schema", "event_id", "branch", "kind", "parent",
                                     "state_id", "request"}
                    or event["schema"] != "prlm.incremental-event.v1"
                    or event["event_id"] != event_id):
                raise ValueError("invalid event envelope")
            label(event["branch"])
            if event["parent"] is not None:
                label(event["parent"])
            shapes = {
                "create": {"kind", "branch", "snapshot"},
                "update": {"kind", "branch", "expected_head", "updates", "remove", "definitions", "remove_definitions"},
                "fork": {"kind", "source", "branch", "expected_head"},
            }
            if (event["kind"] not in shapes or type(event["request"]) is not dict
                    or set(event["request"]) != shapes[event["kind"]]
                    or event["request"]["kind"] != event["kind"]
                    or event["request"]["branch"] != event["branch"]):
                raise ValueError("invalid event request")
        except (ValueError, TypeError, KeyError) as exc:
            raise IntegrityError("changed event bytes or identity") from exc
        return event

    def _head(self, db, branch):
        row = db.execute("SELECT event_id,state_id FROM heads WHERE branch=?", (branch,)).fetchone()
        if row is None:
            raise KeyError(branch)
        event = self._event(db, row[0])
        if event["branch"] != branch or event["state_id"] != row[1]:
            raise IntegrityError("branch head is inconsistent with its event")
        runtime = self._state(db, row[1])
        return Head(branch, row[0], row[1], runtime.revision)

    def _runtime(self, db, head):
        # Inspect stored bytes even on a cache hit. Cache equality never conceals
        # accidental on-disk corruption, and registry validation runs on restore.
        restored = self._state(db, head.state_id)
        cached = self._cache.get(head.state_id)
        if cached is not None:
            self._cache.move_to_end(head.state_id)
        return cached if cached is not None else restored

    def _remember(self, state_id, runtime):
        with self._lock:
            self._cache[state_id] = runtime
            self._cache.move_to_end(state_id)
            while len(self._cache) > self._cache_limit:
                self._cache.popitem(last=False)

    def _retry(self, db, event_id, request):
        row = db.execute("SELECT event_id FROM events WHERE event_id=?", (event_id,)).fetchone()
        if row is None:
            if db.execute("SELECT event_id FROM publications WHERE event_id=?", (event_id,)).fetchone():
                raise Conflict("idempotency key was used for publication")
            return None
        event = self._event(db, event_id)
        if canonical(event["request"]) != canonical(request):
            raise Conflict("idempotency key was used for different request bytes")
        state = self._state(db, event["state_id"])
        return Head(event["branch"], event_id, event["state_id"], state.revision)

    def _insert(self, db, branch, event_id, kind, parent, request, runtime):
        snapshot = runtime.export()
        body = canonical(snapshot)
        state_id = digest(body)
        prior = db.execute("SELECT body FROM states WHERE state_id=?", (state_id,)).fetchone()
        if prior is not None:
            if canonical(self._state(db, state_id).export()) != body:
                raise IntegrityError("snapshot digest collision")
        else:
            stored = body
            if parent is not None and self.checkpoint_interval > 1:
                base_id = self._event(db, parent)["state_id"]
                base_record = self._state_record(db, base_id)
                depth = base_record["depth"] if base_record.get("schema") == DELTA_SCHEMA else 0
                if depth + 1 < self.checkpoint_interval:
                    fact_sets = request["updates"] if kind == "update" else {}
                    fact_removes = request["remove"] if kind == "update" else []
                    definition_sets = request["definitions"] if kind == "update" else {}
                    definition_removes = request["remove_definitions"] if kind == "update" else []
                    delta = {
                        "schema": DELTA_SCHEMA, "base": base_id, "depth": depth + 1,
                        "kind": kind, "scope": snapshot["scope"], "revision": snapshot["revision"],
                        "facts": {"set": fact_sets, "remove": fact_removes},
                        "definitions": {"set": definition_sets, "remove": definition_removes},
                        "input_stamps": {k: snapshot["input_stamps"][k]
                                         for k in set(fact_sets) | set(fact_removes)},
                        "definition_stamps": {k: snapshot["definition_stamps"][k]
                                              for k in set(definition_sets) | set(definition_removes)},
                    }
                    encoded_delta = canonical(delta)
                    if len(encoded_delta.encode()) < len(body.encode()):
                        stored = encoded_delta
            db.execute("INSERT INTO states VALUES (?,?)", (state_id, stored))
        event = {"schema": "prlm.incremental-event.v1", "event_id": event_id,
                 "branch": branch, "kind": kind, "parent": parent,
                 "state_id": state_id, "request": request}
        encoded = canonical(event)
        db.execute("INSERT INTO events VALUES (?,?,?)", (event_id, encoded, digest(encoded)))
        db.execute("INSERT INTO heads VALUES (?,?,?) ON CONFLICT(branch) DO UPDATE SET "
                   "event_id=excluded.event_id,state_id=excluded.state_id",
                   (branch, event_id, state_id))
        return Head(branch, event_id, state_id, runtime.revision)

    def create(self, branch, event_id, runtime):
        label(branch); label(event_id)
        # Normal validation separates the caller's mutable Runtime from storage.
        source = R.Runtime.restore(runtime.export(), self.registry)
        request = {"kind": "create", "branch": branch, "snapshot": source.export()}
        with self._lock, self._db(write=True) as db:
            previous = self._retry(db, event_id, request)
            if previous is not None:
                return previous
            if db.execute("SELECT branch FROM heads WHERE branch=?", (branch,)).fetchone():
                raise Conflict("branch already exists")
            result = self._insert(db, branch, event_id, "create", None, request, source)
        self._remember(result.state_id, source)
        return result

    def head(self, branch):
        with self._lock, self._db() as db:
            return self._head(db, label(branch))

    def checkout(self, branch):
        with self._lock, self._db() as db:
            head = self._head(db, label(branch))
            return self._runtime(db, head).fork()

    def checkout_event(self, event_id):
        """Restore an immutable, integrity-checked historical source cut.

        This does not move a branch or authorize a current publication. Callers
        replaying an old obligation must separately check its semantic scope.
        """
        with self._lock, self._db() as db:
            event = self._event(db, label(event_id))
            return self._state(db, event["state_id"]).fork()

    def commit(self, branch, event_id, *, expected_head, updates=None, remove=(),
               definitions=None, remove_definitions=()):
        label(branch); label(event_id); label(expected_head)
        updates = {} if updates is None else updates
        definitions = {} if definitions is None else definitions
        if type(updates) is not dict or type(definitions) is not dict:
            raise ValueError("updates and definitions must be mappings")
        updates = R.clone(updates)
        records = {key: value.to_record() for key, value in definitions.items()}
        records = R.clone(records)
        definitions = {key: R.Definition.from_record(value) for key, value in records.items()}
        def removals(values):
            if type(values) not in (tuple, list, set, frozenset):
                raise ValueError("finite removal collection required")
            copied = tuple(values)
            if (any(type(key) is not str or not key or len(key) > 4096 for key in copied)
                    or len(copied) != len(set(copied))):
                raise ValueError("distinct nonempty removal identifiers required")
            return tuple(sorted(copied))
        remove, remove_definitions = removals(remove), removals(remove_definitions)
        request = {"kind": "update", "branch": branch, "expected_head": expected_head,
                   "updates": updates, "remove": list(remove),
                   "definitions": records, "remove_definitions": list(remove_definitions)}
        # Canonicalize before entering the write transaction. Runtime validates
        # exact JSON types and names before any mutation is committed.
        request = json.loads(canonical(request))
        with self._lock, self._db(write=True) as db:
            previous = self._retry(db, event_id, request)
            if previous is not None:
                return previous
            head = self._head(db, branch)
            if head.event_id != expected_head:
                raise Conflict("branch head advanced")
            candidate = self._runtime(db, head).fork()
            candidate.update(updates=updates, remove=remove,
                             definitions=definitions, remove_definitions=remove_definitions)
            result = self._insert(db, branch, event_id, "update", head.event_id, request, candidate)
        self._remember(result.state_id, candidate)
        return result

    def fork(self, source, branch, event_id, *, expected_head):
        label(source); label(branch); label(event_id); label(expected_head)
        request = {"kind": "fork", "source": source, "branch": branch, "expected_head": expected_head}
        with self._lock, self._db(write=True) as db:
            previous = self._retry(db, event_id, request)
            if previous is not None:
                return previous
            head = self._head(db, source)
            if head.event_id != expected_head:
                raise Conflict("source branch advanced")
            if db.execute("SELECT branch FROM heads WHERE branch=?", (branch,)).fetchone():
                raise Conflict("target branch already exists")
            candidate = self._runtime(db, head).fork(scope=branch)
            result = self._insert(db, branch, event_id, "fork", head.event_id, request, candidate)
        self._remember(result.state_id, candidate)
        return result

    def evaluate(self, branch, node_id):
        with self._lock, self._db() as db:
            head = self._head(db, label(branch))
            runtime = self._runtime(db, head)
            receipt = runtime.demand(node_id)
            self._remember(head.state_id, runtime)
            return head, receipt

    def recertify(self, branch, receipt):
        head, current = self.evaluate(branch, receipt.node_id)
        old, new = receipt.to_record(), current.to_record()
        fields = ("scope", "node_id", "value", "definition", "evidence_identity")
        if any(canonical(old.get(key)) != canonical(new.get(key)) for key in fields):
            raise StaleEvidence("value, scope, implementation, or supporting evidence changed")
        return head, current

    def publish(self, branch, event_id, *, expected_head, receipt):
        """Atomically record a CURRENT result; this performs no remote action."""
        label(branch); label(event_id); label(expected_head)
        supplied = receipt.to_record()
        request = {"schema": "prlm.incremental-publication.v1", "branch": branch,
                   "event_id": event_id, "head": expected_head, "receipt": supplied}
        body = canonical(request)
        with self._lock, self._db(write=True) as db:
            old = db.execute("SELECT rowid,event_id,body,sha,branch,node_id FROM publications WHERE event_id=?",
                             (event_id,)).fetchone()
            if old is not None:
                previous = self._publication(old)["publication"]
                if old[2] != body:
                    raise Conflict("publication idempotency key has different bytes")
                return previous
            if db.execute("SELECT event_id FROM events WHERE event_id=?", (event_id,)).fetchone():
                raise Conflict("idempotency key was used for an input event")
            head = self._head(db, branch)
            if head.event_id != expected_head:
                raise Conflict("branch advanced before publication")
            current = self._runtime(db, head).demand(receipt.node_id)
            if canonical(current.to_record()) != canonical(supplied):
                raise StaleEvidence("publication receipt is not the current derived result")
            db.execute("INSERT INTO publications(event_id,body,sha,branch,node_id) VALUES (?,?,?,?,?)",
                       (event_id, body, digest(body), branch, receipt.node_id))
        return request

    @staticmethod
    def _publication(row):
        """Check a delivery record before exposing it to a replaying consumer."""
        try:
            if len(row) not in (4, 6):
                raise ValueError("invalid publication storage row")
            sequence, event_id, body, sha = row[:4]
            if type(sequence) is not int or sequence < 1:
                raise ValueError("invalid publication delivery sequence")
            label(event_id)
            value = json.loads(body)
            if (digest(body) != sha or canonical(value) != body
                    or type(value) is not dict
                    or set(value) != {"schema", "branch", "event_id", "head", "receipt"}
                    or value["schema"] != "prlm.incremental-publication.v1"
                    or value["event_id"] != event_id):
                raise ValueError("invalid publication envelope")
            label(value["branch"]); label(value["head"])
            receipt = R.Receipt.from_record(value["receipt"])
            if canonical(receipt.to_record()) != canonical(value["receipt"]):
                raise ValueError("noncanonical publication receipt")
            if len(row) == 6 and (row[4] != value["branch"] or row[5] != receipt.node_id):
                raise ValueError("publication routing metadata disagrees with envelope")
        except (ValueError, TypeError, KeyError) as exc:
            raise IntegrityError("changed publication bytes or identity") from exc
        return {"sequence": sequence, "publication": value}

    def publication(self, event_id):
        """Read a historical publication by exact id; it need not be current now."""
        with self._lock, self._db() as db:
            row = db.execute("SELECT rowid,event_id,body,sha,branch,node_id FROM publications WHERE event_id=?",
                             (label(event_id),)).fetchone()
            return None if row is None else self._publication(row)

    def publications(self, branch, *, after=0, limit=100):
        """Read durable publications in insertion order, without changing context.

        Cursors are local operational delivery order, not causal world time.
        Consumers may replay a page; acknowledgment belongs to the consumer.
        Routing indexes isolate branches; selected envelopes are still verified.
        audit_storage checks all routes, including rows hidden by index tampering.
        """
        label(branch)
        if type(after) is not int or after < 0 or type(limit) is not int or limit < 1:
            raise ValueError("nonnegative cursor and positive publication limit required")
        with self._lock, self._db() as db:
            result = []
            for row in db.execute("SELECT rowid,event_id,body,sha,branch,node_id FROM publications "
                                  "WHERE branch=? AND rowid>? ORDER BY rowid LIMIT ?",
                                  (branch, after, limit)):
                item = self._publication(row)
                result.append(item)
            return result

    def latest_publication(self, branch, node_id):
        """Return the latest historical delivery of one node, with integrity checks."""
        label(branch); label(node_id)
        with self._lock, self._db() as db:
            for row in db.execute("SELECT rowid,event_id,body,sha,branch,node_id FROM publications "
                                  "WHERE branch=? AND node_id=? ORDER BY rowid DESC LIMIT 1",
                                  (branch, node_id)):
                item = self._publication(row)
                return item
            return None

    def storage_stats(self):
        """Report physical/logical storage, without treating bytes as runtime work."""
        with self._lock, self._db() as db:
            kinds, maximum_depth = {"checkpoints": 0, "deltas": 0}, 0
            for state_id, in db.execute("SELECT state_id FROM states"):
                record = self._state_record(db, state_id)
                if record.get("schema") == DELTA_SCHEMA:
                    kinds["deltas"] += 1
                    maximum_depth = max(maximum_depth, record["depth"])
                else:
                    kinds["checkpoints"] += 1
            counts, body_bytes = {}, {}
            for table in ("states", "events", "publications"):
                count, size = db.execute("SELECT COUNT(*),COALESCE(SUM(length(CAST(body AS BLOB))),0) FROM " + table).fetchone()
                counts[table], body_bytes[table] = count, size
            pages = db.execute("PRAGMA page_count").fetchone()[0]
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
        return {"schema": "prlm.journal-storage-stats.v1", "records": counts,
                "body_bytes": body_bytes, "state_encodings": kinds,
                "maximum_delta_depth": maximum_depth, "sqlite_page_bytes": pages * page_size,
                "database_file_bytes": self.path.stat().st_size}

    def audit_storage(self):
        """Verify every state, semantic event, head, and publication independently.

        This is an explicit whole-journal audit, including routing indexes that
        can otherwise hide a record from a branch-local query after disk damage.
        Public hashes are integrity commitments, not authentication of a writer.
        """
        with self._lock, self._db() as db:
            states = [row[0] for row in db.execute("SELECT state_id FROM states")]
            events = {row[0]: self._event(db, row[0])
                      for row in db.execute("SELECT event_id FROM events")}
            for state_id in states:
                self._state(db, state_id)
            completed = set()
            for event_id in events:
                local, cursor = set(), event_id
                while cursor is not None and cursor not in completed:
                    if cursor in local or cursor not in events:
                        raise IntegrityError("missing or cyclic event lineage")
                    local.add(cursor)
                    cursor = events[cursor]["parent"]
                completed.update(local)
            for event in events.values():
                prior = None if event["parent"] is None else events[event["parent"]]
                parent_runtime = None if prior is None else self._state(db, prior["state_id"])
                replayed = self._apply_event(parent_runtime, prior, event)
                if replayed.snapshot_sha256 != event["state_id"]:
                    raise IntegrityError("event delta disagrees with stored state commitment")
            heads = [row[0] for row in db.execute("SELECT branch FROM heads")]
            for branch in heads:
                self._head(db, branch)
            publications = 0
            for row in db.execute("SELECT rowid,event_id,body,sha,branch,node_id FROM publications"):
                value = self._publication(row)["publication"]
                if value["event_id"] in events:
                    raise IntegrityError("publication and input event share an identity")
                event = events.get(value["head"])
                if event is None or event["branch"] != value["branch"]:
                    raise IntegrityError("publication references an invalid branch head")
                runtime = self._state(db, event["state_id"])
                try:
                    receipt = runtime.demand(value["receipt"]["node_id"])
                    if canonical(receipt.to_record()) != canonical(value["receipt"]):
                        raise ValueError("historical publication disagrees with interpreter")
                except (ValueError, TypeError, KeyError) as exc:
                    raise IntegrityError("invalid historical publication") from exc
                publications += 1
            return {"schema": "prlm.journal-storage-audit.v1", "states": len(states),
                    "events": len(events), "heads": len(heads), "publications": publications,
                    "verified": True}

    def _apply_event(self, runtime, prior, event):
        """Admit replayed semantic payloads through the original validators."""
        try:
            request, kind = event["request"], event["kind"]
            if request.get("kind") != kind or request.get("branch") != event["branch"]:
                raise IntegrityError("event request/envelope disagreement")
            if kind == "create":
                if runtime is not None or event["parent"] is not None:
                    raise IntegrityError("genesis appears inside a lineage")
                return R.Runtime.restore(request["snapshot"], self.registry)
            if kind == "update":
                if (runtime is None or prior is None or prior["branch"] != event["branch"]
                        or request["expected_head"] != prior["event_id"]):
                    raise IntegrityError("update has inconsistent parent")
                definitions = {key: R.Definition.from_record(value)
                               for key, value in request["definitions"].items()}
                runtime.update(updates=request["updates"], remove=request["remove"],
                               definitions=definitions, remove_definitions=request["remove_definitions"])
                return runtime
            if kind == "fork":
                if (runtime is None or prior is None or request["source"] != prior["branch"]
                        or request["expected_head"] != prior["event_id"]):
                    raise IntegrityError("fork has inconsistent parent")
                return runtime.fork(scope=event["branch"])
            raise IntegrityError("unknown event kind")
        except IntegrityError:
            raise
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise IntegrityError("malformed semantic event payload") from exc

    def replay(self, branch):
        """Reconstruct event deltas and compare every reconstructed state."""
        with self._lock, self._db() as db:
            head = self._head(db, label(branch))
            events, seen, cursor = [], set(), head.event_id
            while cursor is not None:
                if cursor in seen:
                    raise IntegrityError("event lineage cycle")
                seen.add(cursor)
                event = self._event(db, cursor)
                events.append(event)
                cursor = event["parent"]
            runtime = None
            prior = None
            for event in reversed(events):
                runtime = self._apply_event(runtime, prior, event)
                expected = self._state(db, event["state_id"])
                if canonical(runtime.export()) != canonical(expected.export()):
                    raise IntegrityError("delta replay disagrees with stored snapshot")
                prior = event
            if runtime is None:
                raise IntegrityError("missing genesis")
            return runtime
