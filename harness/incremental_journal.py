"""Durable event admission and replay for the shared incremental runtime.

SQLite transactions atomically advance a branch after a compare-and-swap check.
Immutable events retain exact requests and snapshots; replay applies each delta
through ordinary Runtime validation. Cached evaluators are reused within this
process. Restart intentionally reconstructs computation caches cold, rather than
trusting serialized Python or previously computed values as authenticated proof.

Publication here means an atomic LOCAL record of a current derived result. It
does not execute an external effect, grant authority, reserve money, or promise
exactly-once behavior from a remote service. Full snapshots are persisted for
inspection and recovery; durable commit costs are therefore O(snapshot size).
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


def canonical(value):
    # Use the runtime's exact JSON data model before idempotency lookup too:
    # a tuple must not alias an already-admitted list on a duplicate request.
    return R.canonical(value)


def digest(text):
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
    def __init__(self, path, registry, cache_limit=16):
        if type(cache_limit) is not int or cache_limit < 1:
            raise ValueError("positive process-cache limit required")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if type(registry) is not R.Registry:
            raise ValueError("Registry required")
        # Cache hits and cold restoration must use the same implementation set.
        self.registry = registry._copy()
        self._cache = OrderedDict()
        self._cache_limit = cache_limit
        self._lock = threading.RLock()
        with self._db(write=True) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS states (
                    state_id TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY, body TEXT NOT NULL, sha TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS heads (
                    branch TEXT PRIMARY KEY, event_id TEXT NOT NULL, state_id TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS publications (
                    event_id TEXT PRIMARY KEY, body TEXT NOT NULL, sha TEXT NOT NULL);
            """)

    @contextmanager
    def _db(self, write=False):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            if db.in_transaction:
                db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def _state(self, db, state_id):
        row = db.execute("SELECT body FROM states WHERE state_id=?", (state_id,)).fetchone()
        if row is None or digest(row[0]) != state_id:
            raise IntegrityError("missing or changed snapshot")
        try:
            value = json.loads(row[0])
            runtime = R.Runtime.restore(value, self.registry)
            if canonical(runtime.export()) != row[0]:
                raise ValueError("noncanonical state")
        except (ValueError, TypeError, KeyError) as exc:
            raise IntegrityError("invalid persisted snapshot") from exc
        return runtime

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
        body = canonical(runtime.export())
        state_id = digest(body)
        prior = db.execute("SELECT body FROM states WHERE state_id=?", (state_id,)).fetchone()
        if prior is not None and prior[0] != body:
            raise IntegrityError("snapshot digest collision")
        db.execute("INSERT OR IGNORE INTO states VALUES (?,?)", (state_id, body))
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
            old = db.execute("SELECT body,sha FROM publications WHERE event_id=?", (event_id,)).fetchone()
            if old is not None:
                if digest(old[0]) != old[1]:
                    raise IntegrityError("changed publication bytes")
                if old[0] != body:
                    raise Conflict("publication idempotency key has different bytes")
                return json.loads(old[0])
            if db.execute("SELECT event_id FROM events WHERE event_id=?", (event_id,)).fetchone():
                raise Conflict("idempotency key was used for an input event")
            head = self._head(db, branch)
            if head.event_id != expected_head:
                raise Conflict("branch advanced before publication")
            current = self._runtime(db, head).demand(receipt.node_id)
            if canonical(current.to_record()) != canonical(supplied):
                raise StaleEvidence("publication receipt is not the current derived result")
            db.execute("INSERT INTO publications VALUES (?,?,?)", (event_id, body, digest(body)))
        return request

    @staticmethod
    def _publication(row):
        """Check a delivery record before exposing it to a replaying consumer."""
        sequence, event_id, body, sha = row
        try:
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
        except (ValueError, TypeError, KeyError) as exc:
            raise IntegrityError("changed publication bytes or identity") from exc
        return {"sequence": sequence, "publication": value}

    def publication(self, event_id):
        """Read a historical publication by exact id; it need not be current now."""
        with self._lock, self._db() as db:
            row = db.execute("SELECT rowid,event_id,body,sha FROM publications WHERE event_id=?",
                             (label(event_id),)).fetchone()
            return None if row is None else self._publication(row)

    def publications(self, branch, *, after=0, limit=100):
        """Read durable publications in insertion order, without changing context.

        Cursors are local operational delivery order, not causal world time.
        Consumers may replay a page; acknowledgment belongs to the consumer.
        The reference scans the table and filters branches after integrity checks.
        """
        label(branch)
        if type(after) is not int or after < 0 or type(limit) is not int or limit < 1:
            raise ValueError("nonnegative cursor and positive publication limit required")
        with self._lock, self._db() as db:
            result = []
            for row in db.execute("SELECT rowid,event_id,body,sha FROM publications WHERE rowid>? ORDER BY rowid",
                                  (after,)):
                item = self._publication(row)
                if item["publication"]["branch"] == branch:
                    result.append(item)
                    if len(result) == limit:
                        break
            return result

    def latest_publication(self, branch, node_id):
        """Return the latest historical delivery of one node, with integrity checks."""
        label(branch); label(node_id)
        with self._lock, self._db() as db:
            for row in db.execute("SELECT rowid,event_id,body,sha FROM publications ORDER BY rowid DESC"):
                item = self._publication(row)
                if (item["publication"]["branch"] == branch
                        and item["publication"]["receipt"]["node_id"] == node_id):
                    return item
            return None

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
        """Reconstruct event deltas and compare every stored canonical snapshot."""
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
