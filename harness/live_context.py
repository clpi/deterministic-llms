"""Persistent, dependency-addressed reuse of the shared lazy Action runtime.

An unchanged dependency closure can reuse a realized observation after unrelated
context edits or rollback. Cached observations retain their original evidence ID
and logical token charge: reuse cannot manufacture votes or alter policy replay.
New execution cost is a separate measured counter. Hashes establish integrity and
declared dependency identity, not mathematical correctness or dependency completeness.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

import selective_policy as S


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def clone(value):
    return json.loads(canonical(value))


@dataclass(frozen=True)
class Node:
    dependencies: tuple[str, ...]
    descriptor: object


class Context:
    """A finite immutable fact/dependency graph; names are stable semantic IDs."""
    def __init__(self, facts, nodes):
        if not isinstance(facts, dict) or not isinstance(nodes, dict):
            raise ValueError("facts and nodes must be explicit mappings")
        if set(facts) & set(nodes) or any(not isinstance(k, str) or not k for k in (*facts, *nodes)):
            raise ValueError("unique nonempty stable IDs required")
        self._facts = clone(facts)
        self._nodes = {}
        for key, node in nodes.items():
            if (not isinstance(node, Node) or not isinstance(node.dependencies, tuple)
                    or len(set(node.dependencies)) != len(node.dependencies)
                    or any(not isinstance(x, str) or not x for x in node.dependencies)):
                raise ValueError("explicit distinct dependencies required")
            self._nodes[key] = Node(node.dependencies, clone(node.descriptor))
        self._hashes, active = {}, set()
        def visit(key):
            if key in self._hashes:
                return self._hashes[key]
            if key in active:
                raise ValueError("context dependency cycle")
            active.add(key)
            if key in self._facts:
                value = {"kind": "fact", "id": key, "value": self._facts[key]}
            elif key in self._nodes:
                n = self._nodes[key]
                value = {"kind": "node", "id": key, "descriptor": n.descriptor,
                         "dependencies": [[dep, visit(dep)] for dep in n.dependencies]}
            else:
                raise ValueError("undeclared dependency: " + key)
            self._hashes[key] = digest(value)
            active.remove(key)
            return self._hashes[key]
        for key in sorted((*self._facts, *self._nodes)):
            visit(key)
        self.sha256 = digest(self.to_dict())

    def to_dict(self):
        return {"schema": "prlm.live-context.v1", "facts": clone(self._facts),
                "nodes": {k: asdict(v) for k, v in sorted(self._nodes.items())}}

    @classmethod
    def from_dict(cls, value):
        if value.get("schema") != "prlm.live-context.v1" or set(value) != {"schema", "facts", "nodes"}:
            raise ValueError("unsupported context")
        return cls(value["facts"], {k: Node(tuple(v["dependencies"]), v["descriptor"])
                                    for k, v in value["nodes"].items()})

    def fingerprint(self, stable_id):
        return self._hashes[stable_id]

    def edit(self, updates=None, *, remove=(), nodes=None):
        facts = clone(self._facts)
        for key in remove:
            if key not in facts:
                raise ValueError("cannot remove an absent fact")
            del facts[key]
        facts.update(updates or {})
        return Context(facts, self._nodes if nodes is None else nodes)

    def delta(self, previous):
        names = set(self._hashes) | set(previous._hashes)
        changed = sorted(k for k in names if self._hashes.get(k) != previous._hashes.get(k))
        return {"from": previous.sha256, "to": self.sha256, "changed": changed,
                "reusable": sorted(names - set(changed))}


class IntegrityError(S.ContractViolation):
    pass


class EvidenceStore:
    """SQLite receipts plus per-action process locks; cache writes are atomic."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.locks = self.path.with_name(self.path.name + ".locks")
        self.locks.mkdir(exist_ok=True)
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS contexts (sha TEXT PRIMARY KEY, body BLOB NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS lineage (child TEXT, parent TEXT, PRIMARY KEY(child,parent))")
            db.execute("CREATE TABLE IF NOT EXISTS observations (key TEXT PRIMARY KEY, sha TEXT NOT NULL, body BLOB NOT NULL)")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA synchronous=FULL")
        try:
            with db:
                yield db
        finally:
            db.close()

    @contextmanager
    def locked(self, key):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid action digest")
        with (self.locks / key).open("a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def remember(self, context, parent=None):
        body = canonical(context.to_dict())
        if parent is not None:
            self.restore(parent)  # provenance cannot point to a nonexistent snapshot
        with self._db() as db:
            found = db.execute("SELECT body FROM contexts WHERE sha=?", (context.sha256,)).fetchone()
            if found is not None and bytes(found[0]) != body:
                raise IntegrityError("context content-address mismatch")
            db.execute("INSERT OR IGNORE INTO contexts VALUES (?,?)", (context.sha256, body))
            if parent is not None:
                db.execute("INSERT OR IGNORE INTO lineage VALUES (?,?)", (context.sha256, parent))
        return context.sha256

    def restore(self, sha):
        with self._db() as db:
            row = db.execute("SELECT body FROM contexts WHERE sha=?", (sha,)).fetchone()
        if row is None:
            raise KeyError(sha)
        body = bytes(row[0])
        if hashlib.sha256(body).hexdigest() != sha:
            raise IntegrityError("stored context hash mismatch")
        context = Context.from_dict(json.loads(body))
        if context.sha256 != sha:
            raise IntegrityError("stored context is not canonical")
        return context

    def get(self, key):
        with self._db() as db:
            row = db.execute("SELECT sha,body FROM observations WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        sha, body = row[0], bytes(row[1])
        if hashlib.sha256(body).hexdigest() != sha:
            raise IntegrityError("stored observation hash mismatch")
        try:
            value = json.loads(body)
        except (ValueError, TypeError) as exc:
            raise IntegrityError("stored observation JSON is malformed") from exc
        if (not isinstance(value, dict) or value.get("schema") != "prlm.live-observation.v1"
                or set(value) != {"schema", "action_key", "identity", "observation"}
                or value.get("action_key") != key or canonical(value) != body
                or not isinstance(value.get("identity"), dict) or digest(value["identity"]) != key
                or not isinstance(value.get("observation"), dict)):
            raise IntegrityError("stored observation identity mismatch")
        return value

    def put(self, key, value):
        body = canonical(value)
        if len(body) > 16 * 1024 * 1024 or value.get("action_key") != key:
            raise ValueError("invalid or oversized observation receipt")
        sha = hashlib.sha256(body).hexdigest()
        with self._db() as db:
            previous = db.execute("SELECT sha,body FROM observations WHERE key=?", (key,)).fetchone()
            if previous is not None and (previous[0] != sha or bytes(previous[1]) != body):
                raise IntegrityError("a realized observation cannot be silently replaced")
            db.execute("INSERT OR IGNORE INTO observations VALUES (?,?,?)", (key, sha, body))
        return sha


def validate_observation(observation, bound):
    S.validate_observation(observation, bound)
    try:
        encoded = json.loads(canonical(asdict(observation)))
    except (TypeError, ValueError) as exc:
        raise S.ContractViolation("cached observations require finite JSON values") from exc
    def same(left, right):
        if type(left) is not type(right):
            return False
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(same(k, next(x for x in right if x == k))
                and same(v, right[k]) for k, v in left.items())
        if isinstance(left, list):
            return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
        return left == right
    if any(not same(getattr(observation, field), encoded[field]) for field in S.Observation.__dataclass_fields__):
        raise S.ContractViolation("cached observation fields must preserve exact JSON round-trip types")


class Runtime:
    """Cache adapter for shared Actions; callbacks remain lazy and bounded.

    The caller declares complete dependencies, deterministic invocation inputs and
    a pure observation-producing operation. A cache hit reuses one past draw; it
    is never presented as a new independent model sample.
    """
    def __init__(self, store, context, *, parent=None, receipts=None, cost_unit="generated_tokens"):
        if not isinstance(cost_unit, str) or not cost_unit:
            raise ValueError("explicit nonempty cost unit required")
        self.cost_unit = cost_unit
        self.store = store if isinstance(store, EvidenceStore) else EvidenceStore(store)
        self.context = context
        self.store.remember(context, parent)
        self.receipts = Path(receipts) if receipts else None
        if self.receipts:
            self.receipts.mkdir(parents=True, exist_ok=True)
        self.events = []
        self.contract_valid = True

    def action(self, node, action, invocation, *, effect="observation"):
        if (effect != "observation" or not isinstance(action, S.Action)
                or not isinstance(action.action_id, str) or not action.action_id
                or type(action.worst_case_cost) is not int or action.worst_case_cost <= 0
                or not callable(action.execute)):
            raise ValueError("only bounded observation actions may be memoized")
        identity = {"schema": "prlm.live-action.v1", "node_sha256": self.context.fingerprint(node),
                    "action_id": action.action_id, "worst_case_cost": action.worst_case_cost,
                    "cost_unit": self.cost_unit, "invocation": clone(invocation)}
        key = digest(identity)
        def execute_cached():
            start = time.monotonic()
            with self.store.locked(key):
                record = self.store.get(key)
                hit = record is not None
                if not hit:
                    try:
                        observation = action.execute()
                        validate_observation(observation, action.worst_case_cost)
                    except Exception:
                        self.events.append({"action_key": key, "action_id": action.action_id,
                            "cache_hit": False, "status": "error", "new_consumed_cost": action.worst_case_cost,
                            "logical_consumed_cost": action.worst_case_cost})
                        raise
                    record = {"schema": "prlm.live-observation.v1", "action_key": key,
                              "identity": identity, "observation": asdict(observation)}
                    # Transient failures are charged but never persisted as reusable evidence.
                    if observation.status != "error":
                        self.store.put(key, record)
                else:
                    if record.get("identity") != identity:
                        raise IntegrityError("cached invocation changed")
                    try:
                        fields = record["observation"]
                        observation = S.Observation(**{k: fields[k] for k in S.Observation.__dataclass_fields__})
                    except (KeyError, TypeError) as exc:
                        raise IntegrityError("cached observation schema was changed") from exc
                    validate_observation(observation, action.worst_case_cost)
                event = {"action_key": key, "action_id": action.action_id, "cache_hit": hit,
                         "status": observation.status, "evidence_id": observation.evidence_id,
                         "logical_consumed_cost": observation.consumed_cost,
                         "new_consumed_cost": 0 if hit else observation.consumed_cost,
                         "wall_seconds": time.monotonic() - start}
                self.events.append(event)
                if self.receipts:
                    path = self.receipts / (key + ".json")
                    raw = canonical({"event": event, "retained_observation": record})
                    temp = path.with_suffix(".tmp")
                    with temp.open("wb") as f:
                        f.write(raw); f.flush(); os.fsync(f.fileno())
                    os.replace(temp, path)
                return observation
        def execute():
            try:
                return execute_cached()
            except S.ContractViolation:
                self.contract_valid = False
                raise
        return S.Action(action.action_id, action.worst_case_cost, execute)

    def accounting(self):
        return {"schema": "prlm.live-accounting.v1", "context_sha256": self.context.sha256,
                "cost_unit": self.cost_unit,
                "execution_contract_valid": self.contract_valid,
                "calls": len(self.events), "hits": sum(e["cache_hit"] for e in self.events),
                "logical_consumed_cost": sum(e["logical_consumed_cost"] for e in self.events),
                "new_consumed_cost": sum(e["new_consumed_cost"] for e in self.events),
                "cache_reuse_is_new_independent_evidence": False, "events": clone(self.events)}
