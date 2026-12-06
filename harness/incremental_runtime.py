"""Demand-driven incremental computation for deterministic, versioned programs.

Registered callbacks use Reader for every changing input. Reads record positive
values, absence, collection membership, computed values, or evidence identity.
Changing a source dirties its recorded dependency cone. Demand repairs children
before checking parent reuse; unchanged observed values cut off reevaluation,
while transitive evidence is rebound even when the parent's code does not run.

This is a capability protocol, not a Python sandbox or a termination proof.
Callbacks must be deterministic and pure relative to their registered version,
params and Reader observations. External observations enter as versioned JSON
facts. Unsupported dynamic recursion raises CycleError; a terminating fixed-point
solver may be registered as an ordinary computation. There is no remote effect,
model sampling, authorization authenticity, or statistical correctness claim.

Values compare by exact canonical JSON, including bool/int/float distinctions.
Evidence fingerprints use SHA-256 for integrity binding, not truth. All public
values are defensive copies; definitions and receipts retain immutable bytes.
One runtime serializes updates and demands. A failed parent computation may
retain successfully computed children, but never publishes the failed parent.
Caught failed tracked reads also refuse publication. Recoverable failures are
explicit typed JSON values, so their dependencies remain complete and replayable.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import hashlib
import json
import math
import threading


SCHEMA = "prlm.incremental-runtime.v1"
RECEIPT_SCHEMA = "prlm.incremental-receipt.v1"


class ContractError(ValueError):
    pass


class CycleError(ContractError):
    pass


class RevisionConflict(ContractError):
    pass


def _label(value, name="label"):
    if type(value) is not str or not value or len(value) > 4096:
        raise ContractError(f"{name}: nonempty string of at most 4096 characters required")
    return value


def _json_value(value):
    kind = type(value)
    if value is None or kind in (str, bool, int):
        return
    if kind is float and math.isfinite(value):
        return
    if kind is list:
        for child in value:
            _json_value(child)
        return
    if kind is dict and all(type(k) is str for k in value):
        for child in value.values():
            _json_value(child)
        return
    raise ContractError("only exact finite JSON types are supported")


def canonical(value):
    _json_value(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def clone(value):
    return json.loads(canonical(value))


def _hash(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _stamp(value):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ContractError("invalid revision stamp")
    return value


@dataclass(frozen=True, init=False)
class Definition:
    op: str
    version: str
    _params: str

    def __init__(self, op, version, params=None):
        object.__setattr__(self, "op", _label(op, "operation"))
        object.__setattr__(self, "version", _label(version, "version"))
        object.__setattr__(self, "_params", canonical(params))

    @property
    def params(self):
        return json.loads(self._params)

    def to_record(self):
        return {"op": self.op, "version": self.version, "params": self.params}

    @property
    def identity(self):
        return canonical(self.to_record())

    @classmethod
    def from_record(cls, record):
        if type(record) is not dict or set(record) != {"op", "version", "params"}:
            raise ContractError("malformed computation definition")
        return cls(**record)


class Registry:
    """Version names are immutable declarations, not automatic purity proofs."""
    def __init__(self):
        self._functions = {}

    def register(self, op, version, pure_fn):
        key = (_label(op, "operation"), _label(version, "version"))
        if key in self._functions:
            raise ContractError("operation/version already registered")
        if not callable(pure_fn):
            raise ContractError("callable evaluator required")
        self._functions[key] = pure_fn
        return self

    def _copy(self):
        result = Registry()
        result._functions = dict(self._functions)
        return result


@dataclass(frozen=True)
class Dependency:
    kind: str
    key: str
    observe: str
    observed_identity: str
    support_identity: str

    def to_record(self):
        return {"kind": self.kind, "key": self.key, "observe": self.observe,
                "observed_identity": self.observed_identity,
                "support_identity": self.support_identity}


@dataclass(frozen=True)
class Receipt:
    node_id: str
    scope: str
    revision: int
    snapshot_sha256: str
    _value: str
    definition: str | None
    definition_stamp: str | None
    dependencies: tuple[Dependency, ...]
    evidence_identity: str

    @property
    def value(self):
        return json.loads(self._value)

    @property
    def value_identity(self):
        return self._value

    def to_record(self):
        return {"schema": RECEIPT_SCHEMA, "node_id": self.node_id,
                "scope": self.scope, "revision": self.revision,
                "snapshot_sha256": self.snapshot_sha256, "value": self.value,
                "definition": self.definition, "definition_stamp": self.definition_stamp,
                "dependencies": [d.to_record() for d in self.dependencies],
                "evidence_identity": self.evidence_identity}


class Reader:
    """An evaluation-scoped tracked interface. Retained readers become unusable."""
    def __init__(self, runtime):
        self._runtime = runtime
        self._dependencies = {}
        self._open = True
        self._failed_read = False

    def _read(self, kind, key, observe):
        if not self._open:
            raise ContractError("reader used outside its evaluation")
        if observe not in ("value", "evidence"):
            raise ContractError("observe must be value or evidence")
        if kind == "keys":
            if type(key) is not str:
                raise ContractError("prefix must be a string")
        else:
            _label(key, "read id")
        try:
            value, present, dep = self._runtime._observe(kind, key, observe)
        except BaseException:
            # An exception is not a completed dependency observation. Do not
            # cache a callback's caught-error fallback without its failed read.
            # Recoverable provider/evaluator errors must be explicit JSON data.
            self._failed_read = True
            raise
        self._dependencies[(kind, key, observe)] = dep
        return value, present

    def get(self, key, default=None, *, observe="value"):
        value, present = self._read("read", key, observe)
        return value if present else clone(default)

    def exists(self, key, *, observe="value"):
        value, _ = self._read("exists", key, observe)
        return value

    def keys(self, prefix="", *, observe="value"):
        """Enumerate base inputs, including a dependency on empty membership."""
        value, _ = self._read("keys", prefix, observe)
        return value

    def scan(self, prefix="", *, observe="value"):
        return {key: self.get(key, observe=observe)
                for key in self.keys(prefix, observe=observe)}


def explain_change(previous, current):
    """Compare observed read traces, without claiming a minimal semantic cause.

    This does not authenticate either supplied receipt or establish that it is
    current. Use Runtime.validate or the durable journal's publication gate for
    those checks. An unchanged value can still have changed supporting evidence.
    """
    if type(previous) is not Receipt or type(current) is not Receipt:
        raise ContractError("two Receipts required")
    if previous.node_id != current.node_id:
        raise ContractError("change explanation requires the same computation ID")
    def index(receipt):
        return {(d.kind, d.key, d.observe): d for d in receipt.dependencies}
    old, new = index(previous), index(current)
    def descriptor(key):
        return {"kind": key[0], "key": key[1], "observe": key[2]}
    common = sorted(old.keys() & new.keys())
    return {"schema": "prlm.incremental-change.v1", "node_id": current.node_id,
            "observation_contract": "recorded trace differences; not minimal semantic causality",
            "previous_snapshot_sha256": previous.snapshot_sha256,
            "current_snapshot_sha256": current.snapshot_sha256,
            "value_changed": previous.value_identity != current.value_identity,
            "evidence_changed": previous.evidence_identity != current.evidence_identity,
            "implementation_changed": previous.definition != current.definition,
            "definition_revision_changed": previous.definition_stamp != current.definition_stamp,
            "added_reads": [descriptor(k) for k in sorted(new.keys() - old.keys())],
            "removed_reads": [descriptor(k) for k in sorted(old.keys() - new.keys())],
            "changed_observations": [{**descriptor(k),
                "before": old[k].observed_identity, "after": new[k].observed_identity}
                for k in common if old[k].observed_identity != new[k].observed_identity],
            "changed_support": [{**descriptor(k),
                "before": old[k].support_identity, "after": new[k].support_identity}
                for k in common if old[k].support_identity != new[k].support_identity]}


def register_positive_closure(registry):
    """Reuse the original positive Horn model as a tracked solver operation.

    Definition('prlm.positive-closure', '1', {'snapshot': '<fact ID>'}) returns
    sorted derived atom names. The existing solver owns its supported fragment
    and input validation; no competing logical rule representation is introduced.
    """
    def evaluate(reader, params):
        if type(params) is not dict or set(params) != {"snapshot"}:
            raise ContractError("positive closure needs one snapshot fact ID")
        import live_incremental
        snapshot = live_incremental.Snapshot.from_record(reader.get(params["snapshot"]))
        return sorted(live_incremental.cold(snapshot))
    registry.register("prlm.positive-closure", "1", evaluate)
    return registry


class Runtime:
    def __init__(self, facts, definitions, registry, scope="default"):
        if type(registry) is not Registry:
            raise ContractError("Registry required")
        self._registry = registry._copy()
        self._scope = _label(scope, "scope")
        self._revision = 0
        self._facts, self._definitions = self._validated_state(facts, definitions)
        initial = _hash({"scope": scope, "facts": self._facts,
                         "definitions": {k: d.to_record() for k, d in self._definitions.items()}})
        self._input_stamps = {k: initial for k in self._facts}
        self._definition_stamps = {k: initial for k in self._definitions}
        self._initialize_ephemeral()

    def _initialize_ephemeral(self):
        self._cache = {}
        self._dirty = set()
        self._dependents = {}
        self._stack = []
        self._lock = threading.RLock()
        self._snapshot_text = None
        self._snapshot_hash = None
        self.reset_stats()

    def _validated_state(self, facts, definitions):
        if type(facts) is not dict or type(definitions) is not dict:
            raise ContractError("facts and definitions must be mappings")
        copied = {}
        for key, value in facts.items():
            _label(key, "fact id")
            copied[key] = clone(value)
        defs = {}
        for key, definition in definitions.items():
            _label(key, "computation id")
            if type(definition) is not Definition:
                raise ContractError("Definition required")
            if (definition.op, definition.version) not in self._registry._functions:
                raise ContractError("unregistered operation/version")
            defs[key] = definition
        if set(copied) & set(defs):
            raise ContractError("input and computation IDs must be disjoint")
        return copied, defs

    @property
    def scope(self):
        return self._scope

    @property
    def revision(self):
        return self._revision

    @property
    def stats(self):
        with self._lock:
            return clone(self._stats)

    def reset_stats(self):
        with self._lock:
            self._stats = {"evaluator_calls": 0, "validations": 0, "cache_hits": 0,
                           "early_cutoffs": 0, "input_reads": 0, "membership_reads": 0,
                           "propagated": 0, "by_node": {}}

    def export(self):
        with self._lock:
            return {"schema": SCHEMA, "scope": self.scope, "revision": self.revision,
                    "facts": clone(self._facts),
                    "definitions": {k: d.to_record() for k, d in sorted(self._definitions.items())},
                    "input_stamps": dict(self._input_stamps),
                    "definition_stamps": dict(self._definition_stamps)}

    @property
    def snapshot_identity(self):
        with self._lock:
            if self._snapshot_text is None:
                self._snapshot_text = canonical(self.export())
            return self._snapshot_text

    @property
    def snapshot_sha256(self):
        with self._lock:
            if self._snapshot_hash is None:
                self._snapshot_hash = hashlib.sha256(self.snapshot_identity.encode()).hexdigest()
            return self._snapshot_hash

    @classmethod
    def restore(cls, payload, registry):
        required = {"schema", "scope", "revision", "facts", "definitions",
                    "input_stamps", "definition_stamps"}
        if type(payload) is not dict or set(payload) != required or payload["schema"] != SCHEMA:
            raise ContractError("malformed runtime snapshot")
        if type(payload["revision"]) is not int or payload["revision"] < 0:
            raise ContractError("invalid snapshot revision")
        if type(payload["definitions"]) is not dict:
            raise ContractError("malformed snapshot definitions")
        definitions = {k: Definition.from_record(v) for k, v in payload["definitions"].items()}
        result = cls(payload["facts"], definitions, registry, payload["scope"])
        for field, current in (("input_stamps", result._facts),
                               ("definition_stamps", result._definitions)):
            stamps = payload[field]
            if type(stamps) is not dict or not set(current) <= set(stamps):
                raise ContractError("snapshot lacks input/definition generation stamps")
            for key, value in stamps.items():
                _label(key, "stamp id")
                _stamp(value)
            setattr(result, "_" + field, dict(stamps))
        result._revision = payload["revision"]
        # No cached code, observations, or receipts are trusted during restore.
        return result

    def cold_runtime(self):
        with self._lock:
            return type(self).restore(self.export(), self._registry)

    def cold(self, key):
        return self.cold_runtime().demand(key)

    def fork(self, scope=None):
        with self._lock:
            result = self.cold_runtime()
            if scope is not None:
                result._scope = _label(scope, "scope")
            result._cache = dict(self._cache)
            result._dirty = set(self._dirty)
            result._dependents = {k: set(v) for k, v in self._dependents.items()}
            return result

    def update(self, updates=None, *, remove=(), definitions=None,
               remove_definitions=(), expected_revision=None):
        with self._lock:
            if self._stack:
                raise ContractError("cannot update during evaluation")
            if expected_revision is not None and (type(expected_revision) is not int
                                                  or expected_revision != self.revision):
                raise RevisionConflict("snapshot revision changed")
            updates = {} if updates is None else updates
            definitions = {} if definitions is None else definitions
            if type(updates) is not dict or type(definitions) is not dict:
                raise ContractError("updates and definitions must be mappings")
            removals = self._removals(remove, "input removals")
            removed_defs = self._removals(remove_definitions, "definition removals")
            if set(updates) & removals or set(definitions) & removed_defs:
                raise ContractError("cannot write and remove the same ID")
            if not removals <= set(self._facts) or not removed_defs <= set(self._definitions):
                raise ContractError("cannot remove absent input or definition")
            facts = {k: v for k, v in self._facts.items() if k not in removals}
            facts.update(updates)
            defs = {k: v for k, v in self._definitions.items() if k not in removed_defs}
            defs.update(definitions)
            facts, defs = self._validated_state(facts, defs)
            changed_inputs = set(updates) | removals
            changed_defs = set(definitions) | removed_defs
            changed = changed_inputs | changed_defs
            previous = self.snapshot_sha256
            stamp = _hash({"parent": self.snapshot_identity, "revision": self.revision + 1,
                           "updates": updates, "remove": sorted(removals),
                           "definitions": {k: d.to_record() for k, d in definitions.items()},
                           "remove_definitions": sorted(removed_defs)})
            seeds = set(changed)
            for (kind, prefix), parents in self._dependents.items():
                if kind == "prefix" and any(k.startswith(prefix) for k in changed_inputs):
                    seeds.update(parents)
            dirty, pending = set(), deque(seeds)
            while pending:
                key = pending.popleft()
                if key in dirty:
                    continue
                dirty.add(key)
                pending.extend(self._dependents.get(("id", key), ()))
            # Everything above is validation/planning; now publish one state.
            self._facts, self._definitions = facts, defs
            self._revision += 1
            self._input_stamps.update({k: stamp for k in changed_inputs})
            self._definition_stamps.update({k: stamp for k in changed_defs})
            self._snapshot_text = self._snapshot_hash = None
            self._dirty.update(dirty & set(self._cache))
            for key in removed_defs:
                self._drop_cache(key)
            self._stats["propagated"] += len(dirty)
            return {"revision": self.revision, "previous_snapshot_sha256": previous,
                    "snapshot_sha256": self.snapshot_sha256,
                    "changed": sorted(changed), "dirty": sorted(self._dirty)}

    @staticmethod
    def _removals(values, name):
        if type(values) not in (tuple, list, set, frozenset):
            raise ContractError(name + ": finite collection required")
        for key in values:
            _label(key, name)
        if len(values) != len(set(values)):
            raise ContractError(name + ": duplicate IDs")
        return set(values)

    def _support(self, key):
        if key in self._facts:
            return _hash({"kind": "input", "id": key, "value": self._facts[key],
                          "stamp": self._input_stamps[key]})
        if key in self._definitions:
            return _hash({"kind": "definition", "id": key,
                          "definition": self._definitions[key].to_record(),
                          "stamp": self._definition_stamps[key]})
        return _hash({"kind": "absent", "id": key,
                      "input_tombstone": self._input_stamps.get(key),
                      "definition_tombstone": self._definition_stamps.get(key)})

    def _observe(self, kind, key, observe):
        if kind == "keys":
            self._stats["membership_reads"] += 1
            value = sorted(k for k in self._facts if k.startswith(key))
            support = _hash({"kind": "membership", "prefix": key,
                             "members": value,
                             "revisions": [[k, self._input_stamps[k]]
                                           for k in sorted(self._input_stamps)
                                           if k.startswith(key)]})
            observed = canonical(value)
            present = True
        elif kind == "exists":
            self._stats["input_reads"] += 1
            value = key in self._facts or key in self._definitions
            present = True
            support = self._support(key)
            observed = canonical(value)
        elif kind == "read":
            if key in self._definitions:
                result = self._demand(key)
                value, present, support = result.value, True, result.evidence_identity
            else:
                self._stats["input_reads"] += 1
                present = key in self._facts
                value = clone(self._facts[key]) if present else None
                support = self._support(key)
            observed = canonical({"present": present, "value": value})
        else:
            raise ContractError("unknown dependency kind")
        dep = Dependency(kind, key, observe,
                         support if observe == "evidence" else observed, support)
        return value, present, dep

    @staticmethod
    def _watch(dep):
        return ("prefix", dep.key) if dep.kind == "keys" else ("id", dep.key)

    def _drop_cache(self, key):
        old = self._cache.pop(key, None)
        self._dirty.discard(key)
        if old is not None:
            for watch in {self._watch(dep) for dep in old.dependencies}:
                self._dependents[watch].discard(key)
                if not self._dependents[watch]:
                    del self._dependents[watch]

    def _install(self, key, receipt):
        self._drop_cache(key)
        self._cache[key] = receipt
        for dep in receipt.dependencies:
            self._dependents.setdefault(self._watch(dep), set()).add(key)

    def _receipt(self, key, value_text, dependencies, definition, stamp):
        evidence = _hash({"node_id": key, "value": json.loads(value_text),
                          "definition": definition, "definition_stamp": stamp,
                          "dependencies": [d.to_record() for d in dependencies]})
        return Receipt(key, self.scope, self.revision, self.snapshot_sha256,
                       value_text, definition, stamp, tuple(dependencies), evidence)

    def _rebind(self, receipt):
        return replace(receipt, scope=self.scope, revision=self.revision,
                       snapshot_sha256=self.snapshot_sha256)

    def demand(self, key):
        with self._lock:
            _label(key, "demand id")
            if key in self._facts:
                return self._receipt(key, canonical(self._facts[key]), (), None,
                                     self._input_stamps[key])
            if key not in self._definitions:
                raise KeyError(key)
            return self._demand(key)

    def _demand(self, key):
        if key in self._stack:
            raise CycleError("dynamic dependency cycle: " + " -> ".join(self._stack + [key]))
        cached = self._cache.get(key)
        if cached is not None and key not in self._dirty:
            self._stats["cache_hits"] += 1
            return self._rebind(cached)
        definition = self._definitions[key]
        self._stack.append(key)
        try:
            if cached is not None and cached.definition == definition.identity:
                self._stats["validations"] += 1
                rebound = []
                for dependency in cached.dependencies:
                    _, _, current = self._observe(dependency.kind, dependency.key, dependency.observe)
                    rebound.append(current)
                    if current.observed_identity != dependency.observed_identity:
                        break
                else:
                    result = self._receipt(key, cached.value_identity, rebound,
                                           definition.identity, self._definition_stamps[key])
                    self._install(key, result)
                    self._stats["early_cutoffs"] += 1
                    return result
            reader = Reader(self)
            self._stats["evaluator_calls"] += 1
            self._stats["by_node"][key] = self._stats["by_node"].get(key, 0) + 1
            try:
                fn = self._registry._functions[(definition.op, definition.version)]
                evaluated = fn(reader, definition.params)
                if reader._failed_read:
                    raise ContractError("failed tracked read cannot be hidden by a cached fallback")
                value = canonical(evaluated)
            finally:
                reader._open = False
            result = self._receipt(key, value, tuple(reader._dependencies.values()),
                                   definition.identity, self._definition_stamps[key])
            self._install(key, result)
            return result
        finally:
            self._stack.pop()

    def validate(self, receipt):
        if type(receipt) is not Receipt:
            raise ContractError("Receipt required")
        return canonical(self.demand(receipt.node_id).to_record()) == canonical(receipt.to_record())

    def explain(self, key):
        """Return the current tracked derivation, not an unproved causal story."""
        receipt = self.demand(key)
        return {"schema": "prlm.incremental-explanation.v1", "receipt": receipt.to_record(),
                "observation_contract": "recorded dynamic reads and declared evaluator version",
                "minimal_semantic_cause_claimed": False,
                "callback_purity_is_a_declared_premise": True}
