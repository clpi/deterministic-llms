"""Demand-driven incremental computation for deterministic, versioned programs.

Registered callbacks use Reader for every changing input. Reads record positive
values, absence, collection membership, computed values, or evidence identity.
Changing a source dirties its recorded dependency cone. Demand repairs children
before checking parent reuse; unchanged observed values cut off reevaluation,
while transitive evidence is rebound even when the parent's code does not run.

An operation can also register a derivative repair using its previous successful
value and actual tracked observations. Checked repairs must match the reference
evaluator's current value and complete read trace before publication; REBUILD
declines an unsupported repair. Unchecked repairs explicitly trust the registered
derivative law. Repair observations are retained only for repair-capable nodes.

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


class RepairMismatch(ContractError):
    """A checked repair disagreed with its registered reference evaluator."""


# A repair may decline an unsupported change. This is deliberately not JSON.
REBUILD = object()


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
    """Pin reference/repair semantics; names are not automatic correctness proofs."""
    def __init__(self):
        self._functions = {}
        self._repairs = {}

    def register(self, op, version, pure_fn, *, repair=None, verify_repair=True):
        key = (_label(op, "operation"), _label(version, "version"))
        if key in self._functions:
            raise ContractError("operation/version already registered")
        if not callable(pure_fn):
            raise ContractError("callable evaluator required")
        if repair is not None and not callable(repair):
            raise ContractError("callable repair required")
        if type(verify_repair) is not bool:
            raise ContractError("verify_repair must be Boolean")
        self._functions[key] = pure_fn
        if repair is not None:
            self._repairs[key] = (repair, verify_repair)
        return self

    def _copy(self):
        result = Registry()
        result._functions = dict(self._functions)
        result._repairs = dict(self._repairs)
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

    @classmethod
    def from_record(cls, record):
        """Decode exact dependency syntax without asserting source authenticity."""
        fields = {"kind", "key", "observe", "observed_identity", "support_identity"}
        if type(record) is not dict or set(record) != fields:
            raise ContractError("malformed dependency record")
        value = clone(record)
        kind, key, mode = value["kind"], value["key"], value["observe"]
        if kind not in ("read", "exists", "keys") or mode not in ("value", "evidence"):
            raise ContractError("unsupported dependency observation")
        if kind == "keys":
            if type(key) is not str:
                raise ContractError("membership prefix must be a string")
        else:
            _label(key, "dependency id")
        support = _stamp(value["support_identity"])
        observed = value["observed_identity"]
        if type(observed) is not str:
            raise ContractError("serialized observation identity required")
        if mode == "evidence":
            if observed != support:
                raise ContractError("evidence observation must equal its support identity")
        else:
            try:
                item = json.loads(observed)
            except (TypeError, ValueError) as exc:
                raise ContractError("malformed observation identity") from exc
            if canonical(item) != observed:
                raise ContractError("noncanonical observation identity")
            if kind == "read":
                if (type(item) is not dict or set(item) != {"present", "value"}
                        or type(item["present"]) is not bool
                        or (not item["present"] and item["value"] is not None)):
                    raise ContractError("read identity must preserve exact presence and value")
            elif kind == "exists":
                if type(item) is not bool:
                    raise ContractError("existence identity must be Boolean")
            else:
                if type(item) is not list:
                    raise ContractError("membership identity must be a list")
                for member in item:
                    _label(member, "member id")
                    if not member.startswith(key):
                        raise ContractError("membership identity escapes its prefix")
                if item != sorted(set(item)):
                    raise ContractError("membership identity must be sorted and unique")
        return cls(**value)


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

    @classmethod
    def from_record(cls, record):
        """Validate serialized shape and evidence binding, not evaluator truth.

        This decoder does not establish currentness, authorization, external
        authenticity or that an evaluator produced the value. Runtime.validate
        and Journal publication perform the corresponding current-cut check.
        """
        fields = {"schema", "node_id", "scope", "revision", "snapshot_sha256", "value",
                  "definition", "definition_stamp", "dependencies", "evidence_identity"}
        if type(record) is not dict or set(record) != fields:
            raise ContractError("malformed receipt record")
        value = clone(record)
        if value["schema"] != RECEIPT_SCHEMA:
            raise ContractError("unsupported receipt schema")
        _label(value["node_id"], "receipt node id")
        _label(value["scope"], "receipt scope")
        if type(value["revision"]) is not int or value["revision"] < 0:
            raise ContractError("receipt revision must be a nonnegative integer")
        _stamp(value["snapshot_sha256"])
        _stamp(value["definition_stamp"])
        _stamp(value["evidence_identity"])
        definition = value["definition"]
        if definition is not None:
            if type(definition) is not str:
                raise ContractError("serialized definition identity required")
            try:
                parsed = Definition.from_record(json.loads(definition))
            except (ValueError, TypeError, KeyError) as exc:
                raise ContractError("malformed receipt definition") from exc
            if parsed.identity != definition:
                raise ContractError("noncanonical receipt definition")
        if type(value["dependencies"]) is not list:
            raise ContractError("receipt dependency list required")
        dependencies = tuple(Dependency.from_record(d) for d in value["dependencies"])
        identities = [(d.kind, d.key, d.observe) for d in dependencies]
        if len(identities) != len(set(identities)):
            raise ContractError("duplicate receipt dependency")
        if definition is None and dependencies:
            raise ContractError("base input receipt cannot have computed dependencies")
        bound = _hash({"node_id": value["node_id"], "value": value["value"],
                       "definition": definition, "definition_stamp": value["definition_stamp"],
                       "dependencies": [d.to_record() for d in dependencies]})
        if bound != value["evidence_identity"]:
            raise ContractError("receipt evidence identity does not bind its contents")
        return cls(value["node_id"], value["scope"], value["revision"], value["snapshot_sha256"],
                   canonical(value["value"]), definition, value["definition_stamp"], dependencies, bound)


@dataclass(frozen=True)
class Observation:
    """Immutable actual read data, including evidence-mode reads and absence."""
    kind: str
    key: str
    observe: str
    present: bool
    _value: str

    @property
    def value(self):
        return json.loads(self._value)


@dataclass(frozen=True)
class PreviousEvaluation:
    """The previous successful evaluation, never an untracked current read.

    A repair still has to read its complete current dependencies through Reader.
    The default checked repair compares both its result and complete current
    trace with a reference evaluator execution. Trusted repairs instead carry
    an explicit correctness obligation on their registered implementation.
    """
    receipt: Receipt
    observations: tuple[Observation, ...]

    @property
    def value(self):
        return self.receipt.value

    def _read(self, kind, key, observe):
        for item in self.observations:
            if (item.kind, item.key, item.observe) == (kind, key, observe):
                return item.value, item.present
        raise ContractError("repair requested an observation absent from the old trace")

    def get(self, key, default=None, *, observe="value"):
        value, present = self._read("read", key, observe)
        return value if present else clone(default)

    def exists(self, key, *, observe="value"):
        return self._read("exists", key, observe)[0]

    def keys(self, prefix="", *, observe="value"):
        return self._read("keys", prefix, observe)[0]

    def scan(self, prefix="", *, observe="value"):
        return {key: self.get(key, observe=observe)
                for key in self.keys(prefix, observe=observe)}


class Reader:
    """An evaluation-scoped tracked interface. Retained readers become unusable."""
    def __init__(self, runtime, *, capture_observations=False):
        self._runtime = runtime
        self._capture_observations = capture_observations
        self._dependencies = {}
        self._observations = {}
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
        if self._capture_observations:
            self._observations[(kind, key, observe)] = Observation(
                kind, key, observe, present, canonical(value))
        return value, present

    def evidence(self, key):
        """Read evidence-bound content without exposing an untracked current cut.

        Absence is tracked and returns None. Revision, scope and snapshot are
        deliberately absent: those are not dependencies of a node's evidence.
        Every returned field is covered by the observed support identity.
        """
        _, present = self._read("read", key, "evidence")
        if not present:
            return None
        receipt = self._runtime.demand(key).to_record()
        return {name: receipt[name] for name in
                ("node_id", "value", "definition", "definition_stamp", "dependencies", "evidence_identity")}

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

    def record_work(self, name, amount=1):
        """Count declared operator work separately from evaluation/copying cost."""
        if not self._open:
            raise ContractError("reader used outside its evaluation")
        _label(name, "work counter")
        if type(amount) is not int or amount < 0:
            raise ContractError("nonnegative integer work count required")
        work = self._runtime._stats["operator_work"]
        work[name] = work.get(name, 0) + amount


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
        self._observations = {}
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
                           "propagated": 0, "by_node": {}, "repair_calls": 0,
                           "repair_checks": 0, "repair_fallbacks": 0,
                           "repairs_by_node": {}, "operator_work": {}}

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
            result._observations = dict(self._observations)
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
        self._observations.pop(key, None)
        self._dirty.discard(key)
        if old is not None:
            for watch in {self._watch(dep) for dep in old.dependencies}:
                self._dependents[watch].discard(key)
                if not self._dependents[watch]:
                    del self._dependents[watch]

    def _install(self, key, receipt, observations):
        self._drop_cache(key)
        self._cache[key] = receipt
        self._observations[key] = tuple(observations)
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
                rebound, observations = [], []
                for dependency in cached.dependencies:
                    observed, present, current = self._observe(
                        dependency.kind, dependency.key, dependency.observe)
                    rebound.append(current)
                    if (definition.op, definition.version) in self._registry._repairs:
                        observations.append(Observation(dependency.kind, dependency.key,
                            dependency.observe, present, canonical(observed)))
                    if current.observed_identity != dependency.observed_identity:
                        break
                else:
                    result = self._receipt(key, cached.value_identity, rebound,
                                           definition.identity, self._definition_stamps[key])
                    self._install(key, result, observations)
                    self._stats["early_cutoffs"] += 1
                    return result
            op = (definition.op, definition.version)
            fn = self._registry._functions[op]
            repair = self._registry._repairs.get(op)
            repaired = False
            if (repair is not None and cached is not None
                    and cached.definition == definition.identity):
                self._stats["repair_calls"] += 1
                counts = self._stats["repairs_by_node"]
                counts[key] = counts.get(key, 0) + 1
                previous = PreviousEvaluation(cached, self._observations[key])
                value, reader = self._evaluate(key, repair[0], definition.params,
                                               previous=previous)
                if value is REBUILD:
                    self._stats["repair_fallbacks"] += 1
                else:
                    repaired = True
                    if repair[1]:
                        self._stats["repair_checks"] += 1
                        reference, reference_reader = self._evaluate(key, fn, definition.params)
                        if (value != reference or tuple(reader._dependencies.values()) !=
                                tuple(reference_reader._dependencies.values())):
                            raise RepairMismatch("repair differs from reference value or complete read trace")
            if not repaired:
                value, reader = self._evaluate(key, fn, definition.params)
            result = self._receipt(key, value, tuple(reader._dependencies.values()),
                                   definition.identity, self._definition_stamps[key])
            self._install(key, result, reader._observations.values())
            return result
        finally:
            self._stack.pop()

    def _evaluate(self, key, fn, params, *, previous=None):
        definition = self._definitions[key]
        reader = Reader(self, capture_observations=(definition.op, definition.version)
                        in self._registry._repairs)
        if previous is None:
            self._stats["evaluator_calls"] += 1
            self._stats["by_node"][key] = self._stats["by_node"].get(key, 0) + 1
        try:
            evaluated = fn(reader, params) if previous is None else fn(reader, params, previous)
            if reader._failed_read:
                raise ContractError("failed tracked read cannot be hidden by a cached fallback")
            if previous is not None and evaluated is REBUILD:
                return REBUILD, reader
            return canonical(evaluated), reader
        finally:
            reader._open = False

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
