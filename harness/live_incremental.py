"""Bounded reference prototype for live context and hard policy eligibility.

This is a standard-library fixture, not a production effect guard. The supported
fragment is a finite set of Boolean atoms and grounded *positive* Horn rules.
There is no negation, clock, range query, watcher, distributed transaction,
neural-state reuse, or authenticity/signature claim. Rule absence is observed
only at a complete supplied snapshot; policy results bind that entire snapshot.

An update discards the old affected facts before deriving again from roots and
unaffected facts. This matters for deletion into recursive cycles: retaining old
facts would compute a self-supporting, non-least fixed point. The affected region
uses the union of old and new dependency incidence and is conservative, not a
claim of semantically minimal work. Full snapshot equality is authoritative;
SHA-256 is an inspection fingerprint only.
"""
from dataclasses import dataclass
import hashlib
import json

import selective_policy


MAX_ATOMS = 256
MAX_RULES = 4096
SNAPSHOT_SCHEMA = "prlm.live-incremental.snapshot.v1"
CHECKPOINT_SCHEMA = "prlm.live-incremental.checkpoint.v1"


def _label(value, field):
    if not isinstance(value, str) or not value or len(value) > 256:
        raise ValueError(f"{field}: nonempty string of at most 256 characters required")
    return value


def _revision(value, field):
    if type(value) is not int or value < 0:
        raise ValueError(f"{field}: nonnegative integer required")
    return value


def _names(values, field, limit=MAX_ATOMS):
    if type(values) not in (tuple, list, set, frozenset) or len(values) > limit:
        raise ValueError(f"{field}: finite collection of at most {limit} names required")
    names = tuple(_label(v, field) for v in values)
    if len(set(names)) != len(names):
        raise ValueError(f"{field}: duplicate names")
    return tuple(sorted(names))


def _fields(record, expected, field):
    if type(record) is not dict or set(record) != set(expected):
        raise ValueError(f"{field}: unexpected or missing fields; unsupported syntax is refused")


def _json(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True)
class Rule:
    rule_id: str
    head: str
    body: tuple[str, ...]

    def __post_init__(self):
        _label(self.rule_id, "rule.rule_id")
        _label(self.head, "rule.head")
        object.__setattr__(self, "body", _names(self.body, "rule.body"))

    def to_record(self):
        return {"rule_id": self.rule_id, "head": self.head, "body": list(self.body)}

    @classmethod
    def from_record(cls, record):
        _fields(record, ("rule_id", "head", "body"), "rule")
        return cls(**record)


@dataclass(frozen=True)
class Snapshot:
    scope: str
    revision: int
    atoms: tuple[str, ...]
    roots: tuple[str, ...]
    rules: tuple[Rule, ...]

    def __post_init__(self):
        _label(self.scope, "snapshot.scope")
        _revision(self.revision, "snapshot.revision")
        atoms = _names(self.atoms, "snapshot.atoms")
        roots = _names(self.roots, "snapshot.roots")
        if not set(roots) <= set(atoms):
            raise ValueError("snapshot.roots: atom outside declared universe")
        if type(self.rules) not in (tuple, list) or len(self.rules) > MAX_RULES:
            raise ValueError(f"snapshot.rules: finite collection of at most {MAX_RULES} rules required")
        if any(type(rule) is not Rule for rule in self.rules):
            raise ValueError("snapshot.rules: only grounded positive Rule values are supported")
        if len({rule.rule_id for rule in self.rules}) != len(self.rules):
            raise ValueError("snapshot.rules: duplicate rule_id")
        for rule in self.rules:
            if not ({rule.head} | set(rule.body)) <= set(atoms):
                raise ValueError(f"snapshot.rules: {rule.rule_id} uses an atom outside declared universe")
        object.__setattr__(self, "atoms", atoms)
        object.__setattr__(self, "roots", roots)
        object.__setattr__(self, "rules", tuple(sorted(self.rules, key=lambda r: r.rule_id)))

    def to_record(self):
        return {"schema": SNAPSHOT_SCHEMA, "scope": self.scope, "revision": self.revision,
                "atoms": list(self.atoms), "roots": list(self.roots),
                "rules": [rule.to_record() for rule in self.rules]}

    @classmethod
    def from_record(cls, record):
        _fields(record, ("schema", "scope", "revision", "atoms", "roots", "rules"), "snapshot")
        if record["schema"] != SNAPSHOT_SCHEMA:
            raise ValueError("snapshot.schema: unsupported schema")
        if type(record["rules"]) is not list or len(record["rules"]) > MAX_RULES:
            raise ValueError("snapshot.rules: bounded list required")
        return cls(record["scope"], record["revision"], record["atoms"], record["roots"],
                   tuple(Rule.from_record(rule) for rule in record["rules"]))

    @property
    def identity(self):
        """Lossless canonical bytes as text, including scope and revision."""
        return _json(self.to_record())

    @property
    def sha256(self):
        """Convenience fingerprint; equality never relies on this alone."""
        return hashlib.sha256(self.identity.encode()).hexdigest()


def cold(snapshot):
    """Deterministic least fixed point over the complete supplied fragment."""
    if type(snapshot) is not Snapshot:
        raise ValueError("snapshot: validated Snapshot required")
    facts = set(snapshot.roots)
    while True:
        additions = {rule.head for rule in snapshot.rules if set(rule.body) <= facts}
        if additions <= facts:
            return frozenset(facts)
        facts.update(additions)


@dataclass(frozen=True)
class Witness:
    """One well-founded derivation, not every possible alternate support."""
    atom: str
    rule_id: str | None
    premises: tuple[str, ...]


@dataclass(frozen=True)
class Support:
    roots: tuple[str, ...]
    rules: tuple[str, ...]


@dataclass(frozen=True)
class UpdateReceipt:
    previous_identity: str
    snapshot_identity: str
    affected: tuple[str, ...]
    retained: tuple[str, ...]
    evaluated_rules: tuple[str, ...]
    rule_evaluations: int
    facts: frozenset[str]


def _derive(snapshot, facts, witnesses, region):
    """Saturate only heads in region; each new witness points backward in time."""
    candidates = tuple(rule for rule in snapshot.rules if rule.head in region)
    for atom in snapshot.roots:
        if atom in region:
            facts.add(atom)
            witnesses[atom] = Witness(atom, None, ())
    evaluations = 0
    while True:
        changed = False
        for rule in candidates:
            evaluations += 1
            if rule.head not in facts and all(atom in facts for atom in rule.body):
                witnesses[rule.head] = Witness(rule.head, rule.rule_id, rule.body)
                facts.add(rule.head)
                changed = True
        if not changed:
            return evaluations, tuple(rule.rule_id for rule in candidates)


def _affected(previous, following):
    old = {rule.rule_id: rule for rule in previous.rules}
    new = {rule.rule_id: rule for rule in following.rules}
    changed_rules = {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
    affected = (set(previous.roots) ^ set(following.roots)) | (set(previous.atoms) ^ set(following.atoms))
    for key in changed_rules:
        if key in old:
            affected.add(old[key].head)
        if key in new:
            affected.add(new[key].head)
    incidence = {}
    for rule in previous.rules + following.rules:
        for atom in rule.body:
            incidence.setdefault(atom, set()).add(rule.head)
    pending = list(sorted(affected))
    while pending:
        atom = pending.pop()
        for head in sorted(incidence.get(atom, ())):
            if head not in affected:
                affected.add(head)
                pending.append(head)
    return affected


class Engine:
    """Single-threaded in-memory reference; inputs and views are immutable."""
    def __init__(self, snapshot):
        if type(snapshot) is not Snapshot:
            raise ValueError("snapshot: validated Snapshot required")
        facts, witnesses = set(), {}
        _derive(snapshot, facts, witnesses, set(snapshot.atoms))
        self._snapshot = snapshot
        self._facts = frozenset(facts)
        self._witnesses = witnesses

    @property
    def snapshot(self):
        return self._snapshot

    @property
    def facts(self):
        return self._facts

    def support(self, atom):
        """Return root/rule provenance for one valid, history-dependent proof.

        Incremental reuse can choose a different well-founded witness from a
        cold derivation of the same snapshot. Checkpoint restore preserves the
        exact facts but may select another valid support; byte-exact provenance
        replay is not implemented or claimed.
        """
        if atom not in self._facts:
            raise ValueError("support.atom: no current derivation")
        roots, rules, visited, pending = set(), set(), set(), [atom]
        while pending:
            item = pending.pop()
            if item in visited:
                continue
            visited.add(item)
            witness = self._witnesses[item]
            if witness.rule_id is None:
                roots.add(item)
            else:
                rules.add(witness.rule_id)
                pending.extend(witness.premises)
        return Support(tuple(sorted(roots)), tuple(sorted(rules)))

    def update(self, following):
        """Atomically replace this fixture state after a consecutive revision.

        No caller-supplied cached facts are admitted. Changed rule heads and
        root/universe changes seed a conservative forward dependency cone.
        Resetting that cone to bottom handles cycles and alternate supports.
        """
        if type(following) is not Snapshot:
            raise ValueError("snapshot: validated Snapshot required")
        previous = self._snapshot
        if following.scope != previous.scope:
            raise ValueError("snapshot.scope: cross-scope update refused")
        if following.revision != previous.revision + 1:
            raise ValueError("snapshot.revision: consecutive revision required")
        affected = _affected(previous, following)
        retained = self._facts - affected
        facts = set(retained)
        witnesses = {atom: self._witnesses[atom] for atom in retained}
        evaluations, evaluated = _derive(following, facts, witnesses, affected)
        receipt = UpdateReceipt(previous.identity, following.identity, tuple(sorted(affected)),
                                tuple(sorted(retained)), evaluated, evaluations, frozenset(facts))
        self._snapshot, self._facts, self._witnesses = following, receipt.facts, witnesses
        return receipt

    def evaluate(self, policy, action_id):
        if type(policy) is not HardPolicy:
            raise ValueError("policy: validated HardPolicy required")
        if action_id != policy.action_id:
            raise ValueError("policy.action_id: action outside policy scope")
        if not {policy.allow_atom, policy.deny_atom} <= set(self.snapshot.atoms):
            raise ValueError("policy: allow/deny atom outside declared universe")
        if policy.deny_atom in self.facts:
            status, reason = "deny", "explicit_deny"
        elif policy.allow_atom in self.facts:
            status, reason = "allow", "explicit_allow"
        else:
            status, reason = "unknown", "no_allow_support"
        return Eligibility(self.snapshot.identity, policy.identity, action_id, status, reason)

    def to_record(self):
        return {"schema": CHECKPOINT_SCHEMA, "snapshot": self.snapshot.to_record(),
                "snapshot_identity": self.snapshot.identity, "snapshot_sha256": self.snapshot.sha256,
                "facts": sorted(self.facts)}

    @classmethod
    def from_record(cls, record):
        """Ordinary validated input path, with cold validation of alleged facts.

        This detects internally inconsistent fixtures, not authentic origin.
        Consistently rewritten input is a different valid input, not a forged
        signature. Historical snapshots can be inspected; resuming current
        work still requires the caller's authoritative current snapshot.
        Witness choice is reconstructed and may differ from the prior run;
        checkpoint equivalence includes snapshot and facts, not support choice.
        """
        _fields(record, ("schema", "snapshot", "snapshot_identity", "snapshot_sha256", "facts"),
                "checkpoint")
        if record["schema"] != CHECKPOINT_SCHEMA:
            raise ValueError("checkpoint.schema: unsupported schema")
        snapshot = Snapshot.from_record(record["snapshot"])
        if record["snapshot_identity"] != snapshot.identity:
            raise ValueError("checkpoint.snapshot_identity: full snapshot mismatch")
        if record["snapshot_sha256"] != snapshot.sha256:
            raise ValueError("checkpoint.snapshot_sha256: fingerprint mismatch")
        alleged = frozenset(_names(record["facts"], "checkpoint.facts"))
        if alleged != cold(snapshot):
            raise ValueError("checkpoint.facts: not the least fixed point of snapshot")
        return cls(snapshot)


@dataclass(frozen=True)
class HardPolicy:
    """One action's hard eligibility contract; no preference or score input."""
    policy_id: str
    revision: int
    action_id: str
    allow_atom: str
    deny_atom: str

    def __post_init__(self):
        for name in ("policy_id", "action_id", "allow_atom", "deny_atom"):
            _label(getattr(self, name), "policy." + name)
        _revision(self.revision, "policy.revision")
        if self.allow_atom == self.deny_atom:
            raise ValueError("policy: allow_atom and deny_atom must be distinct")

    @property
    def identity(self):
        return _json({"policy_id": self.policy_id, "revision": self.revision,
                      "action_id": self.action_id, "allow_atom": self.allow_atom,
                      "deny_atom": self.deny_atom})


@dataclass(frozen=True)
class Eligibility:
    snapshot_identity: str
    policy_identity: str
    action_id: str
    status: str
    reason: str


def simulated_commit(engine, current_policy, eligibility, action_id):
    """Check a permit at a simulated boundary; perform no external action.

    The caller supplies the authoritative current policy. This single-threaded
    equality check has no atomicity with any real external system and is not a
    capability token or authorization service. Unknown eligibility refuses.
    """
    if type(engine) is not Engine or type(eligibility) is not Eligibility:
        raise ValueError("commit: Engine and Eligibility required")
    if eligibility.snapshot_identity != engine.snapshot.identity:
        raise ValueError("commit: stale snapshot")
    if type(current_policy) is not HardPolicy or eligibility.policy_identity != current_policy.identity:
        raise ValueError("commit: stale policy")
    if action_id != eligibility.action_id or action_id != current_policy.action_id:
        raise ValueError("commit: action identity mismatch")
    current = engine.evaluate(current_policy, action_id)
    if current != eligibility:
        raise ValueError("commit: eligibility record mismatch")
    if current.status != "allow":
        raise ValueError("commit: eligibility is " + current.status)
    return current


def accept_selective(decision, engine, current_policy, eligibility, action_id):
    """Filter publication of an existing accepted selective-policy result.

    The original Decision, its observations, cost accounting, and ordered-prefix
    semantics remain unchanged. This helper does NOT establish that observations
    were generated under the current context, nor retroactively guard actions
    already performed by selective_policy.decide. It only checks current hard
    eligibility for the supplied publication action in this reference fixture.
    """
    if not isinstance(decision, selective_policy.Decision) or decision.status != "accepted":
        raise ValueError("selective decision: accepted Decision required")
    simulated_commit(engine, current_policy, eligibility, action_id)
    return decision
