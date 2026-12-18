"""Continue legacy exact policy revisions in the existing Runtime and Journal.

The original independent-additive solver, verifier, revision encoding, tied
choices and prefix reuse remain authoritative. A current pointer additionally
depends on live domain/query inputs and authority. No file-backed Controller or
second context store is needed after import; historical payload bytes survive.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import incremental_runtime as R
from incremental_journal import Conflict
import live_context as C
import live_policy as L
import pareto_policy as P
from reactive_execution import Actuator, Refused


OP = "prlm.journal-policy-current"
VERSION = "1"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SOURCES = {module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() for module in (C, L, P)}
CLAIMS = {"finite_domain_only": True, "future_accuracy_guaranteed": False, "all_certificate_stages_reverified": True}
FIELDS = set("schema parent_revision domain_sha256 context_sha256 delta status certificate audit query selection historical_selection_is_current claims sha256".split())


def _require(test, message):
    if not test:
        raise R.ContractError(message)


def _key(namespace, kind, identity):
    return R.canonical(namespace) + "/" + kind + "/" + R.canonical(identity)


def _same(left, right):
    return R.canonical(left) == R.canonical(right)


def validate_revision(value):
    """Check legacy content and semantics without constructing its old store."""
    value = R.clone(value)
    _require(type(value) is dict and set(value) == FIELDS and value["schema"] == "prlm.live-policy.v1",
             "exact legacy policy revision required")
    _require(value["sha256"] == C.digest({key: val for key, val in value.items() if key != "sha256"}),
             "legacy policy revision digest mismatch")
    certificate = value["certificate"]
    audit = P.verify_certificate(certificate)
    context = L.graph(certificate["domain"])
    _require(_same(value["audit"], audit) and _same(value["claims"], CLAIMS)
             and value["historical_selection_is_current"] is False
             and value["domain_sha256"] == certificate["domain_sha256"]
             and value["context_sha256"] == context.sha256, "legacy policy evidence or guarantee scope changed")
    if certificate["complete"]:
        expected = P.choose(certificate, value["query"])
    else:
        toy = deepcopy(certificate["domain"])
        toy["groups"] = [{"id": "schema-check", "options": [{"id": "zero", "values": [0] * len(toy["metrics"]), "payload": {}}]}]
        P.choose(P.solve(toy), value["query"])
        expected = None
    _require(_same(value["selection"], expected)
             and value["status"] == ("closed" if certificate["complete"] else "unresolved"),
             "legacy selection differs from its independently checked certificate")
    return value


def _view(reader, params):
    _require(type(params) is dict and set(params) == {"namespace", "slot", "domain", "query", "guards", "implementation"}
             and params["implementation"] == SOURCE_SHA256, "exact journal policy interpretation required")
    denied = [key for key in params["guards"] if reader.get(key, observe="evidence") is not True]
    if denied:
        return {"status": "denied", "reasons": denied, "selection": None}
    sha = reader.get(_key(params["namespace"], "active", params["slot"]), observe="evidence")
    wrapper = reader.get(_key(params["namespace"], "revision", sha), observe="evidence")
    _require(type(wrapper) is dict and set(wrapper) == {"revision", "sources"}
             and _same(wrapper["sources"], SOURCES), "policy solver/verifier/encoding identities changed")
    revision = validate_revision(wrapper["revision"])
    _require(revision["sha256"] == sha, "active revision identity changed")
    domain = reader.get(params["domain"], observe="evidence")
    query = reader.get(params["query"], observe="evidence")
    if not _same(domain, revision["certificate"]["domain"]) or not _same(query, revision["query"]):
        return {"status": "stale", "revision": sha, "selection": None, "reasons": ["live-domain-or-query-changed"]}
    return {"status": revision["status"], "revision": sha, "selection": revision["selection"],
            "claims": revision["claims"], "certificate_sha256": C.digest(revision["certificate"]),
            "reused_stages": revision["certificate"]["reused_stages"],
            "new_expansions": revision["certificate"]["new_expansions"]}


def install(registry):
    return registry.register(OP, VERSION, _view)


class Controller:
    """CAS-bound continuation/import using one immutable Journal history."""
    def __init__(self, journal, branch, namespace="inference-policy"):
        self.journal, self.branch, self.namespace = journal, R._label(branch), R._label(namespace)

    def key(self, kind, identity):
        return _key(self.namespace, kind, identity)

    def _cut(self):
        head = self.journal.head(self.branch)
        runtime = self.journal.checkout(self.branch)
        if runtime.snapshot_sha256 != head.state_id:
            raise Conflict("policy source cut changed")
        return head, runtime, runtime.export()["facts"]

    def read_revision(self, sha):
        _, _, facts = self._cut()
        wrapper = facts[self.key("revision", sha)]
        _require(_same(wrapper["sources"], SOURCES), "legacy verifier/source identity changed")
        result = validate_revision(wrapper["revision"])
        _require(result["sha256"] == sha, "revision is stored under the wrong identity")
        return result

    def _admit(self, event_id, slot, *, domain_key, query_key, guards, revision=None, previous=None, max_expansions=None):
        for value in (event_id, slot, domain_key, query_key):
            R._label(value)
        _require(type(guards) is list and bool(guards), "explicit current policy authorities required")
        for guard in guards:
            R._label(guard)
        request = R.clone({"slot": slot, "domain": domain_key, "query": query_key, "guards": guards,
                          "revision": revision, "previous": previous, "max_expansions": max_expansions})
        head, runtime, facts = self._cut()
        retry = facts.get(self.key("request", event_id))
        if retry is not None:
            if not _same(retry["request"], request):
                raise Conflict("policy event has different request bytes")
            return validate_revision(retry["result"])
        if any(runtime.demand(key).value is not True for key in guards):
            raise Refused("current authority refuses policy admission")
        domain = P.validate_domain(runtime.demand(domain_key).value)
        query = runtime.demand(query_key).value
        if revision is None:
            old = self.read_revision(previous) if previous is not None else None
            old_context = L.graph(old["certificate"]["domain"]) if old else None
            context = L.graph(domain)
            certificate = P.solve(domain, previous=old["certificate"] if old else None, max_expansions=max_expansions)
            result = {"schema": "prlm.live-policy.v1", "parent_revision": previous,
                      "domain_sha256": certificate["domain_sha256"], "context_sha256": context.sha256,
                      "delta": context.delta(old_context) if old else None,
                      "status": "closed" if certificate["complete"] else "unresolved",
                      "certificate": certificate, "audit": P.verify_certificate(certificate, domain),
                      "query": query, "selection": P.choose(certificate, query) if certificate["complete"] else None,
                      "historical_selection_is_current": False, "claims": CLAIMS}
            result["sha256"] = C.digest(result)
            result = validate_revision(result)
        else:
            result = validate_revision(revision)
        _require(_same(result["certificate"]["domain"], domain) and _same(result["query"], query),
                 "revision cannot activate against different current domain or query")
        key = self.key("revision", result["sha256"])
        wrapper = {"revision": result, "sources": SOURCES}
        _require(key not in facts or _same(facts[key], wrapper), "immutable policy revision conflicts")
        updates = {key: wrapper, self.key("active", slot): result["sha256"],
                   self.key("request", event_id): {"request": request, "result": result}}
        view = self.key("current", slot)
        definition = R.Definition(OP, VERSION, {"namespace": self.namespace, "slot": slot,
            "domain": domain_key, "query": query_key, "guards": guards, "implementation": SOURCE_SHA256})
        # Reuse the shared protected-namespace rules without creating a pool.
        checker = Actuator(self.journal, self.branch)
        updates = checker._admission(facts, updates)
        checker._admission(facts, {view: None})
        self.journal.commit(self.branch, event_id, expected_head=head.event_id,
                            updates=updates, definitions={view: definition})
        return result

    def update(self, event_id, slot, *, domain_key, query_key, guards, previous=None, max_expansions=None):
        return self._admit(event_id, slot, domain_key=domain_key, query_key=query_key, guards=guards,
                           previous=previous, max_expansions=max_expansions)

    def import_revision(self, event_id, slot, revision, *, domain_key, query_key, guards):
        return self._admit(event_id, slot, domain_key=domain_key, query_key=query_key, guards=guards, revision=revision)

    def activate(self, event_id, slot, sha, *, domain_key, query_key, guards):
        return self.import_revision(event_id, slot, self.read_revision(sha), domain_key=domain_key, query_key=query_key, guards=guards)

    def current(self, slot):
        _, runtime, _ = self._cut()
        receipt = runtime.demand(self.key("current", slot))
        _require(receipt.definition is not None, "current policy requires the registered interpreter")
        definition = R.Definition.from_record(json.loads(receipt.definition))
        _require(definition.op == OP and definition.version == VERSION
                 and definition.params.get("implementation") == SOURCE_SHA256
                 and definition.params.get("namespace") == self.namespace
                 and definition.params.get("slot") == slot,
                 "current policy requires the exact registered interpreter")
        return receipt
