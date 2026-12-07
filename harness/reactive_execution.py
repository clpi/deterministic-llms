"""Local, journaled policy-to-action protocol over the shared context state.

This module never calls a provider. It atomically reserves named integer resource
units, checks a current decision, fences one local dispatch claim, and records
the observed outcome. Unknown external completion retains its reservation.
The caller must enforce provider idempotency/fencing before remote execution.
All state is ordinary Runtime data in the existing Journal; no second ledger,
clock, policy evaluator, cache or database is introduced.
"""
from __future__ import annotations

import hashlib

from incremental_runtime import ContractError, canonical, clone
from incremental_journal import Conflict


SCHEMA = "prlm.reactive-execution.v1"


def _name(value):
    if type(value) is not str or not value or len(value) > 1024:
        raise ContractError("nonempty identifier of at most 1024 characters required")
    return value


def _integer(value):
    if type(value) is not int or value < 0:
        raise ContractError("nonnegative integer resource/time quantity required")
    return value


def _vector(value):
    if type(value) is not dict:
        raise ContractError("named integer resource vector required")
    validated = {_name(k): _integer(v) for k, v in value.items()}
    return dict(sorted(validated.items()))


def _digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class Refused(ContractError):
    """A well-formed action is currently ineligible or under-resourced."""


class Actuator:
    """A protocol endpoint for trusted local writers, not an access-control sandbox.

    Every method reads one captured cut and commits with its exact head. A racing
    writer causes Conflict. Idempotency binds the canonical original request,
    before any derived state is recomputed. Forked histories cannot dispatch
    using the originating branch's inherited resource pool.
    """
    def __init__(self, journal, branch, namespace="execution"):
        self.journal, self.branch = journal, _name(branch)
        self.namespace = _name(namespace)

    def _key(self, kind, identity=""):
        return self._prefix(kind) + canonical(identity)

    def _prefix(self, kind):
        # Encode the namespace as well as the leaf. A hierarchical namespace
        # must not be mistaken for another namespace's record inventory.
        return canonical(self.namespace) + "/" + kind + "/"

    def _cut(self, expected_head=None):
        head = self.journal.head(self.branch)
        runtime = self.journal.checkout(self.branch)
        if runtime.snapshot_sha256 != head.state_id:
            raise Conflict("branch changed while capturing execution cut")
        if expected_head is not None and head.event_id != expected_head:
            raise Conflict("execution expected a different branch head")
        return head, runtime

    def _data(self, runtime):
        return runtime.export()["facts"]

    def _retry(self, facts, event_id, request):
        record = facts.get(self._key("request", event_id))
        if record is None:
            return None
        if canonical(record["request"]) != canonical(request):
            raise Conflict("execution idempotency key has different request bytes")
        return clone(record["result"])

    def _configuration(self, runtime, facts):
        configuration = facts.get(self._key("configuration"))
        if configuration is None:
            raise ContractError("execution resources are not configured")
        if configuration["branch"] != self.branch or configuration["scope"] != runtime.scope:
            raise Refused("a hypothetical fork cannot dispatch against inherited resources")
        return configuration

    def _commit(self, head, event_id, request, updates, result):
        result = {"schema": SCHEMA, "event_id": event_id, "branch": self.branch,
                  "based_on": head.event_id, **clone(result)}
        updates = clone(updates)
        updates[self._key("request", event_id)] = {"request": clone(request), "result": result}
        self.journal.commit(self.branch, event_id, expected_head=head.event_id, updates=updates)
        return result

    def _admission(self, facts, admission):
        """Validate caller-owned facts to publish in the same CAS as an effect.

        This is composition, not authorization. The trusted caller owns its
        namespace; it cannot use this seam to rewrite any configured actuator's
        accounting, fence, intent, configuration or idempotency records.
        """
        if admission is None:
            return {}
        if type(admission) is not dict:
            raise ContractError("atomic admission must be a fact mapping")
        reserved = {canonical(self.namespace) + "/"}
        suffix = 'configuration/""'
        reserved.update(key[:-len(suffix)] for key in facts if key.endswith("/" + suffix))
        for key in admission:
            _name(key)
            if any(key.startswith(prefix) for prefix in reserved):
                raise ContractError("atomic admission cannot write an actuator-owned namespace")
        return clone(admission)

    def configure(self, event_id, capacities, *, clock_key=None, expected_head=None):
        """Create a pool. Units and charging meanings are application contracts."""
        _name(event_id)
        capacities = _vector(capacities)
        if clock_key is not None:
            _name(clock_key)
        request = {"kind": "configure", "namespace": self.namespace,
                   "capacities": capacities, "clock_key": clock_key}
        head, runtime = self._cut()
        facts = self._data(runtime)
        if self._key("configuration") in facts:
            self._configuration(runtime, facts)
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        if expected_head is not None and head.event_id != expected_head:
            raise Conflict("configuration expected a different branch head")
        if self._key("configuration") in facts:
            raise Conflict("execution namespace is already configured")
        configuration = {"branch": self.branch, "scope": runtime.scope,
                         "capacities": capacities, "clock_key": clock_key}
        updates = {self._key("configuration"): configuration,
                   self._key("fence"): 0}
        return self._commit(head, event_id, request, updates, {"status": "configured"})

    def _totals(self, facts, configuration):
        if type(configuration) is not dict or "capacities" not in configuration:
            raise ContractError("resource configuration lacks capacities")
        capacities = _vector(configuration["capacities"])
        spent = {name: 0 for name in capacities}
        held = dict(spent)
        fields = {"intent_id", "action", "decision_id", "reservation", "expires_at", "status",
                  "prepared_receipt", "fence", "worker", "actual", "observation", "claim_receipt"}
        for key, record in facts.items():
            if not key.startswith(self._prefix("intent")):
                continue
            # Imported state follows the same accounting contract. Invalid
            # records must block accounting, never silently discard a charge.
            if type(record) is not dict or set(record) != fields:
                raise ContractError("malformed execution intent accounting record")
            if key != self._key("intent", _name(record["intent_id"])):
                raise ContractError("intent identity does not match its stored key")
            status = record["status"]
            if status not in ("prepared", "claimed", "uncertain", "completed", "failed", "canceled"):
                raise ContractError("unsupported intent accounting status")
            reservation = _vector(record["reservation"])
            if not set(reservation) <= set(capacities):
                raise ContractError("stored reservation names an unknown resource")
            if status in ("completed", "failed"):
                actual = _vector(record["actual"])
                if set(actual) != set(reservation):
                    raise ContractError("stored terminal cost must cover exactly the reserved resources")
                for name, amount in actual.items():
                    spent[name] += amount
            elif record["actual"] is not None:
                raise ContractError("nonterminal or canceled intent cannot carry a settled cost")
            elif status in ("prepared", "claimed", "uncertain"):
                for name, amount in reservation.items():
                    held[name] += amount
        return {name: {"capacity": cap, "spent": spent[name], "held": held[name],
                       "available": cap - spent[name] - held[name]}
                for name, cap in capacities.items()}

    def status(self):
        head, runtime = self._cut()
        facts = self._data(runtime)
        configuration = self._configuration(runtime, facts)
        totals = self._totals(facts, configuration)
        return {"head": head.event_id, "resources": totals,
                "within_capacity": all(v["available"] >= 0 for v in totals.values()),
                "intents": {record["intent_id"]: clone(record) for key, record in facts.items()
                            if key.startswith(self._prefix("intent"))}}

    def _clock(self, runtime, configuration):
        if configuration["clock_key"] is None:
            return None
        return _integer(runtime.demand(configuration["clock_key"]).value)

    def _decision(self, runtime, decision_id, action, intent_id=None):
        receipt = runtime.demand(decision_id)
        if receipt.definition is None:
            raise ContractError("execution decision must be a registered derived computation")
        value = receipt.value
        if type(value) is not dict or value.get("status") not in ("allow", "deny", "unknown"):
            raise ContractError("decision must declare allow/deny/unknown and bind an action")
        if value["status"] == "allow" and "action" not in value:
            raise ContractError("allow decision must bind an action")
        if value["status"] != "allow" or canonical(value.get("action")) != canonical(action):
            raise Refused("current decision does not allow this exact action")
        if "intent_id" in value and value["intent_id"] != intent_id:
            raise Refused("current decision is bound to another execution intent")
        return receipt

    def prepare(self, event_id, intent_id, *, action, decision_id, reservation,
                expires_at=None, expected_head=None, admission=None):
        """Reserve all resources and persist one immutable action intent atomically."""
        _name(event_id); _name(intent_id); _name(decision_id)
        action = clone(action)
        reservation = _vector(reservation)
        if expires_at is not None:
            _integer(expires_at)
        request = {"kind": "prepare", "namespace": self.namespace, "intent_id": intent_id,
                   "action": action, "decision_id": decision_id, "reservation": reservation,
                   "expires_at": expires_at}
        if admission is not None:
            request["admission"] = clone(admission)
        head, runtime = self._cut()
        facts = self._data(runtime)
        configuration = self._configuration(runtime, facts)
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        additions = self._admission(facts, request.get("admission"))
        if expected_head is not None and head.event_id != expected_head:
            raise Conflict("prepare expected a different branch head")
        if self._key("intent", intent_id) in facts:
            raise Conflict("intent identifier already exists")
        if not set(reservation) <= set(configuration["capacities"]):
            raise ContractError("reservation names an unknown resource")
        now = self._clock(runtime, configuration)
        if expires_at is not None and (now is None or expires_at <= now):
            raise Refused("reservation expiry requires a current explicit clock and future deadline")
        receipt = self._decision(runtime, decision_id, action, intent_id)
        totals = self._totals(facts, configuration)
        if any(amount > totals[name]["available"] for name, amount in reservation.items()):
            raise Refused("joint resource reservation would exceed capacity")
        if any(v["available"] < 0 for v in totals.values()):
            raise Refused("prior observed resource overrun requires reconciliation")
        intent = {"intent_id": intent_id, "action": action, "decision_id": decision_id,
                  "reservation": reservation, "expires_at": expires_at, "status": "prepared",
                  "prepared_receipt": receipt.to_record(), "fence": None, "worker": None,
                  "actual": None, "observation": None, "claim_receipt": None}
        return self._commit(head, event_id, request, {**additions, self._key("intent", intent_id): intent},
                            {"status": "prepared", "intent_id": intent_id})

    def claim(self, event_id, intent_id, *, worker, expected_head=None):
        """Revalidate now, then persist a single local dispatch claim and fence.

        A returned claim is a request for a driver to act. It is not evidence the
        provider accepted anything, nor a capability valid after later revocation.
        """
        _name(event_id); _name(intent_id); _name(worker)
        request = {"kind": "claim", "namespace": self.namespace, "intent_id": intent_id,
                   "worker": worker}
        head, runtime = self._cut()
        facts = self._data(runtime)
        configuration = self._configuration(runtime, facts)
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        if expected_head is not None and head.event_id != expected_head:
            raise Conflict("claim expected a different branch head")
        key = self._key("intent", intent_id)
        if key not in facts:
            raise ContractError("unknown intent")
        intent = clone(facts[key])
        if intent["status"] != "prepared":
            raise Refused("only a prepared intent can be claimed")
        now = self._clock(runtime, configuration)
        if intent["expires_at"] is not None and now >= intent["expires_at"]:
            raise Refused("prepared intent expired before dispatch")
        receipt = self._decision(runtime, intent["decision_id"], intent["action"], intent_id)
        prepared = intent["prepared_receipt"]
        if (receipt.definition != prepared["definition"]
                or receipt.definition_stamp != prepared["definition_stamp"]):
            raise Refused("decision interpretation changed after preparation; create a new intent")
        if any(v["available"] < 0 for v in self._totals(facts, configuration).values()):
            raise Refused("observed resource overrun blocks further dispatch")
        fence = _integer(facts[self._key("fence")]) + 1
        intent.update(status="claimed", worker=worker, fence=fence, claim_receipt=receipt.to_record())
        dispatch_id = _digest({"branch": self.branch, "scope": runtime.scope,
                               "namespace": self.namespace, "intent_id": intent_id})
        result = {"status": "claimed", "intent_id": intent_id, "action": intent["action"],
                  "worker": worker, "fence": fence, "dispatch_id": dispatch_id,
                  "decision_evidence": receipt.evidence_identity,
                  "remote_completion": "unobserved"}
        return self._commit(head, event_id, request, {key: intent, self._key("fence"): fence}, result)

    def cancel(self, event_id, intent_id, *, reason, expected_head=None, admission=None):
        """Release an undispatched intent; claimed/uncertain work needs settlement."""
        _name(event_id); _name(intent_id); _name(reason)
        request = {"kind": "cancel", "namespace": self.namespace, "intent_id": intent_id,
                   "reason": reason}
        if admission is not None:
            request["admission"] = clone(admission)
        head, runtime = self._cut()
        facts = self._data(runtime)
        self._configuration(runtime, facts)
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        additions = self._admission(facts, request.get("admission"))
        if expected_head is not None and head.event_id != expected_head:
            raise Conflict("cancel expected a different branch head")
        key = self._key("intent", intent_id)
        if key not in facts:
            raise ContractError("unknown intent")
        intent = clone(facts[key])
        if intent["status"] != "prepared":
            raise Refused("a dispatched or settled intent cannot release its reservation by canceling")
        intent.update(status="canceled", observation={"reason": reason})
        return self._commit(head, event_id, request, {**additions, key: intent},
                            {"status": "canceled", "intent_id": intent_id})

    def settle(self, event_id, intent_id, *, worker, fence, status, observation,
               actual=None, expected_head=None, admission=None):
        """Record an admitted outcome. Unknown completion holds the full reserve.

        An actual overrun is recorded as a breach, never erased to preserve a cap
        claim. Future preparation is blocked while capacity is exceeded. The
        driver supplies authenticated observations; this layer cannot invent them.
        """
        _name(event_id); _name(intent_id); _name(worker); _integer(fence)
        if status not in ("completed", "failed", "uncertain"):
            raise ContractError("settlement status must be completed, failed or uncertain")
        observation = clone(observation)
        actual = None if actual is None else _vector(actual)
        if (status == "uncertain") != (actual is None):
            raise ContractError("uncertain completion has unknown cost; terminal completion requires actual cost")
        request = {"kind": "settle", "namespace": self.namespace, "intent_id": intent_id,
                   "worker": worker, "fence": fence, "status": status,
                   "observation": observation, "actual": actual}
        if admission is not None:
            request["admission"] = clone(admission)
        head, runtime = self._cut()
        facts = self._data(runtime)
        configuration = self._configuration(runtime, facts)
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        additions = self._admission(facts, request.get("admission"))
        if expected_head is not None and head.event_id != expected_head:
            raise Conflict("settlement expected a different branch head")
        key = self._key("intent", intent_id)
        if key not in facts:
            raise ContractError("unknown intent")
        intent = clone(facts[key])
        if intent["status"] not in ("claimed", "uncertain"):
            raise Refused("only a claimed or uncertain intent can settle")
        if worker != intent["worker"] or fence != intent["fence"]:
            raise Refused("worker or dispatch fence mismatch")
        if actual is not None and set(actual) != set(intent["reservation"]):
            raise ContractError("terminal cost must cover exactly the reserved resource dimensions")
        intent.update(status=status, observation=observation, actual=actual)
        changed = {**facts, key: intent}
        resources = self._totals(changed, configuration)
        overrun = actual is not None and any(actual[n] > cap for n, cap in intent["reservation"].items())
        return self._commit(head, event_id, request, {**additions, key: intent},
                            {"status": status, "intent_id": intent_id, "overrun": overrun,
                             "resources": resources,
                             "within_capacity": all(v["available"] >= 0 for v in resources.values())})

