"""Admit realized inference into the existing Runtime, Journal and Actuator.

Legacy observation bytes, evidence IDs and logical costs remain unchanged.
Current dependency/interpretation/permission checks are derived Runtime nodes;
new physical work uses the configured Actuator pool. No second cache, revision
directory or resource allowance is created. Imports describe already incurred
work and never charge the current pool again.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3

import incremental_adapters as A
import incremental_runtime as R
from incremental_journal import Conflict
import live_context as C
from reactive_execution import Actuator, Refused
import selective_policy as S


SCHEMA = "prlm.journal-inference.v1"
VERSION = "1"
BINDING = "prlm.journal-inference-binding"
OBSERVATION = "prlm.journal-inference-observation"
DISPATCH = "prlm.journal-inference-dispatch"
SELECTIVE = "prlm.journal-inference-selective"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
CODEC = {"name": "prlm.live-context.canonical", "hash": "sha256",
         "source_sha256": hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest()}


def _require(test, message):
    if not test:
        raise R.ContractError(message)


def _key(namespace, kind, identity):
    return R.canonical(namespace) + "/" + kind + "/" + R.canonical(identity)


def _same(a, b):
    return R.canonical(a) == R.canonical(b)


def _name(value):
    return R._label(value)


def _params(value, fields):
    _require(type(value) is dict and set(value) == set(fields.split()) | {"implementation"}
             and value["implementation"] == SOURCE_SHA256, "exact inference interpreter parameters required")


def _definition(operation, **params):
    return R.Definition(operation, VERSION, {**params, "implementation": SOURCE_SHA256})


def _registered(evidence, operation):
    _require(evidence is not None and evidence["definition"] is not None,
             "inference view must be a registered computation")
    definition = R.Definition.from_record(json.loads(evidence["definition"]))
    _require(definition.op == operation and definition.version == VERSION
             and definition.params.get("implementation") == SOURCE_SHA256,
             "inference view interpretation changed")
    return evidence["value"]


def _semantics(value):
    _require(type(value) is dict and set(value) == {"canonicalizer", "verifier"},
             "explicit canonicalizer and verifier identities required")
    for identity in value.values():
        _require(type(identity) is dict and bool(identity), "nonempty versioned interpretation identity required")
        _require(type(identity.get("name")) is str and bool(identity["name"])
                 and type(identity.get("version")) is str and bool(identity["version"]),
                 "interpretation name and version required")
    return R.clone(value)


def _spec(value):
    fields = {"facts", "nodes", "target", "action_id", "worst_case_cost", "cost_unit", "invocation",
              "interpretation_key", "interpretation", "guards"}
    _require(type(value) is dict and set(value) == fields, "exact observation binding specification required")
    _require(type(value["facts"]) is dict and type(value["nodes"]) is dict, "explicit context source mapping required")
    for local, current in value["facts"].items():
        _name(local); _name(current)
    _name(value["target"]); _name(value["action_id"]); _name(value["cost_unit"])
    _name(value["interpretation_key"]); _semantics(value["interpretation"])
    _require(type(value["worst_case_cost"]) is int and value["worst_case_cost"] > 0, "positive declared bound required")
    _require(type(value["guards"]) is list and bool(value["guards"])
             and len(set(value["guards"])) == len(value["guards"]), "distinct current authority guards required")
    for guard in value["guards"]:
        _name(guard)
    nodes = {}
    for key, node in value["nodes"].items():
        _require(type(node) is dict and set(node) == {"dependencies", "descriptor"}
                 and type(node["dependencies"]) is list, "exact legacy context node required")
        nodes[key] = C.Node(tuple(node["dependencies"]), node["descriptor"])
    context = C.Context({key: None for key in value["facts"]}, nodes)
    _require(value["target"] in context._hashes, "target is absent from declared context")
    return R.clone(value)


def _closure(spec):
    leaves, nodes, seen = set(), {}, set()
    def visit(key):
        if key in seen:
            return
        seen.add(key)
        if key in spec["facts"]:
            leaves.add(key)
        else:
            raw = spec["nodes"][key]
            nodes[key] = C.Node(tuple(raw["dependencies"]), raw["descriptor"])
            for dependency in raw["dependencies"]:
                visit(dependency)
    visit(spec["target"])
    return sorted(leaves), nodes


def _binding(reader, params):
    _params(params, "spec")
    spec = _spec(params["spec"])
    denied, unknown = [], []
    for key in spec["guards"]:
        value = reader.get(key, observe="evidence")
        if value is not True:
            (denied if value is False else unknown).append("authority:" + key)
    interpretation = reader.get(spec["interpretation_key"], observe="evidence")
    if not _same(interpretation, spec["interpretation"]):
        denied.append("interpretation-revised")
    leaves, nodes = _closure(spec)
    facts = {}
    for local in leaves:
        key = spec["facts"][local]
        evidence = reader.evidence(key)
        if evidence is None:
            unknown.append("source-absent:" + key)
        else:
            facts[local] = evidence["value"]
    if unknown or denied:
        return {"status": "deny" if denied else "unknown", "reasons": denied + unknown, "action": None}
    context = C.Context(facts, nodes)
    identity = {"schema": "prlm.live-action.v1", "node_sha256": context.fingerprint(spec["target"]),
                **{key: spec[key] for key in ("action_id", "worst_case_cost", "cost_unit", "invocation")}}
    action = {"schema": SCHEMA, "identity": identity, "action_key": C.digest(identity),
              "interpretation": spec["interpretation"], "codec": CODEC}
    return {"status": "allow", "reasons": [], "action": action}


def _record_key(namespace, action):
    return _key(namespace, "observation", C.digest(action))


def _validate_record(record, action):
    _require(type(record) is dict and set(record) == {"schema", "action_key", "identity", "observation"}
             and record["schema"] == "prlm.live-observation.v1", "exact legacy realized-observation envelope required")
    _require(_same(record["identity"], action["identity"])
             and record["action_key"] == action["action_key"] == C.digest(record["identity"]),
             "realized observation belongs to different dependencies or invocation")
    raw = record["observation"]
    fields = set(S.Observation.__dataclass_fields__)
    _require(type(raw) is dict and fields <= set(raw), "complete original observation fields required")
    observation = S.Observation(**{key: raw[key] for key in fields})
    C.validate_observation(observation, action["identity"]["worst_case_cost"])
    R.clone(record)  # Preserve sidecars exactly; never normalize legacy answers.
    _require(observation.status != "error", "transient backend errors cannot become reusable observations")
    return observation


def _validate_envelope(envelope, action):
    _require(type(envelope) is dict and set(envelope) == {"schema", "action", "record", "record_sha256", "origin"}
             and envelope["schema"] == SCHEMA and _same(envelope["action"], action)
             and envelope["record_sha256"] == C.digest(envelope["record"]), "admitted observation integrity mismatch")
    _require(type(envelope["origin"]) is dict and envelope["origin"].get("kind") in ("historical", "execution"),
             "observation origin required")
    return _validate_record(envelope["record"], action)


def _observation(reader, params):
    _params(params, "namespace slot")
    binding = _registered(reader.evidence(_key(params["namespace"], "binding", params["slot"])), BINDING)
    if binding["status"] != "allow":
        return {"status": binding["status"], "reasons": binding["reasons"], "observation": None}
    action = binding["action"]
    envelope = reader.get(_record_key(params["namespace"], action), observe="evidence")
    if envelope is None:
        return {"status": "missing", "reasons": ["realized-observation-absent"], "observation": None}
    observation = _validate_envelope(envelope, action)
    return {"status": "current", "reasons": [], "observation": asdict(observation),
            "legacy_record_sha256": envelope["record_sha256"], "action": action,
            "logical_consumed_cost": observation.consumed_cost, "new_consumed_cost": 0,
            "independent_sample": False, "origin": envelope["origin"]}


def _dispatch(reader, params):
    _params(params, "namespace slot")
    binding = _registered(reader.evidence(_key(params["namespace"], "binding", params["slot"])), BINDING)
    if binding["status"] != "allow":
        return binding
    if reader.exists(_record_key(params["namespace"], binding["action"]), observe="evidence"):
        return {"status": "deny", "reasons": ["realized-observation-already-available"], "action": binding["action"]}
    return binding


class _Unavailable(S.ContractViolation):
    pass


def _selective(reader, params):
    _params(params, "namespace policy actions guards")
    denied = [key for key in params["guards"] if reader.get(key, observe="evidence") is not True]
    if denied:
        return {"status": "denied", "reasons": ["authority:" + key for key in denied], "decision": None}
    raw = reader.get(params["policy"], observe="evidence")
    _require(type(raw) is dict and set(raw) == set(S.Policy.__dataclass_fields__), "complete selective policy required")
    policy = S.Policy(**raw)
    used, unavailable = [], []
    def actions():
        for entry in params["actions"]:
            def execute(entry=entry):
                evidence = reader.evidence(_key(params["namespace"], "current", entry["slot"]))
                try:
                    value = _registered(evidence, OBSERVATION)
                except R.ContractError as exc:
                    raise S.ContractViolation("observation interpretation changed") from exc
                if value["status"] != "current":
                    unavailable.append({"slot": entry["slot"], "status": value["status"], "reasons": value["reasons"]})
                    raise _Unavailable("ordered evidence prefix is not currently admissible")
                identity = value["action"]["identity"]
                if (not all(identity[key] == entry[key] for key in ("action_id", "worst_case_cost", "cost_unit"))
                        or identity["cost_unit"] != policy.cost_unit):
                    raise S.ContractViolation("selective manifest binding changed")
                used.append({"slot": entry["slot"], "record_sha256": value["legacy_record_sha256"]})
                return S.Observation(**value["observation"])
            yield S.Action(entry["action_id"], entry["worst_case_cost"], execute)
    try:
        decision = A.decision_record(S.decide(actions(), policy))
    except _Unavailable:
        return {"status": "unavailable", "reasons": unavailable, "decision": None, "consumed_prefix": used}
    return {"status": "current", "decision": decision, "consumed_prefix": used,
            "logical_consumed_cost": decision["consumed_cost"], "new_consumed_cost": 0,
            "independent_sample": False}


def install(registry):
    for op, fn in ((BINDING, _binding), (OBSERVATION, _observation), (DISPATCH, _dispatch), (SELECTIVE, _selective)):
        registry.register(op, VERSION, fn)
    return registry


class SettlementPending(RuntimeError):
    """Known outcome was not durably admitted; original reservation still holds."""
    def __init__(self, recovery, cause):
        super().__init__("outcome settlement is not durable; reconcile the retained attempt without re-executing")
        self.recovery = R.clone(recovery)
        self.__cause__ = cause


class Bridge:
    def __init__(self, journal, branch, namespace="inference", actuator_namespace="execution"):
        self.journal, self.branch, self.namespace = journal, _name(branch), _name(namespace)
        self.actuator = Actuator(journal, branch, actuator_namespace)
        _require(namespace != actuator_namespace, "inference and execution namespaces must differ")

    def key(self, kind, identity):
        return _key(self.namespace, kind, identity)

    def _cut(self):
        head = self.journal.head(self.branch)
        runtime = self.journal.checkout(self.branch)
        if runtime.snapshot_sha256 != head.state_id:
            raise Conflict("inference branch changed during capture")
        return head, runtime, runtime.export()["facts"]

    def _retry(self, facts, event_id, request):
        old = facts.get(self.key("request", event_id))
        if old is not None:
            if not _same(old["request"], request):
                raise Conflict("inference event reused with different request bytes")
            return R.clone(old["result"])
        return None

    def _addition(self, event_id, request, result, updates=None):
        return {**({} if updates is None else updates), self.key("request", event_id):
                {"request": R.clone(request), "result": R.clone(result)}}

    def _commit(self, head, event_id, request, result, updates=None, definitions=None):
        updates = self._addition(event_id, request, result, updates)
        # Apply the same ownership check used by atomic effect admission.
        current_facts = self.journal.checkout(self.branch).export()["facts"]
        updates = self.actuator._admission(current_facts, updates)
        self.actuator._admission(current_facts, {key: None for key in (definitions or {})})
        self.journal.commit(self.branch, event_id, expected_head=head.event_id,
                            updates=updates, definitions={} if definitions is None else definitions)
        return result

    def configure(self, event_id, slot, spec):
        _name(event_id); _name(slot); spec = _spec(spec)
        request = {"kind": "configure", "slot": slot, "spec": spec}
        head, runtime, facts = self._cut()
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        definitions = {self.key("binding", slot): _definition(BINDING, spec=spec),
                       self.key("current", slot): _definition(OBSERVATION, namespace=self.namespace, slot=slot),
                       self.key("dispatch", slot): _definition(DISPATCH, namespace=self.namespace, slot=slot)}
        result = {"slot": slot, "binding": self.key("binding", slot), "current": self.key("current", slot)}
        return self._commit(head, event_id, request, result, definitions=definitions)

    def current(self, slot):
        _, runtime, _ = self._cut()
        receipt = runtime.demand(self.key("current", slot))
        _registered(receipt.to_record(), OBSERVATION)
        return receipt

    def import_observation(self, event_id, slot, record, *, context, source, original_interpretation):
        """Import exact historical bytes; this never debits the current pool."""
        _name(event_id); _name(slot); _name(source)
        record, context = R.clone(record), R.clone(context)
        original_interpretation = _semantics(original_interpretation)
        request = {"kind": "import", "slot": slot, "record": record, "context": context, "source": source,
                   "original_interpretation": original_interpretation}
        head, runtime, facts = self._cut()
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        binding = runtime.demand(self.key("binding", slot))
        _registered(binding.to_record(), BINDING)
        if binding.value["status"] != "allow":
            raise Refused("historical observation is not currently admissible")
        action = binding.value["action"]
        _require(_same(action["interpretation"], original_interpretation),
                 "original observation interpretation differs from current qualified interpretation")
        observation = _validate_record(record, action)
        original = C.Context.from_dict(context)
        spec = json.loads(binding.definition)["params"]["spec"]
        _require(original.fingerprint(spec["target"]) == action["identity"]["node_sha256"],
                 "historical dependency context does not justify the observation")
        origin = {"kind": "historical", "source": source, "context": context,
                  "context_sha256": original.sha256, "prior_consumed_cost": observation.consumed_cost,
                  "cost_unit": action["identity"]["cost_unit"], "charged_to_current_pool": False,
                  "original_interpretation": original_interpretation,
                  "interpretation_origin": "explicit trusted importer attestation; absent from legacy schema"}
        origin_key = self.key("legacy-origin", C.digest(record))
        original_binding = {"interpretation": original_interpretation, "codec": CODEC}
        _require(origin_key not in facts or _same(facts[origin_key], original_binding),
                 "the original realization cannot be relabeled under another verifier or canonicalizer")
        envelope = {"schema": SCHEMA, "action": action, "record": record,
                    "record_sha256": C.digest(record), "origin": origin}
        key = _record_key(self.namespace, action)
        existing = facts.get(key)
        if existing is not None:
            _validate_envelope(existing, action)
            _require(_same(existing["record"], record), "realized observation cannot be replaced")
            envelope = existing
        result = {"status": "admitted", "record_sha256": envelope["record_sha256"],
                  "evidence_id": observation.evidence_id, "logical_consumed_cost": observation.consumed_cost,
                  "new_consumed_cost": 0, "charged_to_current_pool": False}
        return self._commit(head, event_id, request, result, {key: envelope, origin_key: original_binding})

    def prepare(self, event_id, attempt, slot):
        _name(event_id); _name(attempt); _name(slot)
        request = {"kind": "prepare", "attempt": attempt, "slot": slot}
        head, runtime, facts = self._cut()
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        if self.key("attempt", attempt) in facts:
            raise Conflict("attempt identity already exists")
        guard = runtime.demand(self.key("dispatch", slot))
        _registered(guard.to_record(), DISPATCH)
        if guard.value["status"] != "allow":
            raise Refused("current source, interpretation or authority refuses new execution")
        action = guard.value["action"]
        lock = self.key("active", C.digest(action))
        if facts.get(lock) is not None:
            raise Refused("this exact invocation already has outstanding execution liability")
        intent = self.key("intent", attempt)
        result = {"attempt": attempt, "intent_id": intent, "action": action, "status": "prepared"}
        state = {**result, "slot": slot, "guard": guard.to_record(), "active_key": lock}
        updates = self._addition(event_id, request, result,
                                {self.key("attempt", attempt): state, lock: attempt})
        self.actuator.prepare(event_id, intent, action=action, decision_id=self.key("dispatch", slot),
            reservation={action["identity"]["cost_unit"]: action["identity"]["worst_case_cost"]},
            expected_head=head.event_id, admission=updates)
        return result

    def claim(self, event_id, attempt, *, worker):
        _, _, facts = self._cut()
        state = facts.get(self.key("attempt", attempt))
        _require(state is not None, "unknown inference attempt")
        return self.actuator.claim(event_id, state["intent_id"], worker=worker)

    def settle(self, event_id, attempt, *, worker, fence, status, observation=None, actual_cost=None):
        """Retain known work atomically, including stale or malformed outcomes.

        `observation` is a JSON dataclass record (including optional raw sidecars).
        Its logical cost must equal the driver's actual charge for new work.
        Uncertain work retains its original reservation and cannot be retried as
        another concurrent invocation. The caller invokes no model through here.
        """
        _name(event_id); _name(attempt)
        observation = R.clone(observation)
        _require(status in ("completed", "failed", "uncertain"), "explicit completion status required")
        _require((status == "uncertain" and actual_cost is None) or
                 (status != "uncertain" and type(actual_cost) is int and actual_cost >= 0),
                 "known completion requires a nonnegative actual charge")
        request = {"kind": "settle", "attempt": attempt, "worker": worker, "fence": fence,
                   "status": status, "observation": observation, "actual_cost": actual_cost}
        head, runtime, facts = self._cut()
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        state = facts.get(self.key("attempt", attempt))
        _require(state is not None, "unknown inference attempt")
        action = state["action"]
        reasons, envelope, realization_binding = [], None, None
        if status != "uncertain":
            record = {"schema": "prlm.live-observation.v1", "action_key": action["action_key"],
                      "identity": action["identity"], "observation": observation}
            try:
                observed = _validate_record(record, action)
                _require(observed.consumed_cost == actual_cost, "observation logical cost differs from actual new work")
                _require(status == "completed", "failed execution cannot publish successful cached evidence")
                origin_key = self.key("legacy-origin", C.digest(record))
                original_binding = {"interpretation": action["interpretation"], "codec": action["codec"]}
                _require(origin_key not in facts or _same(facts[origin_key], original_binding),
                         "the original realization cannot be relabeled under another verifier or canonicalizer")
                realization_binding = (origin_key, original_binding)
                envelope = {"schema": SCHEMA, "action": action, "record": record, "record_sha256": C.digest(record),
                            "origin": {"kind": "execution", "attempt": attempt, "intent_id": state["intent_id"],
                                       "event_id": event_id, "actuator_namespace": self.actuator.namespace,
                                       "cost_unit": action["identity"]["cost_unit"], "new_consumed_cost": actual_cost}}
                existing = facts.get(_record_key(self.namespace, action))
                if existing is not None:
                    _validate_envelope(existing, action)
                    _require(_same(existing["record"], record), "concurrent observation conflicts with retained realization")
                    envelope = existing
            except (ValueError, TypeError, KeyError) as exc:
                reasons.append("observation-rejected:" + str(exc))
                envelope = None
        try:
            binding = runtime.demand(self.key("binding", state["slot"]))
            _registered(binding.to_record(), BINDING)
            current = binding.value["status"] == "allow" and _same(binding.value["action"], action)
        except Exception:
            # This is accounting for work already observed. Failure of a
            # current source interpreter cannot erase the completed charge.
            current = False
            reasons.append("current-source-interpretation-unavailable")
        result = {"status": status, "attempt": attempt, "admitted": envelope is not None,
                  "current_eligible": bool(current and envelope is not None), "reasons": reasons,
                  "new_consumed_cost": actual_cost, "liability_retained": status == "uncertain"}
        updated = {**state, "status": status, "outcome": observation, "actual_cost": actual_cost, "result": result}
        additions = {self.key("attempt", attempt): updated}
        if status != "uncertain":
            additions[state["active_key"]] = None
        if envelope is not None:
            additions[_record_key(self.namespace, action)] = envelope
            additions[realization_binding[0]] = realization_binding[1]
        additions = self._addition(event_id, request, result, additions)
        try:
            self.actuator.settle(event_id, state["intent_id"], worker=worker, fence=fence, status=status,
                observation={"schema": SCHEMA, "observation": observation, "reasons": reasons},
                actual=None if actual_cost is None else {action["identity"]["cost_unit"]: actual_cost},
                expected_head=head.event_id, admission=additions)
        except (OSError, sqlite3.Error) as exc:
            raise SettlementPending({"event_id": event_id, **request}, exc) from exc
        return result

    def cancel(self, event_id, attempt, *, reason):
        request = {"kind": "cancel", "attempt": attempt, "reason": reason}
        head, _, facts = self._cut()
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        state = facts.get(self.key("attempt", attempt))
        _require(state is not None, "unknown inference attempt")
        result = {"status": "canceled", "attempt": attempt}
        additions = self._addition(event_id, request, result,
            {self.key("attempt", attempt): {**state, "status": "canceled"}, state["active_key"]: None})
        self.actuator.cancel(event_id, state["intent_id"], reason=reason, expected_head=head.event_id, admission=additions)
        return result

    def selective(self, event_id, name, *, policy_key, slots, guards):
        """Install lazy, label-free replay on current admitted observations."""
        _name(event_id); _name(name); _name(policy_key)
        _require(type(slots) is list and type(guards) is list and bool(guards), "explicit slots and authority guards required")
        for key in slots + guards:
            _name(key)
        request = {"kind": "selective", "name": name, "policy": policy_key, "slots": slots, "guards": guards}
        head, runtime, facts = self._cut()
        old = self._retry(facts, event_id, request)
        if old is not None:
            return old
        definitions, actions = runtime.export()["definitions"], []
        for slot in slots:
            definition = R.Definition.from_record(definitions[self.key("binding", slot)])
            _require(definition.op == BINDING and definition.version == VERSION, "known inference binding required")
            spec = _spec(definition.params["spec"])
            actions.append({"slot": slot, **{key: spec[key] for key in ("action_id", "worst_case_cost", "cost_unit")}})
        key = self.key("selective", name)
        definition = _definition(SELECTIVE, namespace=self.namespace, policy=policy_key, actions=actions, guards=guards)
        return self._commit(head, event_id, request, {"node": key}, definitions={key: definition})

    def publish(self, event_id, node):
        head, runtime, _ = self._cut()
        receipt = runtime.demand(node)
        _require(receipt.definition is not None, "publication requires a registered inference view")
        op = json.loads(receipt.definition)["op"]
        _require(op in (OBSERVATION, SELECTIVE), "only an inference observation or selective view may publish")
        _registered(receipt.to_record(), op)
        if receipt.value.get("status") != "current":
            raise Refused("only a currently qualified observation or decision may be published")
        return self.journal.publish(self.branch, event_id, expected_head=head.event_id, receipt=receipt)
