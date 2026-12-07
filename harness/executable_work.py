"""Persistent executable answers over the existing Runtime, Journal and Actuator.

A provider proposes data in the existing residual expression language. A trusted,
independently registered checker qualifies EACH current result, including new
inputs. Passing once never certifies a program for every future input. The model
cannot select its checker, authorize execution, or provide executable Python.

All model effects pass through journal_inference.Bridge. An uncertain invocation
retains its reservation; a settled proposal survives a failed promotion commit.
The host owns admission, callbacks and provider truthfulness, as in the existing
runtime. This module establishes no natural-language interpretation theorem.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import uuid

import executable_program as E
import incremental_runtime as R
import incremental_journal as J
import journal_inference as I
import selective_policy as S
from reactive_execution import Refused


SCHEMA = "prlm.executable-work.v1"
VERSION = "1"
ANSWER = "prlm.executable-work-answer"
REQUEST = "prlm.executable-work-request"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
MAX_PROPOSAL_BYTES = 262144
PROGRAM_GUIDE = {
    "number": ["lit: exact integer or [numerator,positive_denominator]", "read: declared input name",
               "add/mul/min/max: two or more numeric expressions", "sub: two numeric expressions",
               "neg: one numeric expression", "if: predicate, numeric then, numeric else"],
    "predicate": ["bool: true/false/null", "le/lt/eq: two numeric expressions",
                  "and/or: two or more predicates", "not: one predicate"],
    "example": {"metrics": {"total": ["mul", ["read", "count"], ["read", "price"]]}, "constraints": []}}


def require(value, message):
    if not value:
        raise R.ContractError(message)


def same(left, right):
    return R.canonical(left) == R.canonical(right)


def _key(namespace, kind, name):
    return R.canonical(namespace) + "/" + kind + "/" + R.canonical(name)


def _contract(value):
    require(type(value) is dict and set(value) == {
        "intent", "inputs", "outputs", "checker", "guards"}, "exact executable work contract required")
    value = R.clone(value)
    R._label(value["intent"], "task intent")
    require(type(value["inputs"]) is dict, "explicit named input bindings required")
    for name, key in value["inputs"].items():
        R._label(name); R._label(key)
    require(type(value["outputs"]) is list and bool(value["outputs"])
            and len(set(value["outputs"])) == len(value["outputs"]), "distinct named outputs required")
    for name in value["outputs"]:
        R._label(name)
    R.Definition.from_record(value["checker"])
    require(type(value["guards"]) is list and bool(value["guards"])
            and len(set(value["guards"])) == len(value["guards"]), "explicit distinct authority guards required")
    for key in value["guards"]:
        R._label(key)
    return value


def _definition(op, **params):
    return R.Definition(op, VERSION, {"implementation": SOURCE_SHA256, **params})


def _parameters(params, fields):
    require(type(params) is dict and set(params) == set(fields.split()) | {"implementation"}
            and params["implementation"] == SOURCE_SHA256, "executable work interpreter changed; reconfigure explicitly")


def _authority(reader, contract):
    denied, unknown = [], []
    for key in contract["guards"]:
        value = reader.get(key, observe="evidence")
        require(value is None or type(value) is bool, "authority must be true, false or absent/null")
        if value is False:
            denied.append("authority-denied:" + key)
        elif value is None:
            unknown.append("authority-unknown:" + key)
    return ("blocked", denied + unknown) if denied else ("unknown", unknown) if unknown else (None, [])


def _request(reader, params):
    _parameters(params, "contract")
    contract = _contract(reader.get(params["contract"], observe="evidence"))
    status, reasons = _authority(reader, contract)
    if status:
        return {"status": status, "reasons": reasons}
    values = {name: {"present": reader.exists(key), "value": reader.get(key)}
              for name, key in sorted(contract["inputs"].items())}
    return {"status": "allow", "contract": contract, "inputs": values,
            "output_format": "One JSON object with metrics and constraints in residual_bounds grammar. "
                             "Rationals are integers or [numerator,positive_denominator], never strings. "
                             "Use read with declared logical input names; parameterize changing values. "
                             "No Python, Markdown fences, provider effects, or undeclared inputs."}


def _result(status, reasons, answer=None, **extra):
    return {"schema": SCHEMA, "status": status, "answer": answer, "reasons": reasons, **extra}


def _answer(reader, params):
    _parameters(params, "contract active")
    contract = _contract(reader.get(params["contract"], observe="evidence"))
    status, reasons = _authority(reader, contract)
    if status:
        return _result(status, reasons)
    active = reader.get(params["active"], observe="evidence")
    if active is None:
        return _result("needs_model", ["no-admitted-program"])
    if not same(active["contract"], contract):
        return _result("needs_model", ["task-contract-revised"])
    # This origin is historical proposal evidence, not a claim that the original
    # model response is current under the new input. The independent checker is
    # what justifies execution on different inputs.
    origin = reader.get(active["origin_key"], observe="evidence")
    require(same(origin, active["origin"]), "admitted proposal origin changed")
    root = reader.evidence(active["root"])
    require(root is not None and root["definition"] == active["root_definition"],
            "executable program root interpretation changed")
    candidate = root["value"]
    if candidate["status"] == "unknown":
        return _result("unknown", candidate["reasons"], program=active["program"])
    if candidate["status"] != "eligible":
        return _result("needs_model", ["program-domain-refused"], program=active["program"])
    checked = reader.evidence(active["checker_node"])
    require(checked is not None and checked["definition"] == active["checker_definition"],
            "result checker interpretation changed")
    verdict = checked["value"]
    require(type(verdict) is dict and set(verdict) == {"accepted", "reason"}
            and type(verdict["accepted"]) is bool and type(verdict["reason"]) is str,
            "independent checker must return accepted:Boolean and reason:string")
    if not verdict["accepted"]:
        return _result("needs_model", ["checker-rejected:" + verdict["reason"]], program=active["program"])
    return _result("ready", [], candidate["metrics"], program=active["program"],
                   checker=contract["checker"], proposal_evidence_id=active["origin"]["evidence_id"],
                   qualification="current result under the admitted independent checker; not universal program correctness")


def install(registry):
    """Install once before constructing a Runtime or Journal."""
    E.install(registry)
    I.install(registry)
    registry.register(ANSWER, VERSION, _answer)
    registry.register(REQUEST, VERSION, _request)
    return registry


def register_checker(registry, op, version, fn):
    """Register an independently authored, pure current-result contract.

    fn(reader, input_bindings, candidate_metrics, parameters) must return
    {accepted: bool, reason: str}. Its changing observations MUST use reader.
    Choosing a weak checker weakens the guarantee; model proposals cannot edit it.
    """
    require(callable(fn), "independent checker callback required")
    def evaluate(reader, params):
        require(type(params) is dict and set(params) == {"candidate", "inputs", "parameters"},
                "exact checker binding required")
        candidate = reader.get(params["candidate"])
        if candidate["status"] != "eligible":
            return {"accepted": False, "reason": "program-not-eligible"}
        reader.record_work("executable_work.checker_calls")
        result = fn(reader, R.clone(params["inputs"]), R.clone(candidate["metrics"]),
                    R.clone(params["parameters"]))
        require(type(result) is dict and set(result) == {"accepted", "reason"}
                and type(result["accepted"]) is bool and type(result["reason"]) is str,
                "checker returned a malformed verdict")
        return result
    return registry.register(op, version, evaluate)


def parse_program(text, contract):
    require(type(text) is str and len(text.encode()) <= MAX_PROPOSAL_BYTES,
            "bounded UTF-8 JSON program response required")
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate JSON field in program")
            result[key] = value
        return result
    try:
        program = json.loads(text, object_pairs_hook=object_pairs)
    except (ValueError, RecursionError) as exc:
        raise R.ContractError("invalid JSON program: " + str(exc)) from exc
    # lower validates all syntax and reads, including dead code. It also enforces
    # the same compiler limits used on the actual installation path.
    E.lower(program, contract["inputs"], "proposal-validation")
    require(set(program["metrics"]) == set(contract["outputs"]), "program outputs differ from task contract")
    return R.clone(program)


class ProviderPending(RuntimeError):
    """A provider may have consumed work. Reconcile, never silently reexecute."""
    def __init__(self, attempt, recovery=None):
        self.attempt = attempt
        self.recovery = R.clone(recovery)
        super().__init__("provider attempt " + attempt + " requires outcome reconciliation")


def public_request(request, dispatch_id):
    """Project model input without exposing private checker data or authority."""
    return R.clone({"schema": SCHEMA, "intent": request["contract"]["intent"],
                    "inputs": request["inputs"], "outputs": request["contract"]["outputs"],
                    "output_format": request["output_format"], "grammar": PROGRAM_GUIDE,
                    "dispatch_id": dispatch_id})


class Work:
    def __init__(self, journal, branch, namespace="work", actuator_namespace="execution"):
        self.journal, self.branch, self.namespace = journal, R._label(branch), R._label(namespace)
        self.bridge = I.Bridge(journal, branch, namespace + "/inference", actuator_namespace)

    def key(self, kind, task):
        return _key(self.namespace, kind, task)

    def node_id(self, task):
        return self.key("answer", task)

    def _cut(self):
        head = self.journal.head(self.branch)
        runtime = self.journal.checkout(self.branch)
        if runtime.snapshot_sha256 != head.state_id:
            raise J.Conflict("work branch changed during capture")
        return head, runtime

    def configure(self, event_id, task, contract):
        R._label(task)
        contract = _contract(contract)
        head, runtime = self._cut()
        checker = contract["checker"]
        require((checker["op"], checker["version"]) in runtime._registry._functions,
                "task checker is not registered in this Runtime")
        # Admitted application inputs cannot overlap this product's owned state.
        owned = R.canonical(self.namespace) + "/"
        require(all(not key.startswith(owned) for key in
                    list(contract["inputs"].values()) + contract["guards"]), "work input aliases owned state")
        definitions = {
            self.node_id(task): _definition(ANSWER, contract=self.key("contract", task), active=self.key("active", task)),
            self.key("request", task): _definition(REQUEST, contract=self.key("contract", task))}
        self.journal.commit(self.branch, event_id, expected_head=head.event_id,
                            updates={self.key("contract", task): contract}, definitions=definitions)
        return self.current(task)

    def current(self, task):
        return self.journal.evaluate(self.branch, self.node_id(task))[1]

    def pending(self, task):
        return self.journal.checkout(self.branch).export()["facts"].get(self.key("pending", task))

    def publish(self, event_id, task):
        head, receipt = self.journal.evaluate(self.branch, self.node_id(task))
        if receipt.value["status"] != "ready":
            raise Refused("only a currently checked executable answer can publish")
        return self.journal.publish(self.branch, event_id, expected_head=head.event_id, receipt=receipt)

    def _provider(self, provider):
        identity = R.clone(getattr(provider, "identity", None))
        require(type(identity) is dict and bool(identity), "exact provider identity required")
        cost = getattr(provider, "max_cost", None)
        require(type(cost) is int and cost > 0, "positive provider worst-case cost required")
        unit = R._label(getattr(provider, "cost_unit", None))
        require(callable(getattr(provider, "propose", None)), "provider.propose callback required")
        return {"identity": identity, "max_cost": cost, "cost_unit": unit}

    def _start(self, task, provider):
        config = self._provider(provider)
        head, runtime = self._cut()
        require(self.pending(task) is None, "a work attempt is already pending")
        request = runtime.demand(self.key("request", task)).value
        if request["status"] != "allow":
            raise Refused("current task authority refuses a proposal")
        attempt = "work-" + uuid.uuid4().hex
        semantics = {"canonicalizer": {"name": "exact-program-json", "version": VERSION},
                     "verifier": {"name": "executable-work-current-result", "version": SOURCE_SHA256}}
        interpretation_key = self.key("interpretation", task)
        pending = {"attempt": attempt, "task": task, "request": request, "provider": config,
                   "worker": "executable-work-driver", "interpretation_key": interpretation_key}
        # Pending first, then prepare/claim. A crash at any later boundary is
        # recoverable using this same attempt, including a settled raw response.
        self.journal.commit(self.branch, attempt + "/start", expected_head=head.event_id,
                            updates={self.key("pending", task): pending, interpretation_key: semantics})
        self.bridge.configure(attempt + "/binding", attempt, {
            "facts": {"request": self.key("request", task)}, "nodes": {}, "target": "request",
            "action_id": "compile-executable-work", "worst_case_cost": config["max_cost"],
            "cost_unit": config["cost_unit"], "invocation": {"provider": config["identity"], "attempt": attempt},
            "interpretation_key": interpretation_key, "interpretation": semantics,
            "guards": request["contract"]["guards"]})
        return pending

    def _attempt_state(self, pending):
        facts = self.journal.checkout(self.branch).export()["facts"]
        return facts.get(self.bridge.key("attempt", pending["attempt"]))

    def _promote(self, pending):
        """Rebuild from the durably settled observation; no provider invocation."""
        task, attempt = pending["task"], pending["attempt"]
        head, runtime = self._cut()
        state = runtime.export()["facts"].get(self.bridge.key("attempt", attempt))
        require(state is not None and state["status"] in ("completed", "failed"), "settled proposal required")
        reasons, definitions, active = [], {}, None
        request = runtime.demand(self.key("request", task)).value
        if not same(request, pending["request"]) or not state["result"]["current_eligible"]:
            reasons.append("proposal-cut-changed")
        elif state["status"] != "completed" or not state["result"]["admitted"]:
            reasons.append("provider-observation-rejected")
        else:
            contract, origin = request["contract"], state["outcome"]
            try:
                require(origin["status"] == "ok", "provider returned an invalid program observation")
                program = parse_program(origin["answer"], contract)
                lowered = E.lower(program, contract["inputs"], self.key("program", attempt))
                checker = contract["checker"]
                checker_definition = R.Definition(checker["op"], checker["version"], {
                    "candidate": lowered["root"], "inputs": contract["inputs"], "parameters": checker["params"]})
                checker_node = self.key("check", attempt)
                definitions = {**lowered["definitions"], checker_node: checker_definition}
                origin_key = self.key("origin", attempt)
                active = {"contract": contract, "program": program, "root": lowered["root"],
                          "root_definition": lowered["definitions"][lowered["root"]].identity,
                          "checker_node": checker_node, "checker_definition": checker_definition.identity,
                          "origin_key": origin_key, "origin": origin, "attempt": attempt}
            except (ValueError, TypeError, KeyError, RecursionError) as exc:
                reasons.append("proposal-rejected:" + str(exc))
                active, definitions = None, {}
            if active is not None:
                staged = runtime.fork()
                staged.update({self.key("active", task): active, active["origin_key"]: origin}, definitions=definitions)
                # Trusted checker bugs are not interpreted as a model rejection.
                # The settled proposal remains recoverable if this raises.
                value = staged.demand(self.node_id(task)).value
                if value["status"] != "ready":
                    reasons.extend(value["reasons"])
                    active, definitions = None, {}
        updates = {self.key("pending", task): None,
                   self.key("admission", attempt): {"accepted": active is not None, "reasons": reasons,
                       "attempt": attempt, "new_consumed_cost": state["actual_cost"]}}
        if active is not None:
            updates[self.key("active", task)] = active
            updates[active["origin_key"]] = active["origin"]
        # A failure here leaves the settled raw observation and pending reference
        # available. The next answer call retries promotion, not paid inference.
        self.journal.commit(self.branch, attempt + "/admit", expected_head=head.event_id,
                            updates=updates, definitions=definitions)
        return active is not None

    def _resume(self, pending, provider):
        attempt = pending["attempt"]
        state = self._attempt_state(pending)
        if state is not None and state["status"] == "canceled":
            head, _ = self._cut()
            self.journal.commit(self.branch, attempt + "/withdraw", expected_head=head.event_id,
                                updates={self.key("pending", pending["task"]): None})
            return
        if state is not None and state["status"] in ("completed", "failed"):
            self._promote(pending)
            return
        if state is not None and state["status"] in ("claimed", "uncertain"):
            raise ProviderPending(attempt, pending)
        # Bridge's attempt record stays prepared until settlement; inspect the
        # Actuator intent as well, whose single local claim owns dispatch.
        if state is not None:
            intent = self.bridge.actuator.status()["intents"].get(state["intent_id"])
            if intent is not None and intent["status"] in ("claimed", "uncertain"):
                raise ProviderPending(attempt, {**pending, "fence": intent["fence"]})
        require(provider is not None and same(self._provider(provider), pending["provider"]),
                "resuming undispatched proposal requires the original provider identity and limits")
        current = self.journal.evaluate(self.branch, self.key("request", pending["task"]))[1].value
        if not same(current, pending["request"]):
            if state is not None:
                self.bridge.cancel(attempt + "/cancel", attempt, reason="task changed before dispatch")
            head, _ = self._cut()
            self.journal.commit(self.branch, attempt + "/withdraw", expected_head=head.event_id,
                                updates={self.key("pending", pending["task"]): None})
            return
        if state is None:
            # Recover a crash between durable pending and binding construction.
            runtime = self.journal.checkout(self.branch)
            if self.bridge.key("binding", attempt) not in runtime.export()["definitions"]:
                semantics = runtime.demand(pending["interpretation_key"]).value
                config = pending["provider"]
                self.bridge.configure(attempt + "/binding", attempt, {
                    "facts": {"request": self.key("request", pending["task"])}, "nodes": {}, "target": "request",
                    "action_id": "compile-executable-work", "worst_case_cost": config["max_cost"],
                    "cost_unit": config["cost_unit"], "invocation": {"provider": config["identity"], "attempt": attempt},
                    "interpretation_key": pending["interpretation_key"], "interpretation": semantics,
                    "guards": current["contract"]["guards"]})
            self.bridge.prepare(attempt + "/prepare", attempt, attempt)
        # A shared idempotency key here would let two live drivers both receive
        # the same successful claim and invoke the provider twice. Each dispatch
        # contender gets a distinct claim event; the Actuator admits only one.
        claim = self.bridge.claim(attempt + "/claim/" + uuid.uuid4().hex, attempt, worker=pending["worker"])
        try:
            observed = provider.propose(public_request(pending["request"], claim["dispatch_id"]))
        except Exception as exc:
            self.bridge.settle(attempt + "/uncertain", attempt, worker=pending["worker"], fence=claim["fence"],
                               status="uncertain")
            raise ProviderPending(attempt, {**pending, "fence": claim["fence"]}) from exc
        if not isinstance(observed, S.Observation) or type(observed.consumed_cost) is not int or observed.consumed_cost < 0:
            self.bridge.settle(attempt + "/uncertain", attempt, worker=pending["worker"], fence=claim["fence"],
                               status="uncertain")
            raise ProviderPending(attempt, {**pending, "fence": claim["fence"]})
        status = "completed"
        try:
            observation = R.clone(asdict(observed))
            require(same(self._provider(provider), pending["provider"]),
                    "provider identity or limits changed during invocation")
        except (ValueError, TypeError, RecursionError):
            # Known work is charged even when provider output cannot enter JSON.
            status = "failed"
            observation = asdict(S.Observation(attempt + "/malformed", None, None, observed.consumed_cost, "invalid"))
        settlement = {"event_id": attempt + "/settle", "attempt": attempt, "worker": pending["worker"],
                      "fence": claim["fence"], "status": status, "observation": observation,
                      "actual_cost": observed.consumed_cost}
        try:
            self.bridge.settle(**settlement)
        except I.SettlementPending:
            raise
        except (J.Conflict, OSError) as exc:
            # Keep exact observed bytes available to the caller when another
            # writer races settlement. Retrying this record does no model work.
            raise I.SettlementPending(settlement, exc) from exc
        self._promote(pending)

    def answer(self, task, provider=None, *, max_proposals=1):
        """Evaluate current work; propose only when its current contract needs it.

        This is a synchronous driver. A crash after a claim is explicitly
        uncertain. The host reconciles via the existing Bridge.settle API using
        the persisted worker/fence before requesting further work.
        """
        require(type(max_proposals) is int and max_proposals >= 0, "nonnegative proposal limit required")
        pending = self.pending(task)
        if pending is not None:
            self._resume(pending, provider)
        for _ in range(max_proposals):
            current = self.current(task)
            if current.value["status"] != "needs_model" or provider is None:
                return current
            self._resume(self._start(task, provider), provider)
        return self.current(task)
