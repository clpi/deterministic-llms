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
import executable_relations as ER
import executable_sql as SQL
import incremental_runtime as R
import incremental_journal as J
import journal_inference as I
import selective_policy as S
from reactive_execution import Refused


SCHEMA = "prlm.executable-work.v1"
ANSWER = "prlm.executable-work-answer"
REQUEST = "prlm.executable-work-request"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
VERSION = "2:" + hashlib.sha256(R.canonical({"work": SOURCE_SHA256,
    "numeric": E.VERSION, "relations": ER.VERSION, "sql": SQL.SOURCE_SHA256}).encode()).hexdigest()
MAX_PROPOSAL_BYTES = 262144
MAX_FAILURES = 256
PROGRAM_GUIDE = {
    "number": ["lit: exact integer or [numerator,positive_denominator]", "read: declared input name",
               "add/mul/min/max: two or more numeric expressions", "sub: two numeric expressions",
               "neg: one numeric expression", "if: predicate, numeric then, numeric else"],
    "predicate": ["bool: true/false/null", "le/lt/eq: two numeric expressions",
                  "and/or: two or more predicates", "not: one predicate"],
    "example": {"metrics": {"total": ["mul", ["read", "count"], ["read", "price"]]}, "constraints": []}}


DEFAULT_FRONTEND = "json_unconstrained"
FRONTENDS = (DEFAULT_FRONTEND, "json_constrained", "sql_typed")


def require(value, message):
    if not value:
        raise R.ContractError(message)


def same(left, right):
    return R.canonical(left) == R.canonical(right)


def _digest(value):
    return hashlib.sha256(R.canonical(value).encode()).hexdigest()


def _corpus_identity(task, contract, frontend):
    # The default frontend keeps its historical corpus key so stored journals,
    # records and hashes are unchanged. A selected frontend owns its own corpus.
    value = {"task": task, "contract": contract}
    if frontend != DEFAULT_FRONTEND:
        value["frontend"] = frontend
    return _digest(value)


def lower_program(program, bindings, namespace, kind=None):
    actual = "relations" if type(program) is dict and program.get("kind") == "relations" else "numeric"
    require(kind is None or kind == actual, "program kind differs from the admitted task interface")
    return (ER if actual == "relations" else E).lower(program, bindings, namespace)


def _learning(value, contract):
    require(type(value) is dict and set(value) == {"contract", "program_kind", "retain_counterexamples",
            "max_cases", "cases", "rejected", "feedback"}, "exact learning corpus required")
    require(same(value["contract"], contract), "learning obligations belong to a different contract")
    require(value["program_kind"] in ("numeric", "relations")
            and type(value["retain_counterexamples"]) is bool
            and type(value["max_cases"]) is int and 0 < value["max_cases"] <= 4096,
            "invalid learning policy")
    require(type(value["cases"]) is list and len(value["cases"]) <= value["max_cases"]
            and type(value["rejected"]) is dict and len(value["rejected"]) <= MAX_FAILURES
            and type(value["feedback"]) is list and len(value["feedback"]) <= 4,
            "learning corpus exceeds its retained bounds")
    ids = set()
    for case in value["cases"]:
        require(type(case) is dict and set(case) == {"id", "event_id", "state_id", "inputs"}
                and case["id"] not in ids and type(case["inputs"]) is dict,
                "malformed or duplicate retained obligation")
        for field in ("id", "event_id", "state_id"):
            R._label(case[field])
        ids.add(case["id"])
    return R.clone(value)


def _key(namespace, kind, name):
    return R.canonical(namespace) + "/" + kind + "/" + R.canonical(name)


def _contract(value):
    require(type(value) is dict and set(value) in ({
        "intent", "inputs", "outputs", "checker", "guards"}, {
        "intent", "inputs", "outputs", "checker", "guards", "relations_schema"}),
        "exact executable work contract required")
    value = R.clone(value)
    R._label(value["intent"], "task intent")
    require(type(value["inputs"]) is dict, "explicit named input bindings required")
    for name, key in value["inputs"].items():
        R._label(name); R._label(key)
    if "relations_schema" in value:
        value["relations_schema"] = SQL.schema(value["relations_schema"], value["inputs"])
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
    base = set(fields.split()) | {"implementation"}
    allowed = (base, base | {"frontend"}, base | {"schema"}, base | {"frontend", "schema"})
    require(type(params) is dict and set(params) in allowed
            and params["implementation"] == SOURCE_SHA256
            and params.get("frontend", DEFAULT_FRONTEND) in FRONTENDS,
            "executable work interpreter changed; reconfigure explicitly")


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
    _parameters(params, "contract corpus")
    contract = _contract(reader.get(params["contract"], observe="evidence"))
    learning = _learning(reader.get(params["corpus"], observe="evidence"), contract)
    status, reasons = _authority(reader, contract)
    if status:
        return {"status": status, "reasons": reasons}
    frontend = params.get("frontend", DEFAULT_FRONTEND)
    schema_key = params.get("schema")
    provided = (None if schema_key is None else
                SQL.schema(reader.get(schema_key, observe="evidence"), contract["inputs"]))
    if frontend == "sql_typed":
        require(provided is not None, "sql_typed frontend requires an explicit relations_schema")
    # json_constrained keeps the unconstrained request bytes. Its difference is
    # an engine decoder constraint, never extra prompt text or hidden answers.
    values = {name: {"present": reader.exists(key), "value": reader.get(key)}
              for name, key in sorted(contract["inputs"].items())}
    schema = provided if provided is not None else contract.get("relations_schema")
    if schema is not None:
        reasons = ["schema-mismatch:" + name for name, fields in schema.items()
                   if not values[name]["present"] or not SQL.conforms(values[name]["value"], fields)]
        if reasons:
            return {"status": "unknown", "reasons": reasons}
        return {"status": "allow", "contract": contract, "inputs": values, "learning": learning,
                "grammar": SQL.guide(schema),
                "output_format": "One JSON object with sql mapping each requested output to a typed query."}
    numeric_format = "One JSON object with metrics and constraints in residual_bounds grammar. " \
                             "Rationals are integers or [numerator,positive_denominator], never strings. "
    numeric_format += "Use read with declared logical input names; parameterize changing values. " \
                      "No Python, Markdown fences, provider effects, or undeclared inputs."
    return {"status": "allow", "contract": contract, "inputs": values, "learning": learning,
            "grammar": ER.PROGRAM_GUIDE if learning["program_kind"] == "relations" else PROGRAM_GUIDE,
            "output_format": "One reusable relational-plan JSON object in the supplied grammar. "
                             "Use logical input references and preserve bag multiplicities. "
                             "No Python, SQL, Markdown or undeclared sources."
                             if learning["program_kind"] == "relations" else numeric_format}


def _result(status, reasons, answer=None, **extra):
    return {"schema": SCHEMA, "status": status, "answer": answer, "reasons": reasons, **extra}


def _answer(reader, params):
    _parameters(params, "contract active corpus")
    contract = _contract(reader.get(params["contract"], observe="evidence"))
    learning = _learning(reader.get(params["corpus"], observe="evidence"), contract)
    status, reasons = _authority(reader, contract)
    if status:
        return _result(status, reasons)
    if "relations_schema" in contract:
        reasons = ["schema-mismatch:" + name for name, fields in contract["relations_schema"].items()
                   if not reader.exists(contract["inputs"][name])
                   or not SQL.conforms(reader.get(contract["inputs"][name]), fields)]
        if reasons:
            return _result("unknown", reasons)
    active = reader.get(params["active"], observe="evidence")
    if active is None:
        return _result("needs_model", ["no-admitted-program"])
    if not same(active["contract"], contract):
        return _result("needs_model", ["task-contract-revised"])
    if learning["retain_counterexamples"] and _digest(active["program"]) in learning["rejected"]:
        return _result("needs_model", ["retained-counterexample-refutes-program"], program=active["program"])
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
    ER.install(registry)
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


def parse_json_document(text, *, max_bytes=MAX_PROPOSAL_BYTES):
    """Decode one exact JSON document with an optional single transport fence.

    This never searches prose for a promising object or repairs JSON values.
    Original provider bytes remain in the settled observation. Direct-answer
    comparators use this same envelope rule.
    """
    require(type(max_bytes) is int and 0 < max_bytes <= 1 << 20, "bounded JSON envelope size required")
    require(type(text) is str and len(text.encode()) <= max_bytes,
            "bounded UTF-8 JSON response required")
    document = text.strip()
    if document.startswith("```"):
        lines = document.splitlines()
        require(len(lines) >= 3 and lines[0].lower() in ("```", "```json")
                and lines[-1] == "```", "one complete JSON fence with no surrounding prose required")
        document = "\n".join(lines[1:-1])
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate JSON field")
            result[key] = value
        return result
    try:
        return json.loads(document, object_pairs_hook=object_pairs,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON constant")))
    except (ValueError, RecursionError) as exc:
        raise R.ContractError("invalid JSON document: " + str(exc)) from exc


def parse_program(text, contract, kind=None, frontend=None, schema=None):
    program = parse_json_document(text)
    # The sidecar schema, when present, is the same authority the request used.
    # It is never written into the stored contract.
    typed = (None if schema is None else SQL.schema(schema, contract["inputs"]))
    if typed is None and "relations_schema" in contract:
        typed = SQL.schema(contract["relations_schema"], contract["inputs"])
    if frontend == SQL.FRONTEND:
        require(type(program) is dict and set(program) == {"sql"},
                "sql_typed frontend requires exactly the SQL envelope")
        require(typed is not None, "sql_typed frontend requires a relations schema")
    if typed is not None:
        require(kind == "relations" and type(program) is dict and set(program) == {"sql"},
                "typed relational contract requires exactly the SQL envelope")
        return SQL.compile_queries(program["sql"], typed, contract["outputs"])
    # The admitted interface supplies this constant discriminator. No operation,
    # data value, expression, reference, or declared output is inferred.
    if kind == "relations" and type(program) is dict and set(program) == {"nodes", "metrics"}:
        program = {"kind": "relations", **program}
    # lower validates all syntax and reads, including dead code. It also enforces
    # the same compiler limits used on the actual installation path.
    lower_program(program, contract["inputs"], "proposal-validation", kind)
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
    result = {"schema": SCHEMA, "intent": request["contract"]["intent"],
                    "inputs": request["inputs"], "outputs": request["contract"]["outputs"],
                    "output_format": request["output_format"], "grammar": request.get("grammar", PROGRAM_GUIDE),
                    "dispatch_id": dispatch_id}
    if request.get("learning", {}).get("feedback"):
        # Diagnostics contain only provider-authored text, public logical inputs
        # and fixed categories. A trusted checker's private reason is never sent.
        result["feedback"] = request["learning"]["feedback"]
    return R.clone(result)


class Work:
    def __init__(self, journal, branch, namespace="work", actuator_namespace="execution", *,
                 retain_counterexamples=True, max_cases=128, frontend=DEFAULT_FRONTEND):
        self.journal, self.branch, self.namespace = journal, R._label(branch), R._label(namespace)
        self.bridge = I.Bridge(journal, branch, namespace + "/inference", actuator_namespace)
        require(type(retain_counterexamples) is bool and type(max_cases) is int
                and 0 < max_cases <= 4096, "bounded explicit learning policy required")
        require(type(frontend) is str and frontend in FRONTENDS, "supported frontend required")
        self.retain_counterexamples, self.max_cases = retain_counterexamples, max_cases
        self.frontend = frontend
        self._owned_prefixes = (R.canonical(namespace) + "/",
                               R.canonical(namespace + "/inference") + "/",
                               R.canonical(actuator_namespace) + "/")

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

    def configure(self, event_id, task, contract, *, program_kind="numeric", relations_schema=None):
        R._label(task)
        frontend = self.frontend
        contract = _contract(contract)
        schema_key = None
        if relations_schema is not None:
            relations_schema = SQL.schema(relations_schema, contract["inputs"])
            schema_key = self.key("schema", task)
        require(program_kind in ("numeric", "relations"), "supported program kind required")
        require("relations_schema" not in contract or program_kind == "relations",
                "typed relation schemas require the relational program kind")
        head, runtime = self._cut()
        checker = contract["checker"]
        require((checker["op"], checker["version"]) in runtime._registry._functions,
                "task checker is not registered in this Runtime")
        # Admitted application inputs cannot overlap this product's owned state.
        owned = R.canonical(self.namespace) + "/"
        require(all(not key.startswith(owned) for key in
                    list(contract["inputs"].values()) + contract["guards"]), "work input aliases owned state")
        corpus_key = self.key("corpus", _corpus_identity(task, contract, frontend))
        existing = runtime.export()["facts"].get(corpus_key)
        if existing is not None:
            corpus = _learning(existing, contract)
            require(corpus["program_kind"] == program_kind
                    and corpus["retain_counterexamples"] == self.retain_counterexamples
                    and corpus["max_cases"] == self.max_cases,
                    "an existing contract's retained learning policy cannot be silently changed")
        else:
            corpus = {"contract": contract, "program_kind": program_kind,
                      "retain_counterexamples": self.retain_counterexamples, "max_cases": self.max_cases,
                      "cases": [], "rejected": {}, "feedback": []}
        definitions = {
            self.node_id(task): _definition(ANSWER, contract=self.key("contract", task),
                                            active=self.key("active", task), corpus=corpus_key),
            self.key("request", task): _definition(REQUEST, contract=self.key("contract", task),
                                                  corpus=corpus_key,
                                                  **({} if frontend == DEFAULT_FRONTEND
                                                     else {"frontend": frontend}),
                                                  **({} if schema_key is None
                                                     else {"schema": schema_key}))}
        updates = {self.key("contract", task): contract, corpus_key: corpus}
        if schema_key is not None:
            updates[schema_key] = relations_schema
        self.journal.commit(self.branch, event_id, expected_head=head.event_id,
                            updates=updates, definitions=definitions)
        return self.current(task)

    def _corpus(self, task, runtime):
        facts = runtime.export()["facts"]
        contract = _contract(facts[self.key("contract", task)])
        key = self.key("corpus", _corpus_identity(task, contract, self.frontend))
        return key, _learning(facts[key], contract)

    def learning(self, task):
        """Inspect the exact contract-scoped retained obligations and feedback."""
        return self._corpus(task, self.journal.checkout(self.branch))[1]

    def _case(self, head, runtime, corpus, checker_receipt, candidate_root):
        # Qualification stages a new candidate over the frozen source world.
        # Every other checker observation must still mean the same thing in
        # that recorded world. Otherwise a staged protocol fact could create a
        # "counterexample" that never occurred at the retained source cut.
        for dependency in checker_receipt.dependencies:
            if dependency.key == candidate_root:
                continue
            _, _, frozen = runtime._observe(dependency.kind, dependency.key, dependency.observe)
            if frozen.observed_identity != dependency.observed_identity:
                raise Refused("checker context differs from the retained source cut")
        exported = runtime.export()
        # Conservatively retain hidden checker context as well as declared data.
        # Excluding the owned protocol state makes observation idempotent after
        # reservations/admission without claiming minimal dependency extraction.
        context = {kind: {k: v for k, v in exported[kind].items()
                          if not k.startswith(self._owned_prefixes)}
                   for kind in ("facts", "definitions")}
        context["contract"] = corpus["contract"]
        present = exported["facts"].keys() | exported["definitions"].keys()
        inputs = {name: {"present": key in present,
                         "value": runtime.demand(key).value if key in present else None}
                  for name, key in sorted(corpus["contract"]["inputs"].items())}
        context["inputs"] = inputs
        # A checker can also observe resource or protocol facts. Bind its actual
        # non-candidate observations so those changing meanings are not merged
        # merely because the declared logical inputs happen to be equal.
        context["checker_observations"] = [d.to_record() for d in checker_receipt.dependencies
                                            if d.key != candidate_root]
        return {"id": _digest(context), "event_id": head.event_id, "state_id": head.state_id,
                "inputs": inputs}

    def _remember_case(self, corpus, case):
        if not corpus["retain_counterexamples"]:
            return
        if not any(c["id"] == case["id"] for c in corpus["cases"]):
            if len(corpus["cases"]) >= corpus["max_cases"]:
                raise Refused("retained obligation capacity exhausted; history is not silently discarded")
            corpus["cases"].append(case)

    def _failure(self, corpus, program, case, category, *, diagnostic=None):
        feedback = {"kind": category, "program": program,
                    "inputs": case["inputs"] if case is not None else {}}
        if diagnostic is not None:
            require(category == "invalid-program" and type(diagnostic) is str,
                    "only public compiler syntax diagnostics may accompany program failure")
            feedback["diagnostic"] = diagnostic[:1024]
        if corpus["retain_counterexamples"] and category == "counterexample":
            self._remember_case(corpus, case)
            identity = _digest(program)
            if identity not in corpus["rejected"] and len(corpus["rejected"]) >= MAX_FAILURES:
                raise Refused("refuted program capacity exhausted; refutations are not forgotten")
            corpus["rejected"].setdefault(identity, case["id"])
        if not corpus["feedback"] or not same(corpus["feedback"][-1], feedback):
            corpus["feedback"] = (corpus["feedback"] + [feedback])[-4:]
        if not corpus["retain_counterexamples"]:
            corpus["feedback"] = corpus["feedback"][-1:]

    def observe(self, task):
        """Retain a known checked source cut; unknown/blocked cuts add no case."""
        head, runtime = self._cut()
        key, corpus = self._corpus(task, runtime)
        value = runtime.demand(self.node_id(task)).value
        if value["status"] not in ("ready", "needs_model"):
            return self.current(task)
        active = runtime.export()["facts"].get(self.key("active", task))
        if active is None or not same(active["contract"], corpus["contract"]):
            return self.current(task)
        candidate = runtime.demand(active["root"]).value
        if candidate["status"] != "eligible":
            return self.current(task)
        checked = runtime.demand(active["checker_node"])
        verdict = checked.value
        before = R.canonical(corpus)
        case = self._case(head, runtime, corpus, checked, active["root"])
        self._remember_case(corpus, case)
        already_refuted = _digest(active["program"]) in corpus["rejected"]
        same_feedback_input = corpus["feedback"] and same(corpus["feedback"][-1]["inputs"], case["inputs"])
        if not verdict["accepted"] and not already_refuted:
            previous_feedback = R.clone(corpus["feedback"])
            self._failure(corpus, active["program"], case, "counterexample")
            if same_feedback_input:
                corpus["feedback"] = previous_feedback
        if before != R.canonical(corpus):
            self.journal.commit(self.branch, "work-observe-" + uuid.uuid4().hex,
                                expected_head=head.event_id, updates={key: corpus})
        return self.current(task)

    def _retained_failure(self, task, corpus, program, definitions, root, checker_node):
        if not corpus["retain_counterexamples"]:
            return None
        for case in corpus["cases"]:
            past = self.journal.checkout_event(case["event_id"])
            require(past.snapshot_sha256 == case["state_id"], "retained source identity changed")
            require(same(past.export()["facts"][self.key("contract", task)], corpus["contract"]),
                    "retained obligation has a different contract")
            past.update(definitions=definitions)
            candidate = past.demand(root).value
            if candidate["status"] != "eligible":
                return case, "unresolved-retained-case"
            if not past.demand(checker_node).value["accepted"]:
                return case, "counterexample"
        return None

    def current(self, task):
        return self.journal.evaluate(self.branch, self.node_id(task))[1]

    def pending(self, task):
        return self.journal.checkout(self.branch).export()["facts"].get(self.key("pending", task))

    def publish(self, event_id, task):
        self.observe(task)
        head, runtime = self._cut()
        receipt = runtime.demand(self.node_id(task))
        if receipt.value["status"] != "ready":
            raise Refused("only a currently checked executable answer can publish")
        _, corpus = self._corpus(task, runtime)
        if corpus["retain_counterexamples"]:
            active = runtime.export()["facts"][self.key("active", task)]
            case = self._case(head, runtime, corpus,
                              runtime.demand(active["checker_node"]), active["root"])
            if not any(c["id"] == case["id"] for c in corpus["cases"]):
                raise J.Conflict("source changed while retaining the publication obligation")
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
        corpus_key, corpus = self._corpus(task, runtime)
        prior_corpus = R.canonical(corpus)
        request = runtime.demand(self.key("request", task)).value
        if not same(request, pending["request"]) or not state["result"]["current_eligible"]:
            reasons.append("proposal-cut-changed")
        elif state["status"] != "completed" or not state["result"]["admitted"]:
            reasons.append("provider-observation-rejected")
        else:
            contract, origin = request["contract"], state["outcome"]
            try:
                require(origin["status"] == "ok", "provider returned an invalid program observation")
                program = parse_program(origin["answer"], contract, corpus["program_kind"],
                                        request["grammar"].get("frontend"),
                                        runtime.export()["facts"].get(self.key("schema", task)))
                lowered = lower_program(program, contract["inputs"], self.key("program", attempt),
                                        corpus["program_kind"])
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
                text = origin.get("answer")
                self._failure(corpus, text[:8192] if type(text) is str else None,
                              {"inputs": request["inputs"]}, "invalid-program", diagnostic=str(exc))
                active, definitions = None, {}
            if active is not None:
                staged = runtime.fork()
                staged.update({self.key("active", task): active, active["origin_key"]: origin}, definitions=definitions)
                # Trusted checker bugs are not interpreted as a model rejection.
                # The settled proposal remains recoverable if this raises.
                value = staged.demand(self.node_id(task)).value
                candidate = staged.demand(lowered["root"]).value
                case = (self._case(head, runtime, corpus, staged.demand(checker_node), lowered["root"])
                        if candidate["status"] == "eligible" else None)
                if value["status"] != "ready":
                    reasons.extend(value["reasons"])
                    if candidate["status"] == "eligible" and not staged.demand(checker_node).value["accepted"]:
                        self._failure(corpus, program, case, "counterexample")
                    else:
                        self._failure(corpus, program, None, "current-result-unresolved")
                    active, definitions = None, {}
                else:
                    failure = self._retained_failure(task, corpus, program, definitions,
                                                     lowered["root"], checker_node)
                    if failure is not None:
                        case, category = failure
                        self._failure(corpus, program, case, category)
                        reasons.append(category + ":" + case["id"])
                        active, definitions = None, {}
                    else:
                        self._remember_case(corpus, case)
                        active["validated_case_ids"] = [case["id"] for case in corpus["cases"]]
        updates = {self.key("pending", task): None,
                   self.key("admission", attempt): {"accepted": active is not None, "reasons": reasons,
                       "attempt": attempt, "new_consumed_cost": state["actual_cost"]}}
        if active is not None:
            updates[self.key("active", task)] = active
            updates[active["origin_key"]] = active["origin"]
        if prior_corpus != R.canonical(corpus):
            updates[corpus_key] = corpus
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
        current = self.observe(task)
        for _ in range(max_proposals):
            if current.value["status"] != "needs_model" or provider is None:
                return current
            self._resume(self._start(task, provider), provider)
            current = self.current(task)
        return current
