"""Compile existing residual expressions into ordinary incremental computations.

This is a bounded executable subset of residual_bounds, with no factor choices,
new expression language, model callback, Python evaluation, or claim about the
truth of external facts. Each distinct subexpression becomes one Runtime node.
Numeric arithmetic and comparisons use the existing residual interpreter.
Lazy branches retain only their actual observations, including source absence.

The source program is validated in full, including unreachable branches. Keys
are namespace-scoped fingerprints; complete Definition identities are retained
and compared before sharing a key. A caller merging into an existing Runtime
must likewise compare existing non-root definitions before replacement. The
stable root is deliberately replaceable when the admitted program changes.

Resource bounds are part of this adapter's domain. Exceeding a bound refuses
execution instead of silently truncating a number or returning a guessed result.
Runtime exports preserve executable definitions, not trusted cached results;
restoring a snapshot recomputes under the pinned registered implementation.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import incremental_policy as P
import incremental_runtime as R
import residual_bounds as B


SCHEMA = "prlm.executable-program.v1"
MAX_DEPTH = 48
MAX_VALUES = 16384
MAX_BYTES = 1 << 20
MAX_INTEGER_BITS = 4096
MAX_OPERATION_BITS = 65536
MAX_OPERANDS = 256

IMPLEMENTATION = {
    "schema": SCHEMA,
    "compiler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "interpreter_sha256": hashlib.sha256(Path(B.__file__).read_bytes()).hexdigest(),
    "numeric_sha256": hashlib.sha256(Path(P.__file__).read_bytes()).hexdigest(),
    "runtime_sha256": hashlib.sha256(Path(R.__file__).read_bytes()).hexdigest(),
}
VERSION = "1:" + hashlib.sha256(R.canonical(IMPLEMENTATION).encode()).hexdigest()
NUMBER_OP = "prlm.executable-number"
PREDICATE_OP = "prlm.executable-predicate"
RESULT_OP = "prlm.executable-result"


def _require(condition, message):
    if not condition:
        raise R.ContractError(message)


def _label(value):
    _require(type(value) is str and 0 < len(value) <= 4096,
             "nonempty name of at most 4096 characters required")
    return value


def _bounded_json(value):
    """Check before recursive JSON copying; cycles and huge integers refuse."""
    stack, count = [(value, 0, frozenset())], 0
    while stack:
        item, depth, ancestors = stack.pop()
        count += 1
        _require(count <= MAX_VALUES, "program JSON exceeds value limit")
        _require(depth <= MAX_DEPTH, "program JSON exceeds depth limit")
        kind = type(item)
        if item is None or kind is bool:
            continue
        if kind is int:
            _require(item.bit_length() <= MAX_INTEGER_BITS, "integer exceeds bit limit")
            continue
        if kind is str:
            _require(len(item) <= 4096, "program string exceeds length limit")
            continue
        _require(kind in (list, dict), "exact JSON with rational numbers required")
        _require(id(item) not in ancestors, "cyclic program is not JSON")
        ancestors = ancestors | {id(item)}
        if kind is dict:
            for key in item:
                _label(key)
            children = list(item.values())
        else:
            children = item
        _require(len(children) <= MAX_VALUES, "program collection exceeds value limit")
        stack.extend((child, depth + 1, ancestors) for child in children)
    text = R.canonical(value)
    _require(len(text.encode()) <= MAX_BYTES, "program JSON exceeds byte limit")


def _names(values, label):
    _require(type(values) in (dict, list, tuple, set, frozenset), label + " must be named")
    return {_label(name) for name in values}


def validated_program(program, allowed_inputs, outputs=None):
    """Validate the residual grammar and every source read, including dead code."""
    allowed = _names(allowed_inputs, "allowed inputs")
    _bounded_json(program)
    result = B.validate_program(program, {})
    if outputs is not None:
        _require(set(result["metrics"]) == _names(outputs, "outputs"),
                 "program metrics must match the declared outputs exactly")
    stack = list(result["metrics"].values()) + list(result["constraints"])
    while stack:
        node = stack.pop()
        op = node[0]
        _require(len(node) - 1 <= MAX_OPERANDS, "expression exceeds operand limit")
        if op == "read":
            _require(node[1] in allowed, "undeclared input: " + node[1])
        elif op not in ("lit", "bool"):
            stack.extend(node[1:])
    return result


def _fingerprint(value):
    return hashlib.sha256(R.canonical(value).encode()).hexdigest()


def _interval_value(interval):
    if interval is None:
        return None
    for endpoint in interval:
        _require(endpoint.numerator.bit_length() <= MAX_INTEGER_BITS
                 and endpoint.denominator.bit_length() <= MAX_INTEGER_BITS,
                 "computed rational exceeds bit limit")
    return {"range": [P.encoded(interval[0]), P.encoded(interval[1])]}


def _tracked_numbers(reader):
    used_bits = 0

    def read(key):
        nonlocal used_bits
        if not reader.exists(key):
            raise KeyError(key)
        value = reader.get(key)
        _bounded_json(value)
        interval = B._source(value)
        if interval is not None:
            used_bits += sum(n.numerator.bit_length() + n.denominator.bit_length()
                             for n in interval)
        _require(used_bits <= MAX_OPERATION_BITS, "operation exceeds rational work limit")
        return value
    return read


def _check_params(params, kind):
    _require(type(params) is dict and set(params) == {"implementation", "kind", "expression"}
             and params["implementation"] == IMPLEMENTATION and params["kind"] == kind,
             "executable definition implementation or kind differs")
    return params["expression"]


def _number(reader, params):
    expression = _check_params(params, "number")
    reader.record_work("executable.number")
    if expression[0] == "if":
        condition = reader.get(expression[1])
        _require(condition is None or type(condition) is bool, "predicate result is not three-valued")
        expression = ["if", ["bool", condition], expression[2], expression[3]]
    return _interval_value(B._Interpreter({}, _tracked_numbers(reader)).number(expression, {}))


def _predicate(reader, params):
    expression = _check_params(params, "predicate")
    reader.record_work("executable.predicate")
    op = expression[0]
    if op in ("and", "or", "not"):
        values = []
        for key in expression[1:]:
            value = reader.get(key)
            _require(value is None or type(value) is bool, "predicate result is not three-valued")
            values.append(["bool", value])
            if op in ("and", "or") and value is (False if op == "and" else True):
                return value
        expression = [op, *values]
    return B._Interpreter({}, _tracked_numbers(reader)).predicate(expression, {})


def _result(reader, params):
    expression = _check_params(params, "result")
    reader.record_work("executable.result")
    constraints = []
    for key in expression["constraints"]:
        value = reader.get(key)
        _require(value is None or type(value) is bool, "constraint result is not three-valued")
        constraints.append(["bool", value])
        if value is False:
            return {"status": "ineligible", "metrics": {}, "reasons": ["constraint-false"]}
    # Delegate outcome conversion and numeric semantics to the existing API.
    program = {"metrics": {name: ["read", key] for name, key in expression["metrics"].items()},
               "constraints": constraints}
    return B.point_outcome(program, {}, {}, _tracked_numbers(reader))


def install(registry):
    registry.register(NUMBER_OP, VERSION, _number)
    registry.register(PREDICATE_OP, VERSION, _predicate)
    registry.register(RESULT_OP, VERSION, _result)
    return registry


def lower(program, bindings, namespace):
    """Lower a fully checked expression program to shared Runtime definitions.

    Bindings map each declared local read name to a Runtime input/computation
    key. Missing facts remain tracked unknowns; missing bindings are rejected.
    The returned root has the existing point_outcome status/metrics/reasons.
    """
    _label(namespace)
    _require(len(namespace) <= 3900, "namespace too long for generated keys")
    _require(type(bindings) is dict, "input bindings must be a mapping")
    bindings = {_label(name): _label(key) for name, key in bindings.items()}
    program = validated_program(program, bindings)
    definitions = {}

    def emit(kind, expression):
        params = {"implementation": IMPLEMENTATION, "kind": kind, "expression": expression}
        op = NUMBER_OP if kind == "number" else PREDICATE_OP
        definition = R.Definition(op, VERSION, params)
        key = namespace + "/node/" + _fingerprint(definition.to_record())
        previous = definitions.get(key)
        _require(previous is None or previous.identity == definition.identity,
                 "executable node fingerprint collision")
        definitions[key] = definition
        return key

    def number(node):
        op = node[0]
        if op == "lit":
            expression = node
        elif op == "read":
            expression = ["read", bindings[node[1]]]
        elif op == "if":
            expression = ["if", predicate(node[1]), ["read", number(node[2])],
                          ["read", number(node[3])]]
        else:
            expression = [op, *[["read", number(child)] for child in node[1:]]]
        return emit("number", expression)

    def predicate(node):
        op = node[0]
        if op == "bool":
            expression = node
        elif op in ("and", "or", "not"):
            expression = [op, *[predicate(child) for child in node[1:]]]
        else:
            expression = [op, *[["read", number(child)] for child in node[1:]]]
        return emit("predicate", expression)

    expression = {"metrics": {name: number(node) for name, node in sorted(program["metrics"].items())},
                  "constraints": [predicate(node) for node in program["constraints"]]}
    root = namespace + "/root"
    definitions[root] = R.Definition(RESULT_OP, VERSION,
        {"implementation": IMPLEMENTATION, "kind": "result", "expression": expression})
    _require(not set(bindings.values()) & set(definitions),
             "source binding aliases a generated executable definition")
    return {"definitions": definitions, "root": root, "nodes": sorted(definitions),
            "program": program, "bindings": bindings, "implementation": R.clone(IMPLEMENTATION)}
