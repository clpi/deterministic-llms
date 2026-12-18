"""Bounded provider-authored relational graphs over the existing relation kernel.

This adapter validates references and lowers the existing signed-bag operators
to ordinary Runtime definitions. It does not implement another query evaluator:
both reference execution and derivative repair delegate to incremental_relations.
The wrappers add explicit unknown/refusal values, resource bounds and source
identities. The root binds every reachable computation definition before exposing
its named outputs. Arbitrary Registry operations and physical source names are
not part of the proposal language.

Programs operate on finite JSON bags, with exact integer arithmetic where an
operator requires numbers. This is a bounded relational language, not arbitrary
code execution or a claim of universal correctness from sampled examples.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import executable_program as E
import incremental_relations as L
import incremental_runtime as R


SCHEMA = "prlm.executable-relations.v1"
KIND = "relations"
MAX_NODES = 64
MAX_FIELDS = 64
MAX_ROWS = 4096
MAX_EXPRESSION_NODES = 128
MAX_EXPRESSION_DEPTH = 16
IMPLEMENTATION = {
    "schema": SCHEMA,
    "compiler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "relations_sha256": hashlib.sha256(Path(L.__file__).read_bytes()).hexdigest(),
    "limits_sha256": hashlib.sha256(Path(E.__file__).read_bytes()).hexdigest(),
    "runtime_sha256": hashlib.sha256(Path(R.__file__).read_bytes()).hexdigest(),
}
VERSION = "1:" + hashlib.sha256(R.canonical(IMPLEMENTATION).encode()).hexdigest()
NODE_OP = "prlm.executable-relation"
RESULT_OP = "prlm.executable-relations-result"
OPERATIONS = frozenset({"project", "map", "filter", "union", "join", "group",
                        "distinct", "anti", "arrange", "take"})
PROGRAM_GUIDE = {
    "kind": KIND,
    "format": "Return one JSON object with exactly kind, nodes and metrics. "
              "Set kind to the literal string relations. Write JSON directly, without Markdown. "
              "The descriptions and examples below document syntax; they are not task inputs.",
    "root_required_fields": ["kind", "nodes", "metrics"],
    "shape": {"kind": KIND, "nodes": "object: node name -> operation object",
              "metrics": "object: requested output name -> reference"},
    "node_format": "Every node has an op string and exactly the required_fields for that op. "
                   "No extra fields. A node reference reads another declared node; input references "
                   "read only names declared in the request. Nodes form an acyclic dataflow graph.",
    "reference": [{"input": "declared logical input name"}, {"node": "declared node name"}],
    "input_format": "A relation is a positive bag [{row:{...},weight:positive integer},...]. "
                    "Operators read fields of each row, not the surrounding row/weight wrapper. "
                    "Equal rows occur once with their multiplicity. A limit_key input is an integer.",
    "operations": {
        "filter": {
            "required_fields": ["op", "source", "predicate"],
            "meaning": "Keep source rows whose predicate expression is true; preserve their weights.",
            "example": {"op": "filter", "source": {"input": "rows"},
                        "predicate": {"op": "gt", "args": [{"field": "value"}, {"literal": 0}]}},
        },
        "project": {
            "required_fields": ["op", "source", "fields"],
            "meaning": "fields maps each output field to a source field path. Only named output fields remain. "
                       "Paths are strings or arrays, not expression objects.",
            "example": {"op": "project", "source": {"input": "rows"},
                        "fields": {"renamed": "value", "tag": ["meta", "tag"]}},
        },
        "map": {
            "required_fields": ["op", "source", "fields"],
            "meaning": "fields maps each output field to an expression. Only named output fields remain. "
                       "Include field expressions for any source columns needed by later nodes.",
            "example": {"op": "map", "source": {"input": "rows"},
                        "fields": {"id": {"field": "id"}, "doubled": {
                            "op": "mul", "args": [{"field": "value"}, {"literal": 2}]}}},
        },
        "union": {
            "required_fields": ["op", "sources"],
            "meaning": "Combine the referenced bags; add multiplicities of equal rows.",
            "example": {"op": "union", "sources": [{"input": "rows"}, {"input": "more_rows"}]},
        },
        "join": {
            "required_fields": ["op", "left", "right", "left_on", "right_on"],
            "meaning": "Equality join on paired field paths. left_on and right_on are equal-length lists "
                       "of paths; all paired keys must match. Each output row is {left:LEFT_ROW,right:RIGHT_ROW}; "
                       "weights multiply. This op has no source field. Read joined columns with nested paths "
                       "such as [left,value] and [right,value], or project/map them into flat columns.",
            "example": {"op": "join", "left": {"input": "rows"}, "right": {"input": "lookup"},
                        "left_on": ["id"], "right_on": ["ref_id"]},
        },
        "anti": {
            "required_fields": ["op", "left", "right", "left_on", "right_on"],
            "meaning": "Keep each left row only if no right row matches all paired key paths. "
                       "Return the original left row and weight, without left/right nesting.",
            "example": {"op": "anti", "left": {"input": "rows"}, "right": {"input": "lookup"},
                        "left_on": ["id"], "right_on": ["ref_id"]},
        },
        "group": {
            "required_fields": ["op", "source", "keys", "sums"],
            "meaning": "keys maps group names to source field paths; sums maps sum names to integer source "
                       "field paths. Each result row has exactly {group:{key names...},count:INTEGER,sums:{sum names...}}. "
                       "count is built in and includes source multiplicity; sums also include multiplicity. "
                       "Use sums:{} for counts only; the built-in count needs no entry in sums. Every sums value "
                       "must be a source field path, never an expression, constant or nested sums object. "
                       "Compute arithmetic in an earlier map node. Project nested group/sums "
                       "paths afterward when the task requests a different row shape.",
            "example": {"op": "group", "source": {"input": "rows"},
                        "keys": {"bucket": "bucket"}, "sums": {"total": "value"}},
        },
        "distinct": {
            "required_fields": ["op", "source"],
            "meaning": "Keep each distinct entire row once, with weight 1.",
            "example": {"op": "distinct", "source": {"input": "rows"}},
        },
        "arrange": {
            "required_fields": ["op", "source", "order"],
            "meaning": "Order rows by these fields, in sequence, using direction asc or desc. "
                       "The result is an ordered relation for a take node, not an ordinary bag.",
            "example": {"op": "arrange", "source": {"input": "rows"},
                        "order": [{"field": "value", "direction": "desc"},
                                  {"field": "id", "direction": "asc"}]},
        },
        "take": {
            "required_fields": ["op", "source", "limit"],
            "alternative_required_fields": ["op", "source", "limit_key"],
            "meaning": "Take a nonnegative integer number of occurrences from an arrange result, counting "
                       "multiplicity. Return an ordinary bag. Supply either literal limit or limit_key:reference, "
                       "never both. The example assumes an arrange node named ordered.",
            "example": {"op": "take", "source": {"node": "ordered"}, "limit": 2},
        },
    },
    "field_path": "A string names one field. An array of strings follows nested objects: "
                  "[left,value] reads row.left.value. Dot strings are not split into paths. "
                  "After a second join the path may be [left,left,value]. Join key lists contain "
                  "paths, not {field:...} expressions: [id] is one flat key; [[left,id]] is one nested key.",
    "expressions": [{"field": "path"}, {"literal": "JSON value"},
                    {"op": "add|sub|mul|eq|ne|lt|le|gt|ge|and|or|not",
                     "args": "two expressions, except one for not"}],
    "expression_rules": "Only the listed expression ops exist. Arithmetic uses integers. "
                        "A field expression reads the current source row; it does not read another relation.",
    "projection_snippets": {
        "after_join": {"op": "project", "source": {"node": "joined"},
                       "fields": {"id": ["left", "id"], "linked_value": ["right", "value"]}},
        "after_group": {"op": "project", "source": {"node": "grouped"},
                        "fields": {"bucket": ["group", "bucket"], "n": "count", "total": ["sums", "total"]}},
    },
    "example": {"kind": KIND, "nodes": {"selected": {"op": "filter",
                "source": {"input": "rows"}, "predicate": {"op": "gt", "args": [
                    {"field": "amount"}, {"literal": 10}]}}},
                "metrics": {"result": {"node": "selected"}}},
}


def require(condition, message):
    if not condition:
        raise R.ContractError(message)


def _name(value):
    require(type(value) is str and 0 < len(value) <= 128, "bounded nonempty logical name required")
    return value


def _bounded_json(value):
    """The shared compiler limits, also admitting finite JSON floats as data."""
    stack, count = [(value, 0, frozenset())], 0
    while stack:
        item, depth, ancestors = stack.pop()
        count += 1
        require(count <= E.MAX_VALUES and depth <= E.MAX_DEPTH, "relation JSON exceeds structural limit")
        kind = type(item)
        if item is None or kind is bool:
            continue
        if kind is int:
            require(item.bit_length() <= E.MAX_INTEGER_BITS, "relation integer exceeds bit limit")
            continue
        if kind is float:
            require(math.isfinite(item), "relation JSON requires finite floats")
            continue
        if kind is str:
            require(len(item) <= 4096, "relation string exceeds limit")
            continue
        require(kind in (list, dict) and id(item) not in ancestors, "finite acyclic JSON required")
        ancestors = ancestors | {id(item)}
        if kind is dict:
            for key in item:
                R._label(key)
            children = list(item.values())
        else:
            children = item
        require(len(children) <= E.MAX_VALUES, "relation collection exceeds limit")
        stack.extend((child, depth + 1, ancestors) for child in children)
    require(len(R.canonical(value).encode()) <= E.MAX_BYTES, "relation JSON exceeds byte limit")


def _expression(value):
    stack, count = [(value, 0)], 0
    while stack:
        node, depth = stack.pop()
        count += 1
        require(count <= MAX_EXPRESSION_NODES and depth <= MAX_EXPRESSION_DEPTH,
                "relation expression exceeds limit")
        if type(node) is dict and set(node) == {"op", "args"} and type(node["args"]) is list:
            stack.extend((child, depth + 1) for child in node["args"])
    L._validate_expression(value)


def _references(node):
    op = node["op"]
    if op == "union":
        return node["sources"]
    if op in ("join", "anti"):
        return [node["left"], node["right"]]
    return [node["source"]] + ([node["limit_key"]] if "limit_key" in node else [])


def _validate_node(node):
    require(type(node) is dict and type(node.get("op")) is str and node["op"] in OPERATIONS,
            "relation operation is not in the admitted catalog")
    op, params = node["op"], {k: v for k, v in node.items() if k != "op"}
    fields = {"project": {"source", "fields"}, "map": {"source", "fields"},
              "filter": {"source", "predicate"}, "union": {"sources"},
              "join": {"left", "right", "left_on", "right_on"},
              "anti": {"left", "right", "left_on", "right_on"},
              "group": {"source", "keys", "sums"}, "distinct": {"source"},
              "arrange": {"source", "order"}}
    if op == "take":
        require(set(params) in ({"source", "limit"}, {"source", "limit_key"}),
                "take requires exactly one limit or limit_key")
        if "limit" in params:
            require(type(params["limit"]) is int and params["limit"] >= 0,
                    "take limit must be a nonnegative integer")
    else:
        require(set(params) == fields[op], "unexpected relation operation fields for " + op
                + "; required: " + ",".join(sorted(fields[op]))
                + "; received: " + ",".join(sorted(params)))
    if op == "union":
        require(type(params["sources"]) is list and len(params["sources"]) <= MAX_NODES,
                "bounded union reference list required")
    if op in ("join", "anti"):
        left, right = params["left_on"], params["right_on"]
        require(type(left) is list and type(right) is list and len(left) == len(right)
                and len(left) <= MAX_FIELDS, "join field lists must have equal bounded arity")
        for path in left + right:
            L._path(path)
    for field in ("fields", "keys", "sums"):
        if field in params:
            require(type(params[field]) is dict and len(params[field]) <= MAX_FIELDS,
                    "bounded relation field mapping required")
            for name, expression in params[field].items():
                _name(name)
                (_expression if op == "map" else L._path)(expression)
    if op == "filter":
        _expression(params["predicate"])
    if op == "arrange":
        require(type(params["order"]) is list and len(params["order"]) <= MAX_FIELDS,
                "bounded relation ordering required")
        L._order_params(params)


def _order(program):
    result, active, done = [], set(), set()
    def visit(name):
        require(name not in active, "cyclic relational program")
        if name in done:
            return
        active.add(name)
        for ref in _references(program["nodes"][name]):
            if "node" in ref:
                visit(ref["node"])
        active.remove(name)
        done.add(name)
        result.append(name)
    for name in sorted(program["nodes"]):
        visit(name)
    return result


def validated_program(program, allowed_inputs, outputs=None):
    require(type(allowed_inputs) in (dict, list, tuple, set, frozenset), "named input bindings required")
    inputs = {_name(name) for name in allowed_inputs}
    _bounded_json(program)
    require(type(program) is dict and set(program) == {"kind", "nodes", "metrics"}
            and program["kind"] == KIND, "exact relational program shape required")
    nodes, metrics = program["nodes"], program["metrics"]
    require(type(nodes) is dict and len(nodes) <= MAX_NODES, "bounded relational node mapping required")
    require(type(metrics) is dict and 0 < len(metrics) <= MAX_FIELDS, "nonempty bounded output mapping required")
    for name in list(nodes) + list(metrics):
        _name(name)
    def reference(ref):
        require(type(ref) is dict and set(ref) in ({"input"}, {"node"}), "logical input/node reference required")
        field = next(iter(ref))
        name = _name(ref[field])
        require(name in (inputs if field == "input" else nodes), "undeclared " + field + ": " + name)
    for node in nodes.values():
        _validate_node(node)
        for ref in _references(node):
            reference(ref)
    for ref in metrics.values():
        reference(ref)
    if outputs is not None:
        require(set(metrics) == {_name(name) for name in outputs}, "program outputs differ from task contract")
    _order(program)  # Includes unreachable nodes: invalid dead code is refused.
    return R.clone(program)


def _envelope(status, value=None, reasons=()):
    return {"status": status, "value": value, "reasons": list(reasons)}


def _unpack(value):
    require(type(value) is dict and set(value) == {"status", "value", "reasons"}
            and value["status"] in ("eligible", "unknown", "ineligible")
            and type(value["reasons"]) is list, "invalid relational computation result")
    return value


def _input(reader, key, computed):
    present, value = reader.exists(key), reader.get(key)
    if not present or value is None:
        return _envelope("unknown", reasons=["required-input-unavailable"])
    return _unpack(value) if computed else _envelope("eligible", value)


def _length(value):
    return len(R.canonical(value).encode())


def _expression_size(row, expression):
    """Conservative byte/bit bounds; arithmetic meaning remains in the kernel."""
    if set(expression) in ({"field"}, {"literal"}):
        value = L._field(row, expression["field"]) if "field" in expression else expression["literal"]
        return (max(1, value.bit_length()) if type(value) is int else None), _length(value)
    op = expression["op"]
    args = [_expression_size(row, child) for child in expression["args"]]
    if op in ("add", "sub", "mul"):
        require(all(bits is not None for bits, _ in args), "integer expression required")
        bits = sum(bits for bits, _ in args) if op == "mul" else max(bits for bits, _ in args) + 1
        require(bits <= E.MAX_OPERATION_BITS, "relation arithmetic exceeds operation bit limit")
        return bits, (bits + 2) // 3 + 2
    return None, 5


def _preflight(op, params, values):
    for value in values.values():
        _bounded_json(value)
    def counter(key):
        data = L._counter(values[key])
        require(len(data) <= MAX_ROWS, "relation exceeds row limit")
        return data
    if op in ("join", "anti"):
        left, right = counter(params["left"]), counter(params["right"])
        if op == "join":
            # Bound only matching keys: a large sparse equality join need not
            # fit the Cartesian product envelope. This computes no joined rows.
            index = {}
            for text, weight in right.items():
                key = L._join_key(json.loads(text), params["right_on"])
                count, size, bits = index.get(key, (0, 0, 0))
                index[key] = count + 1, size + len(text.encode()), max(bits, weight.bit_length())
            pairs, estimate = 0, 2
            for text, weight in left.items():
                key = L._join_key(json.loads(text), params["left_on"])
                count, size, bits = index.get(key, (0, 0, 0))
                pairs += count
                estimate += count * (len(text.encode()) + 64 + (bits + weight.bit_length() + 2) // 3) + size
                require(pairs <= MAX_ROWS, "join exceeds row envelope")
                require(estimate <= E.MAX_BYTES, "join exceeds conservative byte envelope")
        return
    if op == "union":
        rows = sum(len(counter(key)) for key in params["sources"])
        size = sum(_length(values[key]) for key in params["sources"])
        require(rows <= MAX_ROWS and size <= E.MAX_BYTES, "union exceeds conservative envelope")
        return
    if op == "take":
        _bounded_json(values[params["source"]])
        return
    source = counter(params["source"])
    if op in ("map", "filter", "project"):
        size = 2
        for text, weight in source.items():
            row = json.loads(text)
            if op == "filter":
                _expression_size(row, params["predicate"])
            else:
                size += 32 + len(str(weight))
                for name, expr in params["fields"].items():
                    expression = expr if op == "map" else {"field": expr}
                    size += _length(name) + 3 + _expression_size(row, expression)[1]
                require(size <= E.MAX_BYTES, "mapped relation exceeds conservative byte envelope")
    if op == "group":
        total = sum(source.values())
        require(total.bit_length() <= E.MAX_INTEGER_BITS, "group count exceeds bit envelope")
        sum_bits = {}
        rows = [json.loads(text) for text in source]
        for name, path in params["sums"].items():
            largest = max((abs(L._integer(L._field(row, path))).bit_length() for row in rows), default=0)
            sum_bits[name] = largest + total.bit_length() + 1
            require(sum_bits[name] <= E.MAX_OPERATION_BITS, "group arithmetic exceeds bit envelope")
        size = 2
        for row in rows:
            group = {name: L._field(row, path) for name, path in params["keys"].items()}
            size += _length(group) + 80 + (total.bit_length() + 2) // 3 + sum(
                _length(name) + 4 + (bits + 2) // 3 for name, bits in sum_bits.items())
            require(size <= E.MAX_BYTES, "group exceeds conservative byte envelope")


class _ReaderProjection:
    def __init__(self, reader, values):
        self.reader, self.values = reader, values

    def get(self, key):
        require(key in self.values, "relation kernel attempted undeclared input")
        return self.values[key]

    def record_work(self, name, amount=1):
        self.reader.record_work(name, amount)


class _PreviousProjection:
    def __init__(self, previous, computed):
        self.previous, self.computed = previous, computed

    @property
    def value(self):
        return _unpack(self.previous.value)["value"]

    def get(self, key):
        value = self.previous.get(key)
        if key in self.computed:
            require(_unpack(value)["status"] == "eligible", "repair lacks eligible predecessor")
            return value["value"]
        return value


_KERNEL = L.install(R.Registry())


def _evaluate(reader, params, previous=None):
    require(type(params) is dict and set(params) == {"implementation", "operation", "parameters", "inputs"}
            and params["implementation"] == IMPLEMENTATION, "relational implementation changed")
    op, spec, inputs = params["operation"], params["parameters"], params["inputs"]
    require(op in OPERATIONS and type(inputs) is dict, "invalid relational definition")
    if previous is not None and _unpack(previous.value)["status"] != "eligible":
        return R.REBUILD
    values = {}
    for key, computed in sorted(inputs.items()):
        require(type(computed) is bool, "invalid relational input binding")
        value = _input(reader, key, computed)
        if value["status"] != "eligible":
            return value
        values[key] = value["value"]
    try:
        _preflight(op, spec, values)
        projected = _ReaderProjection(reader, values)
        key = (L.PREFIX + op, L.VERSION)
        if previous is None:
            result = _KERNEL._functions[key](projected, spec)
        else:
            repair = _KERNEL._repairs.get(key)
            if repair is None:
                return R.REBUILD
            result = repair[0](projected, spec, _PreviousProjection(previous, {k for k, v in inputs.items() if v}))
        _bounded_json(result)
        return _envelope("eligible", result)
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        return _envelope("ineligible", reasons=["relation-program-refused:" + str(error)])


def _result(reader, params):
    require(type(params) is dict and set(params) == {"implementation", "metrics", "definitions"}
            and params["implementation"] == IMPLEMENTATION, "relational root implementation changed")
    for key, expected in params["definitions"].items():
        evidence = reader.evidence(key)
        if evidence is None or evidence["definition"] != expected:
            return {"status": "ineligible", "metrics": {}, "reasons": ["relation-definition-changed"]}
    metrics, size = {}, 0
    for name, binding in sorted(params["metrics"].items()):
        value = _input(reader, binding["key"], binding["computed"])
        if value["status"] != "eligible":
            return {"status": value["status"], "metrics": {}, "reasons": value["reasons"]}
        try:
            _bounded_json(value["value"])
            size += _length(name) + _length(value["value"]) + 4
            require(size <= E.MAX_BYTES, "relational outputs exceed byte envelope")
        except (ValueError, TypeError, RecursionError) as error:
            return {"status": "ineligible", "metrics": {}, "reasons": ["relation-program-refused:" + str(error)]}
        metrics[name] = value["value"]
    return {"status": "eligible", "metrics": metrics, "reasons": []}


def install(registry, *, verify_repair=True):
    registry.register(NODE_OP, VERSION, _evaluate, repair=_evaluate, verify_repair=verify_repair)
    registry.register(RESULT_OP, VERSION, _result)
    return registry


def lower(program, bindings, namespace):
    R._label(namespace)
    require(len(namespace) <= 3900, "relational namespace too long")
    require(type(bindings) is dict, "explicit relational input bindings required")
    bindings = {_name(name): R._label(key) for name, key in bindings.items()}
    program = validated_program(program, bindings)
    definitions, node_keys = {}, {}
    def resolve(ref):
        return bindings[ref["input"]] if "input" in ref else node_keys[ref["node"]]
    for name in _order(program):
        node = program["nodes"][name]
        spec = {k: R.clone(v) for k, v in node.items() if k != "op"}
        inputs = {resolve(ref): "node" in ref for ref in _references(node)}
        for field in ("source", "left", "right", "limit_key"):
            if field in spec:
                spec[field] = resolve(spec[field])
        if "sources" in spec:
            spec["sources"] = [resolve(ref) for ref in spec["sources"]]
        definition = R.Definition(NODE_OP, VERSION, {"implementation": IMPLEMENTATION,
            "operation": node["op"], "parameters": spec, "inputs": inputs})
        key = namespace + "/node/" + hashlib.sha256(definition.identity.encode()).hexdigest()
        require(key not in definitions or definitions[key].identity == definition.identity,
                "relational definition fingerprint collision")
        definitions[key], node_keys[name] = definition, key
    reachable = set()
    def retain(ref):
        if "node" in ref and ref["node"] not in reachable:
            reachable.add(ref["node"])
            for child in _references(program["nodes"][ref["node"]]):
                retain(child)
    for ref in program["metrics"].values():
        retain(ref)
    metrics = {name: {"key": resolve(ref), "computed": "node" in ref}
               for name, ref in sorted(program["metrics"].items())}
    identities = {node_keys[name]: definitions[node_keys[name]].identity
                  for name in _order(program) if name in reachable}
    root = namespace + "/root"
    definitions[root] = R.Definition(RESULT_OP, VERSION, {"implementation": IMPLEMENTATION,
        "metrics": metrics, "definitions": identities})
    require(not set(bindings.values()) & set(definitions), "source binding aliases generated relational state")
    return {"definitions": definitions, "root": root, "nodes": sorted(definitions),
            "program": program, "bindings": bindings, "implementation": R.clone(IMPLEMENTATION)}
