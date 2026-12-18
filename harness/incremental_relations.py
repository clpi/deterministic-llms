"""Signed-bag maintenance as ordinary programs in incremental_runtime.

There is one Registry, Runtime, dependency graph and receipt protocol. A relation
is a finite JSON bag of object rows. Stored multiplicities are positive integers;
changes can have either sign. Repairs preserve exact bag semantics, including
join cross-terms and zero-crossings of absence. The generic runtime checks repair
against the reference evaluator by default. Disabling that check is an explicit
trust in these versioned derivative implementations, not a theorem about Python.

Operator work counters count row contributions/comparisons. Input parsing,
defensive copying, index rebuilding and snapshot hashing remain real work.
"""
from __future__ import annotations

from functools import cmp_to_key
import json

from incremental_runtime import ContractError, Definition, canonical, clone


PREFIX = "prlm.relation."
VERSION = "1"
ORDER_SCHEMA = "prlm.relation-order.v1"


def require(condition, message):
    if not condition:
        raise ContractError(message)


def _counter(value, *, signed=False):
    """Decode an exact finite bag; duplicates and zero entries are rejected."""
    require(type(value) is list, "relation must be a JSON array")
    result = {}
    for entry in value:
        require(type(entry) is dict and set(entry) == {"row", "weight"},
                "relation entry requires row and weight")
        require(type(entry["row"]) is dict, "relation rows must be objects")
        weight = entry["weight"]
        require(type(weight) is int and weight != 0 and (signed or weight > 0),
                "materialized weights must be positive integers")
        key = canonical(entry["row"])
        require(key not in result, "duplicate row in encoded relation")
        result[key] = weight
    return result


def _encode(counter, *, signed=False):
    require(all(type(v) is int and (signed or v >= 0) for v in counter.values()),
            "negative materialized multiplicity")
    return [{"row": json.loads(k), "weight": counter[k]}
            for k in sorted(counter) if counter[k] != 0]


def _add(target, key, weight):
    target[key] = target.get(key, 0) + weight
    if target[key] == 0:
        del target[key]


def _difference(before, after):
    return {k: after.get(k, 0) - before.get(k, 0)
            for k in before.keys() | after.keys()
            if after.get(k, 0) != before.get(k, 0)}


def bag(rows):
    """Canonical positive bag from ordinary rows, retaining duplicates as counts."""
    require(type(rows) is list, "rows must be a list")
    result = {}
    for row in rows:
        require(type(row) is dict, "relation rows must be objects")
        _add(result, canonical(row), 1)
    return _encode(result)


def difference(before, after):
    """The signed delta that transforms before into after."""
    return _encode(_difference(_counter(before), _counter(after)), signed=True)


def apply_delta(before, changes):
    """Apply an entire signed batch atomically; a negative final count is invalid."""
    result = _counter(before)
    for key, weight in _counter(changes, signed=True).items():
        _add(result, key, weight)
    return _encode(result)


def _path(value):
    require((type(value) is str and value) or
            (type(value) is list and value and all(type(x) is str and x for x in value)),
            "field path must be a name or nonempty list of names")
    return [value] if type(value) is str else value


def _field(row, path):
    value = row
    for name in _path(path):
        require(type(value) is dict and name in value, "missing relation field: " + name)
        value = value[name]
    return value


def _integer(value):
    require(type(value) is int, "exact integer field required")
    return value


def _expression(row, expression):
    require(type(expression) is dict, "expression object required")
    if set(expression) == {"field"}:
        return _field(row, expression["field"])
    if set(expression) == {"literal"}:
        return clone(expression["literal"])
    require(set(expression) == {"op", "args"} and type(expression["args"]) is list,
            "expression requires op and args")
    op, args = expression["op"], expression["args"]
    require(type(op) is str, "expression operation must be a string")
    arity = 1 if op == "not" else 2
    require(op in {"add", "sub", "mul", "eq", "ne", "lt", "le", "gt", "ge",
                   "and", "or", "not"} and len(args) == arity, "unsupported expression")
    values = [_expression(row, a) for a in args]
    if op in {"and", "or", "not"}:
        require(all(type(v) is bool for v in values), "Boolean expression required")
        return (not values[0]) if op == "not" else (
            values[0] and values[1] if op == "and" else values[0] or values[1])
    a, b = values
    if op in {"eq", "ne"}:
        equal = canonical(a) == canonical(b)
        return equal if op == "eq" else not equal
    _integer(a); _integer(b)
    return {"add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b,
            "lt": lambda: a < b, "le": lambda: a <= b,
            "gt": lambda: a > b, "ge": lambda: a >= b}[op]()


def _validate_expression(expression):
    require(type(expression) is dict, "expression object required")
    if set(expression) == {"field"}:
        _path(expression["field"])
        return
    if set(expression) == {"literal"}:
        canonical(expression["literal"])
        return
    require(set(expression) == {"op", "args"} and type(expression["args"]) is list,
            "expression requires op and args")
    op, args = expression["op"], expression["args"]
    require(type(op) is str and op in {"add", "sub", "mul", "eq", "ne", "lt", "le",
            "gt", "ge", "and", "or", "not"} and len(args) == (1 if op == "not" else 2),
            "unsupported expression")
    for arg in args:
        _validate_expression(arg)


def _keys(params, expected):
    require(type(params) is dict and set(params) == set(expected),
            "unexpected relation operator parameters")


def _input(reader, key):
    require(type(key) is str and key, "source id required")
    return _counter(reader.get(key))


def _map_row(row, params):
    fields = params["fields"]
    require(type(fields) is dict, "map fields must be an object")
    return {name: _expression(row, expr) for name, expr in fields.items()}


def _project_row(row, params):
    fields = params["fields"]
    require(type(fields) is dict, "projection fields must be an object")
    return {name: _field(row, path) for name, path in fields.items()}


def _filtered_row(row, params):
    value = _expression(row, params["predicate"])
    require(type(value) is bool, "filter predicate must return a Boolean")
    return row if value else None


def _linear_functions(transform, param):
    def validate(params):
        _keys(params, ("source", param))
        if param == "predicate":
            _validate_expression(params[param])
        else:
            require(type(params[param]) is dict, "field mapping must be an object")
            for value in params[param].values():
                (_path if transform is _project_row else _validate_expression)(value)

    def evaluate(reader, params):
        validate(params)
        source, result = _input(reader, params["source"]), {}
        for key, count in source.items():
            row = transform(json.loads(key), params)
            reader.record_work("linear_rows")
            if row is not None:
                _add(result, canonical(row), count)
        return _encode(result)

    def repair(reader, params, previous):
        validate(params)
        source = _input(reader, params["source"])
        before = _counter(previous.get(params["source"]))
        result = _counter(previous.value)
        for key, count in _difference(before, source).items():
            row = transform(json.loads(key), params)
            reader.record_work("linear_rows")
            if row is not None:
                _add(result, canonical(row), count)
        return _encode(result)
    return evaluate, repair


def _union(reader, params, previous=None):
    _keys(params, ("sources",))
    require(type(params["sources"]) is list, "union source list required")
    sources = [(key, _input(reader, key)) for key in params["sources"]]
    result = {} if previous is None else _counter(previous.value)
    for key, source in sources:
        changes = source if previous is None else _difference(_counter(previous.get(key)), source)
        for row, count in changes.items():
            _add(result, row, count)
            reader.record_work("union_rows")
    return _encode(result)


def _join_key(row, fields):
    require(type(fields) is list, "join field list required")
    return canonical([_field(row, f) for f in fields])


def _index(rows, fields, reader):
    result = {}
    for text, count in rows.items():
        row = json.loads(text)
        result.setdefault(_join_key(row, fields), []).append((text, row, count))
        reader.record_work("index_rows")
    return result


def _join_add(result, left, right, left_on, right_on, reader):
    index = _index(right, right_on, reader)
    for text, count in left.items():
        row = json.loads(text)
        reader.record_work("join_probe_rows")
        for _, other, multiplicity in index.get(_join_key(row, left_on), ()):
            _add(result, canonical({"left": row, "right": other}), count * multiplicity)
            reader.record_work("join_pairs")


def _join(reader, params, previous=None):
    _keys(params, ("left", "right", "left_on", "right_on"))
    require(type(params["left_on"]) is list and type(params["right_on"]) is list and
            len(params["left_on"]) == len(params["right_on"]), "join keys must have equal arity")
    for path in params["left_on"] + params["right_on"]:
        _path(path)
    left, right = _input(reader, params["left"]), _input(reader, params["right"])
    result = {} if previous is None else _counter(previous.value)
    if previous is None:
        _join_add(result, left, right, params["left_on"], params["right_on"], reader)
    else:
        old_left, old_right = (_counter(previous.get(params["left"])),
                               _counter(previous.get(params["right"])))
        dl, dr = _difference(old_left, left), _difference(old_right, right)
        # dL ⋈ R_old + L_new ⋈ dR contains dL ⋈ dR exactly once.
        if dl:
            _join_add(result, dl, old_right, params["left_on"], params["right_on"], reader)
        if dr:
            _join_add(result, left, dr, params["left_on"], params["right_on"], reader)
    return _encode(result)


def _group(reader, params, previous=None):
    _keys(params, ("source", "keys", "sums"))
    require(type(params["keys"]) is dict and type(params["sums"]) is dict,
            "group keys and sums must be objects")
    for path in list(params["keys"].values()) + list(params["sums"].values()):
        _path(path)
    source = _input(reader, params["source"])
    groups = {}
    if previous is not None:
        for text, count in _counter(previous.value).items():
            row = json.loads(text)
            require(count == 1 and set(row) == {"group", "count", "sums"},
                    "invalid prior grouped relation")
            groups[canonical(row["group"])] = row
    changes = source if previous is None else _difference(
        _counter(previous.get(params["source"])), source)
    for text, count in changes.items():
        row = json.loads(text)
        key = {name: _field(row, path) for name, path in params["keys"].items()}
        target = groups.setdefault(canonical(key),
            {"group": key, "count": 0, "sums": {name: 0 for name in params["sums"]}})
        target["count"] += count
        for name, path in params["sums"].items():
            target["sums"][name] += count * _integer(_field(row, path))
        reader.record_work("group_rows")
    result = {}
    for row in groups.values():
        require(row["count"] >= 0, "negative group multiplicity")
        if row["count"]:
            result[canonical(row)] = 1
        else:
            require(all(v == 0 for v in row["sums"].values()), "nonzero sum in empty group")
    return _encode(result)


def _distinct(reader, params, previous=None):
    _keys(params, ("source",))
    source = _input(reader, params["source"])
    if previous is None:
        reader.record_work("distinct_rows", len(source))
        return _encode({key: 1 for key in source})
    before = _counter(previous.get(params["source"]))
    result = _counter(previous.value)
    for key in _difference(before, source):
        reader.record_work("distinct_rows")
        if key in source:
            result[key] = 1
        else:
            result.pop(key, None)
    return _encode(result)


def _anti(reader, params, previous=None):
    _keys(params, ("left", "right", "left_on", "right_on"))
    require(type(params["left_on"]) is list and type(params["right_on"]) is list and
            len(params["left_on"]) == len(params["right_on"]), "join keys must have equal arity")
    for path in params["left_on"] + params["right_on"]:
        _path(path)
    left, right = _input(reader, params["left"]), _input(reader, params["right"])
    right_index = _index(right, params["right_on"], reader)
    if previous is None:
        result = {}
        for text, count in left.items():
            reader.record_work("anti_rows")
            if _join_key(json.loads(text), params["left_on"]) not in right_index:
                result[text] = count
        return _encode(result)
    old_left, old_right = (_counter(previous.get(params["left"])),
                           _counter(previous.get(params["right"])))
    old_right_index = _index(old_right, params["right_on"], reader)
    affected = {_join_key(json.loads(k), params["left_on"])
                for k in _difference(old_left, left)}
    affected.update(set(old_right_index) ^ set(right_index))
    old_index, new_index = (_index(old_left, params["left_on"], reader),
                            _index(left, params["left_on"], reader))
    result = _counter(previous.value)
    for key in affected:
        if key not in old_right_index:
            for text, _, count in old_index.get(key, ()):
                _add(result, text, -count)
                reader.record_work("anti_rows")
        if key not in right_index:
            for text, _, count in new_index.get(key, ()):
                _add(result, text, count)
                reader.record_work("anti_rows")
    return _encode(result)


def _compare(left, right, order, reader, counter="order_comparisons"):
    reader.record_work(counter)
    for item in order:
        a, b = _field(left["row"], item["field"]), _field(right["row"], item["field"])
        require(type(a) is type(b) and type(a) in (int, str),
                "ordered fields require one exact integer or string type")
        if a != b:
            direction = 1 if item["direction"] == "asc" else -1
            return direction * (-1 if a < b else 1)
    a, b = canonical(left["row"]), canonical(right["row"])
    return (a > b) - (a < b)


def _order_params(params):
    _keys(params, ("source", "order"))
    require(type(params["order"]) is list, "ordering list required")
    for item in params["order"]:
        require(type(item) is dict and set(item) == {"field", "direction"} and
                item["direction"] in ("asc", "desc"), "invalid ordering term")
        _path(item["field"])


def _arrange(reader, params, previous=None):
    _order_params(params)
    source = _input(reader, params["source"])
    # Validate single-row and newly inserted ordered fields too. A sort of zero
    # or one item would otherwise never call the comparison function.
    for text in source:
        row = json.loads(text)
        for item in params["order"]:
            require(type(_field(row, item["field"])) in (int, str),
                    "ordered fields must be exact integers or strings")
    if previous is None:
        entries = _encode(source)
        entries.sort(key=cmp_to_key(lambda a, b: _compare(a, b, params["order"], reader)))
    else:
        before = _counter(previous.get(params["source"]))
        changes = _difference(before, source)
        old = previous.value
        require(type(old) is dict and set(old) == {"schema", "order", "entries"} and
                old["schema"] == ORDER_SCHEMA and canonical(old["order"]) == canonical(params["order"]),
                "invalid old ordered relation")
        _counter(old["entries"])
        entries = [entry for entry in old["entries"] if canonical(entry["row"]) not in changes]
        for key in sorted(changes):
            if key not in source:
                continue
            entry = {"row": json.loads(key), "weight": source[key]}
            lo, hi = 0, len(entries)
            while lo < hi:
                middle = (lo + hi) // 2
                if _compare(entries[middle], entry, params["order"], reader) < 0:
                    lo = middle + 1
                else:
                    hi = middle
            entries.insert(lo, entry)
    return {"schema": ORDER_SCHEMA, "order": clone(params["order"]), "entries": entries}


def _take(reader, params):
    require(type(params) is dict and set(params) in ({"source", "limit"}, {"source", "limit_key"}),
            "take requires source and exactly one limit or limit_key")
    ordered = reader.get(params["source"])
    require(type(ordered) is dict and set(ordered) == {"schema", "order", "entries"} and
            ordered["schema"] == ORDER_SCHEMA, "ordered relation required")
    _counter(ordered["entries"])
    _order_params({"source": params["source"], "order": ordered["order"]})
    for entry in ordered["entries"]:
        for item in ordered["order"]:
            require(type(_field(entry["row"], item["field"])) in (int, str),
                    "ordered fields must be exact integers or strings")
    for left, right in zip(ordered["entries"], ordered["entries"][1:]):
        require(_compare(left, right, ordered["order"], reader,
                         "order_validation_comparisons") < 0, "ordered relation is out of order")
    remaining = reader.get(params["limit_key"]) if "limit_key" in params else params["limit"]
    require(type(remaining) is int and remaining >= 0, "nonnegative integer limit required")
    result = {}
    for entry in ordered["entries"]:
        if remaining == 0:
            break
        count = min(remaining, entry["weight"])
        result[canonical(entry["row"])] = count
        remaining -= count
        reader.record_work("take_rows")
    return _encode(result)


def install(registry, *, verify_repair=True):
    """Install operators into a shared registry, checking repairs by default.

    Set verify_repair=False only when accepting these versioned derivatives as
    trusted evaluator code. That avoids executing the reference on every repair;
    independent cold audits remain available with Runtime.cold.
    """
    for name, transform, param in (("project", _project_row, "fields"),
                                  ("map", _map_row, "fields"),
                                  ("filter", _filtered_row, "predicate")):
        evaluate, repair = _linear_functions(transform, param)
        registry.register(PREFIX + name, VERSION, evaluate, repair=repair,
                          verify_repair=verify_repair)
    for name, function in (("union", _union), ("join", _join), ("group", _group),
                           ("distinct", _distinct), ("anti", _anti), ("arrange", _arrange)):
        registry.register(PREFIX + name, VERSION, function, repair=function,
                          verify_repair=verify_repair)
    registry.register(PREFIX + "take", VERSION, _take)
    return registry


def definition(operation, **params):
    require(operation in {"project", "map", "filter", "union", "join", "group",
                          "distinct", "anti", "arrange", "take"}, "unknown relation operator")
    return Definition(PREFIX + operation, VERSION, params)


def topk_definitions(node, source, *, order, limit=None, limit_key=None):
    """Lower top-k to a retained arrangement plus ordinary selected-bag view."""
    require(type(node) is str and node and type(source) is str and source,
            "node and source ids required")
    require((limit is None) != (limit_key is None), "supply one limit or limit_key")
    arranged = node + "/~arrangement"
    choice = {"limit_key": limit_key} if limit_key is not None else {"limit": limit}
    return {arranged: definition("arrange", source=source, order=order),
            node: definition("take", source=arranged, **choice)}


def work_example():
    """Execute one sparse change and an independently cold materialization."""
    from incremental_runtime import Registry, Runtime
    documents = [{"project": 0, "id": i, "score": i} for i in range(32)]
    labels = [{"project": 0, "id": i} for i in range(24)]
    definitions = {
        "context": definition("join", left="documents", right="labels",
                              left_on=["project"], right_on=["project"]),
        "summary": definition("group", source="context", keys={}, sums={"score": ["left", "score"]})}
    definitions.update(topk_definitions("selected", "documents",
        order=[{"field": "score", "direction": "desc"}], limit=3))
    rt = Runtime({"documents": bag(documents), "labels": bag(labels)}, definitions,
                 install(Registry(), verify_repair=False), scope="relation-work-example")
    rt.demand("summary"); rt.demand("selected")
    rt.reset_stats()
    rt.update({"documents": bag(documents + [{"project": 0, "id": 99, "score": 100}])})
    result, selection = rt.demand("summary"), rt.demand("selected")
    cold = rt.cold_runtime()
    cold_result, cold_selection = cold.demand("summary"), cold.demand("selected")
    require(result.to_record() == cold_result.to_record() and
            selection.to_record() == cold_selection.to_record(), "cold audit failed")
    return {"schema": "prlm.relation-work-example.v1", "source_rows_before": [32, 24],
            "change": "insert one left row", "exact_current_receipts_equal_cold": True,
            "incremental": rt.stats, "cold": cold.stats,
            "summary": result.value, "selection": selection.value,
            "scope": "operator work counts; parsing/copying/index/snapshot costs remain",
            "repair_mode": "trusted versioned derivatives with this independent cold audit"}


if __name__ == "__main__":
    print(json.dumps(work_example(), sort_keys=True, indent=2))
