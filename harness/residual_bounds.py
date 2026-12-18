"""Exact rational interval programs for finite residual search.

Programs contain ``metrics`` (named numeric expressions) and ``constraints``
(predicates). Numeric expressions are lit, var, read, at, add, sub, neg, mul,
min, max, and if; predicates are bool, le, lt, eq, and, or, and not. add/mul/
min/max/and/or take at least two operands. ``at`` selects one expression per
factor option, using its option index, and refines that factor in each branch.

Bounds enclose every assignment in a nonempty half-open index box. Repeated
variables can lose correlation; an enclosure is not an attainable value claim.
A missing or null source is unknown. Sources may instead supply an exact
rational or {"range": [lower, upper]}; declared ranges are premises, not a
claim about an external world. Comparisons use three-valued truth. Known
branches and false constraints short-circuit without reading unused sources.

The supplied read callback must track both values and absence at one coherent
cut. An adapter to Runtime.Reader should test exists before get: catching a
failed tracked get does not make that failed dependency publishable. No
arbitrary bound callbacks are admitted by this expression interpreter.
"""
from __future__ import annotations

import json
from fractions import Fraction

from incremental_policy import encoded, rational
from incremental_runtime import canonical


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json_copy(value):
    try:
        return json.loads(canonical(value))
    except (ValueError, TypeError, RecursionError) as error:
        raise ValueError("finite exact JSON value required") from error


def _name(value):
    _require(type(value) is str and bool(value), "nonempty string name required")
    return value


def _factors(factors):
    _require(type(factors) is dict, "finite factor mapping required")
    result = _json_copy(factors)
    for name, options in result.items():
        _name(name)
        _require(type(options) is list and bool(options), "factor options must be a nonempty JSON list")
    return result


def _box(box, factors):
    _require(type(box) is dict and set(box) == set(factors), "box must name every factor exactly once")
    result = _json_copy(box)
    for name, interval in result.items():
        _require(type(interval) is list and len(interval) == 2
                 and all(type(v) is int for v in interval), "box endpoints must be exact integer indices")
        lo, hi = interval
        _require(0 <= lo < hi <= len(factors[name]), "box must be nonempty and inside its factor domain")
    return result


def _node(node):
    _require(type(node) is list and bool(node) and type(node[0]) is str,
             "expression must be a nonempty operator list")
    return node[0]


def _numeric(node, factors):
    op = _node(node)
    if op == "lit":
        _require(len(node) == 2, "lit requires one exact rational")
        rational(node[1])
    elif op == "var":
        _require(len(node) == 2, "var requires one factor")
        name = _name(node[1])
        _require(name in factors, "unknown numeric factor")
        for option in factors[name]:
            rational(option)
    elif op == "read":
        _require(len(node) == 2, "read requires one source key")
        _name(node[1])
    elif op == "at":
        _require(len(node) == 3, "at requires a factor and per-option expressions")
        name = _name(node[1])
        _require(name in factors, "unknown indexed factor")
        _require(type(node[2]) is list and len(node[2]) == len(factors[name]),
                 "at requires exactly one expression per factor option")
        for child in node[2]:
            _numeric(child, factors)
    elif op in ("add", "mul", "min", "max"):
        _require(len(node) >= 3, op + " requires at least two operands")
        for child in node[1:]:
            _numeric(child, factors)
    elif op in ("sub", "neg"):
        _require(len(node) == (3 if op == "sub" else 2), "invalid " + op + " arity")
        for child in node[1:]:
            _numeric(child, factors)
    elif op == "if":
        _require(len(node) == 4, "if requires a predicate and two numeric branches")
        _predicate(node[1], factors)
        _numeric(node[2], factors)
        _numeric(node[3], factors)
    else:
        raise ValueError("unsupported numeric operator: " + op)


def _predicate(node, factors):
    op = _node(node)
    if op == "bool":
        _require(len(node) == 2 and (node[1] is None or type(node[1]) is bool),
                 "bool requires true, false, or null")
    elif op in ("le", "lt", "eq"):
        _require(len(node) == 3, op + " requires two numeric expressions")
        _numeric(node[1], factors)
        _numeric(node[2], factors)
    elif op in ("and", "or"):
        _require(len(node) >= 3, op + " requires at least two predicates")
        for child in node[1:]:
            _predicate(child, factors)
    elif op == "not":
        _require(len(node) == 2, "not requires one predicate")
        _predicate(node[1], factors)
    else:
        raise ValueError("unsupported predicate operator: " + op)


def validate_program(program, factors):
    """Return a defensive validated program; validate even unreachable ASTs."""
    factors = _factors(factors)
    _require(type(program) is dict and set(program) == {"metrics", "constraints"},
             "program requires exactly metrics and constraints")
    result = _json_copy(program)
    _require(type(result["metrics"]) is dict and bool(result["metrics"]), "nonempty named metric expressions required")
    _require(type(result["constraints"]) is list, "constraint predicate list required")
    try:
        for name, expression in result["metrics"].items():
            _name(name)
            _numeric(expression, factors)
        for predicate in result["constraints"]:
            _predicate(predicate, factors)
    except RecursionError as error:
        raise ValueError("expression nesting exceeds the interpreter limit") from error
    return result


def _hull(intervals):
    if any(interval is None for interval in intervals):
        return None
    return min(interval[0] for interval in intervals), max(interval[1] for interval in intervals)


def _source(value):
    value = _json_copy(value)
    if value is None:
        return None
    if type(value) is dict:
        _require(set(value) == {"range"} and type(value["range"]) is list and len(value["range"]) == 2,
                 "numeric source object requires exactly range:[lower,upper]")
        lo, hi = map(rational, value["range"])
        _require(lo <= hi, "source range is inverted")
        return lo, hi
    point = rational(value)
    return point, point


class _Interpreter:
    def __init__(self, factors, read):
        self.factors, self.read, self.sources = factors, read, {}

    def number(self, node, box):
        op = node[0]
        if op == "lit":
            point = rational(node[1])
            return point, point
        if op == "var":
            lo, hi = box[node[1]]
            points = [rational(option) for option in self.factors[node[1]][lo:hi]]
            return min(points), max(points)
        if op == "read":
            key = node[1]
            if key not in self.sources:
                try:
                    value = self.read(key)
                except KeyError:
                    self.sources[key] = None
                else:
                    self.sources[key] = _source(value)
            return self.sources[key]
        if op == "at":
            name = node[1]
            lo, hi = box[name]
            intervals = []
            for index in range(lo, hi):
                refined = dict(box, **{name: [index, index + 1]})
                intervals.append(self.number(node[2][index], refined))
            return _hull(intervals)
        if op == "if":
            condition = self.predicate(node[1], box)
            if condition is True:
                return self.number(node[2], box)
            if condition is False:
                return self.number(node[3], box)
            return _hull([self.number(node[2], box), self.number(node[3], box)])
        args = [self.number(child, box) for child in node[1:]]
        if any(arg is None for arg in args):
            return None
        if op == "add":
            return sum((a[0] for a in args), Fraction(0)), sum((a[1] for a in args), Fraction(0))
        if op == "sub":
            return args[0][0] - args[1][1], args[0][1] - args[1][0]
        if op == "neg":
            return -args[0][1], -args[0][0]
        if op == "mul":
            result = args[0]
            for interval in args[1:]:
                products = [a * b for a in result for b in interval]
                result = min(products), max(products)
            return result
        if op == "min":
            return min(a[0] for a in args), min(a[1] for a in args)
        if op == "max":
            return max(a[0] for a in args), max(a[1] for a in args)
        raise AssertionError("unvalidated numeric operator")

    def predicate(self, node, box):
        op = node[0]
        if op == "bool":
            return node[1]
        if op == "not":
            value = self.predicate(node[1], box)
            return None if value is None else not value
        if op in ("and", "or"):
            unknown = False
            for child in node[1:]:
                value = self.predicate(child, box)
                if value is (False if op == "and" else True):
                    return value
                unknown |= value is None
            return None if unknown else op == "and"
        left, right = self.number(node[1], box), self.number(node[2], box)
        if left is None or right is None:
            return None
        if op == "le":
            return True if left[1] <= right[0] else False if left[0] > right[1] else None
        if op == "lt":
            return True if left[1] < right[0] else False if left[0] >= right[1] else None
        if op == "eq":
            if left[0] == left[1] == right[0] == right[1]:
                return True
            return False if left[1] < right[0] or right[1] < left[0] else None
        raise AssertionError("unvalidated predicate operator")


def bound_program(program, factors, box, read):
    """Enclose a nonempty factor box; None is unknown, never an implicit zero."""
    factors = _factors(factors)
    program = validate_program(program, factors)
    box = _box(box, factors)
    _require(callable(read), "tracked source reader required")
    interpreter = _Interpreter(factors, read)
    feasible = True
    for predicate in program["constraints"]:
        truth = interpreter.predicate(predicate, box)
        if truth is False:
            return {"feasible": False, "metrics": {name: None for name in sorted(program["metrics"])}}
        if truth is None:
            feasible = None
    metrics = {}
    for name, expression in sorted(program["metrics"].items()):
        interval = interpreter.number(expression, box)
        metrics[name] = None if interval is None else {"lower": encoded(interval[0]), "upper": encoded(interval[1])}
    return {"feasible": feasible, "metrics": metrics}


def point_outcome(program, factors, box, read):
    """Evaluate a singleton index box into the existing qualified-outcome shape.

    This API deliberately does not guess whether lists denote option values or
    index intervals. Explicit uncertain sources can keep a singleton box unknown.
    """
    checked = _box(box, _factors(factors))
    _require(all(hi == lo + 1 for lo, hi in checked.values()), "point_outcome requires a singleton box")
    result = bound_program(program, factors, checked, read)
    if result["feasible"] is False:
        return {"status": "ineligible", "metrics": {}, "reasons": ["constraint-false"]}
    metrics, reasons = {}, []
    if result["feasible"] is None:
        reasons.append("constraint-unknown")
    for name, interval in result["metrics"].items():
        if interval is not None and rational(interval["lower"]) == rational(interval["upper"]):
            metrics[name] = interval["lower"]
        else:
            reasons.append("metric-not-exact:" + name)
    return {"status": "unknown" if reasons else "eligible", "metrics": metrics, "reasons": reasons}
