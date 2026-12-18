"""Checked structural specialization of residual expressions into scoped factors.

This module compiles expressions, not observed metric tables.  Additive terms
are packed by their syntactic variable scope and evaluated as ordinary tracked
Runtime definitions.  Products, choices, minima, maxima and conditionals remain
exact local expressions; no independence is inferred inside such a term.

Global predicates are evaluated over additive accumulator channels.  Their
finite Cartesian assignment space is never materialized as a constraint table.
Negations are pushed to comparisons, equality channels are protected from
dominance, and query bounds participate in the same compilation.  The existing
factor engine owns joins, separator projection, pruning and continuation.

The row limits are structural admission limits.  Exceeding one requests the
residual fallback; it never truncates a factor while claiming an exact domain.
Unknown source values produce explicitly unknown rows.  They are not zero
contributions or evidence of infeasibility.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import itertools
import math
from pathlib import Path

import incremental_policy as P
import incremental_runtime as R
import residual_bounds as B


SCHEMA = "prlm.residual-factor-plan.v2"
TABLE_OP = "prlm.residual-factor-table"
SOURCE_GUARD_OP = "prlm.residual-factor-source-guard"
VERSION = "2"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
BOUNDS_SHA256 = hashlib.sha256(Path(B.__file__).read_bytes()).hexdigest()


def _require(value, message):
    if not value:
        raise ValueError(message)


def _pin():
    return {"table_op": TABLE_OP, "source_guard_op": SOURCE_GUARD_OP, "version": VERSION,
            "compiler_sha256": SOURCE_SHA256,
            "bounds_interpreter_sha256": BOUNDS_SHA256}


def _limit(value):
    _require(value is None or type(value) is int and value >= 0,
             "structural row limits must be nonnegative integers or null")
    return value


def _sum(terms):
    if not terms:
        return ["lit", 0]
    return terms[0] if len(terms) == 1 else ["add", *terms]


def _signed(node, sign):
    if node[0] == "lit":
        return ["lit", P.encoded(sign * P.rational(node[1]))]
    return R.clone(node) if sign == 1 else ["neg", R.clone(node)]


def _terms(node, sign=1):
    """Only the declared additive syntax is decomposed; no algebraic guessing."""
    op = node[0]
    if op == "add":
        return [term for child in node[1:] for term in _terms(child, sign)]
    if op == "sub":
        return _terms(node[1], sign) + _terms(node[2], -sign)
    if op == "neg":
        return _terms(node[1], -sign)
    return [_signed(node, sign)]


def _constants(terms):
    constant = sum((P.rational(term[1]) for term in terms if term[0] == "lit"), Fraction(0))
    return [term for term in terms if term[0] != "lit"], constant


def _scope(node):
    op = node[0]
    if op in ("lit", "read", "bool"):
        return set()
    if op == "var":
        return {node[1]}
    if op == "at":
        return {node[1]} | set().union(*(_scope(child) for child in node[2]))
    return set().union(*(_scope(child) for child in node[1:]))


def _nnf(node, negate=False):
    op = node[0]
    if op == "bool":
        value = node[1]
        return ["bool", None if value is None else (not value if negate else value)]
    if op == "not":
        return _nnf(node[1], not negate)
    if op in ("and", "or"):
        target = ("or" if op == "and" else "and") if negate else op
        return [target, *(_nnf(child, negate) for child in node[1:])]
    if not negate:
        return R.clone(node)
    if op == "le":
        return ["lt", R.clone(node[2]), R.clone(node[1])]
    if op == "lt":
        return ["le", R.clone(node[2]), R.clone(node[1])]
    _require(op == "eq", "unvalidated predicate in normalization")
    return ["or", ["lt", R.clone(node[1]), R.clone(node[2])],
            ["lt", R.clone(node[2]), R.clone(node[1])]]


def _conjunction(predicates):
    if not predicates:
        return ["bool", True]
    return predicates[0] if len(predicates) == 1 else ["and", *predicates]


@dataclass(frozen=True)
class Plan:
    """A defensive serializable plan; consumers verify it before interpretation."""
    _record: dict

    def __post_init__(self):
        object.__setattr__(self, "_record", R.clone(self._record))

    def to_record(self):
        return R.clone(self._record)

    @classmethod
    def from_record(cls, record):
        record = record.to_record() if isinstance(record, cls) else R.clone(record)
        _require(type(record) is dict and record.get("schema") == SCHEMA,
                 "exact residual factor plan required")
        _require(record.get("interpreter") == _pin(), "residual factor compiler pin changed")
        original, limits = record.get("original"), record.get("limits")
        _require(type(original) is dict and set(original) == {"program", "factors", "metrics", "bounds"},
                 "complete original expression problem required")
        _require(type(limits) is dict and set(limits) == {"max_factor_rows", "max_total_rows"},
                 "exact structural row limits required")
        expected = compile_program(original["program"], original["factors"], original["metrics"],
                                   bounds=original["bounds"], **limits)
        _require(R.canonical(record) == R.canonical(expected.to_record()),
                 "factor plan differs from checked expression compilation")
        return expected

    @property
    def specialized(self): return self._record["status"] == "specialized"
    @property
    def fallback_reason(self): return self._record["fallback_reason"]
    @property
    def variables(self): return R.clone(self._record["variables"])
    @property
    def metrics(self): return R.clone(self._record["metrics"])
    @property
    def public_metrics(self): return R.clone(self._record["public_metrics"])
    @property
    def protected_channels(self): return R.clone(self._record["protected_channels"])
    @property
    def factors(self): return R.clone(self._record["factors"])
    @property
    def factor_order(self):
        return sorted(self._record["factors"],
                      key=lambda name: (self._record["factors"][name]["scope"], name))
    @property
    def predicate(self): return R.clone(self._record["predicate"])
    @property
    def root_predicate(self): return self.predicate
    @property
    def estimated_rows(self): return R.clone(self._record["estimated_rows"])
    @property
    def plan_sha256(self): return self._record["plan_sha256"]
    @property
    def observer(self):
        return {"public": sorted(self._record["public_metrics"]),
                "protected": sorted(self._record["protected_channels"])}

    def decode_assignment(self, assignment):
        """Decode after this plan was produced by compile_program/from_record.

        Interpretation boundaries verify the plan once.  Mapping every retained
        row must not recompile the complete expression program for each witness.
        """
        indices = _assignment_indices(self, assignment)
        return {name: R.clone(self._record["original"]["factors"][name][index])
                for name, index in indices.items()}

    def candidate_id(self, assignment):
        indices = _assignment_indices(self, assignment)
        ordinal, total = 0, 1
        for name, index in indices.items():
            width = len(self._record["variables"][name])
            ordinal = ordinal * width + index
            total *= width
        return "c" + str(ordinal).zfill(len(str(total - 1)))


def compile_program(program, factors, metrics, *, bounds=None,
                    max_factor_rows=4096, max_total_rows=65536):
    """Compile without reading evidence or enumerating any factor assignments.

    Arbitrary JSON options are represented by padded original-index labels.
    A comparison is a sum of scoped terms compared with an exact threshold.
    Identical minimized public expressions can serve directly as inequality
    channels; this preserves the existing three-coordinate HF factorization.
    Equality uses a separate protected channel even when it matches a metric.
    """
    factors = B._factors(factors)
    for options in factors.values():
        _require(len({R.canonical(value) for value in options}) == len(options),
                 "duplicate original factor option")
    program = B.validate_program(program, factors)
    _require(type(metrics) is dict and bool(metrics) and set(metrics) == set(program["metrics"]),
             "metric directions must name exactly the program metrics")
    _require(all(direction in ("min", "max") for direction in metrics.values()),
             "metric directions must be min or max")
    metrics = {name: metrics[name] for name in sorted(metrics)}
    bounds = P.bounds_record(bounds, metrics)
    limits = {"max_factor_rows": _limit(max_factor_rows), "max_total_rows": _limit(max_total_rows)}
    variables = {}
    for name, options in sorted(factors.items()):
        width = len(str(len(options) - 1))
        variables[name] = ["i" + str(index).zfill(width) for index in range(len(options))]

    packed = {}
    expanded_metrics = dict(metrics)
    protected = set()
    channel_by_expression = {}
    public_aliases = {}

    def pack(name, terms):
        for term in terms:
            scope = tuple(sorted(_scope(term)))
            packed.setdefault(scope, {}).setdefault(name, []).append(term)

    for name, expression in sorted(program["metrics"].items()):
        terms = _terms(expression)
        pack(name, terms)
        nonconstant, constant = _constants(terms)
        if metrics[name] == "min" and nonconstant:
            public_aliases.setdefault(R.canonical(nonconstant), (name, constant))

    def lift(node):
        op = node[0]
        if op == "bool":
            return R.clone(node)
        if op in ("and", "or"):
            return [op, *(lift(child) for child in node[1:])]
        terms, constant = _constants(_terms(node[1]) + _terms(node[2], -1))
        if not terms:
            return [op, ["lit", P.encoded(constant)], ["lit", 0]]
        identity = R.canonical(terms)
        if op != "eq" and identity in public_aliases:
            name, offset = public_aliases[identity]
            return [op, ["read", name], ["lit", P.encoded(offset - constant)]]
        if identity not in channel_by_expression:
            name = "__constraint_" + str(len(channel_by_expression)).zfill(4)
            while name in expanded_metrics:
                name += "_"
            channel_by_expression[identity] = name
            expanded_metrics[name] = "min"
            pack(name, terms)
        name = channel_by_expression[identity]
        if op == "eq":
            protected.add(name)
        return [op, ["read", name], ["lit", P.encoded(-constant)]]

    predicates = list(program["constraints"])
    for name, endpoints in sorted(bounds.items()):
        expression = program["metrics"][name]
        if "lower" in endpoints:
            predicates.append(["le", ["lit", endpoints["lower"]], expression])
        if "upper" in endpoints:
            predicates.append(["le", expression, ["lit", endpoints["upper"]]])
    predicate = _conjunction([lift(_nnf(node)) for node in predicates])

    compiled, row_counts = {}, {}
    for scope, channels in sorted(packed.items()):
        name = "scope-" + P.digest(list(scope))
        _require(name not in compiled, "factor scope identity collision")
        compiled[name] = {"scope": list(scope),
                          "expressions": {metric: _sum(terms) for metric, terms in sorted(channels.items())}}
        row_counts[name] = math.prod(len(factors[var]) for var in scope)
    total = sum(row_counts.values())
    largest = max(row_counts.values(), default=0)
    fallback = None
    if max_factor_rows is not None and largest > max_factor_rows:
        fallback = "local factor requires " + str(largest) + " rows, exceeding max_factor_rows=" + str(max_factor_rows)
    elif max_total_rows is not None and total > max_total_rows:
        fallback = "local factors require " + str(total) + " rows, exceeding max_total_rows=" + str(max_total_rows)
    record = {"schema": SCHEMA, "interpreter": _pin(),
              "status": "specialized" if fallback is None else "fallback", "fallback_reason": fallback,
              "original": {"program": program, "factors": factors, "metrics": metrics, "bounds": bounds},
              "limits": limits, "variables": variables,
              "metrics": dict(sorted(expanded_metrics.items())), "public_metrics": metrics,
              "protected_channels": sorted(protected), "predicate": predicate,
              "factors": compiled,
              "estimated_rows": {"factor_rows": row_counts, "total_rows": total,
                                 "largest_factor_rows": largest,
                                 "domain_assignments": math.prod(len(options) for options in factors.values())}}
    record["plan_sha256"] = P.digest(record)
    return Plan(record)


def verify_plan(plan):
    checked = Plan.from_record(plan)
    return {"verified": True, "plan_sha256": checked.plan_sha256,
            "specialized": checked.specialized}


def materialize_table(plan, factor_id, read, *, record_work=None):
    """Interpret one checked local factor, preserving tracked dynamic reads.

    For unknown rows, omitted contribution metrics are unknown under that row's
    explicit status.  The factor engine may normalize storage with zeros, but it
    must never admit the row as eligible.  Missing coordinates in an eligible
    row are intentional zero contributions from *other* scoped factors.
    """
    plan = Plan.from_record(plan)
    _require(plan.specialized, "factor materialization requires specialization; " + str(plan.fallback_reason))
    _require(type(factor_id) is str and factor_id in plan._record["factors"], "unknown compiled factor")
    _require(callable(read), "tracked numeric source reader required")
    _require(record_work is None or callable(record_work), "work recorder must be callable")
    local = plan._record["factors"][factor_id]
    scope = local["scope"]
    factors = {name: plan._record["original"]["factors"][name] for name in scope}
    program = {"metrics": local["expressions"], "constraints": []}
    sources, absent = {}, set()

    def shared_read(key):
        if key in absent:
            raise KeyError(key)
        if key not in sources:
            try:
                sources[key] = R.clone(read(key))
            except KeyError:
                absent.add(key)
                raise
        return R.clone(sources[key])

    rows = []
    for indices in itertools.product(*(range(len(factors[name])) for name in scope)):
        if record_work is not None:
            record_work("residual.factor_rows", 1)
        box = {name: [index, index + 1] for name, index in zip(scope, indices)}
        outcome = B.point_outcome(program, factors, box, shared_read)
        rows.append({"assignment": {name: plan._record["variables"][name][index]
                                    for name, index in zip(scope, indices)},
                     "metrics": outcome["metrics"], "status": outcome["status"], "guards": []})
    return {"scope": list(scope), "rows": rows, "default": "ineligible"}


def table_definition(plan_key, factor_id):
    P.label(plan_key)
    P.label(factor_id)
    return R.Definition(TABLE_OP, VERSION, {"plan_key": plan_key, "factor_id": factor_id})


def source_guard_definition(plan_key):
    """Track the total-source premise required before eager constraint lifting."""
    return R.Definition(SOURCE_GUARD_OP, VERSION, {"plan_key": P.label(plan_key)})


def _static_reads(node):
    if type(node) is not list:
        return set()
    if len(node) == 2 and node[0] == "read":
        return {node[1]}
    return set().union(*(_static_reads(child) for child in node))


def _contains_unknown_boolean(node):
    if type(node) is not list:
        return False
    return node == ["bool", None] or any(_contains_unknown_boolean(child) for child in node)


def _partial_predicate_number(node):
    """Root Kleene predicates are supported; uncertain numeric hulls need care.

    A numeric conditional with an explicitly unknown guard can produce a range
    even when all external sources are exact. Lifting that range into an exact
    accumulator would lose predicates that nevertheless resolve to true/false.
    """
    if node[0] in ("le", "lt", "eq"):
        return any(_contains_unknown_boolean(child) for child in node[1:])
    if node[0] == "bool":
        return False
    return any(_partial_predicate_number(child) for child in node[1:])


def evaluate_source_guard(reader, parameters):
    """Qualify eager channels without evaluating speculative source programs.

    Original constraints short-circuit and can suppress metric evaluation.
    Their lifted channels are safe to evaluate eagerly only when every possible
    source read is an exact numeric base fact. A failed qualification chooses
    the original residual interpreter; it is not an unknown scientific result
    and does not classify any original candidate as infeasible.

    Reader.keys observes base-fact membership. Exact-name prefix queries avoid
    depending on unrelated input names. Checking all required names before get
    ensures that a skipped computed source is never invoked here.
    Only errors parsing completed numeric fact observations are caught.
    """
    _require(type(parameters) is dict and set(parameters) == {"plan_key"},
             "exact compiled source guard parameters required")
    plan_key = P.label(parameters["plan_key"])
    plan = Plan.from_record(reader.get(plan_key))
    program = plan._record["original"]["program"]
    if not program["constraints"]:
        return {"qualified": True, "reason": None}
    if (any(_contains_unknown_boolean(expression) for expression in program["metrics"].values())
            or any(_partial_predicate_number(predicate) for predicate in program["constraints"])):
        return {"qualified": False, "reason": "partial-numeric-conditional"}
    sources = set().union(*(_static_reads(node) for node in
                           [*program["metrics"].values(), *program["constraints"]]))
    if not sources:
        return {"qualified": True, "reason": None}
    missing = [name for name in sorted(sources) if name not in reader.keys(name)]
    if missing:
        return {"qualified": False, "reason": "source-not-direct-fact:" + missing[0]}
    for name in sorted(sources):
        value = reader.get(name)
        try:
            interval = B._source(value)
        except ValueError:
            return {"qualified": False, "reason": "source-invalid-numeric:" + name}
        if interval is None or interval[0] != interval[1]:
            return {"qualified": False, "reason": "source-not-exact:" + name}
    return {"qualified": True, "reason": None}


def register(registry):
    def table(reader, parameters):
        _require(type(parameters) is dict and set(parameters) == {"plan_key", "factor_id"},
                 "exact compiled table parameters required")
        P.label(parameters["plan_key"])
        P.label(parameters["factor_id"])
        plan = reader.get(parameters["plan_key"])

        def read(key):
            if not reader.exists(key):
                raise KeyError(key)
            return reader.get(key)

        reader.record_work("residual.factor_tables", 1)
        return materialize_table(plan, parameters["factor_id"], read, record_work=reader.record_work)

    registry.register(TABLE_OP, VERSION, table)
    registry.register(SOURCE_GUARD_OP, VERSION, evaluate_source_guard)
    return registry


def _assignment_indices(plan, assignment):
    _require(type(assignment) is dict and set(assignment) == set(plan._record["variables"]),
             "complete encoded original assignment required")
    result = {}
    for name, labels in plan._record["variables"].items():
        _require(type(assignment[name]) is str and assignment[name] in labels,
                 "encoded assignment escapes the original factor domain")
        result[name] = labels.index(assignment[name])
    return result


def decode_assignment(plan, assignment):
    return Plan.from_record(plan).decode_assignment(assignment)


def candidate_id(plan, assignment):
    return Plan.from_record(plan).candidate_id(assignment)


def predicate_truth(plan, totals):
    """Evaluate the compiled root predicate with the original three-valued law."""
    plan = Plan.from_record(plan)
    _require(type(totals) is dict, "summed factor metrics required")
    result = B.bound_program({"metrics": {"unit": ["lit", 0]},
                              "constraints": [plan._record["predicate"]]}, {}, {}, totals.__getitem__)
    return result["feasible"]
