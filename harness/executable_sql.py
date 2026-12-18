"""Bounded typed SQL face for the existing exact positive-bag graph.

No SQL engine, database connection, dynamic evaluation, or oracle is used.
The application declares non-null flat schemas; Work observes and guards them.
Only the stated subset is supported. Names are case-sensitive, keywords are not.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

import executable_relations as G
import incremental_runtime as R

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FRONTEND = "prlm.relations.sql.v1"
TYPES = {"integer": int, "text": str, "bool": bool}
IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]{0,127}\Z")
WORDS = frozenset("select distinct from as join on where and or not true false order by asc desc limit union all".split())
LEX = re.compile(r"\s+|[A-Za-z_][A-Za-z_0-9]*|[0-9]+|'(?:[^'\r\n]|'')*'|<=|>=|<>|!=|[.,()*+<>=;-]")
MAX_BYTES = 32768
MAX_TOKENS = 4096
MAX_DEPTH = 32


def require(condition, message):
    if not condition:
        raise R.ContractError("SQL frontend: " + message)


def name(value):
    require(type(value) is str and IDENT.fullmatch(value) is not None
            and value.lower() not in WORDS, "invalid or reserved identifier")
    return value


def schema(value, inputs):
    require(type(value) is dict and set(value) == set(inputs)
            and 0 < len(value) <= G.MAX_FIELDS, "schemas must cover exactly the declared inputs")
    for relation, fields in value.items():
        name(relation)
        require(type(fields) is dict and 0 < len(fields) <= G.MAX_FIELDS, "nonempty bounded flat row schema")
        for field, kind in fields.items():
            name(field)
            require(type(kind) is str and kind in TYPES, "unsupported field type")
    return R.clone(value)


def conforms(value, fields):
    if type(value) is not list or len(value) > G.MAX_ROWS:
        return False
    for entry in value:
        if (type(entry) is not dict or set(entry) != {"row", "weight"}
                or type(entry["weight"]) is not int or entry["weight"] <= 0
                or type(entry["row"]) is not dict or set(entry["row"]) != set(fields)):
            return False
        if any(type(entry["row"][key]) is not TYPES[kind] for key, kind in fields.items()):
            return False
    return True


def guide(schemas):
    return {
        "frontend": FRONTEND, "schemas": R.clone(schemas),
        "format": 'One JSON object {"sql":{"output_name":"SELECT ..."}}; exactly the requested output names.',
        "syntax": "SELECT [DISTINCT] expression [AS name], ... FROM relation [AS alias] "
                  "[JOIN relation [AS alias] ON alias.field = alias.field [AND ...]] "
                  "[WHERE boolean_expression] [ORDER BY output_name [ASC|DESC], ... LIMIT integer] "
                  "[UNION ALL SELECT ...]. A field without AS retains its field name. "
                  "Use explicit AS for computed fields. No wildcard, NULL, coercions, aggregation, "
                  "comments, subqueries, or external functions. ORDER BY requires LIMIT; "
                  "ties use the canonical output row. Identifiers are case-sensitive.",
        "expressions": "Fields (qualified if ambiguous), integer literals, single-quoted text "
                       "(double the quote to escape), TRUE/FALSE, + - *, = <> != < <= > >= "
                       "(ordering comparisons are integer only), AND OR NOT, parentheses. "
                       "Equality and joins require equal field types. Preserve positive bag weights.",
        "example": {"sql": {"result": "SELECT r.id, r.amount * 2 AS doubled FROM rows AS r WHERE r.amount > 0"}},
    }


def tokenize(source):
    require(type(source) is str and 0 < len(source.encode()) <= MAX_BYTES, "bounded nonempty query required")
    tokens, offset = [], 0
    while offset < len(source):
        match = LEX.match(source, offset)
        require(match is not None, "unrecognized token at offset " + str(offset))
        token = match.group()
        offset = match.end()
        if not token.isspace():
            tokens.append(token)
            require(len(tokens) <= MAX_TOKENS, "token budget exceeded")
    return tokens


class Parser:
    def __init__(self, source, schemas, nodes):
        self.tokens = tokenize(source)
        self.pos = 0
        self.schemas, self.nodes = schemas, nodes

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else ""

    def take(self, token):
        if self.peek().lower() == token:
            self.pos += 1
            return True
        return False

    def expect(self, token):
        require(self.take(token), "expected " + token + " at token " + str(self.pos))

    def identifier(self):
        result = name(self.peek())
        self.pos += 1
        return result

    def emit(self, op, **params):
        require(len(self.nodes) < G.MAX_NODES, "graph node budget exceeded")
        key = "n" + str(len(self.nodes))
        self.nodes[key] = {"op": op, **params}
        return {"node": key}

    def field(self):
        first = self.identifier()
        return ("field", first, self.identifier()) if self.take(".") else ("field", None, first)

    def expression(self, minimum=0, depth=0):
        require(depth <= MAX_DEPTH, "expression depth exceeded")
        token = self.peek()
        if self.take("("):
            value = self.expression(0, depth + 1)
            self.expect(")")
        elif self.take("not"):
            value = ("op", "not", self.expression(3, depth + 1))
        elif self.take("-"):
            value = ("op", "sub", ("literal", 0), self.expression(6, depth + 1))
        elif self.take("true"):
            value = ("literal", True)
        elif self.take("false"):
            value = ("literal", False)
        elif token.startswith("'"):
            self.pos += 1
            value = ("literal", token[1:-1].replace("''", "'"))
        elif token.isascii() and token.isdigit():
            self.pos += 1
            require(len(token) <= 128, "integer literal too long")
            value = ("literal", int(token))
        else:
            value = self.field()
        operators = {"or": (1, "or"), "and": (2, "and"),
                     "=": (3, "eq"), "<>": (3, "ne"), "!=": (3, "ne"),
                     "<": (3, "lt"), "<=": (3, "le"), ">": (3, "gt"), ">=": (3, "ge"),
                     "+": (4, "add"), "-": (4, "sub"), "*": (5, "mul")}
        while self.peek().lower() in operators:
            priority, op = operators[self.peek().lower()]
            if priority < minimum:
                break
            self.pos += 1
            value = ("op", op, value, self.expression(priority + 1, depth + 1))
        return value

    def relation(self):
        relation = self.identifier()
        require(relation in self.schemas, "undeclared input " + relation)
        alias = self.identifier() if self.take("as") else relation
        return {"input": relation}, alias, self.schemas[relation]

    @staticmethod
    def resolve(field, scope):
        _, alias, key = field
        choices = [a for a, (_, fields) in scope.items()
                   if (alias is None or a == alias) and key in fields]
        require(len(choices) == 1, "unknown or ambiguous field " + (alias + "." if alias else "") + key)
        owner = choices[0]
        prefix, fields = scope[owner]
        return owner, prefix + [key], fields[key]

    def typed(self, expression, scope, depth=0):
        require(depth <= MAX_DEPTH, "expression depth exceeded")
        if expression[0] == "field":
            _, path, kind = self.resolve(expression, scope)
            return {"field": path}, kind
        if expression[0] == "literal":
            value = expression[1]
            return {"literal": value}, next(k for k, t in TYPES.items() if type(value) is t)
        op = expression[1]
        values = [self.typed(x, scope, depth + 1) for x in expression[2:]]
        kinds = [x[1] for x in values]
        if op in ("eq", "ne"):
            require(kinds[0] == kinds[1], "equality requires identical types")
            result = "bool"
        elif op in ("and", "or", "not"):
            require(all(k == "bool" for k in kinds), "logical operations require bool")
            result = "bool"
        else:
            require(all(k == "integer" for k in kinds), "arithmetic and ordered comparisons require integer")
            result = "integer" if op in ("add", "sub", "mul") else "bool"
        return {"op": op, "args": [x[0] for x in values]}, result

    def select(self):
        self.expect("select")
        distinct = self.take("distinct")
        projections = {}
        while True:
            expr = self.expression()
            key = self.identifier() if self.take("as") else (expr[2] if expr[0] == "field" else None)
            require(key is not None and key not in projections, "computed and duplicate outputs require distinct AS names")
            projections[key] = expr
            require(len(projections) <= G.MAX_FIELDS, "projection width exceeded")
            if not self.take(","):
                break
        self.expect("from")
        current, alias, fields = self.relation()
        scope = {alias: ([], fields)}
        while self.take("join"):
            right, alias, fields = self.relation()
            require(alias not in scope, "duplicate relation alias " + alias)
            expanded = {**scope, alias: ([], fields)}
            left_on, right_on = [], []
            self.expect("on")
            while True:
                a = self.resolve(self.field(), expanded)
                self.expect("=")
                b = self.resolve(self.field(), expanded)
                require((a[0] == alias) != (b[0] == alias) and a[2] == b[2],
                        "join requires same-type equality between old and new relations")
                if a[0] == alias:
                    a, b = b, a
                left_on.append(a[1])
                right_on.append(b[1])
                require(len(left_on) <= G.MAX_FIELDS, "join key width exceeded")
                if not self.take("and"):
                    break
            current = self.emit("join", left=current, right=right, left_on=left_on, right_on=right_on)
            scope = {a: (["left"] + prefix, f) for a, (prefix, f) in scope.items()}
            scope[alias] = (["right"], fields)
        if self.take("where"):
            predicate, kind = self.typed(self.expression(), scope)
            require(kind == "bool", "WHERE requires bool")
            current = self.emit("filter", source=current, predicate=predicate)
        typed = {key: self.typed(expr, scope) for key, expr in projections.items()}
        current = self.emit("map", source=current, fields={key: x[0] for key, x in typed.items()})
        result = {key: x[1] for key, x in typed.items()}
        if distinct:
            current = self.emit("distinct", source=current)
        if self.take("order"):
            self.expect("by")
            order = []
            while True:
                field = self.identifier()
                require(result.get(field) in ("integer", "text"), "ORDER BY requires projected integer or text")
                direction = "desc" if self.take("desc") else "asc"
                if direction == "asc":
                    self.take("asc")
                require(field not in [item["field"] for item in order], "duplicate ORDER BY field")
                order.append({"field": field, "direction": direction})
                if not self.take(","):
                    break
            self.expect("limit")
            token = self.peek()
            require(token.isascii() and token.isdigit() and len(token) <= 8, "bounded literal LIMIT required")
            self.pos += 1
            current = self.emit("arrange", source=current, order=order)
            current = self.emit("take", source=current, limit=int(token))
        return current, result

    def query(self):
        ref, fields = self.select()
        while self.take("union"):
            self.expect("all")
            other, shape = self.select()
            require(fields == shape, "UNION ALL requires identical named output types")
            ref = self.emit("union", sources=[ref, other])
        self.take(";")
        require(self.pos == len(self.tokens), "unsupported trailing syntax at token " + str(self.pos))
        return ref


def compile_queries(queries, schemas, outputs):
    require(type(queries) is dict and set(queries) == set(outputs)
            and 0 < len(queries) <= G.MAX_FIELDS, "exact requested output queries required")
    nodes = {}
    metrics = {key: Parser(queries[key], schemas, nodes).query() for key in sorted(queries)}
    return G.validated_program({"kind": "relations", "nodes": nodes, "metrics": metrics}, schemas, outputs)
