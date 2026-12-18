"""Independent finite-table fixtures and arithmetic oracles for specialization.

The expected answers below use the raw scoped data, never an expression
interpreter, compiler, factor optimizer, or residual-search certificate. The
large chain/grid oracle is a separate one-column dynamic program; small grids
are also exhaustively enumerated to check that oracle itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import itertools
import math
import random


def fraction(value):
    if type(value) is int:
        return Fraction(value)
    if type(value) is Fraction:
        return value
    if type(value) is list and len(value) == 2 and all(type(x) is int for x in value):
        return Fraction(*value)
    raise ValueError("oracle requires an exact rational")


def encoded(value):
    value = fraction(value)
    return value.numerator if value.denominator == 1 else [value.numerator, value.denominator]


def sum_expression(items):
    return ["lit", 0] if not items else items[0] if len(items) == 1 else ["add", *items]


@dataclass
class Fixture:
    factors: dict
    metrics: dict
    terms: list
    facts: dict
    constraints: list

    def program(self):
        channels = set(self.metrics)
        channels.update(channel for term in self.terms for row in term["cells"].values() for channel in row)
        expressions = {}
        for channel in sorted(channels):
            terms = []
            for term in self.terms:
                if not any(channel in row for row in term["cells"].values()):
                    continue
                def build(depth, indices):
                    if depth == len(term["scope"]):
                        key = term["cells"][tuple(indices)].get(channel)
                        return ["lit", 0] if key is None else ["read", key]
                    variable = term["scope"][depth]
                    return ["at", variable, [build(depth + 1, indices + [index])
                            for index in range(len(self.factors[variable]))]]
                terms.append(build(0, []))
            expressions[channel] = sum_expression(terms)
        def convert(node):
            if node[0] == "total":
                return expressions.get(node[1], ["lit", 0])
            if node[0] == "source":
                return ["read", node[1]]
            if node[0] in ("lit", "bool"):
                return node
            return [node[0], *[convert(child) for child in node[1:]]]
        return {"metrics": {name: expressions[name] for name in self.metrics},
                "constraints": [convert(predicate) for predicate in self.constraints]}

    def identity(self, indices):
        ordinal = 0
        count = 1
        for name in sorted(self.factors):
            ordinal = ordinal * len(self.factors[name]) + indices[name]
            count *= len(self.factors[name])
        return "c" + str(ordinal).zfill(len(str(count - 1)))

    def outcome(self, indices, *, facts=None, bounds=None):
        facts = self.facts if facts is None else facts
        totals = {}
        def source(key):
            value = facts.get(key)
            return None if value is None or type(value) is dict else fraction(value)
        def total(channel):
            if channel not in totals:
                value = Fraction(0)
                for term in self.terms:
                    cell = term["cells"][tuple(indices[name] for name in term["scope"])]
                    item = Fraction(0) if channel not in cell else source(cell[channel])
                    if item is None:
                        value = None
                        break
                    value += item
                totals[channel] = value
            return totals[channel]
        def number(node):
            if node[0] == "total": return total(node[1])
            if node[0] == "lit": return fraction(node[1])
            if node[0] == "source": return source(node[1])
            raise ValueError("unsupported raw oracle arithmetic")
        def predicate(node):
            op = node[0]
            if op == "bool": return node[1]
            if op == "not":
                value = predicate(node[1])
                return None if value is None else not value
            if op in ("and", "or"):
                values = [predicate(part) for part in node[1:]]
                if op == "and":
                    return False if False in values else None if None in values else True
                return True if True in values else None if None in values else False
            left, right = number(node[1]), number(node[2])
            if left is None or right is None: return None
            if op == "le": return left <= right
            if op == "lt": return left < right
            if op == "eq": return left == right
            raise ValueError("unsupported raw oracle predicate")
        constraints = [predicate(node) for node in self.constraints]
        if False in constraints:
            return {"status": "ineligible", "metrics": None}
        values = {name: total(name) for name in self.metrics}
        for name, endpoints in (bounds or {}).items():
            value = values[name]
            if value is not None and (("lower" in endpoints and value < fraction(endpoints["lower"]))
                                      or ("upper" in endpoints and value > fraction(endpoints["upper"]))):
                return {"status": "ineligible", "metrics": None}
        if None in constraints or any(value is None for value in values.values()):
            return {"status": "unknown", "metrics": None}
        return {"status": "eligible", "metrics": {name: encoded(value) for name, value in values.items()}}


def fixture(factors, metrics, terms, *, constraints=()):
    """Terms contain (scope, {index_tuple: metric/channel contributions})."""
    facts, recorded = {}, []
    for index, (scope, rows) in enumerate(terms):
        expected = set(itertools.product(*(range(len(factors[name])) for name in scope)))
        if set(rows) != expected:
            raise ValueError("raw fixture must explicitly cover its local scope")
        cells = {}
        for indices, values in rows.items():
            cells[indices] = {}
            for channel, value in values.items():
                key = f"oracle/t{index:03}/" + ",".join(map(str, indices)) + "/" + channel
                facts[key] = encoded(value)
                cells[indices][channel] = key
        recorded.append({"scope": list(scope), "cells": cells})
    return Fixture(factors, metrics, recorded, facts, list(constraints))


def exhaustive(data, preference, *, facts=None, bounds=None, cap=100000):
    count = math.prod(len(options) for options in data.factors.values())
    if count > cap:
        raise ValueError("independent exhaustive oracle cap exceeded")
    names, metric_names = sorted(data.factors), sorted(data.metrics)
    rows, unknown = [], 0
    for values in itertools.product(*(range(len(data.factors[name])) for name in names)):
        indices = dict(zip(names, values))
        outcome = data.outcome(indices, facts=facts, bounds=bounds)
        if outcome["status"] == "unknown": unknown += 1
        if outcome["status"] != "eligible": continue
        vector = tuple(fraction(outcome["metrics"][name]) * (1 if data.metrics[name] == "min" else -1)
                       for name in metric_names)
        rows.append({"id": data.identity(indices), "assignment": {name: data.factors[name][indices[name]] for name in names},
                     "metrics": outcome["metrics"], "vector": vector})
    representatives = {}
    for row in rows:
        current = representatives.get(row["vector"])
        if current is None or row["id"] < current["id"]:
            representatives[row["vector"]] = row
    frontier = [row for vector, row in representatives.items() if not any(
        other != vector and all(a <= b for a, b in zip(other, vector)) for other in representatives)]
    def selection_key(row):
        oriented = dict(zip(metric_names, row["vector"]))
        if preference["mode"] == "weighted":
            score = sum((fraction(preference["weights"].get(name, 0)) * oriented[name]
                         for name in metric_names), Fraction(0))
            return score, row["vector"], row["id"]
        return tuple(oriented[name] for name in preference["order"]), row["id"]
    return {"count": count, "eligible": len(rows), "unknown": unknown,
            "frontier": sorted(frontier, key=lambda row: row["id"]),
            "selected": min(frontier, key=selection_key) if frontier else None}


def random_fixture(seed):
    rng = random.Random(seed)
    variables = rng.randint(2, 5)
    factors = {f"x{i}": list(range(rng.randint(2, 3))) for i in range(variables)}
    count = 4 if seed % 9 == 0 else 2
    metrics = {f"m{i}": "max" if i % 2 else "min" for i in range(count)}
    channels = [*metrics, "load", "balance"]
    terms = []
    for _ in range(rng.randint(2, variables + 3)):
        scope = sorted(rng.sample(list(factors), rng.randint(1, min(3, variables))))
        rows = {indices: {name: Fraction(rng.randint(-4, 5), rng.choice([1, 1, 2, 3])) for name in channels}
                for indices in itertools.product(*(range(len(factors[name])) for name in scope))}
        terms.append((scope, rows))
    load = ["le", ["total", "load"], ["lit", rng.randint(-2, 5)]]
    balance = ["eq", ["total", "balance"], ["lit", rng.randint(-2, 2)]]
    mode = seed % 6
    constraints = ([] if mode == 0 else [load] if mode == 1 else [balance] if mode == 2 else
                   [["not", load]] if mode == 3 else [["or", load, balance]] if mode == 4 else
                   [["and", load, ["not", balance]]])
    data = fixture(factors, metrics, terms, constraints=constraints)
    preference = ({"mode": "weighted", "weights": {name: rng.randint(0, 3) for name in metrics}}
                  if seed % 2 else {"mode": "lexicographic", "order": list(reversed(sorted(metrics)))})
    return data, preference


def grid_fixture(rows, columns, *, seed=9071):
    rng = random.Random(seed)
    layers = [[f"c{column:03}r{row:02}" for row in range(rows)] for column in range(columns)]
    factors = {name: [0, 1] for layer in layers for name in layer}
    terms = []
    for column, layer in enumerate(layers):
        for row, name in enumerate(layer):
            terms.append(([name], {(i,): {"cost": rng.randint(-7, 8)} for i in range(2)}))
            neighbors = ([] if row == 0 else [layer[row - 1]]) + ([] if column == 0 else [layers[column - 1][row]])
            for previous in neighbors:
                scope = sorted([previous, name])
                terms.append((scope, {(a, b): {"cost": rng.randint(-6, 7) - (5 if a != b else 0)}
                                     for a, b in itertools.product(range(2), repeat=2)}))
    return fixture(factors, {"cost": "min"}, terms), layers


def layered_minimum(data, layers, *, facts=None):
    """Independent transfer DP over raw adjacent-column costs, no pruning API."""
    if data.metrics != {"cost": "min"} or data.constraints:
        raise ValueError("layer oracle handles unconstrained single-cost fixtures")
    facts = data.facts if facts is None else facts
    position = {name: i for i, layer in enumerate(layers) for name in layer}
    if set(position) != set(data.factors):
        raise ValueError("layers must partition variables")
    ending = [[] for _ in layers]
    for term in data.terms:
        scope_layers = [position[name] for name in term["scope"]]
        if max(scope_layers) - min(scope_layers) > 1:
            raise ValueError("nonlocal term escapes the independent column oracle")
        ending[max(scope_layers)].append(term)
    states = {(): (Fraction(0), {})}
    for column, layer in enumerate(layers):
        next_states = {}
        for choice in itertools.product(*(range(len(data.factors[name])) for name in layer)):
            for prior_cost, prior in states.values():
                assignment = {**prior, **dict(zip(layer, choice))}
                cost = prior_cost
                for term in ending[column]:
                    cell = term["cells"][tuple(assignment[name] for name in term["scope"])]
                    cost += fraction(facts[cell["cost"]])
                key = cost, tuple(assignment[name] for name in sorted(assignment))
                old = next_states.get(choice)
                if old is None or key < (old[0], tuple(old[1][name] for name in sorted(old[1]))):
                    next_states[choice] = cost, assignment
        states = next_states
    cost, indices = min(states.values(), key=lambda row: (row[0], data.identity(row[1])))
    return {"id": data.identity(indices), "assignment": {name: data.factors[name][index] for name, index in indices.items()},
            "metrics": {"cost": encoded(cost)}}
