"""Exact adaptive identification of a finite executable behavior.

Observations are deterministic strings. The live state is a mask of
surviving equivalence classes and an optional remaining query budget.
"""

import math
from functools import lru_cache


def masses(scores):
    """One floor unit per program plus relative likelihood on a fixed grid."""
    if not scores or not all(math.isfinite(x) for x in scores):
        raise ValueError("invalid scores")
    best = max(scores)
    return tuple(1 + round(10000 * math.exp(x - best)) for x in scores)


def bits(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


class Table:
    def __init__(self, outcomes):
        rows = tuple(tuple(row) for row in outcomes)
        if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("nonempty rectangular table required")
        if not all(type(x) is str for row in rows for x in row):
            raise ValueError("expected canonical string observations")
        groups = {}
        for program, row in enumerate(rows):
            groups.setdefault(row, []).append(program)
        self.rows = tuple(groups)
        self.members = tuple(tuple(ids) for ids in groups.values())
        self.nprograms = len(rows)
        self.root = (1 << len(groups)) - 1
        self.columns = []
        for column in zip(*self.rows):
            answers = {}
            for i, answer in enumerate(column):
                answers[answer] = answers.get(answer, 0) | (1 << i)
            self.columns.append(answers)
        self.fanout = max(map(len, self.columns))
        partitions = {}
        for i, col in enumerate(self.columns):
            partitions.setdefault(tuple(sorted(col.values())), i)
        self.partitions = tuple((i, blocks) for blocks, i in partitions.items() if len(blocks) > 1)

    def aggregate(self, weights):
        if len(weights) != self.nprograms or any(type(w) is not int or w <= 0 for w in weights):
            raise ValueError("one positive integer per program required")
        return tuple(sum(weights[i] for i in group) for group in self.members)

    def splits(self, state):
        seen = set()
        for i, cells in self.partitions:
            children = tuple(c & state for c in cells if c & state)
            if len(children) < 2:
                continue
            key = tuple(sorted(children))
            if key not in seen:
                seen.add(key)
                yield i, children

    def narrow(self, state, question, answer):
        if (
            type(question) is not int
            or not 0 <= question < len(self.columns)
            or type(answer) is not str
        ):
            raise ValueError("invalid observation")
        return state & self.columns[question].get(answer, 0)


def solve(table, priors, *, frontier=False):
    """Share feasibility across priors, retaining depth slack for every child."""
    weights = tuple(table.aggregate(w) for w in priors)
    if not weights:
        raise ValueError("no prior")
    count = len(weights)

    @lru_cache(None)
    def solve_at(mask, depth):
        size = mask.bit_count()
        if size == 1:
            return ((0, -1),) * count
        if not depth or size > table.fanout**depth:
            return None
        capacity = table.fanout ** (depth - 1)
        base = tuple(sum(row[i] for i in bits(mask)) for row in weights)
        best = [None] * count
        for question, children in table.splits(mask):
            if any(c.bit_count() > capacity for c in children):
                continue
            values = []
            for c in sorted(children, key=int.bit_count, reverse=True):
                result = solve_at(c, min(depth - 1, c.bit_count() - 1))
                if result is None:
                    break
                values.append(result)
            else:
                for k in range(count):
                    candidate = (base[k] + sum(v[k][0] for v in values), question)
                    if best[k] is None or candidate < best[k]:
                        best[k] = candidate
        return None if best[0] is None else tuple(best)

    for height in range(len(table.rows)):
        result = solve_at(table.root, height)
        if result is not None:
            break
    else:
        raise ValueError("unsplittable table")

    def extract(mask, depth, k, plan):
        if mask.bit_count() == 1:
            return
        q = solve_at(mask, min(depth, mask.bit_count() - 1))[k][1]
        plan[mask] = q
        for cell in table.columns[q].values():
            if cell & mask:
                extract(cell & mask, depth - 1, k, plan)

    policies = []
    # A separating probe removes a class and cannot be useful twice on a path.
    cap = min(len(table.rows) - 1, len(table.partitions)) if frontier else height
    for budget in range(height, cap + 1):
        level = solve_at(table.root, budget)
        plans = []
        for k in range(count):
            plan = {}

            extract(table.root, budget, k, plan)
            plans.append((level[k][0], plan))
        policies.append(plans)
    states = solve_at.cache_info().currsize
    solve_at.cache_clear()
    return height, policies if frontier else policies[0], states


def greedy(table, prior, kind):
    """Baselines use exactly the same questions and inference-time evidence."""
    weights = table.aggregate(prior)

    def key(split):
        q, groups = split
        if kind == "first":
            return q
        if kind == "balanced":
            return (max(c.bit_count() for c in groups), q)
        if kind == "gini":
            return (sum(sum(weights[i] for i in bits(c)) ** 2 for c in groups), q)
        if kind == "disagreement":
            a, b = sorted(bits(sum(groups)), key=lambda i: (-weights[i], i))[:2]
            return (table.rows[a][q] == table.rows[b][q], q)
        raise ValueError("unknown baseline")

    plan = {}

    def visit(state):
        if state.bit_count() > 1:
            q, children = min(table.splits(state), key=key)
            plan[state] = q
            for c in children:
                visit(c)

    visit(table.root)
    return plan


def identify(table, plan, prior, observe, budget):
    """No target identity is available to the policy. Fail closed on no match."""
    if type(budget) is not int or budget < 0:
        raise ValueError("invalid budget")
    table.aggregate(prior)
    state, trace = table.root, []
    while state.bit_count() > 1:
        if len(trace) == budget:
            return "incomplete", None, trace
        q = plan[state]
        observation = observe(q)
        trace.append((q, observation))
        after = table.narrow(state, q, observation)
        if not after:
            return "inconsistent", None, trace
        if after == state:
            raise ValueError("nonseparating policy")
        state = after
    group = table.members[state.bit_length() - 1]
    return "identified", min(group, key=lambda i: (-prior[i], i)), trace
