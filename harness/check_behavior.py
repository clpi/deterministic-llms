"""Independent exact audit on raw program IDs, without the solver's class masks."""

from functools import lru_cache


def lower_bound(rows, priors, height, *, frontier=False):
    """Return exact optimum numerators at the claimed cap; refute any smaller cap.

    A verifier may use all columns, including the ones removed as equivalent
    by the optimizer. Every first observation has to admit a continuation.
    """
    root = tuple(range(len(rows)))
    qcount = len(rows[0])
    if type(height) is not int or not 0 <= height < len(root):
        raise ValueError("invalid height")
    capacity = max(len(set(column)) for column in zip(*rows))

    @lru_cache(None)
    def separate(live, remaining):
        outcomes = {rows[i] for i in live}
        if len(outcomes) == 1:
            return (0,) * len(priors)
        if remaining == 0 or len(outcomes) > capacity**remaining:
            return None
        optimum = None
        step = [sum(weights[i] for i in live) for weights in priors]
        for q in range(qcount):
            cells = {}
            for i in live:
                cells.setdefault(rows[i][q], []).append(i)
            if len(cells) == 1:
                continue
            total = step.copy()
            for ids in cells.values():
                child = separate(tuple(ids), min(len(ids) - 1, remaining - 1))
                if child is None:
                    break
                total = [x + y for x, y in zip(total, child)]
            else:
                optimum = total if optimum is None else list(map(min, total, optimum))
        return None if optimum is None else tuple(optimum)

    if height and separate(root, height - 1) is not None:
        raise ValueError("a shallower policy exists")
    limit = min(len(set(rows)) - 1, qcount) if frontier else height
    answer = [separate(root, d) for d in range(height, limit + 1)]
    separate.cache_clear()
    if not answer or answer[0] is None:
        raise ValueError("no such policy")
    return answer if frontier else answer[0]


def check_plan(rows, weights, height, optimum, tree):
    """Walk the witness under every possible answer. No access to model code."""
    if len(rows) != len(weights) or any(type(w) is not int or w <= 0 for w in weights):
        raise ValueError("invalid program prior")
    counts = [None] * len(rows)

    def visit(live, node, depth):
        if depth > height or not isinstance(node, dict):
            raise ValueError("invalid subpolicy")
        if set(node) == {"program"}:
            choice = node["program"]
            if (
                type(choice) is not int
                or choice not in live
                or any(rows[i] != rows[choice] for i in live)
                or choice != min(live, key=lambda i: (-weights[i], i))
            ):
                raise ValueError("incorrect or ambiguous leaf")
            for i in live:
                counts[i] = depth
            return
        if set(node) != {"ask", "then"}:
            raise ValueError("invalid node")
        q = node["ask"]
        if type(q) is not int or not 0 <= q < len(rows[0]):
            raise ValueError("invalid input index")
        groups = {}
        for i in live:
            groups.setdefault(rows[i][q], []).append(i)
        if (
            len(groups) < 2
            or not isinstance(node["then"], dict)
            or set(groups) != set(node["then"])
        ):
            raise ValueError("missing, redundant or spurious observation")
        for outcome, sub in groups.items():
            visit(sub, node["then"][outcome], depth + 1)

    visit(list(range(len(rows))), tree, 0)
    if max(counts) > height or sum(c * w for c, w in zip(counts, weights)) != optimum:
        raise ValueError("witness cost mismatch")
    return counts
