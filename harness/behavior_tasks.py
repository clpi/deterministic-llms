"""Closed Python grammars. Only literal programs constructed here are compiled."""

import hashlib
import json
from dataclasses import dataclass
from itertools import product

UNIQUE = (
    "def unique(items):\n    seen = set()\n    for item in items:\n"
    "        if item not in seen:\n            seen."
)


@dataclass(frozen=True)
class Task:
    name: str
    prefix: str
    choices: tuple
    tail: str
    inputs: tuple

    def implementation(self, index):
        # Never evaluate user or model text. A decoder can choose only an index.
        return self.prefix + self.completion(index) + self.tail

    def completion(self, index):
        return (" " if self.prefix.endswith("return") else "") + self.choices[index]

    def programs(self):
        if self not in tasks():
            raise ValueError("only the built-in benchmark grammars are executable")
        for i in range(len(self.choices)):
            scope = {
                "__builtins__": {
                    "set": set,
                    "list": list,
                    "str": str,
                    "int": int,
                    "tuple": tuple,
                    "len": len,
                    "sorted": sorted,
                    "abs": abs,
                    "bool": bool,
                    "sum": sum,
                }
            }
            exec(compile(self.implementation(i), "<finite-program>", "exec"), scope)
            yield scope["solve"]

    def outcomes(self):
        """Frozen, tagged outcomes. Reconstruct mutable arguments per call."""
        for program in self.programs():
            row = []
            for args in self.inputs:
                try:
                    value = program(*args)
                    row.append(json.dumps([type(value).__name__, value], separators=(",", ":")))
                except (IndexError, KeyError, ValueError) as exc:
                    row.append("error/" + type(exc).__name__)
            yield tuple(row)

    def digest(self, rows):
        payload = [self.prefix, self.choices, self.tail, self.inputs, rows]
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def tasks():
    seq = [s for n in range(4) for s in product((-1, 0, 1), repeat=n)]
    args = tuple((s, x) for s in seq for x in (-1, 0, 1))
    sets = tuple((s, x) for s, x in args if tuple(sorted(set(s))) == s)
    words = tuple(("".join(s),) for n in range(4) for s in product(" aAb!", repeat=n))
    return (
        Task(
            "set",
            "def solve(values, item):\n    seen = set(values)\n    seen.",
            (
                "add(item)",
                "discard(item)",
                "remove(item)",
                "update([item])",
                "clear()",
                "difference_update([item])",
                "intersection_update([item])",
                "symmetric_difference_update([item])",
                "copy()",
            ),
            "\n    return sorted(seen)\n",
            sets,
        ),
        Task(
            "list",
            "def solve(values, item):\n    xs = list(values)\n    xs.",
            (
                "append(item)",
                "extend([item])",
                "remove(item)",
                "insert(0, item)",
                "insert(1, item)",
                "insert(-1, item)",
                "clear()",
                "reverse()",
                "sort()",
                "sort(reverse=True)",
                "copy()",
                "pop()",
                "pop(0)",
                "pop(item)",
            ),
            "\n    return xs\n",
            args,
        ),
        Task(
            "text",
            "def solve(text):\n    return text.",
            (
                "lower()",
                "upper()",
                "swapcase()",
                "casefold()",
                "capitalize()",
                "title()",
                "strip()",
                "lstrip()",
                "rstrip()",
                "strip('!')",
                "replace(' ', '')",
                "replace('a', 'A')",
                "removeprefix('a')",
                "removesuffix('!')",
                "strip().lower()",
                "lower().strip()",
                "upper().strip()",
                "strip().title()",
            ),
            "\n",
            words,
        ),
        Task(
            "predicate",
            "def solve(x):\n    return",
            tuple(f"x % {m} == {k}" for m in (2, 3, 4, 5) for k in range(m))
            + tuple(f"x < {k}" for k in (-3, -1, 0, 1, 3))
            + ("x == 0", "x != 0", "not x % 2", "x > 0", "abs(x) <= 1"),
            "\n",
            tuple((x,) for x in range(-6, 7)),
        ),
        Task(
            "sequence",
            "def solve(values, item):\n    return",
            (
                "item in values",
                "item not in values",
                "values.count(item) == 1",
                "values.count(item) > 1",
                "len(values) == 0",
                "len(values) > 1",
                "len(set(values)) == len(values)",
                "len(set(values)) == 1",
                "sum(values) == item",
                "sum(values) < item",
                "sum(values) > item",
                "values == values[::-1]",
                "tuple(sorted(values)) == values",
                "bool(values) and values[0] == item",
                "bool(values) and values[-1] == item",
                "values.count(item) > 0",
            ),
            "\n",
            args,
        ),
        Task(
            "interval",
            "def solve(x):\n    return",
            tuple(f"{a} <= x <= {b}" for a in range(9) for b in range(a, 9)) + ("False",),
            "\n",
            tuple((x,) for x in range(9)),
        ),
    )
