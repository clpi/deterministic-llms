"""Mine held-out single-token method holes without executing package code."""

import ast
import hashlib
import json
import sysconfig
import warnings
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "out/behavior"
# Public methods encoded as one standalone token by all three tokenizers.
# Each value is (minimum positional arity, maximum, always returns None).
API = {
    "list": {
        "append": (1, 1, 1),
        "clear": (0, 0, 1),
        "copy": (0, 0, 0),
        "count": (1, 1, 0),
        "index": (1, 3, 0),
        "insert": (2, 2, 1),
        "pop": (0, 1, 0),
        "remove": (1, 1, 1),
        "reverse": (0, 0, 1),
        "sort": (0, 0, 1),
    },
    "set": {
        "add": (1, 1, 1),
        "clear": (0, 0, 1),
        "copy": (0, 0, 0),
        "pop": (0, 0, 0),
        "remove": (1, 1, 1),
        "union": (0, 1000, 0),
        "update": (0, 1000, 1),
    },
    "dict": {
        "clear": (0, 0, 1),
        "copy": (0, 0, 0),
        "get": (1, 2, 0),
        "items": (0, 0, 0),
        "keys": (0, 0, 0),
        "pop": (1, 2, 0),
        "update": (0, 1, 1),
        "values": (0, 0, 0),
    },
}
NAMES = sorted(set().union(*API.values()))


def features(kind, arity, used):
    return f"{kind}/{arity}/{int(used)}"


def feasible(kind, arity, used):
    return [
        m for m, (lo, hi, void) in API[kind].items() if lo <= arity <= hi and not (used and void)
    ]


def sites(src):
    """Shallow local type inference. No general points-to or alias analysis."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    parent = {v: p for p in ast.walk(tree) for v in ast.iter_child_nodes(p)}
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        writes = Counter(
            n.id
            for n in ast.walk(fn)
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))
        )
        types = {}
        for node in fn.body:
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                continue
            var, v = node.targets[0].id, node.value
            if writes[var] != 1:
                continue
            kind = {
                ast.List: "list",
                ast.ListComp: "list",
                ast.Set: "set",
                ast.SetComp: "set",
                ast.Dict: "dict",
                ast.DictComp: "dict",
            }.get(type(v))
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in API:
                kind = v.func.id
            if kind:
                types[var] = (kind, node.end_lineno)
        if not types:
            continue
        for call in ast.walk(fn):
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id in types
            ):
                continue
            if call.keywords or any(isinstance(a, ast.Starred) for a in call.args):
                continue
            receiver = call.func.value
            kind, line = types[receiver.id]
            p = parent[call]
            while not isinstance(
                p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
            ):
                p = parent[p]
            if p is not fn or line >= call.lineno or call.func.end_lineno != call.lineno:
                continue
            used = not isinstance(parent[call], ast.Expr)
            arity = len(call.args)
            label = call.func.attr
            if label not in feasible(kind, arity, used):
                continue
            col = call.func.end_col_offset - len(label)
            before = lines[call.lineno - 1].encode()[:col].decode()
            if not before.endswith(receiver.id + "."):
                continue
            prefix = ("".join(lines[max(0, call.lineno - 32) : call.lineno - 1]) + before)[-512:]
            yield (
                {
                    "line": call.lineno,
                    "col": col,
                    "kind": kind,
                    "arity": arity,
                    "used": used,
                    "label": label,
                },
                prefix,
            )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def mine():
    from importlib.util import find_spec

    train = Counter()
    root = Path(sysconfig.get_path("stdlib"))
    sources = {}
    for path in sorted(root.glob("*.py")):
        raw = path.read_bytes()
        rows = list(sites(raw.decode("utf8")))
        if rows:
            sources[path.name] = digest(raw)
        for row, _ in rows:
            key = features(row["kind"], row["arity"], row["used"])
            train[key, row["label"]] += 1
    records = []
    for package in ("sympy", "networkx"):
        root = Path(find_spec(package).origin).parent
        paths = sorted(root.rglob("*.py"), key=lambda p: digest(str(p.relative_to(root)).encode()))
        found = 0
        for path in paths:
            rel = path.relative_to(root)
            if "tests" in rel.parts or path.name.startswith("test_"):
                continue
            raw = path.read_bytes()
            rows = list(sites(raw.decode("utf8")))
            if not rows:
                continue
            row, _ = min(rows, key=lambda r: digest(f"{rel}/{r[0]['line']}/{r[0]['col']}".encode()))
            records.append(dict(package=package, path=rel.as_posix(), sha=digest(raw), **row))
            found += 1
            if found == 32:
                break
        print(package, found, flush=True)
    manifest = {
        "sources": sources,
        "counts": [[k, m, v] for (k, m), v in sorted(train.items())],
        "examples": records,
    }
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "sites.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    mine()
