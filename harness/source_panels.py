"""Pin disjoint retrieval, fitting and test documents before running inference."""

import hashlib
import json
import sysconfig
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "out"
DEST = ROOT / "continuation"
MODEL_MANIFEST = ROOT / "transport/models.json"
TRANSFORMERS_PREFIX = "transformers/"
ROSTER = DEST / "sources.json"
MODELS = ("EleutherAI/pythia-70m", "HuggingFaceTB/SmolLM2-135M", "openai-community/gpt2")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def roots():
    return {
        "transformers": Path(find_spec("transformers").origin).parent / "models",
        "sympy": Path(find_spec("sympy").origin).parent,
        "stdlib": Path(sysconfig.get_path("stdlib")),
    }


def pinned():
    tr = json.loads((MODEL_MANIFEST).read_text())
    sy = json.loads((ROOT / "behavior/sites.json").read_text())["examples"]
    std = json.loads((ROOT / "transport/cpython.json").read_text())
    return {
        "memory": {
            **{TRANSFORMERS_PREFIX + k: v for k, v in tr["calibration"].items()},
            **{"sympy/" + r["path"]: r["sha"] for r in sy if r["package"] == "sympy"},
            **{"stdlib/" + k: v for k, v in std["train"].items()},
        },
        "legacy": {
            TRANSFORMERS_PREFIX + k: v
            for k, v in json.loads((ROOT / "switch/transfer.json").read_text()).items()
        },
    }


def verify_source(key, name, sha, seen, families):
    library, file = name.split("/", 1)
    if sha in seen or len(sha) != 64:
        raise ValueError("source overlap or invalid digest")
    if Path(file).is_absolute() or ".." in Path(file).parts:
        raise ValueError("bad source path")
    seen.add(sha)
    if key in ("transformers", "sympy") and library != key:
        raise ValueError("wrong library")
    if library == "transformers":
        family = file.split("/")[0]
        if family in families:
            raise ValueError("reused architecture")
        families.add(family)


def verify(roster):
    old = json.loads((MODEL_MANIFEST).read_text())["holdout"]
    seen = set(old.values())
    families = {name.split("/")[0] for name in old}
    if set(roster) != {"memory", "legacy", "fit", "transformers", "sympy"}:
        raise ValueError("split mismatch")
    for key, records in pinned().items():
        if roster[key] != records:
            raise ValueError("historical panel changed")
    for key, count in [
        ("memory", 96),
        ("legacy", 32),
        ("fit", 32),
        ("transformers", 32),
        ("sympy", 32),
    ]:
        if len(roster[key]) != count:
            raise ValueError("invalid panel size")
        for name, sha in roster[key].items():
            verify_source(key, name, sha, seen, families)
    if sum(k.startswith("sympy/") for k in roster["fit"]) != 16:
        raise ValueError("unbalanced fit")
    return roster


def manifest():
    return verify(json.loads(ROSTER.read_text()))


def select():
    paths = roots()
    roster = pinned()
    roster["fit"] = {}
    excluded = {
        k.split("/")[1] for r in roster.values() for k in r if k.startswith(TRANSFORMERS_PREFIX)
    }
    excluded.update(k.split("/")[0] for k in json.loads((MODEL_MANIFEST).read_text())["holdout"])
    for lib in ("transformers", "sympy"):
        root = paths[lib]
        ranked = []
        for path in root.rglob("*.py"):
            rel = path.relative_to(root)
            if "tests" in rel.parts or path.name.startswith("test_") or path.stat().st_size < 20000:
                continue
            if lib == "transformers" and (
                len(rel.parts) != 2
                or path.parent.name in excluded
                or path.name != "modeling_" + path.parent.name + ".py"
            ):
                continue
            name = lib + "/" + rel.as_posix()
            if name not in roster["memory"]:
                ranked.append((digest(("continuation-v1/" + name).encode()), name, path))
        rows = [(n, digest(p.read_bytes())) for _, n, p in sorted(ranked)[:48]]
        roster["fit"].update(rows[:16])
        roster[lib] = dict(rows[16:])
    return verify(roster)


def documents(records, tokenizer):
    base = roots()
    for name, sha in records.items():
        lib, file = name.split("/", 1)
        raw = (base[lib] / file).read_bytes()
        if digest(raw) != sha:
            raise ValueError("source changed: " + name)
        yield tokenizer(
            raw.decode().replace("\r\n", "\n"), add_special_tokens=False, verbose=False
        ).input_ids


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    data = select()
    if ROSTER.exists() and data != manifest():
        raise ValueError("changed installations")
    ROSTER.write_text(json.dumps(data, indent=2) + "\n")
