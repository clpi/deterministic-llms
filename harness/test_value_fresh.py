"""Checks for value_fresh.py summary (amendment 12) on synthetic rows: the frozen rule is chosen
from the old rows only, fresh rows are scored, and the claim fields are booleans."""
import json, os, random, tempfile
import test_value_search as T
import value_fresh as F
import value_search as S


def fresh_rows(d, sub="fresh", seed=11):
    rng = random.Random(seed)
    os.makedirs(os.path.join(d, sub))
    for repo in ("Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base"):
        rows = []
        for i in range(1000, 1040):
            g = float(i)
            m, c = {}, {}
            for s in ("cot", "pal"):
                for name, n in ((s + "-greedy", 1), (s + "-8", 8)):
                    a = [g if rng.random() < 0.6 else g + 1 for _ in range(n)]
                    m[name] = {"answers": a, "paths": [[rng.randrange(100, 200) for _ in range(8)] for _ in range(n)]}
                    c[name] = [dict(T.C(1.0 + (0.5 if x == g else 0) + rng.random()), argmax_rate=1.0) for x in a]
            rows.append({"index": i, "gold": g, "repo": repo, "amendment": "VALUE_AMEND_12", "methods": m, "conf": c})
        with open(os.path.join(d, sub, repo.split("/")[1] + ".jsonl"), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        T.synth(d)
        fresh_rows(d)
        o = os.path.join(d, "o.json")
        F.summary(o, os.path.join(d, "fresh"), os.path.join(d, "conf"), os.path.join(d, "cot"), os.path.join(d, "pal"))
        F.check(os.path.join(d, "fresh"))
        r = json.load(open(o))
        assert set(r["frozen"]) == set(r["rows"]) and all(x["problems"] == 40 for x in r["rows"].values())
        assert all(x["frozen_rule"].split(":")[0] in F.POOLS for x in r["rows"].values())
        assert isinstance(r["R1_primary"], bool) and isinstance(r["R2"], bool)
        # the frozen rule comes from the old rows only: other fresh rows give the same frozen rules
        fresh_rows(d, "fresh2", seed=99)
        o2 = os.path.join(d, "o2.json")
        F.summary(o2, os.path.join(d, "fresh2"), os.path.join(d, "conf"), os.path.join(d, "cot"), os.path.join(d, "pal"))
        r2 = json.load(open(o2))
        assert r2["frozen"] == r["frozen"], (r["frozen"], r2["frozen"])
        assert r2["rows"] != r["rows"]
        print("ok", {k: v["frozen_rule"] for k, v in r["rows"].items()}, r["pooled"], r["R1_primary"])
