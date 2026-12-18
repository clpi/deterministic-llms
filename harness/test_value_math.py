"""Checks for value_math.py (amendment 15): the sandbox and exemplars (selftest), clustering by
equivalence, and the summary on synthetic rows (complete, deterministic, booleans)."""
import json, os, random, tempfile
import value_math as M
import value_search as S

C = lambda x: {**{k: x for k in S.CONF11}, "argmax_rate": 1.0}


def synth(d):
    rng = random.Random(3)
    for repo, n in (("Qwen/Qwen3-1.7B-Base", 40), ("Qwen/Qwen3-4B-Base", 10)):
        rows = []
        for i in range(n):
            gold = f"\\frac{{{i + 1}}}{{2}}"
            right = [gold, f"{i + 1}/2", f"{(i + 1) / 2}"]
            def ans():
                return rng.choice(right) if rng.random() < 0.55 else str(i + 7)
            m, c = {}, {}
            for s in ("cot", "pal"):
                for name, k in ((s + "-greedy", 1), (s + "-8", 8)):
                    a = [ans() for _ in range(k)]
                    m[name] = {"answers": a, "paths": [[100] * rng.randrange(3, 9) for _ in range(k)]}
                    c[name] = [C(1.0 + rng.random() + (0.5 if x in right else 0)) for x in a]
            rows.append({"index": i, "gold": gold, "repo": repo, "amendment": "VALUE_AMEND_15", "methods": m, "conf": c,
                         "replay_identical": {"cot": True, "pal": True}})
        with open(os.path.join(d, f"math-{repo.split('/')[1]}.jsonl"), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    M.selftest()
    cl = M.Clusters("\\frac{1}{2}")
    assert cl.id("1/2") == cl.id("\\frac{1}{2}") == cl.id("0.5") == 0.0 and cl.id("3") == 1.0 and cl.correct(0.0) and not cl.correct(1.0)
    with tempfile.TemporaryDirectory() as d:
        synth(d)
        M.check(d)
        outs = []
        for k in range(2):
            o = os.path.join(d, f"o{k}.json")
            M.summary(o, d)
            outs.append(open(o).read())
        assert outs[0] == outs[1]
        r = json.loads(outs[0])
        assert r["problems"] == {"Qwen/Qwen3-1.7B-Base": 40, "Qwen/Qwen3-4B-Base": 10}
        assert r["complete"] is False
        assert not any(r[k] for k in ("M1_primary", "M2", "M3"))
        assert r["rows"]["Qwen/Qwen3-1.7B-Base"]["test_problems"] == 20 and r["rows"]["Qwen/Qwen3-4B-Base"]["test_problems"] == 10
        for x in r["rows"].values():
            a = x["accuracy"]
            assert round((a["decoder"] - a["decoder_base"]) * x["test_problems"]) == x["overrides_right"] - x["overrides_wrong"]
        assert all(isinstance(r[k], bool) for k in ("M1_primary", "M2", "M3"))
        print("ok", r["frozen"], {k: v["accuracy"] for k, v in r["rows"].items()})
