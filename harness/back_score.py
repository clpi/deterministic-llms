"""Scoring of amendment 21 (tasks/VALUE_AMEND_21.json) from stored rows; no model is run.

  python back_score.py OUTFILE BACKDIR BEAMDIR

BACKDIR holds the back-*.jsonl rows of value_backtrack.py; BEAMDIR the beam-*.jsonl rows of amendment 19
(B19, W16, M16 on the same problems). Claims K1-K5 of the contract.
"""
import glob, json, os, sys
import value as V
import value_beam as VB
import beam_score as BS

NEW = ("B21", "F21", "R21")
OLD = ("B19", "W16", "M16")
AXES = ("prm", "crit", "smell", "conv", "div", "chaos", "ent")
WANT = {"gsm8k:Qwen/Qwen3-0.6B-Base": 160, "gsm8k:Qwen/Qwen3-1.7B-Base": 160, "math:Qwen/Qwen3-1.7B-Base": 100}   # amendment 22 scope (record 5027)


def keyfun(r):
    if r["bench"] == "gsm8k":
        return (lambda a: None if a is None else round(a, 6)), (lambda k: V.same(k, r["gold"]))
    import value_math as M
    cl = M.Clusters(r["gold"])
    return cl.id, cl.correct


def load(d, prefix, amend):
    R = {}
    for p in sorted(glob.glob(os.path.join(d, "**", prefix + "-*.jsonl"), recursive=True)):
        for r in VB.lines(p):
            if r.get("amendment") == amend and r.get("engine") == "tree22":   # amendment 22: old-engine rows unread
                if amend == "VALUE_AMEND_21" and r.get("fix") != 5029:     # record 5029: B21/R21 before the fix are void
                    continue
                R[(r["bench"], r["repo"], r["index"])] = r
    return R


def auc(pos, neg):
    """Probability that a correct leaf's value exceeds a wrong leaf's (ties count half)."""
    if not pos or not neg:
        return None
    s = 0.0
    for p in pos:
        for n in neg:
            s += 1.0 if p > n else 0.5 if p == n else 0.0
    return round(s / (len(pos) * len(neg)), 4)


def tree_facts(x, key, ok):
    """Per completed leaf (completion order): correct?, its axes, its blame; and the K4 wrong-turn checks."""
    blames = x["log"]["blame"]
    leaves = []
    for j, b in enumerate(blames):
        k = key(x["answers"][j])
        leaves.append((b, k is not None and bool(ok(k))))
    good = set()                                    # nodes with a correct completed descendant (or themselves)
    for b, c in leaves:
        if c:
            good.update(b["path"])
            good.add(-1)                            # the root
    checks = []
    if good:
        for b, c in leaves:
            if c:
                continue
            path = b["path"]
            deep = -1                               # index on the path of the deepest ancestor with a correct descendant
            for i, n in enumerate(path[:-1]):
                if n in good:
                    deep = i
            checks.append((b["at"] == deep + 1, 1.0 / len(path)))
    return leaves, checks


def main(outfile, backdir, beamdir):
    R = load(backdir, "back", "VALUE_AMEND_21")
    O = load(beamdir, "beam", "VALUE_AMEND_19")
    out, pooled = {"rows": {}}, {m: [] for m in NEW + OLD}
    vals = {a: ([], []) for a in AXES}
    k4 = []
    for row in sorted({k[:2] for k in R}):
        keys = sorted(k for k in R if k[:2] == row and k in O)
        if not keys:
            continue
        C = {m: [] for m in NEW + OLD}
        tok = {m: 0 for m in NEW + ("B19", "W16")}
        for k in keys:
            r, o = R[k], O[k]
            key, ok = keyfun(r)
            d = BS.decide(o)
            for m in OLD:
                C[m].append(d[m][1])
            tok["B19"] += o["methods"]["B19"]["tokens"]
            tok["W16"] += o["W16"]["tokens"]
            for m in NEW:
                x = r["methods"][m]
                a = BS.wvote([key(y) for y in x["answers"]], x["scores"])
                C[m].append(a is not None and bool(ok(a)))
                tok[m] += x["tokens"]
            leaves, checks = tree_facts(r["methods"]["B21"], key, ok)
            for b, c in leaves:
                for ax in AXES:
                    vals[ax][0 if c else 1].append(b["axes"][ax])
            k4 += checks
        n = len(keys)
        tok = {m: round(t / n, 1) for m, t in tok.items()}
        out["rows"][f"{row[0]}:{row[1]}"] = {
            "problems": n, "accuracy": {m: round(sum(C[m]) / n, 4) for m in C}, "tokens_per_problem": tok,
            "B21_tokens_over_B19": round(tok["B21"] / tok["B19"], 3) if tok["B19"] else None,
            "K1_B21_vs_B19": V.verdict(C["B21"], C["B19"]), "K2_B21_vs_F21": V.verdict(C["B21"], C["F21"]),
            "K3_B21_vs_R21": V.verdict(C["B21"], C["R21"]), "B21_vs_W16": V.verdict(C["B21"], C["W16"]),
            "B21_vs_M16": V.verdict(C["B21"], C["M16"])}
        for m in C:
            pooled[m] += C[m]
    out["complete"] = {k: v["problems"] for k, v in out["rows"].items()} == WANT
    for name, a, b in (("K1", "B21", "B19"), ("K2", "B21", "F21"), ("K3", "B21", "R21"),
                       ("K5_B21_vs_W16", "B21", "W16"), ("K5_B21_vs_M16", "B21", "M16")):
        out[name] = V.verdict(pooled[a], pooled[b]) if pooled[a] else None
    out["K4"] = {"wrong_paths_checked": len(k4), "blame_hits": round(sum(h for h, _ in k4) / len(k4), 4) if k4 else None,
                 "random_step_rate": round(sum(p for _, p in k4) / len(k4), 4) if k4 else None}
    out["K5_axis_auc"] = {a: auc(*vals[a]) for a in AXES}
    out["equal_compute"] = all(r["B21_tokens_over_B19"] is not None and r["B21_tokens_over_B19"] <= 1.25 for r in out["rows"].values())
    v = lambda x: x and x["verdict"]
    norow = all(r["K1_B21_vs_B19"]["verdict"] != "LOSS" for r in out["rows"].values())
    out["outcome"] = ("INCOMPLETE" if not out["complete"] else
                      "SUPPORTED" if v(out["K1"]) == "WIN" and norow and "LOSS" not in (v(out["K2"]), v(out["K3"]))
                      and "WIN" in (v(out["K2"]), v(out["K3"])) else
                      "REFUTED" if v(out["K1"]) == "LOSS" else "NOT SUPPORTED")
    json.dump(out, open(outfile, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main(*sys.argv[1:4])
