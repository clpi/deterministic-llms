"""Scoring of amendment 19 (tasks/VALUE_AMEND_19_STEP.json) from stored rows; no model is run.

  python beam_score.py OUTFILE BEAMDIR [ROWSDIR]     ROWSDIR: amendment 12/15/17 rows for the replay record
"""
import glob, json, os, sys
import value as V
import value_beam as VB

METHODS = ("W16", "M16", "B19", "D19", "R19")


def wvote(keys, scores):
    """Reward-weighted vote: sum of scores per answer; ties to the earliest; None never wins; missing scores count 0."""
    tot, first = {}, {}
    for n, (k, s) in enumerate(zip(keys, scores)):
        if k is None:
            continue
        tot[k] = tot.get(k, 0.0) + (s or 0.0)
        first.setdefault(k, n)
    return max(tot, key=lambda k: (round(tot[k], 9), -first[k])) if tot else None


def vote(keys):
    return wvote(keys, [1.0] * len(keys))


def decide(r):
    """{method: (answer key, correct)} for one stored row."""
    if r["bench"] == "gsm8k":
        key = lambda a: None if a is None else round(a, 6)
        ok = lambda k: V.same(k, r["gold"])
    else:
        import value_math as M
        cl = M.Clusters(r["gold"])
        key, ok = cl.id, cl.correct
    w = [key(a) for a in r["W16"]["answers"]]
    out = {"W16": wvote(w, r["W16"]["scores"]), "M16": vote(w)}
    for m in ("B19", "D19", "R19"):
        x = r["methods"][m]
        out[m] = wvote([key(a) for a in x["answers"]], x["scores"])
    return {m: (k, bool(ok(k)) if k is not None else False) for m, k in out.items()}


def main(outfile, beamdir, rowsdir=None):
    R = {}
    for p in sorted(glob.glob(os.path.join(beamdir, "**", "beam-*.jsonl"), recursive=True)):
        for r in VB.lines(p):
            if r.get("amendment") == "VALUE_AMEND_19" and r.get("engine") == "tree22":   # amendment 22: old-engine rows unread
                R[(r["bench"], r["repo"], r["index"])] = r
    stored = {}
    if rowsdir:
        import value_verify as W
        for b in ("gsm8k", "math"):
            for (repo, i), r in W.rows(b, rowsdir).items():
                stored[(b, repo, i)] = r["methods"]["cot-8"]["paths"]
    out, pooled = {"rows": {}}, {m: [] for m in METHODS}
    for row in sorted({k[:2] for k in R}):
        keys = sorted(k for k in R if k[:2] == row)
        D = [decide(R[k]) for k in keys]
        acc = {m: round(sum(d[m][1] for d in D) / len(D), 4) for m in METHODS}
        tok = {m: round(sum(R[k]["methods"][m]["tokens"] for k in keys) / len(keys), 1) for m in ("B19", "D19", "R19")}
        tok["W16"] = round(sum(R[k]["W16"]["tokens"] for k in keys) / len(keys), 1)
        rep = [R[k]["W16"]["paths"][:8] == stored[k] for k in keys if k in stored]
        C = {m: [d[m][1] for d in D] for m in METHODS}
        out["rows"][f"{row[0]}:{row[1]}"] = {
            "problems": len(keys), "accuracy": acc, "tokens_per_problem": tok,
            "B19_tokens_over_W16": round(tok["B19"] / tok["W16"], 3) if tok["W16"] else None,
            "B19_vs_W16": V.verdict(C["B19"], C["W16"]), "B19_vs_M16": V.verdict(C["B19"], C["M16"]),
            "B19_vs_R19": V.verdict(C["B19"], C["R19"]), "D19_vs_W16": V.verdict(C["D19"], C["W16"]),
            "D19_vs_B19": V.verdict(C["D19"], C["B19"]),
            "replay_first8_identical": [len(rep), sum(rep)]}
        for m in METHODS:
            pooled[m] += C[m]
    want = {"gsm8k:Qwen/Qwen3-0.6B-Base": 160, "gsm8k:Qwen/Qwen3-1.7B-Base": 160, "math:Qwen/Qwen3-1.7B-Base": 100}   # amendment 22 scope (record 5027)
    out["complete"] = {k: v["problems"] for k, v in out["rows"].items()} == want
    for name, a, b in (("B1", "B19", "W16"), ("B2", "B19", "M16"), ("B3", "B19", "R19"), ("B4_D19_vs_W16", "D19", "W16"), ("B4_D19_vs_B19", "D19", "B19")):
        out[name] = V.verdict(pooled[a], pooled[b]) if pooled[a] else None
    equal = all(r["B19_tokens_over_W16"] is not None and r["B19_tokens_over_W16"] <= 1.25 for r in out["rows"].values())
    out["equal_compute"] = equal
    v = lambda x: x and x["verdict"]
    for eng in sorted({R[k].get("engine", "sequential") for k in R}):
        ks = [k for k in sorted(R) if R[k].get("engine", "sequential") == eng]
        Dk = [decide(R[k]) for k in ks]
        out.setdefault("by_engine", {})[eng] = {"problems": len(ks), "B19_vs_W16": V.verdict([d["B19"][1] for d in Dk], [d["W16"][1] for d in Dk])}
    out["outcome"] = ("INCOMPLETE" if not out["complete"] else
                      "SUPPORTED" if v(out["B1"]) == "WIN" and v(out["B3"]) == "WIN" else
                      "REFUTED" if v(out["B1"]) == "LOSS" else "NOT SUPPORTED")
    json.dump(out, open(outfile, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main(*sys.argv[1:4])
