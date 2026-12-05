"""Value amendment 14 (tasks/VALUE_AMEND_14.json): the certified-override decoder.

  python value_certify.py OUTFILE FRESHDIR CONFDIR COTDIR PALDIR

A certified answer is one that an executed program (PAL) returns and a chain of
thought reaches with at least one arithmetic equation, every one exact. The
decoder keeps the base rule's answer unless the base answer is uncertified and
another answer is certified (lean/Prlm/Certify.lean). The base is frozen per
model on the 400 original problems before any fresh row is read. No model is run.
"""
import json, math, re, sys
import value as V
import value_portfolio as P
import value_search as S
import value_fresh as F

BASES = dict(S.FLOOR)
BASES.update({f + "@16": r for f, r in S.FLOOR16.items()})
ORDER = list(S.FLOOR) + [f + "@16" for f in S.FLOOR16]


def checked(text):
    """(number of arithmetic equations, all exact) for a chain of thought, as value_portfolio.equations_ok."""
    for e in ("<|endoftext|>", "<|im_end|>"):
        text = text.split(e)[0]
    t = V.truncate(text)
    n = 0
    for m in P.EQ.finditer(t):
        lhs, rhs = m.group(1).strip(), m.group(2)
        if not re.search(r"\d\s*[-+*/x×]\s*\(?\s*\$?\d", lhs):
            continue
        expr = lhs.replace(",", "").replace("$", "").replace("×", "*").replace("x", "*")
        expr = re.sub(r"^[^\d(]*", "", expr)
        try:
            val = P.arith(expr)
            want = float(rhs.replace(",", ""))
        except Exception:
            continue
        n += 1
        if abs(val - want) > 1e-6 * max(1.0, abs(want)):
            return n, False
    return n, True


def certified_set(cot_ans, cot_ok, pal_ans, need_check=True):
    pal = {round(a, 6) for a in pal_ans if a is not None}
    return {round(a, 6) for a, ok in zip(cot_ans, cot_ok) if a is not None and (ok or not need_check) and round(a, 6) in pal}


def decode(base_ans, cert, cot8, pal8, always=False):
    """The decoder of the contract; cot8/pal8 are value_search traces (answer, conf, fmt, tokens)."""
    b = None if base_ans is None else round(base_ans, 6)
    if not cert or (b in cert and not always):
        return base_ans
    support, conf, first = {}, {}, {}
    for i, (a, c, _, _) in enumerate(cot8 + pal8):
        if a is None or round(a, 6) not in cert:
            continue
        k = round(a, 6)
        support[k] = support.get(k, 0) + 1
        conf[k] = conf.get(k, 0.0) + (c["mean"] if c else 0.0)
        first.setdefault(k, i)
    return max(support, key=lambda k: (support[k], conf[k], -first[k]))


def binom_one_sided(k, n):
    """P(X >= k) for X ~ Bin(n, 1/2)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0


def score(rows):
    """rows: list of dicts {key, gold, cot8, pal8, cot_ok}; returns per-rule correctness and tokens."""
    out = {}
    for r in rows:
        res = {}
        tr = {"cot8": r["cot8"], "pal8": r["pal8"], "cot8+pal8": r["cot8"] + r["pal8"]}
        for nm, (pool, a) in BASES.items():
            res[nm] = (S.aggregate(tr[pool], a), sum(x[3] for x in tr[pool]))
        ca, pa = [x[0] for x in r["cot8"]], [x[0] for x in r["pal8"]]
        r["cert"] = certified_set(ca, r["cot_ok"], pa)
        r["cert_noeq"] = certified_set(ca, r["cot_ok"], pa, need_check=False)
        r["res"] = res
        out[r["key"]] = r
    return out


def main(outfile, freshdir, confdir, cotdir, paldir, expect_old=400, expect_new=400):
    conf = S.load(confdir, lambda r: (r["repo"], r["index"]) if r.get("amendment") == "VALUE_AMEND_10" else None)
    cot = S.load(cotdir, lambda r: (r["inputs"]["repo"], r["index"]) if r.get("task", "gsm8k") == "gsm8k" else None)
    pal = S.load(paldir, lambda r: (r["inputs"]["repo"], r["index"]) if r.get("task") == "pal" else None)
    dec = P.tokenizer("Qwen/Qwen3-0.6B-Base")
    old = []
    for k in sorted(kk for kk in conf if kk in cot and kk in pal):
        t = S.traces(cot[k], pal[k], conf[k])
        ok = [checked(dec(p)) for p in cot[k]["methods"]["sc-8"]["paths"]]
        old.append({"key": k, "gold": cot[k]["gold"], "cot8": t["cot8"], "pal8": t["pal8"], "cot_ok": [n > 0 and g for n, g in ok]})
    repos = sorted({r["key"][0] for r in old})
    for repo in repos:
        assert sum(r["key"][0] == repo for r in old) == expect_old, ("incomplete original rows", repo)
    old = score(old)
    # 1. freeze the base per model on the original problems (no fresh row read yet)
    frozen = {}
    for repo in repos:
        ks = [k for k in old if k[0] == repo]
        sc = {nm: (sum(V.same(old[k]["res"][nm][0], old[k]["gold"]) for k in ks), -sum(old[k]["res"][nm][1] for k in ks), -ORDER.index(nm)) for nm in ORDER}
        frozen[repo] = max(ORDER, key=lambda nm: sc[nm])
    print("=== FROZEN_BASE", json.dumps(frozen), flush=True)
    # 2. fresh problems
    fr = S.load(freshdir, lambda r: (r["repo"], r["index"]) if r.get("amendment") == "VALUE_AMEND_12" else None)
    new = []
    for k in sorted(fr):
        t = F.fresh_traces(fr[k])
        ok = [checked(dec(p)) for p in fr[k]["methods"]["cot-8"]["paths"]]
        new.append({"key": k, "gold": fr[k]["gold"], "cot8": t["cot8"], "pal8": t["pal8"], "cot_ok": [n > 0 and g for n, g in ok]})
    for repo in repos:
        assert sum(r["key"][0] == repo for r in new) == expect_new, ("incomplete fresh rows", repo)
    new = score(new)

    def evaluate(R, label):
        out = {"rows": {}}
        pa, pb, pr, pw = [], [], 0, 0
        for repo in repos:
            ks = sorted(k for k in R if k[0] == repo)
            base = frozen[repo]
            g = {k: R[k]["gold"] for k in ks}
            d = {k: decode(R[k]["res"][base][0], R[k]["cert"], R[k]["cot8"], R[k]["pal8"]) for k in ks}
            d_noeq = {k: decode(R[k]["res"][base][0], R[k]["cert_noeq"], R[k]["cot8"], R[k]["pal8"]) for k in ks}
            d_alw = {k: decode(R[k]["res"][base][0], R[k]["cert"], R[k]["cot8"], R[k]["pal8"], always=True) for k in ks}
            acc = lambda f: [V.same(f[k], g[k]) for k in ks]
            rule = lambda nm: {k: R[k]["res"][nm][0] for k in ks}
            tok = lambda nm: sum(R[k]["res"][nm][1] for k in ks) / len(ks)
            floor = max(ORDER, key=lambda nm: (sum(acc(rule(nm))), -tok(nm)))
            A, B, Bs = acc(d), acc(rule(floor)), acc(rule(base))
            ov = [k for k in ks if d[k] is not R[k]["res"][base][0]]      # decode returns the base object itself unless it overrides
            right = sum(V.same(d[k], g[k]) and not V.same(R[k]["res"][base][0], g[k]) for k in ov)
            wrong = sum(not V.same(d[k], g[k]) and V.same(R[k]["res"][base][0], g[k]) for k in ov)
            v = V.verdict(A, B)
            v["bar_3pt"] = v["verdict"] == "WIN" and v["diff"] >= 0.03
            out["rows"][repo] = {
                "problems": len(ks), "base": base, "best_floor": floor,
                "accuracy": {"D": round(sum(A) / len(ks), 4), "floor": round(sum(B) / len(ks), 4), "base": round(sum(Bs) / len(ks), 4),
                             "no_equation_check": round(sum(acc(d_noeq)) / len(ks), 4), "always_override": round(sum(acc(d_alw)) / len(ks), 4)},
                "floor_rules": {nm: round(sum(acc(rule(nm))) / len(ks), 4) for nm in ORDER},
                "certified_problems": sum(bool(R[k]["cert"]) for k in ks),
                "base_certified": sum(R[k]["res"][base][0] is not None and round(R[k]["res"][base][0], 6) in R[k]["cert"] for k in ks),
                "certified_answer_correct_rate": round(sum(any(V.same(a, g[k]) for a in R[k]["cert"]) and len(R[k]["cert"]) == 1 for k in ks)
                                                       / max(1, sum(len(R[k]["cert"]) == 1 for k in ks)), 4),
                "overrides": len(ov), "overrides_right": right, "overrides_wrong": wrong,
                "K1_vs_floor": v, "K3_vs_base": V.verdict(A, Bs),
                "token_ratio_vs_floor": round(tok("F0@16") / tok(floor), 3) if tok(floor) else None}
            pa += A; pb += B; pr += right; pw += wrong
        out["pooled_vs_floor"] = V.verdict(pa, pb)
        out["overrides_right"], out["overrides_wrong"] = pr, pw
        out["override_precision_p"] = round(binom_one_sided(pr, pr + pw), 5)
        rows = [x["K1_vs_floor"] for x in out["rows"].values()]
        out["K1_primary"] = out["pooled_vs_floor"]["verdict"] == "WIN" and not any(x["verdict"] == "LOSS" for x in rows)
        out["K2"] = pr > pw and out["override_precision_p"] < 0.05
        out["label"] = label
        return out

    res = {"frozen_base": frozen, "fresh": evaluate(new, "fresh (claims)"), "original": evaluate(old, "original (base selected here; not a claim)")}
    res["K1_primary"], res["K2"] = res["fresh"]["K1_primary"], res["fresh"]["K2"]
    json.dump(res, open(outfile, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main(*sys.argv[1:6])
