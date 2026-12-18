"""Value amendment 15 (tasks/VALUE_AMEND_15.json): MATH-500 with chain of thought, programs and
trace confidences; the floor, the search and the certified-override decoder.

  python value_math.py run MODEL OUTDIR --shard K --nshards N [--first M] [--bf16]
  python value_math.py check DIR                      alignment and replay controls
  python value_math.py summary OUTFILE DIR            scores every rule (no model is run)

Answers are compared with math-verify; the answers of one problem are clustered by
equivalence and votes are over clusters.
"""
import json, os, re, subprocess, sys, tempfile
import numpy as np
import value as V
from program_limits import limited_source

COT_EXEMPLARS = [
    ("What is the value of $\\frac{3}{4} + \\frac{1}{6}$?",
     "The common denominator is 12. Then $\\frac{3}{4} = \\frac{9}{12}$ and $\\frac{1}{6} = \\frac{2}{12}$, so the sum is $\\frac{11}{12}$. The final answer is $\\boxed{\\frac{11}{12}}$."),
    ("Solve for $x$: $2x + 7 = 19$.",
     "Subtracting 7 from both sides gives $2x = 12$, so $x = 6$. The final answer is $\\boxed{6}$."),
    ("How many positive divisors does $36$ have?",
     "We have $36 = 2^2 \\cdot 3^2$, so the number of divisors is $(2+1)(2+1) = 9$. The final answer is $\\boxed{9}$."),
    ("Find the distance between the points $(1, 2)$ and $(4, 6)$.",
     "The distance is $\\sqrt{(4-1)^2 + (6-2)^2} = \\sqrt{9 + 16} = \\sqrt{25} = 5$. The final answer is $\\boxed{5}$."),
]
PAL_BODIES = [
    "    from fractions import Fraction\n    return Fraction(3, 4) + Fraction(1, 6)",
    "    import sympy\n    x = sympy.symbols('x')\n    return sympy.solve(2 * x + 7 - 19, x)[0]",
    "    n = 36\n    return sum(1 for d in range(1, n + 1) if n % d == 0)",
    "    import sympy\n    return sympy.sqrt((4 - 1) ** 2 + (6 - 2) ** 2)",
]
EXPECTED = ["11/12", "6", "9", "5"]
COT_PREFIX = "".join(f"Problem:\n{q}\n\nSolution:\n{a}\n\n" for q, a in COT_EXEMPLARS)
HEAD = "def solution():\n"
PAL_PREFIX = "".join(f"Problem:\n{q}\n\n{HEAD}{b}\n\n" for (q, _), b in zip(COT_EXEMPLARS, PAL_BODIES))
STOPS = ("\n\nProblem:",)
MAX_NEW = 512
REPLAY = 3


def load(first=None):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
    rows = [json.loads(l) for l in open(p) if l.strip()]
    assert len(rows) == 500, len(rows)
    out = [{"index": i, "problem": r["problem"], "gold": r["answer"], "level": r.get("level"), "subject": r.get("subject"),
            "data_sha256": V.sha256_file(p)} for i, r in enumerate(rows)]
    return out[:first] if first else out


def boxed(text):
    """Content of the last \\boxed{...}, brace-matched, or None."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j:k].strip()
    return None


def cut_text(text):
    for s in STOPS:
        i = text.find(s)
        if i >= 0:
            text = text[:i]
    return text


def execute(body):
    """str(solution()) of HEAD + body, or None. Sandbox as VALUE_AMEND_9 (sympy importable)."""
    src = HEAD + body + "\n\nprint(str(solution()))\n"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "p.py")
        with open(f, "w") as stream:
            stream.write(limited_source(src, 5))
        try:
            r = subprocess.run([sys.executable, "-I", f], cwd=d, env={}, capture_output=True, timeout=10, text=True)
        except subprocess.TimeoutExpired:
            return None
    if r.returncode != 0:
        return None
    out = r.stdout.strip().splitlines()
    return out[-1].strip()[:200] if out and out[-1].strip() else None


def cot_finish(lm, p):
    p.text = lm.decode(p.tokens)
    p.answer = boxed(cut_text(p.text))
    p.ans_tokens = len(p.tokens)


def pal_finish(lm, p):
    p.text = lm.decode(p.tokens)
    p.program = cut_text(p.text).rstrip()
    p.answer = execute(p.program)
    p.ans_tokens = len(p.tokens)


def run(model, outdir, shard, nshards, first=None, bf16=False, threads=4):
    import value_eos_run as E                  # end-of-document stop (patches V.run_path)
    import value_conf as CF
    V.MAX_NEW = MAX_NEW
    os.makedirs(outdir, exist_ok=True)
    probs = [p for k, p in enumerate(load(first)) if k % nshards == shard]
    if bf16:
        import value_code as C
        lm = E.patch(C.HF16(model, threads))
    else:
        lm = E.patch(V.HF(model, threads))
    path = os.path.join(outdir, f"math-{model.replace('/', '_')}-shard{shard}.jsonl")
    done = {json.loads(l)["index"] for l in open(path) if l.strip()} if os.path.exists(path) else set()
    for n, pr in enumerate(probs):
        i = pr["index"]
        if i in done:
            continue
        rec = {"index": i, "gold": pr["gold"], "level": pr["level"], "subject": pr["subject"], "repo": model,
               "amendment": "VALUE_AMEND_15", "machine": V.machine(), "inputs": lm.inputs, "data_sha256": pr["data_sha256"],
               "methods": {}, "conf": {}}
        for side, prompt, fin, seed in (("cot", COT_PREFIX + f"Problem:\n{pr['problem']}\n\nSolution:\n", cot_finish, 1000),
                                        ("pal", PAL_PREFIX + f"Problem:\n{pr['problem']}\n\n{HEAD}", pal_finish, 2000)):
            V.STOPS, V.finish = STOPS, fin
            ids = lm.encode(prompt)
            state = lm.extend(None, ids)
            g, _ = V.run_path(lm, state, [], [], "greedy")
            ps = [V.run_path(lm, state, [], [], "sample", np.random.default_rng(seed * i + j))[0] for j in range(8)]
            rec["methods"][side + "-greedy"] = {"paths": [g.tokens], "answers": [g.answer]}
            rec["methods"][side + "-8"] = {"paths": [q.tokens for q in ps], "answers": [q.answer for q in ps]}
            if side == "pal":
                rec["methods"]["pal-8"]["programs"] = [q.program for q in ps]
            rec["conf"][side + "-greedy"] = CF.score_paths(lm, ids, [g.tokens])
            rec["conf"][side + "-8"] = CF.score_paths(lm, ids, [q.tokens for q in ps])
            if n < REPLAY:
                g2, _ = V.run_path(lm, lm.extend(None, ids), [], [], "greedy")
                rec.setdefault("replay_identical", {})[side] = g2.tokens == g.tokens
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(i, rec["methods"]["cot-greedy"]["answers"][0], "|", pr["gold"], flush=True)


# ---------------------------------------------------------------- scoring (no model)
def rows_of(d):
    from evaluation_integrity import load_unique
    return load_unique(d, "math-*.jsonl", lambda r: (r["repo"], r["index"]),
                       lambda r: r.get("amendment") == "VALUE_AMEND_15")


def check(d):
    R = rows_of(d)
    rates = [c["argmax_rate"] for r in R.values() for s in ("cot-greedy", "pal-greedy") for c in r["conf"][s] if c]
    rep = [v for r in R.values() for v in (r.get("replay_identical") or {}).values()]
    low = sum(x < 0.99 for x in rates)
    # log record 5014: float32 rows must pass; bfloat16 rows (whole-prefix vs cached bf16 argmaxes) are reported only
    f32 = [c["argmax_rate"] for r in R.values() if (r.get("inputs") or {}).get("dtype", "float32") == "float32"
           for s in ("cot-greedy", "pal-greedy") for c in r["conf"][s] if c]
    low32 = sum(x < 0.99 for x in f32)
    print(json.dumps({"rows": len(R), "greedy_paths": len(rates), "below_0.99": low, "float32_paths": len(f32),
                      "float32_below_0.99": low32, "replay": [len(rep), sum(rep)]}))
    rates, low = f32, low32
    if not rates or low > 0.01 * len(rates):
        raise SystemExit("teacher-forced pass is not aligned with the generated greedy paths")
    if not rep or not all(rep):
        raise SystemExit("replay control failed")


class Clusters:
    """Per-problem answer clusters by math-verify equivalence; ids are floats for value_search."""

    def __init__(self, gold):
        from math_verify import parse
        self.parse = parse
        self.gold = self._p(gold)
        self.reps, self.parsed, self.cache = [], [], {}
        self.correct_cache = {}

    def _p(self, s):
        try:
            return self.parse(f"${s}$")
        except Exception:
            return []

    def _eq(self, a, b, sa, sb):
        from math_verify import verify
        if sa.strip() == sb.strip():
            return True
        try:
            return bool(a) and bool(b) and verify(a, b, timeout_seconds=3)
        except Exception:
            return False

    def id(self, s):
        if s is None:
            return None
        if s in self.cache:
            return self.cache[s]
        p = self._p(s)
        for k, (rs, rp) in enumerate(zip(self.reps, self.parsed)):
            if self._eq(rp, p, rs, s):
                self.cache[s] = float(k)
                return float(k)
        self.reps.append(s); self.parsed.append(p)
        self.cache[s] = float(len(self.reps) - 1)
        return self.cache[s]

    def correct(self, cid):
        if cid is None:
            return False
        k = int(cid)
        if k in self.correct_cache:
            return self.correct_cache[k]
        try:
            answer = bool(self.gold) and bool(self.parsed[k]) and bool(__import__("math_verify").verify(self.gold, self.parsed[k], timeout_seconds=3))
        except Exception:
            answer = False
        # Every rule asks the same question of the same immutable gold and
        # representative. Rechecking 258 times adds no independent evidence.
        self.correct_cache[k] = answer
        return answer


def ntok(p):
    e = next((k for k, x in enumerate(p) if x in (151643, 151645)), None)
    return len(p) if e is None else e + 1


def summary(outfile, d):
    import value_search as S
    import value_certify as K
    import evaluation_integrity as E
    R = rows_of(d)
    if not R:
        raise ValueError("no MATH observations to score")
    repos = sorted({k[0] for k in R})
    space = [x for x in S.rule_space(S.CONF11) if x[0] in ("cot8", "pal8", "mix8", "cot8+pal8")]
    rules = {S.name(x): x for x in space}
    rules.update({f: r for f, r in S.FLOOR.items()})
    rules.update({f + "@16": r for f, r in S.FLOOR16.items()})
    floor8, floor16 = list(S.FLOOR), [f + "@16" for f in S.FLOOR16]
    res = {}
    for k in sorted(R):
        r = R[k]
        cl = Clusters(r["gold"])
        def T(side, j, fmt):
            m = r["methods"][side + "-8"]
            return (cl.id(m["answers"][j]), r["conf"][side + "-8"][j], fmt, ntok(m["paths"][j]))
        C8 = [T("cot", j, "cot") for j in range(8)]
        P8 = [T("pal", j, "pal") for j in range(8)]
        tr = {"cot8": C8, "pal8": P8, "mix8": C8[:4] + P8[:4], "cot8+pal8": C8 + P8}
        out = {nm: (cl.correct(S.aggregate(tr[pool], a)), sum(x[3] for x in tr[pool]), S.aggregate(tr[pool], a)) for nm, (pool, a) in rules.items()}
        pal_ids = {x[0] for x in P8 if x[0] is not None}
        cert = {x[0] for x in C8 if x[0] is not None and x[0] in pal_ids}
        res[k] = {"rules": out, "tr": tr, "cert": cert, "cl": cl,
                  "greedy": {s: cl.correct(cl.id(r["methods"][s + "-greedy"]["answers"][0])) for s in ("cot", "pal")}}
    sel_repo = "Qwen/Qwen3-1.7B-Base"
    dev = [k for k in res if k[0] == sel_repo and k[1] % 2 == 0]
    if not dev:
        raise ValueError("no declared 1.7B development observations; cannot fit the frozen rules")
    test = {repo: [k for k in res if k[0] == repo and (repo != sel_repo or k[1] % 2 == 1)] for repo in repos}

    def pick(cands, on):
        return max(cands, key=lambda nm: (sum(res[k]["rules"][nm][0] for k in on), -sum(res[k]["rules"][nm][1] for k in on), -cands.index(nm)))
    out = {"problems": {repo: sum(k[0] == repo for k in res) for repo in repos}, "rows": {}}
    base = pick(floor8 + floor16, dev)
    sel16 = pick([S.name(x) for x in space if S.CLASS[x[0]] == 16], dev)
    sel8 = pick([S.name(x) for x in space if S.CLASS[x[0]] == 8], dev)
    out["frozen"] = {"decoder_base": base, "search_16": sel16, "search_8": sel8}
    pa, pb, pc, pd, pr, pw = [], [], [], [], 0, 0
    qa, qb, qc, qd, qr, qw = [], [], [], [], 0, 0
    for repo in repos:
        T_ = test[repo]
        acc = lambda nm: sum(res[k]["rules"][nm][0] for k in T_) / len(T_)
        tok = lambda nm: sum(res[k]["rules"][nm][1] for k in T_) / len(T_)
        fl = max(floor8 + floor16, key=lambda nm: (acc(nm), -tok(nm)))
        fl16 = max(floor16, key=lambda nm: (acc(nm), -tok(nm)))
        D, B = [], []
        right = wrong = ov = 0
        for k in T_:
            x = res[k]
            b = x["rules"][base][2]
            dk = K.decode(b, x["cert"], x["tr"]["cot8"], x["tr"]["pal8"])
            ok_d, ok_b = x["cl"].correct(dk), x["cl"].correct(b)
            D.append(ok_d); B.append(ok_b)
            if dk != b:
                ov += 1
                right += ok_d and not ok_b
                wrong += ok_b and not ok_d
        F = [res[k]["rules"][fl][0] for k in T_]
        S16 = [res[k]["rules"][sel16][0] for k in T_]
        F16 = [res[k]["rules"][fl16][0] for k in T_]
        v1 = V.verdict(D, F); v1["bar_3pt"] = v1["verdict"] == "WIN" and v1["diff"] >= 0.03
        out["rows"][repo] = {"test_problems": len(T_), "best_floor": fl, "best_floor16": fl16,
                             "accuracy": {"decoder": round(sum(D) / len(T_), 4), "decoder_base": round(sum(B) / len(T_), 4),
                                          "floor": round(acc(fl), 4), "search_16": round(acc(sel16), 4), "search_8": round(acc(sel8), 4),
                                          "cot_greedy": round(sum(res[k]["greedy"]["cot"] for k in T_) / len(T_), 4),
                                          "pal_greedy": round(sum(res[k]["greedy"]["pal"] for k in T_) / len(T_), 4)},
                             "floor_rules": {nm: round(acc(nm), 4) for nm in floor8 + floor16},
                             "certified_problems": sum(bool(res[k]["cert"]) for k in T_),
                             "overrides": ov, "overrides_right": right, "overrides_wrong": wrong,
                             "M1_vs_floor": v1, "M2_search16_vs_floor16": V.verdict(S16, F16),
                             "decoder_vs_base": V.verdict(D, B),
                             "gamed_test_pick": max([S.name(x) for x in space], key=lambda nm: (acc(nm), -tok(nm)))}
        pa += D; pb += F; pc += S16; pd += F16; pr += right; pw += wrong
        if "4B" not in repo:                       # log record 5014: claims must also hold without the 4B row
            qa += D; qb += F; qc += S16; qd += F16; qr += right; qw += wrong
    out["pooled_M1"] = V.verdict(pa, pb)
    out["pooled_M2"] = V.verdict(pc, pd)
    out["pooled_M1_without_4B"] = V.verdict(qa, qb)
    out["pooled_M2_without_4B"] = V.verdict(qc, qd)
    out["override_precision_p"] = round(K.binom_one_sided(pr, pr + pw), 5)
    out["overrides_right"], out["overrides_wrong"] = pr, pw
    expected = {repo: E.expected_indices("math", repo) for repo in E.MODELS[1:]}
    observed = {repo: [i for r, i in R if r == repo] for repo in repos}
    out["coverage"] = E.coverage(observed, expected)
    out["phase_validation"] = {repo: E.validate_phase([r for (rp, _), r in R.items() if rp == repo],
                                                       "math", repo, expected.get(repo, [])) for repo in repos}
    replay = {repo: [v for (rp, _), r in R.items() if rp == repo
                     for v in (r.get("replay_identical") or {}).values()] for repo in repos}
    rates = [c["argmax_rate"] for r in R.values() for side in ("cot-greedy", "pal-greedy")
             for c in r["conf"][side] if c]
    out["replay_control"] = {repo: {"comparisons": len(v), "identical": sum(v)} for repo, v in replay.items()}
    out["alignment_control"] = {"greedy_paths": len(rates), "below_0.99": sum(x < 0.99 for x in rates)}
    out["complete"] = out["coverage"]["complete"] and all(v["complete"] for v in out["phase_validation"].values())
    out["controls_pass"] = bool(replay) and all(len(v) >= 6 and all(v) for v in replay.values()) and bool(rates) and sum(x < 0.99 for x in rates) <= 0.01 * len(rates)
    out["claim_scope"] = "Partial diagnostics are allowed; primary claims require exact declared coverage and the recorded replay/alignment controls."
    out["agreement_is_proof_of_correctness"] = False
    rows = [x["M1_vs_floor"] for x in out["rows"].values()]
    out["override_precision_p_without_4B"] = round(K.binom_one_sided(qr, qr + qw), 5)
    admissible = out["complete"] and out["controls_pass"]
    out["M1_primary"] = admissible and out["pooled_M1"]["verdict"] == "WIN" and out["pooled_M1_without_4B"]["verdict"] == "WIN" and not any(x["verdict"] == "LOSS" for x in rows)
    out["M2"] = admissible and out["pooled_M2"]["verdict"] == "WIN" and out["pooled_M2_without_4B"]["verdict"] == "WIN"
    out["M3"] = admissible and pr > pw and out["override_precision_p"] < 0.05 and qr > qw and out["override_precision_p_without_4B"] < 0.05
    json.dump(out, open(outfile, "w"), indent=1)
    print(json.dumps(out))


def selftest():
    """The exemplar programs return the exemplar answers in the sandbox; boxed() matches braces."""
    got = [execute(b) for b in PAL_BODIES]
    assert got == EXPECTED, got
    assert boxed("x \\boxed{\\frac{1}{2}} y \\boxed{3}") == "3"
    assert boxed("\\boxed{\\frac{a}{b}}") == "\\frac{a}{b}"
    assert boxed("no box") is None
    for _, a in COT_EXEMPLARS:
        assert boxed(a) is not None
    print("selftest ok", got)


def main():
    a = sys.argv[1:]
    if a[0] == "selftest":
        return selftest()
    if a[0] == "check":
        return check(a[1])
    if a[0] == "summary":
        return summary(a[1], a[2])
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    run(a[1], a[2], int(opt("--shard", 0)), int(opt("--nshards", 1)), int(opt("--first")) if opt("--first") else None,
        "--bf16" in a, int(opt("--threads", 4)))


if __name__ == "__main__":
    main()
