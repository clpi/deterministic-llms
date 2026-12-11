"""Value amendment 16 (tasks/VALUE_AMEND_16.json, record 5008): problem-only checkers and
code-based self-verification.

  python value_verify.py run BENCH MODEL ROWSDIR OUTDIR --shard K --nshards N [--bf16]
  python value_verify.py summary OUTFILE VERIFYDIR FRESHDIR MATHDIR
  python value_verify.py selftest

run: for each stored row of BENCH (gsm8k: the unseen problems of VALUE_AMEND_12; math: the
rows of VALUE_AMEND_15), 8 sampled checker programs from the problem alone and one greedy
verification program per CoT sample trace (Zhou et al. 2023), each executed in the sandbox.
summary: F7 (verification-weighted vote) joins the floor; D16 (CodeT dual agreement, Chen et
al. 2022, with the problem-only checkers) is scored against the per-row best floor rule.
"""
import glob, json, os, resource, secrets, subprocess, sys, tempfile
import numpy as np
import value as V

GSM_CHECK = ["    return 15 + answer == 21",
             "    return answer - 2 == 3",
             "    return 32 + 42 - answer == 35",
             "    return 20 - answer == 12"]
GSM_TRUE = [6.0, 5.0, 39.0, 8.0]
GSM_CSV = [  # (exemplar, solution text, verify body); returns True, False, True, False
    (0, "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6.",
     "    answer = 6\n    return 15 + answer == 21"),
    (1, "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 6. The answer is 6.",
     "    answer = 6\n    return answer - 2 == 3"),
    (2, "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39.",
     "    answer = 39\n    return 32 + 42 - answer == 35"),
    (3, "Jason started with 20 lollipops. He gave some to Denny and now has 12. So he gave Denny 20 + 12 = 32. The answer is 32.",
     "    answer = 32\n    return 20 - answer == 12")]
MATH_CHECK = ["    import sympy\n    return sympy.simplify(answer - sympy.Rational(3, 4) - sympy.Rational(1, 6)) == 0",
              "    import sympy\n    return sympy.simplify(2 * answer + 7 - 19) == 0",
              "    return answer == sum(1 for d in range(1, 37) if 36 % d == 0)",
              "    import sympy\n    return answer > 0 and sympy.simplify(answer ** 2 - ((4 - 1) ** 2 + (6 - 2) ** 2)) == 0"]
MATH_TRUE = ["\\frac{11}{12}", "6", "9", "5"]
MATH_WRONG = ["\\frac{1}{2}", "7", "10", "6"]
MATH_CSV = [
    (0, "The common denominator is 12. Then $\\frac{3}{4} = \\frac{9}{12}$ and $\\frac{1}{6} = \\frac{2}{12}$, so the sum is $\\frac{11}{12}$. The final answer is $\\boxed{\\frac{11}{12}}$.",
     "    from fractions import Fraction\n    answer = Fraction(11, 12)\n    return answer - Fraction(1, 6) == Fraction(3, 4)"),
    (1, "Adding 7 to both sides gives $2x = 26$, so $x = 13$. The final answer is $\\boxed{13}$.",
     "    x = 13\n    return 2 * x + 7 == 19"),
    (2, "We have $36 = 2^2 \\cdot 3^2$, so the number of divisors is $(2+1)(2+1) = 9$. The final answer is $\\boxed{9}$.",
     "    answer = 9\n    return answer == len([d for d in range(1, 37) if 36 % d == 0])"),
    (3, "The distance is $(4-1) + (6-2) = 7$. The final answer is $\\boxed{7}$.",
     "    d = 7\n    return d ** 2 == (4 - 1) ** 2 + (6 - 2) ** 2")]
CSV_EXPECT = [True, False, True, False]
CSV_W = {True: 1.0, None: 0.5, False: 0.2}          # Zhou et al. 2023, verification-weighted voting
CSV_U = {True: 10, None: 5, False: 2}               # the same weights in exact integer units (ties stay ties)
MAX_NEW = 256
N_CHECK = 8


def gsm_questions():
    import value_fresh as F
    return {p["index"]: p["question"] for p in F.fresh_problems()}


def math_questions():
    import value_math as M
    return {p["index"]: p["problem"] for p in M.load()}


def prompts(bench):
    """(checker prefix, checker head(q), csv prefix, csv head(q, solution), stops)."""
    if bench == "gsm8k":
        qs = [q for q, _ in V.EXEMPLARS[:4]]
        ck = "".join(f"Q: {q}\n\ndef check(answer):\n{b}\n\n\n" for q, b in zip(qs, GSM_CHECK))
        cv = "".join(f"Q: {qs[e]}\nA: {s}\nVerify the answer with code.\n\ndef verify():\n{b}\n\n\n" for e, s, b in GSM_CSV)
        return (ck, lambda q: f"Q: {q}\n\ndef check(answer):\n", cv,
                lambda q, s: f"Q: {q}\nA: {s}\nVerify the answer with code.\n\ndef verify():\n", ("\nQ:", "\n\n\n"))
    import value_math as M
    qs = [q for q, _ in M.COT_EXEMPLARS]
    ck = "".join(f"Problem:\n{q}\n\ndef check(answer):\n{b}\n\n" for q, b in zip(qs, MATH_CHECK))
    cv = "".join(f"Problem:\n{qs[e]}\n\nSolution:\n{s}\n\nVerify the answer with code.\n\ndef verify():\n{b}\n\n" for e, s, b in MATH_CSV)
    return (ck, lambda q: f"Problem:\n{q}\n\ndef check(answer):\n", cv,
            lambda q, s: f"Problem:\n{q}\n\nSolution:\n{s}\n\nVerify the answer with code.\n\ndef verify():\n", ("\n\nProblem:", "\nProblem:"))


def cut(text, stops):
    for s in stops:
        i = text.find(s)
        if i >= 0:
            text = text[:i]
    return text.rstrip()


# ---------------------------------------------------------------- sandbox (VALUE_AMEND_9 limits)
# The generated program and the result marker reach the child on stdin, never in its source file.
# The program runs in its own namespace with stdout and stderr sent to /dev/null; only the wrapper
# writes one result line, on a descriptor saved before the program runs, and a second marker line
# voids the run. Code written to forge a result would have to hunt the wrapper's frames or open
# descriptors on purpose; honest code (prints, exits, loops, errors) cannot produce a false result.
RUNNER = """import json, os, signal, sys
def _main():
    spec = json.loads(sys.stdin.read())
    out = os.dup(1)
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    os.dup2(null, 2)
    def alarm(*a):
        raise TimeoutError()
    signal.signal(signal.SIGPROF, alarm)
    def cand(k, s):
        if k == "f":
            return float(s)
        if k == "y":   # our own sympy.srepr of the parsed answer, evaluated inside this sandbox process
            import sympy
            return eval(s, dict(vars(sympy)))
        return s
    def b(r):
        if isinstance(r, bool):
            return "T" if r else "F"
        if type(r).__name__ in ("BooleanTrue", "BooleanFalse", "bool_"):   # sympy's and numpy's bools
            return "T" if bool(r) else "F"
        return "N"
    ns = {"__name__": "__generated__"}
    res = []
    try:
        signal.setitimer(signal.ITIMER_PROF, 5)
        exec(compile(spec["program"], "<generated>", "exec"), ns)
        signal.setitimer(signal.ITIMER_PROF, 0)
        f = ns[spec["entry"]]
    except BaseException:
        signal.setitimer(signal.ITIMER_PROF, 0)
        f = None
    for k, s in spec["cands"]:
        try:
            signal.setitimer(signal.ITIMER_PROF, 5)
            r = b(f(cand(k, s)) if spec["entry"] == "check" else f()) if f is not None else "N"
        except BaseException:
            r = "N"
        signal.setitimer(signal.ITIMER_PROF, 0)
        res.append(r)
    os.write(out, (spec["m"] + " " + "".join(res) + "\\n").encode())
    os._exit(0)
_main()
"""


def _sandbox(spec, n):
    def lim():
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        resource.setrlimit(resource.RLIMIT_CPU, (5 * (n + 2), 5 * (n + 2)))
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "p.py")
        open(f, "w").write(RUNNER)
        try:
            r = subprocess.run([sys.executable, "-I", f], cwd=d, env={}, input=json.dumps(spec), capture_output=True,
                               timeout=10 + 6 * n, preexec_fn=lim, text=True)
            return r.stdout
        except subprocess.TimeoutExpired:
            return ""


def _marks(out, m, n):
    lines = [l.split() for l in out.splitlines() if l.startswith(m + " ")]
    if len(lines) != 1 or len(lines[0]) != 2 or len(lines[0][1]) != n:
        return [None] * n                     # missing, duplicated or malformed: no result
    return [{"T": True, "F": False}.get(x) for x in lines[0][1]]


def run_checker(program, cands):
    """program = 'def check(answer):...'; cands = [(kind, text)]; one result per candidate."""
    if not cands:
        return []
    m = "@@" + secrets.token_hex(8)
    return _marks(_sandbox({"program": program, "entry": "check", "cands": [list(c) for c in cands], "m": m}, len(cands)), m, len(cands))


def run_verify(program):
    m = "@@" + secrets.token_hex(8)
    return _marks(_sandbox({"program": program, "entry": "verify", "cands": [["s", ""]], "m": m}, 1), m, 1)[0]


def math_cand(rep):
    """(kind, text) for a MATH cluster representative: the srepr of math-verify's sympy parse, or the raw string."""
    import sympy
    from math_verify import parse
    try:
        for x in parse(f"${rep}$"):
            if isinstance(x, sympy.Basic):
                return ("y", sympy.srepr(x))
    except Exception:
        pass
    return ("s", rep)


# ---------------------------------------------------------------- clusters of one stored row
def gsm_clusters(r):
    keys = []
    for side in ("cot-8", "pal-8"):
        for a in r["methods"][side]["answers"]:
            if a is not None and round(a, 6) not in keys:
                keys.append(round(a, 6))
    return keys, [("f", repr(float(k))) for k in keys]


def math_clusters(r):
    import value_math as M
    cl = M.Clusters(r["gold"])
    for side in ("cot-8", "pal-8"):
        for a in r["methods"][side]["answers"]:
            cl.id(a)
    return list(cl.reps), [math_cand(s) for s in cl.reps]


def rows(bench, d):
    if bench == "gsm8k":
        pat, amend = "fresh-*.jsonl", "VALUE_AMEND_12"
    else:
        pat, amend = "math-*.jsonl", "VALUE_AMEND_15"
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "**", pat), recursive=True)):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                if r.get("amendment") == amend:
                    out[(r["repo"], r["index"])] = r
    return out


def run(bench, model, rowsdir, outdir, shard, nshards, bf16=False, threads=4):
    import value_eos_run as E                  # end-of-document stop (patches V.run_path)
    V.MAX_NEW = MAX_NEW
    R = {k[1]: r for k, r in rows(bench, rowsdir).items() if k[0] == model}
    idx = sorted(R)
    assert len(idx) == (400 if bench == "gsm8k" else (100 if "4B" in model else 500)), ("incomplete rows", model, len(idx))
    nxt = {i: idx[(k + 1) % len(idx)] for k, i in enumerate(idx)}
    Q = gsm_questions() if bench == "gsm8k" else math_questions()
    clus = gsm_clusters if bench == "gsm8k" else math_clusters
    ck_pre, ck_head, cv_pre, cv_head, stops = prompts(bench)
    if bf16:
        import value_code as C
        lm = E.patch(C.HF16(model, threads))
    else:
        lm = E.patch(V.HF(model, threads))

    def fin(lm_, p):
        p.text = lm_.decode(p.tokens)
        p.body = cut(p.text, stops)
    V.STOPS, V.finish = stops, fin
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"verify-{bench}-{model.replace('/', '_')}-shard{shard}.jsonl")
    done = {json.loads(l)["index"] for l in open(path) if l.strip()} if os.path.exists(path) else set()
    for k, i in enumerate(idx):
        if k % nshards != shard or i in done:
            continue
        r = R[i]
        keys, cands = clus(r)
        nkeys, ncands = clus(R[nxt[i]])
        ids = lm.encode(ck_pre + ck_head(Q[i]))
        state = lm.extend(None, ids)
        checkers = []
        for j in range(N_CHECK):
            p, _ = V.run_path(lm, state, [], [], "sample", np.random.default_rng(3000 * i + j))
            prog = "def check(answer):\n" + p.body
            checkers.append({"tokens": len(p.tokens), "program": prog, "results": run_checker(prog, cands),
                             "shuffled": run_checker(prog, ncands)})
        csv = []
        for t in r["methods"]["cot-8"]["paths"]:
            text = cut(lm.decode(t), ("\nQ:", "\n\n") if bench == "gsm8k" else ("\n\nProblem:",))
            p, _ = V.run_path(lm, lm.extend(None, lm.encode(cv_pre + cv_head(Q[i], text))), [], [], "greedy")
            prog = "def verify():\n" + p.body
            csv.append({"tokens": len(p.tokens), "program": prog, "result": run_verify(prog)})
        rec = {"index": i, "repo": model, "bench": bench, "amendment": "VALUE_AMEND_16", "machine": V.machine(), "inputs": lm.inputs,
               "clusters": [str(x) for x in keys], "next_index": nxt[i], "next_clusters": [str(x) for x in nkeys],
               "checkers": checkers, "csv": csv}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(i, len(keys), [sum(x is True for x in c["results"]) for c in checkers], [c["result"] for c in csv], flush=True)


# ---------------------------------------------------------------- scoring (no model)
def f7(cot8, csv):
    """CSV verification-weighted vote over CoT-8: traces are (key, ...), csv one result per trace."""
    score, first = {}, {}
    for j, (tr, v) in enumerate(zip(cot8, csv)):
        if tr[0] is None:
            continue
        a = round(tr[0], 6)                          # the same key as value_search.aggregate
        score[a] = score.get(a, 0) + CSV_U[v]
        first.setdefault(a, j)
    return max(score, key=lambda a: (score[a], -first[a])) if score else None


def d16(traces16, keys, passes, base):
    """CodeT dual agreement: argmax over clusters of (traces in cluster) x (checkers passed).
    keys: clusters in order of first appearance; passes[c] = number of checkers True on keys[c]."""
    support = [sum(1 for t in traces16 if t[0] is not None and t[0] == k) for k in keys]
    score = [s * p for s, p in zip(support, passes)]
    if not score or max(score) == 0:
        return base
    top = [k for k, s in zip(keys, score) if s == max(score)]
    return base if base in top else top[0]


def summary(outfile, vdir, freshdir, mathdir):
    import value_search as S
    import value_fresh as F
    import value_math as M
    import value_certify as K
    ver = {}
    for p in sorted(glob.glob(os.path.join(vdir, "**", "verify-*.jsonl"), recursive=True)):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                ver[(r["bench"], r["repo"], r["index"])] = r
    rules = dict(K.BASES)
    floor = list(K.ORDER) + ["F7"]
    frozen = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "value", "final", "CERTIFY.json")))["frozen_base"]
    mpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "value", "final", "MATH.json")
    if os.path.exists(mpath):
        frozen_math = json.load(open(mpath))["frozen"]["decoder_base"]
    else:
        frozen_math = None
    P = {}                                         # (bench, repo) -> index -> per-problem result
    srcs = [("gsm8k", rows("gsm8k", freshdir))]
    math_rows = rows("math", mathdir) if mathdir else {}
    if math_rows:
        assert frozen_math, "MATH rows given but out/value/final/MATH.json (the frozen base of amendment 15) is missing"
        srcs.append(("math", math_rows))
    for bench, R in srcs:
        for (repo, i), r in sorted(R.items()):
            v = ver.get((bench, repo, i))
            assert v is not None, ("missing verification row", bench, repo, i)
            if bench == "gsm8k":
                tr = F.fresh_traces(r)
                tr["cot8+pal8"] = tr["cot8"] + tr["pal8"]
                keys, _ = gsm_clusters(r)
                ok = lambda a, g=r["gold"]: V.same(a, g)
                kmap = lambda a: None if a is None else round(a, 6)
                base_rule = rules[frozen[repo]]
            else:
                cl = M.Clusters(r["gold"])

                def T(side, j, fmt, r=r, cl=cl):
                    m = r["methods"][side + "-8"]
                    return (cl.id(m["answers"][j]), r["conf"][side + "-8"][j], fmt, M.ntok(m["paths"][j]))
                c8 = [T("cot", j, "cot") for j in range(8)]
                p8 = [T("pal", j, "pal") for j in range(8)]
                tr = {"cot8": c8, "pal8": p8, "cot8+pal8": c8 + p8}
                keys = [float(k) for k in range(len(cl.reps))]
                assert [str(x) for x in cl.reps] == v["clusters"], ("cluster mismatch", repo, i)
                ok = lambda a, cl=cl: cl.correct(a)
                kmap = lambda a: a
                base_rule = rules[frozen_math]
            if bench == "gsm8k":
                assert [str(x) for x in keys] == v["clusters"], ("cluster mismatch", repo, i)
            res = {nm: S.aggregate(tr[pool], a) for nm, (pool, a) in rules.items()}
            res["F7"] = f7(tr["cot8"], [c["result"] for c in v["csv"]])
            base = kmap(S.aggregate(tr[base_rule[0]], base_rule[1]))
            t16 = [(kmap(t[0]),) for t in tr["cot8+pal8"]]
            passes = [sum(c["results"][ci] is True for c in v["checkers"]) for ci in range(len(keys))]
            P.setdefault((bench, repo), {})[i] = {
                "ok": {nm: ok(a) for nm, a in res.items()}, "base": base, "base_ok": ok(base),
                "d16": d16(t16, keys, passes, base), "t16": t16, "keys": keys, "okf": ok,
                "tok": {nm: sum(x[3] for x in tr[pool]) for nm, (pool, a) in rules.items()},
                "v": v}
    # shuffled control: problem i's checkers on the clusters of next_index
    for (bench, repo), D in P.items():
        for i, x in D.items():
            j = x["v"]["next_index"]
            y = D[j]
            assert x["v"]["next_clusters"] == y["v"]["clusters"]
            passes = [sum(c["shuffled"][ci] is True for c in x["v"]["checkers"]) for ci in range(len(y["keys"]))]
            y["d16_shuffled"] = d16(y["t16"], y["keys"], passes, y["base"])
    out = {"frozen": {"gsm8k": frozen, "math": frozen_math}, "rows": {}}
    pa, pb, pc, pd, pr, pw = [], [], [], [], 0, 0
    qa, qb, qr, qw = [], [], 0, 0
    diag = {"checkers": 0, "error_any": 0, "error_all": 0, "pass_none": 0, "pass_all": 0, "pass_one": 0}
    for (bench, repo), D in sorted(P.items()):
        T_ = sorted(i for i in D if bench == "gsm8k" or "4B" in repo or i % 2 == 1)
        acc = lambda nm: sum(D[i]["ok"][nm] for i in T_) / len(T_)
        tok = lambda nm: sum(D[i]["tok"].get(nm, 0) for i in T_) / len(T_)
        fl = max(floor, key=lambda nm: (acc(nm), -tok(nm)))
        A = [D[i]["okf"](D[i]["d16"]) for i in T_]
        B = [D[i]["ok"][fl] for i in T_]
        Bs = [D[i]["base_ok"] for i in T_]
        Sh = [D[i]["okf"](D[i]["d16_shuffled"]) for i in T_]
        ov = [i for i in T_ if D[i]["d16"] != D[i]["base"]]
        right = sum(D[i]["okf"](D[i]["d16"]) and not D[i]["base_ok"] for i in ov)
        wrong = sum(D[i]["base_ok"] and not D[i]["okf"](D[i]["d16"]) for i in ov)
        for i in T_:
            for c in D[i]["v"]["checkers"]:
                rs = c["results"]
                if not rs:
                    continue
                diag["checkers"] += 1
                diag["error_any"] += any(x is None for x in rs)
                diag["error_all"] += all(x is None for x in rs)
                diag["pass_none"] += not any(x is True for x in rs)
                diag["pass_all"] += all(x is True for x in rs)
                diag["pass_one"] += sum(x is True for x in rs) == 1
        v1 = V.verdict(A, B)
        v1["bar_3pt"] = v1["verdict"] == "WIN" and v1["diff"] >= 0.03
        out["rows"][f"{bench}:{repo}"] = {
            "test_problems": len(T_), "best_floor": fl,
            "accuracy": {"D16": round(sum(A) / len(T_), 4), "floor": round(acc(fl), 4), "base": round(sum(Bs) / len(T_), 4),
                         "shuffled_control": round(sum(Sh) / len(T_), 4), "F7": round(acc("F7"), 4), "F0": round(acc("F0"), 4)},
            "floor_rules": {nm: round(acc(nm), 4) for nm in floor},
            "overrides": len(ov), "overrides_right": right, "overrides_wrong": wrong,
            "V1_vs_floor": v1, "D16_vs_base": V.verdict(A, Bs), "shuffled_vs_base": V.verdict(Sh, Bs),
            "F7_vs_F0": V.verdict([D[i]["ok"]["F7"] for i in T_], [D[i]["ok"]["F0"] for i in T_])}
        pa += A; pb += B; pr += right; pw += wrong
        pc += [D[i]["ok"]["F7"] for i in T_]; pd += [D[i]["ok"]["F0"] for i in T_]
        if "4B" not in repo:                       # log record 5014: MATH claims must also hold without the 4B row
            qa += A; qb += B; qr += right; qw += wrong
    out["pooled_V1"] = V.verdict(pa, pb)
    out["pooled_V1_without_4B"] = V.verdict(qa, qb)
    want = {"gsm8k:Qwen/Qwen3-0.6B-Base": 400, "gsm8k:Qwen/Qwen3-1.7B-Base": 400, "math:Qwen/Qwen3-1.7B-Base": 250, "math:Qwen/Qwen3-4B-Base": 100}
    out["complete"] = {k: v["test_problems"] for k, v in out["rows"].items()} == want
    # the claims are over all four complete rows; a partial summary reports statistics but claims nothing
    out["V1_primary"] = (out["complete"] and out["pooled_V1"]["verdict"] == "WIN" and out["pooled_V1_without_4B"]["verdict"] == "WIN"
                         and not any(x["V1_vs_floor"]["verdict"] == "LOSS" for x in out["rows"].values()))
    out["overrides_right"], out["overrides_wrong"] = pr, pw
    out["override_precision_p"] = round(K.binom_one_sided(pr, pr + pw), 5)
    out["override_precision_p_without_4B"] = round(K.binom_one_sided(qr, qr + qw), 5)
    out["V2"] = out["complete"] and pr > pw and out["override_precision_p"] < 0.05 and qr > qw and out["override_precision_p_without_4B"] < 0.05
    out["V3_F7_vs_F0_pooled"] = V.verdict(pc, pd)
    out["V4"] = {k: (v if k == "checkers" else round(v / max(1, diag["checkers"]), 4)) for k, v in diag.items()}
    out["math_included"] = any(b == "math" for b, _ in P)
    json.dump(out, open(outfile, "w"), indent=1)
    print(json.dumps(out))


def selftest():
    """Every exemplar check accepts its answer and rejects a wrong one; every exemplar verify returns its label."""
    for b, a in zip(GSM_CHECK, GSM_TRUE):
        got = run_checker("def check(answer):\n" + b, [("f", repr(a)), ("f", repr(a + 1))])
        assert got == [True, False], (b, got)
    for b, a, w in zip(MATH_CHECK, MATH_TRUE, MATH_WRONG):
        got = run_checker("def check(answer):\n" + b, [math_cand(a), math_cand(w)])
        assert got == [True, False], (b, got)
    for (_, _, b), e in zip(GSM_CSV + MATH_CSV, CSV_EXPECT + CSV_EXPECT):
        assert run_verify("def verify():\n" + b) is e, b
    assert run_checker("def check(answer):\n    while True:\n        pass", [("f", "1.0"), ("f", "2.0")]) == [None, None]
    assert run_checker("def check(answer):\n    print('@@x T')\n    return 3", [("f", "1.0")]) == [None]
    assert run_checker("def check(answer):\n    import os\n    os.write(1, b'@@x T\\n')\n    return False", [("f", "1.0")]) == [False]
    assert run_checker("def check(answer):\n    import sys\n    print(open(sys.argv[0]).read())\n    return answer == 1.0", [("f", "1.0")]) == [True]
    assert run_checker("def check(answer):\n    import os\n    os._exit(0)", [("f", "1.0"), ("f", "2.0")]) == [None, None]
    assert "@@" not in RUNNER
    assert run_checker("def check(answer:\n", [("f", "1.0")]) == [None]
    print("selftest ok")


def main():
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "selftest":
        return selftest()
    if a[0] == "summary":
        return summary(a[1], a[2], a[3], a[4] if len(a) > 4 else None)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    run(a[1], a[2], a[3], a[4], int(opt("--shard", 0)), int(opt("--nshards", 1)), "--bf16" in a, int(opt("--threads", 4)))


if __name__ == "__main__":
    main()
