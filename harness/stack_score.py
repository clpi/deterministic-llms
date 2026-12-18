"""Value amendment 17 (tasks/VALUE_AMEND_17.json, record 5009): scoring. No model is run.

  python stack_score.py OUTFILE STACKDIR VERIFYDIR FRESHDIR [MATHDIR]

Builds every library member (the floor of amendments 10-17 and D16), then S17: a conditional
logit over the candidates that some member chose, fitted by Newton's method, chosen against the
members as a discrete super learner, with escalation to 8 more CoT samples, all by nested
cross-fitting (outer folds by index mod 5). lean/Prlm/Select.lean proves that S17 only answers
with a member's answer and the selection bound.
"""
import glob, json, math, os, random, sys
import numpy as np
import value as V
import value_search as S
import value_verify as W
import evaluation_integrity as E

CONF7 = ("mean", "bottom10", "lowest", "tail", "selfcert", "cert_share", "cert_low")
LAMBDAS = (0.01, 0.1, 1.0, 10.0)
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9)
FOLDS = 5
COST_BUDGETS = (512, 1024, 2048, 4096, 8192, 12288)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


# ---------------------------------------------------------------- problems
def load_dir(d, pat, pred):
    return E.load_unique(d, pat, pred)


def ntok(p):
    e = next((k for k, x in enumerate(p) if x in (151643, 151645)), None)
    return len(p) if e is None else e + 1


class Problem:
    """One problem: candidate keys, traces (key, conf, fmt, tokens, prm) and checker passes per key."""

    def __init__(self, bench, repo, index, row, ver, st, extra_checks=True):
        self.bench, self.repo, self.index = bench, repo, index
        E.require_compatible_provenance(row, ver, st)
        if bench == "gsm8k":
            kf = lambda a: None if a is None else round(a, 6)
            g = row["gold"]
            self.ok = lambda k: k is not None and V.same(k, g)
            cot_m, pal_m = row["methods"]["cot-8"], row["methods"]["pal-8"]
            cc, pc = row["conf"]["cot-8"], row["conf"]["pal-8"]
            reps = None
        else:
            import value_math as M
            cl = M.Clusters(row["gold"])
            kf = cl.id
            self.ok = cl.correct
            cot_m, pal_m = row["methods"]["cot-8"], row["methods"]["pal-8"]
            cc, pc = row["conf"]["cot-8"], row["conf"]["pal-8"]
        prm = st["prm16"]
        self.cot8 = [(kf(cot_m["answers"][j]), cc[j], "cot", ntok(cot_m["paths"][j]), prm[j]) for j in range(8)]
        self.pal8 = [(kf(pal_m["answers"][j]), pc[j], "pal", ntok(pal_m["paths"][j]), None) for j in range(8)]
        ex = st["extra"]
        self.ext8 = [(kf(ex["answers"][j]), st["conf_extra"][j], "cot", ntok(ex["paths"][j]), prm[8 + j]) for j in range(8)]
        keys = []
        for t in self.cot8 + self.pal8 + self.ext8:
            if t[0] is not None and t[0] not in keys:
                keys.append(t[0])
        self.keys = keys
        nv = len(ver["clusters"])                    # amendment 16 clusters: CoT-8 then PAL-8 in order of first appearance
        assert [str(x) for x in (keys[:nv] if bench == "gsm8k" else (cl.reps[:nv]))] == ver["clusters"], ("cluster mismatch", repo, index)
        self.passes = {k: sum(c["results"][ci] is True for c in ver["checkers"]) for ci, k in enumerate(keys[:nv])}
        new = keys[nv:]                              # candidates first seen in the extra samples: run the stored checkers on them
        for k in new:
            self.passes[k] = 0
        if new and extra_checks:
            cands = [("f", repr(float(k))) if bench == "gsm8k" else W.math_cand(cl.reps[int(k)]) for k in new]
            for c in ver["checkers"]:
                for k, r in zip(new, W.run_checker(c["program"], cands)):
                    self.passes[k] += r is True
        self.csv = [c["result"] for c in ver["csv"]]
        self.shuffled_passes = None
        self.auxiliary_cost = {
            "checker_generation_tokens": sum(c["tokens"] for c in ver["checkers"]) if all("tokens" in c for c in ver["checkers"]) else None,
            "csv_generation_tokens": sum(c["tokens"] for c in ver["csv"]) if all("tokens" in c for c in ver["csv"]) else None,
            "reward_scored_traces": len(prm),
        }


# ---------------------------------------------------------------- library members
def adaptive(traces, conf=0.95):
    """Aggarwal et al. 2023 Beta stopping: (answer, tokens). P(leader is the majority) = P(Bin(v1+v2+1, 1/2) <= v1)."""
    counts, first, tok = {}, {}, 0
    for j, t in enumerate(traces):
        tok += t[3]
        if t[0] is None:
            continue
        counts[t[0]] = counts.get(t[0], 0) + 1
        first.setdefault(t[0], j)
        top = sorted(counts.values(), reverse=True) + [0]
        v1, v2 = top[0], top[1]
        n = v1 + v2 + 1
        if sum(math.comb(n, i) for i in range(v1 + 1)) / 2 ** n >= conf:
            break
    if not counts:
        return None, tok
    return max(counts, key=lambda k: (counts[k], -first[k])), tok


def prm_bon(traces):
    best = None
    for j, t in enumerate(traces):
        if t[0] is not None and t[4] is not None and (best is None or t[4] > best[0]):
            best = (t[4], t[0])
    return None if best is None else best[1]


def prm_vote(traces):
    score, first = {}, {}
    for j, t in enumerate(traces):
        if t[0] is None or t[4] is None:
            continue
        score[t[0]] = score.get(t[0], 0.0) + t[4]
        first.setdefault(t[0], j)
    return max(score, key=lambda k: (score[k], -first[k])) if score else None


def members(P, base_rule=None):
    """name -> (answer key, tokens, uses the extra samples)."""
    c8, p8, e8 = P.cot8, P.pal8, P.ext8
    c16 = c8 + e8
    tk = lambda tr: sum(t[3] for t in tr)
    agg = lambda tr, a: S.aggregate([t[:4] for t in tr], a)
    out = {}
    for f, (pool, a) in S.FLOOR.items():
        tr = c8 if pool == "cot8" else p8
        out[f] = (agg(tr, a), tk(tr), False)
    for f, (pool, a) in S.FLOOR16.items():
        out[f + "@16"] = (agg(c8 + p8, a), tk(c8 + p8), False)
        out[f + "@c16"] = (agg(c16, S.FLOOR[f][1]), tk(c16), True)
        out[f + "@24"] = (agg(c16 + p8, a), tk(c16 + p8), True)
    out["F7"] = (W.f7(c8, P.csv), tk(c8), False)
    out["F8"] = (prm_bon(c8), tk(c8), False)
    out["F9"] = (prm_vote(c8), tk(c8), False)
    out["F8@c16"] = (prm_bon(c16), tk(c16), True)
    out["F9@c16"] = (prm_vote(c16), tk(c16), True)
    a, t = adaptive(c8)
    out["F10"] = (a, t, False)
    a, t = adaptive(c16)
    out["F10@c16"] = (a, t, True)
    if base_rule is not None:
        pool, a = base_rule
        b = agg(c8 + p8 if pool == "cot8+pal8" else (c8 if pool == "cot8" else p8), a)
        t16 = [(t[0],) for t in c8 + p8]
        kv = [k for k in P.keys if any(x[0] == k for x in c8 + p8)]
        passes = [P.passes[k] for k in kv]
        out["D16"] = (W.d16(t16, kv, passes, b), tk(c8 + p8), False)
        out["_base"] = (b, 0, False)
    return out


# ---------------------------------------------------------------- features and the conditional logit
def features(P, M, stage, cands, shuffled=False):
    tr = P.cot8 + (P.ext8 if stage == 2 else [])
    names = [n for n, v in M.items() if not n.startswith("_") and (stage == 2 or not v[2])]
    passes = P.shuffled_passes if shuffled else P.passes
    csvw = {}
    for t, v in zip(P.cot8, P.shuffled_csv if shuffled else P.csv):
        if t[0] is not None:
            csvw[t[0]] = csvw.get(t[0], 0.0) + W.CSV_W[v]
    rows = []
    for k in cands:
        mine = [t for t in tr if t[0] == k]
        pal = [t for t in P.pal8 if t[0] == k]
        f = [len(mine), len(pal)]
        for c in CONF7:
            vals = [t[1][c] for t in mine + pal if t[1] and t[1].get(c) is not None]
            f += [sum(vals), max(vals) if vals else 0.0]
        pr = [t[4] for t in mine if t[4] is not None]
        if shuffled:
            pr = P.shuffled_prm.get(k, [])
        f += [passes.get(k, 0), csvw.get(k, 0.0), max(pr) if pr else 0.0, (sum(pr) / len(pr)) if pr else 0.0, sum(pr),
              sum(M[n][0] == k for n in names), float("_base" in M and M["_base"][0] == k)]
        rows.append(f)
    return np.array(rows, dtype=np.float64)


def candidates(M, stage):
    out = []
    for n, (a, _, ext) in M.items():
        if n.startswith("_") or (stage == 1 and ext) or a is None:
            continue
        if a not in out:
            out.append(a)
    return out


def fit(data, lam, iters=30):
    """data: list of (X, y) with y the correct row or None; returns (w, mu, sd)."""
    data = [(X, y) for X, y in data if y is not None and len(X) > 1]
    if not data:
        return None
    allx = np.vstack([X for X, _ in data])
    mu, sd = allx.mean(0), allx.std(0)
    sd[sd == 0] = 1.0
    w = np.zeros(allx.shape[1])
    for _ in range(iters):
        g = lam * w
        H = lam * np.eye(len(w))
        for X, y in data:
            Z = (X - mu) / sd
            s = Z @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            g += Z.T @ p - Z[y]
            H += Z.T @ (np.diag(p) - np.outer(p, p)) @ Z
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w, mu, sd


def predict(model, X):
    if model is None:
        return 0, 1.0
    w, mu, sd = model
    s = ((X - mu) / sd) @ w
    p = np.exp(s - s.max())
    p /= p.sum()
    i = int(np.argmax(p))
    return i, float(p[i])


# ---------------------------------------------------------------- the decoder by nested cross-fitting
def stage_data(Ps, Ms, stage, shuffled=False):
    out = []
    for P, M in zip(Ps, Ms):
        c = candidates(M, stage)
        X = features(P, M, stage, c, shuffled) if c else np.zeros((0, 1))
        y = next((i for i, k in enumerate(c) if P.ok(k)), None)
        out.append((c, X, y))
    return out


def stacked_answer(m1, m2, tau, d1, d2):
    """(answer, escalated) for one problem, given stage models and per-problem stage data."""
    c1, X1, _ = d1
    if not c1:
        return None, False
    i, p = predict(m1, X1)
    if p >= tau or not d2[0]:
        return c1[i], False
    c2, X2, _ = d2
    j, _ = predict(m2, X2)
    return c2[j], True


def training_members(Ps, Ms, train):
    """Fit MATH's base on this training partition, never on held-out labels.

    The original even-index base remains valid for amendments 15/16, which
    evaluate only odd indices. S17 cross-fits all indices, so every inner and
    outer partition must fit its own base. GSM8K's base is independently frozen.
    """
    if not Ps or Ps[0].bench != "math":
        return Ms, "independently_frozen"
    if not train:
        raise ValueError("MATH base selection requires a nonempty training partition")
    import value_certify as K
    base = max(K.ORDER, key=lambda name: (
        sum(Ps[i].ok(Ms[i][name][0]) for i in train),
        -sum(Ms[i][name][1] for i in train), -K.ORDER.index(name)))
    return [members(P, K.BASES[base]) for P in Ps], base


def nested(Ps, Ms, train, test, shuffled=False):
    """Fit on train indices (inner 5-fold choice of lambda, tau and learner), decide test indices.
    The shuffled control fits the stacked model only (members keep their true signals, so they are not offered)."""
    Ms, outer_base = training_members(Ps, Ms, train)
    D1, D2 = stage_data(Ps, Ms, 1, shuffled), stage_data(Ps, Ms, 2, shuffled)
    names = [n for n in Ms[0] if not n.startswith("_")]
    inner = [[i for k, i in enumerate(train) if k % FOLDS == f] for f in range(FOLDS)]
    fold_data = []
    for f in range(FOLDS):
        tr = [i for g in range(FOLDS) if g != f for i in inner[g]]
        mm, _ = training_members(Ps, Ms, tr)
        fold_data.append((tr, inner[f], mm, stage_data(Ps, mm, 1, shuffled), stage_data(Ps, mm, 2, shuffled)))
    best = None
    # Static members have no fitted parameters. D16's base is fitted, so its
    # validation predictions must use the corresponding inner-training base.
    for n in ([] if shuffled else names):
        acc = sum(Ps[i].ok(mm[i][n][0]) for _, val, mm, _, _ in fold_data for i in val)
        tokens = sum(mm[i][n][1] for _, val, mm, _, _ in fold_data for i in val)
        cand = (acc, -tokens, "member", n)
        best = cand if best is None or cand[:2] > best[:2] else best
    for lam in LAMBDAS:
        hits = {tau: 0 for tau in TAUS}
        toks = {tau: 0 for tau in TAUS}
        for tr, val, mm, dd1, dd2 in fold_data:
            m1 = fit([dd1[i][1:] for i in tr], lam)
            m2 = fit([dd2[i][1:] for i in tr], lam)
            for i in val:
                for tau in TAUS:
                    a, esc = stacked_answer(m1, m2, tau, dd1[i], dd2[i])
                    hits[tau] += Ps[i].ok(a)
                    toks[tau] += mm[i]["F0@16"][1] + (sum(t[3] for t in Ps[i].ext8) if esc else 0)
        for tau in TAUS:
            cand = (hits[tau], -toks[tau], "stack", (lam, tau))
            best = cand if best is None or cand[:2] > best[:2] else best
    out = {}
    if best[2] == "member":
        for i in test:
            out[i] = Ms[i][best[3]]
    else:
        lam, tau = best[3]
        m1 = fit([D1[i][1:] for i in train], lam)
        m2 = fit([D2[i][1:] for i in train], lam)
        for i in test:
            a, esc = stacked_answer(m1, m2, tau, D1[i], D2[i])
            out[i] = (a, Ms[i]["F0@16"][1] + (sum(t[3] for t in Ps[i].ext8) if esc else 0), esc)
    return out, (best[2], best[3], outer_base)


def shuffle_signals(Ps, seed):
    """Control: each problem gets another problem's checker, CSV and PRM signals, aligned by candidate vote rank."""
    rng = random.Random(seed)
    perm = list(range(len(Ps)))
    rng.shuffle(perm)

    def ranked(P):
        votes = {k: sum(t[0] == k for t in P.cot8 + P.pal8 + P.ext8) for k in P.keys}
        return sorted(P.keys, key=lambda k: (-votes[k], P.keys.index(k)))
    for P, j in zip(Ps, perm):
        Q = Ps[j]
        rp, rq = ranked(P), ranked(Q)
        P.shuffled_passes = {k: (Q.passes[rq[r]] if r < len(rq) else 0) for r, k in enumerate(rp)}
        P.shuffled_prm = {k: ([t[4] for t in Q.cot8 + Q.ext8 if t[0] == rq[r] and t[4] is not None] if r < len(rq) else [])
                          for r, k in enumerate(rp)}
        P.shuffled_csv = Q.csv


def hoeffding_eps(n, k, delta=0.05):
    """Illustrative fixed-library IID bound; not a bound for fitted CV estimates."""
    return math.sqrt(math.log(2 * k / delta) / (2 * n)) if n else None


def score_row(Ps, Ms):
    n = len(Ps)
    if n < FOLDS or len({P.index for P in Ps}) != n:
        raise ValueError("cross-fitting requires distinct nonempty fold observations")
    idx = list(range(n))
    folds = [[i for i in idx if Ps[i].index % FOLDS == f] for f in range(FOLDS)]
    if not all(folds):
        raise ValueError("every declared outer fold must contain observations")
    dec, sh, choices = {}, {}, []
    honest = {}
    budget_decisions = {b: {} for b in COST_BUDGETS}
    budget_choices = {b: [] for b in COST_BUDGETS}
    names = [x for x in Ms[0] if not x.startswith("_")]
    floor = [x for x in names if x != "D16"]
    for f in range(FOLDS):
        train = [i for g in range(FOLDS) if g != f for i in folds[g]]
        d, ch = nested(Ps, Ms, train, folds[f])
        dec.update(d)
        choices.append(ch)
        s, _ = nested(Ps, Ms, train, folds[f], shuffled=True)
        sh.update(s)
        hb = max(floor, key=lambda x: (sum(Ps[i].ok(Ms[i][x][0]) for i in train), -sum(Ms[i][x][1] for i in train)))
        for i in folds[f]:
            honest[i] = Ms[i][hb][0]
        fold_ms, _ = training_members(Ps, Ms, train)
        calibration = {name: {"correct": sum(Ps[i].ok(fold_ms[i][name][0]) for i in train),
                              "problems": len(train), "cost": sum(fold_ms[i][name][1] for i in train)} for name in names}
        for budget in COST_BUDGETS:
            selected = E.choose_under_budget(calibration, budget,
                                             population_ids=[(Ps[i].bench, Ps[i].repo, Ps[i].index) for i in train])
            budget_choices[budget].append(selected)
            for i in folds[f]:
                budget_decisions[budget][i] = (None, 0, False) if selected is None else fold_ms[i][selected]
    acc = lambda x: sum(Ps[i].ok(Ms[i][x][0]) for i in idx) / n
    tok = lambda x: sum(Ms[i][x][1] for i in idx) / n
    fl = max(floor, key=lambda x: (acc(x), -tok(x)))
    A = [Ps[i].ok(dec[i][0]) for i in idx]
    B = [Ps[i].ok(Ms[i][fl][0]) for i in idx]
    agree = [i for i in idx if len({Ms[i][x][0] for x in names}) == 1]
    dis = [i for i in idx if i not in set(agree)]
    v = V.verdict(A, B)
    v["bar_3pt"] = v["verdict"] == "WIN" and v["diff"] >= 0.03
    observed_policies = {name: {"correct": sum(Ps[i].ok(Ms[i][name][0]) for i in idx),
                                "problems": n, "cost": sum(Ms[i][name][1] for i in idx)} for name in floor}
    observed_policies["S17"] = {"correct": sum(A), "problems": n, "cost": sum(dec[i][1] for i in idx)}
    frontier = E.empirical_frontier(observed_policies, population_ids=[(P.bench, P.repo, P.index) for P in Ps])
    budget_report = {}
    for budget, predictions in budget_decisions.items():
        budget_report[str(budget)] = {
            "accuracy": sum(Ps[i].ok(predictions[i][0]) for i in idx) / n,
            "mean_solution_tokens": sum(predictions[i][1] for i in idx) / n,
            "abstained": sum(predictions[i][0] is None for i in idx),
            "fold_choices": budget_choices[budget],
        }
    return {
        "problems": n, "best_floor": fl,
        "accuracy": {"S17": round(sum(A) / n, 4), "floor": round(acc(fl), 4), "F0": round(acc("F0"), 4),
                     "honest_best_member": round(sum(Ps[i].ok(honest[i]) for i in idx) / n, 4),
                     "shuffled_signals": round(sum(Ps[i].ok(sh[i][0]) for i in idx) / n, 4)},
        "floor_rules": {x: round(acc(x), 4) for x in names},
        "tokens": {"S17": round(sum(dec[i][1] for i in idx) / n, 1), "floor": round(tok(fl), 1),
                   "F0@24": round(tok("F0@24"), 1), "escalated_share": round(sum(dec[i][2] for i in idx) / n, 4)},
        "S17_vs_floor": v,
        "S17_vs_honest_best_member": V.verdict(A, [Ps[i].ok(honest[i]) for i in idx]),
        "shuffled_vs_S17": V.verdict([Ps[i].ok(sh[i][0]) for i in idx], A),
        "agreement": {"share": round(len(agree) / n, 4),
                      "S17_on_disagreement": round(sum(A[i] for i in dis) / max(1, len(dis)), 4),
                      "floor_on_disagreement": round(sum(B[i] for i in dis) / max(1, len(dis)), 4),
                      "S17_differs_from_unanimous": sum(dec[i][0] != Ms[i][names[0]][0] for i in agree)},
        "PRM": {"F8_vs_F0": V.verdict([Ps[i].ok(Ms[i]["F8"][0]) for i in idx], [Ps[i].ok(Ms[i]["F0"][0]) for i in idx]),
                "F9_vs_F0": V.verdict([Ps[i].ok(Ms[i]["F9"][0]) for i in idx], [Ps[i].ok(Ms[i]["F0"][0]) for i in idx])},
        "fold_choices": [[c[0], c[1]] for c in choices],
        "fold_base_choices": [c[2] for c in choices],
        "selection_bound": {"illustrative_iid_fixed_library_eps_95": round(hoeffding_eps(len(idx) * (FOLDS - 1) // FOLDS, len(names) + len(LAMBDAS) * len(TAUS)), 4),
                            "valid_confidence_bound_for_this_cross_fit": False,
                            "reason": "Fitted and overlapping cross-validation estimates do not establish the fixed-rule IID premise."},
        "empirical_solution_token_frontier": {**frontier, "policies": observed_policies,
                                               "scope": "Exact observed finite accuracy/solution-token frontier; excludes auxiliary cost and makes no future optimality claim."},
        "budget_envelope": {"unit": "mean solution-generation tokens on outer training folds",
                            "hard_test_time_budget": False,
                            "selection": "Training outcomes only; test outcomes report performance and cost, without reselection.",
                            "rows": budget_report},
        "auxiliary_observations": {name: (sum(P.auxiliary_cost[name] for P in Ps) if all(P.auxiliary_cost[name] is not None for P in Ps) else None)
                                   for name in ("checker_generation_tokens", "csv_generation_tokens", "reward_scored_traces")},
        "total_inference_cost_measured": False,
        "_A": A, "_B": B, "_F8": [Ps[i].ok(Ms[i]["F8"][0]) for i in idx], "_F9": [Ps[i].ok(Ms[i]["F9"][0]) for i in idx],
        "_F0": [Ps[i].ok(Ms[i]["F0"][0]) for i in idx]}


def main(outfile, stackdir, verifydir, freshdir, mathdir=None, extra_checks=True):
    import value_certify as K
    st = load_dir(stackdir, "stack-*.jsonl", lambda r: (r["bench"], r["repo"], r["index"]) if r.get("amendment") == "VALUE_AMEND_17" else None)
    ver = load_dir(verifydir, "verify-*.jsonl", lambda r: (r["bench"], r["repo"], r["index"]) if r.get("amendment") == "VALUE_AMEND_16" else None)
    srcs = [("gsm8k", E.load_unique(freshdir, "fresh-*.jsonl", lambda r: (r["repo"], r["index"]),
                                    lambda r: r.get("amendment") == "VALUE_AMEND_12"))]
    if mathdir:
        srcs.append(("math", E.load_unique(mathdir, "math-*.jsonl", lambda r: (r["repo"], r["index"]),
                                           lambda r: r.get("amendment") == "VALUE_AMEND_15")))
    frozen = json.load(open(os.path.join(ROOT, "out", "value", "final", "CERTIFY.json")))["frozen_base"]
    out, pooled = {"evaluation_amendment": "VALUE_AMEND_19", "rows": {}}, {"A": [], "B": [], "F8": [], "F9": [], "F0": [], "A4": [], "B4": []}
    actual_ids = {}
    for bench, R in srcs:
        for repo in sorted({k[0] for k in R}):
            keys = sorted(k for k in R if k[0] == repo)
            if not keys:
                continue
            # This initial MATH base is label-independent. nested() replaces it
            # separately inside every inner and outer training partition.
            base = K.BASES[frozen[repo]] if bench == "gsm8k" else K.BASES["F0"]
            Ps, Ms = [], []
            for k in keys:
                assert (bench, repo, k[1]) in st and (bench, repo, k[1]) in ver, ("missing rows", bench, repo, k[1])
                P = Problem(bench, repo, k[1], R[k], ver[(bench, repo, k[1])], st[(bench, repo, k[1])], extra_checks)
                Ps.append(P)
                Ms.append(members(P, base))
            shuffle_signals(Ps, seed=17)
            r = score_row(Ps, Ms)
            if "4B" not in repo:                   # log record 5014: claims must also hold without the 4B row
                pooled["A4"] += r["_A"]; pooled["B4"] += r["_B"]
            for a, b in (("A", "_A"), ("B", "_B"), ("F8", "_F8"), ("F9", "_F9"), ("F0", "_F0")):
                pooled[a] += r.pop(b)
            out["rows"][f"{bench}:{repo}"] = r
            actual_ids[f"{bench}:{repo}"] = [k[1] for k in keys]
    if not out["rows"]:
        raise ValueError("no complete observation triples to score")
    out["pooled"] = V.verdict(pooled["A"], pooled["B"])
    out["pooled_without_4B"] = V.verdict(pooled["A4"], pooled["B4"])
    expected = {f"{bench}:{repo}": E.expected_indices(bench, repo) for bench, repos in
                (("gsm8k", E.MODELS[:2]), ("math", E.MODELS[1:])) for repo in repos}
    out["coverage"] = E.coverage(actual_ids, expected)
    out["complete"] = out["coverage"]["complete"]
    # the claims are over all four complete rows; a partial summary reports statistics but claims nothing
    out["historical_pooled_mcnemar_criterion"] = out["complete"] and out["pooled"]["verdict"] == "WIN" and out["pooled_without_4B"]["verdict"] == "WIN" and not any(r["S17_vs_floor"]["verdict"] == "LOSS" for r in out["rows"].values())
    out["primary_claim_admissible"] = False
    out["primary_claim_admissibility_reason"] = (
        "The historical pooled criterion does not account for overlapping cross-validation training "
        "or repeated questions across models. An independent evaluation of the fully frozen policy "
        "on disjoint questions, with appropriate uncertainty analysis, has not been established.")
    out["S17_primary"] = out["primary_claim_admissible"] and out["historical_pooled_mcnemar_criterion"]
    out["generalization_established"] = False
    out["S17_solution_token_bound"] = out["complete"] and all(r["tokens"]["S17"] <= r["tokens"]["F0@24"] for r in out["rows"].values())
    out["S17_compute"] = None
    out["cost_scope"] = "Solution-generation tokens and available auxiliary observations are reported separately. Total inference compute, wall time and dollars are not inferred."
    out["statistical_scope"] = "Historic pooled McNemar statistics are retained for comparison. Repeated benchmark questions across models are correlated observations; pooled p-values alone do not establish generalization."
    out["seed_reuse"] = {"original_and_extra_cot_at_index_zero": 8,
                         "note": "The preregistered original and extra seed formulas coincide at index 0; these draws are not 16 independent samples."}
    out["PRM_pooled"] = {"F8_vs_F0": V.verdict(pooled["F8"], pooled["F0"]), "F9_vs_F0": V.verdict(pooled["F9"], pooled["F0"])}
    json.dump(out, open(outfile, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main(*sys.argv[1:6])
