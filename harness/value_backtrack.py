"""Value amendment 21 (tasks/VALUE_AMEND_21.json, record 5022): viability backtracking.

  python value_backtrack.py run BENCH MODEL OUTDIR --shard K --nshards N     generation (resumable)
  python value_backtrack.py todo PRIORDIR                                    shards still missing rows (JSON)
  python value_backtrack.py prep PRIORDIR OUTDIR BENCH MODEL SHARD           resume one shard from earlier runs

The step search of amendment 19 keeps every node it creates (append-only) with the evidence it gathers:
the reward of the path, token entropies and log-probabilities, exact smells, reexamined step rewards
(one reward-model pass over each completed path, every step read) and the answers of completed
descendants. Viability is an integer-weighted sum of axes derived from that evidence (prm, crit, smell,
conv, div, chaos, ent). Blame picks the first largest reexamined drop on a completed path, any number
of steps back, and condemns that step's subtree when the drop reaches tau. With horizon 0, theta = prm
only and tau unbounded the search is amendment 19's B19 (tested token for token).
Proofs of the fold, locality, linearity, weakest link, blame and threshold: lean/Prlm/Viability.lean.
"""
import glob, json, math, os, re, sys
from fractions import Fraction
import numpy as np
import value as V
import value_beam as VB

N_SAMPLES, KEEP, CHILDREN, MAX_STEPS = VB.N_SAMPLES, VB.KEEP, VB.CHILDREN, VB.MAX_STEPS
AXES = ("prm", "crit", "smell", "conv", "div", "chaos", "ent")
THETA = {"prm": 1, "crit": 1, "smell": -300, "conv": 1, "div": 0, "chaos": 0, "ent": 0}
DEFAULT = {"theta": THETA, "kappa": 2, "horizon": None, "tau": 400, "sigma": 2000, "smell_drop": 300}
PRM_ONLY = {"prm": 1, "crit": 0, "smell": 0, "conv": 0, "div": 0, "chaos": 0, "ent": 0}
METHODS = {   # name: (seed code, settings, random blame)
    "B21": (4, DEFAULT, False),
    "F21": (5, dict(DEFAULT, theta=PRM_ONLY, tau=None), False),
    "R21": (6, DEFAULT, True),
}
B19_SETTINGS = dict(DEFAULT, theta=PRM_ONLY, tau=None, horizon=0)
SHARDS = VB.SHARDS
ROOT_VALUE = 1000


# ---------------------------------------------------------------- exact smells
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_EQ = re.compile(r"\$?(" + _NUM + r")\s*([-+*/x×÷])\s*\$?(" + _NUM + r")\s*=\s*\$?(" + _NUM + r")(?![\d.]*\d)")


def _num(s):
    return Fraction(s.replace(",", ""))


def false_arithmetic(text):
    """Number of binary equations 'x op y = z' whose exact value differs from z (z read to its own
    decimals: rounding or truncation to them is accepted). An operand preceded by an operator, a digit
    or a bracket is part of a longer expression and is not checked."""
    bad = 0
    for m in _EQ.finditer(text):
        raw = text[:m.start()]
        before = raw.rstrip()
        if (raw and (raw[-1].isalnum() or raw[-1] in "._")) or (before and before[-1] in "+-*/x×÷(^=" ):
            continue
        a, op, b, c = _num(m.group(1)), m.group(2), _num(m.group(3)), m.group(4)
        if op in "/÷" and b == 0:
            continue
        v = {"+": a + b, "-": a - b, "*": a * b, "x": a * b, "×": a * b, "/": a / b if b else None, "÷": a / b if b else None}[op]
        z = _num(c)
        d = len(c.split(".")[1]) if "." in c else 0
        q = Fraction(1, 10 ** d)
        if v == z or abs(v - z) < q / 2 or math.floor(v / q) * q == z:
            continue
        bad += 1
    return bad


def smells(step_text, ancestor_texts, n_tokens, ents, sigma):
    """The four smells of the contract on one step: (arith, repeat, cap, spike) counts."""
    t = step_text.strip()
    return (false_arithmetic(step_text),
            int(bool(t) and t in ancestor_texts),
            int(n_tokens >= VB.STEP_CAP),
            int(any(e >= sigma for e in ents)))


# ---------------------------------------------------------------- reward of every step of a path
def prm_steps(prm, problem, lines):
    """Reward at each line's step position (one pass); lines must be non-empty strings."""
    if not lines:
        return []
    ids, flags = prm.prepare(problem, "\n".join(lines))
    torch = prm.torch
    with torch.inference_mode():
        h = prm.m(input_ids=torch.tensor([ids]), attention_mask=torch.ones((1, len(ids)), dtype=torch.long)).last_hidden_state
        rr = torch.sigmoid(h.float() @ prm.w.T + prm.b).squeeze(-1)[0].tolist()
    pos = [i for i, f in enumerate(flags) if f]
    return [rr[p] for p in pos[:len(lines)]]


# ---------------------------------------------------------------- the tree and its evidence
class Node:
    __slots__ = ("id", "parent", "depth", "it", "toks", "step", "text", "complete", "prm", "ent", "ent_max",
                 "smell", "re", "re_smell", "expansions", "condemned", "hist", "answer", "children", "ek")

    def __init__(self, id, parent, it, toks, step, text, complete):
        self.id, self.parent, self.it = id, parent, it
        self.depth = 0 if parent is None else parent.depth + 1
        self.toks, self.step, self.text, self.complete = toks, step, text, complete
        self.prm, self.ent, self.ent_max = None, 0, 0
        self.smell, self.re, self.re_smell = 0, [], 0
        self.expansions, self.condemned = 0, False
        self.hist, self.answer, self.children = {}, None, []
        self.ek = None

    def path(self):
        out, n = [], self
        while n is not None and n.parent is not None:
            out.append(n)
            n = n.parent
        return out[::-1]


def P(n):
    return 0 if n.prm is None else round(1000 * n.prm)


def RE(n):
    return sum(n.re) // len(n.re) if n.re else P(n)


def axis_values(n, plural, kappa):
    """Integer axes of node n from its evidence (the fold of the contract)."""
    path = n.path()
    cnt = sum(n.hist.values())
    if plural is None or cnt == 0:
        conv = 0
    else:
        agree = n.hist.get(plural, 0)
        conv = (1000 * (2 * agree + kappa)) // (2 * (cnt + kappa)) - 500
    if cnt >= 2:
        chaos = round(1000 * -sum((c / cnt) * math.log(c / cnt) for c in n.hist.values() if c))
    else:
        chaos = 0
    return {"prm": P(n), "crit": min(RE(a) for a in path) if path else ROOT_VALUE,
            "smell": sum(a.smell + a.re_smell for a in path), "conv": conv,
            "div": -1000 * n.expansions, "chaos": chaos, "ent": n.ent}


def viability(n, plural, cfg):
    ax = axis_values(n, plural, cfg["kappa"])
    return sum(cfg["theta"][a] * ax[a] for a in AXES), ax


def blame(path, smell_drop):
    """First index of the largest drop of reexamined values along the path (root counts 1000)."""
    prev, best = ROOT_VALUE, None
    for i, a in enumerate(path):
        r = RE(a)
        d = prev - r + smell_drop * (a.smell + a.re_smell)
        if best is None or d > best[1]:
            best = (i, d)
        prev = r
    return best


def wvote_plural(pool):
    """Reward-weighted plurality of the pool (amendment 19's vote; ties to the earliest)."""
    tot, first = {}, {}
    for k, (a, s) in enumerate(pool):
        if a is None:
            continue
        tot[a] = tot.get(a, 0.0) + (0.0 if s is None else s)
        first.setdefault(a, k)
    if not tot:
        return None
    return max(tot, key=lambda a: (tot[a], -first[a]))


# ---------------------------------------------------------------- the search
def search(bl, prm, B, problem, state, index, code, cfg, random_blame=False, record=True, eng=None, resume=None, ckpt=None):
    """Returns (pool [(tokens, last-step reward)], tokens sampled, log). cfg: theta, kappa, horizon, tau, sigma,
    smell_drop. code: the seed code (1 reproduces B19's seeds). eng: a tree_engine.Tree (amendment 22) or None
    for the batch_lm engine; the search rule is the same. Record 5037: ckpt(state) is called after every iteration
    with the whole search state (snapshot()); resume=state continues from it and returns what the uninterrupted
    search returns."""
    lm = bl.lm
    start = 0
    if resume is not None:
        nodes, pool, scored, spent, log, completions, active, start = restore(resume, code, index)
        root = nodes[0]
    else:
        root = Node(0, None, -1, [], [], "", False)
        nodes = [root]
        pool, scored, spent, log = [], [], 0, {"blame": [], "selected": []}
        completions = 0
        active = None
    for it in range(start, MAX_STEPS):
        if it == 0:
            parents, slots = [root] * N_SAMPLES, list(range(N_SAMPLES))
        else:
            parents, slots = [], []
            for pi, n in enumerate(active):
                n.expansions += 1
                for c in range(CHILDREN):
                    parents.append(n)
                    slots.append(pi * 10 + c)
        if not parents:
            break
        rngs = [np.random.default_rng([19, code, index, it, s]) for s in slots]
        stats = [[] for _ in parents]
        stop = lambda new, whole: any(s in lm.decode(whole) for s in B.stops) or VB.step_ended(lm.decode(new), len(new))
        if eng is None:
            news = bl.continue_many(state, [p.toks for p in parents], rngs, stop, B.max_new, stats=stats)
        else:
            news = eng.grow(parents, rngs, stop, B.max_new, stats=stats)
        if it == 0:
            root.expansions += 1
        kids = []
        for p, nw, st in zip(parents, news, stats):
            spent += len(nw)
            toks = list(p.toks) + nw
            text = lm.decode(nw)
            k = Node(len(nodes), p, it, toks, nw, text, VB.complete(lm, B, toks))
            ents = [e for e, _ in st]
            k.ent = sum(ents) // len(ents) if ents else 0
            k.ent_max = max(ents) if ents else 0
            k.smell = sum(smells(text, {a.text.strip() for a in p.path()}, len(nw), ents, cfg["sigma"]))
            nodes.append(k)
            p.children.append(k.id)
            kids.append(k)
        if eng is None:
            for k, s in zip(kids, VB.prm_last(prm, problem, [B.cut(lm.decode(k.toks)) for k in kids])):
                k.prm = s
        else:
            for k in kids:
                k.prm = eng.prm_last(k)
        plural = wvote_plural(scored)
        cands = list(kids)
        if cfg["horizon"] != 0:
            lo = -1 if cfg["horizon"] is None else it - cfg["horizon"]
            cands += [n for n in nodes[1:] if n.it < it and n.it >= lo and not n.complete and not n.condemned]
        # ties of V: the exact last-step reward (None below every reward), then creation order (record 5023)
        ranked = sorted(((viability(n, plural, cfg)[0], n.id, n) for n in cands),
                        key=lambda x: (-x[0], -(-1.0 if x[2].prm is None else x[2].prm), x[1]))
        active = []
        for v, _, n in ranked[:KEEP]:
            if record:
                log["selected"].append([it, n.id, v])
            if n.complete:
                n.answer = B.answer(lm, n.toks)
                pool.append((n.toks, n.prm))
                scored.append((n.answer, n.prm))
                completions += 1
                reexamine(prm, problem, B, lm, n, cfg, eng)
                for a in [root] + n.path():
                    a.hist[n.answer] = a.hist.get(n.answer, 0) + 1
                path = n.path()
                b = blame(path, cfg["smell_drop"])
                if b is not None:
                    i, d = b
                    cond = cfg["tau"] is not None and d >= cfg["tau"]
                    if cond and random_blame:
                        i = int(np.random.default_rng([21, index, completions]).integers(0, len(path)))
                    if cond:
                        condemn(nodes, path[i])
                    if record:
                        log["blame"].append({"leaf": n.id, "path": [a.id for a in path], "at": i, "drop": d, "condemned": bool(cond),
                                             "axes": axis_values(n, wvote_plural(scored), cfg["kappa"])})
            else:
                active.append(n)
        # a node condemned during this pass (already kept, or ranked after the blamed leaf) never grows again
        active = [n for n in active if not n.condemned]
        if not active:
            break
        if ckpt is not None:
            ckpt(snapshot(nodes, pool, scored, spent, log, completions, active, it + 1, code, index))
    for n in active or []:                         # the step cap: still-growing paths join the pool as they stand
        pool.append((n.toks, n.prm))
    if record:
        log["nodes"] = [[n.id, n.parent.id if n.parent else -1, n.it, len(n.step), int(n.complete), n.prm, n.ent, n.ent_max,
                         n.smell, n.re_smell, RE(n), int(n.condemned), n.expansions] for n in nodes[1:]]
    return pool, spent, log


CKPT = 1      # snapshot format


def _plain(x):
    return x is None or isinstance(x, (str, int, float, bool))


def snapshot(nodes, pool, scored, spent, log, completions, active, it, code, index):
    """The whole state of search() before iteration it, as JSON values (record 5037). Pool entries are node
    tokens; answers and histogram keys are kept as values (pairs), never as JSON object keys."""
    ns = []
    for n in nodes:
        assert _plain(n.answer) and all(_plain(a) for a in n.hist), "answer not a JSON scalar"
        ns.append([n.id, -1 if n.parent is None else n.parent.id, n.it, list(n.toks), list(n.step), n.text,
                   bool(n.complete), n.prm, n.ent, n.ent_max, n.smell, list(n.re), n.re_smell, n.expansions,
                   bool(n.condemned), [[a, c] for a, c in n.hist.items()], n.answer, list(n.children)])
    assert all(_plain(a) for a, _ in scored)
    return {"format": CKPT, "code": code, "index": index, "it": it, "nodes": ns,
            "pool": [[list(t), s] for t, s in pool], "scored": [[a, s] for a, s in scored], "spent": spent,
            "log": {k: v for k, v in log.items()}, "completions": completions, "active": [n.id for n in active]}


def restore(st, code, index):
    assert st["format"] == CKPT and st["code"] == code and st["index"] == index, "checkpoint of another search"
    nodes = []
    for (i, par, it, toks, step, text, comp, prm, ent, ent_max, smell, re_, re_smell, exp, cond, hist, ans,
         kids) in st["nodes"]:
        assert i == len(nodes)
        n = Node(i, None if par < 0 else nodes[par], it, toks, step, text, comp)
        n.prm, n.ent, n.ent_max, n.smell, n.re, n.re_smell = prm, ent, ent_max, smell, list(re_), re_smell
        n.expansions, n.condemned, n.hist, n.answer, n.children = exp, cond, {a: c for a, c in hist}, ans, list(kids)
        nodes.append(n)
    pool = [(list(t), s) for t, s in st["pool"]]
    scored = [(a, s) for a, s in st["scored"]]
    log = {k: v for k, v in st["log"].items()}
    active = [nodes[i] for i in st["active"]]
    return nodes, pool, scored, st["spent"], log, st["completions"], active, st["it"]


def reexamine(prm, problem, B, lm, leaf, cfg, eng=None):
    """One reward-model pass over the completed path at node granularity; each ancestor receives the reward
    of its own step position, and the smells are recomputed over the whole path."""
    path = leaf.path()
    texts = [a.text for a in path]
    full = "".join(texts)
    cut = B.cut(full)
    if cut != full and full.startswith(cut):       # the stop-cut applies to the end of the path
        keep, out = len(cut), []
        for t in texts:
            out.append(t[:max(0, keep)])
            keep -= len(t)
        texts = out
    lines = [t.replace("\n", " ").strip() for t in texts]
    idx = [k for k, l in enumerate(lines) if l]
    rr = prm_steps(prm, problem, [lines[k] for k in idx]) if eng is None else eng.prm_lines(leaf, [lines[k] for k in idx])
    for k, r in zip(idx, rr):
        path[k].re.append(round(1000 * r))
    seen = set()
    for a, l in zip(path, lines):                  # smell reexamination over the whole path
        if l and l in seen and not a.re_smell:
            a.re_smell += 1
        seen.add(l)


def condemn(nodes, top):
    stack = [top]
    while stack:
        n = stack.pop()
        n.condemned = True
        stack.extend(nodes[c] for c in n.children)


# ---------------------------------------------------------------- generation
def run(bench, model, outdir, shard, nshards, threads=4):
    import value_eos_run as E
    import value_stack as ST
    B = VB.Bench(bench)
    probs = [p for k, p in enumerate(VB.rows_of(bench)) if k % nshards == shard]
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"back-{bench}-{model.replace('/', '_')}-shard{shard}.jsonl")
    done = {r["index"] for r in VB.lines(path)} if os.path.exists(path) else set()
    todo = [p for p in probs if p["index"] not in done]
    if not todo:
        return
    import batch_lm as BL
    lm = E.patch(V.HF(model, threads))
    bl = BL.BatchLM(lm)
    prm = ST.PRM(threads)
    for pr in todo:
        B.install()
        i = pr["index"]
        state = bl.prompt_state(lm.encode(B.prompt(pr["problem"])))
        rec = {"index": i, "repo": model, "bench": bench, "gold": pr["gold"], "amendment": "VALUE_AMEND_21", "engine": "batch_lm",
               "machine": V.machine(), "inputs": lm.inputs, "prm_inputs": prm.inputs, "methods": {}}
        for m, (code, cfg, rb) in METHODS.items():
            pool, spent, log = search(bl, prm, B, pr["problem"], state, i, code, cfg, rb)
            rec["methods"][m] = {"paths": [t for t, _ in pool], "answers": [B.answer(lm, t) for t, _ in pool],
                                 "scores": [s for _, s in pool], "tokens": spent, "log": log}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(i, {m: rec["methods"][m]["answers"][:4] for m in rec["methods"]}, "|", pr["gold"], flush=True)


def todo(prior):
    got = {(r["bench"], r["repo"], r["index"]) for p in glob.glob(os.path.join(prior, "**", "back-*.jsonl"), recursive=True)
           for r in VB.lines(p) if r.get("amendment") == "VALUE_AMEND_21"}
    out = []
    for bench, model, n in SHARDS:
        idx = [p["index"] for p in VB.rows_of(bench)]
        for k in range(n):
            if any((bench, model, i) not in got for j, i in enumerate(idx) if j % n == k):
                out.append({"bench": bench, "model": model, "n": n, "shard": k})
    return out


def prep(prior, outdir, bench, model, shard):
    os.makedirs(outdir, exist_ok=True)
    name = f"back-{bench}-{model.replace('/', '_')}-shard{shard}.jsonl"
    recs = {}
    for p in sorted(glob.glob(os.path.join(prior, "**", name), recursive=True)):
        for r in VB.lines(p):
            recs[r["index"]] = r
    if recs:
        with open(os.path.join(outdir, name), "w") as f:
            f.write("".join(json.dumps(recs[i]) + "\n" for i in sorted(recs)))
    print(name, len(recs))


def main():
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if a[0] == "run":
        return run(a[1], a[2], a[3], int(opt("--shard", 0)), int(opt("--nshards", 1)), int(opt("--threads", 4)))
    if a[0] == "todo":
        return print(json.dumps(todo(a[1])))
    if a[0] == "prep":
        return prep(a[1], a[2], a[3], a[4], int(a[5]))
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
