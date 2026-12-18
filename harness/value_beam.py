"""Value amendment 19 (tasks/VALUE_AMEND_19_STEP.json, record 5015): process-reward-guided step search.

  python value_beam.py run BENCH MODEL OUTDIR --shard K --nshards N     generation (resumable)
  python value_beam.py todo PRIORDIR                                    shards still missing rows (JSON)
  python value_beam.py prep PRIORDIR OUTDIR BENCH MODEL SHARD           resume one shard from earlier runs

Per problem: W16 (the 16 independent CoT samples of amendments 12/15/17, regenerated), M16, and three
searches with N=16 step samples per iteration: B19 beam search (keep 4, 4 children each), D19 DVTS
(4 subtrees, keep 1 of 4 children each), R19 = B19 with random scores. Scoring is beam_score.py.
"""
import glob, json, os, re, sys
import numpy as np
import value as V

N_SAMPLES, KEEP, CHILDREN, MAX_STEPS, STEP_CAP = 16, 4, 4, 40, 128
CODES = {"B19": 1, "D19": 2, "R19": 3}
SHARDS = [("gsm8k", "Qwen/Qwen3-0.6B-Base", 40), ("gsm8k", "Qwen/Qwen3-1.7B-Base", 80), ("math", "Qwen/Qwen3-1.7B-Base", 50)]
_STEP_END = re.compile(r"(?<![0-9])[.!?]$")
_SPLIT = re.compile(r"(?<=(?<![0-9])[.!?])\s+|\n+")


# ---------------------------------------------------------------- steps and rewards
def step_ended(new_text, n_new):
    """The step rule of the contract, on the text generated in this step only."""
    return "\n" in new_text or bool(_STEP_END.search(new_text)) or n_new >= STEP_CAP


def split_steps(text):
    """The decoded, stop-cut trace as steps: sentence ends and newlines; empty steps dropped."""
    return [s.replace("\n", " ").strip() for s in _SPLIT.split(text) if s and s.strip()]


def prm_last(prm, problem, texts, batch=16):
    """Reward of the last step of each text (the contract's score), batched with right padding."""
    torch = prm.torch
    work = []
    for k, t in enumerate(texts):
        steps = split_steps(t)
        ids, flags = prm.prepare(problem, "\n".join(steps)) if steps else prm.prepare(problem, "")
        work.append((k, ids, flags))
    out = [None] * len(texts)
    for s in range(0, len(work), batch):
        chunk = work[s:s + batch]
        L = max(len(x[1]) for x in chunk)
        ids = torch.zeros((len(chunk), L), dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for r, (_, x, _) in enumerate(chunk):
            ids[r, :len(x)] = torch.tensor(x)
            att[r, :len(x)] = 1
        with torch.inference_mode():
            h = prm.m(input_ids=ids, attention_mask=att).last_hidden_state
            rr = torch.sigmoid(h.float() @ prm.w.T + prm.b).squeeze(-1).tolist()
        for r, (k, x, flags) in enumerate(chunk):
            last = [i for i, f in enumerate(flags) if f]
            out[k] = rr[r][last[-1]] if last else None
    return out


# ---------------------------------------------------------------- one benchmark's procedure
class Bench:
    def __init__(self, bench):
        self.bench = bench
        if bench == "gsm8k":
            self.prompt = lambda q: V.PREFIX + f"Q: {q}\nA:"
            self.stops, self.fin, self.max_new, self.seeds = ("\nQ:", "\n\n"), V.finish, 256, (1000, 4000)
        else:
            import value_math as M
            self.prompt = lambda q: M.COT_PREFIX + f"Problem:\n{q}\n\nSolution:\n"
            self.stops, self.fin, self.max_new, self.seeds = M.STOPS, M.cot_finish, M.MAX_NEW, (1000, 4000)

    def install(self):
        """value.run_path and the finish functions read these module globals."""
        V.STOPS, V.MAX_NEW = self.stops, self.max_new
        V.finish = _GSM_FINISH if self.bench == "gsm8k" else self.fin

    def cut(self, text):
        import value_stack as ST
        return ST.cut(self.bench, text)

    def answer(self, lm, tokens):
        p = V.Path(list(tokens), [], None)
        self.fin(lm, p)
        return p.answer


_GSM_FINISH = V.finish


def complete(lm, B, tokens):
    """The path rule of the contract: end-of-document, a benchmark stop string in the whole text, or the token limit."""
    return tokens[-1] in (151643, 151645) or len(tokens) >= B.max_new or any(s in lm.decode(tokens) for s in B.stops)


def grow_many(bl, B, state, parents, rngs):
    """One step for each parent at once (batch_lm.BatchLM); returns [(step tokens, path complete)]."""
    lm = bl.lm
    stop = lambda new, whole: any(s in lm.decode(whole) for s in B.stops) or step_ended(lm.decode(new), len(new))
    news = bl.continue_many(state, parents, rngs, stop, B.max_new)
    return [(nw, complete(lm, B, list(p) + nw)) for p, nw in zip(parents, news)]


def search(bl, prm, B, problem, state, index, method):
    """B19 / D19 / R19. Returns the pool [(tokens, score)] in completion order and the tokens sampled.
    state: bl.prompt_state(prompt ids). All step samples of an iteration are drawn in one batch."""
    lm = bl.lm
    code = CODES[method]
    groups = 4 if method == "D19" else 1
    keep = 1 if method == "D19" else KEEP
    noise = np.random.default_rng([19, code, index, 10 ** 6])
    pool, spent = [], 0
    active = [[] for _ in range(groups)]          # per group: paths (token lists) still growing
    for it in range(MAX_STEPS):
        meta, parents, rngs = [], [], []
        for g in range(groups):
            ps = active[g] if it else [[]]
            per = (N_SAMPLES // groups) if it == 0 else CHILDREN
            for pi, toks in enumerate(ps):
                for c in range(per):
                    meta.append(g)
                    parents.append(toks)
                    rngs.append(np.random.default_rng([19, code, index, it, g * 1000 + pi * 10 + c]))
        if not parents:
            break
        cands = []                                 # (group, tokens, complete)
        for g, p, (nw, done) in zip(meta, parents, grow_many(bl, B, state, parents, rngs)):
            spent += len(nw)
            cands.append((g, list(p) + nw, done))
        if method == "R19":
            scores = [float(noise.random()) for _ in cands]
        else:
            scores = prm_last(prm, problem, [B.cut(lm.decode(t)) for _, t, _ in cands])
        for g in range(groups):
            mine = sorted([(-1.0 if scores[k] is None else scores[k], k) for k, (gg, _, _) in enumerate(cands) if gg == g], key=lambda x: (-x[0], x[1]))
            active[g] = []
            for _, k in mine[:keep]:
                _, t, done = cands[k]
                if done:
                    pool.append((t, scores[k]))
                else:
                    active[g].append(t)
        if not any(active):
            break
    for g in range(groups):                        # the step cap: still-growing paths join the pool as they stand
        for t in active[g]:
            s = (float(noise.random()) if method == "R19" else prm_last(prm, problem, [B.cut(lm.decode(t))])[0])
            pool.append((t, s))
    return pool, spent


def w16(bl, B, state, index):
    """The 16 independent samples (seeds 1000*i+j, 4000*i+j), drawn in one batch."""
    lm = bl.lm
    rngs = [np.random.default_rng(s * index + j) for s in B.seeds for j in range(8)]
    stop = lambda new, whole: any(s in lm.decode(whole) for s in B.stops)
    return bl.continue_many(state, [[] for _ in rngs], rngs, stop, B.max_new)


def rows_of(bench):
    if bench == "gsm8k":
        import value_fresh as F
        return [{"index": p["index"], "problem": p["question"], "gold": p["gold"]} for p in F.fresh_problems()]
    import value_math as M
    return [{"index": p["index"], "problem": p["problem"], "gold": p["gold"]} for p in M.load() if p["index"] % 2 == 1]


def run(bench, model, outdir, shard, nshards, threads=4):
    import value_eos_run as E                     # end-of-document stop (patches lm.decode)
    import value_stack as ST
    B = Bench(bench)
    probs = [p for k, p in enumerate(rows_of(bench)) if k % nshards == shard]
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"beam-{bench}-{model.replace('/', '_')}-shard{shard}.jsonl")
    done = {r["index"] for r in lines(path)} if os.path.exists(path) else set()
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
        rec = {"index": i, "repo": model, "bench": bench, "gold": pr["gold"], "amendment": "VALUE_AMEND_19", "engine": "batch_lm (record 5017)",
               "machine": V.machine(), "inputs": lm.inputs, "prm_inputs": prm.inputs, "methods": {}}
        wt = w16(bl, B, state, i)
        rec["W16"] = {"paths": wt, "answers": [B.answer(lm, t) for t in wt],
                      "scores": prm_last(prm, pr["problem"], [B.cut(lm.decode(t)) for t in wt]), "tokens": sum(len(t) for t in wt)}
        for m in ("B19", "D19", "R19"):
            pool, spent = search(bl, prm, B, pr["problem"], state, i, m)
            rec["methods"][m] = {"paths": [t for t, _ in pool], "answers": [B.answer(lm, t) for t, _ in pool],
                                 "scores": [s for _, s in pool], "tokens": spent}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(i, {m: rec["methods"][m]["answers"][:4] for m in rec["methods"]}, "|", pr["gold"], flush=True)


# ---------------------------------------------------------------- resuming across runs
def lines(path):
    out = []
    for l in open(path):
        if l.strip():
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:              # a line cut off when a runner was shut down
                pass
    return out


def todo(prior):
    got = {(r["bench"], r["repo"], r["index"]) for p in glob.glob(os.path.join(prior, "**", "beam-*.jsonl"), recursive=True)
           for r in lines(p) if r.get("amendment") == "VALUE_AMEND_19"}
    out = []
    for bench, model, n in SHARDS:
        idx = [p["index"] for p in rows_of(bench)]
        for k in range(n):
            if any((bench, model, i) not in got for j, i in enumerate(idx) if j % n == k):
                out.append({"bench": bench, "model": model, "n": n, "shard": k})
    return out


def prep(prior, outdir, bench, model, shard):
    os.makedirs(outdir, exist_ok=True)
    name = f"beam-{bench}-{model.replace('/', '_')}-shard{shard}.jsonl"
    recs = {}
    for p in sorted(glob.glob(os.path.join(prior, "**", name), recursive=True)):
        for r in lines(p):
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
