"""Value amendment 22 (tasks/VALUE_AMEND_22.json, record 5025): amendments 19 and 21 on the exact incremental
tree engine (tree_engine.py), in one job per shard.

  python value_tree.py run BENCH MODEL OUTDIR --shard K --nshards N [--limit P] [--max-methods M]
                                                                        generation (resumable per method)
  python value_tree.py profile BENCH MODEL OUTFILE [N]                   timing on N problems outside the test rows
  python value_tree.py todo PRIORDIR                                    shards still missing rows (JSON)
  python value_tree.py prep PRIORDIR OUTDIR BENCH MODEL SHARD           resume one shard from earlier runs

Per problem, in this order: W16 (amendment 19's 16 independent samples), B19, D19, R19 (amendment 19's
search rules and seeds) and B21, F21, R21 (amendment 21's). Rows go to beam-*.jsonl and back-*.jsonl with
engine "tree22"; the scorers read only tree22 rows.
"""
import glob, json, os, resource, sys, time
import numpy as np
import value as V
import value_beam as VB
import value_backtrack as VK
import tree_engine as TE

ENGINE = "tree22"
FIX = 5029          # back rows carry fix 5029: B21/R21 rows without it (condemned regrowth) are void
HALF_STORED = ("Qwen/Qwen3-1.7B-Base",)   # record 5035: the two float32 models do not fit 16 GB otherwise
BUDGET = {"Qwen/Qwen3-0.6B-Base": 512 * 1024 ** 2, "Qwen/Qwen3-1.7B-Base": 512 * 1024 ** 2}   # record 5031: 0.6B was 3 GiB; runners ran out of memory
# amendment 22's scope rule (record 5027), set from the profile alone: the first rows of each contracted order
SCOPE = {"gsm8k": 160, "math": 100}
SHARDS = [("gsm8k", "Qwen/Qwen3-0.6B-Base", 40), ("gsm8k", "Qwen/Qwen3-1.7B-Base", 80), ("math", "Qwen/Qwen3-1.7B-Base", 50)]


def rows(bench):
    return VB.rows_of(bench)[:SCOPE[bench]]


class Shim:
    """What the searches read from a batch_lm.BatchLM besides generation: the language model."""
    def __init__(self, lm):
        self.lm = lm


def make_tree(lm, prm, B, problem, prompt_ids, budget):
    steps = lambda n: VB.split_steps(B.cut(lm.decode(n.toks)))
    lines = lambda n: [l for l in (a.text.replace("\n", " ").strip() for a in n.path()) if l]
    return TE.Tree(lm, prm, problem, prompt_ids, steps, lines, budget)


def root():
    return VK.Node(0, None, -1, [], [], "", False)


def beam_search(eng, B, lm, index, method):
    """Amendment 19's B19 / D19 / R19 (value_beam.search) on tree nodes: same seeds, same selection."""
    code = VB.CODES[method]
    groups = 4 if method == "D19" else 1
    keep = 1 if method == "D19" else VB.KEEP
    noise = np.random.default_rng([19, code, index, 10 ** 6])
    r0 = root()
    pool, spent, made = [], 0, 0
    active = [[] for _ in range(groups)]
    stop = lambda new, whole: any(s in lm.decode(whole) for s in B.stops) or VB.step_ended(lm.decode(new), len(new))
    for it in range(VB.MAX_STEPS):
        meta, parents, rngs = [], [], []
        for g in range(groups):
            ps = active[g] if it else [r0]
            per = (VB.N_SAMPLES // groups) if it == 0 else VB.CHILDREN
            for pi, p in enumerate(ps):
                for c in range(per):
                    meta.append(g)
                    parents.append(p)
                    rngs.append(np.random.default_rng([19, code, index, it, g * 1000 + pi * 10 + c]))
        if not parents:
            break
        news = eng.grow(parents, rngs, stop, B.max_new)
        cands = []
        for g, p, nw in zip(meta, parents, news):
            spent += len(nw)
            made += 1
            toks = list(p.toks) + nw
            cands.append((g, VK.Node(made, p, it, toks, nw, lm.decode(nw), VB.complete(lm, B, toks))))
        if method == "R19":
            scores = [float(noise.random()) for _ in cands]
        else:
            scores = [eng.prm_last(n) for _, n in cands]
        for g in range(groups):
            mine = sorted([(-1.0 if scores[k] is None else scores[k], k) for k, (gg, _) in enumerate(cands) if gg == g], key=lambda x: (-x[0], x[1]))
            active[g] = []
            for _, k in mine[:keep]:
                n = cands[k][1]
                if n.complete:
                    pool.append((n.toks, scores[k]))
                else:
                    active[g].append(n)
        if not any(active):
            break
    for g in range(groups):
        for n in active[g]:
            pool.append((n.toks, float(noise.random()) if method == "R19" else eng.prm_last(n)))
    return pool, spent


def w16(eng, B, lm, index):
    """Amendment 19's 16 independent samples (seeds 1000*i+j, 4000*i+j) and their last-step rewards."""
    r0 = root()
    rngs = [np.random.default_rng(s * index + j) for s in B.seeds for j in range(8)]
    stop = lambda new, whole: any(s in lm.decode(whole) for s in B.stops)
    news = eng.grow([r0] * len(rngs), rngs, stop, B.max_new)
    leaves = [VK.Node(k + 1, r0, 0, nw, nw, lm.decode(nw), True) for k, nw in enumerate(news)]
    return news, [eng.prm_last(n) for n in leaves]


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def solve(lm, prm, B, pr, budget, which=("W16", "B19", "D19", "R19", "B21", "F21", "R21"), done=None, resume=None, save=None):
    """All methods on one problem. Returns (beam record part, back record part, timing). done(m, entry, timing)
    is called after each method (record 5032: a method is a pure function of the problem, so methods computed in
    different processes compose into the same row). Record 5037: resume {method: checkpoint} continues an
    amendment 21 search from its last iteration; save(method, state, seconds, jobs) is called after each one."""
    i, problem = pr["index"], pr["problem"]
    ids = lm.encode(B.prompt(problem))
    beam, back, timing = {"methods": {}}, {"methods": {}}, {}
    for m in which:
        t0 = time.time()
        eng = make_tree(lm, prm, B, problem, ids, budget)
        if m == "W16":
            wt, sc = w16(eng, B, lm, i)
            beam["W16"] = {"paths": wt, "answers": [B.answer(lm, t) for t in wt], "scores": sc, "tokens": sum(len(t) for t in wt)}
        elif m in VB.CODES:
            pool, spent = beam_search(eng, B, lm, i, m)
            beam["methods"][m] = {"paths": [t for t, _ in pool], "answers": [B.answer(lm, t) for t, _ in pool],
                                  "scores": [s for _, s in pool], "tokens": spent}
        else:
            code, cfg, rb = VK.METHODS[m]
            ck = (resume or {}).get(m)
            prev, jobs = (ck["seconds"], ck["jobs"]) if ck else (0.0, 0)
            sv = None if save is None else (lambda st, m=m, t0=t0, prev=prev, jobs=jobs: save(m, st, prev + time.time() - t0, jobs + 1))
            pool, spent, log = VK.search(Shim(lm), prm, B, problem, None, i, code, cfg, rb, eng=eng,
                                         resume=ck["state"] if ck else None, ckpt=sv)
            back["methods"][m] = {"paths": [t for t, _ in pool], "answers": [B.answer(lm, t) for t, _ in pool],
                                  "scores": [s for _, s in pool], "tokens": spent, "log": log}
            if ck:
                t0 -= prev
        timing[m] = {"seconds": round(time.time() - t0, 1), "engine": dict(eng.stats), "rss_mb": rss_mb()}
        if m in VK.METHODS and (resume or {}).get(m):
            timing[m]["resumed"] = {"jobs": (resume or {})[m]["jobs"] + 1, "from_iteration": resume[m]["state"]["it"],
                                    "engine_counts": "last job only"}
        del eng
        if done is not None:
            done(m, beam["W16"] if m == "W16" else (beam if m in VB.CODES else back)["methods"][m], timing[m])
    return beam, back, timing


def load(model, threads):
    import value_eos_run as E
    import value_stack as ST
    lm = E.patch(V.HF(model, threads))
    prm = ST.PRM(threads)
    if model in HALF_STORED:                     # record 5035: exact, output bit for bit unchanged
        import bf16_exact as BX
        for name, m in (("generator", lm.m), ("reward", prm.m)):
            n, freed = BX.compress(m, lm.torch)
            print(f"{name}: {n} Linear weights stored as exact bfloat16, {freed / 1024 ** 3:.2f} GiB freed", flush=True)
    return lm, prm


BEAM_M, BACK_M = ("W16", "B19", "D19", "R19"), ("B21", "F21", "R21")


def ckpt_path(outdir, tag, index, method):
    return os.path.join(outdir, f"ckpt-{tag}-{index}-{method}.json")


def write_ckpt(path, rec):
    """Atomic: a job stopped mid-write leaves the previous checkpoint (record 5037)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, separators=(",", ":"))
    os.replace(tmp, path)


def read_ckpt(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            c = json.load(f)
    except ValueError:
        return None
    return c if c.get("engine") == ENGINE and c.get("fix") == FIX and c.get("state", {}).get("format") == VK.CKPT else None


def parts(path):
    """Methods already computed (record 5032): {(index, method): part line}, the last line of each winning."""
    out = {}
    if os.path.exists(path):
        for r in VB.lines(path):
            if r.get("engine") == ENGINE and r.get("fix") == FIX:
                out[(r["index"], r["method"])] = r
    return out


def run(bench, model, outdir, shard, nshards, threads=4, limit=None, max_methods=None):
    """One shard. A problem whose beam row exists and whose back row predates record 5029 (file back-*.old.jsonl,
    written by prep) reruns only B21 and R21; F21 is copied, since it has no threshold and never condemns.
    Record 5032: each method's result is appended to part-*.jsonl as soon as it is computed, and a problem's
    rows are written once all its methods exist, so a job stopped mid-problem keeps the methods it finished.
    max_methods: stop after computing that many methods in this call, so the job can upload."""
    B = VB.Bench(bench)
    probs = [p for k, p in enumerate(rows(bench)) if k % nshards == shard]
    os.makedirs(outdir, exist_ok=True)
    tag = f"{bench}-{model.replace('/', '_')}-shard{shard}"
    bpath, kpath = os.path.join(outdir, f"beam-{tag}.jsonl"), os.path.join(outdir, f"back-{tag}.jsonl")
    opath, ppath = os.path.join(outdir, f"back-{tag}.old.jsonl"), os.path.join(outdir, f"part-{tag}.jsonl")
    done = {r["index"] for r in VB.lines(kpath) if r.get("fix") == FIX} if os.path.exists(kpath) else set()
    beamed = {r["index"] for r in VB.lines(bpath)} if os.path.exists(bpath) else set()
    old = {r["index"]: r for r in VB.lines(opath)} if os.path.exists(opath) else {}
    todo_ = [p for p in probs if p["index"] not in done][:limit]   # limit: stop after that many, so the job can upload
    if not todo_:
        return
    have = parts(ppath)
    budget = [max_methods]
    lm = prm = None
    for pr in todo_:
        i = pr["index"]
        redo = i in beamed and i in old
        need = ("B21", "R21") if redo else BEAM_M + BACK_M
        which = tuple(m for m in need if (i, m) not in have)
        if budget[0] is not None:
            if budget[0] <= 0:
                return
            which = which[:budget[0]]
        if which:
            if lm is None:
                lm, prm = load(model, threads)
            B.install()

            def keep(m, entry, t, i=i):
                rec = {"index": i, "method": m, "repo": model, "bench": bench, "engine": ENGINE, "fix": FIX,
                       "machine": V.machine(), "inputs": lm.inputs, "prm_inputs": prm.inputs, "entry": entry, "timing": t}
                with open(ppath, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                have[(i, m)] = rec
                cp = ckpt_path(outdir, tag, i, m)
                if os.path.exists(cp):
                    os.remove(cp)
                if budget[0] is not None:
                    budget[0] -= 1

            def save(m, st, seconds, jobs, i=i):
                write_ckpt(ckpt_path(outdir, tag, i, m), {"index": i, "method": m, "repo": model, "bench": bench,
                           "engine": ENGINE, "fix": FIX, "seconds": round(seconds, 1), "jobs": jobs, "state": st})

            resume = {m: c for m in which if m in VK.METHODS for c in [read_ckpt(ckpt_path(outdir, tag, i, m))] if c}
            solve(lm, prm, B, pr, BUDGET.get(model, 2 * 1024 ** 3), which, done=keep, resume=resume, save=save)
        if any((i, m) not in have for m in need):
            return                                   # out of method budget mid-problem; the next call resumes
        got = {m: have[(i, m)] for m in need}
        first = got[need[0]]
        beam, back = {"methods": {}}, {"methods": {}}
        for m, r in got.items():
            if m == "W16":
                beam["W16"] = r["entry"]
            else:
                (beam if m in BEAM_M else back)["methods"][m] = r["entry"]
        timing = {m: r["timing"] for m, r in got.items()}
        head = {"index": i, "repo": model, "bench": bench, "gold": pr["gold"], "engine": ENGINE,
                "machine": first["machine"], "inputs": first["inputs"], "prm_inputs": first["prm_inputs"], "timing": timing}
        if redo:
            back["methods"]["F21"] = old[i]["methods"]["F21"]
            head["timing"] = dict(old[i]["timing"], **timing)
            head["rerun"] = ["B21", "R21"]
        else:
            with open(bpath, "a") as f:
                f.write(json.dumps(dict(head, amendment="VALUE_AMEND_19", **beam)) + "\n")
        with open(kpath, "a") as f:
            f.write(json.dumps(dict(head, amendment="VALUE_AMEND_21", fix=FIX, **back)) + "\n")
        print(i, "rerun B21 R21" if redo else "", {m: timing[m]["seconds"] for m in timing},
              "rss", rss_mb(), flush=True)


def train_problems(n, bench="gsm8k"):
    """Timing problems outside every test row: the first n GSM8K training problems, or for MATH the first n
    even-index (DEV) problems of MATH-500 (the test rows are the odd ones)."""
    if bench == "math":
        import value_math as M
        return [{"index": p["index"], "problem": p["problem"], "gold": None} for p in M.load() if p["index"] % 2 == 0][:n]
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    p = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    t = pq.read_table(p).to_pylist()[:n]
    return [{"index": 10 ** 6 + k, "problem": r["question"], "gold": None} for k, r in enumerate(t)]


def profile(bench, model, outfile, n=2, threads=4):
    """Timing only: the outputs on training problems are not kept, only seconds, forward counts and memory."""
    B = VB.Bench(bench)
    t0 = time.time()
    lm, prm = load(model, threads)
    out = {"model": model, "load_seconds": round(time.time() - t0, 1), "rss_after_load_mb": rss_mb(), "problems": []}
    for pr in train_problems(n, bench):
        B.install()
        _, _, timing = solve(lm, prm, B, pr, BUDGET.get(model, 2 * 1024 ** 3))
        out["problems"].append(timing)
        print(json.dumps(timing), flush=True)
    with open(outfile, "w") as f:
        json.dump(out, f, indent=1)
    print("=== PROFILE", json.dumps({m: [p[m]["seconds"] for p in out["problems"]] for m in out["problems"][0]}), "rss", rss_mb())


def todo(prior):
    got = set()
    for p in glob.glob(os.path.join(prior, "**", "back-*.jsonl"), recursive=True):
        for r in VB.lines(p):
            if r.get("engine") == ENGINE and r.get("fix") == FIX:
                got.add((r["bench"], r["repo"], r["index"]))
    out = []
    for bench, model, n in SHARDS:
        idx = [p["index"] for p in rows(bench)]
        for k in range(n):
            if any((bench, model, i) not in got for j, i in enumerate(idx) if j % n == k):
                out.append({"bench": bench, "model": model, "n": n, "shard": k})
    return out


def prep(prior, outdir, bench, model, shard):
    """One shard's files from earlier runs, tree22 rows only. Beam rows are kept for every problem; back rows with
    fix 5029 go to back-*.jsonl and older back rows (void B21/R21, valid F21) to back-*.old.jsonl, for run()."""
    os.makedirs(outdir, exist_ok=True)
    tag = f"{bench}-{model.replace('/', '_')}-shard{shard}"
    beam, new, old = {}, {}, {}
    for p in sorted(glob.glob(os.path.join(prior, "**", f"beam-{tag}.jsonl"), recursive=True)):
        for r in VB.lines(p):
            if r.get("engine") == ENGINE:
                beam[r["index"]] = r
    for p in sorted(glob.glob(os.path.join(prior, "**", f"back-{tag}.jsonl"), recursive=True)):
        for r in VB.lines(p):
            if r.get("engine") == ENGINE:
                (new if r.get("fix") == FIX else old)[r["index"]] = r
    old = {i: r for i, r in old.items() if i in beam and i not in new}
    new = {i: r for i, r in new.items() if i in beam}
    for name, recs in (("beam", beam), ("back", new), ("back.old", old)):
        if recs:
            with open(os.path.join(outdir, f"{name.replace('.old', '')}-{tag}{'.old' if name.endswith('old') else ''}.jsonl"), "w") as f:
                f.write("".join(json.dumps(recs[i]) + "\n" for i in sorted(recs)))
    part = {}
    for p in sorted(glob.glob(os.path.join(prior, "**", f"part-{tag}.jsonl"), recursive=True)):
        part.update(parts(p))
    part = {k: r for k, r in part.items() if k[0] not in new}
    if part:
        with open(os.path.join(outdir, f"part-{tag}.jsonl"), "w") as f:
            f.write("".join(json.dumps(part[k]) + "\n" for k in sorted(part)))
    ck = {}                                          # record 5037: the furthest checkpoint of each unfinished method
    for p in sorted(glob.glob(os.path.join(prior, "**", f"ckpt-{tag}-*.json"), recursive=True)):
        c = read_ckpt(p)
        if c is None or c["index"] in new or (c["index"], c["method"]) in part:
            continue
        k = (c["index"], c["method"])
        if k not in ck or (c["state"]["it"], c["seconds"]) > (ck[k]["state"]["it"], ck[k]["seconds"]):
            ck[k] = c
    for (i, m), c in ck.items():
        write_ckpt(ckpt_path(outdir, tag, i, m), c)
    print(tag, "beam", len(beam), "back", len(new), "to rerun B21 R21", len(old), "methods kept", len(part),
          "checkpoints", {f"{i}-{m}": c["state"]["it"] for (i, m), c in sorted(ck.items())})


def fetch(bench, model):
    """Record 5036: resolve both models' commits once, download their files and the bench data into the cache,
    and print the pinned commits as JSON (HUB_REVS), so the method steps can run with HF_HUB_OFFLINE=1."""
    from huggingface_hub import snapshot_download
    import value_stack as ST
    files = {model: ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"],
             ST.PRM_REPO: ["config.json", "tokenizer*.json", "special_tokens_map.json", "added_tokens.json", "vocab.json",
                           "merges.txt", "pytorch_model.bin"]}
    revs = {}
    for repo, pats in files.items():
        revs[repo] = V.hub_rev(repo)
        for t in range(6):
            try:
                snapshot_download(repo, revision=revs[repo], allow_patterns=pats)
                break
            except Exception:
                if t == 5:
                    raise
                time.sleep(60 * (t + 1))
    VB.Bench(bench)
    rows(bench)
    print(json.dumps(revs, sort_keys=True))


def main():
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if a[0] == "run":
        lim = opt("--limit")
        mm = opt("--max-methods")
        return run(a[1], a[2], a[3], int(opt("--shard", 0)), int(opt("--nshards", 1)), int(opt("--threads", 4)),
                   int(lim) if lim else None, int(mm) if mm else None)
    if a[0] == "profile":
        return profile(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 2)
    if a[0] == "fetch":
        return fetch(a[1], a[2])
    if a[0] == "todo":
        return print(json.dumps(todo(a[1])))
    if a[0] == "prep":
        return prep(a[1], a[2], a[3], a[4], int(a[5]))
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
