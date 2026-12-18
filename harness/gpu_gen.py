"""Value amendment 18 (tasks/VALUE_AMEND_18.json, record 5010): the generation of amendments 12, 15,
16 and 17 on one GPU, many paths decoded at once, then the unchanged scorers on those rows.

  python gpu_gen.py all OUTDIR [--hub REPO] [--limit N] [--batch B]   every model, rewards, scoring
  python gpu_gen.py model MODEL OUTDIR [--bench B] [--limit N] [--batch B] [--with-prm] one cohort
  python gpu_gen.py prm OUTDIR                                        rewards for every stackgen file
  python gpu_gen.py score OUTDIR                                      amendments 15, 16, 17 on OUTDIR

Each path is decoded as value_eos_run.run_path does: greedy is the argmax of the logits; a sample
draws u = rng.random() from the path's own numpy generator (the CPU runs' seeds) and takes the
first index whose normalised cumulative probability at T=0.7 exceeds u, which is the rule of
numpy's Generator.choice(p=...); the end-of-document token, the benchmark's stop strings (looked
for in the whole decoded path) and the token limit end a path. Confidences (amendments 10/11)
come from the logits of the forward passes that chose the tokens. Output files keep the CPU runs'
names and fields, so the existing scorers read them unchanged.
"""
import glob, hashlib, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import value as V

EOS_IDS = (151643, 151645)
EOS_TEXT = ("<|endoftext|>", "<|im_end|>")
K_TOP, QSCALE, BOUND = 20, 256, 4
MODELS = ("Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-4B-Base")
WORKERS = min(8, max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)))
T0 = time.time()
CHUNK = 32
CHECKPOINT_VERSION = "prlm-gpu-chunks-v1"
MAX_BATCH_POSITIONS = 65536


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def batch_plan(items, max_new, batch):
    """Deterministic left-padding plan with a bounded live token-position envelope."""
    if batch <= 0 or max_new <= 0 or any(not p for p, _, _ in items):
        raise ValueError("positive batch/token limits and nonempty prompts required")
    order = sorted(range(len(items)), key=lambda i: -len(items[i][0]))
    start = 0
    while start < len(order):
        width = len(items[order[start]][0]) + max_new
        count = min(batch, max(1, MAX_BATCH_POSITIONS // width))
        yield order[start:start + count]
        start += count


class LM:
    """A causal LM that decodes many paths at once. model/tok may be injected (tests)."""

    def __init__(self, model, tok, device, inputs):
        import torch
        self.torch, self.m, self.tok, self.device, self.inputs = torch, model, tok, device, inputs
        self.pad = EOS_IDS[0]
        got = [self.tok.decode([i], skip_special_tokens=False) for i in EOS_IDS]
        assert got == list(EOS_TEXT), got

    @classmethod
    def hub(cls, repo, dtype):
        import torch
        from huggingface_hub import HfApi, snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        rev = HfApi().model_info(repo).sha
        d = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"])
        tok = AutoTokenizer.from_pretrained(d)
        dt = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
        m = AutoModelForCausalLM.from_pretrained(d, dtype=dt, attn_implementation="sdpa").to("cuda").eval()
        inputs = {"repo": repo, "commit": rev, "dtype": dtype, "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                  "batched": True, "amendment": "VALUE_AMEND_18",
                  "weights_sha256": {os.path.relpath(p, d): V.sha256_file(p) for p in sorted(glob.glob(os.path.join(d, "*.safetensors")))}}
        return cls(m, tok, "cuda", inputs)

    def encode(self, text):
        return list(self.tok(text, add_special_tokens=False).input_ids)

    def decode(self, ids):
        """value_eos_run.patch: the text up to the first end-of-document token."""
        ids = list(ids)
        i = next((k for k, x in enumerate(ids) if x in EOS_IDS), None)
        return self.tok.decode(ids if i is None else ids[:i], skip_special_tokens=False)

    def generate(self, items, stops, max_new, batch=64):
        """items: (prompt ids, "greedy" | "sample", seed). Returns per item (tokens, stats); stats per
        token (C, SC, LP, AM, CERT) as value_conf.score_paths computes them."""
        out = [None] * len(items)
        for idx in batch_plan(items, max_new, batch):
            for i, r in zip(idx, self._batch([items[i] for i in idx], stops, max_new)):
                out[i] = r
        return out

    def replay(self, items, selected, stops, max_new, batch):
        """Repeat the exact original sorted batches, including their nonselected paths."""
        wanted, result = set(selected), {}
        for ids in batch_plan(items, max_new, batch):
            if wanted.intersection(ids):
                got = self._batch([items[i] for i in ids], stops, max_new)
                result.update({i: r for i, r in zip(ids, got) if i in wanted})
        return result

    def _batch(self, items, stops, max_new):
        torch = self.torch
        n, L = len(items), max(len(p) for p, _, _ in items)
        ids = torch.full((n, L), self.pad, dtype=torch.long)
        mask = torch.zeros((n, L), dtype=torch.long)
        for r, (p, _, _) in enumerate(items):
            ids[r, L - len(p):] = torch.tensor(p)
            mask[r, L - len(p):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        rngs = [np.random.default_rng(seed) if mode == "sample" else None for _, mode, seed in items]
        greedy = torch.tensor([g is None for g in rngs], device=self.device)
        # A stop string first appears when the newest token completes it, so it lies inside the text of
        # the last len(stop) tokens (every token decodes to at least one character); a path stops at the
        # first such step, so looking at the tail is the same test as looking at the whole path.
        tail = 2 * max(len(s) for s in stops) + 8             # margin for tokens that decode to partial bytes
        toks, stats, done = [[] for _ in range(n)], [[] for _ in range(n)], [False] * n
        with torch.inference_mode():
            o = self.m(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
            past, logits, last = o.past_key_values, o.logits[:, -1], pos[:, -1]
            while True:
                lg = logits.float().double()                       # value.HF: float32 logits, then float64
                lp = torch.log_softmax(lg, -1)
                am = lg.argmax(-1)
                pr = torch.softmax(lg / V.TEMP, -1)                # value.sample: exp(l/T - max) / sum
                cdf = pr.cumsum(-1)
                cdf = cdf / cdf[:, -1:]
                u = torch.tensor([g.random() if g is not None and not d else 0.0 for g, d in zip(rngs, done)],
                                 dtype=torch.float64, device=self.device)
                drawn = torch.searchsorted(cdf, u[:, None], right=True)[:, 0].clamp(max=lg.shape[-1] - 1)
                v = torch.where(greedy, am, drawn)
                C = -lp.topk(K_TOP, -1).values.mean(-1)
                SC = -np.log(lg.shape[-1]) - lp.mean(-1)
                LP = lp.gather(1, v[:, None])[:, 0]
                q = torch.round(lg * QSCALE).topk(2, -1).values
                CERT = (q[:, 0] - q[:, 1]) > 2 * BOUND
                vv, cc, ss, ll, aa, ce = (x.tolist() for x in (v, C, SC, LP, am == v, CERT))
                for r in range(n):
                    if done[r]:
                        continue
                    toks[r].append(vv[r])
                    stats[r].append((cc[r], ss[r], ll[r], bool(aa[r]), bool(ce[r])))
                    if vv[r] in EOS_IDS or len(toks[r]) >= max_new or any(s in self.decode(toks[r][-tail:]) for s in stops):
                        done[r] = True
                if all(done):
                    break
                nxt = torch.tensor([t[-1] for t in toks], device=self.device)[:, None]
                mask = torch.cat([mask, torch.ones((n, 1), dtype=mask.dtype, device=self.device)], 1)
                last = last + 1
                o = self.m(input_ids=nxt, attention_mask=mask, position_ids=last[:, None], past_key_values=past, use_cache=True)
                past, logits = o.past_key_values, o.logits[:, -1]
        return list(zip(toks, stats))


def conf_of(tokens, st):
    """value_conf.score_paths for one path: the stats of the tokens before the first end-of-document token."""
    import value_conf as CF
    k = next((i for i, x in enumerate(tokens) if x in EOS_IDS), None)
    st = st if k is None else st[:k]
    if not st:
        return None
    C, SC, LP, AM, CERT = (list(x) for x in zip(*st))
    return CF.summarize(C, SC, LP, AM, CERT)


class _Locked:
    """The finish functions only call lm.decode; decoding stays serial while programs run in parallel."""

    def __init__(self, lm):
        self.lm, self.lock = lm, threading.Lock()

    def decode(self, ids):
        with self.lock:
            return self.lm.decode(ids)


def finish_all(lm, token_lists, fin):
    sh = _Locked(lm)

    def one(t):
        p = V.Path(list(t), [], None)
        fin(sh, p)
        # An overflowed numeric completion is an invalid answer, never a JSON
        # NaN/Infinity or a reason to discard the other problems in its chunk.
        if isinstance(p.answer, (float, np.floating)) and not np.isfinite(p.answer):
            p.answer = None
            p.invalid_numeric_answer = True
        return p
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(one, token_lists))


def pmap(f, xs):
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(f, xs))


# ---------------------------------------------------------------- benchmarks
def bench_spec(bench):
    """(question key, amendment, [(side, prompt(q), stops, finish, seed base, max_new)])."""
    if bench == "gsm8k":
        import value_pal as PAL
        return "question", "VALUE_AMEND_12", [
            ("cot", lambda q: V.PREFIX + f"Q: {q}\nA:", V.STOPS, V.finish, 1000, 256),
            ("pal", lambda q: PAL.PAL_PREFIX + f"Q: {q}\n\n{PAL.HEAD}", ("\nQ:",), PAL.pal_finish, 2000, 256)]
    if bench != "math":
        raise ValueError(f"unknown benchmark: {bench}")
    import value_math as M
    return "problem", "VALUE_AMEND_15", [
        ("cot", lambda q: M.COT_PREFIX + f"Problem:\n{q}\n\nSolution:\n", M.STOPS, M.cot_finish, 1000, M.MAX_NEW),
        ("pal", lambda q: M.PAL_PREFIX + f"Problem:\n{q}\n\n{M.HEAD}", M.STOPS, M.pal_finish, 2000, M.MAX_NEW)]


def gen_rows(lm, bench, probs, batch, replay=3):
    """Amendment 12 (gsm8k) or 15 (math) rows."""
    qkey, amend, sides = bench_spec(bench)
    rows = {}
    for pr in probs:
        r = {"index": pr["index"], "gold": pr["gold"], "repo": lm.inputs["repo"], "amendment": amend, "machine": V.machine(),
             "inputs": lm.inputs, "data_sha256": pr["data_sha256"], "methods": {}, "conf": {}}
        if bench == "math":
            r["level"], r["subject"] = pr["level"], pr["subject"]
        rows[pr["index"]] = r
    for side, prompt, stops, fin, seed, mx in sides:
        items, keys = [], []
        for pr in probs:
            ids, i = lm.encode(prompt(pr[qkey])), pr["index"]
            items.append((ids, "greedy", None)); keys.append((i, -1))
            items += [(ids, "sample", seed * i + j) for j in range(8)]
            keys += [(i, j) for j in range(8)]
        res = lm.generate(items, stops, mx, batch)
        ps = finish_all(lm, [t for t, _ in res], fin)
        for (i, j), (t, st), p in zip(keys, res, ps):
            name = side + ("-greedy" if j < 0 else "-8")
            m = rows[i]["methods"].setdefault(name, {"paths": [], "answers": []})
            m["paths"].append(t)
            m["answers"].append(p.answer)
            if bench == "math" and side == "pal" and j >= 0:
                m.setdefault("programs", []).append(p.program)
            rows[i]["conf"].setdefault(name, []).append(conf_of(t, st))
        # determinism record: greedy of the first problems again in an identical batch, and alone
        g = [k for k in range(len(items)) if keys[k][1] < 0][:replay]
        again = lm.replay(items, g, stops, mx, batch)
        for k in g:
            t2, _ = again[k]
            i, t = keys[k][0], res[k][0]
            alone = lm.generate([items[k]], stops, mx, 1)[0][0]
            rows[i].setdefault("replay_identical", {})[side] = t2 == t
            rows[i].setdefault("replay_alone_identical", {})[side] = alone == t
        log(bench, side, "done", len(items), "paths")
    return [rows[pr["index"]] for pr in probs]


def gen_verify(lm, bench, rows, Q, batch, all_rows=None, all_clusters=None):
    """Amendment 16 rows: 8 problem-only checkers (seeds 3000*i+j) and one CSV program per CoT trace."""
    import value_verify as W
    ck_pre, ck_head, cv_pre, cv_head, stops = W.prompts(bench)
    clus = W.gsm_clusters if bench == "gsm8k" else W.math_clusters
    R = {r["index"]: r for r in (all_rows if all_rows is not None else rows)}
    global_idx, idx = sorted(R), sorted(r["index"] for r in rows)
    nxt = {i: global_idx[(k + 1) % len(global_idx)] for k, i in enumerate(global_idx)}
    items, keys = [], []
    for i in idx:
        ids = lm.encode(ck_pre + ck_head(Q[i]))
        items += [(ids, "sample", 3000 * i + j) for j in range(W.N_CHECK)]
        keys += [(i, "ck", j) for j in range(W.N_CHECK)]
        for j, t in enumerate(R[i]["methods"]["cot-8"]["paths"]):
            text = W.cut(lm.decode(t), ("\nQ:", "\n\n") if bench == "gsm8k" else ("\n\nProblem:",))
            items.append((lm.encode(cv_pre + cv_head(Q[i], text)), "greedy", None))
            keys.append((i, "cv", j))
    res = lm.generate(items, stops, W.MAX_NEW, batch)
    body = {k: (len(t), W.cut(lm.decode(t), stops)) for k, (t, _) in zip(keys, res)}
    needed = set(idx) | {nxt[i] for i in idx}
    cl = all_clusters if all_clusters is not None else {i: clus(R[i]) for i in needed}
    jobs = []
    for i in idx:
        for j in range(W.N_CHECK):
            prog = "def check(answer):\n" + body[(i, "ck", j)][1]
            jobs += [(i, "ck", j, "own", prog, cl[i][1]), (i, "ck", j, "shuffled", prog, cl[nxt[i]][1])]
        for j in range(8):
            jobs.append((i, "cv", j, "own", "def verify():\n" + body[(i, "cv", j)][1], None))
    got = pmap(lambda x: W.run_checker(x[4], x[5]) if x[1] == "ck" else W.run_verify(x[4]), jobs)
    out_ = {(x[0], x[1], x[2], x[3]): g for x, g in zip(jobs, got)}
    recs = []
    for i in idx:
        checkers = [{"tokens": body[(i, "ck", j)][0], "program": "def check(answer):\n" + body[(i, "ck", j)][1],
                     "results": out_[(i, "ck", j, "own")], "shuffled": out_[(i, "ck", j, "shuffled")]} for j in range(W.N_CHECK)]
        csv = [{"tokens": body[(i, "cv", j)][0], "program": "def verify():\n" + body[(i, "cv", j)][1],
                "result": out_[(i, "cv", j, "own")]} for j in range(8)]
        recs.append({"index": i, "repo": lm.inputs["repo"], "bench": bench, "amendment": "VALUE_AMEND_16", "machine": V.machine(),
                     "inputs": lm.inputs, "clusters": [str(x) for x in cl[i][0]], "next_index": nxt[i],
                     "next_clusters": [str(x) for x in cl[nxt[i]][0]], "checkers": checkers, "csv": csv})
    log(bench, "verify done", len(items), "paths", len(jobs), "programs")
    return recs


def gen_extra(lm, bench, rows, Q, batch):
    """Amendment 17, generation half: 8 more CoT samples (seeds 4000*i+j) with confidences, and the texts
    the reward model scores (removed again when the rewards are added)."""
    import value_stack as ST
    _, _, sides = bench_spec(bench)
    _, prompt, stops, fin, _, mx = sides[0]
    items, keys = [], []
    for r in rows:
        ids = lm.encode(prompt(Q[r["index"]]))
        items += [(ids, "sample", 4000 * r["index"] + j) for j in range(8)]
        keys += [(r["index"], j) for j in range(8)]
    res = lm.generate(items, stops, mx, batch)
    ps = finish_all(lm, [t for t, _ in res], fin)
    ex = {}
    for (i, j), (t, st), p in zip(keys, res, ps):
        e = ex.setdefault(i, {"paths": [], "answers": [], "conf": []})
        e["paths"].append(t); e["answers"].append(p.answer); e["conf"].append(conf_of(t, st))
    out = []
    for r in rows:
        e = ex[r["index"]]
        paths16 = list(r["methods"]["cot-8"]["paths"]) + e["paths"]
        out.append({"index": r["index"], "repo": lm.inputs["repo"], "bench": bench, "amendment": "VALUE_AMEND_17", "machine": V.machine(),
                    "inputs": lm.inputs, "extra": {"paths": e["paths"], "answers": e["answers"]}, "conf_extra": e["conf"],
                    "texts16": [ST.cut(bench, lm.decode(t)) for t in paths16]})
    log(bench, "extra done", len(items), "paths")
    return out


# ---------------------------------------------------------------- files
def read(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def write(path, rows, hub=None, chunk_start=None):
    with open(path + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)
    push(path, hub)
    if CHECKPOINT_STREAM and chunk_start is not None:
        from hf_checkpoint_stream import emit_checkpoint
        emit_checkpoint(path, chunk_start)


CHECKPOINT_STREAM = False


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def checkpointed(path, inputs, expected_ids, build):
    """Reuse only a complete chunk bound to this exact execution recipe and row IDs."""
    key = digest(inputs)
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        if saved.get("input_sha256") != key or saved.get("row_sha256") != digest(saved.get("rows")):
            raise ValueError(f"checkpoint identity or content mismatch: {path}")
        rows = saved["rows"]
    else:
        rows = build()
        if [r.get("index") for r in rows] != list(expected_ids):
            raise ValueError("checkpoint builder returned missing, duplicate, or reordered rows")
        atomic_json(path, {"input_sha256": key, "row_sha256": digest(rows), "rows": rows})
    if [r.get("index") for r in rows] != list(expected_ids):
        raise ValueError(f"checkpoint ID mismatch: {path}")
    return rows


def push(path, hub):
    if not hub:
        return
    from huggingface_hub import HfApi
    for k in range(4):
        try:
            HfApi().upload_file(path_or_fileobj=path, path_in_repo=os.path.basename(path), repo_id=hub, repo_type="dataset")
            return
        except Exception as e:                              # a failed upload never loses the run
            log("upload failed", os.path.basename(path), repr(e)[:200])
            time.sleep(5 * (k + 1))


def questions(bench):
    if bench == "gsm8k":
        import value_fresh as F
        return F.fresh_problems()
    import value_math as M
    return M.load()


def plan(model):
    """(bench, number of problems, dtype) per model, as the CPU runs."""
    if model not in MODELS:
        raise ValueError(f"undeclared model: {model}")
    if "0.6B" in model:
        return [("gsm8k", 400)], "float32"
    if "1.7B" in model:
        return [("math", 500), ("gsm8k", 400)], "float32"
    return [("math", 100)], "bfloat16"


def run_model(model, outdir, limit=None, batch=64, hub=None, lm=None, only_bench=None):
    if batch <= 0 or (limit is not None and limit <= 0):
        raise ValueError("positive batch and smoke limit required")
    from evaluation_integrity import validate_phase
    os.makedirs(outdir, exist_ok=True)
    tag = model.replace("/", "_")
    benches, dtype = plan(model)
    todo = [(b, n) for b, n in benches if only_bench is None or b == only_bench]
    if not todo:
        raise ValueError(f"{model} has no preregistered {only_bench} benchmark")
    lm = lm or LM.hub(model, dtype)
    log("loaded", model, lm.inputs.get("device"))
    for bench, n in todo:
        probs = questions(bench)[:limit or n]
        Q = {p["index"]: p["question" if bench == "gsm8k" else "problem"] for p in probs}
        recipe = {"version": CHECKPOINT_VERSION, "model_inputs": lm.inputs, "bench": bench,
                  "problem_sha256": digest(probs), "ids": [p["index"] for p in probs],
                  "batch": batch, "chunk": CHUNK, "max_batch_positions": MAX_BATCH_POSITIONS,
                  "source_sha256": V.sha256_file(__file__),
                  "harness_sha256": {os.path.basename(p): V.sha256_file(p) for p in sorted(glob.glob(os.path.join(V.HERE, "*.py")))},
                  "partial": limit is not None, "planned_problems": n}
        mp = os.path.join(outdir, f"manifest-{bench}-{tag}.json")
        if os.path.exists(mp) and json.load(open(mp)) != recipe:
            raise ValueError(f"refusing to mix incompatible run recipes: {mp}")
        atomic_json(mp, recipe)
        ck = os.path.join(outdir, "checkpoints", f"{bench}-{tag}")
        os.makedirs(ck, exist_ok=True)
        rp = os.path.join(outdir, f"{'fresh' if bench == 'gsm8k' else 'math'}-{tag}-gpu.jsonl")
        rows = []
        for start in range(0, len(probs), CHUNK):
            block = probs[start:start + CHUNK]
            ids = [p["index"] for p in block]
            portion = checkpointed(os.path.join(ck, f"base-{start}.json"),
                        {"recipe": recipe, "stage": "base", "start": start}, ids,
                        lambda: gen_rows(lm, bench, block, batch, replay=3 if start == 0 else 0))
            control = validate_phase(portion, bench, model, ids, "base", require_provenance=True)
            if not control["complete"]:
                raise ValueError(f"invalid base checkpoint: {control}")
            rows.extend(portion)
            write(rp, rows, hub, chunk_start=start)
            log(bench, model, "base checkpoint", len(rows), "/", len(probs))
        vp = os.path.join(outdir, f"verify-{bench}-{tag}-gpu.jsonl")
        sp = os.path.join(outdir, f"stackgen-{bench}-{tag}-gpu.jsonl")
        import value_verify as W
        clusters = {r["index"]: (W.gsm_clusters if bench == "gsm8k" else W.math_clusters)(r) for r in rows}
        source = digest(rows)
        for stage, target in (("verify", vp), ("extra", sp)):
            completed = []
            for start in range(0, len(rows), CHUNK):
                block = rows[start:start + CHUNK]
                ids = [r["index"] for r in block]
                build = (lambda: gen_verify(lm, bench, block, Q, batch, rows, clusters)) if stage == "verify" else (lambda: gen_extra(lm, bench, block, Q, batch))
                portion = checkpointed(os.path.join(ck, f"{stage}-{start}.json"),
                                 {"recipe": recipe, "source": source, "stage": stage, "start": start}, ids, build)
                control = validate_phase(portion, bench, model, ids, stage, require_provenance=True)
                if not control["complete"]:
                    raise ValueError(f"invalid {stage} checkpoint: {control}")
                completed.extend(portion)
                write(target, completed, hub, chunk_start=start)
                log(bench, model, stage, "checkpoint", len(completed), "/", len(rows))
    del lm
    import gc, torch
    gc.collect()
    torch.cuda.empty_cache()


def run_prm(outdir, hub=None, batch=32):
    """Reward-model scores of the 16 CoT traces of every stackgen row -> the stack-*.jsonl rows of amendment 17."""
    import torch
    import value_stack as ST
    from evaluation_integrity import validate_phase
    todo = sorted(glob.glob(os.path.join(outdir, "stackgen-*-gpu.jsonl")))
    if not todo:
        return
    prm = ST.PRM()
    prm.m = prm.m.to("cuda")
    w, b = prm.w.to("cuda"), prm.b.to("cuda")
    reward_inputs = dict(prm.inputs, device=torch.cuda.get_device_name(0), batched=True,
                         dtype="float32", torch=torch.__version__, batch=batch, chunk=CHUNK)
    for gp in todo:
        rows = read(gp)
        if not rows:
            raise ValueError(f"empty reward source: {gp}")
        bench = rows[0]["bench"]
        repo = rows[0]["repo"]
        tag = f"{bench}-{repo.replace('/', '_')}"
        manifest_path = os.path.join(outdir, f"manifest-{tag}.json")
        with open(manifest_path) as stream:
            manifest = json.load(stream)
        control = validate_phase(rows, bench, repo, manifest["ids"], "extra", require_provenance=True)
        if not control["complete"]:
            raise ValueError(f"invalid reward source: {control}")
        all_questions = {p["index"]: p for p in questions(bench)}
        reward_questions = [all_questions[i] for i in manifest["ids"]]
        if digest(reward_questions) != manifest["problem_sha256"]:
            raise ValueError("reward questions changed after base generation")
        Q = {p["index"]: p["question" if bench == "gsm8k" else "problem"] for p in reward_questions}

        def build(block):
            work = [(k, j, *prm.prepare(Q[r["index"]], t)) for k, r in enumerate(block) for j, t in enumerate(r["texts16"])]
            work.sort(key=lambda x: -len(x[2]))
            scores, token_lengths = {}, {}
            for s in range(0, len(work), batch):
                chunk = work[s:s + batch]
                L = max(len(x[2]) for x in chunk)
                ids = torch.full((len(chunk), L), prm.tok.pad_token_id or 0, dtype=torch.long)
                att = torch.zeros((len(chunk), L), dtype=torch.long)
                for row_number, x in enumerate(chunk):
                    ids[row_number, :len(x[2])] = torch.tensor(x[2])
                    att[row_number, :len(x[2])] = 1
                with torch.inference_mode():
                    h = prm.m(input_ids=ids.to("cuda"), attention_mask=att.to("cuda")).last_hidden_state
                    rr = torch.sigmoid(h.float() @ w.T + b).squeeze(-1).tolist()
                for row_number, x in enumerate(chunk):
                    steps = [v for v, f in zip(rr[row_number][:len(x[2])], x[3]) if f]
                    scores[(x[0], x[1])] = ((sum(steps) / len(steps)) if steps else None, steps)
                    token_lengths[(x[0], x[1])] = len(x[2])
            out = []
            for k, source in enumerate(block):
                r = dict(source)
                n16 = len(r.pop("texts16"))
                r["prm_inputs"] = reward_inputs
                r["reward_source_sha256"] = digest(source)
                r["prm16"] = [scores[(k, j)][0] for j in range(n16)]
                r["prm16_steps"] = [scores[(k, j)][1] for j in range(n16)]
                r["prm16_input_tokens"] = [token_lengths[(k, j)] for j in range(n16)]
                out.append(r)
            return out

        completed = []
        for start in range(0, len(rows), CHUNK):
            block = rows[start:start + CHUNK]
            ids = [r["index"] for r in block]
            portion = checkpointed(os.path.join(outdir, "checkpoints", tag, f"reward-{start}.json"),
                          {"source": digest(block), "reward": reward_inputs, "code": V.sha256_file(__file__),
                           "prepare_code": V.sha256_file(ST.__file__), "questions": manifest["problem_sha256"]}, ids,
                          lambda: build(block))
            control = validate_phase(portion, bench, repo, ids, "stack", require_provenance=True)
            if not control["complete"]:
                raise ValueError(f"invalid reward checkpoint: {control}")
            completed.extend(portion)
            write(gp.replace("stackgen-", "stack-"), completed, hub, chunk_start=start)
            log("rewards", tag, "checkpoint", len(completed), "/", len(rows))


def score(outdir, hub=None):
    import value_math as M
    import value_verify as W
    import stack_score as SS
    final = os.path.join(V.ROOT, "out", "value", "final", "MATH.json")
    os.makedirs(os.path.dirname(final), exist_ok=True)
    res = {}
    for name, f in (("MATH", lambda o: M.summary(o, outdir)),
                    ("VERIFY", lambda o: W.summary(o, outdir, outdir, outdir)),
                    ("STACK", lambda o: SS.main(o, outdir, outdir, outdir, outdir))):
        o = os.path.join(outdir, f"{name}.json")
        print(f"=== {name} ===", flush=True)
        try:
            f(o)
            if name == "MATH":
                import shutil
                shutil.copy(o, final)                      # the scorers of 16 and 17 read the frozen MATH base here
            push(o, hub)
            res[name] = json.load(open(o))
        except Exception as e:
            import traceback
            traceback.print_exc()
            res[name] = {"error": repr(e)}
            atomic_json(os.path.join(outdir, "SCORING_ERRORS.json"), res)
            raise
        print(f"=== end {name} ===", flush=True)
    return res


def main():
    global CHECKPOINT_STREAM
    a = sys.argv[1:]
    CHECKPOINT_STREAM = "--checkpoint-stream" in a
    if not a:
        raise SystemExit(__doc__)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    limit = int(opt("--limit")) if opt("--limit") else None
    batch, hub = int(opt("--batch", 64)), opt("--hub")
    if a[0] == "model":
        run_model(a[1], a[2], limit, batch, hub, only_bench=opt("--bench"))
        if "--with-prm" in a:
            run_prm(a[2], hub)
        log("cohort done", a[1], opt("--bench", "all-declared"))
        return
    if a[0] == "prm":
        return run_prm(a[1], hub)
    if a[0] == "score":
        return score(a[1], hub)
    if a[0] == "all":
        out = a[1]
        os.makedirs(out, exist_ok=True)
        if hub:
            from huggingface_hub import snapshot_download
            try:                                           # resume: phases whose files exist are skipped
                snapshot_download(hub, repo_type="dataset", local_dir=out, allow_patterns=["*.jsonl"])
            except Exception as e:
                log("no earlier files", repr(e)[:200])
        # Finish the requested MATH primary work first; seeds and per-model
        # recipes are independent of execution order.
        for m in (MODELS[1], MODELS[2], MODELS[0]):
            run_model(m, out, limit, batch, hub)
        run_prm(out, hub)
        if limit is None:
            score(out, hub)
        log("all done")


if __name__ == "__main__":
    main()
