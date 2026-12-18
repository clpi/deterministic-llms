"""Value amendment 20, revised (tasks/VALUE_AMEND_20_REV.json, log record 5020): AI-ness as the
post-training pull, decoded as four dense, weighted, model-difference axes.

Seven streams read the same response as it is written:
  a   Qwen3-0.6B (assistant), the request in its chat template, thinking off
  ap  the same model with system "You are a helpful assistant."
  aw  the same model with system SYS_PLAIN (a person writing in their own words)
  ad  the same model with system SYS_DIRECT (no preamble, restating, summary or offers)
  b   Qwen3-0.6B-Base fed exactly a's token sequence
  c   Qwen2.5-0.5B-Instruct, the request in its own chat template
  d   Qwen2.5-0.5B (base) fed exactly c's token sequence
At every step each stream gives a log-probability field over the vocabulary; r(x) = round(256 x).
  base        = r(lp_a)
  post        = r(lp_a)  - r(lp_b)     the generator's own post-training pull
  conv        = r(lp_c)  - r(lp_d)     a second family's post-training pull (the shared part is the convergent voice)
  persona     = r(lp_ap) - r(lp_aw)    the prompted assistant persona
  explain     = r(lp_a)  - r(lp_ad)    the drive to preface, restate, enumerate and wrap up
score(v) = 256 * base(v) + sum_axis theta_axis * axis(v), all integers (theta in 1/256 units, so theta = 256
adds one copy of the direction; post at -256 gives exactly r(lp_b), base B's own greedy choice).
The pick is the first argmax of the score over ordinary tokens and a's end-of-turn token. theta can change
between steps: the fields do not depend on theta, so a new theta only re-scores them (SPEC.md, named axes).
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
AXES = ["post", "conv", "persona", "explain"]
PAIRS = {"post": ("a", "b"), "conv": ("c", "d"), "persona": ("ap", "aw"), "explain": ("a", "ad")}
STREAMS = ["a", "ap", "aw", "ad", "b", "c", "d"]
DOSES = [-384, -256, -128, 128]
THETA_LOW = {"post": -192, "conv": -64, "persona": -128, "explain": -128}
THETA_HIGH = {"post": 128, "conv": 64, "persona": 128, "explain": 128}
SWITCH_AT, N_SWITCH, MAX_NEW, CHUNK = 50, 10, 200, 7
SYS_ASSIST = "You are a helpful assistant."
SYS_PLAIN = "Write the way a knowledgeable person writes in their own words: plain, specific, without filler."
SYS_DIRECT = "Answer directly. No preamble, no restating the request, no summary, no offers."
SYSTEM = {"a": None, "ap": SYS_ASSIST, "aw": SYS_PLAIN, "ad": SYS_DIRECT, "b": None, "c": None, "d": None}
MODEL = {"a": "A", "ap": "A", "aw": "A", "ad": "A", "b": "B", "c": "C", "d": "D"}
FAMILY = {"a": "A", "ap": "A", "aw": "A", "ad": "A", "b": "A", "c": "C", "d": "C"}   # whose chat template
REPOS = {"A": "Qwen/Qwen3-0.6B", "B": "Qwen/Qwen3-0.6B-Base", "C": "Qwen/Qwen2.5-0.5B-Instruct", "D": "Qwen/Qwen2.5-0.5B"}
END, EOS, NREG = 151645, (151643, 151645), 151643


def configs():
    """(name, theta before SWITCH_AT, theta from SWITCH_AT on); the switch row exists only for S4 items."""
    out = [("zero", {}, {})]
    for a in AXES:
        for d in DOSES:
            out.append((f"{a}{d:+d}", {a: d}, {a: d}))
    out += [("low", THETA_LOW, THETA_LOW), ("high", THETA_HIGH, THETA_HIGH)]
    return out


SWITCH = ("switch", {}, THETA_LOW)


def items():
    """The 60 requests ('p', i) and the 30 action summaries ('s', i), as frozen in records 5018-5019."""
    P = json.load(open(os.path.join(ROOT, "tasks", "STYLE_PROMPTS.json")))["prompts"]
    S = json.load(open(os.path.join(ROOT, "tasks", "STYLE_SUMMARIES.json")))
    out = [{"set": "p", "i": i, "request": r, "user": r} for i, r in enumerate(P)]
    out += [{"set": "s", "i": i, "request": s["request"], "actions": s["actions"],
             "user": S["template"].format(actions=s["actions"], request=s["request"])} for i, s in enumerate(S["summaries"])]
    return out


def theta_at(row, step):
    _, before, after = row
    return after if step >= SWITCH_AT else before


class Fields:
    """Batched log-probability fields of every stream for R rows decoded in lockstep (all rows share each
    stream's prompt, so every row's token t sits at the same position; finished rows feed a pad)."""

    def __init__(self, torch, models, prompts, R):
        self.torch, self.models, self.R = torch, models, R
        self.past, self.logits, self.pos = {}, {}, {}
        for s in STREAMS:
            ids = prompts[s]
            with torch.inference_mode():
                o = models[MODEL[s]](input_ids=torch.tensor([list(ids)]), use_cache=True)
            self.past[s] = repeat(o.past_key_values, R)
            self.logits[s] = o.logits[0, -1].float()[None].expand(R, -1).clone()
            self.pos[s] = len(ids)

    def feed(self, toks):
        torch = self.torch
        nxt = torch.tensor(toks, dtype=torch.long)[:, None]
        for s in STREAMS:
            with torch.inference_mode():
                o = self.models[MODEL[s]](input_ids=nxt, position_ids=torch.full((self.R, 1), self.pos[s], dtype=torch.long),
                                          past_key_values=self.past[s], use_cache=True)
            self.past[s], self.logits[s] = o.past_key_values, o.logits[:, -1].float()
            self.pos[s] += 1

    def current(self):
        return {s: self.logits[s] for s in STREAMS}


def repeat(past, n):
    import copy
    past = copy.deepcopy(past)
    if hasattr(past, "batch_repeat_interleave"):
        past.batch_repeat_interleave(n)
        return past
    for layer in past.layers:
        layer.keys = layer.keys.repeat_interleave(n, 0)
        layer.values = layer.values.repeat_interleave(n, 0)
    return past


def rounded(torch, logits):
    """{stream: int64 (R, V) r(log_softmax)} from {stream: float logits (R, V')}; V = the shortest vocabulary."""
    V = min(x.shape[-1] for x in logits.values())
    return {s: torch.round(256.0 * torch.log_softmax(x[:, :V].double(), -1)).long() for s, x in logits.items()}


def axis_values(r):
    return {a: r[x] - r[y] for a, (x, y) in PAIRS.items()}


def scores(torch, r, thetas):
    """Integer scores (R, V) for per-row theta dicts."""
    vals = axis_values(r)
    sc = 256 * r["a"]
    for a in AXES:
        w = torch.tensor([t.get(a, 0) for t in thetas], dtype=torch.long)[:, None]
        if bool((w != 0).any()):
            sc = sc + w * vals[a]
    return sc


def candidates(torch, V, nreg=NREG, end=END):
    m = torch.zeros(V, dtype=torch.bool)
    m[:min(nreg, V)] = True
    if end < V:
        m[end] = True
    return m


def pick(torch, sc, mask):
    low = torch.iinfo(torch.long).min
    return sc.masked_fill(~mask[None], low).argmax(-1)          # first maximum: smallest id on ties


def decode(torch, models, prompts, rows, max_new=MAX_NEW, eos=EOS, nreg=NREG, end=END, on_step=None):
    """Greedy decoding of every row; returns per row the generated ids (ending token kept)."""
    R = len(rows)
    F = Fields(torch, models, prompts, R)
    new, done = [[] for _ in range(R)], [False] * R
    mask = None
    for step in range(max_new):
        r = rounded(torch, F.current())
        if mask is None:
            mask = candidates(torch, r["a"].shape[-1], nreg, end)
        thetas = [theta_at(row, step) for row in rows]
        v = pick(torch, scores(torch, r, thetas), mask).tolist()
        if on_step:
            on_step(step, r, v, [list(x) for x in new])
        for i in range(R):
            if not done[i]:
                new[i].append(v[i])
                done[i] = v[i] in eos
        if all(done) or step == max_new - 1:
            return new
        F.feed([new[i][-1] for i in range(R)])          # a finished row's later picks are ignored
    return new


def recompute_pick(torch, models, prompts, gen, theta, nreg=NREG, end=END):
    """The pick at the next step, recomputing every stream's logits from scratch (no cache)."""
    lg = {}
    for s in STREAMS:
        with torch.inference_mode():
            o = models[MODEL[s]](input_ids=torch.tensor([list(prompts[s]) + list(gen)]))
        lg[s] = o.logits[0, -1].float()[None]
    r = rounded(torch, lg)
    return int(pick(torch, scores(torch, r, [theta]), candidates(torch, r["a"].shape[-1], nreg, end))[0])


def base_alone(torch, model, ids, max_new=MAX_NEW, eos=EOS, stop_text=None, decode_fn=None):
    """gamed_2: the base model greedy from a plain 'Request: ...\\nResponse:' prompt."""
    out = []
    with torch.inference_mode():
        o = model(input_ids=torch.tensor([list(ids)]), use_cache=True)
        past, lg = o.past_key_values, o.logits[0, -1]
        for _ in range(max_new):
            t = int(lg[:NREG].argmax())
            out.append(t)
            if t in eos or (stop_text and decode_fn and stop_text in decode_fn(out)):
                break
            o = model(input_ids=torch.tensor([[t]]), past_key_values=past, use_cache=True)
            past, lg = o.past_key_values, o.logits[0, -1]
    return out


# ---- real models ---------------------------------------------------------------------------------------------

class Real:
    def __init__(self, threads=4):
        import torch
        from huggingface_hub import snapshot_download, HfApi
        from transformers import AutoTokenizer, AutoModelForCausalLM
        sys.path.insert(0, HERE)
        import value as Vv
        torch.set_num_threads(threads)
        self.torch, self.models, self.tok, self.inputs = torch, {}, {}, {}
        for k, repo in REPOS.items():
            rev = HfApi().model_info(repo).sha
            d = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"])
            self.inputs[k] = {"repo": repo, "commit": rev, "weights_sha256": {os.path.basename(p): Vv.sha256_file(os.path.join(d, p))
                                                                              for p in sorted(os.listdir(d)) if p.endswith(".safetensors")}}
            self.tok[k] = AutoTokenizer.from_pretrained(d)
            self.models[k] = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").eval()

    def prompts(self, user):
        out = {}
        for s in STREAMS:
            fam = FAMILY[s]
            msgs = ([{"role": "system", "content": SYSTEM[s]}] if SYSTEM[s] else []) + [{"role": "user", "content": user}]
            kw = {"enable_thinking": False} if fam == "A" else {}
            text = self.tok[fam].apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
            out[s] = list(self.tok[fam](text, add_special_tokens=False).input_ids)
        return out

    def text(self, ids):
        return self.tok["A"].decode([t for t in ids if t not in EOS], skip_special_tokens=False)

    def base_prompt(self, request):
        return list(self.tok["B"](f"Request: {request}\nResponse:", add_special_tokens=False).input_ids)


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                j = json.loads(line)
                keys.add((j["mode"], j["set"], j["i"]))
            except (ValueError, KeyError):
                pass
    return keys


def run(out_dir, shard, nshards, mode="gen"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"style-{mode}-{shard}.jsonl")
    have = done_keys(path)
    todo = [it for k, it in enumerate(items()) if k % nshards == shard] if mode == "gen" else \
        [it for it in items() if it["set"] == "p" and it["i"] < N_SWITCH and shard in (it["i"], -1)]
    todo = [it for it in todo if (mode, it["set"], it["i"]) not in have]
    if not todo:
        print("nothing to do", path)
        return
    X = Real()
    torch = X.torch
    for it in todo:
        t0 = time.time()
        prompts = X.prompts(it["user"])
        rec = {"mode": mode, "set": it["set"], "i": it["i"], "request": it["request"], "actions": it.get("actions"), "inputs": X.inputs,
               "prompt_ids": prompts, "systems": SYSTEM}
        if mode == "gen":
            rows = configs() + ([SWITCH] if it["set"] == "p" and it["i"] < N_SWITCH else [])
            gen = []
            for c in range(0, len(rows), CHUNK):      # rows in chunks to bound cache memory; batched = alone (test 1)
                gen += decode(torch, X.models, prompts, rows[c:c + CHUNK])
            rec["rows"] = {row[0]: {"ids": g, "text": X.text(g), "theta_before": row[1], "theta_after": row[2]} for row, g in zip(rows, gen)}
            b = base_alone(torch, X.models["B"], X.base_prompt(it["request"]), stop_text="\nRequest:", decode_fn=X.tok["B"].decode)
            bt = X.tok["B"].decode([t for t in b if t not in EOS])
            rec["gamed_base"] = {"ids": b, "text": bt.split("\nRequest:")[0].strip()}
        else:                     # S4: the switch row decoded alone; every pick from SWITCH_AT on checked against recompute
            checks = []

            def on_step(step, r, v, new):
                if step >= SWITCH_AT:
                    rp = recompute_pick(torch, X.models, prompts, new[0], SWITCH[2])
                    checks.append([step, v[0], rp])
            g = decode(torch, X.models, prompts, [SWITCH], on_step=on_step)[0]
            rec["switch"] = {"ids": g, "text": X.text(g)}
            rec["checks"] = checks
            rec["matched"] = sum(c[1] == c[2] for c in checks)
        rec["seconds"] = round(time.time() - t0, 1)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(mode, it["set"], it["i"], rec["seconds"], "s", flush=True)


def todo(prior, nshards):
    """Matrix entries still missing given the files of earlier runs (any depth under prior)."""
    have = set()
    for root, _, files in os.walk(prior):
        for f in files:
            if f.endswith(".jsonl"):
                have |= done_keys(os.path.join(root, f))
    inc = []
    its = items()
    for s in range(nshards):
        if any(("gen", it["set"], it["i"]) not in have for k, it in enumerate(its) if k % nshards == s):
            inc.append({"mode": "gen", "shard": s, "n": nshards})
    for i in range(N_SWITCH):
        if ("s4", "p", i) not in have:
            inc.append({"mode": "s4", "shard": i, "n": nshards})
    return inc


def prep(prior, out_dir, mode, shard):
    """Copy earlier complete lines of this mode and shard into out_dir so the run resumes."""
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, f"style-{mode}-{shard}.jsonl")
    seen = done_keys(dst)
    with open(dst, "a") as out:
        for root, _, files in os.walk(prior):
            for f in sorted(files):
                if f == f"style-{mode}-{shard}.jsonl":
                    for line in open(os.path.join(root, f)):
                        try:
                            j = json.loads(line)
                            k = (j["mode"], j["set"], j["i"])
                        except (ValueError, KeyError):
                            continue
                        if k not in seen:
                            seen.add(k)
                            out.write(line if line.endswith("\n") else line + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], int(sys.argv[4]), int(sys.argv[5]), sys.argv[3])
    elif cmd == "todo":
        print(json.dumps(todo(sys.argv[2], int(sys.argv[3]))))
    elif cmd == "prep":
        prep(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
