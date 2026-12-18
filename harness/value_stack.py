"""Value amendment 17 (tasks/VALUE_AMEND_17.json, record 5009): generation for the stacked decoder.

  python value_stack.py run BENCH MODEL ROWSDIR OUTDIR --shard K --nshards N [--bf16]
  python value_stack.py prmtest

run: for each stored row of BENCH (gsm8k: VALUE_AMEND_12 rows; math: VALUE_AMEND_15 rows) of
MODEL, 8 more CoT samples with the original prompt (seeds 4000*index+j) and their
teacher-forced confidences; then the generator is released and every CoT-16 trace is scored
by Skywork-o1-Open-PRM-Qwen-2.5-1.5B exactly as its reference inference. Scoring is in
stack_score.py, so editing it never restarts this generation.
"""
import gc, glob, json, math, os, sys
import numpy as np
import value as V

PRM_REPO = "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B"
N_EXTRA = 8
SEED = 4000
_STOPS, _FINISH = V.STOPS, V.finish        # value.py's GSM8K defaults, kept before any patch


def rows(bench, d):
    pat, amend = ("fresh-*.jsonl", "VALUE_AMEND_12") if bench == "gsm8k" else ("math-*.jsonl", "VALUE_AMEND_15")
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "**", pat), recursive=True)):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                if r.get("amendment") == amend:
                    out[(r["repo"], r["index"])] = r
    return out


def cut(bench, text):
    if bench == "gsm8k":
        return V.truncate(text).strip()
    import value_math as M
    return M.cut_text(text).strip()


class PRM:
    """Qwen2 body + value head from the published weights; no repository code is run."""

    def __init__(self, threads=4):
        import torch
        from huggingface_hub import HfApi, snapshot_download
        from transformers import AutoTokenizer, Qwen2Config, Qwen2Model
        torch.set_num_threads(threads)
        self.torch = torch
        rev = HfApi().model_info(PRM_REPO).sha
        d = snapshot_download(PRM_REPO, revision=rev, allow_patterns=["config.json", "tokenizer*.json", "special_tokens_map.json",
                                                                       "added_tokens.json", "vocab.json", "merges.txt", "pytorch_model.bin"])
        cfg = json.load(open(os.path.join(d, "config.json")))
        for k in ("auto_map", "architectures", "transformers_version"):
            cfg.pop(k, None)
        self.tok = AutoTokenizer.from_pretrained(d)
        self.bos = self.tok.bos_token or "<|im_start|>"            # special_tokens_map.json gives <|im_start|>
        # memory-mapped weights assigned into a model built without its own random weights (amendment 22):
        # the same float32 values as before, without a second full copy of the model in memory
        sd = torch.load(os.path.join(d, "pytorch_model.bin"), map_location="cpu", weights_only=True, mmap=True)
        body = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        head = {k[len("v_head.summary."):]: v for k, v in sd.items() if k.startswith("v_head.summary.")}
        rest = sorted(k for k in sd if not k.startswith(("model.", "v_head.summary.")))
        assert not rest or rest == ["lm_head.weight"], rest
        conf = Qwen2Config(**cfg)
        with torch.device("meta"):
            self.m = Qwen2Model(conf)
        missing, unexpected = self.m.load_state_dict({k: v.float() for k, v in body.items()}, strict=False, assign=True)
        assert all("rotary_emb" in k for k in list(missing) + list(unexpected)), (missing, unexpected)
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
        self.m.rotary_emb = Qwen2RotaryEmbedding(config=conf)
        assert not any(t.is_meta for t in list(self.m.parameters()) + list(self.m.buffers()))
        del sd, body
        self.m = self.m.float().eval()
        self.w = head["weight"].float()                            # (1, hidden)
        self.b = head["bias"].float()
        self.step_id = self.tok.encode("\n")[-1]
        self.inputs = {"repo": PRM_REPO, "commit": rev, "weights_sha256": V.sha256_file(os.path.join(d, "pytorch_model.bin")),
                       "bos": self.bos}

    def prepare(self, problem, response):
        """skywork-o1-prm-inference model_utils/io_utils.prepare_input, step_token = newline."""
        ids = self.tok.encode(self.bos + problem + "\n")
        flags = [0] * len(ids)
        for step in response.split("\n"):
            s = self.tok.encode(step) if step != "" else []
            s += [self.step_id]
            ids += s
            flags += [0] * (len(s) - 1) + [1]
        return ids, flags

    def score(self, problem, response):
        """(mean step reward, step rewards): sigmoid of the value head at each step's last token."""
        torch = self.torch
        ids, flags = self.prepare(problem, response)
        with torch.inference_mode():
            h = self.m(input_ids=torch.tensor([ids])).last_hidden_state[0]
            r = torch.sigmoid(h @ self.w.T + self.b).squeeze(-1).tolist()
        steps = [x for x, f in zip(r, flags) if f]
        return (sum(steps) / len(steps) if steps else None), steps


def run(bench, model, rowsdir, outdir, shard, nshards, bf16=False, threads=4):
    import value_eos_run as E                  # end-of-document stop (patches V.run_path)
    import value_conf as CF
    R = {k[1]: r for k, r in rows(bench, rowsdir).items() if k[0] == model}
    idx = sorted(R)
    assert len(idx) == (400 if bench == "gsm8k" else (100 if "4B" in model else 500)), ("incomplete rows", model, len(idx))
    mine = [i for k, i in enumerate(idx) if k % nshards == shard]
    os.makedirs(outdir, exist_ok=True)
    tag = f"{bench}-{model.replace('/', '_')}-shard{shard}"
    gpath, path = os.path.join(outdir, f"stackgen-{tag}.jsonl"), os.path.join(outdir, f"stack-{tag}.jsonl")
    if bench == "gsm8k":
        import value_verify as W
        Q = W.gsm_questions()
        prompt = lambda q: V.PREFIX + f"Q: {q}\nA:"
        V.STOPS, V.finish, V.MAX_NEW = _STOPS, _FINISH, 256
    else:
        import value_math as M
        Q = {p["index"]: p["problem"] for p in M.load()}
        prompt = lambda q: M.COT_PREFIX + f"Problem:\n{q}\n\nSolution:\n"
        V.STOPS, V.finish, V.MAX_NEW = M.STOPS, M.cot_finish, M.MAX_NEW
    # phase 1: extra CoT samples and their confidences (resumable)
    gen = {json.loads(l)["index"]: json.loads(l) for l in open(gpath) if l.strip()} if os.path.exists(gpath) else {}
    todo = [i for i in mine if i not in gen]
    lm = None
    if todo:
        if bf16:
            import value_code as C
            lm = E.patch(C.HF16(model, threads))
        else:
            lm = E.patch(V.HF(model, threads))
        for i in todo:
            ids = lm.encode(prompt(Q[i]))
            state = lm.extend(None, ids)
            ps = [V.run_path(lm, state, [], [], "sample", np.random.default_rng(SEED * i + j))[0] for j in range(N_EXTRA)]
            rec = {"index": i, "paths": [p.tokens for p in ps], "answers": [p.answer for p in ps],
                   "conf": CF.score_paths(lm, ids, [p.tokens for p in ps]), "inputs": lm.inputs}
            with open(gpath, "a") as f:
                f.write(json.dumps(rec) + "\n")
            gen[i] = rec
            print("gen", i, rec["answers"], flush=True)
        del lm
        gc.collect()
    # phase 2: reward-model scores of all 16 CoT traces (resumable)
    done = {json.loads(l)["index"] for l in open(path) if l.strip()} if os.path.exists(path) else set()
    if [i for i in mine if i not in done]:
        from transformers import AutoTokenizer
        dec = AutoTokenizer.from_pretrained(model)
        decode = lambda t: dec.decode([x for x in t if x not in (151643, 151645)])
        prm = PRM(threads)
        for i in mine:
            if i in done:
                continue
            r = R[i]
            paths16 = list(r["methods"]["cot-8"]["paths"]) + list(gen[i]["paths"])
            texts = [cut(bench, decode(t)) for t in paths16]
            sc = [prm.score(Q[i], t) for t in texts]
            rec = {"index": i, "repo": model, "bench": bench, "amendment": "VALUE_AMEND_17", "machine": V.machine(),
                   "inputs": gen[i]["inputs"], "prm_inputs": prm.inputs,
                   "extra": {"paths": gen[i]["paths"], "answers": gen[i]["answers"]}, "conf_extra": gen[i]["conf"],
                   "prm16": [s for s, _ in sc], "prm16_steps": [st for _, st in sc]}
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("prm", i, [None if s is None else round(s, 3) for s, _ in sc], flush=True)


def prmtest():
    """The reference example of the model card: the sound solution must outscore a corrupted copy."""
    prm = PRM()
    q = ("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day "
         "with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make "
         "every day at the farmers' market?")
    good = ("Janet's ducks lay 16 eggs per day.\nShe uses 3 + 4 = 7 eggs.\nShe sells 16 - 7 = 9 eggs.\n"
            "She makes 9 * 2 = 18 dollars.\nThe answer is 18.")
    bad = ("Janet's ducks lay 16 eggs per day.\nShe uses 3 + 4 = 8 eggs.\nShe sells 16 - 8 = 7 eggs.\n"
           "She makes 7 * 2 = 15 dollars.\nThe answer is 15.")
    g, gs = prm.score(q, good)
    b, bs = prm.score(q, bad)
    print(json.dumps({"good": g, "bad": b, "good_steps": gs, "bad_steps": bs, "inputs": prm.inputs}))
    assert g is not None and b is not None and g > b, (g, b)


def main():
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "prmtest":
        return prmtest()
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    run(a[1], a[2], a[3], a[4], int(opt("--shard", 0)), int(opt("--nshards", 1)), "--bf16" in a, int(opt("--threads", 4)))


if __name__ == "__main__":
    main()
