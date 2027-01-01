"""Checks for tree_engine.py and value_tree.py (amendment 22) without downloads.

1. In float64 (where batching and padding change nothing visible) the tree engine reproduces the batch_lm
   engine token for token for W16, B19, D19, R19 and the amendment 21 methods, with rewards equal to 1e-6.
2. In float32, as run: the byte bound of the LRU does not change any output (bound 0 replays every state).
3. The two runs of 2 give identical rows; a canonical reward agrees with one full forward of the reward model to 1e-4.
"""
import torch
from transformers import Qwen2Config, Qwen2Model
import test_gpu_gen as T
import test_value_beam as TB
import batch_lm as BL
import value_eos_run as E
import value_beam as VB
import value_backtrack as VK
import value_tree as VT


class TinyPRM:
    """A random Qwen2 body with a value head and a character tokenizer, shaped like value_stack.PRM."""
    def __init__(self, dtype):
        torch.manual_seed(1)
        cfg = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=2048)
        self.torch = torch
        self.m = Qwen2Model(cfg).to(dtype).eval()
        self.w = torch.randn(1, 32) * 0.5
        self.b = torch.tensor([0.1])
        self.bos = "<"
        self.inputs = {"repo": "tiny"}

        class Tok:
            def encode(s, text):
                return [ord(c) % 128 for c in text]
        self.tok = Tok()
        self.step_id = self.tok.encode("\n")[-1]

    def prepare(self, problem, response):
        ids = self.tok.encode(self.bos + problem + "\n")
        flags = [0] * len(ids)
        for step in response.split("\n"):
            s = self.tok.encode(step) if step != "" else []
            s += [self.step_id]
            ids += s
            flags += [0] * (len(s) - 1) + [1]
        return ids, flags


def full_reward(prm, problem, steps):
    ids, flags = prm.prepare(problem, "\n".join(steps) if steps else "")
    with torch.inference_mode():
        h = prm.m(input_ids=torch.tensor([ids])).last_hidden_state[0]
        r = torch.sigmoid(h.float() @ prm.w.T + prm.b).squeeze(-1).tolist()
    pos = [i for i, f in enumerate(flags) if f]
    return r[pos[-1]]


def close(a, b, tol):
    return all((x is None and y is None) or (x is not None and y is not None and abs(x - y) <= tol) for x, y in zip(a, b)) and len(a) == len(b)


def setup(dtype):
    m = T.tiny().to(dtype)
    lm = E.patch(T.CPU(m, T.Tok()))
    return lm, TinyPRM(dtype), TB.bench()


PROBLEM = "12 ab"


def float64_equivalence():
    lm, prm, B = setup(torch.float64)
    B.install()
    ids = lm.encode("Q: 12 ab\nA:")
    bl = BL.BatchLM(lm)
    state = bl.prompt_state(ids)
    for idx in (7,):                               # one problem keeps the check inside the CI per-script limit
        # W16
        old = VB.w16(bl, B, state, idx)
        eng = VT.make_tree(lm, prm, B, PROBLEM, ids, 1 << 40)
        new, sc = VT.w16(eng, B, lm, idx)
        assert old == new, ("W16", idx)
        assert close(sc, VB.prm_last(prm, PROBLEM, [B.cut(lm.decode(t)) for t in old]), 1e-6), ("W16 scores", idx)
        for m in ("B19", "D19", "R19"):
            p_old, s_old = VB.search(bl, prm, B, PROBLEM, state, idx, m)
            eng = VT.make_tree(lm, prm, B, PROBLEM, ids, 1 << 40)
            p_new, s_new = VT.beam_search(eng, B, lm, idx, m)
            assert [t for t, _ in p_old] == [t for t, _ in p_new] and s_old == s_new, (m, idx)
            assert close([s for _, s in p_old], [s for _, s in p_new], 1e-6), (m, idx)
        for m, (code, cfg, rb) in VK.METHODS.items():
            p_old, s_old, l_old = VK.search(bl, prm, B, PROBLEM, state, idx, code, cfg, rb)
            eng = VT.make_tree(lm, prm, B, PROBLEM, ids, 1 << 40)
            p_new, s_new, l_new = VK.search(VT.Shim(lm), prm, B, PROBLEM, None, idx, code, cfg, rb, eng=eng)
            assert [t for t, _ in p_old] == [t for t, _ in p_new] and s_old == s_new, (m, idx)
            assert l_old["selected"] == l_new["selected"] and l_old["blame"] == l_new["blame"], (m, idx)
            assert close([s for _, s in p_old], [s for _, s in p_new], 1e-6), (m, idx)
    print("float64: tree engine reproduces the batch_lm engine for W16, B19, D19, R19, B21, F21, R21")


def float32_exactness():
    lm, prm, B = setup(torch.float32)
    B.install()
    pr = {"index": 7, "problem": PROBLEM, "gold": None}
    lm.encode_prompt = None
    B.prompt = lambda q: "Q: " + q + "\nA:"
    a = VT.solve(lm, prm, B, pr, 1 << 40)
    b = VT.solve(lm, prm, B, pr, 0)
    strip = lambda x: (x[0], x[1])
    # two separate runs that agree also show determinism; the bound-0 run replays every state from scratch
    assert strip(a) == strip(b), "the cache bound changed an output"
    replays = sum(t["engine"]["replays"] for t in b[2].values())
    evict = sum(t["engine"]["evictions"] for t in b[2].values())
    assert replays > 0 and evict > 0, (replays, evict)
    # canonical last-step rewards against one full forward
    ids = lm.encode(B.prompt(PROBLEM))
    eng = VT.make_tree(lm, prm, B, PROBLEM, ids, 1 << 40)
    pool, _, _ = VK.search(VT.Shim(lm), prm, B, PROBLEM, None, 7, 4, VK.DEFAULT, False, eng=eng)
    worst, flips, n = 0.0, 0, 0
    for toks, s in pool:
        full = full_reward(prm, PROBLEM, VB.split_steps(B.cut(lm.decode(toks))))
        worst = max(worst, abs(full - s))
        flips += round(1000 * full) != round(1000 * s)
        n += 1
    assert worst <= 1e-4, worst
    print(f"float32: outputs identical with cache bound 0 ({replays} replays, {evict} evictions) and across runs;"
          f" canonical vs full reward: max diff {worst:.2e}, {flips} of {n} rounded rewards differ")
    return a[2]


def regeneration():
    """Record 5029: prep splits earlier rows; run reruns only B21 and R21 where a beam row and a void back row exist,
    copies F21, never rewrites a beam row, and solves a missing problem in full. Uses a stand-in for solve."""
    import json, os, tempfile
    calls = []

    def fake_solve(lm, prm, B, pr, budget, which=("W16", "B19", "D19", "R19", "B21", "F21", "R21"), done=None, **kw):
        calls.append((pr["index"], tuple(which)))
        beam = {"methods": {m: {"new": 1} for m in which if m in ("B19", "D19", "R19")}}
        back = {"methods": {m: {"new": 1} for m in which if m in ("B21", "F21", "R21")}}
        if "W16" in which:
            beam["W16"] = {"new": 1}
        for m in which:
            if done is not None:
                done(m, beam["W16"] if m == "W16" else (beam if m in ("B19", "D19", "R19") else back)["methods"][m], {"seconds": 0})
        return beam, back, {m: {"seconds": 0} for m in which}

    saved = VT.solve, VT.load, VT.rows, VT.V.machine, VB.Bench
    try:
        VT.solve, VT.load = fake_solve, lambda m, t: (type("L", (), {"inputs": {}})(), type("P", (), {"inputs": {}})())
        VT.rows = lambda bench: [{"index": i, "problem": str(i), "gold": None} for i in (1, 2, 3)]
        VT.V.machine = lambda: {}
        VB.Bench = lambda bench: type("B", (), {"install": lambda self: None})()
        with tempfile.TemporaryDirectory() as d:
            prior, out = os.path.join(d, "prior", "r1"), os.path.join(d, "out")
            os.makedirs(prior)
            tag = "gsm8k-m-shard0"
            row = lambda i, **k: dict({"index": i, "bench": "gsm8k", "repo": "m", "engine": "tree22", "timing": {}}, **k)
            with open(os.path.join(prior, f"beam-{tag}.jsonl"), "w") as f:
                f.write("".join(json.dumps(row(i, methods={})) + "\n" for i in (1, 2)))
            with open(os.path.join(prior, f"back-{tag}.jsonl"), "w") as f:
                f.write(json.dumps(row(1, methods={"B21": {"old": 1}, "F21": {"old": 1}, "R21": {"old": 1}})) + "\n")
                f.write(json.dumps(row(2, fix=5029, methods={"B21": {"ok": 1}, "F21": {"ok": 1}, "R21": {"ok": 1}})) + "\n")
            assert VT.todo(os.path.join(d, "prior")) != []
            VT.prep(os.path.join(d, "prior"), out, "gsm8k", "m", 0)
            VT.run("gsm8k", "m", out, 0, 1)
            assert calls == [(1, ("B21", "R21")), (3, ("W16", "B19", "D19", "R19", "B21", "F21", "R21"))], calls
            back = {r["index"]: r for r in VB.lines(os.path.join(out, f"back-{tag}.jsonl"))}
            beam = [r["index"] for r in VB.lines(os.path.join(out, f"beam-{tag}.jsonl"))]
            assert all(r["fix"] == 5029 for r in back.values()) and sorted(back) == [1, 2, 3]
            assert back[1]["methods"]["F21"] == {"old": 1} and back[1]["methods"]["B21"] == {"new": 1}
            assert back[2]["methods"]["B21"] == {"ok": 1} and beam == [1, 2, 3]
            whole = {k: VB.lines(os.path.join(out, f"{k}-{tag}.jsonl")) for k in ("beam", "back")}
        # record 5032: the same shard computed two methods per call, each call in a fresh directory resumed by
        # prep from every earlier call's files, gives the same rows
        with tempfile.TemporaryDirectory() as d:
            calls.clear()
            base = os.path.join(d, "prior", "r1")
            os.makedirs(base)
            with open(os.path.join(base, f"beam-{tag}.jsonl"), "w") as f:
                f.write("".join(json.dumps(row(i, methods={})) + "\n" for i in (1, 2)))
            with open(os.path.join(base, f"back-{tag}.jsonl"), "w") as f:
                f.write(json.dumps(row(1, methods={"B21": {"old": 1}, "F21": {"old": 1}, "R21": {"old": 1}})) + "\n")
                f.write(json.dumps(row(2, fix=5029, methods={"B21": {"ok": 1}, "F21": {"ok": 1}, "R21": {"ok": 1}})) + "\n")
            for k in range(20):
                out = os.path.join(d, "out%d" % k)
                VT.prep(os.path.join(d, "prior"), out, "gsm8k", "m", 0)
                VT.run("gsm8k", "m", out, 0, 1, max_methods=2)
                os.rename(out, os.path.join(d, "prior", "r%d" % (k + 2)))
                fin = os.path.join(d, "prior", "r%d" % (k + 2), f"back-{tag}.jsonl")
                if os.path.exists(fin) and sorted(r["index"] for r in VB.lines(fin) if r.get("fix") == 5029) == [1, 2, 3]:
                    break
            assert [len(c[1]) for c in calls] == [2, 2, 2, 2, 1], calls
            last = os.path.join(d, "prior", "r%d" % (k + 2))
            got = {kk: VB.lines(os.path.join(last, f"{kk}-{tag}.jsonl")) for kk in ("beam", "back")}
            srt = lambda x: {kk: sorted(v, key=lambda r: r["index"]) for kk, v in x.items()}
            assert srt(got) == srt(whole), (got, whole)
    finally:
        VT.solve, VT.load, VT.rows, VT.V.machine, VB.Bench = saved
    print("regeneration: B21/R21 rerun only where void, F21 copied, missing problem solved in full;"
          " two methods per call across fresh directories gives the same rows")


if __name__ == "__main__":
    regeneration()
    float64_equivalence()
    t = float32_exactness()
    print({m: (v["engine"]["gen_tokens"], v["engine"]["prm_tokens"]) for m, v in t.items()})
    print("ok")
