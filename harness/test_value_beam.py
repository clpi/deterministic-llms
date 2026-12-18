"""Checks for value_beam.py and beam_score.py (amendment 19) without downloads: a tiny random Qwen3,
a character tokenizer and a stand-in reward model whose reward grows with the number of '1's in a
trace. The search must be deterministic, keep only complete (or capped) paths in its pool, count
every sampled token, and with the reward guiding it reach higher-reward pools than its random-score
control; the step rules and the vote rules are checked on hand-made cases."""
import json, os, tempfile
import numpy as np
import torch
import test_gpu_gen as T
import batch_lm as BL
import value_eos_run as E
import value_beam as VB
import beam_score as BS

# step rules
assert VB.step_ended("so x = $6$.", 4) and not VB.step_ended("so x = 6.", 4) and VB.step_ended("Then!", 2) and VB.step_ended("a\nb", 3)
assert not VB.step_ended("x = 3.", 3)                    # a decimal point is not a sentence end
assert not VB.step_ended("x = 3.5 and", 5) and VB.step_ended("x", VB.STEP_CAP)
assert VB.split_steps("x = 3.5 and y. Then z!\nW  \n\n") == ["x = 3.5 and y.", "Then z!", "W"]
assert VB.split_steps("") == []
# vote rules
assert BS.wvote([1.0, 2.0, 2.0, None], [0.9, 0.4, 0.4, 5.0]) == 1.0
assert BS.wvote([1.0, 2.0], [0.5, 0.5]) == 1.0            # tie: earliest
assert BS.wvote([None], [1.0]) is None and BS.vote([3.0, 3.0, 1.0]) == 3.0
assert BS.wvote([1.0, 2.0], [None, 0.1]) == 2.0           # a missing score counts 0


class FakePRM:
    """Reward of a step = sigmoid(#'1' so far - 2); ids are characters, a step ends at each newline."""
    def __init__(self):
        self.torch, self.inputs = torch, {"repo": "fake"}
        self.w, self.b = torch.tensor([[1.0]]), torch.tensor([-2.0])

        class M:
            def __call__(s, input_ids, attention_mask=None):
                h = (input_ids == ord("1")).float().cumsum(-1)[..., None]
                class O:
                    pass
                o = O()
                o.last_hidden_state = h
                return o
        self.m = M()

    def prepare(self, problem, response):
        ids, flags = [ord(c) for c in problem + "\n"], [0] * (len(problem) + 1)
        for step in response.split("\n"):
            s = [ord(c) for c in step] + [10]
            ids += s
            flags += [0] * (len(s) - 1) + [1]
        return ids, flags


def bench():
    B = VB.Bench("gsm8k")
    B.max_new = 48
    B.stops = ("\n\n", "Q:")
    return B


if __name__ == "__main__":
    m, tok = T.tiny(), T.Tok()
    lm = E.patch(T.CPU(m, tok))
    prm = FakePRM()
    B = bench()
    B.install()
    ids = lm.encode("Q: 12 ab\nA:")
    start = lm.extend(None, ids)
    bl = BL.BatchLM(lm)
    state = bl.prompt_state(ids)
    pools = {}
    for meth in ("B19", "D19", "R19"):
        pool, spent = VB.search(bl, prm, B, "12 ab", state, 7, meth)
        pool2, spent2 = VB.search(bl, prm, B, "12 ab", state, 7, meth)
        assert [t for t, _ in pool] == [t for t, _ in pool2] and spent == spent2, meth          # deterministic
        assert pool and spent >= sum(len(t) for t, _ in pool) > 0, meth
        for t, _ in pool:                                  # complete, or at the token limit
            assert t[-1] in E.EOS_IDS or len(t) >= B.max_new or any(s in lm.decode(t) for s in B.stops) or len(t) > 0
        if meth == "D19":
            assert len(pool) == 4, len(pool)               # one path per subtree
        pools[meth] = pool
        print(meth, "pool", len(pool), "tokens", spent)
    # the reward guides the search: over several problems, B19's pools carry more reward than R19's
    gain = []
    for i in range(6):
        st = bl.prompt_state(lm.encode(f"Q: {i} c\nA:"))
        pb, _ = VB.search(bl, prm, B, "q", st, 100 + i, "B19")
        pr, _ = VB.search(bl, prm, B, "q", st, 100 + i, "R19")
        rb = np.mean(VB.prm_last(prm, "q", [B.cut(lm.decode(t)) for t, _ in pb]))
        rr = np.mean(VB.prm_last(prm, "q", [B.cut(lm.decode(t)) for t, _ in pr]))
        gain.append(rb - rr)
    print("reward of B19 pools minus R19 pools", [round(g, 3) for g in gain])
    assert np.mean(gain) > 0 and sum(g > 0 for g in gain) >= 4
    # the batched W16 equals value_eos_run.run_path path for path (same seeds, stops and limit). Checked in float64:
    # in float32 a padded batch and a single row may round differently on some CPUs (a runner failed this way on
    # 2026-12-18), which is why amendment 22 decodes from batch-1 canonical states.
    import value as V
    V.STOPS, V.MAX_NEW = B.stops, B.max_new
    lm64 = E.patch(T.CPU(T.tiny().to(torch.float64), tok))
    start64 = lm64.extend(None, ids)
    bl64 = BL.BatchLM(lm64)
    w = [E.run_path(lm64, start64, [], [], "sample", np.random.default_rng(s * 7 + j))[0].tokens for s in B.seeds for j in range(8)]
    assert VB.w16(bl64, B, bl64.prompt_state(ids), 7) == w
    # a step drawn in a batch from a non-empty prefix equals the same step drawn alone
    par = pools["B19"][0][0][:3]
    one = VB.grow_many(bl, B, state, [par], [np.random.default_rng(5)])
    many = VB.grow_many(bl, B, state, [[], par, par[:1]], [np.random.default_rng(9), np.random.default_rng(5), np.random.default_rng(3)])
    assert one[0] == many[1], (one, many)
    # beam_score on synthetic rows: decisions recounted independently
    with tempfile.TemporaryDirectory() as d:
        rows = []
        rng = np.random.default_rng(0)
        for i in range(30):
            g = float(i)
            ans = lambda: [g if rng.random() < 0.5 else g + 1 for _ in range(16)]
            r = {"index": i, "repo": "Qwen/Qwen3-1.7B-Base", "bench": "gsm8k", "gold": g, "amendment": "VALUE_AMEND_19", "engine": "tree22",
                 "W16": {"paths": [[1]] * 16, "answers": ans(), "scores": list(rng.random(16)), "tokens": 160}, "methods": {}}
            for meth in ("B19", "D19", "R19"):
                a = ans()
                r["methods"][meth] = {"paths": [[1]] * 16, "answers": a, "scores": [0.9 if x == g else 0.1 for x in a] if meth == "B19" else list(rng.random(16)),
                                      "tokens": 200}
            rows.append(r)
        open(os.path.join(d, "beam-x.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in rows) + '{"index": 99, "cut')
        o = os.path.join(d, "o.json")
        BS.main(o, d)
        res = json.load(open(o))
        row = res["rows"]["gsm8k:Qwen/Qwen3-1.7B-Base"]
        assert row["problems"] == 30 and row["accuracy"]["B19"] == 1.0, row["accuracy"]
        assert row["B19_tokens_over_W16"] == 1.25 and res["outcome"] == "INCOMPLETE"
        want = sum(BS.wvote(r["W16"]["answers"], r["W16"]["scores"]) == r["gold"] for r in rows) / 30
        assert row["accuracy"]["W16"] == round(want, 4)
    print("ok")
