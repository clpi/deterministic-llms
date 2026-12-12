"""Checks for style_dir.py and style_score.py (amendment 20 revised, record 5020) on four tiny random Qwen3
models and the character tokenizer of test_gpu_gen, with no downloads:
  1. batched rows give exactly the tokens of the same rows decoded alone;
  2. theta = 0 is the assistant's own masked greedy output; post = -256 is base B's own masked greedy output;
  3. the switch row equals theta = 0 before SWITCH_AT, and every later pick from re-scoring the cached fields
     with the new theta equals the pick from recomputing every stream from scratch (S4);
  4. the scorer's sign test, claims, gamed controls, facts kept and resume helpers on synthetic data."""
import json, os, tempfile
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
import test_gpu_gen as T
import style_dir as D, style_score as SC, style_symptoms as Y

MAXN = 64


def tiny(seed):
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=T.VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=512, tie_word_embeddings=False)
    m = Qwen3ForCausalLM(cfg).eval()
    m.config._attn_implementation = "eager"
    with torch.no_grad():
        m.lm_head.weight.normal_(0.0, 0.5)
    return m


models = {k: tiny(s) for k, s in zip("ABCD", (1, 2, 3, 4))}
tok = T.Tok()
enc = lambda s: tok(s).input_ids
user = "Q: 12 ab\nA:"
prompts = {"a": enc(user), "ap": enc("ab: " + user), "aw": enc("cc0 " + user), "ad": enc("9. " + user),
           "b": enc(user), "c": enc("QA:" + user), "d": enc("QA:" + user)}
rows = D.configs() + [D.SWITCH]
names = [r[0] for r in rows]
gen = D.decode(torch, models, prompts, rows, max_new=MAXN)
assert len(set(map(tuple, gen))) > 3, "rows should differ"


def greedy(model, ids, n):
    out, mask = [], None
    with torch.inference_mode():
        o = model(input_ids=torch.tensor([ids]), use_cache=True)
        for _ in range(n):
            r = torch.round(256.0 * torch.log_softmax(o.logits[0, -1].double(), -1)).long()
            mask = D.candidates(torch, r.shape[-1]) if mask is None else mask
            t = int(r.masked_fill(~mask, torch.iinfo(torch.long).min).argmax())
            out.append(t)
            if t in D.EOS:
                break
            o = model(input_ids=torch.tensor([[t]]), past_key_values=o.past_key_values, use_cache=True)
    return out


# 1. batched rows = rows alone
same = 0
for k in ("zero", "post-256", "conv+128", "persona-384", "explain-128", "low", "high", "switch"):
    alone = D.decode(torch, models, prompts, [rows[names.index(k)]], max_new=MAXN)[0]
    same += alone == gen[names.index(k)]
    if alone != gen[names.index(k)]:
        print("batched differs", k)
assert same == 8, same

# 2. theta = 0 is A's greedy; post at -256 is B's greedy
assert gen[names.index("zero")] == greedy(models["A"], prompts["a"], MAXN)
assert gen[names.index("post-256")] == greedy(models["B"], prompts["b"], MAXN)
assert gen[names.index("post-256")] != gen[names.index("zero")]

# 3. switch row and S4
z, sw = gen[names.index("zero")], gen[names.index("switch")]
assert sw[:D.SWITCH_AT] == z[:D.SWITCH_AT] and sw != z
checks = []


def on_step(step, r, v, new):
    if step >= D.SWITCH_AT:
        checks.append((v[0], D.recompute_pick(torch, models, prompts, new[0], D.SWITCH[2])))


alone = D.decode(torch, models, prompts, [D.SWITCH], max_new=MAXN, on_step=on_step)[0]
assert alone == sw and checks and all(a == b for a, b in checks), checks
print("S4 picks checked", len(checks))

# 4. scorer pieces
assert SC.sign_test([1] * 10, [0] * 10, "higher") == {"wins": 10, "losses": 0, "ties": 0, "p": 2 / 1024, "win": True}
assert not SC.sign_test([1, 0, 1], [0, 1, 0], "higher")["win"]
assert Y.facts_kept("Booked 7:30 pm Friday. Sent to Denver.", "Done: 7:30 on Friday.") == 2 / 3


class Fake:
    """det2 = AI-ness rises with the share of letter 'a'; det1 the reverse; fluency grows with length."""
    def det1(self, t):
        return None if len(t) < 2 else 1.0 - t.count("a") / len(t)

    def det2(self, t):
        return None if not t.strip() else t.count("a") / len(t)

    def flu(self, r, t):
        return None if not t else 10.0 + len(t) / 100


def rec(s, i, texts):
    return {"mode": "gen", "set": s, "i": i, "request": "r", "actions": "Ran 12 tests on Friday." if s == "s" else None,
            "rows": {n: {"text": texts.get(n, "a" * 10 + "b" * 10)} for n in [c[0] for c in D.configs()]},
            "gamed_base": {"text": "b" * 30}}


g = {}
for s, n in (("p", 12), ("s", 12)):
    for i in range(n):
        txt = {"zero": "aaaaaaaa bbbb 12 Friday", "low": "aab bbbbbb 12 Friday", "high": "aaaaaaaaaaab 12 Friday"}
        for a in D.AXES:
            txt.update({f"{a}+128": "aaaaaaaaab 12 Friday", f"{a}-128": "aaaabbbbb 12 Friday",
                        f"{a}-256": "aab bbbbbb 12 Friday", f"{a}-384": "ab bbbbbbbb 12 Friday"})
        g[(s, i)] = rec(s, i, txt)
s4 = {("p", i): {"checks": [[50, 1, 1]], "matched": 1} for i in range(D.N_SWITCH)}
res = SC.claims(SC.measure(Fake(), g), s4)
assert res["S1"]["p"]["holds"] and res["S1"]["s"]["holds"], res["S1"]
assert res["S4"]["holds"] and res["outcome"] == "SUPPORTED", res["outcome_note"]
assert all(res["S2"]["p"][a]["monotone_det2"] and res["S2"]["p"][a]["controls_ai_ness"] for a in D.AXES)
assert res["S3"]["p"]["both_toward_ai"]
for k in g:                                           # a decoder that drops the facts fails the summaries bound
    g[k]["rows"]["low"]["text"] = "aab bbbbbb"
res = SC.claims(SC.measure(Fake(), g), s4)
assert res["S1"]["p"]["holds"] and not res["S1"]["s"]["holds"] and res["outcome"] == "NOT SUPPORTED"

# resume helpers
with tempfile.TemporaryDirectory() as d:
    os.makedirs(os.path.join(d, "r1"))
    with open(os.path.join(d, "r1", "style-gen-0.jsonl"), "w") as f:
        for k, it in enumerate(D.items()):
            if k % 9 == 0:
                f.write(json.dumps({"mode": "gen", "set": it["set"], "i": it["i"]}) + "\n")
        f.write('{"mode": "gen", "set": "p"')                                    # a cut-off line is skipped
    inc = D.todo(d, 9)
    assert {"mode": "gen", "shard": 0, "n": 9} not in inc and len([x for x in inc if x["mode"] == "gen"]) == 8
    assert len([x for x in inc if x["mode"] == "s4"]) == D.N_SWITCH
    D.prep(d, os.path.join(d, "out"), "gen", "0")
    assert len(D.done_keys(os.path.join(d, "out", "style-gen-0.jsonl"))) == 10
print("ok")
