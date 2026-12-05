"""Checks for gpu_gen.py (amendment 18) without a GPU or downloads: a tiny random Qwen3 and a character
tokenizer. The batched decoder must give, path for path, the tokens of value_eos_run.run_path (the
CPU procedure: greedy, seeded samples at T=0.7, end-of-document and stop-string stops, token limit),
and confidences equal to value_conf.score_paths up to float rounding."""
import math
import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
import value as V
import value_eos_run as E
import value_conf as CF
import gpu_gen as G

VOCAB = 151936
ALPHA = "ab cQA:\n0123456789."


class Tok:
    """id -> one character (ids beyond the alphabet repeat it); the two end-of-document ids keep their texts."""
    def decode(self, ids, skip_special_tokens=False):
        return "".join(G.EOS_TEXT[G.EOS_IDS.index(i)] if i in G.EOS_IDS else ALPHA[i % len(ALPHA)] for i in ids)

    def __call__(self, text, add_special_tokens=False):
        class R:
            pass
        r = R()
        r.input_ids = [ALPHA.index(c) for c in text]
        return r


def tiny():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=512, tie_word_embeddings=False)
    m = Qwen3ForCausalLM(cfg).eval()
    m.config._attn_implementation = "sdpa"
    with torch.no_grad():                    # spread the logits so a run of samples visits many characters
        m.lm_head.weight.normal_(0.0, 0.5)
    return m


class CPU(V.HF):
    def __init__(self, m, tok):
        self.torch, self.m, self.tok, self.forwards, self.inputs = torch, m, tok, 0, {}


def cpu_paths(lm, prompt, mode_seeds, stops, max_new):
    V.STOPS, V.MAX_NEW = stops, max_new
    ids = lm.encode(prompt)
    st = lm.extend(None, ids)
    out = []
    for mode, seed in mode_seeds:
        p, _ = E.run_path(lm, st, [], [], mode, np.random.default_rng(seed) if mode == "sample" else None)
        out.append(p.tokens)
    return ids, out


if __name__ == "__main__":
    m, tok = tiny(), Tok()
    cpu = E.patch(CPU(m, tok))
    gpu = G.LM(m, tok, "cpu", {"repo": "tiny"})
    prompts = ["Q: 12 ab\nA:", "Q: 3.5 c\nA: 1", "Q: a\nA:", "Q: 9 9 9 99 c a b\nA:"]
    stops, max_new = ("\n", "aa"), 40
    ms = [("greedy", None)] + [("sample", 1000 * k + j) for k in range(1) for j in range(8)]
    want, items = [], []
    for k, pr in enumerate(prompts):
        ids, paths = cpu_paths(cpu, pr, [(md, None if s is None else s + 7 * k) for md, s in ms], stops, max_new)
        want += paths
        items += [(ids, md, None if s is None else s + 7 * k) for md, s in ms]
    V.STOPS, V.MAX_NEW = ("\nQ:", "\n\n"), 256
    got = gpu.generate(items, stops, max_new, batch=7)          # batches cut across prompts and lengths
    same = sum(g[0] == w for g, w in zip(got, want))
    lens = sorted({len(w) for w in want})
    print("identical paths", same, "of", len(want), "lengths", lens)
    assert same == len(want), [(g[0], w) for g, w in zip(got, want) if g[0] != w][:2]
    assert len(lens) > 3 and max(lens) == max_new and min(lens) < max_new   # stops and the limit both exercised
    # confidences equal value_conf.score_paths
    for (ids, _, _), (t, st) in list(zip(items, got))[:12]:
        a = G.conf_of(t, st)
        b = CF.score_paths(cpu, ids, [t])[0]
        for k in a:
            if a[k] is None:
                assert b[k] is None
            else:
                assert math.isclose(a[k], b[k], rel_tol=1e-5, abs_tol=1e-6), (k, a[k], b[k])
    # end-of-document stop: a model that always prefers the end token stops after one token
    with torch.no_grad():
        m.lm_head.weight.data = m.lm_head.weight.data.clone()
        m.lm_head.weight.data[G.EOS_IDS[1]] = m.model.norm.weight.data.sign() * 100.0
    g = gpu.generate([(items[0][0], "greedy", None)], stops, max_new)[0]
    V.STOPS, V.MAX_NEW = stops, max_new
    c = E.run_path(cpu, cpu.extend(None, items[0][0]), [], [], "greedy")[0].tokens
    V.STOPS, V.MAX_NEW = ("\nQ:", "\n\n"), 256
    assert g[0] == c and g[0][-1] in G.EOS_IDS, (g[0], c)
    assert G.conf_of(*g) == (None if len(g[0]) == 1 else G.conf_of(*g))
    print("ok")
