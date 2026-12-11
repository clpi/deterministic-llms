"""batch_lm.BatchLM reproduces value_eos_run.run_path row for row (greedy, seeded samples, prefixes of different lengths, stops, limit) on a tiny random model."""
import numpy as np
import test_gpu_gen as T, value as V, value_eos_run as E, batch_lm as BL
m, tok = T.tiny(), T.Tok()
lm = E.patch(T.CPU(m, tok))
bl = BL.BatchLM(lm)
V.STOPS, V.MAX_NEW = ("\n", "aa"), 40
ids = lm.encode("Q: 12 ab\nA:")
start = lm.extend(None, ids)
st = bl.prompt_state(ids)
stop = lambda new, whole: any(s in lm.decode(whole) for s in V.STOPS)
pref = [[], [], [3, 4], [5], [6, 7, 8, 9], [], [3]]
seeds = [11, 12, 13, 14, 15, None, 17]
got = bl.continue_many(st, pref, [None if s is None else np.random.default_rng(s) for s in seeds], stop, 40)
ok = 0
for p, s, g in zip(pref, seeds, got):
    w = E.run_path(lm, start, list(p), [None]*len(p), "greedy" if s is None else "sample", None if s is None else np.random.default_rng(s))[0].tokens[len(p):]
    ok += w == g
    if w != g: print("diff", p, s, w, g)
print("identical", ok, "of", len(pref), [len(g) for g in got])
assert ok == len(pref)
