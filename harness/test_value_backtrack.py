"""Checks for value_backtrack.py (amendment 21) without downloads, on the tiny model and stand-in reward
model of test_value_beam.py: with horizon 0, theta = prm only and tau unbounded the search reproduces
amendment 19's B19 token for token; the full search is deterministic, counts every sampled token, keeps
16 step samples per iteration, and its evidence obeys the contract (blame is the first largest drop, a
condemned subtree never grows again); the exact smells are checked on hand-made cases."""
import numpy as np
import test_gpu_gen as T
import batch_lm as BL
import value_eos_run as E
import value_beam as VB
import value_backtrack as VK
import test_value_beam as TB

# exact arithmetic smell
fa = VK.false_arithmetic
assert fa("so 3 + 4 = 7 and 12 / 4 = 3") == 0
assert fa("so 3 + 4 = 8") == 1 and fa("then 6 x 7 = 41.") == 1
assert fa("2 + 3 * 4 = 14") == 0                       # 3 * 4 is inside a longer expression: not checked
assert fa("10 / 3 = 3.33") == 0 and fa("10 / 3 = 3.3") == 0 and fa("10 / 3 = 3.4") == 1
assert fa("1,200 - 200 = 1,000") == 0 and fa("$5 * 3 = $15") == 0 and fa("$5 * 3 = $16") == 1
assert fa("7 / 0 = 1") == 0 and fa("no numbers") == 0
assert VK.smells("x = 1.", {"x = 1."}, 3, [10, 3000], 2000) == (0, 1, 0, 1)
assert VK.smells("y", set(), VB.STEP_CAP, [], 2000) == (0, 0, 1, 0)


# blame on hand-made paths: reexamined values 900, 300, 250 from root 1000: drops 100, 600, 50 -> index 1
class N:
    def __init__(s, re, smell=0):
        s.re, s.prm, s.smell, s.re_smell = [re], re / 1000, smell, 0
assert VK.blame([N(900), N(300), N(250)], 300) == (1, 600)
assert VK.blame([N(900), N(900, smell=2), N(250)], 300) == (2, 650)   # 2 smells add 600 at index 1: 600 < 650
assert VK.blame([N(500), N(0)], 300) == (0, 500)                       # ties: the first
assert VK.wvote_plural([(1.0, 0.2), (2.0, 0.3), (1.0, 0.2)]) == 1.0 and VK.wvote_plural([]) is None


if __name__ == "__main__":
    m, tok = T.tiny(), T.Tok()
    lm = E.patch(T.CPU(m, tok))
    prm = TB.FakePRM()
    B = TB.bench()
    B.install()
    ids = lm.encode("Q: 12 ab\nA:")
    bl = BL.BatchLM(lm)
    state = bl.prompt_state(ids)
    # the special case: B19 exactly
    for idx in (7, 8):
        pool19, spent19 = VB.search(bl, prm, B, "12 ab", state, idx, "B19")
        pool, spent, _ = VK.search(bl, prm, B, "12 ab", state, idx, 1, VK.B19_SETTINGS)
        assert [t for t, _ in pool] == [t for t, _ in pool19] and spent == spent19, idx
        assert [s for _, s in pool] == [s for _, s in pool19], idx
    print("B19 reproduced")
    # statistics do not change tokens
    rng = lambda: [np.random.default_rng([1, j]) for j in range(5)]
    stop = lambda new, whole: VB.step_ended(lm.decode(new), len(new))
    st = [[] for _ in range(5)]
    a = bl.continue_many(state, [[]] * 5, rng(), stop, 40)
    b = bl.continue_many(state, [[]] * 5, rng(), stop, 40, stats=st)
    assert a == b and [len(x) for x in st] == [len(x) for x in b] and all(e >= 0 and lp <= 0 for x in st for e, lp in x)
    # the full methods
    for name, (code, cfg, rb) in VK.METHODS.items():
        p1, s1, l1 = VK.search(bl, prm, B, "12 ab", state, 7, code, cfg, rb)
        p2, s2, l2 = VK.search(bl, prm, B, "12 ab", state, 7, code, cfg, rb)
        assert [t for t, _ in p1] == [t for t, _ in p2] and s1 == s2 and l1 == l2, name
        nodes = {r[0]: r for r in l1["nodes"]}
        assert s1 == sum(r[3] for r in l1["nodes"]), name              # every sampled token is a node's step
        per_it = {}
        for r in l1["nodes"]:
            per_it[r[2]] = per_it.get(r[2], 0) + 1
        assert per_it[0] == 16 and all(v <= 16 for v in per_it.values()), (name, per_it)
        cond_at = {}
        for b in l1["blame"]:
            if b["condemned"]:
                cond_at[b["path"][b["at"]]] = b["leaf"]
        for top, leaf in cond_at.items():                               # a condemned subtree never grows again
            sel = [s for s in l1["selected"] if s[1] == top or nodes[s[1]][1] == top]
            last = max((s[0] for s in l1["selected"] if s[1] == leaf), default=-1)
            assert all(s[0] <= last for s in sel), (name, top)
        print(name, len(p1), "paths", s1, "tokens", len(l1["blame"]), "blamed", sum(b["condemned"] for b in l1["blame"]), "condemned")
    print("ok")
