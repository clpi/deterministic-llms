"""Checks for value_certify.py (amendment 14) on synthetic rows: the equation check, the
certificate, the decoder's override rule (lean/Prlm/Certify.lean), the frozen base and the
gain identity right - wrong = D - base."""
import json, os, random, tempfile
import test_value_search as T
import test_value_fresh as TF
import value_certify as K
import value_portfolio as P

C = T.C


def unit():
    assert K.checked("3 + 4 = 7. Then 7 * 2 = 14.") == (2, True)
    assert K.checked("3 + 4 = 8.") == (1, False)
    assert K.checked("She has 7 apples.") == (0, True)               # no equation: not a checked trace
    cot = [(1.0, C(1), "cot", 5), (2.0, C(1), "cot", 5)]
    pal = [(2.0, C(1), "pal", 5), (3.0, C(1), "pal", 5)]
    assert K.certified_set([1.0, 2.0], [True, True], [2.0, 3.0]) == {2.0}
    assert K.certified_set([1.0, 2.0], [True, False], [2.0, 3.0]) == set()
    assert K.certified_set([1.0, 2.0], [True, False], [2.0, 3.0], need_check=False) == {2.0}
    base = 1.0
    assert K.decode(base, {2.0}, cot, pal) == 2.0                    # base uncertified, 2.0 certified: override
    assert K.decode(base, set(), cot, pal) is base                   # nothing certified: base
    assert K.decode(2.0, {2.0, 3.0}, cot, pal) == 2.0                # base certified: base
    assert K.decode(3.0, {2.0, 3.0}, cot, pal, always=True) == 2.0   # gamed variant: most support (2 traces)


def run():
    with tempfile.TemporaryDirectory() as d:
        T.synth(d)
        TF.fresh_rows(d)
        texts = {}
        rng = random.Random(5)
        def fake_tok(repo):
            def dec(ids):
                k = tuple(ids)
                if k not in texts:
                    texts[k] = "2 + 3 = 5. So 5." if rng.random() < 0.7 else "2 + 3 = 6. So 6."
                return texts[k]
            return dec
        P.tokenizer = fake_tok
        o = os.path.join(d, "o.json")
        K.main(o, os.path.join(d, "fresh"), os.path.join(d, "conf"), os.path.join(d, "cot"), os.path.join(d, "pal"), 60, 40)
        r = json.load(open(o))
        for part in ("fresh", "original"):
            for repo, x in r[part]["rows"].items():
                a = x["accuracy"]
                n = x["problems"]
                assert round((a["D"] - a["base"]) * n) == x["overrides_right"] - x["overrides_wrong"], (part, repo, x)
                assert x["overrides"] >= x["overrides_right"] + x["overrides_wrong"]
                assert x["base"] == r["frozen_base"][repo]
        assert isinstance(r["K1_primary"], bool) and isinstance(r["K2"], bool)
        print("ok", r["frozen_base"], {k: v["accuracy"] for k, v in r["fresh"]["rows"].items()})


if __name__ == "__main__":
    unit()
    run()
