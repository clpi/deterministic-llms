"""Checks for value_verify.py (amendment 16): the vote rules on hand-made cases, then a synthetic
GSM8K summary whose D16 accuracy and override counts are recounted independently."""
import glob, json, os, random, tempfile
import test_value_fresh as TF
import value as V
import value_verify as W

# F7: weights True 1.0, uncertain 0.5, False 0.2; unanswered traces do not vote
tr = [(1.0,), (2.0,), (2.0,), (None,)]
assert W.f7(tr, [True, False, False, True]) == 1.0          # 1.0 > 0.2 + 0.2
assert W.f7(tr, [None, None, None, True]) == 2.0            # 0.5 < 1.0
assert W.f7(tr, [False, None, False, True]) == 2.0          # 0.2 < 0.7
assert W.f7([(None,)], [True]) is None
# exact ties: four traces each, weights 1.0+0.2+0.2+0.2 = 0.2+0.2+0.2+1.0, so the first answer wins
assert W.f7([(1.0,)] * 4 + [(2.0,)] * 4, [True, False, False, False, False, False, False, True]) == 1.0
assert W.f7([(1.0000001,), (1.0000002,), (3.0,)], [True, True, None]) == 1.0   # one key per rounded answer
# D16: support x passes, ties to the base, all-zero scores fall back to the base
t16 = [(1.0,), (1.0,), (1.0,), (2.0,), (3.0,)]
keys = [1.0, 2.0, 3.0]
assert W.d16(t16, keys, [1, 3, 0], base=1.0) == 1.0         # 3x1 = 3 ties 1x3 = 3: base kept
assert W.d16(t16, keys, [1, 3, 0], base=3.0) == 1.0         # base not among the top: earliest top cluster
assert W.d16(t16, keys, [0, 4, 0], base=1.0) == 2.0         # 0 < 4: override
assert W.d16(t16, keys, [0, 0, 0], base=3.0) == 3.0         # no checker passes: base
assert W.d16(t16, keys, [0, 0, 5], base=None) == 3.0


def verify_rows(fresh, d, seed=5, informative=True):
    rng = random.Random(seed)
    os.makedirs(d)
    R = W.rows("gsm8k", fresh)
    for repo in sorted({k[0] for k in R}):
        idx = sorted(i for r, i in R if r == repo)
        nxt = {i: idx[(k + 1) % len(idx)] for k, i in enumerate(idx)}
        out = []
        for i in idx:
            r = R[(repo, i)]
            keys, _ = W.gsm_clusters(r)
            nkeys, _ = W.gsm_clusters(R[(repo, nxt[i])])
            g = r["gold"]

            def res(ks, own):
                return [(V.same(k, g) and own and rng.random() < 0.7) or (rng.random() < 0.2) if informative else rng.random() < 0.3
                        for k in ks]
            ck = [{"tokens": 10, "program": "def check(answer):\n    return True", "results": res(keys, True), "shuffled": res(nkeys, False)}
                  for _ in range(W.N_CHECK)]
            cv = [{"tokens": 10, "program": "def verify():\n    return True", "result": rng.choice([True, False, None])}
                  for _ in range(8)]
            out.append({"index": i, "repo": repo, "bench": "gsm8k", "amendment": "VALUE_AMEND_16", "clusters": [str(x) for x in keys],
                        "next_index": nxt[i], "next_clusters": [str(x) for x in nkeys], "checkers": ck, "csv": cv})
        with open(os.path.join(d, f"verify-gsm8k-{repo.split('/')[1]}-shard0.jsonl"), "w") as f:
            f.write("".join(json.dumps(x) + "\n" for x in out))


if __name__ == "__main__":
    W.selftest()
    with tempfile.TemporaryDirectory() as d:
        TF.fresh_rows(d)
        for p in glob.glob(os.path.join(d, "fresh", "*.jsonl")):
            os.rename(p, os.path.join(d, "fresh", "fresh-" + os.path.basename(p)))
        fresh, ver = os.path.join(d, "fresh"), os.path.join(d, "ver")
        verify_rows(fresh, ver)
        o = os.path.join(d, "o.json")
        W.summary(o, ver, fresh, None)
        r = json.load(open(o))
        assert len(r["rows"]) == 2 and all(x["test_problems"] == 40 for x in r["rows"].values())
        assert not r["math_included"]
        # independent recount of D16 and its overrides on one row
        import value_fresh as F, value_search as S, value_certify as K
        R = W.rows("gsm8k", fresh)
        vrows = {(x["repo"], x["index"]): x for p in glob.glob(os.path.join(ver, "*.jsonl")) for x in map(json.loads, open(p))}
        for repo, rk in (("Qwen/Qwen3-1.7B-Base", "gsm8k:Qwen/Qwen3-1.7B-Base"), ("Qwen/Qwen3-0.6B-Base", "gsm8k:Qwen/Qwen3-0.6B-Base")):
            base_rule = K.BASES[r["frozen"]["gsm8k"][repo]]
            right = wrong = correct = 0
            for (rp, i), row in R.items():
                if rp != repo:
                    continue
                t = F.fresh_traces(row)
                t["cot8+pal8"] = t["cot8"] + t["pal8"]
                b = S.aggregate(t[base_rule[0]], base_rule[1])
                b = None if b is None else round(b, 6)
                keys, _ = W.gsm_clusters(row)
                sup = [sum(1 for x in t["cot8+pal8"] if x[0] is not None and round(x[0], 6) == k) for k in keys]
                pas = [sum(c["results"][j] is True for c in vrows[(repo, i)]["checkers"]) for j in range(len(keys))]
                sc = [s * p for s, p in zip(sup, pas)]
                if not sc or max(sc) == 0:
                    pick = b
                else:
                    top = [k for k, s in zip(keys, sc) if s == max(sc)]
                    pick = b if b in top else top[0]
                ok_p, ok_b = V.same(pick, row["gold"]), V.same(b, row["gold"])
                correct += ok_p
                right += pick != b and ok_p and not ok_b
                wrong += pick != b and ok_b and not ok_p
            x = r["rows"][rk]
            assert round(correct / 40, 4) == x["accuracy"]["D16"], (correct, x["accuracy"])
            assert (right, wrong) == (x["overrides_right"], x["overrides_wrong"])
            # gain identity (lean/Prlm/Certify.lean gain_eq): D16 - base = right - wrong
            assert round((x["accuracy"]["D16"] - x["accuracy"]["base"]) * 40) == right - wrong
        assert isinstance(r["V1_primary"], bool) and isinstance(r["V2"], bool)
        print("ok", {k: (v["accuracy"], v["overrides_right"], v["overrides_wrong"]) for k, v in r["rows"].items()}, r["V4"])
