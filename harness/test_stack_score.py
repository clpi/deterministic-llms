"""Checks for stack_score.py (amendment 17) on synthetic rows: adaptive consistency and the reward
rules on hand-made cases; the decoder answers only with a member's answer (unanimous problems
are never changed); a problem's own gold never affects its decision; the summary is complete."""
import glob, json, os, random, tempfile
import test_value_fresh as TF
import test_value_search as TS
import test_value_verify as TV
import value_verify as W
import stack_score as SS

# adaptive consistency: two agreeing samples are not enough at 0.95, three are (P(Bin(4,1/2) <= 3) = 15/16)
tr = [(1.0, None, "cot", 10, None)] * 8
assert SS.adaptive(tr) == (1.0, 40)
assert SS.adaptive([(None, None, "cot", 5, None)] * 3) == (None, 15)
assert SS.adaptive([(1.0, None, "cot", 1, None), (2.0, None, "cot", 1, None)] * 4)[1] == 8
# reward rules
tr = [(1.0, None, "cot", 1, 0.9), (2.0, None, "cot", 1, 0.5), (2.0, None, "cot", 1, 0.5), (None, None, "cot", 1, 0.99)]
assert SS.prm_bon(tr) == 1.0 and SS.prm_vote(tr) == 2.0

# the conditional logit learns an informative feature and ranks by it
import numpy as np
rng = np.random.default_rng(0)
data = []
for _ in range(60):
    X = rng.normal(size=(4, 3))
    y = int(rng.integers(4))
    X[y, 1] += 3.0
    data.append((X, y))
m = SS.fit(data, 0.1)
assert sum(SS.predict(m, X)[0] == y for X, y in data) >= 55
assert SS.predict(None, np.zeros((2, 3))) == (0, 1.0)


def stack_rows(fresh, d, seed=3):
    rng = random.Random(seed)
    os.makedirs(d)
    R = W.rows("gsm8k", fresh)
    for repo in sorted({k[0] for k in R}):
        out = []
        for (rp, i), r in sorted(R.items()):
            if rp != repo:
                continue
            g = r["gold"]
            ans = [g if rng.random() < 0.6 else g + rng.choice([1, 2]) for _ in range(8)]
            conf = [dict(TS.C(1.0 + (0.5 if a == g else 0) + rng.random()), argmax_rate=1.0) for a in ans]
            cot = r["methods"]["cot-8"]["answers"] + ans
            prm = [(0.7 if a == g else 0.4) + 0.3 * rng.random() if a is not None else None for a in cot]
            out.append({"index": i, "repo": repo, "bench": "gsm8k", "amendment": "VALUE_AMEND_17",
                        "extra": {"paths": [[rng.randrange(100, 200) for _ in range(8)] for _ in range(8)], "answers": ans},
                        "conf_extra": conf, "prm16": prm, "prm16_steps": [[p] for p in prm]})
        with open(os.path.join(d, f"stack-gsm8k-{repo.split('/')[1]}-shard0.jsonl"), "w") as f:
            f.write("".join(json.dumps(x) + "\n" for x in out))


def build(fresh, ver, stk, repo):
    import value_certify as K
    R = W.rows("gsm8k", fresh)
    st = SS.load_dir(stk, "stack-*.jsonl", lambda r: (r["bench"], r["repo"], r["index"]))
    vr = SS.load_dir(ver, "verify-*.jsonl", lambda r: (r["bench"], r["repo"], r["index"]))
    frozen = json.load(open(os.path.join(SS.ROOT, "out", "value", "final", "CERTIFY.json")))["frozen_base"]
    Ps, Ms = [], []
    for k in sorted(k for k in R if k[0] == repo):
        P = SS.Problem("gsm8k", repo, k[1], R[k], vr[("gsm8k", repo, k[1])], st[("gsm8k", repo, k[1])])
        Ps.append(P)
        Ms.append(SS.members(P, K.BASES[frozen[repo]]))
    SS.shuffle_signals(Ps, 17)
    return Ps, Ms


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        TF.fresh_rows(d)
        for p in glob.glob(os.path.join(d, "fresh", "*.jsonl")):
            os.rename(p, os.path.join(d, "fresh", "fresh-" + os.path.basename(p)))
        fresh, ver, stk = (os.path.join(d, x) for x in ("fresh", "ver", "stk"))
        TV.verify_rows(fresh, ver)
        stack_rows(fresh, stk)
        repo = "Qwen/Qwen3-1.7B-Base"
        Ps, Ms = build(fresh, ver, stk, repo)
        names = [n for n in Ms[0] if not n.startswith("_")]
        test = [i for i in range(len(Ps)) if Ps[i].index % 5 == 0]
        train = [i for i in range(len(Ps)) if i not in test]
        dec, choice = SS.nested(Ps, Ms, train, test)
        for i in test:                                  # Select.lean decode_mem / decode_agree, checked on the data
            ans = {Ms[i][n][0] for n in names}
            assert dec[i][0] in ans, (i, dec[i], ans)
        # out-of-fold: flipping a held-out problem's gold leaves every held-out decision unchanged
        j = test[0]
        Ps[j].ok = lambda k: False
        dec2, _ = SS.nested(Ps, Ms, train, test)
        assert {i: dec[i][0] for i in test} == {i: dec2[i][0] for i in test}
        # MATH's base is a fitted component too: the held-out labels must not
        # affect its outer base, any inner base, or final decisions.
        for p in Ps:
            p.bench = "math"
        visited = []
        original_training_members = SS.training_members
        def observed_training_members(ps, ms, training):
            visited.append(set(training))
            return original_training_members(ps, ms, training)
        SS.training_members = observed_training_members
        math_dec, math_choice = SS.nested(Ps, Ms, train, test)
        assert len(visited) == SS.FOLDS + 1
        assert visited[0] == set(train)
        assert all(v < set(train) and v.isdisjoint(test) for v in visited[1:])
        for i in test:
            Ps[i].ok = lambda k: False
        math_dec2, math_choice2 = SS.nested(Ps, Ms, train, test)
        SS.training_members = original_training_members
        assert math_choice == math_choice2
        assert math_dec == math_dec2
        # the full summary
        o = os.path.join(d, "o.json")
        SS.main(o, stk, ver, fresh)
        r = json.load(open(o))
        assert len(r["rows"]) == 2 and all(x["problems"] == 40 for x in r["rows"].values())
        assert all(x["agreement"]["S17_differs_from_unanimous"] == 0 for x in r["rows"].values())
        assert all(x["tokens"]["S17"] <= x["tokens"]["F0@24"] for x in r["rows"].values())
        assert isinstance(r["S17_primary"], bool) and r["S17_compute"] is None
        assert r["complete"] is False and r["S17_solution_token_bound"] is False
        assert r["evaluation_amendment"] == "VALUE_AMEND_19"
        assert r["primary_claim_admissible"] is False and r["generalization_established"] is False
        assert isinstance(r["historical_pooled_mcnemar_criterion"], bool)
        assert all(v["selection_bound"]["valid_confidence_bound_for_this_cross_fit"] is False for v in r["rows"].values())
        assert all(v["empirical_solution_token_frontier"]["frontier"] for v in r["rows"].values())
        assert all(v["empirical_solution_token_frontier"]["population_identity_checked"] for v in r["rows"].values())
        print("ok", choice, {k: (v["accuracy"], v["fold_choices"]) for k, v in r["rows"].items()})
