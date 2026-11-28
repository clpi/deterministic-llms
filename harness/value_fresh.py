"""Value amendment 12 (tasks/VALUE_AMEND_12.json, record 5001): a per-model rule, frozen on the
400 original problems, confirmed on 400 unseen GSM8K problems.

  python value_fresh.py run MODEL OUTDIR --shard K --nshards N
  python value_fresh.py summary OUTFILE FRESHDIR CONFDIR COTDIR PALDIR

run: positions 400-799 of value.py's permutation; CoT greedy + 8 CoT samples, PAL greedy + 8
PAL samples (end-of-document stop), then the teacher-forced confidences of value_conf.py.
summary: freezes each model's rule on its stored 400 original rows (value_search's data),
prints it, and only then reads the fresh rows.
"""
import json, os, sys
import numpy as np
import value as V
import value_pal as PAL
import value_search as S

POOLS = ("cot8", "pal8", "mix8")


def fresh_problems():
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    p = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    t = pq.read_table(p).to_pylist()
    assert len(t) == 1319, len(t)
    perm = np.random.default_rng(V.SEED).permutation(1319)
    old = set(int(i) for i in perm[:V.N_TEST])
    idx = sorted(int(i) for i in perm[V.N_TEST:2 * V.N_TEST])
    assert not old & set(idx)
    return [{"index": i, "question": t[i]["question"], "gold": V.to_num(t[i]["answer"].split("####")[-1].strip()),
             "data_sha256": V.sha256_file(p)} for i in idx]


def run(model, outdir, shard, nshards, threads=4):
    import value_eos_run as E                   # end-of-document stop (patches V.run_path)
    import value_conf as CF
    cot_stops, cot_finish = V.STOPS, V.finish
    os.makedirs(outdir, exist_ok=True)
    probs = [p for k, p in enumerate(fresh_problems()) if k % nshards == shard]
    lm = E.patch(V.HF(model, threads))
    path = os.path.join(outdir, f"fresh-{model.replace('/', '_')}-shard{shard}.jsonl")
    done = {json.loads(l)["index"] for l in open(path) if l.strip()} if os.path.exists(path) else set()
    for pr in probs:
        i = pr["index"]
        if i in done:
            continue
        rec = {"index": i, "gold": pr["gold"], "repo": model, "amendment": "VALUE_AMEND_12", "machine": V.machine(),
               "data_sha256": pr["data_sha256"], "methods": {}, "conf": {}}
        for side, prompt, stops, fin, seed in (
                ("cot", V.PREFIX + f"Q: {pr['question']}\nA:", cot_stops, cot_finish, 1000),
                ("pal", PAL.PAL_PREFIX + f"Q: {pr['question']}\n\n{PAL.HEAD}", ("\nQ:",), PAL.pal_finish, 2000)):
            V.STOPS, V.finish = stops, fin
            ids = lm.encode(prompt)
            state = lm.extend(None, ids)
            g, _ = V.run_path(lm, state, [], [], "greedy")
            paths = [V.run_path(lm, state, [], [], "sample", np.random.default_rng(seed * i + j))[0] for j in range(8)]
            rec["methods"][side + "-greedy"] = {"paths": [g.tokens], "answers": [g.answer]}
            rec["methods"][side + "-8"] = {"paths": [q.tokens for q in paths], "answers": [q.answer for q in paths]}
            rec["conf"][side + "-greedy"] = CF.score_paths(lm, ids, [g.tokens])
            rec["conf"][side + "-8"] = CF.score_paths(lm, ids, [q.tokens for q in paths])
        V.STOPS, V.finish = cot_stops, cot_finish
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(i, flush=True)


def ntok(p):
    e = next((k for k, x in enumerate(p) if x in S_EOS), None)
    return len(p) if e is None else e + 1


S_EOS = {151643, 151645}


def fresh_traces(r):
    C8 = [(r["methods"]["cot-8"]["answers"][k], r["conf"]["cot-8"][k], "cot", ntok(r["methods"]["cot-8"]["paths"][k])) for k in range(8)]
    P8 = [(r["methods"]["pal-8"]["answers"][k], r["conf"]["pal-8"][k], "pal", ntok(r["methods"]["pal-8"]["paths"][k])) for k in range(8)]
    return {"cot8": C8, "pal8": P8, "mix8": C8[:4] + P8[:4]}


def summary(outfile, freshdir, confdir, cotdir, paldir):
    # 1. freeze each model's rule on its stored 400 original rows (no fresh row is read here)
    conf = S.load(confdir, lambda r: (r["repo"], r["index"]) if r.get("amendment") == "VALUE_AMEND_10" else None)
    cot = S.load(cotdir, lambda r: (r["inputs"]["repo"], r["index"]) if r.get("task", "gsm8k") == "gsm8k" else None)
    pal = S.load(paldir, lambda r: (r["inputs"]["repo"], r["index"]) if r.get("task") == "pal" else None)
    space = [x for x in S.rule_space(S.CONF11) if x[0] in POOLS]
    floor = dict(S.FLOOR)
    old = sorted(k for k in conf if k in cot and k in pal)
    repos = sorted({k[0] for k in old})
    frozen = {}
    for repo in repos:
        ks = [k for k in old if k[0] == repo]
        sc = []
        for n, (pool, a) in enumerate(space):
            c = t = 0
            for k in ks:
                tr = S.traces(cot[k], pal[k], conf[k])[pool]
                c += V.same(S.aggregate(tr, a), cot[k]["gold"])
                t += sum(x[3] for x in tr)
            sc.append(((c, -t, -n), (pool, a)))
        best = max(sc)
        frozen[repo] = {"rule": S.name(best[1]), "old_problems": len(ks), "old_correct": best[0][0]}
    print("=== FROZEN", json.dumps(frozen), flush=True)
    # 2. read the fresh rows
    fresh = S.load(freshdir, lambda r: (r["repo"], r["index"]) if r.get("amendment") == "VALUE_AMEND_12" else None)
    byname = {S.name(x): x for x in space}
    out = {"frozen": frozen, "rows": {}}
    pa, pb = [], []
    for repo in repos:
        ks = sorted(k for k in fresh if k[0] == repo)
        if not ks:
            continue
        res = {}
        rules = dict(byname)
        rules.update(floor)
        for k in ks:
            r = fresh[k]
            tr = fresh_traces(r)
            res[k] = {nm: (V.same(S.aggregate(tr[pool], a), r["gold"]), sum(x[3] for x in tr[pool])) for nm, (pool, a) in rules.items()}
        acc = lambda nm: sum(res[k][nm][0] for k in ks) / len(ks)
        tok = lambda nm: sum(res[k][nm][1] for k in ks) / len(ks)
        fl = max(floor, key=lambda f: (acc(f), -tok(f)))
        sel = frozen[repo]["rule"]
        a, b = [res[k][sel][0] for k in ks], [res[k][fl][0] for k in ks]
        v = V.verdict(a, b)
        v["bar_3pt"] = v["verdict"] == "WIN" and v["diff"] >= 0.03
        pa += a; pb += b
        g = max(byname, key=lambda nm: (acc(nm), -tok(nm)))
        r3 = V.verdict([res[k]["mix8:maj"][0] for k in ks], [res[k]["F0"][0] for k in ks])
        greedy = {s: round(sum(V.same(fresh[k]["methods"][s + "-greedy"]["answers"][0], fresh[k]["gold"]) for k in ks) / len(ks), 4) for s in ("cot", "pal")}
        out["rows"][repo] = {"problems": len(ks), "frozen_rule": sel, "frozen_accuracy": round(acc(sel), 4),
                             "floor_rules": {f: round(acc(f), 4) for f in floor}, "best_floor": fl,
                             "R1_vs_floor": v, "R4_token_ratio": round(tok(sel) / tok(fl), 3) if tok(fl) else None,
                             "R3_mix8_vs_sc8": r3, "greedy_accuracy": greedy,
                             "gamed_fresh_pick": {"rule": g, "accuracy": round(acc(g), 4)}}
    rows = [x["R1_vs_floor"] for x in out["rows"].values()]
    out["pooled"] = V.verdict(pa, pb) if pa else None
    out["R1_primary"] = bool(pa) and out["pooled"]["verdict"] == "WIN" and not any(x["verdict"] == "LOSS" for x in rows)
    out["R2"] = out["R1_primary"] and any(x["bar_3pt"] for x in rows)
    json.dump(out, open(outfile, "w"), indent=1)
    print(json.dumps(out))


def check(freshdir):
    rates = []
    for k, r in S.load(freshdir, lambda r: (r["repo"], r["index"])).items():
        for s in ("cot-greedy", "pal-greedy"):
            c = r["conf"][s][0]
            if c:
                rates.append(c["argmax_rate"])
    low = sum(x < 0.99 for x in rates)
    print(json.dumps({"greedy_paths": len(rates), "below_0.99": low, "min": min(rates) if rates else None}))
    if not rates or low > 0.01 * len(rates):
        raise SystemExit("teacher-forced pass is not aligned with the generated greedy paths")


def main():
    a = sys.argv[1:]
    if a[0] == "summary":
        return summary(*a[1:6])
    if a[0] == "check":
        return check(a[1])
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    run(a[1], a[2], int(opt("--shard", 0)), int(opt("--nshards", 1)), int(opt("--threads", 4)))


if __name__ == "__main__":
    main()
