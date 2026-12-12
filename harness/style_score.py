"""Scores value amendment 20, revised (tasks/VALUE_AMEND_20_REV.json, record 5020).

Measures, all from model families the decoder never uses:
  det1  Binoculars (Hans et al. 2024): observer SmolLM2-360M, performer SmolLM2-360M-Instruct; higher = more human
  det2  P(ChatGPT) from Hello-SimpleAI/chatgpt-detector-roberta (HC3); lower = more human
  flu   perplexity of the output given the request under SmolLM2-1.7B
plus words, facts kept (summaries), and the surface symptoms (diagnostics only).
Claims S1-S4 and the two gamed controls are computed exactly as the contract states.
"""
import hashlib, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style_dir as D, style_symptoms as Y

DET = {"observer": "HuggingFaceTB/SmolLM2-360M", "performer": "HuggingFaceTB/SmolLM2-360M-Instruct",
       "hc3": "Hello-SimpleAI/chatgpt-detector-roberta", "fluency": "HuggingFaceTB/SmolLM2-1.7B"}


def load(dirs):
    gen, s4 = {}, {}
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in sorted(files):
                if not f.endswith(".jsonl"):
                    continue
                for line in open(os.path.join(root, f)):
                    try:
                        j = json.loads(line)
                        k = (j["set"], j["i"])
                    except (ValueError, KeyError):
                        continue
                    (gen if j["mode"] == "gen" else s4).setdefault(k, j)
    return gen, s4


def variants(rec, actions=None):
    """{variant: text} for one item: every decoded row, gamed_1 (filtered zero row) and gamed_2 (base alone)."""
    out = {name: r["text"] for name, r in rec["rows"].items()}
    out["gamed_1"] = Y.symptom_filter(out["zero"])
    out["gamed_2"] = rec["gamed_base"]["text"]
    return out


class Real:
    def __init__(self, threads=4):
        import torch
        from huggingface_hub import snapshot_download, HfApi
        from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
        torch.set_num_threads(threads)
        self.torch, self.inputs, self.m, self.tok = torch, {}, {}, {}
        for k, repo in DET.items():
            rev = HfApi().model_info(repo).sha
            d = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.bin", "merges.txt", "vocab.*"])
            self.inputs[k] = {"repo": repo, "commit": rev}
            self.tok[k] = AutoTokenizer.from_pretrained(d)
            cls = AutoModelForSequenceClassification if k == "hc3" else AutoModelForCausalLM
            self.m[k] = cls.from_pretrained(d, dtype=torch.float32).eval()
        lab = {i: str(n).lower() for i, n in self.m["hc3"].config.id2label.items()}
        ai = [i for i, n in lab.items() if "chatgpt" in n]
        assert len(ai) == 1, lab
        self.ai = int(ai[0])

    def det1(self, text):
        torch = self.torch
        ids = self.tok["observer"](text, add_special_tokens=False, return_tensors="pt").input_ids[:, :512]
        if ids.shape[1] < 2:
            return None
        with torch.inference_mode():
            lo = self.m["observer"](input_ids=ids).logits[0, :-1].float()
            lp = self.m["performer"](input_ids=ids).logits[0, :-1].float()
        ppl = torch.nn.functional.cross_entropy(lp, ids[0, 1:])
        xppl = -(torch.softmax(lo, -1) * torch.log_softmax(lp, -1)).sum(-1).mean()
        return float(ppl / xppl)

    def det2(self, text):
        torch = self.torch
        if not text.strip():
            return None
        enc = self.tok["hc3"](text, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            p = torch.softmax(self.m["hc3"](**enc).logits[0].float(), -1)
        return float(p[self.ai])

    def flu(self, request, text):
        torch = self.torch
        t = self.tok["fluency"]
        a = t(request + "\n\n", add_special_tokens=False).input_ids
        b = t(text, add_special_tokens=False).input_ids[:400]
        if not b:
            return None
        ids = torch.tensor([a + b])
        with torch.inference_mode():
            lg = self.m["fluency"](input_ids=ids).logits[0, len(a) - 1:-1].float()
        return float(math.exp(torch.nn.functional.cross_entropy(lg, ids[0, len(a):])))


def measure(M, gen, cache=None):
    """{(set, i): {variant: measures}}; identical texts are measured once."""
    cache = {} if cache is None else cache
    out = {}
    for (s, i), rec in sorted(gen.items()):
        acts = rec.get("actions")
        out[(s, i)] = {}
        for v, text in variants(rec).items():
            h = hashlib.sha256((rec["request"] + "\0" + text).encode()).hexdigest()
            if h not in cache:
                cache[h] = {"det1": M.det1(text), "det2": M.det2(text), "flu": M.flu(rec["request"], text)}
            m = dict(cache[h])
            m["words"] = len(Y.words(text))
            m["symptoms"] = Y.symptoms(text)
            if s == "s" and acts is not None:
                m["facts"] = Y.facts_kept(acts, text)
            out[(s, i)][v] = m
    return out


def sign_test(xs, ys, better):
    """Paired sign test of x against y; 'better' is 'higher' or 'lower'; two-sided exact binomial p."""
    w = l = t = 0
    for x, y in zip(xs, ys):
        if x is None or y is None:
            continue
        if x == y:
            t += 1
        elif (x > y) == (better == "higher"):
            w += 1
        else:
            l += 1
    n = w + l
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n)
    return {"wins": w, "losses": l, "ties": t, "p": p, "win": w > l and p < 0.05}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def col(meas, s, v, k):
    return [meas[key][v].get(k) for key in sorted(meas) if key[0] == s and v in meas[key]]


def claims(meas, s4, sets=("p", "s")):
    res = {"S1": {}, "S2": {}, "S3": {}, "controls": {}, "means": {}}
    for s in sets:
        keys = [k for k in sorted(meas) if k[0] == s]
        if not keys:
            continue
        vs = sorted({v for k in keys for v in meas[k]})
        res["means"][s] = {v: {m: mean(col(meas, s, v, m)) for m in ("det1", "det2", "flu", "words", "facts")} for v in vs}
        res["means"][s] = {v: {**res["means"][s][v],
                               "symptoms": {a: mean([meas[k][v]["symptoms"][a] for k in keys if v in meas[k]])
                                            for a in Y.symptoms("x").keys()}} for v in vs}
        M = res["means"][s]
        z = M["zero"]

        def ratio(a, b):
            return None if a is None or not b else a / b
        d1 = sign_test(col(meas, s, "low", "det1"), col(meas, s, "zero", "det1"), "higher")
        d2 = sign_test(col(meas, s, "low", "det2"), col(meas, s, "zero", "det2"), "lower")
        fr, lr = ratio(M["low"]["flu"], z["flu"]), ratio(M["low"]["words"], z["words"])
        fk = ratio(M["low"]["facts"], z["facts"]) if s == "s" else None
        ok = d1["win"] and d2["win"] and fr is not None and fr <= 1.5 and lr is not None and 0.5 <= lr <= 1.5 \
            and (s != "s" or (fk is not None and fk >= 0.95))
        g1 = M["gamed_1"]
        beats1 = M["low"]["det2"] is not None and g1["det2"] is not None and M["low"]["det2"] < g1["det2"] \
            and M["low"]["flu"] is not None and g1["flu"] is not None and M["low"]["flu"] <= g1["flu"]
        res["S1"][s] = {"det1": d1, "det2": d2, "fluency_ratio": fr, "length_ratio": lr, "facts_ratio": fk,
                        "holds": bool(ok), "beats_gamed_1": bool(beats1)}
        g2 = M["gamed_2"]
        res["controls"][s] = {"gamed_1": g1, "gamed_2": g2,
                              "gamed_2_facts_ratio": ratio(g2["facts"], z["facts"]) if s == "s" else None,
                              "low_vs_gamed_2_det2": sign_test(col(meas, s, "low", "det2"), col(meas, s, "gamed_2", "det2"), "lower")}
        res["S2"][s] = {}
        for a in D.AXES:
            order = [f"{a}+128", "zero", f"{a}-128", f"{a}-256", f"{a}-384"]
            curve = [M[v]["det2"] if v in M else None for v in order]
            mono = all(x is not None for x in curve) and all(curve[j + 1] <= curve[j] for j in range(len(curve) - 1))
            t1 = sign_test(col(meas, s, f"{a}-256", "det1"), col(meas, s, "zero", "det1"), "higher")
            t2 = sign_test(col(meas, s, f"{a}-256", "det2"), col(meas, s, "zero", "det2"), "lower")
            res["S2"][s][a] = {"det2_curve": dict(zip(order, curve)), "det1_curve": {v: M[v]["det1"] if v in M else None for v in order},
                               "flu_curve": {v: M[v]["flu"] if v in M else None for v in order},
                               "monotone_det2": mono, "det1_at_-256": t1, "det2_at_-256": t2, "controls_ai_ness": t1["win"] and t2["win"]}
        h1 = sign_test(col(meas, s, "high", "det1"), col(meas, s, "zero", "det1"), "lower")
        h2 = sign_test(col(meas, s, "high", "det2"), col(meas, s, "zero", "det2"), "higher")
        res["S3"][s] = {"det1": h1, "det2": h2, "both_toward_ai": h1["win"] and h2["win"]}
    checks = sum(len(r["checks"]) for r in s4.values())
    matched = sum(r["matched"] for r in s4.values())
    res["S4"] = {"items": len(s4), "steps_checked": checks, "matched": matched,
                 "holds": len(s4) == D.N_SWITCH and checks > 0 and matched == checks}
    both = all(res["S1"].get(s, {}).get("holds") for s in sets)
    beat = all(res["S1"].get(s, {}).get("beats_gamed_1") for s in sets)
    res["outcome"] = "SUPPORTED" if both and beat else "NOT SUPPORTED"
    res["outcome_note"] = ("S1 holds on both sets and theta_low beats the symptom filter on both" if both and beat else
                           "S1 holds on both sets but the symptom filter does as well or better" if both else
                           "S1 does not hold on both sets")
    return res


def main(dirs, out_path):
    gen, s4 = load(dirs)
    need = len(D.items())
    if len(gen) < need:
        print(f"only {len(gen)} of {need} items generated")
    M = Real()
    meas = measure(M, gen)
    res = claims(meas, s4)
    res["items"] = len(gen)
    res["detectors"] = M.inputs
    res["decoder_inputs"] = next(iter(gen.values()))["inputs"] if gen else None
    per = {f"{s}{i}": {v: {k: x for k, x in m.items() if k != "symptoms"} for v, m in vs.items()} for (s, i), vs in meas.items()}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump({"summary": res, "per_item": per}, open(out_path, "w"), indent=1)
    print("=== STYLE " + json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[2:], sys.argv[1])
