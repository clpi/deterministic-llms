"""Verify evidence without checkpoint downloads and regenerate the tables."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = json.loads((ROOT/"tasks/PRETRAINED_ADAPTATION.json").read_text())
PIN = json.loads((ROOT/"out/pretrained-adaptation/RESULTS.json").read_text())
PRIOR = json.loads((ROOT/"out/deep/gpt2-reference.json").read_text())
DEEP = ["deep_only","deep_predictive","predictive_only","suffix_cache","neural_cache",
        "response_only","response_predictive"]
BASES = ["base","gain","prompt","lora","warp","coupled"]
FULL = [m+suffix for m in BASES for suffix in ("","_cal")]
PORTFOLIO = ["portfolio_full","portfolio_neural","portfolio_readout",
             "projection_neural","projection_portfolio","admitted_portfolio"]
PHASES = {"portfolio":PORTFOLIO,"reference":CONTRACT["comparators"],"deep":DEEP,
          "folded":[k for k in FULL if not k.startswith(("gain","prompt"))],
          "controls":["gain","gain_cal","prompt","prompt_cal"]}


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def validate(model,records,recipe):
    identifier = model+"@"+CONTRACT["models"][model]+":"+PIN["models"][model]["weight_sha256"]
    fitted = records["folded"]
    check(fitted["recipe"]==sha256(recipe).hexdigest(),"recipe hash")
    check(json.loads(recipe)["identity"]==identifier,"recipe identity")
    for name in ("warp","lora","gain","prompt"):
        s = records["controls" if name in ("gain","prompt") else "folded"][name]
        check(s["steps"]==32 and [x[0] for x in s["guard"]]==[0,8,16,32]
              and s["selected"]==min(s["guard"],key=lambda p:p[1])[0],"guard selection")
    check(fitted["warp"]["rows"]==fitted["lora"]["rows"] and
          len(set(fitted["warp"]["rows"]))==80,"validation rows")
    check(len(fitted["audit"])==4 and all(0<=a["changed"]<=128 and
          0<=a["mean_abs"]<=a["max_abs"]<math.inf for a in fitted["audit"]),"compilation audit")
    check(fitted["switch"]["schedule"]==[0,128,256,0] and len(fitted["switch"]["tokens"])==4,
          "missing switches")
    rows = fitted["rows"]
    ids = [x["row"] for x in rows]
    check(len(set(ids))==64 and not set(ids).intersection(r["row"] for r in PRIOR["rows"]),
          "overlap or repeated test row")
    methods = {}
    for phase,names in PHASES.items():
        r = records[phase]
        check(r["identity"] == identifier and r["phase"] == phase,"model or phase")
        check((r["torch"],r["transformers"])==(fitted["torch"],fitted["transformers"]),"runtime")
        expected = 16 if phase in ("deep","reference","portfolio") else 64
        check(len(r["rows"])==expected,"incomplete panel")
        for actual,base in zip(r["rows"],rows):
            check(actual["row"]==base["row"] and actual["tokens"]==base["tokens"]
                  and len(actual["tokens"])==128,"input mismatch")
            check(set(actual["methods"])==set(names),"method coverage")
            for k,v in actual["methods"].items():
                check(v["count"]==len(v["loss_micro"])==64 and 0<=v["correct"]<=64,"token count")
                check(all(type(x) is int and x>=0 for x in v["loss_micro"]) and
                      abs(sum(v["loss_micro"])/1e6-v["nll_sum"])<=.000033,"token loss")
                check(0<v["seconds"]<math.inf,"invalid time")
                methods.setdefault(k,[]).append(v)
    for a,b in zip(methods["base"],methods["frozen"]):
        check(a["correct"]==b["correct"] and abs(a["nll_sum"]-b["nll_sum"])<.0002,
              "unmodified model disagreement")
    return ids,methods


def table(data,names,n,clock):
    lines = ["|Method|NLL|Perplexity|Top-1 correct|Seconds|","|---|---:|---:|---:|---:|"]
    for name in names:
        values = data[name][:n]
        loss = sum(v["nll_sum"] for v in values)/(64*n)
        correct = sum(v["correct"] for v in values)
        seconds = sum(v[clock] for v in values)
        lines.append(f"|{name}|{loss:.5f}|{math.exp(loss):.3f}|{correct}|{seconds:.2f}|")
    return lines


def switching(directory,name,record):
    raw = json.loads((directory/f"{name}-switch.json").read_text())
    check(raw["identity"]==record["identity"] and raw["recipe"]==record["recipe"],"switch identity")
    proof = raw["programs"]
    depth = {"pythia-70m":6,"SmolLM2-135M":30,"gpt2":12}[name]
    tokens,query,work = proof["tokens"],proof["inverse"],proof["work"]
    check(proof["depth"]==depth and len(tokens)==proof["matched"]==9 and
          query["complete"] is True and query["checked"]==9 and
          query["matches"]==[[i,[v]] for i,v in enumerate(tokens) if v==tokens[-1]],
          "invalid program preimage")
    check(work["layers"]==query["layers"]==4*depth+4 and
          work["readouts"]==query["readouts"]==9,"wrong shared layer count")
    one,two = raw["rebuild"],raw["prepared"]
    check(raw["matched_logits"]==8 and 2*one["bytes"]==two["bytes"]>0,"switch coverage")
    check([v["token"] for v in one["steps"]]==[v["token"] for v in two["steps"]],"token drift")
    for trial in (one,two):
        check([v["level"] for v in trial["steps"]]==[128,256]*4 and
              all(v["cpu"]>0 for v in trial["steps"]),"schedule mismatch")
    rebuild = sum(v["cpu"] for v in one["steps"])
    hot = sum(v["cpu"] for v in two["steps"])
    setup = two["setup"]
    return ["","### Alternating live settings","",
            f"The same eight steps took {rebuild:.3f} CPU seconds rebuilding on each change",
            f"and {hot:.3f} seconds with prepared levels plus {setup:.3f} seconds of preparation.",
            f"Including setup, the measured ratio was {(rebuild+one['setup'])/(hot+setup):.2f}×.",
            f"Retained replacement storage grew from {one['bytes']/2**20:.1f} to {two['bytes']/2**20:.1f} MiB.",
            "Every next-token logits vector matched bit for bit.","",
            f"With the full recipe active, all nine program branches matched independent",
            f"execution exactly. They used {work['layers']} decoder block evaluations against",
            f"{9*depth} for independent execution. The branches produced {len(set(tokens))} distinct",
            f"greedy next token(s). Inverse search found all {len(query['matches'])} branches",
            "yielding the last branch’s next token.",""]


def transfer(directory,name,record,used):
    archive = json.loads((directory/f"{name}-transfer.json").read_text())
    check(archive["identity"]==record["identity"] and archive["recipe"]==record["recipe"],
          "transfer mismatch")
    check(archive["suffix"]==sha256((directory/f"{name}-suffix.json").read_bytes()).hexdigest(),
          "suffix file mismatch")
    lines = ["","### Transfer to archived prompts","","Both recipes were run fresh on the archived inputs. The other",
             "scores are the original records. No cross-run timing comparison is made.","",
             "|Campaign|Method|NLL|Top-1 correct|Targets|","|---|---|---:|---:|---:|"]
    seen = set(used)
    for prefix,count in (("PORTFOLIO",8),("PROJECTION",4),("ADMITTED",4),("CORPUS_FIELD",8),
                         ("CORPUS_CONFIRM",10),("JOINT_COMPUTATION",4),("RESPONSE_FIT",4)):
        panel = archive["campaigns"][prefix]
        rows = panel["rows"]
        check(len(rows)==count and panel["source"]==f"{prefix}_{name}.json","bad archive")
        source = ROOT/"out/pretrained-adaptation"/panel["source"]
        pins = json.loads((directory/"ARCHIVES.json").read_text())
        if panel["source"] in pins:
            # The four external panels come from a separately pinned code cut.
            # Verify the canonical projection even on a checkout without them.
            slim = [[r["row"],r["archived"]] for r in rows]
            encoded = json.dumps(slim,sort_keys=True,separators=(",",":")).encode()
            check(pins[panel["source"]]==[panel["sha256"],sha256(encoded).hexdigest()],
                  "archived score mismatch")
        if source.is_file() or panel["source"] not in pins:
            binary = source.read_bytes()
            check(sha256(binary).hexdigest()==panel["sha256"],"changed source archive")
            original = json.loads(binary)["rows"]
            check(len(original)==count,"archive row count")
            for row,ref in zip(rows,original):
                check(row["row"]==ref["row"] and row["archived"]=={
                    k:{s:v[s] for s in ("nll_sum","count","correct")}
                    for k,v in ref["methods"].items()},"archived baseline disagreement")
        for row in rows:
            check(row["row"] not in seen,"overlapping archive")
            seen.add(row["row"])
            check(0<=row["replay_error"]<=.0002,"frozen replay error")
            for key in ("coupled_cal","coupled_cal_suffix"):
                v = row[key]
                check(v["count"]==len(v["loss_micro"])==64 and 0<=v["correct"]<=64 and
                      abs(v["nll_sum"]-sum(v["loss_micro"])/1e6)<.000033,"transfer evidence")
        methods = list(rows[0]["archived"])
        best = min(methods,key=lambda k:sum(r["archived"][k]["nll_sum"] for r in rows))
        for key in ["coupled_cal","coupled_cal_suffix",best]+[k for k in methods
                                          if k!=best and ("portfolio" in k or k in ("projection_neural","field_all","meta","fitted_field"))]:
            scores = [r[key] if key in ("coupled_cal","coupled_cal_suffix") else r["archived"][key] for r in rows]
            loss = sum(v["nll_sum"] for v in scores)/(64*count)
            correct = sum(v["correct"] for v in scores)
            lines.append(f"|{prefix}|{key}|{loss:.5f}|{correct}|{64*count}|")
    return lines+[""]


def suffix(directory,name,record,used,previous):
    raw = json.loads((directory/f"{name}-suffix.json").read_text())
    check(raw["identity"]==record["identity"] and raw["recipe"]==record["recipe"]
          and raw["train"]=="e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
          "suffix identity")
    val = raw["calibration_rows"]
    check(len(val)==len(set(val))==40 and not set(val).intersection(record["warp"]["rows"]),
          "calibration overlap")
    check(set(raw["heads"])=={"0","256"} and raw["corpus_tokens"]>0,"suffix fit")
    for head in raw["heads"].values():
        c = head["coefficients"]
        check(len(c)==82 and c[0]==0 and all(math.isfinite(x) for x in c),"suffix offsets")
    rows = raw["rows"]
    ids = [r["row"] for r in rows[:32]]
    check(len(rows)==96 and len(set(ids))==32 and not set(ids).intersection(used)
          and not set(ids).intersection(r["row"] for r in PRIOR["rows"]),"suffix windows")
    archive = json.loads((directory/f"{name}-transfer.json").read_text())
    old = {r["row"] for a in archive["campaigns"].values() for r in a["rows"]}
    check(set(ids).intersection(old)=={1450,3363,2293},"unexpected archive overlap")
    lines = ["","### Corpus counts as a logit correction","",
             f"Index construction over {raw['corpus_tokens']:,} training tokens took {raw['build_cpu']:.2f} CPU seconds.",
             "The two readouts were fit independently on 40 additional validation passages.",
             "Timings below are process CPU seconds including the shared model pass for each method.",""]
    both = ["base","base_suffix","coupled_cal","coupled_cal_suffix"]
    for panel,group,names,title in [
        ("confirmation",rows[:32],both,"All 32 follow-up passages"),
        ("confirmation",[r for r in rows[:32] if r["row"] not in old],both,"29 outside the archived comparisons"),
        ("exploratory",rows[32:],both[2:],"Post hoc replay on the original 64 passages")]:
        scores = {k:[] for k in names}
        for i,r in enumerate(group):
            check(r["panel"]==panel and len(r["tokens"])==128 and
                  set(r["methods"])==set(names),"suffix coverage")
            if panel=="exploratory":
                base = record["rows"][i]
                actual = r["methods"]["coupled_cal"]
                expected = previous["coupled_cal"][i]
                check(base["row"]==r["row"] and base["tokens"]==r["tokens"] and
                      actual["correct"]==expected["correct"] and
                      abs(actual["nll_sum"]-expected["nll_sum"])<.0002,"suffix replay")
            for k,v in r["methods"].items():
                check(v["count"]==len(v["loss_micro"])==64 and 0<=v["correct"]<=64 and
                      all(type(x) is int and x>=0 for x in v["loss_micro"]) and
                      abs(sum(v["loss_micro"])/1e6-v["nll_sum"])<=.000033 and
                      0<v["cpu_seconds"]<math.inf,"suffix evidence")
                scores[k].append(v)
        n = len(group)
        lines += [f"#### {title} ({n*64:,} targets)",""]+table(scores,names,n,"cpu_seconds")+[""]
        sample = np.random.default_rng(36).integers(0,n,(10000,n))
        d = np.array([(a["nll_sum"]-b["nll_sum"])/64 for a,b in
                      zip(scores["coupled_cal_suffix"],scores["coupled_cal"])])
        lo,hi = np.quantile(d[sample].mean(axis=1),[.025,.975])
        lines += [f"Adding counts to the combined recipe changed NLL by {d.mean():+.5f}",
                  f"(paired 95% interval [{lo:+.5f}, {hi:+.5f}]).",""]
    lines += ["#### Post hoc comparison on the shared first 16 passages","",
              "This subset allows comparison with all 36 entries on identical inputs.",
              "The best prior entry is selected separately by loss and by correct count.","",
              "|Method|NLL|Top-1 correct / 1,024|","|---|---:|---:|"]
    baselines = {k:v[:16] for k,v in previous.items()}
    best = min(baselines,key=lambda k:sum(r["nll_sum"] for r in baselines[k]))
    accurate = max(baselines,key=lambda k:sum(r["correct"] for r in baselines[k]))
    baselines["coupled_cal_suffix"] = scores["coupled_cal_suffix"][:16]
    for k in dict.fromkeys(["coupled_cal_suffix",best,accurate]):
        loss = sum(v["nll_sum"] for v in baselines[k])/1024
        correct = sum(v["correct"] for v in baselines[k])
        lines.append(f"|{k}|{loss:.5f}|{correct}|")
    return ids,lines


def overview(directory):
    lines = ["## Results at a glance","",
             "Each comparison uses the same target tokens within one model. The final column",
             "counts correct predictions. The NLL and correct-count baselines are selected",
             "independently. Each is the strongest observed score in the comparison set.","",
             "|Model|Passages|Compared with|Combined + counts NLL|Best other NLL|Correct vs best other|",
             "|---|---:|---|---:|---:|---:|"]
    wins = top = ties = panels = 0
    for model in CONTRACT["models"]:
        name = model.split("/")[-1]
        def read(tag):
            return json.loads((directory/f"{name}-{tag}.json").read_text())
        rows = read("suffix")["rows"]
        prior = {}
        for phase,keys in PHASES.items():
            group = read(phase)["rows"]
            prior.update({k:[r["methods"][k] for r in group] for k in keys})
        archive = read("transfer")["campaigns"]
        old = {r["row"] for c in archive.values() for r in c["rows"]}
        separate = [r for r in rows[:32] if r["row"] not in old]
        def stats(values):
            return sum(v["nll_sum"] for v in values)/(64*len(values)),sum(v["correct"] for v in values)
        for group,baselines,which in [
            (separate,[[r["methods"][k] for r in separate] for k in ("base","base_suffix","coupled_cal")],
             "3 follow-up controls"),
            (rows[32:],[prior[k] for k in FULL],"12 variants, post hoc"),
            (rows[32:48],[v[:16] for v in prior.values()],"36 variants, post hoc")]:
            loss,correct = stats([r["methods"]["coupled_cal_suffix"] for r in group])
            losses,counts = zip(*(stats(v) for v in baselines))
            lines.append(f"|{name}|{len(group)}|{which}|{loss:.5f}|{min(losses):.5f}|{correct} vs {max(counts)}|")
        for panel in archive.values():
            records = panel["rows"]
            values = [stats([r["archived"][k] for r in records]) for k in records[0]["archived"]]
            loss,correct = stats([r["coupled_cal_suffix"] for r in records])
            wins += loss<min(x for x,_ in values)
            top += correct>max(y for _,y in values)
            ties += correct==max(y for _,y in values)
            panels += 1
    return lines+["",f"Against the best recorded scores in {panels} archived model and campaign pairs,",
                  f"the combined recipe with counts had lower loss in {wins}, more correct predictions",
                  f"in {top} and an equal number correct in {ties}. These are separate historical",
                  "comparisons. Only the frozen reference and both new variants were rerun there.",
                  "The passage sets above overlap. Do not add their sample sizes.",""]


def report(directory):
    output = ["# Folded activation results","",
              "[Methods, timing and limits](../../docs/FOLDED_ACTIVATIONS.md)","",
              "The longer panel uses 4,096 targets per checkpoint. The direct rerun of the prior",
              "24 methods uses the first 1,024 of those targets. Lower loss is better.",
              "The suffix _cal adds causal readout calibration. The coupled method combines",
              "the activation warp with a compressed low-rank projection update.",
              "The longer table reports process CPU time. The shorter table reports elapsed",
              "time on a shared CPU. Training and selection are separate.",""]
    start = len(output)
    indices = followup = None
    sample = np.random.default_rng(36).integers(0,64,(10000,64))
    for model in CONTRACT["models"]:
        short = model.split("/")[-1]
        records = {k:json.loads((directory/f"{short}-{k}.json").read_text()) for k in PHASES}
        recipe = (directory/f"{short}-recipe.json").read_bytes()
        ids,data = validate(model,records,recipe)
        check(indices is None or indices==ids,"passages differ across models")
        indices = ids
        output += [f"## {short}","","### Longer comparison",""]+table(data,FULL,64,"cpu_seconds")
        output += ["","Paired loss differences, first minus second. Intervals resample passages.",
                   "Negative favors the first method.","",
                   "|First|Second|Difference|95% interval|Wins / 64|","|---|---|---:|---:|---:|"]
        loss = {k:np.array([v["nll_sum"]/64 for v in data[k]]) for k in FULL}
        best = min([k for k in FULL if not k.startswith(("warp","coupled"))],key=lambda k:loss[k].mean())
        for a,b in [("warp","base"),("warp","gain"),("warp","lora"),
                    ("coupled","lora"),("coupled_cal","coupled"),("coupled_cal","base_cal"),
                    ("coupled_cal",best)]:
            d = loss[a]-loss[b]
            lo,hi = np.quantile(d[sample].mean(axis=1),[.025,.975])
            output.append(f"|{a}|{b}|{d.mean():+.5f}|[{lo:+.5f}, {hi:+.5f}]|{(d<0).sum()}|")
        f = records["folded"]
        audit = f["audit"]
        maximum = max(x["max_abs"] for x in audit)
        changed = sum(x["changed"] for x in audit)
        a,b,_ = min(f["coupling"],key=lambda r:r[2])
        size = f["extra_bytes"]["coupled"]/2**20
        cost = sum(f[k]["cpu_seconds"] for k in ("warp","lora"))+f["coupling_cpu"]+f["calibration_cpu"]["coupled"]
        output += ["",f"Validation selected activation scale {a} and projection scale {b}.",
                   f"The combined fit, selection and readout used {cost:.1f} CPU seconds.",
                   f"The recipe occupies {len(recipe):,} bytes. Hot-swappable projection tensors add {size:.1f} MiB.",
                   f"Folding the activation warp changed {changed}/512 raw argmax decisions on the guard.",
                   f"The largest absolute logit difference was {maximum:.6g}.","",
                   "### Direct rerun on the first 16 passages",""]
        output += table(data,PHASES["reference"]+DEEP+PORTFOLIO+FULL,16,"seconds")+[""]
        output += switching(directory,short,f)
        additional,lines = suffix(directory,short,f,ids,data)
        check(followup is None or followup==additional,"different follow-up rows")
        followup = additional
        output += lines
        output += transfer(directory,short,f,ids)
    output[start:start] = overview(directory)
    return "\n".join(output)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--directory",type=Path,default=ROOT/"out/folded")
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    md = report(args.directory)
    path = args.directory/"RESULTS.md"
    if args.check:
        check(path.read_text()==md,"stale results")
    else:
        path.write_text(md)
