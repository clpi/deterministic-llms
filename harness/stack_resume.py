"""Resume the amendment 17 generation across GitHub runs (runners are sometimes shut down mid-job).

  python stack_resume.py todo PRIORDIR          shards of the matrix whose rows are not all in PRIORDIR (JSON list)
  python stack_resume.py prep PRIORDIR OUTDIR BENCH MODEL SHARD
                                                copy that shard's earlier files into OUTDIR, keeping whole lines only

Nothing here changes what is generated: a shard resumes exactly where value_stack.run would, since
that function skips the problems already in its own output files.
"""
import glob, json, os, sys

SHARDS = [("gsm8k", "Qwen/Qwen3-0.6B-Base", 20), ("gsm8k", "Qwen/Qwen3-1.7B-Base", 40),
          ("math", "Qwen/Qwen3-1.7B-Base", 50), ("math", "Qwen/Qwen3-4B-Base", 50)]


def lines(path):
    """The whole JSON records of a file; a line cut off by a killed job is dropped."""
    out = []
    for l in open(path):
        if l.strip():
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return out


def done(prior):
    """(bench, repo, index) of every finished amendment 17 row in PRIORDIR."""
    got = set()
    for p in glob.glob(os.path.join(prior, "**", "stack-*.jsonl"), recursive=True):
        for r in lines(p):
            if r.get("amendment") == "VALUE_AMEND_17":
                got.add((r["bench"], r["repo"], r["index"]))
    return got


def indices(bench, model):
    if bench == "gsm8k":
        import value_fresh as F
        return sorted(p["index"] for p in F.fresh_problems())
    return list(range(100 if "4B" in model else 500))


def todo(prior, benches):
    got = done(prior)
    out = []
    for bench, model, n in SHARDS:
        if bench not in benches:
            continue
        idx = indices(bench, model)
        for k in range(n):
            mine = [i for j, i in enumerate(idx) if j % n == k]
            if any((bench, model, i) not in got for i in mine):
                out.append({"bench": bench, "model": model, "n": n, "shard": k})
    return out


def prep(prior, outdir, bench, model, shard):
    os.makedirs(outdir, exist_ok=True)
    tag = f"{bench}-{model.replace('/', '_')}-shard{shard}.jsonl"
    for kind in ("stackgen", "stack"):
        recs = {}
        for p in sorted(glob.glob(os.path.join(prior, "**", f"{kind}-{tag}"), recursive=True)):
            for r in lines(p):
                recs[r["index"]] = r
        if recs:
            with open(os.path.join(outdir, f"{kind}-{tag}"), "w") as f:
                for i in sorted(recs):
                    f.write(json.dumps(recs[i]) + "\n")
        print(kind, tag, len(recs))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "todo":
        print(json.dumps(todo(a[1], a[2].split(",") if len(a) > 2 else ("gsm8k", "math"))))
    elif a[0] == "prep":
        prep(a[1], a[2], a[3], a[4], int(a[5]))
    else:
        raise SystemExit(__doc__)
