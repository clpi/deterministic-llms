"""Regenerate the PRLM replay inputs, segment by segment.

Faithfulness: the replay files are pure sequences of step records written
only by the prlm runs that receive a Replay object in harness/run.py
(phases t1 and t3) and harness/reweight.py. Each such run's records depend
only on its item, its weights, and the model; the harness clears the model
cache before each prlm run and the cache is exact memoisation. So each
run's segment is generated here independently, in the phase's exact order,
and the file is the concatenation of its segments. Segments are kept on
disk and skipped when present, so a killed run loses at most one segment.

Usage: regen.py [t1|t3|sparse|all]
"""
import json, os, sys
import numpy as np

BASE = os.path.expanduser("~/workspace/prlm-inputs-scratch")
sys.path.insert(0, os.path.expanduser("~/workspace/prlm-verify-scratch/det-llms/harness"))
os.environ.setdefault("PRLM_MODELS", os.path.join(BASE, "models"))

from common import Model, sha256_file  # noqa: E402
import axes as AX, decoders as D  # noqa: E402

ROOT = os.path.expanduser("~/workspace/prlm-verify-scratch/det-llms")
T = json.load(open(os.path.join(ROOT, "tasks", "tasks.json")))
SEG = os.path.join(BASE, "segments")
os.makedirs(SEG, exist_ok=True)
M = Model(threads=4)

DECL_T1 = {"prlm-theta": dict(rep=1.5, noloop=4.0)}
DECL_T3 = {"ban": dict(ban=-4000.0), "ban-soft": dict(ban=-8.0), "topic": dict(topic=4.0),
           "embdir": dict(embdir=0.02), "embdir-rand": dict(embdir=0.02), "end": dict(end=4.0)}


def hidden_for(item):
    h = {}
    if "reference" in item:
        h["reference"] = item["reference"]
    if "answer" in item:
        from common import encode
        h["answer_tok"] = encode(" " + item["answer"])[0]
    if item.get("kind") == "topic":
        h["test_tokens"] = AX.word_first_tokens(item["test_words"])
    return h


def segment(name, make):
    path = os.path.join(SEG, name + ".seg")
    if os.path.exists(path):
        print("skip", name, flush=True)
        return path
    tmp = path + ".tmp"
    rp = D.Replay(tmp)
    make(rp)
    rp.close()
    os.rename(tmp, path)
    print("wrote", name, os.path.getsize(path), flush=True)
    return path


def assemble(outname, segnames):
    out = os.path.join(BASE, outname)
    with open(out, "wb") as f:
        for sn in segnames:
            with open(os.path.join(SEG, sn + ".seg"), "rb") as s:
                f.write(s.read())
    print("assembled", outname, os.path.getsize(out), sha256_file(out), flush=True)
    return out


def do_t1():
    dl = AX.weights(**DECL_T1["prlm-theta"])
    segs = []
    for it in T["t1"]:
        nm = "t1-" + it["id"].replace("/", "_")
        segs.append(nm)
        def make(rp, it=it):
            M.cache.clear()
            req = AX.Request(it, hidden_for(it))
            D.prlm(M, it["prompt"], 24, req, AX.weights(), ["rep", "noloop"], replay=rp, delta=dl)
        segment(nm, make)
    assemble("replay/t1-prlm0.bin", segs)
    # sparse t1-theta is the same writes by the records (identical hash at origin)
    assemble("replay2/t1-theta.bin", segs)


def do_t3():
    segs = []
    for it in T["t3"]:
        k = it["kind"]
        names = {"ban": ["ban", "ban-soft"], "topic": ["topic", "embdir", "embdir-rand"], "end": ["end"]}[k]
        for nm in names:
            if nm not in ("ban-soft", "topic", "end"):
                continue
            th = AX.weights(**DECL_T3[nm])
            sn = "t3-" + it["id"].replace("/", "_") + "-" + nm
            segs.append(sn)
            def make(rp, it=it, th=th, nm=nm):
                M.cache.clear()
                req = AX.Request(it, hidden_for(it), embseed=None)
                act = [nm.split("-")[0]]
                D.prlm(M, it["prompt"], 24, req, th, act, replay=rp, delta=[-x for x in th])
            segment(sn, make)
    assemble("replay/t3-theta.bin", segs)


def do_sparse():
    jobs = [("t3-topic", [t for t in T["t3"] if t["kind"] == "topic"], dict(topic=4.0), ["topic"]),
            ("t3-end", [t for t in T["t3"] if t["kind"] == "end"], dict(end=4.0), ["end"]),
            ("t3-ban", [t for t in T["t3"] if t["kind"] == "ban"], dict(ban=8.0), ["ban"])]
    for fname, items, dkw, active in jobs:
        dl = AX.weights(**dkw)
        segs = []
        for it in items:
            sn = "sparse-" + fname + "-" + it["id"].replace("/", "_")
            segs.append(sn)
            def make(rp, it=it, dl=dl, active=active):
                M.cache.clear()
                req = AX.Request(it)
                D.prlm(M, it["prompt"], 24, req, AX.weights(), active, replay=rp, delta=dl)
            segment(sn, make)
        assemble("replay2/" + fname + ".bin", segs)


if __name__ == "__main__":
    os.makedirs(os.path.join(BASE, "replay"), exist_ok=True)
    os.makedirs(os.path.join(BASE, "replay2"), exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("t1", "all"):
        do_t1()
    if which in ("t3", "all"):
        do_t3()
    if which in ("sparse", "all"):
        do_sparse()
    print("DONE", which, flush=True)
