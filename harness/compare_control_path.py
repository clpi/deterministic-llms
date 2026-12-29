"""Exploratory matched ablations of the first-token change with a protected reply.

For independent controls, any successful first tick can be followed by neutral
ticks: the guard saw its original first token, and future rows only read tokens.
This provides a second feasibility and minimum-cost test for the schedule solver.
"""
import json
import sys
import numpy as np
from control_bias import synthesize
from control_path import Projection, Row, compile_path, Index
from train_control_path import corpus, setup
from measure_control_path import Model, R


def compare(weights, schedules):
    data = corpus()
    cfg,params,idx = setup(data)
    with np.load(weights,allow_pickle=False) as trained:
        model = Model(cfg,params,trained)
    rows = [model.observe(tuple(idx.get(t,len(idx)) for t in task["prompt"]))(())
            for task in data["t1"]]
    h = model.head
    fixed = Projection(h.W,np.zeros_like(h.D),h.c)
    focus = idx[13]
    def threshold(row):
        # Smallest integer bias making the focus token win. Test all distinct
        # behaviors on the entire integer line using this sole crossing.
        scores = np.maximum(row.z,0) @ h.W + h.c
        other = max((i for i in range(len(scores)) if i!=focus), key=scores.__getitem__)
        return int(scores[other])-int(scores[focus])+int(other<focus)
    switches = [threshold(r) for r in rows]
    out = []
    variants = {
        "threshold_only": [Row(r.z,r.s,fixed) for r in rows],
        "readout_only": [Row(r.z,np.zeros_like(r.s),h) for r in rows],
        "joint":rows}
    for i,row in enumerate(rows):
        j = (i+1)%len(rows)
        changed = lambda t: (t>=switches[i])!=(0>=switches[i])
        stable = lambda t: (t>=switches[j])==(0>=switches[j])
        probes = (switches[i]-1,switches[i],switches[j]-1,switches[j])
        out.append(dict(id=data["t1"][i]["id"],
                        focus_bias=any(changed(t) and stable(t) for t in probes)))
    for name,scenario in variants.items():
        indices = []
        for row in scenario:
            source = lambda _,r=row:r
            cells = compile_path(source,R,1)
            indices.append(Index(source,R,1,cells))
        for i,ix in enumerate(indices):
            j = (i+1)%len(indices)
            edit = ix.nearest(0,lambda y:y!=ix(0),guards=(indices[j],))
            out[i][name] = edit
            if name=="joint":
                answer = schedules["answers"][i]
                expected = None if edit is None else [edit,0,0]
                if answer["id"]!=out[i]["id"] or answer["ticks"]!=expected:
                    raise AssertionError("independent schedule optimum mismatch")
    for i,row in enumerate(rows):
        solution = synthesize(row,rows[(i+1)%len(rows)],R,focus)
        out[i]["combined"] = None if solution is None else solution.__dict__
        if (out[i]["joint"] is not None or out[i]["focus_bias"]) and solution is None:
            raise AssertionError("lost a feasible restricted solution")
    return out


if __name__=="__main__":
    with open(sys.argv[2]) as f:
        print(json.dumps(compare(sys.argv[1],json.load(f)),indent=2,sort_keys=True))
