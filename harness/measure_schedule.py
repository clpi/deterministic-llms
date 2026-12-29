"""Controlled follow-up to the constant path. No further training."""
import json
import sys
from time import perf_counter
import numpy as np
from train_control_path import setup, corpus
from measure_control_path import Model, R, STEPS
from control_schedule import Schedule


def cold(source,ticks):
    prefix = ()
    for t in ticks:
        prefix += (source(prefix).direct(t,R),)
    return prefix


def run(weights):
    data = corpus()
    cfg,p,idx = setup(data)
    with np.load(weights,allow_pickle=False) as trained:
        model = Model(cfg,p,trained)
    prompts = [tuple(idx.get(t,len(idx)) for t in d["prompt"]) for d in data["t1"]]
    runs = [Schedule(model.observe(prompt),R) for prompt in prompts]
    origin = (0,)*STEPS
    start = perf_counter()
    answers = []
    for i,run in enumerate(runs):
        j = (i+1)%len(runs)
        guard = runs[j]
        original = run.trace(origin)
        protected = guard.trace(origin)
        result = run.solve(origin,lambda _:True,guards=(guard,),
                           allow_prefix=lambda seq:seq[0]!=original[0])
        if result.count:
            if (cold(model.observe(prompts[i]),result.ticks)!=result.tokens
                    or result.tokens[0]==original[0]
                    or cold(model.observe(prompts[j]),result.ticks)!=protected):
                raise AssertionError("invalid schedule witness")
        answers.append(dict(id=data["t1"][i]["id"],guard=data["t1"][j]["id"],
                            original=original,protected=protected,**result.__dict__))
        print(i+1,result.count,flush=True,file=sys.stderr)
    return dict(schema="prlm.control-schedule.results.v1",answers=answers,
                schedules_per_pair=(2*R+1)**STEPS,rows=sum(r.evaluated for r in runs),
                seconds=perf_counter()-start)


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]),sort_keys=True,indent=2))
