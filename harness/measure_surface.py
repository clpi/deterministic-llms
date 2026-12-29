"""Exploratory constrained editing with a required third-token rejoin."""
import json
import sys
import numpy as np
from measure_schedule import cold
from train_control_path import Q, setup, corpus
from measure_control_path import Model, R, STEPS
from control_schedule import Schedule
from control_surface import solve
from control_path import compile_path, Index


def run(weights):
    data = corpus()
    cfg,p,idx = setup(data)
    with np.load(weights,allow_pickle=False) as trained:
        model = Model(cfg,p,trained)
    prompts = [tuple(idx.get(t,len(idx)) for t in d["prompt"]) for d in data["t1"]]
    sources = [model.observe(prompt) for prompt in prompts]
    runs = [Schedule(source,R) for source in sources]
    indices = [Index(s,R,STEPS,compile_path(s,R,STEPS)) for s in sources]
    origin = (0,)*STEPS
    answers = []
    cap = 4*Q*Q*R*R
    for i,run in enumerate(runs):
        j = (i+1)%len(runs)
        guard = runs[j]
        original = run.trace(origin)
        protected = guard.trace(origin)
        def goal(tokens):
            return tokens[0]!=original[0] and tokens[-1]==original[-1]
        constant = indices[i].nearest(0,goal,guards=(indices[j],))
        result = run.solve(origin,goal,guards=(guard,),allow_prefix=lambda seq:seq[0]!=original[0])
        if result.count:
            if (cold(model.observe(prompts[i]),result.ticks)!=result.tokens
                    or not goal(result.tokens)
                    or cold(model.observe(prompts[j]),result.ticks)!=protected):
                raise AssertionError("invalid schedule witness")
        def allow(k,seq):
            if k==0:
                return seq==protected[:len(seq)]
            return seq[0]!=original[0] and (len(seq)<STEPS or goal(seq))
        surface = solve((sources[j],sources[i]),R,idx[13],cap,STEPS,allow)
        if constant is not None and (not surface.count or not result.count):
            raise AssertionError("feasible constant lost")
        if surface.count and (surface.traces[0]!=protected or not goal(surface.traces[1])):
            raise AssertionError("invalid surface witness")
        answers.append(dict(id=data["t1"][i]["id"],guard=data["t1"][j]["id"],
                            original=original,protected=protected,constant=constant,
                            schedule=result.__dict__,surface=surface.__dict__))
    return dict(schema="prlm.control-surface.results.v1",answers=answers,
                bias_limit=cap,points_per_pair=(2*R+1)*(2*cap+1))


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]),sort_keys=True,indent=2))
