"""Train with train_control_path.py, then inspect or invert a real token path."""
import argparse
import json
import numpy as np
from train_control_path import Q, corpus, setup
from control_surface import solve
from measure_control_path import Model, R
from control_path import Index, compile_path
from control_schedule import Schedule
from control_bias import synthesize
from measure_schedule import cold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("prompt",help="comma-separated original token IDs")
    parser.add_argument("--guard",action="append",default=[],help="protected prompt (repeatable)")
    parser.add_argument("--steps",type=int,default=3,choices=range(1,17))
    parser.add_argument("--target",help="comma-separated token IDs with * wildcards. Default changes first token")
    parser.add_argument("--bias",type=int,help="also solve a free first-step bias on this vocabulary token (one guard, default goal)")
    parser.add_argument("--shared-bias",type=int,help="original token ID for joint control held across all steps, within +/-4 logits")
    args = parser.parse_args()
    cfg,p,idx = setup(corpus())
    vocab = list(idx)+[None]
    with np.load(args.weights,allow_pickle=False) as trained:
        model = Model(cfg,p,trained)

    def observe(text):
        raw = tuple(int(t) for t in text.split(","))
        if any(t<0 for t in raw) or len(raw)+args.steps>512:
            parser.error("invalid or oversized prompt")
        return model.observe(tuple(idx.get(t,len(idx)) for t in raw))
    sources = [observe(t) for t in (args.prompt,*args.guard)]
    runs = [Schedule(source,R) for source in sources]
    neutral = (0,)*args.steps
    before = runs[0].trace(neutral)
    decode = lambda tokens:[vocab[t] for t in tokens]
    if args.target is None:
        allow = lambda prefix: prefix[0]!=before[0]
    else:
        goal = [None if z=="*" else idx[int(z)] for z in args.target.split(",")]
        if len(goal)!=args.steps:
            parser.error("target length must equal steps")
        allow = lambda prefix:all(g is None or t==g for t,g in zip(prefix,goal))
    cells = compile_path(sources[0],R,args.steps)
    Index(sources[0],R,args.steps,cells)
    answer = runs[0].solve(neutral,lambda _:True,guards=runs[1:],allow_prefix=allow)
    result = dict(scale=R,neutral=decode(before),constant_intervals=[
        [c.lo,c.hi,decode(c.tokens)] for c in cells],feasible_schedules=str(answer.count),
        ticks=answer.ticks,distance=answer.distance,emission=None)
    if answer.count:
        if (cold(sources[0],answer.ticks)!=answer.tokens or
                any(cold(g,answer.ticks)!=cold(g,neutral) for g in sources[1:])):
            raise ValueError("schedule failed pointwise replay")
        result["emission"] = decode(answer.tokens)
    if args.bias is not None:
        if len(sources)!=2 or args.target is not None or args.bias not in idx:
            parser.error("bias requires one guard, no target and a known token")
        w = synthesize(sources[0](()),sources[1](()),R,idx[args.bias])
        result["combined_first_step"] = None if w is None else dict(
            tick=w.tick,bias_numerator=str(w.bias),first=vocab[w.token],guard_first=vocab[w.guard])
    if args.shared_bias is not None:
        if args.shared_bias not in idx:
            parser.error("shared bias requires a known token")
        references = [r.trace(neutral) for r in runs]
        def permitted(i,seq):
            return allow(seq) if i==0 else references[i][:len(seq)]==seq
        solution = solve(sources,R,idx[args.shared_bias],4*Q*Q*R*R,args.steps,permitted)
        result["shared"] = dict(count=str(solution.count),tick=solution.tick,
                                bias_numerator=None if not solution.count else str(solution.bias),
                                traces=None if not solution.count else [decode(t) for t in solution.traces])
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
