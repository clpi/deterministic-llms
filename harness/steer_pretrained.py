"""Solve and replay a guarded tick search or a live schedule on a pinned LM."""
import argparse
from dataclasses import replace
import heapq
import itertools
import json
from pathlib import Path

import torch
from deep_reconfiguration import Decoder, bind, inverse, pick


class Stream:
    """One causal sequence. A prospective change starts at the next readout.

    An explicit retroactive change re-evaluates the observed tokens with the
    replacement program. Previously emitted token identities remain observed.
    """
    def __init__(self, decoder, ids):
        if ids.ndim != 2 or ids.size(0) != 1 or not ids.size(1):
            raise ValueError("expected one nonempty sequence")
        self.decoder, self.ids = decoder, ids.clone()
        self.program = ()

    def step(self, program=None, *, retroactive=False):
        active = self.program
        if program is not None:
            t = self.ids.size(1)-1
            if retroactive:
                active = program
            else:
                active = tuple(replace(e,stop=min(t,e.stop) if e.stop is not None else t)
                               for e in active if e.start < t)
                active += tuple(replace(e,start=max(t,e.start)) for e in program
                                if e.stop is None or e.stop > t)
        logits = self.decoder.cold(self.ids,active)
        token = pick(logits[:,-1])
        self.ids = torch.cat((self.ids,token[:,None]),dim=1)
        self.program = active
        return int(token.item())


def ordered_grid(domains, origin):
    """Lazy best-first traversal by total absolute displacement.

    Children advance just one sorted coordinate. Each cell has one parent,
    obtained by decrementing its last nonzero index. Moving to any child
    never decreases the objective.
    """
    names = sorted(domains)
    if not names or set(names) != set(origin):
        raise ValueError("one origin per parameter required")
    axes = []
    for k in names:
        if (not domains[k] or type(origin[k]) is not int or
                any(type(v) is not int or abs(v) >= 2**31 for v in domains[k])):
            raise ValueError("need finite integer tick choices")
        axes.append(sorted(set(domains[k]),key=lambda v:(abs(v-origin[k]),v)))
    def entry(index):
        return sum(abs(axes[i][j]-origin[names[i]]) for i,j in enumerate(index)),index
    queue = [entry((0,)*len(axes))]
    while queue:
        cost, index = heapq.heappop(queue)
        yield cost, {k:axes[i][index[i]] for i,k in enumerate(names)}
        for i in reversed(range(len(axes))):
            if index[i]+1 < len(axes[i]):
                heapq.heappush(queue,entry(index[:i]+(index[i]+1,)+index[i+1:]))
            if index[i]:
                break


def solve(decoder, template, domains, origin, constraints, budget, batch=8):
    """Minimum-L1 setting satisfying all prompt continuations."""
    if (type(budget) is not int or budget < 0 or type(batch) is not int
            or batch < 1 or not constraints):
        raise ValueError("need a prompt and valid search limits")
    grid = ordered_grid(domains,origin)
    work = dict(checked=0,layers=0,readouts=0)
    while work["checked"] < budget:
        candidates = list(itertools.islice(grid,min(batch,budget-work["checked"])))
        if not candidates:
            break
        programs = [bind(template,ticks) for _,ticks in candidates]
        work["checked"] += len(programs)
        remaining = list(range(len(programs)))
        for ids,target in constraints:
            answer = inverse(decoder,ids,[programs[i] for i in remaining],target,len(remaining))
            remaining = [remaining[i] for i,_ in answer["matches"]]
            work["layers"] += answer["layers"]
            work["readouts"] += answer["readouts"]
            if not remaining:
                break
        if remaining:
            i = remaining[0]
            cost, ticks = candidates[i]
            traces = []
            for ids, target in constraints:
                stream = Stream(decoder,ids)
                trace = [stream.step(programs[i],retroactive=True) for _ in target]
                if any(t is not None and t != v for t,v in zip(target,trace)):
                    raise ValueError("cold witness failed")
                traces.append(trace)
            return dict(status="minimum",cost=cost,ticks=ticks,traces=traces,search=work)
    return dict(status="infeasible" if next(grid,None) is None else "unknown",search=work)


def solve_schedule(decoder, template, choices, origin, constraints, budget):
    """Uniform-cost search over prospective, single-position interventions.

    One expansion tests every control at this decision across all still
    matching prompts. A failed prefix excludes all its possible suffixes.
    """
    if not constraints or not choices or type(budget) is not int or budget < 0:
        raise ValueError("invalid schedule limits")
    horizon = len(constraints[0][1])
    vocab = decoder.realizer.model.config.vocab_size
    if not horizon or any(len(t) != horizon or any(
            v is not None and (type(v) is not int or not 0 <= v < vocab) for v in t)
            for _,t in constraints):
        raise ValueError("expected equal-length target patterns")
    if any(set(x) != set(origin) for x in choices) or any(type(x) is not int for x in origin.values()):
        raise ValueError("expected matching tick coordinates")
    programs = [bind(template,ticks) for ticks in choices]
    costs = [sum(abs(v-origin[k]) for k,v in ticks.items()) for ticks in choices]
    def at(program,t):
        return tuple(replace(e,start=t,stop=t+1) for e in program
                     if e.start <= t and (e.stop is None or t < e.stop))
    def scoped(decisions,base):
        return tuple(e for i,k in enumerate(decisions) for e in at(programs[k],base+i))

    work = dict(expanded=0,layers=0,readouts=0)
    queue = [(0,(),((),)*len(constraints))]
    while queue:
        cost, decisions, histories = heapq.heappop(queue)
        i = len(decisions)
        if i == horizon:
            for (ids,_),history in zip(constraints,histories):
                stream = Stream(decoder,ids)
                if tuple(stream.step(programs[k]) for k in decisions) != history:
                    raise ValueError("schedule witness failed")
            return dict(status="minimum",cost=cost,schedule=[dict(ticks=choices[k]) for k in decisions],
                        traces=histories,search=work)
        if work["expanded"] >= budget:
            return dict(status="unknown",lower_bound=cost,search=work)
        work["expanded"] += 1
        survivors = {k:[] for k in range(len(programs))}
        for (ids,target),history in zip(constraints,histories):
            prefix = torch.cat((ids,ids.new_tensor([history])),dim=1)
            prior = scoped(decisions,ids.size(1)-1)
            edges = list(survivors)
            rows,w = decoder.shared(prefix,[prior+at(programs[k],prefix.size(1)-1) for k in edges])
            for key in ("layers","readouts"):
                work[key] += w[key]
            for k,row in zip(edges,rows):
                token = int(pick(row[0,-1]))
                if target[i] is None or token == target[i]:
                    survivors[k].append(history+(token,))
                else:
                    del survivors[k]
            if not survivors:
                break
        for k,next_histories in survivors.items():
            heapq.heappush(queue,(cost+costs[k],decisions+(k,),tuple(next_histories)))
    return dict(status="infeasible",search=work)


def run(d, query):
    template = []
    for rule in query["edits"]:
        scope = dict(rule.get("scope",{}))
        if "channels" in scope:
            scope["channels"] = tuple(scope["channels"])
        template.append((rule["layer"],rule["path"],tuple(map(tuple,rule["code"])),scope))
    def ids(values):
        if not values or any(type(v) is not int or not 0 <= v < d.realizer.model.config.vocab_size
                             for v in values):
            raise ValueError("invalid prompt")
        return torch.tensor([values])
    if "schedule" in query:
        stream = Stream(d,ids(query["prompt"]))
        trace = []
        for step in query["schedule"]:
            program = None if step is None else bind(template,step["ticks"])
            trace.append(stream.step(program,retroactive=bool(step and step.get("retroactive",False))))
        return dict(tokens=trace)
    constraints = [(ids(q["prompt"]),q["target"]) for q in query["constraints"]]
    if "choices" in query:
        return solve_schedule(d,template,query["choices"],query["origin"],constraints,query["budget"])
    return solve(d,template,query["domains"],query["origin"],constraints,query["budget"])


if __name__ == "__main__":
    from measure_deep import load, prior, CONTRACT
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--model",choices=CONTRACT["models"],required=True)
    parser.add_argument("query",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, tokenizer, identity = load(args.model_dir/args.model.split("/")[-1],args.model)
    d = Decoder(prior.PretrainedAtlas(model,prior.atlas_for(model,"frozen"),identity))
    query = json.loads(args.query.read_text())
    print(json.dumps(dict(model=identity,query=query,result=run(d,query)),sort_keys=True))
