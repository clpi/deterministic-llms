"""Run the fixed corpus experiment and verify all compiled trajectories."""
from functools import lru_cache
from pathlib import Path
import json
import hashlib
import sys
from time import perf_counter
import numpy as np

import arch
from control_path import Projection, Row, Index, compile_path, direct
from train_control_path import Q, setup, corpus, quantize

R = 1 << 30
STEPS = 3


class Model:
    """Cached feature observations from a fixed architecture and one static PRLM frame."""
    def __init__(self, cfg, params, head):
        self.cfg, self.params = cfg, params
        self.A, self.b = head["A"], head["b"]
        self.s = quantize(head["s"])
        self.head = Projection(quantize(head["W"]),quantize(head["D"]),quantize(head["c"], Q*Q))

    def observe(self, prompt):
        """Materialize each distinct causal feature row once. KV is shared between siblings."""
        if not prompt:
            raise ValueError("nonempty prefix required")
        def compute(prefix):
            if not prefix:
                cache = arch.new_cache(self.cfg)
                for i,t in enumerate(prompt):
                    h = arch.step(self.params,self.cfg,cache,t,i,return_hidden=True)
            else:
                prior = materialize(prefix[:-1])[1]
                # arch.step replaces arrays in the per-layer dictionaries.
                cache = [dict(state) for state in prior]
                h = arch.step(self.params,self.cfg,cache,prefix[-1],len(prompt)+len(prefix)-1,
                              return_hidden=True)
            return Row(quantize(h @ self.A + self.b),self.s,self.head),cache
        materialize = lru_cache(maxsize=None)(compute)
        def source(prefix):
            return materialize(prefix)[0]
        source.stats = materialize.cache_info
        return source


def run(weights):
    data = corpus()
    cfg,p,idx = setup(data)
    with np.load(weights,allow_pickle=False) as trained:
        model = Model(cfg,p,trained)
    prompts = [tuple(idx.get(t,len(idx)) for t in d["prompt"]) for d in data["t1"]]
    vocab = list(idx)+[None]
    observations, paths, indices = [],[],[]
    for i,(item,prompt) in enumerate(zip(data["t1"],prompts)):
        source = model.observe(prompt)
        start = perf_counter()
        cells = compile_path(source,R,STEPS)
        compiled = perf_counter()
        ix = Index(source,R,STEPS,cells)
        checked = perf_counter()
        # Recompute with full neural arithmetic on both sides of every boundary.
        probes = {t for c in cells for t in (c.lo,c.hi)}
        probes.update(range(-R,R+1,R//16))
        for t in sorted(probes):
            if ix(t)!=direct(source,R,STEPS,t):
                raise AssertionError((item["id"],t))
        if i==0:
            ticks = list(range(-R,R+1,R//1024))
            start_direct = perf_counter()
            expected = [direct(source,R,STEPS,t) for t in ticks]
            end_direct = perf_counter()
            observed = [ix(t) for t in ticks]
            end_index = perf_counter()
            if expected!=observed:
                raise AssertionError("dense controls")
            # Breakdown by direction at the same observed prefix.
            timing = dict(queries=len(ticks),compile_s=compiled-start,verify_s=checked-compiled,
                          direct_s=end_direct-start_direct,lookup_s=end_index-end_direct)
        observations.append(dict(id=item["id"],rows=source.stats().currsize,probes=len(probes),
                                 cells=len(cells),compile_s=compiled-start,verify_s=checked-compiled,
                                 first=[vocab[ix(t)[0]] for t in (-R,0,R)],
                                 target=item["reference"][0]))
        paths.append([[c.lo,c.hi,list(c.tokens)] for c in cells])
        indices.append(ix)
        print(i+1,len(cells),round(checked-start,3),file=sys.stderr,flush=True)
    edits = []
    for i,ix in enumerate(indices):
        other = indices[(i+1)%len(indices)]
        goal = lambda tokens: tokens[0]!=ix(0)[0]
        edit = ix.nearest(0,goal,guards=(other,))
        if edit is not None and (not goal(ix(edit)) or other(edit)!=other(0)):
            raise AssertionError("guard violation")
        edits.append(edit)
    return dict(schema="prlm.control-path.results.v1",scale=R,steps=STEPS,
                focus_id=13,numpy=np.__version__,observations=observations,
                first_prompt_timing=timing,guarded_nearest=edits,paths=paths,
                weights_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]),sort_keys=True,separators=(",",":")))
