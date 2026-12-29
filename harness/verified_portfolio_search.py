"""Finite, deterministic best-first language search with independent hard verifier.

A prefix probability is an upper bound on every completed descendant. Search
returns the highest-probability verifier-accepted candidate in the declared
finite language, or explicit incomplete/unsat status. The verifier is caller
supplied; its truth or completeness is not established by the search.
"""
import heapq
import math
import numpy as np

def search(language,predict,verify,*,max_nodes,max_checks):
    if type(max_nodes) is not int or type(max_checks) is not int or min(max_nodes,max_checks)<1:
        raise ValueError("invalid budgets")
    language=tuple(sorted(set(language)))
    if not language or any(type(s) is not tuple or not s or any(type(t) is not int or t<0 for t in s) for s in language):
        raise ValueError("finite nonempty token language required")
    children={};terminal=set(language)
    for s in language:
        for i,t in enumerate(s):children.setdefault(s[:i],set()).add(t)
    frontier=[(0.,())];checks=[];expanded=0
    while frontier:
        cost,prefix=heapq.heappop(frontier)
        if prefix in terminal:
            if len(checks)>=max_checks:return {"status":"incomplete","reason":"oracle budget","checks":checks,"expanded":expanded}
            verdict=verify(prefix)
            if type(verdict) is not bool:raise ValueError("oracle must return Boolean")
            checks.append({"tokens":list(prefix),"nll":cost,"passed":verdict})
            if verdict:return {"status":"accepted","tokens":list(prefix),"nll":cost,"checks":checks,"expanded":expanded}
        if prefix not in children:continue
        if expanded>=max_nodes:return {"status":"incomplete","reason":"node budget","checks":checks,"expanded":expanded}
        p=np.asarray(predict(prefix),dtype=np.float64)
        if p.ndim!=1 or not np.isfinite(p).all() or (p<0).any() or abs(p.sum()-1.)>1e-9:
            raise ValueError("invalid predictive distribution")
        expanded+=1
        for t in sorted(children[prefix]):
            if t>=len(p):raise ValueError("language outside vocabulary")
            v=float(p[t]);heapq.heappush(frontier,(cost-math.log(v) if v>0 else math.inf,prefix+(t,)))
    return {"status":"exhausted","checks":checks,"expanded":expanded}
