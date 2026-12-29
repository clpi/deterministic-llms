"""Anytime argmax certificate for normalized conditional computation worlds.

Unknown worlds have nonnegative probabilities totaling their posterior mass.
This bounds every possible completion, regardless of its activation program.
The oracle is invoked lazily in deterministic descending-mass order.
"""
import numpy as np

def decide(weights,realize,vocab):
    w=np.asarray(weights,dtype=np.float64)
    if w.ndim!=1 or not len(w) or np.any(w<0) or not np.isfinite(w).all() or not np.isclose(w.sum(),1.,rtol=0,atol=1e-12) or type(vocab) is not int or vocab<2:raise ValueError("invalid world mass")
    w=w/w.sum()
    order=sorted(range(len(w)),key=lambda i:(-w[i],i))
    partial=np.zeros(vocab);evaluated=[]
    for j,i in enumerate(order):
        if w[i]==0:break
        p=np.asarray(realize(i),dtype=np.float64)
        if p.shape!=(vocab,) or np.any(p<0) or not np.isfinite(p).all() or abs(p.sum()-1)>1e-10:raise ValueError("invalid conditional world")
        partial+=w[i]*p;evaluated.append(i)
        remaining=float(sum(w[k] for k in order[j+1:]))
        top=int(partial.argmax());second=float(np.max(np.concatenate((partial[:top],partial[top+1:]))))
        # Roundoff safety margin; this is a numerical certificate, not an
        # IEEE interval arithmetic proof.
        margin=float(partial[top]-second)
        if remaining==0 or margin>remaining+1e-12:
            return dict(token=top,evaluated=evaluated,remaining_mass=remaining,margin=margin,probability_lower=float(partial[top]),probability_upper=min(1.,float(partial[top])+remaining))
    raise ArithmeticError("empty probability")
