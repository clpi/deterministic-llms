"""Exact two-control inverse query for a pair of prompts.

Control one is an arbitrary joint activation/readout tick. Control two adds a
common, unbounded integer bias to one token, in unreduced q^2 score units. The
same controls apply to both prompts. Later ticks are neutral, so preserving the
guard's first token preserves its entire deterministic continuation.
"""
from dataclasses import dataclass
import numpy as np
from control_path import Row, Projection, Index, compile_path, _int, _first_loss


@dataclass(frozen=True)
class Witness:
    tick: int
    bias: int
    token: int
    guard: int


def scores(row,q,t):
    h = row.head
    return [int(c)*q*q+sum(max(0,int(z)*q+int(s)*t)*(int(w)*q+int(d)*t)
            for z,s,w,d in zip(row.z,row.s,W,D))
            for c,W,D in zip(h.c,h.W.T,h.D.T)]


def _best(scores,focus,bias):
    return max(range(len(scores)),key=lambda i:scores[i]+(bias if i==focus else 0))


def _nonfocus(row,q,focus):
    h = row.head
    keep = np.arange(len(h.c))!=focus
    if len(h.c)==2:
        return {-q},lambda _:1-focus
    reduced = Row(row.z,row.s,Projection(h.W[:,keep],h.D[:,keep],h.c[keep]))
    source = lambda _:reduced
    cells = compile_path(source,q,1)
    index = Index(source,q,1,cells)
    def lookup(t):
        winner = index(t)[0]
        return winner+int(winner>=focus)
    return {c.lo for c in cells},lookup


def _threshold(row,focus,other,t,q):
    # Smallest integer bias for which focus wins. On a fixed sign regime
    # this is a quadratic. Enforce token order at exact ties.
    h = row.head
    a,b,c = 0,0,(int(h.c[other])-int(h.c[focus]))*q*q+int(other<focus)
    for i,(z,s) in enumerate(zip(row.z.tolist(),row.s.tolist())):
        if z*q+s*t<=0:
            continue
        w = int(h.W[i,other])-int(h.W[i,focus])
        d = int(h.D[i,other])-int(h.D[i,focus])
        a += s*d
        b += (s*w+z*d)*q
        c += z*w*q*q
    return a,b,c


def _nearest_negative(poly,l,r):
    # Search outwards from zero in each half. _first_loss takes a
    # nonnegative left endpoint, so handle negative starts directly.
    a,b,c = poly
    for sign,lo,hi in ((1,max(l,0),r),(-1,max(-r,0),-l)):
        if lo>hi:
            continue
        if (a*lo+sign*b)*lo+c<0:
            yield sign*lo
        else:
            start = _first_loss(a,sign*b,c,lo,hi)
            if start<=hi:
                yield sign*start


def synthesize(row,guard,q,focus):
    """Minimize |tick|, then |bias|, then signed tick, then signed bias."""
    if (_int(q)<=0 or len(row.head.c)!=len(guard.head.c)
            or not 0<=_int(focus)<len(row.head.c)):
        raise ValueError("incompatible bias query")
    orig,protected = row.direct(0,q),guard.direct(0,q)
    left,x = _nonfocus(row,q,focus)
    right,y = _nonfocus(guard,q,focus)
    cuts = left|right|{q+1}
    for current in (row,guard):
        for z,s in zip(current.z.tolist(),current.s.tolist()):
            if s:
                # Isolate exact zeros so the left-end branch is valid.
                floor = (-z*q)//s
                cuts.update(t for t in (floor,floor+1) if -q<t<=q)
    best = None
    cuts = sorted(cuts)
    for lo,stop in zip(cuts,cuts[1:]):
        u,v = x(lo),y(lo)
        if protected!=focus and v!=protected:
            continue
        f,g = _threshold(row,focus,u,lo,q),_threshold(guard,focus,v,lo,q)
        for win in (focus,u):
            if win==orig:
                continue
            lower,upper = [],[]
            for token,poly in ((win,f),(protected,g)):
                (lower if token==focus else upper).append(poly)
            if lower and upper:
                diff = tuple(a-b for a,b in zip(lower[0],upper[0]))
                ticks = _nearest_negative(diff,lo,stop-1)
            else:
                ticks = (max(lo,min(0,stop-1)),)
            for t in ticks:
                low = max(((a*t+b)*t+c for a,b,c in lower),default=None)
                high = min(((a*t+b)*t+c-1 for a,b,c in upper),default=None)
                bias = max(0,low) if low is not None else 0
                if high is not None:
                    bias = min(high,bias)
                key = (abs(t),abs(bias),t,bias,win)
                if best is None or key<best:
                    best = key
    if best is None:
        return None
    _,_,t,bias,win = best
    if (_best(scores(row,q,t),focus,bias)!=win
            or _best(scores(guard,q,t),focus,bias)!=protected):
        raise AssertionError("direct replay disagrees with bias inversion")
    return Witness(t,bias,win,protected)
