"""Exact counting on a two-dimensional integer control domain.

A strip has inclusive tick bounds and lower-inclusive/upper-exclusive quadratic
bounds on a shared focus-token bias. Split strips at activation changes,
nonfocus winner transitions and intersections of their bias boundaries.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from control_path import Projection, Row, Index, compile_path, _int, _first_loss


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


def _value(poly,t):
    a,b,c = poly
    return (a*t+b)*t+c


def _difference(a,b):
    return tuple(x-y for x,y in zip(a,b))


def _cuts(poly,l,r):
    """All sign transitions, assigning zero to the nonnegative side."""
    while l<=r:
        a,b,c = poly
        if _value(poly,l)<0:
            # On integers, -p-1 >= 0 iff p < 0.
            a,b,c = -a,-b,-c-1
        l = _first_loss(a,b,c,l,r)
        if l<=r:
            yield l


@dataclass(frozen=True)
class Strip:
    lo: int
    hi: int
    bottom: tuple
    top: tuple

    def count(self):
        a,b,c = _difference(self.top,self.bottom)
        n = self.hi-self.lo+1
        squares = lambda k:k*(k+1)*(2*k+1)//6
        return a*(squares(self.hi)-squares(self.lo-1))+b*(self.lo+self.hi)*n//2+c*n

    def nearest(self):
        t = min(self.hi,max(self.lo,0))
        bias = min(_value(self.top,t)-1,max(_value(self.bottom,t),0))
        return abs(t),abs(bias),t,bias

    def divide(self,threshold):
        # Cases for threshold < bottom and threshold >= top, otherwise
        # produce disjoint children. Empty zero-width ticks carry no points.
        cuts = {self.lo,self.hi+1}
        for edge in (self.bottom,self.top):
            cuts.update(_cuts(_difference(threshold,edge),self.lo,self.hi))
        cuts = sorted(cuts)
        for l,stop in zip(cuts,cuts[1:]):
            low = _value(self.bottom,l)
            high = _value(self.top,l)
            mid = _value(threshold,l)
            if mid<low:
                yield True,Strip(l,stop-1,self.bottom,self.top)
            elif mid>=high:
                yield False,Strip(l,stop-1,self.bottom,self.top)
            else:
                # Equality to the lower edge must not produce an empty strip
                # at a tick where nearest() might later select a witness.
                gap = _difference(threshold,self.bottom)
                strict = (gap[0],gap[1],gap[2]-1)
                inner = [l,*_cuts(strict,l,stop-1),stop]
                for a,b in zip(inner,inner[1:]):
                    if _value(strict,a)>=0:
                        yield False,Strip(a,b-1,self.bottom,threshold)
                yield True,Strip(l,stop-1,threshold,self.top)


@dataclass(frozen=True)
class Answer:
    count: int
    tick: int | None
    bias: int | None
    traces: tuple | None


def solve(sources,q,focus,bias_limit,steps,allow,*,budget=100000):
    """Conjoin prefix predicates on multiple prompts using a single (tick,bias).

    allow(prompt_index, generated_prefix) must hold at every nonempty prefix.
    Optimize |tick|, |bias|, tick, bias in that order. A budget failure raises.
    """
    sources = tuple(sources)
    if (not sources or _int(q)<1 or _int(steps)<1 or _int(bias_limit)<0
            or _int(focus)<0 or _int(budget)<1):
        raise ValueError("invalid control surface")
    @lru_cache(maxsize=None)
    def pieces(i,prefix):
        row = sources[i](prefix)
        if focus>=len(row.head.c):
            raise ValueError("invalid focus ID")
        cuts,other = _nonfocus(row,q,focus)
        cuts.add(q+1)
        for z,s in zip(row.z.tolist(),row.s.tolist()):
            if s:
                floor = (-z*q)//s
                cuts.update(t for t in (floor,floor+1) if -q<t<=q)
        cuts = sorted(cuts)
        return tuple((l,r-1,other(l),_threshold(row,focus,other(l),l,q))
                     for l,r in zip(cuts,cuts[1:]))

    stack = [(Strip(-q,q,(0,0,-bias_limit),(0,0,bias_limit+1)),(),())]
    count, best = 0,None
    while stack:
        budget -= 1
        if budget<0:
            raise OverflowError("control surface budget exhausted")
        strip, traces, prefix = stack.pop()
        i = len(traces)
        if i==len(sources):
            count += strip.count()
            key = (*strip.nearest(),traces)
            best = min(best,key) if best else key
            continue
        for l,r,other,threshold in pieces(i,prefix):
            l,r = max(l,strip.lo),min(r,strip.hi)
            if l>r:
                continue
            for takes,child in Strip(l,r,strip.bottom,strip.top).divide(threshold):
                seq = prefix+(focus if takes else other,)
                if allow(i,seq):
                    stack.append((child,traces+(seq,),()) if len(seq)==steps else (child,traces,seq))
    if not count:
        return Answer(0,None,None,None)
    _,_,t,bias,traces = best
    for source,trace in zip(sources,traces):
        for k,target in enumerate(trace):
            if _best(scores(source(trace[:k]),q,t),focus,bias)!=target:
                raise AssertionError("control surface witness failed direct replay")
    return Answer(count,t,bias,traces)
