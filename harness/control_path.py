"""Exact autoregressive decision intervals for a coupled activation/readout path.

The control u=t/q, q>0, is held across a generated continuation. Each prefix
may have its own row. Integer row semantics (scores scaled by q^2):

   q^2 c + sum_i relu(q z_i + t s_i) (q W_i + t D_i)

Each coordinate can be a line through an arbitrary parameter vector. All
predicates use unbounded integers. Array dots only run in int64 after a
conservative check including each intermediate sum.
"""
from bisect import bisect_right
from dataclasses import dataclass
from math import gcd
import numpy as np


def _int(v):
    if type(v) is not int:
        raise ValueError("exact integer required")
    return v


def _array(x, ndim):
    a = np.asarray(x)
    if a.ndim != ndim or a.dtype.kind not in "iu" or not a.size:
        raise ValueError("nonempty integral tensor required")
    if int(a.min()) < -(2**62) or int(a.max()) >= 2**62:
        raise ValueError("coefficient exceeds signed input limit")
    return np.frombuffer(a.astype('<i8').tobytes(), dtype='<i8').reshape(a.shape)


class Projection:
    """Immutable shared readout for all observed prefixes."""
    __slots__ = ("W", "D", "c", "bound")

    def __setattr__(self, k, v):
        if hasattr(self, k):
            raise AttributeError("frozen projection")
        object.__setattr__(self, k, v)

    def __init__(self, W, D, c):
        self.W, self.D, self.c = _array(W,2), _array(D,2), _array(c,1)
        if self.W.shape != self.D.shape or self.W.shape[1] != len(self.c) or len(self.c) < 2:
            raise ValueError("projection shape mismatch")
        self.bound = max(int(np.abs(self.W).max()), int(np.abs(self.D).max()), 1)


@dataclass(frozen=True, eq=False)
class Row:
    z: object
    s: object
    head: Projection

    def __post_init__(self):
        object.__setattr__(self, "z", _array(self.z,1))
        object.__setattr__(self, "s", _array(self.s,1))
        if self.z.shape != self.s.shape or len(self.z) != self.head.W.shape[0]:
            raise ValueError("gate shape mismatch")
        # Bounds cover signed masked sums, the cross term and the verifier's
        # extrapolations at -1, 0, +1. Tick products are always Python ints.
        bound = sum(abs(int(z))+abs(int(s)) for z,s in zip(self.z,self.s))
        if 2*bound*self.head.bound + int(np.abs(self.head.c).max()) >= 2**60:
            raise ValueError("unsafe coefficient dot product")

    def direct(self, t, q):
        """Pointwise neural evaluation, independent of the polynomial sweep."""
        if _int(q) <= 0 or abs(_int(t)) > q:
            raise ValueError("control outside [-q,q]")
        scale = gcd(t,q)
        t, q = t//scale, q//scale
        gate = [max(0,int(z)*q+int(s)*t) for z,s in zip(self.z,self.s)]
        h = self.head
        bound = sum(gate)*h.bound*(q+abs(t)) + int(np.abs(h.c).max())*q*q
        if bound < 2**62 and q < 2**31:
            a = np.array(gate,dtype=np.int64)
            scores = (a @ h.W)*q + (a @ h.D)*t + h.c*(q*q)
        else:
            a = np.array(gate,dtype=object)
            scores = (a @ h.W)*q + (a @ h.D)*t + h.c.astype(object)*(q*q)
        return int(np.argmax(scores))


def _first_loss(a,b,c,lo,hi):
    """First integer where a*x^2+b*x+c < 0, given a nonnegative left end."""
    def val(x):
        return (a*x+b)*x+c
    # For convex gaps inspect the nearest integer minimum, including interior
    # dips with two winning endpoints. Concavity needs only the right endpoint.
    stop = min(hi,max(lo,(a-b)//(2*a))) if a>0 else hi
    if val(stop) >= 0:
        return hi+1
    while stop-lo > 1:
        mid = (lo+stop)//2
        if val(mid) < 0:
            stop = mid
        else:
            lo = mid
    return stop


def _regions(row, q, lo, hi):
    cuts = {lo,hi+1}
    for intercept,slope in zip(row.z.tolist(),row.s.tolist()):
        if slope:
            # First tick on the other side of the strict-positive predicate.
            cut = (-intercept*q)//slope+1 if slope>0 else -(intercept*q//slope)
            if lo < cut <= hi:
                cuts.add(cut)
    seq = sorted(cuts)
    for left,right in zip(seq,seq[1:]):
        live = np.array([int(z)*q+int(s)*left>0 for z,s in zip(row.z,row.s)])
        x, y, h = row.z*live,row.s*live,row.head
        A, B, C = y @ h.D, x @ h.D + y @ h.W, x @ h.W + h.c
        polys = [(a,b*q,c*q*q) for a,b,c in zip(A.tolist(),B.tolist(),C.tolist())]
        while left < right:
            win = max(range(len(polys)), key=lambda i: (polys[i][0]*left+polys[i][1])*left+polys[i][2])
            a,b,c = polys[win]
            end = right-1
            for j,(u,v,w) in enumerate(polys):
                if j != win:
                    end = _first_loss(a-u,b-v,c-w-int(j<win),left,end)-1
                if end == left:
                    break
            yield left,end,win
            left = end+1


@dataclass(frozen=True)
class Cell:
    lo: int
    hi: int
    tokens: tuple


def _merge(cells):
    out = []
    for item in cells:
        if out and out[-1].hi+1 == item.lo and out[-1].tokens == item.tokens:
            out[-1] = Cell(out[-1].lo,item.hi,item.tokens)
        else:
            out.append(item)
    return tuple(out)


def compile_path(source, q, steps, *, limit=100000):
    """source(generated_prefix) must be pure. Refuse partial coverage on exhaustion."""
    if _int(q)<=0 or _int(steps)<0 or _int(limit)<1:
        raise ValueError("invalid path domain")
    cells = (Cell(-q,q,()),)
    for _ in range(steps):
        out = []
        for cell in cells:
            row = source(cell.tokens)
            for lo,hi,w in _regions(row,q,cell.lo,cell.hi):
                if len(out) >= limit:
                    raise OverflowError("partition budget exhausted")
                out.append(Cell(lo,hi,cell.tokens+(w,)))
        cells = _merge(out)
    return cells


def direct(source,q,steps,t):
    tokens = ()
    for _ in range(steps):
        tokens += (source(tokens).direct(t,q),)
    return tokens


class Index:
    """Check a candidate partition against the supplied model before lookup."""
    def __init__(self,source,q,steps,cells):
        from check_control_path import verify
        cells = tuple(cells)
        verify(source,q,steps,cells)
        self._cells = cells
        self._q = q
        self._starts = tuple(c.lo for c in cells)

    def __call__(self,t):
        if abs(_int(t))>self._q:
            raise ValueError("tick outside checked range")
        return self._cells[bisect_right(self._starts,t)-1].tokens

    def nearest(self, origin, predicate, *, guards=()):
        """Closest edit satisfying predicate and preserving every guarded trace.

        Returns None only after checking the full common refinement. The lower
        tick wins at equal distance. Guards may be different prompts or models.
        """
        guards = tuple(guards)
        expected = [g(origin) for g in guards]
        if any(g._q!=self._q for g in guards):
            raise ValueError("different parameter scales")
        self(origin)
        cuts = sorted(set(self._starts).union(*(g._starts for g in guards), {self._q+1}))
        best = None
        for l,r in zip(cuts,cuts[1:]):
            if predicate(self(l)) and all(g(l)==e for g,e in zip(guards,expected)):
                t = max(l,min(r-1,origin))
                best = min(best,(abs(t-origin),t)) if best else (abs(t-origin),t)
        return None if best is None else best[1]
