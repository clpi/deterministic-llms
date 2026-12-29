"""Exact two-control inverse query for a pair of prompts.

Control one is an arbitrary joint activation/readout tick. Control two adds a
common, unbounded integer bias to one token, in unreduced q^2 score units. The
same controls apply to both prompts. Later ticks are neutral, so preserving the
guard's first token preserves its entire deterministic continuation.
"""
from dataclasses import dataclass
import numpy as np
from control_path import _int
from control_surface import solve


@dataclass(frozen=True)
class Witness:
    tick: int
    bias: int
    token: int
    guard: int


def synthesize(row,guard,q,focus):
    """Reduce the unbounded first-step problem to the common strip solver."""
    if (_int(q)<=0 or len(row.head.c)!=len(guard.head.c)
            or not 0<=_int(focus)<len(row.head.c)):
        raise ValueError("incompatible bias query")
    # Every unmodified score magnitude is bounded by this expression.
    # Beyond twice the bound plus one all focus comparisons have saturated.
    def bound(r):
        gates = sum(abs(a)+abs(b) for a,b in zip(r.z.tolist(),r.s.tolist()))
        return q*q*(int(np.abs(r.head.c).max())+2*r.head.bound*gates)
    cap = 2*max(bound(row),bound(guard))+1
    orig,protected = row.direct(0,q),guard.direct(0,q)
    def allow(i,seq):
        return seq[0]==protected if i else seq[0]!=orig
    ans = solve((lambda _:row,lambda _:guard),q,focus,cap,1,allow)
    if not ans.count:
        return None
    return Witness(ans.tick,ans.bias,ans.traces[0][0],ans.traces[1][0])
