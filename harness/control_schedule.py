"""Count and synthesize independent per-step controls without enumerating schedules."""
from dataclasses import dataclass
from control_path import compile_path, Index, _int


@dataclass(frozen=True)
class Solution:
    count: int
    distance: int | None
    ticks: tuple | None
    tokens: tuple | None


class Schedule:
    """Compile only demanded prefixes. Certified outgoing intervals form a partition."""
    def __init__(self, source, q, *, max_rows=10000):
        if _int(q)<1 or _int(max_rows)<1:
            raise ValueError("positive scale and budget required")
        self._source = source
        self.q = q
        self._max_rows = max_rows
        self._rows = {}

    @property
    def evaluated(self):
        return len(self._rows)

    def outgoing(self, prefix):
        if prefix not in self._rows:
            if len(self._rows) >= self._max_rows:
                raise OverflowError("schedule row budget exhausted")
            row = self._source(prefix)
            constant = lambda _: row
            cells = compile_path(constant,self.q,1)
            self._rows[prefix] = (cells,Index(constant,self.q,1,cells))
        return self._rows[prefix]

    def trace(self, ticks):
        prefix = ()
        for t in ticks:
            _,index = self.outgoing(prefix)
            prefix += index(t)
        return prefix

    def solve(self, origin, accept, *, guards=(), allow_prefix=lambda prefix: True):
        """Count schedules and minimize L1 distance, then signed lexicographic order.

        accept is a pure predicate on the entire trace. allow_prefix is an
        additional constraint on every nonempty prefix. Each guard keeps its
        reference trace. Only generated tokens influence the next row, so
        equivalent next-token choices share the same optimal suffix.
        """
        origin, guards = tuple(origin), tuple(guards)
        if any(g.q!=self.q for g in guards) or any(abs(_int(t))>self.q for t in origin):
            raise ValueError("incompatible domain")
        targets = [g.trace(origin) for g in guards]
        # For a preserved trace, the guard's prefix at every depth is known.
        restrictions = []
        for i in range(len(origin)):
            frame = []
            for g, target in zip(guards,targets):
                cells,index = g.outgoing(target[:i])
                frame.append((cells,index,target[i]))
            restrictions.append(frame)

        def visit(prefix):
            i = len(prefix)
            if i == len(origin):
                return Solution(1,0,(),prefix) if accept(prefix) else Solution(0,None,None,None)
            cells, index = self.outgoing(prefix)
            cuts = {c.lo for c in cells} | {self.q+1}
            for partition,_,_ in restrictions[i]:
                cuts.update(c.lo for c in partition)
            cuts = sorted(cuts)
            choices = {}
            for lo,right in zip(cuts,cuts[1:]):
                if any(g(lo)[0]!=token for _,g,token in restrictions[i]):
                    continue
                child = prefix+index(lo)
                if not allow_prefix(child):
                    continue
                tick = min(right-1,max(lo,origin[i]))
                cost = (abs(tick-origin[i]),tick)
                count, best = choices.get(child,(0,cost))
                choices[child] = (count+right-lo,min(cost,best))
            count, best = 0,None
            for child,(size,(cost,tick)) in choices.items():
                suffix = visit(child)
                count += size*suffix.count
                if suffix.count:
                    candidate = (cost+suffix.distance,(tick,)+suffix.ticks,suffix.tokens)
                    best = candidate if best is None else min(best,candidate)
            return Solution(count,*(best or (None,None,None)))

        return visit(())
