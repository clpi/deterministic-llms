"""Independent coverage checker. No use of compiler splits, coefficients or root search."""


def _positive_on_piece(row, q, l, r, chosen):
    if not 0 <= chosen < len(row.head.c):
        raise ValueError("candidate out of range")
    # Establish an affine activation on the whole interval by checking
    # endpoint signs. An endpoint at zero can belong to either adjacent piece.
    z, s = row.z.copy(), row.s.copy()
    for i,(a,b) in enumerate(zip(z.tolist(),s.tolist())):
        start, end = a*q+b*l, a*q+b*r
        if max(start,end)<=0:
            z[i],s[i] = 0,0
        elif min(start,end)<0:
            raise ValueError("unresolved activation crossing")
    h = row.head
    # Interpolate twice the score from three *extrapolated* samples keeping
    # the established branch. Unlike the producer, form no cross products.
    def sample(x):
        return ((z+s*x) @ (h.W+h.D*x) + h.c).tolist()
    minus, zero, plus = sample(-1), sample(0), sample(1)
    for j in range(len(zero)):
        if j == chosen:
            continue
        L,M,R = (v[chosen]-v[j] for v in (minus,zero,plus))
        a,b,c = L+R-2*M,(R-L)*q,2*(M*q*q-int(j<chosen))
        def gap(t):
            return a*t*t+b*t+c
        if min(gap(l),gap(r))<0:
            raise ValueError("endpoint violates winner")
        if a>0:
            floor = -b//(2*a)
            for t in (floor,floor+1):
                if l<t<r and gap(t)<0:
                    raise ValueError("interior violates winner")


def verify(source,q,steps,cells):
    """A proof by finite interval cover and induction along the claimed prefixes."""
    if type(q) is not int or q<=0 or type(steps) is not int or steps<0:
        raise ValueError("invalid domain")
    pos, previous = -q,None
    for cell in cells:
        if (type(cell.lo) is not int or type(cell.hi) is not int or cell.lo!=pos
                or not pos<=cell.hi<=q or type(cell.tokens) is not tuple
                or len(cell.tokens)!=steps or cell.tokens==previous
                or any(type(v) is not int for v in cell.tokens)):
            raise ValueError("noncanonical or incomplete coverage")
        for i,token in enumerate(cell.tokens):
            row = source(cell.tokens[:i])
            # Overpartition around floor of every rational zero, independently
            # of slope orientation. The sign check above is the authority.
            cuts = {pos,cell.hi+1}
            for a,b in zip(row.z.tolist(),row.s.tolist()):
                if b:
                    split = (-a*q)//b+1
                    if pos<split<=cell.hi:
                        cuts.add(split)
            cuts = sorted(cuts)
            for l,r in zip(cuts,cuts[1:]):
                _positive_on_piece(row,q,l,r-1,token)
        pos,previous = cell.hi+1,cell.tokens
    if pos!=q+1:
        raise ValueError("missing final interval")
    return True
