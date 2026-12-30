"""Causal residual evidence on top of an unmodified rank-four adapter.

A past token is a candidate only after it has been observed. Its retrieval
key is the residual trajectory immediately BEFORE that observation.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


def protect(scores, ids, shift):
    """Stay inside the baseline winner's region along a logit ray.

    The last column can represent the highest-scoring unmodified token.
    Missing candidates have score -inf. Tie breaking favors the lowest ID.
    """
    best = scores.amax(-1, keepdim=True)
    winning = torch.where(scores == best, ids, torch.iinfo(ids.dtype).max).amin(-1, keepdim=True)
    pivot = torch.where((ids == winning) & (scores == best), shift, 0.).sum(-1, keepdim=True)
    rise = shift - pivot
    gap = best - scores
    # Reserve a small interior margin when a constraint would bind.
    limit = torch.where(rise > 0, (gap - 1e-7).clamp_min(0) / rise, torch.inf)
    return shift * limit.amin(-1, keepdim=True).clamp_max(1.)


@dataclass
class Prefix:
    ids: torch.Tensor
    old: torch.Tensor
    gram: torch.Tensor

    def __post_init__(self):
        b, n = self.ids.shape
        if n == 0 or self.old.shape != (b,n,n) or self.gram.shape != (b,3,n,n):
            raise ValueError("invalid history shape")
        t = torch.arange(n)
        self.past = (t[:, None] >= t).expand(b, n, n)
        same = self.ids[:, :, None] == self.ids[:, None, :]
        # Map each occurrence to the FIRST occurrence, independent of the future.
        first = same.int().argmax(-1)
        self.index = first[:,None,:].expand_as(self.old)
        self.valid = self.past & (first[:,None,:] == t)
        self.link = self.past & (t > 0)
        self.lag = (t[:,None]-t).clamp_min(0).float()

    def pool(self, v, reduce="sum", rows=slice(None)):
        src = v.expand_as(self.old[:,rows]).masked_fill(~self.past[:,rows], 0.)
        return torch.zeros_like(src).scatter_reduce_(2, self.index[:,rows], src, reduce=reduce)

    def similarities(self, level, rows=slice(None)):
        # Query at t, keys at j-1 for observed token x[j], 1 <= j <= t.
        return F.pad(self.gram[:,level,rows,:-1], (1,0)).masked_fill(~self.link[:,rows], 0.)

    def design(self, deep=True, feedback=False, last=False):
        take = slice(-1, None) if last else slice(None)
        def pool(v, reduce="sum"):
            return self.pool(v, reduce, take)
        count = pool(torch.ones_like(self.old[:,take]))
        recent = pool((-self.lag[take]/12).exp(), "amax")
        surprise = F.pad(-self.old.diagonal(offset=1, dim1=1, dim2=2), (1,0))
        past_loss = pool(surprise[:,None,:].clamp(0,15), "amax") / 5
        f = [torch.ones_like(count), count.log1p(), recent, past_loss,
             (-self.old[:,take]/5).clamp(0,4), recent * past_loss]
        match = self.link[:,take]
        for d in range(1,5):
            if d >= self.ids.shape[1]:
                f.append(torch.zeros_like(count))
                continue
            left = F.pad(self.ids, (d-1,0), value=-1)[:, :self.ids.size(1)]
            right = F.pad(self.ids, (d,0), value=-2)[:, :self.ids.size(1)]
            match = match & (left[:,take,None] == right[:,None,:])
            f.append(pool(match.float(), "amax"))
        kernels = []
        if deep:
            links = self.link[:,take]
            size = links.sum(-1, keepdim=True).clamp_min(1)
            for level in range(3):
                s = self.similarities(level, take)
                centered = (s - s.sum(-1, keepdim=True)/size).masked_fill(~links, 0.)
                z = centered / ((centered.square().sum(-1, keepdim=True)/size + 1e-4).sqrt())
                focus = (2*z).masked_fill(~links, -1e5).softmax(-1) * links
                if feedback:
                    kernels.append(focus)
                peak = pool(z, "amax")
                f.extend([peak, pool(focus), peak * past_loss])
        base = torch.stack(f, -1).masked_fill(~self.valid[:,take,:,None], 0.)
        if not feedback:
            return base
        # Prediction k can be scored only after observing token k+1.
        # Keep a column only from its first occurrence onward. There is no
        # requirement to save the full vocabulary distribution at old positions.
        prob = self.old.masked_fill(~self.valid, -torch.inf).exp()
        hit = self.valid & (self.ids.roll(-1,1)[:,:,None] == self.ids[:,None,:])
        delta = F.pad((hit.to(prob)-prob)[:,:-1], (0,0,1,0))
        variance = F.pad((prob * (1-prob))[:,:-1], (0,0,1,0))
        total = delta.cumsum(1)[:,take]
        scale = (1+variance.cumsum(1)[:,take]).sqrt()
        extra = [total/scale, torch.asinh(total), scale.log()]
        same = (self.ids[:,take,None] == F.pad(self.ids[:,:-1], (1,0), value=-1)[:,None,:])
        routes = [(same & self.link[:,take]).to(prob)] + [w.to(prob) for w in kernels]
        for weight in routes:
            residual = weight @ delta
            noise = (weight.square() @ variance + .01).sqrt()
            extra.extend([residual, torch.asinh(residual/noise)])
        return torch.cat((base, torch.stack(extra, -1)), -1)

    def tilted(self, shift):
        """Log probability ratios on distinct candidates and on their complement."""
        if shift.shape != self.old.shape:
            raise ValueError("wrong shift shape")
        before = self.old.double().masked_fill(~self.valid, -torch.inf)
        outside = (1 - before.exp().sum(-1)).clamp_min(0).log()
        normal = torch.logaddexp(outside, (before + shift).logsumexp(-1))
        return shift - normal[...,None], -normal

    def protected(self, shift, other, index):
        scores = torch.cat([self.old.masked_fill(~self.valid, -torch.inf),
                            other[...,None]], -1).double()
        ids = torch.cat([self.ids[:,None,:].expand_as(self.old), index[...,None]], -1)
        return self.tilted(protect(scores, ids, F.pad(shift, (0,1)))[...,:-1])

    def cache(self, neural, scale, alpha):
        """Interpolate a recency or last-layer neural cache, pooling duplicates."""
        if not 0 <= alpha < 1:
            raise ValueError("invalid cache mixture")
        affinity = self.similarities(2) * scale if neural else -self.lag * scale
        weights = affinity.masked_fill(~self.link, -1e5).softmax(-1) * self.link
        mass = self.pool(weights)
        base = torch.where(self.link.any(-1), math.log1p(-alpha), 0.).double()
        ratios = torch.logaddexp(base[...,None], (alpha*mass.double()).log() - self.old)
        return ratios, base

    def observed(self, ratios, target):
        inside, outside = ratios
        which = self.valid & (self.ids[:,None,:] == target[:,:,None])
        return torch.where(which.any(-1), inside.masked_fill(~which, 0.).sum(-1), outside)

    def blend(self, alternatives, prior):
        """Bayesian prediction using only already-observed continuations."""
        if len(alternatives) != len(prior) or any(p <= 0 for p in prior) or not math.isclose(sum(prior),1):
            raise ValueError("invalid prior")
        gains = torch.stack([self.observed(pair, self.ids.roll(-1,1)) for pair in alternatives], -1)
        previous = F.pad(gains[:, :-1].cumsum(1), (0,0,1,0))
        logw = (previous + gains.new_tensor(prior).log()).log_softmax(-1)
        inside = torch.stack([a for a,_ in alternatives], -1)
        outside = torch.stack([b for _,b in alternatives], -1)
        return ((logw[:,:,None,:]+inside).logsumexp(-1), (logw+outside).logsumexp(-1))


def calibrate(prefix, target, design, ridge=2., start=0):
    """Convex conditional maximum likelihood, with one untouched outside bin."""
    if ridge <= 0:
        raise ValueError("positive regularization required")
    valid = prefix.valid.clone()
    valid[:,:start] = False
    x = design[valid].double()
    group = valid.flatten(0,1).nonzero()[:,0]
    labels = (prefix.ids[:,None,:] == target[:,:,None])[valid]
    n = target.numel()
    truth = x[labels].sum(0)
    mass = prefix.old[valid].double().exp()
    tail = (1 - x.new_zeros(n).index_add_(0, group, mass)).clamp_min(0)
    theta = x.new_zeros(x.size(1), requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=60, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad(set_to_none=True)
        partition = tail.index_add(0, group, mass * (x @ theta).exp())
        val = partition.log().sum() - truth @ theta + .5 * ridge * theta.square().sum()
        val.backward()
        return val

    opt.step(objective)
    if not torch.isfinite(theta).all():
        raise ValueError("nonfinite fit")
    return theta.detach()
