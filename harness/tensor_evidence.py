"""Exact product-state evidence filtering with independently evolving axes.

A transition along axis a is (1-r_a) I + r_a 1 pi_a^T. Applying their
Kronecker product requires one log-domain marginalization per axis, never
a square transition matrix. Arbitrary correlations survive conditioning.
"""
import math
import numpy as np
from state_portfolio import logsumexp

def logsum_axis(x,axis):
    m=x.max(axis=axis,keepdims=True)
    return m+np.log(np.exp(x-m).sum(axis=axis,keepdims=True))

class TensorEvidence:
    def __init__(self,prior,shares):
        p=np.asarray(prior,dtype=float);shares=tuple(float(x) for x in shares)
        if p.ndim==0 or any(d==0 for d in p.shape) or len(shares)!=p.ndim or not np.isfinite(p).all() or np.any(p<=0) or any(not 0<=s<1 for s in shares):raise ValueError("invalid product state")
        p=p/p.sum();self.logweight=np.log(p);self.initial=self.logweight.copy();self.shares=shares
        self.axis_priors=[]
        for a in range(p.ndim):
            other=tuple(i for i in range(p.ndim) if i!=a)
            self.axis_priors.append(np.log(p.sum(axis=other,keepdims=True)))
        self.loss=0.;self.leaf_loss=np.zeros_like(p);self.steps=0
        self.window_initial=self.logweight.copy()
    @property
    def weights(self):return np.exp(self.logweight)
    def reset_accounting(self):
        self.loss=0.;self.leaf_loss.fill(0.);self.steps=0;self.window_initial=self.logweight.copy()
    def reveal(self,likelihood):
        L=np.asarray(likelihood,dtype=float)
        if L.shape!=self.logweight.shape or np.any(L<=0) or not np.isfinite(L).all():raise ValueError("invalid emission")
        l=np.log(L);z=logsumexp(self.logweight+l);post=self.logweight+l-z
        for axis,r in enumerate(self.shares):
            if r:post=np.logaddexp(post+math.log1p(-r),logsum_axis(post,axis)+self.axis_priors[axis]+math.log(r))
        self.logweight=post-logsumexp(post);self.loss-=z;self.leaf_loss-=l;self.steps+=1
        return -z
    def bound(self):
        # At least the path that never resets any axis.
        return -self.window_initial-max(0,self.steps-1)*sum(math.log1p(-r) for r in self.shares)
    def check(self):
        return bool(np.all(self.loss<=self.leaf_loss+self.bound()+1e-8))

def axis_mixture_loss(likelihood,prior,shares,start=64):
    e=TensorEvidence(prior,shares)
    for j,L in enumerate(likelihood,1):
        if j==start:e.reset_accounting()
        e.reveal(L)
    if not e.check():raise ArithmeticError("product regret bound")
    return e.loss
