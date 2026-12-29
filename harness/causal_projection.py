"""Bounded kernel residual projection, a causal analytic readout factor.

The only fitted state is an immutable observed sequence of feature/target
pairs, and a small Gram system. No pretrained parameters or dense learned
weight matrices are optimized. The squared residual objective is a surrogate
for local logit calibration, not the global language-model likelihood.
"""
import numpy as np


class KernelProjection:
    def __init__(self,*,ridge=.5,bandwidth=4.,capacity=64):
        if not np.isfinite(ridge) or ridge<=0 or not np.isfinite(bandwidth) or bandwidth<=0 or type(capacity) is not int or capacity<1:
            raise ValueError("invalid projection contract")
        self.ridge,self.bandwidth,self.capacity=ridge,bandwidth,capacity
        self.x=[];self.p=[];self.y=[];self.s=[]
        self.L=np.empty((0,0),dtype=np.float64)

    @staticmethod
    def unit(h):
        h=np.asarray(h,dtype=np.float64)
        if h.ndim!=1 or not np.isfinite(h).all():raise ValueError("invalid feature")
        n=np.linalg.norm(h)
        if n<=0:raise ValueError("zero feature")
        return h/n

    def kernel(self,x,y):
        return np.exp(self.bandwidth*(np.clip(x@y,-1.,1.)-1.))

    def _rebuild(self):
        if not self.x:self.L=np.empty((0,0));return
        x=np.stack(self.x)
        K=np.exp(self.bandwidth*(np.clip(x@x.T,-1.,1.)-1.))
        self.L=np.linalg.cholesky(K+self.ridge*np.eye(len(x)))

    def reveal(self,h,p,target):
        x=self.unit(h)
        p=np.asarray(p,dtype=np.float64)
        if (p.ndim!=1 or not np.isfinite(p).all() or (p<=0).any() or abs(p.sum()-1.)>1e-9
            or type(target) is not int or not 0<=target<len(p)
            or (self.p and p.shape!=self.p[0].shape) or (self.x and x.shape!=self.x[0].shape)):
            raise ValueError("invalid observation")
        if len(self.x)==self.capacity:
            self.x.pop(0);self.p.pop(0);self.y.pop(0);self.s.pop(0)
            self._rebuild()
        if self.x:
            k=self.kernel(np.stack(self.x),x)
            v=np.linalg.solve(self.L,k)
            pivot=1.+self.ridge-v@v
            if pivot<=0:raise ArithmeticError("nonpositive Schur complement")
            L=np.zeros((len(v)+1,len(v)+1))
            L[:-1,:-1]=self.L;L[-1,:-1]=v;L[-1,-1]=np.sqrt(pivot);self.L=L
        else:self.L=np.array([[np.sqrt(1.+self.ridge)]])
        self.x.append(x);self.p.append(p.copy());self.y.append(target)
        # Surprisal-weighted, bounded residual target. Only past realized labels.
        self.s.append(min(8.,-float(np.log(p[target]))))

    def correction(self,h,vocab):
        if not self.x:return np.zeros(vocab,dtype=np.float64)
        x=self.unit(h)
        if vocab!=len(self.p[0]) or x.shape!=self.x[0].shape:raise ValueError("query domain mismatch")
        k=self.kernel(np.stack(self.x),x)
        coefficients=np.linalg.solve(self.L.T,np.linalg.solve(self.L,k))
        a=coefficients*np.array(self.s)
        # R = diag(s) (one_hot(y) - p). Do not create a one-hot matrix.
        return np.bincount(self.y,weights=a,minlength=vocab)-a@np.stack(self.p)

    def distributions(self,h,p,gains=(.25,1.,2.)):
        p=np.asarray(p,dtype=np.float64)
        if p.ndim!=1 or (p<=0).any() or not np.isfinite(p).all() or abs(p.sum()-1.)>1e-9:raise ValueError("invalid query distribution")
        d=self.correction(h,len(p))
        q=[]
        for g in gains:
            if not np.isfinite(g) or g<0:raise ValueError("invalid gain")
            v=p*np.exp(np.clip(g*d,-6.,6.));q.append(v/v.sum())
        return np.stack(q)


def causal_factors(base,features,ids,*,gains=(.25,1.,2.),ridge=.5,bandwidth=4.,capacity=64,observed_stop=None):
    """Readout factors for next token after each visible position.

    The correction for row j is produced before observing ids[j+1]. The
    input base matrix must itself come from a causal model.
    """
    base=np.asarray(base,dtype=np.float64);h=np.asarray(features,dtype=np.float64);ids=np.asarray(ids)
    if base.ndim!=2 or h.ndim!=2 or ids.ndim!=1 or len(base)!=len(h) or len(ids)!=len(base):
        raise ValueError("unaligned causal projection")
    stop=len(ids) if observed_stop is None else observed_stop
    if type(stop) is not int or not 1<=stop<=len(ids):raise ValueError("invalid evidence boundary")
    state=KernelProjection(ridge=ridge,bandwidth=bandwidth,capacity=capacity)
    output=[]
    for j in range(len(ids)):
        output.append(state.distributions(h[j],base[j],gains))
        if j+1<stop:state.reveal(h[j],base[j],int(ids[j+1]))
    return np.stack(output,axis=1)
