"""Causal, factorized distribution over realizations of one computation atlas.

A leaf is an atlas state, a readout temperature and a conditional-memory
coordinate. A posterior is not an activation interpolation: every neural
state is realized separately and their normalized predictions are marginalized.
Predict/reveal are distinct operations; only revealed tokens update evidence.
"""
from dataclasses import dataclass
import math
import numpy as np


def logsumexp(a):
    a=np.asarray(a,dtype=np.float64)
    m=np.max(a)
    if not np.isfinite(m):raise ValueError("nonfinite evidence")
    return float(m+np.log(np.exp(a-m).sum()))


def posterior_step(logweight,logprior,log_likelihood,share=0.,adaptive=True):
    """One normalized sum-product kernel, independent of emission realization.

    Both dense neural/memory leaves and sparse corpus fields use this same
    transition. Static mixtures use adaptive=False; all other mixtures
    use a rank-one fixed-share transition (share=0 is ordinary Bayes).
    Inputs and output are log probabilities, preserving tiny likelihoods.
    """
    z=logsumexp(logweight+log_likelihood)
    if not adaptive:return z,logweight.copy()
    post=logweight+log_likelihood-z
    if share:
        post=np.logaddexp(post+math.log1p(-share),logprior+math.log(share))
    return z,post-logsumexp(post)

@dataclass(frozen=True)
class Leaf:
    neural: int
    memory: int
    strength: float

    def __post_init__(self):
        if (type(self.neural) is not int or self.neural<0 or
            type(self.memory) is not int or self.memory<0 or
            not math.isfinite(self.strength) or not 0<=self.strength<1):
            raise ValueError("invalid leaf")


class Portfolio:
    """Bayesian/fixed-share filter. Complexity is linear in the leaf count.

    No vocabulary-sized tensor per leaf: aggregate leaf mass by factors.
    For share=0, cumulative regret versus any fixed leaf <= -log(prior).
    For share>0 the bound is relative to paths under the stated transition.
    """
    def __init__(self,leaves,prior,share=0.):
        self.leaves=tuple(leaves)
        self.prior=np.asarray(prior,dtype=np.float64).copy()
        if (not self.leaves or len(set(self.leaves))!=len(self.leaves) or
            self.prior.shape!=(len(self.leaves),) or not np.isfinite(self.prior).all()
            or (self.prior<=0).any() or not math.isfinite(share) or not 0<=share<1):
            raise ValueError("invalid prior")
        total=self.prior.sum()
        if not np.isfinite(total) or total<=0:raise ValueError("invalid prior mass")
        self.prior/=total
        if (self.prior<=0).any():raise ValueError("prior underflow")
        self.logprior=np.log(self.prior)
        self.logweight=self.logprior.copy()
        self.share=float(share)
        self.neural=np.array([x.neural for x in self.leaves])
        self.memory=np.array([x.memory for x in self.leaves])
        self.strength=np.array([x.strength for x in self.leaves])
        self._pending=None
        self.loss=0.
        self.leaf_loss=np.zeros(len(self.leaves))
        self.steps=0
        self.window_prior=self.logweight.copy()
        self.viterbi=self.window_prior.copy()

    def predictive_weights(self):
        return np.exp(self.logweight)

    def predict(self,neural,memory):
        if self._pending is not None:raise ValueError("reveal pending")
        p=np.asarray(neural,dtype=np.float64);q=np.asarray(memory,dtype=np.float64)
        if (p.ndim!=2 or q.ndim!=2 or p.shape[1]!=q.shape[1] or
            p.shape[0]<=max(self.neural) or q.shape[0]<=max(self.memory)
            or not np.isfinite(p).all() or not np.isfinite(q).all()
            or (p<=0).any() or (q<0).any()
            or not np.allclose(p.sum(1),1,atol=1e-9,rtol=0)
            or not np.allclose(q.sum(1),1,atol=1e-9,rtol=0)):
            raise ValueError("invalid conditional probability factors")
        w=self.predictive_weights()
        a=np.bincount(self.neural,weights=w*(1-self.strength),minlength=p.shape[0])
        b=np.bincount(self.memory,weights=w*self.strength,minlength=q.shape[0])
        result=a@p+b@q
        self._pending=(p.copy(),q.copy(),result.copy())
        return result

    def reveal(self,token):
        if self._pending is None:raise ValueError("predict first")
        p,q,result=self._pending
        if type(token) is not int or not 0<=token<p.shape[1]:raise ValueError("invalid token")
        likelihood=(1-self.strength)*p[self.neural,token]+self.strength*q[self.memory,token]
        log_likelihood=np.log(likelihood)
        z,next_weight=posterior_step(self.logweight,self.logprior,log_likelihood,self.share)
        if not math.isclose(math.exp(z),result[token],rel_tol=1e-10,abs_tol=1e-300):
            raise ArithmeticError("factorization mismatch")
        # Max-product twin of the sum-product posterior. The reset-to-prior
        # transition has a rank-one off-diagonal term, hence O(leaves).
        if self.steps and self.share:
            stay=self.viterbi+np.log1p(-self.share*(1-self.prior))
            restart=self.viterbi.max()+math.log(self.share)+self.logprior
            self.viterbi=np.maximum(stay,restart)
        self.viterbi+=log_likelihood
        self.logweight=next_weight
        self._pending=None
        self.steps+=1
        self.loss-=z
        self.leaf_loss-=log_likelihood
        return -z

    def cancel(self):
        """Discard a forecast without treating a self-generated token as evidence."""
        if self._pending is None:raise ValueError("predict first")
        self._pending=None

    def reset_accounting(self):
        """Start a new certified scoring window without touching the posterior."""
        if self._pending is not None:raise ValueError("reveal pending")
        self.loss=0.;self.leaf_loss.fill(0.);self.steps=0
        self.window_prior=self.logweight.copy()
        self.viterbi=self.window_prior.copy()

    def path_slack(self):
        # -log(max joint path probability) - marginal log loss.
        return float(-self.viterbi.max()-self.loss)

    def static_bound(self):
        # A fixed path has probability >= pi_i*(1-share)^(T-1).
        return -self.window_prior-max(0,self.steps-1)*math.log1p(-self.share)

    def check_bound(self,tolerance=1e-8):
        return bool(np.all(self.loss<=self.leaf_loss+self.static_bound()+tolerance) and self.path_slack()>=-tolerance)


def causal_memory(prefix,features,vocab,*,max_order=4):
    """Unigram, recency, longest matching suffix, hidden-state associative memory.

    Prefix includes the last revealed token, features are representations of
    those same revealed positions. Every memory label is strictly in prefix.
    Hidden query is prefix[-1]; earlier feature at i predicts known token i+1.
    """
    prefix=np.asarray(prefix,dtype=np.int64);h=np.asarray(features,dtype=np.float64)
    if (prefix.ndim!=1 or not len(prefix) or h.ndim!=2 or len(h)!=len(prefix)
        or not np.isfinite(h).all() or (prefix<0).any() or (prefix>=vocab).any()):
        raise ValueError("invalid revealed prefix")
    n=len(prefix)
    def counts(labels,weights=None):
        v=np.bincount(labels,weights=weights,minlength=vocab).astype(np.float64)
        return v/v.sum()
    unigram=counts(prefix)
    recency=counts(prefix,np.exp2((np.arange(n)-n+1)/16))
    # Interpolated suffix backoff; each order incorporates only observed next tokens.
    suffix=unigram
    for k in range(1,min(max_order,n-1)+1):
        matches=[prefix[i] for i in range(k,n) if np.array_equal(prefix[i-k:i],prefix[-k:])]
        if matches:
            m=len(matches);suffix=(m*counts(matches)+2*suffix)/(m+2)
    if n<2:
        associative=unigram
    else:
        unit=h/np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-15)
        similarity=unit[:-1]@unit[-1]
        # Soft nearest-neighbor memory; deterministic, no data-derived fitting.
        scores=12*similarity
        associative=counts(prefix[1:],np.exp(scores-scores.max()))
    return np.stack((unigram,recency,suffix,associative))


def make_chart(neural_count,*,memory=True,share=0.,neural_mass=.5,anchor_mass=.6):
    """Factorized chart with total prior mass independent of grid cardinality."""
    if neural_count<1 or not 0<neural_mass<1 or not 0<anchor_mass<1:
        raise ValueError("invalid chart")
    weights=np.full(neural_count,(1-anchor_mass)/max(1,neural_count-1))
    weights[0]=anchor_mass
    weights/=weights.sum()
    leaves=[];prior=[]
    for i,w in enumerate(weights):
        leaves.append(Leaf(i,0,0.));prior.append(w*(neural_mass if memory else 1.))
        if memory:
            # Equal prior mass per memory mechanism, rather than per grid point.
            for j in range(4):
                for strength in (.04,.12,.25,.45):
                    leaves.append(Leaf(i,j,strength));prior.append(w*(1-neural_mass)/16)
    return Portfolio(leaves,prior,share)
