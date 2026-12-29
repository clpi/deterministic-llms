"""Corpus-conditioned sparse evidence fields over a frozen neural readout.

An expert is a normalized dense anchor plus nonnegative sparse corrections.
All corpus queries use only visible context; no suffix crosses a corpus row.
Mixture fitting uses convex log loss on a separate calibration set.
"""
from dataclasses import dataclass
import math
import numpy as np
from state_portfolio import posterior_step

class SuffixAtlas:
    def __init__(self,documents,vocab,order=6):
        if type(vocab) is not int or vocab<2 or not 1<=order<=12:raise ValueError("invalid atlas")
        self.vocab,self.order=vocab,order
        pieces=[np.full(order,-1,dtype=np.int32)]
        for doc in documents:
            a=np.asarray(doc,dtype=np.int32)
            if a.ndim!=1 or np.any((a<0)|(a>=vocab)):raise ValueError("invalid corpus token")
            if len(a):pieces.extend((a,np.array([-1],dtype=np.int32)))
        self.tokens=np.concatenate(pieces)
        pos=np.flatnonzero(self.tokens>=0).astype(np.int32)
        if not len(pos):raise ValueError("empty corpus")
        keys=[self.tokens[pos-i] for i in range(order,0,-1)]
        self.index=pos[np.lexsort(keys)]
        self.first=self.tokens[self.index-1]
        self._cache={}
        counts=np.bincount(self.tokens[pos],minlength=vocab).astype(float)
        self.unigram=(counts+.1)/(counts.sum()+.1*vocab)
        self.token_count=int(len(pos))
    def query(self,context):
        """Exact suffix ranges; common short suffixes are computed only once.

        The index is sorted lexicographically on reverse context. Within a
        previously matched range the next context coordinate is monotonic.
        Cache shared counts, not a duplicate list for every full context.
        """
        lo,hi=0,len(self.index);out=[];suffix=()
        for depth,t in enumerate(reversed(context[-self.order:]),1):
            suffix=(t,)+suffix
            entry=self._cache.get(suffix)
            if entry is None:
                keys=self.first if depth==1 else self.tokens[self.index[lo:hi]-depth]
                l=int(np.searchsorted(keys,t,"left"));r=int(np.searchsorted(keys,t,"right"))
                lo,hi=lo+l,lo+r
                if lo==hi:break
                labels,counts=np.unique(self.tokens[self.index[lo:hi]],return_counts=True)
                labels.setflags(write=False);counts.setflags(write=False)
                entry=(lo,hi,labels,counts)
                # Bound cache; evict the oldest insertion, preserving exactness.
                if len(self._cache)>=8192:self._cache.pop(next(iter(self._cache)))
                self._cache[suffix]=entry
            lo,hi,labels,counts=entry
            out.append((depth,labels,counts))
        return tuple(out)

@dataclass(frozen=True)
class Factor:
    anchor:int
    mass:float
    indices:np.ndarray
    extra:np.ndarray
    def probability(self,anchors,token):
        p=self.mass*anchors[self.anchor][token]
        j=np.searchsorted(self.indices,token)
        return float(p+(self.extra[j] if j<len(self.indices) and self.indices[j]==token else 0.))

EMPTY=np.array([],dtype=np.int64)
ZERO=np.array([],dtype=np.float64)

def plain(anchor):return Factor(anchor,1.,EMPTY,ZERO)

def blend(anchor,indices,counts,w):
    if not len(indices) or w==0:return plain(anchor)
    return Factor(anchor,1-w,indices,np.asarray(counts,dtype=float)*(w/np.sum(counts)))

def tilt(anchor,anchors,indices,boost):
    if not len(indices):return plain(anchor)
    a=anchors[anchor][indices]*np.asarray(boost,dtype=float)
    z=1.+float(a.sum())
    return Factor(anchor,1/z,indices,a/z)

def merge(anchors,factors,weights):
    mass=np.zeros(len(anchors));out=np.zeros_like(anchors[0])
    for f,w in zip(factors,weights):
        mass[f.anchor]+=w*f.mass
        out[f.indices]+=w*f.extra
    out+=mass@anchors
    return out

def hierarchical(matches,anchor,scale):
    """Hierarchical Witten-Bell interpolation on every supported suffix.

    Recursively retain unobserved-continuation mass proportional to the
    number of distinct outcomes, rather than discarding shorter suffixes.
    """
    m=1.;idx=EMPTY;extra=ZERO
    for _,labels,counts in matches:
        total=float(counts.sum());w=total/(total+scale*len(labels))
        union=np.union1d(idx,labels);out=np.zeros(len(union))
        out[np.searchsorted(union,idx)]=(1-w)*extra
        out[np.searchsorted(union,labels)]+=w*counts/total
        m*=1-w;idx,extra=union,out
    return Factor(anchor,m,idx,extra)

def likelihood_ratio(anchors,prior,factor,beta):
    """Exact normalized product of a neural anchor and a sparse evidence ratio."""
    idx=factor.indices
    boost=np.expm1(beta*np.log1p(factor.extra/(factor.mass*prior[idx])))
    return tilt(0,anchors,idx,boost)

# All implemented families are frozen before validation and test.
NAMES=("frozen","cold","warm","domain_05","domain_15",
       "corpus_mix_8","corpus_mix_32","corpus_mix_128",
       "corpus_ratio_4","corpus_ratio_32","corpus_ratio_128",
       "doc_mix_04","doc_mix_16","doc_mix_40",
       "doc_surprise_08","doc_surprise_16","doc_suffix",
       "joint_ratio_32","corpus_unigram","corpus_ngram","corpus_ngram_neural",
       "doc_expected_05","doc_expected_15","wb_corpus","wb_neural","wb_ratio_05","wb_ratio_1")
BASE_GROUPS={
    "neural_only":tuple(range(0,3)),
    "document_only":(0,1,2,11,12,13,14,15,16,21,22),
    "corpus_only":(18,19,23),
    "matched_corpus_mixture":(0,18,19,20,5,6,7,23,24),
    "all":tuple(range(len(NAMES)))
}

class Field:
    def __init__(self,atlas,domain_ratio=None):
        self.atlas=atlas
        self.domain_ratio=np.ones(atlas.vocab) if domain_ratio is None else np.asarray(domain_ratio,dtype=float)
        if self.domain_ratio.shape!=(atlas.vocab,) or np.any(self.domain_ratio<=0) or not np.isfinite(self.domain_ratio).all():raise ValueError("domain ratio")
        self.prefix=[] # externally observed tokens only
        self.context=[] # visible context, including generated tokens
        self.segments=[] # observed contiguous segments
        self._gap=False
        self.surprise={}
        self.expected=np.zeros(atlas.vocab,dtype=float)
        self.pending=None
    def reveal_initial(self,token):
        if self.prefix or not 0<=token<self.atlas.vocab:raise ValueError("initial token")
        self.prefix.append(int(token));self.context.append(int(token));self.segments.append([int(token)])
    def factors(self,p):
        if not self.prefix or self.pending is not None:raise ValueError("prediction boundary")
        p=np.asarray(p,dtype=float)
        if p.shape!=(self.atlas.vocab,) or np.any(p<=0) or not np.isfinite(p).all() or abs(p.sum()-1)>1e-8:raise ValueError("neural distribution")
        def norm(x):return x/x.sum()
        anchors=np.stack((p,norm(p**1.1),norm(p**.9),norm(p*self.domain_ratio**.5),norm(p*self.domain_ratio**1.5),self.atlas.unigram))
        context=tuple(self.context[-self.atlas.order:]);matches=self.atlas.query(context)
        if matches:d,idx,c=matches[-1]
        else:d,idx,c=0,EMPTY,ZERO
        n=float(c.sum())
        cap=(.20,.35,.60,.85,.95,.98)[d-1] if d else 0.
        f=[plain(i) for i in range(5)]
        for tau in (8,32,128):f.append(blend(0,idx,c,cap*n/(n+tau)))
        def lift(tau):
            return np.minimum(64.,c/(tau*self.atlas.unigram[idx]))*cap
        for tau in (4,32,128):f.append(tilt(0,anchors,idx,lift(tau)))
        labels,counts=np.unique(self.prefix,return_counts=True)
        for w in (.04,.16,.4):f.append(blend(0,labels,counts,w))
        surprise=np.array([self.surprise.get(int(t),0.) for t in labels])
        for s in (.8,1.6):f.append(tilt(0,anchors,labels,np.expm1(np.minimum(5.,s*np.log1p(surprise)))))
        # Longest exact local continuation; strictly previous labels.
        local=[]
        for k in range(1,min(len(self.context),self.atlas.order)+1):
            q=[seg[i] for seg in self.segments for i in range(k,len(seg)) if seg[i-k:i]==self.context[-k:]]
            if q:local=q
        if local:
            li,lc=np.unique(local,return_counts=True)
            f.append(blend(0,li,lc,min(.8,len(local)/(len(local)+3.))))
        else:f.append(plain(0))
        # Independent corpus and document likelihood ratios multiply on union support.
        union=np.union1d(idx,labels);a=np.ones(len(union));b=np.ones(len(union))
        a[np.searchsorted(union,idx)]+=lift(32)
        b[np.searchsorted(union,labels)]+=np.expm1(np.minimum(5.,np.log1p(surprise)))
        f.append(tilt(0,anchors,union,np.minimum(128.,a*b-1)))
        f.append(plain(5))
        f.append(blend(5,idx,c,n/(n+16.)))
        f.append(blend(0,idx,c,n/(n+16.)))
        # Observed excess over frozen model expectation, not raw recurrence alone.
        r=np.maximum(0.,counts-self.expected[labels])/np.sqrt(1+self.expected[labels])
        for g in (.5,1.5):f.append(tilt(0,anchors,labels,np.expm1(np.minimum(5.,g*np.log1p(r)))))
        wb=hierarchical(matches,5,1.)
        f.extend((wb,hierarchical(matches,0,1.),likelihood_ratio(anchors,self.atlas.unigram,wb,.5),likelihood_ratio(anchors,self.atlas.unigram,wb,1.)))
        if len(f)!=len(NAMES):raise ArithmeticError("expert shape")
        self.pending=p.copy()
        return anchors,tuple(f)
    def reveal(self,y):
        if self.pending is None or type(y) is not int or not 0<=y<self.atlas.vocab:raise ValueError("reveal")
        p=self.pending
        self.expected+=p
        self.surprise[y]=self.surprise.get(y,0.)+min(4.,(-math.log(p[y])/6)**2)
        if self._gap:
            self.segments.append([])
        self.segments[-1].append(y);self._gap=False
        self.prefix.append(y);self.context.append(y);self.pending=None
    def cancel(self):
        if self.pending is None:raise ValueError("predict first")
        self.pending=None
    def generated(self,y):
        """Extend visible context without learning from the model's own guess."""
        if self.pending is None or type(y) is not int or not 0<=y<self.atlas.vocab:raise ValueError("generation boundary")
        self.context.append(y);self.pending=None;self._gap=True

def fit_weights(likelihood,pseudocount=4.,iterations=120):
    """EM maximizes sum log mixture likelihood + symmetric log prior."""
    L=np.asarray(likelihood,dtype=float)
    if L.ndim!=2 or not len(L) or np.any(L<=0) or not np.isfinite(L).all() or pseudocount<=0:raise ValueError("invalid calibration likelihood")
    k=L.shape[1];w=np.full(k,1/k)
    for i in range(iterations):
        r=L*w/(L@w)[:,None]
        nextw=(r.sum(0)+pseudocount/k)/(len(L)+pseudocount)
        if np.max(np.abs(nextw-w))<1e-11:w=nextw;break
        w=nextw
    return w

def likelihood_rows(atlas,ratio,prob,ids):
    state=Field(atlas,ratio);state.reveal_initial(int(ids[0]));out=[]
    for j in range(len(ids)-1):
        a,f=state.factors(prob[j]);y=int(ids[j+1])
        out.append([z.probability(a,y) for z in f]);state.reveal(y)
    return np.asarray(out)

class Evidence:
    """Corpus field emission weights using the same portfolio transition."""
    def __init__(self,prior,mode="static",share=.025):
        w=np.asarray(prior,dtype=float)
        if w.ndim!=1 or len(w)==0 or not np.isfinite(w).all() or np.any(w<=0) or mode not in ("static","bayes","share") or not 0<=share<1:raise ValueError("invalid evidence")
        self.logprior=np.log(w/w.sum());self.logweight=self.logprior.copy()
        self.mode=mode;self.share=share if mode=="share" else 0.
    @property
    def weights(self):return np.exp(self.logweight)
    def reveal(self,likelihood):
        L=np.asarray(likelihood,dtype=float)
        if L.shape!=self.logweight.shape or not np.isfinite(L).all() or np.any(L<=0):raise ValueError("invalid evidence likelihood")
        z,self.logweight=posterior_step(self.logweight,self.logprior,np.log(L),self.share,self.mode!="static")
        return -z

def online(likelihood,prior,*,mode="static",share=.025,start=64):
    """Evaluate a calibration mixture or prequential posterior."""
    ev=Evidence(prior,mode,share);loss=0.
    for j,L in enumerate(likelihood,1):
        value=ev.reveal(L)
        if j>=start:loss+=value
    return loss
