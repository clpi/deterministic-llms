"""Transactional live inference over sparse evidence fields."""
import numpy as np
import copy
from corpus_field import Field,Evidence,merge,NAMES

class Runtime:
    def __init__(self,atlas,ratio,config,conditional):
        self.state=Field(atlas,ratio);self.conditional=conditional
        self.indices=tuple(config["indices"])
        if not self.indices or len(set(self.indices))!=len(self.indices) or any(type(i) is not int or not 0<=i<len(NAMES) for i in self.indices):raise ValueError("indices")
        choice=config["choices"][config["selected"]]
        self.evidence=Evidence(choice["prior"],choice["mode"])
        if len(self.indices)!=len(self.evidence.weights):raise ValueError("prior shape")
        self.pending=None
    def initialize(self,token):
        self.state.reveal_initial(token)
    def predict(self):
        if self.pending is not None:raise ValueError("pending prediction")
        p=self.conditional(tuple(self.state.context))
        a,f=self.state.factors(p)
        selected=tuple(f[i] for i in self.indices)
        q=merge(a,selected,self.evidence.weights)
        if not np.isfinite(q).all() or np.any(q<0) or abs(q.sum()-1)>1e-9:
            self.state.cancel();raise ArithmeticError("invalid predictive probability")
        self.pending=(a,selected)
        return q
    def reveal(self,token):
        if self.pending is None:raise ValueError("predict first")
        if type(token) is not int or not 0<=token<self.state.atlas.vocab:raise ValueError("wrong token")
        a,f=self.pending
        L=np.array([z.probability(a,token) for z in f])
        nll=self.evidence.reveal(L)
        self.state.reveal(token);self.pending=None
        return nll
    def cancel(self):
        if self.pending is None:raise ValueError("predict first")
        self.state.cancel();self.pending=None
    def fork(self):
        """Clone only the small evidence state; share immutable atlas/model."""
        if self.pending is not None or self.state.pending is not None:raise ValueError("pending prediction")
        child=copy.copy(self);child.state=copy.copy(self.state);child.evidence=copy.copy(self.evidence)
        child.state.prefix=self.state.prefix.copy();child.state.context=self.state.context.copy()
        child.state.segments=[x.copy() for x in self.state.segments]
        child.state.surprise=self.state.surprise.copy();child.state.expected=self.state.expected.copy()
        child.evidence.logprior=self.evidence.logprior.copy();child.evidence.logweight=self.evidence.logweight.copy()
        return child
    def branch_distribution(self,suffix):
        """Score a hypothetical continuation without converting it into evidence."""
        if type(suffix) is not tuple or any(type(x) is not int or not 0<=x<self.state.atlas.vocab for x in suffix):raise ValueError("invalid branch")
        child=self.fork();child.state.context.extend(suffix)
        if suffix:child.state._gap=True
        return child.predict()
    def verify(self,language,oracle,*,max_nodes,max_checks):
        """Use the same live conditional to rank a declared finite language."""
        from verified_portfolio_search import search
        return search(language,self.branch_distribution,oracle,max_nodes=max_nodes,max_checks=max_checks)
    def generate(self,count):
        """Deterministic argmax generation; generated tokens are not evidence."""
        if not self.state.context or self.pending is not None or type(count) is not int or count<0:raise ValueError("generation boundary")
        out=[]
        for _ in range(count):
            token=int(self.predict().argmax())
            self.state.generated(token);self.pending=None;out.append(token)
        return out

def pretrained_conditional(model):
    """Actual frozen decoder; reference prefix replay, not a KV server."""
    import torch
    if model.training:raise ValueError("model must be in eval mode")
    def conditional(ids):
        device=next(model.parameters()).device
        with torch.no_grad():
            logits=model(input_ids=torch.tensor([ids],device=device),use_cache=False).logits[0,-1].double()
            p=logits.softmax(-1).clamp_min(1e-250);p=p/p.sum()
        return p.cpu().numpy()
    return conditional
