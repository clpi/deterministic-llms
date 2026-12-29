"""Antithetic activation programs and causal posterior reduction."""
import time
import torch
import torch.nn.functional as F

from deep_experiment import cache, metric, mixture
from deep_reconfiguration import Decoder, bind


def response_programs(d):
    path = "mlp.act_fn" if d.realizer.model.config.model_type == "llama" else "mlp.act"
    # Relative effect bounded by |strength| / 256. Each local multiplier
    # responds to magnitude relative to the current token's channel mean.
    code = (("abs",0),("mean",1),("sub",1,2),("softsign",3),
            ("mul",0,4),("param","strength"),("mul",5,6),("add",0,7))
    template = [(i,path,code,{}) for i in range(d.depth)]
    return [()] + [bind(template,dict(strength=s)) for s in (-4,4)]


def reduced(logits, tokens):
    """Factor the 18-way predictor into three dense distributions and sparse
    corrections on previously observed items. Each seen item has one owner,
    its first occurrence. The extra workspace for corrections is O(T^2).
    """
    n = len(tokens)
    p = logits.log_softmax(-1)
    surprise = torch.zeros(n,dtype=p.dtype,device=p.device)
    surprise[1:] = -p[:-1].gather(1,tokens[1:,None]).flatten()
    equal = tokens[:,None] == tokens
    first = ~equal.tril(-1).any(dim=1)
    evidence = (equal * (surprise/6).square().clamp(max=4)[:,None]).cumsum(0).log1p()
    evidence *= first
    copy = cache(logits,tokens)
    # Each expert is base / Z + sparse / Z with an optional copy term.
    # Only the scalar label probability is needed for posterior updates.
    dense, terms, likelihood = [], [], []
    def label(x):
        return x[:-1].gather(1,tokens[1:,None]).flatten()
    copy_label = label(copy)
    for scale in (1.,.92,1.08):
        base = (p*scale).softmax(-1)
        dense.append(base)
        seen = base[:,tokens]
        for repeat in (0.,.8,1.6):
            extra = seen * (evidence*repeat).expm1()
            norm = 1 + extra.sum(1)
            prob = (label(base) + (extra[:-1]*equal[1:]).sum(1))/norm[:-1]
            likelihood.extend((prob,prob*.92 + copy_label*.08))
            terms.append((extra,norm))
    ll = torch.stack(likelihood,dim=1).double().clamp_min(1e-100).log()
    posterior = F.pad(ll.cumsum(0),(0,0,1,0)).softmax(-1).to(p.dtype)
    output = copy * (.08*posterior[:,1::2].sum(1,keepdim=True))
    correction = torch.zeros_like(evidence)
    weights = posterior[:,::2]+.92*posterior[:,1::2]
    for i,base in enumerate(dense):
        coeff = torch.zeros_like(surprise)
        for j in range(3*i,3*i+3):
            extra,norm = terms[j]
            w = weights[:,j]/norm
            correction.addcmul_(extra,w[:,None])
            coeff += w
        output.addcmul_(base,coeff[:,None])
    return output.scatter_add_(1,tokens.expand(n,-1),correction)


@torch.no_grad()
def response(realizer, ids, record):
    d = Decoder(realizer)
    methods = record["methods"]
    tokens = ids[0]
    start = time.perf_counter()
    rows = [d.cold(ids,p)[0].softmax(-1) for p in response_programs(d)]
    pooled = mixture(rows,tokens)
    elapsed = time.perf_counter()-start
    del rows
    methods["response_only"] = dict(metric(pooled,tokens),seconds=time.perf_counter()-start)
    start = time.perf_counter()
    result = reduced(pooled.clamp_min(torch.finfo(pooled.dtype).tiny).log(),tokens)
    methods["response_predictive"] = dict(metric(result,tokens),seconds=elapsed+time.perf_counter()-start)
