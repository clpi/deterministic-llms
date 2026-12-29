"""Exact grouped likelihood for causal vocabulary reweighting.

For every position keep the mass of each class *excluding* all previously
seen tokens, plus a distinct slot per seen token. This preserves the exact
softmax normalizer under arbitrary learned class and recurrence offsets.
"""
from dataclasses import dataclass
import torch


def vocabulary(tokenizer, size):
    """Partition byte BPE output using spelling only, including padded IDs."""
    def shape(s):
        spaced = s.startswith("Ġ")
        word = s[1:] if spaced else s
        if not word:
            return "blank"
        if word[0].isdigit():
            return spaced,"digit"
        if word[0].isalpha():
            return spaced,"capital" if word[0].isupper() else "lower",len(word)==1
        if len(word)==1 and word.isascii():
            return spaced,word
        return spaced,"other"
    labels = {}
    lookup = [0]*size
    for s,i in sorted(tokenizer.get_vocab().items()):
        if 0 <= i < size:
            lookup[i] = labels.setdefault(shape(s),len(labels)+1)
    return torch.tensor(lookup,dtype=torch.long)


def recurrence(logp,ids):
    """Sparse token features. A repeated ID is owned by its first occurrence."""
    n = len(ids)
    equal = ids[:,None] == ids
    pos = torch.arange(n,device=ids.device)
    owner = ~equal.tril(-1).any(1)
    active = owner[None,:] & (pos[:,None]>=pos)
    count = equal.float().cumsum(0)
    last = (equal*pos[:,None]).cummax(0).values
    age = (pos[:,None]-last).clamp_min(0).float()
    past = logp.new_zeros(n)
    past[1:] = -logp[:-1].gather(1,ids[1:,None]).flatten()
    surprise = ((past[:,None]*equal).cumsum(0)/count.clamp_min(1)).clamp(0,20)
    # Match suffixes ending at the query and just before earlier occurrences.
    previous = equal.roll(1,1) & (pos>0) & (pos[None,:] <= pos[:,None])
    pair = previous & previous.roll(1,0).roll(1,1) & (pos>1)
    hits = previous.float()@equal.float()
    pairs = pair.float()@equal.float()
    current = -logp[:,ids].clamp(-30,0)
    confidence = logp.amax(-1,keepdim=True).expand_as(count)
    features = torch.stack((torch.ones_like(count),count.log1p(),surprise/6,
                            (surprise/6).square(),age.log1p()/4,equal.float(),
                            hits.log1p(),pairs.log1p(),current/6,
                            current*surprise/36,confidence/4),-1)
    return active,features*active[:,:,None]


@dataclass
class Statistics:
    mass: torch.Tensor
    seen: torch.Tensor
    labels: torch.Tensor
    features: torch.Tensor
    context: torch.Tensor
    targets: torch.Tensor
    observed: torch.Tensor

    @classmethod
    def collect(cls,logits,ids,groups):
        """Return sufficient statistics for predicting ids[1:] only."""
        logp = logits[:-1].log_softmax(-1)
        tokens = ids[:-1]
        active,features = recurrence(logp,tokens)
        probs = logp.exp()
        # Remove the actual IDs before reducing, avoiding cancellation.
        seen = probs[:,tokens]*active
        labels = groups[tokens]
        probs.scatter_add_(1,tokens.expand(len(tokens),-1),-seen)
        mass = probs.new_zeros(len(tokens),int(groups.max())+1)
        mass.scatter_add_(1,groups.expand(len(tokens),-1),probs)
        observed = (features*(tokens[None,:]==ids[1:,None])[:,:,None]).sum(1)
        return cls(mass,seen,labels.expand(len(tokens),-1),features,labels,groups[ids[1:]],observed)

    def delta(self,bias,pair,coeff):
        """Mean NLL difference from the frozen input distribution."""
        shifts = bias+pair[self.context]
        seen_shift = shifts.gather(1,self.labels)+self.features@coeff
        z = (self.mass*shifts.exp()).sum(1)+(self.seen*seen_shift.exp()).sum(1)
        effect = shifts.gather(1,self.targets[:,None]).flatten()+self.observed@coeff
        return (z.log()-effect).mean()


@dataclass
class Readout:
    groups: torch.Tensor
    bias: torch.Tensor
    pair: torch.Tensor
    coeff: torch.Tensor

    def apply(self,logits,ids):
        """Return corrected logits without mutating model outputs."""
        shifts = self.bias+self.pair[self.groups[ids]]
        _,features = recurrence(logits.log_softmax(-1),ids)
        out = logits+shifts[:,self.groups]
        return out.scatter_add_(1,ids.expand(len(ids),-1),features@self.coeff)

    def record(self):
        return {k:v.tolist() for k,v in vars(self).items() if k!="groups"}


def fit_readout(groups, samples):
    data = Statistics(*(torch.cat([getattr(s,k) for s in samples])
                        for k in Statistics.__annotations__))
    c = data.mass.size(1)
    params = [torch.zeros(shape,requires_grad=True) for shape in
              ((c,), (c,c), (data.features.size(-1),))]
    opt = torch.optim.LBFGS(params,max_iter=48,line_search_fn="strong_wolfe",
                            tolerance_change=1e-7)
    def objective():
        opt.zero_grad(set_to_none=True)
        prior = sum(p.square().sum()*a for p,a in zip(params,(1.,4.,3.)))
        value = data.delta(*params)*len(data.targets)+prior
        value.backward()
        return value
    opt.step(objective)
    if not all(torch.isfinite(p).all() for p in params):
        raise ValueError("nonfinite fit")
    return Readout(groups,*(p.detach().clone() for p in params))
