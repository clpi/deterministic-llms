"""Program family, control experiments and prequential distribution repair."""
import time

import torch
import torch.nn.functional as F

from deep_reconfiguration import Decoder, bind, inverse, pick
from pretrained_adaptation import cross_entropy


def family(d):
    act = "mlp.act_fn" if d.realizer.model.config.model_type == "llama" else "mlp.act"
    # Every block receives a gated activation residual. Branch again in the
    # middle, then steer the final residual in proportion to channel energy.
    trunk = (("input",), ("tanh",1), ("sigmoid",0), ("mul",2,3),
             ("param","a"), ("mul",4,5), ("add",0,6))
    mid = (("rms",0), ("softsign",0), ("rotate",2), ("mul",1,3),
           ("param","b"), ("mul",4,5), ("add",0,6))
    last = (("abs",0), ("mean",1), ("sub",1,2), ("tanh",3),
            ("mul",0,4), ("param","c"), ("mul",5,6), ("add",0,7))
    template = [(i,act,trunk,{}) for i in range(d.depth)]
    template.extend([(d.depth//2,"",mid,{}),(d.depth-1,"",last,{})])
    return [()] + [bind(template, dict(a=a,b=b,c=c)) for a in (-6,6)
                   for b in (-8,8) for c in (-32,32)]


def cache(logits, tokens, hidden=None):
    """Cache rows for predictions following each observed token.

    Keys are contexts ending at k. Values are tokens at k+1. For query t
    only k < t is visible, including during the held-out interval.
    """
    n, vocab = logits.shape
    pos = torch.arange(n,device=tokens.device)
    valid = pos[:,None] > pos
    if hidden is not None:
        h = F.normalize(hidden.float(),dim=-1)
        scores = 20*(h@h.T)
    else:
        same = (tokens[:,None] == tokens) & valid
        length = same.float()
        for _ in range(4):
            same = same & F.pad(same[:-1,:-1],(1,0,1,0))
            length += same.float()
        scores = 3*length - (pos[:,None]-pos).float()/96
    weights = scores.masked_fill(~valid,-torch.inf)
    weights[0,0] = 0
    answer = torch.zeros_like(logits)
    answer.scatter_add_(1, tokens[1:].expand(n,-1), weights.softmax(-1)[:,:-1])
    answer[0] = logits[0].softmax(-1)
    return answer


def predictive(logits, tokens):
    """Online likelihood mixture over shape, repeat odds and suffix copy.

    For each vocabulary item use its *previous* surprisals to scale repeat
    odds. High-surprise occurrences are evidence for local topic vocabulary.
    The posterior for predicting position t+1 uses outcomes through t only.
    """
    p = logits.log_softmax(-1)
    surprise = torch.zeros_like(tokens,dtype=p.dtype)
    surprise[1:] = -p[:-1].gather(1,tokens[1:,None]).flatten()
    strength = torch.zeros_like(p)
    strength.scatter_(1,tokens[:,None],(surprise/6).square().clamp(max=4)[:,None])
    evidence = strength.cumsum(0).log1p()
    copy = cache(logits,tokens)
    rows = []
    for scale in (1., .92, 1.08):
        for repeat in (0., .8, 1.6):
            neural = (p*scale + evidence*repeat).softmax(-1)
            rows.extend((neural, neural*.92 + copy*.08))
    return mixture(rows, tokens)


def mixture(rows, tokens):
    # Log space prefix scan. Avoid time x expert x vocabulary stacking.
    observed = torch.stack([r[:-1].gather(1,tokens[1:,None]).flatten()
                            for r in rows],dim=1)
    score = F.pad(observed.double().clamp_min(1e-100).log().cumsum(0),(0,0,1,0))
    posterior = score.softmax(-1).to(rows[0].dtype)
    result = torch.zeros_like(rows[0])
    for i,r in enumerate(rows):
        result.addcmul_(r,posterior[:,i,None])
    return result


def metric(p, tokens):
    sample = p[63:-1]
    targets = tokens[64:]
    losses = -sample.gather(1,targets[:,None]).flatten().double().log()
    if not torch.isfinite(losses).all():
        raise ValueError("invalid probability")
    return dict(nll_sum=float(losses.sum()),count=len(losses),
                correct=int((sample.argmax(-1)==targets).sum()),
                loss_micro=(losses*1e6).round().long().tolist())


def control(logits, tokens, hidden=None):
    p = logits.softmax(-1)
    copied = cache(logits,tokens,hidden)
    # Choose the interpolation rate on the guard. No labels beyond 63.
    def loss(w):
        return -((1-w)*p[39:63]+w*copied[39:63]).gather(1,tokens[40:64,None]).log().sum()
    w = min((0.,.025,.05,.1,.2,.4,.6),key=loss)
    return dict(metric((1-w)*p+w*copied,tokens),weight=w)


def witness(d, ids, programs):
    traces = []
    for p in programs:
        x = ids
        for _ in range(2):
            tok = pick(d.cold(x,p)[:,-1])
            x = torch.cat((x,tok[:,None]),dim=1)
        traces.append(x[0,-2:].tolist())
    target = (None,traces[-1][-1])
    answer = inverse(d,ids,programs,target,len(programs))
    if answer["matches"] != [(i,tuple(h)) for i,h in enumerate(traces) if h[1]==target[1]]:
        raise ValueError("inverse replay mismatch")
    return dict(target=target,cold=traces,**answer)


@torch.no_grad()
def experiment(r, ids, record, audit=False):
    d = Decoder(r)
    programs = family(d)
    methods = record["methods"]
    tokens = ids[0]
    prefix = ids[:,:64]
    if audit:
        record["inverse"] = witness(d,prefix,programs)
    # Alternate timing order by row. Each path executes the same 9 programs.
    def timed(fn):
        start = time.perf_counter()
        res = fn()
        return res, time.perf_counter()-start
    def cold():
        return [d.cold(prefix,p) for p in programs]
    def shared():
        return d.shared(prefix,programs)
    if record["row"] % 2:
        old, tc = timed(cold)
        (rows, work), ts = timed(shared)
    else:
        (rows, work), ts = timed(shared)
        old, tc = timed(cold)
    if any(not torch.equal(a,b) for a,b in zip(old,rows)):
        raise ValueError("shared replay mismatch")
    record["replay"] = dict(checked=len(old),cold_seconds=tc,shared_seconds=ts,
                            cold_layers=d.depth*len(old),**work)
    del old
    def select():
        guard = [float(cross_entropy(row,prefix,40,64)) for row in rows]
        i = min(range(len(rows)),key=guard.__getitem__)
        return i, guard, d.cold(ids,programs[i])[0]
    (chosen,guard,y), elapsed = timed(select)
    del rows
    cost = ts+elapsed
    def measure(name, overhead, fn):
        result, duration = timed(fn)
        methods[name] = dict(result,seconds=overhead+duration)
    measure("deep_only",cost,lambda:dict(metric(y.softmax(-1),tokens),guard=guard,chosen=chosen))
    measure("deep_predictive",cost,lambda:metric(predictive(y,tokens),tokens))
    del y
    def base():
        return d.cold(ids,())[0]
    z, cost = timed(base)
    measure("predictive_only",cost,lambda:metric(predictive(z,tokens),tokens))
    measure("suffix_cache",cost,lambda:control(z,tokens))
    def neural():
        output = r.model(input_ids=ids,output_hidden_states=True,use_cache=False)
        return control(output.logits.float()[0],tokens,output.hidden_states[-1][0])
    measure("neural_cache",0,neural)
