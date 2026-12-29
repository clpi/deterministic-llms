"""Small, convex response-space Newton solve; actual decoder admission.

The surrogate is linear in K response coordinates, even for nonlinear
counterfactual decoder programs. A proposed coordinate is not accepted
on surrogate loss: its actual program is replayed on observed guard.
"""
import math
import numpy as np

def solve(base,directions,labels,*,ridge=.05,steps=8):
    base=np.asarray(base,dtype=float);D=np.asarray(directions,dtype=float);y=np.asarray(labels)
    if base.ndim!=2 or D.ndim!=3 or D.shape[1:]!=base.shape or y.shape!=(len(base),) or np.any((y<0)|(y>=base.shape[1])) or not np.isfinite(base).all() or not np.isfinite(D).all() or not ridge>0:raise ValueError("response design")
    # Center response coordinates per token so irrelevant logit offsets
    # do not change conditioning; retain exact softmax probabilities.
    D=D-D.mean(axis=-1,keepdims=True)
    k=len(D);x=np.zeros(k)
    target=D[:,np.arange(len(y)),y].T
    trace=[]
    def value(z,full=False):
        logits=base+np.einsum("k,ktv->tv",z,D)
        m=logits.max(axis=-1);e=np.exp(logits-m[:,None]);Z=e.sum(-1)
        loss=float(np.mean(m+np.log(Z)-logits[np.arange(len(y)),y])+.5*ridge*(z@z))
        if not full:return loss
        p=e/Z[:,None]
        mu=np.einsum("tv,ktv->tk",p,D)
        g=(mu-target).mean(0)+ridge*z
        H=np.einsum("tv,ktv,ltv->kl",p,D,D)/len(y)-mu.T@mu/len(y)+ridge*np.eye(k)
        return loss,g,H
    for _ in range(steps):
        old,g,H=value(x,True);d=np.linalg.solve(H,g)
        trace.append(old);accepted=False
        for scale in (1.,.5,.25,.125,.0625):
            z=np.clip(x-scale*d,-1.,1.)
            if value(z)<old-1e-12:x=z;accepted=True;break
        if not accepted:break
    trace.append(value(x))
    return x,trace

def program_template(depth,path):
    # Exactly the same bounded activation response, but depth strata have
    # independently fitted coordinates. Coordinates generalize to arbitrary
    # partitions of the module graph.
    code=(("abs",0),("mean",1),("sub",1,2),("softsign",3),
          ("mul",0,4),("param","coordinate"),("mul",5,6),("add",0,7))
    groups=min(3,depth)
    return groups,[(i,path,tuple(("param",str(i*groups//depth)) if op[0]=="param" else op for op in code),{}) for i in range(depth)]

def fit_actual(realizer,ids,*,fit_stop=40,guard_stop=64,ticks=32):
    import torch
    from deep_reconfiguration import Decoder,bind
    from pretrained_adaptation import cross_entropy
    if not 2<=fit_stop<guard_stop<ids.shape[1]:raise ValueError("observed cut")
    d=Decoder(realizer);path="mlp.act_fn" if realizer.model.config.model_type=="llama" else "mlp.act"
    k,template=program_template(d.depth,path)
    # Zero coordinates are omitted, so zero is the exact original network.
    def program(z):
        chosen=[];used={}
        for item in template:
            group=next(op[1] for op in item[2] if op[0]=="param")
            if z[int(group)]:
                chosen.append(item);used[group]=int(z[int(group)])
        return bind(chosen,used)
    prefix=ids[:,:guard_stop]
    with torch.no_grad():
        base=d.cold(prefix,())
        D=[]
        for i in range(k):
            z=[0]*k;z[i]=ticks;plus=d.cold(prefix,program(z))[0,:fit_stop-1].double().numpy()
            z[i]=-ticks;minus=d.cold(prefix,program(z))[0,:fit_stop-1].double().numpy()
            D.append((plus-minus)/2)
        x,trace=solve(base[0,:fit_stop-1].double().numpy(),np.stack(D),prefix[0,1:fit_stop].numpy())
        options=[tuple([0]*k)]+list(dict.fromkeys(tuple(int(round(a*ticks*s)) for a in x) for s in (1.,.5,.25)))
        options=list(dict.fromkeys(options));guard=[]
        for z in options:
            out=base if not any(z) else d.cold(prefix,program(z))
            guard.append(float(cross_entropy(out,prefix,fit_stop,guard_stop)))
        chosen=min(range(len(options)),key=lambda i:(guard[i],i));z=options[chosen]
        full=d.cold(ids,program(z))
    return full,dict(coordinates=list(z),candidate_coordinates=[list(x) for x in options],guard=guard,surrogate_trace=trace,fit_forwards=1+2*k+len(options)-1,heldout_forwards=1,admitted=bool(chosen))
