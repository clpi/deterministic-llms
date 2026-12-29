"""Joint neural-world / sparse-evidence product lattice.

The latent neural-world coordinate is realized by actual decoder programs or
an analytic causal residual solve, not by interpolation of unexecuted weights.
Every world emits the same family of sparse conditional factors. A single
correlated product-state posterior evolves independently along either axis.
"""
import numpy as np
from corpus_field import Field,merge,NAMES
from tensor_evidence import TensorEvidence
from certified_worlds import decide

WORLD_NAMES=("frozen","all_layer_negative","all_layer_positive","analytic_ridge_1","analytic_ridge_2")

def fit_coupling(likelihood,anchor,strength=64.,iterations=120):
    p=np.asarray(anchor,dtype=float);p=p/p.sum()
    L=np.asarray(likelihood,dtype=float).reshape(-1,p.size);original=p.ravel();w=original.copy()
    if np.any(L<=0) or not np.isfinite(L).all() or strength<=0:raise ValueError("invalid fitting data")
    for _ in range(iterations):
        r=L*w/(L@w)[:,None];v=(r.sum(0)+strength*original)/(len(L)+strength)
        if np.max(np.abs(w-v))<1e-12:w=v;break
        w=v
    return w.reshape(p.shape)

def emissions(atlas,ratio,worlds,ids):
    if worlds.ndim!=3 or worlds.shape[1]!=len(ids) or worlds.shape[2]!=atlas.vocab:raise ValueError("world shape")
    states=[Field(atlas,ratio) for _ in worlds]
    for f in states:f.reveal_initial(int(ids[0]))
    for j in range(len(ids)-1):
        y=int(ids[j+1]);factors=[f.factors(p[j]) for f,p in zip(states,worlds)]
        L=np.array([[z.probability(a,y) for z in fs] for a,fs in factors])
        yield j+1,y,L,factors
        for f in states:f.reveal(y)

def likelihood_matrix(atlas,ratio,worlds,ids):
    return np.stack([L for _,_,L,_ in emissions(atlas,ratio,worlds,ids)])

def evaluate(atlas,ratio,worlds,ids,configs,start=64):
    ev={k:TensorEvidence(np.asarray(c["prior"]).ravel() if c.get("flat") else c["prior"],c["shares"]) for k,c in configs.items()}
    keys=tuple(configs)
    meta=TensorEvidence(np.ones(len(keys)),(0.,))
    losses={k:[] for k in configs};correct={k:0 for k in configs}
    losses["meta"]=[];correct["meta"]=0
    certified=[]
    for j,y,L,fs in emissions(atlas,ratio,worlds,ids):
        if j==start:meta.reset_accounting()
        meta_q=np.zeros(atlas.vocab) if j>=start else None
        meta_w=meta.weights;meta_l=[]
        for g,(k,e) in enumerate(ev.items()):
            wi=configs[k]["worlds"];ix=configs[k]["factors"]
            if j==start:e.reset_accounting()
            w=e.weights.reshape(len(wi),len(ix));l=L[np.ix_(wi,ix)];prob=float(np.sum(w*l));meta_l.append(prob)
            if j>=start:
                q=np.zeros(atlas.vocab);world_parts=[]
                for i,world in enumerate(wi):
                    a,f=fs[world];part=merge(a,[f[t] for t in ix],w[i]);q+=part;world_parts.append(part)
                if k=="all":
                    mass=w.sum(1)
                    decision=decide(mass,lambda i:world_parts[i]/mass[i],atlas.vocab)
                    if decision["token"]!=int(q.argmax()):raise ArithmeticError("anytime argmax mismatch")
                    certified.append(dict(evaluated=len(decision["evaluated"]),available=len(wi),remaining_mass=decision["remaining_mass"]))
                if abs(q.sum()-1)>1e-9 or abs(q[y]-prob)>1e-12:raise ArithmeticError("product emission")
                correct[k]+=int(q.argmax()==y);meta_q+=meta_w[g]*q
            value=-np.log(prob) if configs[k].get("static") else e.reveal(l.ravel() if configs[k].get("flat") else l)
            if j>=start:losses[k].append(float(value))
        value=meta.reveal(np.array(meta_l))
        if j>=start:
            if abs(meta_q.sum()-1)>1e-9 or abs(meta_q[y]-np.exp(-value))>1e-12:raise ArithmeticError("meta emission")
            losses["meta"].append(value);correct["meta"]+=int(meta_q.argmax()==y)
    result={}
    for k,ls in losses.items():
        e=meta if k=="meta" else ev[k]
        v=dict(nll_sum=sum(ls),count=len(ls),correct=correct[k],loss_micro=[round(x*1e6) for x in ls])
        if k=="meta" or not configs[k].get("static"):
            if not e.check():raise ArithmeticError("product regret bound")
            v.update(min_bound_slack=float(np.min(e.leaf_loss+e.bound()-e.loss)),checked_paths=int(e.leaf_loss.size))
            if k=="meta":v["regret_bound"]=dict(zip(keys,e.bound().tolist()))
        if k=="all":v["certified_argmax"]=certified
        result[k]=v
    return result
