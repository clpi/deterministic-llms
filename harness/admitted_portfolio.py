"""Portfolio admission of fitted proposals at an explicit evidence cut.

The fitter may use the entire observed prefix. Such factors must not be used
to retrospectively predict tokens within that prefix. The common posterior
starts at the cut, with any admitted proposal as a regular conditional factor.
"""
import numpy as np
from state_portfolio import Leaf,Portfolio,causal_memory

def evaluate(factors,features,ids,start,*,weights,share=0.):
    p=np.asarray(factors,dtype=np.float64);ids=np.asarray(ids)
    if p.ndim!=3 or len(ids)!=p.shape[1] or len(features)!=len(ids) or not 1<=start<len(ids):
        raise ValueError("invalid cut")
    # Equal mass among no-memory and one conditional suffix/associative
    # memory factor per admitted neural realization. Prior declared separately.
    weights=np.asarray(weights,dtype=np.float64).copy()
    if weights.shape!=(len(p),) or (weights<=0).any() or not np.isfinite(weights).all():
        raise ValueError("invalid factor prior")
    weights/=weights.sum()
    leaves=[];prior=[]
    for i,w in enumerate(weights):
        leaves.append(Leaf(i,0,0.));prior.append(.6*w)
        for m in range(4):
            for s in (.04,.16,.32):
                leaves.append(Leaf(i,m,s));prior.append(.4*w/12)
    f=Portfolio(leaves,prior,share)
    losses=[];correct=0
    for j in range(start,len(ids)):
        q=causal_memory(ids[:j],features[:j],p.shape[-1]);prediction=f.predict(p[:,j-1],q)
        losses.append(f.reveal(int(ids[j])));correct+=int(prediction.argmax()==ids[j])
    if not f.check_bound():raise ArithmeticError("admitted-family regret failed")
    return {"nll_sum":sum(losses),"count":len(losses),"correct":correct,"loss_micro":[round(x*1e6) for x in losses],
            "leaf_nll":f.leaf_loss.tolist(),"log_prior_at_cut":f.window_prior.tolist(),"final_posterior":f.predictive_weights().tolist(),
            "viterbi_joint_nll":float(-f.viterbi.max()),"viterbi_slack":f.path_slack(),"checked_leaves":len(f.leaves),
            "min_bound_slack":float(np.min(f.leaf_loss+f.static_bound()-f.loss)),
            "unmixed_factor_nll":[float(f.leaf_loss[i*13]) for i in range(len(p))]}
