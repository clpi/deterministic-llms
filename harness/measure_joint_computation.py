"""Fresh disjoint benchmark of actual deep/analytic worlds and matched controls."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from corpus_field import NAMES,BASE_GROUPS
from joint_computation import WORLD_NAMES,fit_coupling,likelihood_matrix,evaluate
from tensor_evidence import axis_mixture_loss
from measure_corpus_field import data,make_atlas,MODELS,START,load,token_ids,sha
from pretrained_adaptation import PretrainedAtlas
from measure_pretrained_adaptation import atlas_for
from pretrained_portfolio import realize,augment_projection
from deep_reconfiguration import Decoder,bind
from deep_experiment import predictive,metric

def worlds(model,identity,ids):
    r=PretrainedAtlas(model,atlas_for(model,"frozen"),identity);d=Decoder(r)
    path="mlp.act_fn" if model.config.model_type=="llama" else "mlp.act"
    code=(("abs",0),("mean",1),("sub",1,2),("softsign",3),
          ("mul",0,4),("param","strength"),("mul",5,6),("add",0,7))
    template=[(i,path,code,{}) for i in range(d.depth)]
    f,h,_=realize(model,identity,ids,full=False)
    q=augment_projection(f,h,ids[0].numpy())
    out=[f[0]]
    with torch.no_grad():
        for s in (-16,16):
            z=d.cold(ids,bind(template,dict(strength=s)))[0].double().softmax(-1).cpu().numpy()
            out.append(z)
    out.extend((q[-2],q[-1]))
    p=np.maximum(np.stack(out),1e-250);p/=p.sum(-1,keepdims=True)
    return p

def configuration(L,S,prior,wi,ix):
    # Shared data and candidate emissions; compare full reset and separable
    # reset on the same number of worlds and labels.
    a=np.asarray(prior)[np.ix_(wi,ix)];a=a/a.sum()
    l=L[:,:,wi,:][:,:,:,ix];z=S[:,:,wi,:][:,:,:,ix]
    fitted=fit_coupling(l[:,START-1:],a)
    choices=[]
    for prior_name,p in (("factorized",a),("coupled",fitted)):
        for shares,flat in (((0.,0.),False),((.02,.04),False),((.08,.01),False),((.04,.04),False),((.04,),True)):
            v=p.ravel() if flat else p
            losses=[axis_mixture_loss(row.reshape(len(row),-1) if flat else row,v,shares,START) for row in z]
            choices.append(dict(worlds=wi,factors=ix,prior=p.tolist(),shares=list(shares),flat=flat,prior_kind=prior_name,selection_loss=sum(losses)))
    return choices

def main(a):
    torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True);torch.manual_seed(0)
    primary=json.loads(a.primary.read_text());train=data(a.train);val=data(a.validation);test=data(a.test)
    if sha(a.train)!=primary["train_sha256"] or sha(a.test)!=primary["test_sha256"] or sha(a.validation)!=primary["validation_sha256"]:raise ValueError("dataset identity")
    # New length band: no primary/reserve row can be reused.
    excluded=set(primary["excluded_test_rows"])|set(primary["test_rows"])|{i for i,x in enumerate(test) if len(x)>=1600}
    eligible=[i for i,x in enumerate(test) if 1100<=len(x)<1600 and i not in excluded]
    ti=[eligible[(2*j+1)*len(eligible)//(2*a.windows)] for j in range(a.windows)]
    if len(set(ti))!=a.windows:raise ValueError("insufficient disjoint rows")
    training_texts=set(train)
    if any(test[i] in training_texts for i in ti):raise ValueError("exact train overlap")
    # Four existing validation fit rows, four independently chosen selection rows.
    def mids(x,n=4):return [x[(2*j+1)*len(x)//(2*n)] for j in range(n)]
    cal=mids(primary["calibration_rows"]);sel=mids(primary["selection_rows"])
    result=dict(schema="prlm.joint-computation.v1",train_sha256=primary["train_sha256"],validation_sha256=primary["validation_sha256"],test_sha256=primary["test_sha256"],world_names=WORLD_NAMES,factor_names=NAMES,test_rows=ti,calibration_rows=cal,selection_rows=sel,excluded_test_rows=sorted(excluded),models={})
    if a.output.exists():
        old=json.loads(a.output.read_text())
        if any(old[k]!=json.loads(json.dumps(v)) for k,v in result.items() if k!="models"):raise ValueError("resume contract")
        result=old
    def save():a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    for key in MODELS:
        if key.split("/")[-1] not in a.models:continue
        if key in result["models"] and len(result["models"][key]["rows"])==len(ti):continue
        base=primary["models"][key];m,tok,ident=load(a.model_dir,key,MODELS[key]);identity=key+"@"+MODELS[key]+":"+ident["weight_sha256"]
        atlas,ratio,_,_=make_atlas(m,tok,train,m.config.vocab_size)
        cfg=base["configs"]["all"];fprior=cfg["choices"][cfg["selected"]]["prior"]
        prior=np.outer([.50,.125,.125,.125,.125],fprior)
        if key not in result["models"]:
            def matrices(ii):
                values=[]
                for i in ii:
                    ids=token_ids(tok,val[i]);p=worlds(m,identity,ids)
                    values.append(likelihood_matrix(atlas,ratio,p,ids[0].numpy()))
                    print("JOINT CAL",key,i,flush=True)
                return np.array(values)
            L=matrices(cal);S=matrices(sel);groups=dict(all=(list(range(5)),list(range(len(NAMES)))),deep=(list(range(3)),list(range(len(NAMES)))),analytic=([0,3,4],list(range(len(NAMES)))),no_corpus=(list(range(5)),list(BASE_GROUPS["document_only"])))
            candidates={name:configuration(L,S,prior,wi,ix) for name,(wi,ix) in groups.items()}
            cfgs={name:min(c,key=lambda x:x["selection_loss"]) for name,c in candidates.items()}
            # Same-compute independent comparisons (all worlds; each transition architecture qualified separately).
            for name,condition in (("flat_global",lambda c:c["flat"]),("bayes",lambda c:c["shares"]==[0.,0.]),("axis_reset",lambda c:not c["flat"] and c["shares"]!=[0.,0.])):
                cfgs[name]=min((x for x in candidates["all"] if condition(x)),key=lambda x:x["selection_loss"])
            # Identical frozen-corpus field with the previously selected prior and update.
            for name,group in (("frozen_field","all"),("matched_corpus","matched_corpus_mixture")):
                bc=base["configs"][group];fc=bc["choices"][bc["selected"]]
                cfgs[name]=dict(worlds=[0],factors=list(bc["indices"]),prior=[fc["prior"]],shares=[0.,.025 if fc["mode"]=="share" else 0.],static=fc["mode"]=="static")
            result["models"][key]=dict(identity=ident,configs=cfgs,candidates=candidates,rows=[]);save()
        r=result["models"][key];cfgs=r["configs"]
        for idx in ti[len(r["rows"]):]:
            ids=token_ids(tok,test[idx]);t=time.perf_counter();p=worlds(m,identity,ids);compute=time.perf_counter()-t
            t=time.perf_counter();methods=evaluate(atlas,ratio,p,ids[0].numpy(),cfgs)
            elapsed=time.perf_counter()-t
            for k,v in methods.items():v["shared_seconds"]=compute+elapsed
            logp=torch.from_numpy(p[0]).clamp_min(1e-250).log().float()
            methods["frozen"]=metric(torch.from_numpy(p[0]),ids[0])
            methods["predictive"]=metric(predictive(logp,ids[0]),ids[0])
            r["rows"].append(dict(row=idx,tokens=ids[0].tolist(),methods=methods));save()
            print("JOINT TEST",key,idx,{k:round(v["nll_sum"]/v["count"],4) for k,v in methods.items()},flush=True)
        del m,atlas
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("primary","train","validation","test","model-dir","output"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--windows",type=int,default=4);p.add_argument("--models",nargs="+",required=True);main(p.parse_args())
