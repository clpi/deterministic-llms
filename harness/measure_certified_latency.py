"""Actual deterministic lazy-vs-full decoder execution, not simulated FLOPs."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from corpus_field import Field,merge
from tensor_evidence import TensorEvidence
from certified_worlds import decide
from measure_corpus_field import data,make_atlas,MODELS,START,load,token_ids,sha
from measure_joint_computation import worlds
from pretrained_adaptation import PretrainedAtlas
from measure_pretrained_adaptation import atlas_for
from pretrained_portfolio import realize,augment_projection
from deep_reconfiguration import Decoder,bind

def normalized(p):
    p=np.maximum(np.asarray(p,dtype=float),1e-250);return p/p.sum()
def clone(f):
    import copy
    x=copy.copy(f);x.prefix=f.prefix.copy();x.context=f.context.copy();x.segments=[s.copy() for s in f.segments];x.expected=f.expected.copy();x.surprise=f.surprise.copy();x.pending=None
    return x

class Executor:
    def __init__(self,model,identity,ids,observed_stop,states,w,indices):
        self.model=model;self.identity=identity;self.ids=ids;self.observed_stop=observed_stop;self.states=states;self.w=w;self.indices=indices;self.base=None;self.projections=None;self.calls=0
        self.d=Decoder(PretrainedAtlas(model,atlas_for(model,"frozen"),identity))
        path="mlp.act_fn" if model.config.model_type=="llama" else "mlp.act"
        code=(("abs",0),("mean",1),("sub",1,2),("softsign",3),("mul",0,4),("param","strength"),("mul",5,6),("add",0,7))
        template=[(i,path,code,{}) for i in range(self.d.depth)]
        self.programs=[bind(template,dict(strength=s)) for s in (-16,16)]
    def realized(self,i):
        if i in (0,3,4):
            if self.base is None:
                self.base,self.h,_=realize(self.model,self.identity,self.ids,full=False);self.calls+=1
            if i==0:return normalized(self.base[0,-1])
            if self.projections is None:self.projections=augment_projection(self.base,self.h,self.ids[0].numpy(),observed_stop=self.observed_stop)
            return normalized(self.projections[-2 if i==3 else -1,-1])
        with torch.no_grad():p=self.d.cold(self.ids,self.programs[i-1])[0,-1].double().softmax(-1).numpy()
        self.calls+=1
        return normalized(p)
    def distribution(self,i):
        state=clone(self.states[i]);a,f=state.factors(self.realized(i));row=self.w[i]
        return merge(a,[f[j] for j in self.indices],row/row.sum())

def one(model,tok,identity,atlas,ratio,c,text):
    ids=token_ids(tok,text)[:,:START];p=worlds(model,identity,ids)
    ev=TensorEvidence(c["prior"],c["shares"] if not c.get("flat") else (0.,0.))
    if c.get("flat"):raise ValueError("joint state required for latency")
    states=[Field(atlas,ratio) for _ in p];indices=c["factors"];tokens=ids[0].numpy()
    for f in states:f.reveal_initial(int(tokens[0]))
    for j,y in enumerate(tokens[1:],1):
        L=[]
        for k,f in enumerate(states):
            a,fs=f.factors(p[k,j-1]);L.append([fs[i].probability(a,int(y)) for i in indices]);f.reveal(int(y))
        ev.reveal(np.array(L))
    w=ev.weights
    # One deterministic generated token moves to a new visible context;
    # posterior and observed likelihood record remain unchanged.
    first=np.zeros(atlas.vocab)
    for k,f in enumerate(states):
        a,fs=f.factors(p[k,-1]);first+=merge(a,[fs[i] for i in indices],w[k])
    y=int(first.argmax())
    for f in states:f.generated(y)
    ids=torch.cat((ids,ids.new_tensor([[y]])),dim=1);mass=w.sum(1)
    def full():
        e=Executor(model,identity,ids,START,states,w,indices);q=np.zeros(atlas.vocab)
        for i in range(len(w)):q+=mass[i]*e.distribution(i)
        return int(q.argmax()),e.calls
    def stopped():
        e=Executor(model,identity,ids,START,states,w,indices)
        decision=decide(mass,e.distribution,atlas.vocab)
        return decision,e.calls
    # Paired and alternating order, exact same causal boundary. CPU timing.
    runs=[]
    for trial in range(2):
        observed={}
        for mode,fn in (("full",full),("lazy",stopped)) if trial==0 else (("lazy",stopped),("full",full)):
            t=time.perf_counter();v,calls=fn();observed[mode]=dict(result=v,calls=calls,seconds=time.perf_counter()-t)
        if observed["full"]["result"]!=observed["lazy"]["result"]["token"]:raise ArithmeticError("actual argmax divergence")
        runs.append(observed)
    return dict(generated_prefix_token=y,world_mass=mass.tolist(),trials=runs)
def main(a):
    torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True);torch.manual_seed(0)
    j=json.loads(a.joint.read_text());train=data(a.train);test=data(a.test)
    if sha(a.train)!=j["train_sha256"] or sha(a.test)!=j["test_sha256"]:raise ValueError("data hash")
    result=dict(schema="prlm.certified-world-latency.v1",test_rows=j["test_rows"],threads=a.threads,models={})
    def save():a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    for key,r in j["models"].items():
        if key.split("/")[-1] not in a.models:continue
        m,tok,ident=load(a.model_dir,key,MODELS[key]);identity=key+"@"+MODELS[key]+":"+ident["weight_sha256"]
        atlas,ratio,_,_=make_atlas(m,tok,train,m.config.vocab_size)
        record=result["models"][key]=dict(identity=ident,rows=[])
        for idx in j["test_rows"]:
            record["rows"].append(dict(row=idx,**one(m,tok,identity,atlas,ratio,r["configs"]["axis_reset"],test[idx])));save()
            print("LAZY",key,idx,[(round(v["full"]["seconds"],3),round(v["lazy"]["seconds"],3),v["full"]["calls"],v["lazy"]["calls"],len(v["lazy"]["result"]["evaluated"])) for v in record["rows"][-1]["trials"]],flush=True)
        del m,atlas
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("joint","train","test","model-dir","output"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--models",nargs="+",required=True);p.add_argument("--threads",type=int,default=2);main(p.parse_args())
