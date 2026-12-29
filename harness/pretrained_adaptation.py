"""Frozen pretrained realizations of the same integer Atlas and optimizer.

No model weight is changed. Actual discrete candidates use Frame's integer
composition and common activation-domain binder. Gradient proposals use a
straight-through local relaxation with the exact discrete forward coefficient.
A proposal is never an admission: optimize evaluates its integer state on
observed context before choosing it. Backend-specific unsupported selectors
are rejected, not treated as zero.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
import numpy as np
import torch
import torch.nn.functional as F
from activation_runtime import Frame, integer_scores
from adaptive_compute import Atlas, Observation
from computation_controls import DOMAINS, Control
from parametric_activation import Site, KNOBS, SCALE, canonical


@dataclass(frozen=True)
class Hook:
    layer: int
    operator: str
    module: object
    width: int = 0
    site: str = ""
    query_layout: str = ""


def architecture(model):
    cfg=model.config
    result=[]
    if cfg.model_type=="gpt2":
        layers=model.transformer.h
        for i,l in enumerate(layers):
            result.extend((Hook(i,"activation",l.mlp.act,cfg.n_inner or 4*cfg.n_embd,"ffn.gelu"),
                           Hook(i,"norm",l.ln_1),Hook(i,"norm",l.ln_2),
                           Hook(i,"mixer",l.attn),Hook(i,"ffn",l.mlp),
                           Hook(i,"attention",l.attn.c_attn,cfg.n_embd,"","gpt2")))
        result.append(Hook(-1,"output",model.transformer.ln_f))
    elif cfg.model_type=="gpt_neox":
        for i,l in enumerate(model.gpt_neox.layers):
            result.extend((Hook(i,"activation",l.mlp.act,cfg.intermediate_size,"ffn.gelu"),
                           Hook(i,"norm",l.input_layernorm),Hook(i,"norm",l.post_attention_layernorm),
                           Hook(i,"mixer",l.attention),Hook(i,"ffn",l.mlp),
                           Hook(i,"attention",l.attention.query_key_value,cfg.hidden_size,"","neox")))
        result.append(Hook(-1,"output",model.gpt_neox.final_layer_norm))
    elif cfg.model_type=="llama":
        for i,l in enumerate(model.model.layers):
            result.extend((Hook(i,"activation",l.mlp.act_fn,cfg.intermediate_size,"ffn.swiglu"),
                           Hook(i,"norm",l.input_layernorm),Hook(i,"norm",l.post_attention_layernorm),
                           Hook(i,"mixer",l.self_attn),Hook(i,"ffn",l.mlp),
                           Hook(i,"attention",l.self_attn.q_proj,cfg.hidden_size,"","llama")))
        result.append(Hook(-1,"output",model.model.norm))
    else:
        raise ValueError("unsupported pretrained architecture: "+cfg.model_type)
    if len({id(h.module) for h in result})!=len(result):
        raise ValueError("shared module requires explicit invocation-index selector")
    return tuple(result)


def _matches(rule, hook):
    return (rule.layer is None or rule.layer==hook.layer) and (rule.site is None or rule.site==hook.site)


def _first(output, fn):
    if isinstance(output,tuple):
        return (fn(output[0]),*output[1:])
    if not torch.is_tensor(output):
        raise ValueError("unsupported hook output")
    return fn(output)


class PretrainedAtlas:
    """Backend binding of an Atlas, with exact forward and local derivatives."""
    def __init__(self, model, atlas, identity):
        if type(atlas) is not Atlas or type(identity) is not str or not identity:
            raise ValueError("explicit immutable model identity and Atlas required")
        self.model,self.atlas,self.identity=model.eval(),atlas,identity
        self.hooks=architecture(model)
        self.sites=tuple(Site(h.layer,h.site,h.width) for h in self.hooks if h.operator=="activation")
        self.names=dict(model.named_modules())
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self._validate(atlas.origin)
        for axis in atlas.axes:
            # Validate selector and shape independently of its realized range.
            self._structure(axis.effect)

    def _structure(self, frame):
        for rule in frame.activation.rules:
            if rule.expert is not None or not any(_matches(rule,h) and
                    (rule.channels is None or rule.channels[1]<=h.width)
                    for h in self.hooks if h.operator=="activation"):
                raise ValueError("unsupported pretrained activation selector")
        for c in frame.controls:
            if c.operator=="lexical_memory" and c.layer in (None,-1):continue
            if not any(h.operator==c.operator and (c.layer is None or c.layer==h.layer) for h in self.hooks):
                raise ValueError("unsupported pretrained control: "+c.operator)
        for w in (*frame.weights,*frame.factors):
            module=self.names.get(w.name)
            if module is None or not (isinstance(module,torch.nn.Linear) or
                                      type(module).__name__=="Conv1D"):
                raise ValueError("weight directions require a named untied linear projection")
            if module.weight is self.model.get_input_embeddings().weight:
                raise ValueError("tied embedding projection requires joint embedding semantics")
            if hasattr(w,"index") and w.index>=module.weight.numel():
                raise ValueError("weight index out of range")
            if hasattr(w,"left") and ((len(w.left),len(w.right))!=tuple(module.weight.shape)
                                     or any(v not in (-SCALE,0,SCALE) for v in (*w.left,*w.right))):
                raise ValueError("pretrained fused factor needs integral unit-sign basis")

    def _validate(self,frame):
        self._structure(frame)
        bound=frame.activation.bind_sites(self.sites)
        controls={}
        for c in frame.controls:
            if c.operator=="lexical_memory":
                key=(-1,c.operator);controls[key]=controls.get(key,0)+c.ticks
                continue
            for h in self.hooks:
                if h.operator==c.operator and (c.layer is None or c.layer==h.layer):
                    key=h.layer,h.operator
                    # norm maps to two modules but represents one site.
                    controls.setdefault(key,0)
                    if h==next(v for v in self.hooks if (v.layer,v.operator)==key):
                        controls[key]+=c.ticks
        for (l,op),value in controls.items():
            lower,upper=DOMAINS[op]
            if not lower<=value<=upper:
                raise ValueError("pretrained composed control outside domain")
        # Exact aggregate weight tick bounds, including sparse+rank overlaps.
        by_name={}
        for w in frame.weights:
            v=by_name.setdefault(w.name,np.zeros(tuple(self.names[w.name].weight.shape),np.int64))
            v.flat[w.index]+=w.ticks
        for w in frame.factors:
            v=by_name.setdefault(w.name,np.zeros(tuple(self.names[w.name].weight.shape),np.int64))
            v+=w.ticks*np.outer(np.asarray(w.left)//SCALE,np.asarray(w.right)//SCALE)
        if any(np.max(np.abs(v))>1024 for v in by_name.values()):
            raise ValueError("composed pretrained weight delta outside domain")
        return bound,controls

    @contextmanager
    def realize(self, state, tangent=None):
        frame=self.atlas.frame(state)
        bound,controls=self._validate(frame)
        if tangent is not None and (tangent.ndim!=1 or len(tangent)!=len(state) or not tangent.requires_grad):
            raise ValueError("invalid tangent")
        zero=None if tangent is None else (tangent-tangent.detach())/(SCALE*SCALE)
        handles=[]
        def exact(value, x):
            if value is None:
                return None
            return torch.as_tensor(np.array(value,copy=True),device=x.device,dtype=x.dtype)
        def control(h,x):
            value=controls.get((h.layer,h.operator),0)/SCALE
            if zero is None:
                return value
            delta=sum(zero[i]*sum(c.ticks for c in axis.effect.controls
                         if c.operator==h.operator and (c.layer is None or c.layer==h.layer))
                      for i,axis in enumerate(self.atlas.axes))
            return value+delta.to(x.device,x.dtype)
        def coeff(h,x,k):
            row=bound.coefficients(h.layer,h.site)
            value=exact(None if row is None else row[KNOBS.index(k)],x)
            if zero is None:
                return value
            for i,axis in enumerate(self.atlas.axes):
                for r in axis.effect.activation.rules:
                    if r.knob==k and _matches(r,h):
                        term=zero[i]*r.ticks
                        if r.channels is not None:
                            a,b=r.channels
                            mask=x.new_zeros(h.width);mask[a:b]=1
                            term=term*mask
                        value=term if value is None else value+term
            return value
        try:
            for h in self.hooks:
                if h.operator=="activation":
                    active=bound.coefficients(h.layer,h.site) is not None
                    grad_active=zero is not None and any(_matches(r,h) for a in self.atlas.axes for r in a.effect.activation.rules)
                    if not active and not grad_active:
                        continue
                    def pre(module,args,h=h):
                        x=args[0]; a=coeff(h,x,"slope");b=coeff(h,x,"shift")
                        if a is not None: x=x*(1+a)
                        if b is not None: x=x+b
                        return (x,*args[1:])
                    def post(module,args,y,h=h):
                        x=args[0]
                        gain=coeff(h,x,"gain")
                        if gain is not None:y=y*(1+gain)
                        for name,fn in (("linear",lambda:x),("relu",lambda:F.relu(x)),
                                        ("tanh",lambda:torch.tanh(x)),("hinge",lambda:F.relu(x-(coeff(h,x,"knot") if coeff(h,x,"knot") is not None else 0)))):
                            v=coeff(h,x,name)
                            if v is not None: y=y+v*fn()
                        return y
                    handles.extend((h.module.register_forward_pre_hook(pre),h.module.register_forward_hook(post)))
                else:
                    active=controls.get((h.layer,h.operator),0)
                    grad_active=zero is not None and any(c.operator==h.operator and (c.layer is None or c.layer==h.layer)
                                      for a in self.atlas.axes for c in a.effect.controls)
                    if not active and not grad_active: continue
                    def post(module,args,y,h=h):
                        def adapt(x):
                            v=1+control(h,x)
                            if h.query_layout=="gpt2":
                                return torch.cat((x[...,:h.width]*v,x[...,h.width:]),dim=-1)
                            if h.query_layout=="neox":
                                shape=x.shape
                                qkv=x.reshape(*shape[:-1],self.model.config.num_attention_heads,3,-1)
                                return torch.cat((qkv[...,:1,:]*v,qkv[...,1:,:]),dim=-2).reshape(shape)
                            return x*v
                        return _first(y,adapt)
                    handles.append(h.module.register_forward_hook(post))
            # Fused delta linear operators; never materialize or mutate model weights.
            sources=(frame,) if tangent is None else (frame,*(a.effect for a in self.atlas.axes))
            for name in sorted({w.name for f in sources for w in (*f.weights,*f.factors)}):
                module=self.names[name]
                def weight_delta(module,args,y,name=name):
                    x=args[0]; transpose=type(module).__name__!="Conv1D"
                    delta=torch.zeros_like(y)
                    for n,source in enumerate(sources):
                        def amplitude(w):
                            return w.ticks/SCALE if n==0 else zero[n-1]*w.ticks
                        for w in source.weights:
                            if w.name!=name:continue
                            i,j=divmod(w.index,module.weight.shape[1])
                            if transpose:i,j=j,i
                            # Out-of-place scatter preserves gradients.
                            basis=F.one_hot(torch.tensor(j,device=x.device),y.shape[-1]).to(x.dtype)
                            delta=delta+(x[...,i,None]*basis)*amplitude(w)
                        for w in source.factors:
                            if w.name!=name:continue
                            a,b=(w.right,w.left) if transpose else (w.left,w.right)
                            a=x.new_tensor(a)/SCALE;b=x.new_tensor(b)/SCALE
                            delta=delta+(x@a)[...,None]*b*amplitude(w)
                    return y+delta
                handles.append(module.register_forward_hook(weight_delta))
            yield
        finally:
            for h in reversed(handles):h.remove()

    def logits(self, ids, state, tangent=None):
        # A discrete candidate is always checked through Atlas.frame.
        with self.realize(state,tangent):
            row=self.model(input_ids=ids,use_cache=False).logits.float()
        return self.mix(row,ids,state,tangent)

    def mix(self,row,ids,state,tangent=None):
        # A distinct distribution-level memory operator using the common
        # coordinate law. Only already-visible tokens contribute, including
        # the token at each prediction boundary.
        ticks=sum(c.ticks for c in self.atlas.frame(state).controls if c.operator=="lexical_memory")
        w=ticks/SCALE
        if tangent is not None:
            direction=[sum(c.ticks for c in a.effect.controls if c.operator=="lexical_memory") for a in self.atlas.axes]
            if any(direction):
                w=w+((tangent-tangent.detach())*tangent.new_tensor(direction)).sum()/(SCALE*SCALE)
        if not torch.is_tensor(w) and w==0:return row
        counts=F.one_hot(ids,row.shape[-1]).cumsum(dim=1).to(row.dtype)
        probability=counts/torch.arange(1,ids.shape[1]+1,device=ids.device,dtype=row.dtype)[None,:,None]
        return torch.log((row.softmax(-1)*(1-w)+probability*w).clamp_min(torch.finfo(row.dtype).tiny))


def decoder_parts(model):
    """The same decoder boundaries for fixed suffix and branched replay."""
    if model.config.model_type=="gpt2":
        return model.transformer.h,model.transformer.ln_f,model.lm_head,"transformer.h."
    if model.config.model_type=="gpt_neox":
        return (model.gpt_neox.layers,model.gpt_neox.final_layer_norm,
                model.get_output_embeddings(),"gpt_neox.layers.")
    if model.config.model_type=="llama":
        return model.model.layers,model.model.norm,model.lm_head,"model.layers."
    raise ValueError("unsupported decoder")


class FrozenPrefix:
    """Exact suffix specialization over a fixed observed context.

    Retain the actual inputs of each decoder layer and final norm from one
    unmodulated forward. No KV reconstruction, attention approximation, or
    gradient through the retained cut. All supported controls have explicit
    earliest dependencies; unknown weight module locations fall back cold.
    """
    def __init__(self,realizer,ids):
        self.realizer=realizer;self.ids=ids.detach().clone()
        model=realizer.model
        self.layers,self.norm,self.head,self.prefix=decoder_parts(model)
        self.calls={}
        handles=[]
        try:
            for i,layer in enumerate((*self.layers,self.norm)):
                def capture(module,args,kwargs,i=i):
                    self.calls[i]=(args,dict(kwargs))
                handles.append(layer.register_forward_pre_hook(capture,with_kwargs=True))
            with torch.no_grad():
                self.baseline=model(input_ids=self.ids,use_cache=False).logits.float()
        finally:
            for h in handles:h.remove()
        if set(self.calls)!=set(range(len(self.layers)+1)):
            raise ValueError("incomplete decoder cut")
        self.layer_calls=len(self.layers)
        self.readouts=1

    def earliest(self,state):
        frame=self.realizer.atlas.frame(state)
        n=len(self.layers);affected=[]
        for r in frame.activation.rules:
            affected.append(0 if r.layer is None else r.layer)
        for r in frame.controls:
            affected.append(n+1 if r.operator=="lexical_memory" else n if r.operator=="output" else 0 if r.layer is None else r.layer)
        for w in (*frame.weights,*frame.factors):
            if w.name.startswith(self.prefix):
                affected.append(int(w.name[len(self.prefix):].split(".")[0]))
            else:
                affected.append(0)
        return min(affected,default=n+1)

    def logits(self,state,*,force_cold=False):
        self.realizer._validate(self.realizer.atlas.frame(state))
        n=len(self.layers);start=self.earliest(state)
        if force_cold or start==0:
            self.layer_calls+=n;self.readouts+=1
            return self.realizer.logits(self.ids,state)
        if start>n:return self.realizer.mix(self.baseline,self.ids,state)
        def hidden(args,kwargs):
            return args[0] if args else kwargs["hidden_states"]
        def invoke(module,args,kwargs,x):
            if args:return module(x,*args[1:],**kwargs)
            return module(**{**kwargs,"hidden_states":x})
        with torch.no_grad(),self.realizer.realize(state):
            x=hidden(*self.calls[start])
            for i in range(start,n):
                y=invoke(self.layers[i],*self.calls[i],x)
                x=y[0] if isinstance(y,tuple) else y
                self.layer_calls+=1
            x=invoke(self.norm,*self.calls[n],x)
            self.readouts+=1
            return self.realizer.mix(self.head(x).float(),self.ids,state)


def cross_entropy(row,ids,start,stop):
    return F.cross_entropy(row[:,start-1:stop-1,:].reshape(-1,row.shape[-1]),
                           ids[:,start:stop].reshape(-1))


class PretrainedProblem:
    """Optimize on an already-observed prefix; held-out continuation is absent."""
    def __init__(self,realizer,ids,split,*,robust=False):
        if ids.ndim!=2 or ids.shape[0]!=1 or not 2<=split<=ids.shape[1]-2:
            raise ValueError("proper gradient-fit and guard split required")
        self.realizer,self.atlas=realizer,realizer.atlas
        self.ids,self.split=ids.detach().clone(),split
        self.robust=robust;self.baseline_guard=None
        self.trials,self.failures={},{}
        self.work={"candidate_forwards":0,"gradient_forwards":0,"backwards":0,"candidate_layer_calls":0,"candidate_readouts":0}
        self.cut=None
    def receipt_context(self):
        return {"model":self.realizer.identity,
                "prefix":hashlib.sha256(self.ids.cpu().numpy().tobytes()).hexdigest(),
                "objective":"observed-guard-robust-micro" if self.robust else "observed-guard-nll-micro","split":self.split,"backend":"torch","score_evidence":"top2-final-logits"}
    def evaluate(self,z):
        if z in self.trials:return self.trials[z][0]
        if z in self.failures:return None
        try:self.realizer._validate(self.atlas.frame(z))
        except ValueError as exc:
            self.failures[z]=str(exc);return None
        with torch.no_grad():
            if self.cut is None:
                self.cut=FrozenPrefix(self.realizer,self.ids)
            row=self.cut.logits(z)
            loss=cross_entropy(row,self.ids,self.split,self.ids.shape[1])
            mid=(self.split+self.ids.shape[1])//2
            halves=(float(cross_entropy(row,self.ids,self.split,mid)),float(cross_entropy(row,self.ids,mid,self.ids.shape[1])))
            if self.baseline_guard is None:self.baseline_guard=halves
        self.work["candidate_forwards"]+=1
        self.work["candidate_layer_calls"]=self.cut.layer_calls
        self.work["candidate_readouts"]=self.cut.readouts
        if not torch.isfinite(loss):raise ValueError("nonfinite pretrained loss")
        # Receipt holds actual guard objective, token and margin rather than
        # megabytes of vocabulary rows; logits are not a synthesized prediction.
        values,indices=torch.topk(row[0,-1],2)
        scores=tuple(int(v) for v in integer_scores(values.cpu().numpy()))
        objective=(round(float(loss)*1_000_000),)
        if self.robust:objective=(sum(a>b+1e-6 for a,b in zip(halves,self.baseline_guard)),*objective)
        obs=Observation(objective,scores,tuple(int(x) for x in indices))
        self.trials[z]=(obs,z)
        return obs
    def profile_memory(self,center,index):
        # Enumerate the scalar conditional chart using captured target
        # probabilities. No held-out target is available, and no extra neural
        # forward per cache tick. Admission re-realizes the selected candidate.
        axis=self.atlas.axes[index]
        if axis.lower!=0 or any(a.effect.activation.rules or a.effect.weights or a.effect.factors
                or a.effect.controls!=(Control("lexical_memory",SCALE),) for a in (axis,)):
            raise ValueError("profiling requires an independent lexical memory coordinate")
        zero=list(center);zero[index]=0
        with torch.no_grad():
            row=self.cut.logits(tuple(zero))
            self.work["candidate_layer_calls"]=self.cut.layer_calls
            self.work["candidate_readouts"]=self.cut.readouts
            self.work["profile_calls"]=self.work.get("profile_calls",0)+1
            j=torch.arange(self.split,self.ids.shape[1],device=self.ids.device)
            target=self.ids[0,j]
            p=row[0,j-1].softmax(-1).gather(-1,target[:,None]).flatten().double()
            q=torch.stack([(self.ids[0,:int(k)]==t).float().mean() for k,t in zip(j,target)]).double()
            states=[];weights=[]
            for tick in range(axis.lower,axis.upper+1):
                z=list(center);z[index]=tick;z=tuple(z)
                if self.atlas.admitted(z):states.append(z);weights.append(tick/SCALE)
            w=torch.tensor(weights,dtype=torch.float64)[:,None]
            losses=-torch.log((1-w)*p[None,:]+w*q[None,:])
            self.work["profile_points"]=self.work.get("profile_points",0)+len(states)
            losses=losses.cpu().numpy()
            base=self.baseline_guard
            mid=(self.split+self.ids.shape[1])//2-self.split
            def key(i):
                x=losses[i]
                violations=int(x[:mid].mean()>base[0]+1e-6)+int(x[mid:].mean()>base[1]+1e-6) if self.robust else 0
                return violations,round(float(x.mean())*1e6),sum(abs(a-b) for a,b in zip(states[i],center)),states[i]
            return states[min(range(len(states)),key=key)]

    def accept(self,z):return self.trials[z][1]
    def gradient(self,z):
        tangent=torch.tensor(z,dtype=torch.float32,device=self.ids.device,requires_grad=True)
        row=self.realizer.logits(self.ids,z,tangent)
        loss=cross_entropy(row,self.ids,1,self.split)
        grad,=torch.autograd.grad(loss,tangent)
        self.work["gradient_forwards"]+=1; self.work["backwards"]+=1
        if not torch.isfinite(grad).all():raise ValueError("nonfinite tangent")
        return tuple(float(x) for x in grad.detach().cpu())


@dataclass(frozen=True)
class GradientStep:
    """Bounded normalized steepest-descent proposal; exact guard admission."""
    radius:int=32
    def propose_problem(self,problem,center,observation,attempt):
        if type(self.radius) is not int or not 1<=self.radius<=256:
            raise ValueError("invalid gradient radius")
        gradient=problem.gradient(center)
        size=max(map(abs,gradient))
        if not size:return
        for step in (self.radius,max(1,self.radius//2)):
            q=tuple(min(a.upper,max(a.lower,z-round(step*g/size)))
                    for a,z,g in zip(problem.atlas.axes,center,gradient))
            yield q


@dataclass(frozen=True)
class ProfileMemory:
    coordinate:int
    def propose_problem(self,problem,center,observation,attempt):
        yield problem.profile_memory(center,self.coordinate)


def evaluate_held_out(realizer,ids,state,start):
    """Only call after selection. Compute exact teacher-forced metrics."""
    with torch.no_grad():
        row=realizer.logits(ids,state)
        targets=ids[:,start:]
        logits=row[:,start-1:-1,:]
        losses=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),targets.reshape(-1),reduction="none")
        return {"nll_sum":float(losses.double().sum()),"count":targets.numel(),
                "correct":int((logits.argmax(-1)==targets).sum()),
                "loss_micro":[round(float(v)*1_000_000) for v in losses.cpu()]}
