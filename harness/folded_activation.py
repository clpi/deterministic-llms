"""Fit and lower g * phi(s * x + b) at every pretrained MLP.

Trainable coordinates, discrete register programs and materialized weights
describe the same real-valued map. Floating-point operation order differs.
Use an exclusive eval-mode model during a temporary installation.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F

from deep_reconfiguration import Edit
from parametric_activation import SCALE
from pretrained_adaptation import decoder_parts


def sites(model):
    layers = decoder_parts(model)[0]
    before, act, after = {
        "gpt2": ("c_fc","act","c_proj"),
        "gpt_neox": ("dense_h_to_4h","act","dense_4h_to_h"),
        "llama": ("gate_proj","act_fn","down_proj"),
    }[model.config.model_type]
    for i,layer in enumerate(layers):
        yield i, layer.mlp, before, act, after


def transposed(module):
    if isinstance(module,nn.Linear):
        return False
    if type(module).__name__ == "Conv1D":
        return True
    raise ValueError("unsupported projection")


def width(module):
    return module.weight.size(1 if transposed(module) else 0)


@dataclass(frozen=True)
class Warp:
    """One signed tick triple per intermediate channel, relative to identity."""
    ticks: tuple

    def __post_init__(self):
        if type(self.ticks) is not tuple or not self.ticks:
            raise ValueError("empty warp")
        for rows in self.ticks:
            if (type(rows) is not tuple or len(rows)!=3 or
                    any(type(r) is not tuple or not r or len(r)!=len(rows[0]) for r in rows)
                    or any(type(v) is not int or abs(v)>SCALE for r in rows for v in r)):
                raise ValueError("invalid warp coefficients")

    @classmethod
    def from_params(cls, params):
        return cls(tuple(tuple(tuple(row) for row in (p.detach()*SCALE).round().long().tolist())
                         for p in params))

    def bindings(self, model):
        blocks = list(sites(model))
        if len(blocks) != len(self.ticks):
            raise ValueError("wrong number of layers")
        for i,mlp,pre,act,post in blocks:
            if len(self.ticks[i][0]) != width(getattr(mlp,pre)):
                raise ValueError("wrong activation width")
            yield i,mlp,pre,act,post,self.ticks[i]

    def program(self, model):
        """Lower to the existing interpreter for switching and inverse search."""
        edits = []
        for i,_,pre,act,_,(s,b,g) in self.bindings(model):
            def factor(values):
                return ("vector",*(SCALE+x for x in values))
            edits.append(Edit(i,"mlp."+pre,(factor(s),("mul",0,1),("vector",*b),("add",2,3))))
            edits.append(Edit(i,"mlp."+act,(factor(g),("mul",0,1))))
        return tuple(edits)

    @torch.no_grad()
    def compile(self, model, residual=(), level=256):
        """Materialize output scaling before phi and input scaling after phi.

        In SwiGLU the diagonal gain commutes with the other elementwise gate.
        Bias tensors are synthesized for normally bias-free gate projections.
        """
        if residual and len(residual)!=len(self.ticks):
            raise ValueError("wrong residual depth")
        replacements = []
        for i,mlp,pre,_,post,rows in self.bindings(model):
            a,d = getattr(mlp,pre),getattr(mlp,post)
            s,b,g = a.weight.new_tensor(rows)/SCALE
            s,g = 1+s,1+g
            aw = a.weight*(s[None,:] if transposed(a) else s[:,None])
            ab = b if a.bias is None else a.bias*s+b
            weight = d.weight
            if residual:
                left,right = residual[i]
                delta = (left@right)*(level/SCALE)
                weight = weight+(delta if transposed(d) else delta.T)
            dw = weight*(g[:,None] if transposed(d) else g[None,:])
            replacements.extend(((a,"weight",aw),(a,"bias",ab),(d,"weight",dw)))
        return Compiled(model,replacements)


class Compiled:
    def __init__(self,model,replacements):
        if model.training:
            raise ValueError("eval mode required")
        self.model = model
        self.parameters = []
        aliases = set()
        for module,name,value in replacements:
            old = getattr(module,name)
            if old is not None:
                if (id(old) in aliases or old.shape != value.shape or old.requires_grad):
                    raise ValueError("invalid or unfrozen parameter")
                aliases.add(id(old))
            if not torch.isfinite(value).all():
                raise ValueError("nonfinite parameter")
            self.parameters.append((module,name,old,nn.Parameter(value,requires_grad=False)))

    @contextmanager
    def active(self):
        if self.model.training or any(getattr(m,k) is not old for m,k,old,_ in self.parameters):
            raise ValueError("model parameters changed or already active")
        installed = []
        try:
            for module,name,old,new in self.parameters:
                setattr(module,name,new)
                installed.append((module,name,old))
            yield self.model
        finally:
            for module,name,old in reversed(installed):
                setattr(module,name,old)

    def bytes(self):
        return sum(v.numel()*v.element_size() for _,_,_,v in self.parameters)


class Fit:
    """Equal-update comparison on a frozen checkpoint, using the same split."""
    def __init__(self, model, kind):
        self.model,self.kind = model,kind
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("frozen eval model required")
        self.params = []
        generator = torch.Generator().manual_seed(36)
        for _,mlp,pre,_,post in sites(model):
            ref = getattr(mlp,pre).weight
            if kind == "warp":
                self.params.append(nn.Parameter(ref.new_zeros(3,width(getattr(mlp,pre)))))
            elif kind == "gain":
                self.params.append(nn.Parameter(ref.new_zeros(width(getattr(mlp,pre)))))
            elif kind == "lora":
                down = getattr(mlp,post)
                n,m = down.weight.shape if transposed(down) else down.weight.T.shape
                self.params.extend((nn.Parameter(torch.randn(n,4,generator=generator).to(ref)/math.sqrt(n)),
                                    nn.Parameter(ref.new_zeros(4,m))))
            else:
                raise ValueError("unknown fit")

    @contextmanager
    def active(self):
        handles = []
        try:
            for i,mlp,pre,act,post in sites(self.model):
                if self.kind == "warp":
                    s,b,g = self.params[i].unbind()
                    def before(_,args,y,s=s,b=b):
                        return y*(1+s)+b
                    def after(_,args,y,g=g):
                        return y*(1+g)
                    handles.append(getattr(mlp,pre).register_forward_hook(before))
                    handles.append(getattr(mlp,act).register_forward_hook(after))
                elif self.kind == "gain":
                    def scale(_,args,y,g=self.params[i]):
                        return y*(1+g)
                    handles.append(getattr(mlp,act).register_forward_hook(scale))
                else:
                    a,b = self.params[2*i:2*i+2]
                    def low_rank(_,args,y,a=a,b=b):
                        return y+(args[0]@a)@b
                    handles.append(getattr(mlp,post).register_forward_hook(low_rank))
            yield self.model
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def compile(self):
        if self.kind == "warp":
            return Warp.from_params(self.params).compile(self.model)
        if self.kind == "gain":
            values = []
            for i,mlp,_,_,post in sites(self.model):
                layer = getattr(mlp,post)
                factor = 1+self.params[i]
                weight = layer.weight*(factor[:,None] if transposed(layer) else factor[None,:])
                values.append((layer,"weight",weight))
            return Compiled(self.model,values)
        values = []
        for i,mlp,_,_,post in sites(self.model):
            layer = getattr(mlp,post)
            delta = self.params[2*i]@self.params[2*i+1]
            values.append((layer,"weight",layer.weight+(delta if transposed(layer) else delta.T)))
        return Compiled(self.model,values)


class Prompt:
    """Four learned input embeddings. Step zero is the unextended checkpoint."""
    def __init__(self,model,fit):
        self.model = model
        self.params = [nn.Parameter(model.get_input_embeddings()(fit[0,:4]).detach().clone())]
        self.enabled = True

    @contextmanager
    def active(self):
        yield self if self.enabled else self.model

    def compile(self):
        return self

    def __call__(self,input_ids,use_cache):
        tokens = self.model.get_input_embeddings()(input_ids)
        prompt = self.params[0].expand(len(tokens),-1,-1)
        result = self.model(inputs_embeds=torch.cat((prompt,tokens),1),use_cache=use_cache)
        result.logits = result.logits[:,prompt.shape[1]:]
        return result


def logits(model, ids):
    return model(input_ids=ids,use_cache=False).logits.float()


def loss(model, ids):
    z = logits(model,ids)[:,:-1]
    return F.cross_entropy(z.flatten(0,1),ids[:,1:].flatten())


def train(model,kind,fit,guard):
    """One epoch, saving the lowest guard NLL including the neutral setting."""
    learner = Prompt(model,fit) if kind=="prompt" else Fit(model,kind)
    rates = dict(warp=.004,gain=.004,lora=.001,prompt=.02)
    opt = torch.optim.AdamW(learner.params,lr=rates[kind])
    checks = []
    best = None

    @torch.no_grad()
    def checkpoint(step):
        nonlocal best
        if kind=="prompt":
            learner.enabled = step!=0
        with learner.compile().active() as current:
            score = sum(float(loss(current,b))*len(b) for b in guard.split(2))/len(guard)
        if not math.isfinite(score):
            raise ValueError("nonfinite guard")
        checks.append((step,score))
        if best is None or score < best[0]:
            best = score,step,[p.detach().clone() for p in learner.params]
    checkpoint(0)
    if kind=="prompt":
        learner.enabled = True
    batches = fit.split(2)
    for step,batch in enumerate(batches,1):
        opt.zero_grad(set_to_none=True)
        with learner.active() as current:
            objective = loss(current,batch)
            objective.backward()
        torch.nn.utils.clip_grad_norm_(learner.params,1.,error_if_nonfinite=True)
        opt.step()
        if step in (8,16,len(batches)):
            checkpoint(step)
    with torch.no_grad():
        for p,q in zip(learner.params,best[2]):
            p.copy_(q)
    if kind=="prompt":
        learner.enabled = best[1]!=0
    return learner,dict(steps=len(batches),guard=checks,selected=best[1],
                        coordinates=sum(p.numel() for p in learner.params))
