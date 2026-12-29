"""Portable tick recipes and live deterministic switching on pinned models."""
import argparse
from contextlib import nullcontext
import base64
import hashlib
import json
from pathlib import Path
import zlib

import torch

from causal_readout import Readout, vocabulary
from deep_reconfiguration import Decoder, pick
from folded_activation import Warp, logits, sites, width


def encode_recipe(identity, warp, readout, residual=()):
    def pack(t):
        data = t.contiguous().numpy().tobytes()
        return base64.b64encode(zlib.compress(data,9)).decode("ascii")
    def quantize(t):
        step = max(float(t.detach().abs().max())/127,1e-12)
        return [step,pack((t.detach()/step).round().clamp(-127,127).to(torch.int8))]
    return dict(residual=[[quantize(a),quantize(b)] for a,b in residual],schema="prlm.folded.v1",identity=identity,
                channels=pack(torch.tensor(warp.ticks,dtype=torch.int16)),
                groups_sha256=hashlib.sha256(readout.groups.numpy().tobytes()).hexdigest(),
                bias=pack(readout.bias),pair=pack(readout.pair),coeff=pack(readout.coeff))


def decode_recipe(data,identity,model,groups):
    if (data["schema"] != "prlm.folded.v1" or data["identity"] != identity or
        data["groups_sha256"] != hashlib.sha256(groups.numpy().tobytes()).hexdigest()):
        raise ValueError("recipe identity mismatch")

    def unpack(key,dtype,*shape,blob=None):
        import math
        length = math.prod(shape)*torch.empty((),dtype=dtype).element_size()
        stream = zlib.decompressobj()
        binary = stream.decompress(base64.b64decode(data[key] if blob is None else blob,validate=True),length+1)
        if len(binary)!=length or not stream.eof or stream.unused_data:
            raise ValueError("malformed recipe")
        x = torch.frombuffer(bytearray(binary),dtype=dtype).reshape(*shape)
        if not torch.isfinite(x).all():
            raise ValueError("invalid coefficient")
        return x

    dims = [width(getattr(mlp,pre)) for _,mlp,pre,_,_ in sites(model)]
    if len(set(dims))!=1:
        raise ValueError("recipe needs a uniform MLP width")
    rows = unpack("channels",torch.int16,len(dims),3,dims[0])
    warp = Warp(tuple(tuple(tuple(v) for v in r) for r in rows.tolist()))
    def factor(pair,shape):
        step,blob = pair
        if type(step) is not float or not 0<step<1e6:
            raise ValueError("invalid scale")
        return unpack(None,torch.int8,*shape,blob=blob).float()*step
    packed = data["residual"]
    if packed and len(packed)!=len(dims):
        raise ValueError("wrong number of projection factors")
    factors = tuple((factor(a,(dims[0],4)),factor(b,(4,model.config.hidden_size)))
                    for a,b in packed)
    c = int(groups.max())+1
    return warp,Readout(groups,unpack("bias",torch.float32,c),
                        unpack("pair",torch.float32,c,c),unpack("coeff",torch.float32,11)),factors


class Live:
    """Absolute ticks on [0,256]. A change recomputes the entire observed prefix."""
    def __init__(self,model,warp,readout,residual=()):
        self.residual = residual
        self.model,self.warp,self.readout = model,warp,readout
        self._cache = {}
        self._pinned = False

    @staticmethod
    def check_level(level):
        if type(level) is not int or not 0<=level<=256:
            raise ValueError("an integer tick in [0,256] is required")

    def build(self,level):
        scaled = Warp(tuple(tuple(tuple(round(v*level/256) for v in r) for r in rows)
                            for rows in self.warp.ticks)) if level!=256 else self.warp
        return scaled.compile(self.model,self.residual,level)

    def bytes_per_level(self):
        total = 0
        for _,mlp,pre,_,post in sites(self.model):
            a,b = getattr(mlp,pre),getattr(mlp,post)
            total += (a.weight.numel()+width(a))*a.weight.element_size()
            total += b.weight.numel()*b.weight.element_size()
        return total

    def prepare(self,levels,budget):
        """Pin a finite set. Budget covers replacement storage, excluding scratch."""
        levels = tuple(levels)
        for level in levels:
            self.check_level(level)
        keys = sorted(set(levels)-{0})
        required = len(keys)*self.bytes_per_level()
        if type(budget) is not int or required>budget:
            raise ValueError("replacement tensor budget exceeded")
        self._cache = {k:self._cache[k] if k in self._cache else self.build(k) for k in keys}
        self._pinned = True
        return required

    def clear(self):
        self._cache.clear()
        self._pinned = False

    def active(self,level):
        self.check_level(level)
        if level == 0:
            return nullcontext(self.model)
        if level not in self._cache:
            if self._pinned:
                raise ValueError("level outside prepared schedule")
            self.clear()
            self._cache[level] = self.build(level)
        return self._cache[level].active()

    def correct(self,z,ids,level):
        if level==0:
            return z
        y = self.readout.apply(z,ids)
        return y if level==256 else torch.lerp(z,y,level/256)

    @torch.no_grad()
    def forward(self,ids,level=256):
        if ids.ndim!=2 or ids.size(0)!=1 or not ids.size(1):
            raise ValueError("one nonempty sequence required")
        with self.active(level):
            z = logits(self.model,ids)[0]
        return self.correct(z,ids[0],level)

    def generate(self,ids,levels,suffix=None):
        trace = []
        for level in levels:
            if suffix is not None and level!=256:
                raise ValueError("this suffix head requires the full recipe")
            z = self.forward(ids,level)[-1] if suffix is None else suffix.next_logits(self,ids)
            token = int(pick(z))
            trace.append(token)
            ids = torch.cat((ids,ids.new_tensor([[token]])),dim=1)
        return trace


class RecipeDecoder(Decoder):
    """Use the same fixed recipe beneath arbitrary programs and inverse queries."""
    def __init__(self,realizer,live,level=256,state=None,suffix=None):
        super().__init__(realizer,state)
        if realizer.model is not live.model:
            raise ValueError("recipe must be bound to the same checkpoint")
        live.check_level(level)
        if suffix is not None and level!=256:
            raise ValueError("this suffix head requires the full recipe")
        self.live,self.level,self.suffix = live,level,suffix

    def correct(self,rows,ids):
        def correct_row(x,seq):
            z = self.live.correct(x,seq,self.level)
            return z if self.suffix is None else self.suffix.apply(z,seq)
        return torch.stack([correct_row(x,seq) for x,seq in zip(rows,ids)])

    @torch.no_grad()
    def cold(self,ids,program):
        with self.live.active(self.level):
            row = super().cold(ids,program)
        return self.correct(row,ids)

    @torch.no_grad()
    def shared(self,ids,programs):
        with self.live.active(self.level):
            rows,work = super().shared(ids,programs)
        return [self.correct(row,ids) for row in rows],work


if __name__=="__main__":
    from measure_deep import load, CONTRACT
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir",required=True,type=Path)
    parser.add_argument("--model",required=True,choices=list(CONTRACT["models"]))
    parser.add_argument("--prompt",required=True)
    parser.add_argument("--recipe",type=Path)
    parser.add_argument("--train-corpus",type=Path)
    parser.add_argument("--pin-mib",type=int)
    parser.add_argument("--levels",required=True,type=int,nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    name = args.model.split("/")[-1]
    model,tok,identity = load(args.model_dir/name,args.model)
    path = args.recipe or (Path(__file__).resolve().parents[1]/"out/folded"/f"{name}-recipe.json")
    warp,readout,residual = decode_recipe(json.loads(path.read_text()),identity,model,
                                 vocabulary(tok,model.config.vocab_size))
    ids = tok(args.prompt,add_special_tokens=False,return_tensors="pt").input_ids
    live = Live(model,warp,readout,residual)
    if args.pin_mib is not None:
        live.prepare(args.levels,args.pin_mib*2**20)
    suffix = None
    if args.train_corpus:
        from folded_suffix import load_suffix
        if set(args.levels)!={256}:
            parser.error("use level 256 for the saved corpus readout")
        suffix = load_suffix(path.with_name(f"{name}-suffix.json"),path,identity,tok,
                             model.config.vocab_size,args.train_corpus)
    trace = live.generate(ids,args.levels,suffix)
    print(json.dumps(dict(identity=identity,levels=args.levels,tokens=trace,text=tok.decode(trace))))
