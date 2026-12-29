"""Calibrate sparse corpus evidence as residual log odds over a live decoder."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from causal_readout import vocabulary
from corpus_field import SuffixAtlas
from deep_experiment import metric
from folded_runtime import Live,decode_recipe

TRAIN = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
BINS = 82


def extra_rows(file,checksum):
    import pyarrow.parquet as pq
    from measure_folded import prior
    if prior.sha(file)!=checksum:
        raise ValueError("unexpected data")
    texts = pq.read_table(file,columns=["text"]).column("text").to_pylist()
    return [(i,t) for i,t in enumerate(texts) if 1300<=len(t)<1400]


def index(tokenizer,size,path):
    import pyarrow.parquet as pq
    from measure_folded import prior
    if prior.sha(path)!=TRAIN:
        raise ValueError("unexpected corpus")
    texts = pq.read_table(path,columns=["text"]).column("text").to_pylist()
    docs = []
    for i in range(0,len(texts),256):
        docs.extend(tokenizer(texts[i:i+256],add_special_tokens=False,verbose=False)["input_ids"])
    return SuffixAtlas(docs,size)


def buckets(atlas,context,p):
    """Bin each indexed candidate by its own longest match and relative frequency."""
    bins = np.zeros(atlas.vocab,dtype=np.uint8)
    for depth,ids,c in atlas.query(tuple(context[-atlas.order:])):
        freq = c/c.sum()
        order = min(depth,3)-1
        support = (c>1).astype(int)+(c>=6)
        lift = freq/atlas.unigram[ids]
        specific = (lift>1).astype(int)+(lift>10)
        residual = freq/np.maximum(p[ids],1e-30)
        gap = (residual>.2).astype(int)+(residual>5)
        bins[ids] = 1+27*order+9*support+3*specific+gap
    return bins


def learn(mass,labels):
    """Fit relative offsets. Zero is the unindexed reference bin."""
    x = torch.tensor(np.stack(mass),dtype=torch.double)
    targets = torch.tensor(labels,dtype=torch.long)
    theta = torch.zeros(BINS-1,dtype=torch.double,requires_grad=True)
    optimizer = torch.optim.LBFGS([theta],max_iter=64,line_search_fn="strong_wolfe")
    def objective():
        optimizer.zero_grad(set_to_none=True)
        b = torch.cat((theta.new_zeros(1),theta))
        nll = ((x@b.exp()).log()-b[targets]).sum()+2*theta.square().sum()
        nll.backward()
        return nll
    optimizer.step(objective)
    return np.r_[0.,theta.detach().numpy()]


class SuffixReadout:
    def __init__(self,atlas,coefficients):
        self.atlas = atlas
        self.coefficients = np.asarray(coefficients,dtype=float)
        if self.coefficients.shape!=(BINS,) or not np.isfinite(self.coefficients).all():
            raise ValueError("invalid suffix coefficients")

    def apply(self,logits,ids,start=0):
        if logits.shape!=(len(ids),self.atlas.vocab) or not 0<=start<len(ids):
            raise ValueError("mismatched sequence")
        tokens = ids.tolist()
        # Each row uses its own prefix, without future or cross-passage lookups.
        result = logits.clone()
        prob = logits[start:].softmax(-1).numpy()
        for t,p in enumerate(prob,start):
            groups = buckets(self.atlas,tokens[:t+1],p)
            result[t].add_(torch.from_numpy(self.coefficients[groups]))
        return result

    def next_logits(self,live,ids,level=256):
        z = live.forward(ids,level)
        return self.apply(z,ids[0],start=z.size(0)-1)[-1]


def load_suffix(path,recipe,identity,tok,size,train):
    from measure_folded import prior
    record = json.loads(path.read_text())
    if (record["recipe"]!=prior.sha(recipe) or record["identity"]!=identity
            or record["train"]!=TRAIN):
        raise ValueError("suffix identity mismatch")
    atlas = index(tok,size,train)
    if atlas.token_count!=record["corpus_tokens"]:
        raise ValueError("corpus size mismatch")
    return SuffixReadout(atlas,record["heads"]["256"]["coefficients"])


def fit(atlas,live,level,validation):
    mass,labels = [],[]
    for ids in validation:
        probs = live.forward(ids[None],level)[:-1].softmax(-1).numpy()
        tokens = ids.tolist()
        for t,p in enumerate(probs):
            group = buckets(atlas,tokens[:t+1],p)
            mass.append(np.bincount(group,weights=p,minlength=BINS))
            labels.append(group[tokens[t+1]])
    return SuffixReadout(atlas,learn(mass,labels))


def qualify(args,key):
    from measure_folded import load, prior, PIN, VALID, encode, passages
    name = key.split("/")[-1]
    model,tok,identity = load(args.model_dir/name,key)
    recipe = args.directory/f"{name}-recipe.json"
    live = Live(model,*decode_recipe(json.loads(recipe.read_text()),identity,model,
                                      vocabulary(tok,model.config.vocab_size)))
    start = time.process_time()
    atlas = index(tok,model.config.vocab_size,args.train)
    result = dict(identity=identity,recipe=prior.sha(recipe),train=TRAIN,calibration_rows=[],
                  corpus_tokens=atlas.token_count,build_cpu=time.process_time()-start,
                  heads={},rows=[])
    val = extra_rows(args.validation,VALID)
    result["calibration_rows"] = [i for i,_ in val]
    validation = encode(tok,val)
    heads = {}
    for level in (0,256):
        print(name,"fit suffix",level,flush=True)
        start = time.process_time()
        heads[level] = fit(atlas,live,level,validation)
        result["heads"][level] = dict(coefficients=heads[level].coefficients.tolist(),
                                      cpu=time.process_time()-start)
    for panel,texts in (("confirmation",extra_rows(args.dataset,PIN["dataset_sha256"])),
                        ("exploratory",passages(args.dataset,False))):
        if {s for _,s in val}.intersection(s for _,s in texts):
            raise ValueError("repeated passage")
        ids = encode(tok,texts)
        for i,((idx,_),x) in enumerate(zip(texts,ids)):
            methods = {}
            levels = (0,256) if panel=="confirmation" else (256,)
            for level in levels:
                tag = "coupled_cal" if level else "base"
                start = time.process_time()
                z = live.forward(x[None],level)
                forward = time.process_time()-start
                for suffix in (False,True):
                    start = time.process_time()
                    scores = heads[level].apply(z,x,start=63) if suffix else z
                    v = metric(scores.softmax(-1),x)
                    v["cpu_seconds"] = forward+time.process_time()-start
                    methods[tag+("_suffix" if suffix else "")] = v
            result["rows"].append(dict(panel=panel,row=idx,tokens=x.tolist(),methods=methods))
            if i%8==7:
                print(name,panel,i+1,flush=True)
                path = args.directory/f"{name}-suffix.json"
                path.write_text(json.dumps(result,separators=(",",":"))+"\n")


if __name__=="__main__":
    from measure_folded import CONTRACT, OUT
    parser = argparse.ArgumentParser()
    for k in ("model-dir","train","dataset","validation"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--directory",type=Path,default=OUT)
    parser.add_argument("--models",nargs="+")
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for key in CONTRACT["models"]:
        if not a.models or key.split("/")[-1] in a.models:
            qualify(a,key)
