"""Fetch only the immutable public assets actually used by qualification."""
import argparse, hashlib, json, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
INITIAL=json.loads((ROOT/"out/pretrained-adaptation/INITIAL.json").read_text())
CONTRACT=INITIAL["contract"]

def fetch(url,target,digest):
    def check(p):
        h=hashlib.sha256()
        with open(p,"rb") as f:
            while b:=f.read(2**20):h.update(b)
        return h.hexdigest()==digest
    if target.exists():
        if not check(target):raise ValueError("existing asset digest mismatch: "+str(target))
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix(target.suffix+".tmp")
    with urllib.request.urlopen(url,timeout=120) as src,open(tmp,"wb") as out:
        while b:=src.read(2**20):out.write(b)
    if not check(tmp):raise ValueError("download digest mismatch: "+str(target))
    tmp.replace(target)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--model-dir",type=Path,required=True)
    a.add_argument("--dataset",type=Path,required=True)
    x=a.parse_args()
    for name,model in INITIAL["models"].items():
        root=x.model_dir/name.split("/")[-1]
        revision=model["revision"]
        for file,digest in {**model["file_sha256"],"model.safetensors":model["weight_sha256"]}.items():
            fetch(f"https://huggingface.co/{name}/resolve/{revision}/{file}",root/file,digest)
        (root/"identity.json").write_text(json.dumps({"model":name,"revision":revision}))
    fetch(f"https://huggingface.co/datasets/{CONTRACT['dataset']}/resolve/{CONTRACT['revision']}/{CONTRACT['file']}",x.dataset,INITIAL["dataset_sha256"])
