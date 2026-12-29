"""Pack/reconstruct corpus field records with per-model byte identities."""
import argparse,hashlib,json
from pathlib import Path

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")
def pack(raw,target,prefix):
    data=json.loads(raw.read_text());records=data.pop("models");files={}
    for key,record in records.items():
        p=target/(prefix+"_"+key.split("/")[-1]+".json");write(p,record)
        files[key]={"file":p.name,"sha256":digest(p)}
    write(target/(prefix+"_MANIFEST.json"),{**data,"models":files})

def unpack(manifest):
    d=json.loads(manifest.read_text());records={}
    for key,r in d["models"].items():
        p=manifest.parent/r["file"]
        if p.name!=r["file"] or digest(p)!=r["sha256"]:raise ValueError("artifact integrity")
        records[key]=json.loads(p.read_text())
    return {**d,"models":records}
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("raw",type=Path);a.add_argument("target",type=Path);a.add_argument("prefix");args=a.parse_args()
    pack(args.raw,args.target,args.prefix)
