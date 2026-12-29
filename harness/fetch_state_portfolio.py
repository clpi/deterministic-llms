"""Fetch and verify immutable public assets for all three portfolio campaigns."""
import argparse,json,hashlib
from pathlib import Path
from fetch_pretrained_adaptation import fetch
ROOT=Path(__file__).resolve().parent.parent
DATASET="https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/"
def main(a):
    manifest=json.loads((ROOT/"out/pretrained-adaptation/PORTFOLIO_MANIFEST.json").read_text())
    fetch(DATASET+"validation-00000-of-00001.parquet",a.validation,manifest["validation_sha256"])
    fetch(DATASET+"test-00000-of-00001.parquet",a.test,manifest["test_sha256"])
    if a.train is not None:
        fetch(DATASET+"train-00000-of-00001.parquet",a.train,"e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7")
    for key,record in manifest["development"].items():
        if a.models and key.split("/")[-1] not in a.models:continue
        ident=record["identity"];rev=ident["revision"]
        p=a.model_dir/key.split("/")[-1];p.mkdir(parents=True,exist_ok=True)
        files={**ident["files"],"model.safetensors":ident["weight_sha256"]}
        expected=json.dumps({"model":key,"revision":rev}).encode()
        if hashlib.sha256(expected).hexdigest()!=files.pop("identity.json"):raise ValueError("identity serialization mismatch")
        for name,digest in files.items():
            fetch(f"https://huggingface.co/{key}/resolve/{rev}/{name}",p/name,digest)
        identity=p/"identity.json"
        if identity.exists() and identity.read_bytes()!=expected:raise ValueError("identity mismatch")
        identity.write_bytes(expected)
if __name__=="__main__":
    a=argparse.ArgumentParser()
    for name in ("model-dir","validation","test"):a.add_argument("--"+name,type=Path,required=True)
    a.add_argument("--train",type=Path);a.add_argument("--models",nargs="*");main(a.parse_args())
