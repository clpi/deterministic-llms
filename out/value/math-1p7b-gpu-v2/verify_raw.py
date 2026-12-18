"""Verify all exact original MATH-500 GPU artifacts without extra dependencies."""
import gzip
import hashlib
import json
from pathlib import Path


def main():
    bundle = Path(__file__).resolve().parent
    manifest = json.loads((bundle / "RAW_MANIFEST.json").read_text())
    if manifest.get("schema") != "prlm.gpu-primary-raw-bundle.v1" or len(manifest["inputs"]) != 8:
        raise ValueError("unexpected raw bundle")
    for name, identity in manifest["inputs"].items():
        if Path(name).name != name:
            raise ValueError("invalid raw filename")
        compressed = (bundle / "raw" / (name + ".gz")).read_bytes()
        raw = gzip.decompress(compressed)
        for data, size, expected in ((compressed, identity["gzip_bytes"], identity["gzip_sha256"]),
                                     (raw, identity["bytes"], identity["sha256"])):
            if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("raw identity differs: " + name)
        if name.endswith(".jsonl") and len(raw.splitlines()) != 500:
            raise ValueError("phase does not contain 500 original rows")
    print("Verified all eight original MATH-500 artifacts and all four 500-row phases.")


if __name__ == "__main__":
    main()
