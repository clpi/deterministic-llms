"""Reassemble the replay inputs from their parts and verify every hash
against manifest.json. Usage: python3 join.py [output folder]."""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "joined")
os.makedirs(OUT, exist_ok=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


man = json.load(open(os.path.join(HERE, "manifest.json")))
for entry in man["files"]:
    dest = os.path.join(OUT, entry["name"])
    with open(dest, "wb") as g:
        for part in entry["parts"]:
            pp = os.path.join(HERE, part["name"])
            if os.path.getsize(pp) != part["bytes"] or sha256_file(pp) != part["sha256"]:
                raise SystemExit(f"part failed verification: {part['name']}")
            with open(pp, "rb") as f:
                while True:
                    b = f.read(1 << 22)
                    if not b:
                        break
                    g.write(b)
    got = sha256_file(dest)
    if got != entry["sha256"] or os.path.getsize(dest) != entry["bytes"]:
        raise SystemExit(f"joined file failed verification: {entry['name']}")
    print("ok", entry["name"], entry["bytes"], got)
print("all files joined and verified")
