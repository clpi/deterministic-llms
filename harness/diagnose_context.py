"""Post-hoc partition by the distance to the previous occurrence of the target."""
import argparse
import json
from pathlib import Path

import torch

from collect_context import CONTEXT, LENGTH, MODELS, OUT
from measure_context import batch, variants
from measure_prefix import decisions, history


def run(args):
    torch.set_num_threads(1)
    name = args.model.split("/")[-1]
    report = json.loads((args.output/f"{name}-context.json").read_text())
    docs = list(json.loads((OUT/"models.json").read_text())["holdout"].values())
    rows = []
    for i in range(0, len(docs), 2):
        data = batch(args.cache/name, "holdout", report["binding"], docs, range(i, i+2))
        p = history(data)
        pairs = variants(p, report["params"], data)
        gold = data["target"][:,CONTEXT:]
        hits = {k: decisions(p, data, v)[:,CONTEXT:] == gold for k,v in pairs.items()}
        # Outcomes are used only below this point to stratify the evaluation.
        recurs = (gold[:,:,None] == p.ids[:,None,:]) & p.past[:,CONTEXT:]
        recent = (recurs & (p.lag[CONTEXT:] < LENGTH)).any(-1)
        earlier = recurs.any(-1)
        for j in range(len(gold)):
            row = {}
            for key, mask in (("recent",recent), ("distant",earlier & ~recent), ("new",~earlier)):
                row[key] = dict(count=int(mask[j].sum()),
                                correct={k:int((v[j] & mask[j]).sum()) for k,v in hits.items()})
            rows.append(row)
    (args.output/f"{name}-distance.json").write_text(json.dumps(rows, separators=(",",":"))+"\n")
    for key in ("recent","distant","new"):
        print(name, key, sum(r[key]["count"] for r in rows),
              {k:sum(r[key]["correct"][k] for r in rows) for k in ("lora","feedback","mixture")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--output", type=Path, default=OUT)
    run(p.parse_args())
