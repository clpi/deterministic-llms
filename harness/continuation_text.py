"""Independent WikiText-2 article windows, with and without recalibration."""

import argparse
from pathlib import Path

from collect_continuations import START, extract
from continuation_baselines import CONTEXT, publish, window
from continuation_field import field, measure
from continuation_index import Index
from continuation_runtime import corrections, profile
from fit_continuations import estimate
from measure_transport import load_checkpoint
from score_continuations import evaluate
from source_panels import DEST, MODELS, digest

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
HASHES = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
COUNT = 24


def articles(path, split):
    import pyarrow.parquet as pq

    raw = (path / f"{split}.parquet").read_bytes()
    if digest(raw) != HASHES[split]:
        raise ValueError("wrong WikiText file")
    import io

    lines = pq.read_table(io.BytesIO(raw), columns=["text"])["text"].to_pylist()
    docs = []
    for i, line in enumerate(lines):
        title = (
            line.startswith(" = ") and not line.startswith(" = =") and line.strip().endswith(" =")
        )
        if not 0 < i < len(lines) - 1:
            title = False
        if title and not lines[i - 1].strip() and not lines[i + 1].strip():
            docs.append([])
        if docs:
            docs[-1].append(line)
    if len(docs) != (600 if split == "train" else 60):
        raise ValueError("article boundary mismatch")
    return ["".join(doc) for doc in docs]


def select(root):
    panels = {}
    seen = set()
    titles = set()
    for split in HASHES:
        docs = articles(root, split)
        if split != "train":
            docs = sorted(
                (doc for doc in docs if len(doc) >= 3500),
                key=lambda doc: digest(("continuation-v1/" + doc.splitlines()[0]).encode()),
            )[:COUNT]
            if len(docs) != COUNT:
                raise ValueError("not enough articles")
        for doc in docs:
            sha = digest(doc.encode())
            title = doc.splitlines()[0]
            if sha in seen or title in titles:
                raise ValueError("overlapping articles")
            seen.add(sha)
            titles.add(title)
        panels[split] = docs
    return panels


def run(args):
    key = args.model.split("/")[-1]
    docs = select(args.data)
    identity, model, tokenizer = load_checkpoint(args.model_dir, args.model, threads=args.threads)

    def encode(text):
        return tokenizer(text, add_special_tokens=False, verbose=False).input_ids

    index = Index(map(encode, docs["train"]))
    print(key, "indexed", index.size, flush=True)

    def calibrate():
        samples = []
        for i, doc in enumerate(docs["validation"]):
            data = extract(model, window(encode(doc)), START, index)
            samples.append((data, field(data)))
            if (i + 1) % 8 == 0:
                print(key, "validation", i + 1, flush=True)
        return estimate(samples, args.model)

    fit = calibrate()
    prior = profile(args.model, args.output)
    rows = []
    for i, doc in enumerate(docs["test"]):
        data = extract(model, window(encode(doc)), CONTEXT, index)
        row = evaluate(data, fit)
        nll, choice = measure(data, corrections(data, prior)["joint"])
        row["python_fit"] = [float(nll.mean()), int((choice == data["target"]).sum())]
        rows.append(row)
        if (i + 1) % 8 == 0:
            print(key, "test", i + 1, flush=True)
    publish(
        args.output / f"{key}-wiki.json",
        {
            "model": args.model,
            "checkpoint": identity["weight_sha256"],
            "revision": REVISION,
            "sources": HASHES,
            "articles": {
                k: [digest(text.encode()) for text in v] for k, v in docs.items() if k != "train"
            },
            "reference_tokens": index.size,
            "fit": fit,
            "python_fit": digest((args.output / f"{key}-fit.json").read_bytes()),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--output", type=Path, default=DEST)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
