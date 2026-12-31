"""One frozen pass yields exact sparse partitions and three residual trajectories."""

import argparse
from pathlib import Path

import torch
from collect_prefix import keys
from continuation_baselines import CONTEXT, window
from continuation_index import WIDTH, Index
from measure_transport import load_checkpoint
from safetensors import safe_open
from safetensors.torch import save_file
from source_panels import MODELS, ROSTER, digest, documents, manifest

START = 128
TOP = 16


def binding(identity, split, source):
    return {
        "checkpoint": identity["weight_sha256"],
        "source": source,
        "split": split,
        "manifest": digest(ROSTER.read_bytes()),
        "schema": "continuations-1",
    }


def proposals(ids, index, start):
    n = len(ids) - start
    labels = torch.zeros(n, WIDTH, dtype=torch.long)
    mass = torch.zeros(n, WIDTH, 4)
    context = torch.zeros(n, 4)
    for i in range(n):
        prior, info = index.query(ids[: start + i + 1])
        if prior:
            labels[i, : len(prior)] = torch.tensor(list(prior))
            mass[i, : len(prior)] = torch.tensor(list(prior.values()))
        context[i] = torch.tensor(info)
    return labels, mass, context


def sparse(logp, tokens, start, index):
    ids = tokens.tolist()
    if logp.ndim != 2 or len(logp) != len(ids) - start or logp.size(1) <= TOP:
        raise ValueError("shape mismatch")
    labels, prior, summary = proposals(ids, index, start)
    # Tie handling for candidate inclusion is deterministic, including at the cutoff.
    values, topids = logp.topk(TOP + 1, dim=1)
    topids = topids[:, :TOP].clone()
    for row in (values[:, TOP] == values[:, TOP - 1]).nonzero().flatten().tolist():
        topids[row] = torch.argsort(logp[row], descending=True, stable=True)[:TOP]
    # Include the full prefix, de-duplicated in ascending token order.
    groups = []
    freq = []
    for i, (top, extra) in enumerate(zip(topids.tolist(), labels.tolist())):
        support = set(ids[: start + i + 1]) | set(top)
        support.update(extra[: int((prior[i, :, 0] > 0).sum())])
        group = sorted(support)
        groups.append(torch.tensor(group))
        freq.append(torch.tensor([index.unigram[t] for t in group]))
    columns = torch.nn.utils.rnn.pad_sequence(groups, batch_first=True, padding_value=logp.size(1))
    unigram = torch.nn.utils.rnn.pad_sequence(freq, batch_first=True)
    valid = columns < logp.size(1)
    safe = columns.clamp_max(logp.size(1) - 1)
    base = logp.gather(1, safe)
    rest = logp.clone()
    i, j = valid.nonzero(as_tuple=True)
    rest[i, safe[i, j]] = -torch.inf
    best, other = rest.max(1)
    tail = rest.logsumexp(1)
    return {
        "tokens": tokens,
        "columns": columns,
        "valid": valid,
        "base": base,
        "unigram": unigram,
        "labels": labels,
        "prior": prior,
        "summary": summary,
        "other": other,
        "best": best,
        "tail": tail,
    }


@torch.no_grad()
def extract(model, seq, start, index):
    ids = torch.tensor(seq)
    result = model(input_ids=ids[:-1][None], use_cache=False, output_hidden_states=True)
    all_logp = result.logits[0].float().log_softmax(-1)
    logp = all_logp[start:]
    h = keys(result.hidden_states)[0]
    stats = sparse(logp, ids[:-1], start, index)
    stats.update(
        gram=h[:, start:] @ h.transpose(-1, -2),
        target=ids[start + 1 :].clone(),
        truth=logp.gather(1, ids[start + 1 :, None]).flatten(),
        surprise=-all_logp[:-1].gather(1, ids[1:-1, None]).flatten(),
    )
    return {k: v.contiguous() for k, v in stats.items()}


def verify_cached(dest, expected):
    with safe_open(dest, framework="pt") as f:
        if f.metadata() != expected:
            raise ValueError("stale local evidence")


def collect(args):
    identity, model, tokenizer = load_checkpoint(args.model_dir, args.model, threads=args.threads)
    paths = manifest()
    key = args.model.split("/")[-1]
    directory = args.cache / key
    directory.mkdir(parents=True, exist_ok=True)
    index = Index(documents(paths["memory"], tokenizer))
    print(key, "memory", index.size, flush=True)
    for split in ("fit", "legacy", "transformers", "sympy"):
        start = START if split == "fit" else CONTEXT
        panel = paths[split]
        for i, (sha, ids) in enumerate(
            zip(panel.values(), documents(panel, tokenizer), strict=True)
        ):
            dest = directory / f"{split}-{i}.safetensors"
            expected = binding(identity, split, sha)
            if args.resume and dest.exists():
                verify_cached(dest, expected)
                continue
            stats = extract(model, window(ids), start, index)
            tmp = dest.with_suffix(".tmp")
            save_file(stats, tmp, metadata=expected)
            tmp.replace(dest)
            if i % 8 == 7:
                print(key, split, i + 1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--resume", action="store_true", help="reuse trusted matching cache entries")
    collect(p.parse_args())
