"""Live CPU comparison, including real prefill, token updates and the vocabulary readout."""

import argparse
import json
import platform
import time
from pathlib import Path

import torch
import transformers
from continuation_baselines import CONTEXT, publish
from continuation_field import measure
from continuation_runtime import Continuation, corrections, profile, reference
from fit_continuations import load as load_stats
from measure_transport import check, load_checkpoint
from path_portfolio import Portfolio
from source_panels import DEST, MODELS, ROOT, digest, manifest
from transport_runtime import load

STEPS = 16


class Frozen:
    def __init__(self, model):
        self.model = model
        self.past = None

    def extend(self, ids):
        for start in range(0, len(ids), 96):
            out = self.model(
                input_ids=torch.tensor([ids[start : start + 96]]),
                past_key_values=self.past,
                use_cache=True,
            )
            self.past = out.past_key_values
        return out.logits[0, -1].double().log_softmax(-1)

    def step(self, token):
        return self.extend([token])


@torch.no_grad()
def trial(model, make, ids, targets):
    calls = []

    def hook(_model, _input, _out):
        calls.append(1)

    handle = model.register_forward_hook(hook)
    try:
        stream = make()
        start = time.perf_counter_ns(), time.process_time_ns()
        logp = stream.extend(ids)
        prefill = time.perf_counter_ns(), time.process_time_ns()
        values = [logp]
        for token in targets[:-1]:
            values.append(stream.step(token))
        end = time.perf_counter_ns(), time.process_time_ns()
    finally:
        handle.remove()
    out = torch.stack(values)
    if not torch.isfinite(out).all() or out.logsumexp(1).abs().max() > 1e-5:
        raise ArithmeticError("unnormalized prediction")
    record = {
        "calls": len(calls),
        "prefill_ms": [(b - a) / 1e6 for a, b in zip(start, prefill)],
        "step_ms": [(b - a) / 1e6 / (len(targets) - 1) for a, b in zip(prefill, end)],
    }
    return record, out.argmax(1), -out.gather(1, torch.tensor(targets)[:, None]).flatten()


def run(args):
    key = args.model.split("/")[-1]
    _, model, tokenizer = load_checkpoint(args.model_dir, args.model)
    params = profile(args.model, args.output)
    start = time.perf_counter()
    index = reference(tokenizer, args.model)
    build = time.perf_counter() - start
    adapter_path = ROOT / "transport" / f"{key}.safetensors"
    old = json.loads((ROOT / "switch" / f"{key}.json").read_text())
    sums = {
        k: v
        for v, k in (
            line.split() for line in (adapter_path.parent / "SHA256SUMS").read_text().splitlines()
        )
    }
    check(adapter_path, sums[adapter_path.name])
    adapter = load(model, adapter_path, old["binding"])
    sources = manifest()["transformers"]
    data = next(load_stats(args.cache, args.model, "transformers", sources))
    prompt = data["tokens"][: CONTEXT + 1].tolist()
    targets = data["target"][:STEPS].tolist()
    actual = corrections(data, params)
    expected, decisions = measure(data, actual["joint"])
    # Guard index representation and input parity against the original cache.
    from collect_continuations import proposals

    for k, value in zip(
        ("labels", "prior", "summary"), proposals(data["tokens"].tolist(), index, CONTEXT)
    ):
        if not torch.equal(value, data[k]):
            raise ArithmeticError("reference retrieval changed")
    modes = {
        "frozen": lambda: Frozen(model),
        "joint": lambda: Continuation(model, index, params, "joint"),
        "portfolio": lambda: Portfolio(model, adapter, old["params"]),
    }
    results = {name: [] for name in modes}
    names = list(modes)
    for name in names:
        trial(model, modes[name], prompt[:12], targets[:3])
    for rotation in range(3):
        for name in names[rotation:] + names[:rotation]:
            item, pred, loss = trial(model, modes[name], prompt, targets)
            item["correct"] = int((pred == torch.tensor(targets)).sum())
            item["nll"] = float(loss.mean())
            if name == "joint":
                item["disagreements"] = int((pred != decisions[:STEPS]).sum())
                item["max_error"] = float((expected[:STEPS] - loss).abs().max())
            results[name].append(item)
            print(key, name, item, flush=True)
    publish(
        args.output / f"{key}-live.json",
        {
            "model": args.model,
            "fit": digest((args.output / f"{key}-fit.json").read_bytes()),
            "source": next(iter(sources.values())),
            "prompt": len(prompt),
            "positions": STEPS,
            "index_tokens": index.size,
            "index_bytes": len(index.raw) + index.offsets.nbytes,
            "index_build_seconds": build,
            "results": results,
            "threads": torch.get_num_threads(),
            "versions": [platform.python_version(), torch.__version__, transformers.__version__],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--output", type=Path, default=DEST)
    run(p.parse_args())
