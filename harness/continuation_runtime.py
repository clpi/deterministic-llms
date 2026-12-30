"""One frozen KV cache. Reuse its sparse logits for every evidence source."""

import argparse
import json
from pathlib import Path

import torch
from collect_continuations import sparse
from collect_prefix import keys
from continuation_field import cache_shift, design, field
from continuation_index import Index
from fit_continuations import MIX, MODES, metadata
from measure_transport import load_checkpoint
from prefix_field import protect
from source_panels import DEST, MODELS, documents, manifest

WINDOW = 352


def profile(name, root=DEST):
    bundle = json.loads((root / f"{name.split('/')[-1]}-fit.json").read_text())
    expected = metadata(name)
    if any(bundle[k] != v for k, v in expected.items()) or set(bundle["params"]) != set(MODES):
        raise ValueError("inconsistent fit or checkpoint")
    return validate(bundle)


def validate(bundle):
    a, b = bundle["cache"]
    if not (a >= 0 and b >= 0 and a + b < 1):
        raise ValueError("invalid retrieval weights")
    for mode, dim in zip(MODES, (38, 44, 59)):
        coeff = torch.tensor(bundle["params"][mode], dtype=torch.double)
        if coeff.shape != (dim,) or not torch.isfinite(coeff).all():
            raise ValueError("bad calibration coefficients")
    return bundle


def corrections(data, params):
    fields = field(data)
    base = data["base"]
    out = {
        "frozen": torch.zeros_like(base, dtype=torch.double),
        "cache": cache_shift(data, fields, *params["cache"]),
    }
    for mode in MODES:
        x = design(fields, mode).double()
        out[mode] = (x @ x.new_tensor(params["params"][mode])).clamp(-12, 12)
    return out


def guard(data, delta):
    # The last bin represents the strongest untouched candidate.
    scores = data["base"].masked_fill(~data["valid"], -torch.inf)
    ids = torch.cat([data["columns"], data["other"][:, None]], 1)
    scores = torch.cat([scores, data["best"][:, None]], 1)
    return protect(scores.double(), ids, torch.nn.functional.pad(delta, (0, 1)))[:, :-1]


def ratios(data, shifts):
    """Return log ratios on the union of supported tokens and on its complement."""
    changes = torch.stack([shifts[k] for k in MIX], dim=-1)
    before = data["base"].double().masked_fill(~data["valid"], -torch.inf)
    z = torch.logaddexp((before[..., None] + changes).logsumexp(1), data["tail"].double()[:, None])
    return changes - z[:, None, :], -z


def marginal(inside, outside, logw):
    # A constant shift is invisible to softmax. Center on all untouched tokens.
    return (inside + logw[:, None, :]).logsumexp(2) - (outside + logw).logsumexp(1)[:, None]


def aggregate(data, shifts):
    """Teacher-forced vectorization. Current labels never enter the predictor."""
    inside, outside = ratios(data, shifts)
    ids = data["tokens"]
    n = len(outside)
    prev = ids[len(ids) - n + 1 :]
    match = (data["columns"][:-1] == prev[:, None]) & data["valid"][:-1]
    gains = torch.where(
        match.any(1)[:, None], inside[:-1].masked_fill(~match[..., None], 0.0).sum(1), outside[:-1]
    )
    prior = inside.new_tensor(list(MIX.values())).log()
    logw = prior + torch.nn.functional.pad(gains.cumsum(0), (0, 0, 1, 0))
    return marginal(inside, outside, logw)


class Continuation:
    """One linear, unpadded request. A new prompt resets all request evidence."""

    def __init__(self, model, index, params, mode="joint"):
        if mode not in (*MIX, "hedge", "protected"):
            raise ValueError("unknown readout")
        if model.training:
            raise ValueError("evaluation mode required")
        self.model, self.index, self.params, self.mode = model, index, params, mode
        self.ids = []
        self.failed = False
        self.past = None
        self.pending = None

    @torch.no_grad()
    def extend(self, prompt):
        if self.ids or self.failed or not prompt:
            raise ValueError("expected a new request with a nonempty prompt")
        self.logw = torch.tensor(list(MIX.values()), dtype=torch.double).log()
        return self._forward(prompt)

    @torch.no_grad()
    def step(self, token):
        if self.failed or not self.ids or type(token) is not int or not 0 <= token < len(self.base):
            raise ValueError("invalid next token")
        if self.pending is not None:
            columns, inside, outside = self.pending
            hit = columns == token
            self.logw += inside[hit][0] if hit.any() else outside
            self.logw -= self.logw.logsumexp(0)
        return self._forward([token])

    def _forward(self, tokens):
        self.failed = True
        for start in range(0, len(tokens), 96):
            chunk = tokens[start : start + 96]
            out = self.model(
                input_ids=torch.tensor([chunk]),
                past_key_values=self.past,
                use_cache=True,
                output_hidden_states=True,
            )
            if out.past_key_values is None:
                raise ValueError("KV cache required")
            self.past = out.past_key_values
            h = keys(out.hidden_states)[0]
            lp = out.logits[0].float().log_softmax(-1)
            if self.ids:
                self.loss.append(float(-self.base[chunk[0]]))
                self.h = torch.cat([self.h, h], 1)
            else:
                self.h = h
                self.loss = []
            if len(chunk) > 1:
                self.loss.extend(
                    (-lp[:-1].gather(1, torch.tensor(chunk[1:])[:, None])).flatten().tolist()
                )
            self.ids = (self.ids + list(chunk))[-WINDOW:]
            self.h = self.h[:, -WINDOW:].clone()
            self.loss = self.loss[-(WINDOW - 1) :]
            self.base = lp[-1].clone()
        data = sparse(self.base[None], torch.tensor(self.ids), len(self.ids) - 1, self.index)
        data.update(
            surprise=torch.tensor(self.loss), gram=self.h[:, -1:] @ self.h.transpose(-1, -2)
        )
        shifts = corrections(data, self.params)
        if self.mode == "hedge":
            inside, outside = ratios(data, shifts)
            self.pending = (data["columns"][0], inside[0], outside[0])
            change = marginal(inside, outside, self.logw[None])
        elif self.mode == "protected":
            change = guard(data, shifts["joint"])
        else:
            change = shifts[self.mode]
        logits = self.base.double()
        logits[data["columns"][0]] += change[0]
        result = logits.log_softmax(0)
        if not torch.isfinite(result).all():
            raise ArithmeticError("invalid prediction")
        if self.mode == "protected" and result.argmax() != self.base.argmax():
            raise ArithmeticError("changed protected choice")
        self.failed = False
        return result


def reference(tokenizer, name, folder=None, wiki=None, corpus=()):
    from source_panels import digest

    if wiki and corpus:
        raise ValueError("choose a single reference source")
    if wiki:
        from continuation_text import HASHES

        source = HASHES["train"]
    elif corpus:
        source = [digest(p.read_bytes()) for p in corpus]
    else:
        source = "code"
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        binding = json.dumps([metadata(name), source], sort_keys=True)
        path = folder / f"{name.split('/')[-1]}-{digest(binding.encode())[:16]}.npz"
        if path.exists():
            return Index.load(path, binding)
    if wiki:
        from continuation_text import articles

        texts = articles(wiki, "train")
    elif corpus:
        texts = (p.read_text(encoding="utf8") for p in corpus)
    else:
        texts = None
    if texts is not None:
        index = Index(
            tokenizer(t, add_special_tokens=False, verbose=False).input_ids for t in texts
        )
    else:
        index = Index(documents(manifest()["memory"], tokenizer))
    if folder is not None:
        index.save(path, binding)
    return index


def run(args):
    ident, model, tokenizer = load_checkpoint(args.model_dir, args.model)
    if args.count < 1:
        raise ValueError("expected a positive generation length")
    if args.wiki_dir:
        from continuation_text import HASHES, REVISION

        path = args.output / f"{args.model.split('/')[-1]}-wiki.json"
        record = json.loads(path.read_text())
        if (
            record["checkpoint"] != ident["weight_sha256"]
            or record["model"] != args.model
            or record["revision"] != REVISION
            or record["sources"] != HASHES
        ):
            raise ValueError("wrong text profile")
        params = validate(record["fit"])
    else:
        params = profile(args.model, args.output)
    index = reference(tokenizer, args.model, args.index_cache, args.wiki_dir, args.corpus)
    stream = Continuation(model, index, params, args.mode)
    tokens = tokenizer.encode(args.prompt, add_special_tokens=False)
    logits = stream.extend(tokens)
    generated = []
    for i in range(args.count):
        if i:
            logits = stream.step(generated[-1])
        generated.append(int(logits.argmax()))
    print(json.dumps({"tokens": generated, "text": tokenizer.decode(generated)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--mode", choices=[*MIX, "protected", "hedge"], default="joint")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--index-cache", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--wiki-dir", type=Path)
    source.add_argument("--corpus", action="append", type=Path, default=[])
    run(parser.parse_args())
