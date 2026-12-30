"""Single-pass CPU streaming for calibrated activation history."""
import argparse
import json
from pathlib import Path
import sysconfig

import torch

from collect_prefix import keys
from measure_prefix import MODELS, OUT, PRIOR
from measure_transport import check, load_checkpoint, windows
from prefix_field import Prefix, protect
from transport_runtime import load, prepare, save


class Decoder:
    """A linear stream for one unpadded request. Discard on an exception.

    The field resets every 96 or 352 positions, independently of the model's KV
    cache. A token becomes an observation only when supplied to step().
    """
    def __init__(self, model, adapter, params, protected=False, surface=False, component="mixture"):
        self.model, self.adapter, self.params = model, adapter, params
        self.past = None
        self.ids = []
        self.failed = False
        self.protected = protected
        self.component = "surface" if surface else component
        self.surface = self.component == "surface"
        self.feedback = "feedback" in params
        self.switching = self.component == "switch"
        if self.component in ("switch","interaction"):
            coeff = torch.tensor(params.get("interaction",[]),dtype=torch.double)
            if (not self.feedback or coeff.shape!=(18,) or not torch.isfinite(coeff).all()
                    or (self.switching and protected)):
                raise ValueError("missing interaction profile or unsupported protection")
        if self.component not in ("surface", "mixture", "deep", "feedback", "switch", "interaction") or (
                self.component == "feedback" and not self.feedback):
            raise ValueError("component unavailable for this profile")
        self.window = 352 if self.feedback else 96
        self.prior = PRIOR
        if self.feedback:
            from measure_context import PRIOR as context_prior
            self.prior = context_prior
            self.controller = torch.tensor(params["feedback"], dtype=torch.double)
            if self.controller.shape != (30,) or not torch.isfinite(self.controller).all():
                raise ValueError("invalid feedback coefficients")
        self.theta = torch.tensor(params["deep"], dtype=torch.double)
        self.lexical = torch.tensor(params["surface"], dtype=torch.double)
        if self.theta.shape != (19,) or self.lexical.shape != (10,) or not all(
                torch.isfinite(x).all() for x in (self.theta, self.lexical)):
            raise ValueError("invalid weights")

    @torch.no_grad()
    def step(self, token):
        return self.extend([token])

    @torch.no_grad()
    def extend(self, tokens):
        if self.failed:
            raise ValueError("stream invalidated")
        if not tokens:
            raise ValueError("empty prompt")
        self.failed = True
        for start in range(0, len(tokens), 96):
            chunk = tokens[start:start+96]
            x = torch.tensor([chunk], dtype=torch.long)
            with self.adapter.active():
                output = self.model(input_ids=x, past_key_values=self.past, use_cache=True,
                                    output_hidden_states=not self.surface)
            self.past = output.past_key_values
            if self.past is None:
                raise ValueError("requires KV cache")
            hidden = None if self.surface else keys(output.hidden_states)
            for i, token in enumerate(chunk):
                current = None if self.surface else hidden[:,:,i:i+1].clone()
                logp = output.logits[0,i].double().log_softmax(-1)
                result = self._observe(token, logp, current)
        self.failed = False
        return result

    def _observe(self, token, logp, current):
        if not self.ids or len(self.ids) == self.window:
            self.ids = []
            self.memory = current
            self.loss = []
            self.logw = torch.tensor(self.prior, dtype=torch.double).log()
            self.archive = logp.new_zeros(1, self.window, self.window)
        else:
            if self.component == "mixture" or self.switching:
                self.logw += self.previous[:, token]
            if not self.surface:
                self.memory = torch.cat((self.memory, current), dim=2)
            self.loss.append(self.base[token].item())
        self.ids.append(token)
        self.base = logp
        n = len(self.ids)
        ids = torch.tensor([self.ids])
        old = self.archive[:,:n,:n]
        old[0,-1] = logp[ids[0]]
        if n > 1:
            old[0].diagonal(offset=1).copy_(logp.new_tensor(self.loss))
        gram = torch.zeros(1, 3, n, n)
        if not self.surface:
            gram[:,:, -1:] = current @ self.memory.transpose(-1, -2)
        p = Prefix(ids, old, gram)
        need_feedback = self.feedback and self.component in ("mixture", "feedback", "switch", "interaction")
        design = p.design(deep=not self.surface, feedback=need_feedback,
                          last=True)[0,-1].double()
        valid = p.valid[0,-1]
        vocab = ids[0,valid]
        weights = {"surface": self.lexical, "deep": self.theta}
        if self.feedback:
            weights["feedback"] = self.controller
        if self.component=="interaction":
            from switch_field import features
            design = features(p,design[None,None],self.params,last=True)[0,0]
            weights["interaction"] = design.new_tensor(self.params["interaction"])
        mixture = self.component == "mixture" or self.switching
        active = list(weights.values()) if mixture else [weights[self.component]]
        shift = logp.new_zeros(len(active)+int(mixture), len(logp))
        for i, coeff in enumerate(active, int(mixture)):
            shift[i,vocab] = design[valid,:len(coeff)] @ coeff
        if self.protected:
            shift = protect(logp.double().expand_as(shift), torch.arange(len(logp)), shift)
        # Compute the same sparse normalizer used in the batch evaluator.
        mass = logp[vocab].double().exp()
        norm = (1 - mass.sum()).clamp_min(0) + (shift[:,vocab].exp() @ mass)
        if not mixture:
            ratios = shift[0] - norm[0].log()
        else:
            self.previous = shift - norm.log()[:,None]
            ratios = (self.logw.log_softmax(0)[:,None] + self.previous).logsumexp(0)
            if self.switching:
                from switch_field import EXPERTS, Switch, live_experts
                # Windows are independent for switching. Keep the inner mixture's
                # history intact through the 256-token warmup.
                if n in (1, 257):
                    self.router = Switch(1, len(EXPERTS))
                else:
                    self.router.observe(self.experts[:,token][None])
                self.experts = live_experts(p,logp,design,self.previous,ratios,self.params)
                ratios = (self.router.weights()[0,:,None].log()+self.experts).logsumexp(0)
        result = logp + ratios
        if self.protected and result.argmax() != logp.argmax():
            raise ArithmeticError("greedy invariant violated")
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite model prediction")
        return result


def run(args):
    suffix, prior = "-prefix.json", PRIOR
    if args.feedback or args.component in ("switch","interaction","portfolio"):
        from measure_context import PRIOR as prior
        suffix = "-context.json"
    path = OUT / (args.model.split("/")[-1] + suffix)
    report = json.loads(path.read_text())
    if args.component in ("switch","interaction","portfolio"):
        name = args.model.split("/")[-1]
        extra = json.loads((OUT.parent/"switch"/f"{name}.json").read_text())
        if (extra["binding"] != report["binding"] or extra["model"] != args.model
                or extra["params"] != dict(report["params"], interaction=extra["params"]["interaction"])):
            raise ValueError("wrong switch profile")
        report["params"] = extra["params"]
    identity, model, tokenizer = load_checkpoint(args.model_dir, args.model)
    binding = report["binding"]
    if (binding["checkpoint"] != identity["weight_sha256"] or
            report["model"] != args.model or tuple(report["prior"]) != prior):
        raise ValueError("wrong model or prior")
    if args.adapter is None:
        args.adapter = OUT / (args.model.split("/")[-1] + ".safetensors")
        checksums = {name:sha for sha,name in (s.split() for s in (OUT/"SHA256SUMS").read_text().splitlines())}
        check(args.adapter, checksums[args.adapter.name])
    elif not args.adapter.exists():
        import hashlib
        rows = windows(args.stdlib, tokenizer, only="train")["train"]
        if hashlib.sha256(rows.numpy().tobytes()).hexdigest() != binding["training"]:
            raise ValueError("wrong training tokens")
        rate, steps = binding["recipe"].split("/")
        save(prepare(model, rows, (float(rate), int(steps)), "lora"), args.adapter, binding)
    adapter = load(model, args.adapter, binding)
    if args.component=="portfolio":
        from path_portfolio import Portfolio
        if args.protected:
            raise ValueError("portfolio does not preserve greedy choices")
        decoder = Portfolio(model,adapter,report["params"])
    else:
        decoder = Decoder(model, adapter, report["params"], args.protected, component=args.component)
    tokens = tokenizer.encode(args.prompt, add_special_tokens=False)
    if not tokens or args.count < 1:
        raise ValueError("expected a nonempty prompt and positive generation length")
    prediction = decoder.extend(tokens)
    generated = []
    for i in range(args.count):
        if i:
            prediction = decoder.step(generated[-1])
        generated.append(int(prediction.argmax()))
    print(json.dumps(dict(tokens=generated, text=tokenizer.decode(generated))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--adapter", type=Path, help="optional private fit cache instead of published adapter")
    p.add_argument("--stdlib", type=Path, default=Path(sysconfig.get_path("stdlib")))
    p.add_argument("--prompt", required=True)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--protected", action="store_true")
    p.add_argument("--feedback", action="store_true", help="use 352-position source-code feedback")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--component", choices=["mixture","surface","deep","feedback","switch","interaction","portfolio"], default="mixture")
    mode.add_argument("--surface", action="store_const", const="surface", dest="component")
    run(p.parse_args())
