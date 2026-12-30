"""Causal prediction over expert paths with an unknown switch rate."""

import math

import torch

EXPERTS = ("lora", "surface", "deep", "feedback", "mixture", "recency", "neural", "interaction")


def penalty(length, switches, experts):
    """Negative log prior of ANY particular expert sequence with this many switches."""
    if experts < 2 or not 0 <= switches < length:
        raise ValueError("invalid path")
    if switches == 0:
        return math.log(2 * experts / (1 + 1 / length))
    return (
        math.log(2 * experts * length)
        + math.log(math.comb(length - 1, switches))
        + switches * math.log(experts - 1)
    )


class Switch:
    """Half static, half integrated over Uniform[0,1] change probabilities.

    Rows of dynamic hold the joint posterior of switch count and next
    expert, conditional only on observations already supplied to observe().
    Each stream in the batch is independent. Costs O(time * experts) per step.
    """

    def __init__(self, batch, experts):
        if batch < 1 or experts < 2:
            raise ValueError("invalid dimensions")
        self.static = torch.full((batch, experts), 0.5 / experts, dtype=torch.double)
        self.dynamic = self.static[:, None].clone()

    def weights(self):
        return self.static + self.dynamic.sum(1)

    def observe(self, gain):
        if gain.shape != self.static.shape or not torch.isfinite(gain).all():
            raise ValueError("invalid log likelihoods")
        # Normalize in log space across experts, then condition on the expert.
        # Identical additive offsets for every expert cancel.
        total = self.weights()
        post = (total.log() + gain).softmax(-1)
        denom = total.masked_fill(total == 0, 1.0)
        self.static = (self.static / denom) * post
        joint = (self.dynamic / denom[:, None]) * post[:, None]
        n = joint.size(1)
        hazard = torch.arange(1, n + 1, dtype=torch.double)[None, :, None] / (n + 1)
        switch = joint * hazard / (joint.size(-1) - 1)
        advanced = joint.new_zeros(joint.size(0), n + 1, joint.size(2))
        advanced[:, :-1] = joint * (1 - hazard)
        advanced[:, 1:] += (switch.sum(2, keepdim=True) - switch).clamp_min(0)
        self.dynamic = advanced


def features(p, design, params, last=False):
    """Condition the three learned fields on candidate confidence and disagreement."""
    region = slice(-1, None) if last else slice(None)
    terms = []
    for k in ("surface", "deep", "feedback"):
        coeff = design.new_tensor(params[k])
        terms.append((design[..., : len(coeff)] @ coeff).clamp(-6, 6))
    a, b, c = terms
    confidence = p.old[:, region].double().exp()
    surprise = (-p.old[:, region].double() / 5).clamp(0, 3)
    # Residual terms let the readout borrow a correction only when supported.
    signals = [a, b - a, c - b]
    gates = [
        torch.ones_like(a),
        confidence,
        surprise,
        design[..., 2],
        design[..., 6],
        (a - c).abs().clamp_max(2),
    ]
    return torch.stack([x * g for g in gates for x in signals], -1)


def combine(p, pairs, start):
    """Predict first, then expose the actual continuation, including at a reset."""
    names = list(pairs)
    if not 0 <= start < p.ids.size(1):
        raise ValueError("invalid reset")
    actual = p.ids.roll(-1, 1)
    gains = torch.stack([p.observed(pair, actual) for pair in pairs.values()], -1)
    state = Switch(len(actual), len(names))
    weights = []
    for t in range(p.ids.size(1)):
        if t == start:
            state = Switch(len(actual), len(names))
        weights.append(state.weights())
        if t + 1 < p.ids.size(1):
            state.observe(gains[:, t])
    w = torch.stack(weights, 1).log()
    inside = torch.stack([a for a, _ in pairs.values()], -1)
    outside = torch.stack([b for _, b in pairs.values()], -1)
    return (inside + w[:, :, None]).logsumexp(-1), (outside + w).logsumexp(-1)


def panel(p, params, data, start):
    from measure_context import variants

    pairs = variants(p, params, data)
    d = p.design(feedback=True).double()
    x = features(p, d, params)
    pairs["interaction"] = p.tilted(x @ x.new_tensor(params["interaction"]))
    pairs["switch"] = combine(p, {k: pairs[k] for k in EXPERTS}, start)
    return pairs


def live_experts(p, base, design, previous, mixture, params):
    """Full-vocabulary log ratios from the current row only, in EXPERTS order."""
    valid = p.valid[0, -1]
    tokens = p.ids[0, valid]
    x = features(p, design[None, None], params, last=True)[0, 0, valid]
    delta = torch.zeros_like(base)
    delta[tokens] = x @ x.new_tensor(params["interaction"])
    interaction = delta - (base + delta).logsumexp(0)
    parts = [*previous, mixture]
    for key in ("recency", "neural"):
        scale, alpha = params[key]
        if not 0 <= alpha < 1:
            raise ValueError("invalid cache mixture")
        if len(p.ids[0]) == 1 or not alpha:
            parts.append(torch.zeros_like(base))
            continue
        affinity = (p.gram[0, 2, -1, :-1] if key == "neural" else -p.lag[-1, 1:]) * scale
        mass = torch.zeros_like(base).scatter_add_(0, p.ids[0, 1:], affinity.softmax(0).double())
        parts.append(
            torch.logaddexp(base.new_tensor(math.log1p(-alpha)), (alpha * mass).log() - base)
        )
    return torch.stack([*parts, interaction])
