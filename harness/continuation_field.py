"""Pointwise continuation features shared by cached inference and offline scoring."""

import math

import torch
from continuation_index import DEPTHS as RANGES


def field(data):
    """No target access. Each output row sees only its own predictive prefix."""
    ids, base, cols = data["tokens"], data["base"], data["columns"]
    valid = data["valid"]
    n = len(ids)
    t = torch.arange(n - len(cols), n)
    j = torch.arange(n)
    past = j[None, :] <= t[:, None]
    link = past & (j[None, :] > 0)
    index = torch.searchsorted(cols, ids.expand(len(cols), n).contiguous()).clamp_max(
        cols.shape[1] - 1
    )

    def pool(values, reduce="sum"):
        x = values.expand_as(index).masked_fill(~past, 0.0).float()
        return torch.zeros_like(base).scatter_reduce_(1, index, x, reduce=reduce)

    lag = t[:, None] - j[None, :]
    count = pool(torch.ones_like(lag))
    recent = pool((-lag.clamp_min(0) / 16).exp(), "amax")
    previous = torch.nn.functional.pad(data["surprise"].float(), (1, 0)).clamp(0, 16)
    peak_loss = pool(previous, "amax") / 5
    mean_loss = pool(previous) / count.clamp_min(1) / 5
    surprise = (-base / 5).clamp(0, 4)
    confidence = base.exp()
    best = base.masked_fill(~valid, -torch.inf).amax(1, keepdim=True)
    top = (base == best).float()
    occurrence = (count > 0).float()
    lexical = [
        surprise,
        confidence,
        top,
        top * best.exp(),
        occurrence,
        count.log1p(),
        recent,
        peak_loss,
        mean_loss,
        occurrence * surprise,
        recent * surprise,
        peak_loss * recent,
    ]
    # Every suffix that points at j ends at j-1. It can overlap the query.
    match = link
    local = torch.zeros_like(base)
    longest = torch.zeros_like(base)
    support = torch.zeros_like(base)
    total = torch.zeros_like(base)
    for d in range(1, min(n, RANGES[-1] + 1)):
        match = match & (j[None, :] >= d) & (ids[t - d + 1, None] == ids[None, j - d])
        if d not in RANGES:
            continue
        cells = pool(match)
        types = (cells > 0).sum(1, keepdim=True)
        hits = cells.sum(1, keepdim=True)
        # Witten-Bell backoff. Preserve the previous level in unmatched rows.
        local = torch.where(hits > 0, (cells + types * local) / (hits + types).clamp_min(1), local)
        longest = torch.where(cells > 0, math.log1p(d), longest)
        support = torch.where(cells > 0, cells.log1p(), support)
        total = torch.where(hits > 0, math.log1p(d), total)
    local = local / local.sum(1, keepdim=True).clamp_min(1e-12)

    def lift(mass):
        return torch.log1p(mass / confidence.clamp_min(1e-8)) / 4

    lexical.extend(
        [
            longest,
            support,
            local,
            lift(local),
            longest * lift(local),
            local * total,
            total * occurrence,
            total * surprise,
        ]
    )
    geometry = []
    for gram in data["gram"]:
        sim = torch.nn.functional.pad(gram[:, :-1], (1, 0))
        size = link.sum(1, keepdim=True).clamp_min(1)
        centered = (sim - sim.masked_fill(~link, 0.0).sum(1, keepdim=True) / size).masked_fill(
            ~link, 0.0
        )
        spread = (centered.square().sum(1, keepdim=True) / size + 1e-4).sqrt()
        z = (centered / spread).clamp(-6, 6)
        high = pool(z, "amax")
        weight = (z * 2).masked_fill(~link, -1e4).softmax(1) * link
        mass = pool(weight)
        geometry.extend([high, mass, high * peak_loss, lift(mass), high * surprise])
    at = torch.searchsorted(cols, data["labels"]).clamp_max(cols.shape[1] - 1)
    remote, depth, amount, ratio = [
        torch.zeros_like(base).scatter_add_(1, at, v) for v in data["prior"].unbind(-1)
    ]
    width, size, types, dominance = data["summary"].split(1, 1)
    freq = data["unigram"].float().log1p() / 5
    lexical.extend([freq, freq * surprise, freq * occurrence])
    retrieval = [
        remote,
        depth,
        amount,
        ratio,
        lift(remote),
        depth * lift(remote),
        remote * width,
        remote * size,
        remote * types,
        remote * dominance,
        remote * local,
        depth * occurrence,
        ratio * surprise,
        depth * surprise,
        amount * surprise,
        depth * freq,
        remote * top,
        width * top,
        dominance * top,
        width * surprise,
        dominance * surprise,
    ]
    return {
        "lexical": torch.stack(lexical, -1),
        "geometry": torch.stack(geometry, -1),
        "retrieval": torch.stack(retrieval, -1),
        "local": local,
        "remote": remote,
    }


def design(fields, mode):
    if mode == "lexical":
        return fields["lexical"]
    if mode == "local":
        return torch.cat([fields["lexical"], fields["geometry"]], -1)
    if mode == "external":
        return torch.cat([fields["lexical"], fields["retrieval"]], -1)
    if mode == "joint":
        return torch.cat([fields["lexical"], fields["geometry"], fields["retrieval"]], -1)
    raise ValueError("unknown feature group")


def cache_shift(data, fields, a, b):
    """Return the logit displacement on active columns, up to a common constant."""
    if a < 0 or b < 0 or a + b >= 1:
        raise ValueError("invalid interpolation")
    mass = a * fields["local"].double() + b * fields["remote"].double()
    rest = (1 - mass.sum(1, keepdim=True)).clamp_min(1e-12)
    return torch.logaddexp(data["base"].double(), (mass / rest).log()) - data["base"]


def measure(data, delta):
    """Exact partition, correct-label log probability, and deterministic top-1."""
    cols, valid = data["columns"], data["valid"]
    if delta.shape != cols.shape or not torch.isfinite(delta).all():
        raise ValueError("invalid displacement")
    logits = (data["base"].double() + delta).masked_fill(~valid, -torch.inf)
    z = torch.logaddexp(logits.logsumexp(1), data["tail"].double())
    match = valid & (cols == data["target"][:, None])
    gain = delta.masked_fill(~match, 0.0).sum(1) - z
    nll = -data["truth"].double() - gain
    best, slot = logits.max(1)
    winner = cols.gather(1, slot[:, None]).flatten()
    prior = data["best"]
    winner = torch.where(
        (best < prior) | ((best == prior) & (winner > data["other"])), data["other"], winner
    )
    return nll, winner
