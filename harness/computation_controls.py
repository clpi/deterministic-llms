"""One bounded integer control law for non-activation neural operators.

Controls are semantic deltas, not hardware claims. Zero is the original
implementation; a nonzero precision control rounds a layer's residual to a
binary lattice, not a faster integer kernel.
"""
from dataclasses import dataclass
from parametric_activation import SCALE

# Inclusive tick ranges. Routing and precision have discrete units.
DOMAINS = {
    "norm": (-128, 256), "attention": (-192, 768),
    "memory": (-128, 256), "mixer": (-256, 256),
    "ffn": (-256, 256), "routing": (-1, 2), "precision": (0, 20),
    "output": (-128, 256), "lexical_memory": (0, 160),
}


def sites(cfg):
    result = []
    for l, kind in enumerate(cfg["kinds"]):
        result.extend((l, k) for k in ("norm", "memory", "mixer", "precision"))
        if kind == "attn":
            result.append((l, "attention"))
        if cfg["ffn"] != "none":
            result.append((l, "ffn"))
        if cfg["ffn"] == "moe":
            result.append((l, "routing"))
    return tuple(result) + ((-1, "output"),)


@dataclass(frozen=True)
class Control:
    operator: str
    ticks: int
    layer: int | None = None

    def __post_init__(self):
        if (self.operator not in DOMAINS or type(self.ticks) is not int
                or abs(self.ticks) > 4096 or
                (self.layer is not None and (type(self.layer) is not int or self.layer < -1))):
            raise ValueError("invalid computation control")

    def record(self):
        return [self.operator, self.ticks, self.layer]


def bind(cfg, rules):
    values = {}
    available = sites(cfg)
    for r in rules:
        matched = [(l, k) for l, k in available
                   if k == r.operator and (r.layer is None or r.layer == l)]
        if not matched:
            raise ValueError("control matches no operator: " + r.operator)
        for key in matched:
            values[key] = values.get(key, 0) + r.ticks
    for (l, op), value in values.items():
        lo, hi = DOMAINS[op]
        if not lo <= value <= hi:
            raise ValueError("composed control outside domain: " + op)
        if op == "routing" and not 1 <= cfg.get("topk", 2) + value <= 4:
            raise ValueError("invalid expert count")
    result = dict(cfg)
    result["computation_controls"] = {k: v for k, v in values.items() if v}
    return result


def tick(cfg, prefix, operator):
    layer = -1 if prefix == "" else int(prefix[1:-1])
    return cfg.get("computation_controls", {}).get((layer, operator), 0)


def scale(cfg, prefix, operator, value):
    n = tick(cfg, prefix, operator)
    return value * (1 + n / SCALE) if n else value


def precision(xp, cfg, prefix, value):
    n = tick(cfg, prefix, "precision")
    # n=1 is coarse; n=20 is fine. Identity is always represented by zero.
    return xp.round(value * (2 ** n)) / (2 ** n) if n else value


def retention(cfg, prefix, gate):
    # Power law maps [0,1] to [0,1]; positive exponents preserve endpoints.
    n = tick(cfg, prefix, "memory")
    return gate ** (1 + n / SCALE) if n else gate


def attention(xp, cfg, prefix, logits, age):
    logits = scale(cfg, prefix, "attention", logits)
    n = tick(cfg, prefix, "memory")
    return logits - (n / SCALE) * xp.asarray(age, dtype=logits.dtype) if n else logits
