"""Scoped, deterministic activation programs for the existing arch harness.

Fixed-point *parameters*, not a claim of fixed-point neural arithmetic. The
unchanged baseline path remains the default. A bound program contains only
effective site coefficients and can be specialized out at zero modulation.
"""
from dataclasses import dataclass
import hashlib
import json
import numpy as np

SCALE = 256
# Integer additive deltas. Slope and output gain are relative to 1.
KNOBS = ("slope", "shift", "gain", "linear", "relu", "tanh", "hinge", "knot")
FREE = frozenset(KNOBS)
RESTRICTED = frozenset(("slope", "shift"))
MAX_DELTA = 4 * SCALE


@dataclass(frozen=True)
class Site:
    layer: int
    name: str
    width: int
    role: str = "free"
    experts: int = 0


def sites(cfg):
    import arch
    result = []
    for l, kind in enumerate(cfg["kinds"]):
        def add(name, width, role="free", experts=0):
            result.append(Site(l, name, width, role, experts))
        if kind == "ssm":
            add("ssm.conv", arch.E)
            add("ssm.dt", arch.E, "positive")
            add("ssm.out", arch.E)
        elif kind == "rwkv":
            add("rwkv.read", arch.D, "unit")
        elif kind == "gru":
            add("gru.update", arch.D, "unit")
            add("gru.reset", arch.D, "unit")
            add("gru.candidate", arch.D, "signed")
        elif kind == "lstm":
            for name in ("input", "forget", "output"):
                add("lstm." + name, arch.D, "unit")
            for name in ("candidate", "state"):
                add("lstm." + name, arch.D, "signed")
        f = cfg["ffn"]
        if f == "gelu":
            add("ffn.gelu", 4 * arch.D)
        elif f == "swiglu":
            add("ffn.swiglu", arch.F)
        elif f == "moe":
            add("ffn.expert", arch.F, experts=arch.NE)
        elif f == "cmix":
            add("ffn.cmix.key", 4 * arch.D)
            add("ffn.cmix.read", arch.D, "unit")
    return tuple(result)


@dataclass(frozen=True)
class Rule:
    """Additive coefficient ticks at the intersection of explicit selectors."""
    knob: str
    ticks: int
    layer: int | None = None
    site: str | None = None
    expert: int | None = None
    channels: tuple[int, int] | None = None

    def __post_init__(self):
        if self.knob not in KNOBS or type(self.ticks) is not int or abs(self.ticks) > MAX_DELTA:
            raise ValueError("invalid activation coefficient")
        for v in (self.layer, self.expert):
            if v is not None and (type(v) is not int or v < 0):
                raise ValueError("invalid activation selector")
        if self.site is not None and (type(self.site) is not str or not self.site):
            raise ValueError("invalid activation site")
        if self.channels is not None:
            if (type(self.channels) is not tuple or len(self.channels) != 2
                    or any(type(v) is not int for v in self.channels)
                    or not 0 <= self.channels[0] < self.channels[1]):
                raise ValueError("invalid channel interval")

    def record(self):
        return {"knob": self.knob, "ticks": self.ticks, "layer": self.layer,
                "site": self.site, "expert": self.expert,
                "channels": None if self.channels is None else list(self.channels)}

    @classmethod
    def from_record(cls, value):
        if type(value) is not dict or set(value) != {"knob", "ticks", "layer", "site", "expert", "channels"}:
            raise ValueError("invalid activation rule schema")
        fields = dict(value)
        if fields["channels"] is not None:
            if type(fields["channels"]) is not list:
                raise ValueError("invalid channel interval")
            fields["channels"] = tuple(fields["channels"])
        return cls(**fields)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class Plan:
    rules: tuple[Rule, ...] = ()

    def __post_init__(self):
        if type(self.rules) is not tuple or any(type(v) is not Rule for v in self.rules):
            raise ValueError("rules must be an immutable tuple")
        # Rule order is not semantic. Compile in integer space before casting.
        object.__setattr__(self, "rules", tuple(sorted(self.rules, key=lambda r: canonical(r.record()))))

    def record(self):
        return {"schema": "prlm.activation-plan.v1", "rules": [r.record() for r in self.rules]}

    @classmethod
    def from_record(cls, value):
        if (type(value) is not dict or set(value) != {"schema", "rules"}
                or value["schema"] != "prlm.activation-plan.v1" or type(value["rules"]) is not list):
            raise ValueError("invalid activation plan schema")
        return cls(tuple(Rule.from_record(r) for r in value["rules"]))

    def bind(self, cfg):
        """Resolve all selectors; refuse unknown, ill-scoped or unsafe controls."""
        return self.bind_sites(sites(cfg))

    def bind_sites(self, ss):
        """Bind against backend-owned semantic activation descriptors."""
        ss = tuple(ss)
        if len(self.rules) > 4096:
            raise ValueError("too many activation rules")
        arrays = {s: np.zeros((len(KNOBS), s.experts, s.width) if s.experts
                              else (len(KNOBS), s.width), dtype=np.int64) for s in ss}
        for r in self.rules:
            matched = [s for s in ss if (r.layer is None or r.layer == s.layer)
                       and (r.site is None or r.site == s.name)
                       and (r.expert is None or s.experts)]
            if not matched:
                raise ValueError("activation selector matches no site")
            for s in matched:
                if r.knob not in (FREE if s.role == "free" else RESTRICTED):
                    raise ValueError("activation coefficient violates site domain: " + s.name)
                if r.expert is not None and r.expert >= s.experts:
                    raise ValueError("expert index out of range")
                lo, hi = r.channels or (0, s.width)
                if hi > s.width:
                    raise ValueError("channel interval out of range: " + s.name)
                arr = arrays[s][KNOBS.index(r.knob)]
                if s.experts:
                    arr[slice(None) if r.expert is None else r.expert, lo:hi] += r.ticks
                else:
                    arr[lo:hi] += r.ticks
        bound = {}
        for s, a in arrays.items():
            a[KNOBS.index("knot")][a[KNOBS.index("hinge")] == 0] = 0
            if (np.abs(a).max() > MAX_DELTA or np.any(a[0] < -192)
                    or np.any(a[0] > 768) or np.any(a[2] < -256)):
                raise ValueError("composed activation coefficients outside admitted range")
            if not np.any(a):
                continue
            # Preserve scalar broadcast and eliminate inactive basis terms.
            coeff = []
            for v in a:
                if not np.any(v):
                    coeff.append(None)
                elif np.all(v == v.flat[0]):
                    coeff.append(float(v.flat[0]) / SCALE)
                else:
                    # Bytes-backed array is genuinely immutable.
                    coeff.append(np.frombuffer((v / SCALE).astype(np.float32).tobytes(),
                                               dtype=np.float32).reshape(v.shape))
            bound[(s.layer, s.name)] = tuple(coeff)
        # Effective identity: equal compiled programs share a key even if authored differently.
        h = hashlib.sha256()
        for s in ss:
            h.update(canonical([s.layer, s.name, s.width, s.role, s.experts]).encode())
            h.update(arrays[s].astype("<i8").tobytes())
        return BoundPlan(tuple(bound.items()), h.hexdigest())


@dataclass(frozen=True)
class BoundPlan:
    bindings: tuple
    identity: str

    def coefficients(self, layer, site):
        for key, values in self.bindings:
            if key == (layer, site):
                return values
        return None


def configure(cfg, plan):
    result = dict(cfg)
    bound = plan.bind(cfg)
    result["activation_plan"] = bound
    return result


def apply(xp, cfg, prefix, site, x, baseline):
    """Use the original kernel verbatim for inactive sites (including zero plans).

    The free family is baseline applied to an affine preactivation, followed
    by gain and a sparse additive basis. Restricted gates only admit the
    affine preactivation, retaining native sigmoid/tanh/softplus ranges.
    """
    plan = cfg.get("activation_plan")
    coeff = None if plan is None else plan.coefficients(int(prefix[1:-1]), site)
    if coeff is None:
        return baseline(x)
    slope, shift, gain, linear, relu, tanh, hinge, knot = (
        None if v is None else xp.asarray(v, dtype=x.dtype) for v in coeff)
    z = x
    if slope is not None:
        z = z * (1 + slope)
    if shift is not None:
        z = z + shift
    y = baseline(z)
    if gain is not None:
        y = y * (1 + gain)
    if linear is not None:
        y = y + linear * z
    if relu is not None:
        y = y + relu * xp.maximum(z, 0)
    if tanh is not None:
        y = y + tanh * xp.tanh(z)
    if hinge is not None:
        y = y + hinge * xp.maximum(z - (0 if knot is None else knot), 0)
    return y
