"""Reactive activation/weight schedules over arch.step and the existing Runtime.

This is a bounded reference implementation, not an optimized KV store. Cached
state is a complete exact-byte snapshot per position, for auditable repair.
Neural arithmetic remains backend-specific; the decision is exact on captured
integer scores. Historical tokens are teacher-forced, not silently regenerated.
"""
from dataclasses import dataclass, replace
import copy
import base64
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import platform
import numpy as np

import arch
from incremental_runtime import Definition, Registry, Runtime
from parametric_activation import Plan, SCALE, canonical, configure, sites
from computation_controls import Control, bind as bind_controls, sites as control_sites

OP = "prlm.arch.activation-step"
VERSION = "2"
PROJECT = "prlm.arch.frame-projection"
EMBED = "prlm.arch.embedding"
LAYER = "prlm.arch.layer"


@dataclass(frozen=True)
class WeightEdit:
    name: str
    index: int
    ticks: int

    def __post_init__(self):
        if (type(self.name) is not str or not self.name or type(self.index) is not int
                or self.index < 0 or type(self.ticks) is not int or abs(self.ticks) > 1024):
            raise ValueError("invalid weight edit")


@dataclass(frozen=True)
class WeightFactor:
    """A rank-one immutable direction with one adaptable amplitude in ticks.
    Left/right coordinates are fixed-point basis vectors; they are not trained
    or discovered by this runtime. Dense realization is reference-only.
    """
    name: str
    left: tuple[int, ...]
    right: tuple[int, ...]
    ticks: int

    def __post_init__(self):
        if (type(self.name) is not str or not self.name or type(self.ticks) is not int
                or abs(self.ticks)>1024 or any(type(v) is not tuple or not 1<=len(v)<=65536
                or any(type(x) is not int or abs(x)>SCALE for x in v) for v in (self.left,self.right))):
            raise ValueError("invalid rank-one weight direction")

    def record(self):
        return [self.name,list(self.left),list(self.right),self.ticks]


@dataclass(frozen=True)
class Frame:
    activation: Plan = Plan()
    weights: tuple[WeightEdit, ...] = ()
    controls: tuple[Control, ...] = ()
    factors: tuple[WeightFactor, ...] = ()

    def __post_init__(self):
        if (type(self.activation) is not Plan or type(self.weights) is not tuple
                or any(type(w) is not WeightEdit for w in self.weights)
                or len(self.weights) > 4096 or type(self.controls) is not tuple
                or len(self.controls) > 4096 or any(type(c) is not Control for c in self.controls)
                or type(self.factors) is not tuple or len(self.factors)>128
                or any(type(f) is not WeightFactor for f in self.factors)):
            raise ValueError("invalid parameter frame")
        object.__setattr__(self, "weights", tuple(sorted(self.weights, key=lambda w: (w.name, w.index, w.ticks))))
        object.__setattr__(self, "controls", tuple(sorted(self.controls, key=lambda c: canonical(c.record()))))
        object.__setattr__(self, "factors", tuple(sorted(self.factors, key=lambda f: canonical(f.record()))))

    def record(self):
        result = {"schema": "prlm.activation-frame.v1", "activation": self.activation.record(),
                  "weights": [[w.name, w.index, w.ticks] for w in self.weights]}
        if self.controls:
            result.update(schema="prlm.activation-frame.v2", controls=[c.record() for c in self.controls])
        if self.factors:
            result.update(schema="prlm.activation-frame.v3", controls=[c.record() for c in self.controls],
                          factors=[f.record() for f in self.factors])
        return result

    @classmethod
    def from_record(cls, value):
        if type(value) is not dict:
            raise ValueError("invalid parameter frame schema")
        schema = value.get("schema")
        keys = {"schema", "activation", "weights"}
        if schema in ("prlm.activation-frame.v2", "prlm.activation-frame.v3"):
            keys.add("controls")
        if schema == "prlm.activation-frame.v3":
            keys.add("factors")
        if (schema not in ("prlm.activation-frame.v1", "prlm.activation-frame.v2", "prlm.activation-frame.v3")
                or set(value) != keys or type(value["weights"]) is not list
                or any(type(w) is not list or len(w) != 3 for w in value["weights"])
                or type(value.get("controls", [])) is not list
                or any(type(c) is not list or len(c) != 3 for c in value.get("controls", []))
                or type(value.get("factors", [])) is not list
                or any(type(f) is not list or len(f)!=4 or type(f[1]) is not list or type(f[2]) is not list
                       for f in value.get("factors", []))):
            raise ValueError("invalid parameter frame schema")
        return cls(Plan.from_record(value["activation"]), tuple(WeightEdit(*w) for w in value["weights"]),
                   tuple(Control(*c) for c in value.get("controls", [])),
                   tuple(WeightFactor(f[0],tuple(f[1]),tuple(f[2]),f[3]) for f in value.get("factors", [])))

    def project(self, cfg, group):
        """Canonical exact dependency projection. Entire authored frame is
        validated before any projection is demanded. Tied embeddings are read
        by both embedding and readout; no layer reads them.
        """
        if group == "embed":
            return Frame(weights=tuple(w for w in self.weights if w.name in ("emb", "wpe")),
                         factors=tuple(f for f in self.factors if f.name in ("emb","wpe")))
        if group == "output":
            return Frame(weights=tuple(w for w in self.weights if w.name in ("emb", "nf_g", "nf_b")),
                         controls=tuple(replace(c, layer=-1) for c in self.controls if c.operator == "output"),
                         factors=tuple(f for f in self.factors if f.name in ("emb","nf_g","nf_b")))
        ss = [s for s in sites(cfg) if s.layer == group]
        rules = tuple(replace(r, layer=group) for r in self.activation.rules
                      if (r.layer is None or r.layer == group) and any(
                          (r.site is None or r.site == s.name) and (r.expert is None or s.experts) for s in ss))
        active = {op for l, op in control_sites(cfg) if l == group}
        return Frame(Plan(rules), tuple(w for w in self.weights if w.name.startswith(f"l{group}.")),
                     tuple(replace(c, layer=group) for c in self.controls
                           if c.operator in active and (c.layer is None or c.layer == group)),
                     tuple(f for f in self.factors if f.name.startswith(f"l{group}.")))

    def bind(self, cfg, base):
        configured = bind_controls(configure(cfg, self.activation), self.controls)
        edits = {}
        for w in self.weights:
            if w.name not in base or w.index >= base[w.name].size:
                raise ValueError("weight selector out of bounds")
            key = w.name, w.index
            edits[key] = edits.get(key, 0) + w.ticks
        p = dict(base)
        copied = set()
        # All rank-one and sparse contributions to a factored tensor are
        # accumulated in integer space before a single ties-to-even conversion.
        dense = {}
        for f in self.factors:
            if f.name not in base or base[f.name].shape != (len(f.left),len(f.right)):
                raise ValueError("weight direction shape mismatch")
            if f.name not in dense:
                dense[f.name] = np.zeros(base[f.name].shape,dtype=np.int64)
            dense[f.name] += f.ticks * np.outer(np.asarray(f.left,dtype=np.int64),np.asarray(f.right,dtype=np.int64))
        for (name,index),ticks in list(edits.items()):
            if name in dense:
                dense[name].flat[index] += ticks*SCALE*SCALE
                del edits[name,index]
        for name,total in dense.items():
            # The number of factors and edits is bounded, so the integer
            # numerator fits in int64 and is exactly representable in float64.
            ticks=np.rint(total.astype(np.float64)/(SCALE*SCALE))
            if np.any(np.abs(ticks)>1024):
                raise ValueError("composed weight delta outside admitted range")
            mask=ticks!=0
            if np.any(mask):
                p[name]=base[name].copy(order="C")
                p[name][mask] += (ticks[mask]/SCALE).astype(np.float32)
                if not np.isfinite(p[name]).all():
                    raise ValueError("non-finite reweighted parameter")
                copied.add(name)
        for (name, index), ticks in sorted(edits.items()):
            if abs(ticks) > 1024:
                raise ValueError("composed weight delta outside admitted range")
            if not ticks:
                continue
            if name not in copied:
                p[name] = base[name].copy(order="C")
                copied.add(name)
            p[name].flat[index] += np.float32(ticks / SCALE)
            if not np.isfinite(p[name].flat[index]):
                raise ValueError("non-finite reweighted parameter")
        for name in copied:
            p[name].flags.writeable = False
        return configured, p


def _pack(value):
    if isinstance(value, np.ndarray):
        if not np.isfinite(value).all():
            raise ValueError("non-finite neural state")
        v = np.ascontiguousarray(value)
        return {"array": base64.b64encode(v.tobytes()).decode("ascii"),
                "dtype": v.dtype.str, "shape": list(value.shape)}
    if type(value) is tuple:
        return {"tuple": [_pack(v) for v in value]}
    if type(value) is list:
        return [_pack(v) for v in value]
    if type(value) is dict:
        return {k: _pack(v) for k, v in value.items()}
    if type(value) is str:
        return value
    raise TypeError("unsupported state shape")


def _unpack(value):
    # Only use on internally generated, Runtime-replayed states, never on imported
    # arbitrary cache bytes. Snapshot restore always starts cold.
    if type(value) is dict:
        if set(value) == {"array", "dtype", "shape"}:
            return np.frombuffer(base64.b64decode(value["array"], validate=True),
                                 dtype=np.dtype(value["dtype"])).reshape(value["shape"]).copy()
        if set(value) == {"tuple"}:
            return tuple(_unpack(v) for v in value["tuple"])
        return {k: _unpack(v) for k, v in value.items()}
    if type(value) is list:
        return [_unpack(v) for v in value]
    return value


def integer_scores(logits):
    q = np.rint(np.asarray(logits, dtype=np.float64) * SCALE)
    if not np.isfinite(q).all() or np.any(np.abs(q) >= 2**31):
        raise ValueError("logits outside captured score domain")
    return [int(v) for v in q]


def decision(base, axes=(), weights=()):
    """PRLM determinant over a finite vocabulary; no overflow in integer algebra."""
    if (len(base) < 2 or any(type(v) is not int for v in base)
            or len(axes) != len(weights) or any(type(w) is not int for w in weights)
            or any(len(row) != len(base) or any(type(v) is not int for v in row) for row in axes)):
        raise ValueError("invalid score or axis domain")
    scores = [b + sum(w * row[i] for w, row in zip(weights, axes)) for i, b in enumerate(base)]
    v = max(range(len(scores)), key=lambda i: scores[i])
    m = scores[v] - max(s for i, s in enumerate(scores) if i != v)
    return {"token": v, "score": scores[v], "margin": m, "strict": m > 0}


def certify_box(scores, lower, upper):
    """Exactly admit a declared integer disturbance box, with the PRLM tie rule.

    The mathematical condition is Prlm.Robust.interval_box_iff. This checks
    bounds, not their provenance; callers must establish that their actual
    operator changes are inside the box before using it to skip inference.
    """
    if (len(scores) != len(lower) or len(scores) != len(upper)
            or any(type(a) is not int or type(b) is not int or a > b for a,b in zip(lower,upper))):
        raise ValueError("invalid disturbance box")
    v = decision(scores)["token"]
    slack = min(scores[v] - s - int(i < v) - (upper[i]-lower[v])
                for i,s in enumerate(scores) if i != v)
    return {"token": v, "minimum_slack": slack, "admitted": slack >= 0}


def unchanged(old_scores, new_scores):
    """Measured exact score displacement, not a pre-forward propagated bound."""
    if len(old_scores) != len(new_scores):
        raise ValueError("vocabulary changed")
    old, new = decision(old_scores), decision(new_scores)
    bound = max(abs(a-b) for a,b in zip(old_scores, new_scores))
    box = certify_box(old_scores, [-bound]*len(old_scores), [bound]*len(old_scores))
    return {"bound": bound, "margin": old["margin"], "sufficient": old["margin"] > 2*bound,
            "tie_aware_sufficient": box["admitted"], "same_pick": old["token"] == new["token"]}


class Session:
    """One model cut, versioned per-token frames, cold/repaired equality."""
    def __init__(self, cfg, params):
        if "activation_plan" in cfg or "computation_controls" in cfg:
            raise ValueError("frames, not a mutable config, own activation parameters")
        self._cfg = json.loads(canonical(cfg))
        self._p = {}
        h = hashlib.sha256(canonical(self._cfg).encode())
        h.update(canonical([np.__version__, platform.machine(), platform.python_version(),
                            platform.platform(), VERSION]).encode())
        for name in ("arch.py", "parametric_activation.py", "activation_runtime.py", "incremental_runtime.py", "computation_controls.py"):
            h.update(Path(__file__).with_name(name).read_bytes())
        for name, a in sorted(params.items()):
            if not isinstance(a, np.ndarray) or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError("finite float32 model parameters required")
            data = np.ascontiguousarray(a).tobytes()
            h.update(canonical([name, a.dtype.str, list(a.shape), len(data)]).encode())
            h.update(data)
            self._p[name] = np.frombuffer(data, dtype=a.dtype).reshape(a.shape)
        self.model_id = h.hexdigest()
        self._vocab = self._p["emb"].shape[0]
        if self._vocab < 2:
            raise ValueError("at least two vocabulary entries required")
        cfg0, base, model_id = self._cfg, self._p, self.model_id

        @lru_cache(maxsize=32)
        def bind_frame(record):
            return Frame.from_record(json.loads(record)).bind(cfg0, base)

        self._bind_frame = bind_frame

        def project(reader, args):
            return Frame.from_record(reader.get(f"frame/{args['position']}")).project(cfg0, args["group"]).record()

        def bound(reader, t, group):
            return bind_frame(canonical(reader.get(f"projection/{t}/{group}")))

        def embedding(reader, args):
            t = args["position"]
            if reader.get("model") != model_id:
                raise ValueError("model identity mismatch")
            cc, pp = bound(reader, t, "embed")
            return _pack(arch.embed(pp, cc, reader.get(f"token/{t}"), t))

        def layer(reader, args):
            t, l = args["position"], args["layer"]
            cc, pp = bound(reader, t, l)
            x = _unpack(reader.get(f"embed/{t}") if l == 0 else reader.get(f"layer/{t}/{l-1}")["value"])
            cache = arch.new_cache(cc)[l] if t == 0 else _unpack(reader.get(f"layer/{t-1}/{l}")["cache"])
            y = arch.step_layer(pp, cc, cache, x, t, l)
            return {"cache": _pack(cache), "value": _pack(y)}

        def evaluate(reader, args):
            t = args["position"]
            cc, pp = bound(reader, t, "output")
            x = _unpack(reader.get(f"layer/{t}/{len(cfg0['kinds'])-1}")["value"])
            logits = arch.readout(pp, cc, x)
            return {"logits": _pack(logits), "scores": integer_scores(logits)}

        self._registry = (Registry().register(OP, VERSION, evaluate)
                          .register(PROJECT, VERSION, project).register(EMBED, VERSION, embedding)
                          .register(LAYER, VERSION, layer))
        self._runtime = Runtime({"model": model_id, "next": Frame().record()}, {}, self._registry,
                                scope="prlm.activation:" + model_id)
        self._length = 0

    def _definitions(self, t):
        groups = ("embed", *range(len(self._cfg["kinds"])), "output")
        result = {f"projection/{t}/{g}": Definition(PROJECT, VERSION, {"position": t, "group": g})
                  for g in groups}
        result[f"embed/{t}"] = Definition(EMBED, VERSION, {"position": t})
        for l in range(len(self._cfg["kinds"])):
            result[f"layer/{t}/{l}"] = Definition(LAYER, VERSION, {"position": t, "layer": l})
        result[f"step/{t}"] = Definition(OP, VERSION, {"position": t})
        return result

    def fork(self):
        """A transactional counterfactual with the same immutable model cut."""
        child = copy.copy(self)
        child._runtime = self._runtime.fork()
        return child

    @property
    def length(self):
        return self._length

    @property
    def stats(self):
        return self._runtime.stats

    def reset_stats(self):
        self._runtime.reset_stats()

    def _validate_frame(self, frame):
        if type(frame) is not Frame:
            raise ValueError("Frame required")
        self._bind_frame(canonical(frame.record()))

    def set_next(self, frame):
        """Prospective edit: freeze all previously processed tokens."""
        self._validate_frame(frame)
        old = self._runtime.demand("next").value
        if old != frame.record():
            self._runtime.update({"next": frame.record()})

    def append(self, token, frame=None):
        if type(token) is not int or not 0 <= token < self._vocab:
            raise ValueError("token out of vocabulary")
        if self._length >= arch.MAXLEN:
            raise ValueError("reference context limit")
        if frame is None:
            frame = Frame.from_record(self._runtime.demand("next").value)
        self._validate_frame(frame)
        t = self._length
        trial = self._runtime.fork()
        trial.update({f"token/{t}": token, f"frame/{t}": frame.record()},
                     definitions=self._definitions(t))
        result = trial.demand(f"step/{t}").value
        self._runtime, self._length = trial, t+1
        return result["scores"]

    def revise(self, start, stop, frame):
        """Retroactive edit of a half-open token interval, atomically repaired."""
        if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= self._length:
            raise ValueError("invalid revision interval")
        self._validate_frame(frame)
        rec = frame.record()
        changes = {f"frame/{t}": rec for t in range(start, stop)
                   if self._runtime.demand(f"frame/{t}").value != rec}
        if not changes:
            return
        trial = self._runtime.fork()
        trial.update(changes)
        # Sequential demands avoid deep recursive cold repair.
        for t in range(start, self._length):
            trial.demand(f"step/{t}")
        self._runtime = trial

    def scores(self, position=None):
        t = self._length - 1 if position is None else position
        if type(t) is not int or not 0 <= t < self._length:
            raise ValueError("unknown position")
        return self._runtime.demand(f"step/{t}").value["scores"]

    def logits(self, position=None):
        t = self._length - 1 if position is None else position
        if type(t) is not int or not 0 <= t < self._length:
            raise ValueError("unknown position")
        return _unpack(self._runtime.demand(f"step/{t}").value["logits"])

    def layer_metrics(self, position=None):
        """Captured residual diagnostics, in integer SCALE ticks. RMS and peak
        are measured state magnitudes, not Jacobian or stability certificates.
        """
        t=self._length-1 if position is None else position
        if type(t) is not int or not 0<=t<self._length:
            raise ValueError("unknown position")
        result=[]
        for l in range(len(self._cfg["kinds"])):
            x=_unpack(self._runtime.demand(f"layer/{t}/{l}").value["value"]).astype(np.float64)
            result.append((int(np.rint(np.sqrt(np.mean(x*x))*SCALE)),
                           int(np.rint(np.max(np.abs(x))*SCALE))))
        return tuple(result)

    def pick(self, axes=(), weights=()):
        return decision(self.scores(), axes, weights)

    def snapshot(self):
        return {"schema": "prlm.activation-session.v1", "model": self.model_id,
                "length": self._length, "runtime": self._runtime.export()}

    @classmethod
    def restore(cls, cfg, params, snapshot):
        obj = cls(cfg, params)
        if (type(snapshot) is not dict or set(snapshot) != {"schema", "model", "length", "runtime"}
                or snapshot["schema"] != "prlm.activation-session.v1" or snapshot["model"] != obj.model_id
                or type(snapshot["length"]) is not int or not 0 <= snapshot["length"] <= arch.MAXLEN):
            raise ValueError("snapshot/model mismatch")
        n, state = snapshot["length"], snapshot["runtime"]
        expected_facts = {"model", "next"} | {f"{kind}/{i}" for i in range(n) for kind in ("token", "frame")}
        expected_defs = {k: d.to_record() for i in range(n) for k, d in obj._definitions(i).items()}
        if (set(state["facts"]) != expected_facts or state["facts"]["model"] != obj.model_id
                or state["definitions"] != expected_defs or state["scope"] != obj._runtime.scope):
            raise ValueError("invalid activation schedule snapshot")
        obj._validate_frame(Frame.from_record(state["facts"]["next"]))
        for i in range(n):
            token = state["facts"][f"token/{i}"]
            if type(token) is not int or not 0 <= token < obj._vocab:
                raise ValueError("token out of vocabulary")
            obj._validate_frame(Frame.from_record(state["facts"][f"frame/{i}"]))
        obj._runtime = Runtime.restore(state, obj._registry)
        for i in range(n):
            obj._runtime.demand(f"step/{i}")
        obj._length = n
        return obj
