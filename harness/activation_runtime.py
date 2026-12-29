"""Reactive activation/weight schedules over arch.step and the existing Runtime.

This is a bounded reference implementation, not an optimized KV store. Cached
state is a complete exact-byte snapshot per position, for auditable repair.
Neural arithmetic remains backend-specific; the decision is exact on captured
integer scores. Historical tokens are teacher-forced, not silently regenerated.
"""
from dataclasses import dataclass
import base64
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import platform
import numpy as np

import arch
from incremental_runtime import Definition, Registry, Runtime
from parametric_activation import Plan, SCALE, canonical, configure

OP = "prlm.arch.activation-step"
VERSION = "1"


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
class Frame:
    activation: Plan = Plan()
    weights: tuple[WeightEdit, ...] = ()

    def __post_init__(self):
        if (type(self.activation) is not Plan or type(self.weights) is not tuple
                or any(type(w) is not WeightEdit for w in self.weights)
                or len(self.weights) > 4096):
            raise ValueError("invalid parameter frame")
        object.__setattr__(self, "weights", tuple(sorted(self.weights, key=lambda w: (w.name, w.index, w.ticks))))

    def record(self):
        return {"schema": "prlm.activation-frame.v1", "activation": self.activation.record(),
                "weights": [[w.name, w.index, w.ticks] for w in self.weights]}

    @classmethod
    def from_record(cls, value):
        if (type(value) is not dict or set(value) != {"schema", "activation", "weights"}
                or value["schema"] != "prlm.activation-frame.v1" or type(value["weights"]) is not list
                or any(type(w) is not list or len(w) != 3 for w in value["weights"])):
            raise ValueError("invalid parameter frame schema")
        return cls(Plan.from_record(value["activation"]), tuple(WeightEdit(*w) for w in value["weights"]))

    def bind(self, cfg, base):
        configured = configure(cfg, self.activation)
        edits = {}
        for w in self.weights:
            if w.name not in base or w.index >= base[w.name].size:
                raise ValueError("weight selector out of bounds")
            key = w.name, w.index
            edits[key] = edits.get(key, 0) + w.ticks
        p = dict(base)
        copied = set()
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
        if "activation_plan" in cfg:
            raise ValueError("frames, not a mutable config, own activation parameters")
        self._cfg = json.loads(canonical(cfg))
        self._p = {}
        h = hashlib.sha256(canonical(self._cfg).encode())
        h.update(canonical([np.__version__, platform.machine(), platform.python_version(),
                            platform.platform(), VERSION]).encode())
        for name in ("arch.py", "parametric_activation.py", "activation_runtime.py", "incremental_runtime.py"):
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

        def evaluate(reader, args):
            t = args["position"]
            if reader.get("model") != model_id:
                raise ValueError("model identity mismatch")
            token = reader.get(f"token/{t}")
            cc, pp = bind_frame(canonical(reader.get(f"frame/{t}")))
            cache = arch.new_cache(cc) if t == 0 else _unpack(reader.get(f"step/{t-1}")["cache"])
            logits = arch.step(pp, cc, cache, token, t)
            return {"cache": _pack(cache), "logits": _pack(logits), "scores": integer_scores(logits)}

        self._registry = Registry().register(OP, VERSION, evaluate)
        self._runtime = Runtime({"model": model_id, "next": Frame().record()}, {}, self._registry,
                                scope="prlm.activation:" + model_id)
        self._length = 0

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
                     definitions={f"step/{t}": Definition(OP, VERSION, {"position": t})})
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
        expected_defs = {f"step/{i}": Definition(OP, VERSION, {"position": i}).to_record() for i in range(n)}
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
