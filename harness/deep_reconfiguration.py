"""Replayable nonlinear decoder programs on frozen PretrainedAtlas models.

An edit names a block-relative module ("" is the residual stream after that
block). Block N with path "" means final normalization. Register zero is the
module output. Each instruction appends one register. Only the last register
is written back. Use the model exclusively while hooks are installed.
"""
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import itertools
import operator

import torch
import torch.nn.functional as F

from parametric_activation import SCALE
from pretrained_adaptation import FrozenPrefix, _first, decoder_parts


UNARY = {"tanh": torch.tanh, "sigmoid": torch.sigmoid, "silu": F.silu,
         "relu": F.relu, "gelu": F.gelu, "abs": torch.abs, "sin": torch.sin,
         "square": torch.square, "softsign": F.softsign,
         "sum": lambda x: x.sum(-1, keepdim=True),
         "mean": lambda x: x.mean(-1, keepdim=True),
         "rms": lambda x: x.square().mean(-1, keepdim=True).sqrt(),
         "rotate": lambda x: x.roll(1, -1)}
BINARY = {"add": operator.add, "sub": operator.sub, "mul": operator.mul,
          "min": torch.minimum, "max": torch.maximum}


@dataclass(frozen=True)
class Edit:
    layer: int
    path: str
    code: tuple
    start: int = 0
    stop: int | None = None
    channels: tuple | None = None

    def __post_init__(self):
        if (type(self.layer) is not int or self.layer < 0 or type(self.path) is not str
                or type(self.start) is not int or self.start < 0 or
                self.stop is not None and (type(self.stop) is not int or self.stop <= self.start)):
            raise ValueError("invalid layer or position interval")
        c = self.channels
        if c is not None and (type(c) is not tuple or len(c) != 2 or
                              any(type(x) is not int for x in c) or not 0 <= c[0] < c[1]):
            raise ValueError("invalid channel interval")
        if type(self.code) is not tuple or not self.code:
            raise ValueError("nonempty immutable code required")
        for i, node in enumerate(self.code, 1):
            if type(node) is not tuple or not node or type(node[0]) is not str:
                raise ValueError("invalid instruction")
            op, *args = node
            if any(type(a) is not int for a in args):
                raise ValueError("integer operands required")
            if op == "const" and len(args) == 1 and abs(args[0]) < 2**31:
                continue
            if op == "vector" and args and all(abs(a) < 2**31 for a in args):
                continue
            if op in ("input","source") and not args:
                continue
            arity = 1 if op in UNARY else 2 if op in BINARY else -1
            if len(args) != arity or any(a < 0 or a >= i for a in args):
                raise ValueError("unknown operation, arity or forward reference")

    def apply(self, y, args):
        if y.ndim != 3 or not y.is_floating_point():
            raise ValueError("expected [batch,time,channel] output")
        if self.channels and self.channels[1] > y.size(-1):
            raise ValueError("channel outside module")
        region = (slice(None), slice(self.start, self.stop),
                  slice(*self.channels) if self.channels else slice(None))
        x = y[region]
        registers = [x]
        for op, *a in self.code:
            if op == "const":
                v = x.new_tensor(a[0]/SCALE)
            elif op == "vector":
                v = x.new_tensor(a)/SCALE
            elif op == "source":
                if (not args or not torch.is_tensor(args[0]) or not args[0].is_floating_point()
                        or args[0].ndim != 3 or args[0].shape[:2] != y.shape[:2]):
                    raise ValueError("source requires aligned floating-point sequence")
                v = args[0][:,self.start:self.stop]
            elif op == "input":
                if not args or not torch.is_tensor(args[0]) or args[0].shape != y.shape:
                    raise ValueError("input requires a matching positional tensor")
                v = args[0][region]
            elif op in UNARY:
                v = UNARY[op](registers[a[0]])
            else:
                left, right = registers[a[0]], registers[a[1]]
                if (left.ndim and right.ndim and left.size(-1) != right.size(-1)
                        and 1 not in (left.size(-1), right.size(-1))):
                    raise ValueError("incompatible register widths")
                v = BINARY[op](left, right)
            registers.append(v)
        if registers[-1].ndim and registers[-1].size(-1) not in (1,x.size(-1)):
            raise ValueError("incompatible result width")
        if not torch.isfinite(registers[-1]).all():
            raise ValueError("non-finite edit")
        out = y.clone()
        out[region] = registers[-1]
        return out


def bind(program, ticks):
    """Replace named tick operands by fixed-point constants before grouping."""
    used = set()
    def node(inst):
        if inst[0] != "param":
            return inst
        if len(inst) != 2 or type(inst[1]) is not str or inst[1] not in ticks:
            raise ValueError("unbound parameter")
        used.add(inst[1])
        return ("const", ticks[inst[1]])
    result = tuple(Edit(layer, path, tuple(map(node, code)), **scope)
                   for layer, path, code, scope in program)
    if used != set(ticks):
        raise ValueError("unused parameter")
    return result


@contextmanager
def install(modules, edits):
    handles = []
    seen = set()
    try:
        for i, edit in enumerate(edits):
            def hook(m, args, output, i=i, edit=edit):
                if i in seen:
                    raise ValueError("ambiguous repeated module")
                seen.add(i)
                return _first(output, lambda y: edit.apply(y, args))
            handles.append(modules[edit.layer, edit.path].register_forward_hook(hook))
        yield
        if len(seen) != len(edits):
            raise ValueError("module was bypassed")
    finally:
        for handle in reversed(handles):
            handle.remove()


def invoke(module, call, x):
    args, kwargs = call
    if args:
        return module(x, *args[1:], **kwargs)
    return module(**{**kwargs, "hidden_states": x})


class Decoder:
    def __init__(self, realizer, state=None):
        self.realizer = realizer
        self.state = (0,)*len(realizer.atlas.axes) if state is None else tuple(state)
        realizer._validate(realizer.atlas.frame(self.state))
        layers, norm, _, _ = decoder_parts(realizer.model)
        self.depth = len(layers)
        self.modules = {(i, p): m for i, layer in enumerate(layers)
                        for p, m in layer.named_modules()}
        self.modules[self.depth, ""] = norm
        if len(set(self.modules.values())) != len(self.modules):
            raise ValueError("shared blocks are not supported")

    def validate(self, ids, programs):
        if (ids.ndim != 2 or ids.size(1) == 0 or not programs
                or any(m.training for m in self.realizer.model.modules())):
            raise ValueError("need nonempty input and programs in eval mode")
        for p in programs:
            if type(p) is not tuple or any(type(e) is not Edit or
                                          (e.layer,e.path) not in self.modules for e in p):
                raise ValueError("unsupported decoder program")

    @torch.no_grad()
    def cold(self, ids, program):
        self.validate(ids, [program])
        r = self.realizer
        with r.realize(self.state), install(self.modules, program):
            logits = r.model(input_ids=ids, use_cache=False).logits.float()
        return r.mix(logits, ids, self.state)

    @torch.no_grad()
    def shared(self, ids, programs):
        """Exact common-prefix evaluation. No reuse between input sequences.

        Baseline supplies positional arguments, masks and unmodified states.
        Each changed edge is executed once, even after an edited ancestor.
        """
        programs = tuple(programs)
        self.validate(ids, programs)
        r = self.realizer
        schedule = [defaultdict(list) for _ in programs]
        for plan, edits in zip(schedule, programs):
            for edit in edits:
                plan[edit.layer].append(edit)
        with r.realize(self.state):
            cut = FrozenPrefix(r, ids)
            result = [None]*len(programs)
            stack = [(0, range(len(programs)), None)]
            while stack:
                i, indices, x = stack.pop()
                groups = defaultdict(list)
                for j in indices:
                    groups[tuple(schedule[j].get(i, ()))].append(j)
                for edits, members in groups.items():
                    hidden = x
                    if hidden is None and edits:
                        args, kw = cut.calls[i]
                        hidden = args[0] if args else kw["hidden_states"]
                    if i < self.depth:
                        if hidden is not None:
                            with install(self.modules, edits):
                                y = invoke(cut.layers[i], cut.calls[i], hidden)
                            hidden = y[0] if isinstance(y, tuple) else y
                            cut.layer_calls += 1
                        stack.append((i+1, members, hidden))
                    else:
                        logits = cut.baseline
                        if hidden is not None:
                            with install(self.modules, edits):
                                logits = cut.head(invoke(cut.norm, cut.calls[i], hidden)).float()
                            cut.readouts += 1
                        logits = r.mix(logits, ids, self.state)
                        for j in members:
                            result[j] = logits
        return result, dict(layers=cut.layer_calls, readouts=cut.readouts)


def pick(logits):
    scores = (logits.double()*SCALE).round()
    if not (scores.abs() < 2**31).all():
        raise ValueError("invalid score domain")
    return scores.argmax(-1)


def inverse(decoder, ids, programs, target, budget):
    """Complete finite preimage for a greedy continuation, None = wildcard.

    Budget counts whole configurations. An unsearched suffix remains unknown.
    Group by actual generated history before sharing decoder computations.
    """
    target = tuple(target)
    vocab = decoder.realizer.model.config.vocab_size
    if (ids.size(0) != 1 or type(budget) is not int or budget < 0 or not target or
            any(t is not None and (type(t) is not int or not 0 <= t < vocab) for t in target)):
        raise ValueError("invalid inverse query")
    programs = tuple(itertools.islice(programs, budget+1))
    count = min(budget, len(programs))
    active = {(): list(range(count))} if count else {}
    layers = readouts = 0
    for wanted in target:
        nxt = defaultdict(list)
        for history, indices in active.items():
            tokens = torch.cat((ids, ids.new_tensor([history])), dim=1)
            rows, work = decoder.shared(tokens, [programs[i] for i in indices])
            layers += work["layers"]
            readouts += work["readouts"]
            for i, row in zip(indices, rows):
                token = int(pick(row[0,-1]))
                if wanted is None or wanted == token:
                    nxt[history+(token,)].append(i)
        active = nxt
    return dict(complete=len(programs) <= budget, checked=count, layers=layers,
                readouts=readouts, matches=sorted((i,h) for h,group in active.items() for i in group))
