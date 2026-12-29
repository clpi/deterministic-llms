"""Finite deterministic parameter fitting and token-conditioned policies.

Selection is exact over the declared candidate list / integer hinge objective.
This is not a global optimum over continuous functions or neural training.
"""
from dataclasses import dataclass
import numpy as np
import arch
from activation_runtime import Frame, integer_scores, decision
from parametric_activation import canonical


@dataclass(frozen=True)
class Policy:
    default: Frame = Frame()
    by_token: tuple[tuple[int, Frame], ...] = ()

    def __post_init__(self):
        if type(self.default) is not Frame or type(self.by_token) is not tuple:
            raise ValueError("invalid activation policy")
        seen = set()
        for item in self.by_token:
            if (type(item) is not tuple or len(item) != 2 or type(item[0]) is not int
                    or item[0] < 0 or type(item[1]) is not Frame or item[0] in seen):
                raise ValueError("invalid token-conditioned frame")
            seen.add(item[0])
        object.__setattr__(self, "by_token", tuple(sorted(self.by_token, key=lambda x: x[0])))

    def frame(self, token):
        for t, frame in self.by_token:
            if t == token:
                return frame
        return self.default

    def record(self):
        return {"default": self.default.record(),
                "by_token": [[t, f.record()] for t, f in self.by_token]}


def evaluate(cfg, params, policy, examples):
    """Each example is (teacher-forced prefix, one target next token)."""
    vocab = params["emb"].shape[0]
    bound = {}
    for f in (policy.default, *(v for _, v in policy.by_token)):
        key = canonical(f.record())
        if key not in bound:
            bound[key] = f.bind(cfg, params)
    wrong, loss, steps = 0, 0, 0
    for prefix, target in examples:
        if (not prefix or len(prefix) > arch.MAXLEN or type(target) is not int
                or not 0 <= target < vocab or any(type(t) is not int or not 0 <= t < vocab for t in prefix)):
            raise ValueError("invalid fitting example")
        cache = arch.new_cache(cfg)
        for i, t in enumerate(prefix):
            cc, pp = bound[canonical(policy.frame(t).record())]
            scores = integer_scores(arch.step(pp, cc, cache, t, i))
            steps += 1
        wrong += decision(scores)["token"] != target
        loss += max(0, 1 + max(s for i, s in enumerate(scores) if i != target) - scores[target])
    return {"examples": len(examples), "wrong": wrong, "integer_hinge": loss, "steps": steps}


def fit(cfg, params, candidates, examples):
    """Canonical tie order, no test labels or adaptive candidate generation."""
    if not candidates or not examples:
        raise ValueError("nonempty declared candidates and calibration required")
    results = []
    for candidate in candidates:
        if type(candidate) is not Policy:
            raise ValueError("Policy required")
        result = evaluate(cfg, params, candidate, examples)
        results.append((candidate, result))
    return min(results, key=lambda item: (item[1]["wrong"], item[1]["integer_hinge"],
                                          canonical(item[0].record()))), results


def generate(cfg, params, prompt, count, policy, axes=(), weights=()):
    """Generate deterministically, retaining the realized frame at every position."""
    from activation_runtime import Session
    if not prompt or type(count) is not int or count < 0 or len(prompt) + count > arch.MAXLEN:
        raise ValueError("invalid generation length")
    sess = Session(cfg, params)
    for tok in prompt:
        sess.append(tok, policy.frame(tok))
    receipts = []
    for _ in range(count):
        pick = sess.pick(axes, weights)
        receipts.append(pick)
        tok = pick["token"]
        sess.append(tok, policy.frame(tok))
    return receipts, sess.snapshot()
