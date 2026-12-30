"""Mix full predictive distributions, including the unadapted decoder."""

import torch
from prefix_field import protect
from prefix_runtime import Decoder
from switch_field import EXPERTS

ARMS = (*EXPERTS, "switch", "protected", "frozen")


class Evidence:
    """The likelihood of a span updates the same posterior as its individual tokens."""

    def __init__(self, n=len(ARMS)):
        if n < 1:
            raise ValueError("no predictors")
        self.logw = torch.zeros(n, dtype=torch.double).log_softmax(0)

    def predict(self, distributions):
        if (
            distributions.ndim != 2
            or len(distributions) != len(self.logw)
            or not torch.isfinite(distributions).all()
            or distributions.logsumexp(1).abs().max() > 1e-5
        ):
            raise ValueError("expected normalized log probabilities")
        return (self.logw[:, None] + distributions).logsumexp(0)

    def observe(self, scores):
        if scores.shape != self.logw.shape or not torch.isfinite(scores).all():
            raise ValueError("invalid evidence")
        updated = self.logw + scores
        logp = updated.logsumexp(0)
        self.logw = updated - logp
        return logp


class _Readouts(Decoder):
    """Share one adapted KV cache and the same hidden states for ten predictors."""

    def _observe(self, token, logp, current):
        if not self.ids or len(self.ids) == self.window:
            self.safe_weights = logp.new_tensor(self.prior).log()
        else:
            self.safe_weights += self.safe[:, token]
        switched = super()._observe(token, logp, current)
        # Subtracting a per-row constant from the tilt preserves both the
        # winner constraint and the normalized distribution along each ray.
        shifts = protect(logp.expand_as(self.previous), torch.arange(len(logp)), self.previous)
        self.safe = (logp + shifts).log_softmax(1)
        guarded = (self.safe_weights.log_softmax(0)[:, None] + self.safe).logsumexp(0)
        if guarded.argmax() != logp.argmax():
            raise ArithmeticError("protected arm changed the winning token")
        return torch.cat([self.experts + logp, switched[None], guarded[None]])


class Portfolio:
    """Two forwards per step. Keep evidence across documents, never their KV caches."""

    def __init__(self, model, adapter, params):
        self.model, self.adapter, self.params = model, adapter, params
        self.state = Evidence()
        self.pending = None
        self.failed = False

    @torch.no_grad()
    def _predict(self, tokens):
        self.failed = True
        active = self.decoder.extend(tokens)
        for i in range(0, len(tokens), 96):
            out = self.model(
                input_ids=torch.tensor([tokens[i : i + 96]]),
                past_key_values=self.base,
                use_cache=True,
            )
            self.base = out.past_key_values
            if self.base is None:
                raise ValueError("requires KV cache")
        frozen = out.logits[0, -1].double().log_softmax(0)
        self.pending = torch.cat([active, frozen[None]])
        result = self.state.predict(self.pending)
        self.failed = False
        return result

    def extend(self, prompt):
        if self.failed or self.pending is not None or not prompt:
            raise ValueError("start a fresh document after finish")
        self.decoder = _Readouts(self.model, self.adapter, self.params, component="switch")
        self.base = None
        return self._predict(prompt)

    def finish(self, token):
        if (
            self.failed
            or self.pending is None
            or type(token) is not int
            or not 0 <= token < self.pending.shape[1]
        ):
            raise ValueError("expected one token for an outstanding prediction")
        result = self.state.observe(self.pending[:, token])
        self.pending = None
        self.base = self.decoder = None
        return result

    def step(self, token):
        if (
            self.failed
            or self.pending is None
            or type(token) is not int
            or not 0 <= token < self.pending.shape[1]
        ):
            raise ValueError("expected one token for an outstanding prediction")
        self.state.observe(self.pending[:, token])
        return self._predict([token])
