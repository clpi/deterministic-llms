"""Rank-preserving causal activation transport for frozen decoder MLPs.

Each call uses an exclusive model. No per-sequence state lives on the model.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
import math

import torch

from folded_activation import Fit, sites


def inject(local, incoming):
    """A bounded update on the unit cube with incoming Jacobian norm <= 1/2."""
    return local + (0.5 * (1 - local.square())) * incoming


def rms(x):
    return (x.square().mean(-1, keepdim=True) + 1e-8).sqrt()


@dataclass
class Stream:
    owner: object
    version: tuple
    past: object
    lag: tuple
    consumed: bool = False


class Transport:
    """Same two matrices, shapes and initialization as the rank-four Fit.

    Cache objects are consumed linearly, as HF may update KV storage in place.
    Supply unpadded contiguous tokens with a fixed batch order.
    """
    def __init__(self, model):
        self.model = model
        self.params = Fit(model, "lora").params
        self.layers = [getattr(mlp, post) for _, mlp, _, _, post in sites(model)]
        self.busy = False

    @torch.no_grad()
    def envelope(self):
        """Maximum correction RMS / smoothed branch RMS over each rank cube."""
        b = self.params[1]
        corners = torch.tensor(list(product((-1., 1.), repeat=b.size(0))),
                               dtype=torch.float64, device=b.device)
        return tuple(float((corners @ matrix.double()).square().mean(-1).max().sqrt())
                     for matrix in self.params[1::2])

    def limit(self, budget):
        """Largest uniform strength satisfying all local envelopes in real arithmetic."""
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("expected a finite nonnegative RMS budget")
        bounds = self.envelope()
        if not all(map(math.isfinite, bounds)):
            raise ValueError("nonfinite adapter")
        peak = max(bounds)
        return 1.0 if peak <= budget else budget / peak

    @contextmanager
    def _install(self, lag, time, depth, strength):
        if self.busy or self.model.training or not 0 <= strength <= 1:
            raise ValueError("requires exclusive eval mode and strength in [0,1]")
        self.busy = True
        handles, outgoing = [], []
        vertical = None

        def hook(i):
            a, b = self.params[2*i:2*i+2]

            def route(module, args, y):
                nonlocal vertical
                if len(outgoing) != i:
                    raise RuntimeError("unexpected MLP traversal")
                x = args[0]
                u = torch.tanh((x / rms(x)) @ a)
                outgoing.append(u[:, -1:].clone())
                if time:
                    prev = lag[i] if lag else torch.zeros_like(u[:, :1])
                    u = inject(u, torch.cat((prev, u[:, :-1]), dim=1))
                if depth and vertical is not None:
                    u = inject(u, vertical)
                vertical = u
                return y + strength * rms(y) * (u @ b)
            return route

        try:
            for i, layer in enumerate(self.layers):
                handles.append(layer.register_forward_hook(hook(i)))
            yield outgoing
            if len(outgoing) != len(self.layers):
                raise RuntimeError("incomplete MLP traversal")
        finally:
            for h in handles:
                h.remove()
            self.busy = False

    def logits(self, ids, *, time=True, depth=True, strength=1.0):
        with self._install((), time, depth, strength):
            return self.model(input_ids=ids, use_cache=False).logits.float()

    @torch.no_grad()
    def step(self, ids, state=None, *, strength=1.0):
        """Run one chunk without replay. Strength changes affect new tokens only."""
        if ids.ndim != 2 or not ids.numel():
            raise ValueError("expected a nonempty token matrix")
        version = tuple(p._version for p in self.params)
        past, lag = None, ()
        if state is not None:
            if (state.consumed or state.owner is not self or state.version != version or
                    state.lag[0].shape[0] != len(ids)):
                raise ValueError("consumed, foreign, stale or incompatible stream")
            past, lag = state.past, state.lag
        with self._install(lag, True, True, strength) as outgoing:
            if state is not None:
                state.consumed = True
            result = self.model(input_ids=ids, past_key_values=past, use_cache=True)
        if result.past_key_values is None:
            raise RuntimeError("decoder did not return a KV cache")
        return result.logits.float(), Stream(self, version, result.past_key_values, tuple(outgoing))
