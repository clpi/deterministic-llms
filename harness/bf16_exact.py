"""Record 5035: lossless half-size storage for float32 weights that are exactly bfloat16 values.

Qwen weights are published in bfloat16, so the float32 model holds each weight as the exact upcast of a
bfloat16 number. compress() keeps such a Linear weight in bfloat16 and upcasts it at the moment of use; the
upcast is exact, so every matmul sees the very float32 tensor it saw before and every output is bit for bit
the same (tested in test_bf16_exact.py). A weight that is not exactly representable, a weight shared with an
embedding (tied heads) and every non-Linear parameter stay float32. Embedding tables are kept too, so
logits keep using the same float32 table. This halves the resident size of the Linear weights, which is
what lets the 1.7B generator and the 1.5B reward model fit a 16 GB runner.
"""
import types


def exact(w, torch):
    return w.dtype == torch.float32 and torch.equal(w, w.to(torch.bfloat16).to(torch.float32))


def _forward(self, x):
    return self._f.linear(x, self.w16.to(self._torch.float32), self.bias)


def compress(model, torch):
    """In place. Returns (Linear weights compressed, float32 bytes freed)."""
    import torch.nn.functional as F
    shared = set()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Embedding):
            shared.add(id(mod.weight))
    n = freed = 0
    for mod in model.modules():
        if not isinstance(mod, torch.nn.Linear) or id(mod.weight) in shared or not exact(mod.weight.data, torch):
            continue
        w16 = mod.weight.data.to(torch.bfloat16).contiguous()
        freed += mod.weight.numel() * 2
        del mod.weight                                  # drops the float32 Parameter
        mod.register_buffer("w16", w16, persistent=False)
        mod._f, mod._torch = F, torch
        mod.forward = types.MethodType(_forward, mod)
        n += 1
    return n, freed
