"""CPU negative controls, no checkpoint downloads."""
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import (GPT2Config, GPT2LMHeadModel, GPTNeoXConfig,
                          GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM)

from folded_activation import Fit
from transport_activation import Transport, inject
from transport_runtime import generate, load, save, selected_generate
from measure_transport import forward, new_adapter
from report_transport import select


def models():
    common = dict(vocab_size=37, hidden_size=16, num_hidden_layers=3,
                  num_attention_heads=2, intermediate_size=32)
    for cls, cfg in (
        (GPT2LMHeadModel, GPT2Config(n_embd=16, n_head=2, n_layer=3, vocab_size=37)),
        (GPTNeoXForCausalLM, GPTNeoXConfig(**common)),
        (LlamaForCausalLM, LlamaConfig(num_key_value_heads=1, **common)),
    ):
        cfg._attn_implementation = "eager"
        yield cls(cfg).requires_grad_(False).eval()


class TestTransport(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.ids = torch.randint(0, 37, (2, 11))

    def test_cube_and_incoming_contraction(self):
        x = torch.linspace(-1., 1., 513, dtype=torch.float64)
        for a in (-1., 0., 1.):
            y = inject(x, a)
            self.assertLessEqual(float(y.abs().max()), 1)
            self.assertLessEqual(float((y - inject(x, -a)).abs().max()), abs(a))

    def test_stream(self):
        ids = self.ids
        for model in models():
            with self.subTest(model=model.config.model_type):
                obj = Transport(model)
                baseline = model(input_ids=ids, use_cache=False).logits
                other = Fit(model, "lora")
                for a, b in zip(obj.params, other.params, strict=True):
                    self.assertTrue(torch.equal(a, b))
                self.assertTrue(torch.equal(baseline, obj.logits(ids)))
                with torch.no_grad():
                    for b in obj.params[1::2]:
                        b.normal_(std=.08)
                self.assertTrue(torch.equal(baseline, obj.logits(ids, strength=0)))
                full = obj.logits(ids)
                full.square().mean().backward()
                for p in obj.params:
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                self.assertFalse(torch.equal(full, obj.logits(ids, time=False)))
                self.assertFalse(torch.equal(full, obj.logits(ids, depth=False)))
                changed = ids.clone()
                changed[:, 6:] = (changed[:, 6:] + 1) % 37
                torch.testing.assert_close(obj.logits(changed)[:, :6], full[:, :6])
                state = None
                chunks = []
                for part in ids.split([3, 1, 5, 2], dim=1):
                    previous = state
                    z, state = obj.step(part, state)
                    if previous is not None:
                        with self.assertRaises(ValueError):
                            obj.step(part, previous)
                    self.assertEqual(len(state.lag), 3)
                    self.assertTrue(all(x.shape == (2, 1, 4) for x in state.lag))
                    chunks.append(z)
                torch.testing.assert_close(torch.cat(chunks, dim=1), full, atol=2e-6, rtol=2e-5)
                self.assertTrue(torch.equal(model(input_ids=ids, use_cache=False).logits, baseline))
                with self.assertRaises(ValueError):
                    Transport(model).step(ids, state)
                with torch.no_grad():
                    obj.params[0].add_(1)
                with self.assertRaises(ValueError):
                    obj.step(ids, state)

    def test_unwind(self):
        obj = Transport(next(models()))
        with self.assertRaisesRegex(RuntimeError, "nested"):
            with obj._install((), True, True, 1):
                with self.assertRaises(ValueError):
                    obj.logits(self.ids)
                raise RuntimeError("nested")
        self.assertFalse(obj.busy)
        self.assertTrue(all(not layer._forward_hooks for layer in obj.layers))
        with self.assertRaises(ValueError):
            obj.step(self.ids, strength=float("nan"))

    def test_runtime(self):
        model = next(models())
        obj = Transport(model)
        with torch.no_grad():
            for b in obj.params[1::2]:
                b.normal_(std=.05)
        binding = {"format": "transport-v1", "checkpoint": "a"}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"setting.safetensors"
            save(obj, path, binding)
            with self.assertRaises(ValueError):
                load(model, path, dict(binding, checkpoint="b"))
            restored = load(model, path, binding)
            torch.testing.assert_close(restored.logits(self.ids), obj.logits(self.ids))
            actual = generate(restored, self.ids, [256, 256, 256], 1.)
            prefix = self.ids
            for token in actual.split(1, dim=1):
                nxt = obj.logits(prefix, strength=obj.limit(1.))[:, -1].argmax(-1)
                self.assertTrue(torch.equal(nxt, token[:, 0]))
                prefix = torch.cat((prefix, token), 1)
            with self.assertRaises(ValueError):
                generate(restored, self.ids, [257], 1.)

    def test_selected_stream_and_selection(self):
        model = next(models())
        trials = {k: {"trace": [[.004, 12, 3.]] * 4}
                  for k in ("lora", "warp", "local", "transport")}
        self.assertEqual(select(3., trials)[1], "frozen")
        trials["local"]["trace"][1] = [.004, 24, 2.5]
        self.assertEqual(select(3., trials), (2.5, "local", [.004, 24]))
        for kind in ("frozen", *trials):
            obj = model if kind == "frozen" else new_adapter(model, kind)
            with torch.no_grad():
                if kind != "frozen":
                    for p in obj.params:
                        p.normal_(std=.05)
                tokens = selected_generate(model, obj, kind, self.ids, 3)
                prefix = self.ids
                for token in tokens.split(1, dim=1):
                    expected = forward(obj, prefix, kind)[:, -1].argmax(-1)
                    self.assertTrue(torch.equal(expected, token[:, 0]))
                    prefix = torch.cat((prefix, token), 1)

    def test_exact_envelope_and_scheduled_decode(self):
        obj = Transport(next(models()))
        self.assertEqual(obj.limit(0.), 1.)
        with torch.no_grad():
            obj.params[1].fill_(.125)
        self.assertEqual(max(obj.envelope()), .5)
        self.assertEqual(obj.limit(.125), .25)
        with self.assertRaises(ValueError):
            obj.limit(-.1)
        a, state = obj.step(self.ids[:, :5], strength=0.)
        b, _ = obj.step(self.ids[:, 5:], state, strength=.25)
        first, second = [], []
        state = None
        for t, part in enumerate(self.ids.split(1, dim=1)):
            z, state = obj.step(part, state, strength=0. if t < 5 else .25)
            (first if t < 5 else second).append(z)
        torch.testing.assert_close(a, torch.cat(first, 1), atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(b, torch.cat(second, 1), atol=2e-6, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
