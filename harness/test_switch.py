"""Independent exhaustive path enumeration, dense readouts and stream causality."""

import itertools
import math
import unittest

import torch
from collect_prefix import extract
from folded_activation import Fit
from measure_paths import path_margin
from measure_prefix import history
from prefix_runtime import Decoder
from switch_field import Switch, panel, penalty
from test_prefix_field import dense
from test_transport_activation import models


class TestSwitch(unittest.TestCase):
    def test_all_paths(self):
        torch.manual_seed(17)
        gains = torch.randn(2, 6, 3, dtype=torch.double)
        controller = Switch(2, 3)
        total = torch.zeros(2, dtype=torch.double)
        costs = []
        for t in range(6):
            w = controller.weights()
            torch.testing.assert_close(w.sum(1), torch.ones(2, dtype=torch.double))
            logp = (w.log() + gains[:, t]).logsumexp(-1)
            total += logp
            costs.append(-logp)
            controller.observe(gains[:, t])
            brute = torch.zeros_like(total)
            direct = torch.full((2, t + 1), math.inf, dtype=torch.double)
            prior = 0.0
            for path in itertools.product(range(3), repeat=t + 1):
                s = sum(i != j for i, j in itertools.pairwise(path))
                # Independent integral of r^s (1-r)^(t-s) over [0,1].
                integrated = math.factorial(s) * math.factorial(t - s) / math.factorial(t + 1)
                weight = ((s == 0) + integrated / (2**s)) / 6
                self.assertAlmostEqual(weight, math.exp(-penalty(t + 1, s, 3)))
                prior += weight
                score = gains[:, range(t + 1), list(path)].sum(1)
                brute += weight * score.exp()
                direct[:, s] = torch.minimum(direct[:, s], -score)
            self.assertAlmostEqual(prior, 1.0)
            torch.testing.assert_close(total, brute.log())
            optimal, _ = path_margin(-gains[:, : t + 1], torch.stack(costs, 1))
            torch.testing.assert_close(optimal, direct)
        with self.assertRaises(ValueError):
            controller.observe(torch.full((2, 3), torch.nan))
        with self.assertRaises(ArithmeticError):
            path_margin(-gains, torch.full((2, 6), 50.0))

    def test_cached_and_sparse(self):
        torch.manual_seed(42)
        rows = torch.tensor([[1, 2, 1, 6, 2, 3, 7, 2, 3, 4]])
        params = {
            k: (torch.randn(n) * 0.07).tolist()
            for k, n in [("surface", 10), ("deep", 19), ("feedback", 30), ("interaction", 18)]
        }
        params.update(neural=[5.0, 0.2], recency=[0.1, 0.1])
        for model in models():
            obj = Fit(model, "lora")
            with obj.active():
                logits = model(rows[:, :-1], use_cache=False).logits
                options = torch.tensor([7, 6, 1, 2])
                data = extract(model, rows, options=options)
                torch.testing.assert_close(data["options"], logits[:, :, options])
                changed = rows.clone()
                changed[:, 5:] = 0
                alt = extract(model, changed)
            p = history(data)
            pair = panel(p, params, data, 0)["switch"]
            expected = logits.double().log_softmax(-1) + dense(p, pair, 37)
            prefix = history(alt)
            torch.testing.assert_close(
                dense(prefix, panel(prefix, params, alt, 0)["switch"], 37)[:, :5],
                dense(p, pair, 37)[:, :5],
            )
            dec = Decoder(model, obj, params, component="switch")
            actual = torch.stack([dec.step(int(i)) for i in rows[0, :-1]])
            torch.testing.assert_close(actual, expected[0], atol=3e-5, rtol=3e-5)
            torch.testing.assert_close(actual.logsumexp(-1), torch.zeros(9, dtype=torch.double))
            standalone = Decoder(model, obj, params, component="interaction")
            direct = standalone.extend(rows[0, :-1].tolist())
            raw = panel(p, params, data, 0)["interaction"]
            expected = logits.double().log_softmax(-1) + dense(p, raw, 37)
            torch.testing.assert_close(direct, expected[0, -1], atol=3e-5, rtol=3e-5)
            with self.assertRaises(ValueError):
                Decoder(model, obj, params, component="switch", protected=True)

    def test_portfolio_adversarial_limit(self):
        from path_portfolio import ARMS, Evidence

        k = len(ARMS)
        state = Evidence()
        logp = (torch.eye(k, dtype=torch.double) * 40).log_softmax(1)
        forecast = state.predict(logp)
        token = int(forecast.argmin())
        regret = float(logp[:, token].max() - forecast[token])
        self.assertAlmostEqual(regret, math.log(k))
        with self.assertRaises(ValueError):
            state.predict(logp + 0.1)
        with self.assertRaises(ValueError):
            state.observe(torch.full((k,), torch.nan))

    def test_report(self):
        from report_switch import DEST, render

        self.assertEqual(render(), (DEST / "RESULTS.md").read_text())

    def test_portfolio(self):
        from path_portfolio import ARMS, Evidence, Portfolio

        torch.manual_seed(45)
        params = {
            k: (torch.randn(n) * 0.07).tolist()
            for k, n in [("surface", 10), ("deep", 19), ("feedback", 30), ("interaction", 18)]
        }
        params.update(neural=[5.0, 0.2], recency=[0.1, 0.1])
        for model in models():
            obj = Fit(model, "lora")
            for tensor in obj.params:
                tensor.data.normal_(0, 0.03)
            decoder = Portfolio(model, obj, params)
            scores = torch.zeros(len(ARMS), dtype=torch.double)
            actual = 0.0
            blocked = Evidence()
            block_total = 0.0
            for doc in ([3, 2, 3, 7, 2, 5, 6, 3, 1], [4, 3, 4, 1, 3, 2, 1, 4, 1]):
                rows = torch.tensor([doc])
                frozen = model(rows[:, :-1], use_cache=False).logits.double().log_softmax(-1)
                with obj.active():
                    data = extract(model, rows)
                    base = model(rows[:, :-1], use_cache=False).logits.double().log_softmax(-1)
                p = history(data)
                pairs = panel(p, params, data, 0)
                expected = torch.stack(
                    [
                        frozen[0] if k == "frozen" else (base + dense(p, pairs[k], 37))[0]
                        for k in ARMS
                    ]
                )
                current = decoder.extend(doc[:3])
                with self.assertRaises(ValueError):
                    decoder.extend(doc[:3])
                span = torch.zeros_like(scores)
                for t, token in enumerate(doc[3:], start=2):
                    torch.testing.assert_close(
                        decoder.pending, expected[:, t], atol=3e-5, rtol=3e-5
                    )
                    span += decoder.pending[:, token]
                    actual += float(current[token])
                    if t == len(doc) - 2:
                        torch.testing.assert_close(decoder.finish(token), current[token])
                    else:
                        current = decoder.step(token)
                scores += span
                block_total += float(blocked.observe(span))
                self.assertAlmostEqual(actual, block_total)
                self.assertAlmostEqual(actual, float(scores.logsumexp(0)) - math.log(len(ARMS)))
                self.assertLessEqual(-actual, -float(scores.max()) + math.log(len(ARMS)) + 1e-8)
                torch.testing.assert_close(blocked.logw, decoder.state.logw)
                with self.assertRaises(ValueError):
                    decoder.finish(1)


if __name__ == "__main__":
    unittest.main()
