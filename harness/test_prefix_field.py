"""Executable controls for causality, sparse calibration, online regret and replay."""
import unittest

import torch

from collect_prefix import extract
from folded_activation import Fit
from measure_prefix import PRIOR, history, measure, predictors
from prefix_field import Prefix, calibrate, protect
from prefix_runtime import Decoder
from measure_context import variants
from test_transport_activation import models


def dense(p, pair, vocab):
    a, b = pair
    result = b[...,None].expand(-1,-1,vocab).clone()
    i,j,k = p.valid.nonzero(as_tuple=True)
    result[i,j,p.ids[i,k]] = a[i,j,k]
    return result


class TestPrefix(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.rows = torch.tensor([[0,3,0,4,3,0,4,3,0,1], [1,1,1,1,1,1,2,2,1,0]])
        self.params = {"surface": torch.randn(10).mul(.1).tolist(),
                       "deep": torch.randn(19).mul(.1).tolist(),
                       "recency": dict(scale=.1, weight=.2),
                       "neural": dict(scale=5., weight=.1)}

    def test_reference_and_regret(self):
        model = next(models())
        data = extract(model, self.rows)
        p = history(data)
        logp = model(self.rows[:,:-1], use_cache=False).logits.log_softmax(-1)
        result = predictors(p, self.params, data)
        gains = {}
        for method, pair in result.items():
            z = logp.double() + dense(p, pair, 37)
            torch.testing.assert_close(z.logsumexp(-1), torch.zeros_like(z[:,:,0]),
                                       atol=1e-6, rtol=0)
            true = z.gather(2, data["target"].unsqueeze(-1)).squeeze(-1)
            expected = (z.argmax(-1) == data["target"]).sum(-1).tolist()
            if method == "protected":
                self.assertTrue(torch.equal(z.argmax(-1), logp.argmax(-1)))
            stats = measure(p, data, pair)
            self.assertEqual(expected, stats["correct"])
            torch.testing.assert_close(-true.mean(-1), true.new_tensor(stats["nll"]))
            gains[method] = p.observed(pair, data["target"]).cumsum(1)
        components = torch.stack([gains[k] for k in ("lora", "surface", "deep")], -1)
        evidence = components + components.new_tensor(PRIOR).log()
        torch.testing.assert_close(gains["mixture"], evidence.logsumexp(-1))
        self.assertTrue((gains["mixture"] >= evidence.amax(-1)-1e-10).all())
        theta = calibrate(p, data["target"], p.design())
        self.assertTrue(torch.isfinite(theta).all())
        fit = p.tilted(p.design().double() @ theta)
        self.assertGreaterEqual(float(p.observed(fit, data["target"]).sum()), -1e-8)

    def test_ties(self):
        s = torch.tensor([[0.,0.,-1.],[-1.,0.,-.3]], dtype=torch.double)
        shift = torch.tensor([[0.,1.,3.],[2.,0.,2.]], dtype=torch.double)
        adjusted = protect(s, torch.arange(3), shift)
        self.assertTrue(torch.equal((s+adjusted).argmax(-1), s.argmax(-1)))
        self.assertTrue(0 < adjusted[1,2] < .3)
        ids = torch.tensor([[4,4,0]])
        p = Prefix(ids, torch.full((1,3,3), -2.), torch.ones(1,3,3,3))
        data = dict(target=torch.tensor([[1,1,0]]), truth=p.old[:,:,0],
                    other=p.old[:,:,0], index=torch.ones_like(ids))
        result = measure(p, data, (torch.zeros_like(p.old), torch.zeros(1,3)))
        self.assertEqual(result["correct"], [3])

    def test_prediction_feedback(self):
        model = next(models())
        obj = Fit(model, "lora")
        data = extract(model, self.rows)
        base = model(self.rows[:,:-1], use_cache=False).logits.log_softmax(-1)
        params = dict(self.params, feedback=(torch.randn(30)*.05).tolist(),
                      neural=[5., .1], recency=[.1,.2])
        p = history(data)
        pred = variants(p, params, data)
        for key in ("feedback","deep","surface"):
            dec = Decoder(model, obj, params, component=key)
            actual = dec.extend(self.rows[0,:-1].tolist())
            expected = base.double() + dense(p, pred[key], 37)
            torch.testing.assert_close(actual, expected[0,-1], atol=2e-5, rtol=2e-5)
        for key in ("mixture", "protected"):
            dec = Decoder(model, obj, params, protected=key=="protected")
            actual = torch.stack([dec.step(int(i)) for i in self.rows[0,:-1]])
            expected = base.double() + dense(p, pred[key], 37)
            torch.testing.assert_close(actual, expected[0], atol=2e-5, rtol=2e-5)
        changed = self.rows.clone()
        changed[:,5:] = 7
        alt = history(extract(model, changed))
        torch.testing.assert_close(p.design(feedback=True)[:,:5,:5],
                                   alt.design(feedback=True)[:,:5,:5])
        # A repeated forecast that fails to materialize gives negative feedback.
        d = p.design(feedback=True)
        self.assertLess(float(d[0,1,0,19]), 0.)
        self.assertGreater(float(d[1,1,0,19]), 0.)

    def test_stream_and_future(self):
        for model in models():
            obj = Fit(model, "lora")
            with torch.no_grad():
                for matrix in obj.params[1::2]:
                    matrix.normal_(std=.02)
            with obj.active():
                data = extract(model, self.rows)
                base = model(self.rows[:,:-1], use_cache=False).logits.log_softmax(-1)
                alt = self.rows.clone()
                alt[:,5:] = 6
                changed = history(extract(model, alt))
            p = history(data)
            ratios = predictors(p, self.params)["mixture"]
            expected = base.double() + dense(p, ratios, 37)
            later = dense(changed, predictors(changed, self.params)["mixture"], 37)
            torch.testing.assert_close(later[:,:5], dense(p, ratios, 37)[:,:5])
            dec = Decoder(model, obj, self.params)
            actual = torch.stack([dec.step(int(i)) for i in self.rows[0,:-1]])
            torch.testing.assert_close(actual, expected[0], atol=2e-5, rtol=2e-5)
            for surface in (True, False):
                dec = Decoder(model, obj, self.params, surface=surface)
                dec.extend(self.rows[0,:5].tolist())
                last = dec.extend(self.rows[0,5:-1].tolist())
                key = "surface" if surface else "mixture"
                ref = base.double() + dense(p, predictors(p, self.params)[key], 37)
                torch.testing.assert_close(last, ref[0,-1], atol=2e-5, rtol=2e-5)
                if surface:
                    self.assertIsNone(dec.memory)
            dec = Decoder(model, obj, self.params, protected=True)
            actual = torch.stack([dec.step(int(i)) for i in self.rows[0,:-1]])
            pred = dense(p, predictors(p, self.params, data)["protected"], 37)
            torch.testing.assert_close(actual, (base.double()+pred)[0], atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
