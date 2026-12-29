"""Tiny real-model tests for the folding compiler and sufficient statistics."""
import unittest

import torch
from torch.nn import functional as F

from causal_readout import Readout, Statistics, fit_readout
from deep_reconfiguration import Decoder, Edit, inverse, pick
from folded_activation import Fit, Warp, logits, train
from folded_runtime import Live,RecipeDecoder,decode_recipe,encode_recipe
import test_pretrained_adaptation as fixtures
from test_deep_reconfiguration import backend


class Folded(unittest.TestCase):
    def setUp(self):
        fixtures.TorchAdapterTests.setUp(self)

    def test_dense_likelihood_and_causality(self):
        ids = torch.tensor([4,5,2,4,5,4,5,2,3,1,4])
        groups = torch.arange(31)%5
        x = torch.randn(len(ids),len(groups))
        stats = Statistics.collect(x,ids,groups)
        parameters = [torch.randn(shape,requires_grad=True) for shape in [(5,),(5,5),(11,)]]
        r = Readout(groups,*parameters)
        y = r.apply(x,ids)
        delta = F.cross_entropy(y[:-1],ids[1:])-F.cross_entropy(x[:-1],ids[1:])
        grouped = stats.delta(*parameters)
        torch.testing.assert_close(grouped,delta,rtol=1e-5,atol=1e-6)
        for a,b in zip(torch.autograd.grad(delta,parameters),torch.autograd.grad(grouped,parameters)):
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        for t in range(1,len(ids)):
            torch.testing.assert_close(y[:t],r.apply(x[:t],ids[:t]))
        fitted = fit_readout(groups,[stats])
        self.assertLess(float(stats.delta(fitted.bias,fitted.pair,fitted.coeff)),0)

    def test_suffix_reduction(self):
        from folded_suffix import BINS, SuffixAtlas, SuffixReadout, buckets, learn
        import numpy as np
        ids = torch.tensor([1,2,3,1,2,4,1,2,3])
        atlas = SuffixAtlas([[1,2,3],[1,2,4],[2,4,5],[1,2,3]],31)
        z = torch.randn(len(ids),31)
        mass,labels = [],[]
        for i,prob in enumerate(z[:-1].softmax(-1).numpy()):
            keys = buckets(atlas,ids[:i+1].tolist(),prob)
            mass.append(np.bincount(keys,weights=prob,minlength=BINS))
            labels.append(keys[ids[i+1]])
        coeff = learn(mass,labels)
        corrected = SuffixReadout(atlas,coeff)
        y = corrected.apply(z,ids)
        for i in range(1,len(ids)+1):
            self.assertTrue(torch.equal(y[:i],corrected.apply(z[:i],ids[:i])))
        dense = F.cross_entropy(y[:-1],ids[1:])-F.cross_entropy(z[:-1],ids[1:])
        reduced = (np.log(np.stack(mass)@np.exp(coeff))-coeff[labels]).mean()
        self.assertAlmostEqual(float(dense),reduced,places=5)
        self.assertLess(reduced,0)
        with self.assertRaises(ValueError):
            SuffixReadout(atlas,[float("nan")]*BINS)

    def test_fold_and_restore(self):
        for model in self.models:
            decoder = Decoder(backend(model).realizer)
            original = list(model.parameters())
            baseline = decoder.cold(self.ids,())
            w = Fit(model,"warp")
            for p in w.params:
                p.data.uniform_(-.09,.09)
            warp = Warp.from_params(w.params)
            oracle = decoder.cold(self.ids,warp.program(model))
            patch = warp.compile(model)
            with self.assertRaises(RuntimeError),patch.active():
                actual = logits(model,self.ids)
                torch.testing.assert_close(oracle,actual,atol=2e-6,rtol=2e-5)
                with self.assertRaises(ValueError),patch.active():
                    self.fail("nested installation allowed")
                raise RuntimeError("test rollback")
            self.assertTrue(torch.equal(baseline,decoder.cold(self.ids,())))
            self.assertEqual([id(p) for p in original],[id(p) for p in model.parameters()])
            self.assertFalse(torch.equal(oracle,baseline))

    def test_training_and_recipe(self):
        for model in self.models:
            backend(model)
            original = logits(model,self.ids)
            for name in ("warp","gain","prompt","lora"):
                fit,stats = train(model,name,self.ids.repeat(4,1),self.ids)
                self.assertEqual(stats["steps"],2)
                self.assertTrue(torch.equal(original,logits(model,self.ids)))
            warp = Warp.from_params(Fit(model,"warp").params)
            factors = [(a.detach(),torch.randn_like(b)*.02)
                       for a,b in zip(fit.params[::2],fit.params[1::2])]
            r = Readout(torch.arange(31)%4,torch.randn(4),torch.randn(4,4),torch.randn(11))
            recipe = encode_recipe("fixture",warp,r,factors)
            live = Live(model,*decode_recipe(recipe,"fixture",model,r.groups))
            self.assertTrue(torch.equal(original[0],live.forward(self.ids,0)))
            before = live.forward(self.ids,256)
            from folded_suffix import BINS, SuffixAtlas, SuffixReadout
            suffix = SuffixReadout(SuffixAtlas([[7,8,9],[8,3]],31),list(range(BINS)))
            last = suffix.apply(before,self.ids[0])[-1]
            self.assertTrue(torch.equal(suffix.next_logits(live,self.ids),last))
            self.assertEqual(live.generate(self.ids,[256],suffix),[int(pick(last))])
            with self.assertRaises(ValueError):
                live.generate(self.ids,[128],suffix)
            decoder = RecipeDecoder(backend(model).realizer,live)
            programs = [(),(Edit(1,"",(("tanh",0),)),)]
            indexed = RecipeDecoder(decoder.realizer,live,suffix=suffix)
            self.assertTrue(torch.equal(indexed.cold(self.ids,())[0,-1],last))
            self.assertTrue(torch.equal(indexed.shared(self.ids,programs)[0][1],
                                        indexed.cold(self.ids,programs[1])))
            results,_ = decoder.shared(self.ids,programs)
            self.assertTrue(torch.equal(before,results[0][0]))
            self.assertTrue(torch.equal(decoder.cold(self.ids,programs[1]),results[1]))
            response = inverse(decoder,self.ids,programs,[int(pick(before[-1]))],2)
            self.assertTrue(response["complete"])
            self.assertEqual(response["matches"][0][0],0)
            self.assertFalse(torch.equal(before,live.forward(self.ids,1)))
            budget = 2*live.bytes_per_level()
            self.assertEqual(live.prepare([0,1,1,256],budget),budget)
            self.assertEqual(sum(p.bytes() for p in live._cache.values()),budget)
            with self.assertRaises(ValueError):
                live.prepare([1,2,3],budget)
            with self.assertRaises(ValueError):
                live.forward(self.ids,2)
            self.assertTrue(torch.equal(before,live.forward(self.ids,256)))
            live.clear()
            self.assertTrue(torch.equal(before,live.forward(self.ids,256)))
            self.assertTrue(torch.equal(original,logits(model,self.ids)))
            with self.assertRaises(ValueError):
                decode_recipe(recipe,"other",model,r.groups)
            with self.assertRaises(ValueError):
                decode_recipe(dict(recipe,channels=recipe["bias"]),"fixture",model,r.groups)
            with self.assertRaises(ValueError):
                live.forward(self.ids,-1)


if __name__=="__main__":
    unittest.main()
