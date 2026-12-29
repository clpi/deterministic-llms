import unittest
import itertools
import numpy as np
from state_portfolio import Leaf,Portfolio,causal_memory,make_chart

class PortfolioTests(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[.7,.2,.1],[.1,.2,.7]])
        self.q=np.array([[.3,.4,.3],[0.,1.,0.]])
        self.leaves=(Leaf(0,0,0),Leaf(1,1,.25))
        self.prior=np.array([.6,.4])
    def test_explicit_path_sum(self):
        for share in (0.,.125):
            f=Portfolio(self.leaves,self.prior,share)
            y=(0,2,1,2)
            likelihood=np.stack([self.p[0],.75*self.p[1]+.25*self.q[1]])
            exact=0.;best=0.
            for path in itertools.product(range(2),repeat=len(y)):
                w=self.prior[path[0]]*likelihood[path[0],y[0]]
                for i,j in enumerate(path[1:],1):
                    w*=((1-share)*(j==path[i-1])+share*self.prior[j])*likelihood[j,y[i]]
                exact+=w;best=max(best,w)
            for t in y:
                w=f.predict(self.p,self.q)
                self.assertAlmostEqual(w.sum(),1)
                f.reveal(t)
                self.assertTrue(f.check_bound())
            self.assertAlmostEqual(np.exp(-f.loss),exact,places=13)
            self.assertAlmostEqual(np.exp(f.viterbi.max()),best,places=13)
            posterior=f.predictive_weights().copy();f.reset_accounting()
            np.testing.assert_array_equal(f.predictive_weights(),posterior)
            f.predict(self.p,self.q);f.cancel()
            self.assertEqual(f.steps,0);np.testing.assert_array_equal(f.predictive_weights(),posterior)
    def test_no_double_reveal_and_alias(self):
        f=Portfolio(self.leaves,self.prior)
        with self.assertRaises(ValueError):f.reveal(1)
        p=f.predict(self.p,self.q);p[:]=0
        with self.assertRaises(ValueError):f.predict(self.p,self.q)
        f.reveal(0)
        self.assertGreater(f.predictive_weights()[0],self.prior[0])
    def test_causal_memory(self):
        p=np.array([0,1,0]);h=np.array([[1.,0],[0,1],[1,0]])
        m=causal_memory(p,h,4)
        self.assertEqual(m.shape,(4,4))
        np.testing.assert_allclose(m.sum(1),1)
        self.assertTrue(np.all(m[:,3]==0))
        self.assertGreater(m[2,1],m[0,1])
        self.assertGreater(m[3,1],m[3,0])
    def test_chart_prior(self):
        for n in (1,3,9):
            f=make_chart(n)
            self.assertAlmostEqual(f.prior[f.strength==0].sum(),.5)
            self.assertAlmostEqual(f.prior.sum(),1.)
    def test_factorization(self):
        f=Portfolio(self.leaves,self.prior)
        expect=.6*self.p[0]+.4*(.75*self.p[1]+.25*self.q[1])
        np.testing.assert_allclose(f.predict(self.p,self.q),expect,rtol=1e-15)
    def test_bad_probability(self):
        f=Portfolio(self.leaves,self.prior)
        for p in (np.zeros_like(self.p),np.full_like(self.p,np.nan),self.p*2):
            with self.assertRaises(ValueError):f.predict(p,self.q)
if __name__=="__main__":unittest.main()
