import itertools,unittest
import numpy as np
from tensor_evidence import TensorEvidence

class TensorTests(unittest.TestCase):
    def test_dense_transition_oracle(self):
        rng=np.random.default_rng(4);p=rng.uniform(.1,1.,(2,3,2));p/=p.sum()
        shares=(.1,.04,.0);e=TensorEvidence(p,shares)
        states=list(itertools.product(range(2),range(3),range(2)));T=np.ones((12,12))
        for i,x in enumerate(states):
            for j,y in enumerate(states):
                for a,r in enumerate(shares):
                    q=p.sum(axis=tuple(k for k in range(3) if k!=a))
                    T[i,j]*=(1-r)*(x[a]==y[a])+r*q[y[a]]
        w=p.ravel()
        for _ in range(12):
            l=rng.uniform(.01,1.,p.shape);z=w@l.ravel()
            self.assertAlmostEqual(e.reveal(l),-np.log(z),places=12)
            w=(w*l.ravel()/z)@T
            np.testing.assert_allclose(e.weights.ravel(),w,atol=1e-14,rtol=1e-12)
            self.assertTrue(e.check())
        e.reset_accounting();self.assertTrue(e.check())
    def test_zero_share_correlated(self):
        p=np.array([[.49,.01],[.01,.49]])
        e=TensorEvidence(p,(0.,0.));l=np.array([[.1,.3],[.2,.9]])
        e.reveal(l);np.testing.assert_allclose(e.weights,p*l/(p*l).sum())
if __name__=="__main__":unittest.main()
