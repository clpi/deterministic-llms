import unittest
import numpy as np
from certified_worlds import decide

class CertifiedWorldTests(unittest.TestCase):
    def test_lazy_exact_and_adversarial(self):
        p=np.array([[.9,.05,.05],[0.,1.,0.],[0.,1.,0.]])
        w=np.array([.9,.05,.05]);seen=[]
        r=decide(w,lambda i:(seen.append(i) or p[i]),3)
        self.assertEqual(seen,[0]);self.assertEqual(r["token"],int((w@p).argmax()))
        self.assertGreater(r["margin"],r["remaining_mass"])
    def test_random_exact(self):
        rng=np.random.default_rng(9)
        for _ in range(250):
            p=rng.dirichlet(np.ones(15),size=9);w=rng.dirichlet(.2*np.ones(9))
            r=decide(w,lambda i:p[i],15);truth=w@p
            self.assertEqual(r["token"],int(truth.argmax()))
            self.assertLessEqual(r["probability_lower"],truth[r["token"]]+1e-13)
            self.assertGreaterEqual(r["probability_upper"],truth[r["token"]]-1e-13)
    def test_tie_requires_full(self):
        p=np.array([[.9,.1],[.1,.9]]);r=decide([.5,.5],lambda i:p[i],2)
        self.assertEqual(r["evaluated"],[0,1]);self.assertEqual(r["token"],0)
if __name__=="__main__":unittest.main()
