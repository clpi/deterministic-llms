import unittest
import numpy as np
from response_fit import solve,program_template
class FitTests(unittest.TestCase):
    def test_convex_surrogate(self):
        base=np.zeros((32,3));D=np.zeros((2,32,3))
        D[0,:,0]=2;D[1,:,1]=2
        x,trace=solve(base,D,np.zeros(32,dtype=int))
        self.assertGreater(x[0],0);self.assertLess(trace[-1],trace[0])
        self.assertTrue(all(a>=b for a,b in zip(trace,trace[1:])))
        self.assertTrue(np.all(abs(x)<=1))
    def test_constant_offsets(self):
        rng=np.random.default_rng(0);p=rng.normal(size=(9,5));D=rng.normal(size=(3,9,5));y=rng.integers(0,5,size=9)
        x,a=solve(p,D,y);z,b=solve(p+100,D+rng.normal(size=(3,9,1)),y)
        np.testing.assert_allclose(x,z,atol=1e-10)
    def test_depth_partition(self):
        k,template=program_template(7,"act")
        self.assertEqual(k,3);self.assertEqual(len(template),7)
        self.assertEqual({o[1] for _,_,code,_ in template for o in code if o[0]=="param"},{"0","1","2"})
if __name__=="__main__":unittest.main()
