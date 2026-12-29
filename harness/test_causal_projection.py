import unittest
import numpy as np
from causal_projection import KernelProjection,causal_factors

class ProjectionTests(unittest.TestCase):
    def test_incremental_vs_direct(self):
        p=np.array([[.7,.2,.1],[.3,.3,.4],[.2,.5,.3],[.2,.2,.6]])
        h=np.array([[1.,0],[.5,.5],[0,1],[1.,.3]])
        ids=[2,1,0,2]
        k=KernelProjection(capacity=3,ridge=.3)
        for x,q,y in zip(h,p,ids):
            k.reveal(x,q,y)
            X=np.stack(k.x)
            K=np.exp(k.bandwidth*(np.clip(X@X.T,-1,1)-1))
            np.testing.assert_allclose(k.L@k.L.T,K+k.ridge*np.eye(len(X)),atol=1e-12)
            query=k.unit(h[0]);w=np.linalg.solve(K+k.ridge*np.eye(len(X)),k.kernel(X,query))
            R=np.stack([s*(np.eye(3)[t]-v) for s,t,v in zip(k.s,k.y,k.p)])
            np.testing.assert_allclose(k.correction(h[0],3),w@R,atol=1e-12)
            np.testing.assert_allclose(k.distributions(h[0],p[0]).sum(1),1.)
    def test_no_future(self):
        p=np.full((6,3),1/3);h=np.array([[1.,0],[0,1]]*3);a=np.array([1,2,1,2,1,2]);b=a.copy();b[-1]=0
        x=causal_factors(p,h,a);y=causal_factors(p,h,b)
        np.testing.assert_array_equal(x[:,:-1],y[:,:-1])
        self.assertFalse(np.array_equal(x[:,-1],y[:,-1]))
    def test_positive(self):
        k=KernelProjection()
        with self.assertRaises(ValueError):k.reveal([1,0],[.8,.2],2)
        with self.assertRaises(ValueError):KernelProjection(ridge=0)
        p=np.array([.8,.2]);np.testing.assert_allclose(k.distributions([1,0],p),np.stack([p]*3))
if __name__=="__main__":unittest.main()
