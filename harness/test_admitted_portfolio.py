import unittest
import numpy as np
from admitted_portfolio import evaluate

class AdmittedPortfolioTests(unittest.TestCase):
    def test_no_retrospective_scoring(self):
        p=np.full((2,6,3),1/3);h=np.array([[1.,0],[0,1]]*3);ids=np.array([0,1,2,0,1,2])
        a=evaluate(p,h,ids,3,weights=[.5,.5])
        q=p.copy();q[:,:2]=np.array([.01,.01,.98])
        b=evaluate(q,h,ids,3,weights=[.5,.5])
        self.assertEqual(a,b)
        self.assertGreaterEqual(a["min_bound_slack"],-1e-8)
        self.assertEqual(a["count"],3)
if __name__=="__main__":unittest.main()
