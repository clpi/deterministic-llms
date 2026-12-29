import unittest
import numpy as np
from corpus_field import SuffixAtlas,NAMES
from joint_computation import evaluate,likelihood_matrix,fit_coupling
class JointTests(unittest.TestCase):
    def test_real_emission_cartesian(self):
        a=SuffixAtlas([[0,1,2,3],[0,1,4],[1,2,4]],5)
        ids=np.array([0,1,2,3,0,1,4])
        p=np.array([.1,.2,.3,.2,.2]);worlds=np.tile(p,(2,len(ids),1));worlds[1]=worlds[1,:,::-1]
        L=likelihood_matrix(a,np.ones(5),worlds,ids)
        prior=np.ones(L.shape[1:]);prior/=prior.sum()
        fitted=fit_coupling(L,prior)
        self.assertAlmostEqual(float(fitted.sum()),1.)
        c=dict(worlds=[0,1],factors=list(range(len(NAMES))),prior=fitted,shares=[.02,.04])
        v=evaluate(a,np.ones(5),worlds,ids,{"joint":c},start=3)["joint"]
        self.assertEqual(v["count"],4);self.assertGreaterEqual(v["min_bound_slack"],-1e-8)
if __name__=="__main__":unittest.main()
