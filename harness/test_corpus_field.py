import unittest
import numpy as np
from corpus_field import SuffixAtlas,Field,NAMES,merge,fit_weights,likelihood_rows,online

class FieldTests(unittest.TestCase):
    def test_suffix_boundaries(self):
        a=SuffixAtlas([[1,2,3],[2,3,4],[1,2,5]],6)
        q=a.query((1,2))
        self.assertEqual(q[-1][0],2);np.testing.assert_array_equal(q[-1][1],[3,5])
        np.testing.assert_array_equal(q[-1][2],[1,1])
        self.assertEqual(a.query((3,2,3,1))[-1][0],1)
    def test_sparse_factors_and_causality(self):
        a=SuffixAtlas([[1,2,3],[1,2,5],[3,2,4]],6)
        f=Field(a);f.reveal_initial(1)
        p=np.array([.1,.1,.2,.3,.2,.1])
        for y in (2,3,1,2):
            anchors,fs=f.factors(p)
            dense=[]
            for z in fs:
                r=z.mass*anchors[z.anchor].copy();r[z.indices]+=z.extra;dense.append(r)
                self.assertAlmostEqual(r.sum(),1)
                self.assertAlmostEqual(z.probability(anchors,y),r[y])
            w=np.full(len(NAMES),1/len(NAMES))
            np.testing.assert_allclose(merge(anchors,fs,w),w@np.stack(dense),rtol=1e-14)
            with self.assertRaises(ValueError):f.factors(p)
            f.reveal(y)
        x=np.array([1,2,3,1,2,4]);y=x.copy();y[-1]=5
        ps=np.tile(p,(len(x),1))
        l=likelihood_rows(a,np.ones(6),ps,x);r=likelihood_rows(a,np.ones(6),ps,y)
        np.testing.assert_array_equal(l[:-1],r[:-1])
    def test_fit(self):
        L=np.array([[.9,.1],[.8,.2],[.7,.3]])
        w=fit_weights(L,pseudocount=.1)
        self.assertGreater(w[0],.9)
        self.assertLess(online(L,w,start=1),online(L,[.5,.5],start=1))
if __name__=="__main__":unittest.main()
