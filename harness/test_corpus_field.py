import unittest
import numpy as np
from corpus_field import SuffixAtlas,Field,NAMES,merge,fit_weights,likelihood_rows,online,hierarchical,likelihood_ratio,Evidence

class FieldTests(unittest.TestCase):
    def test_suffix_boundaries(self):
        a=SuffixAtlas([[1,2,3],[2,3,4],[1,2,5]],6)
        q=a.query((1,2))
        self.assertEqual(q[-1][0],2);np.testing.assert_array_equal(q[-1][1],[3,5])
        np.testing.assert_array_equal(q[-1][2],[1,1])
        self.assertEqual(a.query((3,2,3,1))[-1][0],1)
    def test_index_against_exhaustive_oracle(self):
        import itertools
        docs=[[0,2,1,2,1,0],[1,2,0],[2,1,1,0],[],[1,0,2,1]]
        a=SuffixAtlas(docs,3,order=4)
        for length in range(1,5):
            for q in itertools.product(range(3),repeat=length):
                expected=[]
                for k in range(1,length+1):
                    counts=np.zeros(3,dtype=int)
                    for doc in docs:
                        for i in range(k,len(doc)):
                            if tuple(doc[i-k:i])==q[-k:]:counts[doc[i]]+=1
                    if not counts.any():break
                    expected.append(counts)
                actual=a.query(q)
                self.assertEqual(len(actual),len(expected))
                for (k,labels,counts),e in zip(actual,expected):
                    r=np.zeros(3,dtype=int);r[labels]=counts
                    np.testing.assert_array_equal(r,e)
        # Cache must not alter the query answer.
        self.assertTrue(a._cache);expected=a.query((1,2,1));a._cache.clear()
        for e,r in zip(expected,a.query((1,2,1))):
            np.testing.assert_array_equal(e[1],r[1]);np.testing.assert_array_equal(e[2],r[2])
    def test_hierarchical_product_against_dense(self):
        a=SuffixAtlas([[0,1,2,3],[0,1,2,4],[4,1,3],[2,1,4]],5)
        p=np.array([.2,.1,.3,.3,.1]);anchors=np.stack([p,p,p,p,p,a.unigram])
        matches=a.query((0,1))
        f=hierarchical(matches,5,1.);q=a.unigram.copy()
        for _,ix,c in matches:
            w=c.sum()/(c.sum()+len(ix));q*=1-w;q[ix]+=w*c/c.sum()
        dense=f.mass*a.unigram.copy();dense[f.indices]+=f.extra
        np.testing.assert_allclose(dense,q,atol=1e-15)
        for b in (.5,1.,2.):
            z=likelihood_ratio(anchors,a.unigram,f,b)
            r=z.mass*p.copy();r[z.indices]+=z.extra
            d=p*(q/a.unigram)**b;d/=d.sum()
            np.testing.assert_allclose(d,r,atol=1e-15)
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
    def test_shared_log_transition(self):
        rng=np.random.default_rng(17);L=rng.uniform(.001,1.,(128,7));p=rng.uniform(.1,1.,7);p/=p.sum()
        for mode in ("static","bayes","share"):
            ev=Evidence(p,mode);w=p.copy()
            for l in L:
                np.testing.assert_allclose(ev.weights,w,rtol=1e-12,atol=1e-15)
                z=w@l;self.assertAlmostEqual(ev.reveal(l),-np.log(z),places=12)
                if mode=="bayes":w=w*l/z
                elif mode=="share":w=.975*w*l/z+.025*p
        self.assertTrue(np.isfinite(Evidence(p,"bayes").reveal(np.full(len(p),1e-250))))
    def test_fit(self):
        L=np.array([[.9,.1],[.8,.2],[.7,.3]])
        w=fit_weights(L,pseudocount=.1)
        self.assertGreater(w[0],.9)
        self.assertLess(online(L,w,start=1),online(L,[.5,.5],start=1))
if __name__=="__main__":unittest.main()
