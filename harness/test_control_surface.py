import itertools
import unittest
import numpy as np
from control_path import Projection, Row
from control_surface import solve, Strip


class SurfaceTests(unittest.TestCase):
    def test_exact_unions(self):
        rng = np.random.default_rng(551)
        for _ in range(100):
            def draw(shape):
                return rng.integers(-3,4,shape)
            q,limit = int(rng.integers(1,6)),int(rng.integers(1,8))
            focus = int(rng.integers(3))
            def pool():
                h = Projection(draw((2,3)),draw((2,3)),draw(3))
                return {prefix:Row(draw(2),draw(2),h)
                        for i in range(2) for prefix in itertools.product(range(3),repeat=i)}
            sources = [pool().__getitem__,pool().__getitem__]
            def run(source,t,b):
                seq = ()
                for _ in range(2):
                    row = source(seq)
                    logits = (np.maximum(0,row.z*q+row.s*t) @ (row.head.W*q+row.head.D*t)
                              +row.head.c*q*q)
                    logits[focus] += b
                    seq += (int(np.argmax(logits)),)
                return seq
            original,guard = [run(source,0,0) for source in sources]
            def allow(i,p):
                return (p==guard[:len(p)] if i else
                        p[0]!=original[0] and (len(p)<2 or p[-1]==original[-1]))
            ans = solve(sources,q,focus,limit,2,allow)
            choices = []
            for t,b in itertools.product(range(-q,q+1),range(-limit,limit+1)):
                x,y = [run(source,t,b) for source in sources]
                if x[0]!=original[0] and x[-1]==original[-1] and y==guard:
                    choices.append((abs(t),abs(b),t,b,(x,y)))
            self.assertEqual(ans.count,len(choices))
            self.assertEqual((ans.tick,ans.bias,ans.traces),
                             min(choices)[2:] if choices else (None,None,None))
            all_ticks = solve(sources,q,focus,limit,2,lambda *_:True)
            self.assertEqual(all_ticks.count,(2*q+1)*(2*limit+1))
            self.assertEqual((all_ticks.tick,all_ticks.bias),(0,0))

    def test_zero_width_and_huge_counts(self):
        domain = Strip(-10**30,10**30,(0,0,0),(0,0,1))
        parts = list(domain.divide((1,0,0)))
        self.assertEqual(sum(p.count() for _,p in parts),2*10**30+1)
        self.assertEqual(sum(p.count() for focus,p in parts if focus),1)
        for _,p in parts:
            self.assertGreater(p.count(),0)


if __name__ == "__main__":
    unittest.main()
