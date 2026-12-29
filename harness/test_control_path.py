import itertools
import unittest
from dataclasses import replace
import numpy as np
from control_path import Row, Projection, compile_path, direct, Cell, Index
from check_control_path import verify


class ControlTests(unittest.TestCase):
    def test_random_compilation_and_inverse(self):
        rng = np.random.default_rng(8213)
        for _ in range(70):
            def draw(shape):
                return rng.integers(-5,6,shape)
            q = int(rng.integers(2,32))
            head = Projection(draw((4,5)),draw((4,5)),draw(5))
            rows = {p:Row(draw(4),draw(4),head) for i in range(3)
                    for p in itertools.product(range(5),repeat=i)}
            source = rows.__getitem__
            path = compile_path(source,q,3)
            ix = Index(source,q,3,path)
            other = Index(source,q,1,compile_path(source,q,1))
            by_tick = {t:direct(source,q,3,t) for t in range(-q,q+1)}
            for t,tokens in by_tick.items():
                self.assertEqual(ix(t),tokens)
            for v in range(5):
                expected = min((t for t,a in by_tick.items()
                                if a[-1]==v and a[0]==by_tick[0][0]),
                               key=lambda t:(abs(t),t),default=None)
                self.assertEqual(ix.nearest(0,lambda a:a[-1]==v,guards=(other,)),expected)

    def test_dip_and_invalid_proofs(self):
        # Score difference u^2 - 1/4, so the winner changes twice, ties to 0.
        row = Row([1],[1],Projection([[-4,0]],[[4,0]],[3,0]))
        source = lambda _:row
        q = 2**70
        cells = compile_path(source,q,1)
        self.assertEqual(cells,(Cell(-q,-q//2,(0,)),Cell(1-q//2,q//2-1,(1,)),Cell(q//2,q,(0,))))
        ix = Index(source,q,1,cells)
        for t in (-q, -q//2+1,0,q//2-1,q):
            self.assertEqual(ix(t),direct(source,q,1,t))
        for bad in ((Cell(-q,q,(0,)),),cells[:-1],cells[1:],
                    (replace(cells[0],hi=-q//2+1),)+cells[1:],
                    (replace(cells[0],tokens=(True,)),)+cells[1:]):
            with self.assertRaises(ValueError):
                verify(source,q,1,bad)
        with self.assertRaises(OverflowError):
            compile_path(source,q,1,limit=1)
        with self.assertRaises(ValueError):
            Row([2**50],[2],Projection([[2**50,1]],[[1,1]],[0,0]))

    def test_guarded_schedule_against_all_ticks(self):
        from control_schedule import Schedule
        rng = np.random.default_rng(1284)
        q = 3
        for _ in range(12):
            def make():
                def draw(shape):
                    return rng.integers(-2,3,shape)
                head = Projection(draw((3,3)),draw((3,3)),draw(3))
                return {p:Row(draw(3),draw(3),head) for i in range(3)
                        for p in itertools.product(range(3),repeat=i)}
            left,right = make(),make()
            def execute(rows,ticks):
                out = ()
                for t in ticks:
                    out += (rows[out].direct(t,q),)
                return out
            origin = tuple(rng.integers(-q,q+1,3).tolist())
            ref,guard = execute(left,origin),execute(right,origin)
            focal,protected = Schedule(left.__getitem__,q),Schedule(right.__getitem__,q)
            result = focal.solve(origin,lambda seq:seq[-1]!=ref[-1],guards=(protected,),
                                 allow_prefix=lambda seq:seq[0]==ref[0])
            candidates = []
            for ticks in itertools.product(range(-q,q+1),repeat=3):
                seq = execute(left,ticks)
                if seq[-1]!=ref[-1] and seq[0]==ref[0] and execute(right,ticks)==guard:
                    candidates.append((sum(abs(a-b) for a,b in zip(origin,ticks)),ticks,seq))
            self.assertEqual(result.count,len(candidates))
            self.assertEqual((result.distance,result.ticks,result.tokens),
                             min(candidates,default=(None,None,None)))
            self.assertEqual(focal.solve(origin,lambda seq:True).count,(2*q+1)**3)
            with self.assertRaises(OverflowError):
                Schedule(left.__getitem__,q,max_rows=1).solve(origin,lambda _:True)

    def test_two_controls_against_exhaustive_arrangements(self):
        from control_bias import synthesize
        from control_surface import scores
        rng = np.random.default_rng(288)
        for _ in range(250):
            q = int(rng.integers(1,9))
            v = int(rng.integers(2,7))
            f = int(rng.integers(v))
            def random_row():
                x = lambda shape:rng.integers(-3,4,shape)
                return Row(x(4),x(4),Projection(x((4,v)),x((4,v)),x(v)))
            a,b = random_row(),random_row()
            answer = synthesize(a,b,q,f)
            wanted,protected = a.direct(0,q),b.direct(0,q)
            options = []
            for t in range(-q,q+1):
                X,Y = scores(a,q,t),scores(b,q,t)
                # Every possible winner change in the unbounded bias axis
                # lies at a score difference or immediately beside it.
                probes = {0}
                for row in (X,Y):
                    for z in row:
                        probes.update(z-row[f]+d for d in (-1,0,1))
                for bias in probes:
                    win = lambda row:max(range(v),key=lambda j:row[j]+bias*(j==f))
                    if win(X)!=wanted and win(Y)==protected:
                        options.append((abs(t),abs(bias),t,bias,win(X)))
            self.assertEqual(None if answer is None else (answer.tick,answer.bias,answer.token),
                             min(options)[2:] if options else None)

    def test_trained_backbone_observations(self):
        import arch
        from measure_control_path import Model
        from train_control_path import fit, quantize
        rng = np.random.default_rng(7)
        cfg = arch.CONFIGS["A2"]
        p = arch.init(cfg,17,seed=6)
        ids = np.array([1,3,5,7,8])
        h = arch.full(np,p,cfg,ids,return_hidden=True)
        self.assertTrue(np.array_equal(h @ p["emb"].T,arch.full(np,p,cfg,ids)))
        head = fit(h,rng.integers(0,17,5),17,2,epochs=2)
        model = Model(cfg,p,head)
        source = model.observe((1,3))
        for suffix in ((5,7),(5,8),(5,7,8),(5,8,9)):
            ref = model.observe((1,3)+suffix)(())
            self.assertTrue(np.array_equal(ref.z,source(suffix).z))
            self.assertEqual(ref.direct(1,2),source(suffix).direct(1,2))
        self.assertEqual(source.stats().currsize,6)
        candidate = compile_path(source,64,3)
        index = Index(source,64,3,candidate)
        for tick in range(-64,65):
            self.assertEqual(index(tick),direct(source,64,3,tick))

    def test_tie_island_and_replay_binding(self):
        # Only the zero tick ties, and it belongs to the smaller token.
        row = Row([1],[1],Projection([[0,-1]],[[0,1]],[0,1]))
        cells = compile_path(lambda _:row,7,1)
        self.assertEqual(cells[1],Cell(0,0,(0,)))
        other = Row([0],[1],row.head)
        with self.assertRaises(ValueError):
            verify(lambda _:other,7,1,cells)
        with self.assertRaises(ValueError):
            row.z[0]=9


if __name__ == "__main__":
    unittest.main()
