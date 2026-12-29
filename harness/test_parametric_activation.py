import copy
import itertools
import unittest
import numpy as np
import arch
from parametric_activation import Plan, Rule, apply, configure, sites
from activation_runtime import Frame, Session, WeightEdit, decision, integer_scores, unchanged, certify_box
from activation_fit import Policy, fit, evaluate, generate


class ActivationTests(unittest.TestCase):
    def test_scope_order_and_zero(self):
        cfg = arch.CONFIGS["A5"]
        rules = (Rule("shift", 64), Rule("shift", -32, layer=1),
                 Rule("linear", 128, layer=1, site="ffn.expert", expert=2, channels=(5, 8)))
        a, b = Plan(rules), Plan(tuple(reversed(rules)))
        self.assertEqual(a.record(), b.record())
        self.assertEqual(a.bind(cfg).identity, b.bind(cfg).identity)
        x = np.zeros((1, arch.NE, arch.F), np.float32)
        z = apply(np, configure(cfg, a), "l1.", "ffn.expert", x, lambda x: x)
        self.assertTrue(np.all(z[0, 2, 5:8] == 0.1875))
        z[0, 2, 5:8] = 0.125
        self.assertTrue(np.all(z == 0.125))
        self.assertEqual(Plan((Rule("shift", 1), Rule("shift", -1))).bind(cfg).identity,
                         Plan().bind(cfg).identity)
        self.assertEqual(Plan.from_record(a.record()), a)

    def test_domain_rejections(self):
        for cfg, rule in [(arch.CONFIGS["S1"], Rule("linear", 1)),
                          (arch.CONFIGS["A1"], Rule("shift", 1, layer=99)),
                          (arch.CONFIGS["A1"], Rule("shift", 1, site="unknown")),
                          (arch.CONFIGS["A5"], Rule("shift", 1, expert=arch.NE)),
                          (arch.CONFIGS["A2"], Rule("shift", 1, channels=(0, 1000))),
                          (arch.CONFIGS["R3"], Rule("gain", 1, site="lstm.input")),
                          (arch.CONFIGS["A1"], Rule("slope", -193))]:
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                Plan((rule,)).bind(cfg)
        with self.assertRaises(ValueError):
            Plan((Rule("shift", 1024), Rule("shift", 1))).bind(arch.CONFIGS["A1"])
        with self.assertRaises(ValueError):
            Rule("shift", True)
        with self.assertRaises(ValueError):
            Frame.from_record({"schema": "wrong"})

    def test_all_architectures_and_sites(self):
        ids = np.array([1, 2, 3, 4, 5])
        for name, cfg in arch.CONFIGS.items():
            with self.subTest(architecture=name):
                p = arch.init(cfg, 31, 5)
                base = arch.full(np, p, cfg, ids)
                self.assertTrue(np.array_equal(base, arch.full(np, p, configure(cfg, Plan()), ids)))
                r = (Rule("shift", 71), Rule("slope", -43, layer=1))
                for s in sites(cfg):
                    # Every declared nonlinear site is exercised in isolation.
                    c = configure(cfg, Plan((Rule("shift", 97, layer=s.layer, site=s.name),)))
                    rows = arch.full(np, p, c, ids)
                    self.assertTrue(np.isfinite(rows).all(), s)
                    self.assertFalse(np.array_equal(rows, base), s)
                c = configure(cfg, Plan(r))
                full = arch.full(np, p, c, ids)
                cache = arch.new_cache(c)
                step = np.stack([arch.step(p, c, cache, int(t), i) for i, t in enumerate(ids)])
                self.assertLess(float(np.max(np.abs(full-step))), 1e-4)
                sess = Session(cfg, p)
                sess.set_next(Frame(Plan(r)))
                for i, t in enumerate(ids):
                    self.assertEqual(sess.append(int(t)), integer_scores(step[i]))
                self.assertTrue(np.array_equal(sess.logits(), step[-1]))
                snap = sess.snapshot()
                cold = Session.restore(cfg, p, snap)
                self.assertTrue(np.array_equal(cold.logits(), sess.logits()))
                self.assertEqual(cold.snapshot(), snap)

    def test_prospective_retroactive_and_joint(self):
        cfg = arch.CONFIGS["H1"]
        p = arch.init(cfg, 23, 9)
        a = Frame(Plan((Rule("shift", 80),)))
        b = Frame(Plan((Rule("slope", -64),)), (WeightEdit("emb", 0, 32),))
        sess = Session(cfg, p)
        for t in (1,2,3):
            sess.append(t)
        prefix = [sess.scores(i) for i in range(3)]
        sess.set_next(a)
        self.assertEqual(prefix, [sess.scores(i) for i in range(3)])
        for t in (4,5,6):
            sess.append(t)
        snap = sess.snapshot()
        sess.revise(3,5,b)
        self.assertEqual(prefix, [sess.scores(i) for i in range(3)])
        self.assertFalse(any(f"step/{i}" in sess.stats["by_node"] for i in range(3)))
        # Independent canonical cold loop, not Runtime.restore alone.
        cache=arch.new_cache(cfg)
        for i,(token,frame) in enumerate(zip((1,2,3,4,5,6),(Frame(),Frame(),Frame(),b,b,a))):
            c, pp = frame.bind(cfg,p)
            logits=arch.step(pp,c,cache,token,i)
            self.assertTrue(np.array_equal(logits,sess.logits(i)))
        old = Session.restore(cfg,p,snap)
        self.assertFalse(np.array_equal(old.logits(4),sess.logits(4)))
        valid = sess.snapshot()
        with self.assertRaises(ValueError):
            sess.revise(1,4,Frame(weights=(WeightEdit("missing",0,5),)))
        self.assertEqual(valid,sess.snapshot())
        tampered=copy.deepcopy(valid)
        tampered["runtime"]["facts"]["token/0"]=23
        with self.assertRaises(ValueError):
            Session.restore(cfg,p,tampered)
        p2=arch.init(cfg,23,10)
        with self.assertRaises(ValueError):
            Session.restore(cfg,p2,valid)

    def test_integer_certificate_and_fit(self):
        self.assertEqual(decision([3,3,2]),{"token":0,"score":3,"margin":0,"strict":False})
        self.assertEqual(decision([3,3,2],axes=([0,0,3],),weights=(2,))["token"],2)
        for a in itertools.product(range(-1,2),repeat=3):
            for b in itertools.product(range(-1,2),repeat=3):
                receipt=unchanged(list(a),list(b))
                self.assertFalse(receipt["sufficient"] and not receipt["same_pick"])
                self.assertFalse(receipt["tie_aware_sufficient"] and not receipt["same_pick"])
        intervals=((-1,-1),(-1,0),(-1,1),(0,0),(0,1),(1,1))
        for a in itertools.product(range(-1,2),repeat=3):
            chosen=decision(list(a))["token"]
            for box in itertools.product(intervals,repeat=3):
                lo,hi=map(list,zip(*box))
                actual=all(decision([x+d for x,d in zip(a,ds)])["token"]==chosen
                           for ds in itertools.product(*(range(l,h+1) for l,h in box)))
                self.assertEqual(certify_box(list(a),lo,hi)["admitted"],actual)
        cfg=arch.CONFIGS["A2"]; p=arch.init(cfg,17,2)
        choices=(Policy(),Policy(Frame(Plan((Rule("shift",140),)))),
                 Policy(by_token=((1,Frame(Plan((Rule("shift",-140),)))),)))
        examples=[((1,2,3),4),((7,1),6)]
        (winner,ans),results=fit(cfg,p,choices,examples)
        (w2,a2),_=fit(cfg,p,tuple(reversed(choices)),examples)
        self.assertEqual(winner,w2); self.assertEqual(ans,a2)
        self.assertEqual(ans,evaluate(cfg,p,winner,examples))
        self.assertEqual(len(results),len(choices))
        g1, snap1 = generate(cfg,p,[1,2,3],4,winner)
        g2, snap2 = generate(cfg,p,[1,2,3],4,winner)
        self.assertEqual(g1,g2); self.assertEqual(snap1,snap2)
        self.assertEqual(Session.restore(cfg,p,snap1).length,7)


if __name__ == "__main__":
    unittest.main()
