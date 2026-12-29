import copy
import itertools
import unittest
import numpy as np
import arch
from activation_runtime import Frame, Session, WeightEdit, WeightFactor, decision
from parametric_activation import Plan, Rule
from computation_controls import Control, sites
from adaptive_compute import (Axis, Atlas, Constraint, State, Observation, Counterfactual,
    LeastSquares, SimplexLeastSquares, Feedback, Equilibrium, Amortized, Secant, optimize, generate,
    pure_observer, target_observer, verify_receipt, fit_amortized)


class UnifiedComputeTests(unittest.TestCase):
    def test_all_operator_domains_and_architectures(self):
        ids=np.array([1,2,3,4])
        for name,cfg in arch.CONFIGS.items():
            with self.subTest(name=name):
                p=arch.init(cfg,19,3)
                values={"norm":48,"memory":48,"mixer":-64,"ffn":-32,
                        "attention":96,"routing":1,"precision":10,"output":64}
                # Each operator really changes the result, not just a metadata flag.
                base=arch.full(np,p,cfg,ids)
                for op in {op for _,op in sites(cfg)}:
                    f=Frame(controls=(Control(op,values[op]),))
                    cc,pp=f.bind(cfg,p)
                    self.assertFalse(np.array_equal(arch.full(np,pp,cc,ids),base), (name,op))
                frame=Frame(Plan((Rule("shift",32),)),(WeightEdit("emb",0,16),),
                            tuple(Control(op,values[op]) for op in {op for _,op in sites(cfg)}))
                self.assertEqual(Frame.from_record(frame.record()),frame)
                cc,pp=frame.bind(cfg,p)
                yy=arch.full(np,pp,cc,ids)
                cache=arch.new_cache(cc)
                cold=np.stack([arch.step(pp,cc,cache,int(tok),i) for i,tok in enumerate(ids)])
                # Precision boundaries can distinguish nearly equal floating
                # paths; canonical dynamic semantics are sequential.
                self.assertLess(np.max(abs(yy-cold)),.01)
                sess=Session(cfg,p)
                for i,tok in enumerate(ids):
                    sess.append(int(tok),frame)
                    np.testing.assert_array_equal(sess.logits(),cold[i])
                snap=sess.snapshot()
                self.assertEqual(Session.restore(cfg,p,snap).snapshot(),snap)

    def test_dependency_cone_and_atomic_rollback(self):
        cfg=arch.CONFIGS["H1"]; p=arch.init(cfg,23,9); sess=Session(cfg,p)
        for tok in (1,2,3,4):
            sess.append(tok)
        original=sess.snapshot()
        for frame, expected in [(Frame(controls=(Control("output",32),)),0),
                                (Frame(controls=(Control("mixer",-70,3),)),1),
                                (Frame(controls=(Control("mixer",-70,1),)),3)]:
            trial=sess.fork()
            trial.revise(3,4,frame)
            self.assertEqual(sum(n for k,n in trial.stats["by_node"].items() if k.startswith("layer/")),expected)
            cache=arch.new_cache(cfg)
            for i,tok in enumerate((1,2,3,4)):
                cc,pp=(frame if i==3 else Frame()).bind(cfg,p)
                row=arch.step(pp,cc,cache,tok,i)
                np.testing.assert_array_equal(trial.logits(i),row)
            self.assertEqual(sess.snapshot(),original)
        with self.assertRaises(ValueError):
            sess.revise(2,3,Frame(controls=(Control("routing",1),)))
        self.assertEqual(sess.snapshot(),original)

    def test_lattice_and_observer_contract(self):
        atlas=Atlas((Axis("a",0,256,Frame(controls=(Control("output",128),))),
                     Axis("b",0,256,Frame(controls=(Control("output",-128),)))),
                    (Constraint((1,1),256,256),))
        self.assertEqual(atlas.frame((128,128)),Frame())
        self.assertEqual(atlas.frame((256,0)).controls,(Control("output",128),))
        self.assertFalse(atlas.admitted((128,127)))
        self.assertEqual(list(atlas.neighbors((128,128),64)),[(64,192),(192,64)])
        with self.assertRaises(ValueError): atlas.frame((0,0))
        state=State((128,128),task=(16,-16),context=(-16,16))
        self.assertEqual(state.realize(),(128,128))
        self.assertEqual(state.with_realized((64,192),"token").realize(),(64,192))
        # Strictly contractive map fixed point, and refusal of a unit slope.
        o=Observation((0,),(0,1),(12,))
        self.assertEqual(list(Equilibrium(((0,0),(0,0)),(64,192)).propose(atlas,(128,128),o)),[(64,192)])
        with self.assertRaises(ValueError):
            list(Equilibrium(((256,0),(0,0)),(0,0)).propose(atlas,(128,128),o))

    def test_real_oracle_search_replay_and_budget(self):
        cfg=arch.CONFIGS["A2"]; p=arch.init(cfg,31,5)
        sess=Session(cfg,p)
        for tok in (1,2,3):
            sess.append(tok)
        original=sess.snapshot()
        atlas=Atlas((Axis("late-shift",-256,256,Frame(Plan((Rule("shift",200,layer=3),)))),
                     Axis("readout",-128,128,Frame(controls=(Control("output",128),)))))
        start=State((0,0))
        # A deterministic discrete target derived from a fixed external
        # predicate on token identity; no target label is exposed to the solver.
        observer=pure_observer(lambda token,scores:(int(token%3!=0),abs(token%3)),"mod3")
        problem=Counterfactual(sess,4,atlas,observer,"mod3")
        state,selected,receipt=optimize(problem,start,budget=12)
        self.assertLessEqual(tuple(receipt["result"]),tuple(receipt["baseline"]))
        self.assertLessEqual(len(receipt["attempts"]),12)
        self.assertLess(receipt["work"]["layers"],4*receipt["work"]["evaluated"])
        self.assertEqual(sess.snapshot(),original)
        self.assertEqual(selected.length,4)
        self.assertEqual(selected.snapshot(),Session.restore(cfg,p,selected.snapshot()).snapshot())
        self.assertTrue(verify_receipt(sess,atlas,start,observer,receipt))
        altered=copy.deepcopy(receipt); altered["result"]=[-1,0]
        with self.assertRaises(ValueError): verify_receipt(sess,atlas,start,observer,altered)
        exhausted=optimize(Counterfactual(sess,4,atlas,observer,"mod3"),start,budget=1)[2]
        self.assertTrue(exhausted["exhausted"])
        self.assertEqual(exhausted["baseline"],exhausted["result"])
        self.assertEqual(state.realize(),tuple(receipt["selected"]))

    def test_proposal_methods_share_admission(self):
        cfg=arch.CONFIGS["A5"]; p=arch.init(cfg,17,5)
        sess=Session(cfg,p); sess.append(1)
        atlas=Atlas((Axis("output",-256,256,Frame(controls=(Control("output",128),))),))
        def observer(scores):
            # Bounded observable calibration objective, not external quality.
            peak=max(scores)
            return Observation((abs(peak-740),),scores,(peak,))
        methods=(Amortized(((0,),),(32,)), Feedback(((-32,),),(740,)),
                 LeastSquares(((1,),),(64,)), Equilibrium(((128,),),(16,)),Secant((740,),step=16))
        start=State((0,))
        _,chosen,r=optimize(Counterfactual(sess,2,atlas,observer,"peak"),start,budget=24,proposals=methods)
        self.assertLessEqual(tuple(r["result"]),tuple(r["baseline"]))
        self.assertTrue(verify_receipt(sess,atlas,start,observer,r,proposals=methods))
        self.assertTrue(any(x["method"].startswith("secant") for x in r["attempts"]))
        self.assertEqual(chosen.length,2)
        tokens,state,gen,receipts=generate(sess,[2,3],2,atlas,start,observer,"peak",budget=4)
        self.assertEqual(len(tokens),4); self.assertEqual(gen.length,5)
        self.assertEqual(len(receipts),4)
        self.assertTrue(all(tuple(r["result"])<=tuple(r["baseline"]) for r in receipts))

    def test_fitted_controller_and_layer_feedback(self):
        controller=fit_amortized((((0,),(0,)),((256,),(128,)),((-256,),(-128,))))
        atlas=Atlas((Axis("late-mixer",-256,256,Frame(controls=(Control("mixer",256,3),))),))
        o=Observation((0,),(0,1),(64,))
        self.assertEqual(next(controller.propose(atlas,(0,),o)),(32,))
        cfg=arch.CONFIGS["A2"]; p=arch.init(cfg,17,4); sess=Session(cfg,p); sess.append(1)
        def observer(scores, metrics):
            last_rms=metrics[-1][0]
            return Observation((abs(last_rms-128),),scores,(last_rms,))
        _,selected,r=optimize(Counterfactual(sess,2,atlas,observer,"rms128",layer_observer=True),
                              State((0,)),budget=8,proposals=(Feedback(((-64,),),(128,)),))
        self.assertEqual(len(selected.layer_metrics()),4)
        self.assertTrue(verify_receipt(sess,atlas,State((0,)),observer,r,
                                       proposals=(Feedback(((-64,),),(128,)),)))
        self.assertLessEqual(r["result"],r["baseline"])

    def test_exact_simplex_solve_against_finite_grid(self):
        # Integer grid optimum need not equal rounded continuous optimum in
        # general. Here the continuous solution has integer coordinates;
        # compare independently to enumeration of the entire declared grid.
        mass=12
        atlas=Atlas(tuple(Axis(str(i),0,mass,Frame()) for i in range(3)),
                    (Constraint((1,1,1),mass,mass),))
        center=(4,4,4); observer=Observation((0,),(0,1))
        rows=((1,0,0),(0,1,0),(0,0,1)); target=(8,0,4)
        candidate=next(SimplexLeastSquares(rows,target,1,mass).propose(atlas,center,observer))
        def objective(z): return sum((x-t)**2+(x-c)**2 for x,t,c in zip(z,target,center))
        points=[z for z in itertools.product(range(mass+1),repeat=3) if atlas.admitted(z)]
        self.assertEqual(candidate,(6,2,4))
        self.assertEqual(objective(candidate),min(map(objective,points)))
        boundary=next(SimplexLeastSquares(rows,(100,-100,0),1,mass).propose(atlas,center,observer))
        self.assertEqual(boundary,(12,0,0))

    def test_multitoken_hard_verifier_and_replay(self):
        cfg=arch.CONFIGS["R2"]; p=arch.init(cfg,17,4)
        sess=Session(cfg,p); sess.append(1)
        atlas=Atlas((Axis("late-shift",-256,256,Frame(Plan((Rule("shift",250,layer=3),)))),))
        def observer(tokens,rows):
            # Discrete language over the complete generated sequence:
            # finite-state parity acceptance, independent of model scores.
            parity=0
            for token in tokens:
                parity ^= token%2
            return Observation((parity,),rows[-1])
        state=State((0,))
        _,selected,receipt=optimize(Counterfactual(sess,2,atlas,observer,"parity-v1",horizon=4),
                                      state,budget=8)
        self.assertEqual(selected.length,6)
        self.assertEqual(sess.length,1)
        self.assertTrue(all(len(a["trajectory"])==4 for a in receipt["attempts"] if a["objective"] is not None))
        self.assertTrue(verify_receipt(sess,atlas,state,observer,receipt))
        self.assertLessEqual(receipt["result"],receipt["baseline"])
        self.assertEqual(selected.snapshot(),Session.restore(cfg,p,selected.snapshot()).snapshot())

    def test_factored_weights_and_projection(self):
        cfg=arch.CONFIGS["A2"]; p=arch.init(cfg,17,7)
        left=(256,)*arch.D; right=(128,)*arch.D
        factor=WeightFactor("l3.wo",left,right,32)
        f=Frame(weights=(WeightEdit("l3.wo",0,-16),),factors=(factor,))
        self.assertEqual(Frame.from_record(f.record()),f)
        _,pp=f.bind(cfg,p)
        expected=p["l3.wo"].copy(); expected+=np.float32(16/256)
        expected[0,0]=p["l3.wo"][0,0]
        np.testing.assert_array_equal(pp["l3.wo"],expected)
        self.assertIs(pp["l2.wo"],p["l2.wo"])
        self.assertFalse(pp["l3.wo"].flags.writeable)
        self.assertEqual(Frame(factors=(factor,WeightFactor("l3.wo",left,right,-32))).bind(cfg,p)[1]["l3.wo"].tobytes(),p["l3.wo"].tobytes())
        atlas=Atlas((Axis("rank",-256,256,Frame(factors=(factor,))),))
        self.assertEqual(atlas.frame((128,)).factors[0].ticks,16)
        sess=Session(cfg,p)
        sess.append(1); sess.append(2)
        sess.revise(1,2,f)
        cache=arch.new_cache(cfg); arch.step(p,cfg,cache,1,0)
        cc,pp=f.bind(cfg,p)
        np.testing.assert_array_equal(sess.logits(),arch.step(pp,cc,cache,2,1))
        self.assertEqual(sum(n for k,n in sess.stats["by_node"].items() if k.startswith("layer/")),1)
        with self.assertRaises(ValueError):
            Frame(factors=(WeightFactor("l3.wo",(256,),right,32),)).bind(cfg,p)

    def test_zero_and_refusals(self):
        cfg=arch.CONFIGS["A1"]; p=arch.init(cfg,13,5)
        for invalid in (Control("attention",-193),Control("output",1,layer=2),
                        Control("precision",21),Control("routing",1)):
            with self.assertRaises(ValueError): Frame(controls=(invalid,)).bind(cfg,p)
        with self.assertRaises(ValueError):
            Frame(controls=(Control("norm",200),Control("norm",100))).bind(cfg,p)
        cc,pp=Frame(controls=(Control("norm",32),Control("norm",-32))).bind(cfg,p)
        ids=np.array([1,2,3])
        np.testing.assert_array_equal(arch.full(np,p,cfg,ids),arch.full(np,pp,cc,ids))

if __name__=="__main__":
    unittest.main()
