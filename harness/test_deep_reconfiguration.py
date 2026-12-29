"""Offline exact replay tests on all supported decoder implementations."""
import unittest
import itertools
from deep_experiment import predictive, cache
from deep_response import reduced, response_programs
from steer_pretrained import solve_schedule, Stream, ordered_grid, solve, run
import torch
from adaptive_compute import Atlas, Axis
from activation_runtime import Frame
from computation_controls import Control
from deep_reconfiguration import Decoder, Edit, bind, inverse, pick
from pretrained_adaptation import PretrainedAtlas
import test_pretrained_adaptation as fixtures


def backend(model):
    atlas = Atlas((Axis("gain",-128,128,Frame(controls=(Control("ffn",64,0),))),))
    return Decoder(PretrainedAtlas(model, atlas, "fixture"), (32,))


class DeepTests(unittest.TestCase):
    def setUp(self):
        fixtures.TorchAdapterTests.setUp(self)

    def test_branch_and_inverse(self):
        for model in self.models:
            d = backend(model)
            act = "mlp.act_fn" if model.config.model_type == "llama" else "mlp.act"
            early = Edit(0,act,(("input",),("tanh",1),("mul",0,2)),channels=(2,6))
            branch = [(early,Edit(1,"",(("const",i),("mul",0,1)))) for i in (-256,128,512)]
            programs = [(), *branch, branch[0], (Edit(2,"",(("sin",0),)),)]
            shared, work = d.shared(self.ids, programs)
            self.assertEqual(work, {"layers":6, "readouts":5})
            self.assertFalse(torch.equal(shared[0],shared[1]))
            histories = []
            for p, y in zip(programs,shared):
                self.assertTrue(torch.equal(y,d.cold(self.ids,p)))
                first = pick(y[:,-1:,:])
                more = d.cold(torch.cat((self.ids,first),dim=1),p)
                histories.append((int(first.item()),int(pick(more[0,-1]))))
            self.assertGreater(len({h[0] for h in histories}),1)
            target = (None,histories[1][1])
            result = inverse(d,self.ids,programs,target,len(programs))
            self.assertTrue(result["complete"])
            self.assertEqual(result["matches"],[(i,h) for i,h in enumerate(histories) if h[1]==target[1]])
            self.assertFalse(inverse(d,self.ids,iter(programs),target,1)["complete"])

    def test_dynamic_scope(self):
        d = backend(self.models[1])
        code = (("param","strength"),("mul",0,1),("rotate",2),("add",0,3))
        plan = [(0,"",code,dict(start=3,stop=6,channels=(2,5)))]
        original = d.cold(self.ids,())
        p = bind(plan,dict(strength=128))
        changed = d.cold(self.ids,p)
        self.assertTrue(torch.equal(original[:,:3], changed[:,:3]))
        self.assertFalse(torch.equal(original, changed))
        future = self.ids.clone()
        future[0,-1] = 10
        self.assertTrue(torch.equal(changed[:,:-1],d.cold(future,p)[:,:-1]))
        self.assertTrue(torch.equal(original,d.cold(self.ids,bind(plan,dict(strength=0)))))
        with self.assertRaises(ValueError):
            bind(plan,{})
        deep = Edit(0,"",tuple(("tanh",i) for i in range(1200)))
        self.assertTrue(torch.isfinite(d.cold(self.ids,(deep,))).all())

    def test_prequential_reduction(self):
        for n in (1,5,33):
            x = torch.randn(n,41)*3
            ids = torch.randint(0,8,(n,))
            expected = predictive(x,ids)
            actual = reduced(x,ids)
            torch.testing.assert_close(expected,actual,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(actual.sum(-1),torch.ones(n))
            h = torch.randn(n,9)
            for fn in (predictive,reduced,cache,lambda x,i:cache(x,i,h[:len(i)])):
                t = n//2+1
                torch.testing.assert_close(fn(x,ids)[:t],fn(x[:t],ids[:t]),rtol=1e-5,atol=1e-6)

    def test_guarded_grid(self):
        domains = {"a":[-7,0,1,5],"b":[0,1,-2],"c":[0,1]}
        grid = list(ordered_grid(domains,dict(a=0,b=1,c=0)))
        self.assertEqual([c for c,_ in grid],sorted(c for c,_ in grid))
        self.assertEqual({tuple(x.values()) for _,x in grid},set(itertools.product(*domains.values())))
        self.assertEqual(len(grid),24)
        d = backend(self.models[0])
        template = [(2,"",(("param","strength"),("mul",0,1)),{})]
        def target(ids, ticks):
            return [Stream(d,ids).step(bind(template,dict(strength=ticks)),retroactive=True)]
        first = target(self.ids,-256)
        self.assertNotEqual(first,target(self.ids,256))
        guard = self.ids[:,:4]
        args = (d,template,dict(strength=[-256,256,-100]),dict(strength=256))
        constraints = [(self.ids,first),(guard,target(guard,-256))]
        self.assertEqual(solve(*args,constraints,1)["status"],"unknown")
        result = solve(*args,constraints,3)
        self.assertEqual(result["status"],"minimum")
        self.assertEqual(result["cost"],356)
        self.assertEqual(solve(*args,constraints+[(self.ids,target(self.ids,256))],3)["status"],"infeasible")

    def test_prospective_and_retroactive(self):
        d = backend(self.models[0])
        p = response_programs(d)[1]
        stream = Stream(d,self.ids)
        stream.step(p)
        self.assertEqual(stream.program[0].start,7)
        stream.step((),retroactive=False)
        self.assertEqual(stream.program[0].stop,8)
        stream.step(p,retroactive=True)
        self.assertEqual(stream.program,p)
        ids = stream.ids
        with self.assertRaises(ValueError):
            stream.step((Edit(0,"unknown",(("abs",0),)),))
        self.assertIs(stream.ids,ids)
        self.assertEqual(stream.program,p)
        result = run(d,dict(prompt=[1,2],edits=[dict(layer=0,path="",code=[["param","t"],["mul",0,1]])],
                            schedule=[{"ticks":{"t":256}},None,{"ticks":{"t":64},"retroactive":True}]))
        self.assertEqual(len(result["tokens"]),3)

    def test_rank_and_nonlinear_projection(self):
        # A rank-one weight change and its nonlinear generalization use
        # exactly the same program as the scalar activation controls.
        d = backend(self.models[2])
        u = (128,-256)+(0,)*14
        v = (64,128)+(0,)*30
        code = (("source",),("vector",*u),("mul",1,2),("sum",3),
                ("vector",*v),("mul",4,5),("add",0,6))
        p = Edit(0,"mlp.up_proj",code)
        x = torch.randn(1,8,16)
        y = d.modules[0,p.path](x)
        expected = y+(x@(torch.tensor(u)/256)).unsqueeze(-1)*(torch.tensor(v)/256)
        torch.testing.assert_close(p.apply(y,(x,)),expected)
        q = Edit(0,p.path,code[:4]+(("tanh",4),code[4],("mul",5,6),("add",0,7)))
        rows,_ = d.shared(self.ids,[(),(p,),(q,)])
        self.assertTrue(torch.equal(rows[2],d.cold(self.ids,(q,))))
        self.assertFalse(torch.equal(rows[1],rows[2]))
        with self.assertRaises(ValueError):
            d.cold(self.ids,(Edit(0,p.path,(("source",),)),))

    def test_schedule_against_exhaustion(self):
        d = backend(self.models[2])
        template = [(0,"",(("param","g"),("mul",0,1)),{})]
        choices = [dict(g=i) for i in (256,-256,0)]
        truth = {}
        for settings in itertools.product(choices,repeat=3):
            stream = Stream(d,self.ids)
            trace = tuple(stream.step(bind(template,x)) for x in settings)
            cost = sum(abs(x["g"]-256) for x in settings)
            truth[trace] = min(truth.get(trace,cost),cost)
        self.assertGreater(len(truth),1)
        for trace,optimum in truth.items():
            args = (d,template,choices,dict(g=256),[(self.ids,trace)])
            self.assertEqual(solve_schedule(*args,0)["status"],"unknown")
            result = solve_schedule(*args,20)
            self.assertEqual(result["cost"],optimum)
            self.assertEqual(result["traces"],(trace,))

    def test_refusals_and_restoration(self):
        d = backend(self.models[0])
        original = d.cold(self.ids,())
        for code in [(("eval",0),),(("add",1,0),),(("const",True),)]:
            with self.assertRaises(ValueError):
                Edit(0,"",code)
        for bad in [Edit(1,"missing",(("sin",0),)), Edit(1,"",(("relu",0),),channels=(0,32)),
                    Edit(1,"",(("const",2**30),)+tuple(("square",i) for i in range(1,9)))]:
            for run in (d.cold,d.shared):
                with self.assertRaises(ValueError):
                    run(self.ids,(bad,) if run == d.cold else [(bad,)])
                self.assertTrue(torch.equal(original,d.cold(self.ids,())))
        self.assertEqual(int(pick(torch.tensor([1.,1.00001]))),0)
        with self.assertRaises(ValueError):
            pick(torch.tensor([float("nan")]))


if __name__ == "__main__":
    unittest.main()
