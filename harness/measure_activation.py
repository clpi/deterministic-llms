"""Run the declared bounded qualification and retain reproducible evidence."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import arch
from activation_fit import Policy, evaluate, fit
from activation_runtime import Frame, Session, WeightEdit, decision, integer_scores
from parametric_activation import Plan, Rule, configure

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = json.loads((ROOT/"tasks/ACTIVATION_CONTRACT.json").read_text())


def qualify():
    ids = CONTRACT["prompt"]
    plan = Plan(tuple(Rule.from_record(r) for r in CONTRACT["frame_rules"]))
    rows = []
    for name in CONTRACT["architectures"]:
        cfg = arch.CONFIGS[name]
        for seed in CONTRACT["seeds"]:
            p = arch.init(cfg, CONTRACT["vocabulary"], seed)
            neutral = arch.full(np,p,cfg,np.array(ids))
            assert np.array_equal(neutral,arch.full(np,p,configure(cfg,Plan()),np.array(ids)))
            c=configure(cfg,plan)
            full=arch.full(np,p,c,np.array(ids))
            cache=arch.new_cache(c)
            step=np.stack([arch.step(p,c,cache,t,i) for i,t in enumerate(ids)])
            diff=float(np.max(np.abs(full-step)))
            assert diff < 0.0001
            s=Session(cfg,p)
            for t in ids:
                s.append(t,Frame(plan))
            assert np.array_equal(step[-1],s.logits())
            before=[s.logits(i) for i in range(3)]
            s.revise(3,5,Frame())
            nodes=s.stats["by_node"]
            assert not any(f"step/{i}" in nodes for i in range(3))
            cache=arch.new_cache(cfg)
            for i,t in enumerate(ids):
                current=c if i<3 else cfg
                cold=arch.step(p,current,cache,t,i)
                assert np.array_equal(cold,s.logits(i))
                assert integer_scores(cold)==s.scores(i)
            assert all(np.array_equal(before[i],s.logits(i)) for i in range(3))
            cold=Session.restore(cfg,p,s.snapshot())
            assert np.array_equal(cold.logits(),s.logits())
            rows.append({"architecture":name,"seed":seed,"full_step_max_abs":diff,
                         "retroactive_step_evaluations":sum(nodes.values()),
                         "baseline_vs_modulated_pick_changed":
                             decision(integer_scores(neutral[-1]))["token"] != decision(integer_scores(step[-1]))["token"],
                         "max_logit_shift":float(np.max(np.abs(neutral-full)))})
    return rows


def run_fit():
    conf=CONTRACT["synthetic_fit"]
    cfg=arch.CONFIGS[conf["architecture"]]
    p=arch.init(cfg,CONTRACT["vocabulary"],conf["seed"])
    g=lambda ticks: Frame(Plan((Rule("shift",ticks),)))
    h=Frame(Plan((Rule("shift",192,layer=1),Rule("slope",-64))))
    teacher=Policy(h,((1,g(-192)),))
    families={
        "fixed":[Policy()],
        "static_global":[Policy(g(t)) for t in (-192,0,192)],
        "static_hierarchical":[Policy(g(0)),Policy(h),Policy(Frame(Plan((Rule("shift",-192,layer=1),Rule("slope",64)))))],
        "token_conditioned":[teacher,Policy(g(-192),((1,h),)),Policy(h)],
        "joint_weight_activation":[Policy(Frame(h.activation,(WeightEdit("emb",0,t),)),teacher.by_token) for t in (-64,0,64)]
    }
    def split(seed):
        rng=np.random.default_rng(seed); out=[]
        for i in range(conf["examples_per_split"]):
            prefix=tuple(int(x) for x in rng.integers(0,CONTRACT["vocabulary"],conf["prefix_length"]))
            if i%2==0: prefix=prefix[:-1]+(1,)
            cache=arch.new_cache(cfg)
            for j,token in enumerate(prefix):
                cc, pp=teacher.frame(token).bind(cfg,p)
                row=arch.step(pp,cc,cache,token,j)
            out.append((prefix,decision(integer_scores(row))["token"]))
        return out
    train=split(conf["calibration_input_seed"])
    test=split(conf["holdout_input_seed"])
    assert not set(train)&set(test)
    report={}
    for name,candidates in families.items():
        (chosen,calibration),_=fit(cfg,p,candidates,train)
        report[name]={"selected":chosen.record(),"calibration":calibration,"holdout":evaluate(cfg,p,chosen,test)}
    return report


if __name__=="__main__":
    rows=qualify()
    report={"schema":"prlm.activation-results.v1","numpy":np.__version__,
            "architecture_runs":rows,"synthetic_fit":run_fit(),
            "scope":"random-weight bounded structural and synthetic teacher positive control, not pretrained LM quality or runtime speedup"}
    print(json.dumps(report,indent=2,sort_keys=True))
