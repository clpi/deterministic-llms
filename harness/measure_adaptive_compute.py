"""Bounded, reproducible calibration/repair measurements, not pretrained quality."""
import json
from pathlib import Path
import time
import numpy as np
import arch
from activation_runtime import Frame, Session, decision
from adaptive_compute import Axis, Atlas, State, Observation, Counterfactual, optimize, verify_receipt
from computation_controls import Control
from parametric_activation import Plan, Rule


def run():
    rows=[]
    start=time.perf_counter()
    for name,cfg in arch.CONFIGS.items():
        for seed in (3,7,11):
            p=arch.init(cfg,31,seed)
            sess=Session(cfg,p)
            for tok in (1,2,3):
                sess.append(tok)
            last=len(cfg["kinds"])-1
            atlas=Atlas((Axis("late-activation",-256,256,Frame(Plan((Rule("shift",160,layer=last),)))),
                         Axis("late-mixer",-256,256,Frame(controls=(Control("mixer",192,last),))),
                         Axis("readout",-256,256,Frame(controls=(Control("output",128),)))))
            # Declared discrete external predicate plus bounded calibration
            # diagnostic. The sample is random-init, not a task-quality benchmark.
            def observer(scores):
                token=decision(list(scores))["token"]
                return Observation((int(token%3!=0),abs(max(scores)-700)),scores,(max(scores),))
            state=State((0,0,0))
            _,chosen,r=optimize(Counterfactual(sess,4,atlas,observer,"mod3/peak700"),state,budget=18)
            assert verify_receipt(sess,atlas,state,observer,r)
            assert Session.restore(cfg,p,chosen.snapshot()).snapshot()==chosen.snapshot()
            # Compare exact outputs against an independently evaluated
            # sequential cold loop for the winning state.
            cache=arch.new_cache(cfg)
            for i,tok in enumerate((1,2,3,4)):
                frame=atlas.frame(tuple(r["selected"])) if i==3 else Frame()
                cc,pp=frame.bind(cfg,p)
                assert np.array_equal(arch.step(pp,cc,cache,tok,i),chosen.logits(i))
            rows.append({"architecture":name,"seed":seed,"baseline":r["baseline"],"result":r["result"],
                         "selected":r["selected"],"attempts":len(r["attempts"]),"work":r["work"],
                         "full_candidate_layers":len(cfg["kinds"])*r["work"]["evaluated"]})
    totals={k:sum(r["work"][k] for r in rows) for k in rows[0]["work"]}
    wide=[]
    for name,cfg in arch.CONFIGS.items():
        # Exploratory follow-up after the narrow atlas failed to alter the
        # predicate; fixed wide atlas and independent seeds for this comparison.
        for seed in (13,17,19):
            p=arch.init(cfg,31,seed); sess=Session(cfg,p)
            for tok in (1,2,3): sess.append(tok)
            atlas=Atlas((Axis("global-shift",-256,256,Frame(Plan((Rule("shift",900),)))),
                         Axis("global-slope",-64,256,Frame(Plan((Rule("slope",700),)))),
                         Axis("global-mixer",-256,256,Frame(controls=(Control("mixer",256),)))))
            def observer(scores):
                return Observation((int(decision(list(scores))["token"]%3!=0),),scores)
            _,chosen,r=optimize(Counterfactual(sess,4,atlas,observer,"mod3"),State((0,0,0)),budget=25,scales=(256,64))
            assert verify_receipt(sess,atlas,State((0,0,0)),observer,r,scales=(256,64))
            assert Session.restore(cfg,p,chosen.snapshot()).snapshot()==chosen.snapshot()
            wide.append({"architecture":name,"seed":seed,"baseline":r["baseline"],"result":r["result"],
                         "selected":r["selected"],"attempts":len(r["attempts"]),"work":r["work"]})
    return {"schema":"prlm.adaptive-compute-measurement.v1","numpy":np.__version__,
            "scope":"random-init deterministic arithmetic and discrete predicate; not pretrained capability",
            "runs":len(rows),"objective_improved":sum(r["result"]<r["baseline"] for r in rows),
            "predicate_pass_before":sum(r["baseline"][0]==0 for r in rows),
            "predicate_pass_after":sum(r["result"][0]==0 for r in rows),
            "cold_and_receipt_verified":len(rows),"work":totals,
            "full_candidate_layers":sum(r["full_candidate_layers"] for r in rows),"rows":rows,
            "exploratory_wide_atlas":{"runs":len(wide),"predicate_pass_before":sum(r["baseline"]==[0] for r in wide),
                                     "predicate_pass_after":sum(r["result"]==[0] for r in wide),"rows":wide}}


if __name__=="__main__":
    result=run()
    path=Path(__file__).resolve().parent.parent/"out/adaptive-compute/RESULTS.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print({k:v for k,v in result["exploratory_wide_atlas"].items() if k!="rows"})
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","exploratory_wide_atlas")},indent=2))
