"""Executed integration scenarios. All world/provider outcomes are declared fixtures.

No model or provider is called. This exercises knowledge, relation maintenance,
contingent planning, publications and resource/effect feedback in one journal.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import tempfile

import contingent_policy as C
import incremental_relations as A
import incremental_runtime as R
import live_knowledge as K
import reactive_watch as W
from incremental_journal import Journal
from reactive_execution import Actuator, Refused


def information_model(accuracy=1, *, reveal=True):
    states = {s: {"terminal": None, "safe": True}
              for s in ("unseen-left", "unseen-right", "left", "right")}
    states["done"] = {"terminal": {"cost": 0}, "safe": True}
    actions = {}
    for selected in ("left", "right"):
        actions["respond-" + selected] = {"consume": {"calls": 1}, "transitions": {
            state: [{"next": "done", "observation": "done", "probability": 1,
                     "metrics": {"cost": 0 if state.endswith(selected) else 10}}]
            for state in states if state != "done"}}
    rows = {}
    for actual in ("left", "right"):
        if not reveal:
            rows["unseen-" + actual] = [{"next": actual, "observation": "uninformative",
                                       "probability": 1, "metrics": {"cost": 1}}]
        else:
            p = C.rational(accuracy)
            rows["unseen-" + actual] = [
                {"next": actual, "observation": actual, "probability": C.encoded(p), "metrics": {"cost": 1}},
                {"next": actual, "observation": "left" if actual == "right" else "right",
                 "probability": C.encoded(1 - p), "metrics": {"cost": 1}}]
    actions["inspect"] = {"consume": {"calls": 1}, "transitions": rows}
    return {"states": states, "actions": actions,
            "initial": {"unseen-left": [1, 2], "unseen-right": [1, 2]}}


def information_example():
    result = {}
    cases = {"no_measurement": information_model(), "perfect": information_model(),
             "noisy_75_percent": information_model([3, 4]), "uninformative": information_model(reveal=False)}
    del cases["no_measurement"]["actions"]["inspect"]
    for name, model in cases.items():
        lowered = C.lower_beliefs(model, metrics={"cost": "min"}, horizon=2,
                                  capacities={"calls": 2})
        runtime = R.Runtime({}, {}, C.register(R.Registry()), scope="information-" + name)
        planner = C.Planner(runtime)
        planner.configure(lowered.program)
        plan = planner.solve()
        planner.audit_cold(plan)
        root = plan["root"]["value"]
        result[name] = {"selected": root["selected"].split("/")[-1], "metrics": root["metrics"],
                        "status": root["status"], "beliefs": len(lowered.beliefs),
                        "current_equals_cold": True}
    return {"schema": "prlm.information-example.v1", "cases": result,
            "scope": "declared exact latent-state model; fixture costs and observation probabilities"}


def commit_edit(journal, branch, event_id, edit):
    """Apply a compiler/configuration edit from a captured isolated checkout."""
    head = journal.head(branch)
    runtime = journal.checkout(branch)
    if runtime.snapshot_sha256 != head.state_id:
        raise RuntimeError("concurrent example edit")
    before = runtime.export()
    edit(runtime)
    after = runtime.export()
    updates = {k: v for k, v in after["facts"].items()
               if k not in before["facts"] or R.canonical(v) != R.canonical(before["facts"][k])}
    definitions = {k: R.Definition.from_record(v) for k, v in after["definitions"].items()
                   if k not in before["definitions"] or R.canonical(v) != R.canonical(before["definitions"][k])}
    return journal.commit(branch, event_id, expected_head=head.event_id, updates=updates,
        definitions=definitions, remove=sorted(set(before["facts"]) - set(after["facts"])),
        remove_definitions=sorted(set(before["definitions"]) - set(after["definitions"])))


def _joint_program():
    def next_action(successor, cost, *, guard=None):
        return {"kind": "chance", "consume": {"calls": 1}, "guard": guard,
                "outcomes": [{"observation": "finished", "next": successor,
                              "probability": 1, "metrics": {"cost": cost}}]}
    states = {"unseen": {"terminal": None, "actions": ["inspect", "respond-now"]},
              "left": {"terminal": None, "actions": ["respond-left"]},
              "right": {"terminal": None, "actions": ["respond-right"]},
              "done": {"terminal": {"cost": 0}, "actions": []}}
    actions = {"respond-now": next_action("done", 5),
               "respond-left": next_action("done", 0), "respond-right": next_action("done", 0),
               "inspect": {"kind": "chance", "consume": {"calls": 1}, "guard": "context-available",
                           "outcomes": [{"observation": state, "next": state, "probability": [1, 2],
                                         "metrics": {"cost": 1}} for state in ("left", "right")]}}
    return C.Program(states, actions, {"cost": "min"}, 2, "unseen", capacities={"calls": 2})


def joint_example():
    registry = W.install(K.install(A.install(C.register(R.Registry()), verify_repair=False)))
    registry.register("example.context-available", "1", lambda r, p: bool(r.get("joined-context")))
    approval = K.query_node("knowledge", "approval")
    root_key = C.Planner(R.Runtime({}, {}, registry), "route").root_key
    def decision(reader, params):
        status = reader.get(approval)["value"]["truth"]
        policy = reader.get(root_key)
        action = {"operation": policy["selected"]} if policy["selected"] is not None else None
        permit = (status == "true" and policy["status"] == "exact" and action is not None)
        return {"status": "allow" if permit else "deny" if status == "false" else "unknown",
                "action": action, "knowledge": status,
                "policy_status": policy["status"]}
    registry.register("example.current-decision", "1", decision)
    definitions = {
        "joined-context": A.definition("join", left="documents", right="permissions",
                                       left_on=["id"], right_on=["document"]),
        "context-available": R.Definition("example.context-available", "1", {}),
        "current-decision": R.Definition("example.current-decision", "1", {})}
    facts = {"documents": A.bag([{"id": "doc", "body": "fixture task context"}]),
             "permissions": A.bag([{"document": "doc"}])}
    with tempfile.TemporaryDirectory() as directory:
        journal = Journal(Path(directory) / "reactive.sqlite", registry)
        live = K.Knowledge.bootstrap(journal, "live", "genesis",
            {"owner": "epoch", "reviewer": "epoch", "instrument": "epoch"},
            facts=facts, definitions=definitions)
        live.define_query("declare-approval", "approval", {"task": "inspect", "permitted": True},
                          ["owner", "reviewer"])
        live.subscribe("knowledge-subscribe", "approval-history", ["approval"], observe="evidence")
        commit_edit(journal, "live", "compile-policy", lambda rt: C.Planner(rt, "route").configure(_joint_program()))
        watcher = W.Watcher(journal, "live")
        watcher.subscribe("watch-subscribe", "dashboard", ["current-decision", root_key, "joined-context"])
        watcher.refresh()
        actuator = Actuator(journal, "live")
        actuator.configure("resource-pool", {"calls": 2})
        proposition = {"task": "inspect", "permitted": True}
        live.admit("permit", [K.assertion("owner-1", "owner", "epoch", 1, "permission", proposition)])
        watcher.refresh()
        before = journal.evaluate("live", "current-decision")[1].value
        actuator.prepare("prepare-first", "first", action=before["action"],
                         decision_id="current-decision", reservation={"calls": 1})
        live.admit("conflict", [K.assertion("reviewer-1", "reviewer", "epoch", 1, "opposition", proposition,
                                           polarity="refute")])
        watcher.refresh()
        conflicted = journal.evaluate("live", "current-decision")[1].value
        blocked = False
        try:
            actuator.claim("claim-blocked", "first", worker="fixture-driver")
        except Refused:
            blocked = True
        actuator.cancel("cancel-first", "first", reason="evidence-conflict")
        live.admit("resolve", [K.retraction("reviewer-2", "reviewer", "epoch", 2, "opposition", "reviewer-1")])
        recovered = journal.evaluate("live", "current-decision")[1].value
        actuator.prepare("prepare-second", "second", action=recovered["action"],
                         decision_id="current-decision", reservation={"calls": 1})
        claim = actuator.claim("claim-second", "second", worker="fixture-driver")
        uncertain = actuator.settle("timeout", "second", worker="fixture-driver", fence=claim["fence"],
                                    status="uncertain", observation={"fixture": True, "transport": "timed-out"})
        settled = actuator.settle("observed", "second", worker="fixture-driver", fence=claim["fence"],
                                  status="completed", actual={"calls": 1},
                                  observation={"fixture": True, "observation": "left"})
        live.admit("admit-observation", [K.assertion("instrument-1", "instrument", "epoch", 1,
            "measurement", {"task": "inspect", "observation": "left"}, payload={"dispatch_id": claim["dispatch_id"]})])
        commit_edit(journal, "live", "advance-from-observation", lambda rt:
            C.Planner(rt, "route").solve("left", resources={"calls": 1}, steps=1))
        deliveries = watcher.refresh()
        final_runtime = journal.checkout("live")
        plan = C.Planner(final_runtime, "route").solve()
        C.Planner(final_runtime, "route").audit_cold(plan)
        for key in ("joined-context", "current-decision", root_key):
            if final_runtime.demand(key).to_record() != final_runtime.cold(key).to_record():
                raise AssertionError("integrated current/cold mismatch")
        replay_equal = journal.replay("live").export() == journal.checkout("live").export()
        return {"schema": "prlm.joint-reactive-example.v1", "initial": before,
                "conflicted": conflicted, "dispatch_blocked": blocked,
                "recovered": recovered, "unknown_completion_holds": uncertain["resources"],
                "settled": settled["resources"], "next_action": plan["root"]["value"]["selected"],
                "final_policy_claim": plan["claim"], "all_current_receipts_equal_cold": True,
                "replay_equal": replay_equal, "knowledge_deliveries": len(live.poll()),
                "projection_deliveries": len(watcher.poll("dashboard")),
                "final_refresh_count": len(deliveries), "remote_calls": 0,
                "scope": "scenario fixture; source identity trusted; local claim and reconciliation only"}


def main():
    here = Path(__file__).resolve().parent
    files = ["incremental_runtime.py", "incremental_journal.py", "incremental_relations.py",
             "live_knowledge.py", "contingent_policy.py", "reactive_execution.py", "reactive_watch.py",
             "reactive_examples.py"]
    hashes = {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in files}
    report = {"schema": "prlm.reactive-examples.v1", "source_sha256": hashes,
              "information": information_example(), "algebra": A.work_example(), "integrated": joint_example()}
    if hashes != {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in files}:
        raise RuntimeError("source changed during examples; rerun at one implementation cut")
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
