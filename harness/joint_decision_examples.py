"""Recorded joint choice -> real LM.generate interface -> atomic continuation.

All costs, losses, outcomes and tokenizer are declared fixtures. The existing
FixtureLM injects _batch into the real gpu_gen.LM.generate batching method.
This downloads no model, makes no provider call and measures no model quality.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import tempfile

import context_compiler as X
import contingent_frontier as F
import contingent_mixture as M
import contingent_policy as C
import incremental_policy as P
import incremental_runtime as R
from incremental_journal import Journal
import joint_decision as J
import live_decision as D
import live_generation as G
from reactive_execution import Actuator
from compositional_examples import FixtureLM, fixture_encode


def build_fixture():
    registry = D.install(G.install(J.register(M.register(F.register(C.register(X.install(R.Registry())))))))
    tokenizer = X.register_tokenizer(registry, "recorded-example", "1", fixture_encode)
    runtime = R.Runtime({"evidence": "ab", "execute-permitted": True}, {}, registry, scope="recorded-example")
    compiler = X.Compiler(runtime, "recorded-example")
    compiler.configure(P.CandidateSpace({"packet": {"items": ["evidence"]}}, 1, 0),
        {"evidence": X.item("ab", {"benefit": 1}, bindings={"evidence": X.value_digest("ab")})},
        metrics={"benefit": "max"}, tokenizer=tokenizer, model=FixtureLM.inputs,
        context_window=32, output_reserve=4)
    metrics = {"cost": "min", "loss": "min"}
    def action(next_state, observation, cost=0, loss=0):
        return {"kind": "chance", "consume": {"steps": 1}, "outcomes": [{"next": next_state,
            "observation": observation, "probability": 1, "metrics": {"cost": cost, "loss": loss}}]}
    actions = {"inspect": action("branch", "branch"), "balanced": action("done", "completion", 5, 6),
               "cheap": action("done", "completion", 0, 10), "costly": action("done", "completion", 10, 0)}
    program = C.Program({"start": {"terminal": None, "actions": ["inspect", "balanced"]},
        "branch": {"terminal": None, "actions": ["cheap", "costly"]}, "done": {"terminal": {}, "actions": []}},
        actions, metrics, 2, "start", capacities={"steps": 2},
        preference={"mode": "weighted", "weights": {"cost": 1}})
    planner = C.Planner(runtime, "recorded-example-policy")
    planner.configure(program)
    frontier = F.Frontier(planner)
    frontier.attach(limits={"loss": 6})
    runtime.update({"context-model": J.context_model_binding(compiler, "packet", frontier)})
    joint = J.Joint(runtime, "recorded-example-joint")
    joint.configure({"case": J.context_case(compiler, "packet", frontier, "context-model")},
        metrics=metrics, policy_metrics={name: name for name in metrics},
        preference={"mode": "weighted", "weights": {"cost": 1}}, limits={"loss": 6})
    routes = {name: "route/" + name for name in actions}
    runtime.update({key: G.route_contract(name, runtime.demand(planner.action_key(name)).value,
        model=FixtureLM.inputs, tokenizer=tokenizer["identity"], max_new=4, stops=["END"])
        for name, key in routes.items()})
    return registry, runtime, routes, FixtureLM()


def child_action(plan, policy):
    if not policy["continuations"]:
        return None
    branch = policy["continuations"][0]
    return next(p["action"] for p in plan["nodes"][branch["node"]]["value"]["policies"]
                if p["id"] == branch["policy"])


def recorded_draw_for_child(plan, action):
    lower = Fraction(0)
    policies = {p["id"]: p for p in plan["frontier"]["value"]["policies"]}
    for row in plan["root"]["value"]["weights"]:
        upper = lower + P.rational(row["weight"])
        if child_action(plan, policies[row["policy"]]) == action:
            return P.encoded((lower + upper) / 2)
        lower = upper
    raise AssertionError("fixture mixture did not contain the requested original child")


def run():
    registry, runtime, routes, lm = build_fixture()
    with tempfile.TemporaryDirectory(prefix="prlm-recorded-decision-") as directory:
        journal = Journal(Path(directory) / "events.sqlite", registry, checkpoint_interval=8)
        journal.create("live", "genesis", runtime)
        actuator = Actuator(journal, "live")
        actuator.configure("capacity", {"generated_tokens": 16})
        session = D.Session(journal, "live")
        def plan():
            return J.Joint(journal.checkout("live"), "recorded-example-joint").solve(mode="mixture")
        original = plan()
        draw = recorded_draw_for_child(original, "cheap")
        selection = session.admit("choose", "selected", "recorded-example-joint", original,
                                  routes=routes, guards=["execute-permitted"], draw=draw)
        state = session.status("selected")
        members = {p["id"]: p for p in original["frontier"]["value"]["policies"]}
        mixture = [{"weight": row["weight"], "first_action": members[row["policy"]]["action"],
                    "original_child": child_action(original, members[row["policy"]])}
                   for row in original["root"]["value"]["weights"]]

        def dispatch(choice, event):
            prepared = session.prepare(event + "-prepare", choice, lm=lm)
            claim = session.claim(event + "-claim", choice, worker="fixture")
            current = journal.checkout("live")
            receipt, arguments = G.generation_arguments(current, session.guard_key(choice), lm)
            assert receipt.to_record() == current.cold(session.guard_key(choice)).to_record()
            tokens = lm.generate(**arguments)[0][0]
            return prepared, claim, tokens

        def complete(choice, event, claim, tokens, outcome):
            result = session.settle(event, choice, intent_id=claim["intent_id"], worker="fixture", fence=claim["fence"],
                status="completed", observation={"fixture_tokens": tokens}, outcome=outcome,
                actual={"generated_tokens": len(tokens)}, model=lm.inputs)
            current = journal.checkout("live")
            simultaneous = (current.demand(session.choice_key(choice)).definition_stamp
                            == current.demand(actuator._key("intent", claim["intent_id"])).definition_stamp)
            assert simultaneous
            return {"event_id": event, "status": result["status"], "resources": result["resources"],
                    "choice_and_intent_same_input_generation": simultaneous}

        _, claim, tokens = dispatch("selected", "inspection")
        first = complete("selected", "inspection-observed", claim, tokens, "branch")
        child = session.status("selected")
        assert child["cursor"]["policy"]["action"] == "cheap"
        hypothetical = journal.checkout("live").fork()
        optimized_child = F.Frontier(C.Planner(hypothetical, "recorded-example-policy")).solve(
            "branch", steps=1, resources={"steps": 1})["root"]["value"]["selected"]
        assert optimized_child == "costly"
        _, second_claim, second_tokens = dispatch("selected", "chosen-child")
        second = complete("selected", "child-observed", second_claim, second_tokens, "completion")
        terminal = session.status("selected")
        assert terminal["phase"] == "terminal"

        # A separate fixture driver loses a completion acknowledgement, then
        # receives it after the evidence qualifying the context has changed.
        later_plan = plan()
        session.admit("choose-late", "late", "recorded-example-joint", later_plan,
            routes=routes, guards=["execute-permitted"], draw=recorded_draw_for_child(later_plan, "cheap"))
        _, late_claim, late_tokens = dispatch("late", "late-inspection")
        unknown = session.settle("ack-unknown", "late", intent_id=late_claim["intent_id"], worker="fixture",
            fence=late_claim["fence"], status="uncertain", observation={"fixture": "acknowledgement unavailable"})
        assert unknown["resources"]["generated_tokens"]["held"] == 4
        head = journal.head("live")
        journal.commit("live", "source-revised", expected_head=head.event_id, updates={"evidence": "revised"})
        late = complete("late", "late-observed", late_claim, late_tokens, "branch")
        reconciliation = session.status("late")
        assert reconciliation["phase"] == "reconciliation-needed" and reconciliation["path"] == []
        assert actuator.status()["resources"]["generated_tokens"] == {"capacity": 16, "spent": 3, "held": 0, "available": 13}
        assert R.canonical(journal.replay("live").export()) == R.canonical(journal.checkout("live").export())
        audit = journal.audit_storage()
        result = {"schema": "prlm.recorded-joint-example.v1", "source_kind": "declared deterministic fixture",
            "model_quality_measured": False, "remote_calls": 0, "real_LM_generate_interface_calls": len(lm.calls),
            "initial_selection": {"mode": original["mode"], "mixture": mixture,
                "attainable_metrics": original["root"]["value"]["attainable_metrics"],
                "robust_expected_limits": original["root"]["value"]["robust_limit_values"],
                "recorded_draw": selection["draw"], "selected_original_envelope": state["cursor"]["policy"]["envelope"],
                "context_request_sha256": state["contract"]["chosen"]["context"]["request_sha256"],
                "randomness_authenticated": False},
            "first_observation": {**first, "live_phase": child["phase"], "selected_original_child": "cheap",
                "fresh_child_optimization_under_old_limit": optimized_child,
                "remaining_modeled_hard_resources": child["cursor"]["policy"]["resources"]},
            "completed_rollout": {**second, "live_phase": terminal["phase"], "observed_path": terminal["path"]},
            "unknown_completion": {"status": unknown["status"], "resources": unknown["resources"], "path_advanced": False},
            "late_completion_after_source_revision": {**late, "live_phase": reconciliation["phase"],
                "observed_path": reconciliation["path"], "reconciliation": reconciliation["reconciliation"]},
            "final_resources": actuator.status()["resources"], "replay_equal": True, "storage_audit": audit,
            "scope": "one supplied exact context packet throughout each rollout; fixture predictions and supplied draw are premises"}
    root = Path(__file__).resolve().parent
    result["source_sha256"] = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in (
        "joint_decision_examples.py", "joint_decision.py", "live_decision.py", "live_generation.py",
        "reactive_execution.py", "incremental_runtime.py", "incremental_journal.py", "context_compiler.py",
        "contingent_frontier.py", "contingent_mixture.py", "contingent_policy.py", "compositional_examples.py", "gpu_gen.py")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    encoded = json.dumps(run(), indent=2, sort_keys=True) + "\n"
    if args.out is None:
        print(encoded, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded)
