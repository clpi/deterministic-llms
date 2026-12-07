"""Executable composed context, frontier, PRLM interface and durable-effect fixtures.

Costs, tokenizer and completion are deliberately declared fixtures. The example
uses the real LM.generate batching method with an injected deterministic _batch;
it downloads no model, makes no external call and claims no language-model gain.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

import context_compiler as X
import contingent_policy as C
import contingent_frontier as F
import contingent_mixture as M
import incremental_runtime as R
from incremental_journal import Journal
import live_generation as G
from reactive_execution import Actuator, Refused
from reactive_examples import commit_edit


def fixture_encode(text):
    """Small explicit nonadditive tokenizer: 'ab' merges across any boundary."""
    ids, pos = [], 0
    while pos < len(text):
        if text[pos:pos + 2] == "ab":
            ids.append(1000)
            pos += 2
        else:
            ids.append(ord(text[pos]))
            pos += 1
    return ids


class FixtureLM:
    inputs = {"model": "declared-interface-fixture", "revision": "1"}

    def __init__(self):
        self.inputs = dict(type(self).inputs)
        self.calls = []

    def encode(self, text):
        return fixture_encode(text)

    def _batch(self, items, stops, max_new):
        self.calls.append({"items": R.clone([list(x) for x in items]), "stops": list(stops), "max_new": max_new})
        return [([42], []) for _ in items]

    def generate(self, **kwargs):
        from gpu_gen import LM
        return LM.generate(self, **kwargs)


def make_runtime():
    registry = G.install(M.register(F.register(C.register(X.install(R.Registry())))))
    tokenizer = X.register_tokenizer(registry, "declared-merge-fixture", "1", fixture_encode)
    runtime = R.Runtime({"memory-permitted": True, "execution-permitted": True,
                         "memory-source": "ab evidence v1"}, {}, registry, scope="compositional-fixture")
    compiler = X.Compiler(runtime, "assistant")
    items = {"question": X.item("Q?", {"benefit": 0}, covers=["task"]),
             "full": X.item("ab evidence v1", {"benefit": 8}, guards=["memory-permitted"],
                            bindings={"memory-source": X.value_digest("ab evidence v1")}),
             "summary": X.item("ab", {"benefit": 4}, inherits=["full"])}
    compiler.configure(X.layout_space({"0-task": [["question"]],
                                       "1-memory": [[], ["full"], ["summary"]]}), items,
        metrics={"benefit": "max"}, tokenizer=tokenizer, model=FixtureLM.inputs,
        context_window=24, output_reserve=4, required=["task"],
        preference={"mode": "lexicographic", "order": ["benefit", "tokens"]})
    metrics = {"cost": "min", "loss": "min"}
    values = {"fast": (0, 10), "balanced": (5, 6), "careful": (10, 0)}
    actions = {name: {"kind": "chance", "outcomes": [{"observation": "completion", "next": "done",
        "probability": 1, "metrics": {"cost": cost, "loss": loss}}]}
               for name, (cost, loss) in values.items()}
    program = C.Program({"ready": {"terminal": None, "actions": list(actions)},
                         "done": {"terminal": {"cost": 0, "loss": 0}, "actions": []}},
        actions, metrics, 1, "ready", preference={"mode": "weighted", "weights": {"cost": 1}})
    planner = C.Planner(runtime, "generation-route")
    planner.configure(program)
    frontier = F.Frontier(planner)
    frontier.attach(limits={"loss": 6})
    runtime.update({"route/" + name: G.route_contract(name, runtime.demand(planner.action_key(name)).value,
                    model=FixtureLM.inputs, tokenizer=tokenizer["identity"], max_new=4, stops=["END"])
                    for name in values})
    return registry, runtime, compiler, frontier, FixtureLM()


def frontier_example():
    _, runtime, _, frontier, _ = make_runtime()
    initial = frontier.solve()
    frontier.audit_cold(initial)
    policies = initial["frontier"]["value"]["policies"]
    frontier.set_limits({})
    runtime.reset_stats()
    cheap = frontier.solve()
    limits_work = runtime.stats
    frontier.reweight({"mode": "weighted", "weights": {"loss": 1}})
    runtime.reset_stats()
    careful = frontier.solve()
    preference_work = runtime.stats
    frontier.audit_cold(careful)
    return {"declared_metrics": {"cost": "min", "loss": "min"},
            "frontier": sorted([{k: p[k] for k in ("action", "envelope")} for p in policies], key=lambda x: x["action"]),
            "constrained_selection": initial["root"]["value"]["selected"],
            "cost_selection": cheap["root"]["value"]["selected"],
            "loss_selection": careful["root"]["value"]["selected"],
            "limit_update_work": limits_work, "preference_update_work": preference_work,
            "current_equals_cold": True,
            "scope": "complete declared deterministic policies; costs/loss are fixture values, not measured model accuracy"}


def context_example():
    _, runtime, compiler, _, lm = make_runtime()
    first = compiler.solve()
    original = compiler.packet(first)
    compiler.set_limits(context_window=9)
    runtime.reset_stats()
    small = compiler.solve()
    compact = compiler.packet(small)
    budget_work = runtime.stats
    runtime.update({"memory-permitted": False})
    runtime.reset_stats()
    revoked = compiler.solve()
    bare = compiler.packet(revoked)
    revoke_work = runtime.stats
    compiler.audit_cold(revoked)
    compiler.generation_item(revoked, lm)
    return {"initial_items": original["items"], "initial_tokens": len(original["input_ids"]),
            "smaller_window_items": compact["items"], "smaller_window_tokens": len(compact["input_ids"]),
            "revoked_items": bare["items"], "revoked_tokens": len(bare["input_ids"]),
            "budget_update_work": budget_work, "revocation_work": revoke_work,
            "current_equals_cold": True, "whole_prompt_encoding": True}


def mixture_example():
    _, runtime, _, frontier, _ = make_runtime()
    mixture = M.Mixture(frontier)
    mixture.attach()
    deterministic = frontier.solve()
    plan = mixture.solve()
    mixture.audit_cold(plan)
    value = plan["root"]["value"]
    draws = [mixture.draw_index(plan, i)["policy"]["action"] for i in range(value["uniform_index_bound"])]
    mixture.reweight({"mode": "weighted", "weights": {"loss": 1}})
    runtime.reset_stats()
    changed = mixture.solve()
    work = runtime.stats
    mixture.audit_cold(changed)
    return {"deterministic_metrics": deterministic["root"]["value"]["metrics"],
            "mixture_metrics": value["attainable_metrics"],
            "members": [{k: row[k] for k in ("action", "weight")} for row in value["members"]],
            "robust_limit_values": value["robust_limit_values"],
            "uniform_index_bound": value["uniform_index_bound"],
            "draw_action_counts": {a: draws.count(a) for a in sorted(set(draws))},
            "complete": value["complete"], "processed_bases": plan["geometry"]["value"]["processed_bases"],
            "preference_update_work": work, "current_equals_cold": True,
            "scope": "exact revealed randomization in the declared finite model; supplied draw distribution is a premise"}


def joint_example():
    registry, runtime, compiler, frontier, lm = make_runtime()
    context, plan = compiler.solve(), frontier.solve()
    G.bind_generation(runtime, "inference-guard", compiler, context, frontier, plan, lm,
                      route_contract_key="route/balanced", guards=["execution-permitted"], stops=["END"])
    with tempfile.TemporaryDirectory(prefix="prlm-composed-") as directory:
        journal = Journal(Path(directory) / "events.db", registry, checkpoint_interval=8)
        journal.create("live", "genesis", runtime)
        actuator = Actuator(journal, "live")
        actuator.configure("capacity", {"generated_tokens": 8})
        current = journal.checkout("live")
        before, args = G.generation_arguments(current, "inference-guard", lm)
        G.prepare_current_generation(actuator, "prepare-1", "call-1", decision_id="inference-guard", lm=lm)
        head = journal.head("live")
        journal.commit("live", "revoke", expected_head=head.event_id, updates={"memory-permitted": False})
        refused = False
        try:
            actuator.claim("claim-revoked", "call-1", worker="fixture")
        except Refused:
            refused = True
        if not refused:
            raise AssertionError("changed compiled context did not prevent old dispatch")
        actuator.cancel("cancel-old", "call-1", reason="context-selection-changed")
        # Rebind the current public-only context, preserving the same policy view.
        def rebind(rt):
            ctx = X.Compiler(rt, "assistant")
            pol = F.Frontier(C.Planner(rt, "generation-route"))
            G.bind_generation(rt, "inference-guard", ctx, ctx.solve(), pol, pol.solve(), lm,
                              route_contract_key="route/balanced", guards=["execution-permitted"], stops=["END"])
        commit_edit(journal, "live", "rebind", rebind)
        current = journal.checkout("live")
        decision, args = G.generation_arguments(current, "inference-guard", lm)
        G.prepare_current_generation(actuator, "prepare-2", "call-2", decision_id="inference-guard", lm=lm)
        claim = actuator.claim("claim-2", "call-2", worker="fixture")
        # Revalidate current arguments after the claim. Real drivers must also
        # enforce the claim's dispatch ID/fence at their target where supported.
        _, args = G.generation_arguments(journal.checkout("live"), "inference-guard", lm)
        result = lm.generate(**args)
        tokens = result[0][0]
        actuator.settle("settle", "call-2", worker="fixture", fence=claim["fence"], status="completed",
                        observation={"kind": "declared-fixture", "tokens": tokens},
                        actual={"generated_tokens": len(tokens)})
        before_observation = journal.checkout("live")
        prior = F.Frontier(C.Planner(before_observation, "generation-route"))
        continuation = prior.continuation(prior.solve(), "completion")
        next_query = {k: continuation["policy"][k] for k in ("state", "steps", "resources")}
        def observe(rt):
            rt.update({"observed-completion": {"tokens": tokens, "model": lm.inputs},
                       C._key("generation-route", "query"): next_query})
            # Reachable preparation can change model/definition facts. Admit
            # those changes with the observation, before exposing its plan.
            F.Frontier(C.Planner(rt, "generation-route")).solve()
        commit_edit(journal, "live", "observe", observe)
        end = journal.checkout("live")
        live = F.Frontier(C.Planner(end, "generation-route"))
        terminal = live.solve()
        live.audit_cold(terminal)
        completed_blocked = end.demand("inference-guard").value["status"] == "deny"
        if terminal["root"]["value"]["selected"] is not None or not completed_blocked:
            raise AssertionError("observed completion did not advance and disable the old invocation")
        # A new Journal instance has no process-local evaluator/storage cache.
        reopened = Journal(journal.path, registry)
        replayed = reopened.replay("live")
        if R.canonical(replayed.export()) != R.canonical(end.export()):
            raise AssertionError("delta replay did not match admitted state")
        restarted = F.Frontier(C.Planner(replayed, "generation-route")).solve()
        if R.canonical(restarted) != R.canonical(terminal):
            raise AssertionError("restarted continuation differs from the admitted plan")
        audit = journal.audit_storage()
        return {"revoked_dispatch_refused": refused, "final_prompt": decision.value["action"]["prompt"],
                "route": decision.value["action"]["route"], "generated_fixture_tokens": tokens,
                "continuation_action": continuation["policy"]["action"],
                "live_policy_state": terminal["root"]["value"]["state"],
                "completed_request_blocked": completed_blocked,
                "resources": actuator.status()["resources"], "storage": journal.storage_stats(),
                "storage_audit": audit, "replay_equal": True, "current_equals_cold": True,
                "restart_plan_equal": True,
                "real_LM_generate_interface_calls": len(lm.calls), "remote_calls": 0,
                "scope": "injected completion through actual PRLM batching interface; no model-quality claim"}


def main():
    here = Path(__file__).resolve().parent
    names = ["context_compiler.py", "incremental_policy.py", "contingent_frontier.py", "contingent_mixture.py", "contingent_policy.py",
             "incremental_runtime.py", "incremental_journal.py", "live_generation.py", "reactive_execution.py",
             "compositional_examples.py", "gpu_gen.py"]
    hashes = {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in names}
    result = {"schema": "prlm.compositional-examples.v1", "source_sha256": hashes,
              "frontier": frontier_example(), "mixture": mixture_example(),
              "context": context_example(), "integrated": joint_example()}
    if hashes != {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in names}:
        raise RuntimeError("source changed during the example; rerun at one implementation cut")
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
