"""Joint selection: independent exhaustive oracle and adversarial controls."""
import copy
from fractions import Fraction
import itertools
import random
import unittest

import context_compiler as X
import contingent_frontier as F
import contingent_mixture as M
import contingent_policy as C
import incremental_policy as P
import incremental_runtime as R
import joint_decision as J


def q(value):
    return Fraction(*value) if type(value) is list else Fraction(value)


def action(metrics, *, next_state="done", kind="chance", guard=None):
    outcome = {"observation": "seen", "next": next_state, "metrics": metrics}
    if kind == "chance":
        outcome["probability"] = 1
    return {"kind": kind, "guard": guard, "outcomes": [outcome]}


def choices(rows, *, metrics=None, guard=None):
    metrics = {key: "min" for key in next(iter(rows.values()))} if metrics is None else metrics
    return C.Program({"start": {"terminal": None, "actions": list(rows)},
                      "done": {"terminal": {}, "actions": []}},
                     {key: action(value, guard=guard) for key, value in rows.items()}, metrics, 1, "start")


def exhaustive_payoffs(program, state=None, steps=None):
    """Original model -> every controller tree -> every attainable vector.

    This independent oracle does not use any production solver, pruning,
    objective, metric-map, mixture or value-recursion implementation.
    Fixtures here are unguarded and unconstrained by resources. Separate tests
    exercise guards, resources, caps, unavailable and stale model premises.
    """
    state = program["start"] if state is None else state
    steps = program["horizon"] if steps is None else steps
    names = sorted(program["metrics"])
    record = program["states"][state]
    if record["terminal"] is not None:
        return [set([tuple(q(record["terminal"].get(name, 0)) for name in names)])]
    if steps == 0:
        return [] if program["boundary"] is None else [set([tuple(q(program["boundary"].get(name, 0)) for name in names)])]
    result = []
    for action_id in record["actions"]:
        candidate = program["actions"][action_id]
        branches = [branch for branch in candidate["outcomes"]
                    if candidate["kind"] != "chance" or q(branch["probability"]) > 0]
        options = [exhaustive_payoffs(program, branch["next"], steps - 1) for branch in branches]
        for policy_children in itertools.product(*options):
            payoffs = set()
            if candidate["kind"] == "adversarial":
                for branch, child in zip(branches, policy_children):
                    for point in child:
                        payoffs.add(tuple(q(branch["metrics"].get(name, 0)) + point[i] for i, name in enumerate(names)))
            else:
                for environment in itertools.product(*policy_children):
                    payoffs.add(tuple(sum(q(branch["probability"]) * (q(branch["metrics"].get(name, 0)) + point[i])
                        for branch, point in zip(branches, environment)) for i, name in enumerate(names)))
            result.append(payoffs)
    return result


def exhaustive_joint(programs, context_costs, weights, limits=None):
    limits = {} if limits is None else limits
    feasible = []
    for layout, program in programs.items():
        names = sorted(program["metrics"])
        for envelope in exhaustive_payoffs(program):
            rows = [dict(zip(names, point), tokens=Fraction(context_costs[layout])) for point in envelope]
            if any(any(row[name] > q(limit) if program["metrics"].get(name, "min") == "min"
                       else row[name] < q(limit) for name, limit in limits.items()) for row in rows):
                continue
            objective = max(sum(q(weight) * row[name] * (1 if program["metrics"].get(name, "min") == "min" else -1)
                                for name, weight in weights.items()) for row in rows)
            feasible.append(objective)
    return min(feasible) if feasible else None


class JointTests(unittest.TestCase):
    def make(self, programs=None, *, facts=None, items=None, unresolved=0, guards=None, frontier_caps=None):
        programs = {"a": choices({"act": {"cost": 0, "loss": 10}}),
                    "b": choices({"act": {"cost": 0, "loss": 0}})} if programs is None else programs
        registry = J.register(M.register(F.register(C.register(X.install(R.Registry())))))
        tokenizer = X.register_tokenizer(registry, "joint-test-tokenizer", "1", lambda text: list(text.encode()))
        runtime = R.Runtime({} if facts is None else facts, {}, registry, scope="joint-tests")
        compiler = X.Compiler(runtime, "fixture")
        items = {name: X.item(name, {"benefit": 10 if name == "a" else 0}) for name in programs} if items is None else items
        compiler.configure(P.CandidateSpace({name: {"items": [name]} for name in programs}, len(programs) + unresolved, unresolved),
            items, metrics={"benefit": "max"}, tokenizer=tokenizer, model={"model": "fixture", "revision": "1"},
            context_window=100, output_reserve=4, preference={"mode": "lexicographic", "order": ["benefit", "tokens"]})
        frontiers, cases = {}, {}
        for name, program in programs.items():
            planner = C.Planner(runtime, "policy/" + name)
            planner.configure(program)
            frontier = F.Frontier(planner)
            frontier.attach(**({} if frontier_caps is None else frontier_caps))
            frontiers[name] = frontier
            binding = "binding/" + name
            runtime.update({binding: J.context_model_binding(compiler, name, frontier, guards=() if guards is None else guards)})
            cases[name] = J.context_case(compiler, name, frontier, binding)
        joint = J.Joint(runtime)
        directions = {**next(iter(programs.values())).to_record()["metrics"], "tokens": "min"}
        joint.configure(cases, metrics=directions,
            policy_metrics={key: key for key in directions if key != "tokens"}, context_metrics={"tokens": "tokens"},
            preference={"mode": "weighted", "weights": {key: 1 for key in directions}})
        return runtime, compiler, frontiers, joint

    def requalify(self, runtime, compiler, frontier, name):
        old = runtime.demand("binding/" + name).value
        runtime.update({"binding/" + name: J.context_model_binding(compiler, name, frontier, guards=old["guards"])})

    def test_configuration_validates_definitions_without_constructing_source_products(self):
        runtime, _, _, joint = self.make()
        spec = runtime.demand(J._key(joint.namespace, "spec")).value
        cold = runtime.cold_runtime()
        view = J.Joint(cold, joint.namespace)
        view.configure(spec["cases"], metrics=spec["metrics"], policy_metrics=spec["policy_metrics"],
                       context_metrics=spec["context_metrics"], max_policies=0)
        self.assertEqual(cold.stats["evaluator_calls"], 0)
        self.assertEqual(cold.stats["operator_work"], {})

    def test_strict_context_first_counterexample_uses_dominated_layout(self):
        runtime, compiler, frontiers, joint = self.make()
        standalone = compiler.solve()
        self.assertEqual(compiler.packet(standalone)["layout"], "a")
        # Same token count, strictly lower standalone benefit: b is pruned.
        self.assertEqual(len(standalone["frontier"]), 1)
        plan = joint.solve()
        winner = joint.witness(plan)
        self.assertEqual(winner["context"]["layout"], "b")
        self.assertEqual(plan["root"]["value"]["metrics"], {"cost": 0, "loss": 0, "tokens": 1})
        self.assertTrue(plan["claim"]["optimal_in_declared_joint_class"])
        self.assertFalse(plan["claim"]["context_first_pruning"])
        self.assertEqual(winner["source_policy"]["id"], winner["source"]["policy"])
        self.assertEqual(winner["continuations"], winner["source_policy"]["continuations"])
        joint.audit_cold(plan)

    def test_old_loser_model_edit_requires_explicit_requalification_and_can_win(self):
        runtime, compiler, frontiers, joint = self.make()
        old = joint.solve()
        frontiers["a"].planner.update_action("act", action({"cost": -2, "loss": 0}))
        stale = joint.solve()
        self.assertFalse(stale["claim"]["complete"])
        self.assertEqual(stale["cases"]["a"]["value"]["residuals"][0]["kind"], "context_model_premise_stale")
        self.assertEqual(joint.witness(stale)["context"]["layout"], "b")
        with self.assertRaises(R.ContractError):
            joint.validate_current(old)
        self.requalify(runtime, compiler, frontiers["a"], "a")
        current = joint.solve()
        self.assertEqual(joint.witness(current)["context"]["layout"], "a")
        joint.audit_cold(current)

    def test_old_loser_context_metric_edit_can_reverse_joint_ranking(self):
        programs = {"a": choices({"act": {"cost": 0, "loss": 0}}), "b": choices({"act": {"cost": 0, "loss": 0}})}
        runtime, compiler, frontiers, joint = self.make(programs)
        spec = runtime.demand(J._key(joint.namespace, "spec")).value
        joint.configure(spec["cases"], metrics={"benefit": "max", "loss": "min"},
            policy_metrics={"loss": "loss"}, context_metrics={"benefit": "benefit"},
            preference={"mode": "weighted", "weights": {"benefit": 1, "loss": 1}})
        self.assertEqual(joint.witness(joint.solve())["context"]["layout"], "a")
        record = runtime.demand(compiler.item_key("b")).value
        record["metrics"]["benefit"] = 20
        compiler.update_item("b", record)
        plan = joint.solve()
        self.assertTrue(plan["claim"]["complete"])
        self.assertEqual(joint.witness(plan)["context"]["layout"], "b")
        joint.audit_cold(plan)

    def test_changed_prompt_makes_predictions_unknown_until_requalified(self):
        runtime, compiler, frontiers, joint = self.make()
        old = joint.solve()
        record = runtime.demand(compiler.item_key("b")).value
        record["text"] = "different exact request"
        compiler.update_item("b", record)
        plan = joint.solve()
        self.assertEqual(joint.witness(plan)["context"]["layout"], "a")
        self.assertFalse(plan["claim"]["complete"])
        self.assertEqual(plan["cases"]["b"]["value"]["residuals"][0]["mismatches"], ["context_request_changed"])
        self.requalify(runtime, compiler, frontiers["b"], "b")
        self.assertTrue(joint.solve()["claim"]["complete"])
        with self.assertRaises(R.ContractError):
            joint.validate_current(old)

    def test_changed_model_identity_and_tokenizer_identity_invalidate_binding(self):
        for field, value in (("model", {"model": "other", "revision": "2"}), ("context_window", 101)):
            with self.subTest(field=field):
                runtime, compiler, frontiers, joint = self.make()
                config = runtime.demand(compiler.config_key).value
                config[field] = value
                runtime.update({compiler.config_key: config})
                plan = joint.solve()
                self.assertFalse(plan["claim"]["complete"])
                self.assertFalse(plan["claim"]["feasible"])
                self.assertEqual(plan["root"]["value"]["status"], "unknown")

    def test_binding_with_wrong_request_model_or_tokenizer_is_not_applicable(self):
        for field in ("request_sha256", "model", "tokenizer"):
            with self.subTest(field=field):
                runtime, compiler, frontiers, joint = self.make()
                binding = runtime.demand("binding/b").value
                binding["context"][field] = "wrong" if field == "request_sha256" else {"id": "wrong"}
                runtime.update({"binding/b": binding})
                plan = joint.solve()
                self.assertFalse(plan["claim"]["complete"])
                self.assertEqual(joint.witness(plan)["context"]["layout"], "a")

    def test_live_qualification_and_permission_changes_do_not_requalify_predictions(self):
        runtime, compiler, frontiers, joint = self.make(facts={"model-ready": True}, guards=["model-ready"])
        old_binding = runtime.demand("binding/b").value
        old = joint.solve()
        runtime.update({"model-ready": None})
        self.assertEqual(joint.solve()["root"]["value"]["status"], "unknown")
        runtime.update({"model-ready": False})
        self.assertTrue(joint.solve()["claim"]["infeasible_in_declared_joint_class"])
        runtime.update({"model-ready": True})
        plan = joint.solve()
        self.assertTrue(plan["claim"]["complete"])
        self.assertEqual(old_binding, runtime.demand("binding/b").value)
        self.assertEqual(old["root"]["value"], plan["root"]["value"])
        joint.audit_cold(plan)

    def test_live_action_guard_updates_are_not_predictive_model_changes(self):
        programs = {"a": choices({"act": {"cost": 0, "loss": 10}}),
                    "b": choices({"act": {"cost": 0, "loss": 0}}, guard="permission")}
        runtime, compiler, frontiers, joint = self.make(programs, facts={"permission": True})
        self.assertEqual(joint.witness(joint.solve())["context"]["layout"], "b")
        runtime.update({"permission": False})
        self.assertEqual(joint.witness(joint.solve())["context"]["layout"], "a")
        runtime.update({"permission": True})
        self.assertEqual(joint.witness(joint.solve())["context"]["layout"], "b")

    def test_missing_binding_is_unknown_and_never_global_infeasible(self):
        runtime, compiler, frontiers, joint = self.make()
        runtime.update(remove=["binding/a", "binding/b"])
        plan = joint.solve()
        self.assertEqual(plan["root"]["value"]["status"], "unknown")
        self.assertFalse(plan["claim"]["infeasible_in_declared_joint_class"])
        joint.audit_cold(plan)

    def test_unmodeled_context_layout_remains_an_explicit_residual(self):
        runtime, compiler, frontiers, joint = self.make()
        spec = runtime.demand(J._key(joint.namespace, "spec")).value
        joint.configure({"a": spec["cases"]["a"]}, metrics={"loss": "min"}, policy_metrics={"loss": "loss"})
        plan = joint.solve()
        self.assertFalse(plan["claim"]["complete"])
        residual = plan["frontier"]["value"]["residuals"][0]
        self.assertEqual(residual["kind"], "context_layouts_without_models")
        self.assertEqual(residual["layouts"], ["b"])

    def test_unmaterialized_context_and_joint_domains_remain_incomplete(self):
        runtime, compiler, frontiers, joint = self.make(unresolved=4)
        plan = joint.solve()
        self.assertFalse(plan["claim"]["complete"])
        self.assertEqual(plan["frontier"]["value"]["residuals"][0]["unresolved_count"], 4)
        spec = runtime.demand(J._key(joint.namespace, "spec")).value
        spec["unresolved_count"] = 2
        runtime.update({J._key(joint.namespace, "spec"): spec})
        plan = joint.solve()
        self.assertIn("joint_domain_incomplete", [row["kind"] for row in plan["frontier"]["value"]["residuals"]])

    def test_joint_policy_cap_reports_real_processed_work_and_no_exactness(self):
        runtime, compiler, frontiers, joint = self.make()
        for cap in (0, 1, 2):
            joint.set_caps(max_policies=cap)
            before = runtime.stats["operator_work"].get("joint_policy_compositions", 0)
            plan = joint.solve()
            self.assertEqual(runtime.stats["operator_work"].get("joint_policy_compositions", 0) - before, cap)
            self.assertEqual(plan["frontier"]["value"]["processed_policies"], cap)
            self.assertEqual(plan["claim"]["complete"], cap == 2)
            self.assertFalse(plan["claim"]["infeasible_in_declared_joint_class"])

    def test_source_frontier_cap_and_unknown_prediction_do_not_become_safe_zero(self):
        runtime, compiler, frontiers, joint = self.make(frontier_caps={"max_combinations": 0})
        for mode in ("pure", "mixture"):
            plan = joint.solve(mode=mode)
            self.assertEqual(plan["root"]["value"]["status"], "unknown")
            self.assertFalse(plan["claim"]["infeasible_in_declared_joint_class"])
            joint.audit_cold(plan)

    def test_query_narrowing_keeps_model_qualification_but_tracks_new_scope(self):
        runtime, compiler, frontiers, joint = self.make()
        original_binding = runtime.demand("binding/a").value
        joint.solve()
        frontiers["a"]._query("done", None, 0)
        current = joint.solve()
        self.assertTrue(current["claim"]["complete"])
        self.assertEqual(runtime.demand("binding/a").value, original_binding)
        joint.audit_cold(current)

    def test_preference_changes_do_zero_policy_composition_or_geometry_work(self):
        programs = {"a": choices({"act": {"cost": 0, "loss": 10}}), "b": choices({"act": {"cost": 10, "loss": 0}})}
        runtime, compiler, frontiers, joint = self.make(programs)
        joint.solve(); joint.solve(mode="mixture")
        before = copy.deepcopy(runtime.stats["operator_work"])
        for metric in ("cost", "loss", "tokens"):
            joint.reweight({"mode": "weighted", "weights": {metric: 1}})
            pure = joint.solve(); mixed = joint.solve(mode="mixture")
            joint.audit_cold(pure); joint.audit_cold(mixed)
        after = runtime.stats["operator_work"]
        for work in ("frontier_policy_combinations", "frontier_envelope_combinations", "joint_policy_compositions", "mixture_bases", "context_tokenizations"):
            self.assertEqual(before.get(work, 0), after.get(work, 0), work)
        self.assertGreater(after["joint_policy_objectives"], before["joint_policy_objectives"])

    def test_negative_or_direction_reversing_metric_maps_are_rejected_atomically(self):
        runtime, compiler, frontiers, joint = self.make()
        spec = runtime.demand(J._key(joint.namespace, "spec")).value
        before = runtime.snapshot_sha256
        for directions, mapping in (({"x": "min"}, {"x": {"cost": -1}}), ({"x": "max"}, {"x": "cost"})):
            with self.subTest(mapping=mapping):
                with self.assertRaises(R.ContractError):
                    joint.configure(spec["cases"], metrics=directions, policy_metrics=mapping)
                self.assertEqual(runtime.snapshot_sha256, before)

    def test_nonnegative_aggregation_projection_preserves_source_order(self):
        runtime, compiler, frontiers, joint = self.make()
        spec = runtime.demand(J._key(joint.namespace, "spec")).value
        joint.configure(spec["cases"], metrics={"total": "min"},
            policy_metrics={"total": {"cost": 2, "loss": [1, 2]}}, context_metrics={"total": {"tokens": 3}})
        plan = joint.solve()
        self.assertEqual(plan["root"]["value"]["metrics"], {"total": 3})
        self.assertEqual(joint.witness(plan)["context"]["layout"], "b")

    def test_original_continuation_witness_is_available_without_reoptimization(self):
        programs = {"a": choices({"act": {"cost": 0, "loss": 10}}), "b": choices({"act": {"cost": 0, "loss": 0}})}
        runtime, compiler, frontiers, joint = self.make(programs)
        plan = joint.solve()
        chosen = joint.witness(plan)
        branch = chosen["continuations"][0]
        child = next(row for row in plan["nodes"][branch["node"]]["value"]["policies"] if row["id"] == branch["policy"])
        self.assertIsNone(child["action"])
        closure = joint.source_closure(plan)
        self.assertIn(branch["node"], closure["nodes"])
        self.assertEqual(closure["context"], chosen["context"])

    def test_same_value_forged_source_frontier_root_is_rejected(self):
        runtime, compiler, frontiers, joint = self.make()
        joint.solve()
        key = frontiers["b"].frontier_key
        value = runtime.demand(key).value
        runtime.update({key: value}, remove_definitions=[key])
        with self.assertRaisesRegex(R.ContractError, "source frontier"):
            joint.solve()

    def test_same_value_forged_reachable_source_frontier_child_is_rejected(self):
        runtime, compiler, frontiers, joint = self.make()
        plan = joint.solve()
        chosen = joint.witness(plan)
        key = chosen["continuations"][0]["node"]
        value = runtime.demand(key).value
        runtime.update({key: value}, remove_definitions=[key])
        with self.assertRaisesRegex(R.ContractError, "source frontier child|frontier computation was replaced"):
            joint.solve()

    def test_same_value_forged_joint_roots_and_case_are_rejected(self):
        for name in ("selection", "frontier", "case", "geometry", "mixture"):
            with self.subTest(name=name):
                runtime, compiler, frontiers, joint = self.make()
                joint.solve(mode="mixture")
                joint.solve()
                key = joint.case_key("b") if name == "case" else J._key(joint.namespace, name)
                value = runtime.demand(key).value
                runtime.update({key: value}, remove_definitions=[key])
                with self.assertRaises(R.ContractError):
                    joint.solve(mode="mixture" if name in ("geometry", "mixture") else "pure")

    def test_same_value_forged_context_computation_is_rejected(self):
        for suffix in ("policy/evaluation/", "qualified/", "tokens/", "render/", "text/"):
            with self.subTest(suffix=suffix):
                runtime, compiler, frontiers, joint = self.make()
                joint.solve()
                key = compiler.namespace + "/" + suffix + X._part("b")
                value = runtime.demand(key).value
                runtime.update({key: value}, remove_definitions=[key])
                with self.assertRaisesRegex(R.ContractError, "context"):
                    joint.solve()

    def test_source_interpreter_pin_changes_fail_closed(self):
        runtime, compiler, frontiers, joint = self.make()
        joint.solve()
        key = F._key(frontiers["b"].namespace, "settings")
        value = runtime.demand(key).value
        value["interpreter"]["source_sha256"] = "0" * 64
        runtime.update({key: value})
        with self.assertRaisesRegex(R.ContractError, "source pin"):
            joint.solve()

    def test_rational_joint_mixture_beats_every_feasible_pure_decision(self):
        programs = {"a": choices({"act": {"cost": 0, "loss": 10}}), "b": choices({"act": {"cost": 10, "loss": 0}})}
        runtime, compiler, frontiers, joint = self.make(programs)
        joint.set_limits({"cost": 5})
        joint.reweight({"mode": "weighted", "weights": {"loss": 1}})
        pure = joint.solve()
        self.assertEqual(pure["root"]["value"]["objective"], [10])
        mixed = joint.solve(mode="mixture")
        self.assertEqual(mixed["root"]["value"]["objective"], [5])
        self.assertEqual(mixed["root"]["value"]["uniform_index_bound"], 2)
        self.assertTrue(mixed["root"]["value"]["randomization_required"])
        drawn = [joint.draw_index(mixed, index)["policy"]["context"]["layout"] for index in range(2)]
        self.assertEqual(set(drawn), {"a", "b"})
        for row in mixed["root"]["value"]["weights"]:
            self.assertEqual(row["weight"], [1, 2])
        joint.audit_cold(mixed)

    def test_joint_mixture_shares_exact_geometry_and_selection_algebra(self):
        runtime, compiler, frontiers, joint = self.make()
        plan = joint.solve(mode="mixture")
        spec = runtime.demand(J._key(joint.namespace, "spec")).value
        geometry = M.mixture_geometry(plan["frontier"]["value"], spec["metrics"], {}, 100000)
        self.assertEqual(geometry, plan["geometry"]["value"])
        selected = M.mixture_selection(geometry, plan["frontier"]["value"], spec["metrics"], plan["root"]["value"]["preference"])
        self.assertEqual(selected, plan["root"]["value"])

    def test_joint_mixture_caps_and_invalid_draws_fail_closed(self):
        runtime, compiler, frontiers, joint = self.make()
        joint.set_caps(max_bases=0)
        plan = joint.solve(mode="mixture")
        self.assertFalse(plan["claim"]["complete"])
        self.assertEqual(plan["root"]["value"]["status"], "unknown")
        with self.assertRaises(R.ContractError):
            joint.draw_index(plan, 0)
        joint.set_caps(max_bases=100)
        plan = joint.solve(mode="mixture")
        for draw in (-1, 1, [1, 0], 0.5, True):
            with self.subTest(draw=draw), self.assertRaises((R.ContractError, ValueError)):
                joint.draw(plan, draw)

    def test_independent_exhaustive_joint_oracle_for_multistage_mixed_models(self):
        rng = random.Random(730041)
        for iteration in range(24):
            programs = {}
            for layout in ("a", "b", "cc"):
                states = {"start": {"terminal": None, "actions": ["first", "direct"]},
                          "left": {"terminal": None, "actions": ["l0", "l1"]},
                          "right": {"terminal": None, "actions": ["r0", "r1"]},
                          "done": {"terminal": {"cost": 0, "loss": 0}, "actions": []}}
                vector = lambda: {"cost": rng.randrange(7), "loss": rng.randrange(9)}
                kind = "adversarial" if iteration % 2 else "chance"
                branches = [{"observation": "L", "next": "left", "metrics": vector()},
                            {"observation": "R", "next": "right", "metrics": vector()}]
                if kind == "chance":
                    for branch in branches:
                        branch["probability"] = [1, 2]
                actions = {"first": {"kind": kind, "outcomes": branches}, "direct": action(vector())}
                actions.update({name: action(vector()) for name in ("l0", "l1", "r0", "r1")})
                programs[layout] = C.Program(states, actions, {"cost": "min", "loss": "min"}, 2, "start")
            runtime, compiler, frontiers, joint = self.make(programs)
            originals = {key: value.to_record() for key, value in programs.items()}
            for preference in ({"cost": 1, "loss": 0, "tokens": 0}, {"cost": 0, "loss": 1, "tokens": 0},
                               {"cost": [1, 3], "loss": [2, 3], "tokens": [1, 7]}):
                limits = {} if iteration % 3 else {"cost": 5, "loss": 7}
                joint.set_limits(limits)
                joint.reweight({"mode": "weighted", "weights": preference})
                plan = joint.solve()
                expected = exhaustive_joint(originals, {name: len(name) for name in programs}, preference, limits)
                actual = plan["root"]["value"]["objective"]
                self.assertEqual(None if actual is None else q(actual[0]), expected, (iteration, preference))
                self.assertTrue(plan["claim"]["complete"])
                joint.audit_cold(plan)

    def test_envelopes_are_actual_points_and_not_coordinatewise_fiction(self):
        program = C.Program({"start": {"terminal": None, "actions": ["act"]}, "done": {"terminal": {}, "actions": []}},
            {"act": {"kind": "adversarial", "outcomes": [
                {"observation": "cost", "next": "done", "metrics": {"cost": 10, "loss": 0}},
                {"observation": "loss", "next": "done", "metrics": {"cost": 0, "loss": 10}}]}},
            {"cost": "min", "loss": "min"}, 1, "start")
        runtime, compiler, frontiers, joint = self.make({"a": program})
        plan = joint.solve()
        witness = joint.witness(plan)
        vectors = {(row["metrics"]["cost"], row["metrics"]["loss"]) for row in witness["envelope"]}
        self.assertEqual(vectors, {(10, 0), (0, 10)})
        self.assertNotIn((10, 10), vectors)
        self.assertEqual(plan["root"]["value"]["objective"], [11])
        self.assertEqual(joint.solve(mode="mixture")["root"]["value"]["objective"], [11])


if __name__ == "__main__":
    unittest.main()
