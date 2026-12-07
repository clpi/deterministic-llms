"""Independent finite oracles for separator-aware, resumable factor synthesis."""
from copy import deepcopy
from fractions import Fraction
import itertools
from pathlib import Path
import random
import sqlite3
import tempfile
import unittest

import incremental_factor_policy as F
import incremental_journal as J
import incremental_runtime as R
import pareto_policy as A


def number(value):
    return Fraction(value) if type(value) is int else Fraction(*value)


def encoded(value):
    return value.numerator if value.denominator == 1 else [value.numerator, value.denominator]


def oracle(problem, guards=None):
    """Enumerate full assignments, without optimizer/pruner/plan helper calls."""
    guards = {} if guards is None else guards
    variables, metrics = sorted(problem["variables"]), sorted(problem["metrics"])
    candidates, unknown = [], 0
    for choices in itertools.product(*(problem["variables"][v] for v in variables)):
        assignment = dict(zip(variables, choices))
        values = {m: Fraction(0) for m in metrics}
        statuses = []
        for factor in problem["factors"].values():
            matching = [r for r in factor["rows"] if all(assignment[v] == r["assignment"][v] for v in factor["scope"])]
            if not matching:
                statuses.append(factor["default"])
                continue
            item = matching[0]
            status = item["status"]
            if status != "ineligible":
                observed = [guards.get(g) for g in item["guards"]]
                if False in observed:
                    status = "ineligible"
                elif None in observed:
                    status = "unknown"
            statuses.append(status)
            for m in metrics:
                values[m] += number(item["metrics"].get(m, 0))
        if "ineligible" in statuses:
            continue
        if "unknown" in statuses:
            unknown += 1
            continue
        oriented = tuple(values[m] * (1 if problem["metrics"][m] == "min" else -1) for m in metrics)
        candidates.append((oriented, choices, values, assignment))
    frontier = []
    for vector in sorted({c[0] for c in candidates}):
        if any(other != vector and all(a <= b for a, b in zip(other, vector)) for other, *_ in candidates):
            continue
        tied = [c for c in candidates if c[0] == vector]
        representative = min(tied, key=lambda c: c[1])
        frontier.append({"separator": {}, "values": {m: encoded(representative[2][m]) for m in metrics},
                         "assignment": representative[3], "equivalent_count": len(tied)})
    return frontier, unknown


def engine(problem, *, budget=None, checked=False, facts=None):
    registry = F.install(R.Registry(), verify_repairs=checked)
    runtime = R.Runtime({} if facts is None else facts, {}, registry, scope="factor-test")
    policy = F.FactorPolicy(runtime, "decision")
    policy.configure(problem, initial_pair_budget=budget)
    return runtime, policy, registry


def additive(count=4, options=3):
    variables = {"v" + str(i): [str(j) for j in range(options)] for i in range(count)}
    factors = {v: F.table([v], [F.row({v: o}, {"cost": int(o), "risk": options - 1 - int(o)})
                                for o in values]) for v, values in variables.items()}
    return F.domain(variables, {"cost": "min", "risk": "min"}, factors)


def coupled():
    return F.domain({"x": ["0", "1"], "y": ["0", "1"]}, {"cost": "min"}, {
        "unary": F.table(["x"], [F.row({"x": "0"}, {"cost": 0}), F.row({"x": "1"}, {"cost": 1})]),
        "interaction": F.table(["x", "y"], [
            F.row({"x": x, "y": y}, {"cost": 50 if x == "0" else int(y)})
            for x in ("0", "1") for y in ("0", "1")])}, order=["unary", "interaction"])


class FactorOracleTests(unittest.TestCase):
    def assert_oracle(self, problem, policy):
        result = policy.solve()
        expected, unknown = oracle(problem)
        self.assertEqual(unknown, 0)
        self.assertTrue(result["claim"]["complete"])
        self.assertEqual(result["frontier"]["value"]["rows"], expected)
        self.assertTrue(policy.audit_cold(result)["verified"])
        return result

    def test_separator_blocks_unsound_independent_sum_pruning(self):
        problem = coupled()
        _, policy, _ = engine(problem)
        result = self.assert_oracle(problem, policy)
        unary = result["nodes"]["r0"]["value"]
        self.assertEqual(unary["separator"], ["x"])
        self.assertEqual(len(unary["rows"]), 2)
        self.assertEqual(result["root"]["value"]["selected"]["assignment"], {"x": "1", "y": "0"})
        self.assertEqual(result["root"]["value"]["selected"]["values"], {"cost": 1})
        # The tempting independent unary pruning retains x=0 and loses the true
        # optimum. Exhaust its surviving assignments to demonstrate the error.
        naive = deepcopy(problem)
        naive["factors"]["unary"]["rows"] = [naive["factors"]["unary"]["rows"][0]]
        self.assertEqual(oracle(naive)[0][0]["values"], {"cost": 50})

    def test_shared_variables_do_not_multiply_assignment_counts(self):
        variables = {"x": ["0", "1"], "y": ["0", "1"], "z": ["0", "1"]}
        factors = {name: F.table(scope, [F.row(dict(zip(scope, choices)))
                    for choices in itertools.product(("0", "1"), repeat=len(scope))])
                   for name, scope in {"a": ["x", "y"], "b": ["y", "z"], "c": ["x", "z"]}.items()}
        problem = F.domain(variables, {"cost": "min"}, factors)
        _, policy, _ = engine(problem)
        result = self.assert_oracle(problem, policy)
        self.assertEqual(result["frontier"]["value"]["rows"][0]["equivalent_count"], 8)

    def test_unused_variables_and_constant_factors_retain_tied_counts(self):
        problem = F.domain({"unused": ["a", "b", "c"]}, {"cost": "min"}, {
            "constant": F.table([], [F.row({}, {"cost": [-2, 3]})])})
        _, policy, _ = engine(problem)
        result = self.assert_oracle(problem, policy)
        self.assertEqual(result["root"]["value"]["selected"]["equivalent_count"], 3)
        self.assertEqual(result["root"]["value"]["selected"]["assignment"], {"unused": "a"})

    def test_unit_domain_has_one_empty_assignment(self):
        problem = F.domain({}, {"cost": "min"}, {})
        _, policy, _ = engine(problem)
        result = self.assert_oracle(problem, policy)
        self.assertEqual(result["root"]["value"]["domain_configurations"], 1)
        self.assertEqual(result["root"]["value"]["selected"]["assignment"], {})

    def test_signed_rationals_mixed_directions_and_monotone_limits(self):
        problem = F.domain({"x": ["a", "b", "c"]}, {"cost": "min", "quality": "max"}, {
            "a": F.table(["x"], [F.row({"x": "a"}, {"cost": [-3, 2], "quality": -2}),
                                  F.row({"x": "b"}, {"cost": 0, "quality": [1, 3]}),
                                  F.row({"x": "c"}, {"cost": 2, "quality": [5, 2]})])})
        runtime, policy, _ = engine(problem)
        self.assert_oracle(problem, policy)
        runtime.reset_stats()
        # quality >= 1/3 becomes -quality <= -1/3 after orientation.
        policy.set_limits([{"coefficients": {"quality": 1}, "maximum": [-1, 3]}])
        result = policy.solve()
        self.assertEqual(result["root"]["value"]["selected"]["assignment"], {"x": "b"})
        self.assertEqual(runtime.stats["by_node"], {policy.root_key: 1})
        policy.reweight({"mode": "weighted", "weights": {"quality": 10, "cost": 1}})
        self.assertEqual(policy.solve()["root"]["value"]["selected"]["assignment"], {"x": "c"})
        self.assertEqual(runtime.stats["operator_work"].get("factor_pair_visits", 0), 0)

    def test_full_cartesian_oracle_for_120_random_interacting_factorizations(self):
        randomizer = random.Random(709731)
        for case in range(120):
            with self.subTest(case=case):
                variables = {"v" + str(i): [str(j) for j in range(randomizer.randint(2, 3))]
                             for i in range(randomizer.randint(2, 4))}
                metrics = {"m" + str(i): randomizer.choice(("min", "max"))
                           for i in range(randomizer.randint(1, 4))}
                factors = {}
                for i in range(randomizer.randint(2, 5)):
                    scope = sorted(randomizer.sample(list(variables), randomizer.randint(0, len(variables))))
                    rows = []
                    for choices in itertools.product(*(variables[v] for v in scope)):
                        if randomizer.random() < 0.13:
                            continue  # Explicitly forbidden omitted assignment.
                        values = {m: encoded(Fraction(randomizer.randint(-4, 6), randomizer.randint(1, 3))) for m in metrics}
                        rows.append(F.row(dict(zip(scope, choices)), values))
                    factors["f" + str(i)] = F.table(scope, rows)
                order = list(factors)
                randomizer.shuffle(order)
                problem = F.domain(variables, metrics, factors, order=order)
                _, policy, _ = engine(problem)
                self.assert_oracle(problem, policy)

    def test_independent_adapter_matches_original_vectors_counts_and_witnesses(self):
        original = {"schema": A.SCHEMA, "composition": "independent_sum", "metrics": ["risk", "cost"],
                    "groups": [{"id": v, "options": [{"id": o, "values": [2 - int(o), int(o)], "payload": {"original": o}}
                                                     for o in ("0", "1", "2")]}
                               for v in ("v0", "v1", "v2")], "context": {"source": "test"}}
        cert = A.solve(original)
        converted = F.from_additive(original)
        _, policy, _ = engine(converted)
        result = self.assert_oracle(converted, policy)
        expected = [{"values": dict(zip(original["metrics"], item["values"])),
                     "assignment": dict(zip(("v0", "v1", "v2"), item["choices"])),
                     "equivalent_count": item["equivalent_count"], "separator": {}}
                    for item in cert["frontier"]]
        self.assertEqual(sorted(result["frontier"]["value"]["rows"], key=lambda x: x["values"]["risk"]), expected)
        self.assertEqual(converted["context"]["original_domain_sha256"], A.digest(A.validate_domain(original)))


class FactorIncrementalTests(unittest.TestCase):
    def test_first_middle_last_edits_rebuild_only_balanced_ancestor_cone(self):
        problem = additive(8)
        for target in ("v0", "v4", "v7"):
            with self.subTest(target=target):
                runtime, policy, _ = engine(problem)
                policy.solve()
                runtime.reset_stats()
                changed = deepcopy(problem["factors"][target])
                for item in changed["rows"]:
                    item["metrics"]["cost"] += 7
                policy.update_factor(target, changed)
                result = policy.solve()
                topology = policy.topology()
                leaf = next(p for p, node in topology.items() if node.get("factor") == target)
                ancestor_paths = {leaf[:i] for i in range(1, len(leaf) + 1)}
                expected = {policy.node_key(p) for p in ancestor_paths} | {policy.root_key}
                self.assertEqual(set(runtime.stats["by_node"]), expected)
                self.assertEqual(len(expected), 5)
                self.assertTrue(policy.audit_cold(result)["verified"])

    def test_preference_and_limit_changes_do_no_factor_construction(self):
        runtime, policy, _ = engine(additive(6))
        policy.solve()
        runtime.reset_stats()
        policy.reweight({"mode": "lexicographic", "order": ["risk", "cost"]})
        policy.solve()
        policy.set_limits([{"coefficients": {"risk": 1}, "maximum": 1}])
        policy.solve()
        self.assertEqual(runtime.stats["by_node"], {policy.root_key: 2})
        self.assertEqual(runtime.stats["operator_work"], {})

    def test_dominated_alternatives_return_after_source_edit(self):
        problem = F.domain({"x": ["a", "b"]}, {"cost": "min"}, {
            "a": F.table(["x"], [F.row({"x": "a"}, {"cost": 0}), F.row({"x": "b"}, {"cost": 1})])})
        _, policy, _ = engine(problem)
        self.assertEqual(policy.solve()["root"]["value"]["selected"]["assignment"], {"x": "a"})
        updated = deepcopy(problem["factors"]["a"])
        updated["rows"][0]["status"] = "ineligible"
        policy.update_factor("a", updated)
        result = policy.solve()
        self.assertEqual(result["root"]["value"]["selected"]["assignment"], {"x": "b"})
        self.assertTrue(policy.audit_cold(result)["verified"])

    def test_guard_absence_resolution_revocation_and_equal_evidence_renewal(self):
        problem = F.domain({"x": ["a", "b"]}, {"cost": "min"}, {
            "a": F.table(["x"], [F.row({"x": "a"}, {"cost": 0}, guards=["evidence/ready"]),
                                  F.row({"x": "b"}, {"cost": 1})])})
        runtime, policy, _ = engine(problem)
        self.assertFalse(policy.solve()["claim"]["complete"])
        runtime.update({"evidence/ready": True})
        established = policy.solve()
        self.assertTrue(established["claim"]["finite_domain_optimum_established"])
        runtime.reset_stats()
        runtime.update({"evidence/ready": True})
        renewed = policy.solve()
        self.assertEqual(runtime.stats["evaluator_calls"], 0)
        self.assertEqual(established["root"]["value"], renewed["root"]["value"])
        self.assertNotEqual(established["root"]["evidence_identity"], renewed["root"]["evidence_identity"])
        with self.assertRaises(ValueError):
            policy.validate_current(established)
        runtime.update({"evidence/ready": False})
        self.assertEqual(policy.solve()["root"]["value"]["selected"]["assignment"], {"x": "b"})
        runtime.update(remove=["evidence/ready"])
        unresolved = policy.solve()
        self.assertFalse(unresolved["claim"]["complete"])
        self.assertTrue(policy.audit_cold(unresolved)["verified"])

    def test_missing_unknown_rows_are_never_proved_infeasible(self):
        unknown = F.domain({"x": ["a", "b"]}, {"cost": "min"}, {"a": F.table(["x"], [], default="unknown")})
        _, policy, _ = engine(unknown)
        result = policy.solve()
        self.assertEqual(result["root"]["value"]["status"], "unknown")
        self.assertFalse(result["claim"]["infeasible_established"])
        self.assertEqual(result["frontier"]["value"]["unknown_factor_rows"], 2)
        with self.assertRaises(ValueError):
            policy.advance(10)
        known = deepcopy(unknown["factors"]["a"])
        known["default"] = "ineligible"
        policy.update_factor("a", known)
        self.assertTrue(policy.solve()["claim"]["infeasible_established"])

    def test_small_budget_steps_resume_actual_pairs_without_repeating_them(self):
        problem = additive(4, 3)
        runtime, policy, _ = engine(problem, budget=0)
        first = policy.solve()
        self.assertEqual(first["root"]["value"]["status"], "unknown")
        self.assertFalse(first["claim"]["infeasible_established"])
        steps, visited = 0, 0
        result = first
        while not result["claim"]["complete"]:
            runtime.reset_stats()
            result = policy.advance(2)
            work = runtime.stats["operator_work"]
            actual = work.get("factor_pair_visits", 0)
            self.assertLessEqual(actual, 2)
            self.assertEqual(actual, work.get("factor_repair_pair_visits", 0))
            visited += actual
            self.assertTrue(policy.audit_cold(result)["verified"])
            steps += 1
            self.assertLess(steps, 100)
        total = sum(n["value"]["total_pairs"] for n in result["nodes"].values())
        self.assertEqual(visited, total)
        self.assertEqual(result["frontier"]["value"]["rows"], oracle(problem)[0])
        self.assertGreater(steps, 2)

    def test_checked_repair_reports_reference_and_incremental_work_separately(self):
        runtime, policy, _ = engine(additive(2), budget=2, checked=True)
        policy.solve()
        runtime.reset_stats()
        policy.set_budget("r", 5)
        result = policy.solve()
        work = runtime.stats["operator_work"]
        self.assertEqual(work["factor_repair_pair_visits"], 3)
        self.assertEqual(work["factor_reference_pair_visits"], 5)
        self.assertEqual(work["factor_pair_visits"], 8)
        self.assertEqual(work["factor_pairs_reused"], 2)
        self.assertEqual(runtime.stats["repair_checks"], 1)
        self.assertTrue(policy.audit_cold(result)["verified"])

    def test_decreased_budget_rebuilds_and_does_not_retain_unadmitted_rows(self):
        runtime, policy, _ = engine(additive(2), budget=6)
        policy.solve()
        runtime.reset_stats()
        policy.set_budget("r", 1)
        result = policy.solve()
        self.assertEqual(result["frontier"]["value"]["processed_pairs"], 1)
        self.assertEqual(runtime.stats["operator_work"]["factor_reference_pair_visits"], 1)
        self.assertEqual(runtime.stats["repair_fallbacks"], 1)
        self.assertTrue(policy.audit_cold(result)["verified"])

    def test_changed_child_restarts_cursor_and_discards_old_partial_frontier(self):
        problem = additive(2)
        runtime, policy, _ = engine(problem, budget=4)
        before = policy.solve()
        updated = deepcopy(problem["factors"]["v0"])
        for item in updated["rows"]:
            item["metrics"]["cost"] += 100
        runtime.reset_stats()
        policy.update_factor("v0", updated)
        after = policy.solve()
        self.assertNotEqual(before["frontier"]["value"]["rows"], after["frontier"]["value"]["rows"])
        self.assertTrue(all(item["values"]["cost"] >= 100 for item in after["frontier"]["value"]["rows"]))
        self.assertEqual(runtime.stats["operator_work"]["factor_reference_pair_visits"], 4)
        self.assertEqual(runtime.stats["operator_work"].get("factor_repair_pair_visits", 0), 0)
        self.assertTrue(policy.audit_cold(after)["verified"])

    def test_structural_reconfiguration_and_public_inventory(self):
        runtime, policy, _ = engine(additive(4))
        before = policy.solve()
        first = policy.domain_record()
        self.assertEqual(first, additive(4))
        self.assertEqual(set(policy.source_factor_keys), set(first["factors"]))
        self.assertEqual(runtime.demand(policy.spec_key).value["schema"], F.SPEC_SCHEMA)
        with self.assertRaises(ValueError):
            policy.update_factor("v0", F.table([], [F.row({})]))
        self.assertEqual(policy.solve(), before)
        changed = F.domain({}, {"new": "max"}, {})
        policy.configure(changed)
        result = policy.solve()
        self.assertEqual(len(policy.topology()), 1)
        self.assertEqual(policy.source_factor_keys, {})
        self.assertEqual(policy.domain_record(), changed)
        self.assertTrue(policy.audit_cold(result)["verified"])


class FactorIntegrityTests(unittest.TestCase):
    def test_invalid_domains_queries_and_budgets_are_atomic(self):
        problem = additive(2)
        runtime, policy, _ = engine(problem)
        before = runtime.export()
        corruptions = []
        for path, value in [(("variables", "v0"), ["0", "0"]),
                            (("metrics", "cost"), "sideways"), (("order",), [["v0"], "v1"]),
                            (("factors", "v0", "scope"), [["v0"]]),
                            (("factors", "v0", "rows", 0, "metrics", "cost"), True),
                            (("factors", "v0", "rows", 0, "metrics", "cost"), 1.0),
                            (("factors", "v0", "rows", 0, "metrics", "cost"), [1, 0]),
                            (("factors", "v0", "rows", 0, "assignment", "v0"), "missing")]:
            altered = deepcopy(problem)
            current = altered
            for key in path[:-1]:
                current = current[key]
            current[path[-1]] = value
            corruptions.append(altered)
        repeated = deepcopy(problem)
        repeated["factors"]["v0"]["rows"].append(repeated["factors"]["v0"]["rows"][0])
        corruptions.append(repeated)
        for bad in corruptions:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    policy.configure(bad)
                self.assertEqual(runtime.export(), before)
        for operation in [lambda: policy.set_budget("r", True), lambda: policy.set_budget("r", -1),
                          lambda: policy.set_budget("r0", 1), lambda: policy.advance(0),
                          lambda: policy.reweight({"mode": "weighted", "weights": {"cost": -1}}),
                          lambda: policy.set_limits([{"coefficients": {"cost": -1}, "maximum": 3}])]:
            with self.assertRaises(ValueError):
                operation()
            self.assertEqual(runtime.export(), before)

    def test_stale_and_tampered_certificate_rejected(self):
        runtime, policy, _ = engine(additive(3))
        original = policy.solve()
        altered = deepcopy(original)
        altered["claim"]["unbounded_optimality"] = True
        with self.assertRaises(ValueError):
            policy.validate_current(altered)
        with self.assertRaises(ValueError):
            policy.audit_cold(altered)
        runtime.update({"unrelated": 1})
        with self.assertRaises(ValueError):
            policy.validate_current(original)
        fresh = policy.solve()
        self.assertTrue(policy.validate_current(fresh)["current"])

    def test_replaced_selection_and_child_definitions_rejected(self):
        for target in ("selection", "child"):
            with self.subTest(target=target):
                runtime, policy, _ = engine(additive(2))
                certificate = policy.solve()
                key = policy.root_key if target == "selection" else policy.node_key("r0")
                record = certificate["root"] if target == "selection" else certificate["nodes"]["r0"]
                runtime.update({key: record["value"]}, remove_definitions=[key])
                with self.assertRaises(ValueError):
                    policy.solve()

    def test_wrong_interpreter_pin_and_noncanonical_spec_rejected(self):
        for mutation in ("pin", "variable"):
            runtime, policy, _ = engine(additive(2))
            spec = runtime.demand(policy.spec_key).value
            if mutation == "pin":
                spec["interpreter"]["source_sha256"] = "0" * 64
            else:
                spec["variables"]["v0"].reverse()
            runtime.update({policy.spec_key: spec})
            with self.assertRaises(ValueError):
                policy.solve()

    def test_warm_journal_resume_cold_replay_and_tamper_rejection(self):
        runtime, policy, registry = engine(additive(2), budget=2)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "journal.sqlite"
            journal = J.Journal(path, registry)
            journal.create("main", "genesis", runtime)
            _, before = journal.evaluate("main", policy.root_key)
            journal.commit("main", "advance", expected_head="genesis", updates={policy.budget_key("r"): 5})
            _, after = journal.evaluate("main", policy.root_key)
            warm = F.FactorPolicy(journal.checkout("main"), "decision").solve()
            self.assertNotEqual(before.value, after.value)
            reopened = J.Journal(path, registry)
            replay = F.FactorPolicy(reopened.replay("main"), "decision").solve()
            self.assertEqual(warm, replay)
            self.assertEqual(replay["frontier"]["value"]["processed_pairs"], 5)
            # Events remain protected by the shared journal's existing hashes.
            with sqlite3.connect(path) as db:
                db.execute("UPDATE events SET sha=? WHERE event_id=?", ("0" * 64, "advance"))
            with self.assertRaises(ValueError):
                J.Journal(path, registry).replay("main")


if __name__ == "__main__":
    unittest.main()
